"""Closed-loop behaviour of the controller against the numerical plant."""
import math

import pytest

from ackermann_adaptive_controller.core import RUN, SENSE, AdaptiveCore
from ackermann_adaptive_controller.policy import Policy
from plant import Plant, RobotPlant, drive, settle_sense


def trace(core, plant, cmd, seconds, t):
    """Run ``cmd`` (a constant pair or t -> pair); return (t, speeds, outputs)."""
    fn = cmd if callable(cmd) else (lambda s: cmd)
    speeds, outs = [], []
    for _ in range(int(round(seconds / 0.1))):
        out, t = drive(core, plant, fn, 0.1, t0=t)
        speeds.append(plant.v)
        outs.append(out)
    return t, speeds, outs


def stop_go(core, plant, t, speeds, on=8.0, off=3.0):
    for v in speeds:
        _, t = drive(core, plant, lambda s, u=v: (u, 0.0), on, t0=t)
        _, t = drive(core, plant, lambda s: (0.0, 0.0), off, t0=t)
    return t


def trained(plant=None, laps=2):
    """A controller that learned the throttle from ordinary stop-go driving."""
    core, plant = AdaptiveCore(), plant or RobotPlant()
    t = settle_sense(core, plant)
    t = stop_go(core, plant, t, (0.3, 0.5, -0.3, 0.35, 0.6, -0.4, 0.3, 0.45) * laps)
    return core, plant, t


def slalom(s):
    """Forward and reverse legs with a weaving turn: excites every cell."""
    v = (0.5, -0.4, 0.6, -0.35)[int(s // 12) % 4]
    return v, v * 0.9 * math.sin(2 * math.pi * 0.12 * s)


def mean(xs):
    return sum(xs) / len(xs)


def test_sense_measures_noise_at_rest_and_restarts_if_moving():
    core, plant = AdaptiveCore(), Plant(pose_noise=0.002)
    settle_sense(core, plant)
    assert core.phase == RUN and core.sigma_v > 0.0
    assert core.gate_d == pytest.approx(10.0 * max(core.sigma_v, core.tick))
    moving, plant = AdaptiveCore(), Plant()
    for i in range(40):
        plant.step(0.0, 0.6, 0.1)
        x, y, psi = plant.observe()
        moving.step(0.1 * (i + 1), x, y, psi, 0.0, 0.0)
    assert moving.phase == SENSE


def test_learns_the_throttle_from_the_prior_and_tracks_both_ways():
    core, plant, t = trained()
    b0, b1, b2, b3 = core.lon.theta
    assert core.lon_trusted
    assert b0 == pytest.approx(plant.b0, rel=0.2)
    assert b3 == pytest.approx(-plant.kinetic, rel=0.2)
    assert abs(b1) < 0.05
    for cmd in (0.35, -0.3):
        t, v, _ = trace(core, plant, (cmd, 0.0), 12.0, t)
        assert mean(v[-50:]) == pytest.approx(cmd, abs=0.03)
        assert max(v[-50:]) - min(v[-50:]) < 0.06        # no surge-stall cycle
        _, t = drive(core, plant, lambda s: (0.0, 0.0), 3.0, t0=t)


def test_a_fresh_controller_launches_and_cruises_on_its_priors():
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    t, v, _ = trace(core, plant, (0.35, 0.0), 20.0, t)
    assert max(v) < 0.8                                   # no runaway on a prior
    assert mean(v[-50:]) == pytest.approx(0.35, abs=0.06)


def test_stops_before_reversing():
    core, plant, t = trained()
    t, _, _ = trace(core, plant, (0.4, 0.0), 6.0, t)
    t, v, outs = trace(core, plant, (-0.3, 0.0), 8.0, t)
    first_back = next(i for i, x in enumerate(v) if x < -0.02)
    still = [i for i in range(first_back) if abs(v[i]) < 0.03]
    assert len(still) * 0.1 >= core.lon_delay              # waited at rest
    assert min(v) > -0.45                                  # no reverse lunge
    assert mean(v[-30:]) == pytest.approx(-0.3, abs=0.05)


def test_starts_learn_the_breakaway_and_the_surface():
    core, plant, t = trained()
    band = core.deadband.raw(1.0)
    assert band is not None and 0.2 < band < 0.6          # true push threshold ~0.29
    assert core.creep_speed() is not None and core.creep_speed() < 1.0
    assert core.launch_duration() is not None and core.launch_duration() < 3.0
    t, v, _ = trace(core, plant, (0.3, 0.0), 3.0, t)
    assert max(v) > 0.2                                   # a start takes under 3 s
    assert max(v) < 0.6                                   # without a lunge


def test_a_blocked_car_stops_pushing_then_retries():
    core, plant = AdaptiveCore(Policy(launch_effort_limit=0.85)), Plant()
    t = settle_sense(core, plant)
    plant.b0 = 0.0                                        # wheels cannot move it
    t, v, outs = trace(core, plant, (0.3, 0.0), 25.0, t)
    drives = [o.drive for o in outs]
    assert max(drives) <= 0.85 + 1e-9
    first = next(i for i, o in enumerate(outs) if o.stalled and o.drive == 0.0)  # gave up
    assert any(d > 0.1 for d in drives[first + 16:])      # and retried after the release


def test_the_wheels_turn_before_the_car_moves():
    core, plant, t = trained()
    t, v, outs = trace(core, plant, (0.3, 0.5), 3.0, t)
    first_drive = next(i for i, o in enumerate(outs) if o.drive > 0.05)
    assert abs(outs[first_drive].steer) > 0.3              # steering already over
    assert all(abs(x) < 0.02 for x in v[:first_drive])


def test_steering_is_learned_per_cell_and_steers_the_right_way():
    core, plant = AdaptiveCore(), Plant(seed=1)
    plant.a0_right, plant.rev_gain_scale = 1.0, 0.75
    t = settle_sense(core, plant)
    _, t = drive(core, plant, slalom, 240.0, t0=t)
    assert core.ready_lat and core.steer_sign == 1.0
    truth = (1.3, 1.0, 1.3 * 0.75, 0.75)
    for got, want in zip(core.lat_pub[:4], truth):
        assert got == pytest.approx(want, rel=0.15)
    for v, w in ((0.4, 0.2), (0.4, -0.2), (-0.3, 0.15), (-0.3, -0.15)):   # 2 m radius
        t, _, _ = trace(core, plant, (v, w), 4.0, t)
        t0, psi0 = t, plant.psi
        t, speeds, _ = trace(core, plant, (v, w), 3.0, t)
        curvature = (plant.psi - psi0) / (t - t0) / mean(speeds)
        assert curvature == pytest.approx(w / v, rel=0.2)
        _, t = drive(core, plant, lambda s: (0.0, 0.0), 3.0, t0=t)


def test_an_inverted_servo_is_learned_from_driving():
    core, plant = AdaptiveCore(), Plant(a=(-1.3, 0.04, -0.30), seed=2)
    t = settle_sense(core, plant)
    _, t = drive(core, plant, slalom, 240.0, t0=t)
    assert core.steer_sign == -1.0
    assert all(c < 0.0 for c in core.lat_pub[:4])
    t, _, _ = trace(core, plant, (0.4, 0.3), 4.0, t)
    psi0, t0 = plant.psi, t
    t, _, _ = trace(core, plant, (0.4, 0.3), 3.0, t)
    assert (plant.psi - psi0) / (t - t0) > 0.15


def test_implausible_odometry_holds_then_stops_then_recovers():
    core, plant, t = trained()
    t, _, outs = trace(core, plant, (0.35, 0.0), 6.0, t)
    cruise, theta = outs[-1].drive, list(core.lon.theta)
    x, y, psi = plant.observe()
    held = core.step(t, x + 0.3, y, psi, 0.35, 0.0)        # a 3 m/s phantom jump
    assert held.drive == pytest.approx(cruise, abs=0.05)
    assert core.lon.theta == theta                          # nothing learned from it
    for i in range(15):                                     # 1.5 s of garbage
        t += 0.1
        out = core.step(t, x + 2.0 * (i % 2), y, psi, 0.35, 0.0)
    assert not core.odom_ok and out.drive == 0.0 and core.n_implausible == 1
    t, v, outs = trace(core, plant, (0.35, 0.0), 6.0, t)
    assert core.odom_ok and mean(v[-20:]) == pytest.approx(0.35, abs=0.05)


def test_bad_inputs_give_bounded_safe_outputs():
    core, plant, t = trained()
    t, _, outs = trace(core, plant, (0.5, 0.4), 5.0, t)
    x, y, psi = plant.observe()
    assert core.step(t + 0.1, float('nan'), y, psi, 0.5, 0.4).drive == 0.0
    out = core.step(t + 0.2, x, y, psi, float('nan'), 0.0)
    assert out.drive == 0.0
    t, v, outs = trace(core, plant, (0.0, 0.0), 1.0, t + 0.2)
    assert all(o.drive == 0.0 and o.steer == 0.0 for o in outs[2:])
    t, _, _ = trace(core, plant, (0.4, 0.0), 5.0, t)
    x, y, psi = plant.observe()
    assert core.step(t + 1.0, x, y, psi, 0.4, 0.0).drive == 0.0   # odometry gap
    t, v, outs = trace(core, plant, slalom, 30.0, t)
    drives = [o.drive for o in outs]
    assert all(-1.0 <= o.drive <= 1.0 and -1.0 <= o.steer <= 1.0 for o in outs)
    rate = core.policy.max_drive_rate * 2.0 * 0.1 + 1e-9
    floors = sum(1 for a, b in zip(drives, drives[1:]) if abs(b - a) > rate)
    assert floors <= 12                                   # only launch floors jump


def test_a_dead_servo_is_not_learned_as_the_car():
    core, plant = AdaptiveCore(), Plant(seed=3)
    t = settle_sense(core, plant)
    _, t = drive(core, plant, slalom, 120.0, t0=t)
    assert core.plausible()
    plant.a0, plant.a1, plant.a2 = 0.0, 0.0, 0.0            # linkage lost
    _, t = drive(core, plant, slalom, 120.0, t0=t)
    t, _, outs = trace(core, plant, (0.4, 0.4), 2.0, t)
    assert abs(outs[-1].steer) > 0.3                       # still steering
    plant.a0, plant.a1, plant.a2 = 1.3, 0.04, -0.3          # repaired
    _, t = drive(core, plant, slalom, 120.0, t0=t)
    assert core.plausible() and not core.steering_fault
