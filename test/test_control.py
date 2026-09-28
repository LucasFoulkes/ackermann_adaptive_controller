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


def test_starts_learn_the_breakaway_and_the_surface():
    core, plant, t = trained()
    band = core._k[1.0] * core.ground(1.0)
    assert 0.2 < band < 0.45                              # true push threshold ~0.29
    assert core.creep_speed() is not None and core.creep_speed() < 1.0
    assert core.launch_duration() is not None and core.launch_duration() < 3.0
    t, v, _ = trace(core, plant, (0.3, 0.0), 3.0, t)
    assert max(v) > 0.2                                   # a start takes under 3 s
    assert max(v) < 0.6                                   # without a lunge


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


def test_a_standing_start_steers_for_the_way_it_is_asked_to_go():
    """At rest the measured speed is odometry noise of either sign; a slow
    request (under the conversion floor) says which way the car will travel,
    and so which way the wheels turn for the same yaw rate."""
    core = AdaptiveCore()
    core.v_op = 0.4                                       # floor 0.14 m/s
    for noise in (0.01, -0.01):
        assert core._steer(noise, -0.05, 0.1, 0.1) < 0.0   # backing up turning left: wheels right
        assert core._steer(noise, 0.05, 0.1, 0.1) > 0.0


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
