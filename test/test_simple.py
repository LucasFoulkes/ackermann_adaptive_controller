"""The simple core against the numerical car (plant.py): what it must do, whatever is inside."""
import math

import pytest

import csv
import gzip
import os
import random

from ackermann_adaptive_controller.simple import BINS, Curve, Settings, SimpleCore
from plant import RobotPlant, drive


def run(core, plant, cmd, seconds, t):
    """Drive `cmd` (a pair, or t -> pair) for `seconds`; returns (t, speeds, outputs), one per 0.1 s."""
    fn = cmd if callable(cmd) else (lambda s: cmd)
    speeds, outs = [], []
    start = t
    for _ in range(int(round(seconds / 0.1))):
        out, t = drive(core, plant, lambda s, at=t - start: fn(at + s), 0.1, t0=t)    # fn: seconds since `start`
        speeds.append(plant.v)
        outs.append(out)
    return t, speeds, outs


def stop_go(core, plant, t, speeds, on=6.0, off=2.0):
    for v in speeds:
        t, _, _ = run(core, plant, (v, 0.0), on, t)
        t, _, _ = run(core, plant, (0.0, 0.0), off, t)
    return t


def mean(xs):
    return sum(xs) / len(xs)


def car(**kw):
    plant = RobotPlant()
    for key, value in kw.items():
        setattr(plant, key, value)
    return plant


def weave(s):
    """Forward and reverse legs, the steering held at one place after another from lock to lock (more
    than the car has at the ends): every part of both curves."""
    v = (0.45, -0.4)[int(s // 20) % 2]
    return v, v * (2.5, 0.9, 0.4, 0.0, -0.4, -0.9, -2.5, 0.6)[int(s // 2.5) % 8]


# -- from nothing ----------------------------------------------------------------------------

def test_a_car_never_driven_is_started_from_zero_throttle_and_known_after_one_start():
    """No state, no figure for this car: the throttle rises from nothing until it moves, and what
    that took is where the next start begins."""
    core, plant = SimpleCore(), car(odom_latency=0.1, stamped=True)
    assert core.ways[1].breakaway == 0.0 and not core.ways[1].rolled
    assert core.state()['throttle']['forward']['resistance'] == 0.0
    t, v, outs = run(core, plant, (0.4, 0.0), 6.0, 0.1)
    first = next(i for i, s in enumerate(v) if s > 0.05)
    assert outs[0].drive < 0.05 and all(b.drive >= a.drive - 1e-9 for a, b in zip(outs[:first - 2], outs[1:first - 2]))
    assert max(v) < 0.4 + 0.25 and mean(v[-15:]) == pytest.approx(0.4, abs=0.03)
    assert core.ways[1].breakaway == pytest.approx(1.3 / 4.5, abs=0.07) and core.ways[1].rolled
    assert not core.ways[-1].rolled                                   # backing up is still unknown
    t, _, _ = run(core, plant, (0.0, 0.0), 2.0, t)
    t, v, _ = run(core, plant, (0.4, 0.0), 3.0, t)
    assert next(i for i, s in enumerate(v) if s > 0.05) < first       # the second start is quicker
    assert SimpleCore().load(core.state())                            # half known, and it saves and loads


# -- throttle ------------------------------------------------------------------------------

@pytest.mark.parametrize('latency', [0.0, 0.1])
def test_it_holds_the_speed_asked_both_ways_from_its_first_drive(latency):
    """No training lap: the resistance is found within the first seconds of rolling."""
    core, plant = SimpleCore(), car(odom_latency=latency, stamped=bool(latency))
    t = 0.1
    for asked in (0.4, -0.35, 0.25, 0.5):
        t, v, outs = run(core, plant, (asked, 0.0), 8.0, t)
        assert mean(v[-30:]) == pytest.approx(asked, abs=0.03)
        assert max(v[-30:]) - min(v[-30:]) < 0.05                     # steady, not hunting
        assert all(o.drive != 0.0 for o in outs[-30:])                # and not by switching the throttle
        t, _, _ = run(core, plant, (0.0, 0.0), 2.0, t)


def test_it_learns_what_the_car_takes_to_roll_and_to_start():
    core, plant = SimpleCore(), car(odom_latency=0.1, stamped=True)    # the odometry as late as the robot's
    stop_go(core, plant, 0.1, (0.3, 0.5, -0.3, 0.4, 0.25, 0.5, -0.4, 0.35))
    for way in core.ways.values():
        assert way.resistance == pytest.approx(0.9 / 4.5, abs=0.04)   # the car's 0.9 m/s^2 of friction on 4.5 a unit
        assert way.breakaway == pytest.approx(1.3 / 4.5, abs=0.06)    # and its 1.3 m/s^2 to break away


@pytest.mark.parametrize('prior', [10.0, 2.5])
def test_how_strongly_the_car_answers_is_learned_from_speeding_up_and_slowing_down(prior):
    """Two minutes of changing speed, the odometry 0.1 s late as on the robot (the delay setting
    counts it in). From a guess twice too high or half too low."""
    core, plant = SimpleCore(Settings(b=prior)), car(odom_latency=0.1, stamped=True)
    t = 0.1
    for _ in range(4):
        for asked in (0.3, 0.5, 0.25, 0.45, 0.0, -0.3, -0.5, -0.25, 0.0):
            t, _, _ = run(core, plant, (asked, 0.0), 3.0, t)
    for way in core.ways.values():
        assert way.b == pytest.approx(4.5, rel=0.35)
    t, v, _ = run(core, plant, (0.4, 0.0), 6.0, t)
    assert mean(v[-20:]) == pytest.approx(0.4, abs=0.02) and max(v[-20:]) - min(v[-20:]) < 0.03


@pytest.mark.parametrize('static', [1.3, 2.0])
def test_a_start_does_not_step_and_does_not_run_away(static):
    """After a start the throttle is never switched off and on again, and the car does not run far
    past the request. Where breaking away takes twice what rolling does, the push that frees the car
    is still on for as long as seeing it move takes (the odometry's lateness and one sample): that
    much speed, about 0.2 m/s on this car, no controller can take back; it must not be more."""
    core, plant = SimpleCore(), car(static=static, odom_latency=0.09, stamped=True)
    t = stop_go(core, plant, 0.1, (0.4, -0.38, 0.4, -0.38))
    for asked in (0.4, -0.38, 0.25, 0.4, -0.3):
        t, v, outs = run(core, plant, (asked, 0.0), 5.0, t)
        drives = [abs(o.drive) for o in outs]
        moving = next(i for i, s in enumerate(v) if abs(s) > 0.05)
        assert sum(1 for a, b in zip(drives[moving:], drives[moving + 1:]) if a > 0.03 and b == 0.0) == 0
        past = max(abs(s) for s in v) - abs(asked)
        assert past < (0.6 * abs(asked) if static == 1.3 else 0.25), (asked, past)
        t, _, _ = run(core, plant, (0.0, 0.0), 2.0, t)


def test_ground_that_takes_more_is_followed_within_a_second_or_two():
    """A carpet edge: the friction doubles under the rolling car. Nothing is told apart: the one
    resistance rises and the speed comes back."""
    core, plant = SimpleCore(), car()
    t, _, _ = run(core, plant, (0.4, 0.0), 8.0, 0.1)
    plant.kinetic = 1.8
    t, v, _ = run(core, plant, (0.4, 0.0), 4.0, t)
    assert min(v) > 0.05                                              # it did not stop on the edge
    assert mean(v[-15:]) == pytest.approx(0.4, abs=0.04)
    assert core.ways[1].resistance == pytest.approx(1.8 / 4.5, abs=0.06)


def test_a_change_of_direction_comes_to_rest_first():
    core, plant = SimpleCore(), car()
    t, _, _ = run(core, plant, (0.4, 0.0), 6.0, 0.1)
    t, v, outs = run(core, plant, (-0.35, 0.0), 6.0, t)
    assert all(o.drive >= 0.0 or s < 0.03 for o, s in zip(outs, v))   # never reverse throttle while rolling forward
    assert mean(v[-20:]) == pytest.approx(-0.35, abs=0.03)


def test_taking_the_request_back_slows_the_car_without_switching_the_throttle_off():
    """2026-11-15: a net under the throttle compared the speed with the request of the instant, and
    cut the throttle every time the slider came down. (The net is gone: above the speed asked the
    throttle goes to zero by itself.)"""
    core, plant = SimpleCore(), car()
    t, _, _ = run(core, plant, (0.5, 0.0), 6.0, 0.1)
    t, v, outs = run(core, plant, (0.15, 0.0), 4.0, t)
    assert all(o.drive > 0.0 for o in outs)
    assert mean(v[-10:]) == pytest.approx(0.15, abs=0.03)


def test_a_held_car_gets_more_throttle_up_to_the_ceiling_then_is_let_go_and_tried_again():
    """Held against something, a motor pulls its stall current for as long as it is asked: a second
    and a half at the most it is given, then off for two, then again from below."""
    core, plant = SimpleCore(Settings(max_throttle=0.5)), car(static=99.0)
    t, v, outs = run(core, plant, (0.4, 0.0), 12.0, 0.1)
    drives = [o.drive for o in outs]
    assert max(abs(s) for s in v) == 0.0 and max(drives) == pytest.approx(0.5)
    at_most = [i for i, d in enumerate(drives) if d >= 0.499]
    runs = sum(1 for a, b in zip(at_most, at_most[1:]) if b != a + 1) + 1
    assert runs >= 2 and len(at_most) <= runs * 17                     # 1.5 s at a time (0.1 s steps)
    assert any(d == 0.0 for d in drives[at_most[0]:]) and outs[-1].stalled
    assert any(what == 'stalled' for what, _ in core.events)
    t, _, outs = run(core, plant, (0.0, 0.0), 0.5, t)
    assert outs[-1].drive == 0.0 and not outs[-1].stalled


def test_a_sagging_supply_takes_the_throttle_off_and_leaves_the_car_a_little_less():
    """The node reads the board's under-voltage alarm; the core is told. Off for a moment, then a
    little less than the most it had pulled, never less than moving takes, and back with time."""
    core, plant = SimpleCore(), car()
    t, _, _ = run(core, plant, (0.4, 0.0), 6.0, 0.1)
    plant.kinetic = 3.0                                               # climbing something: far more throttle
    t, _, outs = run(core, plant, (0.4, 0.0), 1.5, t)
    pulled = max(o.drive for o in outs)
    assert pulled > 0.5
    t, _, _ = run(core, plant, (0.0, 0.0), 0.3, t)                    # the alarm comes late: the throttle is off already
    core.supply_low(t)
    assert core.eased == pytest.approx(0.85 * pulled, abs=0.01)       # from what was pulled, not from that instant
    t, _, outs = run(core, plant, (0.4, 0.0), 1.2, t)
    assert all(o.drive == 0.0 for o in outs)                          # off, for a moment
    t, _, outs = run(core, plant, (0.4, 0.0), 3.0, t)
    assert 0.3 < max(o.drive for o in outs) <= 0.85 * pulled + 0.15   # then less than it had pulled, but enough to move
    assert any(what == 'supply' for what, _ in core.events)
    core.most(t + 10.0)
    assert core.eased is None                                         # ten seconds on it is all back


def test_a_sagging_supply_never_leaves_the_car_less_than_moving_takes():
    """An alarm with hardly any throttle on (2026-11-15: 0.16) left the car 0.11, where rolling took 0.25."""
    core, plant = SimpleCore(), car()
    t, _, _ = run(core, plant, (0.3, 0.0), 6.0, 0.1)
    t, _, _ = run(core, plant, (0.0, 0.0), 3.0, t)
    core.supply_low(t)
    assert core.eased >= core.ways[1].breakaway + 0.05 > core.ways[1].resistance
    t, v, _ = run(core, plant, (0.3, 0.0), 6.0, t)
    assert mean(v[-15:]) == pytest.approx(0.3, abs=0.04)              # it drives on


def test_bad_inputs_and_gaps_stop_it():
    core, plant = SimpleCore(), car()
    t, _, _ = run(core, plant, (0.4, 0.0), 4.0, 0.1)
    assert core.step(t + 0.1, float('nan'), 0.0, 0.0, 0.4, 0.0).drive == 0.0
    x, y, psi = plant.observe()
    assert core.step(t + 5.0, x, y, psi, 0.4, 0.0).drive == 0.0       # a gap in the odometry: from rest again
    out = core.step(t + 5.1, x, y, psi, float('inf'), 0.0)
    assert out.drive == 0.0 and out.steer == 0.0


# -- what is not typed in --------------------------------------------------------------------

@pytest.mark.parametrize('extra', [0.0, 0.15])
def test_the_delays_are_found_from_driving(extra):
    """A car whose throttle answers `extra` later than another's, the odometry 0.1 s late: within a
    minute of driving with the sliders moving the controller has both delays, from the same guess."""
    core, plant = SimpleCore(), car(odom_latency=0.1, stamped=True, delay=extra)
    t = 0.1
    for asked in (0.3, 0.5, 0.25, 0.45, 0.0, -0.3, -0.5, -0.25, 0.0) * 2:
        t, _, _ = run(core, plant, lambda s, a=asked: (a, a * 1.2 * math.sin(1.5 * s)), 3.0, t)
    assert core.delay == pytest.approx(0.1 + 0.05 + extra, abs=0.1)        # lateness + the motor's 0.05 + extra (the test steps 0.1 s)
    assert core.steer_delay == pytest.approx(0.1 + 0.18 + extra, abs=0.1)  # lateness + the servo's 0.18 + extra
    t, v, _ = run(core, plant, (0.4, 0.0), 6.0, t)
    assert mean(v[-20:]) == pytest.approx(0.4, abs=0.03) and max(v[-20:]) - min(v[-20:]) < 0.05


# -- odometry that cannot be true --------------------------------------------------------------

def real_drive():
    """The drive of 2026-11-15 from its first start: 150 s of ordinary driving, a climb over an
    obstacle at 150 s, the car moved by hand at 83 s, and from 165 s ten seconds of odometry that
    jumps (4.7 m/s, 60 m/s^2) before it goes blind. Rows: t, v, psidot, steer, drive."""
    path = os.path.join(os.path.dirname(__file__), 'fixtures', 'drive_2026-11-15_obstacle.csv.gz')
    with gzip.open(path, 'rt') as f:
        return [tuple(float(x) for x in row) for row in list(csv.reader(f))[1:]]


def test_a_real_drive_with_odometry_that_jumps_does_not_unlearn_the_car():
    """On the robot that day everything learned was lost to those ten seconds: b at its floor of 3,
    the delay at 0.33 s, the middle of the steering curve at -1 1/m, and the car drove in steps."""
    core, before = SimpleCore(), None
    for t, v, w, steer, drive in real_drive():
        core.watch(t, v, w, steer, drive)
        if before is None and t >= 418.0:
            before = (core.ways[1].b, core.delay, core.curves[1].at(0.0))
    assert 6.0 < before[0] < 20.0 and before[1] == pytest.approx(0.1, abs=0.06)       # learned on the clean part
    assert core.ways[1].b == pytest.approx(before[0], rel=0.5)                        # and still there after
    assert core.delay == pytest.approx(0.1, abs=0.08)
    assert abs(core.curves[1].at(0.0)) < 0.25 and abs(before[2]) < 0.25               # straight ahead is straight


def learned_car():
    core, plant = SimpleCore(), car(odom_latency=0.1, stamped=True)
    t = 0.1
    for _ in range(3):
        for asked in (0.3, 0.5, 0.25, 0.45, 0.0, -0.3, -0.5, -0.25, 0.0):
            t, _, _ = run(core, plant, (asked, 0.0), 3.0, t)
    return core, plant, t


def test_the_state_the_robot_ended_in_that_day_does_not_last():
    """The delay at 0.33 s and b at its floor, put there by hand as the bad odometry put them on the
    robot: within a minute of driving both are back, and what is saved meanwhile is the kept model."""
    core, plant, t = learned_car()
    good = (core.kept[1], core.kept['delay'])
    core.ways[1].b, core.delay = 3.0, 0.33
    assert core.state()['delay'] == pytest.approx(good[1]) and core.state()['throttle']['forward']['b'] == good[0]
    for asked in (0.3, 0.5, 0.25, 0.45, 0.3, 0.5, 0.25, 0.45, 0.3) * 2:
        t, _, _ = run(core, plant, (asked, 0.0), 3.0, t)
    assert core.delay == pytest.approx(good[1], abs=0.08) and core.ways[1].b == pytest.approx(good[0], rel=0.5)
    t, v, outs = run(core, plant, (0.4, 0.0), 6.0, t)
    assert mean(v[-20:]) == pytest.approx(0.4, abs=0.03) and all(o.drive > 0.0 for o in outs[-20:])


def test_a_car_believed_far_stronger_than_it_is_is_driven_gently_and_comes_back():
    """The other way round (b eight times too high): the throttle is then timid, not wild, so
    nothing breaks, and the belief comes down as the speed is changed -- slower, for a timid throttle
    shows less of the car."""
    core, plant, t = learned_car()
    good = core.kept[1]
    core.ways[1].b = 40.0
    for asked in (0.3, 0.5, 0.25, 0.45, 0.3, 0.5, 0.25, 0.45, 0.3) * 2:
        t, v, outs = run(core, plant, (asked, 0.0), 3.0, t)
        assert all(o.drive >= 0.0 for o in outs) and max(v) < 0.5 + 0.25
    assert core.ways[1].b < 20.0                                      # half way back in a minute, and still coming
    t, v, _ = run(core, plant, (0.4, 0.0), 6.0, t)
    assert mean(v[-20:]) == pytest.approx(0.4, abs=0.03)


def test_the_real_drive_believed_whole_still_ends_with_a_model_that_was_good(monkeypatch):
    """The second line: with the check on impossible samples switched off, so that every one of
    those ten seconds is learned from, what is kept (and saved) is still a model from before them."""
    import ackermann_adaptive_controller.simple as simple
    monkeypatch.setattr(simple, 'JOLT', 1e9)
    monkeypatch.setattr(simple, 'SPIN', 1e9)
    core = SimpleCore()
    for t, v, w, steer, drive in real_drive():
        core.watch(t, v, w, steer, drive)
    saved = core.state()
    assert 6.0 < saved['throttle']['forward']['b'] < 20.0 and saved['delay'] == pytest.approx(0.1, abs=0.08)


def test_odometry_that_jumps_is_not_driven_on_nor_learned_from_until_it_is_quiet():
    """While it jumps the car is driven by hand (the throttle from the request); what was learned
    stays as it was; a second after the last jump the odometry is believed again."""
    core, plant = SimpleCore(), car()
    t, _, _ = run(core, plant, (0.4, 0.0), 5.0, 0.1)
    learned = (core.ways[1].b, core.ways[1].resistance)
    x, y, psi = plant.observe()
    for i in range(6):                                                # the pose jumps 30 cm back and forth
        out = core.step(t, x + 0.3 * ((i + 1) % 2), y, psi, 0.4, 0.0)
        t += 0.1
    assert core.mode == 'blind' and out.drive > 0.0 and (core.ways[1].b, core.ways[1].resistance) == learned
    assert core.step(t, x, y, psi, 0.0, 0.0).drive == 0.0             # by hand: nothing asked, nothing sent
    t += 0.1
    for _ in range(8):                                                # quiet again, but not yet for long
        core.step(t, x, y, psi, 0.4, 0.0)
        t += 0.1
        assert core.mode == 'blind'
    for _ in range(6):
        core.step(t, x, y, psi, 0.4, 0.0)
        t += 0.1
    assert core.mode != 'blind' and (core.ways[1].b, core.ways[1].resistance) == learned


def test_a_car_moved_by_hand_teaches_the_steering_nothing():
    core = SimpleCore()
    for i in range(200):                                              # carried in a curve, the throttle off
        core.watch(i / 15.0, 0.8, -0.8, 0.0, 0.0)
    assert sum(core.curves[1].n) == 0.0


# -- steering ------------------------------------------------------------------------------

def test_the_curve_is_learned_per_side_and_per_direction_and_its_ends_are_the_locks():
    """A car that turns less to the right, and less again backing up."""
    core, plant = SimpleCore(), car(a0_right=1.0, rev_gain_scale=0.8)
    plant.a1 = plant.a2 = 0.0
    run(core, plant, weave, 160.0, 0.1)
    radii, measured = core.radii()
    assert measured
    assert radii['forward_left'] == pytest.approx(1 / 1.30, rel=0.1)
    assert radii['forward_right'] == pytest.approx(1 / 1.00, rel=0.1)
    assert radii['reverse_left'] == pytest.approx(1 / (0.8 * 1.30), rel=0.12)
    assert radii['reverse_right'] == pytest.approx(1 / (0.8 * 1.00), rel=0.12)
    assert core.curves[1].at(0.5) == pytest.approx(0.65, abs=0.08)


def test_it_then_drives_the_curvature_asked():
    core, plant = SimpleCore(), car(a0_right=1.0)
    plant.a1, plant.a2 = 0.04, 0.0                                    # and not quite straight at zero
    t, _, _ = run(core, plant, weave, 160.0, 0.1)
    for curvature in (0.6, -0.6, 0.0, 1.0):
        t, _, _ = run(core, plant, (0.4, 0.4 * curvature), 6.0, t)
        gain = plant.a0 if plant.qs >= 0 else plant.a0_right
        assert gain * plant.qs + plant.a1 == pytest.approx(curvature, abs=0.1)


def test_more_than_the_car_has_is_full_lock():
    core, plant = SimpleCore(), car()
    t, _, outs = run(core, plant, (0.4, 0.4 * 9.0), 3.0, 0.1)
    assert outs[-1].steer == pytest.approx(1.0)
    t, _, outs = run(core, plant, (0.4, -0.4 * 9.0), 3.0, t)
    assert outs[-1].steer == pytest.approx(-1.0)
    t, _, outs = run(core, plant, (-0.4, 0.4 * 9.0), 4.0, t)          # backing, the same wheels: the other yaw
    assert outs[-1].steer == pytest.approx(-1.0)


def taught(shape, noise=0.15, samples=4000, seed=3):
    """A curve taught `samples` of a car that turns shape(steering), each read with `noise` 1/m of error."""
    rng, curve = random.Random(seed), Curve(1.5)
    for _ in range(samples):
        steer = rng.uniform(-1.0, 1.0)
        curve.learn(steer, shape(steer) + rng.gauss(0.0, noise))
    return curve


def test_a_curve_never_turns_back_and_reads_backwards():
    curve = taught(lambda s: 1.6 * s + 0.4 * s * abs(s) + 0.05)      # not a line, not through zero
    assert all(b >= a for a, b in zip(curve.k, curve.k[1:]))
    for steer in (-0.9, -0.33, 0.1, 0.62):
        assert curve.at(steer) == pytest.approx(1.6 * steer + 0.4 * steer * abs(steer) + 0.05, abs=0.08)
        assert curve.steer_for(curve.at(steer)) == pytest.approx(steer, abs=0.03)


def test_where_more_steering_turns_no_more_is_found_and_not_pushed_past():
    """The wheels reach their stop at 0.7 of the steering to the left and are free to the end to the
    right: the left lock is known to be at 0.7 (within a step or two), and more is not sent."""
    curve = taught(lambda s: 2.0 * min(s, 0.7))
    left, measured, at = curve.lock(1)
    assert measured and left == pytest.approx(1.4, abs=0.08)
    assert at == pytest.approx(0.7, abs=0.11)
    assert curve.steer_for(9.0) <= at + 0.051                         # the lock and one step past: not the full signal
    right, measured, at = curve.lock(-1)
    assert measured and right == pytest.approx(2.0, abs=0.1) and at <= -0.9
    assert curve.steer_for(-9.0) == pytest.approx(-1.0, abs=0.051)


def test_a_bend_in_the_curve_is_placed_to_a_twentieth_of_the_steering():
    """Slack in the middle: nothing happens until 0.2 of the steering either way."""
    curve = taught(lambda s: 0.0 if abs(s) < 0.2 else 1.8 * (s - 0.2 * (1 if s > 0 else -1)))
    assert abs(curve.at(0.1)) < 0.06 and abs(curve.at(-0.1)) < 0.06
    assert curve.at(0.3) == pytest.approx(0.18, abs=0.08) and curve.at(0.5) == pytest.approx(0.54, abs=0.08)
    assert curve.steer_for(0.54) == pytest.approx(0.5, abs=0.05)


def test_what_was_not_driven_yet_is_guessed_in_proportion_and_not_called_measured():
    curve = Curve(1.5)
    for _ in range(40):
        for steer, curvature in ((-0.5, -0.5), (-0.25, -0.25), (0.0, 0.0), (0.25, 0.3), (0.5, 0.6)):
            curve.learn(steer, curvature)
    assert curve.at(1.0) == pytest.approx(1.2, abs=0.05) and curve.at(-1.0) == pytest.approx(-1.0, abs=0.05)
    assert not curve.lock(1)[1] and not curve.lock(-1)[1]
    assert curve.steer_for(9.0) == pytest.approx(1.0) and curve.steer_for(-9.0) == pytest.approx(-1.0)   # go and see


def test_steering_curves_that_have_gone_wrong_are_given_up_for_the_last_good_ones():
    """The forward curve spoiled by hand (straight ahead turning hard right, the left half flat, as
    being carried taught it on 2026-11-15, and a delay of half a second): within some seconds of
    driving it is seen to predict the turning worse than the kept curves, and they are taken back.
    What is saved meanwhile is the kept steering."""
    core, plant = SimpleCore(), car(a0_right=1.0)
    t, _, _ = run(core, plant, weave, 120.0, 0.1)
    good, good_delay = list(core.kept_steering[1].k), core.kept_steering['delay']
    assert good[-1] == pytest.approx(1.3, rel=0.12) and good[0] == pytest.approx(-1.0, rel=0.12)
    spoiled = core.curves[1]
    spoiled.mean = [-1.0 if i >= 16 else m for i, m in enumerate(spoiled.mean)]
    spoiled.n = [max(n, 20.0) for n in spoiled.n]
    spoiled.fit()
    core.steer_delay, core.events = 0.5, []
    assert core.state()['steering']['forward']['seen'] == core.kept_steering[1].mean      # the good one is what is saved
    assert core.state()['steer_delay'] == good_delay
    t, _, _ = run(core, plant, weave, 20.0, t)
    assert any(what == 'steering' for what, _ in core.events)
    assert core.steer_delay == pytest.approx(good_delay, abs=0.1)
    assert core.curves[1].at(1.0) == pytest.approx(good[-1], rel=0.15) and abs(core.curves[1].at(0.0)) < 0.2


def test_a_car_whose_steering_really_changed_is_learned_again_and_then_kept():
    """Not everything new is wrong: the linkage slips and the car turns a third less. The curves in
    use follow, predict better than the kept ones, and after a while are the kept ones."""
    core, plant = SimpleCore(), car()
    t, _, _ = run(core, plant, weave, 120.0, 0.1)
    assert core.kept_steering[1].at(1.0) == pytest.approx(1.3, rel=0.12)
    plant.a0 *= 0.67
    core.events = []
    t, _, _ = run(core, plant, weave, 320.0, t)                       # five minutes, half of them backing
    assert not any(what == 'steering' for what, _ in core.events)     # never taken for an error
    assert core.curves[1].at(1.0) == pytest.approx(0.87, rel=0.12)
    assert core.kept_steering[1].at(1.0) == pytest.approx(0.87, rel=0.15)


def test_what_it_learned_survives_a_restart_and_a_damaged_file_does_not_load():
    core, plant = SimpleCore(), car(a0_right=1.0)
    run(core, plant, weave, 60.0, 0.1)
    again = SimpleCore()
    assert again.load(core.state())
    assert again.ways[1].resistance == core.ways[1].resistance and again.curves[-1].k == core.kept_steering[-1].k
    bad = core.state()
    bad['steering']['forward']['seen'][3] = float('nan')
    assert not SimpleCore().load(bad) and not SimpleCore().load({'version': 9}) and not SimpleCore().load(None)
    assert len(core.state()['steering']['reverse']['taught']) == BINS
    short = core.state()
    short['steering']['forward']['seen'] = short['steering']['forward']['seen'][:9]
    assert not SimpleCore().load(short)


# -- without odometry --------------------------------------------------------------------------

def test_without_odometry_the_person_drives():
    """The throttle follows the request (none at none, what kept it rolling at the least, the most at
    the full request), the steering comes from the curves, and nothing that was learned is touched."""
    core, plant = SimpleCore(), car()
    t, _, _ = run(core, plant, (0.4, 0.4 * 0.5), 6.0, 0.1)
    learned = (core.ways[1].b, core.ways[1].resistance, core.ways[1].breakaway, list(core.curves[1].mean))
    rolling = core.ways[1].resistance
    outs = []
    for asked in (0.0, 0.05, 0.25, 0.5, 9.0, -0.25):
        for _ in range(12):
            t += 0.1
            out = core.blind(t, asked, 0.0, full=0.5)
        outs.append(out.drive)
    assert outs[0] == 0.0 and core.mode == 'blind'
    assert outs[1] == pytest.approx(rolling + (0.6 - rolling) * 0.1, abs=0.01)
    assert outs[2] == pytest.approx(rolling + (0.6 - rolling) * 0.5, abs=0.01)
    assert outs[3] == pytest.approx(0.6) and outs[4] == pytest.approx(0.6)       # the ceiling, never more
    assert outs[5] < 0.0                                                          # backing: it never rolled that way,
    assert abs(outs[5]) == pytest.approx(0.6 * 0.5, abs=0.01)                     # so from nothing up
    for _ in range(12):
        t += 0.1
        out = core.blind(t, 0.3, 0.3 * 9.0, full=0.5)
    assert out.steer == pytest.approx(core.curves[1].steer_for(9.0), abs=0.01)    # all the steering there is
    assert (core.ways[1].b, core.ways[1].resistance, core.ways[1].breakaway, list(core.curves[1].mean)) == learned


def test_odometry_that_comes_back_is_driven_on_again():
    core, plant = SimpleCore(), car()
    t, _, _ = run(core, plant, (0.4, 0.0), 5.0, 0.1)
    for _ in range(20):                                               # two seconds without: by hand, the car rolls on
        t += 0.1
        out = core.blind(t, 0.4, 0.0, full=0.5)
        for _ in range(5):
            plant.step(out.steer, out.drive, 0.02)
    t, v, outs = run(core, plant, (0.4, 0.0), 6.0, t + 0.1)
    assert core.mode == 'drive' and mean(v[-20:]) == pytest.approx(0.4, abs=0.04)


def test_without_odometry_the_steering_still_moves():
    """Odometry that jumps hands over to the person within the same sample: the steering must go on
    at the servo's pace (it stood still: the step between samples was read as none)."""
    core, plant = SimpleCore(), car()
    t, _, _ = run(core, plant, (0.4, 0.0), 5.0, 0.1)
    x, y, psi = plant.observe()
    for i in range(8):
        out = core.step(t, x + 0.3 * ((i + 1) % 2), y, psi, 0.4, 0.4 * 9.0)
        t += 0.1
    assert core.mode == 'blind' and out.steer > 0.5
