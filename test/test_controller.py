"""The controller against the numerical car (plant.py): what it must do, whatever is inside."""
import math

import pytest

import csv
import gzip
import os
import random

from ackermann_adaptive_controller.controller import BINS, Curve, Settings, Controller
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
    core, plant = Controller(), car(odom_latency=0.1, stamped=True)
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
    assert Controller().load(core.state())                            # half known, and it saves and loads


# -- throttle ------------------------------------------------------------------------------

@pytest.mark.parametrize('latency', [0.0, 0.1])
def test_it_holds_the_speed_asked_both_ways_from_its_first_drive(latency):
    """No training lap: the resistance is found within the first seconds of rolling."""
    core, plant = Controller(), car(odom_latency=latency, stamped=bool(latency))
    t = 0.1
    for asked in (0.4, -0.35, 0.25, 0.5):
        t, v, outs = run(core, plant, (asked, 0.0), 8.0, t)
        assert mean(v[-30:]) == pytest.approx(asked, abs=0.03)
        assert max(v[-30:]) - min(v[-30:]) < 0.05                     # steady, not hunting
        assert all(o.drive != 0.0 for o in outs[-30:])                # and not by switching the throttle
        t, _, _ = run(core, plant, (0.0, 0.0), 2.0, t)


def test_it_learns_what_the_car_takes_to_roll_and_to_start():
    core, plant = Controller(), car(odom_latency=0.1, stamped=True)    # the odometry as late as the robot's
    stop_go(core, plant, 0.1, (0.3, 0.5, -0.3, 0.4, 0.25, 0.5, -0.4, 0.35))
    for way in core.ways.values():
        assert way.resistance == pytest.approx(0.9 / 4.5, abs=0.04)   # the car's 0.9 m/s^2 of friction on 4.5 a unit
        assert way.breakaway == pytest.approx(1.3 / 4.5, abs=0.06)    # and its 1.3 m/s^2 to break away


@pytest.mark.parametrize('prior', [10.0, 2.5])
def test_how_strongly_the_car_answers_is_learned_from_speeding_up_and_slowing_down(prior):
    """Two minutes of changing speed, the odometry 0.1 s late as on the robot (the delay setting
    counts it in). From a guess twice too high or half too low."""
    core, plant = Controller(Settings(b=prior)), car(odom_latency=0.1, stamped=True)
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
    core, plant = Controller(), car(static=static, odom_latency=0.09, stamped=True)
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
    core, plant = Controller(), car()
    t, _, _ = run(core, plant, (0.4, 0.0), 8.0, 0.1)
    plant.kinetic = 1.8
    t, v, _ = run(core, plant, (0.4, 0.0), 4.0, t)
    assert min(v) > 0.05                                              # it did not stop on the edge
    assert mean(v[-15:]) == pytest.approx(0.4, abs=0.04)
    assert core.ways[1].resistance == pytest.approx(1.8 / 4.5, abs=0.06)


def test_a_change_of_direction_comes_to_rest_first():
    core, plant = Controller(), car()
    t, _, _ = run(core, plant, (0.4, 0.0), 6.0, 0.1)
    t, v, outs = run(core, plant, (-0.35, 0.0), 6.0, t)
    assert all(o.drive >= 0.0 or s < 0.15 for o, s in zip(outs, v))   # no reverse throttle while really rolling forward
    stood = next(i for i, s in enumerate(v) if s < 0.15)
    pushed = next(i for i, o in enumerate(outs) if o.drive < 0.0)
    assert pushed - stood <= 2                                        # and no waiting once it stands (0.1 s steps)
    assert mean(v[-20:]) == pytest.approx(-0.35, abs=0.03)


def test_taking_the_request_back_slows_the_car_without_switching_the_throttle_off():
    """2026-11-15: a net under the throttle compared the speed with the request of the instant, and
    cut the throttle every time the slider came down. (The net is gone: above the speed asked the
    throttle goes to zero by itself.)"""
    core, plant = Controller(), car()
    t, _, _ = run(core, plant, (0.5, 0.0), 6.0, 0.1)
    t, v, outs = run(core, plant, (0.15, 0.0), 4.0, t)
    assert all(o.drive > 0.0 for o in outs)
    assert mean(v[-10:]) == pytest.approx(0.15, abs=0.03)


def test_a_held_car_gets_more_throttle_up_to_the_ceiling_then_is_let_go_and_tried_again():
    """Held against something, a motor pulls its stall current for as long as it is asked: a second
    and a half at the most it is given, then off for two, then again from below."""
    core, plant = Controller(Settings(max_throttle=0.5)), car(static=99.0)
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


def test_a_limit_on_the_throttle_is_kept_to_but_never_under_what_starting_takes():
    """Whoever watches the battery hands the core a limit. It keeps to it; at zero it sends none; and
    a limit under what starting takes is taken as that, because less only makes the car stand and hum
    (2026-11-15: left with 0.11 where rolling took 0.25)."""
    core, plant = Controller(), car()
    t, _, _ = run(core, plant, (0.4, 0.0), 6.0, 0.1)
    easy = plant.kinetic
    plant.kinetic = 3.0                                               # climbing something: far more throttle
    core.limit = 0.4
    t, _, outs = run(core, plant, (0.4, 0.0), 3.0, t)
    assert max(o.drive for o in outs) == pytest.approx(0.4)
    core.limit = 0.0
    t, _, outs = run(core, plant, (0.4, 0.0), 1.0, t)
    assert all(o.drive == 0.0 for o in outs) and core.mode == 'coast'
    plant.kinetic, core.limit = easy, 0.05
    t, v, outs = run(core, plant, (0.3, 0.0), 6.0, t)
    assert max(o.drive for o in outs) <= core.ways[1].breakaway + 0.05 + 1e-9
    assert mean(v[-15:]) == pytest.approx(0.3, abs=0.04)              # and with that it drives
    core.limit = 1.0
    assert core.most() == 0.6                                         # no limit: the ceiling


def test_bad_inputs_and_gaps_stop_it():
    core, plant = Controller(), car()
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
    core, plant = Controller(), car(odom_latency=0.1, stamped=True, delay=extra)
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
    core, before = Controller(), None
    for t, v, w, steer, drive in real_drive():
        core.watch(t, v, w, steer, drive)
        if before is None and t >= 418.0:
            before = (core.ways[1].b, core.delay, core.curves[1].at(0.0))
    assert 6.0 < before[0] < 20.0 and before[1] == pytest.approx(0.1, abs=0.06)       # learned on the clean part
    assert core.ways[1].b == pytest.approx(before[0], rel=0.5)                        # and still there after
    assert core.delay == pytest.approx(0.1, abs=0.08)
    assert abs(core.curves[1].at(0.0)) < 0.25 and abs(before[2]) < 0.25               # straight ahead is straight


def learned_car():
    core, plant = Controller(), car(odom_latency=0.1, stamped=True)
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
    import ackermann_adaptive_controller.controller as controller
    monkeypatch.setattr(controller, 'JOLT', 1e9)
    monkeypatch.setattr(controller, 'SPIN', 1e9)
    core = Controller()
    for t, v, w, steer, drive in real_drive():
        core.watch(t, v, w, steer, drive)
    saved = core.state()
    assert 6.0 < saved['throttle']['forward']['b'] < 20.0 and saved['delay'] == pytest.approx(0.1, abs=0.08)


def test_odometry_that_jumps_is_not_driven_on_nor_learned_from_until_it_is_quiet():
    """While it jumps the core does not drive (it says so, and sends nothing); what was learned stays
    as it was; a second after the last jump the odometry is believed again."""
    core, plant = Controller(), car()
    t, _, _ = run(core, plant, (0.4, 0.0), 5.0, 0.1)
    learned = (core.ways[1].b, core.ways[1].resistance)
    x, y, psi = plant.observe()
    for i in range(6):                                                # the pose jumps 30 cm back and forth
        out = core.step(t, x + 0.3 * ((i + 1) % 2), y, psi, 0.4, 0.0)
        t += 0.1
    assert not core.following and out.drive == 0.0 and (core.ways[1].b, core.ways[1].resistance) == learned
    t += 0.1
    for _ in range(8):                                                # quiet again, but not yet for long
        core.step(t, x, y, psi, 0.4, 0.0)
        t += 0.1
        assert not core.following
    for _ in range(6):
        core.step(t, x, y, psi, 0.4, 0.0)
        t += 0.1
    assert core.following and (core.ways[1].b, core.ways[1].resistance) == learned


def test_a_car_moved_by_hand_teaches_the_steering_nothing():
    core = Controller()
    for i in range(200):                                              # carried in a curve, the throttle off
        core.watch(i / 15.0, 0.8, -0.8, 0.0, 0.0)
    assert sum(core.curves[1].n) == 0.0


# -- steering ------------------------------------------------------------------------------

def test_the_curve_is_learned_per_side_and_per_direction_and_its_ends_are_the_locks():
    """A car that turns less to the right, and less again backing up."""
    core, plant = Controller(), car(a0_right=1.0, rev_gain_scale=0.8)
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
    core, plant = Controller(), car(a0_right=1.0)
    plant.a1, plant.a2 = 0.04, 0.0                                    # and not quite straight at zero
    t, _, _ = run(core, plant, weave, 160.0, 0.1)
    for curvature in (0.6, -0.6, 0.0, 1.0):
        t, _, _ = run(core, plant, (0.4, 0.4 * curvature), 6.0, t)
        gain = plant.a0 if plant.qs >= 0 else plant.a0_right
        assert gain * plant.qs + plant.a1 == pytest.approx(curvature, abs=0.1)


def test_more_than_the_car_has_is_full_lock():
    core, plant = Controller(), car()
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
    core, plant = Controller(), car(a0_right=1.0)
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
    core, plant = Controller(), car()
    t, _, _ = run(core, plant, weave, 120.0, 0.1)
    assert core.kept_steering[1].at(1.0) == pytest.approx(1.3, rel=0.12)
    plant.a0 *= 0.67
    core.events = []
    t, _, _ = run(core, plant, weave, 320.0, t)                       # five minutes, half of them backing
    assert not any(what == 'steering' for what, _ in core.events)     # never taken for an error
    assert core.curves[1].at(1.0) == pytest.approx(0.87, rel=0.12)
    assert core.kept_steering[1].at(1.0) == pytest.approx(0.87, rel=0.15)


def test_what_it_learned_survives_a_restart_and_a_damaged_file_does_not_load():
    core, plant = Controller(), car(a0_right=1.0)
    run(core, plant, weave, 60.0, 0.1)
    again = Controller()
    assert again.load(core.state())
    assert again.ways[1].resistance == core.ways[1].resistance and again.curves[-1].k == core.kept_steering[-1].k
    bad = core.state()
    bad['steering']['forward']['seen'][3] = float('nan')
    assert not Controller().load(bad) and not Controller().load({'version': 9}) and not Controller().load(None)
    assert len(core.state()['steering']['reverse']['taught']) == BINS
    short = core.state()
    short['steering']['forward']['seen'] = short['steering']['forward']['seen'][:9]
    assert not Controller().load(short)


# -- without odometry --------------------------------------------------------------------------


def test_odometry_that_comes_back_is_driven_on_again():
    """A gap: the core says it is not following and sends nothing; the car, driven by hand meanwhile
    or not, is picked up again as it is when the odometry is back."""
    core, plant = Controller(), car()
    t, _, _ = run(core, plant, (0.4, 0.0), 5.0, 0.1)
    assert core.following
    for _ in range(100):                                              # two seconds without: someone else drives
        plant.step(0.0, 0.3, 0.02)
    out = core.step(t + 2.0, *plant.observe(), 0.4, 0.0)
    assert not core.following and out.drive == 0.0
    t, v, outs = run(core, plant, (0.4, 0.0), 6.0, t + 2.1)
    assert core.following and core.mode == 'drive' and mean(v[-20:]) == pytest.approx(0.4, abs=0.04)


def test_a_stuck_car_whose_odometry_creeps_can_still_be_backed_out():
    """2026-11-15: nose-down in a hole, not moving, the odometry read 0.05-0.11 m/s forward; asked to
    back out, the car was given no throttle for as long as it was asked."""
    core, plant = Controller(), car()
    t, _, _ = run(core, plant, (0.4, 0.0), 5.0, 0.1)
    x, y, psi = plant.observe()
    drives = []
    for i in range(30):                                               # three seconds: the pose creeps on at 0.08 m/s
        t += 0.1
        x += 0.008
        drives.append(core.step(t, x, y, psi, -0.4, 0.0).drive)
    assert min(drives) < -0.1                                         # it pushes backward
    assert next(i for i, d in enumerate(drives) if d < 0.0) <= 12     # within about a second


@pytest.mark.parametrize('latency', [0.1, 0.4])
def test_a_start_seen_late_does_not_run_the_throttle_up_meanwhile(latency):
    """The poses half a second late, as on a loaded Pi (2026-11-17: the throttle rose for 0.7 s, to
    twice what frees the car, and it left at 1 m/s for 0.2 asked). The rise past what last freed the
    car waits for each step to show, so the throttle at the moment it moves is near what frees it,
    and what is remembered of that does not creep up from start to start."""
    core, plant = Controller(), car(static=2.0, odom_latency=latency, stamped=True)
    core.age = latency
    t = stop_go(core, plant, 0.1, (0.3, -0.3, 0.3, -0.3))
    frees = 2.0 / 4.5                                      # what breaks this car away
    for asked in (0.2, -0.2, 0.2, -0.2, 0.2):
        t, v, outs = run(core, plant, (asked, 0.0), 4.0, t)
        assert max(abs(o.drive) for o in outs) < frees + 0.10, (asked, max(abs(o.drive) for o in outs))
        t, _, _ = run(core, plant, (0.0, 0.0), 2.0, t)
    for way in core.ways.values():
        assert way.breakaway < frees + 0.08


def test_stall_throttle_caps_locked_rotor_and_opens_when_rolling():
    c = Controller(Settings(max_throttle=0.55, stall_throttle=0.38))
    c.v = 0.0
    assert c.most() == pytest.approx(0.38)
    c.v = -0.05
    assert c.most() == pytest.approx(0.38)
    c.v = 0.11
    assert c.most() == pytest.approx(0.465)
    c.v = -0.20
    assert c.most() == pytest.approx(0.55)
    c.limit = 0.0
    assert c.most() == 0.0


def test_restarting_on_a_hill_starts_from_high_resistance_not_flat_breakaway():
    c = Controller(Settings(max_throttle=0.85, stall_throttle=0.0))
    way = c.ways[-1]
    way.breakaway = 0.16
    way.resistance = 0.34
    c.start_t = 10.0
    u0 = c._rise(10.0, way)
    assert u0 == pytest.approx(0.8 * 0.34)
    u1 = c._rise(10.3, way)
    assert u1 >= 0.34


def test_start_step_scales_with_learned_motor_gain_and_latency():
    # Heavy/geared motor (low b) takes larger steps than a hot motor (high b), and lag shrinks steps
    heavy = Controller()
    heavy.ways[1].breakaway, heavy.ways[1].b = 0.20, 5.0
    heavy.delay, heavy.h, heavy.age, heavy.start_t = 0.10, 0.06, 0.04, 1.0
    heavy._rise(1.5, heavy.ways[1])                         # enters held at 0.20
    u_heavy = heavy._rise(1.75, heavy.ways[1])

    hot = Controller()
    hot.ways[1].breakaway, hot.ways[1].b = 0.20, 20.0
    hot.delay, hot.h, hot.age, hot.start_t = 0.10, 0.06, 0.04, 1.0
    hot._rise(1.5, hot.ways[1])
    u_hot = hot._rise(1.75, hot.ways[1])

    laggy = Controller()
    laggy.ways[1].breakaway, laggy.ways[1].b = 0.20, 5.0
    laggy.delay, laggy.h, laggy.age, laggy.start_t = 0.10, 0.06, 0.40, 1.0
    laggy._rise(1.5, laggy.ways[1])
    u_laggy = laggy._rise(2.15, laggy.ways[1])

    assert (u_heavy - 0.20) > 2.0 * (u_hot - 0.20)
    assert (u_heavy - 0.20) > 2.0 * (u_laggy - 0.20)


def test_launch_adapts_rolling_resistance_immediately_to_harder_or_easier_terrain():
    core, plant = Controller(Settings(max_throttle=0.85)), car(odom_latency=0.09, stamped=True)
    # Learn smooth indoor floor first
    t, _, _ = run(core, plant, (0.4, 0.0), 6.0, 0.1)
    t, _, _ = run(core, plant, (0.0, 0.0), 2.0, t)
    indoor_res = core.ways[1].resistance
    # Move onto thick grass / hill (3x friction) and start from rest: must adapt on the first launch
    plant.static, plant.kinetic = 3.0, 2.7
    t, v, outs = run(core, plant, (0.4, 0.0), 5.0, t)
    assert core.ways[1].resistance > indoor_res + 0.25
    assert mean(v[-15:]) == pytest.approx(0.4, abs=0.05)
    # Return to smooth floor: launch resistance must drop immediately without running away
    t, _, _ = run(core, plant, (0.0, 0.0), 2.0, t)
    plant.static, plant.kinetic = 1.3, 0.9
    t, v, _ = run(core, plant, (0.35, 0.0), 5.0, t)
    assert max(v) < 0.70 and mean(v[-15:]) == pytest.approx(0.35, abs=0.04)


def test_tire_sway_on_grass_does_not_wipe_resistance_or_block_breakaway():
    core, plant = Controller(Settings(max_throttle=0.95, observer=3.5, close_in=0.45)), car(
        b0=6.0, static=3.5, kinetic=3.2, sway=0.010, odom_latency=0.08, stamped=True)
    core.age = 0.08
    core.ways[1].resistance, core.ways[1].breakaway, core.ways[1].b = 0.55, 0.45, 6.0
    t = 0.1
    for _ in range(3):
        t, v, _ = run(core, plant, (0.35, 0.0), 4.0, t)
        assert core.ways[1].resistance >= 0.45
        assert max(v) > 0.20
        t, _, _ = run(core, plant, (0.0, 0.0), 1.5, t)
