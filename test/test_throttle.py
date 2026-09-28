"""Throttle, closed loop against the numerical plant: the hold curves are
learned per direction from steady driving, starts ride the breakaway,
reversals stop first, hills are carried by the climb term, and nothing but
the car's own steady driving teaches the curves."""
import math

import pytest

from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.policy import NEUTRAL_DWELL, Policy
from plant import RobotPlant, drive, ramp, settle_sense


def truth(plant, v, direction=1.0):
    """|wire| that holds |v| on flat ground in this RobotPlant."""
    gain = plant.b0 * (plant.rev_drive_scale if direction < 0 else 1.0)
    return (plant.kinetic - plant.b2 * v * v) / gain + plant.deadband


def trace(core, plant, cmd, seconds, t):
    """Run ``cmd`` (a constant pair or s -> pair); return (t, speeds, outputs)."""
    fn = cmd if callable(cmd) else (lambda s: cmd)
    speeds, outs = [], []
    t0 = t
    for _ in range(int(round(seconds / 0.1))):
        out, t = drive(core, plant, lambda s: fn(s + (t - t0)), 0.1, t0=t)
        speeds.append(plant.v)
        outs.append(out)
    return t, speeds, outs


def stop_go(core, plant, t, speeds, on=8.0, off=3.0):
    for v in speeds:
        t, _, _ = trace(core, plant, (v, 0.0), on, t)
        t, _, _ = trace(core, plant, (0.0, 0.0), off, t)
    return t


def mean(xs):
    return sum(xs) / len(xs)


def moving_stops(speeds, direction):
    """How often the car came to rest again after its first motion."""
    started, stops, moving = False, 0, False
    for v in speeds:
        if v * direction > 0.05:
            started = moving = True
        elif started and moving and abs(v) < 0.02:
            stops, moving = stops + 1, False
    return stops


def test_a_fresh_controller_launches_and_cruises_on_its_priors():
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    t, v, _ = trace(core, plant, (0.35, 0.0), 20.0, t)
    assert max(v) < 0.6                                   # no runaway on a prior
    assert moving_stops(v, 1.0) == 0                      # no stop-go
    assert mean(v[-50:]) == pytest.approx(0.35, abs=0.04)


def test_the_ground_is_learned_both_ways_and_it_tracks():
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    t = stop_go(core, plant, t, (0.3, 0.5, -0.3, 0.4, -0.45, 0.6, -0.35, 0.35))
    for d, v in ((1.0, 0.4), (-1.0, 0.35)):
        assert core.hold_wire(d, v) == pytest.approx(truth(plant, v, d), rel=0.15)
    for cmd in (0.35, -0.3):
        t, v, _ = trace(core, plant, (cmd, 0.0), 12.0, t)
        assert mean(v[-50:]) == pytest.approx(cmd, abs=0.03)
        assert max(v[-50:]) - min(v[-50:]) < 0.06
        t, _, _ = trace(core, plant, (0.0, 0.0), 3.0, t)


@pytest.mark.parametrize('scale', [2.0, 0.6])
def test_reverse_is_learned_from_reverse_driving_whatever_its_strength(scale):
    """Reverse twice (or 0.6x) as strong as forward, odometry 0.3 s late,
    trained forward only: backups neither lunge nor stall, and reverse
    learns its own curve."""
    core, plant = AdaptiveCore(), RobotPlant()
    plant.rev_drive_scale, plant.odom_latency, plant.stamped = scale, 0.3, True
    t = settle_sense(core, plant)
    t = stop_go(core, plant, t, (0.3, 0.5, 0.4, 0.35))
    peaks, stops = [], []
    for _ in range(6):
        t, v, _ = trace(core, plant, (-0.3, 0.0), 5.0, t)
        peaks.append(-min(v))
        stops.append(moving_stops(v, -1.0))
        t, _, _ = trace(core, plant, (0.0, 0.0), 2.0, t)
    assert peaks[0] < 0.8                                 # the unlearned first backup: no runaway
    # Reverse b starts at the prior (4x the plant's weak reverse here) and
    # moves a step per ~6 s of pushed rolling: learned by the fourth backup.
    assert max(peaks[3:]) < 0.3 * 1.3 + 0.1               # learned: no lunge
    assert sum(stops[3:]) == 0                            # no stop-go
    assert core.hold_wire(-1.0, 0.3) == pytest.approx(truth(plant, 0.3, -1.0), rel=0.2)


def test_a_long_reverse_rolls_on():
    core, plant = AdaptiveCore(), RobotPlant()
    plant.rev_drive_scale = 1.5
    t = settle_sense(core, plant)
    t = stop_go(core, plant, t, (0.3, 0.5))
    t, v, _ = trace(core, plant, (-0.32, 0.0), 25.0, t)
    assert moving_stops(v, -1.0) == 0
    assert mean(v[-50:]) == pytest.approx(-0.32, abs=0.03)


def test_being_pushed_by_hand_teaches_nothing():
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    t = stop_go(core, plant, t, (0.3, 0.5, -0.3))
    learned = lambda: (dict(core._g), dict(core.b), dict(core._k), core._glag)
    before = learned()
    for _ in range(80):                                   # carried at 0.4 m/s, wire off
        plant.v, plant.kinetic_backup = 0.4, plant.kinetic
        plant.kinetic = 0.0
        _, t = drive(core, plant, lambda s: (0.0, 0.0), 0.1, t0=t)
        plant.kinetic = plant.kinetic_backup
    assert learned() == before


def test_it_stops_and_pauses_at_neutral_before_reversing():
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    t = stop_go(core, plant, t, (0.4,))
    t, _, _ = trace(core, plant, (0.4, 0.0), 5.0, t)
    modes, v, drives = [], [], []
    for _ in range(140):
        out, t = drive(core, plant, lambda s: (-0.3, 0.0), 0.1, t0=t)
        modes.append(core.mode), v.append(plant.v), drives.append(out.drive)
    first_rev = next(i for i, m in enumerate(modes) if m in ('start', 'drive'))
    assert 'brake' in modes[:first_rev] and 'neutral' in modes[:first_rev]
    assert all(s > -0.05 for s in v[:first_rev])          # no reverse push before the pause
    neutral = [i for i in range(first_rev) if modes[i] == 'neutral']
    assert len(neutral) * 0.1 >= NEUTRAL_DWELL - 0.11
    assert mean(v[-20:]) == pytest.approx(-0.3, abs=0.05)


@pytest.mark.parametrize('deg', [8.0, pytest.param(-8.0, marks=pytest.mark.xfail(strict=True, reason=(
    'known limit: the grade is filtered (0.3 s) and the loop is slow, so going down an 8 deg '
    'ramp entered over 0.5 m overshoots to ~1 m/s (no stall, no runaway)')))])
def test_holds_speed_over_a_ramp_and_the_hill_is_not_learned_as_the_floor(deg):
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    t = stop_go(core, plant, t, (0.3, 0.45, 0.35))
    flat = core.hold_wire(1.0, 0.35)
    plant.ramp = ramp(plant.x + 1.0, 3.0, deg)
    t, v, _ = trace(core, plant, (0.35, 0.0), 16.0, t)
    assert min(v[30:]) > 0.02 and max(v) < 0.6            # carried over the hill: no stall, no runaway
    plant.ramp = None
    t, v, _ = trace(core, plant, (0.35, 0.0), 10.0, t)
    assert core.hold_wire(1.0, 0.35) == pytest.approx(flat, abs=0.04)
    assert mean(v[-30:]) == pytest.approx(0.35, abs=0.04)


def test_the_overspeed_net_takes_propulsion_off():
    """A ground far too hard (a damaged profile): the car is stopped from
    running away."""
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    t = stop_go(core, plant, t, (0.3,))
    core._g[1.0], core._ground_P[1.0] = 0.8, 0.02 ** 2
    t, v, outs = trace(core, plant, (0.3, 0.0), 8.0, t)
    assert core.n_overspeed >= 1
    assert max(v) < 1.3


def test_a_start_that_never_moves_teaches_no_ground():
    """Stuck (a wall, a wheel in a hole): the start searches up to its
    ceiling, but only for itself. Nothing rolled, so neither direction's
    ground moves and nothing of the search is saved -- saved, it made the
    next session's starts push that hard at once (2026-09-26)."""
    core, plant = AdaptiveCore(Policy(launch_effort_limit=0.85)), RobotPlant()
    plant.static = 100.0
    t = settle_sense(core, plant)
    before = core.state()['ground']
    t, v, outs = trace(core, plant, (0.4, 0.0), 6.0, t)
    assert max(abs(x) for x in v) < 0.01
    assert max(o.drive for o in outs) == pytest.approx(0.85)    # it searched to the ceiling
    assert core.state()['ground'] == before


@pytest.mark.parametrize('static', [1.3, 2.0])
def test_starts_do_not_lunge_when_breakaway_takes_far_more_than_rolling(static):
    """The robot breaks away at about twice the wire it rolls on (2026-09-26:
    0.4-0.6 to start, about 0.2 to roll) and its odometry is 0.09 s late.
    A start that had to push harder must not carry that push into rolling:
    once learned, no start runs past the request (as the reverse test's no-lunge)."""
    core, plant = AdaptiveCore(), RobotPlant()
    plant.static, plant.odom_latency, plant.stamped = static, 0.09, True
    t = settle_sense(core, plant)
    peaks = []
    for _ in range(5):
        for request in (0.4, -0.38):
            t, v, _ = trace(core, plant, (request, 0.0), 5.0, t)
            peaks.append((request, max(v) if request > 0 else -min(v)))
            t, _, _ = trace(core, plant, (0.0, 0.0), 3.0, t)
    late = [p/abs(r) for r, p in peaks[4:]]              # after two starts each way
    assert max(late) < 1.3 + 0.1/0.38, peaks
