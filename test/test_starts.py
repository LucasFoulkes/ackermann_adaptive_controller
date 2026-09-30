"""Starts the way a person drives: press until it gives, never press on once it
gives, let off when it will not give, believe what it sees when it keeps
seeing it, and learn from one runaway launch.

The damaged profile is the robot's own of 2026-09-29 (a day on bad odometry):
acceleration per wire 2.28 instead of 9.1, throttle delay 0.65 s instead of
0.05. With it every start lunged: the throttle climbed to 0.93-1.00 for
0.3-0.4 s after the odometry had already seen the car roll, 0.9-1.4 m/s
against a 0.4 request, and the lunges taught it nothing."""
import pytest

from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.policy import Policy, STALL_BACKOFF_T
from plant import RobotPlant, drive, settle_sense
from test_throttle import stop_go, trace


def learned_on_the_floor(policy=None, b0=4.5):
    """The plant with the full-wire gain ``b0``; breaking free and rolling at
    the same wire as RobotPlant's (about 0.29 and 0.2)."""
    core, plant = AdaptiveCore(policy), RobotPlant(b=(b0, 0.0, -0.35))
    plant.static, plant.kinetic = 1.3 * b0 / 4.5, 0.9 * b0 / 4.5
    plant.odom_latency, plant.stamped = 0.09, True
    t = settle_sense(core, plant)
    t = stop_go(core, plant, t, (0.3, 0.5, -0.3, 0.4))
    return core, plant, t


def test_a_damaged_profile_overshoots_once_and_learns_from_it():
    """The robot's damage: b a quarter of the truth (2.28 for 9.1), the ground
    half again too high (0.31 for 0.20), the delay 0.65 s -- on a car as strong
    as the robot learned it was (9.1 m/s^2 per wire; RobotPlant's 4.5 is an
    older fit, and on it the same damage does not lunge).

    The first start still runs past the request: the odometry shows motion
    about 0.4 s after the wheels turn, and a strong car under a push just
    over its breakaway is fast by then (1.21 m/s before these changes: the
    throttle then climbed on to 1.0). It lifts off within three readings, and
    that one launch teaches it: every later start holds the request."""
    core, plant, t = learned_on_the_floor(b0=9.1)
    core.b[1.0], core._glag = plant.b0 / 4.0, 0.65
    core._g[1.0] *= 1.5
    peaks = []
    for _ in range(3):
        t, v, _ = trace(core, plant, (0.4, 0.0), 5.0, t)
        peaks.append(max(v))
        t, _, _ = trace(core, plant, (0.0, 0.0), 3.0, t)
    assert peaks[0] < 1.0, peaks
    assert max(peaks[1:]) < 0.4 * 1.3 + 0.1, peaks
    assert core.b[1.0] >= plant.b0 / 2.0 and core._glag <= 0.15


def test_a_start_never_sits_on_the_ceiling():
    """Held (a wall, no drive): it pushes up to its ceiling, lets off, and
    tries again from below -- never full wire for long, and it says stalled."""
    core, plant = AdaptiveCore(Policy(launch_effort_limit=1.0)), RobotPlant()
    plant.static = 100.0
    t = settle_sense(core, plant)
    drives, stalled = [], []
    for _ in range(100):
        out, t = drive(core, plant, lambda s: (0.4, 0.0), 0.1, t0=t)
        drives.append(out.drive)
        stalled.append(out.stalled)
    assert max(drives) == pytest.approx(1.0)                       # it did search to the ceiling
    run, longest = 0, 0
    for u in drives:
        run = run + 1 if u > 0.99 else 0
        longest = max(longest, run)
    assert longest * 0.1 <= STALL_BACKOFF_T + 0.2                   # never sat there
    assert 0.0 in drives[drives.index(max(drives)):]                # let off
    assert any(stalled)


def test_when_a_held_car_gives_it_does_not_leave_at_full_push():
    """Held for a while, then free (the 2026-09-29 stalls): the start after the
    let-off comes from below, so the car leaves at its own breakaway."""
    core, plant, t = learned_on_the_floor(Policy(launch_effort_limit=1.0))
    static = plant.static
    plant.static = 100.0
    t, _, _ = trace(core, plant, (0.4, 0.0), 5.0, t)
    plant.static = static
    t, v, _ = trace(core, plant, (0.4, 0.0), 6.0, t)
    assert max(v) < 0.4 * 1.3 + 0.1


def test_a_runaway_launch_takes_back_a_ground_it_raised_from_its_stuck_push():
    """Stuck under a push near the ceiling, then free: the start sets the
    ground from what it pushed, the car runs away -- so it was not the ground,
    and the ground goes back at once."""
    core, plant, t = learned_on_the_floor(Policy(launch_effort_limit=1.0))
    ground = core.ground(1.0)
    static = plant.static
    plant.static = 100.0
    out = None
    for _ in range(80):                        # held until the search pushes 0.8
        out, t = drive(core, plant, lambda s: (0.4, 0.0), 0.1, t0=t)
        if out.drive > 0.8:
            break
    assert out.drive > 0.8
    plant.static = static
    t, v, _ = trace(core, plant, (0.4, 0.0), 1.5, t)            # the launch, and no more
    assert core.n_overspeed >= 1
    assert core.ground(1.0) == pytest.approx(ground, abs=0.05)


def test_one_runaway_launch_teaches_b():
    """No stuck ground to blame: the car is stronger than b says. b takes its
    largest step at once, and only once per launch."""
    core = AdaptiveCore()
    core.b[1.0] = 2.28
    core._launch_overshoot(1.0)
    assert core.b[1.0] == pytest.approx(4.56)
    core._launch_overshoot(1.0)
    assert core.b[1.0] == pytest.approx(4.56)
