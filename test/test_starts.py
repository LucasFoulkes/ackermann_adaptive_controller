"""Starts the way a person drives: press until it gives, never press on once it
gives, let off when it will not give, believe what it sees when it keeps
seeing it, and take back from one runaway launch only what it proves.

The damaged profile is the robot's own of 2026-09-29 (a day on bad odometry):
acceleration per wire 2.28 instead of 9.1, throttle delay 0.65 s instead of
0.05. With it every start lunged: the throttle climbed to 0.93-1.00 for
0.3-0.4 s after the odometry had already seen the car roll, 0.9-1.4 m/s
against a 0.4 request, and the lunges taught it nothing."""
import pytest

from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.policy import Policy, STALL_BACKOFF_T
from plant import RobotPlant, drive, settle_sense
from test_throttle import stop_go, trace, truth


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
    its guess, seeing the launch, relearns the delay and the ground in it;
    later starts stay near the request. b itself stays low here: steady
    driving barely tells its candidates apart, and one launch cannot tell b
    from the ground and the delay (test_a_launch_seen_late_does_not_teach_b)."""
    core, plant, t = learned_on_the_floor(b0=9.1)
    core.b[1.0], core._glag = plant.b0 / 4.0, 0.65
    core._g[1.0] *= 1.5
    peaks = []
    for _ in range(3):
        t, v, _ = trace(core, plant, (0.4, 0.0), 5.0, t)
        peaks.append(max(v))
        t, _, _ = trace(core, plant, (0.0, 0.0), 3.0, t)
    assert peaks[0] < 1.0, peaks
    assert max(peaks[1:]) < 0.7, peaks                          # the robot's lunges: 0.9-1.4
    assert core._glag <= 0.15


def test_the_breakaway_is_learned_as_breakaway_not_as_ground():
    """drive17 (2026-10-01): the robot's breakaway ratio had sunk to its floor (1.07 forward, 1.00
    reverse) where the car broke free at ~0.30 wire and rolled on ~0.20 (~1.5). Every start began
    at 0.13-0.17 and searched up for ~1.2 s. A start that had to search first raised the ground to
    its push, so k's own check then read 'moved on its first push' and lowered k 3%: each start
    raised the ground (which rolling took back down) and lowered k. Started from the robot's 1.0,
    starts bring k back up to what breaking free takes here (~1.6 over the ground this car's
    rolling teaches) and most of them roll within ~0.5 s. One in about three still searches: each
    quick start lowers k 3% to check it is still needed (a car on easier ground must not lunge)."""
    core, plant, t = learned_on_the_floor()
    core._k[1.0] = 1.0
    waits, peaks = [], []
    for _ in range(14):
        t, v, _ = trace(core, plant, (0.4, 0.0), 6.0, t)
        waits.append(next(i for i, s in enumerate(v) if s > 0.05) * 0.1)
        peaks.append(max(v))
        t, _, _ = trace(core, plant, (0.0, 0.0), 3.0, t)
    assert core._k[1.0] > 1.4, core._k[1.0]
    assert core.ground(1.0) == pytest.approx(truth(plant, 0.4), abs=0.05)
    assert sorted(waits[-6:])[3] < 0.65, waits               # the robot: ~1.3 s, every start
    assert max(peaks) < 0.5, peaks                           # and no lunges for it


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
    let-off comes from below, so the car leaves at its own breakaway. (Held 5 s, the
    release falls in the let-off; for a release anywhere in the search see
    test_a_held_car_that_gives_is_not_pushed_on_once_it_is_seen_moving.)"""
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


def test_a_launch_seen_late_does_not_teach_b():
    """A fresh profile (priors) on the robot's strong car (2026-09-30): the
    first start runs past the request because the odometry shows motion late,
    not because the car is stronger than b says -- the prior 12 m/s^2 per
    wire already thinks it stronger than it is (9.1). Doubling b for it
    (12 -> 24) made every later push look held back, and the ground climbed
    0.20 -> 0.43."""
    core, plant = AdaptiveCore(), RobotPlant(b=(9.1, 0.0, -0.35))
    plant.static, plant.kinetic = 1.3 * 9.1 / 4.5, 0.9 * 9.1 / 4.5
    plant.odom_latency, plant.stamped = 0.4, True           # seen late: the plant's way to the robot's log
    t = settle_sense(core, plant)
    prior = core.b[1.0]
    t, v, _ = trace(core, plant, (0.3, 0.0), 5.0, t)
    assert core.n_overspeed >= 1, max(v)                        # the case: a first start that ran away
    assert core.b[1.0] <= prior
    assert not any('launch ran away' in what for _, what in core.events if 'acceleration' in _)



@pytest.mark.parametrize('way', (1.0, -1.0))
def test_a_car_stopped_under_a_light_push_is_started_again(way):
    """drive9 (2026-09-30): MPPI asked 0.14-0.20 m/s; the car came to rest
    while the holding wire (~0.16) stayed on, and then stood 7.5 s and 10.7 s:
    its odometry read 0.000 throughout, but 'rolling' came back every half
    second -- the distance moved was measured from where the car rested
    before its last move, not from where it stopped -- so it stayed on the
    holding wire and never pushed a start."""
    core, plant, t = learned_on_the_floor()
    t, _, _ = trace(core, plant, (way * 0.15, 0.0), 5.0, t)
    assert core.rolling
    static = plant.static
    plant.static, plant.v, plant.accel = 100.0, 0.0, 0.0   # held: not a millimetre of motion
    seen_rest, relatched = False, 0
    for _ in range(30):
        t, _, _ = trace(core, plant, (way * 0.15, 0.0), 0.1, t)
        relatched += seen_rest and core.rolling
        seen_rest = seen_rest or not core.rolling
    assert seen_rest and relatched == 0, f'rolling again {relatched} times while held still'
    plant.static = static                      # free again, but at rest: a start is needed
    t, v, _ = trace(core, plant, (way * 0.15, 0.0), 5.0, t)
    assert max(abs(s) for s in v) > 0.05, 'never started again'


def test_a_start_interrupted_by_an_odometry_gap_begins_again_from_below():
    """The start's ramp is timed from when it began: after a gap in the
    odometry (output zero meanwhile) it went straight to its search level --
    0.47 a tick after the gap where it had reached 0.28 before it."""
    core, plant = AdaptiveCore(Policy(launch_effort_limit=1.0)), RobotPlant()
    plant.static = 100.0                       # held: the start keeps searching
    t = settle_sense(core, plant)
    t, _, outs = trace(core, plant, (0.4, 0.0), 0.6, t)
    before = max(o.drive for o in outs)
    for _ in range(10):                        # 1 s without odometry: the node sends zeros
        plant.step(0.0, 0.0, 0.1)
        t += 0.1
    t, _, outs = trace(core, plant, (0.4, 0.0), 0.6, t)       # as long as before it
    assert max(o.drive for o in outs) <= before + 0.02, [round(o.drive, 2) for o in outs]


def test_a_car_that_never_moves_gives_up_until_asked_anew():
    """Lifted or wedged, the start repeated ramp, ceiling, let-off forever
    while the request stayed. After a few such starts it holds propulsion
    off and says stalled -- until the request changes: a stop, or the other
    way, and then it tries again."""
    from ackermann_adaptive_controller.policy import START_GIVE_UP
    core, plant = AdaptiveCore(Policy(launch_effort_limit=1.0)), RobotPlant()
    plant.static = 100.0
    t = settle_sense(core, plant)
    t, _, outs = trace(core, plant, (0.4, 0.0), 40.0, t)
    drives = [o.drive for o in outs]
    ceilings = sum(1 for a, b in zip(drives, drives[1:]) if a > 0.99 and b < 0.99)
    assert ceilings == START_GIVE_UP, ceilings
    assert max(drives[-100:]) == 0.0 and all(o.stalled for o in outs[-100:])
    assert core.mode == 'stuck' and any('giving up' in what for _, what in core.events)
    t, _, outs = trace(core, plant, (0.4, 0.0), 5.0, t)        # the same request: still nothing
    assert max(o.drive for o in outs) == 0.0
    t, _, outs = trace(core, plant, (-0.4, 0.0), 3.0, t)       # the other way: it tries
    assert min(o.drive for o in outs) < -0.1
    t, _, outs = trace(core, plant, (0.0, 0.0), 1.0, t)
    t, _, outs = trace(core, plant, (0.4, 0.0), 3.0, t)        # stopped, then asked again: it tries
    assert max(o.drive for o in outs) > 0.1


def test_a_held_car_that_gives_is_not_pushed_on_once_it_is_seen_moving():
    """Held, then free, at every point of the search: the release (the reviewer's sweep) falls in
    the ramp, at the ceiling or in the let-off. The car is strong (9.1 m/s^2 per wire, the robot):
    released under a push near the ceiling it is at ~1.45 m/s before the odometry can show it moved
    at all (0.09 s late, then a sample), and no controller can take that back. What it can do is
    stop pushing once it sees: before, the search went on rising until a second sample confirmed
    the motion (0.39 -> 0.54, 1.00 held), and the car gained up to 0.98 m/s more after it was first
    seen (2.23 m/s peak, a 0.4 request). Now the push comes down at the first sign of motion: at
    most 0.5 m/s more, what the slew-limited let-off leaves in flight for one sample."""
    import copy
    core0, plant0, t0 = learned_on_the_floor(Policy(launch_effort_limit=1.0), b0=9.1)
    report = []
    for hold in [0.5 + 0.3 * i for i in range(14)]:       # 0.5 .. 4.4 s: ramp, ceiling, let-off
        core, plant, t = copy.deepcopy((core0, plant0, t0))
        static, plant.static = plant.static, 100.0
        t, _, outs = trace(core, plant, (0.4, 0.0), hold, t)
        plant.static = static
        seen, wire_before, wire_seen, peak = None, outs[-1].drive, None, 0.0
        for _ in range(30):
            v_before = plant.v
            out, t = drive(core, plant, lambda s: (0.4, 0.0), 0.1, t0=t)
            if seen is None and (core.rolling or (core._disp and core._disp[-1][1] > core.move_gate)):
                seen, wire_seen = v_before, out.drive
            if seen is None:
                wire_before = out.drive
            peak = max(peak, plant.v)
        report.append((round(hold, 1), round(wire_before, 2), round(wire_seen, 2), round(seen, 2), round(peak, 2)))
    for hold, before, at_seen, seen, peak in report:
        assert at_seen <= before + 1e-6, report             # seen moving: the push does not go on rising
        assert peak <= max(0.4 * 1.5 + 0.1, seen + 0.5), report


def test_a_start_on_a_hill_teaches_no_breakaway():
    """Uphill from rest it takes about twice the push to break free (6 deg here): that is the
    hill, not the surface. k was learned from it all the same (raised 10% per start)."""
    from plant import ramp
    core, plant, t = learned_on_the_floor()
    plant.ramp = ramp(plant.x - 1.0, 3.0, 6.0)                # standing on the climb
    t, _, _ = trace(core, plant, (0.0, 0.0), 4.0, t)            # the grade is read at rest
    k = dict(core._k)
    t, v, _ = trace(core, plant, (0.4, 0.0), 6.0, t)
    assert max(v) > 0.1                                         # it did start
    assert core._k == k


def test_the_first_start_after_a_restart_teaches_no_breakaway():
    """Its ground is the loaded one -- maybe another surface's -- and what the start finds is
    as much the ground's as k's. Once rolling has measured the ground, starts teach k again.
    (The gate was the ground's sd under K_LEARN_SD 0.06; it starts at 0.05 after
    a restart, and every stop grows it back to about that: it never held a start back.)"""
    import yaml
    core, plant, t = learned_on_the_floor()
    saved = core.state()
    saved['breakaway_ratio']['fwd'] = 1.0                        # the robot's sunk k (drive17)
    core = AdaptiveCore()
    assert core.load_state(yaml.safe_load(yaml.safe_dump(saved)))
    plant.v = 0.0
    t = settle_sense(core, plant)
    t, _, _ = trace(core, plant, (0.4, 0.0), 6.0, t)
    assert core._k[1.0] == 1.0
    t, _, _ = trace(core, plant, (0.0, 0.0), 3.0, t)
    for _ in range(3):
        t, _, _ = trace(core, plant, (0.4, 0.0), 6.0, t)
        t, _, _ = trace(core, plant, (0.0, 0.0), 3.0, t)
    assert core._k[1.0] > 1.0
