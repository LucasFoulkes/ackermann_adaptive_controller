"""Reverse: its own gain and offset, learned on forward's mirror image.

On 2026-09-23 the robot's throttle fit had seen almost only forward driving
and fed reverse forward from a split its data could not pin down; asked for
-0.375 m/s it launched at -0.49 wire and ran to -0.96 m/s. The same bag
shows the car reverses harder than it drives forward. Here the plant has the
robot's 0.3 s odometry latency, and reverse either as strong as forward or
twice as strong. The controller's delay is the plant's (0.3 s latency + 0.3 s
motor lag) unless a test says otherwise.
"""
import pytest
import yaml

from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.policy import LAUNCH_CAP_MARGIN, Policy
from plant import RobotPlant, drive, settle_sense
from test_control import mean, stop_go, trace, trained

REAL_LON = [3.913, 0.564, 0.0, -1.575]     # the robot's 09-23 fit: b1 + b3 = -1.011
REAL_SPANS = {'qd': [-0.357, 0.418], 'vl': [-0.5685, 0.5772]}
CMD = -0.375
PEAK = 0.375 * 1.3 + 0.1                   # the overspeed guard's neighbourhood


def plant_for(scale, latency=0.3):
    plant = RobotPlant()
    plant.rev_drive_scale, plant.odom_latency = scale, latency
    return plant


def truth_wire(plant, v=CMD):
    """The wire that holds v in reverse on this plant."""
    return -(plant.kinetic + plant.b2 * v * abs(v)) / (plant.b0 * plant.rev_drive_scale)


def forward_trained(scale, delay=0.6, reverse_starts=True):
    """A controller whose throttle fit has seen only forward driving. With
    ``reverse_starts`` it also knows the reverse breakaway from earlier starts
    (the robot's profile does): the profile of a controller that learned
    the same plant with reverse legs, minus its reverse throttle evidence."""
    policy = Policy(lon_delay=delay)
    core, plant = AdaptiveCore(policy), plant_for(scale)
    t = settle_sense(core, plant)
    t = stop_go(core, plant, t, (0.3, 0.5, 0.35, 0.6, 0.3, 0.45) * 2)
    assert core.rev.count == 0 and core.lon_trusted
    if reverse_starts:
        donor = AdaptiveCore(policy)
        _, _, _ = trained_with(donor, plant_for(scale))
        d = core.state()
        d['deadband'] = donor.state()['deadband']
        core = AdaptiveCore(policy)
        assert core.load_state(d)
        t = settle_sense(core, plant, seconds=3.0)
    return core, plant, t


def trained_with(core, plant):
    t = settle_sense(core, plant)
    return core, plant, stop_go(core, plant, t, (0.3, 0.5, -0.3, 0.35, 0.6, -0.4, 0.3, 0.45) * 2)


def maneuver(core, plant, t, cmd=CMD, seconds=3.0):
    """A Nav2-style backup: ``cmd`` for ``seconds``, then a stop. Returns
    (t, peak |speed|, mean |error| while moving at speed)."""
    t, v, _ = trace(core, plant, (cmd, 0.0), seconds, t)
    t, v2, _ = trace(core, plant, (0.0, 0.0), 2.0, t)
    moving = [abs(x - cmd) for x in v if abs(x) > 0.5 * abs(cmd)]
    return t, max(abs(x) for x in v + v2), mean(moving) if moving else float('inf')


def test_without_reverse_evidence_reverse_is_forwards_mirror_image_held_loosely():
    core, _, _ = forward_trained(2.0, reverse_starts=False)
    b0, c, b2 = core.lon.theta
    (g, cr), cov = core.reverse_fit()
    assert (g, cr) == pytest.approx((b0, -c))
    assert cov[0][0] ** 0.5 == pytest.approx(0.5 * b0)       # prior spread: half of forward's
    mirror = core._cruise_wire(-1.0, CMD)
    assert mirror == pytest.approx(-core._cruise_wire(1.0, -CMD))
    # fed forward as the mirror image (the mean: under it the car stalls);
    # a start begins well under it while that is all it knows
    assert core._feedforward(-1.0, CMD) == mirror
    assert 0.0 > core._cautious_wire(-1.0, CMD) > 0.5 * mirror
    assert core._cautious_wire(1.0, -CMD) == core._cruise_wire(1.0, -CMD)   # forward: no caution


def test_twice_as_strong_reverse_is_safe_at_once_and_learned_within_three_backups():
    core, plant, t = forward_trained(2.0)
    forward = list(core.lon.theta)
    t, first, _ = maneuver(core, plant, t)
    assert first <= 0.65
    peaks, errs, sds = [], [], []
    for _ in range(2):
        t, peak, err = maneuver(core, plant, t)
        peaks.append(peak)
        errs.append(err)
        sds.append(core.reverse_fit()[1][0][0])
    assert max(peaks) <= 0.65 and peaks[-1] <= PEAK            # the third backup
    assert sds[1] < sds[0]                                   # still narrowing
    assert core.lon.theta == forward                         # reverse never moves forward
    # it now backs up like it drives forward
    t, fpeak, ferr = maneuver(core, plant, t, cmd=-CMD)
    assert errs[-1] <= ferr + 0.05
    # and holds a longer reverse without a surge-stall cycle; the backups
    # were all launch (one wire, gain and offset trade off along it), the
    # cruise pins the split
    t, v, _ = trace(core, plant, (CMD, 0.0), 12.0, t)
    moving = v[next(i for i, x in enumerate(v) if x < -0.1):]
    assert max(moving) < -0.05
    assert mean(v[-50:]) == pytest.approx(CMD, abs=0.05)
    assert core._cruise_wire(-1.0, CMD) == pytest.approx(truth_wire(plant), rel=0.15)


def test_as_strong_reverse_is_learned_as_the_mirror_image_it_is():
    core, plant, t = forward_trained(1.0)
    peaks = []
    for _ in range(3):
        t, peak, _ = maneuver(core, plant, t)
        peaks.append(peak)
    assert max(peaks) <= PEAK
    assert core._cruise_wire(-1.0, CMD) == pytest.approx(truth_wire(plant), rel=0.15)
    t, v, _ = trace(core, plant, (CMD, 0.0), 12.0, t)
    assert mean(v[-50:]) == pytest.approx(CMD, abs=0.05)


@pytest.mark.parametrize('scale', [1.0, 2.0])
def test_a_never_reversed_controller_starts_reverse_gently(scale):
    """No reverse breakaway and no reverse throttle evidence at all."""
    core, plant, t = forward_trained(scale, reverse_starts=False)
    t, v, _ = trace(core, plant, (CMD, 0.0), 8.0, t)
    assert min(v) < -0.2 and -min(v) <= 0.65


def test_a_mismatched_delay_learns_worse_but_stays_safe():
    """The robot's 0.45 s against the plant's 0.6 s: transients misalign."""
    core, plant, t = forward_trained(2.0, delay=0.45)
    for _ in range(4):
        t, peak, _ = maneuver(core, plant, t)
        assert peak <= 0.65
    assert core.reverse_plausible()


def robot_profile_core(delay=0.45):
    """A controller loaded with the robot's 09-23 throttle fit (a file with
    no reverse evidence) on starts learned from the robot-like plant."""
    donor, _, _ = trained(robot_plant())
    d = donor.state()
    d.pop('reverse_evidence')
    d.pop('delay_bank')
    d.update(longitudinal=list(REAL_LON), n_lon=5140, v_op=0.3957, lon_delay=delay,
             spans={**d['spans'], **REAL_SPANS})
    core = AdaptiveCore(Policy(launch_effort_limit=0.85))
    assert core.load_state(d)
    return core


def robot_plant(latency=0.0):
    """Forward exactly as the robot's fit says (0.258 wire holds 0.375 m/s)."""
    plant = RobotPlant(b=(3.913, 0.0, 0.0))
    plant.kinetic, plant.odom_latency = 1.011, latency
    return plant


def test_the_robots_profile_reverses_on_the_mirror_image_with_caution():
    core = robot_profile_core()
    forward = -(REAL_LON[1] + REAL_LON[3]) / REAL_LON[0]
    assert core._cruise_wire(1.0, 0.375) == pytest.approx(forward, abs=1e-9)   # unchanged
    assert core._cruise_wire(-1.0, CMD) == pytest.approx(-forward, abs=1e-9)
    assert core._feedforward(-1.0, CMD) == pytest.approx(-forward, abs=1e-9)
    assert -forward < core._cautious_wire(-1.0, CMD) < 0.0              # where a start begins
    # what a previous controller reads back: the same reverse wire
    b0, b1, b2, b3 = core.state()['longitudinal']
    assert -(b1 - b3) / b0 == pytest.approx(-forward, abs=1e-9)


@pytest.mark.parametrize('scale', [1.0, 2.0])
def test_reverse_after_forward_only_learning_does_not_run_away(scale):
    """The bag's situation: forward cruise, then a reverse request, on the
    robot's profile. Its 0.45 s delay is short of this plant's 0.6 s, which
    slows learning, but reverse is cautious from the first moment and
    converges on the car it has."""
    core, plant = robot_profile_core(), robot_plant(latency=0.3)
    plant.rev_drive_scale = scale
    t = settle_sense(core, plant)
    t, _, _ = trace(core, plant, (0.4, 0.0), 8.0, t)
    t, v, outs = trace(core, plant, (CMD, 0.0), 35.0, t)
    assert -min(v) <= (PEAK if scale == 1.0 else 0.65)
    assert -min(o.drive for o in outs) <= plant.static / plant.b0 + LAUNCH_CAP_MARGIN
    assert mean(v[-50:]) == pytest.approx(CMD, abs=0.05)
    assert core._cruise_wire(-1.0, CMD) == pytest.approx(truth_wire(plant), rel=0.1)


def test_overspeed_takes_propulsion_off_whatever_the_model_says():
    """Evidence that says reverse is weak (a fit fooled by a wrong delay,
    say) on a car whose reverse is twice as strong: the guard, not the
    model, stops the surge."""
    core, plant = robot_profile_core(), robot_plant(latency=0.3)
    plant.rev_drive_scale = 2.0
    for i in range(400):                 # 'reverse: gain 2, offset 1 -> 0.5 wire'
        q = -0.3 if i % 2 else -0.6
        core.rev.update([q, 1.0], 2.0 * q + 1.0, 1.0, 1.0)
    assert core._cruise_wire(-1.0, CMD) < -0.3
    t = settle_sense(core, plant)
    speeds, measured, outs = [], [], []
    for _ in range(100):
        out, t = drive(core, plant, lambda s: (CMD, 0.0), 0.1, t0=t)
        speeds.append(plant.v)
        measured.append(core.v_fb)
        outs.append(out)
    over = [i for i, m in enumerate(measured) if -m > 1.3 * 0.375 + 0.25 * core.v_op]
    assert over and core.n_overspeed >= 1
    assert all(outs[i].drive >= 0.0 for i in over)             # no push while over
    assert -min(speeds[-30:]) < -min(speeds) and mean(speeds[-30:]) > -0.7   # no runaway


def test_ordinary_starts_and_stops_never_trip_the_overspeed_guard():
    core, plant, t = trained(robot_plant(latency=0.3))
    assert core.n_overspeed == 0


def test_reverse_evidence_survives_a_save_and_a_damaged_block_is_the_prior():
    core, plant, t = forward_trained(2.0)
    for _ in range(2):
        t, _, _ = maneuver(core, plant, t)
    saved = yaml.safe_load(yaml.safe_dump(core.state()))
    again = AdaptiveCore(Policy(lon_delay=0.6))
    assert again.load_state(saved)
    assert again.reverse_fit()[0] == pytest.approx(core.reverse_fit()[0])
    assert again.state()['reverse_evidence'] == saved['reverse_evidence']
    assert again.state()['delay_bank'] == saved['delay_bank'] and again.lon_delay == core.lon_delay
    # a file without the candidates (an older controller's): its reverse
    # evidence, taken at its delay, is kept
    older = dict(saved)
    older.pop('delay_bank')
    again = AdaptiveCore(Policy(lon_delay=0.6))
    assert again.load_state(older) and again.state()['reverse_evidence'] == saved['reverse_evidence']
    saved.pop('delay_bank')
    # the one-gain layout reproduces the reverse cruise wire at the operating speed
    b0, b1, b2, b3 = saved['longitudinal']
    v = -core.v_op
    assert -(b1 + b2 * v * abs(v) - b3) / b0 == pytest.approx(
        -(core.reverse_fit()[0][1] + b2 * v * abs(v)) / core.reverse_fit()[0][0], rel=1e-9)
    saved['reverse_evidence'] = {'information': [[1.0, 2.0], [3.0, 1.0]], 'evidence': [0.0, 0.0],
                                 'samples': 3}
    damaged = AdaptiveCore(Policy(lon_delay=0.6))
    assert damaged.load_state(saved) and damaged.rev.count == 0
    b0, c, _ = damaged.lon.theta
    assert damaged.reverse_fit()[0] == pytest.approx([b0, -c])
