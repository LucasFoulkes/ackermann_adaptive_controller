"""Reversing on a throttle fit learned going forward.

On 2026-09-23 the robot's fit (b0 3.913, b1 +0.564, b3 -1.575) had seen
almost only forward driving: b1 + b3 = -1.011 was right, the split was not.
Asked for -0.375 m/s it fed forward -(b1 - b3)/b0 = -0.55 wire (capped at
the -0.44 breakaway), launched at -0.49 and reached -0.96 m/s before the
odometry guard froze /odom. The plant here has symmetric friction and the
robot's 0.3 s odometry latency.
"""
import pytest

from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.policy import LAUNCH_CAP_MARGIN, Policy
from plant import RobotPlant, drive, settle_sense
from test_control import mean, trace, trained

REAL_LON = [3.913, 0.564, 0.0, -1.575]
REAL_SPANS = {'qd': [-0.357, 0.418], 'vl': [-0.5685, 0.5772]}


def overspeed_limit(cmd):
    return 1.3 * abs(cmd) + 0.1


def robot_plant(latency=0.0):
    """Forward exactly as the robot's fit says (0.258 wire holds 0.375 m/s),
    reverse the mirror image of it."""
    plant = RobotPlant(b=(3.913, 0.0, 0.0))
    plant.kinetic = 1.011
    plant.odom_latency = latency
    return plant


def robot_profile_core():
    """A controller loaded with the robot's 09-23 throttle fit (a pre-fix
    profile: no per-direction evidence) on starts learned from the plant."""
    donor, _, _ = trained(robot_plant())
    d = donor.state()
    d.pop('n_lon_dir')
    d.update(longitudinal=list(REAL_LON), n_lon=5140, v_op=0.3957,
             spans={**d['spans'], **REAL_SPANS})
    core = AdaptiveCore(Policy(launch_effort_limit=0.85))
    assert core.load_state(d)
    return core


def forward_then(core, plant, cmd, seconds):
    """Cruise forward at 0.4 like the robot did, then ask for ``cmd``.
    Returns (true speeds, measured feedback speeds, outputs) of the second leg."""
    t = settle_sense(core, plant)
    t, _, _ = trace(core, plant, (0.4, 0.0), 8.0, t)
    speeds, measured, outs = [], [], []
    for _ in range(int(round(seconds / 0.1))):
        out, t = drive(core, plant, lambda s: (cmd, 0.0), 0.1, t0=t)
        speeds.append(plant.v)
        measured.append(core.v_fb)
        outs.append(out)
    return speeds, measured, outs


def test_forward_evidence_alone_feeds_reverse_forward_as_the_mirror_image():
    core = robot_profile_core()
    forward = -(REAL_LON[1] + REAL_LON[3]) / REAL_LON[0]
    assert core._cruise_wire(1.0, 0.375) == pytest.approx(forward, abs=1e-9)   # unchanged
    # the mirror image, within the derated breakaway (a prior, not a measurement)
    assert core._cruise_wire(-1.0, -0.375) == pytest.approx(
        -min(forward, core.deadband.value(-1.0)), abs=1e-9)
    assert core.state()['longitudinal'] == pytest.approx([3.913, 0.0, 0.0, -1.011])


def test_reverse_after_forward_only_learning_does_not_run_away():
    core, plant = robot_profile_core(), robot_plant(latency=0.3)
    v, _, outs = forward_then(core, plant, -0.375, 10.0)
    breakaway = plant.static / plant.b0
    assert -min(v) <= overspeed_limit(-0.375)
    assert -min(o.drive for o in outs) <= breakaway + LAUNCH_CAP_MARGIN
    assert mean(v[-30:]) == pytest.approx(-0.375, abs=0.06)


def test_overspeed_takes_propulsion_off_whatever_the_model_says():
    """This car reverses twice as hard as anything learned going forward.
    The odometry and motor lags (0.6 s) let the first surge through; without
    the guard it runs on at -1.0 m/s and peaks at -1.74."""
    core, plant = robot_profile_core(), robot_plant(latency=0.3)
    plant.rev_drive_scale = 2.0
    v, measured, outs = forward_then(core, plant, -0.375, 12.0)
    over = [i for i, m in enumerate(measured) if -m > overspeed_limit(-0.375)]
    assert over and core.n_overspeed >= 1
    assert all(outs[i].drive >= 0.0 for i in over)          # no push while over
    assert -min(v) < 1.6 and -min(v[-30:]) < -min(v)        # no runaway
    assert mean(v[-30:]) > -0.6


def test_ordinary_starts_and_stops_never_trip_the_overspeed_guard():
    core, plant, t = trained(robot_plant(latency=0.3))
    assert core.n_overspeed == 0
