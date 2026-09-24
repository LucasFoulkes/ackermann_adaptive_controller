"""Reverse on a sticky floor: the start-to-rolling handover and the learned delay.

Bag 2026-09-23 (robot_c9d0aa7c): asked for -0.32 m/s, the car went through
13-14 stop-go cycles per backup. Each start broke free at ~0.27 wire; the
controller then dropped to its cautious reverse feedforward (the predicted
wire minus one sigma, 0.066), under the rolling friction, and the car stopped
within 0.6 s. The moving bursts were too short for reverse's settling window,
so it never learned, and its throttle delay (0.45 s; the bag says ~0.1 s)
misaligned what it did see.

The plant: forward is the robot's fit (0.258 wire holds 0.375 m/s) with an
ESC dead band of 0.08; reverse pushes 1.5x as hard, and static friction lets
it break free at 0.27 wire but roll on 0.20. The wire reaches the motor 0.1 s
after delivery (0.1 s motor lag); odometry is stamped at capture and arrives
0.3 s later. The controller starts from the robot's profile: its throttle
delay is 0.45 s and it has no reverse evidence.
"""
import gzip
import json
import math
from pathlib import Path

import pytest
import yaml

from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.motion import forward_axis
from ackermann_adaptive_controller.policy import Policy
from plant import RobotPlant, settle_sense
from test_control import mean, trace, trained

FIXTURES = Path(__file__).parent / 'fixtures'
REAL_LON = [3.913, 0.564, 0.0, -1.575]     # the robot's fit when the bag started
CMD = -0.32
PEAK = 0.375 * 1.3 + 0.1
DEAD = 0.08


def sticky_plant(scale=1.5):
    plant = RobotPlant(b=(3.913, 0.0, 0.0), tau_d=0.1)
    plant.deadband, plant.kinetic = DEAD, 1.011 - 3.913 * DEAD
    plant.static = (0.2726 - DEAD) * 3.913 * 1.5           # reverse breaks free at 0.27 (1.5x)
    plant.rev_drive_scale = scale
    plant.delay, plant.odom_latency, plant.stamped = 0.1, 0.3, True
    return plant


def rolling_wire(plant, v=CMD):
    """The wire that holds v in reverse on this plant."""
    return -(DEAD + plant.kinetic / (plant.b0 * plant.rev_drive_scale))


def robot_core():
    """The robot's profile as the bag found it: the 09-22 file with the
    09-23 throttle fit, no reverse evidence, throttle delay 0.45 s."""
    d = yaml.safe_load((FIXTURES / 'robot_profile_2026-09-22.yaml').read_text())
    for key in ('lon_candidate', 'gain_probe'):
        d.pop(key)
    d.update(longitudinal=list(REAL_LON), n_lon=5140, lon_validated=True, v_op=0.3957,
             lon_delay=0.45, spans={**d['spans'], 'qd': [-0.357, 0.418], 'vl': [-0.5685, 0.5772]})
    core = AdaptiveCore(Policy(launch_effort_limit=0.85))
    assert core.load_state(d) and core.rev.count == 0 and core.lon_delay == 0.45
    return core


def after_launch(v):
    return v[next(i for i, x in enumerate(v) if abs(x) > 0.1):]


def test_a_sticky_reverse_rolls_on_after_its_first_launch():
    core, plant = robot_core(), sticky_plant()
    t = settle_sense(core, plant)
    t, v, outs = trace(core, plant, (CMD, 0.0), 25.0, t)
    assert min(abs(x) for x in after_launch(v)) >= 0.03        # no stop-go
    assert max(abs(x) for x in v) <= PEAK
    assert mean(v[-50:]) == pytest.approx(CMD, abs=0.05)
    assert core.n_overspeed == 0


def test_twice_as_strong_reverse_is_safe_on_its_first_backup():
    core, plant = robot_core(), sticky_plant(scale=2.0)
    t = settle_sense(core, plant)
    t, v, _ = trace(core, plant, (-0.375, 0.0), 8.0, t)
    assert max(abs(x) for x in v) <= 0.65
    assert min(abs(x) for x in after_launch(v)) >= 0.03


def test_reverse_and_the_delay_are_learned_within_a_few_backups():
    core, plant = robot_core(), sticky_plant()
    t = settle_sense(core, plant)
    sds = []
    for _ in range(4):
        t, v, _ = trace(core, plant, (CMD, 0.0), 8.0, t)
        t, _, _ = trace(core, plant, (0.0, 0.0), 3.0, t)
        assert min(abs(x) for x in after_launch(v)) >= 0.03
        sds.append(math.sqrt(core.reverse_fit()[1][0][0]))
    # transport 0.1 s + motor lag 0.1 s (+ half a sample of differencing)
    assert 0.15 <= core.lon_delay <= 0.3
    assert core._cruise_wire(-1.0, CMD) == pytest.approx(rolling_wire(plant), rel=0.05)
    assert sds[-1] < sds[0]
    assert core.lon.theta[0] == pytest.approx(REAL_LON[0], rel=0.05)   # forward: not moved
    # the learned delay is the next start's prior; the candidates carry on
    again = AdaptiveCore(Policy(launch_effort_limit=0.85))
    assert again.load_state(yaml.safe_load(yaml.safe_dump(core.state())))
    assert again.lon_delay == core.lon_delay and again.bank.score == core.bank.score


def leg(core, plant, t, cmd, seconds=10.0):
    t, v, _ = trace(core, plant, (cmd, 0.0), seconds, t)
    t, _, _ = trace(core, plant, (0.0, 0.0), 3.0, t)
    return t, max(abs(x) for x in v), mean([abs(x - cmd) for x in v[-40:]]), max(v[-40:]) - min(v[-40:])


# the previous controller on the same plant after the same training:
# peak, mean error and ripple over the last 4 s
@pytest.mark.parametrize('cmd, peak, err, ripple', [
    (0.35, 0.41, 0.004, 0.015), (0.5, 0.553, 0.011, 0.021), (0.2, 0.379, 0.022, 0.031)])
def test_forward_drives_as_before(cmd, peak, err, ripple):
    core, plant, t = trained()
    t, top, e, r = leg(core, plant, t, cmd)
    assert top <= peak + 0.02
    assert e <= err + 0.01 and r <= ripple + 0.01


def replay(core, data):
    """Feed the bag's delivered commands and /odometry/raw through the
    learner (passive: the outputs go nowhere)."""
    core.external_history = True
    acts, i, learned = data['act'], 0, 0
    for s, x, y, z, qx, qy, qz, qw, cv, cw in data['odom']:
        while i < len(acts) and acts[i][0] <= s + 0.085:      # arrived with this sample
            core.record_command(*acts[i])
            i += 1
        psi = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        out = core.step(s, x, y, psi, cv, cw, z=z, fwd=forward_axis(qx, qy, qz, qw), passive=True)
        learned += out.learning
    return learned


def test_the_bags_backups_now_teach_reverse_and_the_delay():
    """Bag 09-23, 188-410 s: six backups at -0.1..-0.375 m/s and a forward
    leg. The old learner kept 0.45 s, took 111 reverse samples, and its
    forward gain fell from 3.9 to 1.5 when the overspeed guard cut the wire
    (the 0.45 s-old wire said the car was still pushed)."""
    data = json.load(gzip.open(FIXTURES / 'bag_reverse_2026-09-23.json.gz', 'rt'))
    core = robot_core()
    replay(core, data)
    assert core.lon_delay <= 0.15
    assert core.rev.count >= 300
    wire = core._cruise_wire(-1.0, CMD)
    assert -0.27 < wire < -0.15            # between what stalled (0.066) and what broke free
    assert core.lon.theta[0] > 3.0         # forward kept its gain
