"""One noisy reading or one odd command must not stop the car.

The robot's odometry is camera odometry at 15 Hz: a pose can be off by about 2 cm for a frame, and
the speed differenced from it then flips sign for a sample (drive9, 2026-09-30: six times in 141 s,
e.g. +0.14 -> -0.29 -> +0.1 while driving forward). Nav2's MPPI asks for slow speeds and can blip a
command for a tick. Each of these stopped the car: the direction latch read the one sample as
rolling the wrong way (propulsion off, then the pause at neutral), a one-tick reverse request left
a 0.4 s neutral pause behind it, and a start re-armed the launch cap below the holding wire."""
import math
import random

from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.policy import Policy
from plant import RobotPlant, drive, settle_sense
from test_starts import learned_on_the_floor
from test_throttle import trace

DT = 1.0 / 15.0          # the robot's odometry rate


def run(core, plant, cmd, seconds, t, glitch=None):
    """Closed loop at 15 Hz; ``glitch(i, pose)`` may alter the pose reported on tick i.
    Returns (t, speeds, modes)."""
    speeds, modes = [], []
    observe = plant.observe3
    for i in range(int(round(seconds / DT))):
        if glitch:
            plant.observe3 = (lambda i=i: glitch(i, observe()))
        out, t = drive(core, plant, lambda s, i=i: cmd(i), DT, t0=t, dt=DT)
        plant.observe3 = observe
        speeds.append(plant.v)
        modes.append(core.mode)
    return t, speeds, modes


def still_time(speeds):
    """Longest run (s) with the car at rest after it first moved."""
    run_, longest, moved = 0, 0, False
    for v in speeds:
        moved = moved or abs(v) > 0.05
        run_ = run_ + 1 if moved and abs(v) < 0.01 else 0
        longest = max(longest, run_)
    return longest * DT


def test_one_pose_jumping_back_is_not_rolling_the_wrong_way():
    """drive9 76.1 s: speed samples 0.167 0.164 0.141 -0.287 while driving forward at 0.14."""
    core, plant, t = learned_on_the_floor()
    plant.odom_latency, plant.stamped = 0.03, True
    t, v, _ = run(core, plant, lambda i: (0.15, 0.0), 4.0, t)
    assert min(v[-15:]) > 0.08

    def back_2cm(i, pose):
        x, y, z, psi, fwd = pose
        if i == 5:                                     # one frame 3 cm behind: drive9's -0.29 m/s sample
            x, y = x - 0.03 * math.cos(psi), y - 0.03 * math.sin(psi)
        return x, y, z, psi, fwd
    t, v, modes = run(core, plant, lambda i: (0.15, 0.0), 3.0, t, glitch=back_2cm)
    assert not any(m in ('coast', 'brake', 'neutral') for m in modes), modes
    assert min(v) > 0.05


def test_a_one_tick_reverse_request_does_not_stop_the_car():
    core, plant, t = learned_on_the_floor()
    plant.odom_latency, plant.stamped = 0.03, True
    t, _, _ = run(core, plant, lambda i: (0.15, 0.0), 4.0, t)
    t, v, _ = run(core, plant, lambda i: (-0.15 if i == 3 else 0.15, 0.0), 4.0, t)
    assert still_time(v) < 0.3, still_time(v)


def test_a_blip_at_speed_does_not_cap_the_wire_under_the_hold():
    """The reviewer's case: 0.3 m/s, odometry 90 ms late, one reverse tick."""
    core, plant, t = learned_on_the_floor()
    plant.odom_latency = 0.09
    t, _, _ = run(core, plant, lambda i: (0.3, 0.0), 5.0, t)
    t, v, _ = run(core, plant, lambda i: (-0.3 if i == 2 else 0.3, 0.0), 4.0, t)
    assert still_time(v) < 0.3, still_time(v)
    assert min(v[int(1.5 / DT):]) > 0.15, min(v[int(1.5 / DT):])


def test_a_start_is_not_restarted_by_steering_jitter():
    """MPPI's yaw request moves a little every tick; at 0.15 m/s the wheel angle amplifies it."""
    core, plant, t = learned_on_the_floor()
    plant.odom_latency, plant.stamped = 0.03, True
    t, _, _ = run(core, plant, lambda i: (0.0, 0.0), 2.0, t)
    rng, w = random.Random(7), [0.0]

    def jitter(i):
        w.append(w[-1] + rng.gauss(0.0, 0.02 * math.sqrt(DT / 0.05)))
        return 0.15, w[-1]
    t, v, _ = run(core, plant, jitter, 10.0, t)
    assert max(abs(s) for s in v) > 0.05, 'never started'


def test_a_camera_jump_during_a_start_is_not_a_breakaway():
    """The odometry re-localises during a start and the pose jumps 3 cm the pushed way and stays:
    it passed the motion gate twice, so the start took it for the car breaking free -- it stopped
    pushing, k dropped 3% and the ground rose 0.17 -> 0.20 on a car that never moved. Moving
    means still going the pushed way."""
    core, plant, t = learned_on_the_floor()
    plant.odom_latency, plant.stamped = 0.03, True
    plant.static = 100.0                                   # held: any motion is the camera's
    t, _, _ = run(core, plant, lambda i: (0.0, 0.0), 1.0, t)
    learned = (dict(core._k), dict(core._g))
    rolled, drives = [], []

    def jump(i, pose):
        x, y, z, psi, fwd = pose
        if i >= 4:
            x, y = x + 0.03 * math.cos(psi), y + 0.03 * math.sin(psi)
        return x, y, z, psi, fwd
    for i in range(45):
        t, _, _ = run(core, plant, lambda j: (0.4, 0.0), DT, t, glitch=lambda j, p, i=i: jump(i, p))
        rolled.append(core.rolling)
        drives.append(core._cmd_hist[-1][2])
    assert not any(rolled)
    assert (dict(core._k), dict(core._g)) == learned
    assert drives[-1] > drives[5] + 0.1                    # the start kept searching
