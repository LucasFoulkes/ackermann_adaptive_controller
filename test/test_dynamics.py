"""Response delays and acceleration per wire, learned from driving
(dynamics.py): found where the data says, changed only when clearly better."""
import math
import random

import pytest

from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.dynamics import DELAYS, SteeringDelay, ThrottleResponse
from ackermann_adaptive_controller.policy import ACCEL_EVAL_EVERY, DELAY_EVAL_EVERY, SIMC_TC, V_FB_TAU
from plant import RobotPlant, drive, settle_sense


def synthetic_steering(true_delay, n=900, seed=3):
    """Curvature follows the command true_delay earlier, gain 1.4, plus noise."""
    rng = random.Random(seed)
    k = DELAYS.index(true_delay)
    command = [0.0] * len(DELAYS)
    for step in range(n):
        new = 0.8 * math.sin(step / 15.0) + 0.3 * math.sin(step / 4.0)
        command = [new] + command[:-1]                        # one step per candidate delay
        yield list(command), 1.4 * command[k] + rng.gauss(0, 0.05), 0.3


def test_the_steering_delay_the_record_shows_is_taken():
    d = SteeringDelay(0.45)
    changes = [c for s in synthetic_steering(0.15) if (c := d.add(*s))]
    assert d.delay == 0.15 and changes and changes[-1][1] == 0.15


def test_a_delay_that_explains_the_record_stays_put():
    d = SteeringDelay(0.15)
    assert not [c for s in synthetic_steering(0.15) if (c := d.add(*s))]


def synthetic_throttle(true_lag, b, w0, n=400, seed=5):
    """Windows of a car accelerating b per wire above its hold curve w0,
    responding true_lag late; wire integrals as each candidate lag saw them."""
    rng = random.Random(seed)
    k = DELAYS.index(true_lag)
    for _ in range(n):
        wires = [rng.uniform(0.1, 0.5) for _ in DELAYS]       # each lag saw a different wire
        span, speed = 0.5, 0.5 * rng.uniform(0.2, 0.6)
        dv = b * wires[k] * span - b * w0 * span + rng.gauss(0, 0.02)
        yield [w * span for w in wires], span, speed, dv, 1.0


def test_throttle_lag_and_acceleration_are_found():
    r = ThrottleResponse(0.45)
    changes = [c for s in synthetic_throttle(0.10, b=6.0, w0=0.2) for c in r.add(*s)]
    assert r.lag == 0.10 and ('lag', 0.45, 0.10) in changes
    assert r.b[1.0] == pytest.approx(6.0, rel=0.05) and r.b[-1.0] is None     # reverse: never seen


def test_acceleration_stays_put_until_the_car_changes():
    r = ThrottleResponse(0.10)
    for s in synthetic_throttle(0.10, b=6.0, w0=0.2):
        r.add(*s)
    first = r.b[1.0]
    for s in synthetic_throttle(0.10, b=6.2, w0=0.2, seed=6):   # the same car, a little noise
        r.add(*s)
    assert r.b[1.0] == first and r.beliefs[1.0].settled
    changes = [c for s in synthetic_throttle(0.10, b=9.0, w0=0.2, seed=7) for c in r.add(*s)]
    assert changes[0][0] == 'reopened'                              # a different car: weird
    assert r.b[1.0] == pytest.approx(9.0, rel=0.05)                 # learned from its own windows


def test_the_car_s_acceleration_is_learned_and_sets_the_speed_loop():
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    before = core.speed_gains(1.0)
    assert before == (core.policy.kp_v, core.policy.ki_v)          # nothing learned: the policy's
    for v in (0.3, 0.5, 0.35, 0.45, 0.25, 0.4, 0.55, 0.3) * 3:
        _, t = drive(core, plant, lambda s, v=v: (v, 0.0), 6.0, t0=t)
        _, t = drive(core, plant, lambda s: (0.0, 0.0), 2.0, t0=t)
    assert core.throttle.b[1.0] == pytest.approx(plant.b0, rel=0.1)
    horizon = (SIMC_TC + 1.0) * (core.throttle.lag + core.odom_latency + V_FB_TAU)
    kp, ki = core.speed_gains(1.0)
    assert kp == pytest.approx(1.0 / (core.throttle.b[1.0] * horizon))
    assert ki == pytest.approx(kp / (4.0 * horizon))
    assert any(what == 'acceleration (forward)' for what, _ in core.events)


def test_the_steering_delay_of_the_car_is_learned():
    """The plant's servo lags 0.18 s with no dead time: the pure delay that
    stands in for that is well under the 0.45 s prior."""
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    for _ in range(3):
        for w in (0.3, -0.3, 0.5, -0.5):
            _, t = drive(core, plant, lambda s, w=w: (0.3, w), 8.0, t0=t)
    assert 0.1 <= core.lat_delay <= 0.35
    assert any(what == 'steering delay' for what, _ in core.events)


def test_a_settled_acceleration_stays_settled_across_a_restart():
    r = ThrottleResponse(0.10)
    for s in synthetic_throttle(0.10, b=6.0, w0=0.2):
        r.add(*s)
    again = ThrottleResponse(0.45)
    assert again.load(r.state())
    assert again.b[1.0] == r.b[1.0] and again.beliefs[1.0].settled
    for s in synthetic_throttle(0.10, b=6.1, w0=0.2, seed=8):      # after the restart, the same car
        again.add(*s)
    assert again.b[1.0] == r.b[1.0]


def test_what_was_learned_survives_a_restart():
    core = AdaptiveCore()
    core.throttle.lag, core.throttle.b[1.0], core.odom_latency = 0.05, 7.0, 0.12
    core.steer_delay.delay = core.lat_delay = 0.15
    again = AdaptiveCore()
    assert again.load_state(core.state())
    assert (again.throttle.lag, again.throttle.b[1.0], again.throttle.b[-1.0]) == (0.05, 7.0, None)
    assert again.lat_delay == 0.15 and again.odom_latency == pytest.approx(0.12)


def test_a_reversal_coasts_when_that_gets_it_going_sooner():
    from ackermann_adaptive_controller.dynamics import Stopping
    s = Stopping()
    assert not s.coast_is_quicker(1.0, 0.4)                     # nothing known: brake, as before
    for x in (1.15, 1.2, 1.1, 1.15, 1.2):                       # this morning's floor
        s.observe('coast', 1.0, x)
    assert not s.coast_is_quicker(1.0, 0.4)                     # braking not measured yet
    for x in (1.45, 1.5, 1.4, 1.45, 1.5):
        s.observe('brake', 1.0, x)
    assert s.coast_is_quicker(1.0, 0.4)                         # the pause runs while it coasts
    downhill = Stopping()                                       # barely stops on its own
    for x in (0.3,) * 5:
        downhill.observe('coast', 1.0, x)
    for x in (1.5,) * 5:
        downhill.observe('brake', 1.0, x)
    assert not downhill.coast_is_quicker(1.0, 0.4)


def reversal(core, plant, t):
    """Forward at 0.4, then reverse: (modes, drives, speeds, seconds to reverse motion)."""
    from plant import drive
    _, t = drive(core, plant, lambda s: (0.4, 0.0), 6.0, t0=t)
    modes, drives, speeds = [], [], []
    for k in range(40):
        out, t = drive(core, plant, lambda s: (-0.3, 0.0), 0.1, t0=t)
        modes.append(core.mode), drives.append(out.drive), speeds.append(plant.v)
    first = next(k for k, v in enumerate(speeds) if v < -0.05)
    return modes, drives, speeds, 0.1 * first


def test_a_car_that_stops_by_itself_coasts_into_a_reversal_and_is_quicker_for_it():
    braking, plant_b = AdaptiveCore(), RobotPlant()
    t = settle_sense(braking, plant_b)
    modes_b, drives_b, _, time_b = reversal(braking, plant_b, t)
    coasting, plant_c = AdaptiveCore(), RobotPlant()
    for d in (1.0, -1.0):
        for _ in range(5):
            coasting.stopping.observe('coast', d, 1.15)
            coasting.stopping.observe('brake', d, 1.45)
    t = settle_sense(coasting, plant_c)
    modes_c, drives_c, speeds_c, time_c = reversal(coasting, plant_c, t)
    assert 'brake' in modes_b and 'coast' in modes_c and 'brake' not in modes_c
    assert all(dr >= 0.0 for dr, v in zip(drives_c, speeds_c) if v > 0.02)   # never against the motion
    assert time_c < time_b                                      # the pause ran while it coasted


def test_the_car_s_coasting_is_learned_from_its_stops():
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    for v in (0.4, 0.5, 0.35, 0.45, 0.4, 0.5, 0.35, 0.45):
        _, t = drive(core, plant, lambda s, v=v: (v, 0.0), 5.0, t0=t)
        _, t = drive(core, plant, lambda s: (0.0, 0.0), 2.0, t0=t)
    coast = core.stopping.decel('coast', 1.0)
    assert coast is not None and 0.5 < coast < 3.0             # the plant's rolling friction, ~0.9-1.2
    assert core.stopping.m[('coast', 1.0)].confirmed           # known after 5 stops (it settles after 20)
