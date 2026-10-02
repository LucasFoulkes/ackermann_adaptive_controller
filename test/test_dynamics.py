"""Response delays and acceleration per wire, learned from driving: found
where the data says, changed only when clearly better. The steering delay
from its record (dynamics.py); the throttle delay and the acceleration per
wire by the guess, from the candidates that predict the speed best."""
import math
import random

import pytest

from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.dynamics import DELAYS, SteeringDelay
from ackermann_adaptive_controller.policy import B_PRIOR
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


def test_the_car_s_acceleration_and_delay_are_learned_from_its_own_predictions():
    """From a prior well above the car (4.5 m/s^2 per wire) the guess walks b
    down to what predicts the speed best -- staying on the high side is the
    safe side -- and finds a throttle delay near the plant's (it answers
    within ~0.05 s)."""
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    assert core.b[1.0] == B_PRIOR
    for v in (0.3, 0.5, -0.35, 0.45, 0.25, -0.4, 0.55, 0.3) * 3:
        _, t = drive(core, plant, lambda s, v=v: (v, 0.0), 6.0, t0=t)
        _, t = drive(core, plant, lambda s: (0.0, 0.0), 2.0, t0=t)
    assert plant.b0 * 0.9 <= core.b[1.0] <= plant.b0 * 1.6
    assert 0.0 <= core._glag <= 0.2                 # the plant answers within ~0.05 s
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


def test_what_was_learned_survives_a_restart():
    core = AdaptiveCore()
    core._glag, core.b[1.0], core.odom_latency, core._k[1.0] = 0.05, 7.0, 0.12, 1.3
    core._g_kept[1.0] = 0.31                       # the flat ground the profile keeps (flat_ground)
    core.steer_delay.delay = core.lat_delay = 0.15
    again = AdaptiveCore()
    assert again.load_state(core.state())
    assert (again._glag, again.b[1.0], again.b[-1.0], again._k[1.0]) == (0.05, 7.0, B_PRIOR, 1.3)
    assert again.ground(1.0) == pytest.approx(0.31)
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
