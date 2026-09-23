"""Hills: gravity is fed forward and removed from what is learned."""
import math

import pytest

from ackermann_adaptive_controller.core import AdaptiveCore, Policy
from ackermann_adaptive_controller.motion import forward_axis
from plant import Plant, drive, settle_sense


class HillPlant(Plant):
    """Robot-like throttle (b0 4.5, Coulomb 0.9) with static friction that
    holds the car at rest until the push beats it."""
    static = 1.3

    def __init__(self, **kw):
        super().__init__(b=(4.5, 0.0, -0.35), **kw)
        self.kinetic = 0.9

    def step(self, us, ud, dt):
        was_still = abs(self.v) < 1e-3
        super().step(us, ud, dt)
        if was_still:
            push = self.b0 * self.qd - self.G * math.sin(self.theta)
            if abs(push) <= self.static:
                self.v = 0.0


def ramp(x0, length, deg):
    g = math.tan(math.radians(deg))
    return lambda x: g if x0 <= x <= x0 + length else 0.0


def trained():
    """A controller that learned on flat ground from ordinary stop-go driving."""
    core = AdaptiveCore(Policy(enable_dither=False))
    plant = HillPlant()
    t = settle_sense(core, plant)
    for v in (0.3, 0, 0.5, 0, -0.3, 0, 0.35, 0, 0.6, 0, -0.4, 0, 0.3, 0, 0.45, 0):
        _, t = drive(core, plant, lambda s, u=v: (u, 0.0), 8.0 if v else 3.0, t0=t)
    assert core.ready_lon
    return core, plant, t


def over_ramp(core, plant, t, cmd, deg, seconds=20.0):
    start = plant.x + 1.0
    plant.ramp = ramp(start, 4.0, deg)
    on_slope = []
    for _ in range(int(seconds / 0.1)):
        out, t = drive(core, plant, lambda s: (cmd, 0.0), 0.1, t0=t)
        if start + 0.5 < plant.x < start + 3.8:
            on_slope.append(plant.v)
    return on_slope, plant.x - start, t


def rms(xs, target):
    return math.sqrt(sum((x - target) ** 2 for x in xs) / len(xs))


def test_forward_axis_points_up_when_the_nose_is_up():
    # REP-103: positive pitch about +y is nose DOWN; -10 deg is a climb
    p = math.radians(-10.0)
    fwd = forward_axis(0.0, math.sin(p / 2), 0.0, math.cos(p / 2))
    assert fwd[2] == pytest.approx(math.sin(math.radians(10.0)))
    assert fwd[0] == pytest.approx(math.cos(math.radians(10.0)))


def test_climbs_a_ramp_holding_speed_without_learning_the_hill():
    core, plant, t = trained()
    b = core.model
    on_slope, travelled, _ = over_ramp(core, plant, t, 0.35, 8.0)
    assert travelled > 4.0                          # made it over the top
    assert rms(on_slope, 0.35) < 0.35
    assert core.n_implausible == 0
    after = core.model
    assert abs(after.b1 - b.b1) < 0.1               # the hill is not a bias
    assert 0.8 * b.b0 < after.b0 < 1.2 * plant.b0


def test_descends_a_ramp_without_running_away():
    core, plant, t = trained()
    b = core.model
    on_slope, travelled, _ = over_ramp(core, plant, t, 0.35, -8.0)
    assert travelled > 4.0
    assert max(on_slope) < 0.6
    assert rms(on_slope, 0.35) < 0.25
    assert core.n_implausible == 0
    assert abs(core.model.b1 - b.b1) < 0.1


def test_a_start_on_a_hill_is_not_learned_as_a_harder_surface():
    core, plant, t = trained()
    floor = core.deadband.raw(1.0)
    lunges, launches = list(core.lunge.vals), list(core.launch_time.vals)
    plant.ramp = lambda x: math.tan(math.radians(6.0))   # parked on a 6 deg hill
    _, t = drive(core, plant, lambda s: (0.0, 0.0), 3.0, t0=t)
    assert plant.v == 0.0
    for _ in range(3):
        _, t = drive(core, plant, lambda s: (0.3, 0.0), 6.0, t0=t)
        assert plant.v > 0.15                       # it gets going uphill
        _, t = drive(core, plant, lambda s: (0.0, 0.0), 3.0, t0=t)
    assert core.deadband.raw(1.0) < floor + 0.05
    assert list(core.lunge.vals) == lunges
    assert list(core.launch_time.vals) == launches
