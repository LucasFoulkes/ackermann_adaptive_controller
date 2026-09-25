"""The ground changes under the car: grass after a floor, and back.

Grass takes more than twice the floor's wire to roll and to break free, and
the body rocks on its tyres under throttle, so odometry sees +-0.2 m/s of
back-and-forth while the wheels are still. The car watches its own motion:
moving less than its model expects means the ground takes more, whatever
the ground is."""
import pytest

from ackermann_adaptive_controller.core import AdaptiveCore, Policy
from plant import RobotPlant, settle_sense
from test_throttle import mean, moving_stops, stop_go, trace, truth


def floor_then_grass():
    """A car that has driven the floor long enough to know itself (its
    acceleration per wire settled both ways, as on the robot), then grass."""
    core, plant = AdaptiveCore(Policy(launch_effort_limit=0.85)), RobotPlant()   # the robot's start ceiling
    t = settle_sense(core, plant)
    for _ in range(3):
        t = stop_go(core, plant, t, (0.3, 0.5, -0.3, 0.4, -0.45, 0.35))
    assert core.throttle.b[1.0] and core.throttle.b[-1.0]
    plant.kinetic, plant.static, plant.sway = 2.4, 3.0, 0.007   # speed noise ~0.1 m/s sd at 10 Hz
    return core, plant, t


def legs(core, plant, t, cmd, n, on=8.0, off=3.0):
    """n drives of ``on`` seconds at ``cmd``, each followed by a stop."""
    out = []
    for _ in range(n):
        t, v, _ = trace(core, plant, (cmd, 0.0), on, t)
        out.append(v)
        t, _, _ = trace(core, plant, (0.0, 0.0), off, t)
    return t, out


@pytest.mark.parametrize('cmd', [0.4, -0.35])
def test_on_grass_it_learns_the_ground_takes_more_and_keeps_rolling(cmd):
    """Two drives to learn it (the old controller never moved at all here).
    Then it keeps rolling: at most one stop in four drives -- a start's lunge
    past the breakaway can trip the overspeed net, and grass stops a car fast."""
    core, plant, t = floor_then_grass()
    t, runs = legs(core, plant, t, cmd, 6)
    assert sum(moving_stops(v, cmd) for v in runs[2:]) <= 1
    for v in runs[2:]:
        assert mean(v[-40:]) == pytest.approx(cmd, abs=0.07)
    d = 1.0 if cmd > 0 else -1.0
    assert core.hold_wire(d, abs(cmd)) == pytest.approx(truth(plant, abs(cmd), d), rel=0.2)


def test_rocking_at_rest_is_not_motion():
    """Stuck under throttle on grass, the sway never reads as rolling the
    wrong way: no brake, no pause at neutral while the car is trying to go."""
    core, plant, t = floor_then_grass()
    modes = []
    for _ in range(3):
        for _ in range(80):
            t, _, _ = trace(core, plant, (0.4, 0.0), 0.1, t)
            modes.append(core.mode)
        t, _, _ = trace(core, plant, (0.0, 0.0), 3.0, t)
    assert 'brake' not in modes and 'neutral' not in modes


def test_back_on_the_floor_it_learns_the_ground_takes_less():
    """The first push on the floor is a grass push (nothing could have told
    it the floor is easier): the overspeed net bounds it and that one drive
    teaches the floor. Every drive after it is clean."""
    core, plant, t = floor_then_grass()
    t, _ = legs(core, plant, t, 0.4, 4)
    plant.kinetic, plant.static, plant.sway = 0.9, 1.3, 0.0
    t, runs = legs(core, plant, t, 0.4, 4)
    assert max(runs[0]) < 1.1                               # the net holds the first one
    assert core.hold_wire(1.0, 0.4) == pytest.approx(truth(plant, 0.4), rel=0.2)   # learned in that drive
    for v in runs[1:]:
        assert max(v) < 0.4 * 1.3 + 0.1                     # no lunge
        assert moving_stops(v, 1.0) == 0
        assert mean(v[-40:]) == pytest.approx(0.4, abs=0.05)


def test_a_grass_profile_on_the_floor_lurches_once_not_every_leg():
    """What happened on 2026-09-24: the profile the grass run left behind
    (rolling 0.40 forward, 0.48 reverse), a restart on the floor, and Nav2's
    short legs both ways. The old controller lurched every other leg and
    never learned the floor there (its windows need long clean pushes)."""
    core, plant = AdaptiveCore(Policy(launch_effort_limit=0.85)), RobotPlant()
    t = settle_sense(core, plant)
    for _ in range(3):
        t = stop_go(core, plant, t, (0.3, 0.5, -0.3, 0.4, -0.45, 0.35))
    saved = core.state()
    saved['throttle']['fwd']['theta'][0], saved['throttle']['rev']['theta'][0] = 0.40, 0.48
    core, plant = AdaptiveCore(Policy(launch_effort_limit=0.85)), RobotPlant()
    assert core.load_state(saved)
    t = settle_sense(core, plant)
    peaks = []
    for i in range(16):
        cmd = 0.4 if i % 2 == 0 else -0.38
        t, v, _ = trace(core, plant, (cmd, 0.0), 1.8, t)
        peaks.append(max(abs(x) for x in v) / abs(cmd))
        t, _, _ = trace(core, plant, (0.0, 0.0), 0.6, t)
    assert max(peaks[6:]) < 1.1                                   # the lurching is over within a few legs
    for d, v in ((1.0, 0.4), (-1.0, 0.38)):
        assert core.hold_wire(d, v) == pytest.approx(truth(plant, v, d), abs=0.06)   # the floor, learned
