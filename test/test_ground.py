"""The ground changes under the car: grass after a floor, and back.

Grass takes more than twice the floor's wire to roll and to break free, and
the body rocks on its tyres under throttle, so odometry sees +-0.2 m/s of
back-and-forth while the wheels are still. The car watches its own motion:
moving less than its model expects means the ground takes more, whatever
the ground is."""
import pytest

from ackermann_adaptive_controller.core import AdaptiveCore, Policy
from plant import RobotPlant, ramp, settle_sense
from test_throttle import mean, moving_stops, stop_go, trace, truth


def floor_then_grass():
    """A car that has driven the floor long enough to know itself (its
    acceleration per wire settled both ways, as on the robot), then grass."""
    core, plant = AdaptiveCore(Policy(launch_effort_limit=0.85)), RobotPlant()   # the robot's start ceiling
    t = settle_sense(core, plant)
    for _ in range(3):
        t = stop_go(core, plant, t, (0.3, 0.5, -0.3, 0.4, -0.45, 0.35))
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
    saved['ground'] = {'fwd': 0.40, 'rev': 0.48}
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


# -- what the profile keeps: the ground on the flat -------------------------------------------

def strong_car(brake=0.0):
    """The robot's car: 9.1 m/s^2 per wire, breaking free at ~0.29 wire and rolling on ~0.2,
    odometry 0.09 s late; ``brake``: the H-bridge's braking at zero duty (1/s)."""
    from plant import RobotPlant as P
    plant = P(b=(9.1, 0.0, -0.35))
    plant.static, plant.kinetic = 1.3 * 9.1 / 4.5, 0.9 * 9.1 / 4.5
    plant.odom_latency, plant.stamped, plant.brake = 0.09, True, brake
    return plant


_FLOOR = {}


def a_floor_session(brake=0.0):
    """A session on the floor with the robot's b (its profile's 9.1); a copy each time."""
    import copy
    if brake not in _FLOOR:
        core, plant = AdaptiveCore(Policy(launch_effort_limit=1.0)), strong_car(brake)
        t = settle_sense(core, plant)
        core.b = {1.0: 9.1, -1.0: 9.1}
        t = stop_go(core, plant, t, (0.3, 0.5, -0.3, 0.4, 0.3))
        _FLOOR[brake] = (core, plant, t)
    return copy.deepcopy(_FLOOR[brake])


def next_session_peaks(saved, brake=0.0):
    """The saved profile loaded on the flat floor: the peak of the first two starts at 0.3."""
    import yaml
    core, plant = AdaptiveCore(Policy(launch_effort_limit=1.0)), strong_car(brake)
    assert core.load_state(yaml.safe_load(yaml.safe_dump(saved)))
    t = settle_sense(core, plant)
    peaks = []
    for _ in range(2):
        t, v, _ = trace(core, plant, (0.3, 0.0), 5.0, t)
        peaks.append(max(v))
        t, _, _ = trace(core, plant, (0.0, 0.0), 2.0, t)
    return peaks


def test_a_profile_saved_after_hills_keeps_the_flat_ground():
    """Three 12 deg climbs: the live ground carries the hill (0.40, twice the floor's) so the
    car can climb, and it was saved -- the next session's first start on the flat ran to 0.66
    m/s asked 0.3. The profile keeps the flat ground."""
    core, plant, t = a_floor_session()
    flat = core.state()['ground']['fwd']
    for _ in range(3):
        plant.ramp = ramp(plant.x + 0.5, 6.0, 12.0)
        t, _, _ = trace(core, plant, (0.3, 0.0), 8.0, t)
        plant.ramp = None
        t, _, _ = trace(core, plant, (0.0, 0.0), 2.0, t)
    assert core.ground(1.0) > flat + 0.1                           # it did climb on a raised ground
    saved = core.state()
    assert saved['ground']['fwd'] == pytest.approx(flat, abs=0.03)
    assert max(next_session_peaks(saved)) < 0.3 * 1.3 + 0.1


def test_a_profile_saved_after_an_obstacle_keeps_the_flat_ground():
    """Driving into something at 0.3 m/s: pushing on against it read as ground that takes more
    (0.18 -> 0.27), saved, and the next session's starts ran to 0.52 m/s asked 0.3. Coming to
    rest under the push, the way there taught nothing: neither the live ground nor the profile
    keeps it."""
    core, plant, t = a_floor_session()
    flat = core.state()['ground']['fwd']
    t, _, _ = trace(core, plant, (0.3, 0.0), 4.0, t)
    static, plant.static, plant.v = plant.static, 100.0, 0.0      # it hits a wall
    t, _, _ = trace(core, plant, (0.3, 0.0), 1.0, t)
    t, _, _ = trace(core, plant, (0.0, 0.0), 1.0, t)
    plant.static = static
    t, _, _ = trace(core, plant, (-0.3, 0.0), 2.0, t)                # and backs off
    t, _, _ = trace(core, plant, (0.0, 0.0), 1.0, t)
    assert core.ground(1.0) == pytest.approx(flat, abs=0.03)
    saved = core.state()
    assert saved['ground']['fwd'] == pytest.approx(flat, abs=0.03)
    assert max(next_session_peaks(saved)) < 0.3 * 1.3 + 0.1


def test_a_profile_saved_after_many_braked_stops_keeps_the_flat_ground():
    """Thirty stop-and-go legs on the floor with the H-bridge braking at zero duty: the stops
    move the live ground through the guess (the reviewer saw it climb); what is saved stays
    the floor's and the next session's starts do not run away. (This one held before too: in
    the simulation the stops moved the ground 0.20 -> 0.22, toward the plant's own 0.20.)"""
    core, plant, t = a_floor_session(brake=4.0)
    for _ in range(30):
        t, _, _ = trace(core, plant, (0.3, 0.0), 3.0, t)
        t, _, _ = trace(core, plant, (0.0, 0.0), 1.5, t)
    saved = core.state()
    assert saved['ground']['fwd'] == pytest.approx(truth(plant, 0.0), abs=0.03)
    assert max(next_session_peaks(saved, brake=4.0)) < 0.3 * 1.3 + 0.1
