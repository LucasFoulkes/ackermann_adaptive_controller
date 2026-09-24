"""The learned profile: the robot's real file loads, saves round-trip, junk is refused."""
from pathlib import Path

import pytest
import yaml

from ackermann_adaptive_controller.capability_bootstrap import turning_limits
from ackermann_adaptive_controller.core import STATE_VERSION, AdaptiveCore
from ackermann_adaptive_controller.policy import Policy
from plant import RobotPlant, settle_sense
from test_throttle import stop_go

ROBOT = Path(__file__).parent / 'fixtures' / 'robot_profile_2026-09-22.yaml'


def robot_profile():
    return yaml.safe_load(ROBOT.read_text())


def trained():
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    stop_go(core, plant, t, (0.3, 0.5, -0.3, 0.4))
    return core


def test_the_robots_version_4_profile_keeps_what_was_measured():
    """Steering, breakaway, surface windows and trim carry over;
    the old throttle model was another kind of thing, so both hold curves
    start from their own breakaway priors."""
    d = robot_profile()
    core = AdaptiveCore(Policy(launch_effort_limit=0.85))
    assert core.load_state(d)
    assert core.lat_pub == d['lateral'] and core.lat_pub_n == d['n_lat']
    assert core.ready_lat and core.steer_sign == 1.0 and core.lat_delay == 0.45
    assert core.deadband.raw(1.0) == pytest.approx(0.407, abs=1e-3)
    assert core.creep_speed() and core.launch_duration()
    assert core.trim_cells()['fwd_right'] == pytest.approx(-0.1188, abs=1e-3)
    assert not core.turning.confirmed      # old envelope windows were ratios: not carried
    assert core.hold[1.0].count == 0 and core.hold[-1.0].count == 0
    for d_ in (1.0, -1.0):
        assert 0.05 < core.hold_wire(d_, core.v_op) < core.breakaway(d_)


def test_navigation_starts_from_the_models_full_lock_radius():
    limits = turning_limits({'state_file': str(ROBOT), 'launch_effort_limit': 0.85,
                             'radius_push_margin': 1.2})
    assert limits['source'] == 'saved_controller_model'
    # the model's full-lock prediction, no longer derated: 1/1.545 at v_op
    assert limits['controller_radius'] == pytest.approx(0.6471192, rel=1e-5)
    assert max(limits['planner_radii'].values()) == pytest.approx(0.6471192 * 1.2, rel=1e-5)
    assert max(limits['controller_radii'].values()) == pytest.approx(0.6471192, rel=1e-5)


def test_a_saved_profile_round_trips():
    core = trained()
    core.lunge.add(0.4)
    core._iw_cells[(1.0, -1.0)] = 0.05
    saved = core.state()
    assert saved['version'] == STATE_VERSION and saved['throttle']['fwd']['count'] > 0
    again = AdaptiveCore()
    assert again.load_state(yaml.safe_load(yaml.safe_dump(saved)))
    assert again.state() == saved
    first = AdaptiveCore()
    first.load_state(robot_profile())
    second = AdaptiveCore()
    assert second.load_state(first.state())
    assert second.state() == first.state()


def damaged_v5(**throttle):
    d = trained().state()
    d['throttle'] = {**d['throttle'], **throttle}
    return d


@pytest.mark.parametrize('damage', [
    lambda: None, lambda: {}, lambda: {**robot_profile(), 'version': 9},
    lambda: {**robot_profile(), 'lateral': [1.0, float('nan'), 1.0, 1.0, 0.0, 0.0]},
    lambda: {**robot_profile(), 'envelope': 'x'},
    lambda: {**trained().state(), 'turning': {'left': [-1.0]}},
    lambda: {**robot_profile(), 'deadband': {'fwd': [2.0]}},
    lambda: {**robot_profile(), 'n_lat': 'many'},
    lambda: damaged_v5(fwd={'theta': [0.2, float('nan'), 2.0], 'count': 3}),
    lambda: damaged_v5(rev={'theta': [-0.2, 0.1, 2.0], 'count': 3}),
    lambda: damaged_v5(fwd='x'),
])
def test_a_corrupt_profile_is_refused_and_changes_nothing(damage):
    d = damage()
    fresh = AdaptiveCore()
    before = fresh.state()
    assert not fresh.load_state(d)
    assert fresh.state() == before


def test_older_layouts_load_and_their_ratio_windows_are_dropped():
    v1 = {'version': 1, 'lateral': [1.4, 0.02, -0.2], 'longitudinal': [2.2, 0.0, -0.3]}
    core = AdaptiveCore()
    assert core.load_state(v1)
    assert core.lat_pub == [1.4] * 4 + [0.02, -0.2] and core.lat_pub_n == 0
    legacy = robot_profile()
    legacy['envelope'] = {k: [0.1] * 36 for k in ('left', 'right', 'left_rev', 'right_rev')}
    assert core.load_state(legacy) and not core.turning.confirmed


def test_a_profile_from_before_the_turning_limits_keeps_everything_else():
    """The version-5 files the hold-curve controller wrote (2026-09-23) have
    no 'turning': that is no measurement yet, not a damaged file."""
    d = trained().state()
    d.pop('turning')
    core = AdaptiveCore()
    assert core.load_state(d)
    assert core.hold[1.0].count == d['throttle']['fwd']['count'] > 0
    assert core.lat_pub == d['lateral'] and not core.turning.confirmed


def test_a_dead_steering_model_is_never_saved():
    core = AdaptiveCore()
    core.lat_pub = [1.2, 0.01, 1.1, 1.1, 0.0, 0.0]           # one collapsed cell
    assert not core.plausible()                             # the node refuses to save it
