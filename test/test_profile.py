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
LIVE = Path(__file__).parent / 'fixtures' / 'robot_profile_2026-09-26.yaml'   # version 6, as driven


def robot_profile(path=ROBOT):
    return yaml.safe_load(path.read_text())


def trained():
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    stop_go(core, plant, t, (0.3, 0.5, -0.3, 0.4))
    return core


def test_the_robots_version_4_profile_keeps_what_was_measured():
    """Steering, surface windows and trim carry over; the old throttle
    model was another kind of thing, so the throttle starts from its priors."""
    d = robot_profile()
    core = AdaptiveCore(Policy(launch_effort_limit=0.85))
    assert core.load_state(d)
    assert core.lat_pub == d['lateral'] and core.lat_pub_n == d['n_lat']
    assert core.ready_lat and core.steer_sign == 1.0 and core.lat_delay == 0.45
    assert core.creep_speed() and core.launch_duration()
    assert core.trim_cells()['fwd_right'] == pytest.approx(-0.1188, abs=1e-3)
    assert not core.turning.confirmed      # old envelope windows were ratios: not carried
    from ackermann_adaptive_controller.policy import B_PRIOR, GROUND_PRIOR
    assert core.ground(1.0) == core.ground(-1.0) == GROUND_PRIOR and core.b[1.0] == B_PRIOR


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
    assert saved['version'] == STATE_VERSION and saved['ground']['fwd'] != saved['ground']['rev']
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
    for key in ('ground', 'drag', 'accel_per_wire'):
        d.pop(key)
    d['version'] = 5
    d['throttle'] = {'fwd': {'theta': [0.2, 0.1, 2.2], 'count': 3}, 'rev': {'theta': [0.2, 0.1, 2.2], 'count': 3},
                     **throttle}
    return d


@pytest.mark.parametrize('damage', [
    lambda: None, lambda: {}, lambda: {**robot_profile(), 'version': 9},
    lambda: {**robot_profile(), 'lateral': [1.0, float('nan'), 1.0, 1.0, 0.0, 0.0]},
    lambda: {**robot_profile(), 'envelope': 'x'},
    lambda: {**trained().state(), 'turning': {'left': [-1.0]}},
    lambda: {**trained().state(), 'ground': {'fwd': float('nan'), 'rev': 0.2}},
    lambda: {**trained().state(), 'accel_per_wire': 'x'},
    lambda: {**trained().state(), 'ground': {'fwd': 0.2, 'rev': 0.95}},
    lambda: {**trained().state(), 'breakaway_ratio': {'fwd': 0.5, 'rev': 1.4}},
    lambda: {**trained().state(), 'lateral': [1.3, 1.3, 1.3, 1.3, 0.7, 0.0]},   # trim over half the span
    lambda: {**robot_profile(), 'lateral': [1.7, 0.2, 1.6, 1.6, 0.0, 0.0]},     # one collapsed cell
    lambda: {**robot_profile(), 'n_lat': 'many'},
    lambda: {**robot_profile(), 'n_lat': float('inf')},           # YAML .inf: raised OverflowError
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
    assert core.ground(1.0) == pytest.approx(d['ground']['fwd'])
    assert core.lat_pub == d['lateral'] and not core.turning.confirmed


def test_a_dead_steering_model_is_never_saved():
    core = AdaptiveCore()
    core.lat_pub = [1.2, 0.01, 1.1, 1.1, 0.0, 0.0]           # one collapsed cell
    assert not core.plausible()                             # the node refuses to save it


@pytest.mark.parametrize('damage', [
    lambda c: c.lat_pub.__setitem__(4, 0.7),                 # trim over half the span: saved once, then
                                                             # every load reset the steering to the prior
    lambda c: (c._flat[-1.0].clear(), c._g_kept.__setitem__(-1.0, float('nan'))),   # the ground it keeps
    lambda c: c._k.__setitem__(1.0, 3.5),
])
def test_only_what_loads_again_is_saved(damage):
    core = trained()
    assert core.plausible()
    damage(core)
    assert not core.plausible()
    assert not AdaptiveCore().load_state(core.state())


def test_the_live_profile_loads_as_saved():
    """What the robot drove on 2026-09-26: every learned number comes back
    as it was, and it passes the save check it was written under."""
    d = robot_profile(LIVE)
    core = AdaptiveCore(Policy(launch_effort_limit=0.85))
    assert core.load_state(d)
    assert core.lat_pub == d['lateral'] and core.lat_pub_n == d['n_lat'] and core.steer_sign == 1.0
    assert core.state()['ground'] == d['ground'] and core.state()['breakaway_ratio'] == d['breakaway_ratio']
    assert core.plausible() and core.state() == d


def test_a_learned_gain_near_the_prior_survives_a_restart():
    """A cell learned at 1.18 next to the 1.25 prior is a measurement: with
    the servo sign as declared, nothing moves. Only when the servo steers the
    other way do cells still at the declared seed move to the signed prior."""
    d = trained().state()
    d['steer_sign'] = 1.0
    d['lateral'] = [1.6, 1.18, 1.25, 1.37, 0.0, -0.1]
    core = AdaptiveCore()
    assert core.load_state(d)
    assert core.lat_pub == d['lateral'] and core.lat.theta == d['lateral']
    d['steer_sign'] = -1.0
    d['lateral'] = [-1.6, 1.25, -1.4, -1.37, 0.0, -0.1]
    assert core.load_state(d)
    assert core.lat_pub == [-1.6, -1.25, -1.4, -1.37, 0.0, -0.1]


def test_a_version_5_profile_keeps_its_ground_drag_and_acceleration():
    """What the robot saved on 2026-09-25: hold curves (w0, w1) and the
    acceleration fit become the ground, the drag and b; a ground outside
    what is plausible (a collapsed 0.01) is pulled back in."""
    from ackermann_adaptive_controller.policy import GROUND_MIN
    d = trained().state()
    for key in ('ground', 'drag', 'accel_per_wire', 'breakaway_ratio', 'throttle_delay'):
        d.pop(key)
    d['version'] = 5
    d['throttle'] = {'fwd': {'theta': [0.01, 0.11, 2.2], 'count': 40}, 'rev': {'theta': [0.28, 0.10, 2.2], 'count': 30}}
    d['response'] = {'lag': 0.7, 'b_fwd': 9.3, 'b_rev': 17.6}
    core = AdaptiveCore()
    assert core.load_state(d)
    assert core.ground(1.0) == GROUND_MIN and core.ground(-1.0) == pytest.approx(0.28)
    assert core.drag[1.0] == pytest.approx(0.11) and (core.b[1.0], core.b[-1.0]) == (9.3, 17.6)


def test_a_damaged_live_ground_is_not_saved_either():
    """The profile keeps the flat ground, not the live one; a live one out of its bounds is
    still a damaged state, and nothing is saved from it."""
    core = trained()
    core._g[-1.0] = float('nan')
    assert not core.plausible()
