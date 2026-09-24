"""The learned profile: the robot's real file loads, saves round-trip, junk is refused."""
from pathlib import Path

import pytest
import yaml

from ackermann_adaptive_controller.capability_bootstrap import turning_limits
from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.policy import Policy
from test_control import trained

ROBOT = Path(__file__).parent / 'fixtures' / 'robot_profile_2026-09-22.yaml'


def robot_profile():
    return yaml.safe_load(ROBOT.read_text())


def test_the_robots_saved_profile_loads_with_its_learning_intact():
    d = robot_profile()
    core = AdaptiveCore(Policy(launch_effort_limit=0.85))
    assert core.load_state(d)
    assert core.lat_pub == d['lateral'] and core.lat_pub_n == d['n_lat']
    assert core.ready_lat and core.steer_sign == 1.0 and core.lat_delay == 0.45
    # the version-4 training fit is adopted going forward, scaled to the old loop gain
    cand = d['lon_candidate']['theta']
    b0, c, b2 = core.lon.theta
    assert b0 == pytest.approx(4.0)
    assert [c / b0, b2 / b0] == pytest.approx([(cand[1] + cand[3]) / cand[0], cand[2] / cand[0]])
    assert core.lon_trusted and core.lon_delay == 0.45
    # ... and it predicts the cruise wire the old controller measured and drove on,
    # reverse (no reverse evidence in the file) as its mirror image
    assert core._cruise_wire(1.0, core.v_op) == pytest.approx(0.245, abs=0.03)
    assert core._cruise_wire(-1.0, -core.v_op) == pytest.approx(-0.238, abs=0.03)
    assert core.reverse_fit()[0] == pytest.approx([b0, -c]) and core.rev.count == 0
    assert core.deadband.raw(1.0) == pytest.approx(0.407, abs=1e-3)
    assert core.creep_speed() and core.launch_duration()
    assert core.trim_cells()['fwd_right'] == pytest.approx(-0.1188, abs=1e-3)
    assert not core.envelope.confirmed


def test_navigation_starts_from_the_same_radius_as_before_the_rewrite():
    limits = turning_limits({'state_file': str(ROBOT), 'launch_effort_limit': 0.85,
                             'radius_push_margin': 1.2, 'validate_lat': True})
    assert limits['source'] == 'saved_controller_model'
    assert limits['controller_radius'] == pytest.approx(1.0785320952, rel=1e-6)
    assert limits['planner_radius'] == pytest.approx(1.2942385143, rel=1e-6)


def same_state(a, b):
    """Equal, but b1/b3 only to rounding: they are stored per direction."""
    a, b = dict(a), dict(b)
    assert a.pop('longitudinal') == pytest.approx(b.pop('longitudinal'), rel=1e-12, abs=1e-15)
    return a == b


def test_a_saved_profile_round_trips():
    core, _, _ = trained()
    core.lunge.add(0.4)
    core._iw_cells[(1.0, -1.0)] = 0.05
    saved = core.state()
    again = AdaptiveCore()
    assert again.load_state(yaml.safe_load(yaml.safe_dump(saved)))
    assert same_state(again.state(), saved)
    assert again.lon_trusted
    # and the real file survives a load -> save -> load cycle unchanged
    first = AdaptiveCore()
    first.load_state(robot_profile())
    second = AdaptiveCore()
    assert second.load_state(first.state())
    assert same_state(second.state(), first.state())


@pytest.mark.parametrize('damage', [
    lambda d: None, lambda d: {}, lambda d: {**d, 'version': 9},
    lambda d: {**d, 'lateral': [1.0, float('nan'), 1.0, 1.0, 0.0, 0.0]},
    lambda d: {**d, 'longitudinal': [1.0]}, lambda d: {**d, 'envelope': 'x'},
    lambda d: {**d, 'deadband': {'fwd': [2.0]}}, lambda d: {**d, 'n_lat': 'many'},
])
def test_a_corrupt_profile_is_refused_and_changes_nothing(damage):
    d = damage(robot_profile())
    fresh = AdaptiveCore()
    before = fresh.state()
    assert not fresh.load_state(d)
    assert fresh.state() == before


def test_older_layouts_load_and_unvalidated_evidence_is_dropped():
    v1 = {'version': 1, 'lateral': [1.4, 0.02, -0.2], 'longitudinal': [2.2, 0.0, -0.3]}
    core = AdaptiveCore()
    assert core.load_state(v1)
    assert core.lat_pub == [1.4] * 4 + [0.02, -0.2] and core.lat_pub_n == 0
    legacy = robot_profile()
    legacy.pop('envelope_validation_version')
    legacy['envelope'] = {k: [0.1] * 36 for k in ('left', 'right', 'left_rev', 'right_rev')}
    assert core.load_state(legacy) and not core.envelope.confirmed


def test_a_dead_steering_model_or_a_non_vehicle_throttle_is_never_saved():
    core = AdaptiveCore()
    core.lat_pub = [1.2, 0.01, 1.1, 1.1, 0.0, 0.0]           # one collapsed cell
    assert not core.plausible()                             # the node refuses to save it
    core.lon.theta = [-1.0, 0.5, 0.0]                       # throttle slows the car
    assert core.state()['longitudinal'] == [2.0, 0.0, 0.0, 0.0]
