"""Surface-following launch floor, and what navigation learns from it."""
from types import SimpleNamespace as NS
import pytest
from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.response import DeadBand
from ackermann_adaptive_controller.nav2_capability import SurfaceCapability
from ackermann_adaptive_controller.policy import DEADBAND_EVIDENCE, DEADBAND_TRUST


def test_recent_starts_follow_the_surface_and_a_fast_start_lowers_the_floor():
    core = AdaptiveCore()
    for _ in range(DEADBAND_EVIDENCE):
        core.deadband.observe(1.0, 0.30)                   # indoors
    core._launch_floor(1.0, 0.0)
    assert core._floor == pytest.approx(DEADBAND_TRUST * 0.30)
    for wire in (0.66, 0.72):                              # two grass starts
        core.deadband.observe(1.0, wire)
    assert core.deadband.fwd.value < 0.4                   # the long median barely moved
    core._launch_floor(1.0, 0.0)
    assert core._floor == pytest.approx(DEADBAND_TRUST * 0.48)   # the recent window did
    for wire in (0.70, 0.68):
        core.deadband.observe(1.0, wire)
    core._launch_floor(1.0, 0.0)
    assert core._floor == pytest.approx(DEADBAND_TRUST * 0.69)
    core.deadband.observe_upper(1.0, 0.31)                 # hard floor again: instant start
    assert core.deadband.recent(1.0) is None                 # grass samples above it are gone


def test_a_slow_start_above_an_old_bound_means_the_surface_got_harder():
    band = DeadBand()
    band.observe_upper(1.0, 0.30)
    band.observe_upper(1.0, 0.28)
    assert band.recent(1.0) == pytest.approx(0.28)
    band.observe(1.0, 0.65)
    band.observe(1.0, 0.70)
    assert band.recent(1.0) == pytest.approx(0.675)
    assert band.recent(-1.0) is None                       # per direction


def test_recent_windows_and_surface_measurements_survive_a_restart():
    core = AdaptiveCore()
    for wire in (0.3, 0.3, 0.3, 0.3, 0.7):
        core.deadband.observe(1.0, wire)
    core.deadband.observe_upper(-1.0, 0.4)
    core.lunge.add(0.45); core.launch_time.add(3.2)
    fresh = AdaptiveCore()
    assert fresh.load_state(core.state())
    assert list(fresh.deadband.fwd_recent) == list(core.deadband.fwd_recent)
    assert list(fresh.deadband.rev_recent_ub) == [0.4]
    assert list(fresh.lunge.vals) == [0.45] and list(fresh.launch_time.vals) == [3.2]


class Pusher(SurfaceCapability):
    """The bridge's surface pusher fed what the controller publishes for a
    core with these measurements."""

    def tick(self):
        cap = AdaptiveCore.capability(self.core)
        super().tick(cap['creep_speed'], cap['launch_time'])


def pusher(creep=None, launch=None, v_op=0.31):
    from test_boundaries import FakeParameterClient
    calls = []
    node = NS(get_logger=lambda: NS(info=lambda *_: None, warn=lambda *_: None))
    cap = Pusher(node, dict(publish_surface_limits=True, controller_server='/controller',
        approach_speed_param='FollowPath.min_approach_linear_velocity',
        regulated_min_speed_param='FollowPath.regulated_linear_scaling_min_speed',
        stuck_allowance_param='progress_checker.stuck_time_allowance',
        movement_allowance_param='progress_checker.movement_time_allowance'),
        make_client=lambda *_: FakeParameterClient(calls))
    cap.core = NS(creep_speed=lambda: creep, launch_duration=lambda: launch, v_op=v_op,
                  lon_delay=0.45, policy=NS(tau_d=0.2), model=None,
                  envelope=NS(confirmed=False, min_turning_radius=lambda _: 1.0))
    return cap, calls


def answer_reads(calls, values):
    for req, f in calls:
        if hasattr(req, 'names') and not f.done():
            f.set_result(NS(values=[NS(type=3, double_value=values[req.names[0]])]))


BASE = {'FollowPath.min_approach_linear_velocity': 0.1875,
        'FollowPath.regulated_linear_scaling_min_speed': 0.3125,
        'progress_checker.stuck_time_allowance': 9.0,
        'progress_checker.movement_time_allowance': 12.0}


def test_navigation_floors_are_read_back_and_only_ever_raised():
    cap, calls = pusher(creep=0.45, launch=3.0)
    cap.tick()                                           # reads the configured floors first
    assert all(hasattr(r, 'names') for r, _ in calls)
    answer_reads(calls, BASE)
    cap.tick()
    sent = {r.parameters[0].name: r.parameters[0].value.double_value for r, _ in calls if hasattr(r, 'parameters')}
    # a 0.45 m/s lunge is above both speed floors but capped at the operating speed
    assert sent['FollowPath.min_approach_linear_velocity'] == pytest.approx(0.31)
    assert sent['FollowPath.regulated_linear_scaling_min_speed'] == pytest.approx(0.3125)
    # a 3 s launch: two of them plus the sensing delay is still inside the configured 9 s
    assert sent['progress_checker.stuck_time_allowance'] == pytest.approx(9.0)
    for r, f in calls:
        if hasattr(r, 'parameters') and not f.done():
            f.set_result(NS(results=[NS(successful=True)]))
    assert cap.confirmed[('/controller', 'progress_checker.stuck_time_allowance')] == pytest.approx(9.0)
    cap2, calls2 = pusher(creep=0.2, launch=5.0)
    cap2.tick(); answer_reads(calls2, BASE); cap2.tick()
    sent2 = {r.parameters[0].name: r.parameters[0].value.double_value for r, _ in calls2 if hasattr(r, 'parameters')}
    assert sent2['progress_checker.stuck_time_allowance'] == pytest.approx(0.8*12.0)  # 10.65 s asked, capped under the movement window
    assert sent2['FollowPath.min_approach_linear_velocity'] == pytest.approx(0.2)


def test_easier_surface_returns_navigation_to_its_configured_values():
    cap, calls = pusher(creep=0.05, launch=0.4)
    cap.tick(); answer_reads(calls, BASE); cap.tick()
    sent = {r.parameters[0].name: r.parameters[0].value.double_value for r, _ in calls if hasattr(r, 'parameters')}
    assert sent['FollowPath.min_approach_linear_velocity'] == pytest.approx(0.1875)
    assert sent['progress_checker.stuck_time_allowance'] == pytest.approx(9.0)


def test_long_launches_never_push_the_stuck_window_past_the_movement_window():
    cap, calls = pusher(creep=None, launch=20.0)
    cap.tick(); answer_reads(calls, BASE); cap.tick()
    sent = {r.parameters[0].name: r.parameters[0].value.double_value for r, _ in calls if hasattr(r, 'parameters')}
    assert sent['progress_checker.stuck_time_allowance'] == pytest.approx(0.8*12.0)
    assert 'FollowPath.min_approach_linear_velocity' in sent  # unmeasured creep: floor is re-asserted


def test_capability_reports_unknown_as_zero_and_caps_creep_at_the_operating_speed():
    core = NS(creep_speed=lambda: None, launch_duration=lambda: None, v_op=0.0, lon_delay=0.45,
              policy=NS(tau_d=0.2), model=None, envelope=NS(confirmed=True, min_turning_radius=lambda _: 0.9))
    assert AdaptiveCore.capability(core) == dict(min_turning_radius=0.9, turning_confirmed=True,
                                                 creep_speed=0.0, launch_time=0.0)
    core.creep_speed, core.launch_duration = (lambda: 0.45), (lambda: 3.0)
    assert AdaptiveCore.capability(core)['creep_speed'] == 0.0     # no operating speed yet
    core.v_op = 0.31
    cap = AdaptiveCore.capability(core)
    assert cap['creep_speed'] == pytest.approx(0.31) and cap['launch_time'] == pytest.approx(3.325)


def test_retrying_an_unanswered_request_does_not_crash(monkeypatch):
    # On the robot Nav2 was slow to answer; the retry cancelled the old
    # request, whose done callback ran at once and removed the same entry,
    # so the pusher raised KeyError and nav2_capability_bridge died.
    import ackermann_adaptive_controller.nav2_capability as nc
    from test_boundaries import FakeParameterClient
    calls, clock = [], [100.0]
    monkeypatch.setattr(nc.time, "monotonic", lambda: clock[0])
    node = NS(get_logger=lambda: NS(info=lambda *_: None, warn=lambda *_: None))
    p = nc._ParameterPusher(node, make_client=lambda *_: FakeParameterClient(calls))
    target = ("/controller_server", "FollowPath.min_approach_linear_velocity")
    p._send(target, 0.3)
    assert len(calls) == 1
    clock[0] += nc.RETRY + 1.0
    p._send(target, 0.3)                      # used to raise KeyError
    assert len(calls) == 2 and calls[0][1].cancelled()
    calls[1][1].set_result(NS(results=[NS(successful=True, reason="")]))
    assert p.confirmed[target] == 0.3
