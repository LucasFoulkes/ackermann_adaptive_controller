"""The boundary to ROS: odometry that may be used, and what is pushed to Nav2."""
from types import SimpleNamespace as NS
import pytest

from ackermann_adaptive_controller.input_health import OdomHealth
from fakes import FakeParameterClient, odom


def test_measurement_age_frames_and_progress_are_required():
    h=OdomHealth(.5,'odom','base_link')
    assert not h.accept(odom(8.),10.)
    assert not h.accept(odom(10.,'map'),10.)
    assert h.accept(odom(10.),10.1)
    assert h.fresh(10.2)
    assert not h.accept(odom(10.),10.2)
    assert not h.fresh(10.2)
    assert h.accept(odom(10.2),10.3)
    assert not h.fresh(11.)


def test_failed_radius_set_retries_same_value_then_confirms():
    from ackermann_adaptive_controller.nav2_capability import TurningCapability
    calls=[]
    n=NS(get_logger=lambda:NS(info=lambda *_:None,warn=lambda *_:None))
    cap=TurningCapability(n,dict(publish_turning_radius=True,planner_server='',planner_lattice_param='',
        controller_server='/controller',controller_radius_param='radius',radius_filter_alpha=.25,radius_rel_change=.1,
        radius_abs_change=.05,radius_push_margin=1.2),make_client=lambda *_:FakeParameterClient(calls))
    target=('/controller','radius_forward_left')
    cap._send(target,.9);assert target not in cap.confirmed
    calls[-1][1].set_result(NS(results=[NS(successful=False,reason='configuring')]))
    cap._send(target,.9);assert len(calls)==2
    calls[-1][1].set_result(NS(results=[NS(successful=True)]))
    assert cap.confirmed[target]==.9


def test_a_clock_that_went_back_is_refused_at_first():
    h=OdomHealth(.5,'odom','base_link')
    assert h.accept(odom(10.),10.)
    assert not h.accept(odom(5.),5.)
    assert not h.accept(odom(5.1),5.1)
    assert h.clock_fault


def test_radius_poll_reads_without_rebuilding_and_detects_reset():
    from ackermann_adaptive_controller.nav2_capability import TurningCapability
    calls=[]
    n=NS(get_logger=lambda:NS(info=lambda *_:None,warn=lambda *_:None))
    cap=TurningCapability(n,dict(publish_turning_radius=True,planner_server='',planner_lattice_param='',
        controller_server='/controller',controller_radius_param='radius',radius_filter_alpha=.25,radius_rel_change=.1,
        radius_abs_change=.05,radius_push_margin=1.),make_client=lambda *_:FakeParameterClient(calls))
    r=1.;radii=dict(forward_left=r,forward_right=r,reverse_left=r,reverse_right=r)
    for side in radii:
        cap.confirmed[('/controller','radius_'+side)]=1.;cap.confirmed_at[('/controller','radius_'+side)]=float('inf')
    target=('/controller','radius_forward_left')
    cap.confirmed_at[target]=0.
    cap.tick(radii)
    assert calls[-1][0].names==['radius_forward_left']
    calls[-1][1].set_result(NS(values=[NS(type=3,double_value=1.)]))
    cap.tick(radii);assert len(calls)==1
    # A lifecycle reconfigure restoring another value must get corrected.
    cap.confirmed_at[target]=0.;cap.tick(radii)
    calls[-1][1].set_result(NS(values=[NS(type=3,double_value=.5)]))
    cap.tick(radii);assert calls[-1][0].parameters[0].value.double_value==1.
    calls[-1][1].set_result(NS(results=[NS(successful=True)]))
    cap.tick(radii);assert len(calls)==3


def test_follower_gets_each_sides_physical_radius():
    from ackermann_adaptive_controller.nav2_capability import TurningCapability
    sent=[]
    cap=TurningCapability(NS(),dict(publish_turning_radius=True,
        planner_server='',planner_lattice_param='',
        controller_server='/controller',controller_radius_param='radius',
        radius_filter_alpha=.25,radius_rel_change=.1,radius_abs_change=.05,radius_push_margin=1.2))
    cap._send=lambda target,value,*_:sent.append((target,value))
    cap.tick(dict(forward_left=.5,forward_right=.9,reverse_left=.7,reverse_right=.8))
    assert dict(sent)=={('/controller','radius_forward_left'):.5,('/controller','radius_forward_right'):.9,
                        ('/controller','radius_reverse_left'):.7,('/controller','radius_reverse_right'):.8}


def test_a_clock_that_went_back_is_trusted_again_once_it_runs_forward():
    """A bag looping or a time sync stepping the clock back latched the fault until someone
    called ~/reset (which also set the profile aside). Refused while the clock has not run
    forward for CLOCK_RECOVER_T; then accepted, and the node is told to restart its time base."""
    from ackermann_adaptive_controller.input_health import CLOCK_RECOVER_T
    h=OdomHealth(.5,'odom','base_link')
    assert h.accept(odom(10.),10.)
    assert not h.accept(odom(5.),5.)
    assert not h.accept(odom(5.1),5.1) and h.clock_fault
    assert not h.accept(odom(5.+CLOCK_RECOVER_T-.1),5.+CLOCK_RECOVER_T-.1)
    assert h.accept(odom(5.+CLOCK_RECOVER_T+.1),5.+CLOCK_RECOVER_T+.1)
    assert not h.clock_fault and h.restarted
