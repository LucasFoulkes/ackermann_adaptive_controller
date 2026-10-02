"""Control/ROS boundary failures, independent of physical motor hardware."""
from concurrent.futures import Future
from types import SimpleNamespace as NS
import pytest

from ackermann_adaptive_controller.input_health import OdomHealth
from ackermann_adaptive_controller.delivery import Delivery
from ackermann_adaptive_controller.core import AdaptiveCore


class FakeParameterClient:
    """Stands in for rclpy's AsyncParameterClient; records (request, future)."""
    def __init__(self, calls):
        self.calls = calls

    def services_are_ready(self):
        return True

    def get_parameters(self, names):
        f = Future(); self.calls.append((NS(names=names), f)); return f

    def set_parameters(self, params):
        f = Future()
        self.calls.append((NS(parameters=[p.to_parameter_msg() for p in params]), f))
        return f


def odom(stamp=10., frame='odom'):
    return NS(header=NS(stamp=NS(sec=int(stamp),nanosec=int(round((stamp%1)*1e9))),frame_id=frame),
              child_frame_id='base_link',pose=NS(pose=NS(position=NS(x=0.,y=0.,z=0.),orientation=NS(x=0.,y=0.,z=0.,w=1.))))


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


def test_invalid_command_revokes_previous_output_immediately():
    from ackermann_adaptive_controller.node import AckermannAdaptiveController
    zero=[]
    n=NS(active=True,cmd_v=.3,cmd_w=0.,out_steer=.2,out_drive=.4,last_cmd_t=1.,
         get_logger=lambda:NS(warn=lambda *_:None),_zero_burst=lambda:zero.append(True))
    AckermannAdaptiveController.on_cmd(n,NS(linear=NS(x=float('nan')),angular=NS(z=0.)))
    assert (n.cmd_v,n.out_drive,n.out_steer,n.last_cmd_t)==(0.,0.,0.,None)
    assert zero


def test_input_limits_preserve_requested_curvature():
    from ackermann_adaptive_controller.node import AckermannAdaptiveController
    n=NS(motion_speed_limit=.38,motion_yaw_rate_limit=.45)
    AckermannAdaptiveController.on_cmd(n,NS(linear=NS(x=1.),angular=NS(z=.5)))
    assert n.cmd_v==pytest.approx(.38)
    assert n.cmd_w/n.cmd_v==pytest.approx(.5)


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


def test_delivery_is_validated_and_a_disconnect_is_zero_on_the_wire():
    d=Delivery()
    def msg(t,connected=True):
        return NS(header=odom(t).header,connected=connected,command_conflict=False,steering_active=True,throttle_active=True,steering=.2,throttle=.3)
    assert d.accept(msg(10.),10.1)==(10.,.2,.3) and d.fresh(10.1)
    assert d.accept(msg(10.),10.2) is None               # not newer
    assert d.accept(msg(9.),10.2) is None                # stale
    assert d.accept(msg(10.1,False),10.2)==(10.1,0.,0.)
    assert not d.fresh(10.2)
    core=AdaptiveCore();core.external_history=True
    core.record_command(10.,.2,.3);core.record_command(10.1,0.,0.)
    assert core.command_at(9.9) is None and core.command_at(10.05)==(.2,.3)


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


def test_model_save_is_atomic_and_round_trips(tmp_path):
    import yaml
    from ackermann_adaptive_controller.node import write_atomic
    path = tmp_path / 'sub' / 'model.yaml'
    write_atomic(str(path), {'version': 4, 'x': [1.0]})
    write_atomic(str(path), {'version': 4, 'x': [2.0]})
    assert yaml.safe_load(path.read_text()) == {'version': 4, 'x': [2.0]}
    assert [p.name for p in path.parent.iterdir()] == ['model.yaml']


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


def test_after_the_clock_went_back_the_learner_runs_on_the_new_time_and_keeps_what_it_learned():
    from ackermann_adaptive_controller.node import AckermannAdaptiveController
    from plant import RobotPlant, settle_sense
    from test_throttle import stop_go
    core,plant=AdaptiveCore(),RobotPlant()
    t=settle_sense(core,plant)
    stop_go(core,plant,t,(0.3,))
    learned=core.state()
    n=NS(core=core,delivery=Delivery(),get_logger=lambda:NS(warn=lambda *_:None),
         _load_state=lambda:None)
    n.delivery.stamp=1e9                                      # on the old time base
    AckermannAdaptiveController._restart_clock(n)
    assert n.delivery.stamp is None
    assert core.state()==learned
    out=None
    for i in range(40):                                       # time starts again from 1 s
        out=core.step(1.+.1*i,0.,0.,0.,0.,0.)
    assert core.phase=='RUN' and core.twist.t==pytest.approx(4.9)
