import yaml
import pytest
from types import SimpleNamespace as NS
from ackermann_adaptive_controller.capability_bootstrap import turning_limits
from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.policy import Policy
from ackermann_adaptive_controller.nav2_capability import TurningCapability


def test_bootstrap_uses_controller_prior_when_no_recording_exists(tmp_path):
    params={'state_file':str(tmp_path/'missing.yaml'),'prior_a0':2.,'radius_push_margin':1.2}
    limits=turning_limits(params)
    c=AdaptiveCore(Policy(prior_a0=2.,radius_push_margin=1.2))
    assert limits['controller_radius']==pytest.approx(c.envelope.min_turning_radius(c.model))
    other=turning_limits(dict(params,prior_a0=3.))
    assert other['controller_radius']!=limits['controller_radius']


def test_bootstrap_uses_saved_model_not_a_nav2_constant(tmp_path):
    p=Policy(validate_lat=True)
    c=AdaptiveCore(p)
    state=c.state();state['lateral']=[2.6,2.2,2.,1.8,0.,0.];state['n_lat']=100
    path=tmp_path/'model.yaml';path.write_text(yaml.safe_dump(state))
    expected=AdaptiveCore(p);assert expected.load_state(state)
    limits=turning_limits({'state_file':str(path),'validate_lat':True})
    assert limits['source']=='saved_controller_model'
    assert limits['controller_radius']==pytest.approx(expected.envelope.min_turning_radius(expected.model))
    assert limits['planner_radius']==pytest.approx(limits['controller_radius']*p.radius_push_margin)


def test_unconfirmed_working_model_updates_nav2_in_both_directions():
    radius=[1.]
    node=NS(core=NS(envelope=NS(confirmed=False,min_turning_radius=lambda _:radius[0]),model=None,
                   stop_horizon=lambda:None,policy=NS(radius_push_margin=1.2)),
            pub_radius=NS(publish=lambda _:None))
    cap=TurningCapability(node,dict(publish_turning_radius=True,
        planner_server='/planner',planner_radius_param='radius',
        controller_server='/controller',controller_radius_param='radius',
        radius_filter_alpha=1.,radius_rel_change=.1,radius_abs_change=.05))
    sent=[]
    def send(target,value):
        sent.append((target,value));cap.confirmed[target]=value;cap.confirmed_at[target]=float('inf')
    cap._send=send
    for r in [1.,2.,.5]:
        radius[0]=r;cap.tick()
        assert sent[-2:]==[(('/planner','radius'),pytest.approx(r*1.2)),(('/controller','radius'),pytest.approx(r))]
