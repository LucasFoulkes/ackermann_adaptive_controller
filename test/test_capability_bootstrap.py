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
    assert limits['controller_radius']==pytest.approx(c.turning.min_turning_radius(c.model))
    other=turning_limits(dict(params,prior_a0=3.))
    assert other['controller_radius']!=limits['controller_radius']


def test_bootstrap_uses_saved_model_not_a_nav2_constant(tmp_path):
    p=Policy()
    c=AdaptiveCore(p)
    state=c.state();state['lateral']=[2.6,2.2,2.,1.8,0.,0.];state['n_lat']=100
    path=tmp_path/'model.yaml';path.write_text(yaml.safe_dump(state))
    expected=AdaptiveCore(p);assert expected.load_state(state)
    limits=turning_limits({'state_file':str(path),'validate_lat':True})  # unknown keys ignored
    assert limits['source']=='saved_controller_model'
    assert limits['controller_radius']==pytest.approx(expected.turning.min_turning_radius(expected.model))
    sides=expected.turning.side_radii(expected.model)
    assert limits['controller_radii']==pytest.approx(sides)
    assert limits['controller_radius']==pytest.approx(max(sides.values()))
    assert limits['planner_radii']=={k:pytest.approx(r*p.radius_push_margin) for k,r in sides.items()}


def test_unconfirmed_working_model_updates_nav2_in_both_directions(tmp_path):
    from ackermann_adaptive_controller import nav2_lattice
    cap=TurningCapability(NS(),dict(publish_turning_radius=True,
        planner_server='/planner',planner_lattice_param='lattice',
        controller_server='/controller',controller_radius_param='radius',
        radius_filter_alpha=1.,radius_rel_change=.1,radius_abs_change=.05,radius_push_margin=1.2))
    cap._launched_with(nav2_lattice.write({s:1.2 for s in TurningCapability.SIDES},.05,tmp_path))
    sent=[]
    def send(target,value,*_):
        sent.append((target,value));cap.confirmed[target]=value;cap.confirmed_at[target]=float('inf')
    cap._send=send
    for r in [1.,2.,.5]:
        cap.tick(dict(forward_left=r,forward_right=r,reverse_left=r,reverse_right=r))
        assert sent[-4][1]==pytest.approx(r)
        if r!=1.:                                # 1.0 * 1.2 is the lattice it was launched with
            meta=__import__('json').load(open(sent[-1][1]))['lattice_metadata']
            assert sent[-1][0]==('/planner','lattice')
            assert (meta['left_turning_radius'],meta['right_turning_radius'])==pytest.approx((r*1.2,r*1.2))


def test_the_planner_lattice_follows_each_side_with_hysteresis(tmp_path):
    import json
    from ackermann_adaptive_controller import nav2_lattice
    cap=TurningCapability(NS(get_logger=lambda:NS(info=lambda *_:None)),dict(publish_turning_radius=True,
        planner_server='/planner',planner_lattice_param='lattice',controller_server='',controller_radius_param='',
        radius_filter_alpha=1.,radius_rel_change=.1,radius_abs_change=.05,radius_push_margin=1.2))
    launched=nav2_lattice.write(dict(forward_left=.6,reverse_right=.6,forward_right=1.2,reverse_left=1.08),.05,tmp_path)
    cap._launched_with(launched)
    assert cap.confirmed[('/planner','lattice')]==launched   # the launch's file is already current
    sent=[]
    cap._send=lambda target,value,*_:sent.append(value)
    # Travel-left arcs: forward left or reverse right, the wider; travel-right: forward right or reverse left.
    cap.tick(dict(forward_left=.5,reverse_right=.52,forward_right=1.,reverse_left=.9))
    assert not sent                                           # reverse right 0.624 vs 0.6: within the thresholds
    cap.tick(dict(forward_left=.5,reverse_right=.8,forward_right=1.,reverse_left=.9))
    meta=json.load(open(sent[-1]))['lattice_metadata']
    assert meta['steering_radii']==pytest.approx(dict(forward_left=.6,reverse_right=.96,forward_right=1.2,reverse_left=1.08))
    assert (meta['left_turning_radius'],meta['right_turning_radius'])==pytest.approx((.96,1.2))
    assert meta['turning_radius']==pytest.approx(1.2) and meta['grid_resolution']==.05
    assert sent[-1].startswith(str(tmp_path))


def test_bootstrap_falls_back_to_the_prior_on_a_profile_that_cannot_load(tmp_path):
    """n_lat: .inf raised OverflowError out of load_state, and the launch with it."""
    state=AdaptiveCore().state();state['n_lat']=float('inf')
    path=tmp_path/'model.yaml';path.write_text(yaml.safe_dump(state))
    assert '.inf' in path.read_text()
    assert turning_limits({'state_file':str(path)})['source']=='controller_prior'
