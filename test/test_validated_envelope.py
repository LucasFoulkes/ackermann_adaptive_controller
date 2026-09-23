import pytest
from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.policy import Policy
from ackermann_adaptive_controller.response import CurvatureEnvelope, Model


def setup():
    p=Policy(validate_lat=True)
    e=CurvatureEnvelope(p)
    m=Model(a0l=2.,a0r=2.,a0l_rev=2.,a0r_rev=2.)
    return e,m


def turn(e,m,side,maneuver,ratio=.9,v=.4,n=None):
    for _ in range(n or e.p.env_evidence):
        e.observe_validated(side,ratio*e.predict(m,side,v),v,m,maneuver)


def test_one_long_turn_cannot_confirm_limit():
    e,m=setup()
    turn(e,m,1,1,n=10000)
    assert not e.left.confirmed


def test_three_consistent_maneuvers_confirm_each_direction():
    e,m=setup()
    for i in range(3):
        turn(e,m,1,i)
        turn(e,m,-1,i)
    assert e.confirmed
    assert e.fidelity()==pytest.approx(.9)


def test_recorded_ten_percent_turn_response_cannot_poison_limit():
    e,m=setup()
    for i in range(3):
        turn(e,m,1,i)
        turn(e,m,-1,i)
    before=e.state()
    for i in range(30):turn(e,m,1,100+i,ratio=.10258356976262471,n=100)
    assert e.state()==before


def test_wrong_sign_and_inconsistent_turns_do_not_confirm():
    e,m=setup()
    for i,r in enumerate([.76,1.24,.76]):turn(e,m,1,i,ratio=r)
    assert not e.left.confirmed
    for i in range(3):turn(e,m,-1,10+i,ratio=-1.)
    assert not e.right.confirmed


def test_interruption_discards_pending_turns_but_preserves_limit():
    e,m=setup()
    for i in range(2):turn(e,m,1,i)
    e.interrupt_validation()
    turn(e,m,1,3)
    assert not e.left.confirmed
    for i in [4,5]:turn(e,m,1,i)
    before=e.state()
    e.interrupt_validation()
    assert e.state()==before


def test_legacy_limits_are_not_restored_as_validated():
    c=AdaptiveCore(Policy(validate_lat=True))
    state=c.state()
    state.pop('envelope_validation_version')
    state['envelope']={k:[.1]*36 for k in ['left','right','left_rev','right_rev']}
    restored=AdaptiveCore(Policy(validate_lat=True))
    assert restored.load_state(state)
    assert not restored.envelope.confirmed
    assert restored.state()['lateral']==state['lateral']


def test_published_model_change_requires_fresh_turn_evidence():
    e,m=setup()
    for i in range(2):turn(e,m,1,i)
    m.a0l=2.2
    turn(e,m,1,3)
    assert not e.left.confirmed


def test_validated_limits_survive_reload():
    c=AdaptiveCore(Policy(validate_lat=True))
    for i in range(3):
        turn(c.envelope,c.model,1,i)
        turn(c.envelope,c.model,-1,i)
    assert c.envelope.confirmed
    state=c.state()
    restored=AdaptiveCore(Policy(validate_lat=True))
    assert restored.load_state(state)
    assert restored.envelope.state()==state['envelope']
