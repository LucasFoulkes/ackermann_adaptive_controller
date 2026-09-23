"""The turning envelope only shrinks on three consistent, model-validated turns."""
import pytest

from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.policy import ENV_EVIDENCE, Policy
from ackermann_adaptive_controller.response import CurvatureEnvelope, Model


def setup():
    return CurvatureEnvelope(Policy()), Model(a0l=2.0, a0r=2.0, a0l_rev=2.0, a0r_rev=2.0)


def turn(e, m, side, maneuver, ratio=0.9, v=0.4, n=ENV_EVIDENCE):
    for _ in range(n):
        e.observe_validated(side, ratio * e.predict(m, side, v), v, m, maneuver)


def test_three_consistent_turns_per_side_confirm_and_shrink_the_envelope():
    e, m = setup()
    derated = e.max_curvature(m)
    for i in range(3):
        turn(e, m, 1, i)
        turn(e, m, -1, i)
    assert e.confirmed and e.fidelity() == pytest.approx(0.9)
    assert e.max_curvature(m) == pytest.approx(derated / 0.6 * 0.9)


def test_one_long_turn_cannot_confirm():
    e, m = setup()
    turn(e, m, 1, 1, n=10000)
    assert not e.left.confirmed


def test_the_sept_15_weak_response_cannot_poison_a_confirmed_limit():
    e, m = setup()
    for i in range(3):
        turn(e, m, 1, i)
        turn(e, m, -1, i)
    before = e.state()
    for i in range(30):
        turn(e, m, 1, 100 + i, ratio=0.10258356976262471, n=100)
    assert e.state() == before


def test_wrong_sign_inconsistent_or_interrupted_turns_do_not_confirm():
    e, m = setup()
    for i, r in enumerate([0.76, 1.24, 0.76]):
        turn(e, m, 1, i, ratio=r)
    for i in range(3):
        turn(e, m, -1, 10 + i, ratio=-1.0)
    assert not e.left.confirmed and not e.right.confirmed
    e, m = setup()
    for i in range(2):
        turn(e, m, 1, i)
    e.interrupt_validation()
    turn(e, m, 1, 3)
    m.a0l = 2.2                                   # a new published model: start over
    turn(e, m, 1, 4)
    assert not e.left.confirmed


def test_confirmed_limits_survive_a_restart():
    core = AdaptiveCore()
    for i in range(3):
        turn(core.envelope, core.model, 1, i)
        turn(core.envelope, core.model, -1, i)
    again = AdaptiveCore()
    assert again.load_state(core.state()) and again.envelope.confirmed


def test_steering_cells_must_agree_on_the_servo():
    from ackermann_adaptive_controller.math_utils import sane_gain_cells
    assert sane_gain_cells([1.9, -0.09, 1.4, 1.6], 1.25) == [1.9, 1.25, 1.4, 1.6]   # minority sign
    assert sane_gain_cells([2.17, -4.55, -2.50, 4.32], 1.25)[1:3] == [1.25, 1.25]  # a tie: the prior
    assert sane_gain_cells([-1.3, -1.2, -1.0, -1.1], 1.25) == [-1.3, -1.2, -1.0, -1.1]  # inverted servo
    assert sane_gain_cells([2.4, 0.15, 2.2, 1.7], 1.25)[1] == 2.2                   # collapsed cell
