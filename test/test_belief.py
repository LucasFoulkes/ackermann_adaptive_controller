"""Learn until it makes sense, then hold still; learn again only when
reality keeps disagreeing (belief.py), for every learner."""
import pytest

from ackermann_adaptive_controller.belief import Belief
from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.policy import LOCK_EVIDENCE, SETTLE_RECENT, Policy
from ackermann_adaptive_controller.response import Model, TurningLimit
from plant import RobotPlant, drive, settle_sense


def test_it_settles_only_when_confident_and_right():
    b = Belief()
    for _ in range(2 * SETTLE_RECENT):
        assert b.observe(0.5, confident=False) is None     # right, but not sure yet
    assert not b.settled
    for _ in range(2 * SETTLE_RECENT):
        b.observe(3.0, confident=True)                      # sure, but missing
    assert not b.settled
    events = [b.observe(0.5, confident=True) for _ in range(SETTLE_RECENT)]
    assert 'settled' in events and b.settled


def test_one_odd_observation_is_not_weird_but_a_run_is():
    b = Belief()
    for _ in range(SETTLE_RECENT):
        b.observe(0.3, confident=True)
    assert b.settled
    assert b.observe(10.0) is None                          # one wild miss
    for _ in range(30):
        assert b.observe(0.8) is None                       # normal noise drains it
    events = [b.observe(3.0) for _ in range(20)]
    assert 'reopened' in events and not b.settled and b.reopened == 1


def steady(core, plant, t, speeds, on=10.0, off=3.0, w=0.0):
    for v in speeds:
        _, t = drive(core, plant, lambda s, v=v: (v, w), on, t0=t)
        _, t = drive(core, plant, lambda s: (0.0, 0.0), off, t0=t)
    return t


def test_a_settled_hold_curve_holds_still_and_notices_new_ground():
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    t = steady(core, plant, t, (0.3, 0.45, 0.35, 0.4, 0.3, 0.5, 0.35, 0.4))
    curve = core.hold[1.0]
    assert curve.belief.settled
    frozen = list(curve.fit.theta)
    t = steady(core, plant, t, (0.35, 0.45), on=15.0)
    assert curve.fit.theta == frozen                        # the same car: nothing moves
    plant.kinetic *= 1.6                                     # soft ground: harder to roll...
    plant.static *= 1.6                                      # ...and to break free
    t = steady(core, plant, t, (0.35,) * 3)
    assert not curve.belief.settled                          # "this is weird": learning again
    assert any(what == 'hold curve (forward)' and 'stopped 3 times' in msg for what, msg in core.events)


@pytest.mark.xfail(strict=True, reason=(
    'known limit until the acceleration per wire is learned (phase 2): after a big ground change '
    'the car creeps and stalls, so no steady window forms and the restarts are from a creep, not '
    'rest (breakaway unchanged); the curve re-opens but nothing says how far to raise it. The '
    'committed controller fails this the same way (it never even notices).'))
def test_new_ground_is_relearned():
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    t = steady(core, plant, t, (0.3, 0.45, 0.35, 0.4, 0.3, 0.5, 0.35, 0.4))
    before = core.hold_wire(1.0, 0.35)
    plant.kinetic *= 1.6
    plant.static *= 1.6
    t = steady(core, plant, t, (0.35,) * 6)
    assert core.hold_wire(1.0, 0.35) > before + 0.1


def test_the_steering_model_stays_put_until_the_steering_really_changes():
    """Its training fit keeps learning in the background; the model control
    uses changes only when a candidate predicts clearly better AND differs
    meaningfully."""
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)

    def turns(t, rounds):
        for _ in range(rounds):
            for w in (0.3, -0.3, 0.5, -0.5):
                _, t = drive(core, plant, lambda s, w=w: (0.3, w), 8.0, t0=t)
        return t
    t = turns(t, 4)
    learned = list(core.lat_pub)
    t = turns(t, 3)
    assert core.lat_pub == learned                          # the same car: it stays put
    plant.a0 *= 0.7                                          # a slipping servo horn
    t = turns(t, 6)
    assert core.lat_pub[0] < 0.85 * learned[0]               # the weaker steering, taken on
    assert any(what == 'steering model' and msg.startswith('replaced') for what, msg in core.events)


def test_a_settled_lock_restarts_from_the_turns_that_disagree():
    t, m = TurningLimit(Policy()), Model(a0l=2.0, a0r=2.0, a0l_rev=2.0, a0r_rev=2.0)
    events = [t.observe(0.8, 0.8 * (2.0 + 0.02 * (i % 3)), 0.3) for i in range(LOCK_EVIDENCE + SETTLE_RECENT)]
    assert 'settled' in events and t.beliefs['left'].settled
    t.observe(0.8, 0.8 * 3.0, 0.3)                           # one slip-free outlier
    assert t.lock(m, 'left') == pytest.approx(2.02, abs=0.03)
    events = [t.observe(0.8, 0.8 * 1.6, 0.3) for _ in range(6)]   # the linkage bent
    assert 'reopened' in events
    assert t.cells['left'].value == pytest.approx(1.6, abs=0.1)


def test_what_is_settled_stays_settled_across_a_restart():
    core, plant = AdaptiveCore(), RobotPlant()
    t = settle_sense(core, plant)
    t = steady(core, plant, t, (0.3, 0.45, 0.35, 0.4, 0.3, 0.5, 0.35, 0.4))
    assert core.hold[1.0].belief.settled
    again = AdaptiveCore()
    assert again.load_state(core.state())
    assert again.hold[1.0].belief.settled
    assert sum(again.hold[1.0].fit.P, []) == pytest.approx(sum(core.hold[1.0].fit.P, []))   # its confidence too
