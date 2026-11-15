"""Full-lock turning limits: measured per cell (direction x side) from hard
steering during normal driving; the model's prediction until a cell is driven."""
import pytest

from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.math_utils import sane_gain_cells
from ackermann_adaptive_controller.policy import LOCK_EVIDENCE, Policy
from ackermann_adaptive_controller.response import Model, TurningLimit
from plant import RobotPlant, drive, settle_sense


def limit_and_model():
    return TurningLimit(Policy()), Model(a0l=2.0, a0r=2.0, a0l_rev=2.0, a0r_rev=2.0)


def test_an_undriven_cell_uses_the_models_full_lock_undiminished():
    t, m = limit_and_model()
    assert t.max_curvature(m, 0.0) == pytest.approx(2.0)
    assert not t.confirmed


def test_hard_steering_measures_each_cell_on_its_own():
    t, m = limit_and_model()
    for _ in range(LOCK_EVIDENCE):
        t.observe(0.8, 0.8 * 2.4, 0.3)          # left turns tighter than the model says
        t.observe(-0.9, -0.9 * 1.5, 0.3)        # right less tight
    assert t.confirmed
    r = t.radii(m)
    assert r['left'] == (pytest.approx(1 / 2.4), True)
    assert r['right'] == (pytest.approx(1 / 1.5), True)
    assert r['left_rev'] == (pytest.approx(0.5), False)       # reverse: not driven yet
    assert t.min_turning_radius(m, 0.0) == pytest.approx(1 / 1.5)   # the worst cell


def test_half_steering_counts_toward_the_lock():
    """The planner pairs this car's tightest cell (forward left) with a wider
    one, so its arcs need ~55% steering there; that must still measure it."""
    t, m = limit_and_model()
    for _ in range(LOCK_EVIDENCE):
        t.observe(0.55, 0.55 * 2.3, 0.3)
    assert t.cells['left'].confirmed and t.lock(m, 'left') == pytest.approx(2.3)


def test_gentle_steering_wrong_way_turns_and_one_slip_do_not_count():
    t, m = limit_and_model()
    for _ in range(3 * LOCK_EVIDENCE):
        t.observe(0.3, 0.3 * 1.0, 0.3)          # gentle: says nothing about lock
        t.observe(0.9, -0.5, 0.3)               # turning against the servo: not steering
    assert not t.cells['left'].vals
    for _ in range(LOCK_EVIDENCE):
        t.observe(0.9, 0.9 * 2.0, 0.3)
    t.observe(0.9, 0.9 * 0.2, 0.3)              # one slip
    assert t.lock(m, 'left') == pytest.approx(2.0)


def test_the_limit_is_learned_while_driving_and_survives_a_restart():
    """A car whose right lock is weaker than its model: turning hard right
    saturates the steering, and the measured limit replaces the model's."""
    core, plant = AdaptiveCore(), RobotPlant()
    plant.a0_right = 0.8 * plant.a0
    t = settle_sense(core, plant)
    for w in (0.3, -0.3, 0.6, -0.6, 0.9, -0.9):
        _, t = drive(core, plant, lambda s, w=w: (0.3, w), 12.0, t0=t)
    assert core.turning.cells['right'].confirmed
    true_right = plant.a0_right - plant.a1      # |a1 - a0_right| at full right lock (slow)
    assert core.turning.lock(core.model, 'right') == pytest.approx(true_right, rel=0.2)
    again = AdaptiveCore()
    assert again.load_state(core.state())
    assert again.turning.state() == core.turning.state()


def test_steering_cells_must_agree_on_the_servo():
    assert sane_gain_cells([1.9, -0.09, 1.4, 1.6], 1.25) == [1.9, 1.25, 1.4, 1.6]   # minority sign
    assert sane_gain_cells([2.17, -4.55, -2.50, 4.32], 1.25)[1:3] == [1.25, 1.25]  # a tie: the prior
    assert sane_gain_cells([-1.3, -1.2, -1.0, -1.1], 1.25) == [-1.3, -1.2, -1.0, -1.1]  # inverted servo
    assert sane_gain_cells([2.4, 0.15, 2.2, 1.7], 1.25)[1] == 2.2                   # collapsed cell


def test_cells_follow_the_turn_and_the_travel_direction():
    t, m = limit_and_model()
    assert (t.cell(1.0, 0.3), t.cell(-1.0, 0.3)) == ('left', 'right')
    assert (t.cell(1.0, -0.3), t.cell(-1.0, -0.3)) == ('left_rev', 'right_rev')
    for _ in range(LOCK_EVIDENCE):
        t.observe(0.8, 0.8 * 2.5, 0.3)
    assert t.side_radii(m) == pytest.approx(dict(forward_left=0.4, forward_right=0.5,
                                                 reverse_left=0.5, reverse_right=0.5))
    t.prior_a0 = -1.25                          # a servo wired the other way round
    assert t.cell(1.0, 0.3) == 'right'


def test_a_weak_side_does_not_keep_the_strong_side_from_being_measured():
    """Every turn used to be capped at the worst cell's curvature: once the
    weak right side was known, left turns never passed ~half steering, so
    the left lock was never measured. The right is learned first here, as
    on the robot (its right turns about half as tight as its left)."""
    core, plant = AdaptiveCore(), RobotPlant()
    plant.a0_right = 0.55 * plant.a0
    t = settle_sense(core, plant)
    for w in (-0.3, -0.6, -0.9):
        _, t = drive(core, plant, lambda s, w=w: (0.3, w), 12.0, t0=t)
    assert core.turning.cells['right'].confirmed and not core.turning.cells['left'].vals
    for w in (0.6, 0.9):
        _, t = drive(core, plant, lambda s, w=w: (0.3, w), 12.0, t0=t)
    assert core.turning.cells['left'].confirmed
    radii = core.turning.side_radii(core.model)
    assert radii['forward_left'] < 0.7 * radii['forward_right']


def test_a_turn_asked_tighter_than_the_limit_gets_full_lock():
    """The cell's limit and the model's gain are two estimates: where the gain is the higher
    (2026-11-15, forward left: limit 1.44 1/m, gain 2.2) the inverse of the capped curvature stopped
    at 0.66-0.74 of the steering however long full lock was asked, and the lock was never driven."""
    core = AdaptiveCore()
    limit = core.turning.curvature_limit(core.model, 'left', 0.4)
    within = core._steer(0.0, 0.4, 0.4 * 0.8 * limit, 0.07)
    assert within == pytest.approx(0.8, abs=0.02)
    assert core._steer(0.0, 0.4, 0.4 * 2.0 * limit, 0.07) == 1.0
    assert core._steer(0.0, 0.4, -0.4 * 2.0 * limit, 0.07) == -1.0
    assert core._steer(0.0, -0.4, 0.4 * 2.0 * limit, 0.07) == -1.0     # backing: the other side of the servo


def test_the_trim_does_not_step_the_steering_across_straight_ahead():
    """Two cells trimmed opposite ways, each at its limit: crossing the middle moved the steering
    by a quarter of its travel at once (2026-11-15)."""
    core = AdaptiveCore()
    core._iw_cells = {(1.0, 1.0): core.policy.iw_max, (1.0, -1.0): -core.policy.iw_max}
    left, right = core._steer(0.0, 0.4, 0.4 * 0.005, 0.07), core._steer(0.0, 0.4, -0.4 * 0.005, 0.07)
    assert abs(left - right) < 0.03
    limit = core.turning.curvature_limit(core.model, 'left', 0.4)
    trimmed = core._steer(0.0, 0.4, 0.4 * 0.6 * limit, 0.07)             # away from the middle it is all there
    assert trimmed == pytest.approx((0.6 * limit + core.policy.iw_max) / core.prior_a0, abs=0.01)
