"""Learned response snapshot, full-lock turning limits and throttle dead band."""
import statistics
from collections import deque
from dataclasses import dataclass

from .belief import Belief
from .math_utils import finite, clamp, sgn, sane_gain_cells
from .policy import (LOCK_EVIDENCE,
                     LOCK_QS, SPAN_FLOOR)


@dataclass
class Model:
    """What has been learned about steering, for control, turning limits, logging."""

    a0l: float = 0.0        # steering gain, forward, left  (qs > 0)
    a0r: float = 0.0        # steering gain, forward, right (qs < 0)
    a0l_rev: float = 0.0    # steering gain, reverse, left
    a0r_rev: float = 0.0    # steering gain, reverse, right
    a1: float = 0.0         # curvature at zero steering (trim)
    a2: float = 0.0         # understeer: gain change per (m/s)^2
    n_lat: int = 0

    @property
    def a0(self):
        """Mean forward steering gain, for reporting."""
        return 0.5 * (self.a0l + self.a0r)

    def a0_cell(self, qs, v):
        if v >= 0.0:
            return self.a0l if qs >= 0.0 else self.a0r
        return self.a0l_rev if qs >= 0.0 else self.a0r_rev


class _Window:
    """Median of the last samples: one glitch cannot move it, and old
    evidence (a surface the robot has left) ages out."""

    def __init__(self, evidence, span=3):
        self.evidence = evidence
        self.vals = deque(maxlen=max(evidence * span, 30))

    def add(self, x):
        self.vals.append(x)

    @property
    def confirmed(self):
        return len(self.vals) >= self.evidence

    @property
    def value(self):
        return statistics.median(self.vals) if self.vals else None

    def load(self, vals, lo, hi):
        """Restore persisted samples if all lie in (lo, hi]; else keep empty."""
        if isinstance(vals, list) and all(finite(v) and lo < v <= hi for v in vals):
            self.vals = deque(vals[-self.vals.maxlen:], maxlen=self.vals.maxlen)
            return True
        return False


class MedianBelief:
    """A measured quantity: the median of its samples, settled (belief.py)
    once confirmed and agreeing. A settled one only checks new samples; a
    run of disagreeing ones restarts it from what they measured."""

    def __init__(self, evidence, span=3):
        self.window = _Window(evidence, span)
        self.belief = Belief()
        self._checked = deque(maxlen=max(evidence * span, 30))

    @property
    def confirmed(self):
        return self.window.confirmed

    @property
    def value(self):
        return self.window.value

    def observe(self, x):
        """One sample. Returns 'settled', 'reopened' or None."""
        z = self._z(x)
        if self.belief.settled:
            self._checked.append(x)        # the current run of surprises
            event = self.belief.observe(z)
            if event == 'reopened':        # restart from what those samples measured
                self.window.vals = deque(self._checked, maxlen=self.window.vals.maxlen)
            if event == 'reopened' or self.belief.cusum == 0.0:
                self._checked.clear()
            return event
        self.window.add(x)
        return self.belief.observe(z, self.window.confirmed)

    def _z(self, x):
        """How far a sample is from the median, in robust spreads."""
        vals = self.window.vals
        if not vals:
            return 0.0
        m = self.window.value
        mad = statistics.median(abs(v - m) for v in vals)
        return (x - m) / max(1.4826 * mad, 0.05 * abs(m), 1e-9)


class TurningLimit:
    """How tightly the car turns at full lock, measured per cell (travel
    direction x steering side): Ackermann geometry says the lock radius is
    the same both ways, but linkages are rarely symmetric and slip differs.

    Each settled sample steered hard (|steering| >= LOCK_QS) gives the lock
    curvature |curvature| / |steering| (near lock the geometry is close to
    linear); a cell's limit is the median of its recent samples, so one slip
    cannot move it. A cell not yet driven hard uses the steering model's own
    full-lock prediction, undiminished: the planner then asks for turns the
    model believes in, and a car that cannot make them saturates its steering
    and measures what it really gets. A confirmed cell whose samples agree
    settles (belief.py): later hard turns only check it, and a run of
    disagreeing ones restarts the cell from what those turns measured."""

    KEYS = ('left', 'right', 'left_rev', 'right_rev')
    # Planner-facing names: travel direction and the side the car turns to
    # (curvature = yaw rate / speed > 0 is left, whichever way it travels).
    SIDES = {'forward_left': (1.0, 1.0), 'forward_right': (1.0, -1.0),
             'reverse_left': (-1.0, 1.0), 'reverse_right': (-1.0, -1.0)}

    def __init__(self, policy):
        self.p = policy
        self._cells = {key: MedianBelief(LOCK_EVIDENCE) for key in self.KEYS}
        self.cells = {key: m.window for key, m in self._cells.items()}
        self.beliefs = {key: m.belief for key, m in self._cells.items()}
        self.v_op = 0.0                  # speed the model's prediction is taken at
        self.prior_a0 = policy.prior_a0  # signed once the servo sign is known

    @staticmethod
    def key(qs, v):
        return ('left' if qs >= 0.0 else 'right') + ('_rev' if v < 0.0 else '')

    def cell(self, kappa, v):
        """The cell whose steering gives curvature of kappa's sign travelling v's way."""
        return self.key((sgn(kappa) or 1.0) * sgn(self.prior_a0), v)

    def observe(self, qs, kappa, v):
        """One settled sample. Only hard steering, turning the way the servo
        turns, counts -- and not a steering that barely turns the car: that
        is a dead servo or linkage (the same threshold the controller uses),
        not how tightly this car turns. Returns the cell's belief change
        ('settled', 'reopened') or None."""
        if not finite(qs, kappa, v) or abs(qs) < LOCK_QS or not v:
            return None
        if kappa * qs * sgn(self.prior_a0) <= 0.0 or abs(kappa) / abs(qs) < self.p.den_min:
            return None
        return self._cells[self.key(qs, v)].observe(abs(kappa) / abs(qs))

    def model_lock(self, model, key, v):
        """The steering model's curvature at full lock in this cell."""
        a0c = sane_gain_cells((model.a0l, model.a0r, model.a0l_rev, model.a0r_rev),
                              self.prior_a0)[self.KEYS.index(key)]
        eff = a0c + model.a2 * v * v
        floor = SPAN_FLOOR * abs(a0c)
        span = eff if abs(eff) >= floor and eff * a0c > 0.0 else sgn(a0c) * floor
        side = 1.0 if key.startswith('left') else -1.0
        return abs(model.a1 + side * span)

    def lock(self, model, key, v=None):
        """Full-lock curvature of one cell: measured, else the model's."""
        w = self.cells[key]
        if w.confirmed:
            return w.value
        return self.model_lock(model, key, self.v_op if v is None else v)

    @property
    def confirmed(self):
        """Both forward sides measured."""
        return self.cells['left'].confirmed and self.cells['right'].confirmed

    def curvature_limit(self, model, key, v=None):
        """One cell's full-lock curvature, within the radius bounds."""
        kappa = self.lock(model, key, v)
        if not finite(kappa):
            kappa = 0.0
        return clamp(kappa, 1.0 / self.p.radius_ceiling, 1.0 / self.p.radius_floor)

    def max_curvature(self, model, v=None):
        """The worst cell's full-lock curvature: what one radius for every
        direction and side has to be."""
        return min(self.curvature_limit(model, key, v) for key in self.KEYS)

    def min_turning_radius(self, model, v=None):
        return 1.0 / self.max_curvature(model, v)

    def side_radii(self, model):
        """Full-lock radius per travel direction and turning side (SIDES)."""
        return {name: 1.0 / self.curvature_limit(model, self.cell(kappa, d))
                for name, (d, kappa) in self.SIDES.items()}

    def radii(self, model):
        """Each cell's full-lock radius, and whether it was measured."""
        return {key: (1.0 / max(self.lock(model, key), 1e-6), self.cells[key].confirmed)
                for key in self.KEYS}

    def state(self):
        d = {key: list(self.cells[key].vals) for key in self.KEYS}
        d['beliefs'] = {key: self.beliefs[key].state_dict() for key in self.KEYS}
        return d

    def load(self, d):
        if not isinstance(d, dict):
            return False
        vals = {key: d.get(key, []) for key in self.KEYS}
        if not all(isinstance(v, list) and all(finite(x) and x > 0.0 for x in v)
                   for v in vals.values()):
            return False
        for key in self.KEYS:
            self.cells[key].load(vals[key], 0.0, float('inf'))
        beliefs = d.get('beliefs')
        for key in self.KEYS:
            if isinstance(beliefs, dict):
                self.beliefs[key].load(beliefs.get(key))
        return True
