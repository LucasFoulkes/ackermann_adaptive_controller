"""Learned response snapshot, turning envelope and throttle dead band."""
import statistics
from collections import deque
from dataclasses import dataclass

from .math_utils import finite, clamp, sgn, sane_gain_cells
from .policy import (DEADBAND_EVIDENCE, DEADBAND_MAX, DEADBAND_TRUST, ENV_DERATE,
                     ENV_EVIDENCE, ENV_QS_THRESHOLD, SPAN_FLOOR)


@dataclass
class Model:
    """What has been learned, for control, envelope, logging."""

    a0l: float = 0.0        # steering gain, forward, left  (qs > 0)
    a0r: float = 0.0        # steering gain, forward, right (qs < 0)
    a0l_rev: float = 0.0    # steering gain, reverse, left
    a0r_rev: float = 0.0    # steering gain, reverse, right
    a1: float = 0.0         # curvature at zero steering (trim)
    a2: float = 0.0         # understeer: gain change per (m/s)^2
    b0: float = 0.0         # acceleration per unit throttle
    b1: float = 0.0         # constant acceleration bias
    b2: float = 0.0         # drag, per v|v|
    b3: float = 0.0         # Coulomb friction, per sgn(v)
    n_lat: int = 0
    n_lon: int = 0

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


class CurvatureEnvelope:
    """How tightly the vehicle really turns at full lock.

    Learned per travel direction and steering side as the ratio of achieved
    to model-predicted curvature near lock (a ratio, so it is speed-correct
    through the model's understeer term). Evidence must come from three
    separate settled turns that agree with the published model within 25%
    and with each other within 0.15; one long turn, wrong-sign or much
    weaker turns never shrink the envelope (sustained ratios near 0.10
    once grew the planner radius from 0.69 m to 5.9 m). Until confirmed, the
    model's extrapolation is derated: a larger, conservative radius.
    """

    KEYS = ('left', 'right', 'left_rev', 'right_rev')

    def __init__(self, policy):
        self.p = policy
        for key in self.KEYS:
            setattr(self, key, _Window(ENV_EVIDENCE))
        self.v_op = 0.0                  # speed the radius is quoted at
        self.prior_a0 = policy.prior_a0  # signed once the servo sign is known
        self.interrupt_validation()

    @staticmethod
    def predict(model, qs, v):
        return qs * (model.a0_cell(qs, v) + model.a2 * v * v) + model.a1

    def interrupt_validation(self):
        """Forget uncommitted turns; accepted limits stay."""
        self._validation_model = None
        self._turn_token = None
        self._turn_rows = []
        self._turn_done = False
        self._turns = {key: deque(maxlen=3) for key in self.KEYS}

    def observe_validated(self, qs, kappa, v, model, maneuver):
        """One accepted near-lock sample of the settled maneuver ``maneuver``."""
        if not finite(qs, kappa, v) or abs(qs) < ENV_QS_THRESHOLD:
            return False
        signature = (model.a0l, model.a0r, model.a0l_rev, model.a0r_rev, model.a1, model.a2)
        if signature != self._validation_model:
            self.interrupt_validation()
            self._validation_model = signature
        key = ('left' if qs >= 0 else 'right') + ('_rev' if v < 0 else '')
        token = (maneuver, key)
        if token != self._turn_token:
            self._turn_token, self._turn_rows, self._turn_done = token, [], False
        predicted = self.predict(model, qs, v)
        if not finite(predicted) or abs(predicted) < 1e-3:
            return False
        ratio = kappa / predicted
        if not finite(ratio) or not 0.75 <= ratio <= 1.25:
            # Disagreement belongs to steering-model learning, not here.
            self._turn_rows = []
            self._turns[key].clear()
            self._turn_done = True
            return False
        if self._turn_done:
            return False
        self._turn_rows.append(ratio)
        if len(self._turn_rows) < ENV_EVIDENCE:
            return False
        self._turn_done = True
        turns = self._turns[key]
        turns.append(tuple(self._turn_rows))
        means = [sum(rows) / len(rows) for rows in turns]
        if len(turns) < 3 or max(means) - min(means) > 0.15:
            return False
        window = getattr(self, key)
        window.vals.clear()
        window.vals.extend([r for rows in turns for r in rows][-window.vals.maxlen:])
        return True

    @property
    def confirmed(self):
        return self.left.confirmed and self.right.confirmed

    def fidelity(self):
        """Worst-direction achieved/predicted ratio at full lock, or None."""
        if not self.confirmed:
            return None
        return min([self.left.value, self.right.value]
                   + [w.value for w in (self.left_rev, self.right_rev) if w.confirmed])

    def max_curvature(self, model, v=None, derate=True):
        """Curvature reachable at full lock in the WORST of the four cells
        (Smac plans forward and reverse arcs with one radius), at speed v
        (default: the operating speed). ``derate=False`` is for the
        controller's own clamp: derated, it would keep the steering below
        the evidence threshold and the envelope could never confirm."""
        v = self.v_op if v is None else v
        cells = sane_gain_cells((model.a0l, model.a0r, model.a0l_rev, model.a0r_rev),
                                self.prior_a0)
        vv = model.a2 * v * v

        def span(a0c):
            eff = a0c + vv
            floor = SPAN_FLOOR * abs(a0c)
            return eff if abs(eff) >= floor and eff * a0c > 0.0 else sgn(a0c) * floor

        kappa = min(abs(model.a1 + span(cells[0])), abs(model.a1 - span(cells[1])),
                    abs(model.a1 + span(cells[2])), abs(model.a1 - span(cells[3])))
        if not finite(kappa):
            kappa = 0.0
        ratio = self.fidelity()
        if ratio is None:
            kappa *= ENV_DERATE if derate else 1.0
        else:
            kappa *= min(ratio, 1.0)   # evidence only ever shrinks the model
        return clamp(kappa, 1.0 / self.p.radius_ceiling, 1.0 / self.p.radius_floor)

    def min_turning_radius(self, model, v=None):
        return 1.0 / self.max_curvature(model, v)

    def state(self):
        return {key: list(getattr(self, key).vals) for key in self.KEYS}

    def load(self, d):
        if not isinstance(d, dict):
            return False
        # Legacy files have no reverse windows; never invent them.
        vals = {key: d.get(key, [] if key.endswith('_rev') else None) for key in self.KEYS}
        if not all(isinstance(v, list) and all(finite(x) and x >= 0.0 for x in v)
                   for v in vals.values()):
            return False
        for key in self.KEYS:
            getattr(self, key).load(vals[key], -1.0, float('inf'))
        return True


class DeadBand:
    """Throttle below which the wheels do not turn, learned from starts.

    A SLOW start (wheels turning DEADBAND_SLOW_START after the wire came
    on) measures the breakaway; a fast one only bounds it from above. Per
    direction: long medians of both, plus the last few starts of each
    (``recent``), which is the surface under the wheels right now -- grass
    needed 0.6-0.8 wire while the long median still said 0.33.
    """

    def __init__(self):
        w = lambda: _Window(DEADBAND_EVIDENCE, span=4)
        r = lambda: deque(maxlen=DEADBAND_EVIDENCE)
        self.fwd, self.rev, self.fwd_ub, self.rev_ub = w(), w(), w(), w()
        self.fwd_recent, self.rev_recent, self.fwd_recent_ub, self.rev_recent_ub = r(), r(), r(), r()

    def _pick(self, direction, name):
        return getattr(self, ('fwd' if direction > 0.0 else 'rev') + name)

    def observe(self, direction, wire):
        """A slow start: the |wire| that broke the wheels free."""
        if direction == 0.0 or not finite(wire) or not 0.0 < wire <= 1.0:
            return False
        self._pick(direction, '').add(wire)
        self._pick(direction, '_recent').append(wire)
        ub = self._pick(direction, '_recent_ub')
        for v in [v for v in ub if v < wire]:   # the surface got harder
            ub.remove(v)
        return True

    def observe_upper(self, direction, wire):
        """A fast start: the band is below this |wire|."""
        if direction == 0.0 or not finite(wire) or not 0.0 < wire <= 1.0:
            return False
        self._pick(direction, '_ub').add(wire)
        self._pick(direction, '_recent_ub').append(wire)
        slow = self._pick(direction, '_recent')
        for v in [v for v in slow if v > wire]:  # the surface got easier
            slow.remove(v)
        return True

    def raw(self, direction):
        """Breakaway estimate: slow-start median, else the smallest of
        enough fast-start bounds, else None."""
        w, ub = self._pick(direction, ''), self._pick(direction, '_ub')
        if w.confirmed:
            return w.value
        return min(ub.vals) if ub.confirmed else None

    def value(self, direction):
        """Derated breakaway: never enough to move the car on its own."""
        r = self.raw(direction)
        return 0.0 if r is None else clamp(DEADBAND_TRUST * r, 0.0, DEADBAND_MAX)

    def recent(self, direction):
        """Breakaway on the current surface, from the last few starts; None
        until two starts of either kind (one is a glitch candidate)."""
        slow, fast = self._pick(direction, '_recent'), self._pick(direction, '_recent_ub')
        if len(slow) + len(fast) < 2:
            return None
        estimate = statistics.median(slow) if slow else None
        if fast:
            estimate = min(fast) if estimate is None else min(estimate, min(fast))
        return estimate

    def lowest(self, direction):
        """Lowest breakaway seen (samples read high: an upper bound)."""
        vals = list(self._pick(direction, '').vals) + list(self._pick(direction, '_ub').vals)
        return min(vals) if vals else None

    NAMES = ('fwd', 'rev', 'fwd_ub', 'rev_ub', 'fwd_recent', 'rev_recent',
             'fwd_recent_ub', 'rev_recent_ub')

    def state(self):
        return {k: list(getattr(self, k) if 'recent' in k else getattr(self, k).vals)
                for k in self.NAMES}

    def load(self, d):
        if not isinstance(d, dict):
            return False
        ok = lambda v: isinstance(v, list) and all(finite(x) and 0.0 < x <= 1.0 for x in v)
        if not (ok(d.get('fwd')) and ok(d.get('rev'))):
            return False
        for k in self.NAMES:          # the rest is optional (older files)
            vals = d.get(k)
            if not ok(vals):
                continue
            if 'recent' in k:
                win = getattr(self, k)
                win.clear()
                win.extend(vals[-win.maxlen:])
            else:
                getattr(self, k).load(vals, 0.0, 1.0)
        return True
