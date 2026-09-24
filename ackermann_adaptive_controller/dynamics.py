"""How late the car answers its commands, and how hard it accelerates.

Learned from normal driving on a rolling record. Every candidate delay is
scored on the same record; the delay in use changes only when another one
explains the record clearly better (DELAY_CLEARLY). The acceleration per
wire is taken once the record is sure of it, then settled (belief.py): new
windows only check it, and a run of misses restarts the record from fresh
windows -- a number that makes sense stays put until the car stops matching it.
"""
import math
from collections import deque

from .belief import Belief
from .math_utils import finite, sgn
from .policy import (NEUTRAL_DWELL, STOP_EVIDENCE, ACCEL_EVAL_EVERY, ACCEL_MAX_REL_SE, ACCEL_MIN_R2, ACCEL_MIN_WINDOWS,
                     ACCEL_RECORD, DELAY_CLEARLY, DELAY_EVAL_EVERY, DELAY_MIN_SAMPLES, DELAY_RECORD)

DELAYS = tuple(round(0.05 * i, 2) for i in range(17))      # candidate delays, 0 to 0.8 s


def nearest(delay):
    return min(DELAYS, key=lambda d: abs(d - delay))


def _inverse3(m):
    """Inverse of a 3x3 matrix, or None if it is singular."""
    (a, b, c), (d, e, f), (g, h, k) = m
    det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-18:
        return None
    return [[(e * k - f * h) / det, (c * h - b * k) / det, (b * f - c * e) / det],
            [(f * g - d * k) / det, (a * k - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def _line_sse(rows):
    """Residual sum of squares of y = a*x + c over (x, y) rows."""
    n = len(rows)
    if n < 3:
        return 0.0, 0
    sx = sum(x for x, _ in rows)
    sy = sum(y for _, y in rows)
    sxx = sum(x * x for x, _ in rows)
    sxy = sum(x * y for x, y in rows)
    syy = sum(y * y for _, y in rows)
    vxx, vxy, vyy = sxx - sx * sx / n, sxy - sx * sy / n, syy - sy * sy / n
    return (vyy - vxy * vxy / vxx if vxx > 1e-12 else vyy), n


class SteeringDelay:
    """Delay from the steering command to the curvature it causes.

    Each sample carries the command as it was each candidate delay earlier,
    filtered like the measured yaw rate. A candidate is scored by how well
    one line per cell (travel direction x steering side) explains curvature
    from it; transitions are what tell the delays apart."""

    def __init__(self, delay):
        self.delay = nearest(delay)
        self.samples = deque(maxlen=DELAY_RECORD)     # (per-candidate steering, curvature, direction)
        self._new = 0
        self.scores = None

    def add(self, qs_by_delay, kappa, v):
        """One sample. Returns (old, new, old_rms, new_rms) when the delay in
        use changes, else None."""
        if not finite(kappa, v, *qs_by_delay) or abs(kappa) > 5.0 or not v:
            return None
        self.samples.append((tuple(qs_by_delay), kappa, sgn(v)))
        self._new += 1
        if self._new < DELAY_EVAL_EVERY or len(self.samples) < DELAY_MIN_SAMPLES:
            return None
        self._new = 0
        return self._evaluate()

    def _score(self, i):
        cells = {}
        for qs, kappa, d in self.samples:
            cells.setdefault((d, qs[i] >= 0.0), []).append((qs[i], kappa))
        sse = n = 0
        for rows in cells.values():
            s, k = _line_sse(rows)
            sse, n = sse + s, n + k
        return math.sqrt(sse / n) if n else float('inf')

    def _evaluate(self):
        self.scores = [self._score(i) for i in range(len(DELAYS))]
        best = min(range(len(DELAYS)), key=lambda i: self.scores[i])
        now = DELAYS.index(self.delay)
        if best != now and self.scores[now] > (1.0 + DELAY_CLEARLY) * self.scores[best]:
            old, self.delay = self.delay, DELAYS[best]
            return old, self.delay, self.scores[now], self.scores[best]
        return None


class ThrottleResponse:
    """Throttle lag and acceleration per wire.

    Over a short window while the wire pushes the way the car moves, along
    travel: dv = b * integral(u one lag earlier) - b*w0 * T - b*w1 *
    integral(|v|) - g * integral(climb), the hold curve w0 + w1|v| inside
    the brackets. With gravity known, that is linear in (b, b*w0, b*w1), so
    b does not lean on the hold curve being learned already. Each window
    carries the wire integral for every candidate lag; per candidate and
    travel direction a least-squares fit; the lag whose fits explain the
    windows best is the car's. b per direction: an ESC's reverse differs."""

    def __init__(self, lag):
        self.lag = nearest(lag)
        self.b = {1.0: None, -1.0: None}
        self.beliefs = {1.0: Belief(), -1.0: Belief()}
        self._model = {}                              # direction -> (b, c0, c1, rms): what b settled with
        self.windows = deque(maxlen=ACCEL_RECORD)     # (per-candidate integrals, span, |v| integral, dv, direction)
        self._new = 0
        self.fit = {}                                 # direction -> (b, relative se, r2, n) at the lag in use

    def add(self, wire_integrals, span, speed_integral, dv, direction):
        """One window: per candidate lag the integral of the wire along
        travel (None where that lag's wire did not push all along: a start,
        a coast); its duration; the integral of |v|; the speed change along
        travel with gravity's part removed. Returns what changed:
        ('lag', old, new) and ('b', direction, old, new)."""
        if (not finite(span, speed_integral, dv) or direction not in (1.0, -1.0) or span <= 0.0
                or all(w is None for w in wire_integrals)):
            return []
        changes = []
        u = wire_integrals[DELAYS.index(self.lag)]
        model, belief = self._model.get(direction), self.beliefs[direction]
        if model and belief.settled and u is not None:
            b, c0, c1, rms = model
            if belief.observe((dv - (b * u - c0 * span - c1 * speed_integral)) / rms) == 'reopened':
                # This is weird: learn this direction again, from its windows from now on.
                self.windows = deque((w for w in self.windows if w[4] != direction), maxlen=ACCEL_RECORD)
                changes.append(('reopened', direction, b))
        self.windows.append((tuple(wire_integrals), span, speed_integral, dv, direction))
        self._new += 1
        if self._new < ACCEL_EVAL_EVERY:
            return changes
        self._new = 0
        return changes + self._evaluate()

    def _fit(self, i, direction, also=None):
        """(b, sse, r2, se of b, n) of dv = b*U - c0*T - c1*V at candidate i,
        on the windows valid for it (and for candidate ``also``, to compare
        two lags on the same windows)."""
        rows = [((w[i], -t, -s), y) for w, t, s, y, d in self.windows
                if d == direction and w[i] is not None and (also is None or w[also] is not None)]
        n = len(rows)
        if n < 6:
            return None
        A = [[sum(x[r] * x[c] for x, _ in rows) for c in range(3)] for r in range(3)]
        rhs = [sum(x[r] * y for x, y in rows) for r in range(3)]
        inv = _inverse3(A)
        if inv is None:
            return None
        coef = [sum(inv[r][c] * rhs[c] for c in range(3)) for r in range(3)]
        sse = sum((y - sum(c * xi for c, xi in zip(coef, x))) ** 2 for x, y in rows)
        mean = sum(y for _, y in rows) / n
        var = sum((y - mean) ** 2 for _, y in rows)
        se = math.sqrt(max(inv[0][0], 0.0) * sse / max(n - 3, 1))
        return coef[0], sse, (1.0 - sse / var if var > 1e-12 else 0.0), se, n, coef

    def _pair_sse(self, i, j):
        """Summed squared errors of candidates i and j on the windows valid for both."""
        a = [self._fit(i, d, also=j) for d in (1.0, -1.0)]
        b = [self._fit(j, d, also=i) for d in (1.0, -1.0)]
        if not any(a) or not any(b):
            return None
        return sum(f[1] for f in a if f), sum(f[1] for f in b if f), sum(f[4] for f in a if f)

    def _evaluate(self):
        changes = []
        now = DELAYS.index(self.lag)
        if len(self.windows) >= ACCEL_MIN_WINDOWS:
            best, best_gain = now, 1.0 + DELAY_CLEARLY
            for i in range(len(DELAYS)):
                pair = None if i == now else self._pair_sse(now, i)
                if pair and pair[2] >= ACCEL_MIN_WINDOWS and pair[1] > 0.0 and pair[0] / pair[1] > best_gain:
                    best, best_gain = i, pair[0] / pair[1]
            if best != now:
                changes.append(('lag', self.lag, DELAYS[best]))
                self.lag, now = DELAYS[best], best
        for d in (1.0, -1.0):
            f = self._fit(now, d)
            if f is None:
                continue
            b, sse, r2, se, n, coef = f
            self.fit[d] = (b, se / abs(b) if b else float('inf'), r2, n)
            sure = n >= ACCEL_MIN_WINDOWS and b > 0.0 and se <= ACCEL_MAX_REL_SE * b and r2 >= ACCEL_MIN_R2
            if sure and not self.beliefs[d].settled:
                old, self.b[d] = self.b[d], b
                self._model[d] = (b, coef[1], coef[2], max(math.sqrt(sse / n), 1e-3))
                self.beliefs[d].state = 'settled'
                changes.append(('b', d, old, b))
        return changes

    def state(self):
        return {'lag': self.lag, 'b_fwd': self.b[1.0], 'b_rev': self.b[-1.0],
                'models': {name: list(self._model[d]) for name, d in (('fwd', 1.0), ('rev', -1.0))
                           if d in self._model},
                'beliefs': {name: self.beliefs[d].state_dict() for name, d in (('fwd', 1.0), ('rev', -1.0))}}

    def load(self, d):
        if not isinstance(d, dict):
            return False
        lag = d.get('lag')
        if finite(lag) and 0.0 <= lag <= DELAYS[-1]:
            self.lag = nearest(lag)
        models, beliefs = d.get('models') or {}, d.get('beliefs') or {}
        for key, name, direction in (('b_fwd', 'fwd', 1.0), ('b_rev', 'rev', -1.0)):
            b = d.get(key)
            if not (finite(b) and b > 0.0):
                continue
            self.b[direction] = float(b)
            model = models.get(name) if isinstance(models, dict) else None
            if isinstance(model, list) and len(model) == 4 and finite(*model) and model[3] > 0.0:
                self._model[direction] = tuple(float(x) for x in model)
                if isinstance(beliefs, dict):
                    self.beliefs[direction].load(beliefs.get(name))   # settled stays settled
        return True


class Stopping:
    """How the car comes to rest, per travel direction: the deceleration
    after the wire is cut (coasting) and after it is turned against the
    motion (braking), each the median of recent stops, settled like the
    rest. For a reversal what counts is when the car can move the other way:
    braking stops it sooner but the neutral pause only starts at rest;
    coasting sits at neutral all along. Until both are known it brakes."""

    KINDS = ('coast', 'brake')

    def __init__(self):
        from .response import MedianBelief
        self.m = {(k, d): MedianBelief(STOP_EVIDENCE) for k in self.KINDS for d in (1.0, -1.0)}

    def observe(self, kind, direction, decel):
        """One stop: its mean deceleration (m/s^2). Returns 'settled',
        'reopened' or None."""
        if kind not in self.KINDS or direction not in (1.0, -1.0) or not finite(decel) or not 0.05 < decel < 20.0:
            return None
        return self.m[(kind, direction)].observe(decel)

    def decel(self, kind, direction):
        m = self.m[(kind, direction)]
        return m.value if m.confirmed else None

    def coast_is_quicker(self, direction, speed):
        """Coasting to rest gets the car moving the other way sooner than
        braking and then pausing at neutral."""
        coast, brake = self.decel('coast', direction), self.decel('brake', direction)
        if coast is None or brake is None or not speed > 0.0:
            return False
        return max(speed / coast, NEUTRAL_DWELL) < speed / brake + NEUTRAL_DWELL

    NAMES = {('coast', 1.0): 'coast_fwd', ('coast', -1.0): 'coast_rev',
             ('brake', 1.0): 'brake_fwd', ('brake', -1.0): 'brake_rev'}

    def state(self):
        return {name: {'vals': list(self.m[key].window.vals), 'belief': self.m[key].belief.state_dict()}
                for key, name in self.NAMES.items()}

    def load(self, d):
        if not isinstance(d, dict):
            return False
        for key, name in self.NAMES.items():
            entry = d.get(name)
            if isinstance(entry, dict) and self.m[key].window.load(entry.get('vals'), 0.0, 20.0):
                self.m[key].belief.load(entry.get('belief'))
        return True
