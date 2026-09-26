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
from .policy import (NEUTRAL_DWELL, STOP_EVIDENCE, DELAY_CLEARLY, DELAY_EVAL_EVERY, DELAY_MIN_SAMPLES,
                     DELAY_RECORD)

DELAYS = tuple(round(0.05 * i, 2) for i in range(17))      # candidate delays, 0 to 0.8 s


def nearest(delay):
    return min(DELAYS, key=lambda d: abs(d - delay))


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
