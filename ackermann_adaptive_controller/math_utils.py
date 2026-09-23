"""Numerical validation and shared scalar operations."""
from __future__ import annotations
import math

def finite(*vals):
    """True only if every value is a real, finite number."""
    return all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v) for v in vals)


def clamp(x, lo, hi):
    """Clamp into [lo, hi]. NaN maps to the in-range value nearest zero, so
    a corrupt actuator command becomes "off", never full scale."""
    if x != x:
        x = 0.0
    return lo if x < lo else (hi if x > hi else x)


def wrap(a):
    """Wrap an angle difference into [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def sgn(x):
    """Sign, with an explicit zero."""
    return 0.0 if x == 0.0 else (1.0 if x > 0.0 else -1.0)


def sane_gain_cells(cells, prior):
    """The four steering gain cells (direction x side) with poison replaced.

    One rack and one servo drive all four cells, so they must share a sign
    and be within an order of magnitude of each other. The sign is voted on
    by cells that have moved off the prior (unexcited cells carry no
    evidence; an all-negative set is a legitimately inverted servo); a tie
    resolves to the prior's sign. A minority-sign cell becomes the signed
    prior, and a cell under a quarter of its excited siblings' median
    becomes that median -- a single collapsed cell once quoted the planner a
    7 m radius. A dead servo collapses every driven cell, so it still shows.
    """
    voters = [c for c in cells if abs(c - prior) > 0.1 * abs(prior)]
    pos = sum(1 for c in voters if c > 0.0)
    neg = sum(1 for c in voters if c < 0.0)
    if pos == neg == 0:
        return list(cells)
    s = (1.0 if prior > 0.0 else -1.0) if pos == neg else (1.0 if pos > neg else -1.0)
    out = [c if c * s > 0.0 else s * abs(prior) for c in cells]
    for i, c in enumerate(out):
        others = sorted(abs(out[j]) for j in range(4)
                        if j != i and abs(out[j] - s * abs(prior)) > 0.1 * abs(prior))
        if others:
            med = others[len(others) // 2]
            if med > 0.0 and abs(c) < 0.25 * med:
                out[i] = s * med
    return out


def _span(lo, hi, x):
    """Extend a running [lo, hi] range with a new sample."""
    if lo is None:
        return x, x
    return min(lo, x), max(hi, x)


def _load_span(v):
    """A persisted [lo, hi] range, or (None, None) if absent or malformed."""
    if isinstance(v, list) and len(v) == 2 and finite(*v) and v[0] <= v[1]:
        return float(v[0]), float(v[1])
    return None, None
