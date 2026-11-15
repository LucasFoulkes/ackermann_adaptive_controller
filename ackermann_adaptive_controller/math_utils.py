"""Numerical validation and shared scalar operations."""
from __future__ import annotations
import math

def finite(*vals):
    """True only if every value is a real, finite number."""
    return all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v) for v in vals)


def wrap(a):
    """Wrap an angle difference into [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi
