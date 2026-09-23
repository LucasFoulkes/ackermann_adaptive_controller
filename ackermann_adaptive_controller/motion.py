"""Signed motion estimation from timestamped body poses."""
from __future__ import annotations
import math
from .math_utils import finite, wrap

class TwistEstimator:
    """Estimate signed body speed and yaw rate from timestamped rear-axle poses."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.t = None
        self.x = self.y = self.z = self.psi = 0.0
        self.fwd = (1.0, 0.0, 0.0)
        self.v = 0.0
        self.psidot = 0.0

    def update(self, t, x, y, psi, z=0.0, fwd=None):
        """Returns (dt, v, psidot_raw) or None when no step can be formed.

        v is the 3D chord projected on the mean body-forward axis, so a
        climb is measured at its full along-track speed. ``fwd`` defaults
        to the planar heading."""
        if fwd is None:
            fwd = (math.cos(psi), math.sin(psi), 0.0)
        if self.t is None:
            self.t, self.x, self.y, self.z, self.psi, self.fwd = t, x, y, z, psi, fwd
            return None
        dt = t - self.t
        if dt <= 1e-6:
            return None
        # Mean of the two forward axes: the midpoint heading of the
        # interval, which a start-of-interval projection underestimates
        # in a turn.
        m = [a + b for a, b in zip(self.fwd, fwd)]
        norm = math.sqrt(sum(c * c for c in m)) or 1.0
        d = (x - self.x, y - self.y, z - self.z)
        v = sum(a * b for a, b in zip(d, m)) / norm / dt
        psidot = wrap(psi - self.psi) / dt
        self.t, self.x, self.y, self.z, self.psi, self.fwd = t, x, y, z, psi, fwd
        if not finite(v, psidot):
            return None
        self.v, self.psidot = v, psidot
        return dt, v, psidot


def forward_axis(qx, qy, qz, qw):
    """Body +x (REP-103 forward) in the odometry frame, from a quaternion.

    Its z component is -sin(pitch): positive REP-103 pitch (about +y) puts
    the nose down, and gravity then pushes the car forward by
    g * sin(pitch) = -g * fwd_z."""
    return (1.0 - 2.0 * (qy * qy + qz * qz),
            2.0 * (qx * qy + qz * qw),
            2.0 * (qx * qz - qy * qw))
