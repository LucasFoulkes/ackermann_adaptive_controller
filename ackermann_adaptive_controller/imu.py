"""Accelerometer specific force along the car, self-calibrated at rest.

The accelerometer is only used for the grade: along the track, gravity's
acceleration is a_x - f_x (odometry acceleration minus specific force), both
through the same slow low-pass in the core. Vibration makes raw samples
useless for anything faster, and the scale has been seen wrong by 2x for a
whole session, so it is calibrated every session from the norm at rest
(which reads g whatever the tilt) and refused if that norm is not steady.
"""
import math
import statistics
from collections import deque

G = 9.81
REST_SECONDS = 2.0      # stationary data needed before the scale is trusted
REST_SPREAD = 0.05      # p10..p90 spread of the rest norm, relative
STALE = 0.05            # s: no sample this close to the odometry stamp -> unused


def rotation(qx, qy, qz, qw):
    """Rotation matrix (rows) of a unit quaternion: sensor -> base."""
    return ((1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)),
            (2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)),
            (2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)))


class AccelGrade:
    """Collects raw accelerometer samples between odometry ticks."""

    def __init__(self):
        self.mount = None                    # sensor -> base rotation, from TF
        self._rest = deque(maxlen=4000)      # |f| samples while stationary
        self._rest_seconds = 0.0
        self._pending = []                   # (stamp, f_x_base, |f|) since last tick
        self._last = None
        self.scale = None

    def add(self, stamp, ax, ay, az):
        if self.mount is None or not all(map(math.isfinite, (stamp, ax, ay, az))):
            return
        fx = sum(r * a for r, a in zip(self.mount[0], (ax, ay, az)))
        self._pending.append((stamp, fx, math.sqrt(ax * ax + ay * ay + az * az)))
        if len(self._pending) > 2000:           # nobody is asking: keep it bounded
            del self._pending[:1000]

    def forward_force(self, stamp, stationary):
        """Mean calibrated forward specific force (m/s^2) over the samples
        since the last call, or None if the IMU is stale or uncalibrated.
        ``stationary``: the car was at rest over that interval."""
        samples = [s for s in self._pending if s[0] <= stamp]
        self._pending = [s for s in self._pending if s[0] > stamp]
        if stationary and samples and self._last is not None:
            self._rest.extend(s[2] for s in samples)
            self._rest_seconds += min(stamp - self._last, 1.0)
            self._calibrate()
        self._last = stamp
        if not samples or stamp - samples[-1][0] > STALE or self.scale is None:
            return None
        return self.scale * sum(s[1] for s in samples) / len(samples)

    def _calibrate(self):
        norms = sorted(self._rest)
        if len(norms) < 10 or self._rest_seconds < REST_SECONDS:
            return
        median = statistics.median(norms)
        spread = (norms[int(0.9 * len(norms))] - norms[int(0.1 * len(norms))]) / median
        self.scale = G / median if median > 0.0 and spread <= REST_SPREAD else None
