"""Road grade: gravity's acceleration along the track, from odometry and an
accelerometer. No ROS here; grade_estimator.py is the node around it.

Along the track, gravity's acceleration is a_x - f_x (odometry acceleration
minus the accelerometer's specific force), both through the same slow
low-pass: vibration makes raw samples useless for anything faster. The
accelerometer scale has been seen wrong by 2x for a whole session, so it is
calibrated every session from the norm at rest (which reads g whatever the
tilt) and refused if that norm is not steady. Without a live, calibrated
accelerometer the grade is the odometry attitude's pitch.
"""
import math
import statistics
from collections import deque

from .math_utils import clamp, finite
from .motion import TwistEstimator
from .policy import GRAVITY as G, MAX_GRADE, SENSOR_TAU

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


IMU_GRADE_TAU = 1.0     # s, the same low-pass on odometry vdot and accel f_x
IMU_HOLD = 0.5          # s an IMU dropout coasts on the last grade before odometry pitch
STILL_SPEED = 0.02      # m/s: filtered odometry speed under this is "not moving"
STILL_WINDOW = 1.0      # s of it before the accelerometer may calibrate
STILL_TAU = 0.3         # s, speed filter for the stationary test
ODOM_GAP = 0.5          # s between odometry samples beyond which vdot is unknown


class GradeEstimator:
    """Odometry poses and accelerometer samples in, g_along (m/s^2) out.

    g_along = g * sin(nose-down pitch) is the acceleration gravity gives
    the car along its track: positive pushes it forward (downhill when
    driving forward). REP-103: positive pitch is nose down, so
    g_along = -g * (body x axis)_z.

    With the accelerometer live, the grade is LP(vdot) - LP(f_x) (1 s
    low-pass), plus the odometry attitude's fast part (a complementary
    filter: the pitch's drift removed, its response at the foot of a ramp
    kept). A dropout coasts on the last grade for IMU_HOLD, then falls back
    to the odometry pitch; the f_x filter keeps tracking a prediction so the
    switch back is smooth.

    The car counts as stationary for scale calibration when the odometry
    speed has stayed under STILL_SPEED for STILL_WINDOW. This node cannot
    see the throttle, so a car straining against stiction also counts: its
    specific-force norm is still g, and motor vibration that would spoil it
    is what the rest-spread check refuses. The window costs the first second
    of every stop, and a car creeping slower than STILL_SPEED would be
    calibrated on (a creep that slow is not an acceleration either).
    """

    def __init__(self):
        self.accel = AccelGrade()
        self.twist = TwistEstimator()
        self.grade = 0.0          # sin(nose-down pitch)
        self._pitch = 0.0         # odometry attitude, same units
        self._lp_vdot = self._lp_fx = self._lp_pitch = 0.0
        self._v = self._v_still = 0.0
        self._t = self._imu_t = self._still_since = None

    @property
    def from_accelerometer(self):
        return self._imu_t is not None and self._t is not None and self._t - self._imu_t <= IMU_HOLD

    def add_accel(self, stamp, ax, ay, az):
        """A raw accelerometer sample in its own frame (needs ``accel.mount``)."""
        self.accel.add(stamp, ax, ay, az)

    def update(self, t, x, y, z, psi, fwd):
        """One odometry pose (``fwd``: body +x in the odometry frame). Returns
        g_along in m/s^2, or None when the pose is unusable."""
        if not finite(t, x, y, z, psi, *fwd):
            return None
        if self._t is not None and t <= self._t:
            return None
        sample = self.twist.update(t, x, y, psi, z, fwd)
        dt = t - self._t if self._t is not None else 0.0
        vdot = 0.0
        if sample is not None and dt <= ODOM_GAP:
            v = sample[1]
            vdot = (v - self._v) / dt
            self._v = v
        elif sample is not None:
            self._v = sample[1]          # a gap: the differenced speed is an average
        self._t = t
        alpha = clamp(dt / SENSOR_TAU, 0.05, 0.6) if dt > 0.0 else 1.0
        self._pitch += alpha * (-fwd[2] - self._pitch)
        if dt > 0.0:
            self._v_still += (self._v - self._v_still) * (1.0 - math.exp(-min(dt, ODOM_GAP) / STILL_TAU))
        if abs(self._v_still) >= STILL_SPEED or dt > ODOM_GAP:
            self._still_since = None
        elif self._still_since is None:
            self._still_since = t
        stationary = self._still_since is not None and t - self._still_since >= STILL_WINDOW
        f_x = self.accel.forward_force(t, stationary)
        self._update(t, vdot, min(dt, ODOM_GAP), f_x)
        return G * self.grade

    def _update(self, t, vdot, dt, f_x):
        k = 1.0 - math.exp(-dt / IMU_GRADE_TAU)
        live = f_x is not None and finite(f_x)
        if live:
            self._imu_t = t
        imu = self._imu_t is not None and t - self._imu_t <= IMU_HOLD
        if not live:
            f_x = vdot - G * (self.grade if imu else self._pitch)
        self._lp_vdot += k * (vdot - self._lp_vdot)
        self._lp_fx += k * (f_x - self._lp_fx)
        self._lp_pitch += k * (self._pitch - self._lp_pitch)
        grade = ((self._lp_vdot - self._lp_fx) / G + self._pitch - self._lp_pitch
                 if imu else self._pitch)
        self.grade = clamp(grade, -MAX_GRADE, MAX_GRADE)
