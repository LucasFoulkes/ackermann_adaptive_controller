# Copyright 2026 Lucas Foulkes
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE file or at https://opensource.org/licenses/MIT.

"""A synthetic vehicle mirroring the model structure the learner assumes.

Written to be obviously correct by reading rather than shared with
:mod:`core`: if the two ever shared a bug, the convergence tests would pass on
a model that does not describe the robot.
"""

import math
import random

from ackermann_adaptive_controller.grade import GradeEstimator


class Plant:
    """Bicycle-ish plant with first-order actuators and quadratic drag."""

    def __init__(self, a=(1.30, 0.04, -0.30), b=(2.20, 0.0, -0.35),
                 tau_s=0.18, tau_d=0.30, pose_noise=0.0005, seed=7):
        self.a0, self.a1, self.a2 = a
        self.b0, self.b1, self.b2 = b
        self.tau_s, self.tau_d = tau_s, tau_d
        self.qs = self.qd = 0.0
        self.x = self.y = self.z = self.psi = self.v = 0.0
        self.theta = 0.0      # road pitch along the heading, nose-up positive
        self.accel = 0.0      # along-track acceleration of the last step
        self.rng = random.Random(seed)
        self.pose_noise = pose_noise

    kinetic = 0.0     # constant decel opposing motion while rolling
    delay = 0.0       # pure command-to-actuator delay, seconds
    deadband = 0.0    # dead zone OFFSET: torque ~ (|qd| - deadband), 0 below
    a0_right = None   # steering gain for qs < 0; None means symmetric (a0)
    rev_gain_scale = 1.0  # steering gain multiplier while v < 0 (caster)
    ramp = None       # callable x -> dh/dx: a road that climbs along world x
    pitch_noise = 0.0 # attitude noise on the reported pitch, radians
    pitch_bias = 0.0  # visual-odometry pitch drift, radians
    grader = None     # the GradeEstimator the controller's /grade comes from
    imu = False       # feed it a camera-mounted accelerometer
    stale_grade = None  # callable t -> True while /grade does not arrive
    accel_scale = 1.0 # accelerometer scale error
    accel_noise = 0.0 # m/s^2 per sample while moving (vibration); 0.04 parked
    imu_gap = None    # callable t -> True while the IMU stream is stalled
    G = 9.81

    def step(self, us, ud, dt):
        if self.delay > 0.0:
            if not hasattr(self, '_dq'):
                self._dq = []
            self._dq.append((us, ud))
            n = max(1, int(round(self.delay / dt)))
            if len(self._dq) > n:
                us, ud = self._dq.pop(0)
            else:
                us, ud = 0.0, 0.0
        self.qs += (us - self.qs) * (1.0 - math.exp(-dt / self.tau_s))
        self.qd += (ud - self.qd) * (1.0 - math.exp(-dt / self.tau_d))

        # Offset-type dead zone, the physical form: the first `deadband` of
        # the command range produces nothing, the rest is linear from zero.
        qd_eff = math.copysign(max(abs(self.qd) - self.deadband, 0.0),
                               self.qd)
        # Road grade along the heading: gravity decelerates a climb.
        self.theta = (math.atan(self.ramp(self.x) * math.cos(self.psi))
                      if self.ramp else 0.0)
        vdot = self.b0 * qd_eff + self.b1 + self.b2 * self.v * abs(self.v) \
            - self.G * math.sin(self.theta)
        if self.v != 0.0 and self.kinetic:
            vdot -= math.copysign(self.kinetic, self.v)
        v_new = self.v + vdot * dt
        if self.kinetic and v_new * self.v < 0.0 and abs(ud) < 0.05:
            v_new = 0.0            # friction stops it, does not reverse it
        self.accel = (v_new - self.v) / dt
        self.v = v_new

        a_gain = self.a0 if self.qs >= 0.0 or self.a0_right is None \
            else self.a0_right
        if self.v < 0.0:
            a_gain *= self.rev_gain_scale
        kappa = a_gain * self.qs + self.a1 + self.a2 * self.qs * self.v ** 2
        psidot = self.v * kappa
        self.psi += psidot * dt
        ground = self.v * math.cos(self.theta) * dt
        self.x += ground * math.cos(self.psi)
        self.y += ground * math.sin(self.psi)
        self.z += self.v * math.sin(self.theta) * dt

    def accel_sample(self):
        """Raw specific force in the camera optical frame (x right, y down,
        z forward): body f = (vdot + g sin(pitch), v * yaw rate, g cos(pitch))."""
        sd = self.accel_noise if abs(self.v) > 1e-3 else min(self.accel_noise, 0.04)
        n = lambda: self.rng.gauss(0.0, sd) if sd else 0.0
        fx = self.accel + self.G * math.sin(self.theta)
        fy = self.v * self.v * (self.a0 * self.qs)
        fz = self.G * math.cos(self.theta)
        return tuple(self.accel_scale * c + n() for c in (-fy, -fz, fx))

    def observe3(self):
        """(x, y, z, yaw, body-forward unit vector), noisy."""
        x, y, psi = self.observe()
        th = self.theta + self.pitch_bias + (self.rng.gauss(0.0, self.pitch_noise)
                                             if self.pitch_noise else 0.0)
        fwd = (math.cos(th) * math.cos(psi), math.cos(th) * math.sin(psi),
               math.sin(th))
        return x, y, self.z, psi, fwd

    def observe(self):
        """Pose as the odometry source would report it: noisy, no twist."""
        n = self.pose_noise
        return (self.x + self.rng.gauss(0.0, n),
                self.y + self.rng.gauss(0.0, n),
                self.psi + self.rng.gauss(0.0, n))


class RobotPlant(Plant):
    """This robot's throttle (full-wire gain 4.5 m/s^2, Coulomb 0.9 m/s^2,
    so ~0.2 wire cruises) with static friction: at rest it stays put until
    the push (throttle plus gravity) beats ``static``."""
    static = 1.3

    def __init__(self, **kw):
        kw.setdefault('b', (4.5, 0.0, -0.35))
        super().__init__(**kw)
        self.kinetic = 0.9

    def step(self, us, ud, dt):
        was_still = abs(self.v) < 1e-3
        super().step(us, ud, dt)
        if was_still:
            qd_eff = math.copysign(max(abs(self.qd) - self.deadband, 0.0), self.qd)
            if abs(self.b0 * qd_eff - self.G * math.sin(self.theta)) <= self.static:
                self.v = self.accel = 0.0


def ramp(x0, length, deg, blend=0.5):
    """dh/dx of a road that climbs ``deg`` from x0 for ``length`` metres,
    easing in and out over ``blend`` metres (a car's own pitch changes over
    its wheelbase, never in a step)."""
    g = math.tan(math.radians(deg))

    def slope(x):
        if x < x0 or x > x0 + length:
            return 0.0
        edge = min(x - x0, x0 + length - x)
        return g if edge >= blend else g * 0.5 * (1.0 - math.cos(math.pi * edge / blend))
    return slope


def settle_sense(core, plant, dt=0.1, seconds=3.0):
    """Run the stationary SENSE phase to completion. Returns the end time."""
    t = 0.0
    n = int(seconds / dt)
    for _ in range(n):
        t += dt
        x, y, psi = plant.observe()
        core.step(t, x, y, psi, 0.0, 0.0, grade=0.0)
    return t


def drive(core, plant, cmd, seconds, t0=0.0, dt=0.1, substeps=5):
    """Closed-loop run. ``cmd`` is a callable t -> (v_star, omega_star).

    The grade comes from a GradeEstimator on the same odometry sample (the
    node pairs /odom with the /grade of the same stamp)."""
    if plant.grader is None:
        plant.grader = GradeEstimator()
    t = t0
    out = None
    n = int(seconds / dt)
    for _ in range(n):
        cv, cw = cmd(t - t0)
        x, y, z, psi, fwd = plant.observe3()
        grade = plant.grader.update(t, x, y, z, psi, fwd)
        if plant.stale_grade and plant.stale_grade(t):
            grade = None
        out = core.step(t, x, y, psi, cv, cw, z=z, fwd=fwd, grade=grade)
        # The Pico holds the command between odometry samples.
        for k in range(substeps):
            plant.step(out.steer, out.drive, dt / substeps)
            ts = t + (k + 1) * dt / substeps
            if plant.imu and not (plant.imu_gap and plant.imu_gap(ts)):
                plant.grader.add_accel(ts, *plant.accel_sample())
        t += dt
    return out, t
