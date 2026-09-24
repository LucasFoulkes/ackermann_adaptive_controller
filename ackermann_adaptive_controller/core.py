# Copyright 2026 Lucas Foulkes
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE file or at https://opensource.org/licenses/MIT.

"""Odometry-feedback steering and throttle control that learns while driving.

SENSE listens at rest to measure odometry noise; RUN drives and learns. No
I/O happens here: the node feeds odometry, velocity commands and delivered
actuator commands in and publishes what comes out, and the tests drive the
same object against a numerical plant.

Models (learned by recursive least squares from delay-aligned commands):
  curvature = qs * a0[cell] + a1 + a2 * qs * v^2   cell = travel dir x steering side
  vdot - g_along = g[dir] * qd + c[dir] + b2 * v|v|     dir = travel direction
Forward (g, c, b2) is fitted by RLS from forward driving. Reverse (g, c) is a
Bayesian fit of reverse driving on a prior that is forward's mirror image
(g, -c) with a wide spread: without reverse evidence reverse is the mirror,
each reverse sample moves it, and the prior fades as evidence grows. The
throttle delay is learned too (DelayBank): each candidate delay keeps its own
fits, fed every clean moving sample (launches included), and the one that
predicts the driving best is used. Caution limits overshoot, not effort: a
start begins under a conservative quantile of the wire and rides up; at the
first motion the loop takes over from the model's mean, which already holds
that motion, approaching a larger wire than the breakaway one slowly.
The steering fit is inverted only through a *published* copy that a newer
fit replaces after predicting later driving better; the throttle fit is
inverted once it has seen enough varied driving and is physically a car.
"""

import math
import statistics
from collections import deque
from dataclasses import dataclass

from .identification import RLS, DelayBank, PriorRegression
from .math_utils import finite, clamp, sgn, sane_gain_cells, _span, _load_span
from .motion import TwistEstimator
from .policy import *  # noqa: F401,F403  (the constants are the policy)
from .policy import Policy
from .response import CurvatureEnvelope, DeadBand, Model, _Window

SENSE = 'SENSE'
RUN = 'RUN'
# Saved in the version-4 layout (a subset of it), so the previous controller
# can still load a profile this one wrote: a rollback must not start from
# priors and then overwrite the learned model.
STATE_VERSION = 4


@dataclass
class Output:
    """One control step's result."""

    steer: float = 0.0
    drive: float = 0.0
    learning: bool = False
    stalled: bool = False
    v: float = 0.0
    psidot: float = 0.0


def lon_sane(b, vl_lo, vl_hi, policy, v_op, breakaway=None):
    """Is the throttle fit [b0, b1, b2, b3] physically a vehicle?

    More throttle must mean more acceleration (b0 above the floor); the
    breakaway wire must beat the claimed friction (b0 * breakaway >= |b3|/2)
    or the car could never have started; and holding speed must take
    throttle, not brake: the cruise wire at the operating speed, per
    direction the fit has seen, may not be below -launch_floor. Judged on
    the sum, never on b1/b2/b3 alone: at one speed only their sum is pinned.
    """
    b0, b1, b2, b3 = b
    if not finite(b0, b1, b2, b3, v_op) or b0 <= policy.b0_min or v_op < 0.0:
        return False
    if breakaway is not None and finite(breakaway) and breakaway > 0.0 \
            and b0 * breakaway < 0.5 * abs(b3):
        return False
    tol = policy.launch_floor
    if vl_hi is not None and vl_hi > 0.0:
        v = min(v_op, vl_hi)
        if -(b1 + b2 * v * v + b3) / b0 < -tol:
            return False
    if vl_lo is not None and vl_lo < 0.0:
        v = -min(v_op, -vl_lo)
        if -(b1 + b2 * v * abs(v) - b3) / b0 > tol:
            return False
    return True


class AdaptiveCore:
    """Sensing, learning, and the control law."""

    def __init__(self, policy=None):
        self.policy = policy or Policy()
        self.reset()

    # -- lifecycle -------------------------------------------------------------

    def reset(self):
        p = self.policy
        if not finite(p.launch_effort_limit) or not 0.0 <= p.launch_effort_limit <= 1.0:
            raise ValueError('launch_effort_limit must be between zero and one')
        self.phase, self.phase_t0 = SENSE, None
        self.now, self.dt = 0.0, 0.1

        # Measured signals.
        self.twist = TwistEstimator()
        self.v = self.v_fb = self.v_fast = self.v_prev = 0.0
        self._v_prev_t = 0.0
        self.vdot = 0.0        # propulsive acceleration: gravity removed, filtered
        self._vdot_raw = 0.0   # the same, one sample
        self.psidot = 0.0
        self.grade = 0.0       # sin(nose-down pitch): gravity pushes forward by G*grade
        self._v_hist = deque(maxlen=1024)
        self._v_samples = []
        self.sigma_v = self.tick = 0.0
        self.alpha, self.lam = 0.33, 0.999
        # Scale: the operating speed every speed-shaped threshold is a
        # fraction of, and the learning gates derived from it and the noise.
        self.v_op = 0.0
        self.gate_d = self.gate_s = 0.0

        # Models. a2 <= 0 and b2, b3 <= 0 are physics, enforced in the fit
        # with the excess moved onto the absorbing term (the fitted sum at
        # the sample is preserved, only the unidentifiable split moves).
        self.lat = RLS([p.prior_a0] * 4 + [0.0, 0.0], P0, P_MAX,
                       bounds=[None] * 5 + [(None, 0.0)], absorber=(0, 1, 2, 3))
        self.lat_pub = list(self.lat.theta)      # what control inverts
        self.lat_pub_n = 0
        # Throttle, forward: [gain, offset, drag]. Reverse: evidence for its
        # own [gain, offset] (drag is shared), taken around forward's mirror
        # image. One sign-blind fit once pinned only b1 + b3 from forward
        # driving and fed reverse twice too strong (bag 09-23); the car also
        # reverses harder than it drives forward.
        self.lon = RLS([p.prior_b0, 0.0, 0.0], P0, P_MAX,
                       bounds=[None, None, (None, 0.0)], absorber=(1,),
                       valid_theta=lambda th: th[0] > 0.0)
        # The throttle delay and, per candidate delay, both directions' fits
        # from moving samples; reverse's own fit is the chosen candidate's.
        self.bank = DelayBank(DELAY_CANDIDATES, p.lon_delay, DELAY_PRIOR_SD)
        self._bank_dir = 0.0
        self.lat_delay = p.lat_delay
        self.qd_lo = self.qd_hi = self.vl_lo = self.vl_hi = self.qs_lo = self.qs_hi = None
        self._promo = {}                          # steering candidate scoring
        self.steer_sign = None                    # servo direction, once evidenced
        self._sign_sum = self._sign_abs = 0.0
        self._sign_n = 0
        self.envelope = CurvatureEnvelope(p)
        self.deadband = DeadBand()
        # Surface capability: the lunge after breakaway (slowest holdable
        # speed) and the time from request to wheels turning.
        self.lunge = _Window(DEADBAND_EVIDENCE)
        self.launch_time = _Window(DEADBAND_EVIDENCE)
        self._lunge_until, self._lunge_peak = None, 0.0

        # Delivered actuator commands (stamp, steer, throttle). The node
        # records what the Pico acknowledged; without it (tests) the core
        # records its own output.
        self._cmd_hist = deque(maxlen=1024)
        self.external_history = False
        self._wire_sign, self._wire_on_since = 0.0, None
        self.qs = self.qd = 0.0                   # modelled actuator states
        # Delay-aligned commands through the same filter as vdot / psidot, so
        # regressor and target lag alike (a raw regressor under-fits the gain).
        self._us_f = self._ud_f = None
        self._ud0_f = None     # the same, undelayed: how much the delay matters now
        self._learning_after = float('-inf')

        # Odometry plausibility.
        self.odom_ok = True
        self._glitch_since = self._sane_since = None
        self.n_glitch_holds = self.n_implausible = 0

        # Motion state machine.
        self.rolling = False
        self._roll_run = 0
        self._roll_since = self._dir_since = self._still_since = None
        self._roll_dir = 0.0
        self._below_gate = False

        # Control.
        self.iv = 0.0                             # throttle trim (wire)
        self._transfer = 0.0                      # breakaway wire handed to the loop, relaxing
        self._ride_t = 0.0                        # time stuck at a start
        self._moving = False                      # rolling, or the first motion of a start
        self._iw_cells, self._iw_key = {}, (1.0, 1.0)   # curvature trim per cell
        self._kappa_hist = deque()
        self.prev_us = self.prev_ud = 0.0
        self._cmd_dir = 0.0
        self._reversal_target, self._reversal_still = 0.0, 0.0
        self._ff_wire = None                      # flat cruise feedforward, None if unknown
        self._lon_trusted = False
        self._floor = self._floor_dir = self._cap = 0.0
        self._floor_pinned = False
        self._post_latch_until = 0.0
        self._shaped = self._clip = 0.0
        self._steer_wait = False
        self._stall_since = self._capped_since = self._blocked_until = None
        self.blocked = False
        self._overspeed_dir, self.n_overspeed = 0.0, 0
        self._failures = 0
        self.steering_fault = False

    # -- derived quantities --------------------------------------------------------

    @property
    def prior_a0(self):
        """The steering prior with the established servo sign."""
        a0 = self.policy.prior_a0
        return a0 if self.steer_sign is None else self.steer_sign * abs(a0)

    @property
    def model(self):
        a, b = self.lat_pub, self.lon_b
        return Model(a0l=a[0], a0r=a[1], a0l_rev=a[2], a0r_rev=a[3], a1=a[4], a2=a[5],
                     b0=b[0], b1=b[1], b2=b[2], b3=b[3],
                     n_lat=self.lat_pub_n, n_lon=self.lon.count)

    @property
    def lon_delay(self):
        """The throttle delay in use: the best-predicting candidate."""
        return self.bank.best

    @property
    def rev(self):
        """Reverse's evidence at the delay in use."""
        return self.bank.rev()

    def _lon_prior(self, direction):
        """Prior (mean, var) of [gain, offset] this way: forward's fit, for
        reverse its mirror image (friction opposes motion either way), one
        REV_PRIOR_SPREAD of forward's own size wide."""
        b0, c, _ = self.lon.theta
        var = [(REV_PRIOR_SPREAD * b0) ** 2, (REV_PRIOR_SPREAD * max(abs(c), 0.1 * b0)) ** 2]
        return ([b0, -c] if direction < 0.0 else [b0, c]), var

    def reverse_fit(self):
        """Reverse ([gain, offset], 2x2 covariance): the posterior of reverse
        driving on forward's mirror image."""
        mean, var = self._lon_prior(-1.0)
        return self.rev.posterior(mean, var) or (mean, [[var[0], 0.0], [0.0, var[1]]])

    def lon_params(self, direction):
        """(gain, offset, drag) while travelling this way; reverse is the
        posterior mean."""
        b0, c, b2 = self.lon.theta
        if direction < 0.0:
            (b0, c), _ = self.reverse_fit()
        return b0, c, b2

    @property
    def lon_b(self):
        """The throttle fit in the version-4 layout [b0, b1, b2, b3] (one
        gain): forward exactly; reverse as the offset with which that gain
        holds reverse's own cruise wire at the operating speed."""
        b0, cf, b2 = self.lon.theta
        g, cr, _ = self.lon_params(-1.0)
        drag = -b2 * self.speed_scale ** 2
        cr = b0 * (cr + drag) / g - drag if g > 0.0 else -cf
        return [b0, 0.5 * (cf + cr), b2, 0.5 * (cf - cr)]

    @property
    def stall_cmd_min(self):
        return STALL_CMD_FRAC * self.v_op

    @property
    def speed_scale(self):
        """v_op, or before anything was driven the fitted speed span: only for
        judging the throttle fit, never for the gates."""
        return self.v_op or max(abs(self.vl_lo or 0.0), abs(self.vl_hi or 0.0))

    @property
    def ready_lon(self):
        return (self.lon.count >= READY_LON_SAMPLES and self.qd_lo is not None
                and self.vl_lo is not None
                and self.qd_hi - self.qd_lo >= READY_LON_QD_SPAN
                and self.vl_hi - self.vl_lo >= READY_LON_V_SPAN_FRAC * self.speed_scale > 0.0)

    @property
    def ready_lat(self):
        return (self.lat_pub_n >= READY_LAT_SAMPLES and self.qs_lo is not None
                and self.qs_hi - self.qs_lo >= READY_LAT_QS_SPAN)

    def lon_plausible(self):
        """Is the forward fit (and so reverse's prior) physically a car?"""
        b0, c, b2 = self.lon.theta
        return lon_sane([b0, 0.0, b2, c], self.vl_lo, self.vl_hi, self.policy,
                        self.speed_scale, self.deadband.raw(1.0))

    def reverse_plausible(self):
        """Is reverse's posterior mean physically a car (judged like forward)?"""
        g, c, b2 = self.lon_params(-1.0)
        return lon_sane([g, 0.0, b2, -c], None, self.speed_scale, self.policy,
                        self.speed_scale, self.deadband.raw(-1.0))

    @property
    def lon_trusted(self):
        """May the throttle fit be inverted (feedforward, loop gain)?"""
        return self.ready_lon and self.lon_plausible()

    def ff_trusted(self, direction):
        """May a cruise wire be fed forward this way? Forward once its fit
        has seen forward driving; reverse whenever its posterior is a car --
        how much it has seen is in the feedforward's caution."""
        if not direction or not self.lon_trusted:
            return False
        if direction < 0.0:
            return self.reverse_plausible()
        return self.vl_hi >= 0.5 * self.speed_scale

    @property
    def b0_fb(self):
        """Throttle gain used to turn acceleration demands into wire. The fit
        once trusted, within [1, 3] x prior; before that twice the prior:
        a divisor too small multiplies the loop gain (limit cycles), one too
        large only answers slowly."""
        return self.gain_fb(1.0)

    def gain_fb(self, direction):
        """b0_fb for travel this way. Reverse takes the upper quantile of its
        gain (FF_CAUTION_Z sigma): while reverse is uncertain the loop answers
        slowly instead of multiplying its gain."""
        p = self.policy
        if not self.lon_trusted:
            return 2.0 * p.prior_b0
        g = self.lon.theta[0]
        if direction < 0.0 and self.reverse_plausible():
            (g, _), cov = self.reverse_fit()
            g += FF_CAUTION_Z * math.sqrt(max(cov[0][0], 0.0))
        return clamp(g, p.prior_b0, 3.0 * p.prior_b0)

    def gravity_wire(self):
        """Wire that cancels gravity along the track (uphill positive)."""
        return clamp(-GRAVITY * self.grade / self.b0_fb, -1.0, 1.0)

    @property
    def kp_v(self):
        return KP_DELAY_PRODUCT / (self.lon_delay + self.policy.tau_d + V_FB_TAU)

    @property
    def ki_v(self):
        return self.kp_v / (TI_DELAY_RATIO * (self.lon_delay + self.policy.tau_d + V_FB_TAU))

    @property
    def ki_w(self):
        return KW_DELAY_PRODUCT / (self.lat_delay + self.policy.tau_s + SENSOR_TAU)

    @property
    def steer_wait_tol(self):
        """Servo error a launch may start with: the planner's margin band."""
        return max(0.02, 1.0 - 1.0 / max(self.policy.radius_push_margin, 1.0))

    @property
    def iw(self):
        return self._iw_cells.get(self._iw_key, 0.0)

    @iw.setter
    def iw(self, value):
        self._iw_cells[self._iw_key] = value

    def trim_cells(self):
        return {f"{'fwd' if d > 0 else 'rev'}_{'left' if s > 0 else 'right'}": v
                for (d, s), v in self._iw_cells.items()}

    def creep_speed(self):
        """Slowest speed this surface lets the car hold, or None."""
        return self.lunge.value if self.lunge.confirmed and self.lunge.value > 0 else None

    def launch_duration(self):
        """Median time from a request at rest to the wheels turning, or None."""
        t = self.launch_time.value if self.launch_time.confirmed else None
        return t if t and t > 0.0 else None

    def capability(self):
        """What planners may count on, in VehicleCapability's terms (0 =
        unknown): the worse-side minimum turning radius (derated until the
        envelope is confirmed), the creep speed capped at the operating speed
        (a lunge above it is the cruise itself), and the time budget of one
        start: the launch time plus half the response delay, so that two
        starts budget one full delay."""
        creep, launch = self.creep_speed(), self.launch_duration()
        return dict(
            min_turning_radius=self.envelope.min_turning_radius(self.model),
            turning_confirmed=bool(self.envelope.confirmed),
            creep_speed=min(creep, self.v_op) if creep and self.v_op > 0.0 else 0.0,
            launch_time=launch + 0.5 * (self.lon_delay + self.policy.tau_d) if launch else 0.0)

    # -- command history --------------------------------------------------------------

    def record_command(self, stamp, steering, throttle):
        """Append a delivered (or, in tests, emitted) actuator command."""
        if not finite(stamp, steering, throttle):
            return
        if self._cmd_hist and stamp <= self._cmd_hist[-1][0]:
            return
        self._cmd_hist.append((stamp, steering, throttle))
        if sgn(throttle) != self._wire_sign:
            self._wire_sign, self._wire_on_since = sgn(throttle), stamp

    def command_at(self, stamp):
        """The (steer, throttle) on the wire at ``stamp``, or None."""
        for t, us, ud in reversed(self._cmd_hist):
            if t <= stamp:
                return us, ud
        return None

    def pause_learning(self, t):
        """Skip the sample straddling a sensor interruption; drop pending
        (unconfirmed) steering and envelope evidence, keep the models."""
        self._learning_after = max(self._learning_after, t + self.dt)
        self.envelope.interrupt_validation()
        self._promo = {}

    # -- the step --------------------------------------------------------------------

    def step(self, t, x, y, psi, cmd_v, cmd_w, v_meas=None, psidot_meas=None,
             passive=False, z=0.0, fwd=None):
        """One odometry sample in, one actuator command out.

        ``t`` is the odometry stamp: everything runs on measured time.
        ``fwd`` is body +x as a unit vector in the odometry frame (from the
        orientation quaternion); with ``z`` it makes the speed 3D and gives
        the grade: the odometry frame is gravity-aligned (REP-105), so
        gravity pushes the car forward by G * sin(nose-down pitch) =
        -G * fwd_z, lightly low-passed. ``v_meas``/``psidot_meas`` replace the pose-differenced
        values when the odometry carries a real measured twist.
        ``passive``: someone else (the joystick) is driving; learn from the
        delivered commands, publish nothing that matters.
        """
        if not finite(t, x, y, psi, z) or (fwd is not None and not finite(*fwd)):
            return self._stop_output()
        if not finite(cmd_v, cmd_w):
            cmd_v = cmd_w = 0.0
        sample = self.twist.update(t, x, y, psi, z, fwd)
        if sample is None:
            return self._stop_output()
        dt, v, psidot_raw = sample
        if v_meas is not None and finite(v_meas):
            v = float(v_meas)
        if psidot_meas is not None and finite(psidot_meas):
            psidot_raw = float(psidot_meas)
        if fwd is not None:
            k = clamp(dt / SENSOR_TAU, 0.05, 0.6)
            self.grade = clamp(self.grade + k * (-fwd[2] - self.grade), -MAX_GRADE, MAX_GRADE)
        if self.phase == SENSE:
            return self._sense(t, v, dt)
        if dt > 5.0 * self.dt:
            # Odometry gap: the differenced sample is an average, not a
            # measurement. Re-seed and restart from rest.
            self.pause_learning(t)
            self.now, self.vdot = t, 0.0
            self.v_prev = self.v_fb = self.v_fast = v
            self._v_prev_t = t
            return self._stop_output()
        held = self._check_plausible(t, v, psidot_raw, dt, cmd_v, cmd_w)
        if held is not None:
            return held

        self.now = t
        self.dt = 0.8 * self.dt + 0.2 * dt
        self._sense_motion(t, v, psidot_raw, dt, cmd_v)
        us_app, ud_app = self._applied(t)
        self.qs += (us_app - self.qs) * (1.0 - math.exp(-dt / self.policy.tau_s))
        self.qd += (ud_app - self.qd) * (1.0 - math.exp(-dt / self.policy.tau_d))
        self._us_f = self._filtered(self._us_f, t - self.lat_delay, 0)
        self._ud_f = self._filtered(self._ud_f, t - self.lon_delay, 1)
        self._ud0_f = self._filtered(self._ud0_f, t, 1)
        self._update_scale(cmd_v, passive)
        learning = self._learn(v)
        us, ud = self._control(cmd_v, cmd_w, dt)
        us, ud, stalled = self._reflex(us, ud, cmd_v, t)
        self._check_overspeed(cmd_v)
        return self._publish(us, ud, learning, stalled, dt)

    def _filtered(self, state, stamp, channel):
        u = self.command_at(stamp)
        if u is None:
            return None
        return u[channel] if state is None else state + self.alpha * (u[channel] - state)

    def _applied(self, t):
        if self.external_history:
            return self.command_at(t) or (0.0, 0.0)
        return self.prev_us, self.prev_ud

    # -- sensing --------------------------------------------------------------------

    def _sense(self, t, v, dt):
        """Measure the odometry noise at rest; derive the gates and filters."""
        if self.phase_t0 is None:
            self.phase_t0 = t
        self.dt = 0.8 * self.dt + 0.2 * dt
        sigma = statistics.stdev(self._v_samples) if len(self._v_samples) >= 3 else 0.02
        if abs(v) > max(0.05, 6.0 * sigma):
            self._v_samples.clear()           # it moved: start over
            self.phase_t0 = t
            return self._stop_output()
        self._v_samples.append(v)
        if t - self.phase_t0 > T_SENSE and len(self._v_samples) >= 5:
            self.sigma_v = statistics.stdev(self._v_samples)
            nonzero = [abs(s) for s in self._v_samples if s != 0.0]
            self.tick = min(nonzero) if nonzero else 0.0
            self._update_gates()
            self.alpha = clamp(self.dt / SENSOR_TAU, 0.05, 0.6)
            self.lam = math.exp(math.log(0.5) * self.dt / T_FORGET)
            self.v_prev, self._v_prev_t, self.now = v, t, t
            self.phase = RUN
        return self._stop_output()

    def _update_gates(self):
        """Learning gate: ten sigma of the rest noise, clamped into a band of
        v_op (a noisy boot must not close learning, a quiet one must not open
        it to moving-odometry spikes), never below five sigma."""
        noise = max(self.sigma_v, self.tick)
        gate = 10.0 * noise
        if self.v_op > 0.0:
            gate = clamp(gate, GATE_FLOOR_FRAC * self.v_op, GATE_CAP_FRAC * self.v_op)
        self.gate_d = max(gate, 5.0 * noise)
        self.gate_s = 1.6 * self.gate_d       # psidot / v amplifies noise

    def _update_scale(self, cmd_v, passive):
        """v_op: a high-water mark of what the car is asked to do (the held
        speed only when nobody commands through here), forgotten only while
        driving -- a parked car has not become slower."""
        seen = abs(cmd_v) if cmd_v else (abs(self._held_speed()) if passive and self.rolling else 0.0)
        if seen > 0.0 or self.rolling:
            self.v_op = max(seen, self.v_op * self.lam)
        self.envelope.v_op = self.v_op
        self._update_gates()

    def _held_speed(self):
        """Median raw speed over one settling window: what the car held,
        not a single noisy tick."""
        n = max(3, int(round((self.lon_delay + self.policy.tau_d) / max(self.dt, 1e-3))))
        recent = list(self._v_hist)[-n:]
        return statistics.median(recent) if recent else self.v

    def _a_limit(self):
        """Largest believable propulsive acceleration: full throttle plus
        friction from the fit, bounded so a poisoned fit cannot widen its
        own acceptance gate."""
        p, (b0, c, _) = self.policy, self.lon.theta
        b0 = clamp(b0, p.prior_b0, 2.0 * p.prior_b0)
        return ODOM_GLITCH_MARGIN * (b0 + min(abs(min(c, 0.0)), p.prior_b0))

    def _check_plausible(self, t, v, psidot, dt, cmd_v, cmd_w):
        """Reject physically impossible odometry. One bad stretch holds the
        last effort; ODOM_GLITCH_HOLD of it stops propulsion (keeping the
        wheel angle) until the stream has been sane for ODOM_RECOVER_TIME.
        Returns an Output to publish instead, or None if the sample is good."""
        since = max(t - self._v_prev_t, dt)
        w_lim = max(ODOM_GLITCH_MARGIN * self.envelope.max_curvature(self.model, self.v_prev)
                    * max(abs(self.v_prev), self.gate_d), 1.5)
        dv = v - self.v_prev - GRAVITY * self.grade * since
        if abs(dv) > self._a_limit() * since or abs(psidot) > w_lim:
            self.now = t
            self._sane_since = None
            if self._glitch_since is None:
                self._glitch_since = t
                self.n_glitch_holds += 1
            if self.odom_ok and t - self._glitch_since >= ODOM_GLITCH_HOLD:
                self.odom_ok = False
                self.n_implausible += 1
            if self.odom_ok:
                return self._hold_output(cmd_v)
            self.pause_learning(t)
            self.v_prev, self._v_prev_t = v, t   # judge the stream on itself
            return self._stop_output(keep_steering=bool(cmd_v or cmd_w))
        self._glitch_since = None
        if not self.odom_ok:
            self.now = t
            self.v_prev, self._v_prev_t = v, t
            self._sane_since = self._sane_since if self._sane_since is not None else t
            if t - self._sane_since < ODOM_RECOVER_TIME:
                return self._stop_output(keep_steering=bool(cmd_v or cmd_w))
            self.odom_ok = True
        return None

    def _sense_motion(self, t, v, psidot_raw, dt, cmd_v):
        """Filters, the rolling latch, and what each start reveals."""
        vdot = (v - self.v_prev) / max(t - self._v_prev_t, dt) - GRAVITY * self.grade
        self._vdot_raw = vdot
        self.vdot += self.alpha * (vdot - self.vdot)
        self.psidot += self.alpha * (psidot_raw - self.psidot)
        self.v_prev, self._v_prev_t, self.v = v, t, v
        self._v_hist.append(v)
        self.v_fb += (v - self.v_fb) * (1.0 - math.exp(-dt / V_FB_TAU))
        self.v_fast += (v - self.v_fast) * (1.0 - math.exp(-dt / 0.08))
        if self._lunge_until is not None:
            self._lunge_peak = max(self._lunge_peak, abs(self.v_fast))
            if self.now >= self._lunge_until:
                if abs(self.grade) < SLOPE_SKIP:   # a hill is not the surface
                    self.lunge.add(self._lunge_peak)
                self._lunge_until = None
        if not self.rolling:
            # Two ticks over the gate, and only with a wire on or motion
            # asked for: parked odometry jitter is not a start.
            driven = abs(cmd_v) > self.stall_cmd_min or (self._cmd_hist and self._cmd_hist[-1][2] != 0.0)
            self._roll_run = self._roll_run + 1 if abs(self.v_fast) > 0.6 * self.gate_d and driven else 0
            if self._roll_run >= 2:
                self._breakaway(t, v, cmd_v)
            return
        if abs(self.v_fast) < 0.3 * self.gate_d:
            self._still_since = t if self._still_since is None else self._still_since
            if t - self._still_since > 0.3:
                self.rolling = False
        else:
            self._still_since = None
        # Passing back through the gate in the same direction is a stiction
        # release: re-arm the settling window (its acceleration is not wire).
        if abs(self.v_fast) < self.gate_d:
            if not self._below_gate:
                self._below_gate = sgn(self.v_fast) or self._roll_dir or 1.0
        elif self._below_gate:
            if sgn(self.v_fast) == self._below_gate:
                self._roll_since = self.now
            self._below_gate = False
        # A direction change is a transient for the steering fit.
        d = sgn(self.v_fast)
        if d and abs(self.v_fast) > 0.6 * self.gate_d and d != self._roll_dir:
            if self._roll_dir:
                self._dir_since = self.now
            self._roll_dir = d

    def _breakaway(self, t, v, cmd_v):
        """The wheels just broke free."""
        p = self.policy
        self._roll_run = 0
        self.rolling = True
        now = self.now
        # The wire that broke it free is still in flight: hold the wire near
        # it for one delay, and measure the lunge the controller cannot yet
        # influence.
        self._post_latch_until = now + self.lon_delay
        self._lunge_until, self._lunge_peak = now + self.lon_delay + p.tau_d, abs(self.v_fast)
        if self._stall_since is not None and now > self._stall_since and abs(self.grade) < SLOPE_SKIP:
            self.launch_time.add(now - self._stall_since)
        self._roll_since = self._dir_since = now
        self._roll_dir = d = sgn(self.v_fast) or 1.0
        self._still_since = None
        gff = self.gravity_wire()
        u = self.command_at(now - self.lon_delay)
        flat = abs(u[1]) - d * gff if u is not None and sgn(u[1]) == d else None
        # Trim wound while stuck was a bid against stiction, not cruise
        # effort: drop it (it is what lunges the car). With a trusted fit the
        # feedforward carries cruise; without one, seed the trim with the
        # derated breakaway. A braking trim is evidence against the model: kept.
        if self.iv * d > 0.0:
            self.iv = 0.0
        if not self.ff_trusted(d) and flat is not None:
            # No trusted model: seed cruise with the derated breakaway.
            self.iv = d * min(DEADBAND_TRUST * flat, self._static_cap(d))
        if flat is not None and sgn(v) == d:
            slow = self._wire_on_since is not None and t - self._wire_on_since > DEADBAND_SLOW_START
            (self.deadband.observe if slow else self.deadband.observe_upper)(d, flat)

    # -- learning ------------------------------------------------------------------------

    def _settled(self, delay, since):
        return (self.rolling and since is not None and self.now - since >= delay)

    def _learn(self, v):
        """Feed both fits from samples that carry information: settled after
        a start (stiction release is not wire), moving, not stuck, in the
        regime the model is used in, physically plausible."""
        if self.now < self._learning_after:
            self.bank.restart()
            self._bank_dir = 0.0
            return False
        p = self.policy
        in_regime = self.v_op <= 0.0 or abs(v) <= LEARN_OVERSPEED_RATIO * self.v_op
        held = self._held_speed()
        # At cruise the raw sample's scatter is noise (it would bias the fit
        # toward zero gain); only a real transient uses the raw speed.
        v_reg = v if abs(v - held) > 3.0 * self.sigma_v else held
        stuck = self._stall_since is not None or self.blocked
        ok = self._learn_moving(v, held)
        if v >= 0.0 and (self._settled(self.lon_delay + p.tau_d, self._roll_since) and in_regime and not stuck
                and abs(self.vdot) < self._a_limit() and v > self.gate_d):
            u = self.command_at(self.now - self.lon_delay)
            if u is not None and abs(u[1]) >= self._dead_wire(sgn(u[1])):
                if self.lon.update([self._ud_f, 1.0, v_reg * abs(v_reg)], self.vdot, self.lam):
                    ok = True
                    self.qd_lo, self.qd_hi = _span(self.qd_lo, self.qd_hi, self.qd)
                    self.vl_lo, self.vl_hi = _span(self.vl_lo, self.vl_hi, held)
        if (self._settled(self.lat_delay + p.tau_s, max(self._roll_since or 0.0, self._dir_since or 0.0))
                and in_regime and abs(v) > self.gate_s and abs(self.psidot) < 4.0):
            if self._us_f is not None:
                v_k = v_reg if abs(v_reg) > self.gate_s and sgn(v_reg) == sgn(v) else v
                ok = self._learn_steering(self._us_f, self.psidot / v_k, v, v_k) or ok
        return ok

    def _learn_moving(self, v, held):
        """Every moving sample whose wires are consistent feeds the delay
        comparison, and so reverse's fit: moving, not blocked, the wire at
        every candidate delay pushing the way the car moves and out of the
        dead band (a wire against motion brakes, another regime), the
        acceleration plausible. Launches and lunges count: a backup is
        mostly transient, and they are the samples that show how hard
        reverse pushes. The filters restart with each moving segment, so the
        stuck phase before it never enters; the prior, not a settling
        window, keeps a few samples from swinging the fit.
        Returns True if reverse learned."""
        direction = sgn(v)
        wires = {}
        ok = (bool(direction) and abs(v) > 0.3 * self.gate_d and not self.blocked
              and abs(self._vdot_raw) < self._a_limit())
        if ok:
            dead = self._dead_wire(direction)
            for d in self.bank.delays:
                u = self.command_at(self.now - d)
                if u is None or u[1] * direction <= 0.0 or abs(u[1]) < dead:
                    ok = False
                    break
                wires[d] = u[1]
        if not ok or direction != self._bank_dir:
            self.bank.restart()
        self._bank_dir = direction if ok else 0.0
        if not ok:
            return False
        drag = self.lon.theta[2] * v * abs(v)
        self.bank.observe(wires, self._vdot_raw - drag, direction, self.alpha, LON_RESIDUAL_SD,
                          self._lon_prior(direction), self.lam)
        if direction > 0.0:
            return False
        self.qd_lo, self.qd_hi = _span(self.qd_lo, self.qd_hi, self.qd)
        self.vl_lo, self.vl_hi = _span(self.vl_lo, self.vl_hi, held)
        return True

    def _dead_wire(self, direction):
        """Wire below which a sample says nothing about the gain: well inside
        the starting dead band -- but never above the fitted cruise wire, since
        rolling cruise below the starting threshold is real, useful data."""
        band = self.deadband.raw(direction) if direction else None
        if band is None:
            return 0.0
        dead = DEADBAND_TRUST * band
        if self.ff_trusted(direction):
            # (reverse: its cautious quantile -- a reverse stronger than its
            # prior cruises below the prior's wire, and must still be seen)
            dead = min(dead, 0.8 * abs(self._cautious_wire(direction, direction * self.v_op)))
        return dead

    def _learn_steering(self, qs, kappa, v, v_k):
        qsp, qsn = max(qs, 0.0), min(qs, 0.0)
        cells = [qsp, qsn, 0.0, 0.0] if v >= 0.0 else [0.0, 0.0, qsp, qsn]
        phi = cells + [1.0, qs * v_k * v_k]
        e_new = (kappa - self.lat.predict(phi)) ** 2      # a-priori: honest
        e_pub = (kappa - sum(a * b for a, b in zip(self.lat_pub, phi))) ** 2
        if not self.lat.update(phi, kappa, self.lam):
            return False
        self.qs_lo, self.qs_hi = _span(self.qs_lo, self.qs_hi, self.qs)
        cell = max(range(4), key=lambda i: abs(phi[i]))
        if abs(phi[cell]) >= 0.15:
            self._score_steering(cell, e_new, e_pub)
        self.envelope.observe_validated(qs, kappa, v, self.model, (self._roll_since, self._dir_since))
        if abs(qs) >= 0.5 * READY_LAT_QS_SPAN and self.steer_sign is None:
            self._sign_sum += qs * kappa
            self._sign_abs += abs(qs * kappa)
            self._sign_n += 1
            if self._sign_n >= SIGN_EVIDENCE and abs(self._sign_sum) >= SIGN_AGREEMENT * self._sign_abs:
                self._establish_sign(sgn(self._sign_sum))
        return True

    def _score_steering(self, cell, e_new, e_pub):
        """Publish the training fit only once it predicts later driving
        better than the published one in every cell it would change: many
        forward samples cannot hide a regression in reverse."""
        n, sn, sp = self._promo.get(cell, (0, 0.0, 0.0))
        self._promo[cell] = (n + 1, sn + e_new, sp + e_pub)
        total = sum(r[0] for r in self._promo.values())
        if total < PROMOTE_SAMPLES:
            return
        theta = self.lat.theta
        if not self._steering_valid(theta):
            self._promo = {}
            return
        tested = {c for c, r in self._promo.items() if r[0] >= PROMOTE_CELL_SAMPLES}
        affected = set()
        for c in range(4):
            side = 1.0 if c % 2 == 0 else -1.0
            for speed in (0.0, self.v_op):
                old = side * (self.lat_pub[c] + self.lat_pub[5] * speed ** 2) + self.lat_pub[4]
                new = side * (theta[c] + theta[5] * speed ** 2) + theta[4]
                if abs(new - old) > 0.15 * max(abs(old), 0.1):
                    affected.add(c)
        if tested and affected <= tested:
            if all(self._promo[c][1] < 0.8 * self._promo[c][2] for c in tested):
                self.lat_pub, self.lat_pub_n = list(theta), self.lat.count
            self._promo = {}
        elif total >= PROMOTE_GIVE_UP:
            self._promo = {}

    def _steering_valid(self, theta):
        """Signed geometry a steering fit must have: every cell on the servo's
        side at rest and at speed, and the trim under half of any span."""
        if len(theta) != 6 or not finite(*theta) or theta[5] > 0.0:
            return False
        sign = sgn(self.prior_a0)
        for speed in (0.0, self.v_op):
            for gain in theta[:4]:
                span = sign * (gain + theta[5] * speed * speed)
                if sign * gain <= 0.0 or span <= 0.0 or abs(theta[4]) >= 0.5 * span:
                    return False
        return True

    def _establish_sign(self, sign):
        """Lock the servo direction; cells still at the declared seed carry
        no evidence and move to the signed prior so they cannot outvote it."""
        self.steer_sign = sign
        self.envelope.prior_a0 = self.prior_a0
        seed = self.policy.prior_a0
        if self.prior_a0 != seed:
            for theta in (self.lat.theta, self.lat_pub):
                for k in range(4):
                    if abs(theta[k] - seed) <= 0.1 * abs(seed):
                        theta[k] = self.prior_a0

    def _reopen_steering_fit(self):
        """A collapsed steering gain learned from a dead actuator is confident;
        re-open it so a recovered actuator can re-teach it."""
        self.lat.inflate(P0)

    # -- control ---------------------------------------------------------------------------

    def _static_cap(self, s_dir):
        """The wire that holds a speed cannot exceed the wire that breaks the
        car free: the measured breakaway, else launch floor plus margin."""
        band = self.deadband.raw(s_dir) if s_dir else None
        return band if band is not None else self.policy.launch_floor + LAUNCH_CAP_MARGIN

    def _cruise_wire(self, s_dir, cmd_v):
        """Flat-ground wire that holds cmd_v, from the trusted fit, evaluated
        at the setpoint (not the measurement: that would be undelayed
        feedback) and inside the speed span it was fitted on (reverse: the
        span driven either way). The static part is capped at the breakaway;
        the clamp is on the sum because the collinear terms can cancel."""
        g, c, b2 = self.lon_params(s_dir)
        v_ff = cmd_v if self.vl_lo is None else clamp(cmd_v, self.vl_lo, self.vl_hi)
        if s_dir < 0.0 and self.vl_lo is not None:
            v_ff = max(cmd_v, min(self.vl_lo, -self.vl_hi))
        drag = -b2 * v_ff * abs(v_ff) / g
        cap = self._static_cap(s_dir) + max(0.0, drag * s_dir)
        return clamp(-c / g + drag, -cap, cap)

    def _feedforward(self, s_dir, cmd_v):
        """The cruise wire fed forward: the fit's prediction (reverse: the
        posterior mean). Its uncertainty is not taken off the effort -- a
        wire under the rolling friction stops the car, and the next start
        lunges (bag 09-23: 13 stop-go cycles per backup); overshoot is
        limited where it arises, at the start and the handover."""
        return self._cruise_wire(s_dir, cmd_v)

    def _cautious_wire(self, s_dir, cmd_v):
        """The cruise wire a start begins under: reverse's posterior
        FF_CAUTION_Z sigma toward less effort (a start rides up from there;
        too much lunges the car). It closes on the mean as reverse driving
        pins the fit down."""
        w = self._cruise_wire(s_dir, cmd_v)
        if s_dir >= 0.0:
            return w
        (g, _), cov = self.reverse_fit()
        dg, dc = -w / g, -1.0 / g                    # d wire / d (gain, offset)
        var = dg * dg * cov[0][0] + 2.0 * dg * dc * cov[0][1] + dc * dc * cov[1][1]
        return min(0.0, w + FF_CAUTION_Z * math.sqrt(max(var, 0.0)))

    def _reversal(self, v, direction, dt, gff):
        """A request to change direction while moving: brake to rest, wait
        out the response delay, then start the new leg from a stop."""
        if self._reversal_target and direction != self._reversal_target:
            self._reversal_target = 0.0
        if (not self._reversal_target and direction and self._cmd_dir
                and direction != self._cmd_dir and v * direction < -self.gate_d):
            self._reversal_target, self._reversal_still = direction, 0.0
        if not self._reversal_target:
            return None
        self.iv = self._transfer = 0.0
        self._floor = self._cap = self._floor_dir = 0.0
        self._ff_wire, self._steer_wait = 0.0, False
        stop_speed = max(0.3 * self.gate_d, 3.0 * self.sigma_v)
        self._reversal_still = self._reversal_still + dt if abs(v) <= stop_speed else 0.0
        if self._reversal_still >= max(2.0 * dt, self.lon_delay + self.policy.tau_d):
            self._reversal_target = 0.0
            self.rolling, self._roll_run, self._cmd_dir = False, 0, direction
            return None
        brake_time = max(dt, self.lon_delay + self.policy.tau_d)
        brake = 0.0 if abs(v) <= stop_speed else -v / (self.b0_fb * brake_time)
        return self.prev_us, clamp(brake + gff, -1.0, 1.0)   # wheels held until stopped

    def _steer(self, v, cmd_v, cmd_w, dt):
        """Invert the published steering model, with a curvature trim per
        (travel direction x steering side) cell."""
        p = self.policy
        v_floor = max(V_EFF_FLOOR_FRAC * self.v_op, 1e-3)
        v_eff = cmd_v if abs(cmd_v) > v_floor else (sgn(v) or sgn(cmd_v) or 1.0) * max(abs(v), v_floor)
        # No more curvature than the car has, at the speed it is about to do.
        kappa_max = self.envelope.max_curvature(self.model, v_eff, derate=False)
        kappa_des = clamp(cmd_w / v_eff, -kappa_max, kappa_max)
        # The trim compares today's yaw with the curvature commanded one
        # lateral dead time ago in the same cell -- the command that caused it.
        lag = self.lat_delay + p.tau_s
        self._iw_key = (sgn(v_eff) or 1.0, sgn(kappa_des) or self._iw_key[1])
        self._kappa_hist.append((self.now, kappa_des, self._iw_key))
        while self._kappa_hist and self.now - self._kappa_hist[0][0] > 2.0 * lag + 1.0:
            self._kappa_hist.popleft()
        past = next(((k, key) for s, k, key in reversed(self._kappa_hist) if s <= self.now - lag), None)
        if (past is not None and past[1] == self._iw_key and abs(self.prev_us) < 0.95
                and v * v_eff > 0.0 and abs(v) > 0.5 * self.gate_d):
            kappa_meas = self.psidot / (sgn(v_eff) * abs(v))
            weight = min(1.0, abs(v) / max(self.v_op, 1e-3))
            self.iw = clamp(self.iw + self.ki_w * weight * (past[0] - kappa_meas) * dt,
                            -p.iw_max, p.iw_max)
        a0l, a0r, a0lr, a0rr, a1, a2 = self.lat_pub
        if self.ready_lat:
            a0l, a0r, a0lr, a0rr = sane_gain_cells((a0l, a0r, a0lr, a0rr), self.prior_a0)
            a2 = min(a2, 0.0)
        else:
            a0l = a0r = a0lr = a0rr = self.prior_a0
            a1 = a2 = 0.0
        knet = kappa_des + self.iw - a1
        a0 = (a0l if knet >= 0.0 else a0r) if v_eff >= 0.0 else (a0lr if knet >= 0.0 else a0rr)
        span = a0 + a2 * v_eff * v_eff
        if abs(a0) > p.den_min and abs(span) > p.den_min:
            self.steering_fault = False
            floor = SPAN_FLOOR * abs(a0)
            den = span if abs(span) >= floor and span * a0 > 0.0 else sgn(a0) * floor
        else:
            # A collapsed gain is a dead servo or linkage, not the car. Steer
            # on the prior so a live actuator re-teaches the gain.
            den = self.prior_a0
            if not self.steering_fault:
                self._reopen_steering_fit()
            self.steering_fault = True
        return clamp(knet / den, -1.0, 1.0)

    def _control(self, cmd_v, cmd_w, dt):
        p = self.policy
        v = self.v_fb
        direction = sgn(cmd_v) if abs(cmd_v) > self.stall_cmd_min else 0.0
        gff = self.gravity_wire()
        brake = self._reversal(v, direction, dt, gff)
        if brake is not None:
            return brake
        us = self._steer(v, cmd_v, cmd_w, dt)

        if direction and self._cmd_dir and direction != self._cmd_dir:
            self.iv = self._transfer = 0.0
        if direction:
            self._cmd_dir = direction
        err = cmd_v - v
        b0 = self.gain_fb(sgn(cmd_v) or sgn(v))
        a_des = clamp(self.kp_v * err, -b0, b0)
        # Conditional integration: no winding into a limit already shaping the wire.
        if not (self._shaped and sgn(err) == self._shaped):
            self.iv = clamp(self.iv + self.ki_v * err * dt / b0, -IV_MAX, IV_MAX)
        # Rolling against the request: brake on P only, no feedforward.
        reversing = bool(direction) and v * direction < -self.gate_d
        if reversing:
            self.iv = 0.0
        # Moving: rolling, or a start's first motion (the rolling latch waits
        # for two ticks over the gate; with odometry latency the car is well
        # under way by then).
        moving = self.rolling or (bool(direction) and self.v * direction > 0.3 * self.gate_d)
        handover, self._moving = moving and not self._moving and not reversing, moving
        if reversing or not moving:
            self._transfer = 0.0
        if handover and self.ff_trusted(direction) and self.iv * direction > 0.0:
            self.iv = 0.0      # trim wound while stuck was a bid against stiction
        s_dir = sgn(v) if abs(v) > self.gate_d else (sgn(cmd_v) or sgn(v))
        trusted = self.ff_trusted(s_dir)
        # From rest a start begins under the cautious wire (the launch floor
        # rides up from there); moving, the model's prediction.
        ff = ((self._feedforward if moving else self._cautious_wire)(s_dir, cmd_v)
              if trusted else 0.0)
        if trusted != self._lon_trusted and self.rolling and not reversing:
            # Bumpless: a feedforward source change moves into the trim.
            self.iv = clamp(self.iv + (self._ff_wire or 0.0) - ff, -IV_MAX, IV_MAX)
        self._lon_trusted = trusted
        self._ff_wire = 0.0 if reversing else (ff if trusted else None)
        raw = a_des / b0 + gff + self.iv + (ff if not reversing and v * s_dir >= 0.0 else 0.0)
        raw += self._handover_wire(raw, direction, handover, dt)
        ud = clamp(raw, -1.0, 1.0)
        self._clip = sgn(raw - ud)
        self._floor = self._floor_dir = self._cap = 0.0
        self._floor_pinned = False

        # Wheels first: from rest the throttle waits until the modelled servo
        # is within the planner's margin band, so a leg starts on its arc.
        self._steer_wait = bool(direction) and not self.rolling and abs(us - self.qs) > self.steer_wait_tol
        if self._steer_wait:
            self.iv = self._transfer = 0.0
            return us, gff
        if direction and self.rolling and self.now < self._post_latch_until and err * direction > 0.0:
            base = self.deadband.raw(direction) or p.launch_floor
            self._cap = min(1.0, base + LAUNCH_CAP_MARGIN + max(0.0, gff * direction))
            self._floor_dir = direction
        if direction and not self.rolling and err * direction > 0.0:
            self._launch_floor(direction, gff, dt)
            if moving:
                self._floor = 0.0              # under way: the handover carries the wire
            ud = direction * max(ud * direction, self._floor)
        if cmd_v == 0.0 and cmd_w == 0.0:
            self.iv = self._transfer = 0.0   # stop means stop, not "servo to zero speed"
            return 0.0, 0.0
        return us, ud

    def _handover_wire(self, raw, direction, handover, dt):
        """Launch-to-rolling handover, at the first motion. The loop takes
        over from the wire that broke the car free where that is less than
        the model's rolling wire: the difference is held as a transfer term
        that relaxes onto zero over one loop dead time -- as fast as the
        speed feedback can see the result -- stretched by the gain's
        uncertainty (the upper quantile over the mean), so a wire the model
        is unsure of is approached slowly (a reverse twice as strong as its
        prior breaks free at half the wire the prior predicts). Where the
        breakaway wire is more, the loop starts from the model: static
        friction exceeds rolling friction, so it bounds the need only from
        above, and holding it lunges the car. The model then already holds
        this start's own motion (the moving samples are learned from the
        first one), so it is not the pre-drive guess that stopped the car
        in bag 09-23."""
        if handover and direction and 0.0 < self.prev_ud * direction < raw * direction:
            self._transfer = self.prev_ud - raw
        if self._transfer:
            g, _, _ = self.lon_params(direction)
            tau = (self.lon_delay + self.policy.tau_d + V_FB_TAU) * max(1.0, self.gain_fb(direction) / max(g, 1e-6))
            self._transfer *= math.exp(-dt / tau)
        return self._transfer

    def _launch_floor(self, direction, gff, dt=0.0):
        """Starting from rest: the wire goes straight to the learned breakaway
        (only until the wheels turn), then rides up slowly while stuck."""
        p, db = self.policy, self.deadband
        if db._pick(direction, '').confirmed:
            floor = db._pick(direction, '').value
        elif db.value(direction) > 0.0:
            floor = db.value(direction)       # fast-start bounds read high: derated
        else:
            seen = db.lowest(direction)
            floor = p.launch_floor if seen is None else min(p.launch_floor, DEADBAND_TRUST * seen)
        cruise = abs(self._cautious_wire(direction, direction * self.v_op)) if self.ff_trusted(direction) else None
        recent = db.recent(direction)
        if recent is not None:
            # The surface right now: start from the derated recent breakaway,
            # never below the cruise wire.
            floor = min(max(DEADBAND_TRUST * recent, cruise or 0.0), DEADBAND_MAX)
        elif cruise:
            floor = min(floor, cruise)        # creep up from the cruise wire
        # Time stuck: wanted and not moving. The first motion stops the ride
        # (the latch waits for two ticks over the gate; with odometry
        # latency, riding on until then is what lunges a sticky car).
        if self._stall_since is None:
            self._ride_t = 0.0
        elif self.v * direction <= 0.3 * self.gate_d:
            self._ride_t += dt
        stuck = max(0.0, self._ride_t - (self.lon_delay + p.tau_d))   # give the floor one round trip
        ceiling = p.launch_effort_limit or min(1.0, floor + IV_MAX)
        # The ride raises force, not wire, at LAUNCH_CAP_RATE x forward's gain:
        # a stronger or still uncertain reverse (the loop's gain, its upper
        # quantile) rides up slower.
        rate = LAUNCH_CAP_RATE * self.gain_fb(1.0) / self.gain_fb(direction)
        floor = min(ceiling, min(floor, ceiling) + rate * stuck)
        self._floor_pinned = floor >= ceiling - 1e-9
        uphill = gff * direction              # the floor is flat-ground breakaway
        self._floor, self._floor_dir = max(floor + uphill, 0.0), direction
        self._cap = min(1.0, min(p.launch_effort_limit or 1.0, floor + LAUNCH_CAP_MARGIN)
                        + max(0.0, uphill))

    def _reflex(self, us, ud, cmd_v, t):
        """Stall and blocked detection. Stalled: motion wanted, none seen for
        STALL_TIME. Blocked: still stuck BLOCKED_AFTER at full launch effort
        -- an obstacle, so stop pushing for a while, then retry."""
        want = abs(cmd_v) > self.stall_cmd_min
        if self._blocked_until is not None:
            if self._blocked_until <= t or not want:
                self._blocked_until, self.blocked = None, False
            if self.blocked:
                self.prev_ud = self.iv = self._transfer = self._floor = self._cap = 0.0
                return us, 0.0, True
        if self._steer_wait or self._reversal_target:
            self._stall_since = self._capped_since = None
            return us, ud, False
        if not want or self.rolling:
            if self.rolling:
                self._failures = 0
            self._stall_since = self._capped_since = None
            return us, ud, False
        self._stall_since = self._stall_since if self._stall_since is not None else t
        stalled = t - self._stall_since > STALL_TIME
        if stalled and (self._floor_pinned or abs(self.iv) >= IV_MAX - 1e-9):
            self._capped_since = self._capped_since if self._capped_since is not None else t
            if t - self._capped_since > BLOCKED_AFTER:
                self._failures += 1
                hold = BLOCKED_HOLD if self._failures >= BLOCKED_RETRIES else BLOCKED_RELEASE
                self.blocked, self._blocked_until = True, t + hold
                self._stall_since = self._capped_since = None
                self.prev_ud = self.iv = self._transfer = self._floor = self._cap = 0.0
                return us, 0.0, True
        return us, ud, stalled

    def _check_overspeed(self, cmd_v):
        """Safety net under the model: measured speed well past the request,
        in the requested direction, takes propulsion off (a braking wire
        stays, e.g. downhill) until it is back under. The loop gains are
        sized for ~0.9 s of dead time, so feedback alone let a feedforward
        0.2 wire too strong run the car to 2.5x the request (bag 09-23)."""
        d = sgn(cmd_v) if abs(cmd_v) > self.stall_cmd_min else 0.0
        limit = OVERSPEED_RATIO * abs(cmd_v) + OVERSPEED_MARGIN_FRAC * self.v_op
        over = d if d and self.v_fb * d > limit else 0.0
        if over and not self._overspeed_dir:
            self.n_overspeed += 1
        self._overspeed_dir = over

    # -- output ------------------------------------------------------------------------------

    def _publish(self, us, ud, learning, stalled, dt):
        p = self.policy
        us = self._slew(self.prev_us, clamp(us, -1.0, 1.0), p.max_steer_rate * dt)
        asked = clamp(ud, -1.0, 1.0)
        rate = p.max_drive_rate * (2.0 if abs(asked) < abs(self.prev_ud) else 1.0)
        ud = self._slew(self.prev_ud, asked, rate * dt)
        self._shaped = self._clip or sgn(asked - ud)
        if self._floor > 0.0 and self._floor_dir:
            # The launch floor bypasses the slew: ramping to the breakaway
            # through the slew just re-creates the stiction wait.
            ud = self._floor_dir * max(ud * self._floor_dir, self._floor)
        if self._cap > 0.0 and self._floor_dir:
            ud = clamp(ud, -self._cap, self._cap)
        if self._overspeed_dir:
            # After the floor and the slew: at once, whatever the launch holds.
            ud = self._overspeed_dir * min(ud * self._overspeed_dir, 0.0)
        self.prev_us, self.prev_ud = us, ud
        if not self.external_history:
            self.record_command(self.now, us, ud)
        return Output(steer=us, drive=ud, learning=learning, stalled=stalled,
                      v=self.v, psidot=self.psidot)

    @staticmethod
    def _slew(prev, target, limit):
        return target if limit <= 0.0 else prev + clamp(target - prev, -limit, limit)

    def _hold_output(self, cmd_v):
        """A single implausible sample: keep the cruise effort (feedforward
        plus settled trim, never more than was on the wire), drop the
        acceleration effort. A stop or direction change still stops."""
        if abs(cmd_v) <= self.stall_cmd_min or cmd_v * self._cmd_dir <= 0.0:
            return self._stop_output()
        s = sgn(cmd_v)
        drive = self.prev_ud
        if self._ff_wire is not None and drive * s > 0.0:
            gff = self.gravity_wire()
            drive = s * clamp((self._ff_wire + self.iv + self._transfer) * s, 0.0, abs(drive - gff))
            drive = clamp(drive + gff, -1.0, 1.0)
        self.prev_ud = drive
        return Output(steer=self.prev_us, drive=drive, v=self.v, psidot=self.psidot)

    def _stop_output(self, keep_steering=False):
        self.prev_us = self.prev_us if keep_steering else 0.0
        self.prev_ud = 0.0
        return Output(steer=self.prev_us, v=self.v, psidot=self.psidot)

    # -- persistence -------------------------------------------------------------------------

    def plausible(self):
        """Is the published steering model worth saving? A model learned while
        an actuator was dead says the car cannot steer; saved, a wiring fault
        becomes permanent. All four cells alive and sign-consistent."""
        m, v2 = self.model, self.v_op ** 2
        raw = (m.a0l, m.a0r, m.a0l_rev, m.a0r_rev)
        spans = [abs(g + m.a2 * v2) for g in raw]
        return (finite(*spans) and min(spans) > self.policy.den_min
                and list(sane_gain_cells(raw, self.prior_a0)) == list(raw)
                and not self.steering_fault)

    def state(self):
        """Everything worth carrying across a reboot (see load_state)."""
        p = self.policy
        lon_ok = self.lon_plausible()
        return {
            'version': STATE_VERSION,
            'lat_validated': True,
            'lon_validated': lon_ok,       # "longitudinal" is a usable fit
            'lateral': list(self.lat_pub),
            'n_lat': int(self.lat_pub_n),
            # One gain, reverse as the offset holding reverse's cruise wire:
            # what the previous controllers can read (this one reads only
            # b1 + b3 from it, reverse comes from reverse_evidence).
            'longitudinal': self.lon_b if lon_ok else [p.prior_b0, 0.0, 0.0, 0.0],
            'n_lon': int(self.lon.count) if lon_ok else 0,
            # (the previous controller mirrors reverse until 'rev' reaches 40)
            'n_lon_dir': {'fwd': int(self.lon.count) if lon_ok else 0,
                          'rev': int(self.rev.count) if lon_ok else 0},
            'reverse_evidence': (self.rev if lon_ok else PriorRegression(2)).state(),
            'lat_delay': self.lat_delay,
            # the learned throttle delay (the next start's prior) and the
            # candidates' evidence behind it
            'lon_delay': self.lon_delay if lon_ok else p.lon_delay,
            'delay_bank': self.bank.state() if lon_ok else None,
            'spans': {'qd': [self.qd_lo, self.qd_hi] if lon_ok else [None, None],
                      'vl': [self.vl_lo, self.vl_hi] if lon_ok else [None, None],
                      'qs': [self.qs_lo, self.qs_hi]},
            'envelope': self.envelope.state(),
            'envelope_validation_version': 1,
            'deadband': self.deadband.state(),
            'lunge': list(self.lunge.vals),
            'launch_time': list(self.launch_time.vals),
            'trim': self.trim_cells(),
            'v_op': self.v_op,
            'steer_sign': self.steer_sign,
        }

    def load_state(self, d):
        """Restore a saved profile (versions 1-4). Returns False, changing
        nothing that matters, if the file is not a valid profile.

        Covariances re-open to a fresh model's: the parameters are probably
        right, but tyres, floor and battery may have changed. Older layouts
        are expanded (3/4-parameter steering fits seed all four cells), a
        pre-validation envelope is discarded, and a version-4 throttle fit
        that was only a training candidate is adopted if it is physically a
        car and agrees with that file's measured cruise wire.
        """
        if not isinstance(d, dict) or d.get('version') not in (1, 2, 3, 4):
            return False
        lat, lon = d.get('lateral'), d.get('longitudinal')
        if not isinstance(lat, list) or len(lat) not in (3, 4, 6) or not finite(*lat):
            return False
        if not isinstance(lon, list) or len(lon) not in (3, 4) or not finite(*lon):
            return False
        lat = {3: lambda l: [l[0]] * 4 + l[1:], 4: lambda l: [l[0], l[1], l[0], l[1]] + l[2:],
               6: lambda l: list(l)}[len(lat)](lat)
        lon = list(lon) + [0.0] * (4 - len(lon))
        p = self.policy
        try:
            n_lat, n_lon = max(int(d.get('n_lat', 0)), 0), max(int(d.get('n_lon', 0)), 0)
        except (TypeError, ValueError):
            return False
        spans = d.get('spans') or {}
        if not isinstance(spans, dict):
            return False
        envelope, deadband = CurvatureEnvelope(p), DeadBand()
        if d['version'] >= 2:
            if not envelope.load(d.get('envelope')):
                return False
            if 'deadband' in d and not deadband.load(d['deadband']):
                return False
            if d.get('envelope_validation_version') != 1:
                envelope = CurvatureEnvelope(p)   # unvalidated legacy evidence
            qd, vl, qs = (_load_span(spans.get(k)) for k in ('qd', 'vl', 'qs'))
        else:
            qd = vl = qs = (None, None)           # v1 evidence was mis-aligned
            n_lat = n_lon = 0
        # Reverse evidence; files without it (or with a damaged one) reverse
        # on the prior, forward's mirror image.
        rev = PriorRegression(2)
        rev.load(d.get('reverse_evidence'))
        candidate = self._v4_candidate(d, deadband)
        if candidate is not None:
            lon, n_lon, qd, vl = candidate

        # Valid: commit.
        self.envelope, self.deadband = envelope, deadband
        v_op = d.get('v_op')
        self.v_op = float(v_op) if finite(v_op) and v_op > 0.0 else 0.0
        self.envelope.v_op = self.v_op
        self._update_gates()
        sign = d.get('steer_sign')
        if sign in (1, -1):
            self._establish_sign(float(sign))
            seed = p.prior_a0
            lat = [self.prior_a0 if abs(c - seed) <= 0.1 * abs(seed) else c for c in lat[:4]] + lat[4:]
        lat = list(sane_gain_cells(lat[:4], self.prior_a0)) + lat[4:]
        if not self._steering_valid(lat):
            lat, n_lat = [self.prior_a0] * 4 + [0.0, 0.0], 0
            self.envelope = CurvatureEnvelope(p)
            self.envelope.v_op, self.envelope.prior_a0 = self.v_op, self.prior_a0
        self.lat.seed(lat, n_lat, P0)
        self.lat_pub, self.lat_pub_n = list(lat), n_lat
        self.qs_lo, self.qs_hi = qs
        if finite(d.get('lat_delay')) and 0.0 < d['lat_delay'] <= 2.5:
            self.lat_delay = float(d['lat_delay'])
        if lon[2] > 0.0:
            # positive drag is not physics: move it onto the bias, keeping
            # the persisted cruise wire at the judging speed
            judge = self.v_op or max(abs(vl[0] or 0.0), abs(vl[1] or 0.0))
            lon[1] += lon[2] * min(judge, vl[1] or judge) ** 2
            lon[2] = 0.0
        judge_v = self.v_op or max(abs(vl[0] or 0.0), abs(vl[1] or 0.0))
        self.lon.seed([lon[0], lon[1] + lon[3], lon[2]], n_lon, P0)
        self.bank = DelayBank(DELAY_CANDIDATES, p.lon_delay, DELAY_PRIOR_SD)
        if lon_sane([lon[0], 0.0, lon[2], lon[1] + lon[3]], vl[0], vl[1], p, judge_v,
                    self.deadband.raw(1.0)):
            self.qd_lo, self.qd_hi = qd
            self.vl_lo, self.vl_hi = vl
            lon_delay = d.get('lon_delay')
            if n_lon and finite(lon_delay) and 0.0 < lon_delay <= 2.5:
                # The saved delay is the prior; the saved candidates, if the
                # grid matches, carry on. Otherwise (older files) the file's
                # reverse evidence was taken at its delay.
                self.bank = DelayBank(DELAY_CANDIDATES, float(lon_delay), DELAY_PRIOR_SD)
            if not self.bank.load(d.get('delay_bank'), self.bank.prior_delay):
                self.bank.fits[self.bank.best][-1.0] = rev
        else:
            self.lon.seed([p.prior_b0, 0.0, 0.0], 0, P0)
        for key, win, bound in (('lunge', self.lunge, 5.0), ('launch_time', self.launch_time, 60.0)):
            win.load(d.get(key), 0.0, bound)
        trim = d.get('trim')
        for key, val in (trim.items() if isinstance(trim, dict) else ()):
            parts = key.split('_') if isinstance(key, str) else []
            if len(parts) == 2 and finite(val):
                cell = (1.0 if parts[0] == 'fwd' else -1.0, 1.0 if parts[1] == 'left' else -1.0)
                self._iw_cells[cell] = clamp(float(val), -p.iw_max, p.iw_max)
        return True

    def _v4_candidate(self, d, deadband):
        """Version 4 kept an unpromoted throttle fit as 'lon_candidate' while
        control ran on the measured cruise wire ('gain_probe' eq windows).
        Adopt it if it is a car and its cruise wire at v_op is within 25% of
        that measured wire in each direction measured. Its regressor was not
        filtered like its target, which under-reads the gain; the fit is
        scaled up to at least the gain the old controller ran on (2 x prior),
        which keeps every cruise wire it predicts. The file's lon_delay (not
        the candidate's, found with that regressor) is kept.
        Returns (theta, count, qd_span, vl_span) or None."""
        c = d.get('lon_candidate')
        if d.get('version') != 4 or d.get('lon_validated') is True or not isinstance(c, dict):
            return None
        try:
            th, n, delay = list(c['theta']), c['count'], c['delay']
            qd, vl = _load_span(c.get('qd')), _load_span(c.get('vl'))
        except (KeyError, TypeError):
            return None
        if (len(th) != 4 or not finite(*th, delay) or th[0] <= 0.0 or th[2] > 0.0
                or not isinstance(n, int) or isinstance(n, bool) or n <= 0
                or not 0.0 < delay <= 2.5):
            return None
        v_op = d.get('v_op') if finite(d.get('v_op')) and d.get('v_op') > 0 else None
        if v_op is None or not lon_sane(th, vl[0], vl[1], self.policy, v_op, deadband.raw(1.0)):
            return None
        probe = d.get('gain_probe') if isinstance(d.get('gain_probe'), dict) else {}
        for direction, key in ((1.0, 'eq_fwd'), (-1.0, 'eq_rev')):
            eq = probe.get(key)
            if not (isinstance(eq, list) and len(eq) >= DEADBAND_EVIDENCE and finite(*eq)):
                continue
            v = direction * v_op
            ff = -(th[1] + th[2] * v * abs(v) + th[3] * direction) / th[0] * direction
            if not 0.75 * statistics.median(eq) <= ff <= 1.25 * statistics.median(eq):
                return None
        k = max(1.0, 2.0 * self.policy.prior_b0 / th[0])
        return [k * x for x in th], n, qd, vl
