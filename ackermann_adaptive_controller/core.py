# Copyright 2026 Lucas Foulkes
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE file or at https://opensource.org/licenses/MIT.

"""Odometry-feedback steering and throttle control that learns while driving.

SENSE listens at rest to measure odometry noise; RUN drives and learns. No
I/O happens here: the node feeds odometry, velocity commands and delivered
actuator commands in and publishes what comes out; the tests drive the same
object against a numerical plant.

Only what can be observed directly is learned:
  throttle   |wire| that holds a speed, per travel direction:
             hold = w0 + w1*|v| + kg*climb      (climb = sin of the uphill pitch)
             from windows with no net acceleration (the mean wire held the
             mean speed), so no acceleration is differenced; once the
             acceleration per wire is known, w0 follows the ground from
             every window of driving (wire - speed change / b);
             and the breakaway wire per direction, from starts.
  steering   curvature = a0[cell]*qs + a1 + a2*qs*v^2, cell = travel dir x side,
             by RLS on settled samples, inverted through a published copy that
             a newer fit replaces only after predicting later driving better;
             and the full-lock curvature per cell, from hard-steered samples.
Control: throttle = hold(request) + PI on the speed error; from rest a start
begins just under the breakaway and ramps until the car moves; a change of
direction brakes to rest and pauses at neutral first.
"""

import math
import statistics
from collections import deque
from dataclasses import dataclass

from .belief import Belief
from .dynamics import DELAYS, SteeringDelay, Stopping, ThrottleResponse
from .identification import RLS
from .math_utils import finite, clamp, sgn, sane_gain_cells, _span, _load_span
from .motion import TwistEstimator
from .policy import *  # noqa: F401,F403  (the constants are the policy)
from .policy import Policy
from .response import DeadBand, Model, TurningLimit, _Window

SENSE = 'SENSE'
RUN = 'RUN'
STATE_VERSION = 5
MODES = ('stop', 'start', 'drive', 'brake', 'neutral', 'steer_wait', 'coast')


@dataclass
class Output:
    """One control step's result."""

    steer: float = 0.0
    drive: float = 0.0
    learning: bool = False
    stalled: bool = False
    v: float = 0.0
    psidot: float = 0.0


class HoldCurve:
    """|wire| that holds a speed in one travel direction:
    w0 + w1*|v| + kg*climb, by RLS from windows with no net acceleration.

    Until the first window the curve is the direction's own prior (w0 a
    fraction of its measured breakaway); the first window starts the fit
    from there. While learning, a window far off an established fit is not
    the car (a push, a snag) and is skipped. Once it predicts the hold wire
    at the operating speed to HOLD_CONFIDENT and its windows agree, it
    settles (belief.py): frozen, every window only checks it, and a run of
    misses re-opens it from where it is."""

    def __init__(self):
        self.fit = RLS([0.0, 0.0, 0.0], 1.0, P_MAX,
                       bounds=[(0.0, 1.0), (0.0, None), (0.0, None)])
        self._open()
        self.resid_var = HOLD_RESID_SD ** 2
        self.belief = Belief()

    def _open(self):
        self.fit.P = [[HOLD_P0[i] if i == j else 0.0 for j in range(3)] for i in range(3)]

    def confident(self, speed):
        """Its hold wire at this speed is known to HOLD_CONFIDENT."""
        phi = (1.0, abs(speed), 0.0)
        var = sum(phi[i] * self.fit.P[i][j] * phi[j] for i in range(3) for j in range(3))
        return self.count >= HOLD_SETTLE_MIN and math.sqrt(max(var, 0.0) * self.resid_var) <= HOLD_CONFIDENT

    @property
    def count(self):
        return self.fit.count

    @staticmethod
    def prior(w0):
        return [w0, HOLD_W1_PRIOR, HOLD_KG_PRIOR]

    def params(self, w0_prior):
        return tuple(self.fit.theta) if self.count else tuple(self.prior(w0_prior))

    def wire(self, speed, climb, w0_prior):
        """Signed along travel: negative on a descent steep enough to need a brake."""
        w0, w1, kg = self.params(w0_prior)
        return clamp(w0 + w1 * abs(speed) + kg * climb, -1.0, 1.0)

    def observe(self, speed, climb, wire, w0_prior, v_op):
        """One steady window. Returns (learned, belief event or None)."""
        if not finite(speed, climb, wire):
            return False, None
        if not self.count:
            self.fit.theta = self.prior(w0_prior)
        phi = [1.0, abs(speed), climb]
        r = wire - self.fit.predict(phi)
        z = r / math.sqrt(self.resid_var)
        event = None
        if self.belief.settled:
            event = self.belief.observe(z)
            if event != 'reopened':
                return False, None
            self._open()                      # learn again from here
        elif self.count >= HOLD_GATE_AFTER and abs(z) > HOLD_OUTLIER_SIGMA:
            return False, None
        if not self.fit.update(phi, wire, 1.0):
            return False, event
        self.resid_var = max(0.9 * self.resid_var + 0.1 * r * r, 0.01 ** 2)
        if event is None:
            event = self.belief.observe(z, self.confident(v_op))
        return True, event

    def state(self):
        return {'theta': list(self.fit.theta), 'count': int(self.count),
                'resid_sd': math.sqrt(self.resid_var), 'P': [list(row) for row in self.fit.P],
                'belief': self.belief.state_dict()}

    def load(self, d):
        """Restore a saved curve with an open covariance. False if malformed."""
        try:
            th, n = list(d['theta']), int(d['count'])
        except (KeyError, TypeError, ValueError):
            return False
        if len(th) != 3 or not finite(*th) or n < 0 or not 0.0 <= th[0] <= 1.0 \
                or th[1] < 0.0 or th[2] < 0.0:
            return False
        self.fit.theta, self.fit.count = th, n
        sd = d.get('resid_sd')
        if finite(sd) and sd > 0.0:
            self.resid_var = sd * sd
        P = d.get('P')
        if (isinstance(P, list) and len(P) == 3 and all(isinstance(r, list) and len(r) == 3 for r in P)
                and all(finite(*r) for r in P) and all(P[i][i] > 0.0 for i in range(3))):
            self.fit.P = [[float(x) for x in r] for r in P]   # its confidence, not re-opened
        self.belief.load(d.get('belief'))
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
        self.v = self.v_fb = self.v_fast = self.v_seen = 0.0
        self.noise_v = 0.0                        # odometry speed noise over the last second
        self._v_recent = deque()                  # (t, v) over MOTION_WINDOW_MAX
        self._d2 = deque()                        # (t, |second difference of the speed|)
        self.motion_window = 0.0
        self.psidot = 0.0
        self.grade = 0.0       # sin(nose-down pitch): gravity pushes forward by G*grade
        self._hist = deque(maxlen=512)            # (t, v, grade)
        self._v_samples = []
        self.sigma_v = self.tick = 0.0
        self.alpha, self.lam = 0.33, 0.999
        self.v_op = 0.0        # operating speed: what the car is asked to do
        self.gate_d = self.gate_s = 0.0

        # Throttle: hold curves and breakaway, per travel direction.
        self.hold = {1.0: HoldCurve(), -1.0: HoldCurve()}
        self._steady_at = {1.0: float('-inf'), -1.0: float('-inf')}
        self._ground_told = {}                    # w0 last told in the log, per direction
        self._ground_P = {1.0: GROUND_START_SD ** 2, -1.0: GROUND_START_SD ** 2}   # its variance
        self._ground_t, self._ground_at = {}, {}  # last reading of it; last window end
        self._ground_odd = {}                     # sign of the last reading's miss if it was odd, else None
        self.deadband = DeadBand()
        self.lunge = _Window(DEADBAND_EVIDENCE)          # peak speed after breakaway
        self.launch_time = _Window(DEADBAND_EVIDENCE)    # request at rest -> wheels turning
        self._lunge_until, self._lunge_peak = None, 0.0

        # Steering. a2 <= 0 is physics, enforced with the excess moved onto
        # the cell gains (the fitted sum at the sample is preserved).
        self.lat = RLS([p.prior_a0] * 4 + [0.0, 0.0], P0, P_MAX,
                       bounds=[None] * 5 + [(None, 0.0)], absorber=(0, 1, 2, 3))
        self.lat_pub = list(self.lat.theta)      # what control inverts
        self.lat_pub_n = 0
        self.events = []                         # (what, what happened), for the node's log
        # "This is weird" for the published steering model: a run of steady
        # samples it misses (by what the training fit achieves) re-opens the
        # training fit, which then catches up in seconds, not minutes.
        self._lat_surprise = Belief()
        self._lat_surprise.state = 'settled'
        self._lat_noise = LAT_RESID_SD0 ** 2
        self._lat_quiet_until = 0                # lat.count before the detector may fire again
        self.steer_delay = SteeringDelay(p.lat_delay)
        self.lat_delay = self.steer_delay.delay  # learned (dynamics.py)
        self._us_cand = [None] * len(DELAYS)     # steering each candidate delay ago, filtered like psidot
        self.throttle = ThrottleResponse(p.lon_delay + p.tau_d)
        self._acc_ticks = deque()                # (t, v, climb, direction, wire each candidate lag ago)
        self._acc_last = None
        self.odom_latency = ODOM_LATENCY0
        self.stopping = Stopping()
        self._release = None                     # (t, speed, kind, direction) since the wire was cut
        self.qs_lo = self.qs_hi = None
        self._promo = {}
        self.steer_sign = None
        self._sign_sum = self._sign_abs = 0.0
        self._sign_n = 0
        self.turning = TurningLimit(p)

        # Delivered actuator commands (stamp, steer, throttle). The node
        # records what the Pico acknowledged; without it (tests) the core
        # records its own output.
        self._cmd_hist = deque(maxlen=1024)
        self.external_history = False
        self._wire_sign, self._wire_on_since = 0.0, None
        self.qs = 0.0                             # modelled servo state
        self._us_f = None                         # delayed steering, filtered like psidot
        self._usf_hist = deque()                  # (t, _us_f) over the last settling time
        self._learning_after = float('-inf')

        # Motion latch.
        self.rolling = False
        self._roll_run = 0
        self._roll_since = self._dir_since = self._still_since = None
        self._roll_dir = 0.0

        # Control.
        self.mode = 'stop'
        self.iv = 0.0
        self._hold_wire = 0.0                     # the feedforward of the last step
        self._iw_cells, self._iw_key = {}, (1.0, 1.0)
        self._kappa_hist = deque()
        self.prev_us = self.prev_ud = 0.0
        self._cmd_dir = 0.0
        self._neutral_until = float('-inf')
        self._start_since = None                  # wanted at rest since
        self._saturated = 0.0
        self._overspeed_dir, self.n_overspeed = 0.0, 0
        self.steering_fault = False

    # -- derived quantities ---------------------------------------------------------

    @property
    def prior_a0(self):
        """The steering prior with the established servo sign."""
        a0 = self.policy.prior_a0
        return a0 if self.steer_sign is None else self.steer_sign * abs(a0)

    @property
    def model(self):
        a = self.lat_pub
        return Model(a0l=a[0], a0r=a[1], a0l_rev=a[2], a0r_rev=a[3], a1=a[4], a2=a[5],
                     n_lat=self.lat_pub_n)

    @property
    def ready_lat(self):
        return (self.lat_pub_n >= READY_LAT_SAMPLES and self.qs_lo is not None
                and self.qs_hi - self.qs_lo >= READY_LAT_QS_SPAN)

    @property
    def stall_cmd_min(self):
        return STALL_CMD_FRAC * self.v_op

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

    def breakaway(self, direction):
        """This direction's breakaway wire: the median of the last starts from
        rest (slow and fast alike), else of the longer record. A median, so a
        stray sample (a "start" of a car still rolling) cannot move it."""
        db = self.deadband
        recent = list(db._pick(direction, '_recent')) + list(db._pick(direction, '_recent_ub'))
        if len(recent) >= 2:
            return statistics.median(recent)
        longer = (list(db._pick(direction, '').vals)[-BREAKAWAY_RECORD:]
                  + list(db._pick(direction, '_ub').vals)[-BREAKAWAY_RECORD:])
        return statistics.median(longer) if longer else None

    def w0_prior(self, direction):
        """Rolling wire before any steady window: a fraction of this
        direction's own measured breakaway."""
        band = self.breakaway(direction)
        return ROLL_OVER_BREAKAWAY * DEADBAND_TRUST * band if band else self.policy.launch_floor

    @property
    def still(self):
        """Speed under which the car is at rest: a few noise sigmas."""
        return max(3.0 * self.sigma_v, 0.02)

    def hold_wire(self, direction, speed, climb=0.0):
        """|wire| that holds |speed| travelling this way on this climb."""
        return self.hold[direction].wire(speed, climb, self.w0_prior(direction))

    def climb(self, direction):
        """sin of the uphill pitch along travel this way."""
        return -direction * self.grade

    def creep_speed(self):
        """Slowest speed this surface lets the car hold, or None."""
        return self.lunge.value if self.lunge.confirmed and self.lunge.value > 0 else None

    def launch_duration(self):
        """Median time from a request at rest to the wheels turning, or None."""
        t = self.launch_time.value if self.launch_time.confirmed else None
        return t if t and t > 0.0 else None

    def capability(self):
        """What planners may count on (0 = unknown): the minimum turning
        radius per travel direction and side and the worst of them, the
        creep speed capped at the operating speed, and the time budget of
        one start."""
        creep, launch = self.creep_speed(), self.launch_duration()
        radii = self.turning.side_radii(self.model)
        return dict(
            min_turning_radius=self.turning.min_turning_radius(self.model),
            **{f'min_turning_radius_{name}': r for name, r in radii.items()},
            turning_confirmed=bool(self.turning.confirmed),
            creep_speed=min(creep, self.v_op) if creep and self.v_op > 0.0 else 0.0,
            launch_time=launch + 0.5 * (self.policy.lon_delay + self.policy.tau_d) if launch else 0.0)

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

    def _commands_by_delay(self, t):
        """command_at(t - d) for every candidate delay d, in one pass back."""
        out = [None] * len(DELAYS)
        i = 0
        for stamp, us, ud in reversed(self._cmd_hist):
            while i < len(DELAYS) and stamp <= t - DELAYS[i]:
                out[i] = (us, ud)
                i += 1
            if i == len(DELAYS):
                break
        return out

    def pause_learning(self, t):
        """Skip samples straddling a sensor interruption: no steady window or
        steering sample may span it."""
        self._learning_after = max(self._learning_after, t + self.dt)
        self._hist.clear()
        self._promo = {}

    # -- the step --------------------------------------------------------------------

    def step(self, t, x, y, psi, cmd_v, cmd_w, v_meas=None, psidot_meas=None,
             passive=False, z=0.0, fwd=None, latency=None):
        """One odometry sample in, one actuator command out.

        ``t`` is the odometry stamp: everything runs on measured time.
        ``fwd`` is body +x in the (gravity-aligned) odometry frame; it gives
        the grade. ``v_meas``/``psidot_meas`` are the body-frame twist when the
        odometry carries one: unlike differenced positions, it is untouched
        when the odometry frame is re-levelled.
        ``passive``: someone else drives; learn from the delivered commands.
        ``latency``: how old this odometry is on arrival (s), if known.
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
            # Odometry gap: re-seed and restart from rest.
            self.pause_learning(t)
            self.now, self.v_fb = t, v
            return self._stop_output()

        self.now = t
        self.dt = 0.8 * self.dt + 0.2 * dt
        if finite(latency) and 0.0 <= latency < 1.0:
            self.odom_latency += 0.02 * (latency - self.odom_latency)
        self._sense_motion(t, v, psidot_raw, dt, cmd_v)
        us_app = (self.command_at(t) or (0.0, 0.0))[0] if self.external_history else self.prev_us
        self.qs += (us_app - self.qs) * (1.0 - math.exp(-dt / self.policy.tau_s))
        back = self._commands_by_delay(t)
        for i, u in enumerate(back):
            if u is not None:
                c = self._us_cand[i]
                self._us_cand[i] = u[0] if c is None else c + self.alpha * (u[0] - c)
        self._throttle_window(t, v, back)
        self._observe_ground(t)
        self._track_stop(t, back[DELAYS.index(self.throttle.lag)])
        if self._us_cand[DELAYS.index(self.lat_delay)] is not None:
            self._us_f = self._us_cand[DELAYS.index(self.lat_delay)]
            self._usf_hist.append((t, self._us_f))
            while self._usf_hist and self._usf_hist[0][0] < t - self.policy.tau_s - 2.0 * SENSOR_TAU:
                self._usf_hist.popleft()
        self._update_scale(cmd_v, passive)
        learning = self._learn_throttle()
        learning = self._learn_steering_sample(v) or learning
        us, ud = self._control(cmd_v, cmd_w, dt)
        stalled = self._stall_check(cmd_v, t)
        return self._publish(us, ud, cmd_v, learning, stalled, dt)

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
            self.now = t
            self.phase = RUN
        return self._stop_output()

    def _update_gates(self):
        """Motion gate: ten sigma of the rest noise, clamped into a band of
        v_op, never below five sigma."""
        noise = max(self.sigma_v, self.tick)
        gate = 10.0 * noise
        if self.v_op > 0.0:
            gate = clamp(gate, GATE_FLOOR_FRAC * self.v_op, GATE_CAP_FRAC * self.v_op)
        self.gate_d = max(gate, 5.0 * noise)
        self.gate_s = 1.6 * self.gate_d       # psidot / v amplifies noise

    def _update_scale(self, cmd_v, passive):
        """v_op: a high-water mark of what the car is asked to do (the held
        speed when nobody commands through here), forgotten only while
        driving -- a parked car has not become slower."""
        seen = abs(cmd_v) if cmd_v else (abs(self._held_speed()) if passive and self.rolling else 0.0)
        if seen > 0.0 or self.rolling:
            self.v_op = max(seen, self.v_op * self.lam)
        self.turning.v_op = self.v_op
        self._update_gates()

    def _held_speed(self):
        """Median raw speed over one steering settling time."""
        n = max(3, int(round((self.lat_delay + self.policy.tau_s) / max(self.dt, 1e-3))))
        recent = [h[1] for h in list(self._hist)[-n:]]
        return statistics.median(recent) if recent else self.v

    def _sense_motion(self, t, v, psidot_raw, dt, cmd_v):
        """Filters, the rolling latch, and what each start reveals."""
        self.psidot += self.alpha * (psidot_raw - self.psidot)
        self.v = v
        self._hist.append((t, v, self.grade))
        self.v_fb += (v - self.v_fb) * (1.0 - math.exp(-dt / V_FB_TAU))
        self.v_fast += (v - self.v_fast) * (1.0 - math.exp(-dt / 0.08))
        self._see_motion(t, v)
        if self._lunge_until is not None:
            self._lunge_peak = max(self._lunge_peak, abs(self.v_fast))
            if self.now >= self._lunge_until:
                if abs(self.grade) < SLOPE_SKIP:   # a hill is not the surface
                    self.lunge.add(self._lunge_peak)
                self._lunge_until = None
        if not self.rolling:
            # Two ticks over the gate, with a wire on or motion asked for:
            # parked odometry jitter is not a start.
            driven = abs(cmd_v) > self.stall_cmd_min or (self._cmd_hist and self._cmd_hist[-1][2] != 0.0)
            self._roll_run = self._roll_run + 1 if abs(self.v_seen) > 0.6 * self.gate_d and driven else 0
            if self._roll_run >= 2:
                self._breakaway(t, v)
            return
        if abs(self.v_fast) < 0.3 * self.gate_d:
            self._still_since = t if self._still_since is None else self._still_since
            if t - self._still_since > 0.3:
                self.rolling = False
        else:
            self._still_since = None
        d = sgn(self.v_fast)
        if d and abs(self.v_fast) > 0.6 * self.gate_d and d != self._roll_dir:
            if self._roll_dir:
                self._dir_since = self.now     # a direction change is a transient for steering
            self._roll_dir = d

    def _see_motion(self, t, v):
        """The speed the odometry can vouch for, v_seen: on a quiet floor the
        sample itself; where the body rocks on its tyres under throttle (grass:
        +-0.1 m/s sd, sign flipping every frame, wheels still) the mean over as
        long as the noise of the last second needs to come under a third of
        the motion gate. The noise is read from second differences of the
        speed, which a steady acceleration does not reach."""
        self._v_recent.append((t, v))
        while self._v_recent[0][0] < t - MOTION_WINDOW_MAX:
            self._v_recent.popleft()
        if len(self._v_recent) >= 3:
            a, b, c = (self._v_recent[i][1] for i in (-3, -2, -1))
            self._d2.append((t, abs(c - 2.0 * b + a)))
        while self._d2 and self._d2[0][0] < t - NOISE_SPAN:
            self._d2.popleft()
        spread = statistics.median(d for _, d in self._d2) / (0.6745 * math.sqrt(6.0)) if len(self._d2) >= 5 else 0.0
        self.noise_v = max(self.sigma_v, spread)
        gate = max(0.6 * self.gate_d, 1e-3)
        self.motion_window = min(self.dt * (MOTION_SIGMAS * self.noise_v / gate) ** 2, MOTION_WINDOW_MAX)
        recent = [s for u, s in self._v_recent if u > t - self.motion_window] or [v]
        self.v_seen = sum(recent) / len(recent)

    @property
    def seen_still(self):
        """|v_seen| under this is rest as far as the odometry can tell."""
        n = max(self.motion_window / max(self.dt, 1e-3), 1.0)
        return max(self.still, MOTION_SIGMAS * self.noise_v / math.sqrt(n))

    def _breakaway(self, t, v):
        """The wheels just broke free. If the car was at rest shortly before
        (not slowing through the gate and speeding up again), the wire one
        delay ago measured the breakaway."""
        p = self.policy
        self._roll_run = 0
        self.rolling = True
        now = self.now
        self._lunge_until, self._lunge_peak = now + p.lon_delay + p.tau_d, abs(self.v_fast)
        if self._start_since is not None and now > self._start_since and abs(self.grade) < SLOPE_SKIP:
            self.launch_time.add(now - self._start_since)
        self._start_since = None
        self._roll_since = self._dir_since = now
        self._roll_dir = d = sgn(self.v_seen) or 1.0
        self._still_since = None
        u = self.command_at(now - self.throttle.lag)
        from_rest = any(abs(h[1]) < self.still for h in self._hist if h[0] >= now - 1.5)
        if from_rest and u is not None and sgn(u[1]) == d and sgn(v) == d:
            # The flat-ground part: the hold curve's climb term removes the hill.
            _, _, kg = self.hold[d].params(0.0)
            flat = abs(u[1]) - kg * self.climb(d)
            slow = self._wire_on_since is not None and t - self._wire_on_since > DEADBAND_SLOW_START
            (self.deadband.observe if slow else self.deadband.observe_upper)(d, flat)

    def _track_stop(self, t, u):
        """From the wire being cut (coast) or turned against the motion
        (brake) at speed, to the speed reaching zero: that stop's mean
        deceleration, for Stopping."""
        d = self._roll_dir
        if self.rolling:
            push = d * u[1] if u is not None and d else None
            if push is None or push > MIN_PUSH:
                self._release = None                  # driving (or unknown)
                return
            kind = 'brake' if push < -MIN_PUSH else 'coast'
            # A brake decides the stop from where it starts; a brake that ends
            # at neutral (a reversal's pause) before the car is at rest is
            # still a braked stop.
            if self._release is None or (kind == 'brake' and self._release[2] == 'coast'):
                if abs(self.v_fast) >= STOP_FROM:
                    self._release = (t, abs(self.v_fast), kind, d)
            return
        if self._release is not None:
            t0, v0, kind, d = self._release
            stopped = self._still_since if self._still_since is not None else t
            self._release = None
            if 0.05 < stopped - t0 < STOP_MAX_TIME and abs(self.grade) < SLOPE_SKIP:
                event = self.stopping.observe(kind, d, v0 / (stopped - t0))
                if event:
                    value = self.stopping.m[(kind, d)].value
                    self.events.append((f"{'coasting' if kind == 'coast' else 'braking'} "
                                        f"({'forward' if d > 0 else 'reverse'})",
                                        {'settled': f'settled: {value:.2f} m/s^2 to rest',
                                         'reopened': 'stops kept disagreeing; measuring it again'}[event]))

    def _throttle_window(self, t, v, back):
        """Every ACCEL_STRIDE while rolling one way with the wire (at every
        candidate lag) pushing that way: the speed change over the last
        ACCEL_WINDOW and, per candidate lag, the integral of wire minus the
        hold curve's wire, for ThrottleResponse."""
        d = sgn(self.v_fast)
        if not self.rolling or not d or self.now < self._learning_after or None in back:
            self._acc_ticks.clear()
            return
        if self._acc_ticks and self._acc_ticks[-1][3] != d:
            self._acc_ticks.clear()
        dt = t - self._acc_ticks[-1][0] if self._acc_ticks else 0.0
        self._acc_ticks.append((t, v, self.climb(d), d, [u[1] for u in back], dt))
        while self._acc_ticks and self._acc_ticks[0][0] < t - ACCEL_WINDOW:
            self._acc_ticks.popleft()
        ticks = list(self._acc_ticks)
        if (len(ticks) < 8 or t - ticks[0][0] < 0.9 * ACCEL_WINDOW
                or (self._acc_last is not None and t - self._acc_last < ACCEL_STRIDE)):
            return
        head = [k for k in ticks[1:] if k[0] <= ticks[0][0] + ACCEL_EDGE]
        tail = [k for k in ticks if k[0] > t - ACCEL_EDGE]
        span = lambda seg: sum(k[5] for k in seg)
        if not head or not tail or span(head) <= 0.0 or span(tail) <= 0.0:
            return
        self._acc_last = t
        v_head = sum(k[1] * k[5] for k in head) / span(head)      # mean speed = displacement / time
        v_tail = sum(k[1] * k[5] for k in tail) / span(tail)
        t_head = head[-1][0] - span(head) / 2.0
        t_tail = t - span(tail) / 2.0
        wire, speed, climb = [0.0] * len(DELAYS), 0.0, 0.0
        for (t0, _, _, _, _, _), (t1, v1, c1, _, wires, _) in zip(ticks, ticks[1:]):
            lo, hi = max(t0, t_head), min(t1, t_tail)
            if hi <= lo:
                continue
            speed += abs(v1) * (hi - lo)
            climb += c1 * (hi - lo)
            for i, w in enumerate(wires):
                if wire[i] is not None:
                    wire[i] = wire[i] + d * w * (hi - lo) if d * w >= MIN_PUSH else None
        dv = d * (v_tail - v_head) + GRAVITY * climb          # gravity's part removed
        for change in self.throttle.add(wire, t_tail - t_head, speed, dv, d):
            if change[0] == 'lag':
                self.events.append(('throttle lag', f'{change[1]:.2f} -> {change[2]:.2f} s'))
            elif change[0] == 'reopened':
                self.events.append((f"acceleration ({'forward' if change[1] > 0 else 'reverse'})",
                                    f'{change[2]:.2f} m/s^2 per wire kept missing; learning it again'))
            else:
                _, direction, old, new = change
                kp, ki = self.speed_gains(direction)
                self.events.append((f"acceleration ({'forward' if direction > 0 else 'reverse'})",
                                    f"{'%.2f' % old if old else 'unknown'} -> {new:.2f} m/s^2 per wire; "
                                    f'speed loop kp {kp:.3f} ki {ki:.3f}'))

    def _observe_ground(self, t):
        """What the car just did says what the ground takes. Over the last
        stretch of rolling one way with the wire pushing that way all along,
        the wire that would have held its mean speed is its mean wire less
        what its acceleration took (the least-squares slope of the speed / b,
        b the acceleration per wire, the car's own). The stretch is as long as
        the odometry's noise needs to read the ground to GROUND_READ: about a
        quarter second on a floor, most of a second on grass. No hill term:
        the odometry's pitch drifts on rough ground, and a hill is ground that
        takes more."""
        d = self._roll_dir
        b = self.throttle.b.get(d) if d else None
        if not (self.rolling and b and self.hold[d].count) or t < self._learning_after:
            return
        span = clamp((0.9 * self.noise_v / (b * GROUND_READ)) ** (2.0 / 3.0), GROUND_WINDOW_MIN, GROUND_WINDOW_MAX)
        if t - self._ground_at.get(d, float('-inf')) < span:
            return
        pts = [h for h in self._hist if h[0] >= t - span]
        if len(pts) < 4 or pts[-1][0] - pts[0][0] < 0.7 * span:
            return
        limit = 3.0 * max(self.v_op, 0.3)
        if any(d * h[1] <= self.still or abs(h[1]) > limit for h in pts):
            return                             # not rolling that way all along, or an odometry spike
        wires = [self.command_at(h[0] - self.throttle.lag) for h in pts]
        if any(u is None or d * u[1] < MIN_PUSH for u in wires):
            return                             # coasting, braking, cut: not this model
        tm = sum(h[0] for h in pts) / len(pts)
        vm = sum(d * h[1] for h in pts) / len(pts)
        stt = sum((h[0] - tm) ** 2 for h in pts)
        accel = sum((h[0] - tm) * (d * h[1] - vm) for h in pts) / stt
        w1 = self.hold[d].params(0.0)[1]
        held = sum(d * u[1] for u in wires) / len(wires) - accel / b - w1 * vm
        # How well this stretch reads it: the odometry noise over its length,
        # and the wire's change over what the throttle delay may be off by.
        slew = sum((h[0] - tm) * d * u[1] for h, u in zip(pts, wires)) / stt
        read = (0.9 * self.noise_v / (b * span ** 1.5)) ** 2 + (slew * LAG_UNCERTAINTY) ** 2
        self._ground_at[d] = t
        self._update_ground(d, t, held, read + GROUND_MODEL_SD ** 2)

    def _update_ground(self, d, t, seen, r):
        """One reading of the ground, known to variance r. The ground term w0
        is a scalar Kalman estimate: a reading within what it expected moves
        it by little; one that misses by more than GROUND_SURPRISE of what it
        expected -- what it expected to happen did not -- and is confirmed by
        the next one missing the same way is new ground, taken at once (its
        uncertainty opened to the miss), whichever way. One odd reading alone
        (a bump, an odometry glitch) is not. New ground is under both
        directions: the other one moves by the same factor, left as unsure as
        the miss, for its own next reading to confirm."""
        curve = self.hold[d]
        g, P = curve.fit.theta[0], self._ground_P[d]
        last = self._ground_t.get(d)
        P += GROUND_DRIFT * (t - last if last is not None else 0.0)
        self._ground_t[d] = t
        miss = seen - g
        odd = miss * miss > GROUND_SURPRISE ** 2 * (P + r)
        before = self._ground_odd.get(d)
        surprise = odd and before is not None and before == sgn(miss)
        self._ground_odd[d] = sgn(miss) if odd else None
        if surprise:
            P += miss * miss
        k = P / (P + r)
        self._set_ground(d, g + k * miss)
        self._ground_P[d] = (1.0 - k) * P
        other = self.hold[-d]
        if surprise and g > 0.0 and other.count:
            self._set_ground(-d, other.fit.theta[0] * self.hold[d].fit.theta[0] / g)
            self._ground_P[-d] = max(self._ground_P[-d], miss * miss)

    def _set_ground(self, d, w0):
        curve = self.hold[d]
        told = self._ground_told.get(d, curve.fit.theta[0])
        curve.fit.theta[0] = clamp(w0, 0.0, 1.0)
        if abs(curve.fit.theta[0] - told) >= GROUND_TELL:
            self.events.append((f"ground ({'forward' if d > 0 else 'reverse'})",
                                f'rolling takes {told:.2f} -> {curve.fit.theta[0]:.2f} wire'))
            told = curve.fit.theta[0]
        self._ground_told[d] = told

    # -- learning ------------------------------------------------------------------------

    def _learn_throttle(self):
        """One window with no net acceleration, at most every HOLD_STRIDE:
        over the last HOLD_WINDOW the car kept moving one way, its speed
        ended where it started, and the wire (as it acted: one delay and one
        motor lag earlier) pushed the way it moved throughout. The mean wire
        then held the mean speed."""
        p = self.policy
        if self.now < self._learning_after or not self.rolling:
            return False
        d = sgn(self.v_fast)
        if not d or self.now - self._steady_at[d] < HOLD_STRIDE or self.throttle.b.get(d):
            return False
        window = [h for h in self._hist if h[0] >= self.now - HOLD_WINDOW]
        if len(window) < 8 or window[-1][0] - window[0][0] < 0.8 * HOLD_WINDOW:
            return False
        speeds = [h[1] * d for h in window]
        mean_v = sum(speeds) / len(speeds)
        if min(speeds) <= self.still or max(speeds) - min(speeds) > HOLD_SPREAD * mean_v + HOLD_DV:
            return False
        if abs(statistics.median(speeds[-3:]) - statistics.median(speeds[:3])) > HOLD_DV:
            return False
        lag = self.throttle.lag
        wires = [self.command_at(h[0] - lag) for h in window]
        if any(u is None or u[1] * d < MIN_PUSH for u in wires):
            return False                      # coasting, braking, cut, or pushed by hand
        push = d * sum(u[1] for u in wires) / len(wires)
        climb = sum(-d * h[2] for h in window) / len(window)
        curve = self.hold[d]
        learned, event = curve.observe(mean_v, climb, push, self.w0_prior(d), self.v_op)
        if event:
            w0, w1, kg = curve.params(0.0)
            self.events.append((f"hold curve ({'forward' if d > 0 else 'reverse'})", {
                'settled': f'settled: {w0:.3f} + {w1:.3f}|v| + {kg:.2f} climb ({curve.count} windows)',
                'reopened': f'kept missing (last {curve.belief.last_z:+.1f} sigma); learning again from '
                            f'{w0:.3f} + {w1:.3f}|v|'}[event]))
        if not learned:
            return False
        self._steady_at[d] = self.now
        return True

    def _learn_steering_sample(self, v):
        """Settled after a start or direction change, moving, in the regime
        the model is used in."""
        p = self.policy
        since = max(self._roll_since or 0.0, self._dir_since or 0.0)
        if (self.now < self._learning_after or not self.rolling or self.now - since < self.lat_delay + p.tau_s
                or self._us_f is None or abs(v) <= self.gate_s or abs(self.psidot) >= 4.0
                or (self.v_op > 0.0 and abs(v) > LEARN_OVERSPEED_RATIO * self.v_op)):
            return False
        recent = [u for _, u in self._usf_hist]
        steady = len(recent) >= 3 and max(recent) - min(recent) <= STEER_STEADY
        held = self._held_speed()
        v_k = held if abs(held) > self.gate_s and sgn(held) == sgn(v) else v
        if None not in self._us_cand:
            change = self.steer_delay.add(self._us_cand, self.psidot / v_k, v)
            if change:
                old, new, e_old, e_new = change
                self.lat_delay = new
                self.lat.inflate(P0)                  # its samples were aligned to the old delay
                self._promo = {}
                self.events.append(('steering delay', f'{old:.2f} -> {new:.2f} s: the last turns fit '
                                                      f'{e_old:.3f} -> {e_new:.3f} 1/m rms'))
        return self._learn_steering(self._us_f, self.psidot / v_k, v, v_k, steady)

    def _learn_steering(self, qs, kappa, v, v_k, steady=True):
        """One steering sample. It teaches the training fit (the published
        model changes only when that clearly predicts better: _score_steering);
        a steady one also measures full lock. And the servo sign."""
        qsp, qsn = max(qs, 0.0), min(qs, 0.0)
        cells = [qsp, qsn, 0.0, 0.0] if v >= 0.0 else [0.0, 0.0, qsp, qsn]
        phi = cells + [1.0, qs * v_k * v_k]
        e_new = (kappa - self.lat.predict(phi)) ** 2      # a-priori: honest
        e_pub = (kappa - sum(a * b for a, b in zip(self.lat_pub, phi))) ** 2
        event = self.turning.observe(qs, kappa, v) if steady else None
        if event:
            key = self.turning.key(qs, v)
            self.events.append((f'full lock ({key})', {
                'settled': f'settled: radius {1.0 / self.turning.cells[key].value:.2f} m',
                'reopened': 'hard turns kept disagreeing; measuring it again'}[event]))
        if abs(qs) >= 0.5 * READY_LAT_QS_SPAN and self.steer_sign is None:
            self._sign_sum += qs * kappa
            self._sign_abs += abs(qs * kappa)
            self._sign_n += 1
            if self._sign_n >= SIGN_EVIDENCE and abs(self._sign_sum) >= SIGN_AGREEMENT * self._sign_abs:
                self._establish_sign(sgn(self._sign_sum))
        if (steady and self.lat.count >= self._lat_quiet_until
                and self._lat_surprise.observe(math.sqrt(e_pub / self._lat_noise)) == 'reopened'):
            self._lat_surprise.state = 'settled'           # a detector: it keeps watching,
            self._lat_quiet_until = self.lat.count + PROMOTE_GIVE_UP   # once the fit had its chance
            self.lat.inflate(P0)
            self.events.append(('steering model', 'kept missing steady turns; relearning quickly'))
        if not self.lat.update(phi, kappa, self.lam):
            return False
        self._lat_noise = max(0.98 * self._lat_noise + 0.02 * e_new, 0.02 ** 2)
        self.qs_lo, self.qs_hi = _span(self.qs_lo, self.qs_hi, self.qs)
        cell = max(range(4), key=lambda i: abs(phi[i]))
        if abs(phi[cell]) >= 0.15:
            self._score_steering(cell, e_new, e_pub)
        return True

    def _score_steering(self, cell, e_new, e_pub):
        """Publish the training fit only once it predicts later driving
        better than the published one in every cell it would change, and
        changes one by PROMOTE_MEANINGFUL: a model that makes sense stays
        put until the car stops matching it."""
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
        affected, change = set(), 0.0
        for c in range(4):
            side = 1.0 if c % 2 == 0 else -1.0
            for speed in (0.0, self.v_op):
                old = side * (self.lat_pub[c] + self.lat_pub[5] * speed ** 2) + self.lat_pub[4]
                new = side * (theta[c] + theta[5] * speed ** 2) + theta[4]
                change = max(change, abs(new - old) / max(abs(old), 0.1))
                if abs(new - old) > 0.15 * max(abs(old), 0.1):
                    affected.add(c)
        if change < PROMOTE_MEANINGFUL:
            self._promo = {}
        elif tested and affected <= tested:
            if all(self._promo[c][1] < 0.8 * self._promo[c][2] for c in tested):
                self.lat_pub, self.lat_pub_n = list(theta), self.lat.count
                self._lat_quiet_until = self.lat.count + PROMOTE_GIVE_UP
                gains = ' '.join(f'{g:.2f}' for g in theta[:4])
                self.events.append(('steering model', f'replaced: it predicted the car {change:.0%} '
                                                      f'off; gains now {gains}, trim {theta[4]:+.3f}'))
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
        self.turning.prior_a0 = self.prior_a0
        seed = self.policy.prior_a0
        if self.prior_a0 != seed:
            for theta in (self.lat.theta, self.lat_pub):
                for k in range(4):
                    if abs(theta[k] - seed) <= 0.1 * abs(seed):
                        theta[k] = self.prior_a0

    # -- control ---------------------------------------------------------------------------

    def _steer(self, v, cmd_v, cmd_w, dt):
        """Invert the published steering model, with a curvature trim per
        (travel direction x steering side) cell."""
        p = self.policy
        v_floor = max(V_EFF_FLOOR_FRAC * self.v_op, 1e-3)
        v_eff = cmd_v if abs(cmd_v) > v_floor else (sgn(v) or sgn(cmd_v) or 1.0) * max(abs(v), v_floor)
        # No more curvature than the car has that way, at the speed it is
        # about to do. Only that cell's limit: capping every turn at the
        # worst cell would keep the other cells from ever reaching lock.
        kappa_req = cmd_w / v_eff
        kappa_max = self.turning.curvature_limit(self.model, self.turning.cell(kappa_req, v_eff), v_eff)
        kappa_des = clamp(kappa_req, -kappa_max, kappa_max)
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
            # on the prior and re-open the fit so a live actuator re-teaches it.
            den = self.prior_a0
            if not self.steering_fault:
                self.lat.inflate(P0)
            self.steering_fault = True
        return clamp(knet / den, -1.0, 1.0)

    def _control(self, cmd_v, cmd_w, dt):
        p = self.policy
        v = self.v_fb
        if cmd_v == 0.0 and cmd_w == 0.0:
            self.mode, self.iv, self._start_since = 'stop', 0.0, None
            return 0.0, 0.0
        want = sgn(cmd_v) if abs(cmd_v) > self.stall_cmd_min else 0.0
        us = self._steer(v, cmd_v, cmd_w, dt)
        if not want:
            self.mode, self.iv, self._start_since = 'stop', 0.0, None
            return us, 0.0
        # The speed the odometry vouches for against the rest threshold (on a
        # quiet floor the raw sample: every tick of filter lag here is a tick
        # of launch ramp past the breakaway). A car at rest pushed one way
        # does not move the other: seeming to, unless the motion latch has it
        # rolling that way, is the body rocking.
        moving = sgn(self.v_seen) if abs(self.v_seen) > self.seen_still else 0.0
        if moving == -want and not (self.rolling and self._roll_dir == moving):
            moving = 0.0
        if moving and moving != want:
            # Wrong way: to rest, then the pause at neutral. Coast when that
            # gets the car going the other way sooner (learned, Stopping): the
            # ESC then sits at neutral from the cut and the pause runs while it
            # coasts; after a brake the pause starts at rest.
            brake = not self.stopping.coast_is_quicker(moving, abs(v))
            if brake or self.mode != 'coast':
                self._neutral_until = self.now + NEUTRAL_DWELL
            self.mode, self.iv, self._start_since = ('brake' if brake else 'coast'), 0.0, None
            return self.prev_us, (-moving * min(BRAKE_MAX, BRAKE_GAIN * abs(v)) if brake else 0.0)
        if self.now < self._neutral_until:
            self.mode, self.iv = 'neutral', 0.0
            return us, 0.0
        if want != self._cmd_dir:
            self.iv, self._cmd_dir = 0.0, want
        climb = self.climb(want)
        self._hold_wire = hold = self.hold_wire(want, cmd_v, climb)
        if not moving:
            # From rest: wheels on their arc first, then start under the
            # breakaway and ramp until it moves.
            if abs(us - self.qs) > self.steer_wait_tol:
                self.mode, self.iv, self._start_since = 'steer_wait', 0.0, None
                return us, 0.0
            if self._start_since is None:
                self._start_since = self.now
            self.mode, self.iv = 'start', 0.0
            # Begin under the breakaway (its samples read high: the ramp was
            # past it by the time motion was seen), plus the climb share, and
            # never under what this ground takes to keep the car rolling.
            band = self.breakaway(want)
            begin = max((DEADBAND_TRUST * band if band else p.launch_floor) + self.hold[want].params(0.0)[2] * climb,
                        self.hold_wire(want, 0.0, climb))
            stuck = max(0.0, self.now - self._start_since - p.lon_delay - p.tau_d)
            cap = p.launch_effort_limit or LAUNCH_CAP
            return us, want * min(cap, begin + LAUNCH_RAMP * stuck)
        # Moving the requested way: the hold wire plus PI on the speed error.
        self.mode = 'drive'
        err = cmd_v - v
        kp, ki = self.speed_gains(want)
        if not (self._saturated and sgn(err) == self._saturated):
            self.iv = clamp(self.iv + ki * err * dt, -IV_MAX, IV_MAX)
        return us, want * hold + kp * err + self.iv

    def speed_gains(self, direction):
        """Speed loop gains (kp, ki) from what was learned: SIMC for an
        integrating plant with the acceleration per wire b and the loop's
        dead time (throttle lag, odometry age, the feedback filter). The
        policy's until b is sure."""
        b = self.throttle.b.get(direction)
        if not b:
            return self.policy.kp_v, self.policy.ki_v
        theta = self.throttle.lag + self.odom_latency + V_FB_TAU
        horizon = (SIMC_TC + 1.0) * theta
        kp = 1.0 / (b * horizon)
        return kp, kp / (4.0 * horizon)

    def _stall_check(self, cmd_v, t):
        """Reported only: motion wanted, none seen for STALL_TIME."""
        if abs(cmd_v) <= self.stall_cmd_min or self.rolling or self._start_since is None:
            return False
        return t - self._start_since > STALL_TIME

    # -- output ------------------------------------------------------------------------------

    def _publish(self, us, ud, cmd_v, learning, stalled, dt):
        p = self.policy
        us = self._slew(self.prev_us, clamp(us, -1.0, 1.0), p.max_steer_rate * dt)
        raw = ud
        asked = clamp(raw, -1.0, 1.0)
        rate = p.max_drive_rate * (2.0 if abs(asked) < abs(self.prev_ud) else 1.0)
        ud = self._slew(self.prev_ud, asked, rate * dt)
        # Which way the output is being limited (slew or clamp): the speed
        # loop does not integrate further into it.
        self._saturated = sgn(raw - ud) if abs(raw - ud) > 1e-9 else 0.0
        # Safety net under everything: well past the request in the requested
        # direction, propulsion comes off at once (a braking wire stays).
        d = sgn(cmd_v) if abs(cmd_v) > self.stall_cmd_min else 0.0
        limit = OVERSPEED_RATIO * abs(cmd_v) + OVERSPEED_MARGIN_FRAC * self.v_op
        over = d if d and self.v_fb * d > limit else 0.0
        if over and not self._overspeed_dir:
            self.n_overspeed += 1
        self._overspeed_dir = over
        if over:
            ud = over * min(ud * over, 0.0)
            self.iv = min(self.iv * over, 0.0) * over
        self.prev_us, self.prev_ud = us, ud
        if not self.external_history:
            self.record_command(self.now, us, ud)
        return Output(steer=us, drive=ud, learning=learning, stalled=stalled,
                      v=self.v, psidot=self.psidot)

    @staticmethod
    def _slew(prev, target, limit):
        return target if limit <= 0.0 else prev + clamp(target - prev, -limit, limit)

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
        return {
            'version': STATE_VERSION,
            'lateral': list(self.lat_pub),
            'n_lat': int(self.lat_pub_n),
            'lat_delay': self.lat_delay,
            'response': self.throttle.state(),
            'stopping': self.stopping.state(),
            'odom_latency': self.odom_latency,
            'spans': {'qs': [self.qs_lo, self.qs_hi]},
            'steer_sign': self.steer_sign,
            'trim': self.trim_cells(),
            'turning': self.turning.state(),
            'throttle': {'fwd': self.hold[1.0].state(), 'rev': self.hold[-1.0].state()},
            'deadband': self.deadband.state(),
            'lunge': list(self.lunge.vals),
            'launch_time': list(self.launch_time.vals),
            'v_op': self.v_op,
        }

    def load_state(self, d):
        """Restore a saved profile (versions 1-5). Returns False, changing
        nothing, if it is not a valid profile. From versions before 5 only
        the directly measured parts are kept (steering, breakaway,
        surface windows, trim): their throttle model was a different kind of
        thing, and the hold curves learn from the first steady driving."""
        if not isinstance(d, dict) or d.get('version') not in (1, 2, 3, 4, 5):
            return False
        lat = d.get('lateral')
        if not isinstance(lat, list) or len(lat) not in (3, 4, 6) or not finite(*lat):
            return False
        lat = {3: lambda l: [l[0]] * 4 + l[1:], 4: lambda l: [l[0], l[1], l[0], l[1]] + l[2:],
               6: lambda l: list(l)}[len(lat)](lat)
        p = self.policy
        try:
            n_lat = max(int(d.get('n_lat', 0)), 0)
        except (TypeError, ValueError):
            return False
        spans = d.get('spans') or {}
        if not isinstance(spans, dict):
            return False
        turning, deadband = TurningLimit(p), DeadBand()
        qs = (None, None)
        if d['version'] >= 2:
            if d['version'] < 5 and not isinstance(d.get('envelope'), dict):
                return False
            if 'deadband' in d and not deadband.load(d['deadband']):
                return False
            if 'turning' in d and not turning.load(d['turning']):
                return False                  # absent: no lock measured yet (older
                                              # 'envelope' windows were ratios: not carried)
            qs = _load_span(spans.get('qs'))
        else:
            n_lat = 0
        hold = {1.0: HoldCurve(), -1.0: HoldCurve()}
        throttle = d.get('throttle') if d['version'] >= 5 else None
        if throttle is not None:
            if not isinstance(throttle, dict) or not all(
                    hold[k].load(throttle.get(name)) for k, name in ((1.0, 'fwd'), (-1.0, 'rev'))):
                return False

        # Valid: commit.
        self.turning, self.deadband, self.hold = turning, deadband, hold
        v_op = d.get('v_op')
        self.v_op = float(v_op) if finite(v_op) and v_op > 0.0 else 0.0
        self.turning.v_op = self.v_op
        self._update_gates()
        sign = d.get('steer_sign')
        if sign in (1, -1):
            self._establish_sign(float(sign))
            seed = p.prior_a0
            lat = [self.prior_a0 if abs(c - seed) <= 0.1 * abs(seed) else c for c in lat[:4]] + lat[4:]
        lat = list(sane_gain_cells(lat[:4], self.prior_a0)) + lat[4:]
        if not self._steering_valid(lat):
            lat, n_lat = [self.prior_a0] * 4 + [0.0, 0.0], 0
            self.turning = TurningLimit(p)
            self.turning.v_op, self.turning.prior_a0 = self.v_op, self.prior_a0
        self.lat.seed(lat, n_lat, P0)
        self.lat_pub, self.lat_pub_n = list(lat), n_lat

        self.qs_lo, self.qs_hi = qs
        if finite(d.get('lat_delay')) and 0.0 < d['lat_delay'] <= 2.5:
            self.steer_delay = SteeringDelay(float(d['lat_delay']))
            self.lat_delay = self.steer_delay.delay
        self.throttle.load(d.get('response'))
        self.stopping.load(d.get('stopping'))
        if finite(d.get('odom_latency')) and 0.0 <= d['odom_latency'] < 1.0:
            self.odom_latency = float(d['odom_latency'])
        for key, win, bound in (('lunge', self.lunge, 5.0), ('launch_time', self.launch_time, 60.0)):
            win.load(d.get(key), 0.0, bound)
        trim = d.get('trim')
        for key, val in (trim.items() if isinstance(trim, dict) else ()):
            parts = key.split('_') if isinstance(key, str) else []
            if len(parts) == 2 and finite(val):
                cell = (1.0 if parts[0] == 'fwd' else -1.0, 1.0 if parts[1] == 'left' else -1.0)
                self._iw_cells[cell] = clamp(float(val), -p.iw_max, p.iw_max)
        return True
