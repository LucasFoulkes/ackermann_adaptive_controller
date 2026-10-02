# Copyright 2026 Lucas Foulkes
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE file or at https://opensource.org/licenses/MIT.

"""Odometry-feedback steering and throttle control that learns while driving.

SENSE listens at rest to measure odometry noise; RUN drives and learns. No
I/O happens here: the node feeds odometry, velocity commands and delivered
actuator commands in and publishes what comes out; the tests drive the same
object against a numerical plant.

Throttle: the guess. Per travel direction the car is
    rolling, pushed:  dv/dt = b * (u(t - lag) - g - w1*|v|)
    coasting/braking: the decelerations Stopping measured
    stuck:            until the push acting reaches k * g
A Kalman filter keeps the speed and the ground g from every odometry
sample; the delay and b are the candidates that predict the speed best, k
comes from starts. The throttle holds the asked speed on this ground and
closes the gap to the speed predicted for when its command lands (a Smith
predictor); a start pushes the believed breakaway; a change of direction
comes to rest and pauses at neutral first.
Steering: curvature = a0[cell]*qs + a1 + a2*qs*v^2, cell = travel dir x side,
by RLS on settled samples, inverted through a published copy that a newer fit
replaces only after predicting later driving better; and the full-lock
curvature per cell, from hard-steered samples.
"""

import math
import statistics
from collections import deque
from dataclasses import dataclass

from .belief import Belief
from .dynamics import DELAYS, SteeringDelay, Stopping, nearest
from .identification import RLS
from .math_utils import finite, clamp, sgn, sane_gain_cells, _span, _load_span
from .motion import TwistEstimator
from .policy import *  # noqa: F401,F403  (the constants are the policy)
from .policy import Policy
from .response import Model, TurningLimit, _Window

SENSE = 'SENSE'
RUN = 'RUN'
STATE_VERSION = 6
MODES = ('stop', 'start', 'drive', 'brake', 'neutral', 'steer_wait', 'coast', 'stuck')


def _unseeded(cells, seed, prior):
    """Steering cells still at the declared seed carry no evidence: once the
    servo turned out to steer the other way (prior != seed), they move to the
    signed prior so they cannot outvote it. With the sign as declared nothing
    moves -- a learned 1.18 next to a 1.25 seed is a measurement."""
    if prior == seed:
        return list(cells)
    return [prior if abs(c - seed) <= 0.1 * abs(seed) else c for c in cells]


@dataclass
class Output:
    """One control step's result."""

    steer: float = 0.0
    drive: float = 0.0
    learning: bool = False
    stalled: bool = False
    v: float = 0.0
    psidot: float = 0.0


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
        self._launched_at = -math.inf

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

        # Throttle, per travel direction: the ground, the drag, b, k.
        self._g = {1.0: GROUND_PRIOR, -1.0: GROUND_PRIOR}
        self.drag = {1.0: HOLD_W1_PRIOR, -1.0: HOLD_W1_PRIOR}
        self.b = {1.0: B_PRIOR, -1.0: B_PRIOR}
        self._ground_told = {}                    # w0 last told in the log, per direction
        self._g_kept = dict(self._g)              # the flat ground loaded (or the prior): kept until measured
        self._g_loaded = {1.0: False, -1.0: False}   # the ground came from a profile (another session)
        self._flat = {1.0: deque(maxlen=FLAT_RECORD), -1.0: deque(maxlen=FLAT_RECORD)}   # (t, ground) level, no stall
        self._held = deque()                      # (t, direction, ground): held back (_hold_ground)
        self._slope_seen = -math.inf              # last time the grade was over SLOPE_SKIP
        self._ground_P = {1.0: GROUND_START_SD ** 2, -1.0: GROUND_START_SD ** 2}   # its variance
        self._k = {1.0: K_PRIOR, -1.0: K_PRIOR}   # breakaway / rolling wire, per direction
        # The guess (once b is known): signed speed at the stamp self._gt, with
        # its variance and its covariance with the ground of direction self._gd.
        self._gv, self._gt, self._gd = 0.0, None, 0.0
        self._gPvv = self._gPvg = 0.0
        self._g_odd = None                        # sign of the last odd miss, else None
        self._g_run = 0                           # odd misses in a row, that way
        self._far_run, self._far_sign = 0, None   # misses beyond GUESS_GATE in a row, and their sign
        self._g_miss = deque(maxlen=GUESS_MISS_RECORD)   # the guess's recent squared misses
        self._v_pred = 0.0                        # the last predicted speed (debug)
        # The guess's own throttle delay: every candidate predicts each sample;
        # the one in use changes when another predicts clearly better.
        self._glag = nearest(p.lon_delay)          # starts from the prior, learned from its own predictions
        self._lag_err = deque(maxlen=GUESS_LAG_RECORD)
        self._lag_new = 0
        self._b_err = {1.0: deque(maxlen=GUESS_LAG_RECORD), -1.0: deque(maxlen=GUESS_LAG_RECORD)}
        self._b_new = {1.0: 0, -1.0: 0}
        self._pose = self._rest_pose = None       # (x, y, psi) now; where the car stood before the push
        self._disp = deque(maxlen=64)             # (t, distance moved the pushed way) during a start
        self._motion_hint = False                 # this sample is the first that shows the start moving
        self._start_begin = None                  # the push the current start began at
        self._stuck_push = 0.0                    # the most it has pushed without moving
        self._at_cap_since = None                 # this start has pushed its ceiling since
        self._start_rest_until = float('-inf')    # a start stuck at its ceiling lets off until then
        self._failed_starts = 0                   # starts in a row let off at the ceiling, this way:
        self._failed_dir = 0.0
        self.start_abandoned = 0.0                # the way it gave up starting (until asked anew), or 0
        self._launch_push = 0.0                   # |wire| that broke the last start free: its launch's ceiling
        self._break_ground = None                 # (direction, ground before) when that start raised the ground
        self._launch_taught = False               # its overshoot has taught the model already
        self.lunge = _Window(START_EVIDENCE)             # peak speed after breakaway
        self.launch_time = _Window(START_EVIDENCE)       # request at rest -> wheels turning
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
        self._against = 0                         # samples in a row saying the other way

        # Control.
        self.mode = 'stop'
        self._hold_wire = 0.0                     # the feedforward of the last step
        self._iw_cells, self._iw_key = {}, (1.0, 1.0)
        self._kappa_hist = deque()
        self.prev_us = self.prev_ud = 0.0
        self._cmd_dir = 0.0
        self._neutral_until = float('-inf')
        self._neutral_for = 0.0                   # the direction that pause at neutral comes before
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

    @property
    def still(self):
        """Speed under which the car is at rest: a few noise sigmas."""
        return max(3.0 * self.sigma_v, 0.02)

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
        steering sample may span it. The output was zero meanwhile: a start
        begins again from below (its ramp is timed from when it began, and an
        interrupted one went straight on to its search)."""
        self._learning_after = max(self._learning_after, t + self.dt)
        self._start_since = self._at_cap_since = None
        self._gd = 0.0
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
        self._pose = (x, y, psi)
        if v_meas is not None and finite(v_meas):
            v = float(v_meas)
        if psidot_meas is not None and finite(psidot_meas):
            psidot_raw = float(psidot_meas)
        if fwd is not None:
            k = clamp(dt / SENSOR_TAU, 0.05, 0.6)
            self.grade = clamp(self.grade + k * (-fwd[2] - self.grade), -MAX_GRADE, MAX_GRADE)
            if abs(self.grade) >= SLOPE_SKIP:
                self._slope_seen = t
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
        self._guess(t, v)
        self._commit_ground(t)
        self._track_stop(t, self.command_at(t - self._glag))
        if self._us_cand[DELAYS.index(self.lat_delay)] is not None:
            self._us_f = self._us_cand[DELAYS.index(self.lat_delay)]
            self._usf_hist.append((t, self._us_f))
            while self._usf_hist and self._usf_hist[0][0] < t - self.policy.tau_s - 2.0 * SENSOR_TAU:
                self._usf_hist.popleft()
        self._update_scale(cmd_v, passive)
        learning = self._learn_steering_sample(v)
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
        self._motion_hint = False
        if not self.rolling:
            # Moving is seen in the distance moved since the push came on --
            # position is far steadier than a differenced speed, above all on
            # grass, where the body rocks -- or in two speed ticks over the
            # gate. Parked odometry jitter is not a start.
            wire = self._cmd_hist[-1][2] if self._cmd_hist else 0.0
            if abs(wire) < MIN_PUSH or self._rest_pose is None:
                self._rest_pose = self._pose
                self._disp.clear()
            elif self._pose is not None:
                x0, y0, psi0 = self._rest_pose
                x, y, _ = self._pose
                moved = sgn(wire) * ((x - x0) * math.cos(psi0) + (y - y0) * math.sin(psi0))
                before = self._disp[-1][1] if self._disp else 0.0
                self._disp.append((t, moved))
                # Past the gate twice, and still going the pushed way: a camera pose that
                # jumps ~3 cm and stays there (the odometry re-localising) passes the gate
                # twice too, but stands still -- read as a breakaway, the start stopped
                # pushing, and k and the ground learned from it.
                going = moved - before > 0.5 * self.move_gate
                if moved > self.move_gate and going:
                    if before > 0.5 * self.move_gate:
                        self._breakaway(t, v, sgn(wire))
                        return
                    self._motion_hint = True            # the first sign: _control stops searching

            driven = abs(cmd_v) > self.stall_cmd_min or (self._cmd_hist and self._cmd_hist[-1][2] != 0.0)
            self._roll_run = self._roll_run + 1 if abs(self.v_seen) > 0.6 * self.gate_d and driven else 0
            if self._roll_run >= 2:
                self._breakaway(t, v)
            return
        if abs(self.v_fast) < 0.3 * self.gate_d:
            self._still_since = t if self._still_since is None else self._still_since
            if t - self._still_since > 0.3:
                self.rolling = False
                # A start is measured from where it stopped. The rest pose was only
                # renewed with the wire off, so a car that came to rest under a light
                # push measured from where it rested before its last move, broke away
                # again on the spot, every half second, without moving (drive9,
                # 2026-09-30: odometry 0.000 for 7.5 s and 10.7 s, 'rolling' each time,
                # the launch cap holding the wire at 0.16 under the breakaway).
                self._rest_pose = self._pose
                self._disp.clear()
                u = self.command_at(t - self._glag)
                if u is not None and self._roll_dir * u[1] >= MIN_PUSH:
                    self._stalled_under_push()
        else:
            self._still_since = None
        d = sgn(self.v_fast)
        if d and abs(self.v_fast) > 0.6 * self.gate_d and d != self._roll_dir:
            # The other way only once two samples say so: a camera pose off by ~3 cm for one
            # frame reads as -0.3 m/s while driving forward at 0.15, and taken as rolling the
            # wrong way it braked the car to a stop (drive9, 2026-09-30: six times in 141 s).
            self._against = self._against + 1 if sgn(v) == d else 0
            if self._against >= 2 or not self._roll_dir:
                if self._roll_dir:
                    self._dir_since = self.now     # a direction change is a transient for steering
                self._roll_dir = d
                self._against = 0
        else:
            self._against = 0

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
    def move_gate(self):
        """Distance the pushed way that is motion, not odometry jitter (m)."""
        return max(START_MOVE_MIN, 4.0 * max(self.noise_v, self.sigma_v) * self.dt)

    @property
    def seen_still(self):
        """|v_seen| under this is rest as far as the odometry can tell."""
        n = max(self.motion_window / max(self.dt, 1e-3), 1.0)
        return max(self.still, MOTION_SIGMAS * self.noise_v / math.sqrt(n))

    def _breakaway(self, t, v, direction=0.0):
        """The wheels just broke free. If the car was at rest shortly before
        (not slowing through the gate and speeding up again), the push that
        was acting when it started to move measured the breakaway."""
        p = self.policy
        self._roll_run = 0
        self.rolling = True
        now = self.now
        self._lunge_until, self._lunge_peak = now + p.lon_delay + p.tau_d, abs(self.v_fast)
        if self._start_since is not None and now > self._start_since and abs(self.grade) < SLOPE_SKIP:
            self.launch_time.add(now - self._start_since)
        self._start_since = None
        self._failed_starts = 0
        self._roll_since = self._dir_since = now
        self._roll_dir = d = direction or sgn(self.v_seen) or 1.0
        self._still_since = None
        # The push that moved it is this launch's ceiling (_control).
        self._launch_push = abs(self.prev_ud) if d == self._wire_sign else 0.0
        self._break_ground, self._launch_taught = None, False
        # What breaking free took, per unit of the ground as it was before this start. First:
        # the other way round, a start that had to search raised the ground to its push, k then
        # read 'moved on its first push' and dropped 3%, and rolling took the ground back down;
        # start after start k sank to its floor (drive17, 2026-10-01: 1.07 and 1.00 where the car
        # broke free at ~0.30 and rolled on ~0.20; each start searched ~1.2 s).
        from_rest = any(abs(h[1]) < self.still for h in self._hist if h[0] >= now - 1.5)
        if from_rest:
            self._learn_k(d, now)
        # It moved the pushed way only past what it pushed without moving:
        # this ground takes at least that push / k to roll (new ground,
        # grass), or it stalls again at once. Taken now that it moved, and
        # this direction only (the stuck search itself teaches nothing). If
        # the launch then runs away, it was not the ground (something held
        # the car, or the drive had no power): _launch_overshoot takes it back.
        if d == self._wire_sign and self._stuck_push > self._k[d] * self._g[d]:
            self._break_ground = (d, self._g[d])
            self._set_ground(d, self._stuck_push / self._k[d])
        self._stuck_push = 0.0
        self._disp.clear()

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

    # -- the guess: speed and ground ------------------------------------------------------------

    @property
    def lag_used(self):
        """The delay a prediction runs over: the learned one, rounded up."""
        return self._glag + LAG_MARGIN

    def ground(self, d):
        return self._g[d]

    def hold_wire(self, direction, speed):
        """|wire| that holds |speed| travelling this way on this ground."""
        return self._g[direction] + self.drag[direction] * abs(speed)

    def _accel(self, v, u, b_scale=1.0):
        """Model acceleration of the signed speed v (rolling) under the wire u
        as it acts, and its sensitivity to v and to the ground."""
        d = sgn(v)
        push = d * u
        if push >= MIN_PUSH:
            b, w1 = b_scale * self.b[d], self.drag[d]
            return d * b * (push - self.ground(d) - w1 * abs(v)), -b * w1, -d * b
        kind = 'brake' if push <= -MIN_PUSH else 'coast'
        c = self.stopping.decel(kind, d) or self.stopping.decel('coast', d) or COAST0
        return -d * c, 0.0, 0.0

    def _roll(self, v, t0, t1, cov=None, lag=None, b_scale=1.0):
        """Run the model from t0 to t1 over the wire actually sent (one delay
        earlier). With ``cov`` = [Pvv, Pvg, Pgg], propagate it too."""
        lag, t = self._glag if lag is None else lag, t0
        while t < t1 - 1e-9 and v:
            h = min(0.02, t1 - t)
            u = (self.command_at(t - lag) or (0.0, 0.0))[1]
            a, av, ag = self._accel(v, u, b_scale)
            if cov is not None:
                f = 1.0 + av * h
                pvv, pvg, pgg = cov
                cov[0] = f * f * pvv + 2.0 * f * ag * h * pvg + (ag * h) ** 2 * pgg + SPEED_Q * h
                cov[1] = f * pvg + ag * h * pgg
                cov[2] = pgg + GROUND_Q * h
            nv = v + a * h
            v = 0.0 if nv * v < 0.0 else nv       # friction and brakes stop it, never reverse it
            t += h
        return v

    def predicted_speed(self):
        """Signed speed when a command sent now starts to act: the guess at
        its odometry stamp, run forward over the wire already sent."""
        if not self.rolling or self._gt is None:
            return 0.0
        return self._roll(self._gv, self._gt, self._gt + self.odom_latency + self.lag_used, lag=self.lag_used)

    def _guess(self, t, y):
        """One odometry sample: predict the speed at its stamp from the wire
        actually sent, compare, correct. The ground of the direction of travel
        is corrected through the speed's dependence on it, which only a push
        creates; coasting and braking still correct it through what the speed
        kept of that dependence (what the profile keeps is the flat ground,
        from pushed samples only: flat_ground).
        GROUND_SURPRISE_N misses in a row beyond GROUND_SURPRISE of what was
        expected, the same way, are new ground, set from the last stretch of
        pushed driving as a whole. Every candidate delay and b predict the
        same sample too, for _learn_lag and _learn_b."""
        d = self._roll_dir if self.rolling else 0.0
        if not d or t < self._learning_after:
            self._gv, self._gt, self._gd = 0.0, t, 0.0
            self._gPvv = self._gPvg = 0.0
            return
        # How noisy the readings really are: the jitter between samples, or
        # what the guess's own misses say (covariance matching: the median
        # squared miss, less what the guess itself expected to miss by),
        # whichever is more -- the odometry's slow errors do not show as jitter.
        R = max(self.noise_v, self.sigma_v, 0.005) ** 2
        if len(self._g_miss) >= 10:
            R = max(R, statistics.median(self._g_miss) / 0.455 - self._gPvv)
        if d != self._gd or self._gt is None:        # just broke free, or a new direction
            self._gv, self._gt, self._gd = y, t, d
            self._gPvv, self._gPvg, self._g_odd = R, 0.0, None
            self._far_run, self._far_sign = 0, None
            return
        cov = [self._gPvv, self._gPvg, self._ground_P[d]]
        cands = [self._roll(self._gv, self._gt, t, lag=L) for L in DELAYS]
        b_cands = [self._roll(self._gv, self._gt, t, b_scale=m) for m in B_STEPS]
        v = self._roll(self._gv, self._gt, t, cov)
        self._gt = t
        pvv, pvg, pgg = cov
        limit = 3.0 * max(self.v_op, 0.3)
        if not finite(y) or abs(y) > limit:          # an odometry spike: no evidence
            self._gv, self._gPvv, self._gPvg, self._ground_P[d] = v, pvv, pvg, pgg
            return
        S, nu = pvv + R, y - v
        self._g_miss.append(nu * nu)
        g0 = self.ground(d)
        # A reading far beyond anything plausible (an odometry glitch) does
        # not correct the guess on its own; it still counts toward a surprise,
        # so new ground confirmed by the next reading still gets through. So
        # do far misses in a row the same way, whatever the model believes
        # has acted: a glitch does not repeat, a model that is wrong does
        # (with a delay learned too long, a launch never "acted" and every
        # reading of it was a glitch: the guess never saw the car run away).
        far = nu * nu > GUESS_GATE ** 2 * S
        self._far_run = self._far_run + 1 if far and self._far_sign == sgn(nu) else (1 if far else 0)
        self._far_sign = sgn(nu) if far else None
        wild = far and not ((self._g_odd == sgn(nu) and self._g_run >= GROUND_SURPRISE_N - 1)
                            or self._far_run >= GROUND_SURPRISE_N)
        if wild:
            self._gv, self._gPvv, self._gPvg, self._ground_P[d] = v, pvv, pvg, pgg
        else:
            kv, kg = pvv / S, pvg / S
            self._gv = v + kv * nu
            self._set_ground(d, g0 + kg * nu)
            self._gPvv, self._gPvg = pvv - kv * pvv, pvg - kv * pvg
            self._ground_P[d] = max(pgg - kg * pvg, 1e-8)
        # Surprise: any sample of the rolling car under a push that acted
        # (coasting or braking it cannot see the ground).
        u = self.command_at(t - self.lag_used)
        settled = u is not None and d * u[1] >= MIN_PUSH
        if settled:
            self._learn_lag([(y - c) ** 2 for c in cands])
            self._learn_b(d, [(y - c) ** 2 for c in b_cands])
        odd = settled and nu * nu > GROUND_SURPRISE ** 2 * S
        run = self._g_run + 1 if odd and self._g_odd == sgn(nu) else (1 if odd else 0)
        if settled:
            self._g_run = run
        if odd and run >= GROUND_SURPRISE_N:
            seen = self._ground_from_window(d, t)
            if seen is not None and seen[1] <= GROUND_SET_MAX_SD ** 2:
                # New ground, confirmed: what the last stretch of pushed
                # driving says as a whole -- never one reading on its own.
                self._set_ground(d, seen[0])
                self._ground_P[d] = max(seen[1], GROUND_SET_SD ** 2)
                self._gPvg = 0.0
        if settled:                                # only samples that can see the ground count
            self._g_odd = sgn(nu) if odd else None
            self._hold_ground(t, d)

    def _ground_from_window(self, d, t):
        """(ground, its variance) from the last GROUND_SET_WINDOW of rolling
        this way under a push that acted all along: the mean wire less what
        the acceleration took (least-squares slope / b) and the drag. None if
        the stretch is too short or was not all pushed."""
        b = self.b[d]
        pts = [h for h in self._hist if h[0] >= t - GROUND_SET_WINDOW and d * h[1] > 0.0]
        if not b or len(pts) < 4 or pts[-1][0] - pts[0][0] < 0.6 * GROUND_SET_WINDOW:
            return None
        wires = [self.command_at(h[0] - self._glag) for h in pts]
        if any(u is None or d * u[1] < MIN_PUSH for u in wires):
            return None
        tm = sum(h[0] for h in pts) / len(pts)
        vm = sum(d * h[1] for h in pts) / len(pts)
        stt = sum((h[0] - tm) ** 2 for h in pts)
        accel = sum((h[0] - tm) * (d * h[1] - vm) for h in pts) / stt
        g = sum(d * u[1] for u in wires) / len(wires) - accel / b - self.drag[d] * vm
        sd_accel = max(self.noise_v, self.sigma_v, 0.005) / math.sqrt(stt)
        return g, (sd_accel / b) ** 2

    def _learn_lag(self, errs):
        """The delay that predicts the car best: each candidate's squared
        one-sample prediction error on a rolling record; the one in use
        changes only when another explains the record DELAY_CLEARLY better."""
        self._lag_err.append(errs)
        self._lag_new += 1
        if self._lag_new < GUESS_LAG_EVERY or len(self._lag_err) < GUESS_LAG_MIN:
            return
        self._lag_new = 0
        sums = [sum(e[i] for e in self._lag_err) for i in range(len(DELAYS))]
        now = self._glag
        best = min(range(len(DELAYS)), key=lambda i: sums[i])
        cur = DELAYS.index(nearest(now))
        if best != cur and sums[cur] > (1.0 + DELAY_CLEARLY) * sums[best]:
            self._glag = DELAYS[best]
            self.events.append(('throttle delay', f'{now:.2f} -> {DELAYS[best]:.2f} s: predicts the speed '
                                                  f'{math.sqrt(sums[cur] / sums[best]):.2f}x better'))

    def _learn_b(self, d, errs):
        """The acceleration per wire that predicts the car best, the same way:
        candidates around the one in use; it moves by a step when one explains
        the record DELAY_CLEARLY better, and the record starts over."""
        record = self._b_err[d]
        record.append(errs)
        self._b_new[d] += 1
        if self._b_new[d] < GUESS_B_EVERY or len(record) < GUESS_B_MIN:
            return
        self._b_new[d] = 0
        sums = [sum(e[i] for e in record) for i in range(len(B_STEPS))]
        best, cur = min(range(len(B_STEPS)), key=lambda i: sums[i]), B_STEPS.index(1.0)
        if best != cur and sums[cur] > (1.0 + DELAY_CLEARLY) * sums[best]:
            old = self.b[d]
            self.b[d] = clamp(old * B_STEPS[best], B_MIN, B_MAX)
            record.clear()
            self.events.append((f"acceleration ({'forward' if d > 0 else 'reverse'})",
                                f'{old:.1f} -> {self.b[d]:.1f} m/s^2 per wire: predicts the speed '
                                f'{math.sqrt(sums[cur] / sums[best]):.2f}x better'))

    # -- what the profile keeps: the ground on the flat ------------------------------------------
    # The live ground is everything the guess has seen: a hill (no gravity term: it is ground
    # that takes more), an obstacle the car pushed against, the misses of its stops. The car
    # needs that to climb and to keep going. Saved, it was the next session's ground on the
    # flat, and the starts there lunged (0.66 m/s asked 0.3, after three 12 deg legs).

    @property
    def level(self):
        """No grade over SLOPE_SKIP for FLAT_SETTLE_T: what the car does now is the
        surface, not a hill (nor what the guess still carries from one)."""
        return self.now - self._slope_seen > FLAT_SETTLE_T

    def _hold_ground(self, t, d):
        """One sample of pushed rolling on the level: the ground the guess now holds,
        held back EVIDENCE_HOLD_T -- a car that then comes to rest under the push (an
        obstacle, a stall) taught nothing on its way there (_stalled_under_push)."""
        if self.level and finite(self._g[d]):
            self._held.append((t, d, self._g[d]))

    def _commit_ground(self, t):
        """Held samples no stall followed: the flat ground is the median of the last
        FLAT_RECORD of them (FLAT_EVERY apart)."""
        while self._held and self._held[0][0] < t - EVIDENCE_HOLD_T:
            ts, d, g = self._held.popleft()
            rec = self._flat[d]
            if not rec or ts - rec[-1][0] >= FLAT_EVERY:
                rec.append((ts, g))

    def _stalled_under_push(self):
        """Came to rest with the wire pushing (an obstacle, a push too light for new
        ground or a hill): the samples held back are dropped, and the live ground goes
        back to what it was before them -- it rose as the car slowed, and the next start
        searches for what it needs anyway."""
        d = self._roll_dir
        before = next((g for _, dd, g in self._held if dd == d), None)
        self._held.clear()
        if before is not None and before < self._g[d]:
            self._set_ground(d, before)

    def flat_ground(self, d):
        """The ground the profile keeps: the median of the level, pushed rolling that
        no stall followed (FLAT_MIN samples at least), else what was loaded (or the
        prior)."""
        rec = self._flat[d]
        if len(rec) >= FLAT_MIN:
            return statistics.median(g for _, g in rec)
        return self._g_kept[d]

    def _learn_k(self, d, now):
        """A start just broke free: what it took, per unit of rolling wire.
        Only on the level (a hill is not the surface: an uphill start takes
        more, a downhill one less), and on a ground loaded from a profile only
        once rolling has measured it this session (FLAT_MIN samples): until
        then it may be another surface's (the last session's), and what the
        start finds is the ground's. (A new car's prior ground is as unsure,
        but its k is the prior too: its first starts are how it learns.) The
        ground's own sd did not tell: every stop grows it back to ~0.05, a
        restart's, under the 0.06 the gate was. A start
        that had to raise its push measures k; one that moved on its first
        push says k may be lower, so the next one tries a little less."""
        g = self.ground(d)
        if (self._start_begin is None or not self.level
                or (self._g_loaded[d] and len(self._flat[d]) < FLAT_MIN)):
            return
        # When it really broke free: the last moment it had not moved yet.
        t_break = now
        for tt, moved in reversed(self._disp):
            t_break = tt
            if moved < 0.3 * self.move_gate:
                break
        u = self.command_at(t_break - self._glag)
        begin, self._start_begin = self._start_begin, None
        if u is None or d * u[1] <= 0.0:
            return
        k = self._k[d]
        target = (1.0 + START_MARGIN) * k * g
        if d * u[1] > 1.02 * max(target, begin):   # it had to search; a late-seen start reads high,
                                                    # so one start moves k 10% at most
            self._k[d] = clamp(d * u[1] / g, max(K_MIN, 0.9 * k), min(K_MAX, 1.1 * k))
        else:
            self._k[d] = max(K_MIN, 0.97 * k)

    def _set_ground(self, d, w0):
        """A car that rolls with no push is on a hill, not on easier ground,
        and no ground needs more than GROUND_MAX: the estimate stays in there."""
        told = self._ground_told.get(d, self._g[d])
        self._g[d] = clamp(w0, GROUND_MIN, GROUND_MAX)
        if abs(self._g[d] - told) >= GROUND_TELL:
            self.events.append((f"ground ({'forward' if d > 0 else 'reverse'})",
                                f'rolling takes {told:.2f} -> {self._g[d]:.2f} wire'))
            told = self._g[d]
        self._ground_told[d] = told

    # -- learning ------------------------------------------------------------------------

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

    def _steering_valid(self, theta, prior=None, v_op=None):
        """Signed geometry a steering fit must have: every cell on the servo's
        side and alive (over den_min) at rest and at speed, the four cells
        consistent (sane_gain_cells leaves them alone), and the trim under half
        of any span. The one check for publishing, saving and loading a model:
        what is saved always loads."""
        prior = self.prior_a0 if prior is None else prior
        v_op = self.v_op if v_op is None else v_op
        if len(theta) != 6 or not finite(*theta) or theta[5] > 0.0:
            return False
        if list(sane_gain_cells(theta[:4], prior)) != list(theta[:4]):
            return False
        sign = sgn(prior)
        for speed in (0.0, v_op):
            for gain in theta[:4]:
                span = sign * (gain + theta[5] * speed * speed)
                if span <= self.policy.den_min or abs(theta[4]) >= 0.5 * span:
                    return False
        return True

    def _establish_sign(self, sign):
        """Lock the servo direction (and move unexcited cells with it)."""
        self.steer_sign = sign
        self.turning.prior_a0 = self.prior_a0
        for theta in (self.lat.theta, self.lat_pub):
            theta[:4] = _unseeded(theta[:4], self.policy.prior_a0, self.prior_a0)

    # -- control ---------------------------------------------------------------------------

    def _steer(self, v, cmd_v, cmd_w, dt):
        """Invert the published steering model, with a curvature trim per
        (travel direction x steering side) cell."""
        p = self.policy
        v_floor = max(V_EFF_FLOOR_FRAC * self.v_op, 1e-3)
        # The way the car is asked to go decides the direction: at a standing
        # start the measured speed is odometry noise of either sign.
        v_eff = cmd_v if abs(cmd_v) > v_floor else (sgn(cmd_v) or sgn(v) or 1.0) * max(abs(v), v_floor)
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
            self._stop_mode()
            return 0.0, 0.0
        want = sgn(cmd_v) if abs(cmd_v) > self.stall_cmd_min else 0.0
        us = self._steer(v, cmd_v, cmd_w, dt)
        if not want:
            self._stop_mode()
            return us, 0.0
        if want != self._failed_dir:              # asked the other way: a new attempt
            self._failed_starts, self._failed_dir, self.start_abandoned = 0, want, 0.0
        moving = self._roll_dir if self.rolling else 0.0
        if moving and moving != want:
            # Wrong way: to rest, then the pause at neutral. Coast when that
            # gets the car going the other way sooner (learned, Stopping): the
            # ESC then sits at neutral from the cut and the pause runs while it
            # coasts; after a brake the pause starts at rest.
            brake = not self.stopping.coast_is_quicker(moving, abs(v))
            if brake or self.mode != 'coast':
                self._neutral_until = self.now + NEUTRAL_DWELL
            self._neutral_for = want
            self.mode, self._start_since = ('brake' if brake else 'coast'), None
            return self.prev_us, (-moving * min(BRAKE_MAX, BRAKE_GAIN * abs(v)) if brake else 0.0)
        # The pause comes before the other way only: a reverse request one tick long, then
        # forward again, left the full 0.4 s at zero and stopped a car at 0.15 m/s (2026-09-30).
        if self.now < self._neutral_until and want == self._neutral_for:
            self.mode = 'neutral'
            return us, 0.0
        g = self.ground(want)
        if not moving:
            # From rest: wheels on their arc first, then push the breakaway the
            # guess believes in (lower while unsure of the ground), and raise
            # it only if the car has not moved one delay after it arrived.
            if self.start_abandoned:
                # Gave up (START_GIVE_UP starts let off at the ceiling): lifted, wedged
                # or no drive. No propulsion until asked anew -- to stop, or the other way.
                self.mode, self._start_since = 'stuck', None
                return us, 0.0
            if abs(us - self.qs) > self.steer_wait_tol:
                self.mode, self._start_since = 'steer_wait', None
                return us, 0.0
            if self.now < self._start_rest_until:
                # Stuck at the ceiling: let off, then a new start from below.
                self.mode, self._start_since, self._at_cap_since = 'start', None, None
                return us, 0.0
            if self._start_since is None:
                self._start_since, self._start_begin, self._stuck_push = self.now, None, 0.0
            self.mode = 'start'
            cap = p.launch_effort_limit or LAUNCH_CAP
            # Still stuck under a push old enough that motion would have been
            # seen by now: this start needs more than that push. Only this
            # start, until it moves (_breakaway): a search that raised the
            # ground (both ways) on every stuck tick climbed it to the start
            # ceiling where the car never moved, was saved, and the next
            # session's starts lunged.
            acted = self.command_at(self.now - self.lag_used - self.odom_latency - 3.0 * self.dt)
            if acted is not None:
                self._stuck_push = max(self._stuck_push, want * acted[1])
            target = max(p.launch_floor, (1.0 + START_MARGIN) * max(self._k[want] * g, self._stuck_push))
            if self._start_begin is None:
                sd = math.sqrt(self._ground_P[want])
                self._start_begin = min(target, max(p.launch_floor, (1.0 + START_MARGIN) * self._k[want]
                                                    * (g - 2.0 * sd)))
            begin = self._start_begin
            # Unsure: approach the believed breakaway from below, so a car on
            # easier ground moves (and is seen) before the push gets there.
            elapsed = self.now - self._start_since
            approach = START_APPROACH if begin < target else 0.0
            push = begin + (target - begin) * min(1.0, elapsed / approach) if approach else target
            wait = approach + self.lag_used + self.odom_latency + 3.0 * self.dt + target / p.max_drive_rate
            stuck = max(0.0, elapsed - wait)
            self._hold_wire = push
            # The search goes at most START_SEARCH_MAX x the believed
            # breakaway; this start's need rises while it stays stuck.
            u = min(cap, START_SEARCH_MAX * target, push + START_SEARCH * stuck)
            if self._motion_hint:
                # The odometry shows the car moving the pushed way (confirmed on the next
                # sample): from now on it needs what keeps it going, not what freed it. A
                # held car that gives under a search push is already fast when it is first
                # seen, and the search went on rising until the confirmation.
                u = min(u, max(p.launch_floor, (1.0 + START_MARGIN) * self._k[want] * g))
            # Never sit on the ceiling: a car that does not move under it is
            # held (a wall, a hole) or has no drive, and when it gives it
            # leaves at full push. Let off and try again from below.
            if u < cap - 1e-9:
                self._at_cap_since = None
            elif self._at_cap_since is None:
                self._at_cap_since = self.now
            elif self.now - self._at_cap_since > STALL_BACKOFF_T:
                self._start_rest_until = self.now + STALL_REST_T
                self._start_since = self._at_cap_since = None
                self._failed_starts += 1
                if self._failed_starts >= START_GIVE_UP:
                    self.start_abandoned = want
                    self.events.append(('start', f'no motion at the ceiling {cap:.2f} in {self._failed_starts} '
                                                 f'starts: giving up until asked to stop or go the other way'))
                else:
                    self.events.append(('start', f'no motion at the ceiling {cap:.2f} for {STALL_BACKOFF_T:.1f} s: '
                                                 f'letting off, trying again from below'))
                return us, 0.0
            return us, want * u
        # Rolling the asked way: hold this speed on this ground, and close the
        # gap to the speed the car will have when this command lands in about
        # PRED_T (b rounded up: a gain that assumes a stronger car is gentler).
        if self.mode == 'start':
            self._launched_at = self.now      # just broke away from rest
        self.mode = 'drive'
        self._hold_wire = self.hold_wire(want, cmd_v)
        self._v_pred = sp = self.predicted_speed()
        u = self._hold_wire + (abs(cmd_v) - want * sp) / (B_MARGIN * self.b[want] * PRED_T)
        # Just after breaking away, predicted past the request: propulsion off
        # until it is not. A start that had to push hard (breakaway takes about
        # twice the rolling wire on this car) still has that push in flight,
        # and the hold can be one a stuck start raised; the gap term is too
        # gentle to undo either, and the overspeed net acts on measured speed,
        # an odometry delay late. Only then: in steady driving a prediction
        # that runs high is the ground still being learned (grass takes more).
        if (self.now - self._launched_at < LAUNCH_GUARD_T
                and want * sp > abs(cmd_v) * (1.0 + PREDICTED_OVERSHOOT)):
            u = 0.0
        # Just broke free: never push harder than what moved it. The model
        # may be wrong (a weak b, a long delay: the drive law then asks for
        # far more), what just happened is not -- a person does not press on
        # once the car gives.
        if self.now - self._launched_at < LAUNCH_GUARD_T and self._launch_push >= MIN_PUSH:
            u = min(u, self._launch_push)
        return us, want * clamp(u, 0.0, 1.0)

    def _stop_mode(self):
        """Not asked to move: no start, and a given-up start may be tried again."""
        self.mode, self._start_since = 'stop', None
        self._failed_starts, self.start_abandoned = 0, 0.0

    def _stall_check(self, cmd_v, t):
        """Reported only: motion wanted, none seen for STALL_TIME (or letting
        off after a start stuck at its ceiling, or given up)."""
        if abs(cmd_v) <= self.stall_cmd_min or self.rolling:
            return False
        if self.now < self._start_rest_until or self.start_abandoned:
            return True
        if self._start_since is None:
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
            if self.now - self._launched_at < LAUNCH_GUARD_T and over == self._roll_dir:
                self._launch_overshoot(over)
        self._overspeed_dir = over
        if over:
            ud = over * min(ud * over, 0.0)
        self.prev_us, self.prev_ud = us, ud
        if not self.external_history:
            self.record_command(self.now, us, ud)
        return Output(steer=us, drive=ud, learning=learning, stalled=stalled,
                      v=self.v, psidot=self.psidot)

    def _launch_overshoot(self, d):
        """The car ran far past the request just after a start. If the start
        raised the ground from its stuck push, that was wrong (something else
        held the car): the ground goes back at once -- the one thing a single
        launch proves. Anything else it shows is b, the delay and the ground
        together, and one launch cannot tell them apart (b x ground is the
        model's friction; a delay still unlearned passes for a stronger car):
        blamed on b, a fresh profile's 12 doubled to 24 on the robot
        (2026-09-30) and every later push then looked held back (the ground
        climbed 0.20 -> 0.43). Those are left to the guess, which sees launches
        now (_guess: repeated far misses count)."""
        if self._launch_taught:
            return
        self._launch_taught = True
        name = 'forward' if d > 0 else 'reverse'
        if self._break_ground is not None and self._break_ground[0] == d:
            g = self._g[d]
            self._set_ground(d, self._break_ground[1])
            self.events.append((f'ground ({name})', f'the launch ran away: the stuck push was not the ground, '
                                                   f'{g:.2f} -> {self._g[d]:.2f} wire'))
        self._break_ground = None

    @staticmethod
    def _slew(prev, target, limit):
        return target if limit <= 0.0 else prev + clamp(target - prev, -limit, limit)

    def _stop_output(self, keep_steering=False):
        self.prev_us = self.prev_us if keep_steering else 0.0
        self.prev_ud = 0.0
        return Output(steer=self.prev_us, v=self.v, psidot=self.psidot)

    # -- persistence -------------------------------------------------------------------------

    def plausible(self):
        """Is this worth saving? Only what the next start will load: the save
        check is load_state itself. A model learned while an actuator was dead
        says the car cannot steer (saved, a wiring fault becomes permanent),
        and a throttle value outside its bounds is a damaged state -- the live
        ground too, though the profile keeps the flat one."""
        return (not self.steering_fault and all(GROUND_MIN <= g <= GROUND_MAX for g in self._g.values())
                and AdaptiveCore(self.policy).load_state(self.state()))

    def state(self):
        """Everything worth carrying across a reboot (see load_state)."""
        return {
            'version': STATE_VERSION,
            'lateral': list(self.lat_pub),
            'n_lat': int(self.lat_pub_n),
            'lat_delay': self.lat_delay,
            'stopping': self.stopping.state(),
            'odom_latency': self.odom_latency,
            'spans': {'qs': [self.qs_lo, self.qs_hi]},
            'steer_sign': self.steer_sign,
            'trim': self.trim_cells(),
            'turning': self.turning.state(),
            'ground': {'fwd': self.flat_ground(1.0), 'rev': self.flat_ground(-1.0)},   # not the live one
            'drag': {'fwd': self.drag[1.0], 'rev': self.drag[-1.0]},
            'accel_per_wire': {'fwd': self.b[1.0], 'rev': self.b[-1.0]},
            'lunge': list(self.lunge.vals),
            'launch_time': list(self.launch_time.vals),
            'v_op': self.v_op,
            'breakaway_ratio': {'fwd': self._k[1.0], 'rev': self._k[-1.0]},
            'throttle_delay': self._glag,
        }

    def load_state(self, d):
        """Restore a saved profile (versions 1-6). Returns False, changing
        nothing, if it is not a valid profile, its steering model included
        (plausible() saves only what passes this). From version 5 the ground,
        drag and b come from its hold curves and acceleration fit; before 5
        only steering, surface windows and trim are kept."""
        if not isinstance(d, dict) or d.get('version') not in (1, 2, 3, 4, 5, 6):
            return False
        lat = d.get('lateral')
        if not isinstance(lat, list) or len(lat) not in (3, 4, 6) or not finite(*lat):
            return False
        lat = {3: lambda l: [l[0]] * 4 + l[1:], 4: lambda l: [l[0], l[1], l[0], l[1]] + l[2:],
               6: lambda l: list(l)}[len(lat)](lat)
        p = self.policy
        try:
            n_lat = max(int(d.get('n_lat', 0)), 0)
        except (TypeError, ValueError, OverflowError):     # junk, NaN, infinity
            return False
        spans = d.get('spans') or {}
        if not isinstance(spans, dict):
            return False
        turning = TurningLimit(p)
        qs = (None, None)
        if d['version'] >= 2:
            if d['version'] < 5 and not isinstance(d.get('envelope'), dict):
                return False
            if 'turning' in d and not turning.load(d['turning']):
                return False                  # absent: no lock measured yet (older
                                              # 'envelope' windows were ratios: not carried)
            qs = _load_span(spans.get('qs'))
        else:
            n_lat = 0
        # Ground, drag and b per direction: version 6 keys, else version 5's
        # hold curves (w0, w1) and acceleration fit.
        per_dir = {'ground': {}, 'drag': {}, 'b': {}, 'k': {}}
        if d['version'] >= 6:
            # Driving keeps every one of these in its bounds: a value outside
            # is a damaged file, not the car.
            for key, name, lo, hi in (('ground', 'ground', GROUND_MIN, GROUND_MAX), ('drag', 'drag', 0.0, 1.0),
                                      ('b', 'accel_per_wire', B_MIN, B_MAX), ('k', 'breakaway_ratio', K_MIN, K_MAX)):
                entry = d.get(name)
                if key == 'k' and entry is None:
                    continue                  # not measured yet
                if not isinstance(entry, dict):
                    return False
                for tag, direction in (('fwd', 1.0), ('rev', -1.0)):
                    value = entry.get(tag)
                    if not finite(value) or not lo <= value <= hi:
                        return False
                    per_dir[key][direction] = float(value)
        elif d['version'] == 5:
            throttle, response = d.get('throttle'), d.get('response') or {}
            for tag, direction in (('fwd', 1.0), ('rev', -1.0)):
                curve = throttle.get(tag) if isinstance(throttle, dict) else None
                if throttle is not None:
                    theta = curve.get('theta') if isinstance(curve, dict) else None
                    if not (isinstance(theta, list) and len(theta) == 3 and finite(*theta)
                            and 0.0 <= theta[0] <= 1.0 and theta[1] >= 0.0):
                        return False
                    per_dir['ground'][direction], per_dir['drag'][direction] = float(theta[0]), float(theta[1])
                b = response.get('b_' + tag) if isinstance(response, dict) else None
                if finite(b) and b > 0.0:
                    per_dir['b'][direction] = float(b)
        v_op = d.get('v_op')
        v_op = float(v_op) if finite(v_op) and v_op > 0.0 else 0.0
        sign = float(d['steer_sign']) if d.get('steer_sign') in (1, -1) else None
        prior = p.prior_a0 if sign is None else sign * abs(p.prior_a0)
        lat = _unseeded(lat[:4], p.prior_a0, prior) + lat[4:]
        if not self._steering_valid(lat, prior, v_op):
            return False

        # Valid: commit.
        self.turning = turning
        for direction in (1.0, -1.0):
            if direction in per_dir['ground']:
                self._g[direction] = clamp(per_dir['ground'][direction], GROUND_MIN, GROUND_MAX)
                self._g_kept[direction] = self._g[direction]
                self._flat[direction].clear()
                self._g_loaded[direction] = True
            if direction in per_dir['drag']:
                self.drag[direction] = clamp(per_dir['drag'][direction], 0.0, 1.0)
            if direction in per_dir['b']:
                self.b[direction] = clamp(per_dir['b'][direction], B_MIN, B_MAX)
            if direction in per_dir['k']:
                self._k[direction] = per_dir['k'][direction]
        self.v_op = self.turning.v_op = v_op
        self._update_gates()
        if sign is not None:
            self._establish_sign(sign)
        self.lat.seed(lat, n_lat, P0)
        self.lat_pub, self.lat_pub_n = list(lat), n_lat

        self.qs_lo, self.qs_hi = qs
        if finite(d.get('lat_delay')) and 0.0 < d['lat_delay'] <= 2.5:
            self.steer_delay = SteeringDelay(float(d['lat_delay']))
            self.lat_delay = self.steer_delay.delay
        self.stopping.load(d.get('stopping'))
        if finite(d.get('odom_latency')) and 0.0 <= d['odom_latency'] < 1.0:
            self.odom_latency = float(d['odom_latency'])
        for key, win, bound in (('lunge', self.lunge, 5.0), ('launch_time', self.launch_time, 60.0)):
            win.load(d.get(key), 0.0, bound)
        lag = d.get('throttle_delay', d.get('guess_lag'))
        if finite(lag) and 0.0 <= lag <= DELAYS[-1]:
            self._glag = nearest(float(lag))
        trim = d.get('trim')
        for key, val in (trim.items() if isinstance(trim, dict) else ()):
            parts = key.split('_') if isinstance(key, str) else []
            if len(parts) == 2 and finite(val):
                cell = (1.0 if parts[0] == 'fwd' else -1.0, 1.0 if parts[1] == 'left' else -1.0)
                self._iw_cells[cell] = clamp(float(val), -p.iw_max, p.iw_max)
        return True
