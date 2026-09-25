"""Hand-chosen numbers. They encode risk and priors, not the vehicle.

`Policy` holds the few that are ROS parameters: priors and limits an operator
may want to change. Everything else is a module constant. Speed-shaped
thresholds are fractions of the learned operating speed v_op.
"""
from dataclasses import dataclass


@dataclass
class Policy:
    # Steering prior: curvature per unit steering ~ tan(lock)/wheelbase.
    # Without it nothing steers, so nothing is learned.
    prior_a0: float = 1.25
    # Command-to-response delays: the steering fit waits this long after a
    # change; the throttle one says which wire broke the car free.
    lat_delay: float = 0.45
    lon_delay: float = 0.15
    # Actuator time constants (servo, motor).
    tau_s: float = 0.18
    tau_d: float = 0.30
    # Output slew limits per second; throttle comes off twice as fast.
    max_steer_rate: float = 4.0
    max_drive_rate: float = 2.0
    # Wire a start begins at before any breakaway has been measured.
    launch_floor: float = 0.15
    # Ceiling of a start's ramp (0: LAUNCH_CAP).
    launch_effort_limit: float = 0.0
    # The planner is quoted the learned radius times this; the band between
    # them is the follower's tracking slack and the launch steering wait.
    radius_push_margin: float = 1.2
    # Speed loop around the learned hold wire, in wire per m/s (and per m).
    # The car is nearly an integrator (friction, little drag) seen through
    # ~0.6 s of odometry and motor lag: the loop stays slow, the hold curve
    # does the work, and the integral acts well below the loop's crossover.
    kp_v: float = 0.15
    ki_v: float = 0.05

    @property
    def radius_floor(self):
        return RADIUS_FLOOR_RATIO / abs(self.prior_a0)

    @property
    def radius_ceiling(self):
        return RADIUS_CEILING_RATIO / abs(self.prior_a0)

    @property
    def iw_max(self):
        return IW_MAX_FRAC * abs(self.prior_a0)

    @property
    def den_min(self):
        return DEN_MIN_FRAC * abs(self.prior_a0)


GRAVITY = 9.81

# -- sensing ------------------------------------------------------------------
T_SENSE = 2.0            # s at rest measuring odometry noise
SENSOR_TAU = 0.30        # s, smoothing of psidot and the pitch (grade)
V_FB_TAU = 0.10          # s, speed filter for feedback
NOISE_SPAN = 1.0         # s of speed the odometry's noise now is read from
MOTION_SIGMAS = 3.0      # motion: a mean speed this many of its own noise sd from rest...
MOTION_WINDOW_MAX = 1.0  # ...averaged over as long as that takes, at most this (s)
GATE_FLOOR_FRAC = 0.35   # motion gate: 10 sigma of rest noise, clamped into these x v_op
GATE_CAP_FRAC = 0.45
SLOPE_SKIP = 0.035       # sin(grade) over which starts are not surface evidence
MAX_GRADE = 0.42         # sin(25 deg): a steeper "grade" is a sensor fault
T_FORGET = 170.0         # s, v_op's forgetting half-life while driving

# -- learning: learn, settle, learn again on surprise (belief.py) ----------------
# A settled estimate is frozen; each observation checks it. Normal noise keeps
# z^2 near 1: the surprise sum grows by z^2 - SURPRISE_K and only a run of
# misses reaches SURPRISE_H ("this is weird"): about 3 clipped 4-sigma misses,
# or 15 at 2 sigma. One odd observation adds at most SURPRISE_CLIP^2 - K.
SURPRISE_K = 2.0
SURPRISE_H = 40.0
SURPRISE_CLIP = 4.0
SETTLE_RECENT = 20       # observations checked before settling...
SETTLE_MEAN_Z2 = 2.0     # ...whose squared errors average under this

# -- response delays and acceleration per wire (dynamics.py) -------------------------
# Every candidate delay (0-0.8 s) is scored on a rolling record of driving; the
# one in use changes only when another explains the record DELAY_CLEARLY better
# (mean squared error). The acceleration per wire is taken once the record is
# sure of it and then settled (belief.py).
DELAY_RECORD = 1500      # steering samples (~2.5 min of turning)
DELAY_MIN_SAMPLES = 300
DELAY_EVAL_EVERY = 100
DELAY_CLEARLY = 0.15
ACCEL_WINDOW = 0.7       # s: speed change across this vs the integral of the push...
ACCEL_EDGE = 0.2         # ...each end's speed the mean over this much (one-step odometry
                         # speeds are mostly noise at 15 Hz; a mean is displacement / time)
ACCEL_STRIDE = 0.25      # s between windows
ACCEL_RECORD = 600       # windows
ACCEL_EVAL_EVERY = 20
ACCEL_MIN_WINDOWS = 60   # before b is used...
ACCEL_MIN_R2 = 0.3       # ...the windows must be explained this well...
ACCEL_MAX_REL_SE = 0.1   # ...and b known to this fraction
STOP_EVIDENCE = 5        # stops per kind and direction before their deceleration is known
STOP_FROM = 0.15         # m/s: a cut below this is too slow to time
STOP_MAX_TIME = 2.0      # s: a longer "stop" was not one (pushed, a hill)
ODOM_LATENCY0 = 0.09     # s, odometry age (capture to control) before one is measured
SIMC_TC = 1.5            # speed loop closed-loop time constant, in loop dead times (SIMC:
                         # 1 is tight, larger is gentler); with b the loop gains follow from it

# -- throttle: the hold curve ---------------------------------------------------
# |wire| that holds a speed, per travel direction: w0 + w1*|v| + kg*climb.
# Learned from windows with no net acceleration: the speed ends where it
# started, so the mean wire over the window (shifted by the actuator lag)
# held the mean speed -- an energy balance that holds even while the speed
# wobbles, with no acceleration differenced.
HOLD_WINDOW = 1.5        # s a window spans
HOLD_STRIDE = 0.5        # s between accepted windows (they overlap otherwise)
HOLD_DV = 0.05           # m/s: end speed within this of the start speed
HOLD_SPREAD = 0.5        # speeds within this fraction of their mean (+ HOLD_DV)
MIN_PUSH = 0.03          # wire must push the way the car moves all window long
HOLD_W1_PRIOR = 0.10     # wire per m/s
HOLD_KG_PRIOR = 2.2      # wire per unit sin(climb): G / (acceleration per wire)
HOLD_P0 = (56.0, 25.0, 5625.0)    # prior variances / residual variance: w0 loose
                                  # (sd 0.15), w1 tight (sd 0.1/(m/s)), kg loose
HOLD_RESID_SD = 0.03     # wire, initial residual scale
HOLD_OUTLIER_SIGMA = 4.0  # windows this far off the fit are not the car
HOLD_GATE_AFTER = 10     # windows before the outlier gate applies
HOLD_SETTLE_MIN = 20     # windows before a hold curve can settle...
HOLD_CONFIDENT = 0.01    # ...and its hold wire at v_op known this well (wire)
# The ground (w0, once b is known): a scalar Kalman estimate from short windows of rolling.
GROUND_READ = 0.01       # wire: a window is as long as the odometry noise needs to read the ground this well...
GROUND_WINDOW_MIN = 0.25  # ...within these (s)
GROUND_WINDOW_MAX = 1.0
GROUND_MODEL_SD = 0.02   # wire: what one reading misses by on unchanging ground (model, lag)
GROUND_SURPRISE = 3.0    # a miss beyond this many expected sd is new ground: taken at once
GROUND_DRIFT = 1.0e-5    # wire^2/s: how much the ground may wander unseen (0.025 sd a minute)
GROUND_START_SD = 0.05   # wire: how unsure it is of the ground after a restart
GROUND_TELL = 0.05       # wire: the log tells each move of w0 this big
LAG_UNCERTAINTY = 0.05   # s: the throttle delay is known to a candidate step
ROLL_OVER_BREAKAWAY = 0.7  # prior: rolling needs this fraction of the (derated) breakaway

# -- throttle: starts, reversals, safety -----------------------------------------
LAUNCH_RAMP = 0.15       # wire per second while still not moving
LAUNCH_CAP = 0.6         # start ceiling unless launch_effort_limit is set
NEUTRAL_DWELL = 0.4      # s at zero before a new direction (ESCs arm reverse from neutral);
                         # when coasting to rest the wire is at zero from the cut, so it counts from there
BRAKE_GAIN = 0.5         # wire per m/s while braking to a reversal (when coasting is not quicker: Stopping)
BRAKE_MAX = 0.3
IV_MAX = 0.3             # speed-loop integral authority (wire)
STALL_CMD_FRAC = 0.15    # |cmd| above this x v_op means "motion wanted"
STALL_TIME = 0.6         # s wanted-but-not-moving before "stalled" (reported)
OVERSPEED_RATIO = 1.5    # measured speed over this x request (plus the margin)
OVERSPEED_MARGIN_FRAC = 0.3   # x v_op: takes propulsion off until back under. A net for
                              # runaways; any tighter it cuts every approach of an unlearned
                              # curve to its equilibrium, and then nothing is ever learned
LEARN_OVERSPEED_RATIO = 1.5   # steering samples faster than this x v_op are lunges

# -- steering -----------------------------------------------------------------
P0 = 10.0                # initial covariance
P_MAX = 1.0e4            # covariance windup bound
READY_LAT_SAMPLES = 60
READY_LAT_QS_SPAN = 0.40
SIGN_EVIDENCE = 20       # substantial-steering samples before the servo sign locks
SIGN_AGREEMENT = 0.5     # net agreement required (3:1)
PROMOTE_SAMPLES = 24     # later samples a steering candidate is scored on
PROMOTE_CELL_SAMPLES = 8
PROMOTE_GIVE_UP = 120
LAT_RESID_SD0 = 0.2          # 1/m, what a fitted steering model misses by, before it is measured
PROMOTE_MEANINGFUL = 0.10    # a better candidate replaces the published steering model only if some
                             # cell's curvature changes this much: settled until something is off
STEER_STEADY = 0.10          # a steering sample measures full lock only once the (delayed) command
                             # held this still for a servo plus filter settling time: a transition
                             # misses the steady-state curvature for seconds. The steering model
                             # still learns from every sample (steady ones alone are the extremes of
                             # a turn and bias the gains low).
KW_DELAY_PRODUCT = 0.19  # curvature-trim integral gain * lateral dead time
V_EFF_FLOOR_FRAC = 0.35  # yaw-rate -> curvature conversion speed floor, x v_op
IW_MAX_FRAC = 0.10       # curvature trim authority, x prior full-lock curvature
DEN_MIN_FRAC = 0.04      # steering gain below this x prior is a dead actuator
SPAN_FLOOR = 0.25        # understeer may reduce the steering gain to this, not erase it

# -- full-lock turning limits ---------------------------------------------------
LOCK_QS = 0.5            # |steering| from which a settled sample measures the lock. From half
                         # steering |curvature|/|steering| reads 7-10% under full lock (Ackermann
                         # geometry is convex): a slightly wide, safe radius. At 0.6 the planner's
                         # arcs never drove this car's tightest cell far enough to measure it.
LOCK_EVIDENCE = 12       # samples in a cell before its measurement replaces the model's
RADIUS_FLOOR_RATIO = 0.3
RADIUS_CEILING_RATIO = 10.0

# -- throttle dead band (breakaway) ----------------------------------------------
DEADBAND_EVIDENCE = 4    # starts per direction before trusted
DEADBAND_TRUST = 0.7     # samples read high; apply this fraction
DEADBAND_MAX = 0.5
DEADBAND_SLOW_START = 0.8  # s: a faster start only bounds the band from above
BREAKAWAY_RECORD = 8     # starts per kind the breakaway median looks back over
