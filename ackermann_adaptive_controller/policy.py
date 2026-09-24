"""Hand-chosen numbers. They encode risk and priors, not the vehicle.

`Policy` holds the few that are ROS parameters: the priors a new vehicle
starts from and the limits an operator may want to change. Everything else
is a module constant. Speed-shaped thresholds are fractions of the learned
operating speed v_op, gain thresholds fractions of the priors, so the same
numbers work for a crawler and a fast car.
"""
from dataclasses import dataclass


@dataclass
class Policy:
    # Priors. Without a steering prior nothing steers, so nothing is learned.
    prior_a0: float = 1.25   # curvature per unit steering ~ tan(lock)/wheelbase
    prior_b0: float = 2.0    # acceleration per unit throttle
    # Command-to-response delay (transport plus actuator lag) the regressors
    # are aligned with; a saved profile's delay overrides these. The throttle's
    # is only the prior: the delay in use is learned (DELAY_CANDIDATES).
    lat_delay: float = 0.45
    lon_delay: float = 0.45
    # Actuator time constants (servo, motor): size settling windows and the
    # modelled actuator state.
    tau_s: float = 0.18
    tau_d: float = 0.30
    # Output slew limits per second; throttle comes off twice as fast.
    max_steer_rate: float = 4.0
    max_drive_rate: float = 2.0
    # Wire applied at a start before anything is known about the dead band:
    # below the lowest breakaway seen on this robot so it cannot lunge.
    launch_floor: float = 0.15
    # Ceiling of the start effort ramp (0: launch floor + IV_MAX).
    launch_effort_limit: float = 0.0
    # The planner is quoted the learned radius times this; the band between
    # them is the follower's tracking slack and the launch steering wait.
    radius_push_margin: float = 1.2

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

    @property
    def b0_min(self):
        return B0_MIN_FRAC * abs(self.prior_b0)


GRAVITY = 9.81

# -- sensing ------------------------------------------------------------------
T_SENSE = 2.0            # s at rest measuring odometry noise
SENSOR_TAU = 0.30        # s, smoothing of the differenced vdot / psidot / pitch
V_FB_TAU = 0.10          # s, speed filter for feedback only (learning uses raw)
GATE_FLOOR_FRAC = 0.35   # learning gate: 10 sigma, clamped into these x v_op
GATE_CAP_FRAC = 0.45
SLOPE_SKIP = 0.035       # sin(grade) over which starts are not surface evidence
MAX_GRADE = 0.42         # sin(25 deg): a steeper "grade" is a sensor fault

# -- identification -----------------------------------------------------------
P0 = 10.0                # initial covariance
P_MAX = 1.0e4            # covariance windup bound
T_FORGET = 170.0         # s, forgetting half-life while driving
READY_LON_SAMPLES = 80   # evidence before a fit replaces the prior
READY_LON_QD_SPAN = 0.15
READY_LON_V_SPAN_FRAC = 0.45
READY_LAT_SAMPLES = 60
READY_LAT_QS_SPAN = 0.40
LEARN_OVERSPEED_RATIO = 1.5   # faster samples are lunges, not the regime
REV_PRIOR_SPREAD = 0.5   # reverse gain/offset prior: forward's mirror image, one
                         # sigma = this fraction of forward's (a 2x reverse is 2 sigma)
LON_RESIDUAL_SD = 0.2    # m/s^2, throttle-model error per filter time constant
                         # (delay and lag approximations dominate sensor noise)
FF_CAUTION_Z = 1.0       # sigma of reverse's uncertainty a start begins under and
                         # the loop / effort rise are slowed by
DELAY_CANDIDATES = (0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6)  # s, throttle delays compared
DELAY_PRIOR_SD = 0.15    # s, spread of the prior around the profile's throttle delay
SIGN_EVIDENCE = 20       # substantial-steering samples before the servo sign locks
SIGN_AGREEMENT = 0.5     # net agreement required (3:1)
PROMOTE_SAMPLES = 24     # later samples a steering candidate is scored on
PROMOTE_CELL_SAMPLES = 8
PROMOTE_GIVE_UP = 120

# -- control ------------------------------------------------------------------
KP_DELAY_PRODUCT = 0.5   # kp * loop dead time: well damped on an integrating plant
TI_DELAY_RATIO = 2.8     # integral time in loop dead times
KW_DELAY_PRODUCT = 0.19  # curvature-trim integral gain * lateral dead time
V_EFF_FLOOR_FRAC = 0.35  # yaw-rate -> curvature conversion speed floor, x v_op
STALL_CMD_FRAC = 0.15    # |cmd| above this x v_op means "motion wanted"
IV_MAX = 0.45            # throttle trim authority (wire)
IW_MAX_FRAC = 0.10       # curvature trim authority, x prior full-lock curvature
DEN_MIN_FRAC = 0.04      # steering gain below this x prior is a dead actuator
B0_MIN_FRAC = 0.15       # throttle gain below this x prior is not a vehicle
SPAN_FLOOR = 0.25        # understeer may reduce the steering gain to this, not erase it
LAUNCH_CAP_MARGIN = 0.10  # wire allowed above the launch floor while stuck
LAUNCH_CAP_RATE = 0.10   # launch floor ride per second stuck
STALL_TIME = 0.6         # s wanted-but-not-moving before "stalled"
BLOCKED_AFTER = 1.0      # s at full launch effort, still stuck: an obstacle
BLOCKED_RELEASE = 1.5    # s of zero output before retrying
BLOCKED_RETRIES = 3      # failed retries before the long hold
BLOCKED_HOLD = 5.0
OVERSPEED_RATIO = 1.3    # measured speed over this x request (plus the margin)
OVERSPEED_MARGIN_FRAC = 0.25  # x v_op: takes propulsion off until back under

# -- odometry plausibility ----------------------------------------------------
ODOM_GLITCH_MARGIN = 2.0  # x the learned full-throttle acceleration / envelope yaw
ODOM_GLITCH_HOLD = 1.0    # s of implausible samples held before stopping
ODOM_RECOVER_TIME = 1.0   # s of sane samples before trusting again

# -- steering envelope --------------------------------------------------------
ENV_QS_THRESHOLD = 0.55  # |steering| above which a sample is envelope evidence
ENV_EVIDENCE = 12        # samples per turn
ENV_DERATE = 0.6         # trust in the model's full-lock extrapolation, unconfirmed
RADIUS_FLOOR_RATIO = 0.3
RADIUS_CEILING_RATIO = 10.0

# -- throttle dead band -------------------------------------------------------
DEADBAND_EVIDENCE = 4    # starts per direction before trusted
DEADBAND_TRUST = 0.7     # samples read high; apply this fraction
DEADBAND_MAX = 0.5
DEADBAND_SLOW_START = 0.8  # s: a faster start only bounds the band from above
