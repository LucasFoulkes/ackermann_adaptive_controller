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

# -- response delays (the steering's: dynamics.py; the throttle's and b: the guess, core.py) --
# Every candidate delay (0-0.8 s) is scored on a rolling record of driving; the
# one in use changes only when another explains the record DELAY_CLEARLY better
# (mean squared error). b moves by one of B_STEPS the same way.
DELAY_RECORD = 1500      # steering samples (~2.5 min of turning)
DELAY_MIN_SAMPLES = 300
DELAY_EVAL_EVERY = 100
DELAY_CLEARLY = 0.15
STOP_EVIDENCE = 5        # stops per kind and direction before their deceleration is known
STOP_FROM = 0.15         # m/s: a cut below this is too slow to time
STOP_MAX_TIME = 2.0      # s: a longer "stop" was not one (pushed, a hill)
ODOM_LATENCY0 = 0.09     # s, odometry age (capture to control) before one is measured

# -- throttle ---------------------------------------------------------------------
MIN_PUSH = 0.03          # |wire| under this does not push (coasting)
HOLD_W1_PRIOR = 0.10     # wire per m/s of drag, before a profile says otherwise
# -- the guess (once b is known): speed and ground, a Kalman filter on every odometry sample --
# The throttle then acts on the speed predicted for when its command lands (a Smith predictor).
B_MARGIN = 1.2           # b and the delay are rounded up: a predictor that overestimates them is
LAG_MARGIN = 0.05        # cautious, one that underestimates them is not (s)
SPEED_Q = 0.1 ** 2       # (m/s)^2 per s: speed change the model may miss, unexplained
GROUND_Q = 2.5e-3        # wire^2/s: how fast the ground may drift, unexplained (big changes are surprises)
GROUND_SURPRISE = 3.0    # GROUND_SURPRISE_N samples in a row missing the same way by more than this many sd...
GROUND_SURPRISE_N = 3
GROUND_SET_WINDOW = 0.4  # s: ...are new ground, set from this much pushed driving as a whole
GROUND_SET_SD = 0.03     # wire: how sure that makes it (at least)
GROUND_SET_MAX_SD = 0.06  # wire: a stretch that reads the ground worse than this does not set it
GROUND_MIN = 0.08        # wire: the estimate stays within these (a saved profile too)
GROUND_MAX = 0.9
GUESS_GATE = 5.0         # a single reading missing by more than this many sd is a glitch until confirmed
GUESS_MISS_RECORD = 45   # samples (~3 s) the readings' real noise is judged on from the guess's own misses
GROUND_START_SD = 0.05   # wire: how unsure it is of the ground after a restart
GROUND_TELL = 0.05       # wire: the log tells each move of w0 this big
PRED_T = 0.3             # s: a predicted speed gap is closed in about this (about the loop delay)
START_MARGIN = 0.08      # a start pushes this much over the believed breakaway...
START_SEARCH = 0.4       # ...and if the car has not moved one delay later, raises it this fast (wire/s), up
                         # to the start ceiling, and holds it there for as long as motion is asked: grass and
                         # slopes need full wire for longer than a let-off allowed (2026-10-10: on grass the car
                         # sat still under 1.5 s pushes at full, let off, gave up). Nav2 ends a stuck attempt
                         # (progress checker), and lukuma's stuck_memory marks the spot.
START_APPROACH = 0.5     # s: unsure of the ground (after a restart), it reaches the believed breakaway over this
K_PRIOR = 1.45           # breakaway / rolling wire before starts have measured it
K_MIN, K_MAX = 1.0, 3.0  # ...and the range it is learned (and saved) in
COAST0 = 1.0             # m/s^2: coasting deceleration before stops have measured it
GUESS_LAG_RECORD = 450   # samples (~30 s of pushed rolling) the guess's delay is chosen on...
GUESS_LAG_MIN = 150
GUESS_LAG_EVERY = 30
B_PRIOR = 12.0           # m/s^2 per wire before it is learned: high on purpose (a model that
                         # thinks the car stronger than it is predicts too much and is gentle)
B_STEPS = (0.5, 0.7, 0.85, 1.0, 1.18, 1.43, 2.0)   # candidates around the b in use, scored like the delays
B_MIN, B_MAX = 1.0, 40.0
GUESS_B_MIN = 90         # samples (~6 s of pushed rolling) before b may move a step (the record
GUESS_B_EVERY = 15       # starts over after each), checked this often
GROUND_PRIOR = 0.2       # wire: the ground before anything is known
# What the profile keeps is the ground on the flat, not the live one (hills, obstacles, stops):
FLAT_SETTLE_T = 3.0      # s with no grade over SLOPE_SKIP before pushed rolling is the surface...
EVIDENCE_HOLD_T = 1.5    # s a sample of it is held back: dropped if the car then comes to rest
STALL_LOOKBACK_T = 4.0   # s: a car that comes to rest under a push gets back the least ground of this long
                         # under the push (an obstacle, a stall)
FLAT_EVERY = 0.25        # s between the samples kept...
FLAT_RECORD = 120        # ...the last this many (30 s of such driving): their median is kept
FLAT_MIN = 8             # fewer: the profile keeps what it loaded
START_MOVE_MIN = 0.015   # m: moving the pushed way this far is a start (more where the odometry is noisy)

# -- throttle: starts, reversals, safety -----------------------------------------
LAUNCH_CAP = 0.6         # start ceiling unless launch_effort_limit is set
NEUTRAL_DWELL = 0.4      # s at zero before a new direction: a plug reversal (full wire one way to
                         # the other with the motor turning) is a current spike in any motor driver;
                         # when coasting to rest the wire is at zero from the cut, so it counts from there
BRAKE_GAIN = 0.5         # wire per m/s while braking to a reversal (when coasting is not quicker: Stopping)
BRAKE_MAX = 0.3
STALL_CMD_FRAC = 0.15    # |cmd| above this x v_op means "motion wanted"
STALL_TIME = 0.6         # s wanted-but-not-moving before "stalled" (reported)
PREDICTED_OVERSHOOT = 0.1   # just after breakaway, predicted speed past the request by this fraction
PREDICTED_OVERSHOOT_OFF = 0.5   # ...begins to ease propulsion off, all of it off by this one
EASE_MAX_LAG = 0.15         # (eased only with a throttle delay learned this short, s,
EASE_AFTER_LAG_T = 10.0     # and unchanged for this long, s; else cut at the first)
LAUNCH_GUARD_T = 2.5        # for this long (s) after rolling began; for as long, the wire never goes past the
                            # push that broke the car free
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
BEYOND_LOCK = 1.05       # a turn asked this much tighter than the cell's limit gets full lock
TRIM_FADE_FRAC = 0.25    # the curvature trim comes in over this x the cell's limit from straight ahead

# -- full-lock turning limits ---------------------------------------------------
LOCK_QS = 0.5            # |steering| from which a settled sample measures the lock. From half
                         # steering |curvature|/|steering| reads 7-10% under full lock (Ackermann
                         # geometry is convex): a slightly wide, safe radius. At 0.6 the planner's
                         # arcs never drove this car's tightest cell far enough to measure it.
LOCK_EVIDENCE = 12       # samples in a cell before its measurement replaces the model's
RADIUS_FLOOR_RATIO = 0.3
RADIUS_CEILING_RATIO = 10.0

# -- starts -----------------------------------------------------------------------
START_EVIDENCE = 4       # starts before the lunge and launch time are published
