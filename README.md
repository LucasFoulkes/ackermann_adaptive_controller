# Adaptive Ackermann controller

Turns `/cmd_vel` (forward speed, yaw rate) into normalized steering and throttle
commands for the Pico, and learns the vehicle while it drives. There is no
calibration routine: a fresh car drives on two priors (`prior_a0`, `prior_b0`)
and the model takes over as ordinary driving provides evidence.

## Nodes

- `ackermann_adaptive_controller`: turns velocity commands into actuator commands and learns the vehicle; `/cmd_vel` + `/odom` + `/actuators/state` → `/actuators/steering/command`, `/actuators/throttle/command`, `~/capability`, `~/debug`, `/diagnostics`; keeps its profile in `state_file`.
- `nav2_capability_bridge`: tells Nav2 what the car can do; `/ackermann_adaptive_controller/capability` → Nav2 parameters (turning radius, creep-speed and stuck-time floors).

### ackermann_adaptive_controller

- `odom_topic` (`nav_msgs/Odometry`, `/odom` on the robot): 3D pose in `odom`,
  child `base_link`. Age, frames, orientation and stamp progression are checked.
  Control runs on each sample. The `odom` frame is gravity-aligned (REP-105),
  so the orientation also gives the road grade: gravity's acceleration along
  the track is g sin(pitch) = -g * (body x axis)_z (REP-103: positive pitch
  is nose down, pushing the car forward), lightly low-passed.
- `cmd_vel_topic` (`Twist`, or `TwistStamped` with `use_stamped_cmd_vel`): stale
  (`cmd_vel_timeout`) or non-finite commands stop output.
- `/actuators/state` (`ackermann_interfaces/ActuatorState`): commands the Pico
  driver wrote to the serial link. These, not the controller's own outputs, are
  what the model learns from. Missing or disconnected delivery stops actuation
  and suspends learning.
- Out: the two actuator commands (`Float32`, republished at 50 Hz);
  `~/capability` (`ackermann_interfaces/VehicleCapability`, latched, 1 Hz and
  on change: worse-side `min_turning_radius`, `turning_confirmed`,
  `creep_speed` capped at the operating speed, `launch_time` = learned launch
  plus half the response delay; 0 = unknown); `~/debug`
  (`Float64MultiArray`, one row per odometry tick, field names in
  `layout.dim[0].label`); `/diagnostics`.
- Services: `~/set_active` (`SetBool`), `~/reset` (`Trigger`: forget the model,
  clear faults, go passive). The standalone node starts passive; the robot
  launch sets `start_active: true` (nothing moves without a motion request).

### nav2_capability_bridge

Pushes the radius, filtered by `radius_filter_alpha` every
`radius_push_period`, to the follower (`controller_server` /
`controller_radius_param`) and times `radius_push_margin` to the planner
(`planner_server` / `planner_radius_param`), when it moved by
`radius_rel_change` or `radius_abs_change`. Until the envelope is confirmed
the radius is the model's extrapolation derated to 0.6 of its curvature, i.e.
larger and conservative; Nav2's YAML has no fixed radius. The robot launch
seeds Nav2 with the same value via `capability_bootstrap.turning_limits`.
With `publish_surface_limits` it raises `approach_speed_param` /
`regulated_min_speed_param` to the creep speed and `stuck_allowance_param` to
two launch times, kept inside 0.8 of `movement_allowance_param`; Nav2's
configured values, read back once, are floors. Every value is acknowledged,
retried, and read back every 30 s. `radius_push_margin` must equal the
controller's (it also sizes the controller's launch steering wait).

## What it learns

- Steering: curvature = a0[cell] * steer + a1 + a2 * steer * v^2, one gain per
  travel direction x steering side, by RLS on the steering command one
  `lat_delay` ago. Control inverts a *published* copy that the training fit
  replaces only after predicting later driving better in every cell it would
  change. The servo's sign is established from the first 20 hard-steering
  samples. A per-cell curvature trim absorbs what the model misses.
- Turning envelope: the ratio of achieved to predicted curvature near full
  lock, per direction and side, accepted only from three separate turns that
  agree with the published model (ratio 0.75-1.25) and with each other.
- Throttle: vdot - g_along = g * wire + c + b2 * v|v| with its own gain g
  and offset c per travel direction, on the wire one throttle delay ago put
  through the same filter as vdot. Forward is an RLS fit of settled forward
  driving. Reverse is a Bayesian fit of reverse driving on a prior that is
  forward's mirror image (g, -c), `REV_PRIOR_SPREAD` of forward's size wide:
  with no reverse evidence it is the mirror, every clean moving reverse
  sample (moving, not blocked, the wire pushing the way the car moves and
  out of the dead band, launches and lunges included) moves it, and the
  prior fades as evidence grows. Samples come from moving segments whose
  filters restart at each segment's start, so the stuck phase never leaks
  in and a short burst counts for what it holds. Fed forward once forward
  has seen enough varied driving and is physically a car; until then PI
  trim carries the cruise.
- Throttle delay: each of `DELAY_CANDIDATES` (0.05-0.6 s) keeps its own
  per-direction fit of the same samples and is scored by the predictive
  density of each sample before its fit sees it, on the residual level
  actually seen; the delay in use is the best score plus a Gaussian prior
  (`DELAY_PRIOR_SD`) around the profile's delay, replaced only when another
  candidate is one nat more probable. Reverse's fit is the chosen
  candidate's. The loop gains, settling windows and forward's regressor
  follow the chosen delay.
- Caution limits overshoot, not effort. The feedforward is the fit's
  prediction (reverse: the posterior mean): under it a car stalls, and the
  next start lunges. A start begins under the wire's `FF_CAUTION_Z` sigma
  lower quantile and rides up (reverse rides up slower by the upper quantile
  of its gain); the ride stops at the first motion. There the loop takes
  over from the model, which already holds that motion; a model wire above
  the breakaway one is approached over a loop dead time stretched by the
  gain's uncertainty, and a wire below it is used at once (static friction
  exceeds rolling friction: the breakaway wire only bounds the need).
- Starts: the wire that broke the car free (slow starts measure it, fast
  starts bound it) sets the launch floor; the last few starts follow the
  current surface. The lunge after breakaway and the time to get moving are the
  surface capability published on `~/capability`.
- Grade: gravity along the track (from the odometry pitch) is fed forward (g_along / b0) and
  removed from everything learned, so a hill is never learned as bias,
  friction, a harder surface or an odometry glitch.

The steering delay and the actuator time constants are fixed (profile or
parameters); loop gains follow from them and the learned throttle delay.

## Safety behaviour

Direction changes brake to rest and wait out the response delay before the new
leg. From rest the throttle waits until the steering has turned. A car stuck at
full launch effort is "blocked": output stops, then retries. A physically
impossible odometry jump holds the last cruise effort; one second of them stops
propulsion until the stream is sane again. An odometry gap stops output.
Measured speed over 1.3 x the request + 0.25 x `v_op` in the requested
direction takes propulsion off (a braking wire stays) until it is back under,
whatever the model says; trips are counted in `/diagnostics`
(`overspeed_trips`) and flagged in `~/debug` (`overspeed`).

## Profile

`state_file` (`~/.ros/ackermann_adaptive_controller.yaml`) is written atomically
every `save_period` s and at shutdown, never while the steering model is
implausible (a dead servo must not become permanent). It is written in the
version-4 layout, so the previous controller can still load it after a
rollback: `longitudinal` holds forward exactly and reverse as the offset with
which forward's gain holds reverse's cruise wire at `v_op`, and `n_lon_dir`
counts forward and reverse samples (the previous controller mirrors reverse
below 40). `reverse_evidence` is reverse's information matrix and vector at
the delay in use; `lon_delay` is the learned throttle delay (the next
start's prior) and `delay_bank` every candidate's evidence and score. Files
without `delay_bank` start the candidates afresh around their `lon_delay`,
their reverse evidence kept at that delay; files without reverse evidence
(or with a damaged one) reverse on the prior. Files from
versions 1-4 load: old layouts are expanded, unvalidated
envelope evidence is dropped, and a version-4 throttle training fit is adopted
if it matches that file's measured cruise wire.

## Code

- `node.py`, `nav2_capability_bridge.py`: the two nodes, all ROS I/O.
  `core.py`: sensing, learning, control law, profile. `nav2_capability.py`:
  the Nav2 parameter pushing.
- `policy.py`: ROS-exposed `Policy` (priors, delays, actuator constants, slew,
  launch limits, radius margin) and the module constants.
- `identification.py` (RLS), `response.py` (model snapshot, envelope, dead
  band), `motion.py` (3D pose -> speed, yaw rate), `input_health.py`,
  `delivery.py`, `capability_bootstrap.py`, `math_utils.py`.

Tests (`test/`) drive the core against `plant.py`, a numerical vehicle with
actuator lag, dead band, static and kinetic friction and grade;
`test_profile.py` loads a copy of the robot's real profile. They are evidence,
not proof of behaviour on the robot.
