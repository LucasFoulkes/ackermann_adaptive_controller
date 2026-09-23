# Adaptive Ackermann controller

Turns `/cmd_vel` (forward speed, yaw rate) into normalized steering and throttle
commands for the Pico, and learns the vehicle while it drives. There is no
calibration routine: a fresh car drives on two priors (`prior_a0`, `prior_b0`)
and the model takes over as ordinary driving provides evidence.

## Nodes

- `ackermann_adaptive_controller`: turns velocity commands into actuator commands and learns the vehicle; `/cmd_vel` + `/odom` + `/grade` + `/actuators/state` (+ `/joy` e-stop) → `/actuators/steering/command`, `/actuators/throttle/command`, `~/capability`, `~/debug`, `~/stalled`, `/diagnostics`; keeps its profile in `state_file`.
- `grade_estimator`: works out the road grade; `/odom` + accelerometer (`accel_topic`, TF accel frame → `base_frame`) → `/grade`, `/diagnostics`.
- `nav2_capability_bridge`: tells Nav2 what the car can do; `/ackermann_adaptive_controller/capability` → Nav2 parameters (turning radius, creep-speed and stuck-time floors).

### ackermann_adaptive_controller

- `odom_topic` (`nav_msgs/Odometry`, `/odom` on the robot): 3D pose in `odom`,
  child `base_link`. Age, frames, orientation and stamp progression are checked.
  Control runs on each sample, paired with the `/grade` of the same stamp (it
  waits up to 30 ms for it).
- `/grade` (`geometry_msgs/Vector3Stamped`): `x` = gravity's acceleration along
  the track in m/s^2, positive pushes the car forward; the stamp is the
  odometry stamp it applies to. More than 0.5 s behind the odometry it is
  unknown: control assumes flat ground, and nothing is learned about the
  throttle, the breakaway or the surface until it has been back for a
  settling window.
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
  `layout.dim[0].label`); `~/stalled` (latched `Bool`); `/diagnostics`.
- Services: `~/set_active` (`SetBool`), `~/reset` (`Trigger`: forget the model,
  clear faults, go passive). The standalone node starts passive; the robot
  launch sets `start_active: true` (nothing moves without a motion request).

### grade_estimator

g_along = g sin(pitch) (REP-103: positive pitch is nose down, so g_along =
-g * (body x axis)_z). With the accelerometer live and calibrated it is
LP(vdot_odom) - LP(f_x) with a 1 s low-pass, plus the odometry attitude's fast
part; otherwise it is the odometry pitch. The accelerometer's scale (seen
wrong by 2x for a whole session) is calibrated every session from its norm at
rest, and refused if that norm is not steady. "At rest" comes from odometry
alone: speed under 0.02 m/s for 1 s. The node cannot see the throttle, so a
car straining against stiction counts as at rest too (its norm still reads g;
vibration is what the steadiness check refuses), and the first second of each
stop is lost. Each odometry sample waits up to 30 ms for the accelerometer to
reach its stamp. Parameters: `odom_topic`, `accel_topic` (empty: odometry
pitch only), `base_frame`.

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
- Throttle: vdot - g_along = b0 * wire + b1 + b2 * v|v| + b3 * sgn(v), by RLS on
  the wire one `lon_delay` ago put through the same filter as vdot. It is fed
  forward once it has seen enough varied driving, is physically a car, and has
  seen the direction being driven; until then PI trim carries the cruise.
- Starts: the wire that broke the car free (slow starts measure it, fast
  starts bound it) sets the launch floor; the last few starts follow the
  current surface. The lunge after breakaway and the time to get moving are the
  surface capability published on `~/capability`.
- Grade: gravity along the track (`/grade`) is fed forward (g_along / b0) and
  removed from everything learned, so a hill is never learned as bias,
  friction, a harder surface or an odometry glitch.

Delays and actuator time constants are fixed (profile or parameters); loop gains
follow from them.

## Safety behaviour

Direction changes brake to rest and wait out the response delay before the new
leg. From rest the throttle waits until the steering has turned. A car stuck at
full launch effort is "blocked": output stops, then retries. A physically
impossible odometry jump holds the last cruise effort; one second of them stops
propulsion until the stream is sane again. An odometry gap stops output.

## Profile

`state_file` (`~/.ros/ackermann_adaptive_controller.yaml`) is written atomically
every `save_period` s and at shutdown, never while the steering model is
implausible (a dead servo must not become permanent). It is written in the
version-4 layout, so the previous controller can still load it after a
rollback. Files from versions 1-4 load: old layouts are expanded, unvalidated
envelope evidence is dropped, and a version-4 throttle training fit is adopted
if it matches that file's measured cruise wire.

## Code

- `node.py`, `grade_estimator.py`, `nav2_capability_bridge.py`: the three
  nodes, all ROS I/O. `core.py`: sensing, learning, control law, profile.
  `grade.py`: the grade math. `nav2_capability.py`: the Nav2 parameter pushing.
- `policy.py`: ROS-exposed `Policy` (priors, delays, actuator constants, slew,
  launch limits, radius margin) and the module constants.
- `identification.py` (RLS), `response.py` (model snapshot, envelope, dead
  band), `motion.py` (3D pose -> speed, yaw rate), `input_health.py`,
  `delivery.py`, `capability_bootstrap.py`, `math_utils.py`.

Tests (`test/`) drive the core, fed by a `GradeEstimator`, against `plant.py`,
a numerical vehicle with actuator lag, dead band, static and kinetic friction,
grade and an accelerometer; `test_grade.py` covers the grade math alone;
`test_profile.py` loads a copy of the robot's real profile. They are evidence,
not proof of behaviour on the robot.
