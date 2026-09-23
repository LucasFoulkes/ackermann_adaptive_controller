# Adaptive Ackermann controller

Turns `/cmd_vel` (forward speed, yaw rate) into normalized steering and throttle
commands for the Pico, and learns the vehicle while it drives. There is no
calibration routine: a fresh car drives on two priors (`prior_a0`, `prior_b0`)
and the model takes over as ordinary driving provides evidence.

## Interfaces

In:
- `odom_topic` (`nav_msgs/Odometry`, `/odom` on the robot): 3D pose in `odom`,
  child `base_link`. Age, frames, orientation and stamp progression are checked.
- `cmd_vel_topic` (`Twist`, or `TwistStamped` with `use_stamped_cmd_vel`): stale
  (`cmd_vel_timeout`) or non-finite commands stop output.
- `/actuators/state` (`ackermann_interfaces/ActuatorState`): commands the Pico
  driver wrote to the serial link. These, not the controller's own outputs, are
  what the model learns from. Missing or disconnected delivery stops actuation
  and suspends learning.
- `accel_topic` (`sensor_msgs/Imu`, default `/camera/camera/accel/sample`; empty
  disables): accelerometer, used only for the road grade.
- `/joy` e-stop button (`estop_button`, -1 disables).

Out:
- `/actuators/steering/command`, `/actuators/throttle/command` (`Float32`),
  republished at 50 Hz; control runs on each odometry sample.
- `~/debug` (`Float64MultiArray`): one row per odometry tick for `ros2 bag`
  (field names in `layout.dim[0].label`: speeds, grade, outputs, trims, fit).
- `~/stalled` (latched `Bool`), `~/min_turning_radius` (`Float32`),
  `/diagnostics`.
- Nav2 parameters (below).

Services: `~/set_active` (`SetBool`), `~/reset` (`Trigger`: forget the model,
clear faults, go passive). The standalone node starts passive; the robot launch
sets `start_active: true` (nothing moves without a motion request).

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
  surface capability reported to Nav2.
- Grade: gravity along the track is fed forward (g_along / b0) and removed from
  everything learned, so a hill is never learned as bias, friction, a harder
  surface or an odometry glitch. With the accelerometer live (its scale
  calibrated from its norm while parked) the grade is LP(vdot) - LP(f_x) with a
  1 s low-pass plus the odometry attitude's fast part; otherwise it is the
  odometry pitch. REP-103: positive pitch is nose down, so g_along = g sin(pitch)
  = -g * (body x axis)_z.

Delays and actuator time constants are fixed (profile or parameters); loop gains
follow from them.

## Safety behaviour

Direction changes brake to rest and wait out the response delay before the new
leg. From rest the throttle waits until the steering has turned. A car stuck at
full launch effort is "blocked": output stops, then retries. A physically
impossible odometry jump holds the last cruise effort; one second of them stops
propulsion until the stream is sane again. An odometry gap stops output.

## Nav2

`TurningCapability` pushes the learned radius to the follower
(`controller_radius_param`) and times `radius_push_margin` to the planner
(`planner_radius_param`). Until the envelope is confirmed this is the model's
extrapolation derated to 0.6 of its curvature, i.e. a larger, conservative
radius; Nav2's YAML has no fixed radius. The robot launch seeds Nav2 with the
same value via `capability_bootstrap.turning_limits`. `SurfaceCapability` raises
`FollowPath.min_approach_linear_velocity` / `regulated_linear_scaling_min_speed`
to the learned slowest holdable speed and `progress_checker.stuck_time_allowance`
to two launch times plus the delay; Nav2's configured values are floors. Every
value is acknowledged, retried, and read back every 30 s.

## Profile

`state_file` (`~/.ros/ackermann_adaptive_controller.yaml`) is written atomically
every `save_period` s and at shutdown, never while the steering model is
implausible (a dead servo must not become permanent). It is written in the
version-4 layout, so the previous controller can still load it after a
rollback. Files from versions 1-4 load: old layouts are expanded, unvalidated
envelope evidence is dropped, and a version-4 throttle training fit is adopted
if it matches that file's measured cruise wire.

## Code

- `node.py`: all ROS I/O. `core.py`: sensing, learning, control law, profile.
- `policy.py`: ROS-exposed `Policy` (priors, delays, actuator constants, slew,
  launch limits, radius margin) and the module constants.
- `identification.py` (RLS), `response.py` (model snapshot, envelope, dead
  band), `motion.py` (3D pose -> speed, yaw rate), `imu.py` (accelerometer),
  `input_health.py`, `delivery.py`, `nav2_capability.py`,
  `capability_bootstrap.py`, `math_utils.py`.

Tests (`test/`) drive the core against `plant.py`, a numerical vehicle with
actuator lag, dead band, static and kinetic friction, grade and an accelerometer;
`test_profile.py` loads a copy of the robot's real profile. They are evidence,
not proof of behaviour on the robot.
