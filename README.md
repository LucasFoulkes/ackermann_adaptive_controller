# Adaptive Ackermann controller

Turns `/cmd_vel` (forward speed, yaw rate) into normalized steering and throttle
commands for the Pico, and learns the vehicle while it drives. There is no
calibration routine: a fresh car drives on two priors (`prior_a0`, `prior_b0`)
and the model takes over as ordinary driving provides evidence.

## Nodes

- `ackermann_adaptive_controller`: turns velocity commands into actuator commands and learns the vehicle; `/cmd_vel` + `/odom` + `/actuators/state` → `/actuators/steering/command`, `/actuators/throttle/command`, `~/capability`, `~/debug`, `/diagnostics`; keeps its profile in `state_file`.
- `nav2_capability_bridge`: tells Nav2 what the car can do; `/ackermann_adaptive_controller/capability` → Nav2 parameters (turning limits per direction and side, creep-speed and stuck-time floors).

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
  on change: `min_turning_radius` per travel direction and side and the
  worst of them, `turning_confirmed`,
  `creep_speed` capped at the operating speed, `launch_time` = learned launch
  plus half the response delay; 0 = unknown); `~/debug`
  (`Float64MultiArray`, one row per odometry tick, field names in
  `layout.dim[0].label`); `/diagnostics`.
- Services: `~/set_active` (`SetBool`), `~/reset` (`Trigger`: forget the model,
  clear faults, go passive). The standalone node starts passive; the robot
  launch sets `start_active: true` (nothing moves without a motion request).

### nav2_capability_bridge

Every `radius_push_period` it filters the four turning radii
(`radius_filter_alpha`) and, for a side that moved by `radius_rel_change` or
`radius_abs_change`:
- the follower gets that side's physical radius,
  `<controller_radius_param>_{forward,reverse}_{left,right}`;
- the planner (Nav2's State Lattice) gets a new lattice file
  (`nav2_lattice.py`) whose left and right arcs are those radii times
  `radius_push_margin`, written next to the file it was launched with and set
  as `planner_lattice_param`. The planner reverses by driving the opposite
  heading's forward arcs backwards, so a left-curving arc in reverse is
  steered right: each lattice side is the wider of the two cells that drive it.

A side not yet driven at lock is the steering model's prediction, so Nav2's
YAML has no fixed radius. The robot launch seeds both from the saved model
(`capability_bootstrap.turning_limits`). With `publish_surface_limits` it
raises `approach_speed_param` / `regulated_min_speed_param` to the creep speed
and `stuck_allowance_param` to two launch times, kept inside 0.8 of
`movement_allowance_param`; Nav2's configured values, read back once, are
floors. Every value is acknowledged, retried, and read back every 30 s.
`radius_push_margin` must equal the controller's (it also sizes the
controller's launch steering wait).

## What it learns

Everything learned follows one rule, the way a driver learns a car: learn
until the estimate is confident and its predictions hold up, then leave it
alone and only check it; learn again when it keeps being wrong -- a run of
misses, not one odd observation (`belief.py`: a CUSUM of squared normalized
errors, `SURPRISE_*`). Each change is logged by the node ("hold curve
(forward): settled ...", "... kept missing; learning again ...") and the
state is on `/diagnostics` and in the profile, so a restart does not reopen
what was settled.

- Steering: curvature = a0[cell] * steer + a1 + a2 * steer * v^2, one gain per
  travel direction x steering side, by RLS on the steering command one
  `lat_delay` ago. Control inverts a *published* copy that the training fit
  replaces only after predicting later driving better in every cell it would
  change, and changing some cell's curvature by `PROMOTE_MEANINGFUL`: the
  training fit keeps learning in the background, the model in use stays put. The servo's sign is established from the first 20 hard-steering
  samples. A per-cell curvature trim absorbs what the model misses.
- Full lock, per cell: each sample steered past `LOCK_QS` with the steering
  held still (`STEER_STEADY`) measures |curvature| / |steer|; a cell's limit
  is the median of its samples. A confirmed cell settles; a run of hard turns
  that disagree restarts it from what they measured.
  A cell not yet driven hard uses the model's full-lock prediction,
  undiminished. Each turn is held to its own cell's limit, so every cell gets
  driven to lock and measured; a cell the model over-promises saturates the
  steering, which is the measurement.
- Throttle, per travel direction: the wire that holds a speed,
  |wire| = w0 + w1 |v| + kg * climb, by RLS on windows with no net
  acceleration (speed ends where it started, the wire pushing the way the car
  moves throughout, shifted by the actuator lag): an energy balance, with no
  acceleration differenced and no delay to identify. Priors come from that
  direction's own breakaway. A PI loop (`kp_v`, `ki_v`) corrects around it.
  A curve settles once it knows the hold wire at `v_op` to `HOLD_CONFIDENT`
  (its confidence is saved); settled windows only check it. Once b is known the
  steady-window fit stops (w1 and kg keep what it learned) and the
  ground term w0 is the ground's, a scalar Kalman estimate: every short
  stretch of rolling with the wire pushing (as long as the odometry noise
  needs to read it to `GROUND_READ`: ~0.25 s on a floor, most of a second on
  grass) says the wire that would have held its speed, wire - acceleration / b
  - w1|v|. A reading within what the estimate expected moves it by little;
  two in a row that miss the same way by more than `GROUND_SURPRISE` of what
  it expected are new ground, taken at once (one odd reading -- a bump, an
  odometry glitch -- is not), and the other travel direction moves by the
  same factor. What the car expected to happen did not: adapt. Up on grass,
  back down on the floor, a stop under push included. No hill term there: the
  odometry's pitch drifted 15 deg on grass (the accelerometer said level), and
  a hill is ground that takes more. The ground changing is logged ("ground
  (forward): rolling takes 0.20 -> 0.39 wire").
- Starts: the median wire that broke the car free from rest, per direction
  (the last few starts follow the current surface). A start begins at
  `DEADBAND_TRUST` of it, never under what the ground takes to keep rolling
  (w0), and ramps until the car moves. Motion is the speed the odometry can
  vouch for: the sample on a quiet floor; on grass, where the body rocks on
  its tyres under throttle (+-0.1 m/s sample to sample, wheels still), the
  mean over as long as the last second's noise needs (`MOTION_*`). A car at
  rest pushed one way that seems to move the other is rocking: it brakes for
  a wrong way only when the motion latch has it rolling that way. The lunge after
  breakaway and the time to get moving are the surface capability published
  on `~/capability`.
- Grade: the climb term uses the gravity-leveled odometry pitch, so a hill is
  carried by kg and never learned as the floor.

- Response (`dynamics.py`): how late the steering and the throttle act, and
  the acceleration per wire b (per travel direction). Every candidate delay
  (0-0.8 s) is scored on a rolling record of driving -- steering: one line
  per cell from the command that long ago to the curvature; throttle: over
  short windows, dv = b * integral(wire) - b*w0 * T - b*w1 * integral(|v|)
  - gravity, so b does not lean on the hold curve being learned already.
  The delay in use changes only when another explains the record
  `DELAY_CLEARLY` better; b is taken once the record is sure of it, then
  settled like the rest (a run of misses restarts its record). A new
  steering delay re-opens the steering fit (its samples were aligned to the
  old one).
- Stopping (`dynamics.py`), per direction: the deceleration from the wire
  being cut (coasting) or turned against the motion (braking) to rest,
  the median of recent stops, settled like the rest. A reversal coasts when
  that gets the car moving the other way sooner -- the ESC sits at neutral
  while it coasts, so the neutral pause runs meanwhile; after braking it only
  starts at rest -- and brakes otherwise (downhill, slippery). It brakes
  until both are known.
- Speed loop gains: from b and the loop's dead time (throttle lag, measured
  odometry age, the feedback filter), SIMC for an integrating plant with a
  closed-loop time `SIMC_TC` dead times; the policy's `kp_v`/`ki_v` until b
  is known.

The actuator time constants (`tau_s`, `tau_d`) and the start timings are
fixed (profile or parameters).

## Safety behaviour

Direction changes come to rest (coasting or braking, whichever gets the car
going the other way sooner), with the wire at neutral for `NEUTRAL_DWELL`
before the new leg. From rest the throttle waits until the steering has turned.
"Stalled" (motion wanted, none for `STALL_TIME`) is reported. An odometry gap
stops output. Measured speed over `OVERSPEED_RATIO` x the request +
`OVERSPEED_MARGIN_FRAC` x `v_op` in the requested direction takes propulsion
off (a braking wire stays) until it is back under, whatever the model says;
trips are counted in `/diagnostics` (`overspeed_trips`) and flagged in
`~/debug` (`overspeed`).

## Profile

`state_file` (`~/.ros/ackermann_adaptive_controller.yaml`) is written atomically
every `save_period` s and at shutdown, never while the steering model is
implausible (a dead servo must not become permanent). Version 5: the steering
model and its trims, the full-lock samples per cell (`turning`), the hold
curve per direction (`throttle`), breakaways (`deadband`), lunges, launch
times and `v_op`. Versions 1-4 load their measured parts; a version-5 file
without `turning` has none measured yet.

## Code

- `node.py`, `nav2_capability_bridge.py`: the two nodes, all ROS I/O.
  `core.py`: sensing, learning, control law, profile. `nav2_capability.py`:
  the Nav2 parameter pushing.
- `policy.py`: ROS-exposed `Policy` (priors, delays, actuator constants, slew,
  launch limits, radius margin) and the module constants.
- `identification.py` (RLS), `belief.py` (learn, settle, learn again),
  `dynamics.py` (response delays, acceleration per wire), `response.py`
  (model snapshot, full-lock limits, dead band), `nav2_lattice.py` (State Lattice primitives with a left
  and a right radius), `motion.py` (3D pose -> speed, yaw rate), `input_health.py`,
  `delivery.py`, `capability_bootstrap.py`, `math_utils.py`.

Tests (`test/`) drive the core against `plant.py`, a numerical vehicle with
actuator lag, dead band, static and kinetic friction and grade;
`test_profile.py` loads a copy of the robot's real profile. They are evidence,
not proof of behaviour on the robot.
