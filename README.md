# Adaptive Ackermann controller

Turns `/cmd_vel` (forward speed, yaw rate) into normalized steering and throttle
commands for the Pico, and learns the vehicle while it drives. There is no
calibration routine: a fresh car drives on priors (`prior_a0` for steering;
`GROUND_PRIOR`, `B_PRIOR`, `K_PRIOR` for the throttle) and the model takes over
as ordinary driving provides evidence.

## Nodes

- `ackermann_adaptive_controller`: turns velocity commands into actuator commands and learns the vehicle; `/cmd_vel` + `/odom` + `/actuators/state` → `/actuators/steering/command`, `/actuators/throttle/command`, `~/capability`, `~/debug`, `/diagnostics`; keeps its profile in `state_file`.
- `nav2_capability_bridge`: tells Nav2 what the car can do; `/ackermann_adaptive_controller/capability` → Nav2 parameters (turning limits per direction and side, creep-speed and stuck-time floors).

### ackermann_adaptive_controller

- `odom_topic` (`nav_msgs/Odometry`, default `/odom`): 3D pose in `odom`,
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
- Out: the two actuator commands (`Float32`, published after each odometry step and
  republished at 10 Hz);
  `~/capability` (`ackermann_interfaces/VehicleCapability`, latched, 1 Hz and
  on change: `min_turning_radius` per travel direction and side and the
  worst of them, `turning_confirmed`,
  `creep_speed` capped at the operating speed, `launch_time` = the median
  time from a request at rest to the wheels turning plus half of
  `lon_delay` + `tau_d`; 0 = unknown); `~/debug`
  (`Float64MultiArray`, one row per odometry tick, field names in
  `layout.dim[0].label`); `/diagnostics`.
- Services: `~/set_active` (`SetBool`), `~/reset` (`Trigger`: forget the model,
  clear faults, go passive; the profile is moved aside first). The standalone node starts passive; the robot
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

The steering learns the way a driver learns a car: until its estimates are
confident and hold up, then it only checks them, and learns again when they
keep being wrong -- a run of misses, not one odd observation (`belief.py`: a
CUSUM of squared normalized errors, `SURPRISE_*`). The throttle drives on a
running guess of the car, the way a driver predicts what the trigger will do
and corrects on what they see. Each change is logged by the node and the
state is on `/diagnostics` and in the profile.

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
- Throttle: the guess. Per travel direction, while rolling under a push,
  dv/dt = b * (u(t - delay) - g - w1*|v|); coasting and braking decelerate as
  Stopping measured; from rest the car stays put until the push reaches
  k * g. A Kalman filter keeps the speed and the ground g from every odometry
  sample (the readings' real noise judged from the filter's own misses);
  `GROUND_SURPRISE_N` misses in a row the same way beyond `GROUND_SURPRISE`
  sd are new ground, set from the last `GROUND_SET_WINDOW` of pushed driving
  as a whole, whichever way. g stays within `GROUND_MIN`..`GROUND_MAX`. No
  hill term: the odometry's pitch drifted 15 deg on grass, and a hill is
  ground that takes more.
- Delay and acceleration per wire b: every candidate delay (0-0.8 s), and b
  times each of `B_STEPS`, predict every sample too; the one in use changes
  when another predicts the speed `DELAY_CLEARLY` better on a rolling record.
  b starts at `B_PRIOR`, high on purpose.
- Control: throttle = g + w1*|v_ref| + (v_ref - predicted speed) /
  (`B_MARGIN` * b * `PRED_T`), the predicted speed being the guess run
  forward over the wire already sent to when this command lands (a Smith
  predictor). A start pushes (1 + `START_MARGIN`) * k * g at once -- while
  unsure of the ground (after a restart) from lower, reaching it over
  `START_APPROACH` -- and searches upward (`START_SEARCH`, at most
  `START_SEARCH_MAX` x that) only if the car has not moved; still stuck
  under a push raises that start's target past it. Once it moves past what
  it pushed without moving, the ground is raised to that push / k (new
  ground), and taken back if the launch then runs away (it was held, not the
  ground). Motion is the distance moved the pushed way since the push came on
  (`START_MOVE_MIN` or more where the odometry is noisy), past the gate on
  two samples and still going, steadier than a differenced speed on grass;
  the first sample that shows it caps the start at the believed breakaway.
  The push at which it moved teaches k (one start moves it 10% at most; on
  the level only, and on a loaded ground once rolling has measured it); a
  start that moved at once lowers it a little.
- Surface capability: the lunge after breakaway and the time to get moving
  are published on `~/capability`.
- Stopping (`dynamics.py`), per direction: the deceleration from the wire
  being cut (coasting) or turned against the motion (braking) to rest,
  the median of recent stops, settled like the rest. A reversal coasts when
  that gets the car moving the other way sooner -- the wire is at zero
  while it coasts, so the neutral pause runs meanwhile (on this H-bridge zero
  is itself a brake; Stopping measures what it does); after braking it only
  starts at rest -- and brakes otherwise (downhill, slippery). It brakes
  until both are known.
The actuator time constants (`tau_s`, `tau_d`) are fixed (profile or parameters).

## Safety behaviour

Direction changes come to rest (coasting or braking, whichever gets the car
going the other way sooner), with the wire at zero for `NEUTRAL_DWELL`
before the new leg (no plug reversal: on the BTS7960 that is a current spike).
From rest the throttle waits until the steering has turned.
"Stalled" (motion wanted, none for `STALL_TIME`) is reported. A start never
sits on its ceiling: after `STALL_BACKOFF_T` there it lets off for
`STALL_REST_T` and tries again from below, and after `START_GIVE_UP` such
starts the same way (lifted, wedged, no drive) it gives up -- mode `stuck`, no
propulsion, a warning -- until asked to stop or to go the other way. An
odometry gap stops output, and a start it interrupted begins again from below.
A ROS clock that goes back stops output until it has run forward for
`CLOCK_RECOVER_T` (`input_health.py`); the learner then restarts on the new
time, keeping what it learned. Measured speed over `OVERSPEED_RATIO` x the request +
`OVERSPEED_MARGIN_FRAC` x `v_op` in the requested direction takes propulsion
off (a braking wire stays) until it is back under, whatever the model says;
trips are counted in `/diagnostics` (`overspeed_trips`) and flagged in
`~/debug` (`overspeed`).

## Profile

`state_file` (`~/.ros/ackermann_adaptive_controller.yaml`) is written atomically
(synced) every `save_period` s and at shutdown, after the stop. Only what the
next start would load is saved: the save check is the load (`load_state`) --
steering model alive and sign-consistent (a dead servo must not become
permanent), ground, drag, b and breakaway ratio within their bounds. A profile
that does not load is moved to `<state_file>.rejected-<UTC time>`, and at
`~/reset` to `<state_file>.reset-<UTC time>`, before anything is saved over
it. Version 6: the steering
model and its trims, the full-lock samples per cell (`turning`), per
direction the `ground`, `drag`, `accel_per_wire` and `breakaway_ratio`, the
`throttle_delay`, lunges, launch times and `v_op`. Version 5 (hold curves and
an acceleration fit) loads as ground, drag and b; versions 1-4 load their
measured parts; a file without `turning` has none measured yet.

The `ground` kept is the flat one, not the live one: the live ground carries
hills (there is no gravity term), obstacles pushed against and the misses of
stops, which the car needs to climb and keep going, but which made the next
session's starts on the flat lunge. Kept is the median of the last
`FLAT_RECORD` samples of pushed rolling on the level (no grade over
`SLOPE_SKIP` for `FLAT_SETTLE_T`), each held back `EVIDENCE_HOLD_T` and
dropped if the car then came to rest under the push; with fewer than
`FLAT_MIN`, what was loaded. Coming to rest under a push also takes the live
ground back to what it was before the car slowed.

## Code

- `node.py`, `nav2_capability_bridge.py`: the two nodes, all ROS I/O.
  `core.py`: sensing, learning, control law, profile. `nav2_capability.py`:
  the Nav2 parameter pushing.
- `policy.py`: ROS-exposed `Policy` (priors, delays, actuator constants, slew,
  launch limits, radius margin) and the module constants.
- `identification.py` (RLS), `belief.py` (learn, settle, learn again),
  `dynamics.py` (steering delay, stopping), `response.py`
  (model snapshot, full-lock limits), `nav2_lattice.py` (State Lattice primitives with a left
  and a right radius), `motion.py` (3D pose -> speed, yaw rate), `input_health.py`,
  `delivery.py`, `capability_bootstrap.py`, `math_utils.py`.

Tests (`test/`) drive the core against `plant.py`, a numerical vehicle with
actuator lag, dead band, static and kinetic friction and grade;
`test_profile.py` loads a copy of the robot's real profile. They are evidence,
not proof of behaviour on the robot.
