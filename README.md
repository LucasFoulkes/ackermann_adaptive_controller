# ackermann_adaptive_controller

A speed and a turn asked, steering and throttle out, for a small car with one motor, one steering servo and
no wheel sensor: all it knows of its own motion is an odometry's pose. It learns the car while it drives,
whoever drives.

Branch `one-relation` (2026-12-05). The branch `human-starts` is the controller before it (a learned steering
curve, a predictor across the delay); the old Nav2 launches expect that one.

## What it does

```
/cmd_vel (Twist: speed ahead, yaw rate) ─┐
/odom (Odometry: the rear axle) ─────────┼─> controller ─> /actuators/steering/command  (Float32, -1..1, left +)
/hand/steering, /hand/throttle (raw) ────┘               ─> /actuators/throttle/command  (Float32, -1..1)
                                                          ─> ~/debug, ~/capability
```

One step for every pose of the odometry. Nothing is repeated in between: the Pico stops the car when no
command comes for 0.5 s, and so it does when this node dies.

The car is a few numbers, per direction of travel:

| number | what it is |
|---|---|
| resistance | the throttle that just keeps the car rolling, now: floor, grass, slope, battery, all in one |
| rise | what each m/s takes on top of that [throttle per m/s]: each throttle has its speed |
| response | how strongly the car answers the throttle [m/s² for all of it] |
| extra | what a start takes over the resistance |
| straight | the turn at steering zero [1/m] |
| left, right | the turn for all the steering to each side [1/m], as a straight line through all of it |
| end left, end right | the turn the car was seen to do with the steering at its end [1/m]: less than the line says, the steering flattens toward its ends |

- **The command** is the model read backwards: throttle = what holds the speed the car has (resistance +
  rise × speed) + what closes the gap to the asked speed
  in `close_in` seconds; steering = what the turn line gives for the asked turn.
- **The correction**: the resistance follows what the speed does (an observer: the integral of a PI loop, as a
  number that means something); a slow trim on the steering follows the turn the car does. Neither moves
  while its actuator is at its end.
- **The learning**: response, rise, extra and the turn line, from the same misses, each by how much the
  driving says about it (the response where the throttle changes the speed, the rise where a speed is held),
  each inside bounds (`LIMITS` in `controller.py`).
- **A start** is its own rule: up to what a start takes, then in steps, each waited out; once the car moves,
  straight to the rolling value. A car that was held and comes free is not sent off; ground that takes more is
  learned from the car standing again; faster than asked under a push: throttle off.
- **Bad data**: odometry that cannot be true, poses that came late, a car carried or coasting: driven on
  where that is safe, never learned from.

Commands on `/hand/...` go on to the actuators untouched (this node is the one sender to them); for 0.5 s
after the last of them the controller sends nothing of its own, and learns from the person's driving.

`~/capability` says how tightly the car turns (four circles: forward and backing, left and right), at the
start and again each time the car comes to rest: the ends it has seen, and the line's word for an end not yet
driven. Whoever plans paths for the car listens to it (`nav2_capability_bridge`, lukuma's `drive_to`).

What it learned of the car is kept in `~/.ros/drive_model.yaml` (saved each time the car comes to rest, and at shutdown). The resistance
is not kept: it is the ground of the day, and the first start finds it.

## Files

| file | what |
|---|---|
| `controller.py` | the controller itself; no ROS, no I/O; its docstring is the design |
| `node.py` | the ROS node around it |
| `motion.py` | speed and yaw rate from two poses |
| `input_health.py` | is a message odometry at all (frames, age, numbers) |
| `test/test_controller.py` | each rule with poses the test dictates (no simulated car) |
| `nav2_*.py`, `capability_bootstrap.py`, `plant.py` | from the controller before: the Nav2 side, and a simulated car no test uses now |

## Settings

`Settings` in `controller.py`, all ROS parameters of the node. The ones worth knowing:

| parameter | default | |
|---|---|---|
| `max_throttle` | 0.6 | the most throttle it gives |
| `close_in` | 0.4 s | a speed gap is closed in about this |
| `delay`, `steer_delay` | 0.14, 0.21 s | a command to its effect in the odometry (measured 2026-11-22) |
| `throttle_rate` | 2.0 /s | the Pico's own ramp: the two are to be the same |
| `state_file` | `~/.ros/drive_model.yaml` | |

## Not in it yet

The turn getting wider with speed on loose ground, and turning taking more throttle: both need driving that
shows them, and are in the resistance and the trim meanwhile. Braking: the throttle only goes to zero.

## Tests

```
python3 -m pytest -q
```
