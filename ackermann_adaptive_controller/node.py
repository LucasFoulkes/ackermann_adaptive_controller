# Copyright 2026 Lucas Foulkes
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE file or at https://opensource.org/licenses/MIT.

"""The controller on the robot: a speed and a turn asked, steering and throttle out (controller.py).

    in   /cmd_vel (Twist: speed ahead, yaw rate)        what is asked
         /odom (Odometry: the rear axle)                what the car does
         /actuators/state                               is the Pico there
         /hand/steering, /hand/throttle (Float32)       a person's own commands, raw: sent on as they are
    out  /actuators/steering/command, /actuators/throttle/command (Float32, -1..1; steering: left positive)
         ~/debug       one row per pose of the odometry, its field names in the layout (FIELDS)
         ~/capability  the tightest turns the car has (latched: at the start, and again each time the car
                       comes to rest, when there may be something new in it)

One step per pose of the odometry: the pose is learned from, and the command for the request goes out at
once. Nothing is repeated in between: the Pico stops the car when nothing comes for 0.5 s (its watchdog,
the one place that decides that), and so it does when this node dies.

This node is the one sender to the actuators (the Pico's driver stops when two nodes send). So what a
person sends by hand comes through here too: a command on /hand/... goes on untouched, as it comes, and
for as long as the Pico goes on doing it (WATCHDOG) the controller sends nothing of its own. It still watches
the poses and what was sent, and learns the car from the person's driving.

The request is zero when it is older than that same time, or the Pico's driver has been quiet that long. Without
odometry it can believe (none for ODOM_TIMEOUT, or one that jumps: controller.py) it does not drive: one
zero goes out and then nothing; the debug row says so (following 0) and by hand the car still drives.

What it has learned of the car is loaded from `state_file` at the start and saved there each time the car
comes to rest, and at shutdown. The car is learned only while it rolls, so at rest is when there is something
new to keep; and a save takes the node 40 ms (measured on the Pi, 2026-12-05: the file is put on the disk
before it counts), which is a pose's worth of time that a standing car does not miss. (Until then it was
saved every 30 s, a number with no reason behind it, driving or not.)
"""
import math
import os
import signal
import tempfile
import time
from dataclasses import fields

import rclpy
import yaml
from ackermann_interfaces.msg import ActuatorState, VehicleCapability
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Float32, Float64MultiArray, MultiArrayDimension

from .controller import MIN_SPEED, MODES, Controller, Output, Settings
from .input_health import OdomHealth

ODOM_TIMEOUT = 0.3          # [s] without a pose: there is no odometry
WATCHDOG = 0.5              # [s] the Pico does its last command this long and then stops (its firmware's
                            # WATCHDOG_MS; the driver's input_timeout in drive.yaml). One time, so one number,
                            # for the three things here that follow from it: a command by hand is the car's
                            # for this long, a request is good for this long, and the driver silent for this
                            # long is no driver
LATE = 0.25                 # [s] a pose older than this when it arrives is driven on, and not learned from
FIELDS = ('t', 'cmd_v', 'cmd_k', 'v', 'k', 'steer', 'drive', 'way', 'mode', 'rolling', 'stalled', 'following', 'by_hand',
          'over', 'late', 'speed', 'resistance', 'start', 'response', 'extra', 'straight', 'left', 'right', 'trim',
          'radius_left', 'radius_right', 'rise')


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def write_atomic(path, state):
    """Write YAML so that a crash or power cut never leaves a half-written file: the data is on disk
    before the rename, the rename before return."""
    directory = os.path.dirname(path) or '.'
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory)
    try:
        with os.fdopen(fd, 'w') as fh:
            yaml.safe_dump(state, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        dfd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def row(core, cmd_v, cmd_w, out, by_hand):
    """What the controller did with one pose and what it knows, by FIELDS: for the log and the phone."""
    way = (cmd_v > 0) - (cmd_v < 0) if abs(cmd_v) >= MIN_SPEED else core.latch.dir or 1
    speed, turn = core.ways[way], core.turns[way]
    return dict(t=core.t or 0.0, cmd_v=cmd_v, cmd_k=cmd_w / cmd_v if abs(cmd_v) >= MIN_SPEED else 0.0,
                v=core.v, k=math.nan if core.turning is None else core.turning,
                steer=core.steer, drive=core.drive, way=float(way), mode=float(MODES.index(core.mode)),
                rolling=float(core.latch.rolling), stalled=float(out.stalled), following=float(core.following),
                by_hand=float(by_hand), over=float(core.over), late=float(core.late),
                speed=core.latch.dir * core.speed,
                # `resistance`: what holds the speed the car has (the page's "to roll"); `start`: what a start takes
                resistance=speed.holds(core.speed if core.latch.rolling else 0.0) if speed.resistance else 0.0,
                start=speed.resistance + speed.extra if speed.resistance else 0.0,
                response=speed.response, extra=speed.extra, rise=speed.rise,
                straight=turn.straight, left=turn.gain[1], right=turn.gain[-1], trim=core.trim[way],
                radius_left=1.0 / turn.most(1), radius_right=1.0 / turn.most(-1))


class ControllerNode(Node):
    def __init__(self):
        super().__init__('controller')
        defaults = Settings()
        declared = self.declare_parameters('', [
            ('odom_topic', '/odom'), ('cmd_vel_topic', '/cmd_vel'),
            ('steering_topic', '/actuators/steering/command'), ('throttle_topic', '/actuators/throttle/command'),
            ('hand_steering_topic', '/hand/steering'), ('hand_throttle_topic', '/hand/throttle'),
            ('odom_frame', 'odom'), ('base_frame', 'base_link'), ('odom_max_age', 0.5),
            ('motion_speed_limit', 1.5), ('motion_yaw_rate_limit', 4.5),
            ('state_file', os.path.expanduser('~/.ros/drive_model.yaml')),
            *[(f.name, getattr(defaults, f.name)) for f in fields(Settings)],
        ])
        p = {d.name: d.value for d in declared}
        self.core = Controller(Settings(**{f.name: float(p[f.name]) for f in fields(Settings)}))
        self.health = OdomHealth(float(p['odom_max_age']), str(p['odom_frame']), str(p['base_frame']))
        self.speed_limit, self.yaw_limit = float(p['motion_speed_limit']), float(p['motion_yaw_rate_limit'])
        self.state_file = str(p['state_file'])
        self.cmd, self.cmd_at, self.pico_at, self.odom_at = (0.0, 0.0), None, None, None
        self.hand, self.hand_at = [0.0, 0.0], None      # steering and throttle by hand, and when the last came
        self.following = False
        self.said_at = -math.inf                        # when the last debug row went out
        self.load()

        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_steer = self.create_publisher(Float32, p['steering_topic'], 1)
        self.pub_drive = self.create_publisher(Float32, p['throttle_topic'], 1)
        self.pub_debug = self.create_publisher(Float64MultiArray, '~/debug', 10)
        self.pub_capability = self.create_publisher(VehicleCapability, '~/capability', latched)
        self.create_subscription(Twist, p['cmd_vel_topic'], self.on_cmd, 1)
        self.create_subscription(Odometry, p['odom_topic'], self.on_odom, 10)
        self.create_subscription(ActuatorState, '/actuators/state', self.on_pico, 10)
        for i, name in enumerate(('hand_steering_topic', 'hand_throttle_topic')):
            self.create_subscription(Float32, p[name], lambda msg, i=i: self.on_hand(i, msg.data), 1)
        self.create_timer(0.1, self.watch)
        self.publish_capability()
        s = self.core.set
        self.get_logger().info(f'a speed gap is closed in {s.close_in} s, throttle up to {s.max_throttle}; '
                               f'the car answers after {s.delay} s (throttle) and {s.steer_delay} s (steering)')

    # -- in ------------------------------------------------------------------------------

    def fresh(self, since, timeout):
        return since is not None and time.monotonic() - since < timeout

    def on_cmd(self, msg):
        v, w = msg.linear.x, msg.angular.z
        if not (math.isfinite(v) and math.isfinite(w)):
            self.cmd, self.cmd_at = (0.0, 0.0), None
            return
        scale = max(1.0, abs(v) / self.speed_limit, abs(w) / self.yaw_limit)     # the arc is kept
        self.cmd, self.cmd_at = (v / scale, w / scale), time.monotonic()

    def on_pico(self, msg):
        self.pico_at = time.monotonic() if msg.connected and not msg.command_conflict else None

    def on_hand(self, i, value):
        """A person's command: on to the actuator as it is, at once."""
        if not math.isfinite(value):
            return
        self.hand[i], self.hand_at = max(-1.0, min(1.0, value)), time.monotonic()
        (self.pub_steer, self.pub_drive)[i].publish(Float32(data=self.hand[i]))

    def on_odom(self, msg):
        now = self.get_clock().now().nanoseconds * 1e-9
        if not self.health.accept(msg, now):
            return                                  # not odometry: watch() notices that none comes
        self.odom_at = time.monotonic()
        pose, t = msg.pose.pose, msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        was, rolled = self.following, self.core.latch.rolling
        self.following = self.core.sample(t, pose.position.x, pose.position.y, yaw_from_quat(pose.orientation),
                                          late=now - t > LATE, age=min(1.0, max(0.0, now - t)))
        by_hand = self.fresh(self.hand_at, WATCHDOG)
        cmd_v, cmd_w = self.cmd if self.fresh(self.cmd_at, WATCHDOG) else (0.0, 0.0)
        if by_hand or not self.fresh(self.pico_at, WATCHDOG):
            cmd_v = cmd_w = 0.0                     # nothing of it would arrive: do not wind up a start
        out = Output()
        if by_hand:
            self.core.by_hand(*self.hand)
        else:
            out = self.core.drive_for(cmd_v, cmd_w)
            if self.following:
                self.send(out.steer, out.drive)
            elif was:
                self.lost()
        for what, happened in self.core.events:
            self.get_logger().info(f'{what}: {happened}')
        self.core.events.clear()
        self.say(cmd_v, cmd_w, out, by_hand)
        if rolled and not self.core.latch.rolling:
            self.save()                             # it came to rest: what this roll taught, kept
            self.publish_capability()               # and told

    # -- out -----------------------------------------------------------------------------

    def send(self, steer, drive):
        self.pub_steer.publish(Float32(data=float(steer)))
        self.pub_drive.publish(Float32(data=float(drive)))

    def lost(self):
        """The odometry cannot be driven on any more: one zero, and then nothing from here."""
        self.get_logger().warning('no odometry to drive on: the car stands (by hand it still drives)')
        if not self.fresh(self.hand_at, WATCHDOG):
            self.send(0.0, 0.0)

    def watch(self):
        """Ten times a second: notice that the poses stopped; and say so, for whoever reads the debug rows."""
        if self.fresh(self.odom_at, ODOM_TIMEOUT):
            return
        if self.following:
            self.following = self.core.following = False
            self.lost()
        if time.monotonic() - self.said_at > 0.5:
            self.say(0.0, 0.0, Output(), self.fresh(self.hand_at, WATCHDOG))

    def say(self, cmd_v, cmd_w, out, by_hand):
        values = row(self.core, cmd_v, cmd_w, out, by_hand)
        values['following'] = float(self.following)
        msg = Float64MultiArray(data=[float(values[name]) for name in FIELDS])
        msg.layout.dim = [MultiArrayDimension(label=','.join(FIELDS), size=len(FIELDS), stride=len(FIELDS))]
        self.pub_debug.publish(msg)
        self.said_at = time.monotonic()

    def publish_capability(self):
        radii, measured = self.core.radii()
        msg = VehicleCapability(min_turning_radius=float(max(radii.values())), turning_confirmed=bool(measured),
                                **{f'min_turning_radius_{name}': float(r) for name, r in radii.items()})
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.health.base_frame
        self.pub_capability.publish(msg)

    # -- what it learned, kept ---------------------------------------------------------------

    def load(self):
        try:
            with open(self.state_file) as f:
                state = yaml.safe_load(f)
        except FileNotFoundError:
            return self.get_logger().info('nothing learned yet: starting from the guesses')
        except (OSError, yaml.YAMLError) as error:
            return self.get_logger().error(f'{self.state_file} cannot be read ({error}): starting from the guesses')
        if self.core.load(state):
            radii, _ = self.core.radii()
            self.get_logger().info(f'the car as learned, from {self.state_file}: turns forward left '
                                   f'{radii["forward_left"]:.2f} m, right {radii["forward_right"]:.2f} m; '
                                   f'a start takes {self.core.ways[1].extra:.2f} over rolling')
        else:
            aside = f"{self.state_file}.rejected-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
            os.replace(self.state_file, aside)
            self.get_logger().error(f'{self.state_file} is not a state this controller saved: moved to {aside}')

    def save(self):
        try:
            write_atomic(self.state_file, self.core.state())
        except OSError as error:
            self.get_logger().warning(f'could not save what was learned: {error}')


def main(args=None):
    # With rclpy's own handlers the context is gone before the stop can be sent.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.default_int_handler)
    node = ControllerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.send(0.0, 0.0)
            node.save()
        except Exception as error:      # shutting down: say it, do not die of it
            print(f'controller: at shutdown: {error}')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
