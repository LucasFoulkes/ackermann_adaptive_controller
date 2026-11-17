# Copyright 2026 Lucas Foulkes
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE file or at https://opensource.org/licenses/MIT.

"""The controller on the robot: /cmd_vel and /odom in, steering and throttle out (controller.py).

    in   /cmd_vel (Twist), /odom (Odometry, the rear axle's pose), /actuators/state (is the Pico there)
         /supply/throttle_limit (Float32, 0..1): the most throttle allowed now; whoever watches the
         battery says. Never heard: no limit.
         /terrain/speed_limit (Float32, m/s): the most forward speed, from whoever looks at the ground
         ahead (lukuma's terrain_guard). Never heard: none. Heard and then silent: a creep.
         /hand/steering, /hand/throttle (Float32, -1..1): what to send on while it is not following
    out  /actuators/steering/command, /actuators/throttle/command (Float32, -1..1)
         ~/following   (Bool, latched) is it driving on odometry
         ~/debug       one row per odometry sample, its field names in the layout
         ~/capability  the turning radii learned (latched)

One job: closing the loop on odometry. One step per odometry sample; the outputs go out at once and
are repeated at 10 Hz so the driver's input timeout does not run out between samples; zero when the
request is older than cmd_vel_timeout or the Pico's driver has gone quiet.

Without odometry it can believe (none for 0.3 s, none that checks out: input_health.py, or one that
jumps: controller.py) it does not drive: ~/following goes false. The Pico's driver takes commands from
one sender only (two publishers on an actuator topic and it stops, which is right), so this node
stays that sender: while it is not following it passes on, untouched, what comes in on /hand/steering
and /hand/throttle (lukuma's hand_drive decides what; this node knows nothing about it), and sends
nothing when nothing fresh comes in there: the driver's own timeout then stops the car.

What it has learned is saved to `state_file` every `save_period` seconds and at shutdown, and loaded
at the start.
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
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool, Float32, Float64MultiArray, MultiArrayDimension

from .input_health import OdomHealth
from .controller import MODES, Settings, Controller

REPEAT_HZ = 10.0
ODOM_TIMEOUT = 0.3          # [s] without an odometry sample: there is none
AHEAD_TIMEOUT = 1.0         # [s] without a speed limit from whoever gave one: it is gone, creep
CREEP = 0.25                # [m/s] forward, then
HAND_TIMEOUT = 0.3          # [s] without a command on /hand/...: there is none to pass on
LATE = 0.25                 # [s] a pose older than this when it arrives is driven on, and not learned from (on time: 0.05-0.15)
PICO_TIMEOUT = 0.5          # [s] without the driver's state: no actuation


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


class ControllerNode(Node):
    def __init__(self):
        super().__init__('ackermann_adaptive_controller')
        defaults = Settings()
        declared = self.declare_parameters('', [
            ('odom_topic', '/odom'), ('cmd_vel_topic', '/cmd_vel'),
            ('steering_topic', '/actuators/steering/command'), ('throttle_topic', '/actuators/throttle/command'),
            ('throttle_limit_topic', '/supply/throttle_limit'),
            ('speed_limit_topic', '/terrain/speed_limit'),
            ('hand_steering_topic', '/hand/steering'), ('hand_throttle_topic', '/hand/throttle'),
            ('odom_frame', 'odom'), ('base_frame', 'base_link'), ('odom_max_age', 0.5),
            ('motion_speed_limit', 0.6), ('motion_yaw_rate_limit', 1.5), ('cmd_vel_timeout', 0.5),
            ('state_file', os.path.expanduser('~/.ros/controller.yaml')), ('save_period', 30.0),
            *[(f.name, getattr(defaults, f.name)) for f in fields(Settings)],
        ])
        p = {d.name: d.value for d in declared}
        self.core = Controller(Settings(**{f.name: float(p[f.name]) for f in fields(Settings)}))
        self.health = OdomHealth(float(p['odom_max_age']), str(p['odom_frame']), str(p['base_frame']))
        self.speed_limit, self.yaw_limit = float(p['motion_speed_limit']), float(p['motion_yaw_rate_limit'])
        self.cmd_timeout, self.state_file = float(p['cmd_vel_timeout']), str(p['state_file'])
        self.cmd, self.cmd_at, self.pico_at, self.odom_at = (0.0, 0.0), None, None, None
        self.out, self.following, self.tilt = (0.0, 0.0), None, (0.0, 0.0)
        self.ahead, self.ahead_at = math.inf, None     # the most forward speed allowed, and when it was last said
        self.hand, self.hand_at = [0.0, 0.0], None      # steering and throttle to pass on, and when the last came
        self.load()

        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_steer = self.create_publisher(Float32, p['steering_topic'], 1)
        self.pub_drive = self.create_publisher(Float32, p['throttle_topic'], 1)
        self.pub_following = self.create_publisher(Bool, '~/following', latched)
        self.pub_debug = self.create_publisher(Float64MultiArray, '~/debug', 10)
        self.pub_capability = self.create_publisher(VehicleCapability, '~/capability', latched)
        self.create_subscription(Twist, p['cmd_vel_topic'], self.on_cmd, 1)
        self.create_subscription(Odometry, p['odom_topic'], self.on_odom, qos_profile_sensor_data)
        self.create_subscription(ActuatorState, '/actuators/state', self.on_pico, 10)
        self.create_subscription(Float32, p['throttle_limit_topic'], self.on_limit, 1)
        self.create_subscription(Float32, p['speed_limit_topic'], self.on_speed_limit, 1)
        for i, name in enumerate(('hand_steering_topic', 'hand_throttle_topic')):
            self.create_subscription(Float32, p[name], lambda msg, i=i: self.on_hand(i, msg.data), 1)
        self.create_timer(1.0 / REPEAT_HZ, self.repeat)
        self.create_timer(1.0, self.publish_capability)
        self.create_timer(float(p['save_period']), self.save)
        self.follow(False)
        self.get_logger().info(f'throttle delay {self.core.delay:.2f} s, steering delay {self.core.steer_delay:.2f} s '
                               f'(both learned on), throttle ceiling {self.core.set.max_throttle}')

    # -- in ------------------------------------------------------------------------------

    def on_cmd(self, msg):
        v, w = msg.linear.x, msg.angular.z
        if not (math.isfinite(v) and math.isfinite(w)):
            self.cmd, self.cmd_at = (0.0, 0.0), None
            return
        scale = max(1.0, abs(v) / self.speed_limit, abs(w) / self.yaw_limit)     # the arc is kept
        self.cmd, self.cmd_at = (v / scale, w / scale), time.monotonic()

    def on_pico(self, msg):
        self.pico_at = time.monotonic() if msg.connected and not msg.command_conflict else None

    def on_limit(self, msg):
        if math.isfinite(msg.data):
            self.core.limit = min(1.0, max(0.0, msg.data))

    def on_hand(self, i, value):
        if math.isfinite(value):
            self.hand[i], self.hand_at = max(-1.0, min(1.0, value)), time.monotonic()

    def on_speed_limit(self, msg):
        if math.isfinite(msg.data):
            self.ahead, self.ahead_at = max(0.0, msg.data), time.monotonic()

    def held_back(self, v, w):
        """The request, no faster forward than the ground ahead allows (the arc is kept). Backing is
        not held: nothing looks behind, and backing out is how the car leaves what stopped it."""
        if self.ahead_at is None or v <= 0.0:
            return v, w
        limit = self.ahead if self.fresh(self.ahead_at, AHEAD_TIMEOUT) else CREEP
        return (v, w) if v <= limit else (limit, w * limit / v)

    def fresh(self, since, timeout):
        return since is not None and time.monotonic() - since < timeout

    def on_odom(self, msg):
        now = self.get_clock().now().nanoseconds * 1e-9
        if not self.health.accept(msg, now):
            return                                  # not odometry: repeat() notices that none comes
        self.odom_at = time.monotonic()
        cmd_v, cmd_w = self.cmd if self.fresh(self.cmd_at, self.cmd_timeout) else (0.0, 0.0)
        if not self.fresh(self.pico_at, PICO_TIMEOUT):
            cmd_v = cmd_w = 0.0                     # nothing would arrive: do not wind up a start
        cmd_v, cmd_w = self.held_back(cmd_v, cmd_w)
        pose, t = msg.pose.pose, msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        q = pose.orientation
        # How the car is tilted, for the log only (the controller has no term for a slope): the nose
        # up by `climb` (the sine of the angle), leaning by `lean`.
        self.tilt = (2.0 * (q.x * q.z - q.y * q.w), 2.0 * (q.y * q.z + q.x * q.w))
        self.core.late, self.core.age = now - t > LATE, min(1.0, max(0.0, now - t))
        out = self.core.step(t, pose.position.x, pose.position.y, yaw_from_quat(q), cmd_v, cmd_w)
        self.follow(self.core.following)
        if self.following:
            self.out = (float(out.steer), float(out.drive))
            self.publish()
        for what, happened in self.core.events:
            self.get_logger().info(f'{what}: {happened}')
        self.core.events.clear()
        self.debug(t, cmd_v, cmd_w, out)

    # -- out -----------------------------------------------------------------------------

    def follow(self, following):
        """Say whether this node is driving the car. When it is not, it only passes on (repeat)."""
        if following != self.following:
            if self.following is not None:
                self.get_logger().warning('driving on odometry again' if following
                                          else 'no odometry to drive on: passing on what comes by hand, if anything')
            self.following = following
            self.pub_following.publish(Bool(data=following))

    def publish(self):
        self.pub_steer.publish(Float32(data=self.out[0]))
        self.pub_drive.publish(Float32(data=self.out[1]))

    def repeat(self):
        """Keep the driver fed between odometry samples; notice when the samples stop; and while not
        following, pass on what comes by hand."""
        if not self.fresh(self.odom_at, ODOM_TIMEOUT):
            self.follow(False)
        if not self.following:
            if self.fresh(self.hand_at, HAND_TIMEOUT):
                self.out = (self.hand[0], self.hand[1])
                self.publish()
            return
        if not self.fresh(self.cmd_at, self.cmd_timeout) or not self.fresh(self.pico_at, PICO_TIMEOUT):
            self.out = (0.0, 0.0)
        self.publish()

    def debug(self, t, cmd_v, cmd_w, out):
        c, fwd, rev, way = self.core, self.core.ways[1], self.core.ways[-1], self.core.latch.dir
        row = dict(t=t, cmd_v=cmd_v, cmd_w=cmd_w, v=out.v, psidot=out.psidot, steer=out.steer, drive=out.drive,
                   mode=float(MODES.index(c.mode)), rolling=float(c.latch.rolling), stalled=float(out.stalled),
                   following=float(c.following), v_pred=way * c.predicted, v_guess=way * c.speed,
                   fwd_w0=fwd.resistance, rev_w0=rev.resistance, b_fwd=fwd.b, b_rev=rev.b,
                   breakaway_fwd=fwd.breakaway, breakaway_rev=rev.breakaway,
                   lag=c.delay, steer_lag=c.steer_delay, most=c.most(),
                   climb=self.tilt[0], lean=self.tilt[1])
        msg = Float64MultiArray(data=[float(v) for v in row.values()])
        msg.layout.dim = [MultiArrayDimension(label=','.join(row), size=len(row), stride=len(row))]
        self.pub_debug.publish(msg)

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
            return self.get_logger().info('nothing learned yet: starting from nothing')
        except (OSError, yaml.YAMLError) as error:
            return self.get_logger().error(f'{self.state_file} cannot be read ({error}): starting from nothing')
        if self.core.load(state):
            radii, _ = self.core.radii()
            self.get_logger().info(f'learned state from {self.state_file}: resistance forward '
                                   f'{self.core.ways[1].resistance:.2f}, turns forward left {radii["forward_left"]:.2f} m, '
                                   f'right {radii["forward_right"]:.2f} m')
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
            node.out = (0.0, 0.0)
            node.publish()
            node.save()
        except Exception as error:      # shutting down: say it, do not die of it
            print(f'controller: at shutdown: {error}')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
