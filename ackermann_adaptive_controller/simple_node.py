# Copyright 2026 Lucas Foulkes
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE file or at https://opensource.org/licenses/MIT.

"""The simple core on the robot: /cmd_vel and /odom in, steering and throttle out (simple.py).

It takes the place of the adaptive controller's node, under the same name and with the same topics,
so everything around it (the Pico driver, the phone's bench, the planner's bridge) stays as it is:

    in   /cmd_vel (Twist), /odom (Odometry, the rear axle's pose), /actuators/state (is the Pico there)
    out  /actuators/steering/command, /actuators/throttle/command (Float32, -1..1)
         ~/debug       one row per odometry sample, its field names in the layout
         ~/capability  the turning radii learned (latched)

One step per odometry sample; the outputs go out at once and are repeated at 10 Hz so the driver's
input timeout does not run out between samples.

Without odometry (none for 0.3 s, or none that checks out: input_health.py) the car is driven by
hand: the steering from what was learned, the throttle from the request (simple.py: blind). Zero
goes out whenever the request is older than cmd_vel_timeout or the Pico's driver has gone quiet.
The board's under-voltage alarm is read ten times a second: when the supply sags the throttle comes
off and the core gives the car less from then on (simple.py: supply_low). What it has learned is
saved to `state_file` every `save_period` seconds and at shutdown, and loaded at the start.
"""
import glob
import os
import signal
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
from std_msgs.msg import Float32, Float64MultiArray, MultiArrayDimension

from .input_health import OdomHealth
from .node import write_atomic, yaw_from_quat
from .simple import MODES, Settings, SimpleCore

REPEAT_HZ = 10.0
ODOM_TIMEOUT = 0.3          # [s] without an odometry sample: there is none
SUPPLY_ALARMS = '/sys/class/hwmon/hwmon*/in0_lcrit_alarm'    # the board's own under-voltage alarm (a Raspberry Pi: rpi_volt)
PICO_TIMEOUT = 0.5          # [s] without the driver's state: no actuation


class SimpleController(Node):
    def __init__(self):
        super().__init__('ackermann_adaptive_controller')
        defaults = Settings()
        declared = self.declare_parameters('', [
            ('odom_topic', '/odom'), ('cmd_vel_topic', '/cmd_vel'),
            ('steering_topic', '/actuators/steering/command'), ('throttle_topic', '/actuators/throttle/command'),
            ('odom_frame', 'odom'), ('base_frame', 'base_link'), ('odom_max_age', 0.5),
            ('motion_speed_limit', 0.6), ('motion_yaw_rate_limit', 1.5), ('cmd_vel_timeout', 0.5),
            ('state_file', os.path.expanduser('~/.ros/simple_controller.yaml')), ('save_period', 30.0),
            *[(f.name, getattr(defaults, f.name)) for f in fields(Settings)],
        ])
        p = {d.name: d.value for d in declared}
        self.core = SimpleCore(Settings(**{f.name: float(p[f.name]) for f in fields(Settings)}))
        self.health = OdomHealth(float(p['odom_max_age']), str(p['odom_frame']), str(p['base_frame']))
        self.speed_limit, self.yaw_limit = float(p['motion_speed_limit']), float(p['motion_yaw_rate_limit'])
        self.cmd_timeout, self.state_file = float(p['cmd_vel_timeout']), str(p['state_file'])
        self.cmd, self.cmd_at, self.pico_at, self.odom_at = (0.0, 0.0), None, None, None
        self.out, self.was_blind, self.tilt = (0.0, 0.0), False, (0.0, 0.0)
        self.load()

        self.pub_steer = self.create_publisher(Float32, p['steering_topic'], 1)
        self.pub_drive = self.create_publisher(Float32, p['throttle_topic'], 1)
        self.pub_debug = self.create_publisher(Float64MultiArray, '~/debug', 10)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_capability = self.create_publisher(VehicleCapability, '~/capability', latched)
        self.create_subscription(Twist, p['cmd_vel_topic'], self.on_cmd, 1)
        self.create_subscription(Odometry, p['odom_topic'], self.on_odom, qos_profile_sensor_data)
        self.create_subscription(ActuatorState, '/actuators/state', self.on_pico, 10)
        self.alarms = glob.glob(SUPPLY_ALARMS)
        self.get_logger().info('watching the supply: ' + (', '.join(self.alarms) if self.alarms else 'no alarm on this board'))
        self.create_timer(1.0 / REPEAT_HZ, self.repeat)
        self.create_timer(1.0, self.publish_capability)
        self.create_timer(float(p['save_period']), self.save)
        s = self.core.set
        self.get_logger().info(f'simple controller: throttle delay {self.core.delay:.2f} s, steering delay '
                               f'{self.core.steer_delay:.2f} s (both learned on), throttle ceiling {s.max_throttle}')

    # -- in ------------------------------------------------------------------------------

    def on_cmd(self, msg):
        v, w = msg.linear.x, msg.angular.z
        if not (v == v and w == w and abs(v) != float('inf') and abs(w) != float('inf')):
            self.cmd, self.cmd_at = (0.0, 0.0), None
            return
        scale = max(1.0, abs(v) / self.speed_limit, abs(w) / self.yaw_limit)     # the arc is kept
        self.cmd, self.cmd_at = (v / scale, w / scale), time.monotonic()

    def on_pico(self, msg):
        self.pico_at = time.monotonic() if msg.connected and not msg.command_conflict else None

    def fresh(self, since, timeout):
        return since is not None and time.monotonic() - since < timeout

    def on_odom(self, msg):
        now = self.get_clock().now().nanoseconds * 1e-9
        if not self.health.accept(msg, now):
            return                                  # not odometry: repeat() drives by hand meanwhile
        self.odom_at = time.monotonic()
        cmd_v, cmd_w = self.cmd if self.fresh(self.cmd_at, self.cmd_timeout) else (0.0, 0.0)
        if not self.fresh(self.pico_at, PICO_TIMEOUT):
            cmd_v = cmd_w = 0.0                     # nothing would arrive: do not wind up a start
        pose, t = msg.pose.pose, msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        q = pose.orientation
        # How the car is tilted, for the log only (the controller has no term for a slope): the nose
        # up by `climb` (the sine of the angle), leaning by `lean`. A drive that went wrong on a slope
        # could not be told from the log without it (2026-11-15).
        self.tilt = (2.0 * (q.x * q.z - q.y * q.w), 2.0 * (q.y * q.z + q.x * q.w))
        out = self.core.step(t, pose.position.x, pose.position.y, yaw_from_quat(pose.orientation), cmd_v, cmd_w)
        self.send(out.steer, out.drive)
        for what, happened in self.core.events:
            self.get_logger().info(f'{what}: {happened}')
        self.core.events.clear()
        self.debug(t, cmd_v, cmd_w, out)

    # -- out -----------------------------------------------------------------------------

    def send(self, steer, drive):
        self.out = (float(steer), float(drive))
        self.pub_steer.publish(Float32(data=self.out[0]))
        self.pub_drive.publish(Float32(data=self.out[1]))

    def repeat(self):
        """Keep the driver fed between odometry samples; zero when the odometry has stopped coming."""
        if not self.fresh(self.cmd_at, self.cmd_timeout) or not self.fresh(self.pico_at, PICO_TIMEOUT):
            self.out = (0.0, 0.0)
        elif not self.fresh(self.odom_at, ODOM_TIMEOUT):
            # No odometry: the person drives (simple.py: blind). A row goes out all the same, with
            # the last speed known, so that the bench and its log show what was sent.
            now = self.get_clock().now().nanoseconds * 1e-9
            out = self.core.blind(now, *self.cmd, full=self.speed_limit)
            self.out = (out.steer, out.drive)
            self.debug(now, *self.cmd, out)
            if not self.was_blind:
                self.get_logger().warning('no odometry: driving by hand (the throttle follows the request, nothing is learned)')
        self.was_blind = self.fresh(self.cmd_at, self.cmd_timeout) and not self.fresh(self.odom_at, ODOM_TIMEOUT)
        if self.supply_low() and self.core.t is not None:
            self.core.supply_low(self.core.t)
            self.out = (self.out[0], 0.0)            # off the throttle now, not at the next odometry sample
        self.pub_steer.publish(Float32(data=self.out[0]))
        self.pub_drive.publish(Float32(data=self.out[1]))

    def supply_low(self):
        for path in self.alarms:
            try:
                with open(path) as f:
                    if f.read().strip() == '1':
                        return True
            except OSError:
                pass
        return False

    def debug(self, t, cmd_v, cmd_w, out):
        c, fwd, rev, way = self.core, self.core.ways[1], self.core.ways[-1], self.core.latch.dir
        row = dict(t=t, cmd_v=cmd_v, cmd_w=cmd_w, v=out.v, psidot=out.psidot, steer=out.steer, drive=out.drive,
                   mode=float(MODES.index(c.mode)), rolling=float(c.latch.rolling), stalled=float(out.stalled),
                   v_pred=way * c.predicted, v_guess=way * c.speed,
                   fwd_w0=fwd.resistance, rev_w0=rev.resistance, b_fwd=fwd.b, b_rev=rev.b,
                   breakaway_fwd=fwd.breakaway, breakaway_rev=rev.breakaway,
                   lag=c.delay, steer_lag=c.steer_delay, most=c.most(t),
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
            return self.get_logger().info('nothing learned yet: starting from the priors')
        except (OSError, yaml.YAMLError) as error:
            return self.get_logger().error(f'{self.state_file} cannot be read ({error}): starting from the priors')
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
    # As the adaptive node: with rclpy's own handlers the context is gone before the stop can be sent.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.default_int_handler)
    node = SimpleController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.send(0.0, 0.0)
            node.save()
        except Exception as error:      # shutting down: say it, do not die of it
            print(f'simple controller: at shutdown: {error}')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
