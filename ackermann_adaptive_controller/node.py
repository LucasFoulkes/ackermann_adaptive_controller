# Copyright 2026 Lucas Foulkes
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE file or at https://opensource.org/licenses/MIT.

"""ROS transport for the adaptive Ackermann controller (all I/O lives here).

Learning and control run on each new odometry sample, paired with the /grade
of the same stamp; the outputs are republished at 50 Hz so the Pico's
watchdog never expires mid-drive.
"""

import math
import os
from dataclasses import fields
import tempfile
import time
from .nav2_capability import TurningCapability, SurfaceCapability
from .input_health import OdomHealth
from .delivery import Delivery
from .motion import forward_axis
from ackermann_interfaces.msg import ActuatorState

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Twist, TwistStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, Float32, Float64MultiArray, MultiArrayDimension

from std_srvs.srv import SetBool, Trigger

import yaml

from .core import RUN, AdaptiveCore, Policy, finite

PUBLISH_HZ = 50.0
GRADE_STALE = 0.5   # s a /grade may lag the odometry stamp before it is unknown
GRADE_WAIT = 0.03   # s an odometry sample waits for the /grade of its own stamp

# Policy fields exposed as ROS parameters (defaults from Policy, so the two
# cannot drift apart).
POLICY_PARAMS = tuple(f.name for f in fields(Policy))
_DEFAULTS = Policy()


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class AckermannAdaptiveController(Node):
    """Twist in, two normalized actuator commands out."""

    def __init__(self):
        super().__init__('ackermann_adaptive_controller')

        p = self.declare_parameters('', [
            ('odom_topic', '/lidar_odometry/pose'),
            ('use_odom_twist', False),
            ('odom_frame', 'odom'),
            ('base_frame', 'base_link'),
            ('odom_max_age', 0.5),
            ('motion_speed_limit', 0.38),
            ('motion_yaw_rate_limit', 0.45),
            ('cmd_vel_topic', '/cmd_vel'),
            ('steering_topic', '/actuators/steering/command'),
            ('throttle_topic', '/actuators/throttle/command'),
            ('use_stamped_cmd_vel', False),
            ('cmd_vel_timeout', 0.5),
            ('estop_joy_topic', '/joy'),
            ('estop_button', 1),
            ('start_active', False),
            # Policy (see policy.Policy for what each one means).
            *[(name, getattr(_DEFAULTS, name)) for name in POLICY_PARAMS],
            ('publish_turning_radius', True),
            ('planner_server', '/planner_server'),
            ('planner_radius_param', 'GridBased.minimum_turning_radius'),
            ('controller_server', ''),
            ('controller_radius_param', ''),
            ('radius_rel_change', 0.10),
            ('radius_abs_change', 0.05),
            ('radius_push_period', 5.0),
            ('radius_filter_alpha', 0.25),
            # Surface capability -> Nav2 (learned floors for the follower's
            # minimum speeds and the progress checker's stuck window).
            ('publish_surface_limits', True),
            ('approach_speed_param', 'FollowPath.min_approach_linear_velocity'),
            ('regulated_min_speed_param', 'FollowPath.regulated_linear_scaling_min_speed'),
            ('stuck_allowance_param', 'progress_checker.stuck_time_allowance'),
            ('movement_allowance_param', 'progress_checker.movement_time_allowance'),
            ('state_file',
             os.path.expanduser('~/.ros/ackermann_adaptive_controller.yaml')),
            ('save_period', 30.0),
        ])
        g = {d.name: d.value for d in p}

        self.cmd_vel_timeout = float(g['cmd_vel_timeout'])
        self.estop_button = int(g['estop_button'])
        self.steering_topic = g['steering_topic']
        self.throttle_topic = g['throttle_topic']

        self.core = AdaptiveCore(Policy(**{
            name: type(getattr(_DEFAULTS, name))(g[name])
            for name in POLICY_PARAMS}))

        self.state_file = str(g['state_file'])
        self.capability = TurningCapability(self, g)
        self.surface = SurfaceCapability(self, g)
        self.health = OdomHealth(float(g['odom_max_age']), str(g['odom_frame']), str(g['base_frame']))
        self.motion_speed_limit = float(g['motion_speed_limit'])
        self.motion_yaw_rate_limit = float(g['motion_yaw_rate_limit'])
        if not finite(self.motion_speed_limit, self.motion_yaw_rate_limit) or min(self.motion_speed_limit, self.motion_yaw_rate_limit) <= 0:
            raise ValueError('motion limits must be positive and finite')
        self._warned_implausible = False
        self._warned_fault = False
        self.delivery = Delivery()
        self._grade = None          # (stamp, m/s^2) of the latest /grade
        self._pending = None        # (odometry message, wall time) awaiting its /grade
        self._load_state()

        self.active = bool(g['start_active'])
        self.estopped = False
        self.cmd_v = 0.0
        self.cmd_w = 0.0
        self.last_cmd_t = None
        self.last_odom_t = None
        self.out_steer = 0.0
        self.out_drive = 0.0

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST, depth=10)

        self.pub_steer = self.create_publisher(Float32, self.steering_topic, 1)
        self.pub_drive = self.create_publisher(Float32, self.throttle_topic, 1)
        self.pub_diag = self.create_publisher(
            DiagnosticArray, '/diagnostics', 1)
        self.pub_radius = self.create_publisher(
            Float32, '~/min_turning_radius', 1)
        # One row per odometry tick for ros2 bag; field names in the layout.
        self.pub_debug = self.create_publisher(Float64MultiArray, '~/debug', 10)

        self.create_subscription(ActuatorState, '/actuators/state', self.on_delivery, 20)

        self.use_odom_twist = bool(g['use_odom_twist'])
        self.create_subscription(
            Odometry, g['odom_topic'], self.on_odom, sensor_qos)

        if bool(g['use_stamped_cmd_vel']):
            self.create_subscription(
                TwistStamped, g['cmd_vel_topic'],
                lambda m: self.on_cmd(m.twist), 1)
        else:
            self.create_subscription(
                Twist, g['cmd_vel_topic'], self.on_cmd, 1)
        self.create_subscription(Vector3Stamped, '/grade', self.on_grade, sensor_qos)
        if self.estop_button >= 0:
            self.create_subscription(
                Joy, g['estop_joy_topic'], self.on_joy, sensor_qos)
        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self.pub_stalled = self.create_publisher(Bool, '~/stalled', latched)
        self.pub_stalled.publish(Bool(data=False))
        self._stalled_flag = False

        self.create_service(SetBool, '~/set_active', self.srv_set_active)
        self.create_service(Trigger, '~/reset', self.srv_reset)

        self.create_timer(1.0 / PUBLISH_HZ, self.on_publish_tick)
        self.create_timer(1.0, self.on_diagnostics)
        self.create_timer(float(g['radius_push_period']), self.capability.tick)
        self.create_timer(float(g['radius_push_period']), self.surface.tick)
        self.create_timer(float(g['save_period']), self.save_state)

        self.get_logger().info(
            f"odom={g['odom_topic']}"
            f"{' (twist from message)' if self.use_odom_twist else ''} "
            f"cmd_vel={g['cmd_vel_topic']} "
            f"-> {self.steering_topic}, {self.throttle_topic} | "
            f"mode={'ACTIVE' if self.active else 'PASSIVE'}")

    # -- clock -------------------------------------------------------------

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # -- inputs ------------------------------------------------------------

    def on_cmd(self, msg):
        v, w = msg.linear.x, msg.angular.z
        if not finite(v, w):
            self.get_logger().warn('non-finite cmd_vel revoked')
            self.cmd_v = self.cmd_w = self.out_steer = self.out_drive = 0.0
            self.last_cmd_t = None
            if self.active:
                self._zero_burst()
            return
        scale = max(1.0, abs(v) / self.motion_speed_limit,
                    abs(w) / self.motion_yaw_rate_limit)
        v, w = v / scale, w / scale
        self.cmd_v, self.cmd_w = v, w
        self.last_cmd_t = time.monotonic()

    def on_joy(self, msg):
        if self.estop_button < len(msg.buttons) and \
                msg.buttons[self.estop_button]:
            if not self.estopped:
                self.get_logger().error('E-STOP pressed: latching PASSIVE')
            self.estopped = True
            self.active = False
            self._zero_burst()

    def on_delivery(self, msg):
        sample = self.delivery.accept(msg, self._now())
        if sample is not None:
            self.core.external_history = True
            self.core.record_command(*sample)
        if not self.delivery.fresh(self._now()):
            self.out_steer = self.out_drive = 0.0

    def on_grade(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if not finite(stamp, msg.vector.x):
            return
        self._grade = (stamp, msg.vector.x)
        if self._pending is not None and stamp >= _stamp(self._pending[0]):
            self._flush_pending()

    def _grade_at(self, t):
        """g_along for odometry stamp ``t`` (m/s^2), or None if stale."""
        if self._grade is None or t - self._grade[0] > GRADE_STALE:
            return None
        return self._grade[1]

    def _flush_pending(self):
        pending, self._pending = self._pending, None
        if pending is not None:
            self._control(pending[0])

    def on_odom(self, msg):
        """Run on this sample now if its /grade is here (or /grade is stale:
        waiting would not help), else hold it for GRADE_WAIT."""
        self._flush_pending()
        t = _stamp(msg)
        if self._grade is not None and self._grade[0] < t and self._grade_at(t) is not None:
            self._pending = (msg, time.monotonic())
            return
        self._control(msg)

    def _control(self, msg):
        now = self._now()
        if not self.health.accept(msg, now):
            self.core.pause_learning(now)
            self.out_steer = self.out_drive = 0.0
            return
        t = _stamp(msg)
        pose = msg.pose.pose
        psi = yaw_from_quat(pose.orientation)
        self.last_odom_t = time.monotonic()

        cmd_v, cmd_w = self.cmd_v, self.cmd_w
        if not self._cmd_fresh():
            cmd_v = cmd_w = 0.0

        # No acknowledged delivery: stop actuating and stop learning.
        if not self.delivery.fresh(now) or self.core.command_at(t) is None:
            self.core.pause_learning(now)
            self.out_steer = self.out_drive = 0.0
            return
        v_meas = psidot_meas = None
        if self.use_odom_twist:
            tw = msg.twist.twist
            v_meas, psidot_meas = tw.linear.x, tw.angular.z
        q = pose.orientation
        out = self.core.step(
            t, pose.position.x, pose.position.y, psi, cmd_v, cmd_w,
            v_meas=v_meas, psidot_meas=psidot_meas, passive=not self.active,
            z=pose.position.z, fwd=forward_axis(q.x, q.y, q.z, q.w),
            grade=self._grade_at(t))
        self.out_steer, self.out_drive = out.steer, out.drive
        stalled_now = bool(out.stalled or self.core.blocked)
        if stalled_now != self._stalled_flag:
            self._stalled_flag = stalled_now
            self.pub_stalled.publish(Bool(data=stalled_now))
        self._publish_debug(t, cmd_v, cmd_w, out)
        fault = self.core.steering_fault
        if fault and not self._warned_fault:
            self.get_logger().error(
                'identified steering gain has collapsed - steering appears '
                'dead (unpowered servo? lost linkage?). Falling back to the '
                'prior gain so the robot keeps steering and can recover.')
            self._warned_fault = True
        elif not fault and self._warned_fault:
            self.get_logger().info('steering gain recovered')
            self._warned_fault = False

    # -- outputs -----------------------------------------------------------

    def _publish_debug(self, t, cmd_v, cmd_w, out):
        c, m = self.core, self.core.model
        row = dict(t=t, cmd_v=cmd_v, cmd_w=cmd_w, v=out.v, vdot=c.vdot,
                   psidot=out.psidot, grade=c.grade, steer=out.steer,
                   drive=out.drive, qs=c.qs, qd=c.qd, iv=c.iv, iw=c.iw,
                   b0=m.b0, b1=m.b1, b2=m.b2, b3=m.b3,
                   rolling=float(c.rolling), stalled=float(out.stalled),
                   learning=float(out.learning))
        msg = Float64MultiArray(data=[float(v) for v in row.values()])
        msg.layout.dim = [MultiArrayDimension(label=','.join(row), size=len(row),
                                              stride=len(row))]
        self.pub_debug.publish(msg)

    def _cmd_fresh(self):
        return (self.last_cmd_t is not None
                and time.monotonic() - self.last_cmd_t < self.cmd_vel_timeout)

    def _odom_fresh(self):
        if self.last_odom_t is None:
            return False
        timeout = max(3.0 * self.core.dt, 0.3)
        return (time.monotonic() - self.last_odom_t < timeout
                and self.health.fresh(self._now()))

    def on_publish_tick(self):
        """Republish at 50 Hz so the Pico watchdog never expires mid-drive."""
        if self._pending is not None and time.monotonic() - self._pending[1] >= GRADE_WAIT:
            self._flush_pending()          # its /grade is late: run on the last one
        if not self.active or self.estopped:
            return
        if not self._odom_fresh() or not self.delivery.fresh(self._now()):
            self.core.pause_learning(self._now())
            self._zero_burst()
            self.out_steer = self.out_drive = 0.0
            return
        if not self._cmd_fresh():
            self._zero_burst()
            self.out_steer = self.out_drive = 0.0
            return
        self.pub_steer.publish(Float32(data=float(self.out_steer)))
        self.pub_drive.publish(Float32(data=float(self.out_drive)))

    def _zero_burst(self):
        """Explicit zero rather than waiting for the Pico's 0.25 s deadman."""
        self.pub_steer.publish(Float32(data=0.0))
        self.pub_drive.publish(Float32(data=0.0))

    # -- services ----------------------------------------------------------

    def srv_set_active(self, req, resp):
        if req.data and self.estopped:
            resp.success = False
            resp.message = 'E-stop latched; call ~/reset first'
            return resp
        self.active = bool(req.data)
        if not self.active:
            self._zero_burst()
        resp.success = True
        resp.message = 'ACTIVE' if self.active else 'PASSIVE'
        self.get_logger().info(f'mode -> {resp.message}')
        return resp

    def srv_reset(self, _req, resp):
        self.core.reset()
        self.health = OdomHealth(self.health.max_age, self.health.odom_frame, self.health.base_frame)
        self._pending = None
        self.delivery = Delivery()
        self.last_cmd_t = self.last_odom_t = None
        self.cmd_v = self.cmd_w = self.out_steer = self.out_drive = 0.0
        self.estopped = False
        self.active = False
        self._zero_burst()
        resp.success = True
        resp.message = 'learner reset; mode PASSIVE; e-stop cleared'
        self.get_logger().info(resp.message)
        return resp

    # -- persistence -------------------------------------------------------

    def _load_state(self):
        """Warm start, so the radius is not relearned from scratch each boot.
        Returns True if a model was restored (a fresh vehicle otherwise)."""
        try:
            with open(self.state_file) as fh:
                data = yaml.safe_load(fh)
        except FileNotFoundError:
            return False
        except Exception as exc:
            self.get_logger().warn(f'ignoring unreadable state file: {exc}')
            return False
        if self.core.load_state(data):
            r = self.core.envelope.min_turning_radius(self.core.model)
            self.get_logger().info(
                f'restored model from {self.state_file} '
                f'(turning radius {r:.3f} m, '
                f'envelope {"confirmed" if self.core.envelope.confirmed else "unconfirmed"})')
            return True
        self.get_logger().warn(
            f'state file {self.state_file} failed validation; ignoring')
        return False

    def save_state(self):
        """Atomic write: a half-written state file must never load."""
        if self.core.phase != RUN:
            return
        if not self.core.plausible():
            # Refuse to persist a model learned while an actuator was dead.
            # Otherwise a wiring fault becomes permanent: the saved model says
            # the vehicle cannot steer, and every future boot starts there.
            if not self._warned_implausible:
                self.get_logger().warn(
                    'steering model is not physically plausible '
                    f'(steering_fault={self.core.steering_fault}); '
                    'refusing to save it')
                self._warned_implausible = True
            return
        self._warned_implausible = False
        try:
            write_atomic(self.state_file, self.core.state())
        except OSError as exc:
            self.get_logger().warn(f'could not save the model: {exc}')

    # -- diagnostics -------------------------------------------------------

    def on_diagnostics(self):
        m = self.core.model
        status = DiagnosticStatus(
            name='ackermann_adaptive_controller', hardware_id='ackermann')
        if self.estopped:
            status.level, status.message = DiagnosticStatus.ERROR, 'e-stopped'
        elif not self._odom_fresh():
            status.level, status.message = DiagnosticStatus.ERROR, 'no odometry'
        elif not self.delivery.fresh(self._now()):
            status.level, status.message = DiagnosticStatus.ERROR, 'actuator delivery unavailable'
        elif not self.core.odom_ok:
            status.level = DiagnosticStatus.ERROR
            status.message = ('odometry implausible - propulsion stopped, '
                              'learning suspended')
        elif self.core.steering_fault:
            status.level = DiagnosticStatus.ERROR
            status.message = 'steering gain collapsed - check the servo'
        elif not self.active:
            status.level, status.message = DiagnosticStatus.OK, 'PASSIVE'
        elif not self._cmd_fresh():
            status.level, status.message = DiagnosticStatus.WARN, 'waiting for velocity command'
        elif self.core.blocked:
            status.level, status.message = DiagnosticStatus.WARN, 'blocked: actuator stall hold'
        elif self.core._reversal_target:
            status.level, status.message = DiagnosticStatus.WARN, 'stopping before changing direction'
        elif self.core._steer_wait:
            status.level, status.message = DiagnosticStatus.WARN, 'waiting for steering response'
        elif self.core.phase != RUN:
            status.level = DiagnosticStatus.WARN
            status.message = f'phase {self.core.phase}'
        else:
            status.level = DiagnosticStatus.OK
            status.message = 'ACTIVE' if self.active else 'PASSIVE'
        c = self.core
        creep, launch = c.creep_speed(), c.launch_duration()
        pairs = {
            'active': str(self.active),
            'phase': c.phase,
            'speed': f'v={c.v:.3f} v_op={c.v_op:.3f}',
            'grade': (f'{c.grade:+.3f}' if c.grade_known else
                      'unknown (/grade stale): flat assumed, throttle and surface learning suspended'),
            'steering_model': (f'fwd L{m.a0l:.2f} R{m.a0r:.2f} rev L{m.a0l_rev:.2f} '
                               f'R{m.a0r_rev:.2f} a1={m.a1:+.3f} a2={m.a2:+.2f} n={m.n_lat}'),
            'throttle_model': f'b0={m.b0:.2f} b1={m.b1:+.3f} b2={m.b2:+.2f} b3={m.b3:+.3f} n={m.n_lon}',
            'ready': f'lat={c.ready_lat} lon={c.lon_trusted}',
            'delays': f'lat={c.lat_delay:.2f}s lon={c.lon_delay:.2f}s',
            'min_turning_radius': f'{c.envelope.min_turning_radius(m):.3f}',
            'envelope': 'confirmed' if c.envelope.confirmed else 'derated model',
            'breakaway': f'fwd={c.deadband.value(1.0):.3f} rev={c.deadband.value(-1.0):.3f}',
            'surface': (f"creep={'%.3f' % creep if creep else '-'} "
                        f"launch={'%.2f' % launch if launch else '-'}"),
            'trim': ' '.join(f'{k}={v:+.3f}' for k, v in sorted(c.trim_cells().items())) or 'none',
            'odometry': (f'{self.health.reason}; plausible={c.odom_ok} '
                         f'glitch_holds={c.n_glitch_holds} implausible={c.n_implausible}'),
            'actuator_delivery': str(bool(self.delivery.fresh(self._now()))),
            'model_plausible': str(c.plausible()),
        }
        status.values = [KeyValue(key=k, value=v) for k, v in pairs.items()]
        arr = DiagnosticArray(status=[status])
        arr.header.stamp = self.get_clock().now().to_msg()
        self.pub_diag.publish(arr)


def _stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def write_atomic(path, state):
    """Write YAML so that a crash never leaves a half-written file."""
    directory = os.path.dirname(path) or '.'
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory)
    try:
        with os.fdopen(fd, 'w') as fh:
            yaml.safe_dump(state, fh)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main(args=None):
    rclpy.init(args=args)
    node = AckermannAdaptiveController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.save_state()
            node._zero_burst()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
