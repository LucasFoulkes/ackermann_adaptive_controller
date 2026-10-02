# Copyright 2026 Lucas Foulkes
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE file or at https://opensource.org/licenses/MIT.

"""ROS transport for the adaptive Ackermann controller (all I/O lives here).

Learning and control run on each new odometry sample (its gravity-aligned
orientation also gives the road grade); the outputs go out right after each step, and are
republished at PUBLISH_HZ so the driver's input timeout never expires mid-drive.
"""

import math
import os
from dataclasses import fields
import signal
import tempfile
import time
from .input_health import OdomHealth
from .delivery import Delivery
from .motion import forward_axis
from ackermann_interfaces.msg import ActuatorState, VehicleCapability

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from rclpy.signals import SignalHandlerOptions

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32, Float64MultiArray, MultiArrayDimension

from std_srvs.srv import SetBool, Trigger

import yaml

from .core import MODES, RUN, AdaptiveCore, Policy, finite
from .policy import GRAVITY

# Outputs go out as soon as an odometry step computes them; this timer only keeps them alive for
# the driver (its input timeout is 0.25 s) and stops them when odometry or commands go stale. At
# 50 Hz it, with the driver's 50 Hz state, was most of this node's CPU: rclpy's executor rebuilding
# its wait set on every wake-up, not the learning (0.2 ms per step), 2026-09-30.
PUBLISH_HZ = 10.0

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
            ('odom_topic', '/odom'),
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
            ('start_active', False),
            # Policy (see policy.Policy for what each one means).
            *[(name, getattr(_DEFAULTS, name)) for name in POLICY_PARAMS],
            ('state_file',
             os.path.expanduser('~/.ros/ackermann_adaptive_controller.yaml')),
            ('save_period', 30.0),
        ])
        g = {d.name: d.value for d in p}

        self.cmd_vel_timeout = float(g['cmd_vel_timeout'])
        self.steering_topic = g['steering_topic']
        self.throttle_topic = g['throttle_topic']

        self.core = AdaptiveCore(Policy(**{
            name: type(getattr(_DEFAULTS, name))(g[name])
            for name in POLICY_PARAMS}))

        self.state_file = str(g['state_file'])
        self.health = OdomHealth(float(g['odom_max_age']), str(g['odom_frame']), str(g['base_frame']))
        self.motion_speed_limit = float(g['motion_speed_limit'])
        self.motion_yaw_rate_limit = float(g['motion_yaw_rate_limit'])
        if not finite(self.motion_speed_limit, self.motion_yaw_rate_limit) or min(self.motion_speed_limit, self.motion_yaw_rate_limit) <= 0:
            raise ValueError('motion limits must be positive and finite')
        self._warned_implausible = False
        self._warned_fault = False
        self._warned_stuck = False
        self._save_blocked = False
        self.delivery = Delivery()
        self.base_frame = str(g['base_frame'])
        self._load_state()

        self.active = bool(g['start_active'])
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
        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self.pub_capability = self.create_publisher(VehicleCapability, '~/capability', latched)
        self._capability = None

        self.create_service(SetBool, '~/set_active', self.srv_set_active)
        self.create_service(Trigger, '~/reset', self.srv_reset)

        self.create_timer(1.0 / PUBLISH_HZ, self.on_publish_tick)
        self.create_timer(1.0, self.on_diagnostics)
        self.create_timer(1.0, self.publish_capability)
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

    def on_delivery(self, msg):
        sample = self.delivery.accept(msg, self._now())
        if sample is not None:
            self.core.external_history = True
            self.core.record_command(*sample)
        if not self.delivery.fresh(self._now()):
            self.out_steer = self.out_drive = 0.0

    def on_odom(self, msg):
        now = self._now()
        if not self.health.accept(msg, now):
            self.core.pause_learning(now)
            self.out_steer = self.out_drive = 0.0
            return
        if self.health.restarted:
            self.health.restarted = False
            self._restart_clock()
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
            z=pose.position.z, fwd=forward_axis(q.x, q.y, q.z, q.w), latency=now - t)
        self.out_steer, self.out_drive = out.steer, out.drive
        self.on_publish_tick()                         # out now, not at the next tick
        for what, happened in self.core.events:      # what learning settled or re-opened
            self.get_logger().info(f'{what}: {happened}')
        self.core.events.clear()
        self._publish_debug(t, cmd_v, cmd_w, out)
        self.publish_capability(only_if_changed=True)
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
        stuck = self.core.start_abandoned
        if stuck and not self._warned_stuck:
            self.get_logger().warn(
                f"no motion {'forward' if stuck > 0 else 'in reverse'} at the start ceiling, start after "
                'start: lifted, wedged or no drive? No propulsion until asked to stop or go the other way.')
        self._warned_stuck = bool(stuck)

    # -- outputs -----------------------------------------------------------

    def _publish_debug(self, t, cmd_v, cmd_w, out):
        c = self.core
        row = dict(t=t, cmd_v=cmd_v, cmd_w=cmd_w, v=out.v, psidot=out.psidot, grade=c.grade,
                   steer=out.steer, drive=out.drive, qs=c.qs, hold=c._hold_wire, iw=c.iw,
                   mode=float(MODES.index(c.mode)), rolling=float(c.rolling),
                   stalled=float(out.stalled), learning=float(out.learning),
                   overspeed=float(bool(c._overspeed_dir)),
                   v_pred=c._v_pred, v_guess=c._gv,
                   g_sd=math.sqrt(c._ground_P[c._roll_dir or 1.0]),
                   fwd_w0=c.ground(1.0), fwd_w1=c.drag[1.0], rev_w0=c.ground(-1.0), rev_w1=c.drag[-1.0],
                   b_fwd=c.b[1.0], b_rev=c.b[-1.0], lag=c._glag)
        msg = Float64MultiArray(data=[float(v) for v in row.values()])
        msg.layout.dim = [MultiArrayDimension(label=','.join(row), size=len(row),
                                              stride=len(row))]
        self.pub_debug.publish(msg)

    def publish_capability(self, only_if_changed=False):
        """What was learned, for planners: every second, and on change (a
        radius move over 1%, a confirmation, a new surface measurement)."""
        cap = self.core.capability()
        last = self._capability
        if only_if_changed and last is not None and all(
                math.isclose(cap[k], last[k], rel_tol=0.01 if k.startswith('min_turning_radius') else 0.0)
                for k in cap):
            return
        self._capability = cap
        msg = VehicleCapability(**{k: (v if isinstance(v, bool) else float(v)) for k, v in cap.items()})
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        self.pub_capability.publish(msg)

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
        """Publish the outputs (after each odometry step, and at PUBLISH_HZ so the driver's input
        timeout never expires mid-drive), or zeros when odometry or commands are stale."""
        if not self.active:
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
        """Explicit zero rather than waiting for the driver's 0.25 s input timeout
        (and behind it the Pico's 0.5 s deadman)."""
        self.pub_steer.publish(Float32(data=0.0))
        self.pub_drive.publish(Float32(data=0.0))

    # -- services ----------------------------------------------------------

    def srv_set_active(self, req, resp):
        self.active = bool(req.data)
        if not self.active:
            self._zero_burst()
        resp.success = True
        resp.message = 'ACTIVE' if self.active else 'PASSIVE'
        self.get_logger().info(f'mode -> {resp.message}')
        return resp

    def srv_reset(self, _req, resp):
        # Forgetting the model must not destroy what was learned: the next
        # save would write the fresh one over the profile.
        self._set_aside('reset', 'is kept: the model was reset')
        self.core.reset()
        self.health = OdomHealth(self.health.max_age, self.health.odom_frame, self.health.base_frame)
        self.delivery = Delivery()
        self.last_cmd_t = self.last_odom_t = None
        self.cmd_v = self.cmd_w = self.out_steer = self.out_drive = 0.0
        self.active = False
        self._zero_burst()
        resp.success = True
        resp.message = 'learner reset; mode PASSIVE'
        self.get_logger().info(resp.message)
        return resp

    def _restart_clock(self):
        """The ROS clock went back and has run forward again (input_health): every stamp
        the learner and the delivery check hold is on the old time base. Start them again
        as after a restart -- what was learned is kept (the live model if it would be saved,
        else the profile on disk)."""
        self.get_logger().warn('the clock went back and runs forward again: restarting the learner '
                               'on the new time (what it learned is kept)')
        saved = self.core.state() if self.core.plausible() else None
        self.core.reset()
        if saved is None or not self.core.load_state(saved):
            self._load_state()
        self.delivery = Delivery()

    # -- persistence -------------------------------------------------------

    def _load_state(self):
        """Warm start, so the car is not relearned from scratch each boot. A
        profile that cannot be read or does not load is moved aside, never
        left for the next save to overwrite: it may hold hours of learning."""
        try:
            with open(self.state_file) as fh:
                data = yaml.safe_load(fh)
        except FileNotFoundError:
            return
        except Exception as exc:
            self._set_aside('rejected', f'is unreadable ({exc})')
            return
        try:
            loaded = self.core.load_state(data)
        except Exception as exc:                      # a profile must never crash the start
            self.core.reset()
            self._set_aside('rejected', f'could not be loaded ({exc!r}); starting from the priors')
            return
        if loaded:
            r = self.core.turning.min_turning_radius(self.core.model)
            self.get_logger().info(
                f'restored model from {self.state_file} '
                f'(turning radius {r:.3f} m, '
                f'full lock {"measured" if self.core.turning.confirmed else "from the steering model"})')
        else:
            self._set_aside('rejected', 'failed validation; starting from the priors')

    def _set_aside(self, tag, why):
        """Move the profile to <state_file>.<tag>-<UTC time>. If it cannot be
        moved, nothing is saved from now on rather than overwrite it."""
        aside = f"{self.state_file}.{tag}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        try:
            os.replace(self.state_file, aside)
        except FileNotFoundError:
            return
        except OSError as exc:
            self._save_blocked = True
            self.get_logger().error(f'profile {self.state_file} {why}, but could not be moved '
                                    f'aside ({exc}): not saving over it')
            return
        self.get_logger().warn(f'profile {self.state_file} {why}: moved to {aside}')

    def save_state(self):
        """Atomic write: a half-written state file must never load."""
        if self.core.phase != RUN or self._save_blocked:
            return
        if not self.core.plausible():
            # Only what the next start will load: a model learned while an
            # actuator was dead would make a wiring fault permanent.
            if not self._warned_implausible:
                self.get_logger().warn(
                    'learned state would not load again '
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
        if not self._odom_fresh():
            status.level, status.message = DiagnosticStatus.ERROR, 'no odometry'
        elif not self.delivery.fresh(self._now()):
            status.level, status.message = DiagnosticStatus.ERROR, 'actuator delivery unavailable'
        elif self.core.steering_fault:
            status.level = DiagnosticStatus.ERROR
            status.message = 'steering gain collapsed - check the servo'
        elif not self.active:
            status.level, status.message = DiagnosticStatus.OK, 'PASSIVE'
        elif not self._cmd_fresh():
            status.level, status.message = DiagnosticStatus.WARN, 'waiting for velocity command'
        elif self.core.phase != RUN:
            status.level = DiagnosticStatus.WARN
            status.message = f'phase {self.core.phase}'
        elif self.core.start_abandoned:
            status.level = DiagnosticStatus.WARN
            status.message = 'ACTIVE (stuck: gave up starting; asked to stop or go the other way, it tries again)'
        else:
            status.level = DiagnosticStatus.OK
            status.message = f'ACTIVE ({self.core.mode})'
        c = self.core
        creep, launch = c.creep_speed(), c.launch_duration()

        def throttle(d):
            return (f'ground {c.ground(d):.3f} (sd {math.sqrt(c._ground_P[d]):.3f}) drag {c.drag[d]:.3f}/(m/s) '
                    f'b {c.b[d]:.1f} m/s^2 per wire, breakaway {c._k[d]:.2f} x ground')
        pairs = {
            'active': str(self.active),
            'phase': c.phase,
            'speed': f'v={c.v:.3f} v_op={c.v_op:.3f}',
            'grade': f'{GRAVITY * c.grade:+.3f} m/s^2',
            'steering_model': (f'fwd L{m.a0l:.2f} R{m.a0r:.2f} rev L{m.a0l_rev:.2f} '
                               f'R{m.a0r_rev:.2f} a1={m.a1:+.3f} a2={m.a2:+.2f} n={m.n_lat}'),
            'mode': c.mode,
            'response': (f'steering delay {c.lat_delay:.2f} s, throttle delay {c._glag:.2f} s, '
                         f'odometry age {c.odom_latency:.3f} s'),
            'stopping': ' '.join(
                f"{kind} {name} {v:.2f}" if (v := c.stopping.decel(kind, d)) else f'{kind} {name} -'
                for kind in ('coast', 'brake') for name, d in (('fwd', 1.0), ('rev', -1.0)))
                + f" m/s^2; reversals {'coast' if c.stopping.coast_is_quicker(1.0, c.v_op or 0.3) else 'brake'}",
            'throttle_fwd': throttle(1.0),
            'throttle_rev': throttle(-1.0),
            'overspeed_trips': str(c.n_overspeed),
            'steering_ready': str(c.ready_lat),
            'min_turning_radius': f'{c.turning.min_turning_radius(m):.3f}',
            'lock_radii': ' '.join(f"{k}={r:.2f}{'' if seen else '(model)'}"
                                   f"{'(settled)' if c.turning.beliefs[k].settled else ''}"
                                   for k, (r, seen) in c.turning.radii(m).items()),
            'surface': (f"creep={'%.3f' % creep if creep else '-'} "
                        f"launch={'%.2f' % launch if launch else '-'}"),
            'trim': ' '.join(f'{k}={v:+.3f}' for k, v in sorted(c.trim_cells().items())) or 'none',
            'odometry': self.health.reason,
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
    """Write YAML so that a crash or power cut never leaves a half-written
    file: the data is on disk before the rename, the rename before return."""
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


def main(args=None):
    # rclpy's own SIGINT/SIGTERM handlers shut the context down before the
    # code below runs, and a publisher of a shut-down context cannot send the
    # stop. Here both signals end the spin with the context still alive.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = AckermannAdaptiveController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Stop the car first (passive: someone else drives), then keep what
        # was learned.
        try:
            if node.active:
                node._zero_burst()
        except Exception as exc:
            node.get_logger().error(f'at shutdown, could not send the stop: {exc}')
        try:
            node.save_state()
        except Exception as exc:
            node.get_logger().error(f'at shutdown, could not save the model: {exc}')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
