# Copyright 2026 Lucas Foulkes
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE file or at https://opensource.org/licenses/MIT.

"""grade_estimator: odometry + accelerometer -> /grade.

Publishes geometry_msgs/Vector3Stamped on /grade for every odometry sample:
x = gravity's acceleration along the track (m/s^2, positive pushes the car
forward), header.stamp = the odometry stamp it applies to. The math is in
grade.GradeEstimator. An odometry sample waits up to ACCEL_WAIT for the
accelerometer samples up to its own stamp (rclpy takes one message per
subscription per wake-up, so a burst would otherwise straddle it).
"""

import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
import tf2_ros

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Vector3Stamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu

from .grade import GradeEstimator, rotation
from .motion import forward_axis


ACCEL_WAIT = 0.03    # s an odometry sample waits for the accelerometer to catch up
ACCEL_ALIVE = 0.5    # s: an accelerometer further behind than this is not waited for


def _stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class GradeEstimatorNode(Node):

    def __init__(self):
        super().__init__('grade_estimator')
        p = self.declare_parameters('', [
            ('odom_topic', '/odom'),
            # Only linear_acceleration is used; empty: odometry pitch only.
            ('accel_topic', '/camera/camera/accel/sample'),
            ('base_frame', 'base_link'),
        ])
        g = {d.name: d.value for d in p}
        self.base_frame = str(g['base_frame'])
        self.est = GradeEstimator()
        self.last_odom_t = None
        self._accel_t = None        # newest accelerometer stamp
        self._pending = None        # (odometry message, wall time) awaiting the accelerometer
        sensor_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                                durability=DurabilityPolicy.VOLATILE,
                                history=HistoryPolicy.KEEP_LAST, depth=10)
        self.pub = self.create_publisher(Vector3Stamped, '/grade', 10)
        self.pub_diag = self.create_publisher(DiagnosticArray, '/diagnostics', 1)
        if g['accel_topic']:
            # The mount is a static transform: look it up once, then stop listening.
            self._tf = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(self._tf, self)
            self._tf_tried = 0.0
            # Created before the odometry subscription: when both are ready,
            # the executor serves the accelerometer first, so an odometry
            # sample sees the accelerometer samples up to its own stamp.
            accel_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                                   durability=DurabilityPolicy.VOLATILE,
                                   history=HistoryPolicy.KEEP_LAST, depth=100)
            self.create_subscription(Imu, g['accel_topic'], self.on_accel, accel_qos)
        self.create_subscription(Odometry, g['odom_topic'], self.on_odom, sensor_qos)
        self.create_timer(1.0, self.on_diagnostics)
        self.create_timer(0.01, self._on_wait_tick)
        self.get_logger().info(f"odom={g['odom_topic']} accel={g['accel_topic'] or '-'} -> /grade")

    def on_accel(self, msg):
        accel = self.est.accel
        if accel.mount is None:
            if time.monotonic() - self._tf_tried < 0.5:
                return
            self._tf_tried = time.monotonic()
            try:
                tf = self._tf.lookup_transform(self.base_frame, msg.header.frame_id,
                                               rclpy.time.Time())
            except tf2_ros.TransformException:
                return
            q = tf.transform.rotation
            accel.mount = rotation(q.x, q.y, q.z, q.w)
            self._tf_listener.unregister()
            self.get_logger().info(f'accelerometer mount {msg.header.frame_id} -> {self.base_frame} found')
        a = msg.linear_acceleration
        stamp = _stamp(msg)
        self.est.add_accel(stamp, a.x, a.y, a.z)
        self._accel_t = stamp if self._accel_t is None else max(self._accel_t, stamp)
        if self._pending is not None and stamp >= _stamp(self._pending[0]):
            self._flush()

    def _flush(self):
        pending, self._pending = self._pending, None
        if pending is not None:
            self._estimate(pending[0])

    def _on_wait_tick(self):
        if self._pending is not None and time.monotonic() - self._pending[1] >= ACCEL_WAIT:
            self._flush()

    def on_odom(self, msg):
        self._flush()
        t = _stamp(msg)
        if (self.est.accel.mount is not None and self._accel_t is not None
                and 0.0 < t - self._accel_t < ACCEL_ALIVE):
            self._pending = (msg, time.monotonic())
            return
        self._estimate(msg)

    def _estimate(self, msg):
        pose = msg.pose.pose
        q = pose.orientation
        # Yaw only feeds the unused yaw rate; the along-track speed is 3D.
        g_along = self.est.update(_stamp(msg), pose.position.x, pose.position.y,
                                  pose.position.z, 0.0, forward_axis(q.x, q.y, q.z, q.w))
        if g_along is None:
            return
        self.last_odom_t = time.monotonic()
        out = Vector3Stamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.base_frame
        out.vector.x = float(g_along)
        self.pub.publish(out)

    def on_diagnostics(self):
        accel = self.est.accel
        status = DiagnosticStatus(name='grade_estimator', hardware_id='ackermann')
        if self.last_odom_t is None or time.monotonic() - self.last_odom_t > 1.0:
            status.level, status.message = DiagnosticStatus.ERROR, 'no odometry: /grade not published'
        elif self.est.from_accelerometer:
            status.level, status.message = DiagnosticStatus.OK, 'accelerometer'
        else:
            status.level, status.message = DiagnosticStatus.WARN, 'odometry pitch (accelerometer unavailable)'
        pairs = {
            'source': 'accelerometer' if self.est.from_accelerometer else 'odometry',
            'grade': f'{self.est.grade:+.3f}',
            'mount': 'found' if accel.mount else 'waiting for TF',
            'calibrated': str(accel.scale is not None),
            'scale': f'{accel.scale:.3f}' if accel.scale else '-',
        }
        status.values = [KeyValue(key=k, value=v) for k, v in pairs.items()]
        arr = DiagnosticArray(status=[status])
        arr.header.stamp = self.get_clock().now().to_msg()
        self.pub_diag.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = GradeEstimatorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
