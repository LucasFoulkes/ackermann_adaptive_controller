"""The ROS node: startup, and delivery loss stopping actuation and learning."""
import time

import pytest

rclpy = pytest.importorskip('rclpy')


@pytest.fixture
def node(tmp_path, monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', '175')
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    from ackermann_adaptive_controller.node import AckermannAdaptiveController
    rclpy.init(args=['--ros-args', '-p', 'start_active:=false', '-p',
                     'state_file:=' + str(tmp_path / 'state.yaml'),
                     '-p', 'launch_effort_limit:=0.85'])
    n = AckermannAdaptiveController()
    yield n
    n.destroy_node()
    rclpy.shutdown()


def test_native_startup(node):
    assert not node.active and node.pub_stalled is not None
    assert node.core.policy.launch_effort_limit == 0.85
    assert node.capability.targets == [('/planner_server', 'GridBased.minimum_turning_radius')]
    assert not node.has_parameter('validate_lon')


def test_delivery_loss_stops_actuation_and_learning(node):
    from ackermann_interfaces.msg import ActuatorState
    from nav_msgs.msg import Odometry

    def stamped(msg):
        msg.header.stamp = node.get_clock().now().to_msg()
        return msg

    def odom():
        m = stamped(Odometry())
        m.header.frame_id, m.child_frame_id = 'odom', 'base_link'
        m.pose.pose.orientation.w = 1.0
        return m

    def delivered(connected=True):
        return stamped(ActuatorState(connected=connected, steering_active=True,
                                     throttle_active=True, steering=0.1, throttle=0.2))

    node.out_drive = 0.3
    node.on_odom(odom())                                  # nothing delivered yet
    assert node.out_drive == 0.0 and node.core.twist.t is None
    node.on_delivery(delivered())
    time.sleep(0.01)
    node.on_odom(odom())
    assert node.core.twist.t is not None                  # the core ran
    node.on_delivery(delivered(connected=False))
    seen = node.core.twist.t
    time.sleep(0.01)
    node.out_drive = 0.3
    node.on_odom(odom())
    assert node.out_drive == 0.0 and node.core.twist.t == seen
    assert node.core._learning_after > seen               # learning suspended


def test_the_accelerometer_waits_for_its_mount_transform(node):
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import Imu
    msg = Imu()
    msg.header.frame_id = 'camera_accel_optical_frame'
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.linear_acceleration.y = -9.81
    node.on_accel(msg)
    assert node.accel.mount is None                     # no TF yet: IMU unused
    tf = TransformStamped()
    tf.header.frame_id, tf.child_frame_id = 'base_link', 'camera_accel_optical_frame'
    tf.transform.rotation.x, tf.transform.rotation.y = -0.5, 0.5
    tf.transform.rotation.z, tf.transform.rotation.w = -0.5, 0.5
    node._tf.set_transform_static(tf, 'test')
    node._tf_tried = 0.0
    node.on_accel(msg)
    assert node.accel.mount is not None and len(node.accel._pending) == 1
