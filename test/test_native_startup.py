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
    assert not node.has_parameter('accel_topic') and not node.has_parameter('planner_server')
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


def test_odometry_waits_briefly_for_the_grade_of_its_own_stamp(node):
    from geometry_msgs.msg import Vector3Stamped
    from nav_msgs.msg import Odometry
    from ackermann_adaptive_controller.node import _stamp
    ran = []
    node._control = lambda m: ran.append((round(_stamp(m), 3), node._grade_at(_stamp(m))))

    def stamped(m, t):
        m.header.stamp.sec, m.header.stamp.nanosec = int(t), int(round(t % 1 * 1e9))
        return m

    def grade(t, x):
        m = stamped(Vector3Stamped(), t)
        m.vector.x = x
        node.on_grade(m)

    node.on_odom(stamped(Odometry(), 10.0))   # no /grade ever: run at once, grade unknown
    assert ran == [(10.0, None)]
    grade(10.0, 0.5)
    node.on_odom(stamped(Odometry(), 10.1))   # /grade for 10.1 not here yet: wait for it
    assert len(ran) == 1
    grade(10.1, 0.7)
    assert ran[-1] == (10.1, 0.7)
    node.on_odom(stamped(Odometry(), 10.2))
    node._pending = (node._pending[0], 0.0)   # its /grade is late: run on the last one
    node.on_publish_tick()
    assert ran[-1] == (10.2, 0.7)
    node.on_odom(stamped(Odometry(), 11.0))   # the last /grade is 0.9 s old: stale, run now
    assert ran[-1] == (11.0, None)


@pytest.fixture
def grade_node(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', '175')
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    from ackermann_adaptive_controller.grade_estimator import GradeEstimatorNode
    rclpy.init(args=[])
    n = GradeEstimatorNode()
    yield n
    n.destroy_node()
    rclpy.shutdown()


def test_the_accelerometer_waits_for_its_mount_transform(grade_node):
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import Imu
    node = grade_node
    msg = Imu()
    msg.header.frame_id = 'camera_accel_optical_frame'
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.linear_acceleration.y = -9.81
    node.on_accel(msg)
    assert node.est.accel.mount is None                 # no TF yet: IMU unused
    tf = TransformStamped()
    tf.header.frame_id, tf.child_frame_id = 'base_link', 'camera_accel_optical_frame'
    tf.transform.rotation.x, tf.transform.rotation.y = -0.5, 0.5
    tf.transform.rotation.z, tf.transform.rotation.w = -0.5, 0.5
    node._tf.set_transform_static(tf, 'test')
    node._tf_tried = 0.0
    node.on_accel(msg)
    assert node.est.accel.mount is not None and len(node.est.accel._pending) == 1


def test_grade_is_published_with_the_odometry_stamp(grade_node):
    import math
    from nav_msgs.msg import Odometry
    node, got = grade_node, []
    node.pub = type('P', (), {'publish': lambda _, m: got.append(m)})()
    pitch = math.radians(-5.0)                          # REP-103: nose up, a climb
    for i in range(3):
        m = Odometry()
        m.header.stamp.sec, m.header.stamp.nanosec = 10, i * 100_000_000
        m.pose.pose.orientation.y, m.pose.pose.orientation.w = math.sin(pitch / 2), math.cos(pitch / 2)
        node.on_odom(m)
    assert [(m.header.stamp.sec, m.header.stamp.nanosec) for m in got] == [(10, 0), (10, 100_000_000), (10, 200_000_000)]
    assert got[-1].vector.x == pytest.approx(-9.81 * math.sin(math.radians(5.0)), rel=1e-3)


def test_capability_is_published_latched_and_on_change(node):
    got = []
    node.pub_capability = type('P', (), {'publish': lambda _, m: got.append(m)})()
    node.publish_capability()
    node.publish_capability(only_if_changed=True)             # nothing changed
    assert len(got) == 1
    assert got[0].min_turning_radius > 0.0 and not got[0].turning_confirmed
    assert got[0].creep_speed == 0.0 and got[0].launch_time == 0.0   # a fresh car: unknown
    node.core.lunge.vals.extend([0.2] * 10)
    node.core.v_op = 0.3
    node.publish_capability(only_if_changed=True)
    assert len(got) == 2 and got[-1].creep_speed > 0.0


def test_the_bridge_starts_with_the_nav2_parameters(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', '175')
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    from ackermann_interfaces.msg import VehicleCapability
    from ackermann_adaptive_controller.nav2_capability_bridge import Nav2CapabilityBridge
    rclpy.init(args=['--ros-args', '-p', 'controller_server:=/controller_server',
                     '-p', 'controller_radius_param:=FollowPath.minimum_turning_radius'])
    try:
        n = Nav2CapabilityBridge()
        assert n.turning.targets == [('/planner_server', 'GridBased.minimum_turning_radius'),
                                     ('/controller_server', 'FollowPath.minimum_turning_radius')]
        assert n.turning.margin == 1.2 and n.surface.enabled
        n.tick()                                               # nothing learned yet: nothing sent
        n.on_capability(VehicleCapability(min_turning_radius=0.8))
        n.tick()                                               # no Nav2 servers: waits, no crash
        assert n.turning.filtered == pytest.approx(0.8) and not n.turning.confirmed
        n.destroy_node()
    finally:
        rclpy.shutdown()


def test_odometry_waits_for_the_accelerometer_to_reach_its_stamp(grade_node):
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from ackermann_adaptive_controller.grade import rotation
    node, got = grade_node, []
    node._estimate = lambda m: got.append(m.header.stamp.nanosec)
    node.est.accel.mount = rotation(-0.5, 0.5, -0.5, 0.5)

    def at(m, t):
        m.header.stamp.sec, m.header.stamp.nanosec = 10, t
        return m
    node.on_accel(at(Imu(), 0))
    node.on_odom(at(Odometry(), 100_000_000))       # accelerometer behind: wait
    assert got == []
    node.on_accel(at(Imu(), 50_000_000))
    assert got == []
    node.on_accel(at(Imu(), 100_000_000))           # caught up: estimate now
    assert got == [100_000_000]
    node.on_odom(at(Odometry(), 200_000_000))
    node._pending = (node._pending[0], 0.0)         # it never catches up: go anyway
    node._on_wait_tick()
    assert got == [100_000_000, 200_000_000]
