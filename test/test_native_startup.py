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
    assert not node.active
    assert node.core.policy.launch_effort_limit == 0.85
    assert not node.has_parameter('accel_topic') and not node.has_parameter('planner_server')
    assert not node.has_parameter('validate_lon')
    assert not node.has_parameter('estop_button')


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


def test_the_grade_comes_from_the_odometry_pitch(node):
    import math
    from ackermann_interfaces.msg import ActuatorState
    from nav_msgs.msg import Odometry
    pitch = math.radians(-5.0)                          # REP-103: nose up, a climb
    for _ in range(30):
        d = ActuatorState(connected=True, steering_active=True, throttle_active=True)
        d.header.stamp = node.get_clock().now().to_msg()
        node.on_delivery(d)
        time.sleep(0.05)                                # odometry at 20 Hz
        m = Odometry()
        m.header.stamp = node.get_clock().now().to_msg()
        m.header.frame_id, m.child_frame_id = 'odom', 'base_link'
        m.pose.pose.orientation.y, m.pose.pose.orientation.w = math.sin(pitch / 2), math.cos(pitch / 2)
        node.on_odom(m)
    assert node.core.grade == pytest.approx(-math.sin(math.radians(5.0)), abs=0.002)


def test_capability_is_published_latched_and_on_change(node):
    got = []
    node.pub_capability = type('P', (), {'publish': lambda _, m: got.append(m)})()
    node.publish_capability()
    node.publish_capability(only_if_changed=True)             # nothing changed
    assert len(got) == 1
    assert got[0].min_turning_radius > 0.0 and not got[0].turning_confirmed
    sides = [got[0].min_turning_radius_forward_left, got[0].min_turning_radius_forward_right,
             got[0].min_turning_radius_reverse_left, got[0].min_turning_radius_reverse_right]
    assert min(sides) > 0.0 and max(sides) == pytest.approx(got[0].min_turning_radius, rel=1e-6)
    assert got[0].creep_speed == 0.0 and got[0].launch_time == 0.0   # a fresh car: unknown
    node.core.lunge.vals.extend([0.2] * 10)
    node.core.v_op = 0.3
    node.publish_capability(only_if_changed=True)
    assert len(got) == 2 and got[-1].creep_speed > 0.0


def test_a_profile_is_never_overwritten_unread(tmp_path, monkeypatch):
    """One that does not load is moved aside before the first save; at a
    reset (also the way out of a clock fault) the learned one is too."""
    monkeypatch.setenv('ROS_DOMAIN_ID', '175')
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    from std_srvs.srv import Trigger
    from ackermann_adaptive_controller.core import RUN
    from ackermann_adaptive_controller.node import AckermannAdaptiveController
    profile = tmp_path / 'state.yaml'
    profile.write_text('version: 6\nlateral: [1.2, oops]\n')
    rclpy.init(args=['--ros-args', '-p', 'state_file:=' + str(profile)])
    try:
        n = AckermannAdaptiveController()
        rejected = list(tmp_path.glob('state.yaml.rejected-*'))
        assert len(rejected) == 1 and not profile.exists()
        assert rejected[0].read_text() == 'version: 6\nlateral: [1.2, oops]\n'
        n.core.phase = RUN
        n.save_state()                                         # the priors, in a new file
        saved = profile.read_text()
        n.srv_reset(None, Trigger.Response())
        reset = list(tmp_path.glob('state.yaml.reset-*'))
        assert len(reset) == 1 and reset[0].read_text() == saved and not profile.exists()
        n.destroy_node()
    finally:
        rclpy.shutdown()


def test_the_bridge_starts_with_the_nav2_parameters(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', '175')
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    from ackermann_interfaces.msg import VehicleCapability
    from ackermann_adaptive_controller.nav2_capability_bridge import Nav2CapabilityBridge
    rclpy.init(args=['--ros-args', '-p', 'controller_server:=/controller_server',
                     '-p', 'controller_radius_param:=FollowPath.minimum_turning_radius'])
    try:
        n = Nav2CapabilityBridge()
        assert n.turning.planner == ('/planner_server', 'GridBased.lattice_filepath')
        assert n.turning.follower['reverse_left'] == ('/controller_server',
                                                      'FollowPath.minimum_turning_radius_reverse_left')
        assert n.turning.margin == 1.2 and n.surface.enabled
        n.tick()                                               # nothing learned yet: nothing sent
        n.on_capability(VehicleCapability(min_turning_radius=0.8, min_turning_radius_forward_left=0.5,
                                          min_turning_radius_forward_right=0.8, min_turning_radius_reverse_left=0.6,
                                          min_turning_radius_reverse_right=0.7))
        n.tick()                                               # no Nav2 servers: waits, no crash
        assert n.turning.filtered['forward_left'] == pytest.approx(0.5) and not n.turning.confirmed
        n.destroy_node()
    finally:
        rclpy.shutdown()


def test_a_profile_that_raises_on_load_is_moved_aside(tmp_path, monkeypatch):
    """Whatever load_state does with a profile, the node starts on the priors
    and the file is moved aside (a raise here was a crash loop at every start,
    the file never moved: n_lat: .inf raised OverflowError)."""
    monkeypatch.setenv('ROS_DOMAIN_ID', '175')
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    from ackermann_adaptive_controller import core
    from ackermann_adaptive_controller.node import AckermannAdaptiveController

    def boom(self, d):
        raise ArithmeticError('a profile nobody thought of')
    monkeypatch.setattr(core.AdaptiveCore, 'load_state', boom)
    profile = tmp_path / 'state.yaml'
    profile.write_text('version: 6\n')
    rclpy.init(args=['--ros-args', '-p', 'state_file:=' + str(profile)])
    try:
        n = AckermannAdaptiveController()
        assert len(list(tmp_path.glob('state.yaml.rejected-*'))) == 1 and not profile.exists()
        n.destroy_node()
    finally:
        rclpy.shutdown()
