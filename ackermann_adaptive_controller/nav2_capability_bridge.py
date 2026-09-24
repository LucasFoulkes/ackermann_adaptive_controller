# Copyright 2026 Lucas Foulkes
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE file or at https://opensource.org/licenses/MIT.

"""nav2_capability_bridge: /ackermann_adaptive_controller/capability -> Nav2
parameters (turning limits per direction and side: the follower's radii and
the planner's lattice file; creep-speed and stuck-time floors)."""

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from ackermann_interfaces.msg import VehicleCapability

from .nav2_capability import SurfaceCapability, TurningCapability

CAPABILITY_TOPIC = '/ackermann_adaptive_controller/capability'


class Nav2CapabilityBridge(Node):

    def __init__(self):
        super().__init__('nav2_capability_bridge')
        p = self.declare_parameters('', [
            ('publish_turning_radius', True),
            ('planner_server', '/planner_server'),
            ('planner_lattice_param', 'GridBased.lattice_filepath'),
            ('controller_server', ''),
            # Prefix: <prefix>_forward_left, _forward_right, _reverse_left, _reverse_right.
            ('controller_radius_param', ''),
            ('radius_rel_change', 0.10),
            ('radius_abs_change', 0.05),
            ('radius_push_period', 5.0),
            ('radius_filter_alpha', 0.25),
            # The planner is quoted the learned radii times this. Keep it equal
            # to the controller's radius_push_margin (its launch steering wait
            # and capability_bootstrap use the same band).
            ('radius_push_margin', 1.2),
            ('publish_surface_limits', True),
            ('approach_speed_param', 'FollowPath.min_approach_linear_velocity'),
            ('regulated_min_speed_param', 'FollowPath.regulated_linear_scaling_min_speed'),
            ('stuck_allowance_param', 'progress_checker.stuck_time_allowance'),
            ('movement_allowance_param', 'progress_checker.movement_time_allowance'),
        ])
        g = {d.name: d.value for d in p}
        self.turning = TurningCapability(self, g)
        self.surface = SurfaceCapability(self, g)
        self.latest = None
        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(VehicleCapability, CAPABILITY_TOPIC, self.on_capability, latched)
        self.create_timer(float(g['radius_push_period']), self.tick)
        self.get_logger().info(
            f'{CAPABILITY_TOPIC} -> {sorted(self.turning.follower.values())} {self.turning.planner} '
            f"surface={'on' if self.surface.enabled else 'off'}")

    def on_capability(self, msg):
        self.latest = msg

    def tick(self):
        m = self.latest
        if m is None:
            return
        self.turning.tick({side: float(getattr(m, f'min_turning_radius_{side}'))
                           for side in self.turning.SIDES})
        self.surface.tick(float(m.creep_speed), float(m.launch_time))


def main(args=None):
    rclpy.init(args=args)
    node = Nav2CapabilityBridge()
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
