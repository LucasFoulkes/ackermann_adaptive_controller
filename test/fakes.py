"""Stand-ins for ROS in the tests."""
from concurrent.futures import Future
from types import SimpleNamespace as NS


class FakeParameterClient:
    """Stands in for rclpy's AsyncParameterClient; records (request, future)."""
    def __init__(self, calls):
        self.calls = calls

    def services_are_ready(self):
        return True

    def get_parameters(self, names):
        f = Future(); self.calls.append((NS(names=names), f)); return f

    def set_parameters(self, params):
        f = Future()
        self.calls.append((NS(parameters=[p.to_parameter_msg() for p in params]), f))
        return f


def odom(stamp=10., frame='odom'):
    return NS(header=NS(stamp=NS(sec=int(stamp),nanosec=int(round((stamp%1)*1e9))),frame_id=frame),
              child_frame_id='base_link',pose=NS(pose=NS(position=NS(x=0.,y=0.,z=0.),orientation=NS(x=0.,y=0.,z=0.,w=1.))))
