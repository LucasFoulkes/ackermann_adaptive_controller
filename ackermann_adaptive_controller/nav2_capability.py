"""Report learned capability to Nav2: turning limits, and what the current
surface allows (slowest holdable speed, launch time). Navigation keeps its
configured values as floors; learned values only raise them."""
import math
import time

from rcl_interfaces.msg import ParameterType
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from std_msgs.msg import Float32

RETRY = 2.0          # s before an unanswered request is re-sent
VERIFY_EVERY = 30.0  # s between read-backs of a confirmed value


class _ParameterPusher:
    """Set double parameters on Nav2 servers, confirm them, and re-verify
    them now and then: a lifecycle reconfigure silently restores the YAML
    value, and a read-back is how that is noticed."""

    def __init__(self, node, make_client=AsyncParameterClient):
        self.node = node
        self._make_client = make_client
        self._clients = {}
        self._in_flight = {}          # key -> (future, sent_at)
        self.confirmed = {}           # (server, name) -> acknowledged value
        self.confirmed_at = {}

    def _call(self, key, server, request, on_result):
        pending = self._in_flight.get(key)
        if pending is not None:
            if time.monotonic() - pending[1] < RETRY:
                return
            pending[0].cancel()
            del self._in_flight[key]
        client = self._clients.get(server)
        if client is None:
            client = self._clients[server] = self._make_client(self.node, server)
        if not client.services_are_ready():
            return
        future = request(client)
        self._in_flight[key] = (future, time.monotonic())

        def done(f):
            if self._in_flight.get(key, (None,))[0] is not f:
                return
            del self._in_flight[key]
            try:
                on_result(f.result())
            except Exception as exc:
                self.node.get_logger().warn(f'{server} {key[-1]}: {exc}; will retry')
        future.add_done_callback(done)

    def _read(self, target, on_value):
        def got(response):
            values = response.values
            if (len(values) != 1 or values[0].type != ParameterType.PARAMETER_DOUBLE
                    or not math.isfinite(values[0].double_value)):
                raise RuntimeError('not a finite double')
            on_value(values[0].double_value)
        self._call(('read',) + target, target[0],
                   lambda c: c.get_parameters([target[1]]), got)

    def _send(self, target, value, unit='m'):
        def acknowledged(response):
            results = response.results
            if len(results) != 1 or not results[0].successful:
                raise RuntimeError(results[0].reason if results else 'empty response')
            self.confirmed[target] = value
            self.confirmed_at[target] = time.monotonic()
            self.node.get_logger().info(
                f'confirmed learned limit {target[0]} {target[1]}={value:.3f} {unit}')
        self._call(target, target[0], lambda c: c.set_parameters(
            [Parameter(target[1], Parameter.Type.DOUBLE, float(value))]), acknowledged)

    def _verify(self, target):
        def check(actual):
            if math.isclose(actual, self.confirmed[target], rel_tol=1e-6, abs_tol=1e-6):
                self.confirmed_at[target] = time.monotonic()
            else:
                self.confirmed.pop(target, None)      # next tick re-applies it
        self._read(target, check)

    def _push(self, target, value, changed, unit='m'):
        """Send when the value moved enough, else re-verify periodically."""
        previous = self.confirmed.get(target)
        if previous is None or changed(previous):
            self._send(target, value, unit)
        elif time.monotonic() - self.confirmed_at.get(target, 0.0) >= VERIFY_EVERY:
            self._verify(target)


class SurfaceCapability(_ParameterPusher):
    """Tell navigation what the surface under the wheels allows.

    Two learned numbers, both measured at every start: the slowest speed the
    car can hold here (the lunge after breakaway) and how long a start takes.
    Nav2's configured values are read back once and kept as floors, so
    navigation never asks for a creep the car answers with stall-lunge-stall,
    nor calls a normal grass start "stuck".
    """

    def __init__(self, node, parameters, make_client=AsyncParameterClient):
        super().__init__(node, make_client)
        server = str(parameters['controller_server'])
        self.enabled = bool(parameters['publish_surface_limits']) and bool(server)
        self.speed_targets = [(server, str(parameters[k])) for k in
                              ('approach_speed_param', 'regulated_min_speed_param') if parameters[k]]
        self.stuck_target = ((server, str(parameters['stuck_allowance_param']))
                             if parameters['stuck_allowance_param'] else None)
        self.movement_target = ((server, str(parameters['movement_allowance_param']))
                                if parameters['movement_allowance_param'] else None)
        self.baseline = {}

    def tick(self):
        if not self.enabled:
            return
        core = self.node.core
        creep, launch = core.creep_speed(), core.launch_duration()
        for target in self.speed_targets + [t for t in (self.stuck_target, self.movement_target) if t]:
            if target not in self.baseline:
                self._read(target, lambda v, t=target: self.baseline.__setitem__(t, v))
        for target in self.speed_targets:
            if target in self.baseline:
                floor = self.baseline[target]
                # A lunge above the operating speed is the cruise itself.
                value = floor if creep is None else min(max(floor, creep), max(floor, core.v_op or floor))
                self._push(target, value, lambda prev, v=value: abs(v - prev) >= 0.02, 'm/s')
        if self.stuck_target in self.baseline:
            floor = value = self.baseline[self.stuck_target]
            if launch is not None:
                # Two learned launches plus the sensing delay is not stuck yet,
                # but stay inside the movement window.
                value = max(floor, 2.0 * launch + core.lon_delay + core.policy.tau_d)
                if self.movement_target in self.baseline:
                    value = min(value, max(floor, 0.8 * self.baseline[self.movement_target]))
            self._push(self.stuck_target, value, lambda prev, v=value: abs(v - prev) >= 0.5, 's')


class TurningCapability(_ParameterPusher):
    """Push the learned minimum turning radius: the follower gets the physical
    radius, the planner that radius times radius_push_margin. Until turns
    confirm the envelope this is the model's derated radius (larger, so
    conservative); Nav2's YAML carries no fixed radius of its own."""

    def __init__(self, node, parameters, make_client=AsyncParameterClient):
        super().__init__(node, make_client)
        self.enabled = bool(parameters['publish_turning_radius'])
        self.targets = [(str(parameters[s]), str(parameters[p])) for s, p in (
            ('planner_server', 'planner_radius_param'),
            ('controller_server', 'controller_radius_param')) if parameters[s] and parameters[p]]
        self.controller_target = (str(parameters['controller_server']),
                                  str(parameters['controller_radius_param']))
        self.alpha = float(parameters['radius_filter_alpha'])
        self.relative = float(parameters['radius_rel_change'])
        self.absolute = float(parameters['radius_abs_change'])
        self.filtered = None
        if not 0 < self.alpha <= 1 or min(self.relative, self.absolute) < 0:
            raise ValueError('invalid turning capability filter/change thresholds')

    def tick(self):
        core = self.node.core
        raw = core.envelope.min_turning_radius(core.model)
        if not math.isfinite(raw) or raw <= 0:
            return
        self.filtered = raw if self.filtered is None else self.filtered + self.alpha * (raw - self.filtered)
        self.node.pub_radius.publish(Float32(data=float(self.filtered)))
        if not self.enabled:
            return
        for target in self.targets:
            value = self.filtered * (1.0 if target == self.controller_target
                                     else core.policy.radius_push_margin)
            self._push(target, value, lambda prev, v=value: abs(v - prev) >= max(
                self.absolute, self.relative * prev))
