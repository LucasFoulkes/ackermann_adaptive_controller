"""Push a VehicleCapability to Nav2's parameters: turning limits, and what
the surface allows (slowest holdable speed, launch time). Navigation keeps
its configured values as floors; learned values only raise them. No ROS
node here; nav2_capability_bridge.py is the node around it."""
import json
import math
import os
import time

from rcl_interfaces.msg import ParameterType
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient

from . import nav2_lattice

RETRY = 2.0          # s before an unanswered request is re-sent
VERIFY_EVERY = 30.0  # s between read-backs of a confirmed value


class _ParameterPusher:
    """Set parameters (doubles, or strings) on Nav2 servers, confirm them, and re-verify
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
            # Drop it before cancelling: cancel() runs the done callback at once.
            del self._in_flight[key]
            pending[0].cancel()
        client = self._clients.get(server)
        if client is None:
            client = self._clients[server] = self._make_client(self.node, server)
        if not client.services_are_ready():
            return
        future = request(client)
        self._in_flight[key] = (future, time.monotonic())

        def done(f):
            if f.cancelled() or self._in_flight.get(key, (None,))[0] is not f:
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
            if len(values) == 1 and values[0].type == ParameterType.PARAMETER_STRING:
                on_value(values[0].string_value)
                return
            if (len(values) != 1 or values[0].type != ParameterType.PARAMETER_DOUBLE
                    or not math.isfinite(values[0].double_value)):
                raise RuntimeError('not a finite double or a string')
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
            shown = value if isinstance(value, str) else f'{value:.3f} {unit}'
            self.node.get_logger().info(f'confirmed learned limit {target[0]} {target[1]}={shown}')
        parameter = (Parameter(target[1], Parameter.Type.STRING, value) if isinstance(value, str)
                     else Parameter(target[1], Parameter.Type.DOUBLE, float(value)))
        self._call(target, target[0], lambda c: c.set_parameters([parameter]), acknowledged)

    def _verify(self, target):
        def check(actual):
            expected = self.confirmed[target]
            if (actual == expected if isinstance(expected, str) else
                    not isinstance(actual, str) and math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6)):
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

    def tick(self, creep, launch):
        """``creep`` (m/s, already capped at the operating speed) and
        ``launch`` (s per start) as VehicleCapability carries them, 0 when
        unknown."""
        if not self.enabled:
            return
        for target in self.speed_targets + [t for t in (self.stuck_target, self.movement_target) if t]:
            if target not in self.baseline:
                self._read(target, lambda v, t=target: self.baseline.__setitem__(t, v))
        for target in self.speed_targets:
            if target in self.baseline:
                floor = self.baseline[target]
                value = max(floor, creep) if creep > 0.0 else floor
                self._push(target, value, lambda prev, v=value: abs(v - prev) >= 0.02, 'm/s')
        if self.stuck_target in self.baseline:
            floor = value = self.baseline[self.stuck_target]
            if launch > 0.0:
                # Two starts (each budgeting half the response delay) are
                # not stuck yet, but stay inside the movement window.
                value = max(floor, 2.0 * launch)
                if self.movement_target in self.baseline:
                    value = min(value, max(floor, 0.8 * self.baseline[self.movement_target]))
            self._push(self.stuck_target, value, lambda prev, v=value: abs(v - prev) >= 0.5, 's')


class TurningCapability(_ParameterPusher):
    """Push the learned turning limits per travel direction and side.

    The follower gets each side's physical full-lock radius
    (<controller_radius_param>_<side>). The planner gets a State Lattice
    whose left and right arcs use the travel-frame radii (nav2_lattice.
    travel_radii) times radius_push_margin: a new file next to the one it
    was launched with, at that file's resolution, set as its lattice
    parameter. Each side changes Nav2 only when it moves by the change
    thresholds. A side not yet driven at lock is the steering model's
    prediction."""

    SIDES = ('forward_left', 'forward_right', 'reverse_left', 'reverse_right')

    def __init__(self, node, parameters, make_client=AsyncParameterClient):
        super().__init__(node, make_client)
        self.enabled = bool(parameters['publish_turning_radius'])
        server, prefix = str(parameters['controller_server']), str(parameters['controller_radius_param'])
        self.follower = {side: (server, f'{prefix}_{side}') for side in self.SIDES} if server and prefix else {}
        server, name = str(parameters['planner_server']), str(parameters['planner_lattice_param'])
        self.planner = (server, name) if server and name else None
        self.alpha = float(parameters['radius_filter_alpha'])
        self.relative = float(parameters['radius_rel_change'])
        self.absolute = float(parameters['radius_abs_change'])
        self.margin = float(parameters['radius_push_margin'])
        self.filtered = {}
        self.lattice = None        # (left, right, path) of the planner's lattice
        self.lattice_home = None   # (directory, resolution) of the launch's lattice
        if not 0 < self.alpha <= 1 or min(self.relative, self.absolute) < 0 or not self.margin > 0:
            raise ValueError('invalid turning capability filter/change/margin parameters')

    def _moved(self, new, old):
        return abs(new - old) >= max(self.absolute, self.relative * old)

    def tick(self, radii):
        """``radii``: side -> full-lock radius (m), as VehicleCapability carries them."""
        if set(radii) != set(self.SIDES) or not all(math.isfinite(r) and r > 0 for r in radii.values()):
            return
        for side, raw in radii.items():
            f = self.filtered.get(side)
            self.filtered[side] = raw if f is None else f + self.alpha * (raw - f)
        if not self.enabled:
            return
        for side, target in self.follower.items():
            value = self.filtered[side]
            self._push(target, value, lambda prev, v=value: self._moved(v, prev))
        if self.planner is not None:
            self._plan()

    def _plan(self):
        if self.lattice_home is None:
            self._read(self.planner, self._launched_with)
            return
        left, right = (self.margin * r for r in nav2_lattice.travel_radii(
            *(self.filtered[side] for side in self.SIDES)))
        if self.lattice is None or self._moved(left, self.lattice[0]) or self._moved(right, self.lattice[1]):
            path = nav2_lattice.write(left, right, self.lattice_home[1], self.lattice_home[0])
            self.lattice = (left, right, path)
        path = self.lattice[2]
        self._push(self.planner, path, lambda prev: prev != path)

    def _launched_with(self, path):
        """The planner's lattice file: where and at what resolution to write
        new ones, and (if one of ours) the radii it already has."""
        if not isinstance(path, str) or not path:
            raise RuntimeError('the planner has no lattice file')
        with open(path) as fh:
            meta = json.load(fh)['lattice_metadata']
        self.lattice_home = (os.path.dirname(path), float(meta['grid_resolution']))
        if 'left_turning_radius' in meta and 'right_turning_radius' in meta:
            self.lattice = (float(meta['left_turning_radius']), float(meta['right_turning_radius']), path)
            self.confirmed[self.planner] = path
            self.confirmed_at[self.planner] = time.monotonic()
