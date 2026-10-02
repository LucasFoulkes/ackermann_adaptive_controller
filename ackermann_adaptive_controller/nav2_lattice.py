"""Motion primitives for Nav2's State Lattice planner, for a car that turns
tighter one way than the other.

nav2_smac_planner's SmacPlannerLattice plans with the moves in a JSON file
(lattice_metadata + primitives). Nav2's own generator builds three quadrants
by mirroring the first, which swaps left and right; here every heading is
generated directly, arcs curving left at the left radius and arcs curving
right at the right one.

The planner reverses by driving the forward primitives of the opposite
heading backwards, so an arc that curves left in the direction of travel is,
in reverse, steered right: travel_radii() maps the four measured cells
(travel direction x steering side) onto the file's two sides.

Of the radii, stock Nav2 (apt) reads only lattice_metadata.turning_radius:
the wider side, for its Reeds-Shepp goal approach and heuristic. The left and
right radii and the four cells (steering_radii) go in too, as a record of what
the file was built for: the bridge reads steering_radii back to know whether
the planner's file is current.
"""
import json
import math
import os
from pathlib import Path

# Nav2's 16 headings: the grid directions (1,0), (2,1), (1,1), (1,2) and their
# quarter turns, so every straight move ends on a cell.
_OCTANT = ((1, 0), (2, 1), (1, 1), (1, 2))


def _quarter_turns(x, y, k):
    for _ in range(k):
        x, y = -y, x
    return x, y


CELLS = [_quarter_turns(x, y, k) for k in range(4) for x, y in _OCTANT]
HEADINGS = [math.atan2(y, x) % (2.0 * math.pi) for x, y in CELLS]
SMALLEST_TURN = min(abs(math.remainder(HEADINGS[i + 1] - HEADINGS[i], 2.0 * math.pi))
                    for i in range(len(HEADINGS) - 1))


def travel_radii(forward_left, forward_right, reverse_left, reverse_right):
    """(left, right) radius of the arcs that curve that way in the direction
    of travel. Steering sides are the car's (left: yaw rate / speed > 0);
    backing up, a left-curving path needs the wheels turned right."""
    return max(forward_left, reverse_right), max(forward_right, reverse_left)


def _turn(start, end, point, min_radius):
    """The shortest arc-plus-straight from (0, 0) at heading `start` to `point`
    at heading `end`, or None if it would need a radius under min_radius.
    Returns (radius, straight_first, straight, arc)."""
    delta = math.remainder(end - start, 2.0 * math.pi)
    d1 = (math.cos(start), math.sin(start))
    d2 = (math.cos(end), math.sin(end))
    det = d1[0] * d2[1] - d1[1] * d2[0]
    # The two heading lines meet s along the start one and u before the end.
    s = (point[0] * d2[1] - point[1] * d2[0]) / det
    u = (d1[0] * point[1] - d1[1] * point[0]) / det
    if s <= 0.0 or u <= 0.0:
        return None
    radius = min(s, u) / math.tan(abs(delta) / 2.0)
    if radius < min_radius - 1e-9:
        return None
    return radius, s > u, abs(s - u), radius * abs(delta)


def _poses(start, end, point, radius, straight_first, straight, arc, resolution):
    """Poses every ~resolution along the move, the end one exact."""
    total = straight + arc
    n = max(1, math.ceil(total / resolution - 1e-9))
    side = 1.0 if math.remainder(end - start, 2.0 * math.pi) > 0.0 else -1.0
    a_heading = start
    a = (straight * math.cos(start), straight * math.sin(start)) if straight_first else (0.0, 0.0)
    center = (a[0] - side * radius * math.sin(a_heading), a[1] + side * radius * math.cos(a_heading))
    out = []
    for k in range(1, n):
        d = total * k / n
        if straight_first and d <= straight:
            x, y, yaw = d * math.cos(start), d * math.sin(start), start
        elif not straight_first and d > arc:
            e = d - arc
            x, y, yaw = point[0] - (straight - e) * math.cos(end), point[1] - (straight - e) * math.sin(end), end
        else:
            yaw = a_heading + side * ((d - straight) if straight_first else d) / radius
            x = center[0] + side * radius * math.sin(yaw)
            y = center[1] - side * radius * math.cos(yaw)
        out.append([round(x, 5), round(y, 5), yaw % (2.0 * math.pi)])
    out.append([round(point[0], 5), round(point[1], 5), end % (2.0 * math.pi)])
    return out


CELLS_ORDER = ('forward_left', 'forward_right', 'reverse_left', 'reverse_right')


def generate(steering, resolution):
    """The lattice as Nav2 reads it, for a car with these full-lock radii
    (``steering``: CELLS_ORDER -> m): per heading a straight move and one arc
    each way to the neighbouring heading, each the shortest that ends on a
    cell with at least that travel side's radius."""
    if set(steering) != set(CELLS_ORDER) or not all(r > 0.0 for r in steering.values()) \
            or not resolution > 0.0:
        raise ValueError('four positive radii and a positive resolution are needed')
    left_radius, right_radius = travel_radii(**steering)
    reach = math.ceil(3.0 * max(left_radius, right_radius) / resolution)
    straight_min = min(left_radius, right_radius) * SMALLEST_TURN
    primitives = []
    for i, start in enumerate(HEADINGS):
        cx, cy = CELLS[i]
        k = max(1, math.ceil(straight_min / (resolution * math.hypot(cx, cy)) - 1e-9))
        length = k * resolution * math.hypot(cx, cy)
        point = (k * cx * resolution, k * cy * resolution)
        moves = [(i, dict(left_turn=True, trajectory_radius=0.0, trajectory_length=length,
                          arc_length=0.0, straight_length=length,
                          poses=_poses(start, start, point, 0.0, True, length, 0.0, resolution)))]
        for step, radius in ((-1, right_radius), (1, left_radius)):
            j = (i + step) % len(HEADINGS)
            best = None
            for gx in range(-reach, reach + 1):
                for gy in range(-reach, reach + 1):
                    p = (gx * resolution, gy * resolution)
                    turn = _turn(start, HEADINGS[j], p, radius)
                    if turn is not None:
                        key = (turn[2] + turn[3], turn[2])
                        if best is None or key < best[0]:
                            best = (key, p, turn)
            if best is None:
                raise ValueError(f'no {"left" if step > 0 else "right"} turn from heading {i}')
            _, p, (r, straight_first, straight, arc) = best
            moves.append((j, dict(left_turn=step > 0, trajectory_radius=round(r, 5),
                                  trajectory_length=round(straight + arc, 5), arc_length=round(arc, 5),
                                  straight_length=round(straight, 5),
                                  poses=_poses(start, HEADINGS[j], p, r, straight_first, straight, arc,
                                               resolution))))
        for j, move in moves:
            primitives.append(dict(trajectory_id=len(primitives), start_angle_index=i, end_angle_index=j,
                                   **move))
    return dict(
        version=1.0,
        lattice_metadata=dict(
            motion_model='ackermann',
            # Of the radii Nav2 reads only this: one for its Reeds-Shepp goal approach
            # and heuristic -- the wider side, which both sides can drive. The
            # rest records what the file was built for (nav2_capability reads
            # steering_radii back).
            turning_radius=max(left_radius, right_radius),
            left_turning_radius=left_radius, right_turning_radius=right_radius,
            steering_radii={cell: steering[cell] for cell in CELLS_ORDER},
            grid_resolution=resolution, stopping_threshold=5,
            num_of_headings=len(HEADINGS), heading_angles=HEADINGS,
            number_of_trajectories=len(primitives)),
        primitives=primitives)


def write(steering, resolution, directory):
    """Generate and write the lattice atomically; return its path. The name
    carries the radii, so a new file is a new parameter value (Nav2 reloads
    lattice_filepath when it changes). Older files beyond the last few are
    removed."""
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    radii = '_'.join(f'{steering[cell]:.3f}' for cell in CELLS_ORDER)
    path = directory / f'lattice_{radii}_{resolution:.3f}.json'
    if not path.exists():
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(generate(steering, resolution)))
        os.replace(tmp, path)
    os.utime(path)
    old = sorted(directory.glob('lattice_*.json'), key=lambda f: f.stat().st_mtime)[:-5]
    for f in old:
        f.unlink(missing_ok=True)
    return str(path)
