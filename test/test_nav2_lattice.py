"""State Lattice primitives with a left and a right turning radius."""
import json
import math

import pytest

from ackermann_adaptive_controller.nav2_lattice import HEADINGS, generate, travel_radii, write

RES = 0.05


def sides(left, right):
    """Cells for a car whose travel-left arcs are `left` and travel-right `right`
    (reversing along a left-curving arc steers right)."""
    return dict(forward_left=left, reverse_right=left, forward_right=right, reverse_left=right)


def turns(lattice, left):
    return [p for p in lattice['primitives'] if p['arc_length'] > 0 and p['left_turn'] == left]


def test_the_headings_are_nav2s_sixteen_grid_directions():
    expected = sorted(math.atan2(y, x) % (2 * math.pi) for x, y in
                      [(1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1),
                       (-1, 0), (-2, -1), (-1, -1), (-1, -2), (0, -1), (1, -2), (1, -1), (2, -1)])
    assert HEADINGS == pytest.approx(expected)


def test_one_radius_gives_nav2s_own_minimal_turns():
    """nav2_smac_planner's sample 5cm/1m ackermann lattice has these arcs."""
    d = generate(sides(1.0, 1.0), RES)
    by = {(p['start_angle_index'], p['end_angle_index']): p for p in d['primitives']}
    assert by[(0, 1)]['poses'][-1][:2] == pytest.approx([0.55, 0.15])
    assert by[(0, 1)]['trajectory_radius'] == pytest.approx(1.05902, abs=1e-4)
    assert by[(0, 15)]['poses'][-1][:2] == pytest.approx([0.55, -0.15])
    assert by[(1, 2)]['poses'][-1][:2] == pytest.approx([0.35, 0.25])
    assert by[(1, 2)]['trajectory_radius'] == pytest.approx(1.3072, abs=1e-4)


@pytest.mark.parametrize('left,right', [(0.46, 0.97), (1.1, 0.5), (0.7, 0.7)])
def test_every_move_is_drivable_on_its_own_side(left, right):
    d = generate(sides(left, right), RES)
    for p in d['primitives']:
        poses = [[0.0, 0.0, HEADINGS[p['start_angle_index']]]] + p['poses']
        end = poses[-1]
        assert end[0] / RES == pytest.approx(round(end[0] / RES), abs=1e-6)     # ends on a cell
        assert end[1] / RES == pytest.approx(round(end[1] / RES), abs=1e-6)
        assert end[2] == pytest.approx(HEADINGS[p['end_angle_index']])
        limit = 0.0 if p['arc_length'] == 0 else 1.0 / (left if p['left_turn'] else right)
        for a, b in zip(poses, poses[1:]):
            step = math.dist(a[:2], b[:2])
            assert step <= RES + 1e-6
            turn = math.remainder(b[2] - a[2], 2 * math.pi)
            assert abs(turn) <= limit * step + 1e-6                            # no tighter than the side
            assert turn * (1 if p['left_turn'] else -1) >= -1e-9 or limit == 0.0
        assert p['trajectory_length'] == pytest.approx(p['arc_length'] + p['straight_length'], abs=1e-4)


def test_each_side_turns_as_tight_as_it_can():
    d = generate(sides(0.46, 0.97), RES)
    assert min(p['trajectory_radius'] for p in turns(d, True)) < 0.55
    assert all(0.46 <= p['trajectory_radius'] < 0.46 * 1.6 for p in turns(d, True))
    assert all(0.97 <= p['trajectory_radius'] < 0.97 * 1.6 for p in turns(d, False))


def test_the_file_is_what_nav2s_lattice_planner_parses():
    d = generate(sides(0.46, 0.97), RES)
    meta, prims = d['lattice_metadata'], d['primitives']
    assert meta['motion_model'] == 'ackermann' and meta['num_of_headings'] == 16
    assert meta['turning_radius'] == 0.97            # the goal approach: a radius both sides can drive
    assert meta['number_of_trajectories'] == len(prims)
    assert meta['steering_radii'] == sides(0.46, 0.97)      # for the fork's goal approach and smoother
    starts = [p['start_angle_index'] for p in prims]
    assert starts == sorted(starts) and set(starts) == set(range(16))   # grouped by heading, from 0
    assert [p['trajectory_id'] for p in prims] == list(range(len(prims)))


def test_a_quarter_turn_of_the_lattice_is_the_lattice():
    """Built heading by heading, not by mirroring: left stays left."""
    d = generate(sides(0.46, 0.97), RES)
    by = {(p['start_angle_index'], p['end_angle_index']): p for p in d['primitives']}
    for (i, j), p in by.items():
        q = by[((i + 4) % 16, (j + 4) % 16)]
        assert q['left_turn'] == p['left_turn'] and q['trajectory_radius'] == pytest.approx(p['trajectory_radius'])
        x, y = p['poses'][-1][:2]
        assert q['poses'][-1][:2] == pytest.approx([-y, x], abs=1e-6)


def test_the_travel_sides_are_the_wider_cell_that_drives_them():
    d = generate(dict(forward_left=0.5, forward_right=1.0, reverse_left=0.7, reverse_right=0.9), RES)
    meta = d['lattice_metadata']
    assert (meta['left_turning_radius'], meta['right_turning_radius']) == (0.9, 1.0)
    assert all(p['trajectory_radius'] >= 0.9 for p in turns(d, True))


def test_reversing_a_left_curving_arc_steers_right():
    assert travel_radii(forward_left=0.5, forward_right=1.0, reverse_left=0.7, reverse_right=0.9) == (0.9, 1.0)
    assert travel_radii(forward_left=0.5, forward_right=0.6, reverse_left=1.3, reverse_right=0.4) == (0.5, 1.3)


def test_files_are_named_by_their_radii_and_old_ones_pruned(tmp_path):
    paths = [write(sides(0.5 + 0.1 * k, 1.0), RES, tmp_path) for k in range(8)]
    assert len(set(paths)) == 8
    assert sorted(p.name for p in tmp_path.glob('lattice_*.json')) == sorted(
        p.split('/')[-1] for p in paths[-5:])
    assert json.load(open(paths[-1]))['lattice_metadata']['left_turning_radius'] == pytest.approx(1.2)
    assert write(sides(1.2, 1.0), RES, tmp_path) == paths[-1]          # same radii: same file
    assert not list(tmp_path.glob('*.tmp'))
