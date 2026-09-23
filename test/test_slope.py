"""Hills: gravity is fed forward and kept out of everything learned."""
import math

import pytest

from ackermann_adaptive_controller.imu import AccelGrade, rotation
from ackermann_adaptive_controller.motion import forward_axis
from plant import RobotPlant, drive, ramp
from test_control import mean, trace, trained

OPTICAL = rotation(-0.5, 0.5, -0.5, 0.5)   # camera optical frame -> base_link


def with_imu(plant, scale=1.0, noise=0.5):
    plant.imu, plant.accel_scale, plant.accel_noise = AccelGrade(), scale, noise
    plant.imu.mount = OPTICAL
    return plant


def on_ramp(core, plant, t, cmd, start, length=6.0, seconds=30.0):
    """Drive ``cmd`` over the ramp [start, start + length]. Returns the speeds
    on its full grade, those over its last 2 m, and the time."""
    plant.ramp = ramp(start, length, 8.0 if not hasattr(plant, 'deg') else plant.deg)
    on_grade, settled = [], []
    for _ in range(int(seconds / 0.1)):
        _, t = drive(core, plant, lambda s: (cmd, 0.0), 0.1, t0=t)
        if start + 0.5 < plant.x < start + length - 0.5:
            on_grade.append(plant.v)
            travelled = plant.x - start if cmd > 0 else start + length - plant.x
            if travelled > length - 2.5:
                settled.append(plant.v)
    return on_grade, settled, t


def rms(xs, target):
    return math.sqrt(sum((x - target) ** 2 for x in xs) / len(xs))


def test_forward_axis_points_up_when_the_nose_is_up():
    # REP-103: positive pitch about +y is nose DOWN, so -10 deg is a climb,
    # and gravity along the track is -g * fwd_z = g * sin(pitch)
    p = math.radians(-10.0)
    fwd = forward_axis(0.0, math.sin(p / 2), 0.0, math.cos(p / 2))
    assert fwd[2] == pytest.approx(math.sin(math.radians(10.0)))
    assert fwd[0] == pytest.approx(math.cos(math.radians(10.0)))


def closer(after, before, truth, slack):
    return abs(after - truth) <= abs(before - truth) + slack


@pytest.mark.parametrize('deg', [8.0, -8.0])
def test_holds_speed_over_a_ramp_without_learning_the_hill(deg):
    """Without gravity compensation the 8 deg climb stalls at its foot and
    the descent runs away past 1.2 m/s."""
    core, plant, t = trained()
    before, band = list(core.lon.theta), core.deadband.raw(1.0)
    plant.deg = deg
    on_grade, settled, t = on_ramp(core, plant, t, 0.35, plant.x + 1.0)
    assert len(settled) > 10                                # made it over
    assert 0.1 < min(on_grade) and max(on_grade) < 0.8
    assert mean(settled) == pytest.approx(0.35, abs=0.05)
    assert core.n_glitch_holds == 0 and core.n_implausible == 0
    b0, b1, _, b3 = core.lon.theta                          # the hill is not a bias,
    assert abs(b1) < 0.03                                   # friction or gain change
    assert closer(b3, before[3], -plant.kinetic, 0.05)
    assert closer(b0, before[0], plant.b0, 0.2)
    assert core.deadband.raw(1.0) < band + 0.02              # its start was on the flat


def test_reverses_down_the_ramp_it_climbed():
    core, plant, t = trained()
    plant.deg = 6.0
    start = plant.x + 1.0
    _, _, t = on_ramp(core, plant, t, 0.35, start, seconds=24.0)
    _, t = drive(core, plant, lambda s: (0.0, 0.0), 3.0, t0=t)
    on_grade, settled, t = on_ramp(core, plant, t, -0.3, start, seconds=30.0)
    assert len(settled) > 10 and min(on_grade) > -0.7 and max(on_grade) < -0.05
    assert mean(settled) == pytest.approx(-0.3, abs=0.05)
    assert core.n_implausible == 0


def test_a_start_on_a_hill_is_not_learned_as_a_harder_surface():
    core, plant, t = trained()
    band = core.deadband.raw(1.0)
    lunges, launches = list(core.lunge.vals), list(core.launch_time.vals)
    plant.ramp = lambda x: math.tan(math.radians(6.0))     # parked on a 6 deg hill
    _, t = drive(core, plant, lambda s: (0.0, 0.0), 3.0, t0=t)
    assert plant.v == 0.0                                    # static friction holds it
    for _ in range(3):
        _, t = drive(core, plant, lambda s: (0.3, 0.0), 6.0, t0=t)
        assert plant.v > 0.15                                # it gets going uphill
        _, t = drive(core, plant, lambda s: (0.0, 0.0), 3.0, t0=t)
    assert core.deadband.raw(1.0) < band + 0.05
    assert list(core.lunge.vals) == lunges
    assert list(core.launch_time.vals) == launches


def test_the_optical_mount_maps_camera_forward_to_body_forward():
    body = lambda v: [round(sum(r * a for r, a in zip(row, v)), 9) for row in OPTICAL]
    assert body((0, 0, 1)) == [1, 0, 0]          # z forward
    assert body((0, 1, 0)) == [0, 0, -1]         # y down
    assert body((1, 0, 0)) == [0, -1, 0]         # x right


def test_the_accelerometer_scale_is_calibrated_at_rest_or_refused():
    g = AccelGrade()
    g.mount = OPTICAL
    t = 0.0
    for i in range(300):                         # 3 s parked, the sensor reading 2x
        t += 0.01
        g.add(t, 0.0, -2.0 * 9.81 + 0.02 * (i % 3 - 1), 0.0)
        if i % 10 == 9:
            g.forward_force(t, stationary=True)
    assert g.scale == pytest.approx(0.5, rel=0.01)
    for i in range(10):                          # climbing 10 deg at constant speed
        t += 0.01
        g.add(t, 0.0, -2 * 9.81 * math.cos(0.1745), 2 * 9.81 * math.sin(0.1745))
    assert g.forward_force(t, stationary=False) == pytest.approx(9.81 * math.sin(0.1745), rel=0.01)
    assert g.forward_force(t + 0.2, stationary=False) is None            # stale
    shaky = AccelGrade()
    shaky.mount = OPTICAL
    for i in range(300):                         # a rest norm jumping 12%: not a scale
        t += 0.01
        shaky.add(t, 0.0, -9.81 * (1.0 + 0.12 * (i % 2)), 0.0)
        if i % 10 == 9:
            shaky.forward_force(t, stationary=True)
    assert shaky.scale is None


def test_the_accelerometer_grade_ignores_visual_odometry_pitch_drift():
    core, plant, t = trained(with_imu(RobotPlant(), scale=2.0))
    assert plant.imu.scale == pytest.approx(0.5, rel=0.02)
    plant.pitch_bias = math.radians(3.0)         # the odometry now claims a hill
    t, v, _ = trace(core, plant, (0.35, 0.0), 15.0, t)
    assert abs(core.grade) < 0.01 and mean(v[-50:]) == pytest.approx(0.35, abs=0.03)
    plant.imu = None                             # without it, the drift is a hill
    t, v, _ = trace(core, plant, (0.35, 0.0), 3.0, t)
    assert core.grade == pytest.approx(-math.sin(math.radians(3.0)), abs=0.005)


@pytest.mark.parametrize('deg', [8.0, -8.0])
def test_a_ramp_on_accelerometer_grade_through_imu_stalls(deg):
    plant = with_imu(RobotPlant(), scale=2.0)
    core, plant, t = trained(plant)
    plant.pitch_bias = math.radians(3.0)         # odometry attitude drifted
    plant.imu_gap = lambda ts: ts % 1.0 < 0.3    # a 300 ms USB stall every second
    plant.deg = deg
    on_grade, settled, t = on_ramp(core, plant, t, 0.35, plant.x + 1.0)
    assert len(settled) > 10 and 0.0 < min(on_grade) and max(on_grade) < 0.85
    assert mean(settled) == pytest.approx(0.35, abs=0.05)
    assert core.n_glitch_holds == 0 and core.n_implausible == 0
