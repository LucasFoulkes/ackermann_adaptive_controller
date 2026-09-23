"""grade_estimator's math: accelerometer scale, dropouts, odometry fallback."""
import math

import pytest

from ackermann_adaptive_controller.grade import (AccelGrade, GradeEstimator, IMU_HOLD,
                                                 STILL_WINDOW, rotation)

OPTICAL = rotation(-0.5, 0.5, -0.5, 0.5)   # camera optical frame -> base_link
G = 9.81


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
        g.add(t, 0.0, -2.0 * G + 0.02 * (i % 3 - 1), 0.0)
        if i % 10 == 9:
            g.forward_force(t, stationary=True)
    assert g.scale == pytest.approx(0.5, rel=0.01)
    for i in range(10):                          # climbing 10 deg at constant speed
        t += 0.01
        g.add(t, 0.0, -2 * G * math.cos(0.1745), 2 * G * math.sin(0.1745))
    assert g.forward_force(t, stationary=False) == pytest.approx(G * math.sin(0.1745), rel=0.01)
    assert g.forward_force(t + 0.2, stationary=False) is None            # stale
    shaky = AccelGrade()
    shaky.mount = OPTICAL
    for i in range(300):                         # a rest norm jumping 12%: not a scale
        t += 0.01
        shaky.add(t, 0.0, -G * (1.0 + 0.12 * (i % 2)), 0.0)
        if i % 10 == 9:
            shaky.forward_force(t, stationary=True)
    assert shaky.scale is None


class Road:
    """A car on a straight road of pitch ``deg`` (nose up positive), odometry
    at 10 Hz whose attitude may be biased, accelerometer at 100 Hz with a
    scale error."""

    def __init__(self, scale=1.0, pitch_bias_deg=0.0):
        self.est = GradeEstimator()
        self.est.accel.mount = OPTICAL
        self.scale, self.bias = scale, math.radians(pitch_bias_deg)
        self.t = self.s = self.v = 0.0

    def run(self, seconds, deg, a=0.0, accel=True):
        th = math.radians(deg)
        out = None
        for _ in range(int(round(seconds / 0.1))):
            for _ in range(10):
                self.t += 0.01
                self.v += a * 0.01
                self.s += self.v * 0.01
                if accel:
                    fx, fz = a + G * math.sin(th), G * math.cos(th)
                    self.est.add_accel(self.t, 0.0, -self.scale * fz, self.scale * fx)
            p = th + self.bias
            fwd = (math.cos(p), 0.0, math.sin(p))
            out = self.est.update(self.t, self.s * math.cos(th), 0.0, self.s * math.sin(th), 0.0, fwd)
        return out


def test_a_2x_accelerometer_is_calibrated_parked_and_then_ignores_pitch_drift():
    road = Road(scale=2.0, pitch_bias_deg=3.0)
    road.run(4.0, 0.0)                                   # parked: calibrates
    assert road.est.accel.scale == pytest.approx(0.5, rel=0.01)
    road.run(3.0, 0.0, a=0.2)                            # accelerating on the flat
    g = road.run(10.0, 0.0)                              # cruising, odometry claims 3 deg
    assert road.est.from_accelerometer
    assert g == pytest.approx(0.0, abs=0.05)
    g = road.run(10.0, -6.0)                             # a real 6 deg descent
    assert g == pytest.approx(G * math.sin(math.radians(6.0)), abs=0.05)


def test_without_calibration_the_grade_is_the_odometry_pitch():
    road = Road(scale=2.0)
    g = road.run(3.0, 8.0, a=0.3)                        # never parked: never calibrated
    assert road.est.accel.scale is None and not road.est.from_accelerometer
    assert g == pytest.approx(-G * math.sin(math.radians(8.0)), rel=1e-3)


def test_a_moving_car_does_not_calibrate():
    road = Road(scale=2.0)
    road.v = 0.3
    road.run(10.0, 0.0)
    assert road.est.accel.scale is None
    road.v = 0.0
    road.run(STILL_WINDOW + 0.5, 0.0)                    # stopped, not yet long enough
    assert road.est.accel.scale is None


def test_dropouts_coast_then_fall_back_to_odometry_and_recover():
    road = Road(pitch_bias_deg=3.0)
    road.run(4.0, 0.0)
    road.v = 0.3
    assert road.run(5.0, 0.0) == pytest.approx(0.0, abs=0.03)
    g = road.run(IMU_HOLD - 0.2, 0.0, accel=False)        # a short USB stall: coasts
    assert road.est.from_accelerometer and g == pytest.approx(0.0, abs=0.03)
    g = road.run(1.0, 0.0, accel=False)                  # a long one: odometry pitch
    assert not road.est.from_accelerometer
    assert g == pytest.approx(-G * math.sin(math.radians(3.0)), rel=1e-3)
    road.run(0.1, 0.0)                                   # back: no jump, drift removed again
    assert road.est.from_accelerometer
    assert road.run(8.0, 0.0) == pytest.approx(0.0, abs=0.05)


def test_unusable_odometry_gives_no_grade():
    est = GradeEstimator()
    assert est.update(1.0, 0.0, 0.0, 0.0, 0.0, (1.0, 0.0, 0.0)) == 0.0
    assert est.update(1.0, 0.0, 0.0, 0.0, 0.0, (1.0, 0.0, 0.0)) is None   # not newer
    assert est.update(2.0, float('nan'), 0.0, 0.0, 0.0, (1.0, 0.0, 0.0)) is None
