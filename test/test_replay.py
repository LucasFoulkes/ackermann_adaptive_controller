"""Real driving replayed through the learner (robot bag, 2026-09-23): the
hold curves it learns are physically sane, and nothing collapses. The old
dynamic-model learner drove its throttle gain to ~0.1 on driving like this."""
import gzip
import json
import math
from pathlib import Path

from ackermann_adaptive_controller.core import AdaptiveCore
from ackermann_adaptive_controller.motion import forward_axis

BAG = Path(__file__).parent / 'fixtures' / 'bag_reverse_2026-09-23.json.gz'


def replay():
    d = json.load(gzip.open(BAG))
    core = AdaptiveCore()
    core.external_history = True
    acts = sorted(d['act'])
    i = 0
    for t, x, y, z, qx, qy, qz, qw, cv, cw in d['odom']:
        while i < len(acts) and acts[i][0] <= t:
            core.record_command(*acts[i])
            i += 1
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        core.step(t, x, y, yaw, cv, cw, passive=True, z=z, fwd=forward_axis(qx, qy, qz, qw))
    return core


def test_the_real_drive_teaches_sane_hold_curves_and_nothing_collapses():
    core = replay()
    fwd, rev = core.hold[1.0], core.hold[-1.0]
    assert fwd.count + rev.count > 0, 'learned nothing from 4 minutes of driving'
    for d in (1.0, -1.0):
        w = core.hold_wire(d, 0.3)
        assert 0.05 < w < 0.5, (d, w, core.hold[d].state())
    print('replay:', {k: core.hold[d].state() for k, d in (('fwd', 1.0), ('rev', -1.0))},
          'breakaway', core.breakaway(1.0), core.breakaway(-1.0))
