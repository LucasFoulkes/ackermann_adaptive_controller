"""The controller, piece by piece. No model of a car here: each test dictates the poses (how fast the car
moves, how it turns) and looks at what the controller sends and what it learns from them."""
import math
import random

import pytest

from ackermann_adaptive_controller.controller import (
    LET_GO_AFTER, LET_GO_FOR, LIMITS, NOISE, SEEN, TRIM_MOST, Controller, Latch, Settings, Trust, Turn)

H = 1.0 / 30.0


class Feed:
    """Poses as the test dictates them, 30 a second, each answered by a request or by a person's command."""

    def __init__(self, core=None, **settings):
        self.core = core or Controller(Settings(**settings))
        self.t, self.x, self.y, self.psi = 100.0, 0.0, 0.0, 0.0
        self.core.sample(self.t, self.x, self.y, self.psi)

    def step(self, v=0.0, w=0.0, cmd=(0.0, 0.0), hand=None, late=False, dt=H, turns=None):
        """The car moved at v [m/s] turning at w [rad/s] since the last pose; or turning as `turns` says
        (steering -> curvature) of the steering that was sent steer_delay ago."""
        self.t += dt
        if turns:
            w = v * turns(self.core.sent(self.t - self.core.set.steer_delay)[0])
        self.psi += w * dt
        self.x += v * dt * math.cos(self.psi)
        self.y += v * dt * math.sin(self.psi)
        self.core.sample(self.t, self.x, self.y, self.psi, late=late)
        if hand is not None:
            return self.core.by_hand(*hand)
        return self.core.drive_for(*cmd)

    def run(self, seconds, **how):
        return [self.step(**how) for _ in range(round(seconds / H))]

    def until_it_moves_at(self, breakaway, cmd, speed=0.2, most=10.0):
        """Standing until the throttle sent reaches `breakaway`, then rolling at `speed`: -> the throttles sent
        while it stood, and the first sent once it rolled."""
        stood = []
        for _ in range(round(most / H)):
            out = self.step(cmd=cmd)
            if abs(out.drive) >= breakaway:
                break
            stood.append(out.drive)
        else:
            raise AssertionError(f'never reached {breakaway}')
        sign = 1 if cmd[0] > 0 else -1
        speeds = speed if isinstance(speed, (list, tuple)) else [speed] * 6
        return stood, [self.step(v=sign * v, cmd=cmd).drive for v in speeds]


def rolling(resistance=0.25, speed=0.3, **settings):
    """A car that already rolls forward at `speed`, asked for that speed, its resistance known and kept up with."""
    feed = Feed(**settings)
    way = feed.core.ways[1]
    way.resistance = way.kept = resistance
    feed.core.commands.append((feed.t - 1.0, 0.0, way.holds(speed)))
    feed.core.steer, feed.core.drive = 0.0, way.holds(speed)
    feed.run(1.5, v=speed, cmd=(speed, 0.0))
    return feed


# -- the pieces ------------------------------------------------------------------------------

def test_the_turn_line_reads_backwards_and_each_side_has_its_own():
    turn = Turn(1.5)
    turn.straight, turn.gain = -0.06, {1: 1.9, -1: 1.4}
    for steer in (-1.0, -0.4, 0.0, 0.3, 1.0):
        assert turn.steer_for(turn.at(steer)) == pytest.approx(steer)
    assert turn.steer_for(5.0) == 1.0 and turn.steer_for(-5.0) == -1.0      # more than the car has: the end
    assert turn.most(1) == pytest.approx(1.84) and turn.most(-1) == pytest.approx(1.46)


def test_the_turn_line_is_learned_from_driving_it():
    turn, true = Turn(1.5), Turn(1.5)
    true.straight, true.gain = -0.06, {1: 1.9, -1: 1.4}
    for i in range(400):
        steer = (-1.0, -0.6, -0.2, 0.0, 0.2, 0.6, 1.0)[i % 7]
        turn.learn(steer, true.at(steer))
    assert turn.straight == pytest.approx(-0.06, abs=0.02)
    assert turn.gain[1] == pytest.approx(1.9, abs=0.05) and turn.gain[-1] == pytest.approx(1.4, abs=0.05)
    assert turn.seen == {1: SEEN, -1: SEEN}


def test_the_tightest_turn_is_what_the_car_did_at_the_end_of_its_steering_not_what_the_line_says():
    turn = Turn(1.5)

    def car(steer):                                                 # it turns 2.0 1/m per steering up to 0.7, and no more beyond
        return 2.0 * max(-0.7, min(0.7, steer))
    for i in range(SEEN - 1):
        for steer in (0.3, 0.6, 1.0):
            turn.learn(steer, car(steer))
    assert turn.most(1) == pytest.approx(turn.at(1.0)) and turn.most(1) > 1.5       # not seen often enough yet: the line, which says more
    turn.learn(1.0, car(1.0))
    assert turn.most(1) == pytest.approx(1.4)                       # seen: what it did
    assert turn.most(-1) == pytest.approx(-turn.at(-1.0))           # the other side, never steered to: the line still


def test_near_the_middle_a_miss_is_the_middles_and_far_from_it_the_sides():
    near, far = Turn(1.5), Turn(1.5)
    near.learn(0.05, 0.3)
    far.learn(1.0, 1.8)
    assert near.straight > 10 * abs(near.gain[1] - 1.5) * 0.05     # of what the line now says more at that steering
    assert (far.gain[1] - 1.5) * 1.0 > 5 * far.straight


def test_odometry_that_cannot_be_true_is_doubted_and_then_not_driven_on():
    trust = Trust()
    assert trust.check(0.0, H, 0.3, 0.0) == 'ok'
    assert trust.check(H, H, 0.31, 0.0) == 'ok'
    assert trust.check(2 * H, H, 2.0, 0.0) == 'jolt'                # 50 m/s^2: not the car
    assert trust.check(3 * H, H, 2.0, 0.0) == 'doubt'
    assert trust.check(4 * H, H, 0.3, 0.0) == 'jolt'
    assert trust.check(5 * H, H, 2.0, 0.0) == 'jumping'             # the third within a second
    assert trust.check(5 * H + 1.1, H, 2.0, 0.0) == 'ok'            # quiet for a second


def test_rolling_needs_two_samples_and_rest_a_third_of_a_second():
    latch = Latch()
    assert not latch.update(0.0, 0.1) and latch.update(H, 0.1) and latch.rolling and latch.dir == 1
    for i in range(2, 9):
        latch.update(i * H, 0.0)
    assert latch.rolling                                            # 0.23 s under REST: not yet
    for i in range(9, 13):
        latch.update(i * H, 0.0)
    assert not latch.rolling and latch.dir == 1


# -- starting --------------------------------------------------------------------------------

def test_a_car_never_driven_is_started_from_zero_and_known_after_one_start():
    feed = Feed()
    assert feed.core.ways[1].resistance == 0.0
    stood, moved = feed.until_it_moves_at(0.25, (0.3, 0.0))
    assert stood[0] < 0.02 and all(b >= a for a, b in zip(stood, stood[1:]))        # from nothing, up
    assert max(b - a for a, b in zip(stood, stood[1:])) <= 0.3 * H + 1e-9            # at start_ramp
    known = feed.core.ways[1].resistance
    assert 0.12 <= known <= 0.25                                    # what was on when it moved (a delay before it showed), less the extra
    assert max(moved) <= known + 0.05                               # rolling: the rolling value and the gap to 0.3, not on up


def test_a_known_car_starts_from_just_under_what_a_start_takes_and_then_goes_in_steps():
    feed = Feed()
    feed.core.ways[1].resistance = 0.25                             # with the extra (0.05): a start takes 0.30
    sent = [out.drive for out in feed.run(1.0, cmd=(0.3, 0.0))]
    assert 0.8 * 0.30 <= sent[4] <= 0.30 + 1e-9                     # there at once (as fast as the throttle may rise)
    reached = next(i for i, u in enumerate(sent) if u >= 0.30 - 1e-9)
    assert reached * H == pytest.approx(0.2, abs=0.1)               # then at start_ramp to 0.30
    held = sent[reached:reached + 5]
    assert max(held) == pytest.approx(0.30)                         # and held there: a step only after its effect could show
    assert sent[-1] > 0.30 and sent[-1] <= 0.30 + 5 * 0.12


def test_a_car_that_was_held_and_comes_free_is_not_sent_off():
    feed = Feed()
    way = feed.core.ways[1]
    way.resistance = way.kept = 0.25
    # something held it: it took 0.45, not 0.30; free, it gathers speed as a car under that much does (the
    # response times what is over the resistance, for as long as that throttle is still on its way: the delay)
    stood, moved = feed.until_it_moves_at(0.45, (0.3, 0.0), speed=[0.13, 0.27, 0.40, 0.53, 0.53, 0.50])
    assert max(moved) <= way.holds(0.3) + 0.3 / (way.response * 0.4) + 1e-9    # rolling: what rolling takes and the gap to 0.3, not what freed it
    assert way.resistance == pytest.approx(0.25, abs=0.03)          # and the ground is not taken for harder


def test_ground_that_takes_more_is_learned_from_the_car_standing_again():
    feed = Feed()
    way = feed.core.ways[1]
    way.resistance = way.kept = 0.25
    feed.until_it_moves_at(0.55, (0.3, 0.0))                        # it broke free at 0.55 ...
    out = feed.run(0.6, cmd=(0.3, 0.0))[-1]                         # ... and stood again at once, still asked
    assert 0.40 <= way.resistance <= 0.55 - way.extra               # what was on when it moved, less the extra
    assert any(what.startswith('ground') for what, _ in feed.core.events)
    assert feed.core.mode == 'start' and out.drive >= 0.8 * 0.4     # the next start begins where this ground starts


def test_a_car_stopped_by_something_keeps_the_resistance_it_rolled_with():
    feed = rolling(resistance=0.25)
    feed.run(2.0, v=0.0, cmd=(0.3, 0.0))                            # it ran into something: the resistance rose against it
    assert feed.core.mode == 'start'
    assert feed.core.ways[1].resistance == pytest.approx(0.25, abs=0.02)


def test_a_car_that_does_not_move_at_the_most_is_let_go_and_said_stalled():
    feed = Feed(max_throttle=0.5)
    sent = [(out.drive, out.stalled) for out in feed.run(8.0, cmd=(0.3, 0.0))]
    top = next(i for i, (u, _) in enumerate(sent) if u >= 0.5 - 1e-9)
    assert max(u for u, _ in sent) == pytest.approx(0.5)
    off = next(i for i in range(top, len(sent)) if sent[i][0] == 0.0)
    assert (off - top) * H == pytest.approx(LET_GO_AFTER, abs=0.1)
    again = next(i for i in range(off, len(sent)) if sent[i][0] > 0.0)
    assert (again - off) * H == pytest.approx(LET_GO_FOR, abs=0.1)
    assert sent[-1][1] and not sent[10][1]                          # stalled: said after two seconds, not at once
    assert any(what == 'stalled' for what, _ in feed.core.events)


def test_a_start_like_any_other_teaches_what_a_start_takes_over_rolling():
    feed = Feed()
    way = feed.core.ways[1]
    way.resistance = way.kept = 0.25
    feed.until_it_moves_at(0.37, (0.3, 0.0), speed=0.3)             # 0.12 over what it rolls at, where 0.05 was the guess
    feed.run(2.0, v=0.3, cmd=(0.3, 0.0))
    assert 0.05 < way.extra <= 0.08                                 # toward it, a step at most


# -- rolling ---------------------------------------------------------------------------------

def test_at_the_asked_speed_the_throttle_is_what_holds_that_speed():
    feed = rolling(resistance=0.25, speed=0.3)
    out = feed.run(1.0, v=0.3, cmd=(0.3, 0.0))[-1]
    way = feed.core.ways[1]
    assert out.drive == pytest.approx(0.25 + way.rise * 0.3, abs=0.01) and feed.core.mode == 'drive'
    assert way.resistance == pytest.approx(0.25, abs=0.01)


def test_a_faster_speed_is_given_more_by_the_rise_before_any_of_it_is_seen():
    feed = rolling(resistance=0.25, speed=0.3, rise=0.1)
    assert feed.core.drive == pytest.approx(0.25 + 0.1 * 0.3, abs=0.01)
    fast = rolling(resistance=0.25, speed=0.9, rise=0.1)
    assert fast.core.drive == pytest.approx(0.25 + 0.1 * 0.9, abs=0.01)
    assert fast.core.ways[1].resistance == pytest.approx(0.25, abs=0.01)   # the ground is the same ground


def test_a_car_held_back_is_given_more_for_as_long_as_it_is_slow():
    feed = rolling(resistance=0.25, speed=0.3)
    held = feed.core.drive
    sent = [out.drive for out in feed.run(3.0, v=0.15, cmd=(0.3, 0.0))]     # a slope: half the speed, whatever it is given
    assert sent[5] > held + 0.01                                    # the gap, at once
    assert sent[-1] > sent[30] > sent[5]                            # and the resistance rising under it
    assert max(sent) <= feed.core.set.max_throttle + 1e-9


def test_too_fast_under_a_push_takes_the_throttle_off_and_the_resistance_back():
    feed = rolling(resistance=0.25, speed=0.3)
    feed.core.ways[1].resistance = 0.5                              # held for harder ground than it is
    out = feed.run(0.3, v=0.8, cmd=(0.3, 0.0))[-1]                  # and the car runs off
    assert out.drive == 0.0 and feed.core.over
    assert feed.core.ways[1].resistance == pytest.approx(0.25, abs=0.02)
    assert any(what == 'too fast' for what, _ in feed.core.events)
    out = feed.run(1.0, v=0.3, cmd=(0.3, 0.0))[-1]                  # back at the asked speed: driving again
    assert out.drive > 0.1 and not feed.core.over


def test_asked_to_go_slower_is_not_too_fast():
    feed = rolling(resistance=0.25, speed=0.8)
    held = feed.core.drive
    out = feed.run(0.3, v=0.8, cmd=(0.2, 0.0))[-1]
    assert out.drive < held - 0.05 and not feed.core.over and not feed.core.events     # less, as the model has it: not cut


def test_the_other_way_waits_for_the_car_to_crawl_and_for_a_pause_at_neutral():
    feed = rolling(resistance=0.25, speed=0.5)
    assert all(out.drive == 0.0 for out in feed.run(0.5, v=0.4, cmd=(-0.3, 0.0)))      # still rolling forward: off
    sent = [out.drive for out in feed.run(1.5, v=0.0, cmd=(-0.3, 0.0))]
    first = next(i for i, u in enumerate(sent) if u < 0.0)
    assert all(u == 0.0 for u in sent[:first]) and sent[-1] < -0.1
    assert feed.core.mode == 'start'


# -- steering --------------------------------------------------------------------------------

def test_the_steering_is_what_the_turn_line_says_at_the_servos_pace():
    feed = rolling()
    sent = [out.steer for out in feed.run(0.2, v=0.3, cmd=(0.3, 0.3 * 0.9))]       # a turn of 0.9 1/m asked
    assert sent[0] == pytest.approx(4.0 * H) and sent[-1] == pytest.approx(0.9 / 1.5)
    as_guessed = lambda steer: 1.5 * steer                          # and the car turns as the guess has it
    assert feed.run(2.0, v=0.3, cmd=(0.3, 0.3 * 0.9), turns=as_guessed)[-1].steer == pytest.approx(0.6, abs=0.02)


def test_a_turn_that_comes_out_too_wide_is_trimmed_until_it_is_not():
    feed = rolling()
    wide = lambda steer: 1.0 * steer                                # this car turns a third less than the guess
    sent = [out.steer for out in feed.run(1.5, v=0.3, cmd=(0.3, 0.3 * 0.9), turns=wide)]
    assert sent[10] == pytest.approx(0.9 / 1.5, abs=0.03)           # first what the guess says, and the turn comes out 0.6
    assert sent[-1] > sent[25] > 0.62 and feed.core.trim[1] > 0.03  # then more, from the trim, before the line has learned
    feed.run(8.0, v=0.3, cmd=(0.3, 0.3 * 0.9), turns=wide)
    assert feed.core.turning == pytest.approx(0.9, abs=0.05)        # the turn asked
    assert feed.core.turns[1].gain[1] == pytest.approx(1.0, abs=0.1) and abs(feed.core.trim[1]) <= TRIM_MOST   # and the line has it


def test_at_the_end_of_the_steering_nothing_is_trimmed_on():
    feed = rolling()
    feed.run(3.0, v=0.3, cmd=(0.3, 0.3 * 3.0), turns=lambda steer: 1.2 * steer)    # more asked than the car has
    assert feed.core.steer == 1.0 and feed.core.trim[1] < 0.03
    assert feed.core.turns[1].most(1) == pytest.approx(1.2, abs=0.1)                # and what it has is known


def test_standing_the_wheels_are_straight():
    feed = rolling()
    feed.run(0.5, v=0.3, cmd=(0.3, 0.3), turns=lambda steer: 1.5 * steer)
    assert feed.run(1.0, v=0.0, cmd=(0.0, 0.5))[-1].steer == 0.0


# -- learning from whoever drives --------------------------------------------------------------

def test_a_persons_driving_teaches_the_car_as_well():
    feed = Feed()
    feed.run(4.0, v=0.5, w=0.5 * 0.5, hand=(0.5, 0.4))             # by hand: half left, 0.4 of throttle, a steady 0.5 m/s turning 0.5 1/m
    core = feed.core
    assert core.mode == 'stop' and core.drive == pytest.approx(0.4)
    assert core.ways[1].holds(0.5) == pytest.approx(0.4, abs=0.03)  # a steady speed: the throttle sent is what holds it
    assert core.turns[1].at(0.5) == pytest.approx(0.5, abs=0.05)    # and the turn at that steering is the one seen


def drive_a_car(feed, seconds, throttle, response, ground, rise, noise=0.0, v=0.0):
    """By hand, a car that does what the controller's own relation says, with these numbers: the throttle
    as `throttle(t)` gives it, the speed read with `noise` [m/s] on it. -> the speed at the end."""
    dice = random.Random(1)
    for _ in range(round(seconds / H)):
        push = feed.core.sent(feed.t - feed.core.set.delay)[1]
        v = max(0.0, v + response * (push - ground - rise * v) * H) if push > 0.03 else 0.0
        feed.step(v=v + dice.gauss(0.0, noise), hand=(0.0, throttle(feed.t)))
    return v


def test_the_response_is_learned_from_throttle_that_changes_the_speed():
    for true in (10.0, 32.0):
        feed = Feed()
        drive_a_car(feed, 120.0, lambda t: 0.30 if int(t / 1.5) % 2 else 0.24, response=true, ground=0.2, rise=0.07)
        assert feed.core.ways[1].response == pytest.approx(true, rel=0.2)


def test_a_speed_that_is_only_held_says_nothing_of_the_response():
    # the odometry's speed is never still (NOISE, as a speed: one pose to the next), and until 2026-12-05 the
    # response walked off on that: 7.5 to 38 in eight minutes
    feed = Feed()
    drive_a_car(feed, 300.0, lambda t: 0.25, response=20.0, ground=0.2, rise=0.07, noise=NOISE * H / math.sqrt(2.0))
    assert feed.core.ways[1].response == pytest.approx(Settings().response, rel=0.1)


def test_the_rise_is_learned_from_holding_several_speeds():
    feed = Feed()                                                   # each throttle its speed: 0.15 of throttle per m/s
    drive_a_car(feed, 300.0, lambda t: 0.33 if int(t / 4.0) % 2 else 0.24, response=20.0, ground=0.2, rise=0.15)
    way = feed.core.ways[1]
    assert way.rise == pytest.approx(0.15, abs=0.03)
    assert way.resistance == pytest.approx(0.2, abs=0.02)           # and the ground told apart from it


def test_what_is_recorded_of_a_persons_throttle_is_what_the_pico_does_with_it():
    feed = Feed()
    feed.step(hand=(0.0, 1.0))
    assert feed.core.drive == pytest.approx(2.0 * H)                # up at the ramp
    feed.run(1.0, hand=(0.0, 1.0))
    feed.step(hand=(0.0, -1.0))
    assert feed.core.drive == pytest.approx(-2.0 * H)               # the other way: from neutral
    feed.step(hand=(0.0, 0.0))
    assert feed.core.drive == 0.0                                   # off: at once
    blunt = Feed(throttle_rate=0.0)
    blunt.step(hand=(0.0, 1.0))
    assert blunt.core.drive == 1.0                                  # no ramp


def test_poses_that_came_late_teach_nothing():
    feed = Feed()
    feed.run(4.0, v=0.5, w=0.25, hand=(0.5, 0.4), late=True)
    assert feed.core.ways[1].resistance <= 0.4 - feed.core.set.extra + 1e-9    # the first guess, untouched
    assert feed.core.turns[1].gain == {1: 1.5, -1: 1.5}


def test_a_car_rolling_without_throttle_teaches_no_steering():
    feed = Feed()
    feed.run(3.0, v=1.0, w=-1.0, hand=(0.0, 0.0))                   # carried, or pushed by hand
    assert feed.core.turns[1].straight == 0.0


# -- odometry that is not there ----------------------------------------------------------------

def test_a_gap_in_the_poses_and_the_car_stands_until_they_are_back():
    feed = rolling()
    out = feed.step(v=0.3, cmd=(0.3, 0.0), dt=0.8)
    assert not feed.core.following and (out.steer, out.drive) == (0.0, 0.0) and feed.core.mode == 'stop'
    assert feed.step(cmd=(0.3, 0.0)).drive >= 0.0 and feed.core.following


def test_odometry_that_jumps_is_not_driven_on():
    feed = rolling()
    for v in (3.0, 0.3, 3.0):
        out = feed.step(v=v, cmd=(0.3, 0.0))
    assert not feed.core.following and out.drive == 0.0
    assert any(what == 'odometry' for what, _ in feed.core.events)


# -- what it knows -----------------------------------------------------------------------------

def test_what_was_learned_of_the_car_is_kept_and_the_ground_is_not():
    core = Controller()
    core.ways[1].response, core.ways[1].extra, core.ways[1].resistance, core.ways[1].rise = 9.0, 0.1, 0.4, 0.11
    core.turns[-1].straight, core.turns[-1].gain, core.turns[-1].seen = 0.1, {1: 2.0, -1: 1.2}, {1: 3, -1: SEEN}
    core.turns[-1].end = {1: 1.8, -1: 1.1}
    again = Controller()
    assert again.load(core.state())
    assert (again.ways[1].response, again.ways[1].extra, again.ways[1].resistance) == (9.0, 0.1, 0.0)
    assert again.ways[1].rise == 0.11
    assert again.turns[-1].gain == {1: 2.0, -1: 1.2} and again.turns[-1].seen == {1: 3, -1: SEEN}
    assert again.turns[-1].end == {1: 1.8, -1: 1.1} and again.turns[-1].most(-1) == 1.1
    assert again.state() == core.state()
    before = core.state()                                           # a file from before the rise was in it: the guess
    del before['throttle']['forward']['rise'], before['throttle']['reverse']['rise']
    del before['steering']['reverse']['end_left'], before['steering']['reverse']['end_right']
    assert again.load(before) and again.ways[1].rise == Settings().rise
    assert again.turns[-1].seen == {1: 0, -1: 0}                    # and the ends, counted then and not kept: to be seen again


def test_a_state_that_is_not_one_is_refused():
    core = Controller()
    good = core.state()
    assert not core.load({}) and not core.load(None) and not core.load(dict(good, version=1))
    bad = core.state()
    bad['throttle']['forward']['response'] = LIMITS['response'][1] * 2
    assert not core.load(bad) and core.ways[1].response == Settings().response


def test_the_tightest_turns_are_the_ends_of_the_turn_lines_until_the_ends_are_seen():
    core = Controller()
    core.turns[1].gain, core.turns[1].straight = {1: 2.0, -1: 1.0}, 0.0
    radii, measured = core.radii()
    assert radii['forward_left'] == pytest.approx(0.5) and radii['forward_right'] == pytest.approx(1.0)
    assert radii['reverse_left'] == pytest.approx(1 / 1.5) and not measured
    core.turns[1].seen, core.turns[1].end = {1: SEEN, -1: SEEN}, {1: 1.6, -1: 0.9}
    radii, measured = core.radii()
    assert measured and radii['forward_left'] == pytest.approx(1 / 1.6) and radii['forward_right'] == pytest.approx(1 / 0.9)
