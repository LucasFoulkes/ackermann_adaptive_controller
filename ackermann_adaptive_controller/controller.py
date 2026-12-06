# Copyright 2026 Lucas Foulkes
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE file or at https://opensource.org/licenses/MIT.

"""The controller: a speed and a turn asked, steering and throttle out, the car learned on the way.

What the car does for what it is sent is one relation with a few numbers in it, each with a meaning,
kept per direction of travel (a car backing up is a different car):

    speed   dv/dt = response * (throttle(t - delay) - resistance - rise * speed)       while it rolls
            standing, it starts at resistance + extra
    turn    curvature = straight + left * steering                      steering > 0 (the car's left)
                        straight + right * steering                     steering < 0
                                                                        steering(t - steer_delay)

  resistance  the throttle that just keeps the car rolling, now: the floor, grass, a slope, a battery
              running down, all in one number, because one number is all that can be told from the speed
  rise        what each m/s takes on top of that [throttle per m/s]: a motor turning faster needs more to
              push as hard, so each throttle has its speed (the car's own, not the ground's)
  response    how strongly the car answers the throttle [m/s^2 per unit]
  extra       what a start takes over the resistance: the car's own (its gears, its tyres), not the ground's
  straight    the turn at steering zero [1/m]: a middle that is not quite straight
  left, right the turn per unit of steering to each side [1/m]: the two sides of this car differ

Three things are done with it, on every pose of the odometry:

  the command   read backwards: the throttle is what holds the speed the car has (resistance + rise *
                speed) plus what closes the gap to the asked speed in `close_in` seconds; the steering is
                what the turn line gives for the asked turn
  correction    what is still wrong is followed: the resistance by an observer (it is the integral of a
                PI loop, kept as a number that means something), the steering by a slow trim on the turn
                the car did against the one asked; neither moves while its actuator is at its end
  learning      response, rise, extra and the turn line from the same misses, each by how much the
                driving says about it, each kept inside bounds (LIMITS)

and three rules that no one relation covers:

  standing      it takes more to start than to roll, so a start is its own thing: up to what the last one
                took, then in steps, each waited out; rolling, straight to the rolling value. What a start
                took beyond that says nothing yet: the car may have been held by something. If it then
                stops again at once, the ground does take more, and the resistance is raised to it; if it
                runs off, the throttle is cut (too fast).
  delay         a command shows in the odometry `delay` later. The numbers are learned against the command
                that was acting then, and the loop is slow enough (close_in against delay) not to need the
                delay exactly: nothing here predicts across it. (The old controller did, with a delay it
                learned; a loaded Pi on 2026-11-16 taught it 0.33 s and it swung for the rest of the day.)
  bad data      odometry that cannot be true (Trust), poses that came late, a car carried or rolling on
                without throttle: driven on where that is safe, never learned from.

Nothing here does I/O: the node (node.py) feeds poses and requests in and sends what comes out. Whoever
drives, the controller or a person by hand, the same poses and the same record of what was sent teach it.

Not here yet, for want of driving that shows them: the turn getting wider with speed on loose ground, and
turning taking more throttle. Both are in the resistance and the trim meanwhile.
"""
import math
from collections import deque
from dataclasses import dataclass

from .motion import TwistEstimator

MODES = ('stop', 'start', 'drive', 'coast')
LIMITS = dict(response=(3.0, 40.0), resistance=(0.02, 0.9), rise=(0.0, 0.3), extra=(0.0, 0.3), straight=(-0.5, 0.5),
              gain=(0.3, 4.0))
MIN_PUSH = 0.03             # throttle under this does not push
MIN_SPEED = 0.03            # [m/s] a request under this is a request to stand
GAP = 0.5                   # [s] between two poses; over it the car is taken to stand and all starts again

# Trust
JOLT, SPIN = 8.0, 30.0      # [m/s^2], [rad/s^2] more change than this between samples is not the car
                            # (driving on 2026-11-15: 4.3 and 11 at the most)
DISTRUST = 1.0              # [s] nothing is learned for this long after such a sample

# Latch
MOVE, REST = 0.06, 0.03     # [m/s] over MOVE twice running: rolling; under REST for REST_FOR: at rest
REST_FOR = 0.3              # [s]
CRAWL = 0.15                # [m/s] slower than this, throttle the other way is not braking a moving car

# the speed side
NOISE = 0.7                 # [m/s^2] what the speed's change from one pose to the next is off by, whatever the
                            # car does (the misses of a fit of the car to two drives, 2026-12-04 and -05)
B_RATE = 0.003              # how far one sample of a clear push moves the response toward what it saw
RISE_RATE = 0.3             # [1/(m/s)^2] of what a sample says the speed takes more, the share that is the
                            # rise's, by the speed squared: little of it at a crawl, a tenth at 0.6 m/s
KEEPING = 0.7               # of the asked speed: the car keeps up, and its resistance then is worth remembering
SETTLED = 0.5               # [s] rolling for this long before that

# a start
START_UNDER = 0.8           # it begins at this much of resistance + extra
START_DV = 0.08             # [m/s] what one step past that may add to the speed the car leaves with
START_STEP_MIN, START_STEP_MAX = 0.02, 0.12
START_GROW = 1.25           # each step after the second is this much larger than the last
HINT = 0.03                 # [m/s] the asked way: probably moving (a sample before the latch says so)
START_TRAVEL = 0.002        # [m] and gone this far: not the tyres swaying
LAUNCH = 1.5                # [s] rolling this long after a start: it was a start like any other
EXTRA_RATE, EXTRA_STEP = 0.3, 0.03      # how far one such start moves `extra` toward what it took; and at most
STALLED_AFTER = 2.0         # [s] asked to start and not moving: reported
LET_GO_AFTER, LET_GO_FOR = 1.5, 2.0     # [s] at the most throttle without moving: let go; and for how long

# too fast
OVER, OVER_SHARE = 0.15, 0.5    # [m/s], of the asked speed: faster than asked by the larger of the two

# the turn side
STEER_SPEED = 0.15          # [m/s] slower than this, yaw rate / speed is noise
STEER_SETTLE = 0.5          # [s] after a start or a change of direction before the turn line is learned
STEER_HELD, STEER_STILL = 0.3, 0.08     # [s], [steering]: held this still for this long: a sample of the line
STEER_RATE = 0.05           # how far one sample moves the line toward what it saw
STRAIGHT_SHARE = 0.3        # the steering at which a miss is half the middle's and half the side's
HARD, SEEN = 0.9, 15        # steered this far: the end of that side; this many samples there: measured
TRIM_RATE, TRIM_MOST = 1.0, 0.25    # [1/s] the trim closes a miss in the turn in about a second; and at most


@dataclass
class Settings:
    """How the controller behaves, and the guesses it starts from (gone once the car has driven)."""
    delay: float = 0.14             # [s] a throttle command to its effect in the odometry (learned by the old
    steer_delay: float = 0.21       # controller on this car, 2026-11-22: 0.14 and 0.21); the same for steering
    observer: float = 4.0           # [rad/s] how fast the resistance is followed
    close_in: float = 0.4           # [s] a speed gap is closed in about this (three times the delay: see `delay`)
    start_ramp: float = 0.3         # [throttle/s] a start that has not moved rises this fast
    max_throttle: float = 0.6       # the ceiling
    steer_rate: float = 4.0         # [1/s] the servo's own pace
    throttle_rate: float = 2.0      # [1/s] upward; off is at once. The Pico's own ramp (the driver's
                                    # throttle_ramp): the two are to be the same. 0: none
    neutral: float = 0.3            # [s] at rest before the other direction
    response: float = 20.0          # [m/s^2 per unit throttle] guess (2026-12-05, from the speed after 26 steps
                                    # of the throttle in a drive: 20 forward, 18 back)
    rise: float = 0.07              # [throttle per m/s] guess (the same drive, speeds held: 0.07 forward, 0.09 back)
    extra: float = 0.05             # [throttle] guess
    curvature: float = 1.5          # [1/m] guess at full steering, either side


@dataclass
class Output:
    steer: float = 0.0
    drive: float = 0.0
    stalled: bool = False


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def sign(x):
    return (x > 0) - (x < 0)


class Trust:
    """Odometry that cannot be true. A car cannot change its speed by more than JOLT in a second, nor
    its yaw rate by more than SPIN: a sample that says so is the odometry, not the car ('jolt'). 'doubt'
    for DISTRUST after it (nothing is learned), 'jumping' from the third of them within that time (the
    odometry is not driven on either), 'ok' once it has been quiet for as long.

    2026-11-15: after climbing over something the pose jumped for ten seconds before it was called
    blind -- 4.7 m/s, -2 m/s, 60 m/s^2 -- and everything was learned from that."""

    def __init__(self):
        self.last, self.jolts, self.until = None, 0, -math.inf

    def forget(self):
        """After a gap: the next sample has nothing to be compared with."""
        self.last = None

    def check(self, t, h, v, w):
        jolt = self.last is not None and (abs(v - self.last[0]) > JOLT * h or abs(w - self.last[1]) > SPIN * h)
        self.last = (v, w)
        if jolt:
            self.jolts = self.jolts + 1 if t < self.until else 1
            self.until = t + DISTRUST
        if t >= self.until:
            self.jolts = 0
            return 'ok'
        return 'jumping' if self.jolts >= 3 else 'jolt' if jolt else 'doubt'


class Latch:
    """Is the car rolling, and which way: rolling once the speed is over MOVE on two samples running
    the same way, at rest once it has been under REST for REST_FOR, turned round by two samples over
    MOVE the other way (pushed, or a slope)."""

    def __init__(self):
        self.rolling, self.dir, self.since = False, 0, -math.inf
        self.count, self.slow_since = 0, None

    def update(self, t, v):
        """True on the sample it starts to roll, or to roll the other way."""
        d, moving = sign(v), abs(v) > MOVE
        if not self.rolling:
            self.count = self.count + 1 if moving and d == self.dir else int(moving)
            self.dir = d if moving else self.dir
            if self.count >= 2:
                self.rolling, self.since, self.slow_since = True, t, None
            return self.rolling
        if abs(v) < REST:
            self.slow_since = t if self.slow_since is None else self.slow_since
            if t - self.slow_since >= REST_FOR:
                self.rolling, self.count = False, 0
            return False
        self.slow_since = None
        self.count = self.count + 1 if moving and d != self.dir else 0
        if self.count >= 2:
            self.dir, self.since, self.count = d, t, 0
            return True
        return False

    def stopped(self):
        """Told from outside that the car stands (the direction it last rolled is kept)."""
        self.rolling, self.count, self.slow_since = False, 0, None


class Way:
    """One direction of travel, as the throttle knows it. A resistance of zero is 'not known': the car
    has not rolled this way since the controller started (the ground is today's, so it is not saved)."""

    def __init__(self, settings):
        self.response, self.rise, self.extra = settings.response, settings.rise, settings.extra
        self.resistance = 0.0
        self.kept = 0.0             # the resistance when the car last kept up with what was asked

    def holds(self, speed):
        """The throttle that holds this speed."""
        return self.resistance + self.rise * speed


class Turn:
    """One direction of travel, as the steering knows it: curvature = straight + gain[side] * steering,
    side +1 for steering to the left, -1 to the right."""

    def __init__(self, curvature):
        self.straight = 0.0
        self.gain = {1: curvature, -1: curvature}
        self.seen = {1: 0, -1: 0}   # samples steered HARD to each side
        self.end = {1: 0.0, -1: 0.0}    # [1/m] the turn they showed: the mean of the last SEEN of them

    def at(self, steer):
        return self.straight + self.gain[1 if steer >= 0.0 else -1] * steer

    def steer_for(self, curvature):
        """The steering that drives this curvature; the end of the steering for more than the car has."""
        k = curvature - self.straight
        return clamp(k / self.gain[1 if k >= 0.0 else -1], -1.0, 1.0)

    def most(self, side):
        """The sharpest the car turns to that side [1/m]: what it was seen to do with the steering at its
        end, once that has been seen often enough; until then what the line says. (The line runs straight
        through all the steering and the car's turn flattens toward the end: 2026-12-05, two drives, the
        line said 1.5 to 1.8 1/m where the car did 1.4 to 1.7. Whoever plans a path needs what it does.)"""
        if self.seen[side] >= SEEN and self.end[side] > 1e-3:
            return self.end[side]
        return max(side * self.at(float(side)), 1e-3)

    def learn(self, steer, curvature):
        """One sample of driving. The miss goes to the middle and to the side steered to, by how far the
        steering was from the middle: near it, a miss is the middle's; far from it, the side's."""
        side = 1 if steer >= 0.0 else -1
        miss = curvature - self.at(steer)
        size = STRAIGHT_SHARE ** 2 + steer * steer
        self.straight = clamp(self.straight + STEER_RATE * miss * STRAIGHT_SHARE ** 2 / size, *LIMITS['straight'])
        self.gain[side] = clamp(self.gain[side] + STEER_RATE * miss * steer / size, *LIMITS['gain'])
        if abs(steer) >= HARD:
            self.seen[side] = min(self.seen[side] + 1, SEEN)
            self.end[side] += (side * curvature - self.end[side]) / self.seen[side]


class Controller:
    def __init__(self, settings=None):
        self.set = settings or Settings()
        self.ways = {1: Way(self.set), -1: Way(self.set)}
        self.turns = {1: Turn(self.set.curvature), -1: Turn(self.set.curvature)}
        self.trim = {1: 0.0, -1: 0.0}           # steering added to what the turn line says, per direction
        self.twist, self.trust, self.latch = TwistEstimator(), Trust(), Latch()
        self.jumping = False
        self.late = False                       # this pose reached the node long after it was taken
        self.age = 0.0                          # [s] how long after
        self.commands = deque(maxlen=256)       # (stamp, steer, throttle) as sent, under the stamp of the pose they answered
        self.t = None
        self.h = self.v = self.w = 0.0          # the last sample: its step, speed and yaw rate
        self.speed = 0.0                        # the observer's speed, the way the car rolls
        self.turning = None                     # the curvature of this sample, where it can be told
        self.asked = 0.0                        # the speed asked, whichever way
        self.mode = 'stop'
        self.steer = self.drive = 0.0
        self.start_t = self.broke = None        # a start: since when, and the throttle that was on when it first moved
        self.held = None                        # ...past what the last start took: (the throttle held, since when, of which start, steps)
        self.launch = None                      # the last start, until it is judged: (when it rolled, what broke it free, which way)
        self.over = False                       # too fast under a push: the throttle is off
        self._pose = self.start_pose = (0.0, 0.0, 0.0)
        self.at_most_since = None               # since when at the most throttle without moving
        self.wanted_since = None                # since when it has been asked to move and has not
        self.zero_since = -math.inf             # since when the throttle has been at zero (None: it is not)
        self.rest_until = -math.inf             # letting go of a car that does not move: until when
        self.following = False                  # the odometry can be driven on
        self.events = []                        # (what, what happened), for the node's log

    def sent(self, stamp):
        """(steer, throttle) in force at `stamp`."""
        for t, steer, throttle in reversed(self.commands):
            if t <= stamp:
                return steer, throttle
        return 0.0, 0.0

    # -- in: one pose, then either a request or what a person sent ---------------------------

    def sample(self, t, x, y, psi, late=False, age=0.0):
        """One pose of the rear axle: learned from where it can be. -> can the odometry be driven on."""
        ok = all(math.isfinite(n) for n in (t, x, y, psi))
        step = self.twist.update(t, x, y, psi) if ok else None
        if ok:
            self._pose = (x, y, psi)
        if step is None or step[0] > GAP:       # the first pose, a bad one, or a gap: stand, start again
            self.trust.forget()
            self._stand(t if ok else self.t)
            return False
        self.late, self.age = late, age
        self.t, (self.h, self.v, self.w) = t, step
        self.turning = None
        verdict = self.trust.check(t, *step)
        if (verdict == 'jumping') != self.jumping:
            self.jumping = not self.jumping
            self.events.append(('odometry', 'it jumps: not driven on, and nothing learned, until it is quiet'
                                if self.jumping else 'quiet again'))
        if verdict == 'jumping':
            self._stand(t)
            return False
        if verdict != 'jolt':                   # the one sample that cannot be true says nothing at all
            if self.latch.update(t, self.v):
                self.speed = abs(self.v)
            # A sample that came late says what the car did, but not what a command did to it: the
            # commands since were sent without it (2026-11-16: the Pi overloaded, poses 0.4-0.7 s late,
            # and everything learned from them was wrong for the rest of the day).
            learn = verdict == 'ok' and not late
            self._follow_speed(t, learn)
            self._follow_turn(t, learn)
        self.following = True
        return True

    def drive_for(self, cmd_v, cmd_w):
        """The command for a request (speed [m/s], yaw rate [rad/s]), after the pose it answers."""
        if not self.following:
            return Output()
        if not (math.isfinite(cmd_v) and math.isfinite(cmd_w)):
            cmd_v = cmd_w = 0.0
        want = sign(cmd_v) if abs(cmd_v) >= MIN_SPEED else 0
        self.asked = abs(cmd_v) if want else 0.0
        throttle = self._throttle(self.t, want)
        return self._send(self.t, self._steering(self.t, want, cmd_w / cmd_v if want else 0.0), throttle)

    def by_hand(self, steer, throttle):
        """What a person sends instead (the sliders, raw), after the pose: recorded as the Pico will have
        done it, to learn from; the controller itself stands by."""
        if not self.following:
            return
        self._idle()
        self._send(self.t, clamp(steer, -1.0, 1.0), clamp(throttle, -1.0, 1.0))

    def _idle(self):
        self.asked, self.mode, self.over = 0.0, 'stop', False
        self.start_t = self.at_most_since = self.wanted_since = self.launch = None

    def _stand(self, t):
        """No odometry to drive on: zero out, and from rest again when it is back."""
        self.following, self.latch = False, Latch()
        self._idle()
        self.steer = self.drive = 0.0
        if t is not None:
            self.t = t
            self.commands.append((t, 0.0, 0.0))

    # -- the speed side: following and learning ----------------------------------------------

    def _follow_speed(self, t, learn):
        """The observer: the speed the model expected from the push that acted, against the speed seen;
        the miss goes to the speed, to the resistance, and (where the speed was meant to change) to the
        response."""
        if not self.latch.rolling:
            return
        d = self.latch.dir
        way, speed = self.ways[d], d * self.v
        push = d * self.sent(t - self.set.delay - self.h / 2.0)[1]
        if push < MIN_PUSH:                     # coasting: nothing to compare with
            self.speed = max(speed, 0.0)
            return
        if not way.resistance:                  # the first roll this way (driven by hand): from what is pushing now
            way.resistance, self.speed = self._first(way, push), max(speed, 0.0)
            return
        was = self.speed
        expected = way.response * (push - way.holds(was))       # [m/s^2] what that push was to do to the speed
        miss = speed - (was + expected * self.h)
        wo = self.set.observer
        self.speed = max(0.0, speed - (1.0 - min(1.0, 2.0 * wo * self.h)) * miss)
        if not learn:
            return
        # The same miss teaches two more numbers, by what the push was doing. `pushed`: how much of the
        # sample is a push that was to change the speed -- much more than NOISE, all of it; within the
        # noise, little; holding the speed, none.
        pushed = expected * expected / (expected * expected + NOISE * NOISE)
        # Holding a speed, the throttle it took `more` of than the model had is the ground's (the
        # resistance) and, a share growing with the speed, the rise's. Driving at one speed cannot tell
        # the two apart; driving at several does, and that sorts them.
        more = -wo * wo * self.h * miss / way.response
        if was > 0.0:
            share = min(1.0, RISE_RATE * was * was) * (1.0 - pushed)
            rise = clamp(way.rise + share * more / was, *LIMITS['rise'])
            more -= (rise - way.rise) * was
            way.rise = rise
        way.resistance = clamp(way.resistance + more, *LIMITS['resistance'])
        # Changing the speed, the miss is the response's: toward what the sample saw of it. (Until
        # 2026-12-05 every sample over a threshold counted in full, however small its push: a hundred
        # such in eight minutes, each moving the response as far as it was let, walked it from 7.5 to 21
        # and 26, and to 38 on the way.)
        if expected:
            way.response = clamp(way.response * (1.0 + B_RATE * pushed * miss / (expected * self.h)), *LIMITS['response'])
        if (self.asked and not self.over and t - self.latch.since >= SETTLED
                and KEEPING * self.asked <= speed <= self.asked + OVER / 3.0):
            way.kept = way.resistance

    # -- throttle ------------------------------------------------------------------------

    def _throttle(self, t, want):
        rolling = self.latch.rolling
        if not want or rolling:
            self.wanted_since = None
        elif self.wanted_since is None:
            self.wanted_since = t
        if not want:
            self._idle()
            return 0.0
        # Asked the other way while rolling: off (at zero this car brakes itself) until it only crawls,
        # and then it counts as standing. Not "until the odometry reads nothing": stuck nose-down in a
        # hole (2026-11-15 16:49) the odometry read 0.05-0.11 m/s forward for as long as the car sat
        # there, and four seconds of asking to back out were answered with no throttle at all.
        if rolling and self.latch.dir != want and abs(self.v) < CRAWL:
            self.latch.stopped()
            rolling = False
        if (rolling and self.latch.dir != want) or t < self.rest_until:
            self.mode, self.start_t, self.at_most_since, self.launch = 'coast', None, None, None
            return 0.0
        way = self.ways[want]
        return want * (self._roll(t, way) if rolling else self._start(t, want, way))

    def _start(self, t, want, way):
        """From rest: from a little under what a start takes (resistance + extra), up until it moves. A
        car that has not rolled this way knows no resistance: from zero, up."""
        if (self.mode != 'start' and self.latch.dir and want != self.latch.dir
                and (self.zero_since is None or t - self.zero_since < self.set.neutral)):
            self.mode = 'coast'                 # the pause at zero before the other direction; coasting
            return 0.0                          # to rest was at zero already and counts
        if self.mode == 'drive':
            self._came_to_rest(t, want, way)
        if self.start_t is None:
            self.start_t, self.broke, self.start_pose = t, None, self._pose
        self.mode, most = 'start', self.set.max_throttle
        travel = want * ((self._pose[0] - self.start_pose[0]) * math.cos(self.start_pose[2])
                         + (self._pose[1] - self.start_pose[1]) * math.sin(self.start_pose[2]))
        if want * self.v > HINT and travel > START_TRAVEL:
            # The first sign of motion: to the rolling value at once, while the latch waits for a second
            # sample. What was on when it moved (a sample before it showed) is kept for the judging.
            if self.broke is None:
                self.broke = want * self.sent(t - self.set.delay - self.h)[1]
            way.resistance = way.resistance or self._first(way, self.broke)
            return min(most, way.holds(self.asked))
        self.broke = None
        u = self._rise(t, way)
        if u < most:
            self.at_most_since = None
            return u
        # At the most and not moving: something holds the car. Held there, the motor pulls all the
        # current it can for as long as it is asked; let go, wait, try again.
        self.at_most_since = t if self.at_most_since is None else self.at_most_since
        if t - self.at_most_since >= LET_GO_AFTER:
            self.rest_until, self.start_t, self.at_most_since = t + LET_GO_FOR, None, None
            self.events.append(('stalled', f'{most:.2f} of throttle for {LET_GO_AFTER} s and it does not move: '
                                           f'letting go for {LET_GO_FOR} s'))
            return 0.0
        return most

    @staticmethod
    def _first(way, push):
        """The resistance of a car that has not rolled this way yet, from the throttle it first moved
        under: that, less the extra a start takes."""
        return clamp(push - way.extra, *LIMITS['resistance'])

    def _came_to_rest(self, t, want, way):
        """It was rolling under a push and stands again. Right after a start that took more than a start
        should: the ground does take more (what broke it free, less the extra), and the next start has
        it. Otherwise something stopped the car, and the resistance, which rose against that as the car
        slowed, goes back to what it was when the car last kept up."""
        launch, self.launch = self.launch, None
        if launch and launch[2] == want and t - launch[0] < LAUNCH + REST_FOR:
            taken = clamp(launch[1] - way.extra, *LIMITS['resistance'])
            if taken > way.resistance:
                self.events.append((f"ground ({'forward' if want > 0 else 'reverse'})",
                                    f'it broke free at {launch[1]:.2f} and stood again at {way.resistance:.2f}: '
                                    f'the ground takes {taken:.2f}'))
                way.resistance = taken
        elif way.kept:
            way.resistance = way.kept

    def _rise(self, t, way):
        """The throttle of a start that has not moved yet. Up to what a start takes it rises at
        start_ramp. Past that it goes a step at a time, each held for as long as its effect takes to
        show: the car's delay, a sample, and how late the poses are coming.

        Rising all the way at start_ramp, the throttle went on rising while the answer was on its way:
        2026-11-17, a loaded Pi, poses half a second late -- 14 starts ran to 0.43-0.48 of throttle
        over 0.7 s where the car goes at about 0.25, and it left at 1 m/s for a request of 0.2."""
        floor = way.resistance + way.extra if way.resistance else 0.0
        ramp = START_UNDER * floor + self.set.start_ramp * (t - self.start_t)
        if not floor or ramp < floor:
            return ramp
        wait = self.set.delay + self.h + self.age
        if self.held is None or self.held[2] != self.start_t:
            self.held = (floor, t, self.start_t, 0)
        elif t - self.held[1] >= wait:
            n = self.held[3]
            base = START_DV / max(way.response * wait, 1e-6)
            step = clamp(base * (START_GROW ** max(0, n - 2)), START_STEP_MIN, START_STEP_MAX)
            self.held = (self.held[0] + step, t, self.start_t, n + 1)
        return self.held[0]

    def _roll(self, t, way):
        """Rolling the way asked: what holds the speed it has, and what closes the gap to the asked speed."""
        d = self.latch.dir
        if self.mode == 'start':                # it just broke free
            broke = self.broke if (self.broke or 0.0) >= MIN_PUSH else d * self.sent(t - self.set.delay - self.h)[1]
            way.resistance = way.resistance or self._first(way, broke)
            if broke >= MIN_PUSH and not self.late:
                self.launch = (t, broke, d)
        self.mode, self.start_t = 'drive', None
        if self.launch and t - self.launch[0] >= LAUNCH:
            # A start like any other: what it took over what now holds the speed is the car's own.
            seen = self.launch[1] - way.resistance
            way.extra = clamp(way.extra + clamp(EXTRA_RATE * (seen - way.extra), -EXTRA_STEP, EXTRA_STEP), *LIMITS['extra'])
            self.launch = None
        gap = self.asked - self.speed
        u = way.holds(self.speed) + gap / (way.response * self.set.close_in)
        held = way.kept + way.rise * self.speed if way.kept else MIN_PUSH
        over = min(self.speed, d * self.v) - self.asked         # seen to be, not only reckoned to be: the
        if over > max(OVER, OVER_SHARE * self.asked) and (u > held or self.over):   # observer's speed runs
            # ahead of a car that does not answer its throttle (held by something, on ground that takes more)
            # Too fast, and the model would still give it more than held its speed when it last kept up:
            # it takes the ground for harder than it is (a car that was held and came free, a start taken
            # for harder ground). Off until it is back; the resistance back to that. (Asked to go slower,
            # the same gap is just slowing: the model gives less than that, and nothing is wrong with it.)
            if not self.over:
                self.over, self.launch = True, None
                was = way.resistance
                way.resistance = min(was, way.kept or was)
                self.events.append(('too fast', f'{self.speed:.2f} m/s for {self.asked:.2f} asked: throttle off; '
                                                f'resistance {was:.2f} -> {way.resistance:.2f}'))
            return 0.0
        self.over = False
        return clamp(u, 0.0, self.set.max_throttle)

    # -- the turn side -------------------------------------------------------------------

    def _driven(self, t):
        """Is the car moving under its own throttle? Carried, pushed by hand or rolling on after the
        throttle was taken off, where it goes is not what its steering does (2026-11-15: moved by
        hand at 1 m/s with the wheels straight, the middle of the curve learned -1.06 1/m)."""
        return self.latch.dir * self.sent(t - self.set.delay)[1] >= MIN_PUSH

    def _follow_turn(self, t, learn):
        """The turn the car did in this sample, and from it the turn line."""
        if not self.latch.rolling or abs(self.v) < STEER_SPEED:
            return
        curvature = self.w / self.v
        if abs(curvature) >= 3.0 * self.set.curvature:      # more than any steering gives: a glitch
            return
        self.turning = curvature
        if not learn or t - self.latch.since < STEER_SETTLE or not self._driven(t):
            return
        # Only with the steering held: while it moves, the yaw is still on its way to it (replayed on the
        # drive of 2026-11-15: full right read 1.2 1/m with those samples, 1.5 without).
        steer, before = (self.sent(t - self.set.steer_delay - back)[0] for back in (0.0, STEER_HELD))
        if abs(steer - before) < STEER_STILL:
            self.turns[self.latch.dir].learn(steer, curvature)

    def _steering(self, t, want, curvature):
        if not want:
            return 0.0
        turn = self.turns[want]
        # The trim: the turn the car did against the one the steering now showing was sent for (what the
        # line says of it, the trim taken off again). Not against the turn asked: the servo is still on
        # its way to that, and a trim fed on that swings the wheels past it. And not while the steering
        # is at its end and more is wanted: there is no more.
        if self.turning is not None and self.latch.dir == want:
            was = self.sent(t - self.set.steer_delay)[0]
            miss = turn.at(was - self.trim[want]) - self.turning
            if not (abs(self.steer) >= 1.0 and miss * self.steer > 0.0):
                gain = turn.gain[1 if was >= 0.0 else -1]
                self.trim[want] = clamp(self.trim[want] + TRIM_RATE * miss / gain * self.h, -TRIM_MOST, TRIM_MOST)
        return clamp(turn.steer_for(curvature) + self.trim[want], -1.0, 1.0)

    # -- out -----------------------------------------------------------------------------

    def _send(self, t, steer, throttle):
        """At the actuators' pace, so that what is recorded is what they did: the steering at the
        servo's; the throttle up no faster than `throttle_rate`, off at once, and from neutral when it
        changes direction (the Pico's ramp does the same with what it is sent)."""
        reach = self.set.steer_rate * self.h
        up = self.set.throttle_rate * self.h if self.set.throttle_rate > 0.0 else math.inf
        self.steer += clamp(steer - self.steer, -reach, reach)
        if throttle * self.drive < 0.0:
            self.drive = 0.0
        rising = abs(throttle) > abs(self.drive)
        self.drive = self.drive + clamp(throttle - self.drive, -up, up) if rising else throttle
        self.commands.append((t, self.steer, self.drive))
        if self.drive != 0.0:
            self.zero_since = None
        elif self.zero_since is None:
            self.zero_since = t
        stalled = self.wanted_since is not None and t - self.wanted_since > STALLED_AFTER
        return Output(steer=self.steer, drive=self.drive, stalled=stalled)

    # -- what it knows -------------------------------------------------------------------

    def radii(self):
        """({forward_left: m, ...}, both forward sides measured?): the tightest turn per direction and
        side; one not driven hard yet is what the turn line says."""
        out = {f'{name}_{turn}': 1.0 / self.turns[d].most(side)
               for d, name in ((1, 'forward'), (-1, 'reverse')) for turn, side in (('left', 1), ('right', -1))}
        return out, all(n >= SEEN for n in self.turns[1].seen.values())

    def state(self):
        """What is worth keeping across a restart: the car's own numbers. Not the resistance: that is
        the ground of the day, and the first start finds it."""
        return dict(version=2,
                    throttle={name: dict(response=self.ways[d].response, rise=self.ways[d].rise,
                                         extra=self.ways[d].extra)
                              for d, name in ((1, 'forward'), (-1, 'reverse'))},
                    steering={name: dict(straight=self.turns[d].straight, left=self.turns[d].gain[1],
                                         right=self.turns[d].gain[-1], seen_left=self.turns[d].seen[1],
                                         seen_right=self.turns[d].seen[-1], end_left=self.turns[d].end[1],
                                         end_right=self.turns[d].end[-1])
                              for d, name in ((1, 'forward'), (-1, 'reverse'))})

    def load(self, state):
        """Take a saved state; False (and nothing changed) if it is not one."""
        def inside(value, name):
            return LIMITS[name][0] <= value <= LIMITS[name][1]
        try:
            if state['version'] != 2:
                return False
            read = {}
            for d, name in ((1, 'forward'), (-1, 'reverse')):
                throttle, steering = state['throttle'][name], state['steering'][name]
                read[d] = (float(throttle['response']), float(throttle['extra']), float(steering['straight']),
                           float(steering['left']), float(steering['right']),
                           int(steering['seen_left']), int(steering['seen_right']),
                           float(throttle.get('rise', self.set.rise)),      # not in a file from before 2026-12-05,
                           float(steering.get('end_left', 0.0)), float(steering.get('end_right', 0.0)))     # nor these
        except (KeyError, TypeError, ValueError, AttributeError):
            return False
        if not all(inside(r[0], 'response') and inside(r[1], 'extra') and inside(r[2], 'straight')
                   and inside(r[3], 'gain') and inside(r[4], 'gain') and min(r[5:7]) >= 0 and inside(r[7], 'rise')
                   and all(math.isfinite(end) and end >= 0.0 for end in r[8:]) for r in read.values()):
            return False
        for d, (response, extra, straight, left, right, seen_left, seen_right, rise, end_left, end_right) in read.items():
            self.ways[d].response, self.ways[d].extra, self.ways[d].rise = response, extra, rise
            turn = self.turns[d]
            turn.straight, turn.gain, turn.end = straight, {1: left, -1: right}, {1: end_left, -1: end_right}
            # an end counted and not kept (a file from before the ends were) is to be seen again
            turn.seen = {side: min(seen, SEEN) if turn.end[side] else 0 for side, seen in ((1, seen_left), (-1, seen_right))}
        return True
