# Copyright 2026 Lucas Foulkes
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE file or at https://opensource.org/licenses/MIT.

"""The controller: a speed request in, steering and throttle out, the car learned on the way.

Two ideas, one for each actuator.

Throttle -- everything that holds the car back is one number. Rolling one way,

    dv/dt = b * (throttle(t - delay) - resistance)

`resistance` is the floor, the drag, a slope, a carpet edge, a battery running down: whatever it
takes in throttle to keep this speed right now. An observer follows it from every odometry sample
(the speed the model got wrong, turned into throttle), so nothing about the ground has to be known
or told apart. The throttle is that resistance plus what closes the gap to the asked speed in
`close_in` seconds, the gap measured against the speed the car will have when this command arrives.
`b`, how strongly the car answers, is corrected from the same miss while the speed changes. From
rest the throttle rises until the car moves, and what that took is where the next start begins.
(This is active disturbance rejection control with a predictor for the delay.)

Steering -- a curve, not a formula. Per direction of travel, the curvature the car was seen to drive
at each of 41 steering positions, and through those the closest curve that never turns back. Left
and right, a middle that is not quite straight, a linkage that is not linear are all just its shape;
steering for a curvature is reading it backwards. Where more steering gives no more turning the
curve is flat, and that is the lock.

Nothing about the car is typed in: Settings is how the controller behaves, and guesses that are gone
after the first minute.

The file is small pieces, each one rule, and the core that joins them:

    Lag     which delay it is, from how the input lines up with what the car then did
    Judge   the model in use against the last one found good: keep what predicts the car
    Curve   curvature against steering, and where it goes flat
    Trust   odometry that cannot be true is not learned from, nor driven on
    Latch   is the car rolling, and which way
    Way     one direction of travel: b, resistance, breakaway

The core drives on odometry or not at all: `following` says which. What happens without it (a
person driving by hand) is not its business, nor is the battery: it is handed a `limit` on the
throttle and keeps to it. One rule is here for the motor's sake: a car that does not move at the
most it is given is let go.

Per direction because a car backing up is a different car. Nothing here does I/O: the node
(node.py) feeds poses and requests in and sends what comes out; the tests drive the same
object against a numerical car.
"""
import math
from collections import deque
from dataclasses import dataclass

from .motion import TwistEstimator

MODES = ('stop', 'start', 'drive', 'coast')
LIMITS = dict(b=(3.0, 40.0), resistance=(0.02, 0.9), breakaway=(0.05, 0.9))
MIN_PUSH = 0.03             # throttle under this does not push
MIN_SPEED = 0.03            # [m/s] a request under this is a request to stand

# Lag
LAGS = tuple(i / 15.0 for i in range(10))   # [s] candidate delays, an odometry sample apart
LAG_MEMORY = 300            # samples a Lag remembers
LAG_MIN, LAG_SURE = 45, 0.3  # a delay is believed from this many samples on, lined up at least this well
LAG_NEARLY = 0.9            # ...the earliest candidate within this much of the best is the one
LAG_STEP = 0.2              # ...and then moves this far toward what was found, each sample

# Judge
JUDGE_MEMORY = 120          # informative samples the two models' misses are averaged over
JUDGE_MIN = 45              # ...and how many before a verdict
KEEP_AFTER = 45             # the model in use becomes the kept one after predicting as well for this many
KEEP_STEERING_AFTER = 300   # the same for the steering: about half a minute of held steering
WORSE = 1.5                 # ...and is given up when its squared miss is this many times the kept one's

# Curve
BINS = 41                   # steering positions a curve keeps, -1 .. 1 (0.05 apart)
TAUGHT = 3.0                # samples at a position before it is part of the curve
FLAT = 0.03                 # of a curve's whole range: steering further for less than this is not worth it
SEEN = 15.0                 # samples at or beyond a curve's reach before that lock counts as measured
CURVE_MEMORY = 60           # samples a position of the curve remembers
STEER_SPEED = 0.15          # [m/s] slower than this, yaw rate / speed is noise: no steering sample
STEER_SETTLE = 0.5          # [s] after a start or a change of direction before steering is learned
STEER_HELD, STEER_STILL = 0.3, 0.08     # [s], [steering]: held this still for this long: a sample of the curve

# Trust
JOLT, SPIN = 8.0, 30.0      # [m/s^2], [rad/s^2] more change than this between samples is not the car
                            # (driving on 2026-11-15: 4.3 and 11 at the most)
DISTRUST = 1.0              # [s] nothing is learned for this long after such a sample

# Latch
MOVE, REST = 0.06, 0.03     # [m/s] over MOVE twice running: rolling; under REST for REST_FOR: at rest
REST_FOR = 0.3              # [s]
CRAWL = 0.15                # [m/s] slower than this, throttle the other way is not braking a moving car

# the observer
TELL = 0.5                  # [m/s^2] a sample teaches b where the model expects the speed to change this fast
B_RATE, B_STEP = 0.1, 0.08  # how far one sample moves b toward what it saw; and at most, of itself

# a start
START_UNDER = 0.8           # it begins at this much of what last broke the car free
START_DV = 0.08             # [m/s] launch speed-overshoot budget per step past known breakaway (scaled by b and lag)
START_STEP_MIN, START_STEP_MAX = 0.02, 0.12
START_GROW = 1.25           # gentle geometric step growth after repeated zero-motion probes on harder terrain
HINT = 0.03                 # [m/s] the asked way: probably moving (a sample before the latch says so)
START_TRAVEL = 0.002        # [m] minimum forward displacement to confirm a HINT is not backward-then-forward tire sway
ROLLING = 0.8               # of what broke the car free: the first guess at what keeps it rolling
BREAK_BLEND = 0.5           # how far one start moves the remembered breakaway
STALLED_AFTER = 2.0         # [s] asked to start and not moving: reported

LET_GO_AFTER, LET_GO_FOR = 1.5, 2.0     # [s] at the most throttle without moving: let go; and for how long
OVER = 0.05                 # a limit on the throttle is never taken under the breakaway plus this


@dataclass
class Settings:
    """How the controller behaves. Nothing here describes this car: what it takes to roll and to
    start is found on the first start (the throttle rises from zero until the car moves), the rest
    within the first minute. The guesses are any small car, there only so that the first seconds
    have something to go by."""
    delay: float = 0.1              # [s] guess: a throttle command to its effect in the odometry
    steer_delay: float = 0.2        # [s] guess: the same for steering
    observer: float = 5.0           # [rad/s] how fast the resistance is followed
    close_in: float = 0.4           # [s] a speed gap is closed in about this
    start_ramp: float = 0.3         # [throttle/s] a start that has not moved rises this fast
    max_throttle: float = 0.6       # ceiling while rolling
    stall_throttle: float = 0.0     # ceiling while stalled (|v|<=0.06 m/s); 0 disables (uses max_throttle)
    steer_rate: float = 4.0         # [1/s] output slew: the servo's own pace
    throttle_rate: float = 2.0      # [1/s] upward only; off is at once
    neutral: float = 0.3            # [s] at rest before the other direction
    b: float = 10.0                 # [m/s^2 per unit throttle] guess; learned from the first changes of speed
    curvature: float = 1.5          # [1/m] guess at full steering (tan(wheel angle) / wheelbase); its sign
                                    # is the servo: negative for one that turns the other way


@dataclass
class Output:
    steer: float = 0.0
    drive: float = 0.0
    v: float = 0.0
    psidot: float = 0.0
    stalled: bool = False


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def sign(x):
    return (x > 0) - (x < 0)


class Lag:
    """Which delay it is: for every candidate, how well the input that far back lines up with what
    the output did (a running correlation over LAG_MEMORY samples). Only samples in which the input
    was moving say anything; the caller gives it those, each input less the mean over the candidates."""

    def __init__(self):
        self.xy, self.xx, self.yy, self.n = [0.0] * len(LAGS), [0.0] * len(LAGS), 0.0, 0

    def add(self, inputs, output):
        self.n += 1
        a = max(1.0 / LAG_MEMORY, 1.0 / self.n)
        mean = sum(inputs) / len(inputs)
        self.yy += a * (output * output - self.yy)
        for i, x in enumerate(inputs):
            self.xy[i] += a * ((x - mean) * output - self.xy[i])
            self.xx[i] += a * ((x - mean) ** 2 - self.xx[i])

    def found(self):
        """(delay, how well it lines up 0..1), the peak placed between candidates by a parabola
        through the best and its neighbours; None before LAG_MIN samples."""
        if self.n < LAG_MIN:
            return None
        score = [self.xy[i] / math.sqrt(max(self.xx[i] * self.yy, 1e-12)) for i in range(len(LAGS))]
        # The earliest that lines up nearly as well as the best: a throttle going on and off in a
        # rhythm lines up again one period later, and taken for the delay that makes the rhythm worse.
        best = max(score)
        if best <= 0.0:
            return LAGS[0], 0.0
        i = next(j for j in range(len(LAGS)) if score[j] >= LAG_NEARLY * best)
        shift = 0.0
        if 0 < i < len(LAGS) - 1:
            bend = score[i - 1] - 2.0 * score[i] + score[i + 1]
            shift = clamp(0.5 * (score[i - 1] - score[i + 1]) / bend, -0.5, 0.5) if abs(bend) > 1e-9 else 0.0
        return LAGS[i] + shift * (LAGS[1] - LAGS[0]), score[i]


class Judge:
    """Two models of the same thing, the one in use and the last one found good, each with its miss
    on every sample that tells: a running mean of the squares. 'back' when the one in use has come to
    predict clearly worse than the kept one (WORSE times its squared miss), 'keep' when it has
    predicted at least as well for `keep_after` samples, else None. Either verdict starts the count
    again."""

    def __init__(self, keep_after):
        self.keep_after, self.in_use, self.kept, self.n = keep_after, 0.0, 0.0, 0

    def add(self, miss, kept_miss):
        self.n += 1
        a = max(1.0 / JUDGE_MEMORY, 1.0 / self.n)
        self.in_use += a * (miss * miss - self.in_use)
        self.kept += a * (kept_miss * kept_miss - self.kept)
        verdict = None
        if self.n >= JUDGE_MIN and self.in_use > WORSE * self.kept + 1e-9:
            verdict = 'back'
        elif self.n >= self.keep_after and self.in_use <= self.kept:
            verdict = 'keep'
        if verdict:
            self.in_use, self.kept, self.n = 0.0, 0.0, 0
        return verdict


class Curve:
    """Curvature against steering for one direction of travel.

    What was seen is kept as it was seen: at each of BINS steering positions, the mean curvature the
    car drove there. The curve is the closest thing to those means that never turns back as the
    steering goes on (isotonic regression: neighbours that disagree with that order are pooled into
    one value). Nothing about its shape is assumed, so left and right, a middle that is off, a
    linkage that is not linear all come out as they are -- and where more steering gives no more
    turning the fit is flat, which is how the lock is known: `reach` is the least steering that
    gets all but FLAT of the most the car turns that way, and no more than that is ever sent, but
    for one step past it to see whether that is still so."""

    def __init__(self, gain):
        self.x = [-1.0 + 2.0 * i / (BINS - 1) for i in range(BINS)]
        self.gain = gain
        self.mean = [0.0] * BINS            # the curvature seen at each position
        self.n = [0.0] * BINS               # ...and how much of it (up to CURVE_MEMORY)
        self.k = [gain * x for x in self.x]     # the curve
        self.reach = [0, BINS - 1]          # the bins where it stops paying to steer further, each way

    def copy(self):
        twin = Curve(self.gain)
        twin.mean, twin.n = list(self.mean), list(self.n)
        twin.fit()
        return twin

    def _cell(self, steer):
        """(i, f): steer lies between positions i and i + 1, the fraction f of the way."""
        p = (clamp(steer, -1.0, 1.0) + 1.0) * (BINS - 1) / 2.0
        i = min(int(p), BINS - 2)
        return i, p - i

    def at(self, steer):
        i, f = self._cell(steer)
        return self.k[i] + f * (self.k[i + 1] - self.k[i])

    def learn(self, steer, curvature):
        """One sample of driving: the running means of the two positions beside it, each by its share."""
        i, f = self._cell(steer)
        for j, share in ((i, 1.0 - f), (i + 1, f)):
            if share > 0.0:
                self.n[j] = min(self.n[j] + share, CURVE_MEMORY)
                self.mean[j] += share / self.n[j] * (curvature - self.mean[j])
        self.fit()

    def fit(self):
        """The curve from the means: pooled into order where they were seen, straight between, and
        beyond the last one seen each way in proportion to it (the guess scaled to what was found)."""
        s = sign(self.gain)
        seen = [j for j in range(BINS) if self.n[j] >= TAUGHT]
        if not seen:
            self.k, self.reach = [self.gain * x for x in self.x], [0, BINS - 1]
            return
        blocks = []                         # pool adjacent violators: [value, weight, positions]
        for j in seen:
            blocks.append([s * self.mean[j], self.n[j], 1])
            while len(blocks) > 1 and blocks[-2][0] >= blocks[-1][0]:
                value, weight, count = blocks.pop()
                blocks[-1] = [(blocks[-1][0] * blocks[-1][1] + value * weight) / (blocks[-1][1] + weight),
                              blocks[-1][1] + weight, blocks[-1][2] + count]
        fitted = [value for value, _, count in blocks for _ in range(count)]
        k = [0.0] * BINS
        for (j0, v0), (j1, v1) in zip(zip(seen, fitted), zip(seen[1:], fitted[1:])):
            for j in range(j0, j1 + 1):
                k[j] = v0 + (v1 - v0) * (j - j0) / (j1 - j0)
        k[seen[0]] = fitted[0]
        for edge, value, beyond in ((seen[0], fitted[0], range(seen[0] - 1, -1, -1)),
                                    (seen[-1], fitted[-1], range(seen[-1] + 1, BINS))):
            for j in beyond:                # in proportion where the edge is clear of the middle, else along the guess
                k[j] = (value * self.x[j] / self.x[edge] if self.x[edge] * self.x[j] > 0.0 and abs(self.x[edge]) >= 0.2
                        and value * self.x[edge] > 0.0 else value + abs(self.gain) * (self.x[j] - self.x[edge]))
        self.k = [s * v for v in k]
        low, high = k[0], k[-1]
        span = max(high - low, 1e-6)
        self.reach = [max(j for j in range(BINS) if k[j] <= low + FLAT * span),
                      min(j for j in range(BINS) if k[j] >= high - FLAT * span)]

    def steer_for(self, curvature):
        """The least steering that drives this curvature. More than the car has that way: the reach,
        and one step past it (never more: beyond the reach more steering turns the car no more)."""
        s = sign(self.gain)
        want, k = s * curvature, [s * v for v in self.k]
        low, high = self.reach
        if want >= k[high]:
            return self.x[min(high + 1, BINS - 1)]
        if want <= k[low]:
            return self.x[max(low - 1, 0)]
        for i in range(low, high):
            if k[i] <= want <= k[i + 1] and k[i + 1] > k[i]:
                return self.x[i] + (want - k[i]) / (k[i + 1] - k[i]) * (self.x[i + 1] - self.x[i])
        return 0.0

    def lock(self, side):
        """(the most the car turns that way [1/m], measured?, the steering from which it turns that
        much) for side +1 (steering positive) or -1. Measured once SEEN samples lie at or beyond the reach."""
        j = self.reach[1] if side > 0 else self.reach[0]
        beyond = range(j, BINS) if side > 0 else range(0, j + 1)
        return abs(self.k[-1 if side > 0 else 0]), sum(self.n[i] for i in beyond) >= SEEN, self.x[j]


class Trust:
    """Odometry that cannot be true. A car cannot change its speed by more than JOLT in a second, nor
    its yaw rate by more than SPIN: a sample that says so is the odometry, not the car. 'doubt' for
    DISTRUST after such a sample (nothing is learned), 'jumping' from the third of them within that
    time (the odometry is not driven on either), 'ok' once it has been quiet for as long.

    2026-11-15: after climbing over something the pose jumped for ten seconds before it was called
    blind -- 4.7 m/s, -2 m/s, 60 m/s^2 -- and everything was learned from that: b fell to its floor,
    the delay went to 0.33 s, and the car drove in steps for the rest of the session."""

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
        return 'jumping' if self.jolts >= 3 else 'doubt'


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
    """One direction of travel, as the throttle knows it. Zero is 'not known yet': the resistance
    until the car has rolled this way, the breakaway until it has started this way."""

    def __init__(self, b):
        self.b, self.resistance, self.breakaway = b, 0.0, 0.0

    @property
    def rolled(self):
        return self.resistance > 0.0


class Controller:
    def __init__(self, settings=None):
        self.set = settings or Settings()
        self.ways = {1: Way(self.set.b), -1: Way(self.set.b)}
        self.curves = {1: Curve(self.set.curvature), -1: Curve(self.set.curvature)}
        self.delay, self.steer_delay = self.set.delay, self.set.steer_delay     # learned from here on
        self.lags = {'throttle': Lag(), 'steering': Lag()}
        # The models last found good, and the judges between them and the ones in use.
        self.kept = {'delay': self.delay, 1: self.set.b, -1: self.set.b}
        self.kept_steering = {'delay': self.steer_delay, 1: self.curves[1].copy(), -1: self.curves[-1].copy()}
        self.judges = {'throttle': Judge(KEEP_AFTER), 'steering': Judge(KEEP_STEERING_AFTER)}

        self.twist, self.trust, self.latch = TwistEstimator(), Trust(), Latch()
        self.jumping = False
        self.late = False               # set by the node: this sample reached it long after it was taken
        self.age = 0.0                  # set by the node: [s] how long after it was taken this sample came
        self.held = None                # a start past the known breakaway: (the throttle held, since when, of which start)
        self.commands = deque(maxlen=256)       # (stamp, steer, throttle) as sent
        self.recent = deque(maxlen=3)           # (stamp, v, w): for the acceleration around the middle one
        self.t = None
        self.h = self.v = self.w = 0.0          # the last sample: its step, speed and yaw rate
        self.speed = self.predicted = 0.0       # the observer's speed, the way it rolls; and run ahead
        self.mode = 'stop'
        self.steer = self.drive = 0.0
        self.start_t = self.broke = None        # a start: since when, and the push that was on when it first moved
        self._pose = self.start_pose = (0.0, 0.0, 0.0)
        self.at_most_since = None               # ...since when at its most without moving
        self.wanted_since = None                # since when it has been asked to move and has not
        self.zero_since = -math.inf             # since when the throttle has been at zero (None: it is not)
        self.rest_until = -math.inf             # letting go of a car that does not move: until when
        self.limit = 1.0                        # the most throttle allowed from outside, 0..1 (see most)
        self.following = False                  # driving on odometry (else it stands, and says so)
        self.events = []                        # (what, what happened), for the node's log

    # -- what was sent -------------------------------------------------------------------
    # Commands are kept under the stamp of the odometry sample they answered, and `delay` is
    # measured the same way (from that stamp to the effect showing in the odometry), so the age
    # of the odometry is part of it and needs no separate handling.

    def sent(self, stamp):
        """(steer, throttle) in force at `stamp`."""
        for t, steer, throttle in reversed(self.commands):
            if t <= stamp:
                return steer, throttle
        return 0.0, 0.0

    # -- one odometry sample in, one command out -------------------------------------------

    def step(self, t, x, y, psi, cmd_v, cmd_w):
        ok = all(math.isfinite(n) for n in (t, x, y, psi))
        if ok:
            self._pose = (x, y, psi)
        sample = self.twist.update(t, x, y, psi) if ok else None
        if sample is None or sample[0] > 0.5:    # the first pose, a bad one, or a gap: stand, start again
            self.trust.forget()
            return self._halt(t if ok else self.t)
        if not self._take(t, *sample):          # the odometry cannot be believed: stand until it can
            return self._halt(t)
        if not (math.isfinite(cmd_v) and math.isfinite(cmd_w)):
            cmd_v = cmd_w = 0.0
        self.following = True
        return self._send(t, self._steering(cmd_v, cmd_w), self._throttle(t, cmd_v))

    def watch(self, t, v, w, steer, throttle):
        """Learn from driving this core did not do (a log, another controller, a person): the speed
        and yaw rate at `t`, and what was sent to the actuators after that sample."""
        h = t - self.t if self.t is not None else 0.0
        if 0.0 < h <= 0.5:
            self._take(t, h, v, w)
        else:
            self.t, self.v, self.w = t, v, w
            self.trust.forget()
        self.commands.append((t, steer, throttle))

    def _take(self, t, h, v, w):
        """One sample of speed and yaw rate: learned from if it can be believed. False while it
        cannot even be driven on.

        (2026-11-15, outdoors: the odometry went every few seconds, +-0.9 m/s read while standing. A
        car that only stands then is no use, so someone has to be able to drive it by hand meanwhile:
        lukuma's hand_drive does, when `following` is False.)"""
        self.t, self.h, self.v, self.w = t, h, v, w
        verdict = self.trust.check(t, h, v, w)
        if (verdict == 'jumping') != self.jumping:
            self.jumping = not self.jumping
            self.events.append(('odometry', 'it jumps: not driven on, and nothing learned, until it is quiet'
                                if self.jumping else 'quiet again'))
        if verdict == 'ok':
            if self.latch.update(t, v):
                self.speed = abs(v)
            # A sample that came late says what the car did, but not what a command did to it: the
            # commands since were sent without it. 2026-11-16: the Pi overloaded, poses 0.4-0.7 s late,
            # and from them the delay was learned as 0.33 s and b fell to its floor; with those the
            # speed loop swung between no throttle and 0.5 (0 to 0.9 m/s at 0.2 asked) for the rest of
            # the day, on-time poses or not.
            if not self.late:
                self._learn_delays(t)
                self._observe(t, h)
                self._learn_steering(t)
        return verdict != 'jumping'

    def _halt(self, t):
        """Not driving on odometry: zero out, and from rest again when it is back."""
        self.following, self.latch, self.mode = False, Latch(), 'stop'
        self.wanted_since = None
        self.start_t = self.at_most_since = None
        self.steer = self.drive = 0.0
        if t is not None:
            self.t = t
            self.commands.append((t, 0.0, 0.0))
        return Output(v=self.v, psidot=self.w)

    # -- learning the throttle -------------------------------------------------------------

    def _learn_delays(self, t):
        """Both delays, from the samples in which their input was on the move."""
        self.recent.append((t, self.v, self.w))
        if len(self.recent) < 3 or t - self.recent[0][0] > 0.5 or not self.latch.rolling:
            return
        d = self.latch.dir
        (t0, v0, _), (tm, _, _), (t2, v2, _) = self.recent
        pushes = [d * self.sent(tm - lag)[1] for lag in LAGS]
        if min(pushes) >= MIN_PUSH and max(pushes) - min(pushes) > 0.02:
            self.lags['throttle'].add(pushes, d * (v2 - v0) / (t2 - t0))            # against the acceleration
        steers = [self.sent(t - lag)[0] for lag in LAGS]
        if abs(self.v) >= STEER_SPEED and self._driven(t) and max(steers) - min(steers) > 0.05:
            self.lags['steering'].add(steers, self.w / self.v)                      # against the curvature
        for name, attribute in (('throttle', 'delay'), ('steering', 'steer_delay')):
            found = self.lags[name].found()
            if found and found[1] >= LAG_SURE:
                now = getattr(self, attribute)
                setattr(self, attribute, now + LAG_STEP * (clamp(found[0], 0.0, LAGS[-1]) - now))

    def _observe(self, t, h):
        """The observer: predict the speed from the push that acted, and split the miss between the
        speed, the resistance, and (where the speed was meant to change) b."""
        if not self.latch.rolling:
            return
        d = self.latch.dir
        way, speed = self.ways[d], d * self.v
        push = d * self.sent(t - self.delay - h / 2.0)[1]
        if push < MIN_PUSH:                     # coasting: nothing to compare with
            self.speed = max(speed, 0.0)
            return
        prev_speed = self.speed
        net = push - way.resistance
        miss = speed - (prev_speed + way.b * net * h)
        # The same sample as the kept model would have called it. Only samples in which one of the
        # two expects the speed to change say anything about either (and a model that thinks the car
        # far stronger than it is asks for so little that, by the throttle alone, none ever would).
        kept_net = d * self.sent(t - self.kept['delay'] - h / 2.0)[1] - way.resistance
        if abs(way.b * net) >= TELL or abs(self.kept[d] * kept_net) >= TELL:
            self._judge(miss, speed - (prev_speed + self.kept[d] * kept_net * h))
        wo = self.set.observer
        self.speed = max(0.0, speed - (1.0 - min(1.0, 2.0 * wo * h)) * miss)
        way.resistance = clamp(way.resistance - wo * wo * h * miss / way.b, *LIMITS['resistance'])
        # b from the same miss, where there was push in play to explain it: speeding up or slowing
        # down. At a steady speed the miss is noise and the resistance's own corrections, and b
        # learned from those crept to its floor.
        if abs(way.b * net) >= TELL:
            step = clamp(B_RATE * miss / (net * h), -B_STEP * way.b, B_STEP * way.b)
            way.b = clamp(way.b + step, *LIMITS['b'])

    def _judge(self, miss, kept_miss):
        """Keep what predicts the car, drop what does not."""
        verdict = self.judges['throttle'].add(miss, kept_miss)
        if verdict == 'back':
            self.events.append(('model', f'it had come to predict the car worse (delay {self.delay:.2f} s, b '
                                         f'{self.ways[1].b:.1f}/{self.ways[-1].b:.1f}): back to the last one that was good '
                                         f'({self.kept["delay"]:.2f} s, {self.kept[1]:.1f}/{self.kept[-1]:.1f})'))
            self.delay, self.ways[1].b, self.ways[-1].b = self.kept['delay'], self.kept[1], self.kept[-1]
            self.lags['throttle'] = Lag()
        elif verdict == 'keep':
            self.kept = {'delay': self.delay, 1: self.ways[1].b, -1: self.ways[-1].b}

    # -- throttle ------------------------------------------------------------------------

    @staticmethod
    def _wanted(cmd_v):
        return sign(cmd_v) if abs(cmd_v) >= MIN_SPEED else 0

    def _throttle(self, t, cmd_v):
        want, rolling = self._wanted(cmd_v), self.latch.rolling
        if not want or rolling:
            self.wanted_since = None
        elif self.wanted_since is None:
            self.wanted_since = t
        if not want:
            self.mode, self.start_t = 'stop', None
            return 0.0
        # Asked the other way while rolling: off (at zero this car brakes itself) until it only crawls,
        # and then it counts as standing. Not "until the odometry reads nothing": stuck nose-down in a
        # hole (2026-11-15 16:49) the odometry read 0.05-0.11 m/s forward for as long as the car sat
        # there, and four seconds of asking to back out were answered with no throttle at all. Nor the
        # latch's own wait for rest, which is there to tell a stop from a slow stretch (a change of
        # direction took 0.8-1.0 s, a third of it that wait).
        if rolling and self.latch.dir != want and abs(self.v) < CRAWL:
            self.latch.stopped()
            rolling = False
        # Off: still rolling the wrong way, letting go of something that does not move, or allowed
        # no throttle at all.
        if (rolling and self.latch.dir != want) or t < self.rest_until or self.most() <= 0.0:
            self.mode, self.start_t, self.at_most_since = 'coast', None, None
            return 0.0
        way = self.ways[want]
        return want * (self._drive(t, abs(cmd_v), way) if rolling else self._start(t, want, way))

    def _start(self, t, want, way):
        """From rest: from a little under what last broke the car free, up until it moves. The first
        start this way knows no such thing: from zero, up."""
        if (self.mode != 'start' and self.latch.dir and want != self.latch.dir
                and (self.zero_since is None or t - self.zero_since < self.set.neutral)):
            self.mode = 'coast'                 # the pause at zero before the other direction; coasting
            return 0.0                          # to rest was at zero already and counts
        if self.start_t is None:
            self.start_t, self.broke, self.start_pose = t, None, self._pose
        self.mode, most = 'start', self.most()
        travel = want * ((self._pose[0] - self.start_pose[0]) * math.cos(self.start_pose[2])
                         + (self._pose[1] - self.start_pose[1]) * math.sin(self.start_pose[2]))
        if want * self.v > HINT and travel > START_TRAVEL:
            # First sign of real forward motion (rejecting zero-mean tire sway): hold rolling resistance
            # while the latch confirms a second sample. Never wipe high resistance down from a tiny bounce.
            if self.broke is None:              # what was acting when it first moved (a sample before it showed)
                self.broke = want * self.sent(t - self.delay - self.h)[1]
            needed = (self._launch_resistance(way, self.broke, allow_drop=(want * self.v > MOVE))
                      if self.broke >= MIN_PUSH else way.resistance)
            return min(most, needed)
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

    def _rise(self, t, way):
        """The throttle of a start that has not moved yet. Up to what last broke the car free it rises
        at start_ramp. Past that it goes by START_STEP at a time, each held for as long as its effect
        takes to show: the car's delay, a sample, and how late the poses are coming.

        Rising all the way at start_ramp, the throttle went on rising while the answer was on its way:
        2026-11-17, a loaded Pi, poses half a second late -- 14 starts ran to 0.43-0.48 of throttle
        over 0.7 s where the car goes at about 0.25, and it left at 1 m/s for a request of 0.2. And
        what was 'on when it first moved' was read that much too high, so the next start began higher.
        A car never started this way knows no breakaway: it rises at start_ramp, as before."""
        floor = max(way.breakaway, way.resistance)
        ramp = START_UNDER * floor + self.set.start_ramp * (t - self.start_t)
        if not floor or ramp < floor:
            return ramp
        wait = self.delay + self.h + self.age
        if self.held is None or self.held[2] != self.start_t:
            self.held = (floor, t, self.start_t, 0)
        elif t - self.held[1] >= wait:
            n = self.held[3]
            base = START_DV / max(way.b * wait, 1e-6)
            step = clamp(base * (START_GROW ** max(0, n - 2)), START_STEP_MIN, START_STEP_MAX)
            self.held = (self.held[0] + step, t, self.start_t, n + 1)
        return self.held[0]

    @staticmethod
    def _launch_resistance(way, broke, allow_drop=True):
        """Rolling resistance implied by breaking free at `broke` on the current surface:
        unchanged on the same ground, raised immediately on harder terrain/slopes, and capped downward
        on easier ground only when confirmed by real travel (never from a tiny suspension bounce)."""
        if way.rolled and way.breakaway:
            hi = broke if allow_drop else LIMITS['resistance'][1]
            return clamp(way.resistance + max(0.0, broke - way.breakaway), LIMITS['resistance'][0], hi)
        return clamp(ROLLING * broke, *LIMITS['resistance'])

    def _drive(self, t, asked, way):
        """Rolling the way asked: the resistance, and what closes the gap to the speed the car will
        have when this command takes hold."""
        # it just broke free: remember what that took (from a pose that came late, only if nothing is known yet)
        if self.mode == 'start':
            broke = self.broke if (self.broke or 0.0) >= MIN_PUSH else self.latch.dir * self.sent(t - self.delay - self.h)[1]
            travel = self.latch.dir * ((self._pose[0] - self.start_pose[0]) * math.cos(self.start_pose[2])
                                       + (self._pose[1] - self.start_pose[1]) * math.sin(self.start_pose[2]))
            if broke >= MIN_PUSH and (not self.late or not way.breakaway):
                before = way.breakaway
                way.resistance = self._launch_resistance(way, broke, allow_drop=(travel > 0.008))
                way.breakaway = clamp(before + BREAK_BLEND * (broke - before) if before else broke,
                                      *LIMITS['breakaway'])
                if abs(way.breakaway - before) > 0.03:
                    self.events.append((f"breakaway ({'forward' if self.latch.dir > 0 else 'reverse'})",
                                        f'{before:.2f} -> {way.breakaway:.2f} throttle'))
        self.mode, self.start_t = 'drive', None
        self.predicted = self._ahead(t, way)
        return clamp(way.resistance + (asked - self.predicted) / (way.b * self.set.close_in), 0.0, self.most())

    def _ahead(self, t, way):
        """The speed (the way it rolls) the car will have when a command sent now takes hold: the
        observer's, run over the commands still on their way."""
        speed, since = self.speed, t - self.delay
        spans = [(since, self.sent(since)[1])] + [(stamp, u) for stamp, _, u in self.commands if stamp > since]
        for (t0, u), t1 in zip(spans, [stamp for stamp, _ in spans[1:]] + [t]):
            push = self.latch.dir * u
            if push >= MIN_PUSH:
                speed = max(0.0, speed + way.b * (push - way.resistance) * (t1 - t0))
        return speed

    def most(self):
        """The most throttle the car is given: the ceiling, or the limit handed in from outside (`limit`,
        0..1: whoever watches the battery). None at all at zero; otherwise never under what starting
        takes, because a car left with less than that only stands and hums."""
        if self.limit <= 0.0:
            return 0.0
        cap = self.set.max_throttle
        if 0.0 < self.set.stall_throttle < cap:
            speed = abs(self.v)
            if speed <= 0.06:
                cap = self.set.stall_throttle
            elif speed < 0.16:
                cap = self.set.stall_throttle + ((speed - 0.06) / 0.10) * (cap - self.set.stall_throttle)
        return min(cap, max(self.limit, max(way.breakaway for way in self.ways.values()) + OVER))

    # -- steering ------------------------------------------------------------------------

    def _driven(self, t):
        """Is the car moving under its own throttle? Carried, pushed by hand or rolling on after the
        throttle was taken off, where it goes is not what its steering does (2026-11-15: moved by
        hand at 1 m/s with the wheels straight, the middle of the curve learned -1.06 1/m)."""
        return self.latch.dir * self.sent(t - self.delay)[1] >= MIN_PUSH

    def _learn_steering(self, t):
        d = self.latch.dir
        if (not self.latch.rolling or abs(self.v) < STEER_SPEED or t - self.latch.since < STEER_SETTLE
                or not self._driven(t)):
            return
        # Only with the steering held: while it moves, the yaw is still on its way to it, and those
        # samples drag every point of the curve toward its neighbours (replayed on the drive of
        # 2026-11-15: full right read 1.2 1/m with them, 1.5 without, as the steady turns measure).
        steer, before = (self.sent(t - self.steer_delay - back)[0] for back in (0.0, STEER_HELD))
        curvature = self.w / self.v
        if abs(steer - before) >= STEER_STILL or abs(curvature) >= 3.0 * abs(self.set.curvature):   # more: a glitch
            return
        # What each steering model would have said of this sample, before it is taught: the one in
        # use, and the last one found good with its own delay.
        kept = self.kept_steering
        verdict = self.judges['steering'].add(
            curvature - self.curves[d].at(steer),
            curvature - kept[d].at(self.sent(t - kept['delay'])[0]))
        if verdict == 'back':
            self.events.append(('steering', 'it had come to predict the turning worse: back to the last curves that were good'))
            self.curves = {1: kept[1].copy(), -1: kept[-1].copy()}
            self.steer_delay, self.lags['steering'] = kept['delay'], Lag()
            return
        if verdict == 'keep':
            self.kept_steering = {'delay': self.steer_delay, 1: self.curves[1].copy(), -1: self.curves[-1].copy()}
        self.curves[d].learn(steer, curvature)

    def _steering(self, cmd_v, cmd_w):
        if abs(cmd_v) < MIN_SPEED:
            return 0.0
        return self.curves[sign(cmd_v)].steer_for(cmd_w / cmd_v)

    # -- out -----------------------------------------------------------------------------

    def _send(self, t, steer, throttle):
        """At the actuators' pace: the steering at the servo's, the throttle up no faster than
        `throttle_rate` and off at once."""
        reach, up = self.set.steer_rate * self.h, self.set.throttle_rate * self.h
        self.steer += clamp(steer - self.steer, -reach, reach)
        rising = abs(throttle) > abs(self.drive) and throttle * self.drive >= 0.0
        self.drive = self.drive + clamp(throttle - self.drive, -up, up) if rising else throttle
        self.commands.append((t, self.steer, self.drive))
        if self.drive != 0.0:
            self.zero_since = None
        elif self.zero_since is None:
            self.zero_since = t
        stalled = self.wanted_since is not None and t - self.wanted_since > STALLED_AFTER
        return Output(steer=self.steer, drive=self.drive, v=self.v, psidot=self.w, stalled=stalled)

    # -- what it knows -------------------------------------------------------------------

    def radii(self):
        """({forward_left: m, ...}, both forward locks measured?): the turning radius at full lock per
        direction and side the car turns to; one not driven yet is the curve's prediction."""
        out, seen = {}, {}
        for d, name in ((1, 'forward'), (-1, 'reverse')):
            for turn, side in (('left', 1), ('right', -1)):
                k, measured, _ = self.curves[d].lock(side * sign(self.set.curvature))
                out[f'{name}_{turn}'], seen[f'{name}_{turn}'] = 1.0 / max(k, 1e-3), measured
        return out, seen['forward_left'] and seen['forward_right']

    def state(self):
        """What is worth keeping across a restart: of what is judged, the kept model."""
        return dict(version=1,
                    delay=self.kept['delay'], steer_delay=self.kept_steering['delay'],
                    throttle={name: dict(b=self.kept[d], resistance=self.ways[d].resistance,
                                         breakaway=self.ways[d].breakaway)
                              for d, name in ((1, 'forward'), (-1, 'reverse'))},
                    steering={name: dict(seen=list(self.kept_steering[d].mean), taught=list(self.kept_steering[d].n))
                              for d, name in ((1, 'forward'), (-1, 'reverse'))})

    def load(self, state):
        """Take a saved state; False (and nothing changed) if it is not one."""
        def known(value, limits):               # zero is 'not known yet'
            return value == 0.0 or limits[0] <= value <= limits[1]
        try:
            if state['version'] != 1:
                return False
            delays = [float(state['delay']), float(state['steer_delay'])]
            ways, curves = {}, {}
            for d, name in ((1, 'forward'), (-1, 'reverse')):
                ways[d] = {key: float(state['throttle'][name][key]) for key in LIMITS}
                curves[d] = [[float(v) for v in state['steering'][name][key]] for key in ('seen', 'taught')]
        except (KeyError, TypeError, ValueError):
            return False
        if not (all(0.0 <= delay <= LAGS[-1] for delay in delays)
                and all(LIMITS['b'][0] <= way['b'] <= LIMITS['b'][1] and known(way['resistance'], LIMITS['resistance'])
                        and known(way['breakaway'], LIMITS['breakaway']) for way in ways.values())
                and all(len(seen) == len(taught) == BINS and all(math.isfinite(v) for v in seen + taught)
                        and min(taught) >= 0.0 for seen, taught in curves.values())):
            return False
        self.delay, self.steer_delay = delays
        for d in (1, -1):
            self.ways[d].b, self.ways[d].resistance, self.ways[d].breakaway = (ways[d][key] for key in LIMITS)
            self.curves[d].mean, self.curves[d].n = curves[d][0], [min(v, CURVE_MEMORY) for v in curves[d][1]]
            self.curves[d].fit()
        self.kept = {'delay': self.delay, 1: self.ways[1].b, -1: self.ways[-1].b}
        self.kept_steering = {'delay': self.steer_delay, 1: self.curves[1].copy(), -1: self.curves[-1].copy()}
        self.judges = {'throttle': Judge(KEEP_AFTER), 'steering': Judge(KEEP_STEERING_AFTER)}
        return True
