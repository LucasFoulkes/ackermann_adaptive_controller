"""How sure a learner is of what it learned, the way a driver is.

A learner starts LEARNING. Once its estimate is confident (the learner says
when) and its recent predictions miss by what they should, it is SETTLED: the
estimate is frozen and each new observation only checks it. A settled belief
adds up how surprising its observations are (a CUSUM of squared normalized
errors beyond what normal noise gives): one odd observation cannot reach
the threshold, a run of them does -- "this is weird" -- and the learner
learns again, from where it was, with its confidence reset.
"""
from collections import deque

from .math_utils import finite
from .policy import SETTLE_MEAN_Z2, SETTLE_RECENT, SURPRISE_CLIP, SURPRISE_H, SURPRISE_K

LEARNING, SETTLED = 'learning', 'settled'


class Belief:
    def __init__(self):
        self.state = LEARNING
        self.cusum = 0.0
        self.recent = deque(maxlen=SETTLE_RECENT)
        self.reopened = 0
        self.last_z = 0.0

    @property
    def settled(self):
        return self.state == SETTLED

    def observe(self, z, confident=False):
        """One prediction error in units of its expected size. Returns
        'settled' or 'reopened' when the state changes, else None."""
        if not finite(z):
            return None
        self.last_z = z
        z2 = min(z * z, SURPRISE_CLIP ** 2)
        if self.settled:
            self.cusum = max(0.0, self.cusum + z2 - SURPRISE_K)
            if self.cusum <= SURPRISE_H:
                return None
            self.reopen()
            return 'reopened'
        self.recent.append(z2)
        if (confident and len(self.recent) == self.recent.maxlen
                and sum(self.recent) / len(self.recent) <= SETTLE_MEAN_Z2):
            self.state, self.cusum = SETTLED, 0.0
            return 'settled'
        return None

    def reopen(self):
        self.state, self.cusum = LEARNING, 0.0
        self.recent.clear()
        self.reopened += 1

    def describe(self):
        if self.settled:
            return f'settled (surprise {self.cusum:.0f}/{SURPRISE_H:.0f})'
        return f'learning ({len(self.recent)}/{SETTLE_RECENT} checked)'

    def state_dict(self):
        return {'state': self.state, 'cusum': self.cusum, 'reopened': self.reopened}

    def load(self, d):
        if not isinstance(d, dict) or d.get('state') not in (LEARNING, SETTLED):
            return False
        cusum, reopened = d.get('cusum', 0.0), d.get('reopened', 0)
        if not finite(cusum) or cusum < 0.0 or not isinstance(reopened, int) or reopened < 0:
            return False
        self.state, self.cusum, self.reopened = d['state'], float(cusum), reopened
        self.recent.clear()
        return True
