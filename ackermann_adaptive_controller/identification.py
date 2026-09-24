"""Recursive least squares with parameter bounds and directional forgetting,
Bayesian regression on a moving prior, and the throttle delay as a Bayesian
choice among candidates."""
import math

from .math_utils import finite


class RLS:
    """Exponentially weighted RLS.

    Guards: non-finite samples are rejected; covariance is bounded by
    ``p_max``; ``bounds[i] = (lo, hi)`` projects a parameter back in range and
    moves the excess onto the first ``absorber`` with a nonzero regressor, so
    the prediction for that sample is unchanged (only a split the data could
    not pin down moves); ``valid_theta`` rejects a whole update.
    """

    def __init__(self, theta0, p0, p_max, bounds=None, absorber=(), valid_theta=None):
        self.n = len(theta0)
        self.theta = list(theta0)
        self.p_max = p_max
        self.P = [[p0 if i == j else 0.0 for j in range(self.n)] for i in range(self.n)]
        self.count = 0
        self.bounds = list(bounds) if bounds else [None] * self.n
        self.absorber = tuple(absorber) if isinstance(absorber, (tuple, list)) else (absorber,)
        self.valid_theta = valid_theta

    def predict(self, phi):
        return sum(t * p for t, p in zip(self.theta, phi))

    def project(self, theta, phi):
        theta = list(theta)
        for i, b in enumerate(self.bounds):
            if b is None:
                continue
            lo, hi = b
            clipped = theta[i]
            if lo is not None and clipped < lo:
                clipped = lo
            if hi is not None and clipped > hi:
                clipped = hi
            if clipped == theta[i]:
                continue
            excess, theta[i] = theta[i] - clipped, clipped
            for j in self.absorber:
                if j != i and phi[j] != 0.0:
                    theta[j] += excess * phi[i] / phi[j]
                    break
        return theta

    def seed(self, theta, count, p0):
        """Restore parameters with a fresh (open) covariance."""
        self.theta, self.count = list(theta), count
        self.P = [[p0 if i == j else 0.0 for j in range(self.n)] for i in range(self.n)]

    def inflate(self, p0):
        """Re-open the covariance so a confident but wrong estimate can move."""
        for i in range(self.n):
            for j in range(self.n):
                self.P[i][j] = max(self.P[i][j], p0) if i == j else 0.0

    def update(self, phi, y, lam):
        """One measurement. Returns True if it was accepted."""
        if not finite(y, lam, *phi) or lam <= 0.0:
            return False
        n = self.n
        pphi = [sum(self.P[i][j] * phi[j] for j in range(n)) for i in range(n)]
        s = sum(a * b for a, b in zip(phi, pphi))
        # Directional forgetting (Kulhavy & Karny): discount information only
        # along the excited direction. Scalar forgetting winds up the
        # covariance of directions a steady cruise does not excite, and noise
        # then walks the fit along them (b0 and the bias trade off freely).
        c = (1.0 - lam) / (lam * s) if lam < 1.0 and finite(s) and s > 1e-12 else 0.0
        P = [[self.P[i][j] + c * pphi[i] * pphi[j] for j in range(n)] for i in range(n)]
        pphi = [u * (1.0 + c * s) for u in pphi]
        denom = 1.0 + sum(phi[i] * pphi[i] for i in range(n))
        err = y - self.predict(phi)
        if not finite(denom, err) or denom < 1e-9:
            return False
        gain = [p / denom for p in pphi]
        theta = self.project([t + g * err for t, g in zip(self.theta, gain)], phi)
        if not finite(*theta) or (self.valid_theta and not self.valid_theta(theta)):
            return False
        self.theta = theta
        for i in range(n):
            for j in range(n):
                P[i][j] -= gain[i] * pphi[j]
        trace = sum(P[i][i] for i in range(n))
        if not finite(trace) or trace <= 0.0:
            P = [[self.p_max if i == j else 0.0 for j in range(n)] for i in range(n)]
        elif trace > self.p_max:
            P = [[x * self.p_max / trace for x in row] for row in P]
        self.P = [[0.5 * (P[i][j] + P[j][i]) for j in range(n)] for i in range(n)]
        self.count += 1
        return True


class PriorRegression:
    """Linear regression y = phi . theta on a Gaussian prior whose mean may
    move, kept in information form: the evidence (J = sum w phi phi',
    h = sum w phi y, exponentially forgotten) is stored apart from the prior,
    so the posterior can be taken around the prior as it is now:

        cov = (diag(1 / var0) + J)^-1,   theta = cov (mean0 / var0 + h)

    Without evidence the posterior is the prior; each sample shifts it by
    its weight (1 / measurement variance), so the prior fades as evidence
    accumulates, with no threshold anywhere. The prior itself is never
    forgotten, which also keeps unexcited directions from winding up.
    """

    def __init__(self, n):
        self.n = n
        self.clear()

    def clear(self):
        self.J = [[0.0] * self.n for _ in range(self.n)]
        self.h = [0.0] * self.n
        self.count = 0

    def update(self, phi, y, weight, lam):
        """One measurement of variance 1 / weight. Returns True if accepted."""
        if not finite(y, weight, lam, *phi) or weight <= 0.0 or not 0.0 < lam <= 1.0:
            return False
        for i in range(self.n):
            self.h[i] = lam * self.h[i] + weight * phi[i] * y
            for j in range(self.n):
                self.J[i][j] = lam * self.J[i][j] + weight * (phi[i] * phi[j])   # exactly symmetric
        self.count += 1
        return True

    def posterior(self, mean0, var0):
        """(mean, covariance) given the prior N(mean0, diag(var0)), or None."""
        a = [[self.J[i][j] + (1.0 / var0[i] if i == j else 0.0) for j in range(self.n)]
             for i in range(self.n)]
        cov = _inverse(a)
        if cov is None:
            return None
        b = [mean0[i] / var0[i] + self.h[i] for i in range(self.n)]
        return [sum(cov[i][j] * b[j] for j in range(self.n)) for i in range(self.n)], cov

    def state(self):
        return {'information': [list(r) for r in self.J], 'evidence': list(self.h),
                'samples': self.count}

    def load(self, d):
        """Restore saved evidence; anything malformed leaves no evidence."""
        self.clear()
        try:
            J, h, count = d['information'], d['evidence'], d['samples']
            ok = (len(J) == self.n and all(len(r) == self.n and finite(*r) for r in J)
                  and len(h) == self.n and finite(*h) and type(count) is int and count >= 0
                  and all(J[i][i] >= 0.0 and J[i][j] == J[j][i]
                          for i in range(self.n) for j in range(self.n)))
        except (KeyError, TypeError):
            ok = False
        if ok:
            self.J, self.h, self.count = [[float(x) for x in r] for r in J], [float(x) for x in h], count
        return ok


class DelayBank:
    """The throttle's command-to-response delay, learned by model comparison.

    Each candidate delay d has its own throttle fit per travel direction,
    y = g u(t - d) + c (``PriorRegression`` around the prior the caller
    passes), all fed the same samples. A candidate's score is the log
    predictive density of each sample *before* its fit has seen it (the
    model evidence, exponentially forgotten like the fits), so a delay that
    misaligns wire and response scores worse however its fit bends. The
    delay in use is the best score plus a Gaussian log prior around the
    profile's delay, replaced only when another candidate is ``SWITCH_NATS``
    more probable (no chatter between neighbours that fit alike).

    The fits weigh each sample by the model error the caller assumes (``sd``,
    conservative: it keeps a few samples from swinging them); the scores use
    the residual actually seen (``mse``, the in-use candidate's a-priori
    error, forgotten like the rest), so how sharply delays are told apart
    is itself learned from the driving.

    Samples come from moving segments: target and regressors go through the
    same first-order filter restarted at each segment's start (``restart``),
    so the filtered relation is exact from the first moving sample on and
    nothing from the stuck phase or the other direction leaks in. A short
    segment carries little filter mass, hence little information: no settling
    window is needed.
    """

    SWITCH_NATS = 1.0

    def __init__(self, delays, prior_delay, prior_sd):
        self.delays = tuple(sorted(set(delays) | {prior_delay}))
        self.prior_delay, self.prior_sd = prior_delay, prior_sd
        self.fits = {d: {1.0: PriorRegression(2), -1.0: PriorRegression(2)} for d in self.delays}
        self.score = {d: 0.0 for d in self.delays}
        self.mse, self._n = None, 0
        self.best = prior_delay
        self.restart()

    def restart(self):
        """End the moving segment: the filters start from rest."""
        self._u = {d: 0.0 for d in self.delays}
        self._one = self._y = self._mass2 = 0.0

    def observe(self, wires, y, direction, alpha, sd, prior, lam):
        """One moving sample: ``wires`` {delay: the wire then}, ``y`` the
        acceleration the model explains, ``sd`` its error per sample at
        steady filtering, ``prior`` (mean, var) of [g, c] this way."""
        k = 1.0 - alpha
        for d in self.delays:
            self._u[d] = k * self._u[d] + alpha * wires[d]
        self._one = k * self._one + alpha
        self._y = k * self._y + alpha * y
        self._mass2 = k * k * self._mass2 + alpha * alpha
        # Noise of the filtered target: sd at steady state, less early in a
        # segment; consecutive filtered samples overlap, so each counts as
        # alpha / 2 of an independent one.
        mass = self._mass2 * (2.0 - alpha) / alpha          # 1 at steady state
        var = sd * sd * mass
        share = 0.5 * alpha
        seen = (self.mse if self.mse is not None else sd * sd) * mass
        errors = {}
        for d in self.delays:
            fit = self.fits[d][direction]
            phi = [self._u[d], self._one]
            post = fit.posterior(*prior)
            if post is None:
                return
            mean, cov = post
            errors[d] = e = self._y - sum(m * p for m, p in zip(mean, phi))
            s = max(seen, 1e-6) + sum(phi[i] * cov[i][j] * phi[j] for i in range(2) for j in range(2))
            self.score[d] = lam * self.score[d] - share * 0.5 * (e * e / s + math.log(2.0 * math.pi * s))
            fit.update(phi, self._y, share / var, lam)
        # the residual seen: a running mean, forgotten like the fits
        self._n += 1
        e2 = errors[self.best] ** 2 / mass
        k = max(1.0 / self._n, 1.0 - lam)
        self.mse = e2 if self.mse is None else self.mse + k * (e2 - self.mse)
        self._choose()

    def _choose(self):
        def logpost(d):
            return self.score[d] - 0.5 * ((d - self.prior_delay) / self.prior_sd) ** 2
        top = max(self.delays, key=logpost)
        if logpost(top) - logpost(self.best) > self.SWITCH_NATS:
            self.best = top

    def rev(self):
        return self.fits[self.best][-1.0]

    def state(self):
        return {'delays': list(self.delays), 'score': [self.score[d] for d in self.delays],
                'mse': self.mse, 'n': self._n,
                'fwd': [self.fits[d][1.0].state() for d in self.delays],
                'rev': [self.fits[d][-1.0].state() for d in self.delays]}

    def load(self, d, best):
        """Restore saved candidates (same grid only); False leaves this bank as it is."""
        try:
            ok = (list(d['delays']) == list(self.delays) and len(d['score']) == len(self.delays)
                  and finite(*d['score']) and len(d['fwd']) == len(d['rev']) == len(self.delays))
        except (KeyError, TypeError):
            return False
        if not ok or best not in self.delays:
            return False
        fits = {x: {1.0: PriorRegression(2), -1.0: PriorRegression(2)} for x in self.delays}
        for i, x in enumerate(self.delays):
            if not (fits[x][1.0].load(d['fwd'][i]) and fits[x][-1.0].load(d['rev'][i])):
                return False
        mse, n = d.get('mse'), d.get('n', 0)
        self.fits, self.best = fits, best
        self.score = {x: float(s) for x, s in zip(self.delays, d['score'])}
        self.mse = float(mse) if finite(mse) and mse > 0.0 else None
        self._n = n if type(n) is int and n >= 0 else 0
        return True


def _inverse(a):
    """Inverse of a small square matrix by Gauss-Jordan, or None if singular."""
    n = len(a)
    m = [list(map(float, row)) + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if not finite(m[piv][c]) or abs(m[piv][c]) < 1e-12:
            return None
        m[c], m[piv] = m[piv], m[c]
        f = m[c][c]
        m[c] = [x / f for x in m[c]]
        for r in range(n):
            if r != c and m[r][c]:
                g = m[r][c]
                m[r] = [x - g * y for x, y in zip(m[r], m[c])]
    return [row[n:] for row in m]
