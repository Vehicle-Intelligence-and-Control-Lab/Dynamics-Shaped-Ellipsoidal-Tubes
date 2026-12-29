from dataclasses import dataclass

import numpy as np
from scipy.linalg import sqrtm
from scipy.special import betainc

from .mixture import propagate, smooth
from ..params.settings import (ALPHA, ETA, K_TRANSIENT, MEMBERS, N_CALIBRATION, N_HELD_OUT,
                       N_REALIZATIONS, N_SCALE, SCALE_STEPS, SEED_REALIZATIONS, SEED_SAMPLES)

STEPS = range(1, K_TRANSIENT + 1)


class Ellipsoid:
    """Ellipsoid {e : e' C^-1 e <= r2}."""

    def __init__(self, cov, r2):
        self.cov, self.r2, self.inv = cov, r2, np.linalg.inv(cov)

    def contains(self, E):
        return np.einsum('ni,ij,nj->n', E, self.inv, E) <= self.r2

    def support(self, a):
        return float(np.sqrt(max(self.r2, 0.) * (a @ self.cov @ a)))


class LevelSet:
    """Superlevel set {e : h(e / scale) >= c} of a mixture barrier."""

    def __init__(self, mixture, c, scale):
        self.mixture, self.c, self.scale = mixture, c, scale

    def contains(self, E):
        return self.mixture.barrier(E / self.scale) >= self.c

    def support(self, a):
        return self.mixture.support(self.c, a * self.scale)


def draw(ex, rng, n, k):
    """Draw n disturbance samples of step k."""
    pi, MU, S = ex.innovation(k)
    i = rng.choice(len(pi), n, p=pi)
    L = np.linalg.cholesky(S + 1e-18 * np.eye(S.shape[-1])[None])
    return MU[i] + np.einsum('nij,nj->ni', L[i], rng.normal(size=(n, MU.shape[1])))


def realizations(ex):
    """Error trajectories for the region of attraction, (T, N, d)."""
    rng = np.random.default_rng(SEED_REALIZATIONS)
    e, out = np.zeros((N_REALIZATIONS, ex.n_error)), []
    for k in range(1, ex.T + 1):
        e = e @ ex.error_map(k).T + draw(ex, rng, N_REALIZATIONS, k)
        out.append(e.copy())
    return np.stack(out)


@dataclass
class Samples:
    """Propagated mixtures and error samples of one example."""

    scale: np.ndarray       # standard deviations
    mixtures: dict          # mixture at each step
    calibration: dict       # calibration errors
    held_out: dict          # held-out errors


def prepare(ex):
    """Propagate the mixture and draw the calibration and held-out errors."""
    # scale of each coordinate
    rng = np.random.default_rng(SEED_SAMPLES)
    d = ex.n_error
    e = np.zeros((N_SCALE, d))
    for k in range(1, SCALE_STEPS + 1):
        e = e @ ex.error_map(k).T + draw(ex, rng, N_SCALE, k)
    scale = e.std(0)
    D = np.diag(1 / scale)

    # mixture propagation
    maps, innovations = {}, {}
    for k in STEPS:
        maps[k] = D @ ex.error_map(k) @ np.diag(scale)
        pi, MU, S = ex.innovation(k)
        innovations[k] = (pi, MU @ D, np.einsum('ab,lbc,dc->lad', D, S, D))
    mixtures = {k: smooth(*m) for k, m in propagate(maps, innovations).items()}

    def rollout(n):
        e, out = np.zeros((n, d)), {}
        for k in STEPS:
            e = e @ maps[k].T + draw(ex, rng, n, k) @ D
            out[k] = e * scale[None, :]
        return out

    calibration = rollout(N_CALIBRATION)
    return Samples(scale, mixtures, calibration, rollout(N_HELD_OUT))


def rank(N, eta, alpha):
    """Largest r with P[Bin(N, eta) <= r - 1] <= alpha (Proposition 1)."""
    r = 1
    while r + 1 <= N and betainc(N - r, r + 1, 1 - eta) <= alpha:
        r += 1
    return r


def path_level(barriers, eta, alpha):
    """Level of the tube over the whole path (Proposition 1)."""
    score = np.sort(np.min(barriers, axis=0))
    return score[rank(score.size, eta, alpha) - 1]


def conformal_radius(cov, errors, eta):
    """
    Joint-in-time radius of the conformal ellipsoid.

    Reference:
    [1] L. Vogel, A. Carron, E. E. Vlahakis, and D. V. Dimarogonas, "Conformal Prediction-Based MPC
    for Stochastic Linear Systems", 2026.
    """
    whiten = {k: sqrtm(np.linalg.inv(cov[k])) for k in STEPS}
    score = np.max([np.linalg.norm((whiten[k] @ errors[k].T).T, axis=1) for k in STEPS], 0)
    m = len(score)
    return float(np.quantile(score, min(np.ceil((m + 1) * (1 - eta)) / m, 1.0), method='higher'))


MOMENT, CONFORMAL = 'moment ellipsoid', 'conformal ellipsoid'
CONFORMAL_PROPAGATED = 'conformal, Sigma_k propagated'
ELLIPSOID, UNION, FAMILY = 'ellipsoid member', 'union member', 'proposed: the two members'


def member(ex, s, name):
    """Member of the proposed family."""
    mix = {k: (s.mixtures[k].gaussian() if name == ELLIPSOID else s.mixtures[k]) for k in STEPS}
    # the barrier is measured from its maximum at each step
    c = path_level([mix[k].barrier(s.calibration[k] / s.scale) - mix[k].peak() for k in STEPS],
                   ETA, ALPHA / MEMBERS)
    return {k: LevelSet(mix[k], c + mix[k].peak(), s.scale) for k in STEPS}


def conformal(ex, s, propagated):
    """Conformal ellipsoid, with the sample covariance or the propagated covariance."""
    half = N_CALIBRATION // 2
    if propagated:
        V = np.diag(s.scale)
        cov = {k: V @ s.mixtures[k].gaussian().SIG[0] @ V for k in STEPS}
    else:
        cov = {k: np.cov(s.calibration[k][:half], rowvar=False) for k in STEPS}
    q = conformal_radius(cov, {k: s.calibration[k][half:] for k in STEPS}, ETA)
    return {k: Ellipsoid(cov[k], q ** 2) for k in STEPS}


def moment(ex, s):
    """Mean-variance ellipsoid (Chebyshev inequality)."""
    return {k: Ellipsoid(np.cov(s.calibration[k], rowvar=False), ex.n_error / ETA) for k in STEPS}


def tube(ex, s, name):
    """Tube cross-sections of one scheme."""
    if name == MOMENT:
        return moment(ex, s)
    if name in (CONFORMAL, CONFORMAL_PROPAGATED):
        return conformal(ex, s, name == CONFORMAL_PROPAGATED)
    return member(ex, s, name)


def cover(sets, held_out):
    """Joint-in-time coverage on the held-out trajectories."""
    inside = np.ones(len(held_out[1]), bool)
    for k in STEPS:
        inside &= sets[k].contains(held_out[k])
    return float(inside.mean())


def excess(ex, sets, held_out):
    """Predicted over true reach at step K'."""
    ratio = []
    for j in ex.shown:
        a = np.zeros(ex.n_error)
        a[j] = 1.0
        true = np.quantile(np.abs(held_out[K_TRANSIENT][:, j]), 1 - ETA)
        ratio.append(max(sets[K_TRANSIENT].support(a), sets[K_TRANSIENT].support(-a)) / true)
    return float(np.mean(ratio))
