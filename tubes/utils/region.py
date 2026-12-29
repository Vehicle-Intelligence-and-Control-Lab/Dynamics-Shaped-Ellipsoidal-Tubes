from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from ..controllers import TightenedMPC
from ..params.settings import ETA, K_TRANSIENT, RUN_FACTOR, TOL
from ..systems import lqr


def maximal_admissible_set(AK, C, d, max_index=400):
    """Maximal output admissible set {z : C AK^i z <= d, i >= 0} (Gilbert and Tan, 1991)."""
    rows, bounds, M = [], [], np.eye(len(AK))
    for i in range(max_index):
        rows.append(C @ M)
        bounds.append(d)
        G, g = np.vstack(rows), np.concatenate(bounds)
        M = AK @ M
        if i > 0 and implied(C @ M, d, G, g):
            return G, g
    raise RuntimeError('O_inf is not determined within %d steps' % max_index)


def implied(C, d, G, g):
    """Check whether G z <= g implies C z <= d."""
    for c, bound in zip(C, d):
        r = linprog(-c, A_ub=G, b_ub=g, bounds=[(None, None)] * len(c), method='highs')
        if not r.success or -r.fun > bound + 1e-9:
            return False
    return True


def settled_set(ex, table):
    """Maximal output admissible set of the LQR loop under the settled tightenings."""
    _, K, AK = lqr(ex.A, ex.B, ex.Q, ex.R)
    plus, minus = table.input[K_TRANSIENT]
    C = np.vstack([np.array([a for a, _ in ex.facets]), K, -K])
    d = np.r_[np.array([b for _, b in ex.facets]) - table.state[K_TRANSIENT],
              ex.u_max - plus, ex.u_max - minus]
    return None if np.any(d <= 0) else maximal_admissible_set(AK, C, d)


def violation(ex, Z, E):
    """Share of the realizations that violate the state constraints."""
    a = np.array([a for a, _ in ex.facets])
    b = np.array([b for _, b in ex.facets])
    X = Z[:, None, :] + E[:, :, :ex.n]
    return float(((X @ a.T) > b[None, None, :]).any(2).any(0).mean())


@dataclass
class Region:
    """Region of attraction on the grid."""

    reached: np.ndarray         # reached within T
    certified: np.ndarray       # certified (Proposition 4)
    resolved: int = 0           # solves by the second solver
    undecided: int = 0          # runs that end before entering O_inf

    def __or__(self, other):
        """Union of two regions."""
        return Region(self.reached | other.reached, self.certified | other.certified,
                      self.resolved + other.resolved, self.undecided + other.undecided)


def region(ex, table, errors):
    """
    Compute the region of attraction on the grid of initial states.

    Args:
        ex (Example): The system.
        table (BackoffTable): The tightenings.
        errors (np.ndarray): The error realizations, (T, N, d).
    Returns:
        out (Region): The region of attraction.
    """
    g1, g2 = ex.grid
    shape = (len(g1), len(g2))
    out = Region(np.zeros(shape, bool), np.zeros(shape, bool))
    O_inf = settled_set(ex, table)
    if O_inf is None:
        return out
    G, g = O_inf
    A, B = ex.A, ex.B.ravel()
    _, _, AK = lqr(ex.A, ex.B, ex.Q, ex.R)
    mpc = TightenedMPC(ex)
    index, width = list(ex.target[0]), ex.target[1]
    for a in range(shape[0]):
        for b in range(shape[1]):
            z = np.zeros(ex.n)
            z[0], z[1] = g1[a], g2[b]
            Z, entered, feasible = [], False, True

            # nominal closed loop
            for t in range(RUN_FACTOR * ex.T):
                if t >= K_TRANSIENT and np.all(G @ z <= g + TOL):
                    entered = True
                    break
                beta, lo, hi = table.at(t)
                v = None
                if np.all(lo <= hi):
                    v = mpc.solve(z, beta, lo, hi)
                    if v is None:
                        v = mpc.resolve(z, beta, lo, hi)
                        out.resolved += v is not None
                if v is None:
                    feasible = False
                    break
                z = A @ z + B * v
                Z.append(z.copy())
            out.undecided += feasible and not entered

            # LQR loop inside O_inf
            while entered and len(Z) < ex.T:
                z = AK @ z
                Z.append(z.copy())
            if len(Z) < ex.T:
                continue

            Z = np.stack(Z[:ex.T])
            kept = violation(ex, Z, errors) <= ETA
            out.reached[a, b] = kept and bool(np.all(np.abs(Z[-1, index]) < width))
            out.certified[a, b] = kept and entered
    return out
