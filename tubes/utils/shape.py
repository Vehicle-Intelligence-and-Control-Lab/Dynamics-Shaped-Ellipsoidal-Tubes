import numpy as np
from scipy.optimize import minimize

from ..params.settings import K_TRANSIENT, SHAPE_WEIGHT


def second_moments(ex):
    """Second moment of the error about the origin at each step k, from the disturbance mixture."""
    d = ex.n_error
    mean, C, out = np.zeros(d), np.zeros((d, d)), {}
    for k in range(1, K_TRANSIENT + 1):
        A, (pi, MU, S) = ex.error_map(k), ex.innovation(k)
        shift = pi @ MU
        D = MU - shift
        mean = A @ mean + shift
        C = A @ C @ A.T + np.einsum('l,lij->ij', pi, S) + np.einsum('l,li,lj->ij', pi, D, D)
        out[k] = (C + np.outer(mean, mean))[:ex.n, :ex.n]
    return out


def constraint_directions(ex):
    """Rows v_j = a_j / b_j of the state constraints and K_f / u_max, opposite rows once."""
    rows = [a / b for a, b in ex.facets] + [ex.Kf / ex.u_max]
    return np.array([v for i, v in enumerate(rows)
                     if not any(np.allclose(v, -u) for u in rows[:i])])


def constraint_shape(C, V, eps=SHAPE_WEIGHT):
    """
    Shape of the constraint-shaped member at one step:

    min  tr(P^-1 C) + eps s^2 tr(P C^-1)    s.t.  v_j' P v_j <= 1,    s = max_j v_j' C v_j

    The problem is convex and is solved through its dual, with one multiplier per direction.

    Args:
        C (np.ndarray): The second moment of the error.
        V (np.ndarray): The constrained directions, one per row.
        eps (float): The weight of the second term.
    Returns:
        P (np.ndarray): The shape, scaled so that tr(P^-1 C) = n.
    """
    n = len(C)
    w, U = np.linalg.eigh(C)
    root = (U * np.sqrt(w)) @ U.T
    F = V @ root
    F = F / np.sqrt((F ** 2).sum(1).max())

    def dual(lam):
        q, W = np.linalg.eigh((F.T * lam) @ F + eps * np.eye(n))
        q = np.sqrt(np.maximum(q, 0))
        X = (W / q) @ W.T
        return -(2 * q.sum() - lam.sum()), 1 - np.einsum('ji,ik,jk->j', F, X, F), X

    r = minimize(lambda lam: dual(lam)[:2], np.ones(len(F)), jac=True, method='L-BFGS-B',
                 bounds=[(0, None)] * len(F), options=dict(maxiter=2000, ftol=1e-15, gtol=1e-10))
    X = dual(r.x)[2]
    X = X / max(1.0, np.einsum('ji,ik,jk->j', F, X, F).max())
    P = root @ X @ root
    return P * np.trace(np.linalg.solve(P, C)) / n
