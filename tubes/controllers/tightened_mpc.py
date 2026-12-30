import numpy as np
import osqp
import scipy.sparse as sp
from scipy.optimize import linprog, nnls

from ..params.settings import HORIZON, OSQP_EPS, OSQP_MAX_ITER, RESIDUAL, TOL, WIDEN
from ..systems import lqr


class TightenedMPC:
    """
    Condensed MPC with tightened constraints, problem (5):

    min  sum_{i=1}^{H-1} z_i' Q z_i + z_H' P z_H + R sum_i v_i^2
    s.t. z_{i+1} = A z_i + B v_i,  a_j' z_i <= b_j - beta_{j,i},  lo_i <= v_i <= hi_i
    """

    def __init__(self, ex, H=HORIZON):
        # prediction matrices, z_i = F z_0 + G v
        n, self.H = ex.n, H
        self.facets, self.J = ex.facets, len(ex.facets)
        self.F = [np.linalg.matrix_power(ex.A, i + 1) for i in range(H)]
        self.G = np.zeros((H, n, H))
        for i in range(H):
            for j in range(i + 1):
                self.G[i][:, j] = (np.linalg.matrix_power(ex.A, i - j) @ ex.B).ravel()

        # objective
        P, _, _ = lqr(ex.A, ex.B, ex.Q, ex.R)
        self.weights = [ex.Q] * (H - 1) + [P]
        self.hessian = ex.R * np.eye(H)
        for i in range(H):
            self.hessian += self.G[i].T @ self.weights[i] @ self.G[i]

        # constraints
        self.state_rows = np.array([a @ self.G[i] for i in range(H) for a, _ in ex.facets])
        M = sp.csc_matrix(np.vstack([self.state_rows, np.eye(H)]))
        self.lower, self.upper = -np.inf * np.ones(M.shape[0]), np.zeros(M.shape[0])

        self.solver = osqp.OSQP()
        self.solver.setup(P=sp.csc_matrix(2 * self.hessian), q=np.zeros(H), A=M, l=self.lower,
                          u=self.upper, verbose=False, eps_abs=OSQP_EPS, eps_rel=OSQP_EPS,
                          polish=False, max_iter=OSQP_MAX_ITER)

    def linear(self, z):
        """Linear term of the objective."""
        H = self.H
        f = np.zeros(H)
        for i in range(H):
            f += self.G[i].T @ self.weights[i] @ (self.F[i] @ z)
        return f

    def state_bounds(self, z, beta):
        """Right-hand side of the tightened state constraints."""
        H = self.H
        ub = np.empty(H * self.J)
        for i in range(H):
            Fz = self.F[i] @ z
            for j, (a, b) in enumerate(self.facets):
                ub[i * self.J + j] = (b - beta[i][j]) - a @ Fz
        return ub

    def solve(self, z, beta, lo, hi):
        """
        Solve the MPC problem.

        Args:
            z (np.ndarray): The nominal state.
            beta (list): The state tightenings over the horizon.
            lo, hi (np.ndarray): The tightened input bounds over the horizon.
        Returns:
            v (float): The first nominal input, or None if no solution was found.
        """
        nx = self.H * self.J
        self.upper[:nx] = self.state_bounds(z, beta)
        self.upper[nx:], self.lower[nx:] = hi, lo
        self.solver.update(q=2 * self.linear(z), l=self.lower, u=self.upper)
        r = self.solver.solve()
        ok = str(r.info.status).lower().startswith('solved')
        if not ok or r.x is None or not np.all(np.isfinite(r.x)):
            return None
        return float(r.x[0])

    def slack(self, z, beta, lo, hi):
        """Largest common slack of the constraints, negative if the problem is infeasible."""
        H = self.H
        M, ub = self.state_rows, self.state_bounds(z, beta)
        G = np.vstack([np.hstack([M, np.ones((len(M), 1))]),
                       np.hstack([-np.eye(H), np.ones((H, 1))]),
                       np.hstack([np.eye(H), np.ones((H, 1))])])
        r = linprog(np.r_[np.zeros(H), -1.0], A_ub=G, b_ub=np.r_[ub, -lo, hi],
                    bounds=[(None, None)] * H + [(None, 1.0)], method='highs')
        return float(r.x[-1]) if r.status == 0 else None

    def least_distance(self, z, beta, lo, hi, widen):
        """Solve the MPC problem as a least-distance problem with NNLS."""
        H = self.H
        M = np.vstack([self.state_rows, -np.eye(H), np.eye(H)])
        b = np.r_[self.state_bounds(z, beta), -lo, hi] + widen
        L = np.linalg.cholesky(self.hessian)
        Lti = np.linalg.inv(L.T)
        c = np.linalg.solve(L, self.linear(z))  # x = L'v + c
        G = -M @ Lti
        h = -(b + M @ (Lti @ c))
        E, e = np.vstack([G.T, h[None, :]]), np.r_[np.zeros(H), 1.0]
        try:
            w, _ = nnls(E, e, maxiter=50 * E.shape[1])
        except RuntimeError:
            return None
        r = E @ w - e
        if abs(r[-1]) < 1e-300:
            return None
        v = Lti @ (-r[:H] / r[-1] - c)
        if not np.all(np.isfinite(v)) or float(np.max(M @ v - b)) > RESIDUAL:
            return None
        return float(v[0])

    def resolve(self, z, beta, lo, hi):
        """Second attempt after a failed OSQP solve, None if the problem is infeasible."""
        s = self.slack(z, beta, lo, hi)
        if s is None or s < -TOL:
            return None
        return self.least_distance(z, beta, lo, hi, 0.0 if s >= TOL else max(0.0, -s) + WIDEN)
