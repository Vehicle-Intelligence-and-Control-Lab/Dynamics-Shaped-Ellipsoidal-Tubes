from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import solve_discrete_are


@dataclass
class Example:
    """Linear system with error recursion e_k = error_map(k) e_{k-1} + w_k, w_k ~ innovation(k)."""

    name: str
    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    R: float
    Kf: np.ndarray
    error_map: Callable
    innovation: Callable
    n_error: int                # dimension of the propagated error, held states included
    facets: list                # [(a_j, b_j)], a_j' x <= b_j
    u_max: float
    T: int                      # run length of the tables
    grid: tuple                 # values of the first two states; the others start at zero
    target: tuple               # (state indices, half-widths) of Omega
    shown: tuple                # error coordinates whose reach enters exc

    @property
    def n(self):
        return self.A.shape[0]

    def pad(self, a):
        """Extend a state direction by zeros in the held coordinates."""
        return np.r_[a, np.zeros(self.n_error - self.n)]


def lqr(A, B, Q, R):
    """
    Compute the LQR gain.

    Returns:
        P (np.ndarray): The Riccati matrix.
        K (np.ndarray): The gain, u = K x.
        AK (np.ndarray): The closed-loop matrix A + B K.
    """
    P = solve_discrete_are(A, B, Q, np.array([[R]]))
    K = -np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A).ravel()
    return P, K, A + B @ K.reshape(1, -1)
