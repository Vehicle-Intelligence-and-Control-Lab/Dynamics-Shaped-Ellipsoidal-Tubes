import numpy as np

from .example import Example, lqr


def planar(Q=None, R=1.0, name='Example 1'):
    """Planar benchmark with a three-component mixture disturbance (Example 1)."""
    A = np.array([[1., 0.0075], [-0.143, 0.996]])
    B = np.array([[4.798], [0.115]])
    Q = np.diag([1., 10.]) if Q is None else Q
    _, Kf, AK = lqr(A, B, Q, R)

    # disturbance mixture
    pi = np.array([0.65, 0.15, 0.20])
    m1 = np.array([0.0, 0.02, 0.16])
    m1[0] = -(pi[1] * m1[1] + pi[2] * m1[2]) / pi[0]            # zero mean
    s1, s2 = np.array([0.020, 0.020, 0.022]), 0.02
    MU = np.stack([m1, np.zeros(3)], 1)
    S = np.stack([np.diag([s1[l] ** 2, s2 ** 2]) for l in range(3)])

    # state constraints
    facets = [(np.array([1., 0]), 0.6), (np.array([-1., 0]), 0.6),
              (np.array([0, 1.]), 3.0), (np.array([0, -1.]), 3.0)]
    return Example(name, A, B, Q, R, Kf, lambda k: AK, lambda k: (pi, MU, S), 2, facets,
                   u_max=0.11, T=60, grid=(np.linspace(-0.6, 0.6, 41), np.linspace(-3, 3, 41)),
                   target=((0, 1), np.array([0.02 * 0.6, 0.02 * 3.0])), shown=(0, 1))
