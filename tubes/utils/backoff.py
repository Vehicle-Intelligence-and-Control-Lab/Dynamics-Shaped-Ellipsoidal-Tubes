import numpy as np

from ..params.settings import HORIZON, K_TRANSIENT


class BackoffTable:
    """
    State and input tightenings of a tube.

    Args:
        ex (System): The system.
        sets (dict): The tube cross-section at each step k.
        split_reserve (bool): Whether the upper and lower input bounds are tightened separately.
    """

    def __init__(self, ex, sets, split_reserve):
        Kfe = ex.pad(ex.Kf)
        self.state, self.input = {}, {0: (0.0, 0.0)}
        for k in range(1, K_TRANSIENT + 1):
            self.state[k] = np.array([sets[k].support(ex.pad(a)) for a, _ in ex.facets])
            p, m = sets[k].support(Kfe), sets[k].support(-Kfe)
            self.input[k] = (p, m) if split_reserve else (max(p, m), max(p, m))
        self.u_max, self.facets = ex.u_max, ex.facets

    def at(self, t, H=HORIZON):
        """State tightenings and input bounds over the horizon at time t."""
        beta = [self.state[min(t + i + 1, K_TRANSIENT)] for i in range(H)]
        res = [self.input[min(t + i, K_TRANSIENT)] for i in range(H)]
        lo = np.array([-self.u_max + r[1] for r in res])
        hi = np.array([self.u_max - r[0] for r in res])
        return beta, lo, hi

    def disturbance_limit(self):
        """Lower and upper limit of the scale of the disturbance (Proposition 5)."""
        a = np.array([a for a, _ in self.facets])
        b = np.array([b for _, b in self.facets])
        pairs = [(i, j) for i in range(len(b)) for j in range(i) if np.allclose(a[i], -a[j])]
        one, two = [], []
        for k in range(1, K_TRANSIENT + 1):
            beta, reserve = self.state[k], self.input[k]
            one.append(max(np.max(beta / b), max(reserve) / self.u_max))
            two.append(max([(beta[i] + beta[j]) / (b[i] + b[j]) for i, j in pairs]
                           + [sum(reserve) / (2 * self.u_max)]))
        return 1 / max(one), min(1 / one[-1], 1 / max(two))

    def rows(self):
        """The table as rows [k, beta_1, ..., beta_J, beta_u+, beta_u-]."""
        return [[k, *map(float, self.state[k]), *map(float, self.input[k])]
                for k in range(1, K_TRANSIENT + 1)]
