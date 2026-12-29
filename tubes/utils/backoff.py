import numpy as np

from ..params.settings import HORIZON, K_TRANSIENT


class BackoffTable:
    """
    State and input tightenings of a tube.

    Args:
        ex (Example): The system.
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
        self.u_max = ex.u_max

    def at(self, t):
        """State tightenings and input bounds over the horizon at time t."""
        beta = [self.state[min(t + i + 1, K_TRANSIENT)] for i in range(HORIZON)]
        res = [self.input[min(t + i, K_TRANSIENT)] for i in range(HORIZON)]
        lo = np.array([-self.u_max + r[1] for r in res])
        hi = np.array([self.u_max - r[0] for r in res])
        return beta, lo, hi

    def rows(self):
        """The table as rows [k, beta_1, ..., beta_J, beta_u+, beta_u-]."""
        return [[k, *map(float, self.state[k]), *map(float, self.input[k])]
                for k in range(1, K_TRANSIENT + 1)]
