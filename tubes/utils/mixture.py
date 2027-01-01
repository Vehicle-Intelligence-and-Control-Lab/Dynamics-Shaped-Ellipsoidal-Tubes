import numpy as np

from ..params.settings import K_TRANSIENT, MERGE_BUDGET, VARIANCE_FLOOR, WEIGHT_DELETED


class Mixture:
    """Gaussian mixture with weights W, means MU and covariances SIG."""

    def __init__(self, W, MU, SIG):
        self.W, self.MU, self.SIG = W, MU, SIG
        self.SIGinv = np.linalg.inv(SIG)
        _, self.logdet = np.linalg.slogdet(SIG)
        self.dim = MU.shape[1]

    def barrier(self, E, chunk=4000):
        """h(e) = max_i [ log w_i + log N(e; mu_i, Sigma_i) ] for each row of E."""
        out = np.empty(len(E))
        for s in range(0, len(E), chunk):
            d = E[s:s + chunk][:, None, :] - self.MU[None, :, :]
            q = np.einsum('nmi,mij,nmj->nm', d, self.SIGinv, d)
            L = (np.log(self.W)[None, :] - 0.5 * q - 0.5 * self.logdet[None, :]
                 - 0.5 * self.dim * np.log(2 * np.pi))
            out[s:s + chunk] = L.max(1)
        return out

    def peak(self):
        """Maximum of the barrier."""
        return float(np.max(np.log(self.W) - 0.5 * self.logdet
                            - 0.5 * self.dim * np.log(2 * np.pi)))

    def support(self, c, a):
        """Support function max a'e over {h >= c} (Theorem 1)."""
        r2 = 2.0 * (np.log(self.W) - 0.5 * self.logdet
                    - 0.5 * self.dim * np.log(2 * np.pi) - c)
        ok = r2 > 0
        if not ok.any():
            return np.inf
        aSa = np.einsum('i,mij,j->m', a, self.SIG, a)
        val = self.MU @ a + np.sqrt(np.clip(r2, 0, None)) * np.sqrt(aSa)
        return float(val[ok].max())

    def gaussian(self):
        """Moment-matched Gaussian."""
        mean, C = moments(self.W, self.MU, self.SIG)
        return Mixture(np.ones(1), mean[None, :], C[None, :, :])

    def marginal(self, n):
        """Mixture of the first n coordinates."""
        return Mixture(self.W, self.MU[:, :n], self.SIG[:, :n, :n])

    def smooth(self, tau):
        """Mixture smoothed by a fraction tau of its spread."""
        _, C = moments(self.W, self.MU, self.SIG)
        D = np.diag(np.maximum(np.diag(C), VARIANCE_FLOOR))
        return Mixture(self.W, self.MU, self.SIG + tau ** 2 * D[None])


def moments(W, MU, SIG):
    """Mean and covariance of a mixture."""
    mean = W @ MU
    d = MU - mean[None, :]
    return mean, np.einsum('l,lij->ij', W, SIG) + np.einsum('l,li,lj->ij', W, d, d)


def propagate(maps, innovations, budget=MERGE_BUDGET):
    """
    Propagate the error mixture from e_0 = 0 (Lemma 1).

    Args:
        maps (dict): The error map of each step k.
        innovations (dict): The weights, means and covariances of the disturbance at each step k.
        budget (int): The number of components kept by the reduction.
    Returns:
        out (dict): The reduced mixture at each step k.
    """
    W, MU, SIG = (x.copy() for x in innovations[1])
    out = {1: Mixture(W, MU, SIG)}
    dim = MU.shape[1]
    for k in range(2, K_TRANSIENT + 1):
        A = maps[k]
        pi, mu, S = innovations[k]
        Wn = (W[:, None] * pi[None, :]).ravel()
        MUn = ((MU @ A.T)[:, None, :] + mu[None, :, :]).reshape(-1, dim)
        ASA = np.einsum('ab,mbc,dc->mad', A, SIG, A)
        SIGn = (ASA[:, None, :, :] + S[None, :, :, :]).reshape(-1, dim, dim)
        keep = Wn > WEIGHT_DELETED
        Wn, MUn, SIGn = Wn[keep], MUn[keep], SIGn[keep]
        Wn /= Wn.sum()
        W, MU, SIG = reduce(Wn, MUn, SIGn, budget)
        out[k] = Mixture(W, MU, SIG)
    return out


def reduce(W, MU, SIG, budget):
    """Merge the component of lowest weight into its nearest neighbor until `budget` remain."""
    W, MU, SIG = W.copy(), MU.copy(), SIG.copy()
    while len(W) > budget:
        # closest pair
        i = int(np.argmin(W))
        d = MU - MU[i]
        dist = np.einsum('ni,ni->n', d, d)
        dist[i] = np.inf
        j = int(np.argmin(dist))

        # moment-preserving merge
        wi, wj = W[i], W[j]
        w = wi + wj
        mu = (wi * MU[i] + wj * MU[j]) / w
        di, dj = MU[i] - mu, MU[j] - mu
        S = (wi * (SIG[i] + np.outer(di, di)) + wj * (SIG[j] + np.outer(dj, dj))) / w
        W[j], MU[j], SIG[j] = w, mu, S
        keep = np.ones(len(W), bool)
        keep[i] = False
        W, MU, SIG = W[keep], MU[keep], SIG[keep]
    return W, MU, SIG
