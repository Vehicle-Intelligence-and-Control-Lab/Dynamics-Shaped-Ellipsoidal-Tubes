import numpy as np
from scipy.linalg import expm

from ..params.settings import HOLD
from ..utils.wind import VEHICLE_MASS, location_mixture
from .base import System, lqr

# vehicle and disturbance parameters
MASS = VEHICLE_MASS                                             # kg
YAW_INERTIA, L_F, L_R = 2873.0, 1.10, 1.58                      # kg m^2, m, m
C_F, C_R, VX, TS = 80000.0, 80000.0, 20.0, 0.1                  # N/rad, N/rad, m/s, s
CHANNEL_NOISE = np.array([0.001, 0.010, 0.001, 0.003])
GUST_CHANNEL = np.array([TS ** 2 / 2, TS, 0.0, 0.02])           # b
SURFACE_CHANNEL = np.array([0.0, 0.0, TS ** 2 / 2, TS])         # b_mu
TRACK, PATCH_SHARE, PATCH_SPREAD = 1.55, 0.10, 0.05             # t_w [m], p_mu, relative spread


def bicycle():
    """Lateral-error bicycle model, exact zero-order hold."""
    a22 = 2 * C_F + 2 * C_R
    A = np.array([[0, 1, 0, 0],
                  [0, -a22 / (MASS * VX), a22 / MASS, (-2 * C_F * L_F + 2 * C_R * L_R) / (MASS * VX)],
                  [0, 0, 0, 1],
                  [0, -(2 * C_F * L_F - 2 * C_R * L_R) / (YAW_INERTIA * VX),
                   (2 * C_F * L_F - 2 * C_R * L_R) / YAW_INERTIA,
                   -(2 * C_F * L_F ** 2 + 2 * C_R * L_R ** 2) / (YAW_INERTIA * VX)]])
    B = np.array([[0], [2 * C_F / MASS], [0], [2 * C_F * L_F / YAW_INERTIA]])
    M = np.zeros((5, 5))
    M[:4, :4], M[:4, 4:] = A, B
    M = expm(M * TS)
    return M[:4, :4], M[:4, 4:]


def split_mu_yaw_acceleration(mu_hi, mu_lo, utilization):
    """Yaw acceleration caused by a split-mu surface."""
    side_load = MASS * 9.81 / 2
    return utilization * (mu_hi - mu_lo) * side_load * TRACK / 2 / YAW_INERTIA


def lane_keeping(name, location, surface=None):
    """
    Lane keeping under a held gust (Example 2) and a held split-mu event (Example 3).

    The held disturbances are zero at the start of the run and are drawn at k = 1, 1 + HOLD, 1 + 2 HOLD, ...
    They are appended to the error in the propagation. The tube is that of the first four coordinates.

    Args:
        name (str): The name of the setting.
        location (str): The location of the wind record.
        surface (tuple): (mu_hi, mu_lo, utilization), or None without the split-mu event.
    """
    A, B = bicycle()
    Q, R = np.diag([10., 1., 5., 1.]), 50.0
    _, Kf, AK = lqr(A, B, Q, R)
    gust_w, gust_m, gust_v = location_mixture(location, VX)
    channels = [GUST_CHANNEL]
    if surface is None:
        pi, held_mean, held_var = gust_w, gust_m[:, None], gust_v[:, None]
    else:
        # product of gust and surface
        yaw = split_mu_yaw_acceleration(*surface)
        channels.append(SURFACE_CHANNEL)
        L = len(gust_w)
        pi = np.concatenate([gust_w * (1 - PATCH_SHARE), gust_w * PATCH_SHARE])
        held_mean = np.stack([np.tile(gust_m, 2), np.r_[np.zeros(L), np.full(L, yaw)]], 1)
        held_var = np.stack([np.tile(gust_v, 2), np.full(2 * L, (PATCH_SPREAD * yaw) ** 2)], 1)
    d = 4 + len(channels)
    noise = np.diag(CHANNEL_NOISE ** 2)

    def refresh(k):
        return (k - 1) % HOLD == 0

    def error_map(k):
        M = np.zeros((d, d))
        M[:4, :4] = AK
        for i, c in enumerate(channels):
            M[:4, 4 + i] = c
            M[4 + i, 4 + i] = 0.0 if refresh(k) else 1.0
        return M

    def innovation(k):
        L = len(pi) if refresh(k) else 1
        MU, S = np.zeros((L, d)), np.zeros((L, d, d))
        S[:, :4, :4] = noise
        if not refresh(k):
            return np.ones(1), MU, S
        MU[:, 4:] = held_mean
        for i in range(len(channels)):
            S[:, 4 + i, 4 + i] = held_var[:, i]
        return pi, MU, S

    # state constraints
    facets = [(np.array([1., 0, 0, 0]), 0.15), (np.array([-1., 0, 0, 0]), 0.15),
              (np.array([0, 0, 1., 0]), 0.020), (np.array([0, 0, -1., 0]), 0.020)]
    return System(name, A, B, Q, R, Kf, error_map, innovation, d, facets, u_max=0.025, T=20,
                  grid=(np.linspace(-0.15, 0.15, 31), np.linspace(-0.6, 0.6, 31)),
                  target=((0, 2), np.array([0.003, 0.0004])), shown=(0, 2))
