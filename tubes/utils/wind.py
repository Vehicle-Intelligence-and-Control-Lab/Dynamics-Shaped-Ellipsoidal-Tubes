import os

import numpy as np

from ..params.settings import SEED_FIT

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data', 'wind')

RHO_AIR, FRONTAL_AREA, VEHICLE_MASS = 1.2, 2.2, 1573.0      # kg/m^3, m^2, kg
SIDE_FORCE_SLOPE = 2.4                                      # c_S, per radian
SATURATION_ANGLE = np.deg2rad(30.0)                         # psi*


def record(location):
    """Hourly wind speed [m/s], gust speed [m/s] and wind direction [deg] at one location."""
    return np.loadtxt(os.path.join(DATA, location + '.csv'), delimiter=',', skiprows=1).T


def road_frame(V, Vg, direction):
    """Cross-road and tailwind gust, for a road perpendicular to the prevailing wind."""
    ang = np.deg2rad(direction)
    prevailing = np.arctan2((V * np.sin(ang)).sum(), (V * np.cos(ang)).sum())
    d = ang - (prevailing + np.pi / 2)
    return Vg * np.sin(d), -Vg * np.cos(d)


def lateral_acceleration(cross, tail, Vx):
    """Lateral acceleration caused by the wind at the vehicle speed Vx."""
    Vrel = np.sqrt((Vx - tail) ** 2 + cross ** 2)
    yaw = np.arctan2(cross, Vx - tail)
    limit = SIDE_FORCE_SLOPE * SATURATION_ANGLE
    Cs = np.clip(SIDE_FORCE_SLOPE * yaw, -limit, limit)
    return 0.5 * RHO_AIR * FRONTAL_AREA / VEHICLE_MASS * Vrel ** 2 * Cs


def gust_mixture(ay, max_components=4):
    """Fit a zero-mean Gaussian mixture, with the number of components selected by BIC."""
    from sklearn.mixture import GaussianMixture
    X = np.asarray(ay).reshape(-1, 1)
    best, best_bic = None, np.inf
    for L in range(1, max_components + 1):
        g = GaussianMixture(L, covariance_type='full', random_state=SEED_FIT, n_init=3).fit(X)
        bic = g.bic(X)
        if bic < best_bic:
            best, best_bic = g, bic
    pi = best.weights_.ravel().astype(float)
    mu = best.means_.ravel().astype(float)
    var = best.covariances_.reshape(-1).astype(float)
    return pi, mu - float(pi @ mu), var


def location_mixture(location, Vx):
    """Gust mixture of one location."""
    return gust_mixture(lateral_acceleration(*road_frame(*record(location)), Vx))
