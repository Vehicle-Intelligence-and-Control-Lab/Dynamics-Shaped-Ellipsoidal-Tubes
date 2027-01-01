"""Measure the computation time and memory of the tubes and of the MPC on one thread."""
import ctypes
import json
import os
import platform
import sys
import time
import tracemalloc

try:
    import resource
except ImportError:     # Windows
    resource = None

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np
import osqp
import scipy

from tubes.controllers.tightened_mpc import TightenedMPC
from tubes.params.examples import TABLE2
from tubes.params.settings import (ALPHA, ETA, HORIZON, K_TRANSIENT, MEMBERS, MERGE_BUDGET, RUN_FACTOR,
                                   TAU, TOL)
from tubes.systems import System, lqr
from tubes.utils import calibration as cal
from tubes.utils.backoff import BackoffTable
from tubes.utils.mixture import propagate
from tubes.utils.region import settled_set
from tubes.utils.shape import constraint_directions, constraint_shape, second_moments
from tubes.utils.tables import RESULTS

REPEAT = 20             # repetitions of every offline measurement
STRIDE = 5              # every STRIDE-th grid value of each axis starts a nominal run
BUDGETS, COMPONENTS = (2, 5, 10, 50, 250), (2, 3, 5, 10)
DIMENSIONS, HORIZONS = (2, 4, 6, 8, 12), (6, 8, 10, 20)


def fast_core():
    """On macOS, ask for the scheduling class that runs on the performance cores."""
    if sys.platform == 'darwin':
        ctypes.CDLL(None).pthread_set_qos_class_self_np(0x21, 0)


def timed(f, repeat=REPEAT):
    """Median, smallest and largest wall time of f() in ms, after one call that is not counted."""
    f()
    t = []
    for _ in range(repeat):
        start = time.perf_counter()
        f()
        t.append(1e3 * (time.perf_counter() - start))
    return [float(np.median(t)), min(t), max(t)]


def allocation(f):
    """Largest allocation during f() in kB."""
    tracemalloc.start()
    f()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 1024


def mixtures(ex, scale, budget):
    maps, innovations = cal.standardized(ex, scale)
    return {k: m.marginal(ex.n).smooth(TAU) for k, m in propagate(maps, innovations, budget).items()}


def stages(ex, s, budget=MERGE_BUDGET, repeat=REPEAT):
    """Time of each offline stage."""
    s.mixtures = mixtures(ex, s.scale_propagated, budget)
    C, V = second_moments(ex), constraint_directions(ex)
    P = {k: constraint_shape(C[k], V) for k in cal.STEPS}
    out = {'propagation': timed(lambda: mixtures(ex, s.scale_propagated, budget), repeat),
           'shape design': timed(lambda: [constraint_shape(C[k], V) for k in cal.STEPS], repeat),
           'level, ' + cal.ELLIPSOID: timed(lambda: cal.member(ex, s, cal.ELLIPSOID), repeat),
           'level, ' + cal.UNION: timed(lambda: cal.member(ex, s, cal.UNION), repeat),
           'level, ' + cal.SHAPED: timed(lambda: cal.path_level(
               [-np.einsum('ni,ij,nj->n', s.calibration[k], np.linalg.inv(P[k]), s.calibration[k])
                for k in cal.STEPS], ETA, ALPHA / MEMBERS), repeat)}
    for name in cal.MEMBER_NAMES:
        sets = cal.tube(ex, s, name)
        out['table, ' + name] = timed(lambda: BackoffTable(ex, sets, True), repeat)
    out['components'] = max(len(m.W) for m in s.mixtures.values())
    return out


def build(ex, s, name):
    """One tightening, from the calibration errors to the back-off table."""
    if name == cal.FAMILY:
        s.mixtures = mixtures(ex, s.scale_propagated, MERGE_BUDGET)
        return [BackoffTable(ex, cal.tube(ex, s, m), True) for m in cal.MEMBER_NAMES]
    if name in (cal.ELLIPSOID, cal.UNION, cal.CONFORMAL_PROPAGATED):
        s.mixtures = mixtures(ex, s.scale_propagated, MERGE_BUDGET)
    return [BackoffTable(ex, cal.tube(ex, s, name), name in cal.MEMBER_NAMES)]


def online(ex, table, H=HORIZON, stride=STRIDE):
    """Time of one call of the controller over nominal runs of T steps."""
    mpc, t = TightenedMPC(ex, H), []
    bounds = [table.at(k, H) for k in range(ex.T)]
    if any(np.any(lo > hi) for _, lo, hi in bounds):
        return None
    for a in ex.grid[0][::stride]:
        for b in ex.grid[1][::stride]:
            z = np.r_[a, b, np.zeros(ex.n - 2)]
            for k in range(ex.T):
                start = time.perf_counter()
                v = mpc.solve(z, *bounds[k])
                t.append(1e3 * (time.perf_counter() - start))
                if v is None:
                    break
                z = ex.A @ z + ex.B.ravel() * v
    return dict(solves=len(t), mean=float(np.mean(t)), p99=float(np.quantile(t, 0.99)),
                largest=max(t))


def selection(ex, tables, stride=STRIDE):
    """Time of the nominal runs, one per member, that select the member at one initial state."""
    mpc, t = TightenedMPC(ex), []
    _, _, AK = lqr(ex.A, ex.B, ex.Q, ex.R)
    sets = [settled_set(ex, table) for table in tables]
    index, width = list(ex.target[0]), ex.target[1]
    for a in ex.grid[0][::stride]:
        for b in ex.grid[1][::stride]:
            start, arrival = time.perf_counter(), []
            for table, (G, g) in zip(tables, sets):
                z, last, entered = np.r_[a, b, np.zeros(ex.n - 2)], 0, False
                for k in range(RUN_FACTOR * ex.T):
                    entered = entered or (k >= K_TRANSIENT and np.all(G @ z <= g + TOL))
                    if entered:
                        z = AK @ z
                    else:
                        v = mpc.solve(z, *table.at(k))
                        if v is None:
                            break
                        z = ex.A @ z + ex.B.ravel() * v
                    home = np.all(np.abs(z[index]) < width)
                    last = last if home else k + 1
                arrival.append(last + 1 if entered else np.inf)
            if min(arrival) < np.inf:
                t.append(1e3 * (time.perf_counter() - start))
    return dict(states=len(t), mean=float(np.mean(t)), p99=float(np.quantile(t, 0.99)), largest=max(t))


def random_system(n, L, seed):
    """Random single-input system with n states, 2n state constraints and L components."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    A *= 1.05 / max(abs(np.linalg.eigvals(A)))
    B = rng.normal(size=(n, 1))
    _, Kf, AK = lqr(A, B, np.eye(n), 1.0)
    pi, MU = rng.dirichlet(3 * np.ones(L)), 0.05 * rng.normal(size=(L, n))
    MU -= pi @ MU
    S = np.stack([np.diag(rng.uniform(0.01, 0.03, n) ** 2) for _ in range(L)])
    ex = System('n = %d, L = %d' % (n, L), A, B, np.eye(n), 1.0, Kf, lambda k: AK,
                lambda k: (pi, MU, S), n, [], 1.0, 30, None, None, (0,))
    # bounds at eight standard deviations of the error
    e = np.zeros((4000, n))
    for k in range(200):
        e = e @ AK.T + cal.draw(ex, rng, 4000, k + 1)
    sd = e.std(0)
    ex.facets = [(sign * np.eye(n)[j], 8 * sd[j]) for j in range(n) for sign in (1.0, -1.0)]
    ex.u_max = 8 * float((e @ Kf).std())
    ex.grid = (np.linspace(-6, 6, 11) * sd[0], np.linspace(-6, 6, 11) * sd[1])
    return ex


def show(title, rows):
    print('\n' + title, flush=True)
    for name, r in rows.items():
        cells = ['%s %s' % (k, '%.3f [%.3f, %.3f]' % tuple(v) if isinstance(v, list)
                            else 'none' if v is None
                            else ', '.join('%s %.4g' % x for x in v.items()) if isinstance(v, dict)
                            else '%.4g' % v) for k, v in r.items()]
        print('  ' + name + '\n      ' + '\n      '.join(cells), flush=True)


def main():
    fast_core()
    out = {'machine': '%s, Python %s, numpy %s, scipy %s, OSQP %s' % (
        platform.platform(), platform.python_version(), np.__version__, scipy.__version__,
        osqp.__version__)}
    print(out['machine'] + '\ntimes in ms: median [smallest, largest], one thread')

    examples = {name: make() for name, make in TABLE2.items()}
    samples = {name: cal.prepare(ex) for name, ex in examples.items()}
    out['stages'] = {n: stages(ex, samples[n]) for n, ex in examples.items()}
    show('offline, by stage', out['stages'])

    out['schemes'] = {}
    for n, ex in examples.items():
        s = samples[n]
        for scheme in (cal.MOMENT, cal.CONFORMAL, cal.CONFORMAL_PROPAGATED, *cal.MEMBER_NAMES,
                       cal.FAMILY):
            tables = build(ex, s, scheme)
            row = dict(offline=timed(lambda: build(ex, s, scheme)),
                       memory_kB=allocation(lambda: build(ex, s, scheme)),
                       numbers=len(tables) * (len(ex.facets) + 2) * K_TRANSIENT)
            if scheme != cal.FAMILY:
                row['online'] = online(ex, tables[0])
            out['schemes'][n + ', ' + scheme] = row
    show('by scheme, from the calibration errors to the back-off table', out['schemes'])

    out['selection'] = {n: dict(selection=selection(ex, build(ex, samples[n], cal.FAMILY)))
                        for n, ex in examples.items()}
    show('selection of the member, once before the run', out['selection'])

    out['budget'] = {'%s, m = %d' % (n, m): stages(examples[n], samples[n], m, 5)
                     for n in ('Example 1', 'Example 3') for m in BUDGETS}
    show('merge budget', out['budget'])

    out['components'], out['dimension'] = {}, {}
    for L in COMPONENTS:
        ex = random_system(2, L, 100 + L)
        out['components'][ex.name] = stages(ex, cal.prepare(ex), repeat=5)
    show('disturbance components, random systems', out['components'])
    for n in DIMENSIONS:
        ex = random_system(n, 3, 200 + n)
        s = cal.prepare(ex)
        row = stages(ex, s, repeat=5)
        row['online'] = online(ex, build(ex, s, cal.ELLIPSOID)[0], stride=2)
        out['dimension'][ex.name] = row
    show('state dimension, random systems', out['dimension'])

    out['horizon'] = {'%s, H = %d' % (n, H): dict(online=online(
        examples[n], build(examples[n], samples[n], cal.ELLIPSOID)[0], H))
        for n in ('Example 1', 'Example 2') for H in HORIZONS}
    show('horizon', out['horizon'])

    if resource:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out['peak_MB'] = peak / (2 ** 20 if sys.platform == 'darwin' else 2 ** 10)
        print('\npeak memory of the process: %.0f MB' % out['peak_MB'])
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, 'timing.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
