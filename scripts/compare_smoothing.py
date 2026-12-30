"""Compare the tubes with and without the smoothing of the mixture on every setting of Tables 2 and 3."""
import argparse
import json
import os
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'

from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from tubes.params.examples import TABLE2, TABLE3
from tubes.params.settings import ETA, N_HELD_OUT, SEED_SAMPLES
from tubes.utils import calibration as cal
from tubes.utils.backoff import BackoffTable
from tubes.utils.region import region
from tubes.utils.tables import RESULTS

SETTINGS = {**TABLE2, **TABLE3}
TAUS = (0.35, 0.0)
SMOOTHED = (cal.CONFORMAL_PROPAGATED, cal.ELLIPSOID, cal.UNION)     # built on the smoothed mixture
FIXED = (cal.MOMENT, cal.CONFORMAL, cal.SHAPED)                     # do not depend on tau
FRESH, N_FRESH = 73000, 100000      # first seed and held-out trajectories of the repeated draws


def one_draw(job):
    """Every scheme at both values of tau, on the samples of one draw (0: the draw of the tables)."""
    name, draw = job
    ex = SETTINGS[name]()
    seed, n = (SEED_SAMPLES, N_HELD_OUT) if draw == 0 else (FRESH + draw - 1, N_FRESH)
    errors, done, regions = cal.realizations(ex), {}, {}
    for tau in TAUS:
        s = cal.prepare(ex, tau, seed, n)
        for scheme in SMOOTHED + (FIXED if tau == TAUS[0] else ()):
            sets = cal.tube(ex, s, scheme)
            table = BackoffTable(ex, sets, split_reserve=scheme in cal.MEMBER_NAMES)
            r = region(ex, table, errors)
            row = dict(cover=cal.cover(sets, s.held_out), exc=cal.excess(ex, sets, s.held_out),
                       limit=table.disturbance_limit())
            for t in (tau,) if scheme in SMOOTHED else TAUS:
                done[t, scheme], regions[t, scheme] = dict(row), r
    for t in TAUS:
        e, u, c = (done[t, m] for m in cal.MEMBER_NAMES)
        done[t, cal.FAMILY] = dict(cover=min(x['cover'] for x in (e, u, c)), exc=e['exc'],
                                   limit=[max(x['limit'][i] for x in (e, u, c)) for i in (0, 1)])
        a, b, c = (regions[t, m] for m in cal.MEMBER_NAMES)
        regions[t, cal.FAMILY] = a | b | c

    # arrival on the states that every scheme with a region certifies
    common = np.all([r.certified & (r.arrival > 0) for (t, m), r in regions.items()
                     if m != cal.MOMENT and r.certified.any()], axis=0)
    for key, r in regions.items():
        v = r.violation[r.certified]
        done[key].update(R_T=float(r.reached.mean()), R=float(r.certified.mean()),
                         arrival=float(r.arrival[common].mean()) if r.certified.any() else None,
                         violation_T=float(v[:, 0].max()) if len(v) else None,
                         violation_K=float(v[:, 1].max()) if len(v) else None,
                         over=int((v[:, 0] > ETA).sum()), undecided=r.undecided)
    return job, {'%g|%s' % key: d for key, d in done.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--draws', type=int, default=30, help='independent calibration draws')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 6))
    a = p.parse_args()
    jobs = [(name, d) for d in range(a.draws + 1) for name in SETTINGS]
    out, start = {}, time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(one_draw, j) for j in jobs]):
            (name, d), rows = f.result()
            out['%s|%d' % (name, d)] = rows
            if len(out) % 9 == 0:
                print('%d of %d, %.0f s' % (len(out), len(jobs), time.time() - start), flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, 'smoothing.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(sorted(out.items())), f, indent=1)


if __name__ == '__main__':
    main()
