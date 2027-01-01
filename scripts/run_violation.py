"""Largest violation of the state constraints over the certified initial states."""
import argparse
import json
import os
import time
from dataclasses import replace

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'

from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from tubes.params.settings import ETA, N_DRAWS, N_VIOLATION, SEED_DRAWS, SEED_SAMPLES
from tubes.utils import calibration as cal
from tubes.utils.backoff import BackoffTable
from tubes.utils.draws import ORDER, SETTINGS
from tubes.utils.region import region
from tubes.utils.tables import RESULTS

SCHEMES = (cal.CONFORMAL, *cal.MEMBER_NAMES)
PLANAR = ORDER[:3]
PARTS = 6               # parts of the grid, draw of Table 2
N_SCREEN, KEPT = 2000, 40       # screening of the initial states, further draws


def table_draw(job):
    """Violation from every certified state of a part of the grid, on the draw of Table 2."""
    setting, scheme, part = job
    ex = SETTINGS[setting]()
    backoffs = tightenings(ex, scheme, SEED_SAMPLES)
    r = region(replace(ex, grid=(ex.grid[0][part::PARTS], ex.grid[1])), backoffs,
               cal.realizations(ex, N_VIOLATION))
    v = r.violation[r.certified]
    return dict(states=len(v), T=largest(v[:, 0]), K=largest(v[:, 1]), over=int((v[:, 0] > ETA).sum()))


def further_draw(job):
    """The same on a draw of Table 3, from the KEPT states with the largest violation in a screening."""
    setting, scheme, b = job
    ex = SETTINGS[setting]()
    backoffs = tightenings(ex, scheme, SEED_DRAWS + b)
    r = region(ex, backoffs, cal.realizations(ex, N_SCREEN))
    errors, out = cal.realizations(ex, N_VIOLATION), np.zeros(2)
    score = np.where(r.certified, r.violation[..., 0], -1)
    for i in np.argsort(score, axis=None)[::-1][:KEPT]:
        p, q = np.unravel_index(i, score.shape)
        one = region(replace(ex, grid=(ex.grid[0][[p]], ex.grid[1][[q]])), backoffs, errors)
        out = np.maximum(out, one.violation[0, 0])
    return dict(T=float(out[0]), K=float(out[1]))


def tightenings(ex, scheme, seed):
    return BackoffTable(ex, cal.tube(ex, cal.prepare(ex, seed=seed, n_held_out=1), scheme),
                        split_reserve=scheme in cal.MEMBER_NAMES)


def largest(v):
    return float(v.max()) if len(v) else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--draws', type=int, default=N_DRAWS, help='further draws on the planar settings')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = p.parse_args()
    table, draws, start = {}, {}, time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(table_draw, (st, sc, i)): (st, sc) for st in ORDER for sc in SCHEMES
                for i in range(PARTS)}
        for f in as_completed(jobs):
            table.setdefault('%s|%s' % jobs[f], []).append(f.result())
        table = {k: dict(states=sum(x['states'] for x in v), over=sum(x['over'] for x in v),
                         T=max(x['T'] for x in v), K=max(x['K'] for x in v)) for k, v in table.items()}
        for st in ORDER:
            print('%-16s' % st + '  '.join('%s: T %.4f, K\' %.4f, over %d of %d' % (
                sc, *(table['%s|%s' % (st, sc)][c] for c in ('T', 'K', 'over', 'states'))) for sc in SCHEMES))
        print('(%.0f s)' % (time.time() - start), flush=True)
        jobs = {pool.submit(further_draw, (st, sc, b)): (st, sc, b) for b in range(a.draws)
                for st in PLANAR for sc in SCHEMES}
        for f in as_completed(jobs):
            st, sc, b = jobs[f]
            draws.setdefault('%s|%s' % (st, sc), {})[b] = f.result()
    for key in sorted(draws):
        v = np.array([[x['T'], x['K']] for x in draws[key].values()])
        print('%-40s largest over the draws: T %.4f, K\' %.4f; draws above eta over T: %d of %d'
              % (key, *v.max(0), (v[:, 0] > ETA).sum(), len(v)))
    print('(%.0f s)' % (time.time() - start))
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, 'violation.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(realizations=N_VIOLATION, table=table, draws=draws), f, indent=1, sort_keys=True)


if __name__ == '__main__':
    main()
