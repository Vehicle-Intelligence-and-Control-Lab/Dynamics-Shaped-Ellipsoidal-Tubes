"""Disturbance limit of the constraint-shaped ellipsoid, by the source of its second moment."""
import argparse
import json
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tubes.params.settings import ALPHA, ETA, MEMBERS, N_CALIBRATION, N_DRAWS, SEED_DRAWS
from tubes.utils import calibration as cal
from tubes.utils.backoff import BackoffTable
from tubes.utils.draws import ORDER, SETTINGS
from tubes.utils.shape import constraint_directions, constraint_shape
from tubes.utils.tables import RESULTS


def one_draw(job):
    """
    Limits of the conformal ellipsoid, of the constraint-shaped member, and of the same shape design
    when one half of the calibration sample gives the second moment and the other half the level.
    """
    setting, b = job
    ex = SETTINGS[setting]()
    s = cal.prepare(ex, seed=SEED_DRAWS + b, n_held_out=1)
    half, facets = N_CALIBRATION // 2, constraint_directions(ex)
    shape = {k: constraint_shape(e[:half].T @ e[:half] / half, facets) for k, e in s.calibration.items()}
    score = [-np.einsum('ni,ij,nj->n', s.calibration[k][half:], np.linalg.inv(shape[k]),
                        s.calibration[k][half:]) for k in cal.STEPS]
    level = cal.path_level(score, ETA, ALPHA / MEMBERS)
    estimated = {k: cal.Ellipsoid(shape[k], -level) for k in cal.STEPS}
    return [limit(ex, cal.tube(ex, s, cal.CONFORMAL), False), limit(ex, cal.tube(ex, s, cal.SHAPED), True),
            limit(ex, estimated, True)]


def limit(ex, sets, split):
    return float(BackoffTable(ex, sets, split_reserve=split).disturbance_limit()[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--draws', type=int, default=N_DRAWS)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = p.parse_args()
    jobs = [(st, b) for st in ORDER for b in range(a.draws)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(one_draw, jobs))
    out = {st: [r for j, r in zip(jobs, rows) if j[0] == st] for st in ORDER}
    print('%-16s%12s%24s%32s' % ('limit, mean', 'conformal', 'propagated moment',
                                 'moment from half the sample'))
    for st, r in out.items():
        r = np.array(r)
        m = r.mean(0)
        print('%-16s%12.3f' % (st, m[0]) + ''.join('%14.3f (%+.1f%%, %d/%d)' % (
            m[i], 100 * (m[i] / m[0] - 1), (r[:, i] > r[:, 0]).sum(), len(r)) for i in (1, 2)))
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, 'shape.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
