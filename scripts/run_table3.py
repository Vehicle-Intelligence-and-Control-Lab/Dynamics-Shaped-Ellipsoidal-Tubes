"""Compute Table 3 of the paper."""
import argparse
import os

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '1')    # one thread for each process

from tubes.params.settings import N_DRAWS   # noqa: E402
from tubes.utils.draws import compute_draws     # noqa: E402

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--draws', type=int, default=N_DRAWS, help='calibration draws (default: %(default)s)')
    p.add_argument('--workers', type=int, help='processes (default: logical processors less two)')
    args = p.parse_args()
    compute_draws(args.draws, args.workers)
