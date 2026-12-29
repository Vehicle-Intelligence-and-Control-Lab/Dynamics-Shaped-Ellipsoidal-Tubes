"""Compute Table 2 of the paper."""
import argparse

from tubes.utils.tables import compute

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, help='processes (default: logical processors less two)')
    compute('table2', p.parse_args().workers)
