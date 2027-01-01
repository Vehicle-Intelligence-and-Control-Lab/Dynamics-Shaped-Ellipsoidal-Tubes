import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats

from ..params.examples import TABLE2, TABLE3
from ..params.settings import (ETA, K_TRANSIENT, N_DRAWS, N_HELD_OUT_DRAWS, N_REFERENCE,
                               REFERENCE_BATCHES, SEED_DRAWS, SEED_REFERENCE)
from . import calibration as cal
from .backoff import BackoffTable
from .region import region
from .tables import RESULTS

ORDER = ('Example 1', 'Ex1, soft R', 'Ex1, flat Q', 'Example 2', 'Ex2, Seoul', 'Ex2, Jeju',
         'Example 3', 'Ex3, mu_lo=0.3', 'Ex3, mu_lo=0.2')
SETTINGS = {name: {**TABLE2, **TABLE3}[name] for name in ORDER}
COMPARED = (cal.CONFORMAL, cal.CONFORMAL_PROPAGATED, cal.FAMILY)
COLUMNS = ('cover', 'exc', 'R_T', 'limit')
DECIMALS = {'cover': 3, 'exc': 2, 'R_T': 3, 'limit': 2}


def one_draw(job):
    """Evaluate one scheme on one setting and one calibration draw."""
    setting, scheme, b = job
    ex = SETTINGS[setting]()
    s = cal.prepare(ex, seed=SEED_DRAWS + b, n_held_out=N_HELD_OUT_DRAWS)
    sets = cal.tube(ex, s, scheme)
    backoffs = BackoffTable(ex, sets, split_reserve=scheme in cal.MEMBER_NAMES)
    return dict(cover=cal.cover(sets, s.held_out), exc=cal.excess(ex, sets, s.held_out),
                reached=region(ex, backoffs).reached, limit=float(backoffs.disturbance_limit()[0]))


def reference(setting):
    """
    Largest scale of the disturbance at which the error of the loop started at the origin meets the
    original state and input constraints over k <= K' with probability 1 - eta. No tube enters.
    """
    ex = SETTINGS[setting]()
    a = np.array([a for a, _ in ex.facets])
    b = np.array([b for _, b in ex.facets])
    n, use = N_REFERENCE // REFERENCE_BATCHES, []
    for i in range(REFERENCE_BATCHES):
        rng = np.random.default_rng(SEED_REFERENCE + i)
        e, largest = np.zeros((n, ex.n_error)), np.zeros(n)
        for k in range(1, K_TRANSIENT + 1):
            e = e @ ex.error_map(k).T + cal.draw(ex, rng, n, k)
            x = e[:, :ex.n]
            largest = np.max([largest, (x @ a.T / b).max(1), np.abs(x @ ex.Kf) / ex.u_max], 0)
        use.append(largest)
    return 1 / float(np.quantile(np.concatenate(use), 1 - ETA))


def family(members):
    """Values of the family from those of its members."""
    return dict(cover=min(m['cover'] for m in members), exc=members[0]['exc'],
                reached=np.any([m['reached'] for m in members], 0),
                limit=max(m['limit'] for m in members))


def cells(rows, simulation):
    """
    Table entries of one setting.

    Returns:
        out (dict): The mean over the draws of each measure and scheme, the half-width of the 95 %
            interval of the paired difference of the family from the conformal ellipsoid, and
            whether the family is the better one in every draw.
    """
    out = {'simulation': '%.2f' % simulation}
    for c in COLUMNS:
        v = {s: np.array([r[c] for r in rows[s]]) for s in COMPARED}
        d = v[cal.FAMILY] - v[cal.CONFORMAL]
        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.
        out[c] = ['%.*f' % (DECIMALS[c], v[s].mean()) for s in COMPARED]
        out[c] += ['%.*f' % (DECIMALS[c], half), bool(np.all((-d if c == 'exc' else d) > 0))]
        if c == 'limit':
            out['gain'] = '%.0f' % (100 * (v[cal.FAMILY].mean() / v[cal.CONFORMAL].mean() - 1))
    return out


def compute_draws(n_draws=N_DRAWS, workers=None):
    """Compute Table 3 and write it to results/."""
    schemes = (cal.CONFORMAL, cal.CONFORMAL_PROPAGATED, *cal.MEMBER_NAMES)
    jobs = [(st, sc, b) for st in SETTINGS for sc in schemes for b in range(n_draws)]
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    print('table3: %d draws, %d runs on %d processes' % (n_draws, len(jobs), workers), flush=True)
    start, done = time.time(), {}
    with ProcessPoolExecutor(workers) as pool:
        simulation = pool.map(reference, SETTINGS)
        for i, (job, r) in enumerate(zip(jobs, pool.map(one_draw, jobs)), 1):
            done[job] = r
            if i % (len(schemes) * n_draws) == 0:
                print('  %-16s done, %.0f s' % (job[0], time.time() - start), flush=True)
        simulation = dict(zip(SETTINGS, simulation))
    draws, table = {}, {}
    for st in SETTINGS:
        rows = {sc: [done[st, sc, b] for b in range(n_draws)] for sc in schemes}
        rows[cal.FAMILY] = [family([rows[m][b] for m in cal.MEMBER_NAMES]) for b in range(n_draws)]
        for group in rows.values():
            for r in group:
                reached = r.pop('reached')
                r['points R_T'], r['R_T'] = int(reached.sum()), float(reached.mean())
        table[st], draws[st] = cells(rows, simulation[st]), rows
    text = render(table)
    print('\n' + text + '\n(%.0f s)' % (time.time() - start))
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, 'table3.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(cells=table, simulation=simulation, draws=draws), f, indent=1)
    with open(os.path.join(RESULTS, 'table3.txt'), 'w', encoding='utf-8') as f:
        f.write(text + '\n')


def render(table):
    """Format the table, * marks a family that is better than the conformal ellipsoid in every draw."""
    lines = ['%-16s' % '' + ''.join('%-32s' % c for c in COLUMNS) + 'simulation  gain',
             '%-16s' % '' + 'conf.  prop.  family            ' * len(COLUMNS)]
    for st, c in table.items():
        row = '%-16s' % st
        for name in COLUMNS:
            conf, prop, fam, half, best = c[name]
            row += '%-32s' % ('%-6s %-6s %s%s +-%s' % (conf, prop, fam, '*' if best else ' ', half))
        lines.append(row + '%-10s  +%s%%' % (c['simulation'], c['gain']))
    return '\n'.join(lines)
