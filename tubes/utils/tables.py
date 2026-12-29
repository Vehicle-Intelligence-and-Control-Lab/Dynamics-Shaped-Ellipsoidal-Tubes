import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

from ..params.examples import TABLE2, TABLE3
from ..params.settings import ETA
from . import calibration as cal
from .backoff import BackoffTable
from .region import region

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'results')
SCHEMES = {
    'table2': [cal.MOMENT, cal.CONFORMAL, cal.CONFORMAL_PROPAGATED, cal.ELLIPSOID, cal.UNION],
    'table3': [cal.CONFORMAL, cal.CONFORMAL_PROPAGATED, cal.ELLIPSOID, cal.UNION],
}
ROWS = {
    'table2': SCHEMES['table2'] + [cal.FAMILY],
    'table3': [cal.CONFORMAL, cal.CONFORMAL_PROPAGATED, cal.FAMILY],
}
SETTINGS = {'table2': TABLE2, 'table3': TABLE3}


def one_scheme(job):
    """Evaluate one scheme on one setting."""
    table, setting, scheme = job
    ex = SETTINGS[table][setting]()
    s = cal.prepare(ex)
    sets = cal.tube(ex, s, scheme)
    backoffs = BackoffTable(ex, sets, split_reserve=scheme in (cal.ELLIPSOID, cal.UNION))
    return dict(cover=cal.cover(sets, s.held_out), exc=cal.excess(ex, sets, s.held_out),
                region=region(ex, backoffs, cal.realizations(ex)), backoffs=backoffs.rows())


def cells(cover, exc, reg):
    """Table entries of one scheme."""
    return {'cover': '%.4f' % cover, 'exc': '%.2f' % exc,
            'R_T': '%.3f' % reg.reached.mean(), 'R': '%.3f' % reg.certified.mean(),
            'points R_T': int(reg.reached.sum()), 'points R': int(reg.certified.sum())}


def compute(table, workers=None):
    """Compute a table and write it to results/."""
    jobs = [(table, st, sc) for st in SETTINGS[table] for sc in SCHEMES[table]]
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 2) - 2))
    print('%s: %d runs on %d processes' % (table, len(jobs), workers), flush=True)
    start, done = time.time(), {}
    with ProcessPoolExecutor(workers) as pool:
        for job, r in zip(jobs, pool.map(one_scheme, jobs)):
            done[job[1:]] = r
            print('  %-16s %-30s resolved solves %4d, undecided runs %d'
                  % (job[1], job[2], r['region'].resolved, r['region'].undecided), flush=True)
    rows, backoffs = {}, {}
    for st in SETTINGS[table]:
        e, u = done[st, cal.ELLIPSOID], done[st, cal.UNION]
        # proposed family
        done[st, cal.FAMILY] = dict(cover=min(e['cover'], u['cover']), exc=e['exc'],
                                    region=e['region'] | u['region'])
        rows[st] = {sc: cells(*(done[st, sc][k] for k in ('cover', 'exc', 'region')))
                    for sc in ROWS[table]}
        backoffs[st] = {sc: done[st, sc]['backoffs'] for sc in SCHEMES[table]}
    text = render(table, rows)
    print('\n' + text + '\n(%.0f s)' % (time.time() - start))
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, table + '.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(cells=rows, backoffs=backoffs), f, indent=1)
    with open(os.path.join(RESULTS, table + '.txt'), 'w', encoding='utf-8') as f:
        f.write(text + '\n')


def render(table, rows):
    """Format a table, + marks a cover below 1 - eta."""
    lines = []
    for st, group in rows.items():
        lines += [st, '    %-32s%8s%8s%8s%8s' % ('', 'cover', 'exc', 'R_T', 'R')]
        for sc, c in group.items():
            v = '%.3f' % float(c['cover']) if table == 'table2' else c['cover']
            v += '+' if float(c['cover']) < 1 - ETA else ' '
            lines.append('    %-32s%9s%7s%8s%8s' % (sc, v, c['exc'], c['R_T'], c['R']))
    return '\n'.join(lines)
