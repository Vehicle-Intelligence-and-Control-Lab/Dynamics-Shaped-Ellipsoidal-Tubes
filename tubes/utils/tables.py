import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

from ..params.examples import TABLE2
from ..params.settings import ETA, TAU
from . import calibration as cal
from .backoff import BackoffTable
from .region import region

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, 'results')
SCHEMES = [cal.MOMENT, cal.CONFORMAL, cal.CONFORMAL_PROPAGATED, *cal.MEMBER_NAMES]
ROWS = SCHEMES + [cal.FAMILY, cal.FAMILY_UNSMOOTHED]
UNSMOOTHED = {m: m + ', without smoothing' for m in (cal.ELLIPSOID, cal.UNION)}     # the shaped one has none


def one_scheme(job):
    """Evaluate one scheme on one setting."""
    setting, scheme, tau = job
    ex = TABLE2[setting]()
    s = cal.prepare(ex, tau)
    sets = cal.tube(ex, s, scheme)
    backoffs = BackoffTable(ex, sets, split_reserve=scheme in cal.MEMBER_NAMES)
    return dict(cover=cal.cover(sets, s.held_out), exc=cal.excess(ex, sets, s.held_out),
                region=region(ex, backoffs, cal.realizations(ex)), backoffs=backoffs.rows())


def cells(cover, exc, reg):
    """Table entries of one scheme."""
    return {'cover': '%.4f' % cover, 'exc': '%.2f' % exc,
            'R_T': '%.3f' % reg.reached.mean(), 'R': '%.3f' % reg.certified.mean(),
            'points R_T': int(reg.reached.sum()), 'points R': int(reg.certified.sum())}


def compute(workers=None):
    """Compute Table 2 and write it to results/."""
    jobs = [(st, sc, TAU) for st in TABLE2 for sc in SCHEMES]
    jobs += [(st, sc, 0.0) for st in TABLE2 for sc in UNSMOOTHED]
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 2) - 2))
    print('table2: %d runs on %d processes' % (len(jobs), workers), flush=True)
    start, done = time.time(), {}
    with ProcessPoolExecutor(workers) as pool:
        for job, r in zip(jobs, pool.map(one_scheme, jobs)):
            name = job[1] if job[2] else UNSMOOTHED[job[1]]
            done[job[0], name] = r
            print('  %-16s %-38s resolved solves %4d, undecided runs %d'
                  % (job[0], name, r['region'].resolved, r['region'].undecided), flush=True)
    rows, backoffs = {}, {}
    for st in TABLE2:
        # proposed family, with and without smoothing
        for family, names in ((cal.FAMILY, cal.MEMBER_NAMES),
                              (cal.FAMILY_UNSMOOTHED, (*UNSMOOTHED.values(), cal.SHAPED))):
            e, u, c = (done[st, name] for name in names)
            done[st, family] = dict(cover=min(e['cover'], u['cover'], c['cover']), exc=e['exc'],
                                    region=e['region'] | u['region'] | c['region'])
        rows[st] = {sc: cells(*(done[st, sc][k] for k in ('cover', 'exc', 'region')))
                    for sc in ROWS}
        backoffs[st] = {sc: done[st, sc]['backoffs'] for sc in [*SCHEMES, *UNSMOOTHED.values()]}
    text = render(rows)
    print('\n' + text + '\n(%.0f s)' % (time.time() - start))
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, 'table2.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(cells=rows, backoffs=backoffs), f, indent=1)
    with open(os.path.join(RESULTS, 'table2.txt'), 'w', encoding='utf-8') as f:
        f.write(text + '\n')


def render(rows):
    """Format the table, + marks a cover below 1 - eta."""
    lines = []
    for st, group in rows.items():
        lines += [st, '    %-32s%8s%8s%8s%8s' % ('', 'cover', 'exc', 'R_T', 'R')]
        for sc, c in group.items():
            v = '%.3f' % float(c['cover'])
            v += '+' if float(c['cover']) < 1 - ETA else ' '
            lines.append('    %-32s%9s%7s%8s%8s' % (sc, v, c['exc'], c['R_T'], c['R']))
    return '\n'.join(lines)
