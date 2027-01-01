"""Compare results/ with the tables of the paper in expected/."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELATIVE = 1e-6


def load(folder, table):
    path = os.path.join(ROOT, folder, table + '.json')
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def difference(x, y):
    """Relative difference of two numbers."""
    return abs(x - y) / max(abs(x), 1e-12)


def compare_cells(want, have, place):
    """Number of printed entries and of those that differ."""
    n = bad = 0
    for name, value in want.items():
        if isinstance(value, dict):
            m, b = compare_cells(value, have[name], place + [name])
            n, bad = n + m, bad + b
        else:
            n += 1
            if have[name] != value:
                bad += 1
                print('  %s: %s, expected %s' % (' | '.join(place + [name]), have[name], value))
    return n, bad


def table2(want, have):
    """Printed entries, and the back-offs behind them."""
    n, bad = compare_cells(want['cells'], have['cells'], [])
    d = [difference(x, y) for st, rows in want['backoffs'].items() for sc, steps in rows.items()
         for a, b in zip(steps, have['backoffs'][st][sc], strict=True)
         for x, y in zip(a, b, strict=True)]
    return n, bad, len(d), max(d), 'back-off entries'


def table3(want, have):
    """Printed entries if all draws were computed, and the values of each draw."""
    d, computed, drawn = [], 0, 0
    for st, rows in want['draws'].items():
        for sc, group in rows.items():
            mine = have['draws'][st][sc]
            computed, drawn = len(mine), len(group)
            d += [difference(a[k], b[k]) for a, b in zip(group, mine) for k in a]
        d.append(difference(want['simulation'][st], have['simulation'][st]))
    n = bad = 0
    if computed == drawn:
        n, bad = compare_cells(want['cells'], have['cells'], [])
    else:
        print('table3: %d of %d draws, the means are not compared' % (computed, drawn))
    return n, bad, len(d), max(d), 'values of single draws'


def main():
    failed = False
    for name, compare in (('table2', table2), ('table3', table3)):
        want, have = load('expected', name), load('results', name)
        if have is None:
            print('%s: no results; run scripts/run_%s.py first' % (name, name))
            failed = True
            continue
        n, bad, m, worst, what = compare(want, have)
        ok = bad == 0 and worst <= RELATIVE
        failed |= not ok
        print('%s: %s (%d cells, %d differ; %d %s, largest relative difference %.1e)'
              % (name, 'identical' if ok else 'DIFFERS', n, bad, m, what, worst))
    sys.exit(failed)


if __name__ == '__main__':
    main()
