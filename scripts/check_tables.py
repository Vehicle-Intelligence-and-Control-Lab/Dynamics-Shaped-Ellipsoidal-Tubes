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


def main():
    failed = False
    for table in ('table2', 'table3'):
        want, have = load('expected', table), load('results', table)
        if have is None:
            print('%s: no results; run scripts/run_%s.py first' % (table, table))
            failed = True
            continue
        n = bad = 0
        for setting, rows in want['cells'].items():
            for scheme, cells in rows.items():
                for name, value in cells.items():
                    n += 1
                    got = have['cells'][setting][scheme][name]
                    if got != value:
                        bad += 1
                        print('  %s | %s | %s: %s, expected %s'
                              % (setting, scheme, name, got, value))
        worst, m = 0.0, 0
        for setting, rows in want['backoffs'].items():
            for scheme, steps in rows.items():
                mine = have['backoffs'][setting][scheme]
                for a, b in zip(steps, mine, strict=True):
                    for x, y in zip(a, b, strict=True):
                        m += 1
                        worst = max(worst, abs(x - y) / max(abs(x), 1e-12))
        ok = bad == 0 and worst <= RELATIVE
        failed |= not ok
        print('%s: %s (%d cells, %d differ; %d back-off entries, largest relative difference %.1e)'
              % (table, 'identical' if ok else 'DIFFERS', n, bad, m, worst))
    sys.exit(failed)


if __name__ == '__main__':
    main()
