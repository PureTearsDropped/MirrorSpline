# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Mean / worst over seeds of the test accuracy, per task, net and depth.

    python experiments/summarize.py                 # the recorded results (experiments/results.json)
    python experiments/summarize.py runs            # your own runs (experiments/runs/*.json)
    python experiments/summarize.py --lengths       # exists / forall at every test length
    python experiments/summarize.py --md            # markdown tables (as in README.md)
Bags are scored at length 500 unless --lengths is given."""
import glob
import json
import os
import statistics as st
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def load(src):
    if src == 'runs':
        return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, 'runs', '*.json')))]
    return json.load(open(os.path.join(HERE, 'results.json')))


def key(r):
    lr = r.get('lr', 2e-3)
    return r['net'] if abs(lr - 2e-3) < 1e-12 else f"{r['net']} (lr {lr:g})"


def main(argv):
    recs = load('runs' if 'runs' in argv else 'results')
    lengths = '--lengths' in argv; md = '--md' in argv
    D = defaultdict(dict)
    for r in recs: D[(r['task'], key(r), r['L'])][r['seed']] = r['acc']
    nets = sorted({k for _, k, _ in D}, key=lambda n: (n.startswith('swiglu'), n))
    for task in ('cls', 'exists', 'forall'):
        Ts = [None] if task == 'cls' else (['20', '50', '100', '200', '500'] if lengths else ['500'])
        for T in Ts:
            title = f'{task}' + ('' if T is None else f'  (length {T})')
            Ls = sorted({L for t, _, L in D if t == task})
            if md:
                print(f'\n**{title}**\n\n| net | ' + ' | '.join(f'L = {L}' for L in Ls) + ' |\n|---|' + '---|' * len(Ls))
            else:
                print(f'\n{title}   mean / worst over seeds, %')
                print(f"{'net':34s}" + ''.join(f'{"L" + str(L):>14s}' for L in Ls))
            for n in nets:
                row = []
                for L in Ls:
                    a = D.get((task, n, L))
                    if not a: row.append(f'{"—":>14s}'); continue
                    xs = [100 * (v if T is None else v[T]) for v in a.values()]
                    row.append(f'{st.mean(xs):7.1f}/{min(xs):4.1f}{"" if len(xs) == 8 else "*":1s}'.rjust(14))
                if not any(x.strip() != '—' for x in row): continue
                if md: print(f'| `{n}` | ' + ' | '.join(x.strip() for x in row) + ' |')
                else: print(f'{n:34s}' + ''.join(row))
    if not md: print('\n* fewer than 8 seeds')


if __name__ == '__main__':
    main(sys.argv[1:])
