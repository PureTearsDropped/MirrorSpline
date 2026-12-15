# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Train one net on one task at one depth, one seed at a time, and write a json per seed.

    python experiments/train.py <task> <net> <L> [seeds …] [--device cuda] [--lr 2e-3]
    task: cls | exists | forall      net: see nets.NETS      seeds default 0 … 7

Adam, learning rate 2e-3, 3000 steps of 64 (images for cls, bags of 5 … 20 images for exists / forall).
Bags: every image gives z_i, read by reaching (mirrorspline.reach_logit); for forall the reached side is "false"
(an odd image seen). Results go to experiments/runs/<task>_<net>_L<L>_s<seed>.json; accuracy on bags is given for
every test length."""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import nets as N  # noqa: E402
from data import NTEST, SPLIT, TEST_LEN, X_all, Y_all, bags  # noqa: E402
from mirrorspline import reach_logit  # noqa: E402

STEPS, B = 3000, 64


def run(task, name, L, seed, dev='cpu', lr=2e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    out = 10 if task == 'cls' else 1; d = N.width(name, L, out); net = N.make(name, d, L, out).to(dev)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr)
    res = dict(task=task, net=name, L=L, seed=seed, stream=d, params=N.count(net), lr=lr)
    if task == 'cls':
        tr, te = torch.tensor(SPLIT['train']), torch.tensor(SPLIT['test'])
        Yd, Xd = torch.tensor(Y_all).to(dev), X_all.to(dev)
        for _ in range(STEPS):
            i = tr[torch.tensor(rng.integers(0, len(tr), B))].to(dev)
            loss = F.cross_entropy(net(Xd[i]), Yd[i]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            res['acc'] = (net(Xd[te.to(dev)]).argmax(-1) == Yd[te.to(dev)]).float().mean().item()
    else:
        reach_true = task == 'exists'
        fwd = lambda X: reach_logit(net(X).squeeze(-1))
        for _ in range(STEPS):
            X, y, _ = bags(rng, B, int(rng.integers(5, 21)), 'train', task)
            loss = F.binary_cross_entropy_with_logits(fwd(X.to(dev)), (y if reach_true else 1 - y).to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        acc = {}; trng = np.random.default_rng(10_000 + seed)
        with torch.no_grad():
            for T in TEST_LEN:
                X, y, _ = bags(trng, NTEST, T, 'test', task); z = (fwd(X.to(dev)) > 0).cpu()
                acc[T] = ((z if reach_true else ~z).float() == y).float().mean().item()
        res['acc'] = acc
    if hasattr(net, 'references'): res['c'] = net.references()
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('task', choices=['cls', 'exists', 'forall']); ap.add_argument('net', choices=N.NETS)
    ap.add_argument('L', type=int); ap.add_argument('seeds', type=int, nargs='*', default=list(range(8)))
    ap.add_argument('--device', default='cpu'); ap.add_argument('--lr', type=float, default=2e-3)
    a = ap.parse_args()
    torch.set_num_threads(1); os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
    for s in a.seeds:
        r = run(a.task, a.net, a.L, s, a.device, a.lr)
        tag = '' if a.lr == 2e-3 else f'_lr{a.lr:g}'
        json.dump(r, open(os.path.join(HERE, 'runs', f'{a.task}_{a.net}{tag}_L{a.L}_s{s}.json'), 'w'))
        print(json.dumps(r), flush=True)
