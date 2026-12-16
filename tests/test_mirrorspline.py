# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Run: python tests/test_mirrorspline.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from mirrorspline import (CURVES, REFERENCES, BoundedLinear, MirrorSplineNet, place, reach_logit, read_bspline,  # noqa: E402
                          read_pieces, region, interval, tolerance_loss)

torch.set_default_dtype(torch.float64)


def test_place():
    z = torch.linspace(-50, 50, 200001)
    for c in CURVES:
        y = place(z, c)
        assert ((y >= -2) & (y <= 2)).all(), c                              # far ends round to ±2 in floating point
        small = z.abs() <= 5
        assert ((y[small] > -2) & (y[small] < 2)).all(), c
        assert (y[1:] >= y[:-1]).all() and (y[small][1:] > y[small][:-1]).all(), c   # increasing
        assert torch.allclose(place(-z, c), -y), c                         # odd
        one = place(torch.tensor([0.0, 1.0, -1.0]), c)
        assert torch.allclose(one, torch.tensor([0.0, 1.0, -1.0])), c      # fixes 0 and the seams ±1


def _jumps(f, at, h=1e-4):
    """jumps of value, slope and second derivative across `at` (one-sided finite differences)"""
    t = lambda x: torch.tensor(x)
    L = [f(t(at - k * h)) for k in (1, 2, 3)]; R = [f(t(at + k * h)) for k in (1, 2, 3)]; m = f(t(at))
    dl, dr = (m - L[0]) / h, (R[0] - m) / h
    d2l, d2r = (m - 2 * L[0] + L[1]) / h ** 2, (R[1] - 2 * R[0] + m) / h ** 2
    return abs(R[0] - L[0]).item(), abs(dr - dl).item(), abs(d2r - d2l).item()


def test_smoothness_at_seams():
    torch.manual_seed(0)
    w = torch.randn(7)
    f = lambda y: (read_bspline(y[None]) * w).sum()
    for s in (-1.0, 0.0, 1.0):                                              # B-spline sums: C² across the seams
        v, d1, d2 = _jumps(f, s)
        assert v < 1e-3 and d1 < 1e-2 and d2 < 0.05, (s, v, d1, d2)
    for c, smooth2 in (('one', True), ('tanh', True), ('recip', False)):
        g = lambda z: place(z, c)
        v, d1, d2 = _jumps(g, 1.0)
        assert v < 1e-3 and d1 < 1e-2, c                                   # C¹ for all
        assert (d2 < 0.05) == smooth2, (c, d2)                              # C² for one and tanh only


def test_readings():
    y = torch.linspace(-1.999, 1.999, 4001)
    assert torch.allclose(read_bspline(y[:, None]).sum(-1), torch.ones_like(y))   # partition of unity
    p = read_pieces(y[:, None])
    assert torch.allclose(p[:, 0] + p[:, 1] - p[:, 2] - p[:, 3], y)                # the pieces add back to y
    assert region(torch.tensor([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])).tolist() == [0, 0, 1, 2, 2, 3, 3]


def test_bounded_weights():
    torch.manual_seed(0)
    lin = BoundedLinear(5, 3)
    with torch.no_grad(): lin.v.mul_(1e6)
    w = lin.weight(); assert ((w > -1) & (w < 1)).all()


def test_net_and_s0():
    torch.manual_seed(0)
    x = torch.randn(16, 64)
    for ref in REFERENCES:
        net = MirrorSplineNet(64, 6, 4, 3, reference=ref)
        places = []
        out = net(x, places)
        assert out.shape == (16, 3) and len(places) == 5
        assert all(((p >= -2) & (p <= 2)).all() for p in places)
    net = MirrorSplineNet(64, 6, 4, 3)                                       # reference s0: every place starts at 0
    places = []; net(x, places).pow(2).sum().backward()
    assert all((p == 0).all() for p in places)
    assert net.s.grad[-1] != 0                                                # the last s gets a gradient at s = 0
    assert net.references() == [float('inf')] * 5


def test_reach():
    z = torch.tensor([[-5.0, -5.0, 3.0], [-5.0, -5.0, -5.0]])
    lg = reach_logit(z)
    assert lg[0] > 0 and lg[1] < 0
    mask = torch.tensor([[True, True, False], [True, True, True]])
    assert reach_logit(z, mask)[0] < 0                                        # the padded item does not count




def test_tolerance():
    y = torch.tensor([1.0, 1.0, 1.0])
    out = torch.tensor([[0.8, 1.1], [1.2, 1.5], [0.5, 0.9]])                 # inside the band; lo above y; hi below y
    l = tolerance_loss(out, y, 0.25, reduction='none')
    assert l[0] == 0 and abs(l[1] - 0.2 ** 2 - 0.25 ** 2) < 1e-12 and abs(l[2] - 0.25 ** 2 - 0.1 ** 2) < 1e-12
    eps = torch.tensor([0.25, 0.6, 0.6])                                      # one tolerance per example
    assert abs(tolerance_loss(out, y, eps, reduction='none')[1] - 0.2 ** 2) < 1e-12
    o = out.clone().requires_grad_(True); tolerance_loss(o[:1], y[:1], 0.25).backward()
    assert o.grad.abs().sum() == 0                                            # no gradient inside the tolerance
    lo, hi, mid, decided = interval(torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
    assert mid[0] == 0.5 and decided.tolist() == [True, False]


if __name__ == '__main__':
    tests = [v for k, v in list(globals().items()) if k.startswith('test_')]
    for t in tests: t(); print('ok', t.__name__)
    print(f'{len(tests)}/{len(tests)} passed')
