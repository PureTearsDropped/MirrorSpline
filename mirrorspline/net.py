# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""MirrorSplineNet: a residual stream of plain amounts, read on the mirrored line at every block.

    z = inp(x)
    for l = 0 … L−1:   y_l = V(z / c_l);   z ← z + W_l · read(y_l)
    out(read(V(z / c_L)))

The stream z itself is an unbounded amount (nothing is squashed back into it); each block only reads it through the
place map V with its own reference c_l (the amount that sits on the seam ±1). One matrix per block.

reference (`REFERENCES`):
    's0'     s_l = 1/c_l is learnt, starting at s_l = 0: at the start every coordinate sits at the place 0, where the
             curve is steepest, and learning moves the seams in from infinity. s_l is a free real (a negative s_l only
             mirrors the sign, which keeps the type). The gradient on s_l at 0 is not 0 (it first reaches the last s,
             then the others). The default.
    'c1'     c_l = e^θ_l is learnt, starting at c_l = 1.
    'fixed'  c_l = 1, not learnt.
`references()` gives the current c_l (∞ where s_l = 0).
weights: 'bounded' (BoundedLinear, weights in (−1, 1); default) or 'plain' (nn.Linear).
"""
import torch
import torch.nn as nn

from .core import READINGS, BoundedLinear, place, read

REFERENCES = ('s0', 'c1', 'fixed')


class MirrorSplineNet(nn.Module):
    def __init__(s, d_in, d, L, d_out, curve='one', reading='bspline', reference='s0', weights='bounded'):
        super().__init__()
        if reference not in REFERENCES: raise ValueError(f'reference must be one of {REFERENCES}')
        s.curve, s.reading, s.reference = curve, reading, reference
        Lin = BoundedLinear if weights == 'bounded' else nn.Linear
        r = READINGS[reading]
        s.inp = Lin(d_in, d)
        s.W = nn.ModuleList([Lin(r * d, d) for _ in range(L)])
        s.out = Lin(r * d, d_out)
        if reference == 's0':
            s.s = nn.Parameter(torch.zeros(L + 1))
        else:
            s.th = nn.Parameter(torch.zeros(L + 1), requires_grad=reference == 'c1')

    def scaled(s, z, k):
        """z / c_k"""
        return s.s[k] * z if s.reference == 's0' else z / torch.exp(s.th[k])

    def references(s):
        if s.reference == 's0':
            return [1 / abs(v) if v != 0 else float('inf') for v in s.s.tolist()]
        return torch.exp(s.th).tolist()

    def forward(s, x, places=None):
        """places: optional list; the place y_l of every block (and the last) is appended to it."""
        z = s.inp(x)
        for k, W in enumerate(s.W):
            y = place(s.scaled(z, k), s.curve)
            if places is not None: places.append(y)
            z = z + W(read(y, s.reading))
        y = place(s.scaled(z, len(s.W)), s.curve)
        if places is not None: places.append(y)
        s.last = y
        return s.out(read(y, s.reading))


def region(y):
    """Index of the piece of each place: 0 = (−2, −1], 1 = (−1, 0), 2 = [0, 1), 3 = [1, 2)."""
    return (y >= 0).long() * 2 + (y.abs() >= 1).long() * (2 * (y >= 0).long() - 1) + (y < 0).long()
