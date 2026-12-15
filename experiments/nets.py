# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""The nets compared, each at the parameter count of a ReLU MLP of width 48 and the same depth L (the stream width d is
chosen to come closest), and an ordinary pre-LayerNorm residual SwiGLU stack as the reference."""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mirrorspline import MirrorSplineNet  # noqa: E402

# name → (curve, reading, reference); the first is the default of the package
MIRROR = {
    'mirrorspline':            ('one', 'bspline', 's0'),
    'mirrorspline-c1':         ('one', 'bspline', 'c1'),
    'mirrorspline-tanh':       ('tanh', 'bspline', 's0'),
    'mirrorspline-tanh-c1':    ('tanh', 'bspline', 'c1'),
    'pieces-recip-fixed':      ('recip', 'pieces', 'fixed'),
}
NETS = list(MIRROR) + ['swiglu']


def count(m): return sum(p.numel() for p in m.parameters())


def relu_target(L, out):
    """parameters of Linear(64, 48) → ReLU → (L − 1) × [Linear(48, 48) → ReLU] → Linear(48, out)"""
    return 64 * 48 + 48 + (L - 1) * (48 * 48 + 48) + 48 * out + out


class Lin(nn.Module):
    """plain linear, weight N(0, scale²/fan_in), bias 0"""
    def __init__(s, i, o, scale=1.0):
        super().__init__(); s.v = nn.Parameter(torch.randn(o, i) * scale / i ** 0.5); s.b = nn.Parameter(torch.zeros(o))
    def forward(s, x): return x @ s.v.T + s.b


class SwiGLUBlock(nn.Module):
    def __init__(s, d, h, L):
        super().__init__(); s.ln = nn.LayerNorm(d); s.w1 = Lin(d, h); s.w3 = Lin(d, h); s.w2 = Lin(h, d, (2 * L) ** -0.5)
    def forward(s, z):
        u = s.ln(z); return z + s.w2(F.silu(s.w1(u)) * s.w3(u))


class SwiGLUNet(nn.Module):
    """z = inp(x); z ← z + W2(silu(W1 LN(z)) ⊙ W3 LN(z)) per block; out(LN(z)). Hidden 8d/3, W2 scaled by 1/√(2L)."""
    def __init__(s, d_in, d, L, d_out):
        super().__init__(); h = round(8 * d / 3)
        s.inp = Lin(d_in, d); s.blocks = nn.ModuleList([SwiGLUBlock(d, h, L) for _ in range(L)])
        s.lnf = nn.LayerNorm(d); s.out = Lin(d, d_out)
    def forward(s, x):
        z = s.inp(x)
        for b in s.blocks: z = b(z)
        return s.out(s.lnf(z))


def make(name, d, L, out):
    if name == 'swiglu': return SwiGLUNet(64, d, L, out)
    curve, reading, reference = MIRROR[name]
    return MirrorSplineNet(64, d, L, out, curve=curve, reading=reading, reference=reference)


def count_of(name, d, L, out):
    """parameter count without building the net (equal to count(make(name, d, L, out)); checked in tests)"""
    if name == 'swiglu':
        h = round(8 * d / 3)
        return 64 * d + d + L * (2 * d + 2 * (d * h + h) + h * d + d) + 2 * d + d * out + out
    r = 7 if MIRROR[name][1] == 'bspline' else 4
    return 64 * d + d + L * (r * d * d + d) + r * d * out + out + L + 1


def width(name, L, out):
    target = relu_target(L, out)
    return min(range(2, 200), key=lambda d: abs(count_of(name, d, L, out) - target))
