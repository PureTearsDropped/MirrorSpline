# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""The pieces: the place map of the mirrored line, the readings of a place, and a linear layer with weights in (−1, 1).

The mirrored line. A real amount z is read on four half-open pieces glued at 0 and mirrored at ±1:
    (−∞, −1]   (−1, 0]   [0, 1)   [1, ∞)        amount
    (−2, −1]   (−1, 0]   [0, 1)   [1, 2)        place y = V(z)
Each piece is a copy of [0, 1); 0 (no amount) is shared by the two middle pieces, and ±1 is the seam between the
inner and the outer piece of each sign. V is odd, increasing, fixes 0 and ±1, and tends to ±2.

Curves V (all odd; `CURVES`):
    'one'    V(z) = 2z / √(z² + 3)                one curve over all four pieces; slope 2/√3 at 0, 3/4 at the seam,
                                                  falling all the way; C^∞. The default.
    'tanh'   z inside, sign(z)·(1 + tanh(|z| − 1)) outside;   C² at the seams.
    'recip'  z inside, sign(z)·(2 − 1/|z|) outside (the exact reciprocal mirror); C¹ at the seams.

Readings of a place y ∈ (−2, 2) (`READINGS`):
    'bspline'  the 7 uniform cubic B-splines with knots at the integers (centres −3 … 3): inside (−2, 2) the knots are
               exactly the seams −1, 0, 1, so any weighted sum of them is a cubic on each piece and C² across the seams,
               whatever the weights. 7 numbers per coordinate. The default.
    'pieces'   per sign, the inner part min(|y|, 1) and the outer part max(|y| − 1, 0): CReLU (relu(y), relu(−y))
               split once more at the seam ±1. 4 numbers per coordinate, piecewise linear (kinks at −1, 0, 1).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

CURVES = ('one', 'tanh', 'recip')
READINGS = {'bspline': 7, 'pieces': 4}
_CENTRES = torch.arange(-3.0, 4.0)


def place(z, curve='one'):
    """V(z): amount → place in (−2, 2) on the mirrored line (seams at ±1)."""
    if curve == 'one':
        return 2 * z / torch.sqrt(z * z + 3)
    a = z.abs(); k = (a >= 1).to(z.dtype)
    if curve == 'tanh':
        return (1 - k) * z + k * torch.sign(z) * (1 + torch.tanh(k * (a - 1)))
    if curve == 'recip':
        return (1 - k) * z + k * torch.sign(z) * (2 - 1 / (a + (1 - k)))
    raise ValueError(f'curve must be one of {CURVES}')


def read_bspline(y):
    """7 cubic B-splines per coordinate: (..., d) → (..., 7d)."""
    u = (y[..., None] - _CENTRES.to(y)).abs()
    b = torch.where(u < 1, (4 - 6 * u ** 2 + 3 * u ** 3) / 6, torch.where(u < 2, (2 - u) ** 3 / 6, torch.zeros_like(u)))
    return b.flatten(-2)


def read_pieces(y):
    """4 pieces per coordinate (inner/outer for each sign): (..., d) → (..., 4d), blocks in the order
    [inner+, outer+, inner−, outer−]."""
    out = []
    for m in (F.relu(y), F.relu(-y)):
        out += [m.clamp(max=1), F.relu(m - 1)]
    return torch.cat(out, -1)


def read(y, reading='bspline'):
    if reading == 'bspline': return read_bspline(y)
    if reading == 'pieces': return read_pieces(y)
    raise ValueError(f'reading must be one of {tuple(READINGS)}')


class BoundedLinear(nn.Module):
    """x ↦ x Wᵀ + b with W = v / (1 + |v|) ∈ (−1, 1) (softsign of a free v). Initialised so that W ≈ N(0, 1/fan_in)."""
    def __init__(s, i, o):
        super().__init__(); w0 = torch.randn(o, i) / i ** 0.5
        s.v = nn.Parameter(w0 / (1 - w0.abs()).clamp_min(1e-3)); s.b = nn.Parameter(torch.zeros(o))
    def weight(s): return s.v / (1 + s.v.abs())
    def forward(s, x): return x @ s.weight().T + s.b
