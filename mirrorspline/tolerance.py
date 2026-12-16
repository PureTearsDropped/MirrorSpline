# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Learning a continuous value with a tolerance: the net answers with a pair (lo, hi), "y is at least lo" and "y is at
most hi", given by two separate outputs.  Each side is right inside a band of width ε on its own side of y:

    lo is right for  y − ε ≤ lo ≤ y        loss  relu(lo − y)² + relu(y − ε − lo)²
    hi is right for  y ≤ hi ≤ y + ε        loss  relu(y − hi)² + relu(hi − y − ε)²

so there is no gradient once both sides are within the tolerance.  ε is a number or one value per example (for
example the measurement error of each target).  This is the ε-insensitive loss of support-vector regression
(Vapnik 1995) split into a lower and an upper side; asking for a lower and an upper bound from separate outputs is
also what quantile regression with two quantiles does (Koenker and Bassett 1978).

The two sides are not tied, so they can contradict each other (lo > hi).  `interval` keeps that as an answer:
a contradiction means "undecided", not a value.
"""
import torch
import torch.nn.functional as F


def tolerance_loss(out, y, eps, reduction='mean'):
    """out: (..., 2) with out[..., 0] = lo and out[..., 1] = hi; y: (...) targets; eps: number or (...) tolerances ≥ 0."""
    lo, hi = out[..., 0], out[..., 1]
    eps = torch.as_tensor(eps, dtype=y.dtype, device=y.device)
    loss = F.relu(lo - y) ** 2 + F.relu(y - eps - lo) ** 2 + F.relu(y - hi) ** 2 + F.relu(hi - y - eps) ** 2
    if reduction == 'mean': return loss.mean()
    if reduction == 'sum': return loss.sum()
    return loss


def interval(out):
    """Returns lo, hi, mid = (lo + hi)/2 and decided = (lo ≤ hi); where not decided the pair contradicts itself."""
    lo, hi = out[..., 0], out[..., 1]
    return lo, hi, (lo + hi) / 2, lo <= hi
