# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Reading a bag (a set of items) by reaching: each item gives evidence e_i = softplus(z_i) ≥ 0, the bag is decided
by u = max_i e_i, and the side that is reached is certain once u reaches 1:  logit = κ (u − 1).

Which side reaches follows the quantifier:
    ∃ x. P(x)   reaching means true   (one item with P is enough)
    ∀ x. P(x)   reaching means false  (one item without P is enough): train with target 1 − y, read as not reached.
The same readout as typed-reach-nn (the reaching output) and as max pooling in multiple-instance learning.
"""
import torch
import torch.nn.functional as F

KAPPA = 5.0


def reach_logit(z, mask=None, kappa=KAPPA):
    """z: (..., items) item outputs; mask: (..., items) bool, False for padding. Returns the logit of 'reached'."""
    e = F.softplus(z)
    if mask is not None: e = e.masked_fill(~mask, -1.0)
    return kappa * (e.max(-1).values - 1)
