# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""mirrorspline: a residual stream of amounts read on the mirrored line (four half-open pieces glued at 0 and mirrored
at ±1) with cubic B-splines whose knots are the seams, and a learnt reference per block. See README.md."""
from .core import CURVES, READINGS, BoundedLinear, place, read, read_bspline, read_pieces
from .net import REFERENCES, MirrorSplineNet, region
from .reach import KAPPA, reach_logit
from .tolerance import interval, tolerance_loss

__version__ = '1.1.0'
__all__ = ['CURVES', 'READINGS', 'REFERENCES', 'BoundedLinear', 'MirrorSplineNet', 'KAPPA', 'place', 'read',
           'read_bspline', 'read_pieces', 'reach_logit', 'region', 'interval', 'tolerance_loss']
