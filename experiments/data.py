# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Tasks on the sklearn digits (8×8, 1,797 images; 70 % of the images for training, 30 % for testing, fixed split; test
bags use only test images).
    cls      10 classes.
    exists   a bag is true if it holds a 7.
    forall   a bag is true if every image is even.
Bags: half of the bags get 1 or 2 hit images (a 7, or an odd digit) put in at random places; training bags hold 5 … 20
images, test bags 20, 50, 100, 200 and 500 (lengths never seen in training)."""
import numpy as np
import torch
from sklearn.datasets import load_digits

TEST_LEN = [20, 50, 100, 200, 500]
NTEST = 600
_D = load_digits()
X_all = torch.tensor(_D.data / 16.0, dtype=torch.float32)
Y_all = _D.target
_perm = np.random.default_rng(12345).permutation(len(Y_all)); _cut = int(0.7 * len(_perm))
SPLIT = {'train': _perm[:_cut], 'test': _perm[_cut:]}


def pools(split, task):
    idx = SPLIT[split]; y = Y_all[idx]
    if task == 'exists': return idx[y != 7], idx[y == 7]
    return idx[y % 2 == 0], idx[y % 2 == 1]


def bags(rng, n, T, split, task):
    """n bags of T images: (images (n, T, 64), label (n,), has-hit (n,))."""
    base, hit = pools(split, task)
    I = rng.choice(base, (n, T)); has = rng.random(n) < 0.5
    for i in np.where(has)[0]:
        k = rng.integers(1, 3); I[i, rng.choice(T, k, replace=False)] = rng.choice(hit, k)
    y = has if task == 'exists' else ~has
    return X_all[torch.tensor(I)], torch.tensor(y, dtype=torch.float32), torch.tensor(has)
