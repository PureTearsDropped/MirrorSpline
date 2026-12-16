# MirrorSpline

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25266030.svg)](https://doi.org/10.5281/zenodo.25266030)

⚠️ 生成AI使用・要検証 / AI-assisted; verify.

[日本語は下にあります](#日本語)

A residual network whose stream is a plain amount, read at every block on the **mirrored line**: four half-open
pieces glued at 0 and mirrored at ±1, read by cubic B-splines whose knots are exactly the seams, with a reference
per block learnt from the steepest place. PyTorch.

```
amount z     (−∞, −1]   (−1, 0]   [0, 1)   [1, ∞)
place  y     (−2, −1]   (−1, 0]   [0, 1)   [1, 2)        y = V(z / c)
```

Each piece is a copy of [0, 1). 0 (no amount) is shared by the two middle pieces; ±1 is the seam between the inner
and the outer piece of each sign; c is the amount that sits on the seam.

## The net

```
z = inp(x)
for each block l:   y_l = V(s_l · z);   z ← z + W_l · read(y_l)
out(read(V(s_L · z)))
```

- **The stream is not squashed.** z stays an unbounded amount. Each block only *reads* it through the place map V.
- **The place map V** (`curve`). All three are odd and increasing, fix 0 and ±1, and tend to ±2:
  - `'one'` (default): V(z) = 2z / √(z² + 3). One curve over all four pieces. Its slope is 2/√3 at 0 and 3/4 at the
    seam, and falls all the way. C^∞.
  - `'tanh'`: z inside, sign(z)·(1 + tanh(|z| − 1)) outside. C².
  - `'recip'`: z inside, sign(z)·(2 − 1/|z|) outside (the exact reciprocal mirror). C¹.
- **The reading of a place** (`reading`):
  - `'bspline'` (default): the 7 uniform cubic B-splines with knots at the integers. Inside (−2, 2) the knots are
    the seams −1, 0, 1, so every weighted sum is a cubic on each piece and C² across the seams, whatever the
    weights. This gives 7 numbers per coordinate.
  - `'pieces'`: per sign, the inner part min(|y|, 1) and the outer part max(|y| − 1, 0). This is CReLU
    (relu(y), relu(−y)) split once more at the seam ±1: 4 numbers per coordinate, piecewise linear. The B-spline
    reading is the smooth version of these four pieces.
- **The reference** (`reference`):
  - `'s0'` (default): s_l = 1/c_l is learnt, starting at **s = 0**. At the start every coordinate sits at the
    place 0, where the curve is steepest, and learning brings the seams in from infinity. s is a free real (a
    negative s only mirrors the sign). The gradient on s at 0 is not 0: it first reaches the last block, then the
    others.
  - `'c1'`: c_l = e^θ_l is learnt from c = 1.
  - `'fixed'`: c = 1, not learnt.
- **Weights** (`weights`): `'bounded'` (default) gives weights in (−1, 1), W = v/(1 + |v|). `'plain'` uses
  `nn.Linear`.
- **Bags** (sets of items) are read by reaching (`reach_logit`). Each item gives evidence softplus(z_i) ≥ 0, and the
  bag is decided once the largest evidence reaches 1. For ∃ the side reached is "true"; for ∀ it is "false" (one
  counterexample is enough).
- **Continuous values with a tolerance** (`tolerance_loss`, `interval`). The net gives two outputs, lo ("y is at
  least lo") and hi ("y is at most hi"). Each side is right inside a band of width ε on its own side of y
  (y − ε ≤ lo ≤ y, y ≤ hi ≤ y + ε), and gets no gradient there. ε is one number or one value per example. The two
  sides are separate outputs, so they can contradict each other (lo > hi); `interval` returns that as "undecided".
  This form is not evaluated in the experiments below.

```python
import torch
from mirrorspline import MirrorSplineNet, reach_logit

net = MirrorSplineNet(d_in=64, d=18, L=16, d_out=1)       # curve='one', reading='bspline', reference='s0'
X = torch.rand(32, 100, 64)                                # 32 bags of 100 items
logit = reach_logit(net(X).squeeze(-1))                    # ∃: > 0 means some item reached
places = []; net(X[0], places)                             # the place y of every block, if you want to look
print(net.references())                                    # the learnt c_l = 1/|s_l| (∞ before training)
```

```python
from mirrorspline import MirrorSplineNet, interval, tolerance_loss

net = MirrorSplineNet(d_in=10, d=16, L=4, d_out=2)          # out[..., 0] = lo, out[..., 1] = hi
x, y = torch.randn(64, 10), torch.randn(64)
loss = tolerance_loss(net(x), y, eps=0.3)                  # eps: a number, or a tensor like y (per-example tolerance)
lo, hi, mid, decided = interval(net(x))                    # decided is False where lo > hi
```

Floating point: far amounts round to the ends ±2. With `'tanh'` this happens from |z/c| ≈ 20 in float64 and ≈ 10
in float32; with `'one'` from about 10⁸ in float64 and 5·10³ in float32. The B-spline reading is still defined there.

Tests: `python tests/test_mirrorspline.py` (needs only torch).

## Experiments

`experiments/` holds the tasks, the nets compared and the training script. The per-seed results reported below are
in `experiments/results.json`.

```
python experiments/train.py exists mirrorspline 16 0 1 2 3 4 5 6 7 --device cuda    # writes experiments/runs/
python experiments/summarize.py            # tables from results.json;  add "runs" for your own runs
python experiments/summarize.py --lengths  # bags at every test length
```

The data (needs scikit-learn) are the sklearn digits (8×8, 1,797 images). 70% of the images are for training and
30% for testing, with a fixed split; test bags use only test images.

- **cls**: 10 classes.
- **exists**: a bag is true if it holds a 7.
- **forall**: a bag is true if every image is even.

Half of the bags get 1 or 2 hit images. Training bags hold 5–20 images; test bags hold 20, 50, 100, 200 and 500
(lengths never seen in training).

All nets are trained the same way: Adam at learning rate 2·10⁻³, 3000 steps of 64. Each net has the parameter count
of a ReLU MLP of width 48 at the same depth L (4, 8, 16 or 32): the stream width d (16–24) is chosen to come
closest. The seeds are 0–7.

The nets:

| name | curve | reading | reference |
|---|---|---|---|
| `mirrorspline` (default) | one | bspline | s0 |
| `mirrorspline-c1` | one | bspline | c1 |
| `mirrorspline-tanh` | tanh | bspline | s0 |
| `mirrorspline-tanh-c1` | tanh | bspline | c1 |
| `pieces-recip-fixed` | recip | pieces | fixed |
| `swiglu` | an ordinary pre-LayerNorm residual SwiGLU stack: z ← z + W2(silu(W1·LN z) ⊙ W3·LN z), final LN, plain weights, hidden 8d/3, W2 scaled by 1/√(2L) | | |

`swiglu` was also run at learning rates 5·10⁻⁴, 10⁻³, 5·10⁻³ and 10⁻².

### Results

Mean / worst over 8 seeds, test accuracy in %. Bags are scored at length 500.

**cls**

| net | L = 4 | L = 8 | L = 16 | L = 32 |
|---|---|---|---|---|
| `mirrorspline` | 96.7/95.6 | 96.2/95.6 | 96.5/95.7 | 96.5/95.6 |
| `mirrorspline-c1` | 96.7/96.1 | 96.5/95.7 | 97.0/95.9 | 96.9/95.4 |
| `mirrorspline-tanh` | 97.1/96.1 | 96.3/95.4 | 96.6/95.9 | 96.0/95.4 |
| `mirrorspline-tanh-c1` | 96.9/95.7 | 97.0/96.5 | 96.4/94.3 | 97.0/96.5 |
| `pieces-recip-fixed` | 97.4/97.0 | 97.1/96.1 | 97.2/96.3 | 97.3/96.3 |
| `swiglu` | 97.2/96.1 | 97.1/96.3 | 96.9/95.9 | 97.0/95.6 |
| `swiglu` (lr 5·10⁻⁴) | 95.9/94.1 | 95.0/92.6 | 95.4/93.9 | 94.9/93.0 |
| `swiglu` (lr 10⁻³) | 96.2/95.2 | 96.3/95.4 | 96.5/95.6 | 96.4/95.2 |
| `swiglu` (lr 5·10⁻³) | 97.7/97.2 | 97.4/95.9 | 97.5/96.9 | 97.2/96.7 |
| `swiglu` (lr 10⁻²) | 97.3/96.7 | 97.5/96.1 | 97.1/96.7 | 97.2/96.7 |

**exists** (length 500)

| net | L = 4 | L = 8 | L = 16 | L = 32 |
|---|---|---|---|---|
| `mirrorspline` | 98.2/97.2 | 98.2/97.5 | 98.4/97.5 | 98.5/97.3 |
| `mirrorspline-c1` | 98.6/97.5 | 99.1/98.7 | 94.9/67.8 | 83.9/67.5 |
| `mirrorspline-tanh` | 98.0/96.7 | 98.1/97.3 | 90.3/65.5 | 98.2/96.7 |
| `mirrorspline-tanh-c1` | 98.7/98.2 | 98.9/98.0 | 89.3/52.5 | 82.8/61.5 |
| `pieces-recip-fixed` | 98.6/97.3 | 98.7/97.5 | 94.3/63.7 | 80.9/57.8 |
| `swiglu` | 86.4/63.8 | 85.9/63.8 | 85.5/57.7 | 80.7/52.7 |
| `swiglu` (lr 5·10⁻⁴) | 76.3/57.5 | 75.9/52.8 | 75.5/54.2 | 69.4/54.3 |
| `swiglu` (lr 10⁻³) | 76.4/57.3 | 80.9/56.7 | 68.8/52.2 | 74.0/52.8 |
| `swiglu` (lr 5·10⁻³) | 90.4/61.7 | 89.0/53.5 | 88.8/50.7 | 86.3/61.5 |
| `swiglu` (lr 10⁻²) | 98.9/98.5 | 84.1/54.3 | 90.2/65.2 | 90.1/61.5 |

**forall** (length 500)

| net | L = 4 | L = 8 | L = 16 | L = 32 |
|---|---|---|---|---|
| `mirrorspline` | 49.5/45.5 | 49.5/45.5 | 49.8/45.5 | 55.5/45.5 |
| `mirrorspline-c1` | 64.1/45.7 | 58.6/49.8 | 62.9/45.5 | 49.6/45.5 |
| `mirrorspline-tanh` | 49.5/45.5 | 55.5/45.8 | 50.5/45.5 | 50.4/45.5 |
| `mirrorspline-tanh-c1` | 63.5/45.7 | 52.2/46.2 | 53.5/45.5 | 49.5/45.5 |
| `pieces-recip-fixed` | 75.8/46.5 | 69.1/45.5 | 56.8/45.7 | 49.5/45.5 |
| `swiglu` | 49.9/45.5 | 49.5/45.5 | 50.7/45.5 | 55.2/45.5 |
| `swiglu` (lr 5·10⁻⁴) | 49.7/45.5 | 50.5/45.5 | 49.5/45.5 | 49.5/45.5 |
| `swiglu` (lr 10⁻³) | 50.6/45.5 | 49.6/45.5 | 49.5/45.5 | 49.5/45.5 |
| `swiglu` (lr 5·10⁻³) | 49.9/45.5 | 50.3/45.5 | 50.4/46.8 | 49.5/45.5 |
| `swiglu` (lr 10⁻²) | 50.7/45.5 | 49.5/45.5 | 49.6/45.5 | 50.7/46.8 |

∃ at every test length, at depths 4 and 32:

| net | L | length 20 | length 50 | length 100 | length 200 | length 500 |
|---|---|---|---|---|---|---|
| `mirrorspline` | 4 | 98.4/97.3 | 98.3/97.7 | 98.1/96.5 | 97.8/96.0 | 98.2/97.2 |
| `pieces-recip-fixed` | 4 | 99.0/98.2 | 98.9/98.3 | 98.6/97.5 | 98.8/97.8 | 98.6/97.3 |
| `swiglu` | 4 | 98.1/96.0 | 97.0/92.8 | 94.9/88.7 | 92.0/79.8 | 86.4/63.8 |
| `swiglu` (lr 10⁻²) | 4 | 99.2/97.8 | 99.1/97.7 | 98.9/98.0 | 98.9/98.3 | 98.9/98.5 |
| `mirrorspline` | 32 | 98.8/98.2 | 98.7/98.2 | 98.5/97.8 | 98.4/97.8 | 98.5/97.3 |
| `pieces-recip-fixed` | 32 | 97.8/94.5 | 95.9/89.7 | 93.2/80.8 | 89.1/72.2 | 80.9/57.8 |
| `swiglu` | 32 | 97.4/94.3 | 95.0/86.2 | 92.4/77.5 | 87.9/62.8 | 80.7/52.7 |
| `swiglu` (lr 10⁻²) | 32 | 98.1/95.0 | 97.2/92.5 | 95.5/86.3 | 94.5/81.3 | 90.1/61.5 |

### What these results show, and what they do not

- **∃ (length 500).** `mirrorspline` keeps every seed of 8 at or above 97% at all four depths (4, 8, 16, 32).
  The other nets keep every seed above 96.5% at depths 4 and 8 (the SwiGLU stack only at depth 4, and only at
  learning rate 10⁻²). At
  depth 16 or 32 each of them has one or more seeds of 8 at 50–68%. This includes the tanh curve with s = 0 at
  depth 16, and SwiGLU at every learning rate tried.
- **Where the difference is.** At the training lengths (length 20) all nets score 97–99% mean. The difference is in
  extrapolating to longer bags at larger depth.
- **Seeds matter.** The same piecewise net, drawn with other random numbers (an earlier run), lost one seed of 8 at
  depth 8 where the run reported here lost none. Eight seeds are few for statements about one failing seed.
- **Classification.** `mirrorspline` scores 96.2–96.7% mean. That is 0.4–0.9 points below `pieces-recip-fixed` and
  `swiglu`, and 0.7–1.2 points below `swiglu` at its best learning rate (5·10⁻³, 97.2–97.7%).
- **∀.** No net here solves it: every net has some seed at chance.
- **How far this goes.**
  - Only one data set and one kind of task (small bags of 8×8 digits) were tried. The nets are small: 10–80
    thousand parameters, stream width 16–24.
  - The mirrored nets were chosen among about twenty variants by looking at these same tasks and seeds.
  - The SwiGLU stack was tuned only in its learning rate. Its best was at the end of the range tried (10⁻²), so a
    larger one might do better. There was no warm-up, no weight decay and no other readout. The learning rate of the
    mirrored nets was not tuned either.
  - The reaching readout of the bags was made for this line of work. It may not be the best readout for the SwiGLU
    stack.
  - That ordinary nets fail to extrapolate to longer inputs is well known.
- **How the numbers were made.**
  - Most per-seed results were produced by a runner that stacks the 8 seeds into one GPU call (`torch.func.vmap`).
    On the nets checked, it gives the same accuracy per seed as `experiments/train.py`.
  - The `pieces-recip-fixed` results are from `experiments/train.py` itself.
  - `runner` in `results.json` says which runner made each result.

## Nearby work

- **CReLU** (Shang et al., 2016): keeps relu(x) and relu(−x). The `'pieces'` reading splits each of those once more
  at ±1.
- **Learnt piecewise-linear and spline activations**: Maxout (Goodfellow et al., 2013); adaptive piecewise linear
  units (Agostinelli et al., 2015); deep spline networks (Bohra et al., 2020).
- **KAN** (Liu et al., 2024): B-splines on every edge. Here the splines are read per coordinate and mixed by one
  matrix per block, with knots fixed at the seams.
- **Starting a residual branch at a special point**: ReZero (Bachlechner et al., 2020), SkipInit and Fixup.
  Starting s at 0 is in this family, though here the branch reads the place 0, not zero.
- **Data-dependent initialisation** (LSUV, Mishkin & Matas, 2016): another way to set c; not used here.
- **Reading a bag by its largest item**: max pooling in multiple-instance learning (e.g. Ilse et al., 2018).
- **Length generalisation** (e.g. Anil et al., 2022).
- **Tolerance and bounds for continuous values**: the ε-insensitive loss of support-vector regression (Vapnik, 1995);
  a lower and an upper bound from separate outputs, as in quantile regression with two quantiles (Koenker & Bassett,
  1978).
- **Related repositories by the same author**:
  - [range-maps](https://github.com/PureTearsDropped/range-maps) (the half-open types and maps)
  - [typed-reach-nn](https://github.com/PureTearsDropped/typed-reach-nn) (outputs that are certain once they reach)

## Citation

Version 1.1.0: DOI [10.5281/zenodo.25266030](https://doi.org/10.5281/zenodo.25266030). Version 1.0.0: DOI
[10.5281/zenodo.25238613](https://doi.org/10.5281/zenodo.25238613). See also `CITATION.cff`.

## License

0BSD.

---

## 日本語

流れを元の量のまま持ち、各層でそれを **鏡写しの数直線** で読む残差網です。鏡写しの数直線とは、半開の区間 4 枚を 0 で張り合わせ、±1 で鏡写しにしたものです。読みには、継ぎ目にちょうど節点を置いた 3 次 B スプラインを使います。各層の基準は、傾きが最大のところから学びます。PyTorch で書いています。

```
量   z     (−∞, −1]   (−1, 0]   [0, 1)   [1, ∞)
位置 y     (−2, −1]   (−1, 0]   [0, 1)   [1, 2)        y = V(z / c)
```

各区間は [0, 1) の写しです。0（量なし）は真ん中の 2 枚が共有します。±1 は、各符号の内側と外側の継ぎ目です。c は、継ぎ目に来る量です。

### 網

```
z = inp(x)
各層 l:   y_l = V(s_l · z);   z ← z + W_l · read(y_l)
out(read(V(s_L · z)))
```

- **流れは押し込めません。** z は有界でない量のままで、各層は写し V を通して読むだけです。
- **写し V**（`curve`）。どれも奇関数で増加し、0 と ±1 を動かさず、±2 に近づきます。
  - `'one'`（既定）：V(z) = 2z/√(z² + 3)。4 枚を 1 本の曲線で通します。傾きは 0 で 2/√3、継ぎ目で 3/4 で、ずっと下がり続けます。何回でも微分できます。
  - `'tanh'`：内側は z、外側は sign(z)·(1 + tanh(|z| − 1))。2 回微分できます。
  - `'recip'`：内側は z、外側は sign(z)·(2 − 1/|z|)（ちょうど逆数の鏡写し）。1 回微分できます。
- **読み**（`reading`）
  - `'bspline'`（既定）：整数に節点を置いた 3 次 B スプライン 7 本です。(−2, 2) の中では節点が継ぎ目 −1, 0, 1 と一致するので、どんな重みで足しても、各区間で 3 次式になり、継ぎ目で 2 回微分までつながります。1 座標あたり 7 個の数になります。
  - `'pieces'`：符号ごとに、内側 min(|y|, 1) と外側 max(|y| − 1, 0) を出します。CReLU（relu(y), relu(−y)）を継ぎ目 ±1 でもう一度分けた形で、1 座標あたり 4 個の数になり、区分線形です。B スプラインの読みは、この 4 片をなめらかにした版です。
- **基準**（`reference`）
  - `'s0'`（既定）：s_l = 1/c_l を学びます。始めは **s = 0** です。最初は全部の座標が、曲線の傾きが最大になる位置 0 にあり、学習で継ぎ目が無限遠から近づいてきます。s は符号つきの実数です（負の s は符号を鏡写しにするだけです）。s = 0 での勾配は 0 になりません。最初は最後の層に届き、そのあと他の層へ広がります。
  - `'c1'`：c_l = e^θ_l を c = 1 から学びます。
  - `'fixed'`：c = 1 のまま学びません。
- **重み**（`weights`）：`'bounded'`（既定）は (−1, 1) の重み W = v/(1 + |v|) です。`'plain'` は `nn.Linear` です。
- **袋の読み**（`reach_logit`）：各要素の根拠 softplus(z_i) ≥ 0 の最大が 1 に届いたら確定します。∃ では届く側が「真」、∀ では「偽」（反例 1 つで足りる）です。
- **許容誤差つきの連続値**（`tolerance_loss`、`interval`）：網は 2 つの値 lo（「y は lo 以上」）と hi（「y は hi 以下」）を出します。それぞれ自分の側の幅 ε の中（y − ε ≤ lo ≤ y、y ≤ hi ≤ y + ε）なら正解で、そこでは勾配が 0 です。ε は 1 つの数でも、例ごとの値でもかまいません。2 つは別の出力なので矛盾（lo > hi）もありえます。`interval` はそれを「決まらない」として返します。この形は下の実験では評価していません。

浮動小数では、遠い量は端の ±2 に丸まります。`'tanh'` では float64 で |z/c| が 20 くらい、float32 で 10 くらいから、`'one'` では float64 で 10⁸ くらい、float32 で 5·10³ くらいからです。そこでも B スプラインの読みは定義されています。

### 実験

課題・比べた網・学習の台本は `experiments/` にあります。下の表の、シードごとの結果は `experiments/results.json` に入っています。

- **課題**：sklearn の手書き数字（8×8、1,797 枚）です。画像の 70% を訓練用、30% を試験用に固定して分け、試験の袋には試験用の画像だけを使います。
  - 分類：10 クラス
  - ∃：袋に 7 があれば真
  - ∀：袋が全部偶数なら真

  半分の袋に、該当する画像を 1〜2 枚入れます。訓練の袋は 5〜20 枚、試験の袋は 20・50・100・200・500 枚です（訓練で見ない長さ）。
- **学習条件**：どの網も同じで、Adam の学習率 2·10⁻³、64 個ずつ 3000 ステップです。
- **網の大きさ**：パラメータ数を、同じ深さ L（4・8・16・32）で幅 48 の ReLU MLP にそろえました。流れの幅 d（16〜24）は、一番近くなるものを選んでいます。
- **シード**：0〜7 です。
- **比べた網**：英語の部分の表のとおりです。`swiglu` は、普通の pre-LN 残差 SwiGLU です。学習率 5·10⁻⁴・10⁻³・5·10⁻³・10⁻² でも回しました。

### 言えること・言えないこと

- **∃（長さ 500）**
  - `mirrorspline` は、4 つの深さ（4・8・16・32）すべてで、8 シード全部が 97% 以上でした。
  - ほかの網も、4 層と 8 層では全部のシードが 96.5% を超えます（SwiGLU は 4 層だけ、しかも学習率 10⁻² のときだけ）。
  - 16 層か 32 層になると、ほかの網はどれも、8 シードのうち 1 本以上が 50〜68% に落ちます。16 層での tanh の曲線（s = 0 から）も、試したどの学習率の SwiGLU も含みます。
- **差の出どころ**：訓練と同じ長さ（長さ 20）では、どの網も平均 97〜99% です。差が出るのは、深い網で長い袋へ外挿するときです。
- **シードの影響が大きいこと**：同じ区分線形の網を別の乱数で回した以前の実験では、8 層で 1 シードが落ちていました。ここに載せた実験では、1 本も落ちていません。「1 シードが落ちる」という話をするには、8 シードは少ないです。
- **分類**：`mirrorspline` は平均 96.2〜96.7% です。`pieces-recip-fixed` と `swiglu` より 0.4〜0.9 ポイント下で、一番良い学習率（5·10⁻³）の `swiglu`（97.2〜97.7%）より 0.7〜1.2 ポイント下です。
- **∀**：ここではどの網も解けていません。どの網にも、偶然の水準に落ちるシードがあります。
- **どこまで言えるか**
  - データは 1 種類、課題は 1 系統（8×8 の手書き数字の小さな袋）だけです。網も小さく、パラメータは 1〜8 万、流れの幅は 16〜24 です。
  - 鏡写しの網は、同じ課題・同じシードを見ながら、20 種類ほどの中から選びました。
  - SwiGLU は学習率だけを振りました。一番良かったのは振った範囲の端（10⁻²）なので、もっと大きい学習率なら良くなるかもしれません。ウォームアップ、weight decay、別の読み方は試していません。鏡写しの網の学習率も振っていません。
  - 袋の「届く」読み方は、この研究のために作ったものです。SwiGLU にとって一番良い読み方とは限りません。
  - 普通の網が長い入力への外挿に弱いことは、よく知られています。
- **数字の作り方**
  - シードごとの結果の多くは、8 シードを 1 回の GPU 呼び出しにまとめる実行器（`torch.func.vmap`）で作りました。確かめた網では、`experiments/train.py` とシードごとに同じ精度が出ています。
  - `pieces-recip-fixed` の結果は、`experiments/train.py` そのもので作りました。
  - どちらで作った結果かは、`results.json` の `runner` に書いてあります。

近い先行研究は、英語の部分の「Nearby work」に並べました。

引用するときは、使った版の DOI（1.1.0：[10.5281/zenodo.25266030](https://doi.org/10.5281/zenodo.25266030)、1.0.0：[10.5281/zenodo.25238613](https://doi.org/10.5281/zenodo.25238613)。`CITATION.cff` も参照）を使ってください。ライセンスは 0BSD です。
