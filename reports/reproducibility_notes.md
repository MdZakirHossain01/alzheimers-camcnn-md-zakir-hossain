# Reproducibility notes

This repository is a **reimplementation**. It is not the code that produced the paper's numbers
and it does not claim exact reproduction.

## What the paper states

Four classes; 33,984 images (9,600 / 8,960 / 8,960 / 6,464) at 128x128; shift, shear, rotation,
zoom, rescale and flip augmentation; two CNN streams with 1x1 convolutions; spatial confusion
attention; spatial mask, cross-network similarity and rank losses; an "entropy addition"; softmax;
K-fold cross-validation; VGG16, VGG19, ResNet and CNN+Attention baselines.

## What the paper does not state

| Item | Choice made here |
|---|---|
| Dataset URL | Kaggle `uraninjo/augmented-alzheimer-mri-dataset`. Identified because its augmented folder matches all four class counts exactly. The authors have not confirmed it. |
| CNN1, CNN2 | VGG16, ResNet-34 (ImageNet) |
| ResNet variant | ResNet-50 |
| Embedding width | 256 |
| K | 5 |
| Optimiser, rate, batch, epochs | AdamW, 1e-4, 32, up to 30 with early stopping (8 for protocol B) |
| Split ratios | Protocol A: blocks, 3/1/1 folds per class. Protocol B: images, 80/10/10 |
| b_low, b_high | 0.25, 0.60 |
| m_cns, m_r | 1.0, 0.05 |
| Loss weights | mask 1.0, similarity 0.1, rank 0.1, stream cross-entropy 0.5 |
| Mixed precision | on (the specification's default is off; turned on for a 6 GB GPU) |
| Definition of sensitivity and specificity | one-vs-rest, unweighted mean over classes |

## Ambiguous or damaged equations

1. **Bounds.** The text prints `b_h <= b_l`. Implemented as `b_low <= b_high`, the only reading
   under which the loss can be zero.
2. **Cross-network similarity.** Printed as `l_cns = D_KL * m_cns`, then called a margin.
   Default (`paper_literal`) multiplies, as printed. `cns_mode: hinge` gives `max(KL - m, 0)`.
   The KL is one-directional, stream 1 against stream 2.
3. **Rank loss.** `max(m_r - y'_t + y_t, 0)` read as: the true-class probability of stream 2
   should exceed that of stream 1 by `m_r`.
4. **Entropy addition.** Named, never defined. Disabled by default. One ablation
   (`entropy_fusion`) weights the streams by `1 - normalised entropy`. This is an invention of
   this repository, not the authors' method.
5. **Stream predictions y and y'.** The figure shows one softmax. The losses need two, so each
   stream has its own linear head, trained with cross-entropy.
6. **Fusion.** The text describes summing the attended stream-1 features with the pooled stream-2
   features. Implemented that way. The figure is not detailed enough to settle it.

## Equations implemented

```
M      = max over channels of A
M_b    = sigmoid(W_s2 * tanh(W_s1 * M + b1) + b2)
S      = A * M_b
fused  = GAP(S) + GAP(A')
T      = sum(M_b)
L_sm   = (max(b_low*H*W - T, 0) + max(T - b_high*H*W, 0)) / (H*W)
L_cns  = m_cns * KL(y || y')
L_rank = max(m_r - y'_t + y_t, 0)
L      = CE(fused) + 0.5*(CE(y) + CE(y')) + L_sm + 0.1*L_cns + 0.1*L_rank
```

## Internal consistency of the published numbers

The printed confusion matrix (Fig. 6) is consistent with 480 test images per class. From it:

| Metric | From Fig. 6 | Printed in section V |
|---|---|---|
| Accuracy | 95.26 | 95.04 |
| Macro sensitivity | 95.26 | 95.86 |
| Macro specificity | 98.42 | 95.12 |

The original (non-augmented) images include only **64** Moderate Demented files. A row of 480
Moderate Demented test images therefore cannot come from original images alone, if the dataset
identification above is right. The authors should confirm how the test set was built.

## Limits of this reimplementation

- No patient identifiers. At a 32x32 thumbnail correlation of 0.99 the 6,400 originals form
  exactly 200 blocks of 32 images, none mixing classes (100, 70, 28 and 2 blocks per class).
  This looks like 200 subjects with 32 slices each. It is an inference, not metadata: one person
  with two scans would appear as two blocks and could still cross the split.
- **Moderate Demented has only 2 blocks.** One trains, one tests, none validates. No result for
  that class says anything about new patients.
- The augmented folder gives no link from a copy to its source image, so it cannot be split
  safely. Protocol B exists only to measure what that costs.
- One seed. Protocol A intervals resample blocks; protocol B intervals resample images and are
  far too narrow.
