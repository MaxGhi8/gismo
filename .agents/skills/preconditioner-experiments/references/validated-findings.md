# Bucket: validated findings

Load this bucket to compare a proposed result with the retained evidence. These
are historical baselines from `latex_experiments/neural_results/` on
2026-07-16, not constants. Re-read the cited CSV before quoting a number after
code, hardware, compiler, or protocol changes.

## Evidence sources

- `adaptive_spectral_20260716/benchmark.csv`: 63 cases and 189 three-method
  rows, with no manifest failures.
- `discretization_transfer_20260716/`: projector and fine-grid retraining.
- `geometry_transfer_20260716/`: Yeti-only, diverse, and teapot-specialized
  geometry comparisons.
- `main.tex`, numerical neural-preconditioner section: definitions, tables,
  figures, and limitations tied to those bundles.

## Established lessons

### Base Yeti and discretization

At Yeti `(p,r)=(2,2)`, the retained specialist neural model needs 17 PCG
iterations, scaled Dirichlet 14, and none 32. At `(2,3)`, the coarse projected
model needs 32 iterations, the fine model after 165 staged epochs 28, scaled
Dirichlet 16, and none 46. The epsilon-only complement needs 51 and is a
negative control: positivity alone does not control unresolved fine modes.

Interpretation: projection is an immediate no-retraining improvement; enough
fine-grid training eventually beats it; neither makes the vanilla fixed-shape
model discretization independent.

### Geometry data

The Yeti-only model catastrophically mismatches the teapot (over 100
iterations in the retained studies). Broad geometry data reduces the uncorrected
teapot result to 20 iterations; ordinary teapot fine-tuning stays at 20; active
spectral data reaches 19, matching scaled Dirichlet's count.

On the held-out split L-domain, diverse training removes the catastrophic
Yeti-only behavior but does not consistently beat no preconditioning. The
current evidence supports robustness from broader training, not universal
zero-shot geometry benefit.

### Active and global spectral improvement

On the 32-patch teapot (`Lambda=256`), active round 1 has 19 iterations and
about 1.384 ms solve time. A randomized rank-32 Ritz correction reaches 10
iterations at four power steps and 9 at six; the full-spectrum diagnostic
reaches 6 at rank 40 and 5 at rank 64. A zero-power randomized sketch can make
the result worse, so power count is a required ablation.

On refined Yeti `(2,3)` (`Lambda=768`), the fine model starts at 26 iterations.
A randomized rank-96 correction reaches 13--14, and the full-spectrum rank-256
diagnostic reaches 7. This shows the defect dimension grows with the interface;
fixed absolute rank is not a scalability result.

The same rank-32 exact correction cannot fully hide the Yeti-only teapot
mismatch: the corrected run still needs about 50 iterations. Broad local data
and an adaptive global space solve different failure modes.

## Claims that remain unsupported

- End-to-end speedup including dataset, training, model/setup, and correction
  construction.
- Scalable full-spectrum construction.
- A fully matrix-free randomized correction; `P_0^(1/2)` is still dense.
- Universal geometry transfer; only one family was completely held out.
- Coefficient robustness; the retained neural studies use coefficient one.
- Fixed-rank robustness as `Lambda` grows.

Use these gaps to choose high-value next experiments: multiple held-out
families, coefficient distributions, rank fractions, matrix-free square-root
actions, and amortized multi-right-hand-side timing.

## 2026-07-23 final hybrid study

These findings supersede the numerical values above only for the final method
and protocol. Re-read the cited bundles before quoting them.

### Evidence sources

- `latex_experiments/neural_results/dominance_20260723/final_robust_auto_30/`:
  16 Yeti/teapot degree, refinement, and patch-count cases; 30 solve repeats.
- `latex_experiments/neural_results/table_recovery_20260723/final_auto_cuda_50/`:
  three target-grid Yeti cases and six geometry-recovery cases; 50 solve
  repeats.
- `latex_experiments/neural_results/table_recovery_20260723/projection_reuse_final_50/`:
  no-retraining projection control; 50 solve repeats.
- All three bundles retain logs, convergence traces, setup fields, model and
  binary hashes, fair controls, and pass the strict bundle auditor.

### Frozen final method

The local neural matrix is calibrated in the four positive generalized
eigendirections with largest log-spectral error. The assembled correction
uses

`q=min(224,floor(Lambda/2),ceil(0.30 Lambda)+2)`,

a search dimension `min(floor(Lambda/2),q+192)`, Krylov depth 11, minimum
block width 4, and residual certificate 0.2. For `Lambda<=16`, the `auto`
method uses a deterministic dense Ritz analysis of the already materialized
interface operators; larger cases use the paired matrix-free block-Krylov
construction. No inverse of the IETI-DP operator is computed, and no more than
half of the interface is corrected. The identical correction is also applied
to the classical base as an attribution control.

### Target-grid and fixed-suite results

Direct target-grid Yeti specialists at `(2,3)`, `(3,2)`, and `(4,2)` need
respectively 9, 8, and 10 PCG iterations, versus 16, 15, and 16 for
unmodified scaled-Dirichlet IETI-DP. In the focused 50-repeat bundle,
solve-only means are 29.922 versus 49.488 ms, 5.444 versus 9.476 ms, and
8.456 versus 12.830 ms. The identical classical correction does not improve
these three cases.

Across the complete 16-case Yeti/teapot scalability suite, the neural method
has both fewer iterations and lower solve-only mean time than unmodified
IETI-DP in every case. Speedups range from 1.13 to 2.68. This is a
post-setup repeated-solve result: setup is recorded but excluded.

The no-retraining spline projector remains a negative control. At the same
three targets it gives 52.137 ms/16, 9.706 ms/15, and 17.068 ms/21, so it
does not support the performance claim.

### Whole-family teapot holdout

The final geometry model is trained on 214 non-teapot patch operators,
including four curved families (cylinder, quarter sphere, free-form surface,
and Scordelis roof), then deployment-fitted on that same declared training
set. Its ONNX SHA-256 is
`4602ff5a37bdd594af2e89f6f99e571c2c8efb684b20af4d6ecf2a520b5d97a4`.
The deployment loss is not a held-out estimate; the untouched teapot family
is the test.

On that teapot the final neural method needs 12 iterations and 0.979 ms,
versus 19 and 1.392 ms for unmodified IETI-DP. The classical base with the
identical correction is better still at 6 iterations and 0.518 ms. Therefore
the supported claim is transfer of the offline local model plus
test-operator-dependent online adaptation, not an operator-oblivious neural
preconditioner and not dominance over the strongest identically enriched
classical alternative.

### Remaining limitations

- No end-to-end or one-right-hand-side speedup claim: training and setup are
  excluded from solve-only time.
- The final rule was selected on the reported development suite, so these are
  fixed-suite results rather than a held-out hyperparameter test.
- Only the teapot is a complete held-out geometry family in the final
  recovery table.
- Constant-coefficient Poisson, serial CPU solve, and the declared
  degree/refinement range remain the tested scope.
- The same corrected classical base is often equal or better, especially on
  the teapot, so the learning-specific advantage is not universal.
