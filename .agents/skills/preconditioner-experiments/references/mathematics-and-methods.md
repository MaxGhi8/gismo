# Bucket: mathematics and methods

Load this bucket before altering the operator or claiming why an experiment
works.

## Objects and conventions

For patch `k`, let `S_k` be the exact local Schur complement on free skeleton
degrees of freedom and let `M_{theta,k}` be the learned symmetric positive
definite approximation to its action. The assembled IETI-DP dual operator is
`F`; the assembled base preconditioner is `P_0`; `Lambda` is the number of
Lagrange multipliers. PCG requires a fixed symmetric positive definite
preconditioner on the positive interface subspace.

The ONNX model accepts geometry tokens and a skeleton vector, and exports the
cacheable factors `u,Q,K_scaled,epsilon`. The C++ solver can materialize the
resulting local action once during setup. Preserve symmetry and positivity in
every transfer, blend, or correction.

## Discretization transfer

The native model has fixed capacities `(N_max,S_max)` and was trained at
`(p_c,r_c)`. A solve at `(p_f,r_f)` can exceed either capacity; this is a shape
failure, not evidence about approximation quality.

For a projector `R_k` from fine to coarse skeleton coordinates, use a
two-level form conceptually equivalent to

```text
M_f,k = R_k^T M_c,k R_k + C_f,k,
```

where `C_f,k` stabilizes directions unresolved by the coarse space. The code
provides nearest-neighbor and inverse-distance (`idw`) coordinate transfer.
The stiffness-Jacobi complement is the useful current default; an epsilon-only
complement can remain positive while providing no useful fine-mode control.
Read `latex_experiments/close_ref/iganet_prec.tex` and the implementation in
`examples/ieti_nn_example.cpp` before changing this construction.

Control projector neighbors, inverse-distance power, Jacobi scale, model
degree, and model refinement independently. Compare projection against both a
native fine-grid retraining and no preconditioner.

## Local spectral diagnosis and active probes

Canonical probe rows recover `S_k` column by column. Diagnose multiplicative
local error with

```text
S_k v_j = mu_j M_{theta,k} v_j.
```

Rank positive modes by `abs(log(mu_j))`; this penalizes reciprocal factors
symmetrically. Build normalized random mixtures of the worst modes, label their
exact actions with the reconstructed `S_k`, and mark them as probe family 3.
Use this only when canonical rows cover every active skeleton coordinate.

An improved average action loss with unchanged PCG iterations means the
sampled objective is not resolving the solver bottleneck. Tight local
generalized eigenvalues with a remaining PCG gap point to an assembled/global
defect rather than another missing local probe direction.

## Global low-rank correction

On the positive interface subspace define

```text
H = P_0^(1/2) F P_0^(1/2),   H z_i = lambda_i z_i.
```

Choose the `q` eigenvalues with largest `abs(log(lambda_i))`, set

```text
W_q = P_0^(1/2) Z_q,
D_q = diag(1/lambda_i - 1),
P_q = P_0 + W_q D_q W_q^T.
```

The selected eigenvalues move to one and the correction stays positive on the
positive subspace. Include both thin products in measured solve time.

Keep construction labels precise:

- `exact`: materialize `F`, form `H`, and diagonalize it. Use only as a
  full-spectrum diagnostic reference for attainable rank.
- `randomized`: form a Ritz space from block power applications of `H` with
  explicit rank, oversampling, and power count. Applications of `F` are
  matrix-free, but the current prototype still materializes `P_0^(1/2)`.
- `krylov`: experimental implementation; validate independently before using
  it in the paper.

Always include rank zero, several intermediate ranks, scaled Dirichlet, none,
and a severe model-mismatch control. A correction that rescues a catastrophically
wrong local model may be replacing rather than complementing learning.
