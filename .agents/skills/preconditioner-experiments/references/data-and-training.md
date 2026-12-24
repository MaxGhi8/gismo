# Bucket: data and training

Load this bucket to change data generation, splits, model capacity, training,
fine-tuning, or ONNX export.

## CSV contract

Generated rows contain metadata followed by three padded blocks:

- metadata: `patch_id,n_local,n_skeleton,sample_id,probe_family,geometry_id`;
- geometry: `geom_*`, four values `(x,y,z,w)` per control-point token;
- input: `dirichlet_*`, the local skeleton probe;
- target: `output_*`, the exact local Schur action.

The input and target widths must agree. Geometry width must be a nonzero
multiple of four. Use zero padding consistently. A geometry token with NURBS
weight `w=0` is padding; the model must mask it in self- and cross-attention.
Do not allow padded origins to behave like physical points.

## Probe families

- family 0: physical-coordinate GRF probe;
- family 1: IID Gaussian probe;
- family 2: canonical basis probe;
- family 3: model-adaptive spectral mixture.

Prefer `--probeType rich`: emit a full canonical sweep for every patch, then
alternate GRF and IID probes. Canonical coverage identifies every column of the
local linear operator; stochastic probes regularize typical actions. Normalize
probes when combining families so magnitude does not dominate the relative
loss. Require at least `n_skeleton` rows per patch for a rich dataset.

Vary the random seed only as a replication dimension. Keep it fixed while
isolating geometry, degree, refinement, probe mix, or model changes.

## Geometry data

The retained diverse dataset uses Yeti at horizontal scales `0.5,1,2`, lake at
`K=4,16`, square at `K=4,16`, and the 32-patch teapot, padded to 304 geometry
tokens and 48 skeleton entries. The L-domain is absent and is the one fully
held-out family in that study.

Do not infer geometry generalization from a random row split: rows for the same
patch share a geometry and exact local matrix. For new claims, split by complete
geometry family, and preferably hold out several families. Record each family,
deformation, split level, coefficient, and geometry ID in the generator.

## Degree and refinement

Polynomial degree `p` and uniform refinement `r` change local and skeleton
capacity. For a new `(p,r)`:

1. Generate a rich dataset at exactly that discretization.
2. Inspect the header-derived geometry and skeleton widths.
3. Train with matching `n_control_points` and `n_dofs`, or use
   `--auto-shapes --full-rank`.
4. Export a new ONNX model and pass matching `--ModelDegree` and
   `--ModelRefinements` to the solver.
5. Compare with reuse through `nearest`/`idw` projection and with the native
   capacity failure where it is informative.

Do not call padding a solution to a genuinely undersized ONNX tensor contract.

## Training discipline

Use deterministic split and retraining seeds. Keep training, validation, and
test sizes in the config or command record. Continuation from a checkpoint
loads model weights but intentionally restarts the optimizer in the current
pipeline; disclose staged continuation when comparing epochs.

Use the training loss to screen runs, then export and benchmark promising
checkpoints. Select by repeated solver outcomes, not by the last epoch or the
lowest row-wise test loss. A validation/test probe split on known patches tests
new actions, not new geometries.

## Active-data loop

Use `hypernos/augment_spectral_probe_dataset.py` only after ensuring each patch
contains its complete canonical family. Record the source dataset, source
checkpoint, selected modes per patch, mixtures per patch, RNG seed, and output
dataset. Fine-tune from the diagnosed checkpoint at a smaller learning rate.

After each active round, compare:

- local generalized-eigenvalue range;
- sampled validation/test loss;
- uncorrected PCG iterations and solve time;
- corrected PCG performance at the same ranks.

Stop adding local probes when the local spectrum tightens but PCG no longer
improves; move diagnosis to the assembled interface level.

## ONNX gate

Export the cacheable `u,Q,K_scaled,epsilon` contract. Confirm the exported graph
loads, matches the checkpoint shape, and includes its external data file when
one is emitted. Run a one-case C++ smoke benchmark before launching a sweep.
