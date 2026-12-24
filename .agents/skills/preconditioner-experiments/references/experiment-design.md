# Bucket: experiment design

Load this bucket to formulate a comparison matrix or decide what to try next.

## Start with a claim matrix

Write one row per intended claim with: hypothesis, varied factor, fixed
factors, baseline, metric, failure criterion, and required plot/table. Reject
matrices that change geometry, discretization, checkpoint, caching, and thread
count simultaneously without an ablation.

Every solver study must include:

- no preconditioner;
- scaled Dirichlet;
- current neural candidate;
- previous best learned candidate when testing an improvement;
- tolerance `1e-8` and maximum 1000 iterations unless the study explicitly
  investigates tolerance;
- convergence status, iteration count, final residual, solve time, and a
  condition estimate when available.

## Improvement ladder

Use this order because each stage answers a different failure mode.

1. **Implementation/capacity:** verify ONNX shapes, masks, symmetry, positivity,
   correct geometry coordinates, and native capacity.
2. **Probe coverage:** add a complete basis family and balanced GRF/IID probes.
3. **Model capacity/training:** compare ranks, checkpoints, staged continuation,
   and solver-selected epochs.
4. **Geometry robustness:** broaden families and deformations; evaluate on
   completely excluded families.
5. **Discretization robustness:** sweep `p` and `r`; compare native failure,
   coarse projection plus fine-mode smoother, and fine-grid retraining.
6. **Local solver-aware data:** add worst generalized-eigenmode mixtures.
7. **Global residual defect:** sweep exact diagnostic ranks, then approximate
   the useful rank with randomized Ritz.
8. **Scalability:** study correction rank relative to `Lambda`, construction
   cost, multiple right-hand sides, coefficients, and larger geometries.

Do not skip directly to a global exact correction and present it as learned
generalization. It adapts using the new assembled operator.

## Standard matrices

### Degree/refinement transfer

At minimum include `(p,r)=(2,2),(2,3),(2,4),(3,2),(3,3),(4,2)` when capacity
and runtime permit. At the first unseen refinement, ablate epsilon complement,
nearest plus Jacobi, and IDW plus Jacobi. Compare the best projector with a
checkpoint retrained at the fine discretization.

### Geometry transfer

Include Yeti, lake, square, L-domain, and teapot at more than one patch count
where available. Mark training-included and family-held-out cases explicitly.
Use a Yeti-only mismatch control, a geometry-diverse model, and any specialized
fine-tune. Add new coefficient or deformation families before strengthening a
universality claim.

### Spectral correction

Start at rank zero. Sweep ranks as both absolute values and fractions of the
positive interface dimension. At one fixed useful rank, sweep randomized
oversampling and power count. Include a poor-sketch control, an exact-rank
reference, and a strongly mismatched local model. Report construction type in
every label.

## Iteration protocol

For each idea:

1. Run a 3-solve smoke test.
2. Run a medium 10--40 solve screen.
3. Promote only reproducible candidates to 40--200 repeated solves depending
   on case cost.
4. Repeat close timing wins with an independent process or seed.
5. Keep a negative control that can falsify the proposed explanation.

Use paired cases and identical execution order where practical. If noise is
comparable to the claimed speedup, increase repetitions or report that the
timing result is inconclusive.

## Stopping rule

Continue while a new experiment can distinguish between plausible failure
modes. Stop an improvement branch when two controlled iterations change loss
or local spectra without improving repeated PCG behavior, or when the remedy
has become equivalent to an exact solver at the tested size. Record the
negative result and move to the next level of diagnosis.
