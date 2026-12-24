---
name: preconditioner-experiments
description: Design, run, diagnose, improve, and report reproducible neural and classical IETI-DP preconditioner experiments in this G+Smo repository. Use when changing geometry datasets, probe generation, degree or refinement, training or ONNX checkpoints, coarse-to-fine projectors, local or global spectral corrections, solver baselines, convergence plots, benchmark tables, or the numerical-experiment discussion in latex_experiments/main.tex.
---

# Run preconditioner experiments

Treat a lower training loss as a clue, not a result. Optimize and compare at
the solver level: convergence, total solve-only wall time, iteration count,
and spectral diagnostics.

## Route knowledge by bucket

Read only the buckets needed for the task, but read each selected file fully.

- Read [repository-and-commands.md](references/repository-and-commands.md) to
  locate executables, runners, models, results, plots, and paper sources.
- Read [mathematics-and-methods.md](references/mathematics-and-methods.md)
  before changing a preconditioner, projector, smoother, active probe, or
  spectral coarse space.
- Read [data-and-training.md](references/data-and-training.md) before
  generating, merging, splitting, training, fine-tuning, or exporting data.
- Read [experiment-design.md](references/experiment-design.md) before choosing
  sweeps, controls, held-out cases, ablations, or an improvement sequence.
- Read [measurement-and-artifacts.md](references/measurement-and-artifacts.md)
  before timing, editing a runner, accepting a result, or drawing a graph.
- Read [validated-findings.md](references/validated-findings.md) when a new
  experiment should be compared with the established 2026-07-16 baselines.
- Read [latex-reporting.md](references/latex-reporting.md) before changing
  `latex_experiments/main.tex` or converting CSV results into claims.

## Execute the experiment loop

1. Locate the repository root and inspect the current worktree. Preserve all
   unrelated user changes and existing result bundles.
2. State one falsifiable hypothesis and the solver-level success criterion.
   Name the controlled variables and the single factor being changed.
3. Build a comparison matrix containing at least the neural candidate, scaled
   Dirichlet, and no preconditioner. Add the previous best learned method when
   testing a new idea.
4. Use a checked-in runner for any result intended for the paper. Encode cases
   and parameters in the manifest; never rely on terminal history as the only
   record.
5. Run a cheap smoke case first. Inspect its log, CSV rows, convergence status,
   and generated figure before launching the full matrix.
6. Run the full study under a fixed thread count and identical solver options.
   Give the output a new unique tag; do not overwrite earlier evidence.
7. Audit the result bundle with
   `python3 .agents/skills/preconditioner-experiments/scripts/audit_experiment_bundle.py RUN_DIR --strict`.
8. Diagnose the limiting error at the right level:

   - Use action loss and local generalized eigenvalues for local operator error.
   - Use PCG residual histories and condition estimates for assembled error.
   - Use capacity failures to distinguish tensor-shape mismatch from poor
     generalization.
   - Use apply time and full solve time to distinguish cheap actions from useful
     preconditioning.

9. Iterate from the cheapest credible remedy to the most specialized one:
   richer probes, broader geometry data, longer or solver-aware training,
   coarse-to-fine projection, fine-grid retraining, active spectral probes,
   then an adaptive global correction. Retain negative controls and stop only
   after the improvement repeats or a controlled ablation explains the limit.
10. Generate both comparison and convergence figures from the permanent CSVs.
    Prefer a compact rank/sweep plot, a residual-history plot, and a transfer
    control over many decorative charts.
11. Update the paper only after the bundle passes validation. Define every
    symbol before use and put total solve-only time and iterations in every
    solver-comparison table.
12. Rebuild the executable if C++ changed, compile the LaTeX document if the
    paper changed, and report the exact artifact paths and remaining caveats.

## Enforce evidence boundaries

- Do not call a row-wise probe split a held-out-geometry test. Hold out complete
  geometry families and say exactly what was excluded.
- Do not describe full-spectrum correction as scalable: it materializes and
  diagonalizes the assembled operator during setup.
- Describe the randomized Ritz prototype as matrix-free in applications of
  the Schur operator only; it currently forms the base-preconditioner square
  root densely.
- Exclude setup from solve time as requested, but keep setup columns in the CSV
  and state the exclusion in every relevant caption.
- Include the low-rank products in corrected solve timings.
- Use the same cache policy, thread count, tolerance, maximum iterations,
  repetitions, and warm-up policy for compared methods.
- Never select a checkpoint by test loss alone. Prefer the checkpoint with the
  best repeated solver result, subject to convergence and fair timing.
- Keep failed ideas in the analysis when they change the scientific conclusion;
  do not silently discard a negative experiment.
