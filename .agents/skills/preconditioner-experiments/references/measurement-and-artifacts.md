# Bucket: measurement and artifacts

Load this bucket before accepting, plotting, or reporting a result.

## Timing contract

`solve_mean_s` is the mean total PCG solve time from the first iterative update
to the stopping criterion. It includes Schur applications, preconditioner
applications, vector operations, and low-rank correction products. It excludes
assembly, factorization, model loading/inference used to build caches, dense
materialization, projector construction, and spectral-space construction.

The user requested solve-only comparisons. Preserve `common_setup_s` and
`prec_setup_s` in the machine-readable CSV for transparency, but never add them
to a solve table. State “setup excluded” in every table and figure that shows
time. Do not make an end-to-end speedup claim from solve-only data.

Use `OMP_NUM_THREADS=1` unless the experiment is explicitly a parallel scaling
study. Record the thread count in `manifest.json`. Perform an unmeasured warm
solve. Use identical dense-cache settings across compared local methods when
isolating solve phase.

## Required benchmark columns

The C++ benchmark currently records:

```text
benchmark_label, geometry, model, coefficient, boundary_conditions, primals,
tolerance, max_iterations, split_patches, stretch, degree, refinements,
model_degree, model_refinements, neural_transfer, transfer_smoother,
transfer_jacobi_scale, native_jacobi_blend, spectral_correction_rank,
global_spectral_correction_rank, global_spectral_correction_method,
global_spectral_correction_oversampling, global_spectral_correction_power,
dense_neural_cache, dense_exact_cache, patches, lagrange_dofs, primal_dofs,
method, common_setup_s, prec_setup_s, solve_mean_s, solve_std_s, apply_mean_s,
iterations, final_residual, condition_estimate, converged
```

Do not delete provenance or setup columns merely because the paper omits them.
Each benchmark label should normally have exactly one neural row, one scaled
Dirichlet row, and one none row.

## Result-bundle contract

A permanent directory below `latex_experiments/neural_results/` contains:

- `manifest.json` with creation time, executable, models, threads, cases,
  repetitions, and failures;
- append-only `benchmark.csv` with all methods;
- one log per case;
- one convergence CSV per case;
- spectral diagnostics where requested;
- a `figures/` directory containing both PDF and PNG outputs.

Use a unique descriptive tag with a date. Never overwrite a previous bundle.
Expected capacity failures belong in the manifest and must be marked expected;
all other nonzero exits fail the study.

Run the bundled auditor in strict mode. Then manually verify that the manifest
case count, unique benchmark labels, and number of three-method rows agree.

## Acceptance checks

Accept a result only if:

1. every non-expected case exits successfully;
2. every reported method converges to the requested tolerance;
3. iteration counts agree with residual-history endpoints;
4. all compared cases share solver and timing settings;
5. solve means and standard deviations are finite and nonnegative;
6. close speedups exceed timing noise or are labeled inconclusive;
7. exact diagnostic and approximate/scalable constructions are not conflated;
8. table values are read from the permanent CSV, not copied from console text.

## Graph grammar

Generate plots from CSVs, never hand-entered arrays.

- Use grouped bars for a small method-by-geometry comparison.
- Use a line against rank, degree, or refinement for convergence of a method
  family.
- Use semilog residual histories to expose convergence behavior.
- Put iterations and total solve time in companion panels.
- Use log time axes when geometries span orders of magnitude.
- Draw scaled-Dirichlet as a consistent reference line in rank studies.
- Mark held-out geometries, exact diagnostics, and randomized approximations in
  labels or captions.
- Save vector PDF for LaTeX and a high-resolution PNG for inspection.

Avoid truncated axes that exaggerate small wins. Include units in every axis.
Do not put setup time into a solve-time plot.
