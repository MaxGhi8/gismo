# Bucket: repository operations

Load this bucket to find the implementation and reproduce an experiment.
Interpret every path relative to the repository root.

## Contents

- Source map
- Build
- Cheap validation commands
- Dataset, training, and export
- Final validation

## Source map

- `examples/ieti_nn_example.cpp`: three-way solver benchmark (neural, scaled
  Dirichlet, none), projection, local correction, global correction, timing,
  diagnostics, and CSV output.
- `examples/ieti_dataset_generation_example.cpp`: exact local Schur-action CSV
  generator with GRF, IID, basis, mixed, and rich probes.
- `examples/run_neural_preconditioner_experiments.py`: general quick, full,
  discretization-transfer, and geometry-transfer runner.
- `examples/run_adaptive_spectral_study.py`: retained active-local and global
  spectral study.
- `examples/generate_neural_geometry_datasets.py`: padded diverse-geometry and
  teapot dataset generation.
- `examples/plot_neural_discretization_study.py`: degree/refinement,
  projector/retraining, timing, and convergence figures.
- `examples/plot_neural_geometry_study.py`: cross-geometry comparisons and
  residual histories.
- `examples/plot_adaptive_spectral_study.py`: correction-rank, Ritz,
  fine-grid, and geometry figures.
- `examples/plot_dataset_probe_coverage.py`: probe-family coverage plot.
- `hypernos/dataset.py`, `model.py`, `train.py`, `export_onnx.py`: local data,
  architecture, training, and cacheable ONNX export pipeline.
- `hypernos/augment_spectral_probe_dataset.py`: active local spectral probes.
- `hypernos/merge_geometry_datasets.py`: schema-checked dataset merge.
- `hypernos/*_config.json`: retained training configurations.
- `latex_experiments/neural_results/`: immutable tagged experiment bundles.
- `latex_experiments/main.tex`: paper source.
- `latex_experiments/close_ref/iganet_prec.tex`: source construction for the
  coarse-to-fine projector; inspect it before changing transfer mathematics.

## Build

Configure only if the build directory is absent or configuration changed.
Build the two relevant targets from the existing build directory:

```bash
cmake --build build --target ieti_nn_example ieti_dataset_generation_example -j2
```

Run examples with the working directory expected by their runner. The checked-in
Python runners already select the repository/build working directory correctly.

## Cheap validation commands

Run one model/case before a large study:

```bash
python3 examples/run_neural_preconditioner_experiments.py \
  --profile quick --num-run 3 --apply-repeats 100 --threads 1 \
  --tag smoke_DESCRIPTION_YYYYMMDD
```

Run the retained transfer profiles:

```bash
python3 examples/run_neural_preconditioner_experiments.py \
  --profile discretization --model MODEL.onnx \
  --num-run 10 --apply-repeats 2000 --threads 1 \
  --tag discretization_DESCRIPTION_YYYYMMDD

python3 examples/run_neural_preconditioner_experiments.py \
  --profile geometry --model MODEL.onnx \
  --num-run 30 --apply-repeats 5000 --threads 1 \
  --tag geometry_DESCRIPTION_YYYYMMDD
```

The retained final spectral runner is intentionally a fixed study. Copy its
case structure into a new checked-in runner when changing the scientific
matrix; do not mutate the old result directory.

## Dataset, training, and export

Generate a rich single-discretization dataset:

```bash
./build/bin/ieti_dataset_generation_example \
  --Geometry domain2d/yeti_mp2.xml -p 2 -r 3 \
  --NumSamples 4032 --seed 20260716 --probeType rich \
  --grfLength 0.08 --normalizeProbes \
  --out hypernos/data/mp_afieti/NEW_DATA.csv
```

Generate the retained multi-geometry inputs with:

```bash
python3 examples/generate_neural_geometry_datasets.py --seed 20260716
```

Train and export with explicit paths:

```bash
python3 hypernos/train.py --data DATA.csv --config CONFIG.json \
  --output hypernos/runs/RUN_NAME

python3 hypernos/export_onnx.py --checkpoint CHECKPOINT.tar \
  --config CONFIG.json --output hypernos/runs/RUN_NAME/MODEL.onnx
```

Use `--auto-shapes --full-rank` for a new CSV capacity when appropriate. Verify
both the `.onnx` and external `.onnx.data` artifact before benchmarking.

## Final validation

Compile Python files that changed, audit the permanent bundle, rebuild C++ if
needed, and compile the paper:

```bash
python3 -m py_compile CHANGED_SCRIPT.py
python3 .agents/skills/preconditioner-experiments/scripts/audit_experiment_bundle.py RUN_DIR --strict
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd latex_experiments/main.tex
git diff --check
```
