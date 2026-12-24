#!/usr/bin/env python3
"""Package the retained six-worker deployment and its measured evidence."""
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile
from package_validated_paper import write_highlights_docx, VERIFY_SCRIPT

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
STUDY=ROOT/'latex_experiments/neural_results/neural_acceleration_20261005'
MANUSCRIPT=['main.tex','references.bib','result_macros.tex','highlights.txt','highlights.docx',
    'table_suite.tex','table_models.tex','table_reference.tex','table_setup.tex',
    'fig_yeti.pdf','fig_teapot.png','fig_suite.pdf','fig_convergence.pdf']
README='''# Neural IETI-DP: frozen six-worker deployment, 2026-10-05

One geometry-conditioned SPD Schur strategy (no exact local Schur
complements; local calibration removed 2026-11-10), paired Ritz spectral
correction, exact local trace responses and fused parallel application.
The selected compatible checkpoint and all budgets are frozen for each grid.
Six workers occupy the six physical Ryzen 5 7600 cores in every new run.
The comparison uses ordinary G+Smo IETI-DP without/with scaled Dirichlet,
global PCG/SGS, right GMRES(50)/SGS and sparse direct LDLT. The G+Smo library
and global driver are unchanged from the preceding validated study. Ordinary
classical controls retain their standard implementation. A matched-cache
SD diagnostic is recorded in the raw logs only; it is not in the manuscript.

This snapshot contains the source, two domains, selected ONNX weights with
external data and saved configurations, full final comparison and paired
previous-neural comparison, source/binary snapshots, and integrity records.
The teapot is a two-dimensional surface embedded in R3. Legacy AF-IETI CSV
keys refer to the implemented IETI-DP with strongly imposed Dirichlet data.
Historical training data and alternative selection studies remain outside
the archive. See the preserved study audit in the original workspace for
their complete inventories. The archive reproduces deployment with supplied
weights, rather than rebuilding the historical training pipeline.

    python3 verify_archive.py
    python3 latex_final/build_paper_artifacts.py
    latexmk -pdf -interaction=nonstopmode -halt-on-error -cd latex_final/main.tex

Build with GCC/OpenMP and ONNX Runtime GPU (measured version 1.26.0):

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGISMO_WITH_OPENMP=ON \\
      -DONNXRUNTIME_ROOT=/path/to/onnxruntime
    cmake --build build --target ieti_nn_example solver_benchmark_example -j6

Source and bundled execution-provenance binaries use double solver arithmetic
and float32 neural inference in setup. Runtime dependencies are not bundled.
Only raw-pointer arithmetic kernels dispatch to AVX-512 on compatible CPUs;
the translation unit and G+Smo library retain their original Eigen ABI.
Other hosts fall back to scalar kernels and need fresh timing measurements.
SGS and direct substitutions have sequential dependencies; their availability
of six worker resources does not make every standard kernel parallel.

Inspect portable commands and model/external-data hashes:

    python3 examples/replay_focused_solver_comparison.py \\
      --source latex_experiments/neural_results/neural_acceleration_20261005/deployment/final \\
      --output /tmp/ieti-inspection --dry-run

For a cheap NEW replay directory, replace --dry-run with
--case yeti_p2r2_t6 --repeats 3 --onnxruntime-root /path/to/onnxruntime.
The replay keeps the recorded neural and vanilla-control flags. CUDA provider
libraries must be available; the helper recognizes activated Python NVIDIA
runtime-wheel environments as well. Host topology and background load need
inspection before interpreting new timings. Compute jobs are paused before
benchmarks and restored afterward, with PID/start-time identity checks;
previously stopped jobs remain stopped. process_events.json records this.

Audit the original retained comparison:

    python3 examples/audit_neural_acceleration.py --deployment-only \\
      --output /tmp/ieti-acceleration-audit

The recorded audit_deployment contains the same checks. The full optimization
audit is retained in the workspace rather than advertised as replayable from
an archive that omits alternative checkpoints. primary timings use 100 solves
per method after one unmeasured warm solve, excluding setup and verification.
The paired final stage repeats the old/new neural comparison independently.
Setup, cache memory and a continuous repeated-load crossover are reported
separately. These are development geometries and solve-phase comparisons;
they do not establish unseen-family or distributed-memory generalization.

The manuscript reports the measured speedup range and actual direct wins.
See latex_final/VALIDATION_REPORT.md and UPGRADE_REPORT.md. Source hashes,
selection and measured snapshots distinguish current scripts from historical
execution-time scripts. Repository and third-party licenses remain applicable.
'''

def main():
    write_highlights_docx()
    evidence=json.loads((HERE/'evidence_manifest.json').read_text())
    assert evidence['primary_stage']=='neural_acceleration_20261005/deployment/final'
    files={}
    for name in subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0'):
        if not name:continue
        path=ROOT/name
        if path.is_file() and Path(name).parts[0] not in ('latex_experiments','latex_resume','latex_final','filedata'):files[name]=path
    helpers=['gsBenchDiscretization.h','gsNeuralPrec.h','gsParallelPatchOp.h','gsBenchRightGMRES.h',
        'gsTraceCachedIetiOp.h','gsAssembledInterfaceOp.h','gsNeuralArithmetic.h',
        'run_dominance_preconditioner_study.py','run_final_validation_study.py','replay_final_validation.py',
        'run_parallel_upgrade_study.py','run_focused_solver_comparison.py','replay_focused_solver_comparison.py',
        'plot_focused_solver_comparison.py','run_neural_acceleration_study.py',
        'run_neural_acceleration_deployment.py','run_neural_acceleration_rank_sweep.py',
        'run_neural_acceleration_paired_final.py','plot_neural_acceleration.py','audit_neural_acceleration.py',
        'select_neural_acceleration.py','build_neural_acceleration.py']
    for name in helpers:files['examples/'+name]=ROOT/'examples'/name
    for name in ('submodules.txt','filedata/domain2d/yeti_mp2.xml','filedata/ieti_geom/teapot.xml',
                 '.agents/skills/preconditioner-experiments/scripts/audit_experiment_bundle.py'):
        files[name]=ROOT/name
    models=set()
    for stage in ('deployment/smoke','deployment/final','final'):
        m=json.loads((STUDY/stage/'manifest.json').read_text())
        models.update(Path(c['command'][c['command'].index('--model')+1]) for c in m['cases'])
    selected_count=len(evidence['selected_checkpoints']);assert selected_count==13
    for model in models:
        for path in (model,*model.parent.glob(model.name+'.*'),*model.parent.glob('*.json')):
            files[str(path.relative_to(ROOT))]=path
    for subdirectory in ('baseline','deployment','final','audit_deployment','audit_verified'):
        for path in (STUDY/subdirectory).rglob('*'):
            if path.is_file():files[str(path.relative_to(ROOT))]=path
    for name in ('selection.json','STUDY.md'):files[str((STUDY/name).relative_to(ROOT))]=STUDY/name
    # The frozen selection source is needed for inspection, not paper values.
    source=ROOT/'latex_experiments/neural_results/focused_comparison_20261005/final/manifest.json'
    files[str(source.relative_to(ROOT))]=source
    files['build/lib/libgismo.so.25.7.0']=ROOT/'build/lib/libgismo.so.25.7.0'
    paper=MANUSCRIPT+['main.pdf','README.md','PAPER_PLAN.md','VALIDATION_REPORT.md','UPGRADE_REPORT.md',
        'evidence_manifest.json','build_paper_artifacts.py','build_accelerated_paper_artifacts.py',
        'build_focused_paper_artifacts.py','write_acceleration_reports.py','package_accelerated_paper.py','package_validated_paper.py',
        'fig_suite.png','fig_convergence.png']
    for name in paper:files['latex_final/'+name]=HERE/name
    for name,path in files.items():assert path.is_file(),name
    metadata=dict(base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        snapshot_definition='Selected six-worker neural deployment and vanilla controls, independent old/new repetition, frozen source/binary evidence, geometries and selected weights. Alternative optimization/training collections are excluded.',
        selected_model_count=selected_count,included_model_count=len(models),
        measured_flags={name:(ROOT/f'build/examples/CMakeFiles/{name}.dir/flags.make').read_text() for name in ('ieti_nn_example','solver_benchmark_example')})
    extra={'REPRODUCE.md':README.encode(),'verify_archive.py':VERIFY_SCRIPT.encode(),'source_snapshot.json':(json.dumps(metadata,indent=2)+'\n').encode()}
    checks={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()}
    checks.update({name:hashlib.sha256(data).hexdigest() for name,data in extra.items()})
    extra['archive_checksums.json']=(json.dumps(checks,indent=2,sort_keys=True)+'\n').encode()
    submission=HERE/'submission-draft.zip';reproduction=HERE/'reproducibility-20261005.zip'
    with ZipFile(submission,'w',ZIP_DEFLATED,compresslevel=9) as archive:
        for name in MANUSCRIPT:archive.write(HERE/name,name)
    with ZipFile(reproduction,'w',ZIP_DEFLATED,compresslevel=6) as archive:
        for name,path in sorted(files.items()):archive.write(path,name)
        for name,data in extra.items():archive.writestr(name,data)
    for path in (submission,reproduction):
        with ZipFile(path) as archive:assert archive.testzip() is None
        print(path.relative_to(ROOT),f'{path.stat().st_size/2**20:.2f} MiB')
    print(f'PASS: {len(files)} files; {selected_count} selected checkpoints, {len(models)} included weights.')

if __name__=='__main__':main()
