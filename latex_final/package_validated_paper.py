#!/usr/bin/env python3
"""Package the validated manuscript and the retained solver evidence."""
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from xml.sax.saxutils import escape

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RUN=ROOT/'latex_experiments/neural_results/focused_comparison_20261005'
TABLES=['suite','models','reference','setup','parallel']
MANUSCRIPT=['main.tex','references.bib','result_macros.tex','highlights.txt','highlights.docx',
            *[f'table_{name}.tex' for name in TABLES],
            'fig_yeti.pdf','fig_teapot.png','fig_suite.pdf','fig_convergence.pdf','fig_parallel.pdf']

REPLAY_README='''# Frozen neural IETI-DP comparison, 2026-10-05

The manuscript retains one neural strategy and the best compatible frozen
checkpoint per grid. The five comparison controls are IETI-DP without a
preconditioner, IETI-DP with scaled Dirichlet, global PCG with symmetric
Gauss--Seidel, right-preconditioned GMRES(50) with the same SGS, and sparse
direct LDLT. The teapot is an intrinsic two-dimensional surface in R3.
The permanent CSV keys containing AF-IETI are legacy labels; the code
strongly imposes Dirichlet conditions and is described as IETI-DP.

This snapshot contains the source, two geometries, the thirteen selected
ONNX checkpoints and external data/configurations, permanent comparison
results, and measured source/binary snapshots. It reproduces deployment
with the supplied weights; historical training datasets and alternative
selection studies are outside this archive. The repository license and
third-party notices remain applicable.

Check integrity and generate the paper from this directory:

    python3 verify_archive.py
    python3 latex_final/build_paper_artifacts.py
    latexmk -pdf -interaction=nonstopmode -halt-on-error -cd latex_final/main.tex

The active inputs are under
latex_experiments/neural_results/focused_comparison_20261005.
final contains sixteen cases at six and twelve workers, 100 timed solves;
parallel contains six fixed cases at one, six and twelve workers, 40 solves.
Both drivers run sequentially and alternate global/interface execution
order. smoke supplies two three-repeat cases and fourteen GMRES algebra
fixtures; it does not supply paper timings. The raw interface logs also
retain an attribution diagnostic, outside the proposed deployment and
outside the six-method paper comparison. Earlier selection studies remain
in the original workspace and are not manuscript inputs.

Plotting needs Python, NumPy and Matplotlib. The measured host used GCC 13,
OpenMP, ONNX Runtime GPU 1.26.0, CUDA dependencies and a Ryzen 5 7600
(six physical cores, twelve logical CPUs). Solver arithmetic is double;
neural factors are exported as float32. GPU inference occurs in setup.
Inspect the replay host's CPU topology, dependencies and background load
before interpreting new timings. Natural-order SGS and Eigen sparse
substitution have sequential dependencies and do not use every worker.

Build fresh portable binaries with an ONNX Runtime GPU installation:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGISMO_WITH_OPENMP=ON \\
      -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-gpu-1.26.0
    cmake --build build --target ieti_nn_example solver_benchmark_example -j12

The bundled Linux binaries/library are execution provenance; dependencies
are not bundled. Fresh binaries need not share their hashes on a different
compiler/host. Supply CUDA provider libraries in LD_LIBRARY_PATH; the replay
helper also recognizes an activated Python environment containing NVIDIA
runtime wheels or the original pyenv environment gismo-hypernos.

Verify model/external-data hashes and inspect rebased commands:

    python3 examples/replay_focused_solver_comparison.py \\
      --source latex_experiments/neural_results/focused_comparison_20261005/final \\
      --output /tmp/ieti-inspection --dry-run

Run a cheap replay into a NEW directory:

    python3 examples/replay_focused_solver_comparison.py \\
      --source latex_experiments/neural_results/focused_comparison_20261005/final \\
      --output /tmp/ieti-replay-smoke --case yeti_p2r2_t6 --repeats 3 \\
      --onnxruntime-root /path/to/onnxruntime

Omit --case and --repeats for the full frozen suite. Use the parallel source
for fixed-problem scaling. Replay preserves recorded solver flags and writes
new commands/manifests, leaving completed stages intact. It pauses competing
user compute jobs before solves and restores only those it paused, using
PID/start-time identity checks. Previously stopped jobs are untouched.
process_events.json records the actual events.

Audit the packaged original evidence without altering it:

    python3 examples/audit_focused_solver_comparison.py \\
      --output /tmp/ieti-focused-audit

See latex_final/VALIDATION_REPORT.md for independent solution checks and
UPGRADE_REPORT.md for the retained mathematical and implementation changes.
The manuscript excludes setup from repeated solve times and reports setup
separately. It records faster iterative solves on the development cases;
direct substitution is faster throughout the main suite. Improvement over
plain SD does not establish a benefit specific to learning.

source_snapshot.json describes the supplied current source. Execution-time
scripts are retained under stage snapshot directories. Later plotting,
audit and replay portability changes do not alter the measured numerical
sources, binaries or frozen correction parameters.
'''

VERIFY_SCRIPT='''#!/usr/bin/env python3
"""Verify every packaged file against the snapshot SHA-256 inventory."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
manifest=json.loads((root/'archive_checksums.json').read_text())
for name,expected in manifest.items():
    path=root/name
    if not path.is_file():raise SystemExit(f'Missing: {name}')
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=expected:raise SystemExit(f'Hash mismatch: {name}')
print(f'PASS: {len(manifest)} files')
'''


def write_highlights_docx():
    """Produce an editable Word file using the standard Office Open XML format."""
    items=(HERE/'highlights.txt').read_text().splitlines()
    assert 3<=len(items)<=5 and all(0<len(s)<=85 for s in items)
    paragraphs=''.join('<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr>'
                       '<w:r><w:t>'+escape(s)+'</w:t></w:r></w:p>' for s in items)
    xml={
        '[Content_Types].xml':'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/></Types>',
        '_rels/.rels':'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
        'word/document.xml':'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+paragraphs+'<w:sectPr/></w:body></w:document>',
        'word/_rels/document.xml.rels':'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/></Relationships>',
        'word/numbering.xml':'<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:abstractNum w:abstractNumId="0"><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/>'
        '<w:lvlText w:val="•"/><w:lvlJc w:val="left"/><w:pPr><w:tabs><w:tab w:val="num" w:pos="720"/></w:tabs>'
        '<w:ind w:left="720" w:hanging="360"/></w:pPr></w:lvl></w:abstractNum>'
        '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num></w:numbering>'}
    with ZipFile(HERE/'highlights.docx','w',ZIP_DEFLATED) as archive:
        for name,content in xml.items():archive.writestr(name,'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'+content)


def main():
    write_highlights_docx()
    for name in MANUSCRIPT:
        if not (HERE/name).is_file():raise FileNotFoundError(name)
    submission=HERE/'submission-draft.zip'
    with ZipFile(submission,'w',ZIP_DEFLATED,compresslevel=9) as archive:
        for name in MANUSCRIPT:archive.write(HERE/name,name)
    files={}
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    for name in tracked:
        if not name:continue
        path=ROOT/name
        if not path.is_file():continue
        top=Path(name).parts[0]
        if top in ('latex_experiments','latex_resume','latex_final','filedata'):continue
        files[name]=path
    for name in ('submodules.txt','filedata/domain2d/yeti_mp2.xml','filedata/ieti_geom/teapot.xml',
                 'examples/gsBenchDiscretization.h','examples/gsNeuralPrec.h',
                 'examples/gsParallelPatchOp.h','examples/gsBenchRightGMRES.h',
                 'examples/ieti_nn_example.cpp','examples/solver_benchmark_example.cpp',
                 'examples/ieti_dataset_generation_example.cpp',
                 'examples/run_dominance_preconditioner_study.py',
                 'examples/run_final_validation_study.py','examples/replay_final_validation.py',
                 'examples/run_parallel_upgrade_study.py','examples/replay_parallel_upgrade.py',
                 'examples/run_focused_solver_comparison.py','examples/replay_focused_solver_comparison.py',
                 'examples/plot_focused_solver_comparison.py','examples/audit_focused_solver_comparison.py',
                 'examples/select_parallel_upgrade_configuration.py',
                 'examples/check_spectral_update_algebra.py','examples/audit_parallel_upgrade_outputs.py',
                 'examples/audit_retained_preconditioner_results.py',
                 '.agents/skills/preconditioner-experiments/scripts/audit_experiment_bundle.py'):
        path=ROOT/name
        if not path.is_file():raise FileNotFoundError(path)
        files[name]=path
    models=set()
    for stage in ('smoke','final','parallel'):
        obj=json.loads((RUN/stage/'manifest.json').read_text())
        for case in obj['cases']:
            models.add(Path(case['model']))
    assert len(models)==13,len(models)
    for model in models:
        if not model.is_file():raise FileNotFoundError(model)
        for path in (model,*model.parent.glob(model.name+'.*'),*model.parent.glob('*.json')):
            if path.is_file():files[str(path.relative_to(ROOT))]=path
    for path in RUN.rglob('*'):
        if path.is_file():files[str(path.relative_to(ROOT))]=path
    # The exact measured shared library is provenance, alongside stage binaries.
    files['build/lib/libgismo.so.25.7.0']=ROOT/'build/lib/libgismo.so.25.7.0'
    paper_names=MANUSCRIPT+['main.pdf','README.md','PAPER_PLAN.md','VALIDATION_REPORT.md','UPGRADE_REPORT.md',
                            'evidence_manifest.json','build_paper_artifacts.py',
                            'build_focused_paper_artifacts.py','package_validated_paper.py',
                            'fig_suite.png','fig_parallel.png','fig_convergence.png']
    for name in paper_names:files['latex_final/'+name]=HERE/name
    metadata={'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'snapshot_definition':'Current tracked sources, focused helpers, thirteen selected weights, focused comparison evidence and manuscript; execution-time source/binary snapshots and measured library included. Historical training datasets and selection studies are excluded.',
              'model_count':len(models), 'measured_build_flags':{
                  name:(ROOT/f'build/examples/CMakeFiles/{name}.dir/flags.make').read_text()
                  for name in ('ieti_nn_example','solver_benchmark_example')},
              'current_changes':subprocess.check_output(['git','diff','--stat'],cwd=ROOT,text=True)}
    extra={'REPRODUCE.md':REPLAY_README.encode(),'verify_archive.py':VERIFY_SCRIPT.encode(),
           'source_snapshot.json':(json.dumps(metadata,indent=2)+'\n').encode()}
    checksums={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()}
    checksums.update({name:hashlib.sha256(data).hexdigest() for name,data in extra.items()})
    extra['archive_checksums.json']=(json.dumps(checksums,indent=2,sort_keys=True)+'\n').encode()
    reproduction=HERE/'reproducibility-20261005.zip'
    with ZipFile(reproduction,'w',ZIP_DEFLATED,compresslevel=6) as archive:
        for name,path in sorted(files.items()):archive.write(path,name)
        for name,data in extra.items():archive.writestr(name,data)
    for path in (submission,reproduction):
        with ZipFile(path) as archive:
            bad=archive.testzip()
            if bad:raise RuntimeError(f'Corrupt archive member: {bad}')
        print(path.relative_to(ROOT),f'{path.stat().st_size/2**20:.2f} MiB')
    print(f'Reproduction: {len(files)} files, {len(models)} checkpoints; CRC verification PASS')


if __name__=='__main__':main()
