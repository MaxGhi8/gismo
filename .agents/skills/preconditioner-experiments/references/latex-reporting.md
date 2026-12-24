# Bucket: LaTeX reporting

Load this bucket before changing `latex_experiments/main.tex`.

## Explain in the reader's order

Lead with the question the experiment answers, then give the intuition, define
the construction, state the protocol, show the evidence, and delimit the claim.
Do not begin a numerical subsection with unexplained implementation options.

For each new symbol, define its type, size, and role before using it in an
equation or caption. In particular distinguish:

- `p`: local spline degree;
- `r`: number of uniform refinement steps;
- `K`: number of patches;
- `Lambda`: number of Lagrange multipliers;
- `S_k`: exact local Schur complement;
- `M_{theta,k}`: learned local SPD operator;
- `F`: assembled dual Schur operator;
- `P_0`: assembled base preconditioner;
- `q`: global correction rank;
- `m`: randomized block-power count;
- `kappa_hat`: Lanczos condition estimate.

Do not assume “Yeti,” “teapot,” “held out,” “native,” “projected,” “exact,” or
“Ritz” is self-explanatory. Define which geometry, training distribution,
discretization, and construction each label denotes.

## Tables

Every solver-comparison table must show both total solve-only time and iteration
count for every method. Add condition estimate or apply time only when it helps
the argument. Put units in the header. State tolerance, repetition count where
material, and “setup excluded” in the caption.

Read values from the permanent `benchmark.csv`. Preserve enough digits to show
the measured distinction without suggesting false precision. Bold a value only
when it is meaningfully best under the stated metric and protocol.

Keep exact diagnostic constructions visually and verbally separate from
randomized approximations. For cells that combine time and iterations, state
the order explicitly as “time / iterations.”

## Figures

Reference every figure from the prose and say what comparison it contains.
Captions must identify geometry, discretization, timing scope, correction type,
and held-out status when applicable. Explain the shape of a convergence curve,
not merely that one line is lower.

Place comparison/convergence figures near their interpretation. Use
`\FloatBarrier` when later conclusions would otherwise precede their evidence.

## Claims and caveats

Use “row-wise held-out probes” for random CSV splits on known patches and
“held-out geometry family” only when the entire family was excluded from all
training splits. State when a geometry-specific correction was rebuilt from
the test operator.

Use “matrix-free Schur applications” for the current randomized construction,
not “fully matrix-free.” Call full-spectrum rows diagnostic references. State
that all setup is excluded and avoid end-to-end language.

Report negative results when they explain the method: native capacity failure,
epsilon-only fine-mode failure, ordinary fine-tuning plateau, poor randomized
sketch, and incomplete rescue of a mismatched local model.

## Compile and inspect

After edits:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd latex_experiments/main.tex
```

Search the log for undefined references and inspect the affected PDF pages and
figures visually. Run `git diff --check`. Do not treat a successful LaTeX exit
as proof that the mathematical object or experimental claim was defined.
