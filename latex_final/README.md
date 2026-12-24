# Manoscritto CMAME: neurale con sei worker

Il paper inglese è `main.tex`, con PDF in `main.pdf`. Presenta una sola strategia neurale: Schur SPD condizionato dalla geometria, calibrazione locale, correzione Ritz accoppiata, risposte esatte sulle coordinate di interfaccia e applicazioni parallele fuse. Usa i 13 checkpoint compatibili selezionati per le griglie. I parametri sono congelati prima delle misure finali.

Il rapporto SD standard/neurale è 3.56–108.39; supera 10 in 12/16 casi. Il neurale ha tempi medi inferiori a SD nei 16 casi, a PCG/SGS e GMRES(50)/SGS nei 16 casi e al diretto in 9/16. Nel confronto indipendente con il neurale precedente, misurato il 2026-10-05 con i checkpoint di allora (prima della rimozione della loss operatoriale), il miglioramento era 1.71–42.92×.

Tutti i tempi riguardano il solve dopo il setup, escluso e riportato separatamente. Il grande vantaggio rispetto a SD standard include ottimizzazioni dell'operatore esatto e dell'implementazione. Con cache corrispondenti, il rapporto SD/neurale è 0.97–2.93: non si attribuisce il fattore 10 alla sola rete.

La fonte numerica del PDF è esclusivamente `../latex_experiments/neural_results/neural_acceleration_20261005/deployment/final`: 16 configurazioni, sei worker su core fisici distinti e 100 solve per metodo, dopo un warm-up. `final` alla radice dello studio contiene la ripetizione indipendente contro il precedente neurale. Screening e strategie scartate restano fuori dal manoscritto. La versione precedente del paper e degli archivi è preservata in `archive_20261005_before_neural_acceleration/`.

Il 2026-11-09 la loss operatoriale è stata tolta dal metodo: i cinque checkpoint che la usavano (casi Y s1, Y s2, T s1, T s2, T p2r3, T p1r2, T p3r2, T p4r2) sono stati riaddestrati con la sola loss d'azione (`../latex_experiments/neural_results/action_only_20261109`, driver `examples/run_action_only_study.py`) e il deployment finale è stato ripetuto; per Y s1 il rango della calibrazione locale passa da 4 a 16. Il paper e il deployment precedenti sono in `archive_20261109_before_action_only/` e in `neural_acceleration_20261005/archive_operator_loss_20261005/`.

```sh
python3 latex_final/build_paper_artifacts.py
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd latex_final/main.tex
python3 latex_final/write_acceleration_reports.py
python3 latex_final/package_accelerated_paper.py
```

Il generatore legge CSV permanenti e non lancia solver. `evidence_manifest.json` registra fonti, hash, checkpoint e metriche. `submission-draft.zip` contiene LaTeX autonomo, figure, bibliografia, tabelle e highlights TXT/Word. `reproducibility-20261005.zip` aggiunge sorgenti, geometrie, pesi, risultati, snapshot e inventario SHA-256. Riproduce il deployment con i pesi forniti; non ricostruisce tutti i training storici.

```sh
python3 examples/replay_focused_solver_comparison.py \
  --source latex_experiments/neural_results/neural_acceleration_20261005/deployment/final \
  --output /tmp/ieti-inspection --dry-run
python3 examples/audit_neural_acceleration.py --deployment-only \
  --output /tmp/ieti-deployment-audit
```

Per il replay breve sostituire `--dry-run` con `--case yeti_p2r2_t6 --repeats 3`; l'output deve essere nuovo. Il driver sospende prima dei benchmark i processi di calcolo concorrenti e ripristina soltanto quelli sospesi da lui, controllandone PID e avvio. I processi già sospesi sono preservati. G+Smo e il driver classico globale mantengono gli hash precedenti; le accelerazioni sono nei componenti di esempio del neurale. SGS e sostituzioni sparse hanno dipendenze sequenziali: sei worker disponibili non significano uso parallelo di ogni kernel classico.

Yeti è planare; la teiera è una superficie 2D immersa in R³. I CSV usano alcune chiavi storiche AF-IETI; la formulazione implementata impone Dirichlet fortemente ed è descritta come IETI-DP. Sono geometrie di sviluppo, a coefficiente costante. Restano futuri il caso industriale, le geometrie mai viste e lo studio distribuito o end-to-end. Il report non ricicla lo scaling della precedente implementazione a 1/12 worker per descrivere questa versione a sei.

Prima dell'invio restano da completare i dati degli autori per corrispondenza, CRediT, finanziamenti, conflitti e deposito pubblico. Non sono inventati. Sono forniti elsarticle, bibliografia, cinque highlights e dichiarazione AI. Le istruzioni Elsevier generali erano state consultate nel precedente audit editoriale; la guida CMAME non era stata verificabile integralmente dal servizio di navigazione. Il presente aggiornamento riguarda il metodo e la verifica numerica.
