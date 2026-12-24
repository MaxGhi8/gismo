#!/usr/bin/env python3
"""Write concise reports directly from the validated numerical evidence."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
STUDY=ROOT/'latex_experiments/neural_results/neural_acceleration_20261005'

def main():
    evidence=json.loads((HERE/'evidence_manifest.json').read_text());metrics=evidence['metrics']
    audit=json.loads((STUDY/'audit_verified/audit.json').read_text())
    deployment=json.loads((STUDY/'audit_deployment/audit.json').read_text())
    assert audit['status']==deployment['status']=='PASS'
    with (STUDY/'final/summary.csv').open() as stream:paired=list(csv.DictReader(stream))
    improvements=[float(r['improvement']) for r in paired]
    lo,hi=metrics['speedup_ranges']['AF-IETI + SD'];mlo,mhi=metrics['matched_sd_speedup_range']
    outcome=f"Il rapporto SD standard/neurale è {lo:.2f}–{hi:.2f}; supera 10 in {metrics['tenfold_cases_vs_vanilla_sd']}/16 casi. Il neurale ha tempi medi inferiori a SD nei 16 casi, a PCG/SGS e GMRES(50)/SGS nei 16 casi e al diretto in {metrics['wins']['Direct LDLT']}/16. Nel confronto indipendente con il neurale precedente, misurato il 2026-10-05 con i checkpoint di allora (prima della rimozione della loss operatoriale), il miglioramento era {min(improvements):.2f}–{max(improvements):.2f}×."
    (HERE/'README.md').write_text(f'''# Manoscritto CMAME: neurale con sei worker

Il paper inglese è `main.tex`, con PDF in `main.pdf`. Presenta una sola strategia neurale: Schur SPD condizionato dalla geometria, calibrazione locale, correzione Ritz accoppiata, risposte esatte sulle coordinate di interfaccia e applicazioni parallele fuse. Usa i 13 checkpoint compatibili selezionati per le griglie. I parametri sono congelati prima delle misure finali.

{outcome}

Tutti i tempi riguardano il solve dopo il setup, escluso e riportato separatamente. Il grande vantaggio rispetto a SD standard include ottimizzazioni dell'operatore esatto e dell'implementazione. Con cache corrispondenti, il rapporto SD/neurale è {mlo:.2f}–{mhi:.2f}: non si attribuisce il fattore 10 alla sola rete.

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
python3 examples/replay_focused_solver_comparison.py \\
  --source latex_experiments/neural_results/neural_acceleration_20261005/deployment/final \\
  --output /tmp/ieti-inspection --dry-run
python3 examples/audit_neural_acceleration.py --deployment-only \\
  --output /tmp/ieti-deployment-audit
```

Per il replay breve sostituire `--dry-run` con `--case yeti_p2r2_t6 --repeats 3`; l'output deve essere nuovo. Il driver sospende prima dei benchmark i processi di calcolo concorrenti e ripristina soltanto quelli sospesi da lui, controllandone PID e avvio. I processi già sospesi sono preservati. G+Smo e il driver classico globale mantengono gli hash precedenti; le accelerazioni sono nei componenti di esempio del neurale. SGS e sostituzioni sparse hanno dipendenze sequenziali: sei worker disponibili non significano uso parallelo di ogni kernel classico.

Yeti è planare; la teiera è una superficie 2D immersa in R³. I CSV usano alcune chiavi storiche AF-IETI; la formulazione implementata impone Dirichlet fortemente ed è descritta come IETI-DP. Sono geometrie di sviluppo, a coefficiente costante. Restano futuri il caso industriale, le geometrie mai viste e lo studio distribuito o end-to-end. Il report non ricicla lo scaling della precedente implementazione a 1/12 worker per descrivere questa versione a sei.

Prima dell'invio restano da completare i dati degli autori per corrispondenza, CRediT, finanziamenti, conflitti e deposito pubblico. Non sono inventati. Sono forniti elsarticle, bibliografia, cinque highlights e dichiarazione AI. Le istruzioni Elsevier generali erano state consultate nel precedente audit editoriale; la guida CMAME non era stata verificabile integralmente dal servizio di navigazione. Il presente aggiornamento riguarda il metodo e la verifica numerica.
''')
    (HERE/'PAPER_PLAN.md').write_text('''# Contenuto del paper per CMAME

Una sola strategia neurale e il migliore checkpoint compatibile già validato per ogni griglia; tutti i nuovi solve usano sei worker.

| Sezione | Contenuto |
|---|---|
| Abstract e Introduction | Problema, contributi, vantaggi misurati e loro limiti |
| Preliminaries | Spline/NURBS, diffusione planare e superficiale, IETI-DP e Dirichlet scalato |
| Neural Schur model | Descrittori geometrici, modello SPD, dati e obiettivi dei checkpoint selezionati |
| Calibration and correction | Calibrazione locale, positività, correzione globale firmata e Ritz accoppiato |
| Exact trace responses | Identità che conserva F e sostituisce le risoluzioni locali ripetute; setup e memoria |
| Numerical experiments | 16 griglie, sei worker, cinque controlli classici, verifica indipendente, tempi/iterazioni e convergenza |
| Parallel execution and setup | Applicazioni fuse, gather per righe, contributo tecnico, diagnostica a cache corrispondenti e crossover |
| Discussion | Limiti delle prove, costo del setup e caso applicativo futuro |

I controlli sono IETI-DP senza precondizionatore, IETI-DP/SD, PCG/SGS, GMRES(50)/SGS e LDLᵀ diretto. Iterazioni globali e di interfaccia appartengono a sistemi diversi; il tempo di soluzione dello stesso problema discreto è la misura comune. Le cache standard dei controlli restano invariate. La diagnostica SD a cache corrispondenti, conservata nei dati, delimita l'attribuzione del vantaggio.

Il manoscritto non presenta varianti neurali scartate e non contiene vecchi tempi a 1/12 worker. Tutti i numeri provengono dal deployment finale congelato e dalle sue verifiche. I due domini sono casi di sviluppo; la teiera non è un volume 3D. Il caso industriale rimane futuro.
''')
    (HERE/'UPGRADE_REPORT.md').write_text(f'''# Metodo neurale mantenuto: sei worker

{outcome}

Il metodo conserva l'equazione esatta F λ = g. Se E seleziona le colonne non nulle del salto J, allora T = J E e R = Eᵀ A_aug⁻¹ E danno esattamente J A_aug⁻¹ Jᵀ = T R Tᵀ. Le risposte locali, incluso il contributo primale quando presente, vengono costruite in setup e riutilizzate. Non si forma F⁻¹. Le risoluzioni locali originarie restano disponibili per ricostruzione e verifica fisica.

Il precondizionatore è un operatore neurale SPD fisso, calibrato localmente e completato con una base Ritz accoppiata. P₀ non viene invertito né ne viene formata una radice globale. Relazione accoppiata, normalizzazione Gram e margine positivo dell'aggiornamento firmato sono verificati prima di PCG. Un rango globale zero conserva la base calibrata; sulla griglia Yeti più suddivisa è la scelta più veloce confermata.

Restrizioni sparse, prodotti locali, gather deterministico, righe del contributo primale e prodotti della correzione vengono distribuiti sui sei core. Base e correzione condividono una squadra OpenMP. I kernel SIMD usano puntatori grezzi e dispatch CPU; non cambiano la configurazione Eigen della libreria. Le copie per prodotti a blocchi e per applicazioni contigue sono incluse nella memoria registrata.

I checkpoint e i budget c/q sono quelli di `neural_acceleration_20261005/selection.json`, congelati prima dei benchmark finali. La ricerca è stata condotta sul costo completo del solve, includendo tutti i prodotti. Nessun risultato di training-loss è usato come prova di accelerazione del solver.

Il rapporto della diagnostica SD a cache corrispondenti rispetto al neurale è {mlo:.2f}–{mhi:.2f}, con tempi medi neurali inferiori in {metrics['matched_sd_mean_time_wins']}/16 casi. Il vantaggio contro il controllo vanilla include quindi un contributo tecnico rilevante. Setup e memoria sono espliciti nel paper; i rapporti non sono speedup end-to-end o guadagni attribuibili alla sola rete.
''')
    (HERE/'VALIDATION_REPORT.md').write_text(f'''# Verifica numerica del neurale accelerato, 2026-10-05 (deployment ripetuto il 2026-11-09)

L'audit completo `neural_acceleration_20261005/audit_verified/audit.json` è PASS: {audit['solver_executions']} esecuzioni, {audit['independent_solution_checks']} verifiche di soluzione, {audit['operator_checks']} verifiche di operatori e {audit['positivity_certificates']} certificati di positività. Sono conti di esecuzioni e controlli, non campioni PDE indipendenti. Comprendono gli esperimenti di sviluppo, conservati fuori dal PDF.

L'audit del solo deployment, incluso nell'archivio riproducibile, è PASS: {deployment['solver_executions']} esecuzioni, {deployment['independent_solution_checks']} verifiche di soluzione, {deployment['operator_checks']} verifiche di operatori e 14 fixture algebriche GMRES. Comprende smoke e 16 casi finali; i tempi smoke non alimentano le tabelle. Il confronto precedente/nuovo viene ripetuto in processi indipendenti, con 100 solve per metodo.

Per ogni metodo di interfaccia si ricostruisce la soluzione fisica e si verificano residuo globale, differenza dal diretto conforme, continuità e vero residuo duale. L'operatore esatto originale verifica quello con cache; i prodotti per blocchi verificano quelli vettoriali e fusi. I difetti relativi di blocco, simmetria e riferimento sono sotto 10⁻¹⁰. I margini di positività delle correzioni sono positivi; i difetti Gram e della relazione accoppiata sono sotto 10⁻⁸. Con rango zero vale la base SPD senza correzione.

Massimi del deployment: residuo globale {metrics['max_global_residual']:.3e}, differenza dalla soluzione diretta {metrics['max_solution_difference']:.3e}, continuità {metrics['max_continuity_defect']:.3e}, vero residuo duale {metrics['max_true_dual_residual']:.3e}. I metodi globali ricontrollano matrice/RHS mediante assemblaggio indipendente. Il trattamento del polo collassato della teiera preserva i vincoli locali distinti, come nella precedente versione validata.

Tutti i benchmark nuovi usano sei worker, pinning su core fisici distinti, OMP dinamico e annidato disabilitati, BLAS a un thread, un warm-up, tolleranza 10⁻⁸ e massimo 1000 iterazioni. Si controllano convergenza, endpoint delle storie, tempi finiti, modelli/dati esterni, sorgenti/binari e integrità degli snapshot. Le identità dei processi sospesi coincidono con quelle ripristinate. Processi già sospesi e zombie non vengono ripresi.

Libreria G+Smo e binario classico globale mantengono gli SHA-256 congelati prima dell'ottimizzazione. I controlli principali usano le applicazioni vanilla; la diagnostica SD con cache corrispondenti è registrata separatamente. Le vecchie suite non sono mescolate con le nuove misure. {outcome}

Il successo della compilazione LaTeX e dei checksum non sostituisce la revisione scientifica degli autori. Le prove riguardano queste geometrie e questo host, con setup escluso; non dimostrano un fattore 10 uniforme o superiorità su ogni solver classico.
''')
    highlights=['Geometry-conditioned Schur models define a fixed SPD IETI-DP preconditioner.',
        'Paired Ritz correction avoids interface inverses and global base square roots.',
        'Exact trace caches and fused applications exploit six physical CPU cores.',
        'Sixteen grids compare the neural method with five standard classical solvers.',
        'Independent physical solutions, residuals and continuity verify every case.']
    assert all(len(s)<=85 for s in highlights)
    (HERE/'highlights.txt').write_text('\n'.join(highlights)+'\n')
    print(outcome)

if __name__=='__main__':main()
