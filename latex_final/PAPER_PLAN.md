# Contenuto del paper per CMAME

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
