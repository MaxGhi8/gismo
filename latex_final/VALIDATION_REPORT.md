# Verifica numerica del neurale accelerato, 2026-10-05 (deployment ripetuto il 2026-11-09)

L'audit completo `neural_acceleration_20261005/audit_verified/audit.json` è PASS: 656 esecuzioni, 2314 verifiche di soluzione, 3208 verifiche di operatori e 619 certificati di positività. Sono conti di esecuzioni e controlli, non campioni PDE indipendenti. Comprendono gli esperimenti di sviluppo, conservati fuori dal PDF.

L'audit del solo deployment, incluso nell'archivio riproducibile, è PASS: 36 esecuzioni, 144 verifiche di soluzione, 108 verifiche di operatori e 14 fixture algebriche GMRES. Comprende smoke e 16 casi finali; i tempi smoke non alimentano le tabelle. Il confronto precedente/nuovo viene ripetuto in processi indipendenti, con 100 solve per metodo.

Per ogni metodo di interfaccia si ricostruisce la soluzione fisica e si verificano residuo globale, differenza dal diretto conforme, continuità e vero residuo duale. L'operatore esatto originale verifica quello con cache; i prodotti per blocchi verificano quelli vettoriali e fusi. I difetti relativi di blocco, simmetria e riferimento sono sotto 10⁻¹⁰. I margini di positività delle correzioni sono positivi; i difetti Gram e della relazione accoppiata sono sotto 10⁻⁸. Con rango zero vale la base SPD senza correzione.

Massimi del deployment: residuo globale 8.336e-08, differenza dalla soluzione diretta 3.445e-07, continuità 2.897e-08, vero residuo duale 9.923e-09. I metodi globali ricontrollano matrice/RHS mediante assemblaggio indipendente. Il trattamento del polo collassato della teiera preserva i vincoli locali distinti, come nella precedente versione validata.

Tutti i benchmark nuovi usano sei worker, pinning su core fisici distinti, OMP dinamico e annidato disabilitati, BLAS a un thread, un warm-up, tolleranza 10⁻⁸ e massimo 1000 iterazioni. Si controllano convergenza, endpoint delle storie, tempi finiti, modelli/dati esterni, sorgenti/binari e integrità degli snapshot. Le identità dei processi sospesi coincidono con quelle ripristinate. Processi già sospesi e zombie non vengono ripresi.

Libreria G+Smo e binario classico globale mantengono gli SHA-256 congelati prima dell'ottimizzazione. I controlli principali usano le applicazioni vanilla; la diagnostica SD con cache corrispondenti è registrata separatamente. Le vecchie suite non sono mescolate con le nuove misure. Il rapporto SD standard/neurale è 3.56–108.39; supera 10 in 12/16 casi. Il neurale ha tempi medi inferiori a SD nei 16 casi, a PCG/SGS e GMRES(50)/SGS nei 16 casi e al diretto in 9/16. Nel confronto indipendente con il neurale precedente, misurato il 2026-10-05 con i checkpoint di allora (prima della rimozione della loss operatoriale), il miglioramento era 1.71–42.92×.

Il successo della compilazione LaTeX e dei checksum non sostituisce la revisione scientifica degli autori. Le prove riguardano queste geometrie e questo host, con setup escluso; non dimostrano un fattore 10 uniforme o superiorità su ogni solver classico.
