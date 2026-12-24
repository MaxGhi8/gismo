# Metodo neurale mantenuto: sei worker

Il rapporto SD standard/neurale è 3.56–108.39; supera 10 in 12/16 casi. Il neurale ha tempi medi inferiori a SD nei 16 casi, a PCG/SGS e GMRES(50)/SGS nei 16 casi e al diretto in 9/16. Nel confronto indipendente con il neurale precedente, misurato il 2026-10-05 con i checkpoint di allora (prima della rimozione della loss operatoriale), il miglioramento era 1.71–42.92×.

Il metodo conserva l'equazione esatta F λ = g. Se E seleziona le colonne non nulle del salto J, allora T = J E e R = Eᵀ A_aug⁻¹ E danno esattamente J A_aug⁻¹ Jᵀ = T R Tᵀ. Le risposte locali, incluso il contributo primale quando presente, vengono costruite in setup e riutilizzate. Non si forma F⁻¹. Le risoluzioni locali originarie restano disponibili per ricostruzione e verifica fisica.

Il precondizionatore è un operatore neurale SPD fisso, calibrato localmente e completato con una base Ritz accoppiata. P₀ non viene invertito né ne viene formata una radice globale. Relazione accoppiata, normalizzazione Gram e margine positivo dell'aggiornamento firmato sono verificati prima di PCG. Un rango globale zero conserva la base calibrata; sulla griglia Yeti più suddivisa è la scelta più veloce confermata.

Restrizioni sparse, prodotti locali, gather deterministico, righe del contributo primale e prodotti della correzione vengono distribuiti sui sei core. Base e correzione condividono una squadra OpenMP. I kernel SIMD usano puntatori grezzi e dispatch CPU; non cambiano la configurazione Eigen della libreria. Le copie per prodotti a blocchi e per applicazioni contigue sono incluse nella memoria registrata.

I checkpoint e i budget c/q sono quelli di `neural_acceleration_20261005/selection.json`, congelati prima dei benchmark finali. La ricerca è stata condotta sul costo completo del solve, includendo tutti i prodotti. Nessun risultato di training-loss è usato come prova di accelerazione del solver.

Il rapporto della diagnostica SD a cache corrispondenti rispetto al neurale è 0.97–2.93, con tempi medi neurali inferiori in 15/16 casi. Il vantaggio contro il controllo vanilla include quindi un contributo tecnico rilevante. Setup e memoria sono espliciti nel paper; i rapporti non sono speedup end-to-end o guadagni attribuibili alla sola rete.
