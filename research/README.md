# MN5 su una RTX 5090. Dove investire la prossima ora di GPU

**[Secondo studio · Nuove prove su Pi, cold start, qualità e memoria](secondo.md)**

La seconda edizione estende le prove a dieci sezioni di CPython, confronta 240 scenari di lettura, aggiunge un banco di qualità in italiano e ricalcola i limiti con NInfer 2026-12-20.3. Il testo seguente conserva il riferimento iniziale.

Studio del 20 dicembre 2026 · [MN5 di riferimento](https://github.com/riccardi-samuele/MN5/tree/b80161f) · Mistral 5 Nano Preview · NInfer-all `03df1d0` · una RTX 5090 da 32 GB con esperti in RAM · terminale, API locale e Pi.

**La prima ottimizzazione da provare per un agente di coding è evitare di rielaborare la storia dopo ogni strumento.** Per una domanda su un repository appena aperto pesa soprattutto il tempo al primo token. Se si cambia spesso macchina, predisporre i pesi può far guadagnare minuti prima ancora che inizi l'inferenza. Per un problema difficile, il primo intervento è rendere verificabile il livello di ragionamento richiesto al modello. Sono obiettivi diversi e richiedono misure diverse.

Il lavoro è diviso in cinque capitoli e un approfondimento con prove su Pi. Le misure GPU sono quelle archiviate nel progetto o attribuite a un autore esterno. Le nuove misure sono offline. Gli strumenti aggiunti vivono in questa directory. Il launcher, i pesi, l'estensione e i valori predefiniti restano invariati.

| Obiettivo | Che cosa sappiamo | Prima prova che può cambiare la decisione |
|---|---|---|
| [1. Prestazioni](prestazioni.md) | Sei richieste a 256K con 4.096 token generati. 208,06 tok/s di decode. Il 62,7% dei 53,09 s lato client precede il primo token | Confrontare due motori con blocco 2.048. Poi 4.096 e 8.192 sulla release candidata. Sui turni caldi profilare invece MTP, CPU e PCIe |
| [2. Cold start](avvio.md) | 61,11 GB di pesi. Una preparazione a cache vuota ha richiesto 537,06 s. Una verifica SHA completa a file presente 49,30 s | Conservare disco e runtime. Misurare ripartenza con verifica completa e con ricevuta su disco locale fidato. Cronometrare fino alla prima risposta utile |
| [3. Qualità del modello](qualita.md) | Pi 0.82.1 col profilo del repository riduce `max` a `high` prima dell'invio. La proiezione writer cambia i rifiuti. Manca una prova di superiorità sui compiti | Esporre il livello effettivo in un profilo temporaneo. Confrontare `high`, `max` e tentativi con verifica a uguale budget, partendo senza steering |
| [4. Contesto](contesto.md) | Limite nativo 1.048.576. Il servizio MN5 offre 270.336 per slot. Una singola finestra da 1M ha un costo stimato di 6,48 GiB di stato FP8/MTP2 | Provare 512K e 1M, prima lettura esatta poi collegamento di indizi lontani e patch multi-file. Misurare anche il limite del client |
| [5. Parallelismo](parallelismo.md) | Quattro storie da 256K dimostrate. Con 2.048 token per client e prefissi residenti, circa 223 tok/s complessivi a due e 228 a quattro | A parità di lavori confrontare coda a due e quattro slot. Per otto partire da 64K. Valutare il pool di pagine per lunghezze miste |
| [Pi e riuso](pi.md) | Su una storia sintetica di 24 letture, 20 invii modificano il testo già trasmesso. Un prototipo a soglia lo fa due volte | Registrare prefisso ripristinato dal server, errori su righe centrali, riletture e tempo al completamento con due agenti |

## Quale configurazione sceglierei oggi

| Uso | Punto di partenza | Motivo e limite |
|---|---|---|
| Una chat, uso quotidiano | `./mn5-server`, 1 slot, FP8, MTP2, DMA automatico, 12 thread | È il controllo più semplice da riprodurre. Per testi brevi usare inizialmente effort basso |
| Una richiesta difficile | `./mn5 --effort high -n 8192`, poi la stessa con `--effort max` | Il terminale invia il livello scelto. L'uscita include ragionamento e risposta. Confrontare il risultato verificato |
| Due agenti con repository comune | `./mn5-server --sessions 2 --interactive` dopo la [build nativa](../STEERING.md#build-on-the-gpu-host) | Ipotesi per autoconsumo, da confrontare con `--sessions 2`. Le prove storiche interattive usavano anche `--writers`. Senza steering la prestazione va riconfermata |
| Quattro attività indipendenti | `./mn5-server --sessions 4` in una prova dedicata, poi variante nativa | Utile se la coda domina. Nel test storico per client si scende da 113–116 a circa 57 tok/s. Misurare quando termina il primo lavoro e quando termina l'ultimo |
| Studio di un intero corpus | Un processo di prova a 512K e poi 1M con un solo slot | [Istruzioni e controlli](contesto.md#prove-ripetibili). Riportare la finestra effettivamente utile, anche se inferiore al massimo accettato |
| Avvii frequenti su GPU a noleggio | Volume persistente, runtime e build preparati, un server con più client | Usare `--trust-cache` solo quando è accettabile fidarsi dei metadati locali. Il processo deve comunque caricare il modello. Confrontare costo del volume e tempo GPU risparmiato |

I profili proposti rispondono a esigenze diverse. Cambiare da una configurazione all'altra richiede un riavvio e perde i checkpoint in memoria. Scegliere una politica per la sessione prima di caricare il repository.

## Le tre interazioni più importanti

**Ridurre il testo può aumentare il lavoro.** Sulle 24 letture di CPython, ricomprimere ogni volta richiederebbe 707.552 token cumulativi di testo degli strumenti anche con ripristino ideale del massimo prefisso del turno precedente. Con una soglia di ricompressione si scende a 259.877, conservando integra ogni nuova lettura. Il picco sale da 71.179 a 94.386 token. Senza riuso la variante a soglia elabora il 25,4% di testo in più. Il vantaggio dipende dalla cache realmente disponibile. [Metodo e altre due storie](pi.md#quanto-prefisso-rimane-invariato).

**Un contesto più grande sottrae memoria agli esperti.** Ridurre i passaggi tra CPU e GPU può contare più della capacità nominale. A 1M passare da MTP2 a MTP1 libera appena 27 MiB, spegnere MTP libera circa 1,30 GiB per slot. Con quattro decoder il motore già sospende le bozze. Verificare anche la fase in cui gli agenti tornano dagli strumenti uno alla volta.

**Un agente che pensa più a lungo può rallentare gli altri.** Per la qualità usare la quota di problemi con soluzione verificata. Per il servizio usare problemi corretti completati entro una scadenza per ora di GPU. Esempio di confronto a parità di 8.192 token complessivi, una generazione lunga contro due da 4.096 selezionate con test. Se un secondo modello sceglie la risposta, includere anche quel costo. Registrare errori e risposte tagliate. Due delle sei generazioni del benchmark originale hanno consumato 4.095 token in ragionamento.

## Ordine di lavoro e criteri per procedere

1. **Prima di prenotare la GPU.** Congelare modello, binari, revisioni, host, domande, orari di arrivo simulati e test di accettazione. Preparare corpus, pesi verificati e build. Usare [la sonda Pi](pi_probe.py) per controllare i livelli e [il calcolatore](capacita.py) per scartare combinazioni incompatibili. La macchina usata per lo studio non disponeva di un runtime NVIDIA utilizzabile. Non è stato attivato alcun noleggio.
2. **Riprodurre il controllo.** Primo avvio, `/v1/models`, prima risposta breve, strumento simulato, controllo di recupero e tre domande CPython da 256K. Separare tempo di caricamento, prefill, ragionamento, prima risposta utile e fine. Il confronto pubblico per il vettore è [206,10 contro 204,22 tok/s](../STEERING.md#rtx-5090-results) e include uno stop anticipato. I 208,06 usano anche materiale privato e non sono una soglia da imporre a CPython.
3. **Isolare le cause.** Scegliere una sola famiglia di esperimenti per volta. Per sessioni brevi su macchina nuova privilegiare il disco. Per agenti che iterano misurare prima il riuso, poi il prefill, infine bozze e thread. A 256K secondo i tempi storici persino accelerare il decode del 10% vale circa 1,8 s. Riutilizzare i pesi o il prompt interessa un'altra parte del tempo.
4. **Proteggere la qualità.** Eseguire i problemi brevi a risposta esatta, i casi italiani, strumenti e una patch prima di ampliare il campione. Una risposta vuota, un ID di un'altra sessione o un troncamento silenzioso interrompono la promozione. Provare approssimazioni numeriche solo contro un controllo a pari template e precisione nota.
5. **Aumentare gradualmente profondità e parallelismo.** Un solo slot a 512K e 1M. Due e quattro a 256K. Otto con contesti minori. Poi lunghezze miste e ritorni da strumenti su pool esplicito. Non eseguire il prodotto cartesiano di tutte le varianti. Portare alla fase successiva solo i profili che migliorano il lavoro corretto entro i vincoli.
6. **Confermare sul carico reale.** Alternare A/B e B/A su più avvii. Raggruppare per problema, host e avvio. Mostrare differenza appaiata e intervallo, oltre a mediana, p95 e massimo. Come regola di lavoro, un miglioramento sotto il 5% richiede più prove prima di giustificare una patch. Usare vincoli più stretti dove l'errore è costoso. I capitoli indicano prove di esclusione e criteri di conferma. Le soglie proposte sono modificabili.

Per stimare il costo della campagna usare `Σ(tempo di istanza fatturato × tariffa) + disco + trasferimenti`, poi dividere per gli incarichi corretti. Come ordine di grandezza, 36 richieste a 53,09 s occuperebbero circa 32 minuti di sola esecuzione. La conferma a due profili aggiunge avvii, verifiche, strumenti e recuperi. La velocità di `plain` può essere diversa. Una prova pubblica o uno studio a 1M richiedono un preventivo misurato a parte.

## Passare alla release nuova senza confondere le cause

Ho confrontato [il pin 03df1d0](https://github.com/iamwavecut/ninfer-all/tree/03df1d06a62860dc10dacfdbb822c17b4684e7e3), la [release 2026-12-20.2](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-20.2) e, per la memoria, [94c6e4c](https://github.com/iamwavecut/ninfer-all/tree/94c6e4c0b5d212772e205a7cab1fabad74828230). Il confronto principale è sul tag rilasciato. L'aggiornamento introduce abbastanza differenze da meritare un esperimento separato.

| Passo | Cosa mantenere fisso | Perché |
|---|---|---|
| Stock contro stock | Stesso artefatto, un solo slot, FP8, chunk 2.048, lookup disattivato, MTP esplicito, stesso prompt e uscita, DMA e thread | Isola l'insieme dei cambi del motore. Confrontare anche template reso e comportamento sui turni precedenti |
| Solo release candidata | Alzare il chunk, poi cambiare una sola fra lookup, MTP adattivo e modalità di cache | Isola ogni leva e misura eventuali regressioni a carico misto |
| Porting nativo | Prima la parità con patch disabilitate, poi scheduler, infine una sola proiezione per confronto | Le modifiche allo scheduler possono cambiare le lunghezze e quindi la velocità. Verificare anche la correttezza CUDA |

Controllo statico degli agganci di [native/build.py](../native/build.py) sugli snapshot originali. Nel pin corrispondono tutte le stringhe. Nella candidata ritrovo le dieci sostituzioni di `sequence_core.cpp` e quella di `mtp_adaptive.h`, ma solo sei delle otto di `executor.cpp`. Mancano entrambe le vecchie chiamate `kernels::write` per mixer e FFN. Verificare il percorso di scrittura differita, i percorsi a blocchi e quelli fusi del [nuovo esecutore](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp). L'esistenza di una stringa non garantisce equivalenza semantica. Anche la procedura di verifica di versione, archivio e binario resta legata alla release originaria. Conservare il riferimento finché il candidato non supera le prove.

## Strumenti e riproducibilità

Da eseguire dalla radice di MN5. I primi comandi leggono le misure archiviate o calcolano scenari. La sonda Pi crea profili temporanei e usa solo un risponditore locale. Le prove di generazione sono descritte nei capitoli e richiedono un server di test separato.

```bash
python3 benchmarks/verify.py
python3 benchmarks/check_steering.py
python3 research/gruppi.py
python3 research/capacita.py --capacity 1048576 --slots 8 --pool-mib 8192 --load 1040384:8192 262144:8192 32768:4096
python3 research/pi_probe.py
PI_TEST_BIN="$(command -v pi)" python3 -m pytest -q
node --experimental-strip-types --test tests/pi-context.test.mjs
```

| Strumento | Dati e requisiti |
|---|---|
| [gruppi.py](gruppi.py) | Ricostruzione delle prove parallele e controlli di coerenza sui file storici |
| [capacita.py](capacita.py) | Stato delle sequenze e ammissione simulata con budget KV esplicito |
| [pi_probe.py](pi_probe.py) | Confronto di due profili reali su un risponditore simulato, con CLI Pi 0.82.1 |
| [prefissi.py](prefissi.py) | Replay dell'estensione con Node e Tekken. [Dipendenze e comandi](pi.md#riproduzione) |
| [legami.py](legami.py) | Un compito a tre indizi per richiesta. [Metodo](contesto.md#domanda-a-più-passaggi) |
| [concorrenza.py](concorrenza.py) | Un gruppo di stream con marcatori e carico disgiunto o comune. [Metodo](parallelismo.md#oltre-quattro) |

Per ogni risultato da conservare annotare revisione MN5, runtime e hash dell'artefatto, GPU e limite di potenza, CPU e NUMA, RAM disponibile, PCIe sotto carico, cache iniziali, numero di sequenze, ID del compito, ordine e semi, budget effettivi, token freschi e riusati, tempi client e server, risposta visibile, esito e motivo di arresto. Per confronti pubblici esportare i soli dati sintetici o aggregati. Tenere privati log grezzi, contenuto delle sessioni e sorgenti riservati.
