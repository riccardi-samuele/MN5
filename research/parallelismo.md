# Quanti agenti possono lavorare sulla stessa 5090?

20 dicembre 2026 · [Dati e profili](../PARALLEL_RESULTS.md) · [Verificatore](gruppi.py) · [Calcolatore](capacita.py)

**Oggi su MN5** sceglierei due slot per lavoro interattivo con più terminali e proverei quattro quando la coda è il problema principale. È stato dimostrato che quattro storie disgiunte da 262.144 token entrano contemporaneamente. Il primo esperimento oltre questo risultato è otto slot con 65.536 token di input per slot, poi 131.072. Tenere separata la prova da otto storie veramente profonde, che aumenta sia il costo di prefill sia il rischio di sottrarre troppo spazio agli esperti.

## Cosa si vuole massimizzare

- **Sessioni aperte.** Pi conserva ciascuna storia. Un client che sta aspettando un comando locale non occupa necessariamente uno slot. Un numero elevato di terminali può quindi condividere pochi slot.
- **Richieste ammesse.** Richiedono slot e memoria. Alcune elaborano ancora l'input, altre generano token. Nei test contare le due fasi separatamente.
- **Generazioni simultanee.** Per dimostrarle servono intervalli di decode sovrapposti, dimensione del batch e tempi dei singoli client. Il picco di `/slots` da solo mostra occupazione.
- **Incarichi corretti per ora entro una latenza obiettivo.** È il criterio proposto per scegliere la configurazione. Il numero di client che ricevono HTTP 200 è insufficiente.

Partire da **un solo processo** con la stessa politica di steering e lo stesso modello. Le sessioni restano private nel client, ma cache e servizio sono condivisi in un unico dominio di fiducia. MN5 usa loopback senza autenticazione. Usare [SSH](../remote.py) per un solo operatore. Per separare utenti con livelli di fiducia diversi servono isolamento e controllo accessi indipendenti. Due repliche sullo stesso dispositivo duplicano memoria statica e competono per CPU, bus e GPU. Con più schede confrontare una replica per GPU con il [partizionamento esperti di NInfer](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/mistral5.md#expert-parallelism). Quest'ultimo richiede avvio diretto senza i flag CPU/DMA di MN5. Con repliche instradare i ritorni sul processo che ha il prefisso quando la coda lo permette.

## Rianalisi dei dati

`python3 research/gruppi.py` ricostruisce 45 prove da [94 righe CSV](../benchmarks/parallel.csv). Il tempo del gruppo compare una volta per client. Per la velocità aggregata si sommano i token di ogni client e si divide per la somma dei tempi dei **gruppi**. Le mediane dei tempi usano le prove come unità. Le [10 risposte di recupero](../benchmarks/parallel-retrieval.json) sono marcate esatte. La coppia a freddo e la ripetizione riportano 70,755 e 2,828 secondi. Il rapporto 25,02× vale per quel caso di ripetizione esatta. Quelle due righe aggregate non conservano hash degli input e ID dei client per ricostruire indipendentemente l'abbinamento.

### Risposte da 2.048 token per client su prefissi residenti

| Profilo storico | Gruppi | Slot attivi in decode | Tempo mediano del gruppo | Token/s aggregati | Decode per richiesta |
|---|---:|---:|---:|---:|---:|
| Senza bozze | 1 | 2 | 23,10 s | 177,33 | 89,39–89,43 |
| MTP1 | 1 | 2 | 18,41 s | 222,51 | 112,28–116,00 |
| MTP2, `anchor` | 2 | 2 | 18,38 s | 222,80 | 112,69–116,19 |
| MTP2, `quad2048` | 1 | 4 | 35,91 s | 228,13 | 57,34–57,36 |

Due coppie eseguite una dopo l'altra ai tempi osservati richiederebbero 36,77 s, con le prime due già complete verso 18,4 s. Un gruppo di quattro finisce in 35,91 s. Circa 0,86 s di differenza sul totale a fronte di una lunga attesa aggiuntiva per i primi due. È una simulazione aritmetica. Gli ultimi due prompt, lo stato della cache e `--refresh-drafts` differiscono. I dati sono su EPYC 9334 con proiezione writer, i 208,06 tok/s singoli su EPYC 9754 e altro corpus. Ripetere sullo stesso host con quattro compiti identici fra configurazioni, permutandone l'ordine.

### Due client con arrivi diversi

Mediane del tempo dell'intera coppia in secondi. Fra parentesi il tempo mediano del più lento a mostrare il primo testo, contato dall'invio di ciascun client. Due prove per colonna di riferimento e tre per la colonna finale.

| Coppia | 1 slot | 2 originali | 2 `interactive` | Tempo coppia rispetto a 1 |
|---|---:|---:|---:|---:|
| Due domande brevi | 4,088 (2,624) | 3,380 (0,913) | 3,689 (1,004) | −9,76% |
| Arrivo di 32K mentre A scrive | 7,768 (5,716) | 7,795 (5,732) | 8,190 (5,947) | +5,43% |
| Prefisso comune di circa 32K | 7,898 (6,367) | 12,547 (10,911) | 7,677 (4,782) | −2,80% |

Il confronto più importante è fra **due slot originali e due interattivi**. Nel caso con prefisso condiviso la modifica risparmia il 38,81% del tempo. Sul breve aggiunge il 9,14%. A parità di importanza del tempo di coppia, se ci fossero soltanto richieste brevi e con prefisso comune, le mediane indicano un pareggio a circa il 6% di coppie con prefisso comune. Si ottiene da `0,309 / (0,309 + 4,870)`. È una sensibilità alle proporzioni del carico, senza valore di soglia statistica. In produzione ripetere sull'effettiva distribuzione dei turni Pi.

La protezione delle risposte quasi terminate riduce la pausa massima osservata nel caso misto da 366 a 25 ms rispetto allo stadio immediatamente precedente. Il lavoro complessivo resta leggermente più lento del limite del 5% proposto in [PARALLEL.md](../PARALLEL.md#reproducible-decision-protocol). Mantenere il profilo singolo come riferimento.

## Come aumentare il numero di slot

[MN5](../mn5.py#L264-L285) accetta 1, 2 o 4. Il [motore fissato](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/serve_options.cpp#L2331-L2348) e il [motore candidato](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/serve/serve_options.cpp#L2365-L2385) consentono un conteggio esplicito fino a **64** con `none` o `mtp`. Nano [rifiuta il valore `auto`](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/engine.cpp#L753-L766). Il limite del parser non dimostra l'avvio, il numero di decoder attivi né un servizio utilizzabile.

1. **Sul pin** ridurre insieme il massimo per slot e l'input dei client. Otto slot con 65.536 di input e 8.192 di uscita richiedono 4,433 GiB di stato FP8/MTP2. A 131.072 diventano 7,620 GiB, a 262.144 diventano 13,995. Con `plain` a 256K scendono a 10,994. Il [calcolo](contesto.md) esclude il resto del motore. Confrontare prima una coda su quattro slot con otto attivi allo stesso numero di lavori. Ridurre la finestra solo per un profilo annunciato separatamente.
2. **Con NInfer 2026-12-20.2** valutare il [ripiego automatico](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/mistral5_core.cpp#L251-L307). Se le sequenze non entrano neppure con il chunk minimo, la cache elastica degli esperti host o disco può lasciare un'area condivisa sufficiente per almeno una finestra intera. Controllare il messaggio `they share the attention caches` e la capacità risultante. Bozze automatiche, cache esperti fissa o budget esplicito cambiano la selezione. La condivisione si riferisce allo spazio disponibile, senza unire i dati di utenti diversi.
3. **Per rendere ripetibile la capacità** usare il [pool esplicito di pagine](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/memory.md#shared-kv-page-pool). Riserva l'intero budget all'avvio e toglie spazio alla cache degli esperti anche con client inattivi. La nuova release [prende in prestito memoria per blocchi ampi solo nel percorso elastico](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L638-L696). Controllare di nuovo ampiezza effettiva del prefill e TTFT. La tecnica di [PagedAttention](https://arxiv.org/abs/2309.06180) motiva la gestione a pagine, ma le regole del pool qui derivano dal codice di NInfer.

### Esempio verificabile, otto slot e un budget di 8 GiB

Assumo versione `47d3a96`, capacità per slot 1.048.576, FP8, MTP2 esplicito, niente lookup, 8.192 token richiesti in uscita, granularità di 2 MiB. Il [motore](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/sequence_core.cpp#L1114-L1137) prenota `min(C, P + O_effettivo + larghezza_verifica + 2)`. Il [pool](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/kv_page_pool.cpp#L76-L132) arrotonda a 256 posizioni e conta le pagine distinte occupate dai piani della singola sequenza. Non confonderlo con il [conteggio automatico](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L813-L827), che somma i singoli intervalli arrotondati. Per C=270.336, ad esempio, la finestra piena vale rispettivamente 1.684 e 1.700 MiB.

| Input per richiesta | Pagine in MiB con MTP2 | Richieste entro 8 slot | Pagine in MiB senza bozze | Richieste entro 8 slot |
|---|---:|---:|---:|---:|
| 32.768 | 260 | 8 | 208 | 8 |
| 65.536 | 476 | 8 | 384 | 8 |
| 131.072 | 876 | 8 | 704 | 8 |
| 262.144 | 1.692 | 4 | 1.360 | 6 |
| 524.288 | 3.324 | 2 | 2.672 | 3 |
| 1.040.384 | 6.528 | 1 | 5.248 | 1 |

Aggiungere al totale riservato 867,19 MiB di stato fisso per otto slot MTP2, 433,50 MiB senza bozze. In questo scenario sono **8,85 GiB** di stato MTP2 contro 51,85 GiB con tutte le finestre piene. La differenza è una rinuncia alla simultaneità garantita al massimo contesto. Un pool che non può contenere nemmeno uno slot pieno viene rifiutato. Le cifre sono limiti di ammissione da memoria, senza previsioni di velocità.

```bash
python3 research/capacita.py --capacity 1048576 --slots 8 --pool-mib 8192 --load 1040384:8192 262144:8192 32768:4096
python3 research/capacita.py --capacity 1048576 --slots 8 --pool-mib 8192 --load 1040384:8192 32768:4096 262144:8192
```

Nel primo ordine entra solo la prima richiesta. Restano 1.664 MiB. La seconda ne richiede 1.692 e blocca anche la terza da 238. Nel secondo ordine ne entrano due. È un effetto della [coda FIFO](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/sequence_core.cpp#L1182-L1217), simulata con pool inizialmente vuoto e nessun completamento. Se si osserva spesso questo caso, provare prima limiti di uscita più precisi per le chiamate brevi. Poi confrontare FIFO con ammissione di una richiesta corta che entra, limitando il numero di sorpassi e riservando una data di partenza alla più vecchia. Tale politica richiede sviluppo e prove di cancellazione. Non rigiocare automaticamente chiamate già inviate a strumenti.

## Procedura per cercare il massimo utile

### Primo confronto sul runtime installato

Avviare una sola configurazione alla volta su un nodo di prova. Per lo stock usare `./mn5-server --sessions 2` e poi quattro, confrontando `--draft plain` e `--draft mtp2`. Ripetere la migliore con la versione nativa, prima senza e poi con `--interactive`, tenendo invariato lo steering. Confrontare `--writers` solo in una campagna distinta. Su ciascuna configurazione usare gli stessi arrivi.

```bash
./mn5 --status
python3 parallel_checks.py
python3 parallel.py --runs 3
python3 parallel.py --deep ~/.cache/mn5/corpus.txt --clients 2
python3 parallel.py --deep ~/.cache/mn5/corpus.txt --clients 2 --sustain --tokens 2048
```

Sostituire 2 con 4 nei due test profondi solo quando la capacità è quattro. Controllare `peak_active` nel recupero, i contatori finali di riuso e il batch registrato nel log durante la generazione. [Il test di durata](../parallel.py#L130-L161) include nel tempo comune l'HTTP e il prefill residuo, ma esclude il caricamento iniziale. La sua barriera sincronizza le richieste, non prova una generazione simultanea. [Il test di disconnessione](../parallel_checks.py) si ferma a quattro slot e simula gli strumenti. Per la prova finale usare anche client Pi distinti, con risultati degli strumenti e attese reali.

### Oltre quattro

Per un avvio di laboratorio usare il comando del [capitolo prestazioni](prestazioni.md#prove-fuori-dal-launcher) col binario stock verificato e le seguenti **sostituzioni**. Non aggiungere flag duplicati. Eseguire senza altri carichi sul dispositivo. Ogni avvio deve dichiarare sul log la capacità prevista.

| Prova | Revisione | Opzioni di capacità e bozze da usare |
|---|---|---|
| Otto brevi | Pin, poi candidata | `--max-concurrency 8 --max-context 73728 --spec none`, togliendo i parametri delle bozze |
| Otto intermedie | Stessa | `--max-concurrency 8 --max-context 139264 --spec none` |
| Otto da 256K | Stessa, se le precedenti passano | `--max-concurrency 8 --max-context 270336 --spec none`, verificare se interviene il ripiego |
| Una lunga e altre brevi | Solo candidata | `--max-concurrency 8 --max-context 1048576 --kv-page-budget 8192 --spec mtp --draft-tokens 2 --draft-min-p 0.5` |
| Oltre otto | Solo dopo aver misurato utilità e margine | 12, 16, 24, 32, eventualmente 48 e 64 a 40.960, prima senza bozze. Fermarsi alla perdita di utilità, anche in assenza di OOM |

Per ogni riga confrontare poi il profilo opposto di bozze. Nel confronto dei pool usare la stessa capacità e misurare anche senza pool. Non dare per scontato che l'area riservata sia gratuita. Con [la politica MTP](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/sequence_core.cpp#L2390-L2398) due o tre decoder verificano al massimo una bozza per richiesta, quattro o più nessuna. Quando il gruppo si svuota MTP può tornare utile. La scelta dipende dal tempo effettivo trascorso con uno, due, tre o più decoder. Nel test CPU [check_parallel.cpp](../native/check_parallel.cpp) ricompilato contro il pin con la patch, il carico sintetico passa da 0 a 7.209 passi semplici su 8.192 dopo il cambio di convenienza. È un controllo del meccanismo `--refresh-drafts`. [Nightjar](https://arxiv.org/abs/2512.22420) suggerisce di contare anche la memoria sottratta alla concorrenza. Servono misure GPU prima di abilitare il refresh.

[concorrenza.py](concorrenza.py) invia **un gruppo** di 1–64 richieste testuali, anche più degli slot, contro il solo server locale specificato. Non avvia istanze. Le tre configurazioni qui sotto hanno superato una prova HTTP simulata a otto client. Per le ultime due preparare il corpus pubblico nel percorso standard. Usare `--port 8080` sul server MN5 ordinario.

```bash
python3 research/concorrenza.py --port 8091 --clients 8
python3 research/concorrenza.py --port 8091 --clients 8 --chars 64000
python3 research/concorrenza.py --port 8091 --clients 8 --chars 64000 --shared
```

Il parametro `--chars` conta caratteri, qui 64.000 per client. Il server comunica i token reali con `usage`. La prova usa uno snapshot distinto oppure un prefisso comune nuovo e marcatori differenti nelle istruzioni. Controlla prima riga, presenza di marcatori altrui anche nel ragionamento, fine dello stream e budget raggiunto. Rimuove il testo prima di produrre JSON. Se fallisce uno stream manca la velocità aggregata. Se c'è uno stop anticipato o un marcatore errato, il programma esce con errore dopo la stampa. Contare l'insuccesso e non promuovere quel tasso come risultato a lunghezza fissa. Il primo testo può essere un delta di spazi. `peak_visible` conta intervalli fra primo e ultimo delta di contenuto, incluse eventuali pause. Il batch server resta necessario per dimostrare la sovrapposizione di calcolo. Confrontare anche il costo di serializzazione del client prima della barriera, escluso dall'intervallo di invio.

### Controlli operativi e criterio di arresto

1. **Risorse.** Registrare RAM libera, limite cgroup, pagine bloccate, VRAM fisica e picchi, thread, numero di descrittori e log delle sequenze. Il budget host di riferimento per i prefissi è [8 GiB](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/include/ninfer/base.h#L57-L71), distinto dalle pagine GPU. Una singola immagine completa FP8/MTP a 262.144 occupa circa 1.659 MiB prima della condivisione. Otto storie disgiunte di ritorno dagli strumenti possono superare anche una cache host adeguata a quattro. [Il server HTTP](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/serve/http_server.cpp#L380-L392) con 64 slot e 64 attese prevede 129 worker di base e fino a 64 ulteriori per le connessioni, oltre al motore.
2. **Carico realistico.** Oltre alle partenze simultanee, riprodurre le stesse sequenze di arrivi a orari fissati indipendenti dal tempo di risposta. Aumentare richieste al secondo gradualmente, registrando anche coda e rifiuti. Alternare strumenti da 1, 5 e 30 s, prefissi modificati, interruzione, ripresa dopo compattazione e un agente lungo contro arrivi brevi continui. [Autellix](https://arxiv.org/abs/2502.13965) motiva il tempo per incarico, [Sarathi-Serve](https://arxiv.org/abs/2403.02310) il controllo dell'interferenza durante il prefill. Per il ritorno da uno strumento misurare le posizioni da ricalcolare dopo l'ultimo checkpoint esatto prima di sperimentare [FrontierReplay](https://arxiv.org/abs/2611.26020).
3. **Isolamento.** Prima di usare più di quattro slot per incarichi reali, estendere anche le prove di strumenti e disconnessioni oltre quattro. Provare saturazione, HTTP 429, scadenza in coda, annullamento prima e dopo l'ammissione, una risposta superstite e il riuso dello slot. Verificare che ogni client riceva solo i propri dati. Nessuna prova sintetica sostituisce la separazione fra utenti.
4. **Decisione.** Per ogni capacità provare anche un solo client. Richiedere almeno il 90% della velocità a macchina dedicata, nessun errore di isolamento o troncamento silenzioso e progresso del lavoro lungo. Come primo limite interattivo usare p95 della pausa visibile massima per risposta inferiore a 500 ms e mediana di completamento misto entro +5% dal riferimento. Provare almeno tre avvii per scartare regressioni evidenti. Confermare i finalisti con almeno 30 gruppi per classe su più avvii, poi allargare per stimare le code della distribuzione. Riportare massimo, p95 e incertezza fra avvii.
5. **Quando fermarsi.** Contare incarichi corretti entro la scadenza divisi per durata totale. Se alzare gli slot non aumenta questo valore o peggiora oltre soglia il client più lento, tenere il conteggio inferiore e aumentare solo le sessioni che attendono fuori dal motore. Se gli incarichi sono indipendenti, confrontare con l'aggiunta di una seconda replica su un'altra scheda a costo totale per soluzione, mantenendo costanti i test di qualità.
