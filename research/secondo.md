# MN5 su RTX 5090, secondo studio

20 dicembre 2026 · [Prima edizione](README.md) · [Punto di partenza](https://github.com/riccardi-samuele/MN5/tree/3d2b445) · [Risultati delle letture](turni.csv)

**Per lavorare su codice con Pi proverei prima a raggruppare le letture indipendenti.** Su dieci storie di 24 letture, quattro file per turno hanno richiesto 7 invii al posto di 25, conservando il contenuto completo di ogni file alla prima presentazione. Questa scelta riduce il lavoro stimato anche se la cache del server è inefficace. Per il servizio con più agenti, la prima variabile da misurare è quante storie diventano profonde nello stesso momento.

Quattro agenti di ricerca hanno riesaminato il lavoro precedente. La nuova campagna usa Pi, CPython, il tokenizer pubblico, codice C++ del motore e artefatti sintetici. Le misure GPU del progetto restano quelle storiche. La macchina di analisi era priva di dispositivo NVIDIA utilizzabile. Non ho avviato noleggi, trasferito i pesi o cambiato il servizio. Le prove con risposte simulate verificano il banco e il comportamento del client. Restano aperti i risultati di Nano su latenza, accuratezza e capacità sostenuta.

## Cosa cambia nei cinque obiettivi

| Obiettivo | Risultato che modifica la decisione | Azione proposta |
|---|---|---|
| [1. Prestazioni](turni.md) | Con l'estensione attuale quattro letture da 24.000 caratteri in un turno riducono del 67,59–72,67% il prefill stimato rispetto a una per volta, a seconda del riuso. A otto, metà delle letture arriva già abbreviata | Tenere il gruppo entro il margine recente di 96.000 unità UTF-16. Provare gruppi più grandi con la variante che protegge l'ultimo turno. Misurare i secondi alla soluzione |
| [2. Cold start](avvio2.md) | Il download del runtime ha occupato 473 dei 537,06 s della prova storica. Mantenendo quel ramo invariato, ottimizzare solo i pesi può recuperare al massimo 64,06 s | Predisporre anche il runtime. A file già presenti raggruppare le prove equivalenti con un solo comando. Verificare su quale percorso il launcher usa la ricevuta |
| [3. Qualità e ragionamento](qualita2.md) | Pi 0.82.1 oggi invia `high` quando si chiede `max`. Con `off` omette il livello e il template può usare ancora `high`. Il banco distingue 90 coppie di problemi, con un dato decisivo diverso per ciascuna coppia | Per controllare l'effort usare direttamente terminale o API. Confrontare `low`, `high` e `max` a parità di limite. Contare le coppie entrambe corrette e i secondi per soluzione |
| [4. Contesto](capacita2.md) | Su testi della stessa lunghezza il consumo massimo varia quasi del doppio. Una finestra singola da 1M ha margine nel modello di memoria. Quattro finestre da 1M con MTP2 superano il budget con i pesi stimati | Provare prima una storia a 512K e 1M con [indizi lontani](contesto.md#domanda-a-più-passaggi). Per i gruppi dimensionare sulla distribuzione dei picchi in token |
| [5. Parallelismo](capacita2.md#stati-condivisi-nella-release-2026-12-203) | NInfer 2026-12-20.3 riduce la memoria fissa stimata con MTP2 di 352 MiB a otto slot e 786 MiB a sedici. Con il budget ipotizzato diventa plausibile una finestra piena più quindici brevi | Provare condivisione automatica e poi pool esplicito. Per esplorare il limite, confrontare otto input da 262.144 e sedici da 131.072 senza bozze, dopo prove più corte |

## Quale profilo scegliere per primo

| Carico | Primo controllo | Cosa farebbe cambiare scelta |
|---|---|---|
| Domanda singola a contesto lungo | Servizio MN5 attuale, un solo slot. Separare tempo al primo token e alla prima risposta visibile | Se prevale la lettura del prompt, provare le dimensioni di prefill della [prima ricerca](prestazioni.md). Se prevale la generazione, confrontare le bozze e la CPU a testo e lunghezza controllati |
| Due agenti sullo stesso codice | Due slot e gruppi di letture indipendenti. Confrontare il server standard e il nativo interattivo con identico steering | Se prevalgono domande brevi e disgiunte il nativo potrebbe aggiungere latenza. Registrare prefisso recuperato e pause mentre l'altro agente rilegge una storia |
| Quattro lavori contemporanei | Confrontare due coppie in coda e quattro richieste attive | Nei [dati storici](parallelismo.md#risposte-da-2048-token-per-client-su-prefissi-residenti) il guadagno simulato sul completamento dell'ultimo è solo 0,86 s, mentre il primo gruppo può terminare molto prima con due slot. Provare gli stessi quattro lavori in entrambi i regimi |
| Otto agenti che usano strumenti | Sul candidato partire da 64K, poi 128K, prima condivisione automatica. Se serve un limite esplicito, provare 8 GiB KV e verificare la coda | [Con gruppi da quattro e MTP2](turni.md#quanto-contesto-rimane-per-gli-altri-agenti), il testo integrale entra in 8 combinazioni su 45, la variante protetta in 45. Otto copie della storia più pesante superano il budget anche con la variante protetta |
| Una ricerca lunga insieme ad agenti brevi | Una storia con 1.040.384 token di input e 8.192 di uscita. Sette aggiuntive da 65.536 più 8.192, poi quindici da 32.768 più 8.192 | A sedici, con MTP2, il pool calcolato di 10.428 MiB supera di 310 MiB il budget stimato della .2 e rientra di 476 MiB in quello della .3. Scartare se il picco misurato consuma il margine o il traffico verso gli esperti rallenta troppo il servizio |

I casi da otto e sedici richiedono un esperimento con NInfer separato. Oggi [MN5 espone uno, due o quattro slot](../mn5.py#L264-L285). Il massimo locale dimostrato rimane [quattro storie indipendenti da 256K](../PARALLEL_RESULTS.md#four-slots). L'uso di una finestra da un milione di token per risolvere un problema unico richiede una verifica propria.

## Come spenderei le prime prove GPU

1. **Preparare e riprodurre.** Conservare runtime, modello verificato e corpus su un volume adatto. Cronometrare separatamente la disponibilità dell'host, le verifiche e il caricamento. Ripetere il riferimento del pin senza steering. Le sei prove `smoke` nello stesso ordine si possono eseguire con un solo `run`, risparmiando cinque verifiche complete. Ai tempi storici la differenza stimata è 246,52 s. Questo vale per il gruppo di benchmark, senza effetti sull'avvio di una singola chat.
2. **Isolare il riuso.** A cache iniziale controllata confrontare un file per turno e quattro, quindi la protezione del nuovo gruppo. Usare le sezioni 0 e 5. Il [replay](turni.md#verifica-su-un-server-di-prova) richiede un solo token per turno. Confrontare token nuovi e tempo cumulativo. Se il guadagno si conferma, ripetere su un compito vero con un test che dipende da una riga centrale.
3. **Controllare la qualità prima di pagare per un campione grande.** Cominciare con 18 richieste a parità di budget. Verificare l'effort nel template, gli stop e le risposte visibili. Solo se il banco discrimina, lanciare il [piano da 540 richieste](qualita2.md#3-eseguire-il-confronto-e-ricalcolarlo-offline). Al limite di 8.192 token sono 4.423.680 token di uscita. Anche ipotizzando 200 token/s costanti in sequenza sarebbero circa 6 ore e 9 minuti di sola generazione a budget pieno. Stimare il preventivo dai token davvero generati nel pilota.
4. **Separare prestazioni del motore e costo delle nuove opzioni.** Confrontare il pin originale e la [release 2026-12-20.3](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-20.3) a parametri espliciti uguali. Per attribuire un effetto alla [memoria condivisa fra verifiche](https://github.com/iamwavecut/ninfer-all/blob/28179d612263a4f756d507947fef58e177e11abf/src/runtime/contract/draft_round.h), aggiungere il controllo .2 con MTP2 e senza bozze. Le scritture personalizzate di MN5 richiedono ancora un adattamento. Evitare di cambiare il pin per la sola presenza del nuovo tag.
5. **Aumentare carico e profondità.** Calibrare il bilancio di memoria contro i log. Provare una storia profonda, più storie brevi, poi il caso misto, separando gli avvii. Verificare l'isolamento tra richieste, quante generazioni si sovrappongono davvero, il tempo perso in coda e il numero di lavori corretti per ora entro una scadenza dichiarata. Ripetere le migliori configurazioni invertendo l'ordine.

**Criterio di scelta.** Registrare per ogni esperimento obiettivo primario, costo massimo e regressioni inaccettabili. Se un profilo aumenta i token al secondo ma introduce riletture, risposte tagliate o una coda più lunga, confrontare il tempo al primo risultato verificato e il costo del gruppo completo. Una capacità nominale maggiore che rallenta ogni turno breve ha senso solo quando serve a completare incarichi altrimenti impossibili.

## Ripetere senza GPU

I primi quattro comandi usano solo la libreria standard e i dati versionati. Il quinto richiede la CLI Pi 0.82.1 e usa un risponditore su loopback. Le dipendenze per il controllo C++ e il replay completo sono descritte nel [metodo](turni.md#riproduzione).

```bash
python3 research/incroci.py
python3 research/avvio2.py
python3 research/qualita2.py plan --seed 29 --rounds 30
python3 research/capacita2.py --slots 16 --mtp 2 --release 2026-12-20.3 --pool-mib 10428
python3 research/pi_probe.py --matrix
```

Oltre ai test automatici, un server HTTP simulato ha ricevuto tre storie da sette turni e il pilota di 18 richieste. Ho confrontato il conteggio dei token freschi con uno scenario ad ancora singola e ricalcolato il punteggio a server spento. Il test copre il protocollo e la registrazione dei risultati. Nessuna risposta simulata contribuisce a una misura di capacità del modello.
