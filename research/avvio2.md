# Avvio di MN5, seconda verifica dei tempi

20 dicembre 2026 · [MN5 analizzato](https://github.com/riccardi-samuele/MN5/tree/3d2b445) · NInfer-all `03df1d0` · [prima analisi](avvio.md)

**Se il tempo GPU è breve, raggruppare le prove prima di cambiare il downloader.** Con i file già presenti, sei invocazioni separate di `run` hanno richiesto sei controlli SHA-256 integrali. Una sola invocazione con le stesse sei prove ne ha richiesto uno. Restano sei avvii del motore. Applicando il tempo storico di 49,304 s per verifica si eviterebbero **246,52 s**, circa quattro minuti. Il conteggio è riprodotto offline, il risparmio è una stima.

Altri due risultati cambiano la scelta di avvio. Con una ricevuta valida ma il solo runtime standard mancante, `--trust-cache` porta comunque a una rilettura completa. E nella preparazione storica da 537,06 s il trasferimento del runtime ha occupato da solo 473 s. A parità di quel ramo, anche consegnare subito tutti i pesi avrebbe recuperato al massimo 64,06 s.

## Sei prove in un solo comando

Per verificare senza GPU il piano A B B A A B, con A uguale a `plain` e B uguale a `mtp2`, usare il primo comando. Il secondo esegue il piano su un host GPU già preparato con il [corpus di prova](../BENCHMARKS.md#benchmark-on-your-machine), senza un altro server attivo. Scegliere una directory di risultati nuova.

```bash
python3 mn5.py plan --suite smoke --arms plain mtp2 --runs 3
python3 mn5.py run --suite smoke --arms plain mtp2 --runs 3 --output runs/smoke-ab3
```

Ho eseguito `plan` e tracciato `run` con avvii simulati. Il piano contiene sei richieste cronometrate da 4.096 token in ingresso e 128 richiesti in uscita, capacità 139.264 e 12 thread. Il [runner](../mn5.py#L656-L687) controlla il modello prima del ciclo. Per ogni prova [avvia un processo](../mn5.py#L485-L507), tokenizza, misura, esegue anche una [verifica degli strumenti e arresta il processo](../mn5.py#L518-L550). Il primo controllo resta integrale. La ricevuta del server non interviene in `run`.

| Costo isolato | Sei comandi | Un comando, sei prove |
|---|---:|---:|
| Letture complete SHA dei pesi, osservate nel tracciamento | 6 | 1 |
| Dati logici da leggere sul modello reale | 366,66 GB | 61,11 GB |
| Esecuzioni di `--version` sul percorso standard | 6 | 1 |
| Controlli SHA e sei avvii, usando 49,304 s e 15,844 s come riferimenti | 390,89 s | 144,37 s |

L'ultima riga esclude prompt, strumenti, spegnimento, controlli del runtime e provisioning. Il riferimento da 15,844 s riguarda un altro profilo. Il risparmio fra le colonne dipende dai cinque controlli eliminati e resta uguale se si sostituisce quel riferimento con una stessa durata di avvio in entrambe le colonne. Per un disco diverso misurare le cinque riletture successive, che possono costare meno della prima. Conservare modello e binario immutati fino a fine ciclo. Una modifica fra due prove sfugge all'unico controllo iniziale.

Il confronto è costruito su `smoke`, che usa sempre il caso zero. [Per altre suite](../mn5.py#L435-L445) cambia l'ordine dei casi con l'indice della ripetizione. Accorpare processi che ripartivano ogni volta dall'indice zero può quindi cambiare il lavoro misurato. Inoltre il [controllo di unicità della directory di uscita](../mn5.py#L667-L677) avviene dopo il calcolo SHA. Un nome già usato può consumare una verifica intera prima dell'errore.

## Dove si decide la rilettura

[Il tracciatore](avvio2.py#L51-L136) esegue il codice del launcher su una directory privata temporanea. Usa file sintetici, una vera ricevuta, le funzioni di hash, il lock e la pubblicazione su filesystem. Sostituisce rete, comandi esterni, segnale di disponibilità GPU, informazioni hardware, spazio dichiarato e avvio del motore. I numeri seguenti contano operazioni richieste. Una nuova acquisizione include sempre l'hash in transito. La colonna SHA conta le riletture integrali aggiuntive.

| Stato iniziale | Operazioni in ordine | Acquisizioni pesi | SHA extra | Estrazioni runtime standard |
|---|---|---:|---:|---:|
| Vuoto | `mn5-server` | 1 | 0 | 1 |
| Vuoto | `prepare`, poi server | 1 | 1 | 1 |
| Vuoto | `prepare`, poi server con ricevuta | 1 | 0 | 1 |
| Runtime e pesi verificati | Server con ricevuta | 0 | 0 | 0 |
| Come sopra, file sostituito con copia identica | Server con ricevuta | 0 | 1 | 0 |
| Soli pesi verificati | Server con ricevuta | 0 | 1 | 1 |
| Soli pesi verificati | `runtime`, poi server con ricevuta | 0 | 0 | 1 |
| Solo binario nativo | Server nativo interattivo con ricevuta | 1 | 0 | 1 |
| Binario nativo e pesi verificati | Server nativo interattivo con ricevuta | 0 | 0 | 0 |

Qui “con ricevuta” indica la richiesta `--trust-cache`. Usarla solo su un disco locale fidato accettando i [limiti del controllo dei metadati](../COLD_START.md#repeat-starts). Il profilo nativo usa `--sessions 2 --interactive` e un eseguibile fittizio con la stringa attesa. [I test](../tests/test_avvio2.py) coprono anche l'assenza del binario nativo e controllano l'ordine delle sei prove.

### Dipendenze effettive

```text
mn5-server
  └─ configurazione e verifica opzioni native
      ├─ entrambi i file presenti
      │    └─ verifica runtime se standard → controllo pesi con eventuale ricevuta
      └─ manca un file e la preparazione automatica è attiva
           └─ verifica GPU → lock → controllo spazio → due rami concorrenti
                ├─ runtime standard → verifica launcher e versione
                └─ pesi presenti → SHA completo
                   oppure pesi assenti → prefisso → trasferimento → SHA finale → fsync → rename
                attesa di entrambi → rilascio del lock
  poi execve → motore → warm-up del servizio → modello disponibile
```

[La configurazione nativa](../mn5.py#L447-L482) può interrompersi prima dell'installazione se manca la build. Con `--writers` prepara anche l'edit prima del lock. [La scelta del percorso](../mn5.py#L563-L579) dipende dal binario selezionato e dai pesi. Quando entra in [installazione](../mn5.py#L219-L242), il ramo dei pesi già presenti [chiama la verifica senza inoltrare il flag](../mn5.py#L187-L191). Il ramo runtime prepara in ogni caso la release standard. Il lock protegge l'installazione, senza accorpare le richieste di avvio.

**Con i soli pesi verificati su disco privato** si può anticipare `python3 mn5.py runtime --root /mnt/models/mn5` e poi usare `./mn5-server --root /mnt/models/mn5 --trust-cache`. Questo porta da una a due verifiche del launcher e da una a zero riletture dei pesi. Se entrambi i comandi partono dopo il noleggio, il vantaggio teorico è circa `max(0, H − R) − V`, dove H è la rilettura completa, R il ramo del runtime già comprensivo della prima verifica e V la seconda verifica. Vale assumendo tempi dei rami invariati e trascurando le differenze di setup. Con R pari a 15 s e H a 49,304 s si recuperano fino a 34,3 s prima di V. Con R pari a 114 s la rilettura era già sovrapposta. Il secondo comando aggiunge lavoro. La scelta più semplice per una macchina vuota resta il lancio diretto se tutto il tempo è fatturato.

### Ciò che si può anticipare senza GPU

`python3 mn5.py prepare` e `runtime` [entrano direttamente in installazione](../mn5.py#L620-L623). Nel [launcher della release](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/apps/launcher/main.cpp#L305-L351), `--version` termina prima dell'ispezione del dispositivo, della selezione CUDA e del caricamento della libreria. È quindi plausibile preparare il volume da un nodo CPU compatibile e poi montarlo sulla GPU. La prova locale simula il binario. Serve una prova reale di compatibilità sulla destinazione. Una versione corretta può essere stampata anche con la cartella dei backend incompleta. Un nuovo montaggio può invalidare la ricevuta.

Non usare come riferimento di capacità i 537,06 s ottenuti con pesi su filesystem in RAM. Con file interamente residente in `tmpfs` e una copia separata di tutti gli [esperti host](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/docs/mistral5.md#L23-L36), la sola somma è **56,91 + 44,6 = 101,51 GiB**. Supera già la stima di 96 GiB del [README](../README.md#hardware) prima di embedding, buffer e sistema. [Linux](https://docs.kernel.org/filesystems/tmpfs.html) può spostare pagine di tmpfs in swap. Questo modifica il costo di accesso.

Nel codice Linux del pin, [NInfer considera il margine del cgroup](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/core/host_memory.cpp#L59-L101) escludendo dal consumo le liste di pagine file attive e inattive. [Il kernel distingue le pagine shmem](https://docs.kernel.org/admin-guide/cgroup-v2.html#memory-interface-files), che ricadono nelle liste anonime. Il [minimo fra margine del cgroup e memoria disponibile](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/core/host_memory.cpp#L298-L311) entra nel [piano dei pesi bloccati in RAM](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/artifact/materializer.cpp#L805-L838). Un test su tmpfs rischia perciò di cambiare la quota di esperti residenti e le prestazioni successive. Confrontare i byte effettivamente bloccati prima di attribuire una differenza al disco.

## Cosa consentono di ricostruire gli orari archiviati

I [dati originali](../COLD_START.md#what-happened-on-this-machine) riportano orari trascritti. Nel repository analizzato mancano i log grezzi di startup necessari per dividere fra CPU, disco e GPU ogni secondo dell'avvio. Gli intervalli seguenti sono calcolati direttamente dalle differenze degli orari UTC del 18 dicembre.

| Inizio | Fine | Durata | Evidenza |
|---|---|---:|---|
| 15:45:54.871 | 15:55:18.021 | 563,150 s | Creazione e ultima scrittura dei pesi |
| 15:55:18.021 | 15:56:23.319 | 65,298 s | Intervallo residuo fino al primo listener del pilot |
| 15:45:54.871 | 15:56:23.319 | 628,448 s | Somma delle due righe precedenti |
| 20:58:03.849 | 20:58:19.693 | 15,844 s | Un altro avvio, binario nativo writer con pesi già disponibili |

La somma del controllo da 49,304 s e dei 15,844 s arriva a 65,148 s, a soli 150 ms dalla seconda riga. È una coincidenza compatibile con più spiegazioni. Gli eventi sono di esecuzioni diverse e il pilot include lavoro intermedio. Anche i circa 55 s dal riavvio richiesto al provider alla prima risposta riguardano il binario nativo lanciato direttamente. Non si può ricavare il tempo di provisioning sottraendo dalla misura un controllo SHA che quell'invocazione non ha eseguito.

Per la [preparazione da 537,06 s](../COLD_START.md#empty-cache-transfer-from-github-and-hugging-face), il ramo del runtime ha richiesto **almeno** 473 s, cui aggiungere estrazione e verifica. Il margine di 64,06 s, l'11,93% del totale, è quindi un limite superiore al beneficio ottenibile agendo sul solo ramo pesi se il ramo runtime mantiene la stessa durata. In caso di banda contesa cambierebbero entrambi i tempi. Sappiamo che [la versione di quella prova](https://github.com/riccardi-samuele/MN5/blob/5be7c28/mn5.py#L117-L145) aggiornava il digest nel thread di lettura. Il [worker attuale](../mn5.py#L123-L142) è successivo. Il rapporto 61,11 GB / 537,06 s descrive il completamento congiunto. Il tempo del solo downloader attuale su Internet rimane da misurare.

## Prova locale della ripresa

La [prima edizione](avvio.md#trasporto-e-concorrenza) usava la velocità di verifica di un file completo anche per il prefisso `.part`. Sono percorsi diversi. [La verifica completa](../mn5.py#L46-L49) usa `hashlib.file_digest`. [La ripresa](../mn5.py#L123-L184) legge il prefisso in blocchi da 1 MiB e delega l'hash a un worker. Soltanto dopo avere letto tutto il prefisso richiede il resto. L'ultimo aggiornamento SHA può sovrapporsi all'apertura della risposta. Una risposta 200 dopo la richiesta parziale azzera file e digest e comporta un nuovo passaggio sui byte già esaminati. I retry interni alla stessa esecuzione conservano invece il digest se la ripresa viene accettata.

Il comando seguente riproduce il tracciamento e una serie da cinque ripetizioni per modalità. Il secondo esegue i controlli automatici.

```bash
python3 -B research/avvio2.py --time
python3 -B -m pytest -q tests/test_avvio2.py
```

Per la conferma ho ripetuto [measure()](avvio2.py#L139-L170) cinque volte nello stesso processo, 25 campioni per modalità. Python 3.12.3, Linux x86-64, `/tmp` su ext4, file pseudocasuale da 16 MiB con seme 42. A ogni giro cambia la prima modalità. La sorgente è in RAM e simula il corpo della risposta HTTP. La destinazione è un vero file. Il tempo delle copie include l'hash in transito, la sincronizzazione finale del file e la ricevuta. I dati iniziali, incluso l'eventuale prefisso da 12 MiB, sono scritti fuori dal cronometro, senza forzare la sincronizzazione del prefisso prima della prova. Dopo ogni misura si ricontrollano i byte con SHA-256. Nessuna comunicazione con l'esterno.

| Modalità | Dati ricevuti | Byte logici sottoposti a SHA durante la misura | Mediane delle cinque serie, ms | Mediana delle mediane |
|---|---:|---:|---|---:|
| Copia da zero | 16 MiB | 16 MiB | 16,162 · 16,096 · 14,372 · 14,624 · 14,342 | 14,624 ms |
| Ripresa 206 | 4 MiB | 16 MiB | 16,266 · 15,894 · 15,843 · 13,944 · 14,588 | 15,843 ms |
| Ripresa ignorata 200 | 16 MiB | 28 MiB | 20,403 · 20,251 · 17,610 · 18,705 · 18,828 | 18,828 ms |
| Verifica del file già letto | 0 | 16 MiB | 4,937 · 4,867 · 5,101 · 4,861 · 4,942 | 4,937 ms |
| Ricevuta valida | 0 | 0 | 0,019 · 0,017 · 0,019 · 0,018 · 0,020 | 0,019 ms |

Nel percorso 206 si evitano tre quarti dei byte trasferiti. Con la sorgente già in RAM la ripresa è più lenta della copia da zero nelle serie 1, 3 e 5 e più rapida nelle serie 2 e 4. Il 200 dopo una richiesta parziale costa di più in tutte le serie. Il risultato sostiene la scelta di misurare separatamente byte di rete, tempo di verifica e tempo fino alla pubblicazione. Non fornisce la velocità sostenuta di un disco con 61 GB né una previsione per Hugging Face.

## Quando cambia la decisione

In questa tabella `T = 488,876658688 / b` secondi è il tempo ideale dei pesi a `b` Gbit/s effettivi dopo verifica in transito. Per confrontabilità con il primo studio si assume `H = 49,304 s` per il file già presente e si ipotizza un costo di ripresa `C = 0,9 × H` per un prefisso del 90%. Il secondo parametro va ricalibrato sulla macchina scelta. Runtime già pronto, stesso motore, stessa disponibilità iniziale e nessun timeout. Tutte le celle di tempo sono **stime in secondi**.

| Gbit/s | File nuovo T | Attesa extra tollerabile per il disco conservato, T − H | Ripresa 206, C + 0,1T | Ripresa 200, C + T | Probabilità minima di 206 per risparmiare tempo |
|---:|---:|---:|---:|---:|---:|
| 1 | 488,88 | 439,57 | 93,26 | 533,25 | 10,1% |
| 2,5 | 195,55 | 146,25 | 63,93 | 239,92 | 25,2% |
| 5 | 97,78 | 48,47 | 54,15 | 142,15 | 50,4% |
| 8,374 | 58,38 | 9,08 | 50,21 | 102,75 | 84,5% |
| 10 | 48,89 | −0,42 | 49,26 | 93,26 | Oltre il 100% |

- **Aspettare il disco.** A 5 Gbit/s, attendere un minuto in più per il nodo con cache e controllo completo annulla il vantaggio temporale stimato. Con ricevuta fidata ancora valida il margine sale a quasi 98 s. Se l'host ha memoria o motore più lenti sottrarre anche quel ritardo. Il pareggio a 9,92 Gbit/s per il file intero dipende dalla velocità di verifica storica. I 10 Gbit/s verificati sull'intero file non sono stati dimostrati su quella connessione.
- **Riprendere un trasferimento.** Con probabilità `p` di risposta 206 valida e frazione `f` già presente, il tempo medio nel modello a due esiti è `C + T × (1 − p × f)`. Conviene sul tempo se `p > C / (f × T)`. A 5 Gbit/s, se rileggere il 90% richiedesse 30 oppure 60 s, la soglia diventerebbe 34,1% oppure 68,2%. Il launcher tenta già la ripresa. Questi conti orientano la scelta di un'origine affidabile e la priorità degli interventi. Conservare il prefisso può convenire anche per ridurre traffico a pagamento.
- **Misurare la coda dei fallimenti.** Se il ramo pesi fallisce subito, il [blocco con il pool](../mn5.py#L236-L242) aspetta comunque la conclusione del runtime già avviato, come previsto da [Python](https://docs.python.org/3/library/concurrent.futures.html#concurrent.futures.Executor.shutdown). Viceversa un errore del runtime può emergere dopo la lettura del prefisso. Misurare sia il primo errore sia il ritorno del launcher. Chi è in coda sul lock subisce anche questa attesa.

## I contatori da raccogliere sulla prossima GPU

1. **Prima di prenotare**, scegliere il percorso con il tracciatore, preparare il corpus, verificare spazio e compatibilità della directory di uscita, decidere se la cache sopravvive e se resterà fidata. Il tempo prima della disponibilità GPU e quello fatturato vanno annotati separatamente.
2. **All'arrivo dei file**, cronometrare separatamente attesa del lock, inizio e fine dei due rami. Annotare dimensione del prefisso, esito 200 o 206, fine dei byte di rete, fine di fsync e pubblicazione. [Il timer dei pesi](../mn5.py#L187-L206) parte dopo il controllo di esistenza del file e include il lavoro sul prefisso. Con file già presente quel timer manca.
3. **Durante l'avvio**, distinguere il timestamp esterno di `execve` dal totale di [EngineStartup](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/engine.cpp#L1424-L1429). Nella riga [engine ready](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/product/logging/startup_log.cpp#L284-L300), il campo `weights` riporta i byte host→GPU. Per i byte letti dall'artefatto e quelli bloccati in RAM serve `load detail` a livello debug. Il [warm-up del servizio](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/operational_log.cpp#L761-L788) sotto 250 ms compare solo a livello debug. Una riga assente a livello info non misura uno zero.
4. **Dalla disponibilità del servizio**, registrare primo `/v1/models` coerente, richiesta inviata, primo contenuto visibile e chiusura valida. Ripetere sullo stesso host con pesi già presenti e nessuna nuova acquisizione. Il [runner](../mn5.py#L493-L507) fa partire la scadenza nominale di 300 s dopo la creazione del processo, quindi quella scadenza lascia fuori la rilettura SHA iniziale. Il polling con pausa da 1 s è troppo grossolano per attribuire piccoli guadagni ai grafi CUDA.

Per la prima decisione bastano due dati locali, il costo delle riletture successive e la differenza di attesa fra un nodo nuovo e quello con volume. La prova completa su Internet diventa utile quando quei numeri lasciano davvero in gara entrambi i percorsi.
