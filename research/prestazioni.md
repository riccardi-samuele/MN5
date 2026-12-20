# Prestazioni di MN5 su una RTX 5090

Studio del 20 dicembre 2026. **Su 256K token nuovi, la prima prova è il prefill della nuova release. A prefisso già in memoria, conviene misurare subito il costo di ogni round di generazione.** Il profilo di riferimento rimane una sessione, esperti in RAM, 12 thread, DMA automatico, KV FP8 e MTP2 con soglia 0,5. Qui si confrontano ricevute esistenti, sorgenti e dati dei manutentori. Nessuna nuova misura GPU.

## Dove vale la pena guadagnare un secondo

Sulla 5090 da 575 W con EPYC 9754 e PCIe 5.0 x16, le [sei richieste originali](../benchmarks/256k.csv) contengono ciascuna 262.144 token freschi e 4.096 generati. Combinando i due avvii come in [verify.py](../benchmarks/verify.py) si ottiene questa scomposizione.

| Fase | Media per richiesta | Quota del tempo client | Risparmio se la sola fase diventa più veloce del 10% |
|---|---:|---:|---:|
| Tempo al primo token, misura server (TTFT) | 33,291 s | 62,7% | 3,03 s |
| Generazione dei successivi 4.095 token | 19,682 s | 37,1% | 1,79 s |
| Differenza fra tempo client e somma delle due misure server | 0,122 s | 0,2% | 0,01 s |

Il tempo client medio è 53,094 s. Il residuo comprende anche costi e confini di misura diversi. Attribuirlo interamente a Python o alla rete richiederebbe una traccia. Il calcolo ipotetico usa `tempo × (1 − 1/1,10)` e tiene fissa la lunghezza della risposta. Per tagliare il 10% del totale agendo solo sul decode servirebbero circa **285 tok/s** contro 208,06. Con prefisso già residente rifare il calcolo sul TTFT effettivo, comprensivo di ripristino e coda.

Le sei richieste coprono tre domande ripetute su un corpus privato. Due risposte di debug hanno speso 4.095 token in ragionamento. Sul [corpus pubblico](../benchmarks/steering.csv) a scala zero, una risposta termina a 1.361 token e le altre due arrivano a 4.096. Usare [la procedura pubblica](../BENCHMARKS.md) per i confronti e affiancarle una misura di chat. Anche una risposta con più tok/s può far aspettare di più la prima parola utile, se produce più ragionamento.

| Domanda | Misura da ottimizzare | Controllo |
|---|---|---|
| Quanto aspetto per aprire un repository? | TTFT e `result.computed_prefill_tokens / timings_seconds.prefill` | Riutilizzo zero, identici token di ingresso. Dividere per il TTFT produce un'altra misura, che include le attese |
| Quanto costa continuare una conversazione? | Tempo client fino al primo testo visibile o alla prima chiamata valida, poi fino alla fine | Prefisso effettivamente ripristinato, token nuovi, ragionamento, risposte vuote e stop. Separare ripetizione esatta e modifica reale |
| Quanto corre una risposta lunga? | `Σ(generati − 1) / Σsecondi_decode` sui completamenti a lunghezza fissa | Riportare anche gli stop anticipati, il tempo di tutte le richieste e il tasso di successo |
| Quanti lavori finisco? | Risposte corrette per minuto e `Σtoken_generati / (ultima_fine − primo_invio)` | A parità di arrivi, includere coda e richieste fallite. Seguire anche la latenza del client più lento |

Il [runner](../mn5.py#L368-L402) usa `/completion` senza streaming e con cache del prompt disabilitata. Per misurare la prima parola servono eventi di streaming con orologio monotono lato client, come in [parallel.py](../parallel.py). Separare il primo byte, il primo token del modello e il primo contenuto utile. I limiti di pensiero aggiunti da [serve](../mn5.py#L448-L456) rendono necessaria una verifica in chat anche dopo una vittoria sul benchmark. Tenere [download e avvio del processo](../COLD_START.md) su un cronometro separato.

## Il prefill e il costo dei trasferimenti

La [geometria di Nano][geometry] e le [matrici degli esperti][banks] permettono di stimare il lavoro prima di misurarlo. Il modello principale ha 28 blocchi MoE, ciascuno con 512 esperti e 10 scelte per token. Un esperto con due matrici 768 × 4.096 in MXFP4 occupa `2 × 768 × 4096 × 17/32 = 3.342.336` byte, cioè **3,1875 MiB**. Un intero livello vale 1,594 GiB, i 28 livelli 44,625 GiB. Il conto esclude il blocco MTP, i pesi fissi e gli spazi di lavoro. In decode un singolo token principale seleziona 892,5 MiB di esperti. La cache GPU, il calcolo CPU e la condivisione fra righe riducono quanto deve attraversare il bus.

Nel prefill il motore attraversa un livello per volta. Un *chunk* è il blocco di righe di un calcolo, uno *span* raggruppa più blocchi che possono usare lo stesso banco di esperti. Il motore sovrappone le copie ai calcoli e mantiene tre flussi residui FP32 di larghezza 3.072, ossia 36 KiB per posizione. Il [pianificatore del pin][span] sceglie fino a otto blocchi in base alla memoria. Con i massimi teorici e senza interruzioni per checkpoint o altre richieste si ottiene questa differenza.

| Versione con esperti host | Massimo per blocco | Massimo per passaggio | Passaggi minimi a 262.144 token | Residui del passaggio massimo |
|---|---:|---:|---:|---:|
| [2026-12-18.13, 03df1d0][pin] | 2.048 | 16.384 | 16 | 576 MiB |
| [2026-12-20.2, 47d3a96][stable] | 8.192 | 65.536 | 4 | 2.304 MiB |

Se si ricopiasse ogni banco principale in ogni passaggio, il volume teorico sarebbe 714 contro 178,5 GiB. È un modello del costo di ricaricare i banchi a queste ampiezze. Confrontarlo con i byte registrati, perché il motore può avere già molti esperti, cambiare ampiezza o ripetere una parte del lavoro. Una riduzione di quattro volte del numero di passaggi lascia invariato gran parte del calcolo. A 2.048 righe, la media aritmetica è 40 assegnazioni per esperto, a 8.192 diventa 160. Misurare anche il tempo dei prodotti raggruppati e lo sbilanciamento fra esperti.

**Primo esperimento.** Confrontare il pin a 2.048 con la release a 2.048, poi nella sola release passare a 4.096 e 8.192. Il primo confronto include tutte le altre modifiche della release. Il secondo misura l'effetto congiunto di ampiezza, passaggi e memoria. Sul pin `--prefill-chunk 8192` con esperti host viene limitato a 2.048. Leggere le righe `prompt rows` e `spans of` del log di avvio e verificare quanto lavoro arriva davvero a ciascun passaggio. Sulla nuova release la [cache elastica presta memoria][borrow] al prefill. Misurare il primo tratto di decode a parte per capire quanto costa ricostruire la cache.

Il [codice upstream][stable] riporta 6,77 → 5,79 s a 64.000 token su 5090 senza bozze, circa il 14,5% in meno. La [tabella dei manutentori][measure] riporta anche 5,6 s e 11.400 tok/s di prompt, 169,7 tok/s di decode semplice e 214,5 con due bozze. Queste ultime righe risalgono alla **2026-12-19.10**, con 128 token nuovi, prompt rate e TTFT senza bozze. Sono riferimenti esterni per controllare l'ordine di grandezza. Non predicono l'esito su 256K con MTP.

**Esperimento separato con perdita di precisione.** Sulla nuova release `--fast-prefill` usa Q8 per i prodotti delle matrici di testo e sulla 5090 E4M3 per gli esperti. In [un confronto sul server][fast] con RAM, `--spec none` e 256 token nuovi, il primo token passa da 5,80 a 4,69 s a 64.000 e da 0,53 a 0,52 s a 4.096. La [perplessità rapida][ppl] varia da 4,361330 a 4,364957. Le due serie di tempi hanno basi diverse, quindi non sommare i guadagni. Tenerlo fuori dal profilo fedele e provarlo solo dopo aver verificato qualità su codice, recupero profondo, tool e conversazioni riprese. La perplessità da sola lascia aperti tutti questi rischi.

## Decode, bozze e copie

Le sei ricevute sommano 24.570 intervalli, 118,093 s di decode e 14.390 bozze accettate su 19.484. Il costo medio è **4,806 ms per intervallo**. Il 73,86% di accettazione descrive solo le bozze verificate. Per decidere se una bozza in più conviene serve il rapporto tra token effettivamente prodotti e durata totale dei round, compresi quelli senza bozze. Il principio della [decodifica speculativa](https://proceedings.mlr.press/v202/leviathan23a.html) è verificare in parallelo proposte più economiche di un altro passo del modello principale.

Per esempio, se un round conferma in media 2,4 token e passa a 2,5, il tempo del round può crescere di **meno del 4,17%** prima di annullare il vantaggio. Misurare la durata media del round e i token confermati per round in intervalli di solo decode. La relazione `1 + accettati / round_speculativi` è un controllo per round completi, con un token principale per round. Stop, correzioni dell'output, passaggi ordinari e cap finale possono spostare il conteggio. Usare i token emessi come arbitro. I [contatori di posizione][counters] misurano quanti round arrivano ad accettare almeno la prima, seconda o terza bozza. Per una probabilità condizionata alla verifica di una certa posizione occorre anche il conteggio di quante volte quella posizione è stata proposta.

### Ordine delle prove

1. **MTP sul pin.** A parità di thread, provare le cinque [configurazioni di MN5](../nano.json). `plain` spegne MTP, `mtp1`, `mtp2` e `mtp3` fissano la larghezza massima con soglia 0,5, `open2` elimina la soglia su due bozze. Il pin [genera tutte le bozze richieste e attende la GPU][propose], poi [taglia la verifica dopo la prima bozza con probabilità ≤ soglia][floor], includendola. Perciò `mtp1` e `mtp2` con una sola bozza verificata possono avere costi diversi. Stimare il costo delle bozze scartate prima di introdurre una sincronizzazione CPU aggiuntiva. Una possibile modifica sperimentale è scegliere una larghezza minore **prima** del lancio, confrontando cicli di solo decode a parità di output.
2. **Copia dal contesto.** Aggiungere al comando NInfer esplicito `--lookup-ngram 8 --lookup-draft-tokens 7`. Otto è la lunghezza cercata, sette il massimo copiato. Il pin lo [permette già][pinSpec]. Se trova una continuazione, [questa ha precedenza su MTP][lookup]. Il [nuovo automatismo][auto] vale quando la selezione del backend è automatica. [MN5 specifica il backend](../mn5.py#L275-L285), perciò l'aggiornamento da solo non attiva la copia. Confrontare disattivata, 8/4 e 8/7 su modifiche di file, generazione originale e prosa. Scorporare `ngram_rounds`, `ngram_drafted_tokens`, `ngram_accepted_tokens` dai totali. Sulla PRO 6000 con esperti host il lookup ha portato la prosa da 197,6 a 209,1 tok/s e l'editing da 221,2 a 217,7 [nelle prove upstream][drafts]. Misurare anche le regressioni proprio sui casi che sembrano ideali.
3. **Adattamento della larghezza.** Il pin [rifiuta la modalità adattiva][pinSpec] di Nano. La [release][stableSpec] consente `--spec mtp --draft-tokens 3 --draft-min-p 0.5 --adaptive-mtp`. Confrontarla con larghezza fissa 2 e 3. Sulla A6000 il miglioramento compare in aritmetica, mentre codice e prosa rallentano [negli stessi test][drafts]. Tenerla sperimentale. La [riapertura della scelta fra generazione semplice e speculativa](../PARALLEL_TRACES.md) di MN5 con più utenti è un meccanismo diverso.
4. **Più richieste.** Il [limite del pin][floor] dipende da quanti stanno decodificando. Con due o tre è una sola bozza a testa, da quattro si procede senza. Le [prove locali con prefissi riusati](../PARALLEL_RESULTS.md) danno circa 223 tok/s complessivi a due e 228 a quattro, con latenza quasi doppia a quattro. Erano avvii diversi, con steering, su EPYC 9334. Per entrambi gli assetti ripetere anche un carico misto con prefissi nuovi. Il [commit successivo 94c6e4c][head] condivide lo spazio degli stati intermedi fra slot. È interessante per la memoria disponibile per la cache, senza un guadagno di velocità dimostrato.

### CPU, PCIe e cache degli esperti

Il [bilanciatore automatico][split] stima separatamente il costo delle copie e dei prodotti CPU. Tende a copiare gli esperti che servono più righe, perché una sola copia serve più token. Un ramo rimasto inutilizzato viene riprovato. I [prodotti CPU Nano][cpu] scelgono fra implementazioni vettoriali e scalare. Quota di CPU, thread concorrenti, larghezza PCIe e collocazione della RAM possono cambiare il risultato sullo stesso modello di GPU.

| Ordine | Prova a una variabile per volta | Segnale utile | Quando scartarla |
|---|---|---|---|
| 1 | DMA automatico, 8/12/16 thread. Poi ripetere il vincitore con affinità ai core fisici locali alla GPU e RAM locale solo se sufficiente | Meno tempo per round, meno attese fra lavoro CPU e GPU, nessun throttling del contenitore | Più CPU senza un miglioramento ripetibile, peggioramento delle pause o pressione sulla RAM |
| 2 | Sul vincitore sostituire `--expert-dma-share auto` con `1`, `0`, poi `0.5` | Uno copia i miss idonei, zero privilegia il calcolo CPU dei miss. Verificare la quota effettiva nella traccia | Se una quota fissa vince solo nei primi secondi o perde su testi diversi, mantenere auto |
| 3 | Confrontare la politica originale con il solo cambiamento di decadimento della release. Richiede una compilazione sperimentale | Sul [pin][decay0] i conteggi conservano il 95% ogni quattro passaggi di decode. [Nano aggiornato][decay1] conserva il 50%. Su 3090 dopo 64K, 91,5 → 100,2 tok/s, 14% meno inserimenti | Se su 5090 il vantaggio sparisce a cache calda o alternando due domini, evitare una nuova patch |
| 4 | Registrare su prompt di addestramento `--expert-profile-out FILE`, riavviare con `--expert-profile FILE` sullo stesso artefatto e valutare su altri prompt | [Il profilo iniziale][options] può ridurre i miss soprattutto a inizio sessione | Nessun guadagno sul tempo dell'intera sessione dopo il costo di preparazione |
| 5 | Confrontare cache automatica e una dimensione fissa in MiB inferiore alla capacità osservata | Quanto costa perdere spazio per gli esperti. [Fissarla cambia anche la prenotazione KV][memory] | Qualsiasi OOM, riduzione della capacità garantita o peggioramento a 256K |

Non forzare l'intero modello sulla 5090. Servono circa [51,7 GiB solo per i pesi di testo][memory]. Evitare di confondere la quota DMA, che sceglie dove eseguire un calcolo, con `--expert-route-bias` e `--experts-per-token`, che possono cambiare gli esperti scelti. Questi ultimi vanno isolati come esperimenti di qualità. Con bias dipendente dalla cache anche una richiesta precedente può influenzare il risultato.

## Come eseguire le prove

Questi comandi partono dalla radice di MN5. `plan` e `verify.py` sono offline. Per `run` servono la GPU di prova libera, pesi e [corpus già preparati](../BENCHMARKS.md), e directory di uscita nuove. Il runner avvia e termina un server proprio. Le configurazioni sono state controllate con `plan`.

```bash
python3 benchmarks/verify.py
python3 mn5.py plan --suite screen --capacity 270336 --arms plain mtp1 mtp2 open2 mtp3 --workers 12 --runs 2
python3 mn5.py run --suite screen --capacity 270336 --arms plain mtp1 mtp2 open2 mtp3 --workers 12 --runs 2 --output runs/bozze
python3 mn5.py run --suite pilot --capacity 270336 --arms mtp2 --workers 8 12 16 --runs 2 --output runs/cpu
python3 mn5.py run --suite 256k --arms plain mtp2 --workers 12 --runs 6 --output runs/conferma
python3 report.py runs/conferma
```

Sono rispettivamente 30, 30 e 36 richieste di velocità, oltre alle verifiche funzionali. `screen` usa solo il caso 0 con output breve. `pilot` include tre domande lunghe a 131.072. La conferma mostrata confronta il controllo semplice con il profilo odierno. Sostituire o aggiungere il vincitore se diverso. [report.py](../report.py) riassume i completamenti pieni e riserva `sustained_tps` alla suite `long`. Per la latenza usare anche le singole righe di `results.jsonl`. Il [piano](../mn5.py#L649-L665) inverte l'ordine a ogni ripetizione. Accoppiare per numero di ripetizione, caso e hash di ingresso.

### Prove fuori dal launcher

Le opzioni di chunk, DMA manuale, lookup e prefill approssimato appartengono a **ninfer-serve**. MN5 fissa 12 thread in servizio e [verifica versione e digest](../mn5.py#L245-L251) per il benchmark standard. Conservare il pin. Usare per ogni release un eseguibile originale separato e verificato. Provare le patch MN5 in una fase successiva. [La compilazione nativa](../native/build.py#L85-L145) richiede corrispondenze testuali con il pin e va rivalidata separatamente.

Esempio per una singola cella della matrice. Nella prima shell definire `SERVER` come percorso assoluto dell'eseguibile da provare e `RUN` come percorso nuovo dei log. Avviare un solo processo alla volta e cambiare una sola opzione per cella. Registrare anche la revisione e l'hash del programma. Per il confronto iniziale omettere il lookup in entrambe le versioni.

```bash
: "${SERVER:?}" "${RUN:?}"
mkdir -m 700 "$RUN" || exit 1
sha256sum "$SERVER" > "$RUN/server.sha256"
CUDA_VISIBLE_DEVICES=0 "$SERVER" \
  "$HOME/.cache/mn5/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer" \
  --model-id nemochonk-nano --host 127.0.0.1 --port 8091 --max-context 270336 \
  --max-concurrency 1 --expert-residency host --kv-dtype fp8 \
  --expert-cpu-threads 12 --expert-dma-share auto --prefill-chunk 2048 \
  --spec mtp --draft-tokens 2 --draft-min-p 0.5 \
  --request-log-jsonl "$RUN/events.jsonl" --log-stats-interval-ms 1000 \
  > "$RUN/server.log" 2>&1
```

Nella seconda shell, a server pronto, impostare lo stesso `RUN`. Questo esempio ridotto invia richieste a freddo rispetto al prefisso. Usa le funzioni del runner e conserva solo le ricevute. Per `--spec none` senza lookup cambiare `draft=True` in `draft=False`.

```bash
python3 -B - > "${RUN:?}/probe.jsonl" <<'PY'
import json
from pathlib import Path
import mn5

def call(route, payload):
    return mn5.request(8091, route, payload)

text = (Path.home() / '.cache/mn5/corpus.txt').read_bytes().decode('utf-8')
tokens = []
for start in range(0, len(text), 128000):
    tokens.extend(call('tokenize', dict(content=text[start:start+128000], parse_special=False))['tokens'])
    if len(tokens) >= 262144:
        break
for size, limit in [(4096, 128), (64000, 256), (262144, 4096)]:
    ids = mn5.prompt(call, tokens, size, 0)
    print(json.dumps(mn5.measure(call, ids, limit, draft=True)), flush=True)
print(json.dumps(mn5.retrieval(call, tokens, 262144, run=0, limit=4096)))
print(json.dumps(dict(tool=mn5.tool_probe(call))))
PY
```

Il frammento usa l'installazione standard, presume l'artefatto già verificato e non esegue la preparazione né la verifica del launcher. Per la conferma ripetere su tutti i casi 0, 3 e 4 con ordine alternato. Se il template cambia, fermare il confronto sui tempi finché gli ID in ingresso non coincidono. In chat controllare anche la gestione del ragionamento dei turni precedenti, [cambiata nella release][history].

## Diagnosi prima di scrivere kernel

1. **Misura leggera.** Salvare topologia, affinità, quota CPU, clock, potenza, memoria libera e link PCIe durante il carico. Su Linux con gli strumenti installati, in un terminale separato, usare [NVIDIA SMI](https://docs.nvidia.com/deploy/nvidia-smi/index.html). Contatori assenti o indicati con un trattino restano ignoti.

   ```bash
   lscpu -e=CPU,CORE,SOCKET,NODE
   nvidia-smi topo -m
   nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv
   nvidia-smi dmon -i 0 -s pucvmt -o T -d 1 -c 120
   ```

2. **Allineare le fasi.** Nei [log JSONL][logs] associare `request_start` e `request_done` per istanza e richiesta. Leggere `timings_seconds`, `engine_timing`, `speculative` e `result`. Isolare gli intervalli `throughput` interamente dentro ciascuna fase. Su intervalli con solo decode dividere le somme di `experts.transferred_bytes` per `tokens.committed_decode`, e di `experts.hits` o `experts.cpu_routes` per `experts.routes`. Escludere denominatori nulli. I [contatori di Nano][stats] sono aggregati e contano coppie token-esperto, anche ripetute. Non sommare tempi di attesa condivisi tra richieste. Se il bus mostra traffico elevato e la copia finisce sempre prima dei calcoli, ridurla può non dare alcun guadagno.
3. **Traccia mirata.** [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/) segue il processo figlio del runner. Fare una prova breve separata, poi [leggere i riepiloghi](https://docs.nvidia.com/nsight-systems/AnalysisGuide/) e la timeline distinguendo avvio, prompt, generazione e test tool.

   ```bash
   nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o mn5-smoke \
     python3 mn5.py run --suite smoke --capacity 270336 --arms mtp2 --workers 12 --output runs/traccia
   nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum mn5-smoke.nsys-rep
   ```

4. **Decidere dalla traccia.** Se la GPU attende i miss, controllare CPU, NUMA e DMA. Se i vuoti seguono la proposta, verificare copie delle probabilità, sincronizzazioni e uso dei CUDA Graph. Se dominano i prodotti degli esperti, controllare raggruppamento e banda. Se il rallentamento cresce solo con la profondità, isolare scansione dell'indice e selezione delle 2.048 chiavi nei [livelli sparsi][sparse]. Con [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) profilare solo i kernel dominanti per distinguere saturazione della banda, calcolo e occupazione. Una traccia che aggrega un intero grafo può richiedere una seconda acquisizione per nodo. Confermare i tempi **senza profiler**.

## Confronti esterni e criterio di scelta

[Basalt][basalt] riporta per una singola 5090 a 400 W, KV int8, una richiesta per volta e due avvii a freddo, 204 → 283 tok/s sulla conversazione e 203 → 447 sullo strutturato, passando da bozze spente alla finestra 4 (un token principale e tre proposte). Riporta anche 11.956 tok/s di prompt a 65.536. Cambiano i testi, la configurazione e la precisione delle [proiezioni DeltaProduct e della testa][basaltWeights]. [Abyss v1.3.275](https://github.com/zephel01/Abyss/releases/tag/v1.3.275) usa UD-Q4_K_XL e indica circa 157 tok/s in generazione e 5.875 per il prompt a 64K su 5090. Nessuno dei due risultati è direttamente confrontabile con il 256K di MN5.

La prima sfida utile è su una singola scheda, stesso limite di potenza, identici byte in ingresso e budget di uscita, tokenizer e template verificati. Iniziare senza bozze a 4.096 e 64.000, poi attivare due e tre proposte per motore dove supportate, aggiungere 262.144 e un secondo turno con modifica locale. Se i tokenizer differiscono, riportare anche byte utili al secondo e tempo alla soluzione verificata. Confrontare prima a impostazioni accoppiate e poi il miglior profilo di ogni motore che rispetta i vincoli di qualità. Basalt suggerisce due ipotesi da testare separatamente, blocchi più grandi e un ultimo blocco breve eseguito sul percorso di decode. Prima di ampliare ancora i blocchi di Nano misurare se un resto di 32, 128 o 256 token causa un caricamento di esperti sproporzionato.

### Soglie proposte per la decisione

Fissare i criteri prima dei test. Tenere un candidato se riduce di almeno il 5% la mediana del tempo client a 256K fresco o aumenta del 5% la velocità a caldo per il profilo mirato, senza perdere più del 5% sull'altro carico. Ripetere su avvii accoppiati e su un secondo host, pubblicando dati per caso e dispersione. Se l'intervallo di confidenza delle differenze, ricampionato per coppia di avvii, comprende zero, ampliare il campione. Sei avvii per variante sono troppo pochi per stimare il p95. Bloccare la promozione con OOM, troncamenti, nuove risposte vuote o regressioni su recupero esatto e strumenti. A forma invariata indagare ogni divergenza greedy. [Cambiare forma del prefill][rounding] può cambiare gli arrotondamenti e richiede un controllo funzionale separato. Per le varianti con perdita usare anche [il protocollo di qualità](qualita.md).

[geometry]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/weights.h#L5-L13
[banks]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/model.cpp#L216-L269
[span]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/executor.cpp#L624-L653
[pin]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/mistral5_core.cpp#L225-L255
[pinSpec]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/mistral5_core.cpp#L79-L98
[counters]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L2695-L2717
[propose]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/executor.cpp#L1284-L1311
[floor]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L2162-L2224
[lookup]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L2237-L2276
[split]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/core/expert_split.h#L1-L54
[cpu]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/cpu_experts.cpp#L22-L36
[decay0]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/core/expert_tier.h#L26-L46
[options]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/docs/options.md#L187-L241
[memory]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/docs/mistral5.md#L23-L49
[logs]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/docs/request-logs.md#L7-L135
[stats]: https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L3217-L3229
[stable]: https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/mistral5_core.cpp#L250-L278
[borrow]: https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L645-L711
[measure]: https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/mistral5.md#L171-L224
[fast]: https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/maintainer/quality-trade-experiments.md#L106-L169
[ppl]: https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/maintainer/quality-trade-experiments.md#L201-L207
[auto]: https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/engine.cpp#L366-L477
[drafts]: https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/mistral5.md#L137-L169
[stableSpec]: https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/mistral5_core.cpp#L83-L101
[decay1]: https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L710-L740
[history]: https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/mistral5.md#L84-L96
[sparse]: https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/mistral5.md#L345-L367
[rounding]: https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/mistral5.md#L280-L283
[head]: https://github.com/iamwavecut/ninfer-all/blob/94c6e4c0b5d212772e205a7cab1fabad74828230/docs/mistral5.md#L167-L173
[basalt]: https://github.com/jesdga95/basalt/blob/b5ac979c80bb1fe09bb8ba2b7d2746c1bc870f72/docs/models/mistral5.md#L171-L191
[basaltWeights]: https://github.com/jesdga95/basalt/blob/b5ac979c80bb1fe09bb8ba2b7d2746c1bc870f72/docs/models/mistral5.md#L21-L68
