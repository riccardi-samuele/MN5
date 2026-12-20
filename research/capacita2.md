# Quante finestre profonde può sostenere una 5090?

20 dicembre 2026 · [Primo studio sul contesto](contesto.md) · [Concorrenza](parallelismo.md) · [Simulatore](capacita2.py) · [Test](../tests/test_capacita2.py)

**Aggiornamento dopo la pubblicazione della [release 2026-12-20.3](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-20.3).** Le tabelle iniziali mantengono il riferimento `2026-12-20.2` per confrontabilità. La [variante con stati condivisi](#stati-condivisi-nella-release-2026-12-203) cambia l'esito di un carico misto da 16 slot. Le prove con una sola sequenza o senza bozze conservano gli stessi costi di stato nel simulatore.

**Proverei prima otto richieste da 262.144 token oppure sedici da 131.072, senza bozze, con 8.192 token di uscita ciascuna.** Su NInfer `47d3a96` con pool esplicito, questi due carichi richiedono rispettivamente 10.832 e 11.168 MiB di pagine KV. La differenza fra i due è piccola anche includendo gli stati fissi. Se serve un milione di posizioni, partirei da una richiesta lunga e sette brevi. **Otto finestre piene da un milione sono impossibili in FP8 su 32 GiB** anche togliendo tutti i pesi e le bozze. Le sole pagine richiedono 41.984 MiB. Sedici richiedono 83.968 MiB.

**Osservazione locale.** Il massimo dimostrato rimane [quattro storie da 262.144 token](../PARALLEL_RESULTS.md#four-slots) sulla build derivata da `03df1d0` con MTP2. Il log indica 7.166 MiB di stato massimo. Qui non sono stati caricati pesi, avviati server o eseguite misure GPU. Le tabelle successive combinano conti sui sorgenti e ipotesi dichiarate. I parametri da 8 o 16 slot riguardano direttamente `ninfer-serve`. Il [launcher MN5](../mn5.py#L264-L285) ammette 1, 2 o 4.

## Dove si esaurisce la memoria

Simulo `47d3a96`, una GPU con VMM, testo Nano FP8, 10 esperti attivi, embedding in RAM, esperti host, due banchi GPU, grafi CUDA, pool KV esplicito, granulo 2 MiB. Disattivati vision, LoRA, output strutturato, lookup e fast prefill. Gli estremi sono `--spec none` e `--spec mtp --draft-tokens 2 --draft-min-p 0.5` con testa Q4. Il modello stima l'allocazione con il pool **interamente riservato**. Ogni quantità è in MiB binari.

```text
residuo per cache persistente degli esperti =
   32.768 ipotizzati
   − pesi GPU stimati (5.760 oppure 6.400)
   − due banchi (3.264)
   − riserva grafi (320)
   − altri costi e margine ipotizzati (1.024)
   − workspace stimato
   − stato fisso totale
   − conteggi di campionamento (1 oppure 2 per slot)
   − pool KV
```

Il residuo misura la sensibilità al carico con **tutte** le finestre piene. I due profili sono ipotesi sul blocco di prefill e sul numero di blocchi elaborati insieme, chiamato *span* nel log. Il motore sceglie lo span dinamicamente. Anche i casi impossibili da selezionare con la memoria residua sono utili per confrontare i costi a parità di geometria.

| Slot × capacità per slot | Senza bozze, 2.048 × 8 | MTP2, 2.048 × 8 | Senza bozze, 8.192 × 4 | MTP2, 8.192 × 4 |
|---|---:|---:|---:|---:|
| 1 × 1.048.576 | 15.414 | 13.439 | 14.091 | 12.115 |
| 2 × 1.048.576 | 10.111 | 6.801 | 8.788 | 5.477 |
| 3 × 1.048.576 | 4.808 | 162 | 3.484 | −1.161 |
| 4 × 1.048.576 | −495 | −6.476 | −1.819 | −7.800 |
| 8 × 270.336 | 9.717 | 5.995 | 8.393 | 4.671 |
| 16 × 270.336 | −1.557 | −8.360 | −2.880 | −9.684 |
| 16 × 139.264 | 8.931 | 4.688 | 7.608 | 3.365 |

Residui arrotondati per difetto. Un valore negativo indica che le ipotesi eccedono il budget anche azzerando la cache persistente. Un valore positivo molto basso segnala rischio di continui trasferimenti. La cache automatica usa la memoria disponibile e può occupare parte del margine prudenziale. Il motore non garantisce di conservarlo libero.

- **Una finestra da un milione** ha margine in entrambi i profili. Due con MTP2 implicano nel modello circa 6.801 MiB di cache con blocchi da 2.048. Il primo confronto utile è con le stesse due richieste senza bozze.
- **Quattro da un milione senza bozze** non sono impossibili per sola aritmetica. Con blocco 256 e span di otto blocchi restano appena 227 MiB, circa 71 esperti da 3,1875 MiB su 14.336. Rinunciare al secondo banco potrebbe liberare altri 1.632 MiB danneggiando la sovrapposizione fra copie e calcolo. È una prova di limite a bassa priorità. Quattro con MTP2 superano già i 32 GiB sommando pagine, stati fissi e pesi stimati.
- **Sedici da 270.336 senza bozze** restano in deficit di 678 MiB persino nel caso di un solo blocco da 256, con due banchi e i margini scelti. Meglio limitare l'input oppure accettare attese. Un avvio riuscito con condivisione automatica può nascondere questa differenza.

### Verifica delle voci

1. **Pesi.** Dalle [dimensioni](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/weights.h#L8-L35), dalle [forme](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/model.cpp#L179-L249) e dai [formati](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/maintainer/tensor-formats.md#L20-L58) ottengo circa 5.694 MiB sulle matrici principali. Stimo 2.939 di proiezioni ricorrenti e 1.200 di testa finale con C12 a **12,5 bit** inclusi i metadati, 1.213 in MXFP8 fra attenzione, MLP ed esperti condivisi, 342 di router, proiezioni latenti e indici BF16. MTP aggiunge circa 516 MiB, di cui 432 per la [testa di proposta Q4](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/tools/convert/mistral5.py#L256-L279). La conversione può lasciare matrici in BF16. Per coprire tensori minori e differenze del file uso 5.760 e 6.400 come ipotesi, sostituibili con `--weights-mib`. Sono coerenti con i [circa 5,6 GiB base dichiarati](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/mistral5.md#L26-L45).
2. **Esperti.** Due matrici 4.096 × 768 in MXFP4 a 17 byte ogni 32 valori danno 3,1875 MiB per esperto. 512 esperti danno 1.632 MiB. I [banchi di trasferimento](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/core/expert_delivery.cu#L706-L751) precedono la cache persistente. Possono scendere a uno. Quando [prestano spazio alla cache](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/core/expert_delivery.h#L119-L130) durante il decode il loro costo è già contato.
3. **Indice.** Ogni [riga di punteggi](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/kernels.h#L231-L236) richiede `ceil(C/64) × 66 × 4` byte. Il [numero di righe](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/attention.cu#L1674-L1679) mira a 264 MiB, arrotonda a multipli di 16 e mantiene almeno 128 righe nei blocchi considerati. A 1.048.576 posizioni sono **528 MiB**, anche per prompt corti. Ridurre il blocco a 256 lascia intatto questo costo.
4. **Workspace.** Si aggiungono [128 MiB di logits, 8 MiB cuBLAS, una copia dello stato ricorrente e i buffer per token](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L505-L566). Lo scratch costa 117.248 byte per token più lo spazio della ricorrenza. I residui richiedono 36 KiB a posizione di span. Le [matrici decodificate](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L645-L653) passano da 72 MiB a circa 165 con più blocchi. A 1M i due profili della tabella impegnano circa 1.682 e 3.006 MiB in totale per queste voci.
5. **Stati e campionamento.** [Stato, checkpoint e copie speculative](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L447-L503) sono per slot. Le copie speculative scendono da due a una oltre 18 slot MTP2. I [conteggi del lessico](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/sequence_core.cpp#L447-L498) richiedono circa un MiB a slot più il backup con MTP. Il margine di 1.024 MiB assorbe per ipotesi runtime, routing, metadati, altri buffer di campionamento, piccoli arrotondamenti e incertezza sulla memoria disponibile. Se sostituito con una misura evitare doppio conteggio dei grafi e dei processi esterni.

## Un milione condiviso con richieste più brevi

Fisso 8.192 MiB di pool e 8.192 token richiesti in uscita **per cliente**. Riservo prima zero oppure una finestra intera, con input di 1.040.384 token. Per ciascuno degli altri slot cerco per bisezione il massimo **input già formattato**, uguale per tutti. Il [motore prenota](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/sequence_core.cpp#L1115-L1137) anche l'uscita e un piccolo margine per la verifica. Il [pool](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/kv_page_pool.cpp#L77-L132) richiede spazio per almeno una finestra piena e unisce le pagine comuni ai piani dello stesso slot. La tabella assume pool vuoto all'inizio, nessun completamento, richieste di testo semplici e nessun altro occupante.

| Slot | Bozze | Input massimo uguale per tutti | Input massimo per ciascun altro dopo una piena |
|---:|---|---:|---:|
| 8 | Nessuna | 196.350 | 74.750 |
| 8 | MTP2 | 154.620 | 27.644 |
| 16 | Nessuna | 93.950 | 29.950 |
| 16 | MTP2 | 71.676 | 7.676 |

**Decisione pratica.** Un milione più sette prompt da 65.536 entra in 7.936 MiB senza bozze. MTP2 richiede 9.860 MiB. Per un milione più quindici da 32.768 servono 8.368 MiB senza bozze o 10.428 con MTP2. Nel secondo caso il pool supera di 310 MiB il massimo stimato conservando 8 GiB di cache esperti con blocchi da 2.048. Si può provare una cache obiettivo inferiore, ridurre la lunghezza richiesta o accettare attese della [coda FIFO](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/sequence_core.cpp#L1182-L1207). Il traguardo degli 8 GiB è una scelta per confrontare configurazioni, da validare con hit rate, traffico e velocità.

### Riproduzione solo CPU

I comandi seguenti eseguono il simulatore locale. `--cache-mib` è una soglia di progetto, distinta dall'opzione del server `--expert-cache-mib`. `--chunks` descrive lo span ipotizzato. Senza `--pool-mib` il simulatore calcola il massimo pool utile, limitato alla somma delle finestre piene. Un prompt indicato come inammissibile significa che il gruppo completo non entra.

```bash
python3 research/capacita2.py --slots 8 --capacity 270336
python3 research/capacita2.py --slots 16 --capacity 139264
python3 research/capacita2.py --slots 16 --capacity 139264 --chunk 8192 --chunks 4
python3 research/capacita2.py --slots 16 --mtp 2 --pool-mib 8192
python3 research/capacita2.py --slots 16 --mtp 2 --cache-mib 7168 --pool-mib 10428
python3 -B -m pytest -q -p no:cacheprovider tests/test_capacita2.py tests/test_research.py
```

Per ricostruire la prima tabella si può sottrarre direttamente ogni voce in byte. Il limite utile del simulatore è già troncato al numero di finestre configurate e non mostra eventuale spazio in eccesso.

```python
from research.capacita2 import MIB, fixed_bytes, page_bytes, workspace

for c, n in [(1048576, s) for s in (1, 2, 3, 4)] + [(270336, 8), (270336, 16), (139264, 16)]:
    residual = []
    for chunk, span in [(2048, 8), (8192, 4)]:
        for mtp, weights in [(0, 5760), (2, 6400)]:
            fixed = weights + 3264 + 320 + 1024 + n * (2 if mtp else 1)
            kv = n * page_bytes(c, c, 'fp8', mtp) + fixed_bytes(n, mtp)
            free = (32768 - fixed) * MIB - kv - workspace(c, mtp, chunk, span)
            residual.append(free // MIB)
    print(n, c, residual)
```

## RAM, ritorno dagli strumenti e riuso

I 28 strati di esperti occupano 45.696 MiB in RAM. Con lo strato MTP sono 47.328 MiB. Aggiungendo embedding mappato di 1.536 MiB e [budget di riferimento host di 8 GiB](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/include/ninfer/base.h#L57-L71) si arriva a **54,125 GiB senza bozze o 55,719 con MTP** per le tre sole voci. Verificare che gli esperti siano realmente residenti. Il [caricatore](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/mistral5_core.cpp#L306-L316) segnala eventuali letture da file. Riservare ulteriore RAM per processo, client, sistema, caricamento e picchi. Un limite cgroup di 64 GiB lascia in questo conto solo 8,28 GiB con MTP.

Ogni [immagine di prefisso](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L2690-L2700) porta una copia della ricorrenza più le righe fino alla posizione salvata. Il [deposito host](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/context_image_store.h#L380-L412) usa [pagine da 8 MiB](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/context_image_store.h#L283). Con immagini disgiunte complete e una sola immagine per storia si ottiene il seguente limite.

| Posizioni salvate | MiB senza bozze | Immagini in 8 GiB | MiB MTP2 | Immagini in 8 GiB |
|---:|---:|---:|---:|---:|
| 262.144 | 1.344 | 6 | 1.664 | 4 |
| 270.336 | 1.384 | 5 | 1.712 | 4 |
| 1.048.576 | 5.280 | 1 | 6.560 | 1 |

La condivisione di prefissi può aumentare il numero di storie e più checkpoint per storia possono ridurlo. La cache serve al ripristino dopo lo sfratto. Gli slot residenti possono riprendere direttamente in GPU. Otto storie MTP2 disgiunte da 262.144 richiederebbero 13 GiB per una copia ciascuna, portando insieme le tre voci a 60,719 GiB. Con sedici si sale a 73,719 GiB. **Provare il ritorno dopo rotazione completa degli slot**, contando il prefill rifatto, prima di aumentare la RAM di prefisso. Con `--host-cache-mib auto` il [dimensionamento](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/host_memory.cpp#L15-L65) avviene dopo il caricamento e sottrae la riserva prima dei tetti. Impostare un tetto sperimentale con `--host-cache-max-mib` e verificare il budget effettivo dopo il tentativo di bloccare le pagine.

## Perché il massimo cambia dopo l'avvio

Nel [pin `03df1d0`](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/executor.cpp#L365-L395) il controllo delle righe ancora da materializzare e della riserva precede l'allocazione dei banchi. Per validarlo bisogna arrivare davvero vicino ai limiti di tutte le sequenze. `47d3a96` modifica il comportamento in tre punti.

1. **Scelta del blocco.** Con [esperti host](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/mistral5_core.cpp#L250-L305) il tentativo parte fino a 8.192 e dimezza fino a 256 su errore di memoria durante la costruzione dell'esecutore. In alcune configurazioni senza pool e senza cache esperti fissa riprova poi condividendo il contesto. La condivisione automatica può quindi cambiare sia la memoria prenotata sia le attese. Rilevare il messaggio `they share the attention caches`. Il successo della costruzione precede il riscaldamento e il campionatore.
2. **Span.** Lo [scheduler interno](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L1011-L1039) prova fino a 8, poi 4, 2, 1 blocchi. Con cache esperti automatica richiede fra l'altro almeno otto volte il costo dei residui addizionali dopo le deduzioni iniziali. Con blocco 8.192 e span 65.536 significa almeno 16.128 MiB disponibili in quella fase. Un pool grande può ridurre lo span. Ripetere il calcolo con il valore letto nel log.
3. **Memoria elastica.** [Con VMM e senza budget espliciti](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L416-L424) lo scratch permanente copre al massimo 2.048 token. Un prefill più largo [prende memoria in prestito](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L1044-L1077) e può restringere la cache degli esperti. Con blocco 8.192 e span 32.768 sono circa 2.068 MiB transitori oltre alle voci permanenti. Il [controllo di avvio](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L671-L704) contabilizza anche due banchi quando è previsto il prestito. Il pool esplicito disattiva questo meccanismo e trattiene i buffer dimensionati per il blocco intero. Questo spiega perché a parità di `--max-context` e `--max-concurrency` il costo di un pool esplicito non si deduce dalla sola dimensione delle pagine.

### Controllo con un risultato upstream

Su Nano configurato per otto sequenze da 1.048.576, [NInfer riporta](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/memory.md#L196-L202) 87,6 token/s dopo un prompt di 4.169 token con condivisione automatica, 73,5 con pool di 5.248 MiB e 57,1 col pool esteso a tutto lo spazio condivisibile. Le cache degli esperti misuravano rispettivamente 12.350, 6.167 e 1.508 MiB. Il calo relativo è del 16,1% e 34,8%. È un riscontro sul costo di riservare le pagine subito, a contesto effettivo breve. Non dimostra otto decode simultanei profondi e il rapporto non è trasferibile alla 5090. **Per la velocità provare prima la condivisione automatica**, poi un pool minimo che garantisca il carico richiesto.

### Limite dei formati compressi

Per otto finestre piene da 1M senza bozze, `rk2v4-e8` richiede 22.528 MiB di sole righe. Tenendo le altre voci del primo profilo della tabella si superano i 32 GiB di oltre 2 GiB. Il formato `sk2v2` scende a 18.816 MiB, ma richiede [buffer aggiuntivi](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L545-L562) e [il motore esclude il pool esplicito su Nano](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/engine.cpp#L957-L961). Il simulatore FP8 non copre queste varianti. [NInfer documenta errori di recupero con `sk2v2`](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/mistral5.md#L362-L380) già a 7.660 token. Con sedici finestre piene persino questa variante richiederebbe 37.632 MiB prima di pesi e buffer.

## Come trasformare l'ipotesi in prova

- **Calibrazione.** Con testo sintetico e stessi pesi ripetere il riferimento 4 × 270.336, quindi una finestra piena da 1M. Da [`server_start`](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/serve/request_log.cpp#L933-L958) raccogliere solo la parte `memory`, fra cui `weights.capacity_bytes`, `workspace.capacity_bytes`, `sequence.capacity_bytes`, `sequence.used_bytes` e `host_kv_capacity_bytes`. Nel [riepilogo del motore](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/sequence_core.cpp#L3483-L3512) il workspace include già banchi e metadati. Confrontarlo con la voce del simulatore **più** i banchi. `runtime_reservation_bytes` include anche la cache e la capacità logica delle sequenze. Evitare di sommarlo di nuovo. Il [messaggio di avvio](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/mistral5_core.cpp#L283-L305) riporta blocco, span e cache esperti. Misurare separatamente picco fisico GPU, memoria del cgroup, pagine bloccate e fallback al disco.
- **Carico omogeneo.** Dopo i casi brevi del [primo piano](parallelismo.md) provare su `47d3a96` le opzioni `--max-concurrency 8 --max-context 270336 --kv-page-budget 10832 --spec none --prefill-chunk 2048` oppure `--max-concurrency 16 --max-context 139264 --kv-page-budget 11168 --spec none --prefill-chunk 2048`, sostituendo le opzioni equivalenti e togliendo i parametri delle bozze. Sono minimi teorici di pagine a 2 MiB. Ricalcolarli se cambia la granularità. Ripetere senza pool e con il blocco automatico, una variazione alla volta.
- **Carico misto.** Con 8 slot, capacità 1.048.576 e pool 8.192 MiB, inviare prima una piena e sette da 65.536 + 8.192 senza bozze. Ripetere con MTP2, prevedendo attesa, poi con pool 9.860 MiB. Provare ordine inverso e cancellazione della lunga. Controllare tempi di ammissione e restituzione delle pagine. Per provare davvero la sovrapposizione, predisporre anche un gruppo con prefissi riusabili e uscita lunga, verificando che la prima generazione sia ancora attiva all'inizio dell'ultima.
- **Scarto.** Interrompere l'aumento alla prima perdita di correttezza, troncamento, errore di memoria o fallback incompatibile con la prova. Registrare quante richieste hanno raggiunto il decode insieme e quante hanno aspettato. Ripetere a freddo, a caldo e dopo rotazione. Confermare il profilo solo se aumenta i compiti corretti completati per ora entro il limite di latenza del caso d'uso, rispetto a due e quattro slot sulla stessa macchina.

## Stati condivisi nella release 2026-12-20.3

**Con 16 slot la sola modifica alla memoria di verifica libera circa 786 MiB per MTP2.** Con le ipotesi precedenti la combinazione di una finestra piena e quindici richieste da 32.768 token più 8.192 di uscita passa da un deficit di 310 MiB a un avanzo di 476 MiB, mantenendo l'obiettivo di 8 GiB di cache degli esperti. È un confronto condizionato, con poca tolleranza a differenze di workspace, pesi e memoria disponibile.

Nella [release 2026-12-20.2](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/models/mistral5/executor.cpp#L447-L479) le immagini intermedie sono riservate per ogni slot. Quando supererebbero 1 GiB, si conserva una sola riga per slot e in alcuni casi si ripete il calcolo. Con MTP2 questo accade al diciannovesimo slot. Per questo motivo la differenza di memoria fra le due release diminuisce all'improvviso a 19.

Nel [nuovo motore](https://github.com/iamwavecut/ninfer-all/blob/28179d612263a4f756d507947fef58e177e11abf/src/runtime/engine/mistral5_core.cpp#L218-L226), la [funzione verification_rows](https://github.com/iamwavecut/ninfer-all/blob/28179d612263a4f756d507947fef58e177e11abf/src/runtime/contract/draft_round.h#L8-L26) calcola il picco di un singolo giro. Con un decoder attivo vale la larghezza completa, con due o tre al massimo una bozza per decoder e da quattro in su zero. Per S slot e D bozze positive, senza lookup, occorrono quindi `max(D, min(S, 3))` righe in tutto. Ogni richiesta mantiene anche lo stato corrente e un checkpoint. [Il buffer condiviso](https://github.com/iamwavecut/ninfer-all/blob/28179d612263a4f756d507947fef58e177e11abf/src/models/mistral5/executor.cpp#L444-L459) contiene stati intermedi di verifica. I contenuti delle storie restano distinti. Se si attiva anche il lookup, la larghezza è la maggiore fra i due tipi di bozza. Il simulatore qui assume lookup spento.

Per isolare la modifica ho usato FP8, MTP2, capacità per slot 1.048.576, 2.048 × 8, 6.400 MiB di pesi, cache obiettivo 8.192 MiB, margine aggiuntivo 1.024 MiB e pagine da 2 MiB. Le due colonne a destra sono massimi del simulatore, arrotondati per difetto a pagine intere e limitati dalla somma delle finestre. Tutte le quantità sono in MiB.

| Slot | Stato fisso .2 | Stato fisso .3 | Risparmio | Pool massimo .2 | Pool massimo .3 |
|---:|---:|---:|---:|---:|---:|
| 1 | 108,40 | 108,40 | 0 | 6.528 | 6.528 |
| 2 | 216,80 | 162,60 | 54,20 | 11.664 | 11.718 |
| 4 | 433,59 | 298,10 | 135,50 | 11.444 | 11.578 |
| 8 | 867,19 | 514,89 | 352,29 | 11.002 | 11.354 |
| 16 | 1.734,38 | 948,49 | 785,89 | 10.118 | 10.904 |
| 18 | 1.951,17 | 1.056,88 | 894,29 | 9.898 | 10.792 |
| 19 | 1.544,68 | 1.111,08 | 433,59 | 10.302 | 10.736 |
| 32 | 2.601,56 | 1.815,67 | 785,89 | 9.220 | 10.006 |
| 64 | 5.203,12 | 3.550,05 | 1.653,08 | 6.554 | 8.206 |

Il budget di pagine necessario per lo stesso gruppo di richieste rimane invariato. Si amplia lo spazio dove può entrare quel budget. La quarta riga rende particolarmente interessante misurare la coda da otto quando i client si alternano fra strumenti e generazione. A sedici, il punto delicato è verificare il margine del pool da 10.428 MiB e le latenze durante un prefill da 1M. La tabella non dimostra l'avvio di un servizio con 64 generazioni utili in parallelo.

Ho compilato la funzione C++ del tag sulla CPU e confrontato le righe con [state_bytes](capacita2.py) per 1–64 slot e larghezze 0–3. Tutte le 256 combinazioni coincidono. Il [test locale](../tests/test_capacita2.py) enumera anche i giri possibili. Per ricalcolare i due massimi e provare il budget misto usare i seguenti comandi.

```bash
python3 research/capacita2.py --slots 16 --mtp 2 --release 2026-12-20.2
python3 research/capacita2.py --slots 16 --mtp 2 --release 2026-12-20.3
python3 research/capacita2.py --slots 16 --mtp 2 --release 2026-12-20.3 --pool-mib 10428
```

Per una prova corretta usare le build originali dei due tag, con le stesse impostazioni esplicite e un profilo senza bozze come controllo. Il nuovo [percorso BF16 per RTX A6000](https://github.com/iamwavecut/ninfer-all/blob/28179d612263a4f756d507947fef58e177e11abf/src/models/mistral5/executor.cpp#L1141-L1152) non si applica al nome RTX 5090. Per la parte nativa MN5 ho ricontrollato gli agganci testuali di [build.py](../native/build.py). Anche con il tag .3 si ritrovano 10/10 sostituzioni dello scheduler, 1/1 del gate MTP e solo 6/8 dell'esecutore. Restano da adattare le due scritture dei blocchi mixer e FFN. L'aggiornamento del runtime del servizio richiede anche versioni e digest coerenti.
