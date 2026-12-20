# Contesto di Nano su una RTX 5090

20 dicembre 2026 · [Profilo MN5](../nano.json) · [Calcolatore](capacita.py) · [Esperimento Pi](pi.md)

**Prima prova da fare.** Una richiesta con 524.288 token di input, poi una con 1.040.384, FP8, un solo slot, prima senza bozze e poi con MTP2. La memoria di sequenza stimata a un milione di posizioni con MTP2 è 6,48 GiB. La 5090 è una candidata ragionevole per la prova. Mancano ancora misure locali a quella profondità su accuratezza, attese e traffico degli esperti.

## Quattro limiti diversi

| Limite | Cosa possiamo affermare |
|---|---|
| Modello | Mistral dichiara [una finestra da 1M](https://docs.mistral.ai/models/mistral-5-nano). Il [checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/params.json) indica 1.048.576 posizioni. Il [costruttore Nano](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/mistral5_core.cpp#L98-L103) rifiuta capacità superiori e le estensioni RoPE/YaRN. L'attenzione è NoPE. |
| Motore e lancio | [`serve`](../mn5.py#L563-L579) imposta 270.336 per slot. La CLI di servizio non ha un'opzione per aumentarla. [`run` e `plan`](../mn5.py#L28-L35) hanno già le suite `512k` e `1m`. Su RTX PRO 6000, esperti su GPU, upstream riporta una [richiesta da un milione di input e 128 di output](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/mistral5.md#measurements). È evidenza su un'altra macchina. |
| Client | [Pi](../pi_profile.py#L9-L20) dichiara 270.336 e 8.192. La versione 0.82.1 tiene anche un margine di 4.096 sulla propria stima. [Per ottenere il tetto da 8.192](qualita.md#la-finestra-utile-dipende-dal-client) conviene restare entro 258.048 token stimati col profilo corrente. La stima può sbagliare e la compattazione può intervenire prima. |
| Utilità | I [test esistenti](../benchmarks/parallel-retrieval.json) documentano quattro prompt disgiunti da 262.144 e 12 valori esatti. Il milione complessivo apparteneva a quattro storie indipendenti. La capacità di correlare parti lontane nello stesso problema richiede un'altra prova. |

Il budget prudenziale è `P + O ≤ C`. P è l'intero input **dopo** il template, inclusi schema degli strumenti e storia. O comprende ragionamento, chiusura, risposta e chiamate. Il motore ammette in alcuni percorsi [un ultimo token in più](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/effective_thinking_budget.h#L37-L43). Il calcolatore evita di contarci. Per un eventuale profilo da 1M impostare motore e client a 1.048.576, lasciare 8.192 in uscita e prevedere fino a 1.040.384 token renderizzati, circa 1.036.288 **stimati da Pi** con il margine aggiuntivo. Verificare `/v1/models` e il payload prima dell'uso. Non modificare la sola dichiarazione del client.

## Quanta memoria serve

Le [dimensioni](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/weights.h#L5-L13), la [storia convolutiva](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/kernels.h#L14-L22), il [formato delle righe](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/kv_rows.h#L78-L97) e le [allocazioni](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/executor.cpp#L208-L268) permettono il calcolo seguente per il modello testuale del pin.

- Nano ha 32 stati ricorrenti. Una copia richiede `32 × (24 × 128 × 64 × 4 + 3 × (3072 + 9216 + 4608) × 2) = 28.409.856` byte. MTP aggiunge 6.144 byte per lo stato nascosto.
- Per posizione, otto righe target da 656 byte sommano 5.248 byte. Con MTP si aggiunge una riga BF16 da 1.280 byte. Il totale sale a 6.528 per **qualunque** larghezza MTP attiva.
- Oltre alle righe si mantengono lo stato corrente, un checkpoint e copie temporanee per la verifica. Con MTP2 sono di norma quattro copie complessive. Se le sole copie temporanee richieste su tutti gli slot superano 1 GiB, il pin ne tiene una per slot e può ricalcolare i passi accettati. Con lookup è la massima larghezza tra lookup e MTP a contare. I calcoli qui usano lookup disattivato.
- Si assume il percorso standard senza contenuti multimediali, output vincolato o stati aggiuntivi. Nella release candidata [`--structured-output` attiva un ulteriore stato](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/src/runtime/engine/mistral5_core.cpp#L220-L230). Il ramo successivo [94c6e4c](https://github.com/iamwavecut/ninfer-all/blob/94c6e4c0b5d212772e205a7cab1fabad74828230/src/models/mistral5/executor.cpp#L439-L449) cambia la gestione delle copie speculative. Ricontare prima di trasferire i risultati.

**Stato logico massimo in GiB**, se ogni slot raggiunge la capacità indicata. Le ultime quattro colonne usano FP8 e MTP2.

| Input utile + 8.192 di uscita | C | Singolo senza bozze | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| 32.768 | 40.960 | 0,253 | 0,355 | 0,710 | 1,420 | 2,839 |
| 65.536 | 73.728 | 0,413 | 0,554 | 1,108 | 2,216 | 4,433 |
| 131.072 | 139.264 | 0,734 | 0,953 | 1,905 | 3,810 | 7,620 |
| 262.144 | 270.336 | 1,374 | 1,749 | 3,499 | 6,998 | 13,995 |
| 524.288 | 532.480 | 2,655 | 3,343 | 6,686 | 13,373 | 26,745 |
| 1.040.384 | 1.048.576 | 5,178 | 6,481 | 12,962 | 25,923 | 51,847 |

`python3 research/capacita.py --capacity 1048576 --slots 2 --kv fp8 --mtp 2` riproduce 12,962 GiB. A 270.336 il calcolo riproduce i 1.791 MiB per uno slot e i 7.166 MiB per quattro osservati in [MN5](../PARALLEL_RESULTS.md#four-slots). La tabella esclude pesi fissi, banchi di trasferimento, workspace, cache degli esperti, grafi, arrotondamenti e memoria riservata dal driver. Una casella inferiore a 32 GiB da sola non certifica l'avvio.

Nel [pin](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/executor.cpp#L365-L377) la cache degli esperti cede spazio quando crescono le sequenze, ma all'avvio deve essere possibile farle crescere tutte. Quattro finestre piene da 1M con MTP2 impegnerebbero 25,92 GiB. Aggiungendo circa [5,6 GiB di pesi fissi](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/docs/mistral5.md#run) si arriva a circa 31,52 GiB già prima di banchi, workspace e margini. È una configurazione da escludere su questa GPU. Due finestre sono un obiettivo di prova, con minore spazio per gli esperti. Per un carico eterogeneo vedere [ammissione e pagine](parallelismo.md).

## Dove recuperare memoria senza sacrificare il risultato

1. **Contare i token reali.** Applicare lo stesso template del server, usare il suo tokenizer e confrontare con `usage.prompt_tokens`. Annotare se il client taglia output o storia. Non trasformare i caratteri in token con un rapporto fisso. Un dump JSON, sorgente e testo italiano hanno densità diverse.
2. **Conservare FP8 come controllo.** Le otto righe target custodiscono valori che Nano arrotonda già in E4M3. Scriverli in BF16 porterebbe il singolo slot a 1M con MTP2 da 6,481 a 11,356 GiB. [NInfer documenta l'equivalenza per questi formati](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/mistral5.md#model-execution).
3. **Se serve spazio, provare `plain`.** A 1M il risparmio è 1,303 GiB per slot rispetto a MTP2. Passare solo a MTP1 libera circa 27 MiB, perché rimane l'intera riga delle bozze. A quattro decoder simultanei la politica corrente rinuncia comunque alle proposte, ma MTP rimane utile quando uno o più clienti escono.
4. **Quantizzare solo sotto verifica.** A 1M con MTP2 `k8v4`, `nvfp4`, `rk4v4` e `rk2v4-e8` portano il subtotale a 5,606, 4,731, 4,606 e 4,106 GiB. Sono opzioni del binario con perdita d'informazione. Il launcher fissa FP8. Nella [release candidata](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/mistral5.md#model-execution) esistono anche formati `sk` con pagine sigillate. Sono già documentati errori su semplici domande a 4–8K. Inoltre [il pool esplicito esclude questi formati per Nano](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/memory.md#shared-kv-page-pool). Evitare di sommare risparmi incompatibili.

## Esiste abbastanza corpus per misurare un milione?

Ho contato **1.656.395 token** sul [corpus CPython](../BENCHMARKS.md), dividendo in blocchi da 128.000 caratteri come il runner. [La prova](prefissi.py) usa Tekken v15 offline. Il conteggio definitivo appartiene al server. C'è margine per una prova da 1M, per due da 512K o per sei da 256K con segmenti disgiunti. Per otto da 256K servono almeno 2.097.152 token. Mancano circa 440.757. Aggiungere una seconda sorgente pubblica con revisione e digest fissati e controllare duplicati e separazione per client. Ripetere lo stesso codice introdurrebbe un carico artificiale di copia e possibili riusi.

[`parallel.py`](../parallel.py#L98-L135) oggi accetta due o quattro client e lavora a 262.144 token per i test profondi. Per andare oltre bisogna generalizzare anche casi, barriere, validazioni e raccolta dei tempi. Per misurare una singola storia bastano le suite correnti. Un test di hit con recupero disabilitato risponde a una domanda diversa dal ritorno dopo uno strumento con cache abilitata.

## Prove ripetibili

La prima coppia di comandi stampa i piani offline. La seconda esegue le prove sul nodo GPU con modello verificabile, corpus già pronto, GPU libera e directory nuove. Ogni comando `run` gestisce i propri processi e li ferma. Prima si può usare `--runs 1` per escludere OOM e incompatibilità.

```bash
python3 mn5.py plan --suite 512k --arms plain mtp2 --runs 3 --retrieval-only
python3 mn5.py plan --suite 1m --arms plain mtp2 --runs 3 --retrieval-only
python3 mn5.py run --suite 512k --arms plain mtp2 --runs 3 --retrieval-only --output runs/contesto512
python3 mn5.py run --suite 1m --arms plain mtp2 --runs 3 --retrieval-only --output runs/contesto1m
```

Il piano controllato dà sei recuperi per profondità, in avvii distinti, con tre semi dei marcatori per profilo. `--retrieval-only` usa 4.096 token di budget per la risposta. Senza questa opzione il test `1m` esegue una sola domanda di velocità per configurazione, il recupero con limite 1.024 e la prova strumento. Non confrontare percentuali di successo ottenute con budget diversi. [`report.py`](../report.py) riassume la velocità sui completamenti interi. Per il puro recupero leggere `exact` e `hits` delle righe `retrieval` in `results.jsonl`. In questa modalità l'assenza di prove di velocità è prevista.

### Domanda a più passaggi

Ho aggiunto [legami.py](legami.py) per distinguere il ritrovamento di una stringa dalla combinazione di tre indizi. Il compito richiede di associare una chiave a un riferimento, scegliere la revisione attiva più recente fra quattro e restituire il valore corrispondente. Tre riferimenti condividono i numeri delle revisioni, ma hanno massimi attivi diversi. Dodici valori sono distinti. I blocchi L, R e V iniziano al 10%, 45% e 80% del prompt e cambiano ordine. Le lettere di `--order` indicano quali blocchi si trovano alle tre posizioni. Le risposte corrette rimangono invariate a parità di seme. Si usano italiano, sforzo alto, temperatura zero e limite 4.096. Il corpus predefinito è CPython.

**Controllo eseguito.** Ho composto offline tutti i 36 layout con seme 42, sei ordini a sei profondità da 4.096 a 1.040.384, con testo tokenizzato da Tekken e involucro di riferimento. Ho verificato la lunghezza esatta e gli intervalli dei tre blocchi. [I test automatici](../tests/test_legami.py) usano un endpoint simulato con soluzione deterministica, comprese risposte sbagliate e contatori incoerenti. L'accuratezza del modello rimane da misurare.

Su un normale server MN5 già acceso e inattivo usare `--port 8080` fino a 262.144. Per raggiungere 1M, dopo la preparazione, con il server precedente arrestato, il seguente avvio di laboratorio usa il binario standard, le verifiche di MN5 e le stesse impostazioni di chat. L'unico cambio di capacità rispetto a un avvio standard è nella chiamata a `launch_config`. Non si installano modifiche permanenti. Su questa prova controllare che il log riporti le posizioni richieste.

```bash
python3 -B - <<'PY'
from argparse import Namespace
from pathlib import Path
import os
import mn5

root = Path.home() / '.cache/mn5'
mn5.verify_build(root)
mn5.verify_weights(root / mn5.PROFILE['weights'], mn5.PROFILE['sha256'])
args = Namespace(root=root, action='serve', sessions=1, capacity=1048576, native=False)
cmd, env = mn5.launch_config(args, 'mtp2', 12, 8091)
os.execve(cmd[0], cmd, env)
PY
```

In un altro terminale verificare prima il controllo breve, poi salire di livello. La matrice seguente invia 36 richieste effettive consecutive al server di prova. Il comando usa `/completion`, senza riuso e senza il controllo del ragionamento della chat. Il file di risultati non contiene le risposte.

```bash
./mn5 --port 8091 --status
mkdir -p runs
out=$(mktemp runs/legami.XXXXXX)
for size in 4096 65536 131072 262144 524288 1040384
do
  for order in lrv lvr rlv rvl vlr vrl
  do
    python3 research/legami.py --port 8091 --size "$size" --order "$order" --seed 42 >> "$out" || exit 1
  done
done
printf '%s\n' "$out"
```

Una risposta errata produce `exact=false` e rimane nel denominatore, anche se il valore cercato compare nel ragionamento o se la generazione raggiunge il limite. Un errore di capacità, cache o conteggio invalida la misura ed esce con errore. Registrare anche questi incidenti. Prima di attribuire il fallimento a memoria o attenzione, distinguere risposta invisibile, limite, errore di formato e scelta sbagliata. Per conferma variare i semi e invertire l'ordine delle profondità in avvii appaiati. I sei ordini di uno stesso problema sono correlati.

## Dalla lunghezza accettata alla lunghezza utile

| Domanda | Esperimento | Condizione di successo |
|---|---|---|
| Ha letto la sequenza intera? | Lunghezza esatta, riuso nullo e [tre marcatori](../mn5.py#L346-L365) | Nessun troncamento e valori esatti nell'ordine |
| Sa combinare prove? | Test L/R/V, poi varianti con stato mancante, vecchia revisione più vicina e cambi di lingua | Valore giusto o astensione quando manca una prova |
| Dipende dalla posizione? | Ruotare l'informazione decisiva e la domanda, mantenere invariata la soluzione. Vedi [Lost in the Middle](https://arxiv.org/abs/2307.03172) | Misurare il gruppo peggiore e la differenza centro-estremi |
| Comprende il codice? | [RepoQA](https://arxiv.org/abs/2406.06025), poi una modifica che richiede contratto in un file, implementazione lontana e test in un terzo | Selezione della funzione, patch verificata senza regressioni |
| Regge distrattori realistici? | [NoLiMa](https://arxiv.org/abs/2502.05167) per indizi con scarsa sovrapposizione lessicale, [RULER](https://arxiv.org/abs/2404.06654) per aggregazione e inseguimento di riferimenti | Confronto con gli stessi compiti brevi, riportando gli errori per famiglia |
| Conviene fornire tutto? | Confronto appaiato fra corpus integrale, recupero mirato e soli passaggi necessari forniti come controllo. Valutare compiti distinti come suggerisce [HELMET](https://arxiv.org/abs/2410.02694) | Successo finale, copertura delle fonti, riletture, latenza e costo per soluzione |

**Regola proposta.** Fissare prima un riferimento breve che risolva bene il compito. Se fallisce già lì, indagare il compito o l'effort. Definire contesto utile come la massima profondità *contigua* in cui la perdita di successo rispetto al riferimento resta sotto il margine scelto, ad esempio 5 punti percentuali, e si rispettano i limiti di attesa e memoria. Richiedere che il limite superiore dell'intervallo appaiato al 95% della perdita rimanga sotto il margine. Ricampionare problemi indipendenti, raggruppando ordini, traduzioni e semi di generazione. Con pochi esempi dichiarare il risultato inconcludente. Per i benchmark pubblici rispettare lunghezze e protocolli originali. Se si estendono, pubblicare separatamente i risultati delle varianti.

**Oltre la finestra fisica.** Per un repository più grande, mantenere indice di simboli, percorsi, dipendenze, revisione e intervalli di righe. Recuperare corrispondenze lessicali e semantiche, poi definizione, chiamanti, test e decisioni recenti. Confrontare 8, 16 e 32 passaggi di 512–1.024 token con il testo lungo. Fissare in testa le istruzioni stabili e in fondo la domanda e le prove recenti. Esigere citazioni verificabili con revisione e righe, invalidare i dati dei file cambiati, rileggere il testo originale prima di una modifica. Se una domanda richiede copertura esaustiva dividere il lavoro fra lettori per sottoalbero con registro dei file coperti e un verificatore finale. Misurare i file mancanti. Questo amplia i documenti consultabili nel corso del lavoro, mantenendo ciascuna singola richiesta entro la finestra.
