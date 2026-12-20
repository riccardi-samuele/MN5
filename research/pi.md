# Due esperimenti offline con Pi

20 dicembre 2026 · MN5 `b80161f` · Pi 0.82.1 · Node 22.23.1. Nessuna inferenza. Il primo esperimento osserva HTTP, il secondo conta token prima del rendering della chat.

## Quanta elaborazione chiede davvero Pi

Con [pi_probe.py](pi_probe.py) ho avviato dieci processi Pi in directory temporanee, con [l'estensione MN5](../mn5-context.ts) e un endpoint HTTP su loopback che restituisce sempre «OK». Ogni turno parte senza sessione né strumenti. Ho osservato il campo `reasoning_effort` della richiesta. Tutte le richieste indicavano `max_tokens=8192`.

| Valore chiesto a Pi | low | medium | high | xhigh | max |
|---|---|---|---|---|---|
| Profilo di [pi_profile.py](../pi_profile.py) | low | medium | high | high | high |
| Stesso profilo con mappa sul modello | low | medium | high | max | max |

Il secondo profilo aggiunge solo `"thinkingLevelMap":{"xhigh":"max","max":"max"}` all'oggetto modello. [Pi esclude i livelli estesi privi di mappatura](https://github.com/earendil-works/pi/blob/b4f293684bba718d59cc1157679bcf6157b3a7f5/packages/ai/src/models.ts) e [documenta come abilitarli](https://github.com/earendil-works/pi/blob/b4f293684bba718d59cc1157679bcf6157b3a7f5/packages/coding-agent/docs/models.md). La traduzione di `xhigh` lato server ha effetto soltanto se il client lo invia. Per un confronto di qualità, registrare il payload effettivo, l'effort reso nel template e il budget di ragionamento separatamente. La prova dimostra la trasmissione del parametro. Per stabilire l'effetto sul risultato servono risposte del modello.

## Quanto prefisso rimane invariato

[compactTools](../mn5-context.ts#L8) ricalcola da destra i limiti di testo a ogni invio. Quando un blocco vecchio passa da intero ad abbreviato, il prefisso comune col turno precedente si ferma dentro quel blocco. [Nano aggiorna anche uno stato ricorrente](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/docs/mistral5.md#prefix-reuse). Un suffisso identico dopo una modifica può richiedere un nuovo prefill.

Ho simulato sequenze di risultati `read` consecutivi sulla [libreria di CPython](../BENCHMARKS.md), partendo ogni volta dall'inizio. Ho usato il vocabolario e l'espressione regolare di Tekken v15, verificando gli ID di un [esempio multilingue di NInfer](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/tests/models/mistral5/test_tekken.cpp#L41-L62). Ogni blocco è tokenizzato separatamente. A ogni turno si aggiunge un solo risultato e si confrontano i token con il turno immediatamente precedente, rispettando i confini dei blocchi.

- **Attuale** richiama l'estensione del repository a ogni turno.
- **A soglia** conserva i blocchi invariati e, oltre 384.000 unità UTF-16 di testo, riapplica la funzione corrente all'intera storia originale. Soglia scelta per sperimentare un margine di 96.000 rispetto ai due budget base. È un prototipo offline.
- **Fisso** applica subito il taglio a 12.000 unità con lo stesso marcatore e le stesse estremità. Perde il centro anche dell'ultimo blocco lungo.
- **Integrale** lascia tutte le letture intatte.

Per ogni turno, i token da elaborare nel caso ideale sono la lunghezza corrente meno il massimo prefisso identico al turno precedente. La colonna «con riuso» somma questi costi, compreso il primo turno. Un checkpoint ideale esattamente sul confine e il riuso della sola storia precedente sono assunzioni esplicite. «Senza riuso» somma gli input interi. Entrambe le colonne contano esclusivamente il testo degli strumenti. «Cambi» conta i turni che modificano la storia preesistente.

| Letture × caratteri nominali | Politica | Picco token | Cambi | Con riuso ideale | Senza riuso | Nuove letture integre |
|---|---|---:|---:|---:|---:|---:|
| 24 × 24.000 | Attuale | 71.179 | 20 | 707.552 | 1.129.355 | 24/24 |
| | A soglia | 94.386 | 2 | 259.877 | 1.416.605 | 24/24 |
| | Fisso | 70.642 | 0 | 70.642 | 895.702 | 0/24 |
| | Integrale | 140.685 | 0 | 140.685 | 1.773.397 | 24/24 |
| 48 × 12.000 | Attuale | 72.542 | 24 | 1.762.063 | 2.613.256 | 48/48 |
| | A soglia | 94.401 | 2 | 276.590 | 2.873.296 | 48/48 |
| | Fisso o integrale | 140.707 | 0 | 140.707 | 3.476.560 | 48/48 |
| 16 × 40.000 | Attuale | 61.557 | 14 | 365.734 | 632.019 | 16/16 |
| | A soglia | 92.676 | 2 | 218.725 | 918.675 | 16/16 |
| | Fisso | 47.727 | 0 | 47.727 | 408.593 | 0/16 |
| | Integrale | 155.582 | 0 | 155.582 | 1.337.138 | 16/16 |

**La scelta cambia con il tasso di riuso.** A soglia si risparmia il 63,3%, 84,3% e 40,2% del lavoro ideale rispetto all'attuale. Senza riuso, il testo da processare aumenta rispettivamente del 25,4%, 10,0% e 45,4%. Nel primo scenario, se si realizza la stessa frazione `h` del prefisso ideale nelle due politiche, il costo è `senza_riuso − h × (senza_riuso − con_riuso)`. La soglia conviene sopra circa il 39,1% di riuso realizzato. I due valori di `h` possono però divergere.

Questi numeri non misurano il tempo GPU. Restano fuori prompt di sistema, ragionamento, chiamate e risposte dell'assistente, token di controllo, riordini e compattazione nativa di Pi. Sono tre suddivisioni correlate dello stesso codice. Il server può avere più checkpoint, ripristini allineati a blocchi, eviction o nessun riuso. Un aumento del picco può anche espellere esperti dalla GPU.

**Prova successiva.** Confrontare attuale, integrale finché entra e a soglia su storie di codice, log e testi multilingue. In una versione per Pi tenere il testo già trasmesso stabile per ID della chiamata fino alla soglia in token e invalidarlo al cambio di ramo o alla compattazione. Eseguire anche un turno che richieda una riga centrale tagliata e contare riletture, errori e consumo totale. Registrare per ogni ritorno dagli strumenti token effettivi del template, cache finale, prefill eseguito, tempo al prossimo strumento valido e picco di memoria. Promuovere la politica solo se accelera il completamento corretto anche con due agenti e non aumenta overflow o perdita di informazioni. La sessione originale deve restare integra.

## Riproduzione

Dalla radice del progetto. Il primo comando usa la CLI Pi installata. Il secondo esperimento richiede solo Node, il corpus e il [tokenizer pubblico di Mistral](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07), senza i pesi. Lo script controlla entrambi i digest e usa tiktoken come implementazione BPE.

```bash
python3 research/pi_probe.py
python3 mn5.py corpus
work=$(mktemp -d)
curl -fLsS https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/tekken.json -o "$work/tekken.json"
uv run --no-project --with tiktoken==0.12.0 python research/prefissi.py "$work/tekken.json"
```
