# Quanto costa aprire un repository con Pi

Secondo studio · 20 dicembre 2026 · [risultati per storia](turni.csv) · [sonda](turni.py) · [analisi delle combinazioni](incroci.py) · [test](../tests/test_turni.py)

**Proverei a leggere quattro file indipendenti in un turno, quando i quattro risultati insieme rientrano nel margine recente.** Nei test con 24 blocchi da 24.000 caratteri, questa sola scelta porta da 25 a 7 richieste a Pi e conserva ogni nuova lettura integra al primo invio. Nei tre scenari considerati la riduzione media del lavoro di prefill stimato è fra il 67,59% e il 72,67%. La misura riguarda i token cumulativi di input. I secondi risparmiati e la qualità della soluzione richiedono un esperimento con il modello.

La [prima edizione](pi.md) suggeriva soprattutto di cambiare la compattazione. Ora darei precedenza a una scelta già sperimentabile con l'estensione corrente. Raggruppare le letture riduce il numero di volte in cui si invia la storia, anche se il server non recupera alcun prefisso. Quando il file successivo dipende da ciò che si scopre nel primo, questo vantaggio può sparire. Evitare di leggere in anticipo materiale incerto per completare un gruppo.

## Esperimento sul client

Ho usato Pi 0.82.1, [l'estensione MN5](../mn5-context.ts), il [profilo generato dal progetto](../pi_profile.py) e il corpus pubblico di [CPython](../BENCHMARKS.md). Le dieci sezioni sono disgiunte, ciascuna con 576.000 caratteri consecutivi, a partire dall'inizio. In totale 5.760.000 caratteri dei 6.024.041 disponibili. Ogni sezione contiene 24 blocchi. Le sei granularità sono 1, 2, 3, 4, 6 e 8 letture per risposta dell'assistente.

- **Misurato.** 60 sessioni temporanee di Pi, 1.440 letture locali e 630 richieste HTTP a un risponditore su loopback. Il risponditore indica a Pi quali blocchi aprire con il vero strumento `read`. Ogni risposta intermedia contiene un breve ragionamento fisso e le chiamate pianificate. Pi invia effettivamente i risultati e il ragionamento precedente. Il risponditore termina con «OK». Nessun modello sceglie i file. Il tempo dei processi locali non entra nei confronti.
- **Ricostruito.** Ho normalizzato solo il percorso della directory temporanea nel messaggio di sistema. Ho riprodotto il sottocaso testuale di [mistral5.jinja](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/tools/chat_templates/mistral5.jinja), includendo definizione dello strumento, impostazioni, domande, ragionamento e chiamate. Il [frontend](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/qwen3_5/frontend/chat_template.cpp#L443-L481) unisce le parti di testo e interpreta gli argomenti JSON. Il [controllo C++](template.cpp) usa lo stesso renderer Jinja di NInfer sulla CPU. Tutti i 2.520 testi, incluse le varianti, coincidono byte per byte. Un controllo negativo su un testo diverso ha prodotto errore.
- **Stimato.** Conto i controlli [Tekken v15](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/tests/models/mistral5/test_mistral5_frontend.cpp#L67-L100) come token singoli e uso [il vocabolario verificato](prefissi.py) con tiktoken 0.12.0 per il testo ordinario. La corrispondenza del testo con Jinja lascia da controllare gli ID effettivi sul server. L'esperimento tiene costante la storia richiesta e ignora variazioni delle decisioni del modello. Manca l'uso token comunicato da un vero generatore, che può influenzare la compattazione automatica di Pi.

I dieci segmenti appartengono allo stesso progetto. Le percentuali sotto sono medie di differenze relative appaiate per segmento. Le colonne dei costi sono medie aritmetiche in token arrotondate all'unità. Le sezioni hanno lo stesso peso. Le escursioni riportate descrivono il campione, senza intervalli di confidenza sulla popolazione dei repository.

## Perché il massimo prefisso comune può essere ottimistico

Una storia letta ieri fino al token 80.000 potrebbe coincidere oggi fino a 75.000. Per uno stato ricorrente, avere solo l'immagine a 80.000 non basta per tornare indietro a 75.000. Il [motore fissato](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L781-L844) cerca coincidenze complete degli stati. Può tenere un'ancora, lo stato dopo la generazione e immagini aggiuntive. Una divergenza può indurre a [salvare un punto precedente](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L854-L932) per il prossimo uso. [MN5 interattivo](../native/build.py#L19-L30) può spostare l'ancora di un token per rendere economica una ripetizione esatta.

Per ogni invio indico con `P` il numero di token, con `Q` la lunghezza dell'invio precedente e con `L` la lunghezza del massimo prefisso comune fra i due, limitata a `P − 1` per ottenere i logit. Il primo invio costa sempre `P`.

| Scenario | Token freschi per invio | Interpretazione |
|---|---|---|
| Zero riuso | `P` | Tutta la storia ogni volta |
| Ancora | `P − Q` se `L = Q`, altrimenti `P` | Sopravvive una sola immagine esattamente alla fine del prompt precedente |
| Prefisso | `P − L` | Si può ripartire da qualunque posizione comune al prompt precedente |

Questi modelli servono a isolare la causa. Altri slot o immagini più vecchie potrebbero offrire una corrispondenza migliore, una copia host aggiunge tempo e una riscrittura può avere effetti futuri. Non sono limiti universali del motore. Un token fresco inserito in una storia profonda può costare più di un token all'inizio.

## Prima cambiare la dimensione del gruppo

Con l'estensione attuale il budget recente è 96.000 unità UTF-16. Ciascun blocco della prova ne occupa 24.000. Il codice in [compactTools](../mn5-context.ts#L8-L38) esamina i risultati a ritroso. I primi di un gruppo grande possono perdere il centro già al primo invio. La colonna «Integre» conta le nuove letture identiche all'originale alla loro prima presentazione, su 24 per storia. «Cambi» conta i turni in cui il nuovo prompt modifica token già inviati.

| Letture per turno | Richieste | Cambi | Integre | Zero riuso | Ancora | Prefisso |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 25 | 20 | 24 | 1.279.369 | 1.239.590 | 810.003 |
| 2 | 13 | 10 | 24 | 659.157 | 645.750 | 444.791 |
| 3 | 9 | 7 | 24 | 450.794 | 450.573 | 355.380 |
| 4 | 7 | 5 | 24 | 349.441 | 349.220 | 262.307 |
| 6 | 5 | 3 | 16 | 242.012 | 241.791 | 205.049 |
| 8 | 4 | 2 | 12 | 188.483 | 188.262 | 172.994 |

Passando da uno a quattro, sui dieci confronti il risparmio è **72,08–72,99%** senza riuso, **71,42–72,08%** con l'ancora e **67,35–67,79%** con il prefisso ideale. Il passo a otto cambia il contenuto disponibile. Un valore in una riga centrale tagliata potrebbe richiedere un altro giro. La dimensione utile dipende dai caratteri effettivi e dagli altri risultati recenti. Con blocchi da 40.000 inizierei da due. Con output piccoli e indipendenti potrei superare quattro. Una verifica sul singolo strumento serve anche per i limiti di righe e di byte di Pi.

## Poi cambiare quanto spesso si abbrevia il passato

Le alternative seguenti sono controfattuali, ottenute dalle richieste osservate e dagli stessi file originali. Sono applicate dopo ogni gruppo completo. Le chiamate, l'ordine e il ragionamento restano fissi.

- **Attuale** riproduce i dati emessi da Pi.
- **A soglia** aggiunge il nuovo gruppo integro. Se il testo degli strumenti supera 384.000 unità UTF-16, adotta l'intera storia abbreviata emessa da Pi in quel turno.
- **Protetta** esegue lo stesso ricalcolo e poi ripristina per intero il gruppo appena arrivato. La soglia è un punto di intervento. Il risultato può ancora superarla. Per passare in produzione servirebbe anche un tetto in token sulla storia completa, con una strategia per un singolo gruppo eccessivo.
- **Integrale** conserva i testi completi senza tagli.

| Gruppo | Politica | Integre | Picco massimo | Zero riuso | Ancora | Prefisso |
|---:|---|---:|---:|---:|---:|---:|
| 1 | A soglia | 24 | 166.498 | 1.601.478 | 299.809 | 297.660 |
| 4 | Attuale | 24 | 124.298 | 349.441 | 349.220 | 262.307 |
| 4 | A soglia o protetta | 24 | 166.402 | 453.549 | 214.501 | 212.599 |
| 4 | Integrale | 24 | 243.084 | 561.616 | 160.123 | 160.123 |
| 6 | Protetta | 24 | 129.173 | 288.024 | 248.705 | 246.447 |
| 8 | A soglia | 20 | 166.386 | 240.937 | 188.619 | 188.263 |
| 8 | Protetta | 24 | 166.386 | 254.283 | 201.965 | 201.608 |
| 8 | Integrale | 24 | 243.060 | 320.813 | 160.099 | 160.099 |

**Il 63,3% della prima prova è vicino al valore di questa serie solo nello stesso scenario.** Con una lettura a turno e prefisso ideale il risparmio medio della soglia è 63,21%. Senza riuso il lavoro cresce del 25,13%. A quattro letture il vantaggio rispetto alla politica attuale si riduce al 18,90% nel caso ideale e la penalità senza riuso sale al 29,75%. Con una sola ancora il vantaggio medio è del 38,56%.

Per stimare quando conviene passare alla soglia a gruppi di quattro, sia `h` la frazione di token riusabili effettivamente recuperata rispetto al massimo del singolo scenario. Con `costo = zero − h × (zero − prefisso)` e lo stesso `h` per entrambe le politiche, il pareggio fra attuale e protetta cade fra **61,9% e 69,2%** nelle dieci sezioni. Se si prende come riferimento l'ancora, il pareggio cade fra **41,8% e 44,5%**. I due denominatori sono diversi. Quando si hanno i contatori reali, confrontare direttamente i token nuovi e i tempi abbinati.

**Il risultato più promettente per il prototipo è otto letture protette.** Rispetto a quattro attuali, a parità di letture inizialmente integre, il lavoro medio cala del 27,21%, 42,16% e 23,10% nei tre scenari. Ci si espone a una storia più grande e si raddoppia il numero di letture scelte prima di osservarne il risultato. È un'ipotesi per esplorazioni in cui tutti gli indirizzi sono già noti.

## Quanto contesto rimane per gli altri agenti

A parità di caratteri, con quattro letture e tutto il testo conservato, le dieci sezioni vanno da **125.444 a 243.084 token** di picco. Al limite prudenziale di Pi di [258.048 token stimati](contesto.md#quattro-limiti-diversi) il caso maggiore lascia circa 14.964 token per tutto il materiale ulteriore rispetto a questa storia minimale. Un grande prompt di sistema, altri strumenti e molti turni di ragionamento possono consumarli subito. Le scelte di compattazione dovrebbero reagire alla pressione in token.

Per simulare otto agenti prendo il picco di ciascuna sezione, aggiungo una riserva di 8.192 token di uscita e conto le pagine con [request_bytes](capacita.py) sul motore candidato `47d3a96`. Uso 270.336 posizioni per slot, FP8, granulo 2 MiB e un pool esplicito da 8.192 MiB. Esamino tutte le 45 combinazioni di otto sezioni distinte su dieci. Poi sostituisco ciascuna delle otto con quella più costosa, senza deduplicare pagine. Nessuno di questi gruppi è stato eseguito sulla GPU.

| Gruppo e politica | Pagine MTP2, minimo–massimo in MiB | Gruppi entro 8 GiB, MTP2 | Otto volte il picco peggiore, MiB MTP2 | Gruppi entro 8 GiB senza bozze |
|---|---:|---:|---:|---:|
| 4 attuale | 4.222–4.884 | 45/45 | 6.752 | 45/45 |
| 4 protetta | 5.470–6.394 | 45/45 | 8.848 | 45/45 |
| 4 integrale | 7.716–8.934 | 8/45 | 12.656 | 45/45 |
| 6 protetta | 4.504–5.180 | 45/45 | 6.992 | 45/45 |
| 8 protetta | 5.384–6.314 | 45/45 | 8.832 | 45/45 |

Le 45 combinazioni condividono sezioni. I rapporti rappresentano una copertura di casi, senza valore di probabilità per un carico futuro. Le pagine sono solo parte della VRAM, come mostra il [bilancio di memoria](capacita2.md). Prima proverei la memoria automatica perché la riserva esplicita [può ridurre la cache degli esperti](https://github.com/iamwavecut/ninfer-all/blob/47d3a96b6885c2fd3e97ac75f94f75832d6988cd/docs/memory.md#L196-L202). Se serve ammettere anche otto sezioni pesanti contemporaneamente, controllerei gruppi da sei protetti, MTP disattivato oppure un pool maggiore.

## Riproduzione

Per leggere il CSV senza scaricare nulla e per ripetere l'esperimento con Pi, rispettivamente. Il secondo gruppo di comandi richiede Node/Pi, il [corpus e Tekken indicati qui](pi.md#riproduzione) e uv. `work` deve essere la stessa directory temporanea in cui è stato scaricato il tokenizer. Gli unici dati archiviati sono i conteggi aggregati.

```bash
python3 research/incroci.py
uv run --no-project --with tiktoken==0.12.0 python research/turni.py "$work/tekken.json" --parts {0..9} > "$work/turni.jsonl"
python3 research/incroci.py "$work/turni.jsonl"
```

Per verificare anche la resa byte per byte servono un compilatore C++20 e i sorgenti del pin. Da MN5, con `work` come sopra, estrarre in una directory nuova. Il controllo è su CPU e non richiede CUDA.

```bash
repo="$PWD"
pin=03df1d06a62860dc10dacfdbb822c17b4684e7e3
mkdir "$work/pin"
curl -fLsS "https://codeload.github.com/iamwavecut/ninfer-all/tar.gz/$pin" | tar -xz --strip-components=1 -C "$work/pin"
(
  cd "$work/pin" || exit 1
  gcc -O1 -c third_party/utf8proc/utf8proc.c -o "$work/u.o"
  g++ -O1 -std=c++20 -Ithird_party -Ithird_party/llama-jinja -Isrc -Iinclude src/text/{jinja,unicode}.cpp third_party/llama-jinja/jinja/*.cpp "$repo/research/template.cpp" "$work/u.o" -o "$work/check"
  uv run --no-project --with tiktoken==0.12.0 python "$repo/research/turni.py" "$work/tekken.json" --check-template "$work/check" --parts {0..9}
)
```

## Verifica su un server di prova

Il seguente comando replica sette prompt di una sola storia su un server MN5 già attivo, con un token richiesto ogni volta. Il risponditore controllato genera la cronologia in locale e l'output del modello non viene eseguito. La prima riga mostra la simulazione, le successive riportano i contatori del server e i secondi lato client. Questa prova richiede una GPU e resta da eseguire.

```bash
uv run --no-project --with tiktoken==0.12.0 python research/turni.py "$work/tekken.json" --pack 4 --policy current --parts 0 --port 8080
```

Ripetere per `protected` e `full` partendo da uno stato confrontabile, invertendo l'ordine delle politiche su un secondo avvio. Includere la sezione 5 che ha generato il picco maggiore nella prova integrale. Un server inattivo può contenere prefissi già pronti. Accertarsi che il primo prompt sia freddo e che il conteggio [cached_tokens](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/openai_chat_response.cpp#L176-L194) sia coerente. Sommare `fresh` ed `elapsed_s` per storia. Lo scarto fra token previsti e token reali segnala eventuali differenze di template o tokenizzazione.

Un token generato consente di misurare il riuso della storia imposta. Il passo successivo è lasciare Nano libero di scegliere gli strumenti su un insieme di problemi con file e test noti. Contare letture superflue, riletture delle righe centrali, patch corrette, tempo alla prima azione valida e al completamento. Il gruppo più grande vince solo se riduce il tempo alla soluzione verificata, sia con un agente sia con due agenti che si alternano.
