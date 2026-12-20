# Quando un dato cambia, Nano cambia conclusione?

Seconda verifica del 20 dicembre 2026. **In Pi 0.82.1 anche `off` merita un controllo.** Nelle prove il client ha omesso il livello e, con i valori predefiniti di MN5, il template ricadrebbe su `high`. Il [nuovo banco in italiano](qualita2.py) confronta direttamente tre livelli effettivi. Per ogni incarico cambia un solo numero che rende errata la prima soluzione. La misura principale è quante volte il modello risolve entrambe le versioni.

Abbiamo verificato il comportamento del client, i compiti e il valutatore senza caricare Nano. **La graduatoria di qualità fra `low`, `high` e `max` resta aperta.** Questo capitolo integra [la prima analisi](qualita.md) e [gli esperimenti su Pi](pi.md).

## 1. Il percorso di `off` dal client al template

**Osservazione.** Ho ripetuto [la sonda Pi](pi_probe.py) con l'eseguibile originale 0.82.1, directory personali temporanee, nessuna sessione persistente, estensione MN5 e un risponditore locale che restituisce sempre «OK». Ho esteso la prova a sette scelte, due profili, prima senza strumenti e poi con i quattro strumenti ordinari dichiarati. Le 28 richieste inviano `max_tokens=8192`. La tabella mostra il valore HTTP in entrambi i regimi. Nessuno strumento è stato eseguito.

| Scelta in Pi | off | minimal | low | medium | high | xhigh | max |
|---|---|---|---|---|---|---|---|
| [Profilo MN5 attuale](../pi_profile.py#L8-L20) | assente | minimal | low | medium | high | high | high |
| Profilo temporaneo con tre livelli dichiarati | low | low | low | high | high | max | max |

Con `off` nel profilo attuale mancavano anche `enable_thinking` e `chat_template_kwargs`. [L'adattatore OpenAI di Pi](https://github.com/earendil-works/pi/blob/b4f293684bba718d59cc1157679bcf6157b3a7f5/packages/ai/src/api/openai-completions.ts#L799-L814) emette un valore per `off` se la mappa lo specifica come stringa.

**Deduzione dal codice.** Senza opzioni esplicite, il [server fissato](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/translate.cpp#L216-L246) lascia il ragionamento abilitato. Il [template Nano](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/tools/chat_templates/mistral5.jinja#L6-L35) parte da `high`. Ciò vale con il [launcher ordinario](../mn5.py#L448-L456), senza inizio di risposta preimpostato o funzione forzata. Richiedere `low` esplicitamente è il modo più diretto per provare il livello minimo. Anche a quel livello [Nano può aprire il ragionamento](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/docs/mistral5.md#prompts-and-generation).

**Variante provata.** Nel secondo profilo temporaneo il campo seguente è sull'oggetto modello. [Pi esclude i livelli marcati con null](https://github.com/earendil-works/pi/blob/v0.82.1/packages/coding-agent/docs/models.md#thinking-level-map) e [porta una scelta esclusa al livello disponibile superiore, se c'è](https://github.com/earendil-works/pi/blob/v0.82.1/packages/ai/src/models.ts#L663-L697). La variante conserva tre scelte distinte. Una futura modifica del profilo dovrebbe mostrare chiaramente `low` quando riceve `off`.

```json
{"thinkingLevelMap":{"off":null,"minimal":null,"medium":null,"xhigh":null,"max":"max"}}
```

Per replicare le 28 verifiche con la CLI originale nel `PATH`, usare `python3 -B research/pi_probe.py --matrix` dalla radice del progetto. Senza il flag rimane il confronto iniziale a cinque livelli. I parametri di Pi e il contenuto del prompt reso dal motore sono due verifiche distinte.

## 2. Tre compiti con un solo dato decisivo

La struttura si ispira ai [contrast sets di Gardner et al.](https://aclanthology.org/2020.findings-emnlp.117/). Le due varianti condividono specifica, righe e ordinamento. Il dato modificato deve cambiare la soluzione. Le versioni vengono presentate come richieste indipendenti. Il modello non vede il nome della variante, la soluzione o la risposta alla versione gemella.

| Famiglia | Variazione fra le due richieste | Verifica automatica |
|---|---|---|
| [Rilascio](qualita2.py#L23-L41) | Il tempo disponibile passa da un terzo a due terzi della somma delle durate, arrotondato per difetto | Scegliere fra dieci lavori con prerequisiti. Massimizzare i punti, poi minimizzare la durata, infine confrontare le liste di ID in ordine lessicografico numerico |
| [Allarmi](qualita2.py#L43-L63) | Il minuto critico richiede almeno due oppure tre servizi indisponibili | Sovrapporre 15 finestre di quattro servizi. Restituire durata totale, durata massima consecutiva e primo inizio della sequenza massima. Lo stesso servizio conta una volta al minuto |
| [Rettifiche](qualita2.py#L65-L96) | Una quantità in conflitto appartiene a una revisione superata oppure all'ultima | Ricostruire otto lotti da 19 righe con duplicati. Restituire somma e ID del lotto maggiore, o `[]` quando la versione valida è ambigua |

**Verifica offline con Python 3.12.3.** Sviluppo, seme 29 e 30 gruppi. Un [secondo calcolo a partire dalle sole consegne](../tests/test_qualita2.py#L1-L67) ha ritrovato tutte le 180 soluzioni. Per il rilascio enumera i 1.024 sottoinsiemi. Per gli allarmi costruisce l'insieme dei minuti per ciascun servizio. Per le rettifiche elimina prima i duplicati e poi seleziona le revisioni finali. In ognuna delle 90 coppie cambia una sola parola numerica e cambia la soluzione. Con lo stesso seme si ottengono 180 richieste diverse anche nella partizione di conferma e zero testi identici fra le partizioni, confrontando i messaggi prima del template.

### Di quanto inganna un buon risultato sulla prima versione

Ho introdotto [tre errori deliberati nel calcolo di controllo](../tests/test_qualita2.py#L170-L187). La tabella quantifica i problemi sui quali ciascuna procedura difettosa dà comunque il risultato corretto. Sono **simulazioni senza modello**.

| Procedura difettosa | Prima variante | Seconda variante | Singole corrette | Coppie interamente corrette |
|---|---:|---:|---:|---:|
| Ottimizzare ignorando i prerequisiti | 14/30 | 21/30 | 35/60 | 12/30 |
| Contare gli intervalli anziché i servizi distinti | 4/30 | 4/30 | 8/60 | 3/30 |
| Rispondere sempre `[]` alle rettifiche | 0/30 | 30/30 | 30/60 | 0/30 |

Nelle rettifiche una procedura che si astiene sempre indovina il 50% degli esempi e fallisce tutte le coppie. Nel rilascio, invece, anche il criterio per coppie lascia passare 12 piani su 30 che provengono da una procedura difettosa. La misura rileva una parte degli errori. Per diagnosticare specificamente i prerequisiti, isolare **prima** dell'esperimento il sottogruppo in cui ignorarli cambia l'ottimo e pubblicarlo a parte. Tenere il campione intero come riferimento.

## 3. Eseguire il confronto e ricalcolarlo offline

Il banco usa la libreria standard di Python e il [client HTTP locale](legami.py#L17-L33). Dalla radice del progetto si può generare il piano senza rete. Per i test del banco serve pytest.

```bash
python3 research/qualita2.py plan --seed 29 --rounds 30
python3 -m pytest -q tests/test_qualita2.py
```

Il piano di 30 gruppi produce 540 richieste e un massimo teorico di 4.423.680 token generati. Con le opzioni predefinite e Python 3.12.3, `plan_hash` vale `c0f4391f80ccd5d9b028aa2904614d8e4d654c7559367a9ba84d289cbc70c03b`. Il digest identifica richieste e ordine. Conservare anche la revisione del codice, la configurazione del motore e l'identificativo dei pesi.

**Parità degli ingressi sul piano di sviluppo.** Verificati i 540 prompt con il [renderer Jinja su CPU del pin](template.cpp). Il [conteggio offline Tekken](prefissi.py) somma il testo di sistema, le impostazioni del modello, la consegna e sette token di controllo. Si stimano esattamente 204 token per gli allarmi, 216 per il rilascio e 229 per le rettifiche, identici fra i tre livelli. Sono 38.940 token in ingresso per livello prima di eventuale riuso. In una prova sul motore controllare le lunghezze con le ricevute HTTP.

I comandi seguenti sono una **prova futura** con il server MN5 già attivo, modello `nemochonk-nano` senza steering e una sola richiesta alla volta. Un gruppo pilota costa fino a 147.456 token generati. Il file deve essere nuovo. L'ultimo comando ricalcola il risultato anche a server spento.

```bash
work=$(mktemp -d)
python3 research/qualita2.py run --port 8080 --seed 29 --file "$work/dev.jsonl"
python3 research/qualita2.py score --seed 29 --file "$work/dev.jsonl"
```

- **Confronto appaiato.** Ogni gruppo contiene tre coppie, sei richieste distinte. [La pianificazione](qualita2.py#L102-L127) assegna una volta ciascuno dei sei ordini possibili di `low`, `high`, `max`. Per una consegna cambia solo `reasoning_effort`. Il seme di generazione è condiviso anche fra le due varianti. Ogni richiesta ha una conversazione nuova senza strumenti e una sola possibilità. Il [campionamento](qualita.md#2-ragionamento-e-campionamento) usa temperatura 1, top-p 1, min-p 0,005 e top-k 64.
- **Stessi limiti.** Tutti i livelli ricevono 8.192 token complessivi e `thinking_budget=5056`. Ripetere con `--budget 2048` su un nuovo file per isolare il tetto di ragionamento. I costi effettivi possono divergere. Confrontare `generated`, `reasoning` ed `elapsed_ms` per incarico corretto. Il tempo client include il viaggio HTTP e la generazione. I controlli preliminari sono esclusi.
- **Controlli preliminari.** Prima di generare, [la verifica](qualita2.py#L165-L179) controlla modello e capacità, applica [il template del server](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/llamacpp_http.cpp#L175-L185) a ogni richiesta, verifica la consegna e il livello dichiarato nel blocco di impostazioni e conta i token. La prova usa `/v1/chat/completions`. Il [parser di chat](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/openai_chat_request.cpp#L990-L1028) ha opzioni di cache proprie e il parametro `cache_prompt` è letto dal [percorso delle completion testuali](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/text_completion.cpp#L431-L437). Registrare `cached` per livello e ripetere con riuso disattivato lato server se interessa il costo a freddo.
- **Nessun testo libero nelle ricevute.** Il [valutatore](qualita2.py#L129-L163) esamina solo il contenuto finale, distinto dal [campo di ragionamento del motore](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/openai_chat_response.cpp#L285-L310). Conserva unicamente risposte interpretabili come array di massimo dieci interi da 0 a 9.999, più identificativi e contatori. Un array vuoto è diverso da una risposta vuota. Booleani, numeri decimali e spiegazioni aggiunte falliscono il formato. Anche un array esatto con `finish_reason=length` vale zero. Timeout ed errori registrati restano nel denominatore. Quando mancano i contatori, i token sono indicati a zero e il costo totale misurato diventa un limite inferiore.
- **Punteggio.** [Il valutatore offline](qualita2.py#L181-L222) rigenera il piano e le soluzioni. Scarta file incompleti, righe duplicate o riordinate, richieste diverse e contatori fuori limite. Ripetere con gli stessi argomenti `--rounds`, `--budget`, `--split` e `--seed`. Il digest rileva scambi accidentali di richieste. Chi modifica manualmente una risposta numerica può alterare i risultati, quindi conservare gli originali.

## 4. Leggere i risultati senza selezionare la prova migliore

Per ogni livello dividere `correct` per `6 × rounds` e `both` per `3 × rounds`. Leggere anche `correct_rilascio`, `correct_allarmi` e `correct_rettifiche`, ciascuno su `2 × rounds`. I contatori `won_vs_high` e `lost_vs_high` misurano i guadagni e le perdite sulle singole richieste. I corrispondenti `both_won_vs_high` e `both_lost_vs_high` confrontano le coppie complete. Controllare sistematicamente `length`, `format`, `wrong` ed `error` prima di attribuire una differenza al ragionamento.

Definire in anticipo il numero di gruppi e la differenza di successo utile. Provare le opzioni su `dev`, fissare il confronto primario e usare poi `--split test` con un nuovo seme riservato. Conservare le due varianti e i tre livelli insieme quando si ricampionano le coppie per famiglia. Cambiare seme genera altri incarichi, quindi non misura la stabilità sullo stesso incarico. Il generatore è pubblico e le famiglie restano le stesse. Per una decisione sul coding reale servono anche modifiche su repository mai usati nella selezione e test indipendenti come nel [protocollo generale](qualita.md#5-benchmark-proposto-riproducibilità-e-decisione).

Un vantaggio di `max` sulle coppie a pari limite, accompagnato da più secondi per incarico corretto, giustificherebbe una prova mirata sui compiti difficili. Se prevalgono le risposte interrotte, verificare prima il compromesso tra ragionamento e spazio per la risposta. Se la differenza sparisce sulla conferma, mantenere il riferimento.
