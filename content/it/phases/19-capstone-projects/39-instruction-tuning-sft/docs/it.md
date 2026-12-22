# Capstone Lesson 39: Instruction Tuning con Supervised Fine-Tuning

> Un modello base preaddestrato sa estendere una sequenza, ma non sa seguire un'istruzione. Il supervised fine-tuning è la modifica più piccola che risolve il problema: dai al modello esempi accoppiati di istruzione e risposta desiderata, e addestri il corpo a predire i token della risposta. Il trucco è che vuoi che la loss conti solo la risposta, non l'istruzione. Questa lezione costruisce un ciclo SFT in stile Alpaca con una funzione collate personalizzata che maschera i token dell'istruzione con `ignore_index=-100`, addestra su 200 coppie istruzione-risposta e valuta su uno split di test usando l'exact-match.

**Type:** Build
**Languages:** Python (torch, numpy)
**Prerequisites:** Phase 19 lessons 30-37 (NLP LLM track: tokenizer, embedding table, attention block, transformer body, pre-training loop, checkpointing, generation, perplexity)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Formattare dati accoppiati istruzione-risposta in un'unica sequenza causale con token di confine espliciti.
- Costruire una funzione collate che maschera i token dell'istruzione in modo che la cross-entropy conti solo i token della risposta.
- Addestrare un piccolo corpo transformer con l'obiettivo SFT e osservare come si muove la metrica di valutazione.
- Implementare la generazione greedy e con campionamento a temperatura, rispettando il confine di inizio risposta.
- Calcolare l'exact-match sul test set sulle risposte generate.

## Il problema

Un modello base addestrato sulla predizione del token successivo non sa cosa sia un'istruzione. Mostragli la stringa `"What is the capital of France?"` e continuerà la domanda oppure inventerà una nuova frase. Il modello possiede il linguaggio, ma non il contratto di formato.

Il contratto SFT è un template di stringa. Ogni esempio di addestramento diventa una singola sequenza con tre regioni:

```text
<INST> What is the capital of France? <RESP> The capital of France is Paris.
```

I token di confine sono token speciali riservati al momento dell'addestramento. Il modello impara che tutto ciò che segue `<RESP>` è la risposta, e che la risposta è ciò che viene valutato. L'obiettivo di predizione del token successivo del modello base resta valido; semplicemente viene addestrato su un corpus in cui ogni esempio ha questa forma.

Però c'è un problema. Se dai l'intera sequenza a una cross-entropy classica, addestri il modello a predire anche i token dell'istruzione. L'istruzione però è data. Vuoi gradiente zero su quelle posizioni. La soluzione è la maschera.

## Il concetto

```mermaid
flowchart LR
  Pair[instruction + response] --> Tmpl[apply template<br/>INST + RESP tokens]
  Tmpl --> Tokens[token ids]
  Tokens --> Mask[loss mask<br/>-100 on instruction]
  Mask --> Model[transformer body + LM head]
  Model --> CE[cross-entropy<br/>ignore_index=-100]
  CE --> Step[backward + optimiser step]
```

`ignore_index` è una funzionalità di `torch.nn.functional.cross_entropy`. Qualsiasi posizione target uguale a `ignore_index` contribuisce con loss zero e gradiente zero. La convenzione in PyTorch è `-100`. La funzione collate costruisce due tensori per ogni esempio: `input_ids` (la sequenza completa) e `labels` (una copia di `input_ids` con le posizioni dell'istruzione sovrascritte da `-100`).

Il modello vede l'intera sequenza durante il forward pass; l'attenzione può guardare l'istruzione. La loss conta solo i token della risposta. È esattamente ciò che vuoi: condizionare sull'istruzione, predire la risposta.

## I dati

Duecento coppie istruzione-risposta vengono generate in modo deterministico in `main.py`. Coprono sei tipi di compito:

- fattuale a risposta singola (capitale di X)
- aritmetica
- estrazione di elenchi
- riassunto in una frase
- codice (print, sort)
- definizione

Ogni compito ha un'istruzione basata su template e una risposta deterministica. È volutamente semplice. L'exact-match è fragile, e la lezione usa una fixture in cui la risposta corretta è una stringa precisa. I dataset SFT reali richiedono metriche fuzzy; il principio è identico.

Gli split sono 160 di train e 40 di test. Il test set copre tutti e sei i tipi di compito, così si può riportare l'exact-match per categoria.

## Tokenizzazione e padding

Il tokenizer lavora a livello di byte, con tre token speciali riservati:

- `INST_ID = 256`: segna l'inizio della regione dell'istruzione.
- `RESP_ID = 257`: segna il confine tra istruzione e risposta.
- `PAD_ID = 258`: padding per batch di lunghezza variabile.

La sequenza è `[INST] inst_bytes [RESP] resp_bytes [PAD]*`. La funzione collate:

1. Tokenizza ogni esempio.
2. Applica il padding a ogni esempio del batch fino alla sequenza più lunga del batch.
3. Costruisce `labels` = `input_ids` traslato di uno (target del modello causale), con:
   - La regione dell'istruzione sostituita da `-100`.
   - La regione di padding sostituita da `-100`.
   - La posizione del confine `RESP_ID` stessa sostituita da `-100` (non addestri il modello a predire il token di confine; predice ciò che segue).

```mermaid
flowchart TD
  Batch[(examples)] --> Tok[encode + insert specials]
  Tok --> Pad[pad to longest]
  Pad --> Shift[shift labels by one]
  Shift --> Mask[set -100 on<br/>inst / pad / boundary]
  Mask --> Out[(input_ids, labels)]
```

Lo shift è il classico trucco causale: la posizione `i` di `input_ids` predice la posizione `i+1`, quindi `labels[i] = input_ids[i+1]` (con l'ultima posizione scartata dall'input e la prima scartata dal target). La maschera viene applicata dopo lo shift per cadere sulle posizioni giuste.

## Addestramento

```mermaid
flowchart LR
  DL[Train loader<br/>200 pairs] --> Fwd[forward]
  Fwd --> Logits[B x T x V]
  Logits --> Loss[CE with -100 mask]
  Loss --> Bwd[backward]
  Bwd --> Opt[Adam optimiser]
  Opt --> Body[(updated body)]
```

Il ciclo è il classico ciclo SFT di PyTorch. Adam, learning rate intorno a 3e-4 - 1e-3, da dieci a venti epoch su questa fixture, nessuno scheduler. Il modello è abbastanza piccolo (hidden 96, 2 blocchi, lunghezza massima 64) da addestrarsi fino alla convergenza su CPU in meno di due minuti.

Ogni cinque epoch il ciclo esegue una piccola valutazione sul set di test e stampa l'exact-match. Vedere l'exact-match salire da 0.0 all'epoch uno a circa 0.85 all'epoch quindici è la ricompensa della lezione: vedi il modello imparare il formato e le risposte allo stesso tempo.

## Generazione

In fase di valutazione il modello riceve il prefisso dell'istruzione `[INST] inst_bytes [RESP]` e genera token finché non accade una di queste condizioni:

- la sequenza raggiunge `max_len`, oppure
- il modello emette una euristica di stop speciale: due byte consecutivi di fine frase (`.`, `!`, `?`).

La lezione include la decodifica greedy più un campionatore a temperatura opzionale. L'exact-match usa la greedy perché la temperatura renderebbe la metrica stocastica. I sistemi reali spesso campionano e poi giudicano in modo fuzzy; quella pipeline è la lezione 41.

## Valutazione con exact-match

L'exact-match è la metrica testuale più severa. La stringa di risposta predetta viene normalizzata (minuscole, rimozione degli spazi ai bordi, spazi doppi collassati) e confrontata con la risposta di riferimento, normalizzata allo stesso modo. La metrica vale 1 o 0 per esempio. L'aggregato è la media.

Le pipeline SFT reali affiancano all'exact-match l'F1 a livello di token (lezione 41) e un modello giudice. L'exact-match resta utile perché è inequivocabile: se dice 0.7, esattamente il 70 percento delle istruzioni di test ha prodotto la risposta di riferimento carattere per carattere.

```figure
cc-sft-loss-mask
```

## Cosa costruirai

L'implementazione è un `main.py` più i test.

1. `InstructionTokenizer`: encoder a livello di byte con token speciali riservati. Codifica un prefisso di istruzione o una coppia completa.
2. `make_dataset`: genera 200 coppie su sei tipi di compito con seed fisso.
3. `SFTDataset`: restituisce `(input_ids, labels)` per esempio, già con la maschera preparata.
4. `sft_collate`: padding dinamico, costruisce il tensore del batch, imposta `-100` sulle posizioni di istruzione e padding.
5. `TinyGPT`: corpo transformer più LM head con pesi condivisi o separati.
6. `train_sft`: il ciclo SFT, con hook di valutazione per epoch.
7. `generate`: decodifica causale da un prefisso, greedy o campionata, con l'euristica di stop.
8. `exact_match`: confronto di stringhe normalizzate, restituisce un float in `[0, 1]`.
9. `run_demo`: costruisce i dati, addestra per venti epoch, valuta, stampa un dettaglio per categoria, esce con zero in caso di successo.

## Perché la maschera è importante

Senza la maschera, la loss tratta i token dell'istruzione come target. Il modello impara a predire l'istruzione. È un obiettivo diverso e produce un modello peggiore in due modi. Primo, la capacità del modello viene sprecata a ricostruire input che l'utente fornisce sempre. Secondo, la loss sulla risposta pesa meno nella somma dei gradienti perché i token dell'istruzione superano quelli della risposta nella maggior parte dei batch; il learning rate effettivo dell'ottimizzatore sulla parte che ti interessa è più basso di quanto volevi. La maschera non è una rifinitura: è l'obiettivo.

## Obiettivi extra

- Aggiungi un warmup del learning rate seguito da decadimento coseno. L'SFT è più sensibile al LR rispetto al preaddestramento.
- Aggiungi il logging della loss per token e disegna la curva della loss durante l'addestramento. Noterai che le prime epoch sono dominate dai token del template (`<RESP>`, prefissi comuni) e quelle successive dai token della risposta vera e propria.
- Estendi la valutazione a BLEU-1 o chrF. L'exact-match sottostima i modelli che producono una parafrasi con la stessa risposta.
- Aggiungi un chat template con formattazione multi-turno e addestra su una fixture che include domande di follow-up.

L'implementazione ti dà il contratto di formato, la maschera e il ciclo. Il cambio di obiettivo da modello base a modello che segue le istruzioni è una sola funzione collate.
