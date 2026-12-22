# Dataset tokenizzato con finestra scorrevole

> Un'esecuzione di pretraining è una funzione dagli id dei token ai gradienti. Questa lezione costruisce il nastro trasportatore che fornisce gli id.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 04 lessons, Phase 07 transformer lessons, Lesson 30 of this phase
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Convertire un corpus grezzo in un flusso di id di token chiamando il tokenizer una sola volta.
- Suddividere il flusso di id in finestre di lunghezza fissa con uno stride di sovrapposizione configurabile.
- Costruire un Dataset PyTorch che restituisce tensori di input e target per la previsione del token successivo.
- Avvolgere il dataset in un DataLoader con uno shuffle deterministico inizializzato per epoch.
- Ragionare sul compromesso tra stride, ridondanza e dimensione effettiva del dataset.

```figure
cap-sliding-window
```

## Il quadro

Un'esecuzione di pretraining legge un batch di id di token alla volta e aggiorna il modello. La forma di ogni batch è fissata dal contratto di addestramento. Per un modello linguistico causale, il batch contiene `(B, T)` id di input e `(B, T)` id di target, dove il target è l'input spostato a sinistra di uno. Il compito della pipeline dei dati è produrre quel contratto su richiesta, in modo deterministico e riproducibile, a partire da un corpus che può essere di diversi gigabyte di testo grezzo.

Questa lezione costruisce la pipeline. Il tokenizer della lezione precedente trasforma il testo in una lunga lista piatta di id. Una finestra scorrevole suddivide quella lista in esempi di addestramento. Un Dataset personalizzato espone gli esempi come tensori. Un DataLoader li raggruppa in batch e li mescola con un seed noto.

## Il contratto sulla forma

Un LM causale consuma id di forma `(B, T)` dove `B` è la dimensione del batch e `T` è la lunghezza del contesto. Il target alla posizione `t` è l'input alla posizione `t+1`. Questo significa che ogni esempio di addestramento copre `T+1` id grezzi. Lo stride della finestra controlla quanta sovrapposizione esiste tra esempi consecutivi.

```mermaid
flowchart LR
    A[raw corpus text] --> B[tokenizer.encode]
    B --> C[flat list of ids]
    C --> D[sliding window slicer]
    D --> E[(id_window_0)]
    D --> F[(id_window_1)]
    D --> G[(id_window_n)]
    E --> H[PyTorch Dataset]
    F --> H
    G --> H
    H --> I[DataLoader with seeded shuffle]
    I --> J[batches of B x T+1 ids]
    J --> K[split into input and target]
```

Lo slicer non oltrepassa mai il confine del corpus. Se l'ultima finestra non ha abbastanza id per riempire `T+1` posizioni, lo slicer la scarta. Riempire la coda con `<|pad|>` è anch'essa una scelta valida, ma complica la maschera della loss. In questa lezione scartiamo.

## Perché una finestra scorrevole

Un corpus di pretraining è un lungo flusso di id. Se il modello vedesse solo finestre non sovrapposte, ogni esempio di addestramento gli insegnerebbe gli stessi confini di `T`. Regolare lo stride sposta quei confini, così il modello vede compiti di previsione del token successivo più vari.

Uno stride di `T` produce finestre non sovrapposte. Uno stride di `T // 2` produce una sovrapposizione del cinquanta per cento e raddoppia il dataset effettivo. Uno stride di `1` produce la massima sovrapposizione e aumenta il dataset di un fattore `T`. Il costo è più calcolo per epoch. Il beneficio è più diversità dei confini. La maggior parte delle esecuzioni di pretraining usa uno stride pari alla lunghezza del contesto, perché il corpus è già molto più grande di quanto il modello riesca a finire in un'epoch, quindi l'argomento della diversità dei confini è più debole.

## La classe Dataset

Un Dataset PyTorch ha due metodi obbligatori. `__len__` restituisce il numero di esempi. `__getitem__` restituisce un esempio come coppia di tensori. Il nostro Dataset memorizza il flusso di id codificato e lo stride. Indicizzarlo calcola al volo l'inizio della finestra, quindi il costo di memoria è una copia del flusso di id indipendentemente da quanti esempi produca lo stride.

```mermaid
sequenceDiagram
    participant Trainer
    participant DataLoader
    participant Dataset
    participant Tokenizer
    Trainer->>DataLoader: iter(dataloader)
    DataLoader->>Dataset: __len__
    DataLoader->>Dataset: __getitem__(i)
    Dataset->>Dataset: window = ids[start:start+T+1]
    Dataset->>DataLoader: (input_ids, target_ids)
    DataLoader->>Trainer: batch (B,T) input, (B,T) target
    Note over Tokenizer,Dataset: tokenizer.encode runs once at build time
```

Lo spostamento di uno avviene dentro `__getitem__`. Il Dataset restituisce `(input, target)` dove `input = window[:-1]` e `target = window[1:]`. Entrambi sono tensori long di PyTorch. Il ciclo di addestramento li tratta come verità di riferimento.

## Shuffle deterministico

Un DataLoader con `shuffle=True` legge da un generatore casuale di PyTorch. Passando un `torch.Generator` esplicito inizializzato per epoch, otteniamo lo stesso shuffle ogni volta che l'esecuzione viene riavviata. Questa proprietà conta quando vuoi confrontare due esecuzioni che differiscono solo per un singolo iperparametro. Senza un seed, due esecuzioni vedono i dati in ordini diversi e le curve di loss divergono per ragioni estranee alla modifica.

Il contratto sul seed in questa lezione è semplice. `epoch_seed = base_seed + epoch_index`. Il seed di base viene passato alla costruzione. L'indice dell'epoch viene incrementato dal trainer all'inizio di ogni epoch. Una nuova esecuzione con lo stesso seed di base vede sempre lo stesso ordine in ogni epoch.

## Batch sampler

Il sampler predefinito di PyTorch sceglie gli indici in modo uniforme a caso senza reinserimento. È ciò che vogliamo per il pretraining. Per il fine-tuning su un piccolo dataset il contratto è lo stesso. Il DataLoader assembla un batch chiamando `__getitem__` `B` volte e impilando i risultati. Poiché ogni esempio ha la stessa lunghezza per costruzione, non serve alcuna logica di padding.

La lezione tiene `num_workers=0` per semplicità. In un'esecuzione di produzione i worker parallelizzano le chiamate a `__getitem__`. Con la nostra pipeline questo è per lo più ininfluente, perché il lavoro è solo una fetta di un tensore in memoria, ma la stessa API del Dataset supporta i worker senza problemi.

## Contare gli esempi

Per un flusso di id di lunghezza `N`, una lunghezza di contesto `T` e uno stride `S`, il numero di esempi è `max(0, 1 + (N - (T + 1)) // S)`. La lezione espone quel calcolo come metodo statico del Dataset, così il trainer può calcolare i passi totali per epoch senza iterare.

## Cosa non fa questa lezione

Non fa streaming da disco. Il corpus è codificato interamente in memoria e tenuto come un unico tensore. Per un corpus di qualche milione di id sono ben meno di cento megabyte ed è la forma giusta per la lezione. Lo streaming da disco è un tema a parte, che si innesta sostituendo lo storage ma mantiene il contratto del Dataset.

Non gestisce più documenti. Il corpus è trattato come un unico flusso continuo di id. Il confine del documento successivo viene codificato inserendo gli id `<|endoftext|>` quando il corpus è costruito da più documenti. Il modello impara a prevedere attorno al confine.

## Come leggere il codice

`main.py` definisce due classi e un helper. `SlidingWindowDataset` è il Dataset PyTorch. `make_dataloader` restituisce un DataLoader configurato con un generatore con seed. `_encode_corpus_to_ids` è la chiamata one-shot al tokenizer. La demo in fondo costruisce in-process un piccolo tokenizer, codifica un corpus incorporato, costruisce dataset e dataloader, stampa un batch e verifica il contratto sulla forma. I test in `code/tests/test_dataset.py` fissano la formula del conteggio delle finestre, la proprietà dello spostamento di uno, lo shuffle deterministico e il compromesso sullo stride.

Esegui la demo. Poi cambia la lunghezza del contesto da 16 a 32 e osserva come scende il numero di esempi per epoch. Quel numero è il tuo budget di passi per epoch.
