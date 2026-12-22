# Self-attention multi-head

> Una proiezione lineare, tre viste, H head in parallelo, una maschera. Il blocco di attenzione così come lo usa davvero il modello.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 04 lessons, Phase 07 transformer lessons, Lessons 30 through 32 of this phase
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Implementare una proiezione Query/Key/Value in batch come singolo layer lineare suddiviso in H head.
- Calcolare la scaled dot-product attention con la normalizzazione corretta e la giusta gestione del dtype.
- Applicare una maschera causale che impedisce a una posizione di dare attenzione alle posizioni future.
- Ispezionare i pesi di attenzione per head su un input fisso e ragionare su che cosa guarda ciascuna head.
- Addestrare un piccolo blocco di attenzione su un task giocattolo e osservare la loss scendere mentre le head si specializzano.

```figure
cap-multihead-attention
```

## L'impostazione

L'attenzione è la funzione che permette alla rappresentazione di un token di attingere informazioni dagli altri token della stessa sequenza. Self-attention significa che query, key e value derivano tutte dallo stesso input. Multi-head significa che la proiezione è divisa in H problemi di attenzione paralleli, i cui output vengono concatenati e proiettati di nuovo.

Il modello di implementazione efficiente è un unico layer lineare che proietta da `D` a `3 * D`, viene suddiviso in tre viste e poi rimodellato in H head di dimensione `D // H` ciascuna. Il matmul, la softmax e la somma pesata avvengono come operazioni tensoriali in batch, così le head girano in parallelo sull'acceleratore.

Questa lezione costruisce quel blocco. Aggiunge anche la maschera causale, così lo stesso codice funziona come layer di attenzione in un language model decoder-only. La lezione successiva impila il blocco in un transformer completo e quella dopo lo addestra.

## Il contratto sulle forme

L'input è `(B, T, D)`. L'output è `(B, T, D)`. La maschera è `(T, T)` o broadcastabile a quella forma. All'interno del blocco i tensori intermedi hanno forma `(B, H, T, d_head)`, dove `d_head = D // H`. Il vincolo è `D % H == 0`.

```mermaid
flowchart LR
    A["(B, T, D) input"] --> B[Linear D -> 3D]
    B --> C["split into Q, K, V"]
    C --> D["reshape to (B, H, T, d_head)"]
    D --> E["scores = Q @ K.T / sqrt(d_head)"]
    E --> F[apply causal mask]
    F --> G[softmax over keys]
    G --> H["context = weights @ V"]
    H --> I["reshape to (B, T, D)"]
    I --> J[output Linear D -> D]
    J --> K["(B, T, D) output"]
```

I due layer lineari (la proiezione QKV e la proiezione di output) sono gli unici parametri del blocco. La maschera, la softmax, i matmul e i reshape sono tutti privi di parametri.

## La suddivisione QKV

L'implementazione ingenua ha tre layer lineari separati, uno per Q, uno per K e uno per V. Quella efficiente ha un solo layer che produce `3 * D` feature e ne suddivide il risultato. I due approcci sono matematicamente equivalenti, perché tre moltiplicazioni di matrici separate per pesi `(D, D)` equivalgono esattamente a una moltiplicazione per un peso `(3D, D)` ottenuto impilandoli.

La versione efficiente è più veloce perché l'acceleratore lancia un solo matmul invece di tre. È anche più facile da inizializzare, perché le tre sotto-matrici stanno nello stesso tensore di parametri e si possono inizializzare insieme.

## Il reshape delle head

Dopo la suddivisione, Q, K e V hanno ciascuno forma `(B, T, D)`. Per trasformarli in H problemi di attenzione paralleli, li rimodelliamo in `(B, T, H, d_head)` e li trasponiamo in `(B, H, T, d_head)`. La dimensione delle head sta ora accanto a quella del batch, così PyTorch tratta l'attenzione per head come un'operazione in batch su `B * H` istanze indipendenti.

La dimensione d_head resta per ultima, così il matmul dei punteggi `Q @ K.transpose(-2, -1)` la contrae. Il risultato è `(B, H, T, T)`: i punteggi di attenzione per head.

## Lo scaling

I punteggi vengono divisi per `sqrt(d_head)` prima della softmax. Senza questo scaling, i prodotti scalari crescono al crescere di `d_head` e spingono la softmax in un regime in cui una voce ha quasi tutta la massa e le altre sono infinitesime. In quel regime i gradienti sono minuscoli e l'apprendimento si blocca. Dividere per `sqrt(d_head)` mantiene la varianza dei punteggi più o meno costante al variare della dimensione delle head.

## La maschera causale

Un language model decoder-only può condizionarsi solo sul passato quando predice il token successivo. La maschera lo impone. In concreto, prima della softmax, ogni voce sopra la diagonale della matrice dei punteggi `(T, T)` viene sostituita da meno infinito. Dopo la softmax quelle posizioni ricevono peso zero.

```mermaid
sequenceDiagram
    participant Q
    participant K
    participant Scores
    participant Mask
    participant Softmax
    participant V
    Q->>Scores: Q @ K.T (B, H, T, T)
    Scores->>Scores: divide by sqrt(d_head)
    Mask->>Scores: set upper triangle to -inf
    Scores->>Softmax: row-wise softmax over keys
    Softmax->>V: weights @ V -> (B, H, T, d_head)
```

Registriamo la maschera come buffer alla costruzione, così sta sullo stesso device del modello e non fa parte del grafo dei gradienti. La maschera copre la lunghezza massima di contesto che il blocco vedrà mai. Al momento del forward ne prendiamo l'angolo in alto a sinistra `(T, T)`.

## La proiezione di output

Dopo i vettori di contesto per head `(B, H, T, d_head)`, li trasponiamo di nuovo in `(B, T, H, d_head)`, li rimodelliamo in `(B, T, D)` e applichiamo una proiezione lineare finale `(D, D)`. La proiezione di output permette al modello di mescolare le head. Senza di essa, le H head si ricombinerebbero solo attraverso i layer successivi e il blocco sarebbe vincolato in modo artificiale.

## Ispezione dei pesi di attenzione

La lezione espone nel forward pass un flag `return_weights=True`. Quando è attivo, il blocco restituisce, insieme all'output, i pesi di attenzione per head di forma `(B, H, T, T)`. La demo stampa una heatmap dei pesi di una head su un breve input, così puoi vedere la struttura a triangolo causale e il focus di ogni posizione.

In un modello addestrato, head diverse imparano pattern diversi. Alcune head guardano il token immediatamente precedente. Altre guardano l'inizio della sequenza. Altre distribuiscono l'attenzione in modo quasi uniforme. L'hook di ispezione è il punto di ingresso per questo lavoro di interpretabilità.

## La demo di addestramento

La demo in fondo a `main.py` collega il blocco di attenzione a una piccola testa LM e addestra l'insieme su un task di ripetizione. Ogni riga dell'input è un singolo id casuale replicato lungo il contesto. Il target è l'input spostato di uno, quindi il modello deve imparare che il token successivo è uguale al precedente. La loss è l'entropia incrociata. Con H=4, D=32, T=12 e un vocabolario di 64, la loss scende dal valore casuale (circa `log(64) ~ 4.16`) a ben sotto `1.0` in tre epoch su CPU.

Lo scopo della demo non è addestrare un modello utile. È confermare che i gradienti fluiscano attraverso ogni parte del blocco e che le head imparino qualcosa su un problema la cui risposta è ovvia.

## Cosa non fa questa lezione

Non aggiunge un blocco feed-forward. Il layer transformer di un modello reale è attenzione seguita da un MLP a due layer, con una connessione residua e una layer norm attorno a ciascuno. La lezione successiva li aggiunge.

Non implementa la codifica posizionale rotary o AliBi. Entrambe agiscono al passo di proiezione QKV nello stesso blocco, ma sono un'unità didattica a parte. Il blocco costruito qui è compatibile con entrambe, trasformando Q e K prima del matmul.

Non implementa la KV cache per l'inferenza. Mettere in cache key e value tra i forward pass è l'ottimizzazione che rende veloce la decodifica autoregressiva. Cambia il contratto sulle forme di K e V ma non di Q. Appartiene alla lezione sull'inferenza.

## Come leggere il codice

`main.py` definisce `MultiHeadSelfAttention`. La classe contiene due layer lineari e un buffer di maschera registrato. Il forward pass proietta, rimodella, calcola i punteggi, applica la maschera, applica la softmax, pesa, rimodella e proietta di nuovo. La demo in fondo costruisce un piccolo modello che avvolge l'attenzione con embedding dei token e posizionali e una testa LM, lo addestra per tre epoch su un task di copia e stampa la curva della loss e una heatmap di attenzione per head. I test in `code/tests/test_attention.py` fissano il contratto sulle forme, la proprietà di causalità, la proprietà della softmax, la proprietà della suddivisione in head e il flusso dei gradienti.

Esegui la demo. Poi aumenta `n_heads` da 4 a 8 (mantenendo `d_model=32`, quindi `d_head=4`) e osserva come cambia la heatmap.
