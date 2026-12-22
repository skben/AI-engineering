# Embedding dei token e posizionali

> Gli id sono interi. Il modello vuole vettori. Tra i due stanno due tabelle di lookup, e la scelta di quella posizionale determina che cosa il modello può imparare.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 04 lessons, Phase 07 transformer lessons, Lessons 30 and 31 of this phase
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Costruire una tabella di lookup per gli embedding dei token che associa gli id del vocabolario a vettori densi.
- Costruire una tabella di lookup per l'embedding posizionale appreso, indicizzata per posizione.
- Costruire un embedding posizionale sinusoidale fisso, indicizzato per posizione e senza parametri.
- Comporre gli embedding dei token e quelli posizionali in un unico input per un blocco transformer.
- Confrontare gli embedding appresi e quelli sinusoidali per generalizzazione sulla lunghezza e numero di parametri.

```figure
cc-embedding-lookup
```

## L'impostazione

Il primo contatto del modello con un id di token è una ricerca di riga nella matrice degli embedding dei token. La matrice ha una riga per ogni id del vocabolario e una colonna per ogni dimensione del modello. Il lookup restituisce un vettore che il resto del modello tratta come il significato di quell'id. La backpropagation aggiorna le righe usate nel forward pass. Nel corso dell'addestramento, la geometria di quelle righe impara a codificare la somiglianza nelle direzioni.

Gli id dei token da soli non hanno ordine. Il modello ha bisogno di un secondo segnale che gli dica che la posizione uno è diversa dalla posizione diciassette. Le due scelte dominanti per questo segnale sono un embedding posizionale appreso (una seconda tabella di lookup, una riga per posizione) e un embedding posizionale sinusoidale fisso (una formula matematica senza parametri). La scelta ha conseguenze. Una tabella appresa è un parametro ed è limitata dalla lunghezza massima di contesto su cui il modello è stato addestrato. Una tabella sinusoidale in teoria non ha parametri e la formula si estende a qualsiasi posizione, ma il `SinusoidalPositionalEmbedding` di questa lezione precalcola una tabella fissa a `max_context_length` e il suo `forward` solleva un errore oltre quel limite; qui entrambi i moduli impongono quindi una lunghezza massima di contesto. Il modello può comunque faticare oltre la lunghezza di addestramento, anche quando la tabella è abbastanza grande da poter essere indicizzata.

Questa lezione costruisce entrambi e li compone con l'embedding dei token in un unico input per il blocco di attenzione della lezione successiva.

## Il contratto sulle forme

L'input dello stadio di embedding è un batch di id di token di forma `(B, T)`. L'output è un tensore di forma `(B, T, D)`, dove `D` è la dimensione del modello. Ogni elemento del batch ha la stessa lunghezza di contesto `T`. Ogni posizione ha la stessa dimensione vettoriale `D`.

```mermaid
flowchart LR
    A["(B, T) token ids"] --> B[token embedding lookup]
    B --> C["(B, T, D) token vectors"]
    A --> D[position broadcast 0..T-1]
    D --> E[positional embedding lookup]
    E --> F["(B, T, D) position vectors"]
    C --> G[elementwise sum]
    F --> G
    G --> H["(B, T, D) input to attention"]
```

La composizione è una somma, non una concatenazione. La somma mantiene `D` costante lungo la rete e lascia che sia il modello a decidere, feature per feature, se a ogni layer prevalga il significato del token o la posizione.

## La matrice degli embedding dei token

L'embedding dei token è un tensore di parametri di forma `(V, D)`, dove `V` è la dimensione del vocabolario. PyTorch lo espone come `nn.Embedding(V, D)`. All'inizializzazione le voci sono estratte da una piccola gaussiana, tradizionalmente con media zero e deviazione standard intorno a `0.02` per i modelli di scala transformer. L'inizializzazione esatta conta meno del fatto che resti coerente tra le esecuzioni.

Il forward pass è una singola operazione di indicizzazione. PyTorch associa gli id int64 di forma `(B, T)` a float di forma `(B, T, D)` raccogliendo le righe. Il backward pass accumula i gradienti solo nelle righe toccate dal forward pass. Due righe che non sono mai comparse nel batch ricevono gradiente zero in quel passo.

Un dettaglio sottile. L'embedding dei token e la proiezione di output alla fine del modello spesso condividono i pesi (weight tying). In quel caso, ogni backward pass tocca ogni riga dell'embedding attraverso il lato di output. La lezione qui li espone come moduli separati, ma in un modello completo la stessa matrice potrebbe svolgere entrambi i ruoli.

## L'embedding posizionale appreso

L'embedding posizionale appreso è un secondo `nn.Embedding` di forma `(max_context_length, D)`. Il lookup è indicizzato dall'id di posizione `0, 1, 2, ..., T-1`. Il forward pass fa il broadcast di quel vettore di posizione lungo la dimensione del batch.

Lo svantaggio della tabella appresa è che non si può interrogare la posizione `T` se il modello è stato addestrato solo fino alla posizione `T-1`. La riga non esiste. I modelli decoder-only di produzione che usano questo schema incorporano nell'architettura la lunghezza massima di contesto e rifiutano di elaborare input più lunghi.

## L'embedding posizionale sinusoidale

L'embedding posizionale sinusoidale è una funzione che va dalla posizione al vettore. La posizione `p` e la feature `i` producono

```python
angle = p / (10000 ** (2 * (i // 2) / D))
emb[p, 2k]     = sin(angle)
emb[p, 2k + 1] = cos(angle)
```

La funzione non ha parametri. Ogni posizione ha un vettore unico. La lunghezza d'onda varia in modo geometrico lungo le dimensioni delle feature. Le dimensioni più basse hanno le lunghezze d'onda più corte e codificano la posizione fine. Le dimensioni più alte hanno le lunghezze d'onda più lunghe e codificano la posizione grossolana.

La proprietà che discende dalla scelta di `sin` e `cos` insieme è che il vettore alla posizione `p + k` è una funzione lineare del vettore alla posizione `p`. Questo dà al layer di attenzione una strada facile per imparare gli offset di posizione relativa. Il modello non ha bisogno di un parametro separato per esprimere "guarda cinque token indietro".

La lezione calcola l'intera tabella sinusoidale una sola volta alla costruzione e la indicizza al momento del forward.

## La composizione

La pipeline di input fa tre cose in ordine. Legge gli id dei token. Cerca i vettori dei token. Aggiunge i vettori posizionali. Restituisce la somma.

```mermaid
sequenceDiagram
    participant Caller
    participant Layer
    participant TokEmb
    participant PosEmb
    Caller->>Layer: forward(ids of shape (B, T))
    Layer->>TokEmb: ids -> (B, T, D)
    Layer->>PosEmb: 0..T-1 -> (T, D)
    Layer->>Layer: tok + pos (broadcast across B)
    Layer->>Caller: (B, T, D)
```

Il broadcasting nel passo di somma replica il tensore posizionale `(T, D)` lungo la dimensione del batch. PyTorch lo gestisce automaticamente perché il tensore posizionale ha forma `(1, T, D)` dopo l'unsqueeze.

## Analisi comparativa

La lezione esegue entrambe le varianti sugli stessi input e stampa due diagnostiche.

La prima è il numero di parametri. La variante appresa aggiunge `max_context_length * D` parametri oltre all'embedding dei token. La variante sinusoidale ne aggiunge zero.

La seconda è la similarità coseno tra gli embedding di posizioni vicine. La variante sinusoidale ha un decadimento regolare e prevedibile perché la funzione è continua. La variante appresa all'inizializzazione ha una similarità quasi casuale perché le righe sono estratte in modo indipendente. Dopo l'addestramento, la variante appresa sviluppa di norma una struttura regolare simile, ma deve scoprirla dai dati.

## Cosa non fa questa lezione

Non costruisce la rotary positional encoding (RoPE) né AliBi. Sono le scelte moderne nei transformer di produzione. Entrambe seguono lo stesso contratto sulle forme degli embedding qui trattati (applicare una trasformazione dipendente dalla posizione a vettori di forma `(B, T, D)`), ma agiscono al passo di proiezione dell'attenzione e non sull'input. La lezione successiva costruisce il blocco di attenzione, e una delle estensioni facoltative è integrare lì il rotary nelle proiezioni query-key.

Non addestra l'embedding. L'addestramento richiede una loss, che richiede un output del modello, che richiede attenzione e una testa LM. Questo è l'argomento della lezione successiva e di quella dopo.

## Come leggere il codice

`main.py` definisce tre moduli. `TokenEmbedding` incapsula `nn.Embedding(V, D)`. `LearnedPositionalEmbedding` incapsula `nn.Embedding(L, D)`. `SinusoidalPositionalEmbedding` precalcola la tabella e la espone come buffer. `EmbeddingComposer` lega insieme un embedding dei token e uno posizionale. La demo in fondo stampa le forme, il numero di parametri e la diagnostica di similarità tra posizioni vicine. I test in `code/tests/test_embeddings.py` fissano forma, comportamento del broadcast, numero di parametri e formula sinusoidale.

Esegui la demo. Poi cambia la dimensione del modello `D` da 64 a 32 e osserva come cambiano le bande di lunghezza d'onda sinusoidali.
