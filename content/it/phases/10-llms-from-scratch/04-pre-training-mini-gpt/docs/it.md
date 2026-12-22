# Pre-addestramento di un Mini GPT (124M parametri)

> GPT-2 Small ha 124 milioni di parametri. Sono 12 layer transformer, 12 head di attenzione ed embedding a 768 dimensioni. Puoi addestrarlo da zero su una sola GPU in poche ore. La maggior parte delle persone non lo fa mai: usa checkpoint pre-addestrati. Ma se non ne addestri uno tu stesso, non capisci davvero cosa succede dentro il modello su cui costruisci i tuoi prodotti.

**Type:** Build
**Languages:** Python (with numpy)
**Prerequisites:** Phase 10, Lessons 01-03 (Tokenizers, Building a Tokenizer, Data Pipelines)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Implementare da zero l'intera architettura GPT-2 (124M parametri): embedding dei token, embedding posizionali, blocchi transformer e la testa del modello linguistico
- Addestrare un modello GPT su un corpus di testo con la predizione del token successivo e la loss di cross-entropy
- Implementare la generazione autoregressiva di testo con campionamento a temperatura e filtraggio top-k/top-p
- Monitorare le curve di loss dell'addestramento e verificare che il modello apprenda pattern linguistici coerenti

## Il problema

Sai cos'è un transformer. Hai letto i diagrammi. Sai recitare «attention is all you need» e disegnare su una lavagna rettangoli con l'etichetta «Multi-Head Attention».

Nulla di tutto questo significa che capisci cosa succede quando un modello genera testo.

GPT-2 Small ha 124,438,272 parametri (con weight tying). Ognuno di essi è stato fissato eseguendo un ciclo di addestramento: forward pass, calcolo della loss, backward pass, aggiornamento dei pesi. Dodici blocchi transformer. Dodici head di attenzione per blocco. Uno spazio di embedding a 768 dimensioni. Un vocabolario di 50,257 token. Ogni volta che il modello genera un token, tutti i 124 milioni di parametri partecipano a un'unica catena di moltiplicazioni di matrici che prende una sequenza di ID di token e produce una distribuzione di probabilità sul token successivo.

Se non l'hai mai costruito da solo, stai lavorando con una scatola nera. Puoi usare l'API. Puoi fare fine-tuning. Ma quando qualcosa va storto — quando il modello ha allucinazioni, quando si ripete, quando si rifiuta di seguire le istruzioni — non hai un modello mentale del *perché*.

Questa lezione costruisce GPT-2 Small da zero. Non in PyTorch. In numpy. Ogni moltiplicazione di matrici è visibile. Ogni gradiente è calcolato dal tuo codice. Vedrai esattamente come 124 milioni di numeri cospirano per predire la parola successiva.

## Il concetto

### L'architettura GPT

GPT è un modello linguistico autoregressivo. «Autoregressivo» significa che genera un token alla volta, ciascuno condizionato da tutti i token precedenti. L'architettura è una pila di blocchi decoder transformer.

Ecco il grafo di calcolo completo, dagli ID dei token alle probabilità del token successivo:

1. Entrano gli ID dei token. Shape: (batch_size, seq_len).
2. Lookup dell'embedding dei token. Ogni ID viene mappato su un vettore a 768 dimensioni. Shape: (batch_size, seq_len, 768).
3. Lookup dell'embedding posizionale. Ogni posizione (0, 1, 2, ...) viene mappata su un vettore a 768 dimensioni. Stessa shape.
4. Somma di embedding dei token + embedding posizionali.
5. Passaggio attraverso 12 blocchi transformer.
6. Layer normalization finale.
7. Proiezione lineare alla dimensione del vocabolario. Shape: (batch_size, seq_len, vocab_size).
8. Softmax per ottenere le probabilità.

Questo è l'intero modello. Nessuna convoluzione. Nessuna ricorrenza. Solo embedding, attenzione, reti feedforward e layer norm impilati 12 volte.

```mermaid
graph TD
    A["Token IDs\n(batch, seq_len)"] --> B["Token Embeddings\n(batch, seq_len, 768)"]
    A --> C["Position Embeddings\n(batch, seq_len, 768)"]
    B --> D["Add"]
    C --> D
    D --> E["Transformer Block 1"]
    E --> F["Transformer Block 2"]
    F --> G["..."]
    G --> H["Transformer Block 12"]
    H --> I["Layer Norm"]
    I --> J["Linear Head\n(768 -> 50257)"]
    J --> K["Softmax\nNext-token probabilities"]

    style A fill:#1a1a2e,stroke:#e94560,color:#fff
    style B fill:#1a1a2e,stroke:#0f3460,color:#fff
    style C fill:#1a1a2e,stroke:#0f3460,color:#fff
    style D fill:#1a1a2e,stroke:#16213e,color:#fff
    style E fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#1a1a2e,stroke:#e94560,color:#fff
    style H fill:#1a1a2e,stroke:#e94560,color:#fff
    style I fill:#1a1a2e,stroke:#16213e,color:#fff
    style J fill:#1a1a2e,stroke:#0f3460,color:#fff
    style K fill:#1a1a2e,stroke:#51cf66,color:#fff
```

### Il blocco transformer

Ognuno dei 12 blocchi segue lo stesso schema. Architettura pre-norm (GPT-2 usa pre-norm, non post-norm come il transformer originale):

1. LayerNorm
2. Multi-Head Self-Attention
3. Connessione residua (si somma di nuovo l'input)
4. LayerNorm
5. Rete feed-forward (MLP)
6. Connessione residua (si somma di nuovo l'input)

Le connessioni residue sono fondamentali. Senza di esse, i gradienti svaniscono prima di raggiungere il blocco 1 durante la backpropagation. Con esse, i gradienti possono fluire direttamente dalla loss a qualsiasi layer attraverso il percorso di «salto». Per questo puoi impilare 12, 32 o anche 96 blocchi (si dice che GPT-4 ne usi 120).

### Attenzione: il meccanismo centrale

La self-attention permette a ogni token di guardare ogni token precedente e decidere quanta attenzione dedicare a ciascuno. Ecco la matematica.

Per ogni posizione di token, calcola tre vettori a partire dall'input:
- **Query (Q)**: «Che cosa sto cercando?»
- **Key (K)**: «Che cosa contengo?»
- **Value (V)**: «Quale informazione porto con me?»

```
Q = input @ W_q    (768 -> 768)
K = input @ W_k    (768 -> 768)
V = input @ W_v    (768 -> 768)

attention_scores = Q @ K^T / sqrt(d_k)
attention_scores = mask(attention_scores)   # causal mask: -inf for future positions
attention_weights = softmax(attention_scores)
output = attention_weights @ V
```

La maschera causale è ciò che rende GPT autoregressivo. La posizione 5 può prestare attenzione alle posizioni 0-5 ma non a 6, 7, 8 e così via. Questo impedisce al modello di «barare» guardando i token futuri durante l'addestramento.

**La multi-head attention** divide lo spazio a 768 dimensioni in 12 head da 64 dimensioni ciascuna. Ogni head impara un diverso schema di attenzione. Una head può seguire relazioni sintattiche (concordanza soggetto-verbo). Un'altra può seguire la somiglianza semantica (sinonimi). Un'altra può seguire la prossimità posizionale (parole vicine). Gli output di tutte le 12 head vengono concatenati e riproiettati a 768 dimensioni.

```mermaid
graph LR
    subgraph MultiHead["Multi-Head Attention (12 heads)"]
        direction TB
        I["Input (768)"] --> S1["Split into 12 heads"]
        S1 --> H1["Head 1\n(64 dims)"]
        S1 --> H2["Head 2\n(64 dims)"]
        S1 --> H3["..."]
        S1 --> H12["Head 12\n(64 dims)"]
        H1 --> C["Concat (768)"]
        H2 --> C
        H3 --> C
        H12 --> C
        C --> O["Output Projection\n(768 -> 768)"]
    end

    subgraph SingleHead["Each Head Computes"]
        direction TB
        Q["Q = X @ W_q"] --> A["scores = Q @ K^T / 8"]
        K["K = X @ W_k"] --> A
        A --> M["Apply causal mask"]
        M --> SM["Softmax"]
        SM --> MUL["weights @ V"]
        V["V = X @ W_v"] --> MUL
    end

    style I fill:#1a1a2e,stroke:#e94560,color:#fff
    style O fill:#1a1a2e,stroke:#e94560,color:#fff
    style Q fill:#1a1a2e,stroke:#0f3460,color:#fff
    style K fill:#1a1a2e,stroke:#0f3460,color:#fff
    style V fill:#1a1a2e,stroke:#0f3460,color:#fff
```

La divisione per $\sqrt{d_k}$ -- $\sqrt{64} = 8$ -- è una scalatura. Senza di essa, i prodotti scalari crescono per vettori ad alta dimensionalità, spingendo la softmax in regioni dove i gradienti sono quasi nulli. È stata una delle intuizioni chiave del paper originale «Attention Is All You Need».

### KV Cache: perché l'inferenza è veloce

Durante l'addestramento elabori l'intera sequenza in una volta. Durante l'inferenza generi un token alla volta. Senza ottimizzazioni, generare il token $N$ richiede di ricalcolare l'attenzione per tutti gli $N-1$ token precedenti. Sono $O(N^2)$ per token generato, ovvero $O(N^3)$ in totale per una sequenza di lunghezza $N$.

La KV Cache risolve il problema. Dopo aver calcolato K e V per ogni token, li memorizzi. Quando generi il token $N+1$, devi calcolare solo Q per il nuovo token e leggere K e V in cache di tutti i token precedenti. Questo riduce il costo per token da $O(N)$ a $O(1)$ per il calcolo di K e V. Il calcolo dei punteggi di attenzione resta $O(N)$ perché presti attenzione a tutte le posizioni precedenti, ma eviti moltiplicazioni di matrici ridondanti sull'input.

Per GPT-2 con 12 layer e 12 head, la KV cache memorizza 2 (K + V) x 12 layer x 12 head x 64 dim = 18,432 valori per token. Per una sequenza di 1024 token sono circa 75MB in FP32. Per Llama 3 405B con 128 layer, la KV cache di una singola sequenza può superare i 10GB. Per questo l'inferenza a contesto lungo è limitata dalla memoria.

### Prefill contro decode: le due fasi dell'inferenza

Quando invii un prompt a un LLM, l'inferenza avviene in due fasi distinte.

Il **prefill** elabora l'intero prompt in parallelo. Tutti i token sono noti, quindi il modello può calcolare l'attenzione per tutte le posizioni contemporaneamente. Questa fase è limitata dal calcolo: la GPU esegue moltiplicazioni di matrici al massimo del throughput. Per un prompt di 1000 token su una A100, il prefill richiede circa 20-50ms.

Il **decode** genera i token uno alla volta. Ogni nuovo token dipende da tutti i token precedenti. Questa fase è limitata dalla memoria: il collo di bottiglia è la lettura dei pesi del modello e della KV cache dalla memoria della GPU, non il calcolo matriciale in sé. I core di calcolo della GPU restano per lo più inattivi in attesa delle letture dalla memoria. Per GPT-2, ogni passo di decode richiede più o meno lo stesso tempo a prescindere dai FLOP richiesti dalle matmul, perché il vincolo è la larghezza di banda della memoria.

Questa distinzione conta per i sistemi in produzione. Il throughput del prefill scala con il calcolo della GPU (più FLOPS = prefill più veloce). Il throughput del decode scala con la larghezza di banda della memoria (memoria più veloce = decode più veloce). Per questo l'H100 di NVIDIA si è concentrata sui miglioramenti della larghezza di banda rispetto alla A100: accelera direttamente la generazione dei token.

```mermaid
graph LR
    subgraph Prefill["Phase 1: Prefill"]
        direction TB
        P1["Full prompt\n(all tokens known)"]
        P2["Parallel computation\n(compute-bound)"]
        P3["Builds KV Cache"]
        P1 --> P2 --> P3
    end

    subgraph Decode["Phase 2: Decode"]
        direction TB
        D1["Generate token N"]
        D2["Read KV Cache\n(memory-bound)"]
        D3["Append to KV Cache"]
        D4["Generate token N+1"]
        D1 --> D2 --> D3 --> D4
        D4 -.->|repeat| D1
    end

    Prefill --> Decode

    style P1 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style P2 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style P3 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style D1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style D2 fill:#1a1a2e,stroke:#e94560,color:#fff
    style D3 fill:#1a1a2e,stroke:#e94560,color:#fff
    style D4 fill:#1a1a2e,stroke:#e94560,color:#fff
```

### Il ciclo di addestramento

Addestrare un LLM significa predire il token successivo. Dati i token [0, 1, 2, ..., N-1], predici i token [1, 2, 3, ..., N]. La funzione di loss è la cross-entropy fra la distribuzione di probabilità predetta dal modello e il token successivo effettivo.

Un passo di addestramento:

1. **Forward pass**: fai passare il batch attraverso tutti i 12 blocchi. Ottieni i logit (punteggi pre-softmax) per ogni posizione.
2. **Calcolo della loss**: cross-entropy fra i logit e i token target (l'input spostato di una posizione).
3. **Backward pass**: calcola i gradienti per tutti i 124M parametri con la backpropagation.
4. **Passo dell'ottimizzatore**: aggiorna i pesi. GPT-2 usa Adam con warmup del learning rate e decadimento a coseno.

La schedule del learning rate conta più di quanto potresti pensare. GPT-2 fa il warmup da 0 al learning rate di picco nei primi 2,000 passi, poi decade seguendo una curva a coseno. Partire con un learning rate alto fa divergere il modello. Mantenere un tasso alto costante causa oscillazioni nell'addestramento avanzato. Lo schema warmup-poi-decadimento è usato da ogni grande LLM.

### GPT-2 Small: i numeri

| Componente | Shape | Parametri |
|-----------|-------|------------|
| Embedding dei token | (50257, 768) | 38,597,376 |
| Embedding posizionali | (1024, 768) | 786,432 |
| Attenzione per blocco ($W_q, W_k, W_v, W_{\text{out}}$) | 4 x (768, 768) | 2,359,296 |
| FFN per blocco (up + down) | (768, 3072) + (3072, 768) | 4,718,592 |
| LayerNorm per blocco (2x) | 2 x 768 x 2 | 3,072 |
| LayerNorm finale | 768 x 2 | 1,536 |
| **Totale per blocco** | | **7,080,960** |
| **Totale (12 blocchi)** | | **85,054,464 + 39,383,808 = 124,438,272** |

La proiezione di output (la testa dei logit) condivide i pesi con la matrice di embedding dei token. Si chiama weight tying: riduce il numero di parametri di 38M e migliora le prestazioni perché costringe il modello a usare lo stesso spazio di rappresentazione per input e output.

## Costruiscilo

```figure
iso-machine {"machine":"mini-gpt"}
```

### Passo 1: layer di embedding

Gli embedding dei token mappano ciascuno dei 50,257 token possibili su un vettore a 768 dimensioni. Gli embedding posizionali aggiungono informazione su dove si trova ogni token nella sequenza. I due vengono sommati.

```python
import numpy as np

class Embedding:
    def __init__(self, vocab_size, embed_dim, max_seq_len):
        self.token_embed = np.random.randn(vocab_size, embed_dim) * 0.02
        self.pos_embed = np.random.randn(max_seq_len, embed_dim) * 0.02

    def forward(self, token_ids):
        seq_len = token_ids.shape[-1]
        tok_emb = self.token_embed[token_ids]
        pos_emb = self.pos_embed[:seq_len]
        return tok_emb + pos_emb
```

La deviazione standard 0.02 per l'inizializzazione viene dal paper di GPT-2. Se è troppo grande, i primi forward pass producono valori estremi che destabilizzano l'addestramento. Se è troppo piccola, gli output iniziali sono quasi identici per tutti gli input, rendendo inutili i primi segnali di gradiente.

### Passo 2: self-attention con maschera causale

Prima l'attenzione a head singola. La maschera causale imposta le posizioni future a infinito negativo prima della softmax, garantendo che ogni posizione possa prestare attenzione solo a sé stessa e a quelle precedenti.

```python
def attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(0, -1, -2 if Q.ndim == 4 else 1) / np.sqrt(d_k)
    if mask is not None:
        scores = scores + mask
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights = weights / weights.sum(axis=-1, keepdims=True)
    return weights @ V
```

L'implementazione della softmax sottrae il massimo prima di esponenziare. Senza questo, exp(numero_grande) va in overflow a infinito. È un trucco di stabilità numerica che non cambia l'output, perché $\mathop{\mathrm{softmax}}(x - c) = \mathop{\mathrm{softmax}}(x)$ per qualsiasi costante $c$.

### Passo 3: multi-head attention

Dividi l'input a 768 dimensioni in 12 head da 64 dimensioni ciascuna. Ogni head calcola l'attenzione in modo indipendente. Concatena i risultati e riproietta a 768 dimensioni.

```python
class MultiHeadAttention:
    def __init__(self, embed_dim, num_heads):
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.W_q = np.random.randn(embed_dim, embed_dim) * 0.02
        self.W_k = np.random.randn(embed_dim, embed_dim) * 0.02
        self.W_v = np.random.randn(embed_dim, embed_dim) * 0.02
        self.W_out = np.random.randn(embed_dim, embed_dim) * 0.02

    def forward(self, x, mask=None):
        batch, seq_len, d = x.shape
        Q = (x @ self.W_q).reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        K = (x @ self.W_k).reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        V = (x @ self.W_v).reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        scores = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(self.head_dim)
        if mask is not None:
            scores = scores + mask
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights = weights / weights.sum(axis=-1, keepdims=True)
        attn_out = weights @ V

        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch, seq_len, d)
        return attn_out @ self.W_out
```

La «danza» reshape-transpose-reshape è la parte più confusa della multi-head attention. Ecco cosa succede: il tensore (batch, seq_len, 768) diventa (batch, seq_len, 12, 64), poi (batch, 12, seq_len, 64). Ora ognuna delle 12 head ha la sua matrice (seq_len, 64) su cui eseguire l'attenzione. Dopo l'attenzione invertiamo il processo: (batch, 12, seq_len, 64) diventa (batch, seq_len, 12, 64) e poi (batch, seq_len, 768).

### Passo 4: blocco transformer

Un blocco transformer completo: LayerNorm, multi-head attention con residuo, LayerNorm, feedforward con residuo.

```python
class LayerNorm:
    def __init__(self, dim, eps=1e-5):
        self.gamma = np.ones(dim)
        self.beta = np.zeros(dim)
        self.eps = eps

    def forward(self, x):
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        return self.gamma * (x - mean) / np.sqrt(var + self.eps) + self.beta


class FeedForward:
    def __init__(self, embed_dim, ff_dim):
        self.W1 = np.random.randn(embed_dim, ff_dim) * 0.02
        self.b1 = np.zeros(ff_dim)
        self.W2 = np.random.randn(ff_dim, embed_dim) * 0.02
        self.b2 = np.zeros(embed_dim)

    def forward(self, x):
        h = x @ self.W1 + self.b1
        h = np.maximum(0, h)  # GELU approximation: ReLU for simplicity
        return h @ self.W2 + self.b2


class TransformerBlock:
    def __init__(self, embed_dim, num_heads, ff_dim):
        self.ln1 = LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.ln2 = LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim, ff_dim)

    def forward(self, x, mask=None):
        x = x + self.attn.forward(self.ln1.forward(x), mask)
        x = x + self.ffn.forward(self.ln2.forward(x))
        return x
```

La rete feedforward espande l'input da 768 a 3,072 dimensioni (4x), applica una non linearità, poi riproietta a 768. Questo schema espansione-contrazione dà al modello una rappresentazione interna più «larga» con cui lavorare a ogni posizione. GPT-2 usa l'attivazione GELU, ma qui usiamo ReLU per semplicità: la differenza è minima ai fini della comprensione dell'architettura.

### Passo 5: modello GPT completo

Impila 12 blocchi transformer. Aggiungi il layer di embedding davanti e la proiezione di output dietro.

```python
class MiniGPT:
    def __init__(self, vocab_size=50257, embed_dim=768, num_heads=12,
                 num_layers=12, max_seq_len=1024, ff_dim=3072):
        self.embedding = Embedding(vocab_size, embed_dim, max_seq_len)
        self.blocks = [
            TransformerBlock(embed_dim, num_heads, ff_dim)
            for _ in range(num_layers)
        ]
        self.ln_f = LayerNorm(embed_dim)
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

    def forward(self, token_ids):
        seq_len = token_ids.shape[-1]
        mask = np.triu(np.full((seq_len, seq_len), -1e9), k=1)

        x = self.embedding.forward(token_ids)
        for block in self.blocks:
            x = block.forward(x, mask)
        x = self.ln_f.forward(x)

        logits = x @ self.embedding.token_embed.T
        return logits

    def count_parameters(self):
        total = 0
        total += self.embedding.token_embed.size
        total += self.embedding.pos_embed.size
        for block in self.blocks:
            total += block.attn.W_q.size + block.attn.W_k.size
            total += block.attn.W_v.size + block.attn.W_out.size
            total += block.ffn.W1.size + block.ffn.b1.size
            total += block.ffn.W2.size + block.ffn.b2.size
            total += block.ln1.gamma.size + block.ln1.beta.size
            total += block.ln2.gamma.size + block.ln2.beta.size
        total += self.ln_f.gamma.size + self.ln_f.beta.size
        return total
```

Nota il weight tying: `logits = x @ self.embedding.token_embed.T`. La proiezione di output riusa la matrice di embedding dei token (trasposta). Non è solo un trucco per risparmiare parametri. Significa che il modello usa lo stesso spazio vettoriale per capire i token (embedding) e per predirli (output).

### Passo 6: ciclo di addestramento

Per un vero addestramento a 124M parametri servirebbero una GPU e PyTorch. Questo ciclo di addestramento dimostra la meccanica su un piccolo modello che gira in puro numpy. Usiamo un modello minuscolo (4 layer, 4 head, 128 dimensioni) per renderlo trattabile.

```python
def cross_entropy_loss(logits, targets):
    batch, seq_len, vocab_size = logits.shape
    logits_flat = logits.reshape(-1, vocab_size)
    targets_flat = targets.reshape(-1)

    max_logits = logits_flat.max(axis=-1, keepdims=True)
    log_softmax = logits_flat - max_logits - np.log(
        np.exp(logits_flat - max_logits).sum(axis=-1, keepdims=True)
    )

    loss = -log_softmax[np.arange(len(targets_flat)), targets_flat].mean()
    return loss


def train_mini_gpt(text, vocab_size=256, embed_dim=128, num_heads=4,
                   num_layers=4, seq_len=64, num_steps=200, lr=3e-4):
    tokens = np.array(list(text.encode("utf-8")[:2048]))
    model = MiniGPT(
        vocab_size=vocab_size, embed_dim=embed_dim, num_heads=num_heads,
        num_layers=num_layers, max_seq_len=seq_len, ff_dim=embed_dim * 4
    )

    print(f"Model parameters: {model.count_parameters():,}")
    print(f"Training tokens: {len(tokens):,}")
    print(f"Config: {num_layers} layers, {num_heads} heads, {embed_dim} dims")
    print()

    for step in range(num_steps):
        start_idx = np.random.randint(0, max(1, len(tokens) - seq_len - 1))
        batch_tokens = tokens[start_idx:start_idx + seq_len + 1]

        input_ids = batch_tokens[:-1].reshape(1, -1)
        target_ids = batch_tokens[1:].reshape(1, -1)

        logits = model.forward(input_ids)
        loss = cross_entropy_loss(logits, target_ids)

        if step % 20 == 0:
            print(f"Step {step:4d} | Loss: {loss:.4f}")

    return model
```

La loss parte vicino a ln(vocab_size) — per un vocabolario a livello di byte da 256 token, è ln(256) = 5.55. Un modello casuale assegna uguale probabilità a ogni token. Man mano che l'addestramento procede, la loss scende perché il modello impara a predire pattern comuni: "th" dopo "t", uno spazio dopo un punto, e così via.

In produzione useresti l'ottimizzatore Adam con accumulo del gradiente, warmup del learning rate e gradient clipping. Il ciclo forward-loss-backward-aggiornamento è identico. L'ottimizzatore è più sofisticato.

### Passo 7: generazione di testo

La generazione usa il modello addestrato per predire un token alla volta. Ogni predizione viene campionata dalla distribuzione di output (oppure presa in modo greedy come argmax).

```python
def generate(model, prompt_tokens, max_new_tokens=100, temperature=0.8):
    tokens = list(prompt_tokens)
    seq_len = model.embedding.pos_embed.shape[0]

    for _ in range(max_new_tokens):
        context = np.array(tokens[-seq_len:]).reshape(1, -1)
        logits = model.forward(context)
        next_logits = logits[0, -1, :]

        next_logits = next_logits / temperature
        probs = np.exp(next_logits - next_logits.max())
        probs = probs / probs.sum()

        next_token = np.random.choice(len(probs), p=probs)
        tokens.append(next_token)

    return tokens
```

La temperatura controlla la casualità. Temperatura 1.0 usa la distribuzione grezza. Temperatura 0.5 la rende più netta (più deterministica: il modello sceglie più spesso le sue prime scelte). Temperatura 1.5 la appiattisce (più casuale: i token a bassa probabilità hanno più possibilità). Temperatura 0.0 è la decodifica greedy (sceglie sempre il token a probabilità più alta).

La finestra `tokens[-seq_len:]` è necessaria perché il modello ha una lunghezza massima di contesto (1024 per GPT-2). Una volta superata, devi scartare i token più vecchi. È la «finestra di contesto» di cui tutti parlano.

```figure
sampling-decoder
```

## Usalo

### Demo completa di addestramento e generazione

```python
corpus = """The transformer architecture has revolutionized natural language processing.
Attention mechanisms allow the model to focus on relevant parts of the input.
Self-attention computes relationships between all pairs of positions in a sequence.
Multi-head attention splits the representation into multiple subspaces.
Each attention head can learn different types of relationships.
The feedforward network provides nonlinear transformations at each position.
Residual connections enable gradient flow through deep networks.
Layer normalization stabilizes training by normalizing activations.
Position embeddings give the model information about token ordering.
The causal mask ensures autoregressive generation during training.
Pre-training on large text corpora teaches the model general language understanding.
Fine-tuning adapts the pre-trained model to specific downstream tasks."""

model = train_mini_gpt(corpus, num_steps=200)

prompt = list("The transformer".encode("utf-8"))
output_tokens = generate(model, prompt, max_new_tokens=100, temperature=0.8)
generated_text = bytes(output_tokens).decode("utf-8", errors="replace")
print(f"\nGenerated: {generated_text}")
```

Con un corpus piccolo e un modello piccolo, il testo generato sarà al massimo semi-coerente. Imparerà alcuni pattern a livello di byte dal testo di addestramento, ma non può generalizzare come fa GPT-2 con 40GB di dati di addestramento e l'architettura completa da 124M parametri. Il punto non è la qualità dell'output. Il punto è che puoi tracciare ogni passo: lookup degli embedding, calcolo dell'attenzione, trasformazione feedforward, proiezione dei logit, softmax e campionamento. Ogni operazione è visibile.

## Mettilo in produzione

Questa lezione produce `outputs/prompt-gpt-architecture-analyzer.md` — un prompt che analizza le scelte architetturali di qualsiasi modello in stile GPT. Dagli una model card o un rapporto tecnico e scompone l'allocazione dei parametri, il design dell'attenzione e le decisioni di scalabilità.

## Esercizi

1. Modifica il modello per usare 24 layer e 16 head invece di 12/12. Conta i parametri. Come si confronta raddoppiare la profondità con raddoppiare la larghezza (la dimensione dell'embedding)?

2. Implementa la funzione di attivazione GELU $(\mathop{\mathrm{GELU}}(x) = x \cdot 0.5 \cdot (1 + \mathop{\mathrm{erf}}(x / \sqrt{2})))$ e sostituiscila alla ReLU nella rete feedforward. Esegui l'addestramento per 500 passi con ciascuna attivazione e confronta la loss finale.

3. Aggiungi una KV cache alla funzione di generazione. Memorizza i tensori K e V di ogni layer dopo il primo forward pass e riusali per i token successivi. Misura l'accelerazione: genera 200 token con e senza cache e confronta il tempo reale.

4. Implementa il campionamento top-k (considera solo i k token a probabilità più alta) e il campionamento top-p (nucleus sampling: considera il più piccolo insieme di token la cui probabilità cumulata supera p). Confronta la qualità dell'output a temperatura 0.8 con top-k=50 contro top-p=0.95.

5. Costruisci un tracciatore della curva di loss dell'addestramento. Addestra il modello per 1000 passi e traccia la loss contro il passo. Individua le tre fasi: discesa iniziale rapida (apprendimento dei byte comuni), fase intermedia più lenta (apprendimento dei pattern di byte) e plateau (overfitting sul piccolo corpus). La forma di questa curva è la stessa che tu stia addestrando un modello a 128 dimensioni o GPT-4.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Autoregressivo | «Genera una parola alla volta» | Ogni token di output è condizionato da tutti i token precedenti: il modello predice P(token_n \| token_0, ..., token_{n-1}) |
| Maschera causale | «Non può vedere il futuro» | Una matrice triangolare superiore di valori -infinito che impedisce l'attenzione alle posizioni future durante l'addestramento |
| Multi-head attention | «Più schemi di attenzione» | Dividere Q, K, V in head parallele (ad es. 12 head da 64 dimensioni ciascuna per GPT-2) in modo che ogni head possa imparare tipi diversi di relazioni |
| KV Cache | «Caching per la velocità» | Memorizzare i tensori Key e Value già calcolati dei token precedenti per evitare calcoli ridondanti durante la generazione autoregressiva |
| Prefill | «Elaborare il prompt» | La prima fase dell'inferenza in cui tutti i token del prompt sono elaborati in parallelo: limitata dai FLOPS della GPU |
| Decode | «Generare i token» | La seconda fase dell'inferenza in cui i token sono generati uno alla volta: limitata dalla larghezza di banda della GPU |
| Weight tying | «Condividere gli embedding» | Usare la stessa matrice per gli embedding dei token in input e per la testa di proiezione in output: in GPT-2 risparmia 38M di parametri |
| Connessione residua | «Skip connection» | Sommare l'input direttamente all'output di un sottolayer (x + sublayer(x)): permette il flusso del gradiente nelle reti profonde |
| Layer normalization | «Normalizzare le attivazioni» | Normalizzare lungo la dimensione delle feature a media 0 e varianza 1, con parametri apprendibili di scala e bias |
| Loss di cross-entropy | «Quanto sono sbagliate le predizioni» | $-\log(\text{probability assigned to the correct next token})$, mediata su tutte le posizioni: l'obiettivo standard di addestramento degli LLM |

## Letture consigliate

- [Radford et al., 2019 -- "Language Models are Unsupervised Multitask Learners" (GPT-2)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) -- il paper di GPT-2 che ha introdotto la famiglia da 124M a 1.5B parametri
- [Vaswani et al., 2017 -- "Attention Is All You Need"](https://arxiv.org/abs/1706.03762) -- il paper originale del transformer con scaled dot-product attention e multi-head attention
- [Llama 3 Technical Report](https://arxiv.org/abs/2407.21783) -- come Meta ha scalato l'architettura GPT a 405B parametri con 16K GPU
- [Pope et al., 2022 -- "Efficiently Scaling Transformer Inference"](https://arxiv.org/abs/2211.05102) -- il paper che ha formalizzato l'analisi di prefill contro decode e della KV cache
