# Self-Attention da zero

> La self-attention permette a ogni token di una sequenza di guardare ogni altro token e decidere quanto conta ciascuno: ogni parola si chiede "chi conta per me?" e impara la risposta. In questa lezione costruisci da zero in NumPy la self-attention scaled dot-product e multi-head, con le proiezioni di query, key e value e una maschera causale.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 3 (Deep Learning Core), Phase 5 Lesson 10 (Sequence-to-Sequence)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare da zero la self-attention scaled dot-product usando solo NumPy, comprese le proiezioni query/key/value e la somma pesata tramite softmax
- Costruire un layer di multi-head attention che divide le head, calcola l'attenzione in parallelo e concatena i risultati
- Seguire come la matrice di attenzione cattura le relazioni tra token e spiegare perché la scalatura per $\sqrt{d_k}$ evita la saturazione della softmax
- Applicare il causal masking per trasformare l'attenzione bidirezionale in attenzione autoregressiva (stile decoder)

## Il problema

Le RNN elaborano le sequenze un token alla volta. Quando arrivi al token 50, l'informazione del token 1 è stata compressa attraverso 50 passi. Le dipendenze a lungo raggio vengono schiacciate in uno stato nascosto di dimensione fissa: un collo di bottiglia che nessun gating delle LSTM risolve del tutto.

L'articolo del 2014 sull'attenzione di Bahdanau ha mostrato la soluzione: lasciare che il decoder riguardi ogni posizione dell'encoder e decida quali contano per il passo corrente. Ma era ancora innestata su una RNN. L'articolo del 2017 "Attention Is All You Need" ha posto una domanda più netta: e se l'attenzione fosse l'*unico* meccanismo? Nessuna ricorrenza. Nessuna convoluzione. Solo attenzione.

La self-attention permette a ogni posizione di una sequenza di prestare attenzione a ogni altra posizione in un unico passo parallelo. È questo che rende i transformer veloci, scalabili e dominanti.

## Il concetto

### L'analogia con la ricerca in un database

Pensa all'attenzione come a una ricerca morbida in un database:

```
Traditional database:
  Query: "capital of France"  -->  exact match  -->  "Paris"

Attention:
  Query: "capital of France"  -->  similarity to ALL keys  -->  weighted blend of ALL values
```

Ogni token genera tre vettori:
- **Query (Q)**: "Che cosa sto cercando?"
- **Key (K)**: "Che cosa contengo?"
- **Value (V)**: "Quale informazione offro se vengo selezionato?"

Il prodotto scalare tra una query e tutte le key produce i punteggi di attenzione. Un punteggio alto significa "questa key corrisponde alla mia query". Quei punteggi pesano i value. L'output è una somma pesata dei value.

### Calcolo di Q, K, V

L'embedding di ogni token viene proiettato attraverso tre matrici di pesi apprese:

```
Input embeddings (sequence of n tokens, each d-dimensional):

  X = [x1, x2, x3, ..., xn]       shape: (n, d)

Three weight matrices:

  Wq  shape: (d, dk)
  Wk  shape: (d, dk)
  Wv  shape: (d, dv)

Projections:

  Q = X @ Wq    shape: (n, dk)      each token's query
  K = X @ Wk    shape: (n, dk)      each token's key
  V = X @ Wv    shape: (n, dv)      each token's value
```

In forma visiva, per un token:

```
             Wq
  x_i ------[*]------> q_i    "What am I looking for?"
       |
       |     Wk
       +----[*]------> k_i    "What do I contain?"
       |
       |     Wv
       +----[*]------> v_i    "What do I offer?"
```

### La matrice di attenzione

Una volta ottenuti Q, K, V per tutti i token, i punteggi di attenzione formano una matrice:

```
Scores = Q @ K^T    shape: (n, n)

              k1    k2    k3    k4    k5
        +-----+-----+-----+-----+-----+
   q1   | 2.1 | 0.3 | 0.1 | 0.8 | 0.2 |   <- how much q1 attends to each key
        +-----+-----+-----+-----+-----+
   q2   | 0.4 | 1.9 | 0.7 | 0.1 | 0.3 |
        +-----+-----+-----+-----+-----+
   q3   | 0.2 | 0.6 | 2.3 | 0.5 | 0.1 |
        +-----+-----+-----+-----+-----+
   q4   | 0.9 | 0.1 | 0.4 | 1.7 | 0.6 |
        +-----+-----+-----+-----+-----+
   q5   | 0.1 | 0.3 | 0.2 | 0.5 | 2.0 |
        +-----+-----+-----+-----+-----+

Each row: one token's attention over the entire sequence
```

Osserva una query alla volta che scorre le key: ogni riga assegna un punteggio a ogni token, la softmax trasforma i punteggi in pesi e il vettore di contesto è la miscela pesata dei value.

```figure
attention-matrix
```

### Perché scalare?

I prodotti scalari crescono con la dimensione $d_k$. Se $d_k = 64$, i prodotti scalari possono arrivare nell'ordine delle decine, spingendo la softmax in regioni dove i gradienti svaniscono. La soluzione: dividere per $\sqrt{d_k}$.

```math
\text{Scaled scores} = \frac{Q K^T}{\sqrt{d_k}}
```

Questo mantiene i valori in un intervallo in cui la softmax produce gradienti utili.

### La softmax trasforma i punteggi in pesi

La softmax converte i punteggi grezzi in una distribuzione di probabilità lungo ogni riga:

```
Raw scores for q1:   [2.1, 0.3, 0.1, 0.8, 0.2]
                            |
                         softmax
                            |
Attention weights:   [0.52, 0.09, 0.07, 0.14, 0.08]   (sums to ~1.0)
```

Ora ogni token ha un insieme di pesi che dice quanta attenzione dare a ogni altro token.

### Somma pesata dei value

L'output finale per ogni token è una somma pesata di tutti i vettori value:

```
output_i = sum( attention_weight[i][j] * v_j  for all j )

For token 1:
  output_1 = 0.52 * v1 + 0.09 * v2 + 0.07 * v3 + 0.14 * v4 + 0.08 * v5
```

### Pipeline completa

```mermaid
flowchart LR
  X["X (input)"] --> Q["Q = X · Wq"]
  X --> K["K = X · Wk"]
  X --> V["V = X · Wv"]
  Q --> S["Q · Kᵀ / √dk"]
  K --> S
  S --> SM["softmax"]
  SM --> WS["weighted sum"]
  V --> WS
  WS --> O["output"]
```

La formula in una riga:

```math
\text{Attention}(Q, K, V) = \mathop{\mathrm{softmax}}\left( \frac{Q K^T}{\sqrt{d_k}} \right) V
```

```figure
softmax-attention-scaling
```

## Costruiscilo

```figure
iso-machine {"machine":"self-attention"}
```

### Passo 1: la softmax da zero

La softmax converte i logit grezzi in probabilità. Sottrai il massimo per la stabilità numerica.

```python
import numpy as np

def softmax(x):
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

logits = np.array([2.0, 1.0, 0.1])
print(f"logits:  {logits}")
print(f"softmax: {softmax(logits)}")
print(f"sum:     {softmax(logits).sum():.4f}")
```

### Passo 2: attenzione scaled dot-product

La funzione centrale. Prende le matrici Q, K, V e restituisce l'output dell'attenzione più la matrice dei pesi.

```python
def scaled_dot_product_attention(Q, K, V):
    dk = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(dk)
    weights = softmax(scores)
    output = weights @ V
    return output, weights
```

### Passo 3: classe di self-attention con proiezioni apprese

Un modulo di self-attention completo, con le matrici di pesi Wq, Wk, Wv inizializzate con una scalatura in stile Xavier.

```python
class SelfAttention:
    def __init__(self, d_model, dk, dv, seed=42):
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / (d_model + dk))
        self.Wq = rng.normal(0, scale, (d_model, dk))
        self.Wk = rng.normal(0, scale, (d_model, dk))
        scale_v = np.sqrt(2.0 / (d_model + dv))
        self.Wv = rng.normal(0, scale_v, (d_model, dv))
        self.dk = dk

    def forward(self, X):
        Q = X @ self.Wq
        K = X @ self.Wk
        V = X @ self.Wv
        output, weights = scaled_dot_product_attention(Q, K, V)
        return output, weights
```

### Passo 4: eseguilo su una frase

Crea embedding finti per una frase e osserva i pesi di attenzione.

```python
sentence = ["The", "cat", "sat", "on", "the", "mat"]
n_tokens = len(sentence)
d_model = 8
dk = 4
dv = 4

rng = np.random.default_rng(42)
X = rng.normal(0, 1, (n_tokens, d_model))

attn = SelfAttention(d_model, dk, dv, seed=42)
output, weights = attn.forward(X)

print("Attention weights (each row: where that token looks):\n")
print(f"{'':>6}", end="")
for token in sentence:
    print(f"{token:>6}", end="")
print()

for i, token in enumerate(sentence):
    print(f"{token:>6}", end="")
    for j in range(n_tokens):
        w = weights[i][j]
        print(f"{w:6.3f}", end="")
    print()
```

### Passo 5: visualizza l'attenzione con una heatmap ASCII

Mappa i pesi di attenzione su caratteri per avere un colpo d'occhio veloce.

```python
def ascii_heatmap(weights, tokens, chars=" ░▒▓█"):
    n = len(tokens)
    print(f"\n{'':>6}", end="")
    for t in tokens:
        print(f"{t:>6}", end="")
    print()

    for i in range(n):
        print(f"{tokens[i]:>6}", end="")
        for j in range(n):
            level = int(weights[i][j] * (len(chars) - 1) / weights.max())
            level = min(level, len(chars) - 1)
            print(f"{'  ' + chars[level] + '   '}", end="")
        print()

ascii_heatmap(weights, sentence)
```

## Usalo

`nn.MultiheadAttention` di PyTorch fa esattamente ciò che abbiamo costruito, più la suddivisione in head multiple e la proiezione di output:

```python
import torch
import torch.nn as nn

d_model = 8
n_heads = 2
seq_len = 6

mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)

X_torch = torch.randn(1, seq_len, d_model)

output, attn_weights = mha(X_torch, X_torch, X_torch)

print(f"Input shape:            {X_torch.shape}")
print(f"Output shape:           {output.shape}")
print(f"Attention weight shape: {attn_weights.shape}")
print(f"\nAttn weights (averaged over heads):")
print(attn_weights[0].detach().numpy().round(3))
```

La differenza chiave: la multi-head attention esegue più funzioni di attenzione in parallelo, ciascuna con le proprie proiezioni Q, K, V di dimensione $d_k = d_{\text{model}} / n_{\text{heads}}$, e poi concatena i risultati. Questo permette al modello di prestare attenzione a tipi diversi di relazioni contemporaneamente.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-attention-explainer.md` - un prompt per spiegare l'attenzione tramite l'analogia della ricerca nel database

## Esercizi

1. Modifica `scaled_dot_product_attention` in modo che accetti una matrice di maschera opzionale che imposta certe posizioni a infinito negativo prima della softmax (è così che funziona il masking causale/del decoder)
2. Implementa da zero la multi-head attention: dividi Q, K, V in `n_heads` blocchi, esegui l'attenzione su ciascuno, concatena e proietta attraverso una matrice di pesi finale Wo
3. Prendi due frasi diverse della stessa lunghezza, passale attraverso la stessa istanza di SelfAttention e confronta i loro pattern di attenzione. Cosa cambia? Cosa resta uguale?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Query (Q) | "Il vettore della domanda" | Una proiezione appresa dell'input che rappresenta quale informazione sta cercando questo token |
| Key (K) | "Il vettore dell'etichetta" | Una proiezione appresa che rappresenta quale informazione contiene questo token, confrontata con le query |
| Value (V) | "Il vettore del contenuto" | Una proiezione appresa che porta l'informazione effettiva, aggregata in base ai punteggi di attenzione |
| Scaled dot-product attention | "La formula dell'attenzione" | $\mathop{\mathrm{softmax}}(QK^T / \sqrt{d_k}) V$ - la scalatura evita la saturazione della softmax in dimensioni alte |
| Self-attention | "Il token guarda se stesso e gli altri" | Attenzione in cui Q, K, V provengono tutti dalla stessa sequenza, permettendo a ogni posizione di prestare attenzione a ogni altra |
| Attention weights (pesi di attenzione) | "Quanta concentrazione" | Una distribuzione di probabilità sulle posizioni, prodotta dalla softmax sui prodotti scalari scalati |
| Multi-head attention | "Attenzione parallela" | Eseguire più funzioni di attenzione con proiezioni diverse, poi concatenare i risultati per ottenere rappresentazioni più ricche |

## Letture consigliate

- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) - l'articolo originale sul transformer
- [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/) - la migliore spiegazione visiva dell'architettura completa
- [The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/annotated-transformer/) - implementazione PyTorch riga per riga con spiegazioni
