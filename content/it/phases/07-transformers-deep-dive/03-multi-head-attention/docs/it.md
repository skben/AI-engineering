# Multi-Head Attention

> Una head di attenzione impara una relazione alla volta. Otto head ne imparano otto. Le head sono gratis. Prendine di più.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 7 · 02 (Self-Attention from Scratch)
**Time:** ~75 minutes

## Il problema

Una singola head di self-attention calcola una sola matrice di attenzione. Quella matrice cattura un solo tipo di relazione, di solito quella che minimizza la loss per qualunque sia il segnale di addestramento. Se i tuoi dati contengono concordanza soggetto-verbo, co-referenza, discorso a lungo raggio e chunking sintattico tutti intrecciati, una singola head li spalma in un'unica distribuzione softmax e perde metà del segnale.

La soluzione dell'articolo di Vaswani del 2017: eseguire più funzioni di attenzione in parallelo, ciascuna con le proprie proiezioni Q, K, V, e concatenare gli output. Ogni head opera in un sottospazio più piccolo di dimensione $d_{\text{model}} / n_{\text{heads}}$. Il numero totale di parametri resta uguale. La potenza espressiva aumenta.

La multi-head attention è il default con cui esce ogni transformer nel 2026. L'unica discussione riguarda *quante* head e se key e value condividano le proiezioni (Grouped-Query Attention, Multi-Query Attention, Multi-head Latent Attention).

## Il concetto

![La multi-head attention divide, applica l'attenzione e concatena](../assets/multi-head-attention.svg)

**Dividi.** Prendi `X` di forma `(N, d_model)`. Proiettalo in Q, K, V, ciascuno di forma `(N, d_model)`. Rimodellalo in `(N, n_heads, d_head)` dove $d_{\text{head}} = d_{\text{model}} / n_{\text{heads}}$. Traspondi in `(n_heads, N, d_head)`.

**Attenzione in parallelo.** Esegui la scaled dot-product attention dentro ogni head. Ogni head produce `(N, d_head)`. Le head operano su sottospazi diversi dell'embedding e non comunicano mai durante il calcolo dell'attenzione stesso.

**Concatena e proietta.** Impila di nuovo le head in `(N, d_model)` e moltiplica per una matrice di output appresa `W_o` di forma `(d_model, d_model)`. `W_o` è il punto in cui le head si mescolano.

**Perché funziona.** Ogni head può specializzarsi senza competere con le altre per il budget di rappresentazione. Gli studi di probing dal 2019 al 2024 mostrano ruoli distinti per le head: head posizionali, head che guardano il token precedente, head di copia, head per le entità nominate, induction head (che stanno alla base dell'in-context learning).

**La linea di varianti del 2026:**

| Variante | Head Q | Head K/V | Usata da |
|---------|---------|-----------|---------|
| Multi-head (MHA) | N | N | GPT-2, BERT, T5 |
| Multi-query (MQA) | N | 1 | PaLM, Falcon |
| Grouped-query (GQA) | N | G (es. N/8) | Llama 2 70B, Llama 3+, Qwen 2+, Mistral |
| Multi-head latent (MLA) | N | compressa a basso rango | DeepSeek-V2, V3 |

GQA è il default moderno perché riduce la memoria della KV cache di un fattore $N/G$ mantenendo una qualità quasi piena. MLA va oltre comprimendo K/V in uno spazio latente e riproiettandoli al momento del calcolo: costa FLOP, ma fa risparmiare molta più memoria.

```figure
multihead-split
```

## Costruiscilo

### Passo 1: dividi le head partendo dall'attenzione a singola head che abbiamo già

Prendi la `SelfAttention` della Lezione 02 e avvolgila con una coppia split/concat. Vedi `code/main.py` per un'implementazione in numpy; la logica è:

```python
def split_heads(X, n_heads):
    n, d = X.shape
    d_head = d // n_heads
    return X.reshape(n, n_heads, d_head).transpose(1, 0, 2)  # (heads, n, d_head)

def combine_heads(H):
    h, n, d_head = H.shape
    return H.transpose(1, 0, 2).reshape(n, h * d_head)
```

Un reshape e una trasposizione. Nessun ciclo. È esattamente ciò che fa PyTorch sotto `nn.MultiheadAttention`.

### Passo 2: esegui la scaled-dot-product attention per ogni head

Ogni head riceve la propria fetta di Q, K, V. L'attenzione diventa una matmul in batch:

```python
def mha_forward(X, W_q, W_k, W_v, W_o, n_heads):
    Q = X @ W_q
    K = X @ W_k
    V = X @ W_v
    Qh = split_heads(Q, n_heads)         # (heads, n, d_head)
    Kh = split_heads(K, n_heads)
    Vh = split_heads(V, n_heads)
    scores = Qh @ Kh.transpose(0, 2, 1) / np.sqrt(Qh.shape[-1])
    weights = softmax(scores, axis=-1)
    out = weights @ Vh                    # (heads, n, d_head)
    concat = combine_heads(out)
    return concat @ W_o, weights
```

Su hardware reale `Qh @ Kh.transpose(...)` è una singola `bmm`. La GPU vede un'unica matmul in batch di forma `(heads, N, d_head) × (heads, d_head, N) -> (heads, N, N)`. Aggiungere head è gratis.

### Passo 3: la variante Grouped-Query Attention

Cambiano solo le proiezioni di key e value. Q ha `n_heads` gruppi; K e V hanno `n_kv_heads < n_heads` gruppi e vengono ripetuti per combaciare:

```python
def gqa_project(X, W, n_kv_heads, n_heads):
    kv = split_heads(X @ W, n_kv_heads)       # (kv_heads, n, d_head)
    repeat = n_heads // n_kv_heads
    return np.repeat(kv, repeat, axis=0)      # (n_heads, n, d_head)
```

In inferenza questo fa risparmiare memoria perché nella KV cache vivono solo `n_kv_heads` copie, non `n_heads`. Llama 3 70B usa 64 head di query con 8 head KV: una cache 8× più piccola.

### Passo 4: sonda ciò che ha imparato ogni head

Esegui la MHA su una frase breve con 4 head. Per ogni head, stampa la matrice di attenzione `(N, N)`. Vedrai che head diverse isolano strutture diverse anche con inizializzazione casuale: in parte è segnale, in parte simmetria rotazionale nei sottospazi.

## Usalo

In PyTorch, la versione a una riga:

```python
import torch.nn as nn

mha = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
```

GQA da PyTorch 2.5+:

```python
from torch.nn.functional import scaled_dot_product_attention

# scaled_dot_product_attention auto-dispatches Flash Attention on CUDA.
# For GQA, pass Q of shape (B, n_heads, N, d_head) and K,V of shape
# (B, n_kv_heads, N, d_head). PyTorch handles the repeat.
out = scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
```

**Quante head?** Regole pratiche dai modelli di produzione del 2026:

| Dimensione del modello | d_model | n_heads | d_head |
|------------|---------|---------|--------|
| Small (~125M) | 768 | 12 | 64 |
| Base (~350M) | 1024 | 16 | 64 |
| Large (~1B) | 2048 | 16 | 128 |
| Frontier (~70B) | 8192 | 64 | 128 |

`d_head` finisce quasi sempre a 64 o 128. È l'unità di quanto può "vedere" una head. Sotto 32 le head iniziano a combattere con il fattore di scala $\sqrt{d_{\text{head}}}$; sopra 256 perdi il vantaggio dei "molti piccoli specialisti".

## Mettilo in produzione

Vedi `outputs/skill-mha-configurator.md`. La skill raccomanda numero di head, numero di head KV e strategia di proiezione per un nuovo transformer, dati budget di parametri, lunghezza della sequenza e target di deployment.

## Esercizi

1. **Facile.** Prendi la MHA da `code/main.py` e cambia `n_heads` da 1 a 16 con `d_model=64` fisso. Disegna il grafico della loss di un piccolo modello a un layer su un task di copia sintetico. Più head aiutano, raggiungono un plateau o peggiorano?
2. **Medio.** Implementa MQA (una head KV condivisa da tutte le head di query). Misura di quanto cala il numero di parametri rispetto alla MHA completa. Calcola di quanto si riduce la dimensione della KV cache in inferenza per N=2048.
3. **Difficile.** Implementa una piccola versione di Multi-head Latent Attention: comprimi K,V in un latente di rango `r`, salva il latente nella KV cache, decomprimilo al momento dell'attenzione. A quale `r` la memoria della cache scende sotto 1/8 di quella della MHA completa mantenendo la qualità entro 1 bit di ppl di validazione?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Head | "Un singolo circuito di attenzione" | Una proiezione Q/K/V di dimensione $d_{\text{head}} = d_{\text{model}} / n_{\text{heads}}$ con la propria matrice di attenzione. |
| d_head | "Dimensione della head" | Larghezza nascosta per head; quasi sempre 64 o 128 in produzione. |
| Split / combine | "Trucchi di reshape" | Reshape+trasposizione `(N, d_model) ↔ (n_heads, N, d_head)` attorno all'attenzione. |
| W_o | "Proiezione di output" | Matrice `(d_model, d_model)` applicata dopo la concatenazione delle head; dove le head si mescolano. |
| MQA | "Una head KV" | Multi-Query Attention: una sola proiezione K/V condivisa. KV cache più piccola, con una certa perdita di qualità. |
| GQA | "Il default da Llama 2" | Grouped-Query Attention con `n_kv_heads < n_heads`; si ripete per combaciare con Q. |
| MLA | "Il trucco di DeepSeek" | Multi-head Latent Attention: K,V compressi in un latente a basso rango, decompressi al momento dell'attenzione. |
| Induction head | "Il circuito dietro l'in-context learning" | Una coppia di head che rileva le occorrenze precedenti e copia ciò che le seguiva. |

## Letture consigliate

- [Vaswani et al. (2017). Attention Is All You Need §3.2.2](https://arxiv.org/abs/1706.03762) — la specifica originale della multi-head.
- [Shazeer (2019). Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) — l'articolo su MQA.
- [Ainslie et al. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) — come convertire MHA in GQA dopo l'addestramento.
- [DeepSeek-AI (2024). DeepSeek-V2 Technical Report](https://arxiv.org/abs/2405.04434) — MLA e perché batte MHA/GQA sulla memoria della cache.
- [Olsson et al. (2022). In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) — uno sguardo meccanicistico su ciò che fanno davvero le head.
