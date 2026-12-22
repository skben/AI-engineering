# Positional Encoding — Sinusoidale, RoPE, ALiBi

> L'attenzione è invariante alle permutazioni. "The cat sat on the mat" e "mat the on sat cat the" producono lo stesso output senza un segnale posizionale. Tre algoritmi risolvono il problema, ciascuno con una scommessa diversa su cosa significhi "posizione".

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 7 · 02 (Self-Attention), Phase 7 · 03 (Multi-Head Attention)
**Time:** ~45 minutes

## Il problema

La scaled dot-product attention è cieca all'ordine. La matrice di attenzione `softmax(Q K^T / √d) V` si calcola a partire da similarità a coppie. Se mescoli le righe di `X`, ottieni le righe dell'output mescolate allo stesso modo. Niente, dentro l'attenzione, si preoccupa della posizione.

In un modello bag-of-words non è un difetto. Per linguaggio, codice, audio, video — qualsiasi cosa in cui l'ordine porta significato — è fatale.

La soluzione è iniettare in qualche modo la posizione negli embedding. Tre epoche di risposte:

1. **Sinusoidale assoluta** (Vaswani 2017). Somma `sin/cos` della posizione all'embedding. Semplice, senza parametri da apprendere, estrapola male oltre le lunghezze di addestramento.
2. **RoPE — Rotary Position Embeddings** (Su 2021). Ruota i vettori Q e K di un angolo proporzionale alla posizione. Codifica la posizione *relativa* direttamente nel prodotto scalare. Dominante nel 2026.
3. **ALiBi — Attention with Linear Biases** (Press 2022). Salta del tutto gli embedding; aggiunge ai punteggi di attenzione una penalità lineare per head basata sulla distanza. Ottima estrapolazione della lunghezza.

Nel 2026, praticamente ogni modello open di frontiera usa RoPE: Llama 2/3/4, Qwen 2/3, Mistral, Mixtral, DeepSeek-V3, Kimi. Una manciata di modelli a contesto lungo usa ALiBi o le sue varianti moderne. La sinusoidale assoluta è storia.

## Il concetto

![Sinusoidale assoluta, rotazioni RoPE e bias di distanza ALiBi](../assets/positional-encoding.svg)

### Sinusoidale assoluta

Pre-calcola una matrice fissa `PE` di forma `(max_len, d_model)`:

```math
\begin{aligned}
PE_{(pos, 2i)} &= \sin\left(pos / 10000^{2i / d_{\text{model}}}\right) \\
PE_{(pos, 2i+1)} &= \cos\left(pos / 10000^{2i / d_{\text{model}}}\right)
\end{aligned}
```

Poi `X' = X + PE[:N]` prima dell'attenzione. Ogni dimensione è una sinusoide a una frequenza diversa. Il modello impara a leggere la posizione dal pattern di fase. Fallisce oltre `max_len`: nessuno ha detto al modello cosa succede alla posizione 2048 quando ha visto solo le posizioni 0–2047.

### RoPE

Ruota i vettori Q e K (non gli embedding). Per una coppia di dimensioni $(2i, 2i+1)$:

```math
\begin{bmatrix} q'_{2i} \\ q'_{2i+1} \end{bmatrix} = \begin{bmatrix} \cos(pos \cdot \theta_i) & -\sin(pos \cdot \theta_i) \\ \sin(pos \cdot \theta_i) & \cos(pos \cdot \theta_i) \end{bmatrix} \begin{bmatrix} q_{2i} \\ q_{2i+1} \end{bmatrix}
\qquad \theta_i = \text{base}^{-2i / d_{\text{head}}}, \quad \text{base} = 10000 \text{ by default}
```

Applica la stessa rotazione alle key con la posizione `pos_k`. Il prodotto scalare $q'_m \cdot k'_n$ diventa una funzione della sola $(m - n)$. Cioè: **il punteggio di attenzione dipende solo dalla distanza relativa**, anche se la rotazione era basata su posizioni assolute. Un trucco bellissimo.

Estendere RoPE: `base` si può scalare (NTK-aware, YaRN, LongRoPE) per estrapolare a contesti più lunghi senza riaddestrare. Llama 3 è passato da 8K a 128K di contesto in questo modo.

### ALiBi

Salta il trucco dell'embedding. Applica un bias direttamente ai punteggi di attenzione:

```math
\text{attn\_score}[i, j] = \frac{q_i \cdot k_j}{\sqrt{d}} - m_h \cdot |i - j|
```

Dove $m_h$ è una pendenza specifica per head (es. $1 / 2^{8h/H}$). I token vicini vengono favoriti; quelli lontani penalizzati. Nessun costo in addestramento. L'articolo mostra che l'estrapolazione della lunghezza batte la sinusoidale e pareggia RoPE sulla lunghezza originale di addestramento.

### Cosa scegliere nel 2026

| Variante | Estrapolazione | Costo di addestramento | Usata da |
|---------|---------------|---------------|---------|
| Sinusoidale assoluta | scarsa | gratis | transformer originale, primi BERT |
| Assoluta appresa | nessuna | minimo | GPT-2, GPT-3 |
| RoPE | buona con scaling | gratis | Llama 2/3/4, Qwen 2/3, Mistral, DeepSeek-V3, Kimi |
| RoPE + YaRN | eccellente | fase di fine-tuning | Qwen2-1M, Llama 3.1 128K |
| ALiBi | eccellente | gratis | BLOOM, MPT, Baichuan |

RoPE ha vinto perché si inserisce nell'attenzione senza cambiare l'architettura, codifica la posizione relativa e il suo iperparametro `base` offre una manopola pulita per il fine-tuning a contesto lungo.

```figure
rope-explorer
```

## Costruiscilo

### Passo 1: codifica sinusoidale

Vedi `code/main.py`. Un calcolo di 4 righe:

```python
def sinusoidal(N, d):
    pe = [[0.0] * d for _ in range(N)]
    for pos in range(N):
        for i in range(d // 2):
            theta = pos / (10000 ** (2 * i / d))
            pe[pos][2 * i]     = math.sin(theta)
            pe[pos][2 * i + 1] = math.cos(theta)
    return pe
```

Somma questa matrice agli embedding prima del primo layer di attenzione.

### Passo 2: RoPE applicata a Q, K

RoPE opera sul posto su Q e K. Per ogni coppia di dimensioni:

```python
def apply_rope(x, pos, base=10000):
    d = len(x)
    out = list(x)
    for i in range(d // 2):
        theta = pos / (base ** (2 * i / d))
        c, s = math.cos(theta), math.sin(theta)
        a, b = x[2 * i], x[2 * i + 1]
        out[2 * i]     = a * c - b * s
        out[2 * i + 1] = a * s + b * c
    return out
```

Cruciale: applica la stessa funzione a Q alla posizione $m$ e a K alla posizione $n$. Il loro prodotto scalare acquisisce un fattore $\cos((m-n) \cdot \theta_i)$ su ogni coppia di coordinate. L'attenzione impara la posizione relativa gratis.

### Passo 3: pendenze e bias di ALiBi

```python
def alibi_bias(n_heads, seq_len):
    # slope_h = 2 ** (-8 * h / n_heads) for h = 1..n_heads
    slopes = [2 ** (-8 * (h + 1) / n_heads) for h in range(n_heads)]
    bias = []
    for m in slopes:
        row = [[-m * abs(i - j) for j in range(seq_len)] for i in range(seq_len)]
        bias.append(row)
    return bias  # add to attention scores before softmax
```

Somma `bias[h]` alla matrice dei punteggi di attenzione `(seq_len, seq_len)` della head `h`, poi applica la softmax.

### Passo 4: verifica la proprietà di distanza relativa di RoPE

Scegli due vettori casuali `a, b`. Ruotali con `(pos_a, pos_b)`. Poi con `(pos_a + k, pos_b + k)`. I due prodotti scalari devono coincidere entro l'errore in virgola mobile. Questa proprietà è il senso stesso di RoPE: è invariante all'offset assoluto, conta solo il divario relativo.

## Usalo

PyTorch 2.5+ include utilità RoPE in `torch.nn.functional`. La maggior parte del codice di produzione usa `flash_attn` o `xformers`, dove RoPE viene applicata dentro il kernel di attenzione.

```python
from transformers import AutoModel
model = AutoModel.from_pretrained("meta-llama/Llama-3.2-3B")
# model.config.rope_scaling → {"type": "yarn", "factor": 32.0, "original_max_position_embeddings": 8192}
```

**Trucchi per il contesto lungo nel 2026:**

- **Interpolazione NTK-aware.** Riscala `base` a `base * (scale_factor)^(d/(d-2))` quando estendi da 4K a 16K+.
- **YaRN.** Interpolazione più furba che preserva l'entropia dell'attenzione sui contesti lunghi. La usa Llama 3.1 128K.
- **LongRoPE.** Metodo di Microsoft del 2024 che usa la ricerca evolutiva per scegliere fattori di scala per dimensione. La usa Phi-3-Long.
- **Position interpolation + fine-tuning.** Basta ridurre le posizioni del fattore di estensione e fare fine-tuning per 1–5B di token. Sorprendentemente efficace.

## Mettilo in produzione

Vedi `outputs/skill-positional-encoding-picker.md`. La skill sceglie una strategia di codifica per un nuovo modello, dati lunghezza di contesto target, esigenze di estrapolazione e budget di addestramento.

## Esercizi

1. **Facile.** Disegna la matrice `PE` sinusoidale come heatmap per `max_len=512, d=128`. Conferma il pattern "le strisce si allargano al crescere dell'indice di dimensione".
2. **Medio.** Implementa lo scaling RoPE NTK-aware. Addestra un piccolo LM su sequenze di lunghezza 256, poi testalo su lunghezza 1024 con e senza scaling. Misura la perplexity.
3. **Difficile.** Implementa ALiBi e RoPE nello stesso modulo di attenzione. Addestra un transformer a 4 layer su un task di copia con sequenze di lunghezza 512. Estrapola a 2048 in fase di test. Confronta il degrado.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Positional encoding | "Dice all'attenzione dell'ordine" | Qualsiasi segnale aggiunto agli embedding o all'attenzione che codifichi la posizione. |
| Sinusoidale | "Quella originale" | `sin/cos` a frequenze geometriche sommate agli embedding; non estrapola. |
| RoPE | "Rotary embeddings" | Ruota Q, K di un angolo dipendente dalla posizione; il prodotto scalare codifica la distanza relativa. |
| ALiBi | "Il trucco del bias lineare" | Somma $-m \cdot \lvert i-j \rvert$ ai punteggi di attenzione; nessun embedding necessario, ottima estrapolazione. |
| base | "La manopola di RoPE" | Lo scalatore di frequenza in RoPE; aumentalo per estendere il contesto in inferenza. |
| NTK-aware | "Un trucco di scaling per RoPE" | Riscala `base` in modo che le dimensioni ad alta frequenza non vengano schiacciate quando il contesto si espande. |
| YaRN | "Quella sofisticata" | Interpolazione+estrapolazione per dimensione che preserva l'entropia dell'attenzione. |
| Extrapolation (estrapolazione) | "Funziona oltre la lunghezza di addestramento" | Lo schema di posizione può servire un output corretto oltre il `max_len` visto in addestramento? |

## Letture consigliate

- [Vaswani et al. (2017). Attention Is All You Need §3.5](https://arxiv.org/abs/1706.03762) — la sinusoidale originale.
- [Su et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — l'articolo su RoPE.
- [Press, Smith, Lewis (2021). Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409) — ALiBi.
- [Peng et al. (2023). YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071) — lo stato dell'arte dello scaling di RoPE.
- [Chen et al. (2023). Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595) — l'articolo di Meta sul contesto lungo di Llama 2.
- [Ding et al. (2024). LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://arxiv.org/abs/2402.13753) — il metodo di Microsoft usato da Phi-3-Long e citato nella sezione Usalo.
- [HuggingFace Transformers — `modeling_rope_utils.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py) — implementazioni di livello produzione di ogni schema di scaling RoPE (default, linear, dynamic, YaRN, LongRoPE, Llama-3).
