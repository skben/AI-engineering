# Attention Variants — Sliding Window, Sparse, Differential

> L'attenzione completa è un cerchio. Ogni token vede ogni token, e la memoria ne paga il prezzo. Tre varianti piegano la forma del cerchio e recuperano metà del costo.

**Type:** Build
**Languages:** Python, Rust
**Prerequisites:** Phase 7 · 02 (Self-Attention), Phase 7 · 03 (Multi-Head), Phase 7 · 12 (KV Cache / Flash Attention)
**Time:** ~60 minutes

## Il problema

L'attenzione completa costa $O(N^2)$ di memoria e $O(N^2)$ di calcolo nella lunghezza della sequenza. Per un Llama 3 70B con contesto da 128K sono 16 miliardi di voci di attenzione per layer, moltiplicate per 80 layer. Flash Attention (Lezione 12) nasconde la memoria di attivazione $O(N^2)$ ma non cambia il costo aritmetico: ogni token attende ancora a ogni altro token.

Tre classi di varianti cambiano la topologia della matrice di attenzione stessa:

1. **Sliding window attention (SWA).** Ogni token attende a una finestra fissa di vicini, non all'intero prefisso. Memoria e calcolo scendono a $O(N \cdot W)$, dove $W$ è la finestra. Gemma 2/3, i primi layer di Mistral 7B, Phi-3-Long.
2. **Attenzione sparsa / a blocchi.** Solo alcune coppie selezionate `(i, j)` ricevono uno score; le altre sono forzate a peso zero. Longformer, BigBird, lo sparse transformer di OpenAI.
3. **Differential attention.** Calcola due mappe di attenzione con proiezioni Q/K separate e sottrae una dall'altra. Elimina l'"attention sink" che disperde peso sui primi token. DIFF Transformer di Microsoft (2024).

Queste varianti convivono. Un modello di frontiera del 2026 spesso le mescola: la maggior parte dei layer è SWA-1024, uno ogni cinque è di attenzione completa globale, e una manciata sono testine differential che ripuliscono il retrieval. Il rapporto 5:1 tra SWA e globale di Gemma 3 è oggi il default da manuale.

## Il concetto

### Sliding Window Attention (SWA)

Ogni query alla posizione $i$ attende solo alle posizioni in $[i - W, i]$ (SWA causale) oppure in $[i - W/2, i + W/2]$ (bidirezionale). I token fuori dalla finestra ricevono $-\infty$ nella matrice degli score.

```
full causal:           sliding window (W=4):
positions 0-7          positions 0-7, W=4
    0 1 2 3 4 5 6 7        0 1 2 3 4 5 6 7
0 | x                0 |  x
1 | x x              1 |  x x
2 | x x x            2 |  x x x
3 | x x x x          3 |  x x x x
4 | x x x x x        4 |    x x x x
5 | x x x x x x      5 |      x x x x
6 | x x x x x x x    6 |        x x x x
7 | x x x x x x x x  7 |          x x x x
```

Per $N = 8192$ e $W = 1024$, la matrice degli score ha in media 1024 × 8192 righe non nulle: una riduzione di 8×.

**La KV cache si riduce con SWA.** Per ogni layer bisogna tenere solo gli ultimi $W$ token di K e V. Per una configurazione tipo Gemma 3 (finestra 1024, contesto 128K), la KV cache scende di 128×.

**Costo in qualità.** I transformer solo-SWA faticano nel retrieval a lungo raggio. La soluzione: alternare layer SWA e layer di attenzione completa. Gemma 3 usa 5:1 SWA:globale. Mistral 7B usava uno stack SWA causale in cui l'informazione "scorre in avanti" attraverso finestre sovrapposte: ogni layer estende il campo recettivo effettivo di $W$, e dopo `L` layer il modello può attendere `L × W` token all'indietro.

### Attenzione sparsa / a blocchi

Scegli in anticipo un pattern di sparsità `N × N`. Tre forme canoniche:

- **Locale + a passo (sparse transformer di OpenAI).** Attende agli ultimi $W$ token più a ogni `stride`-esimo token precedente. Cattura sia il locale sia il lungo raggio con un calcolo $O(N \cdot \sqrt{N})$.
- **Longformer / BigBird.** Finestra locale + un piccolo insieme di token globali (es. `[CLS]`) che attendono a tutti e a cui tutti attendono + collegamenti sparsi casuali. Contesto 2× a pari qualità, in modo empirico.
- **Native Sparse Attention (DeepSeek, 2025).** Impara quali blocchi di `(Q, K)` contano; salta i blocchi nulli a livello di kernel. Compatibile con FlashAttention.

L'attenzione sparsa è una storia di ingegneria dei kernel. La matematica è semplice (maschera la matrice degli score); il guadagno viene dal non caricare mai in SRAM le voci nulle. FlashAttention-3 e l'API FlexAttention del 2026 rendono i pattern sparsi personalizzati cittadini di prima classe in PyTorch.

### Differential Attention (DIFF Transformer, 2024)

L'attenzione normale ha un problema di "attention sink": la softmax forza ogni riga a sommare a 1, quindi i token che non vogliono attendere a nulla in particolare scaricano peso sul primo token (o sui primi). Questo sottrae capacità che dovrebbe andare al contenuto reale.

La differential attention lo risolve calcolando **due** mappe di attenzione e sottraendole:

```math
\begin{aligned}
A_1 &= \mathop{\mathrm{softmax}}(Q_1 K_1^T / \sqrt{d}) \\
A_2 &= \mathop{\mathrm{softmax}}(Q_2 K_2^T / \sqrt{d}) \\
\text{DiffAttn} &= (A_1 - \lambda \cdot A_2) V
\end{aligned}
```

dove $\lambda$ è uno scalare appreso (tipicamente 0.5–0.8). A1 cattura i pesi del contenuto reale; A2 cattura il sink. La sottrazione cancella il sink e ridistribuisce il peso sui token rilevanti.

Risultati riportati (Microsoft 2024): perplexity inferiore del 5–10%, contesto effettivo 1.5–2× più lungo a pari lunghezza di addestramento, retrieval needle-in-haystack più nitido.

### Confronto tra le varianti

| Variante | Calcolo | KV cache | Qualità rispetto alla completa | Uso in produzione |
|----------|---------|----------|--------------------------------|-------------------|
| Attenzione completa | $O(N^2)$ | $O(N)$ per layer | baseline | layer di default di ogni modello |
| SWA (finestra 1024) | $O(N \cdot W)$ | $O(W)$ per layer | -0.1 ppl, buona con layer globali | Gemma 2/3, Phi-3-Long |
| Sparsa locale + a passo | $O(N \cdot \sqrt{N})$ | mista | simile a SWA | sparse transformer di OpenAI, Longformer |
| BigBird (locale + globale + casuale) | $O(N)$ circa | mista | pari alla completa con contesto 2× | primi BERT a contesto lungo |
| Native Sparse (DeepSeek-V3.2) | $O(N \cdot \text{active fraction})$ | $O(N)$ | entro 0.05 ppl | DeepSeek-V3.2, 2025 |
| Differential | $O(2 \cdot N^2)$ | $O(2N)$ | da -5 a -10% ppl | DIFF Transformer, modelli di inizio 2026 |

```figure
gqa-kv-sharing
```

## Costruiscilo

Vedi `code/main.py`, oppure il suo port in Rust `code/main.rs`. Per eseguire la versione Rust: `rustc --edition 2021 -O code/main.rs -o /tmp/lesson && /tmp/lesson`. Implementiamo un comparatore di maschere causali che mostra affiancate, su una sequenza giocattolo, l'attenzione completa, SWA, locale+a passo e differential.

### Passo 1: maschera causale completa (baseline)

```python
def causal_mask(n):
    return [[0.0 if j <= i else float("-inf") for j in range(n)] for i in range(n)]
```

La baseline della Lezione 07. Triangolare inferiore; peso zero sopra la diagonale.

### Passo 2: maschera causale a finestra scorrevole

```python
def swa_mask(n, window):
    M = [[float("-inf")] * n for _ in range(n)]
    for i in range(n):
        lo = max(0, i - window + 1)
        for j in range(lo, i + 1):
            M[i][j] = 0.0
    return M
```

Un solo parametro: `window`. Per `window >= n` ritrovi l'attenzione causale completa. Per `window = 1`, ogni token attende solo a se stesso.

### Passo 3: maschera sparsa locale + a passo

```python
def strided_mask(n, window, stride):
    M = [[float("-inf")] * n for _ in range(n)]
    for i in range(n):
        lo = max(0, i - window + 1)
        for j in range(lo, i + 1):
            M[i][j] = 0.0
        for j in range(0, i + 1, stride):
            M[i][j] = 0.0
    return M
```

Una finestra locale densa più ogni `stride`-esimo token fino all'inizio della sequenza. Il campo recettivo cresce a passi logaritmici con i layer aggiuntivi.

### Passo 4: differential attention

```python
def diff_attention(Q1, K1, Q2, K2, V, lam):
    A1 = softmax_causal(Q1 @ K1.T / sqrt_d)
    A2 = softmax_causal(Q2 @ K2.T / sqrt_d)
    return (A1 - lam * A2) @ V
```

Due passaggi di attenzione, sottratti con un coefficiente di mescolamento appreso. Nel codice confrontiamo la heatmap dell'attention sink della versione singola e di quella differential, e osserviamo il sink che collassa.

### Passo 5: dimensioni della KV cache

Stampa la dimensione della cache per layer a $N = 131072$ per ogni variante. Le varianti SWA e sparse calano di 10–100×. La differential raddoppia. Paga il conto della memoria con consapevolezza.

## Usalo

Pattern di produzione del 2026:

```python
from transformers import AutoModelForCausalLM
# Gemma 3 mixes SWA (window=1024) and global layers at 5:1.
model = AutoModelForCausalLM.from_pretrained("google/gemma-3-27b-it")
# print(model.config.sliding_window, model.config.layer_types)
```

FlexAttention in PyTorch 2.5+ accetta una funzione di maschera:

```python
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

def swa_pattern(b, h, q_idx, kv_idx):
    return (q_idx - kv_idx < 1024) & (q_idx >= kv_idx)

mask = create_block_mask(swa_pattern, B=batch, H=heads, Q_LEN=n, KV_LEN=n)
out = flex_attention(q, k, v, block_mask=mask)
```

Viene compilata in un kernel Triton personalizzato. Entro il 10% della velocità di FlashAttention-3 per i pattern comuni, e la funzione di maschera è un callable Python.

**Quando scegliere ciascuna:**

- **Attenzione completa pura**: ogni layer fino a ~16K di contesto, o quando la qualità del retrieval è fondamentale.
- **Mix SWA + globale**: contesto lungo (>32K), con addestramento e inferenza limitati dalla memoria. Il default del 2026 sopra i 32K.
- **Attenzione sparsa a blocchi**: kernel personalizzato, pattern personalizzato. Riservata a carichi specializzati (retrieval, audio).
- **Differential attention**: qualsiasi carico in cui la contaminazione da attention sink fa danni (RAG a contesto lungo, needle-in-haystack).

## Mettilo in produzione

Vedi `outputs/skill-attention-variant-picker.md`. La skill sceglie una topologia di attenzione per un nuovo modello, dati lunghezza di contesto obiettivo, esigenze di retrieval e profilo di calcolo di addestramento/inferenza.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Verifica che SWA con `window=4` azzeri tutto fuori dagli ultimi 4 token di ogni riga. Verifica che `window=n` riproduca l'attenzione causale completa in modo bit-identico.
2. **Medio.** Implementa la SWA causale con `window=1024` sopra il progetto finale della Lezione 07. Addestra per 1.000 passi su tinyshakespeare. Di quanto peggiora la val loss rispetto all'attenzione completa? Di quanto scende il picco di memoria?
3. **Difficile.** Implementa nel modello del progetto finale un mix di layer in stile Gemma 3 con rapporto 5:1 (5 SWA, 1 globale). Confronta loss, memoria e qualità della generazione con le baseline tutte-SWA e tutte-globali a parità di parametri.
4. **Difficile.** Implementa la differential attention con un $\lambda$ appreso per testina. Addestra su un compito di retrieval sintetico (un ago, 2.000 distrattori). Misura l'accuratezza di retrieval rispetto a una baseline con attenzione singola a parità di parametri.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| Sliding window attention (SWA) | "Attenzione locale" | Ogni query attende ai suoi ultimi $W$ token; la KV cache si riduce a $O(W)$. |
| Effective receptive field | "Quanto indietro vede il modello" | In uno stack SWA di $L$ layer con finestra $W$, fino a $L \times W$ token. |
| Longformer / BigBird | "Locale + globale + casuale" | Pattern sparsi con pochi token globali sempre attenti; primo approccio al contesto lungo. |
| Native Sparse Attention | "Il trucco di kernel di DeepSeek" | Impara la sparsità a livello di blocco; salta i blocchi nulli a livello di kernel mantenendo la qualità. |
| Differential attention | "Due mappe, una sottrae" | DIFF Transformer: sottrae dalla prima mappa un $\lambda$ appreso volte una seconda mappa di attenzione, per cancellare gli attention sink. |
| Attention sink | "Il peso defluisce sul token 0" | La normalizzazione softmax forza le righe a sommare a 1; le query non informative scaricano peso sulla posizione 0. |
| FlexAttention | "Maschera come Python" | API di PyTorch 2.5+ che compila funzioni di maschera arbitrarie in kernel con la forma di FlashAttention. |
| Layer type mix | "5:1 SWA-globale" | Alterna layer di attenzione sparsa e completa in uno stack per mantenere la qualità con meno memoria. |

## Letture consigliate

- [Beltagy, Peters, Cohan (2020). Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150) — il paper canonico su finestra scorrevole + token globali.
- [Zaheer et al. (2020). Big Bird: Transformers for Longer Sequences](https://arxiv.org/abs/2007.14062) — locale + globale + casuale.
- [Child et al. (2019). Generating Long Sequences with Sparse Transformers](https://arxiv.org/abs/1904.10509) — il pattern locale+a passo di OpenAI.
- [Gemma Team (2024). Gemma 2: Improving Open Language Models at a Practical Size](https://arxiv.org/abs/2408.00118) — il mix 1:1 SWA:globale.
- [Gemma Team (2025). Gemma 3 technical report](https://arxiv.org/abs/2503.19786) — il mix 5:1 con window=1024 che oggi è il default da manuale.
- [Ye et al. (2024). Differential Transformer](https://arxiv.org/abs/2410.05258) — il paper del DIFF Transformer.
- [Yuan et al. (2025). Native Sparse Attention](https://arxiv.org/abs/2502.11089) — l'attenzione a sparsità appresa di DeepSeek-V3.2.
- [PyTorch — FlexAttention blog and docs](https://pytorch.org/blog/flexattention/) — riferimento dell'API per il pattern maschera-come-callable in "Usalo".
