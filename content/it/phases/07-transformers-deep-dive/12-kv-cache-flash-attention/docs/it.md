# KV Cache, Flash Attention & Inference Optimization

> L'addestramento è parallelo e limitato dai FLOP. L'inferenza è seriale e limitata dalla memoria. Colli di bottiglia diversi, trucchi diversi.

**Type:** Build
**Languages:** Python, Rust
**Prerequisites:** Phase 7 · 02 (Self-Attention), Phase 7 · 05 (Full Transformer), Phase 7 · 07 (GPT)
**Time:** ~75 minutes

## Il problema

Un decoder autoregressivo ingenuo compie $O(N^2)$ lavoro per generare $N$ token: a ogni passo ricalcola l'attenzione sull'intero prefisso. Per una risposta di 4K token sono 16M di operazioni di attenzione, la maggior parte ridondanti. Lo stato nascosto di ogni token del prefisso è deterministico una volta calcolato: ti basta eseguire la query del nuovo token contro le key e i value in cache di tutto ciò che viene prima.

In più, l'attenzione stessa sposta molti dati. L'attenzione standard materializza una matrice di score N×N, un output softmax N×d e un output finale N×d: troppe letture e scritture sulla HBM. Per N≥2K, l'attenzione diventa limitata dalla memoria prima ancora di essere limitata dai FLOP. I kernel di attenzione classici sfruttano le GPU moderne da 4 a 10 volte meno del possibile.

Due ottimizzazioni, entrambe di Dao et al., hanno portato l'inferenza di frontiera da "lenta" a "veloce":

1. **KV cache.** Memorizza i vettori K e V di ogni token del prefisso. L'attenzione di ogni nuovo token è una sola query contro le key in cache. L'inferenza passa da $O(N^2)$ a $O(N)$ per passo di generazione.
2. **Flash Attention.** Suddividi in tile il calcolo dell'attenzione, così la matrice N×N completa non tocca mai la HBM. Softmax e matmul avvengono tutte in SRAM. Speedup in tempo reale di 2–4× su A100; 5–10× su H100 con FP8.

Nel 2026 entrambe sono universali. Ogni stack di inferenza in produzione (vLLM, TensorRT-LLM, SGLang, llama.cpp) le dà per scontate. Ogni modello di frontiera viene rilasciato con Flash Attention abilitata.

## Il concetto

![Crescita della KV cache e tiling di Flash Attention](../assets/kv-cache-flash-attn.svg)

### Il calcolo della KV cache

Per ogni layer del decoder, per ogni token, su tutte le testine KV:

```
bytes_per_token_per_layer = 2 * n_kv_heads * d_head * dtype_size
                          ^
                          K and V
```

Per un modello da 7B con 32 layer, 32 testine (tutte usate per K e V), d_head=128, fp16:

```
per token per layer = 2 * 32 * 128 * 2 = 16384 bytes (16 KiB)
per token (32 layers) = 512 KiB
per 32K context = 16 GiB
```

Per Llama 3 70B (80 layer, d_head=128, GQA con 8 testine KV):

```
per token per layer = 2 * 8 * 128 * 2 = 4096 bytes (4 KiB)
per 32K context = 10 GiB
```

Quei 10 GiB a 32K diventano 40 GiB a 128K, cioè l'intera memoria di una A100 da 40 GB solo per la KV cache con batch size 1.

**GQA è la vittoria sulla KV cache.** MHA con 64 testine KV sarebbe 8 volte più grande, circa 80 GiB a 32K. MLA comprime ancora di più.

Trascina le dimensioni e guarda come si muove la dimensione della cache. Aumenta la lunghezza della sequenza o il batch e osserva quanto in fretta supera una singola GPU:

```figure
kv-cache-sizer
```

### Flash Attention: il trucco del tiling

Attenzione standard:

```
S = Q @ K^T          (HBM read, N×N, HBM write)
P = softmax(S)       (HBM read, HBM write)
O = P @ V            (HBM read, HBM write)
```

Tre viaggi di andata e ritorno sulla HBM. Su H100, la banda della HBM è 3 TB/s; la SRAM arriva a 30 TB/s. Ogni viaggio sulla HBM rallenta di un fattore 10 rispetto al tenere tutto on-chip.

Flash Attention:

```
for each block of Q (tile size ~128 × 128):
    load Q_tile into SRAM
    for each block of K, V:
        load K_tile, V_tile into SRAM
        compute S_tile = Q_tile @ K_tile^T     (SRAM)
        running softmax aggregation             (SRAM)
        accumulate into O_tile                  (SRAM)
    write O_tile to HBM
```

Un solo viaggio sulla HBM per tile. L'ingombro totale di memoria scende da $O(N^2)$ a $O(N)$. Il backward pass ricalcola alcuni valori dal forward pass invece di memorizzarli: un altro guadagno di memoria.

**Trucco numerico.** La softmax in corsa mantiene `(max, sum)` tra i tile, così la normalizzazione finale è esatta. Non è un'approssimazione: Flash Attention calcola un output bit-identico a quello dell'attenzione standard (a meno della non associatività dell'fp16).

**Evoluzione delle versioni:**

| Versione | Anno | Cambiamento chiave | Speedup su hardware di riferimento |
|----------|------|--------------------|------------------------------------|
| Flash 1 | 2022 | Kernel a tile in SRAM | 2× su A100 |
| Flash 2 | 2023 | Parallelismo migliore, ordinamento causal-first | 3× su A100 |
| Flash 3 | 2024 | Asincronia Hopper, FP8 | 1.5–2× su H100 (~740 TFLOPs FP16) |
| Flash 4 | 2026 | Pipeline a 5 stadi per Blackwell, exp2 software | Inferenza prima di tutto (inizialmente solo forward) |

Flash 4 al lancio è solo forward pass. L'addestramento usa ancora Flash 3. Il supporto a GQA e varlen per Flash 4 è in arrivo (metà 2026).

### Speculative decoding: l'altra vittoria sulla latenza

Un modello economico propone N token. Il modello grande li verifica tutti e N in parallelo. Se la verifica accetta k token, hai pagato 1 forward pass del modello grande per k generazioni. Valori tipici: k=3–5 su codice e prosa.

Default del 2026:
- **EAGLE 2 / Medusa.** Testine di draft integrate che condividono gli stati nascosti del verificatore. Speedup di 2–3× senza perdita di qualità.
- **Speculative decoding con modello draft.** Speedup di 2–4× su hardware consumer.
- **Lookahead decoding.** Iterazione di Jacobi; non serve un modello draft. Di nicchia, ma gratuito.

### Continuous batching

Inferenza in batch classica: aspetta che la sequenza più lenta finisca, poi avvia un nuovo batch. Spreca GPU quando le risposte brevi finiscono prima.

Il continuous batching (introdotto in Orca, oggi in vLLM, TensorRT-LLM, SGLang) inserisce nuove richieste nel batch non appena quelle vecchie finiscono. Guadagno di throughput di 5–10× per i tipici carichi di chat.

### PagedAttention: la KV cache come memoria virtuale

La funzione di punta di vLLM. La KV cache viene allocata in blocchi da 16 token; una page table mappa le posizioni logiche sui blocchi fisici. Permette di condividere la KV tra campioni paralleli (beam search, campionamento parallelo), di sostituire a caldo i prefissi per il prompt caching e di deframmentare la memoria. Throughput 4× superiore rispetto all'allocazione contigua ingenua.

```figure
flash-attention-memory
```

## Costruiscilo

```figure
iso-machine {"machine":"kv-cache"}
```

Vedi `code/main.py`, oppure il suo port in Rust `code/main.rs`. Per eseguire la versione Rust: `rustc --edition 2021 -O code/main.rs -o /tmp/lesson && /tmp/lesson`. Implementiamo:

1. Un decoder incrementale ingenuo $O(N^2)$.
2. Un decoder con KV cache $O(N)$.
3. Una softmax a tile che simula l'algoritmo del massimo in corsa di Flash Attention.

### Passo 1: KV cache

```python
class KVCache:
    def __init__(self, n_layers, n_heads, d_head):
        self.K = [[[] for _ in range(n_heads)] for _ in range(n_layers)]
        self.V = [[[] for _ in range(n_heads)] for _ in range(n_layers)]

    def append(self, layer, head, k, v):
        self.K[layer][head].append(k)
        self.V[layer][head].append(v)

    def read(self, layer, head):
        return self.K[layer][head], self.V[layer][head]
```

Semplice: continua ad accumulare i vettori K, V di ogni token in liste per layer e per testina.

### Passo 2: softmax a tile

```python
def tiled_softmax_dot(q, K, V, tile=4):
    """Flash-attention-style softmax(qK^T)V with running max/sum."""
    m = float("-inf")
    s = 0.0
    out = [0.0] * len(V[0])
    for start in range(0, len(K), tile):
        k_block = K[start:start + tile]
        v_block = V[start:start + tile]
        scores = [sum(qi * ki for qi, ki in zip(q, k)) for k in k_block]
        new_m = max(m, *scores)
        exp_old = math.exp(m - new_m) if m != float("-inf") else 0.0
        exp_new = [math.exp(sc - new_m) for sc in scores]
        s = s * exp_old + sum(exp_new)
        for j in range(len(out)):
            out[j] = out[j] * exp_old + sum(e * v[j] for e, v in zip(exp_new, v_block))
        m = new_m
    return [o / s for o in out]
```

Output bit-identico a `softmax(qK) V` calcolata in un colpo solo, ma in ogni momento l'insieme di lavoro è un blocco `tile × d_head`, non l'intero `N × d_head`.

### Passo 3: confronta decodifica ingenua e con cache

Conta le operazioni di attenzione. Entrambi i decoder fanno gli stessi confronti query-key: il passo `t` attende su `t` token, quindi il totale è 1 + 2 + ... + N = N(N+1)/2. Il codice usa N = 10 e stampa 55 per ciascun decoder. Per una generazione di 100 token, entrambi fanno 5050 confronti. La cache risparmia le proiezioni K e V. Senza cache, a ogni passo K e V vengono calcolati di nuovo per l'intero prefisso, quindi una generazione di 100 token calcola 5050 stati di token. Con la cache, K e V di ogni token vengono calcolati una sola volta, quindi la stessa generazione calcola 100 stati di token.

## Usalo

```python
# HuggingFace transformers auto-enables KV cache on decoder-only generate().
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B",
    attn_implementation="flash_attention_2",  # use FA3 if Hopper
    torch_dtype="bfloat16",
)
# generate() uses KV cache automatically
```

vLLM in produzione:

```bash
pip install vllm
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --tensor-parallel-size 4 \
    --max-model-len 32768 \
    --enable-prefix-caching \
    --kv-cache-dtype fp8
```

Il prefix caching tra richieste è una grande vittoria del 2026: lo stesso system prompt, gli stessi esempi few-shot o lo stesso documento di contesto lungo riutilizzano la KV tra una chiamata e l'altra. Per i carichi di agent con prompt di strumenti ripetuti, il prefix caching dà di routine un guadagno di throughput di 5×.

## Mettilo in produzione

Vedi `outputs/skill-inference-optimizer.md`. La skill sceglie implementazione dell'attenzione, strategia di KV cache, quantizzazione e speculative decoding per un nuovo deploy di inferenza.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Conferma che il decoder ingenuo e quello con cache producono lo stesso output; annota la differenza nel numero di operazioni.
2. **Medio.** Implementa il prefix caching: dato un prompt P e diversi completamenti, esegui un forward pass su P per riempire la KV cache, poi dirama per ogni completamento. Misura lo speedup rispetto alla ricodifica di P per ciascuno.
3. **Difficile.** Implementa una PagedAttention giocattolo: KV cache in blocchi fissi da 16 token con una free-list. Quando una sequenza finisce, restituisci i suoi blocchi al pool. Simula 1.000 completamenti di chat di lunghezza variabile. Confronta la frammentazione della memoria con l'allocazione contigua.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| KV cache | "Il trucco che rende veloce la decodifica" | K e V memorizzati per ogni token del prefisso; le nuove query attendono su di essi invece di ricalcolarli. |
| HBM | "La memoria principale della GPU" | High Bandwidth Memory; 80 GB su H100, 192 GB su B200. Banda di ~3 TB/s. |
| SRAM | "Memoria on-chip" | Memoria veloce per SM, ~256 KB per SM su H100. Banda di ~30 TB/s. |
| Flash Attention | "Kernel di attenzione a tile" | Calcola l'attenzione senza materializzare N×N sulla HBM. |
| Continuous batching | "Batching senza attesa" | Estrae le sequenze finite e ne inserisce di nuove, senza svuotare il batch. |
| PagedAttention | "La funzione di punta di vLLM" | KV cache allocata in blocchi fissi con una page table; elimina la frammentazione. |
| Prefix caching | "Riusa i prompt lunghi" | Mette in cache la KV di un prefisso condiviso tra richieste; grande taglio dei costi per gli agent. |
| Speculative decoding | "Draft + verifica" | Un modello draft economico propone token; il modello grande ne verifica k in un solo passaggio. |

## Letture consigliate

- [Dao et al. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) — Flash 1.
- [Dao (2023). FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) — Flash 2.
- [Shah et al. (2024). FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608) — Flash 3.
- [FlashAttention-4 release notes (Dao-AILab, 2026)](https://github.com/Dao-AILab/flash-attention) — pipeline a 5 stadi per Blackwell e trucco dell'exp2 software; leggi il README del repo per le avvertenze sul lancio solo forward citate in questa lezione.
- [Kwon et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — il paper di vLLM.
- [Leviathan et al. (2023). Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — speculative decoding.
- [Li et al. (2024). EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077) — il paper EAGLE-1/2 per l'approccio a draft integrato citato nella lezione.
- [Cai et al. (2024). Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) — l'approccio Medusa citato insieme a EAGLE.
- [vLLM docs — PagedAttention](https://docs.vllm.ai/en/latest/design/kernel/paged_attention.html) — l'approfondimento canonico sul blocco da 16 token e sul design della page table.
