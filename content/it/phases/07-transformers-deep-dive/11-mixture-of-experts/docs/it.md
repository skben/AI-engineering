# Mixture of Experts (MoE)

> Un transformer denso da 70B attiva ogni parametro per ogni token. Un MoE da 671B ne attiva solo 37B per token e lo batte in ogni benchmark. La sparsità è l'idea di scaling più importante del decennio.

**Type:** Build
**Languages:** Python, Rust
**Prerequisites:** Phase 7 · 05 (Full Transformer), Phase 7 · 07 (GPT)
**Time:** ~45 minutes

## Il problema

In inferenza, i FLOP di un transformer denso sono pari al suo numero di parametri (moltiplicato per 2 per il forward pass). Se ingrandisci un modello denso, ogni token paga il conto intero. Nel 2024 la frontiera stava sbattendo contro un muro di calcolo: per essere sensibilmente più intelligente, un modello aveva bisogno di esponenzialmente più FLOP per token.

La Mixture of Experts spezza questo legame. Sostituisci ogni FFN con $E$ expert indipendenti + un router che sceglie $k$ expert per token. Parametri totali = $E \times \text{FFN size}$. Parametri attivi per token = $k \times \text{FFN size}$. Configurazione tipica nel 2026: $E=256$, $k=8$. La memoria scala con $E$, il calcolo scala con $k$.

La frontiera del 2026 è quasi tutta MoE: DeepSeek-V3 (671B totali / 37B attivi), Mixtral 8×22B, Qwen2.5-MoE, Llama 4, Kimi K2, gpt-oss. Nella classifica indipendente di Artificial Analysis, i primi 10 modelli open source sono tutti MoE.

## Il concetto

![Layer MoE: il router seleziona k expert su E per ogni token](../assets/moe.svg)

### La sostituzione dell'FFN

Blocco transformer denso:

```
h = x + attn(norm(x))
h = h + FFN(norm(h))
```

Blocco MoE:

```
h = x + attn(norm(x))
scores = router(norm(h))              # (N_tokens, E)
top_k = argmax_k(scores)              # pick k of E per token
h = h + sum_{e in top_k}(
        gate(scores[e]) * Expert_e(norm(h))
    )
```

Ogni expert è un FFN indipendente (di solito SwiGLU). Il router è un singolo layer lineare. Ogni token sceglie i propri `k` expert e riceve una miscela pesata (tramite gate) dei loro output.

### Il problema del bilanciamento del carico

Se il router manda il 90% dei token attraverso l'expert 3, gli altri expert restano a digiuno. Sono state provate tre soluzioni:

1. **Loss ausiliaria di bilanciamento del carico** (Switch Transformer, Mixtral). Aggiungi una penalità proporzionale alla varianza nell'uso degli expert. Funziona, ma aggiunge un iperparametro e un secondo segnale di gradiente.
2. **Capacità degli expert + scarto dei token** (primo Switch). Ogni expert elabora al massimo $C \times N/E$ token; i token in eccesso saltano il layer. Peggiora la qualità.
3. **Bilanciamento senza loss ausiliaria** (DeepSeek-V3). Aggiungi un bias appreso per ogni expert che sposta la selezione top-k del router. Il bias viene aggiornato al di fuori della loss di addestramento. Nessuna penalità sull'obiettivo principale. La grande svolta del 2024.

L'approccio di DeepSeek-V3: dopo ogni passo di addestramento, per ogni expert, controlla se il suo uso è sopra o sotto l'obiettivo. Sposta il bias di `±γ`. La selezione usa `scores + bias`. Le probabilità degli expert usate per il gating sono i `scores` grezzi, invariati. Separa l'instradamento dall'espressione.

### Expert condivisi

DeepSeek-V2/V3 dividono anche gli expert in *condivisi* e *instradati*. Ogni token passa attraverso tutti gli expert condivisi. Gli expert instradati vengono scelti con top-k. Gli expert condivisi catturano la conoscenza comune; quelli instradati si specializzano. V3 usa 1 expert condiviso più i top-8 su 256 instradati.

### Expert a grana fine

MoE classico (GShard, Switch): ogni expert è largo quanto un FFN completo. `E` è piccolo (8–64), `k` è piccolo (1–2).

MoE moderno a grana fine (DeepSeek-V3, Qwen-MoE): ogni expert è più stretto (1/8 della dimensione dell'FFN). $E$ è grande (256+), $k$ è più grande (8+). Stessi parametri totali, ma le combinazioni crescono molto più in fretta. $\binom{256}{8} \approx 400$ trilioni di possibili "expert" per token. La qualità sale, la latenza resta piatta.

### Il profilo dei costi

Per token, per layer:

| Configurazione | Parametri attivi / token | Parametri totali |
|--------|-----------------------|--------------|
| Mixtral 8×22B | ~39B | 141B |
| Llama 3 70B (denso) | 70B | 70B |
| DeepSeek-V3 | 37B | 671B |
| Kimi K2 (MoE) | ~32B | 1T |

DeepSeek-V3 batte Llama 3 70B (denso) in quasi ogni benchmark pur facendo **meno FLOP attivi per token**. Più parametri = più conoscenza. Più FLOP attivi = più calcolo per token. Il MoE separa le due cose.

### Il rovescio della medaglia: la memoria

Tutti gli expert risiedono sulla GPU, indipendentemente da quali si attivano. Un modello da 671B richiede ~1.3 TB di VRAM per i pesi in fp16. Il deploy di un MoE di frontiera richiede l'expert parallelism: distribuisci gli expert su più GPU e instrada i token attraverso la rete. La latenza è dominata dalla comunicazione all-to-all, non dalla moltiplicazione di matrici.

```figure
expert-routing
```

## Costruiscilo

Vedi `code/main.py`. Un layer MoE compatto, solo con la libreria standard, con:

- `n_experts=8` expert in stile SwiGLU (un layer lineare ciascuno, a scopo illustrativo)
- instradamento top-k=2
- pesi di gating normalizzati con softmax
- bilanciamento senza loss ausiliaria tramite bias per expert

`code/main.rs` è un port in Rust con le stesse funzioni e le stesse demo. Usa solo la libreria standard. I numeri casuali sono diversi da quelli di Python, ma le conclusioni stampate sono le stesse.

```bash
python3 code/main.py
rustc --edition 2021 -O code/main.rs -o /tmp/lesson && /tmp/lesson
```

### Passo 1: il router

```python
def route(hidden, W_router, top_k, bias):
    scores = [sum(h * w for h, w in zip(hidden, W_router[e])) for e in range(len(W_router))]
    biased = [s + b for s, b in zip(scores, bias)]
    top_idx = sorted(range(len(biased)), key=lambda i: -biased[i])[:top_k]
    # softmax over ORIGINAL scores of the chosen experts
    chosen = [scores[i] for i in top_idx]
    m = max(chosen)
    exps = [math.exp(c - m) for c in chosen]
    s = sum(exps)
    gates = [e / s for e in exps]
    return top_idx, gates
```

Il bias influenza la selezione, non il peso del gate. Questo è il trucco di DeepSeek-V3: il bias corregge lo squilibrio del carico senza orientare le predizioni del modello.

### Passo 2: fai passare 100 token attraverso il router

Tieni traccia di quali expert si attivano e quanto spesso. Senza il bias, l'uso è sbilanciato. Con un ciclo di aggiornamento del bias (`-γ` per gli expert troppo usati, `+γ` per quelli poco usati), l'uso converge verso una distribuzione uniforme in poche iterazioni.

### Passo 3: confronto del numero di parametri

Stampa l'"equivalente denso" di una configurazione MoE. Con la forma di DeepSeek-V3: 256 instradati + 1 condiviso, 8 attivi, d_model=7168. Il numero totale di parametri fa girare la testa. Il numero di parametri attivi è un settimo di un Llama 3 70B denso.

## Usalo

Caricamento con HuggingFace:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("mistralai/Mixtral-8x22B-v0.1")
```

Inferenza in produzione nel 2026: vLLM supporta nativamente l'instradamento MoE. SGLang ha il percorso expert-parallel più veloce. Entrambi gestiscono in automatico la selezione top-k e l'expert parallelism.

**Quando scegliere il MoE:**
- Vuoi qualità di frontiera con un costo di inferenza per token più basso.
- Hai la VRAM / l'infrastruttura per l'expert parallelism.
- Il tuo carico di lavoro è ricco di token (chat, codice), non di contesto (documenti lunghi).

**Quando NON scegliere il MoE:**
- Deploy sull'edge: paghi tutta la memoria per qualunque FLOP attivo.
- Serving per singolo utente con latenza critica: l'instradamento tra expert aggiunge overhead.
- Modelli piccoli (<7B): il vantaggio di qualità del MoE compare solo sopra una soglia di calcolo (~6B parametri attivi).

## Mettilo in produzione

Vedi `outputs/skill-moe-configurator.md`. La skill sceglie E, k e la disposizione degli expert condivisi per un nuovo MoE, in base al budget di parametri, ai token di addestramento e al target di deploy.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Osserva come l'aggiornamento del bias senza loss ausiliaria rende uniforme l'uso degli expert in 50 iterazioni.
2. **Medio.** Sostituisci il router appreso con un router basato su hash (deterministico, senza apprendimento). Confronta qualità e bilanciamento. Perché il router appreso è migliore?
3. **Difficile.** Implementa il "rollout-matched routing" in stile GRPO (trucco di DeepSeek-V3.2): registra quali expert si attivano durante l'inferenza e forza lo stesso instradamento durante il calcolo del gradiente. Misura l'effetto su un setup giocattolo di policy gradient.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Expert | "Un FFN tra tanti" | Una rete feed-forward indipendente; parametri dedicati a una fetta sparsa del calcolo dell'FFN. |
| Router | "Il gate" | Un minuscolo layer lineare che assegna a ogni token uno score per ogni expert; selezione top-k. |
| Instradamento top-k | "k expert attivi per token" | Il calcolo FFN di ogni token passa esattamente per k expert, pesati dal gate. |
| Loss ausiliaria | "Penalità di bilanciamento del carico" | Termine di loss aggiuntivo che penalizza un uso sbilanciato degli expert. |
| Senza loss ausiliaria | "Il trucco di DeepSeek-V3" | Bilanciamento tramite un bias per expert applicato solo alla selezione del router; nessun gradiente aggiuntivo. |
| Expert condiviso | "Sempre acceso" | Expert aggiuntivo attraverso cui passa ogni token; cattura la conoscenza comune. |
| Expert parallelism | "Sharding per expert" | Distribuisce expert diversi su GPU diverse; instrada i token attraverso la rete. |
| Sparsità | "Parametri attivi < parametri totali" | Il rapporto $k \times \text{expert size} / (E \times \text{expert size})$; 37/671 ≈ 5.5% per DeepSeek-V3. |

## Letture consigliate

- [Shazeer et al. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) — l'idea.
- [Fedus, Zoph, Shazeer (2022). Switch Transformer: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961) — Switch, il MoE classico.
- [Jiang et al. (2024). Mixtral of Experts](https://arxiv.org/abs/2401.04088) — Mixtral 8×7B.
- [DeepSeek-AI (2024). DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — MLA + MoE senza loss ausiliaria + MTP.
- [Wang et al. (2024). Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664) — il paper sul bilanciamento basato su bias.
- [Dai et al. (2024). DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066) — la divisione a grana fine + expert condivisi usata dal router di questa lezione.
- [Kim et al. (2022). DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training](https://arxiv.org/abs/2201.05596) — il paper originale sugli expert condivisi.
