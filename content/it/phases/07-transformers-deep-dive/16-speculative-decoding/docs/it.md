# Speculative Decoding — Draft, Verify, Repeat

> La decodifica autoregressiva è seriale. Ogni token aspetta il precedente. Lo speculative decoding spezza la catena: un modello economico propone N token, il modello costoso li verifica tutti e N in un solo forward pass. Quando la bozza è giusta, hai pagato un solo forward grande per N generazioni.

**Type:** Build
**Languages:** Python, Rust
**Prerequisites:** Phase 7 · 07 (GPT Causal LM), Phase 7 · 12 (KV Cache & Flash Attention)
**Time:** ~60 minutes

## Il problema

Un LLM da 70B che campiona un token impiega ~30 ms su una H100. Un modello draft da 3B ne impiega ~3. Se lasciamo che il 3B proponga 5 token in anticipo e poi eseguiamo il 70B *una volta* per verificarli tutti e 5, il totale è $5 \times 3 + 30 = 45$ ms per fino a 5 token accettati, contro `5×30 = 150 ms` della generazione in linea retta. È tutta la proposta dello speculative decoding: scambiare un po' di memoria GPU in più (il modello draft) con una latenza di decodifica da 2 a 4 volte inferiore.

Il trucco deve preservare la distribuzione. Lo speculative sampling, introdotto da Leviathan et al. (2023) e, in contemporanea, da Chen et al., garantisce che la sequenza di output sia **distribuita in modo identico** a quella che il modello grande avrebbe prodotto da solo. Nessun compromesso sulla qualità. Solo più veloce.

Quattro famiglie di coppie draft-verificatore dominano l'inferenza del 2026:

1. **Speculative vanilla (Leviathan 2023).** Modello draft separato (es. Llama 3 1B) + verificatore (es. Llama 3 70B).
2. **Medusa (Cai 2024).** Più testine di decodifica sul verificatore predicono le posizioni `t+1..t+k` in parallelo. Nessun modello draft separato.
3. **Famiglia EAGLE (Li 2024, 2025).** Draft leggero che riusa gli stati nascosti del verificatore; tasso di accettazione più alto del vanilla; tipicamente 3–4×.
4. **Lookahead decoding (Fu 2024).** Iterazione di Jacobi; nessun modello draft necessario. Auto-speculazione. Di nicchia ma senza dipendenze.

Ogni stack di inferenza in produzione nel 2026 include lo speculative decoding di default. vLLM, TensorRT-LLM, SGLang e llama.cpp supportano almeno vanilla + EAGLE-2.

## Il concetto

### L'algoritmo di base

Dati un verificatore $M_q$ e un draft più economico $M_p$:

1. Sia $x_1 \ldots x_k$ il prefisso già decodificato.
2. **Draft**: usa $M_p$ per proporre in modo autoregressivo $d_{k+1}, d_{k+2}, \ldots, d_{k+N}$ con probabilità del draft $p_1 \ldots p_N$.
3. **Verifica in parallelo**: esegui $M_q$ una volta su $x_1 \ldots x_k, d_{k+1}, \ldots, d_{k+N}$, ottenendo le probabilità del verificatore $q_1 \ldots q_{N+1}$ per le posizioni $k+1 \ldots k+N+1$.
4. **Accetta o rifiuta ogni token del draft da sinistra a destra**: per ogni $i$, accetta con probabilità $\min(1, q_i(d_i) / p_i(d_i))$.
5. Al primo rifiuto alla posizione $j$: campiona $t_j$ dalla distribuzione "residua" $(q_j - p_j)_+$ normalizzata. Tutte le bozze dopo $j$ vengono scartate.
6. Se accetti tutti gli $N$: campiona un token extra $t_{N+1}$ da $q_{N+1}$ (il token bonus gratuito).

Il trucco della distribuzione residua è l'intuizione matematica che mantiene l'output distribuito esattamente come se $M_q$ avesse campionato da zero.

### Cosa determina lo speedup

Sia $\alpha$ = tasso di accettazione atteso per token del draft. Sia $c$ = rapporto di costo tra draft e verificatore. Per ogni passo:

- La generazione ingenua fa 1 chiamata al modello grande per token.
- Quella speculativa fa 1 chiamata al modello grande ogni $(1 - \alpha^{N+1}) / (1 - \alpha) \approx 1/(1-\alpha)$ token quando $\alpha$ è alto.

Regola pratica tipica con $\alpha = 0.75$ e $N = 5$: 3× meno chiamate al modello grande. Il costo del draft è 5× inferiore. Il tempo reale totale cala di ~2.5×.

**$\alpha$ dipende da:**

- Quanto bene il draft approssima il verificatore. Stessa famiglia / stessi dati di addestramento alzano $\alpha$ in modo significativo.
- Strategia di decodifica. Draft greedy contro verificatore greedy: $\alpha$ alto. Campionamento con temperature: più difficile far combaciare; l'accettazione cala.
- Tipo di compito. Codice e output strutturato vengono accettati di più (prevedibili); la scrittura creativa libera meno.

### Medusa: bozze senza un modello draft

Medusa sostituisce il modello draft con testine di output aggiuntive sul verificatore. Alla posizione `t`:

```
shared trunk → hidden h_t
    ├── head_0: predict token at t+1  (standard LM head)
    ├── head_1: predict token at t+2
    ├── head_2: predict token at t+3
    ├── head_3: predict token at t+4
```

Ogni testina produce i propri logit. In inferenza campioni da ciascuna testina per ottenere una sequenza candidata, poi verifichi con un solo forward pass usando uno schema di tree attention che considera tutte le continuazioni candidate in una volta.

Pro: nessun secondo modello. Contro: aggiunge parametri addestrabili; richiede una fase di fine-tuning supervisionato (~1B token); il tasso di accettazione è un po' più basso rispetto allo speculative vanilla con un buon draft.

### EAGLE: un draft migliore riusando gli stati nascosti

EAGLE-1/2/3 (Li et al., 2024–2025) fa del modello draft un transformer minuscolo (tipicamente a 1 layer) che riceve in ingresso gli stati nascosti dell'ultimo layer del verificatore. Poiché il draft vede la rappresentazione delle feature del verificatore, le sue predizioni sono fortemente correlate con la distribuzione di output del verificatore. I tassi di accettazione salgono da ~0.6 (vanilla) a 0.85+. Sono tassi per token su benchmark di chat, con un draft addestrato su dati di chat corrispondenti. Sul traffico di produzione misto, la Phase 17 · 05 pianifica con valori da 0.6 a 0.8 per EAGLE-3, e il traffico di dominio può essere più basso.

EAGLE-3 (2025) ha aggiunto la ricerca ad albero sulle continuazioni candidate. vLLM e SGLang includono EAGLE-2/3 come percorso speculativo di default per Llama 3/4 e Qwen 3.

### La danza della KV cache

La verifica passa $N$ token del draft al verificatore in un solo forward pass. Questo estende la KV cache del verificatore di $N$ voci. Se alcune bozze vengono rifiutate, devi riportare la cache alla lunghezza del prefisso accettato.

Le implementazioni di produzione (`--speculative-config` di vLLM, il LookaheadDecoder di TensorRT-LLM) gestiscono la cosa con buffer KV di appoggio. Scrivi prima, conferma all'accettazione. Non è difficile a livello concettuale, ma è laborioso.

```figure
draft-verify-tokens
```

## Costruiscilo

Vedi `code/main.py`. Implementiamo l'algoritmo di base dello speculative sampling (passo di rifiuto + distribuzione residua) con:

- Un "modello grande" che è una softmax deterministica su una distribuzione scritta a mano (così possiamo verificare in modo analitico la matematica dell'accettazione).
- Un "modello draft" che è una perturbazione del modello grande.
- Un ciclo di accettazione / rifiuto che produce la stessa distribuzione marginale del campionamento diretto.

`code/main.rs` è un port in Rust con le stesse funzioni e demo. Usa solo la libreria standard. I numeri casuali differiscono da quelli di Python, ma le conclusioni stampate sono le stesse.

```bash
python3 code/main.py
rustc --edition 2021 -O code/main.rs -o /tmp/lesson && /tmp/lesson
```

### Passo 1: il passo di rifiuto

```python
def accept_or_reject(q_prob, p_prob, draft_token, u):
    ratio = q_prob / p_prob if p_prob > 0 else float("inf")
    return u < min(1.0, ratio)
```

`u` è un numero casuale uniforme. `q_prob` è la probabilità del verificatore per il token proposto. `p_prob` è la probabilità del modello draft. Il teorema di Leviathan dice che questa decisione di Bernoulli, seguita dal campionamento dal residuo in caso di rifiuto, preserva esattamente la distribuzione del verificatore.

### Passo 2: la distribuzione residua

```python
def residual_dist(q, p):
    raw = [max(0.0, qi - pi) for qi, pi in zip(q, p)]
    s = sum(raw)
    return [r / s for r in raw]
```

Sottrai `p` da `q` elemento per elemento, porta a zero i valori negativi, rinormalizza. Campiona da questa a ogni rifiuto.

### Passo 3: un passo speculativo

```python
def spec_step(prefix, q_model, p_model, N, rng):
    drafts = []
    p_probs = []
    ctx = list(prefix)
    for _ in range(N):
        p_dist = p_model(ctx)
        d = sample(p_dist, rng)
        drafts.append(d)
        p_probs.append(p_dist[d])
        ctx.append(d)

    q_dists = [q_model(prefix + drafts[:i]) for i in range(N + 1)]

    for i, d in enumerate(drafts):
        u = rng.random()
        q_prob = q_dists[i][d]
        p_prob = p_probs[i]
        if u < min(1.0, q_prob / p_prob if p_prob > 0 else float("inf")):
            prefix = prefix + [d]
        else:
            res = residual_dist(q_dists[i], p_model(prefix))
            prefix = prefix + [sample(res, rng)]
            return prefix
    prefix = prefix + [sample(q_dists[N], rng)]
    return prefix
```

Cinque accettati → un bonus → sei token prodotti in un solo passaggio del verificatore.

### Passo 4: misura il tasso di accettazione

Esegui 10.000 passi speculativi a diversi livelli di qualità del draft. Disegna il tasso di accettazione rispetto alla divergenza KL tra le distribuzioni del draft e del verificatore. Dovresti vedere una relazione monotona e pulita.

### Passo 5: verifica l'equivalenza delle distribuzioni

In modo empirico: l'istogramma dei token prodotti dal ciclo speculativo deve coincidere con quello ottenuto campionando direttamente dal verificatore. È il teorema di Leviathan in pratica. Un test del chi-quadro lo conferma entro l'errore di campionamento.

## Usalo

In produzione:

```bash
# vLLM with EAGLE
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --speculative-config '{"method": "eagle", "model": "/models/llama-3.1-eagle-70b", "draft_tensor_parallel_size": 1, "num_speculative_tokens": 5}'

# vLLM with vanilla draft model
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --speculative-config '{"method": "draft_model", "model": "meta-llama/Llama-3.2-1B-Instruct", "num_speculative_tokens": 5}'
```

TensorRT-LLM ha il percorso Medusa più veloce a metà 2026. `faster-whisper` incapsula lo speculative decoding per Whisper-large con un piccolo draft.

**Scegliere un draft:**

| Strategia | Quando sceglierla | Speedup |
|-----------|-------------------|---------|
| Draft vanilla (famiglia Llama 1B/3B) | Prototipo rapido, nessun addestramento | 1.8–2.3× |
| Testine Medusa | Puoi fare fine-tuning del verificatore | 2–3× |
| EAGLE-2 / 3 | Produzione, massima velocità | 3–4× |
| Lookahead | Nessun draft, nessun addestramento, nessun parametro extra | 1.3–1.6× |

**Quando NON usare lo speculative decoding:**

- Generazione di una singola sequenza di 1–5 token. L'overhead domina.
- Campionamento molto creativo / a temperature alta ($\alpha$ cala).
- Deploy con memoria limitata (il modello draft aggiunge VRAM).

## Mettilo in produzione

Vedi `outputs/skill-spec-decode-picker.md`. La skill sceglie una strategia di speculative decoding (vanilla / Medusa / EAGLE / lookahead) e i parametri di tuning (N, temperature del draft) per un nuovo carico di inferenza.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Conferma che la distribuzione dei token speculativa coincida con quella del campionamento diretto del verificatore su 50.000 token, con p > 0.05 al test del chi-quadro.
2. **Medio.** Disegna lo speedup (token per forward del modello grande) in funzione di $N$ per $\alpha = 0.5, 0.7, 0.85$. Individua l'$N$ ottimale per ciascun $\alpha$. (Suggerimento: token attesi per chiamata di verifica = $(1 - \alpha^{N+1}) / (1 - \alpha)$.)
3. **Difficile.** Implementa un Medusa minuscolo: prendi la GPT del progetto finale della Lezione 14, aggiungi 3 LM head extra che predicono le posizioni t+2, t+3, t+4. Addestra su tinyshakespeare con una loss congiunta multi-testina. Confronta i tassi di accettazione con un draft vanilla ottenuto troncando lo stesso modello.
4. **Difficile.** Implementa il rollback: parti da una KV cache di prefisso di 10 token, passa 5 token di draft, simula un rifiuto alla posizione 3. Verifica che le letture della tua cache corrispondano a "prefisso + prime 2 bozze accettate" all'iterazione successiva.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| Draft model | "Quello economico" | Un modello più piccolo che propone token candidati; di solito 10–50× più economico del verificatore. |
| Verifier | "Quello grande" | Il modello target di cui preserviamo la distribuzione; viene eseguito una volta per passo speculativo. |
| Acceptance rate ($\alpha$) | "Quanto spesso il draft ha ragione" | Probabilità per token che il verificatore accetti la bozza. Tipicamente 0.7–0.9. |
| Residual distribution | "Il ripiego al rifiuto" | `(q - p)_+` normalizzata; campionare da qui al rifiuto preserva la distribuzione del verificatore. |
| Bonus token | "Quello gratis" | Quando tutte le N bozze sono accettate, si campiona un token in più dalla distribuzione del passo successivo del verificatore. |
| Medusa | "Speculative senza draft" | Più LM head sul verificatore predicono le posizioni t+1..t+k in parallelo. |
| EAGLE | "Draft sugli stati nascosti" | Draft transformer minuscolo condizionato sugli stati nascosti dell'ultimo layer del verificatore. |
| Lookahead decoding | "Iterazione di Jacobi" | Auto-speculazione tramite un'iterazione a punto fisso; nessun modello draft. |
| Tree attention | "Verifica molti candidati insieme" | Verifica ramificata che considera più continuazioni del draft contemporaneamente. |
| KV rollback | "Annulla le bozze rifiutate" | Buffer KV di appoggio; conferma all'accettazione, scarta al rifiuto. |

## Letture consigliate

- [Leviathan, Kalman, Matias (2023). Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — l'algoritmo di base e il teorema di equivalenza.
- [Chen et al. (2023). Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) — introduzione in contemporanea; dimostrazione pulita con rifiuto di Bernoulli.
- [Cai et al. (2024). Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) — il paper di Medusa; verifica con tree attention.
- [Li et al. (2024). EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077) — EAGLE-1; draft condizionato sugli stati nascosti.
- [Li et al. (2024). EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858) — EAGLE-2; profondità dell'albero dinamica.
- [Li et al. (2025). EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840) — EAGLE-3.
- [Fu et al. (2024). Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](https://arxiv.org/abs/2402.02057) — lookahead, approccio senza draft.
- [vLLM docs — Speculative Decoding](https://docs.vllm.ai/en/latest/features/spec_decode.html) — riferimento di produzione canonico con tutte e quattro le strategie collegate.
- [SafeAILab / EAGLE reference implementation](https://github.com/SafeAILab/EAGLE) — il codice di riferimento per EAGLE-1/2/3.
