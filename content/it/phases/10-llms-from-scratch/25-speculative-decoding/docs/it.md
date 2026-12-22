# Speculative Decoding e EAGLE

> Un LLM di frontiera che genera un token richiede un forward pass completo su miliardi di parametri. Quel forward pass è enormemente sovradimensionato: nella maggior parte dei casi un modello molto più piccolo riesce a indovinare correttamente i 3-5 token successivi, e il modello grande deve solo *verificare* l'ipotesi. Quando l'ipotesi è giusta ottieni 5 token al prezzo di uno. La speculative decoding (Leviathan et al. 2023) l'ha resa esatta, ed EAGLE-3 (2025) ha spinto i tassi di accettazione a ~4.5 token per verifica: uno speedup di 4-5x a parità di distribuzione dell'output.

**Type:** Build
**Languages:** Python (with numpy)
**Prerequisites:** Phase 10 Lesson 12 (Inference Optimization), Phase 10 Lesson 04 (Pre-training Mini-GPT)
**Time:** ~75 minutes

## Il problema

Il throughput di decodifica di un modello di classe 70B su H100 è tipicamente di 40-80 token/secondo. Ogni token richiede un forward pass completo che legge tutti i pesi del modello dalla HBM. Non puoi rendere il modello più piccolo senza cambiarne l'output. Non puoi aumentare la dimensione del batch oltre la memoria. Sei bloccato, a meno che tu non riesca a far produrre al modello più di un token per forward pass.

La generazione autoregressiva sembra intrinsecamente seriale: `x_{t+1} = sample(p(· | x_{1:t}))`. Ma c'è un'opportunità di concorrenza. Se avessi un predittore economico che dicesse "i prossimi 4 token sono probabilmente [a, b, c, d]", potresti verificare tutte e 5 le posizioni in un **singolo forward pass del modello grande** e accettare il prefisso corrispondente più lungo.

Leviathan, Kalai, Matias (2023, "Fast Inference from Transformers via Speculative Decoding") l'hanno resa esatta con una regola di accettazione/rifiuto ingegnosa che preserva la distribuzione di campionamento del modello target. Stessa distribuzione dell'output, 2-4× più veloce.

## Il concetto

### La configurazione a due modelli

- **Modello target** `M_p`: il modello grande, lento e di alta qualità da cui vuoi davvero i campioni. Distribuzione: `p(x)`.
- **Modello draft** `M_q`: un modello piccolo, veloce e di qualità inferiore. Distribuzione: `q(x)`. Da 5 a 30× più piccolo.

Per ogni passo:

1. Il modello draft propone `K` token in modo autoregressivo: `x_1, x_2, ..., x_K ~ q`.
2. Il modello target esegue UN forward pass su tutte le `K+1` posizioni in parallelo, producendo `p(x_k)` per ogni token proposto.
3. Accetta/rifiuta ogni token da sinistra a destra con la regola di rejection sampling modificata qui sotto. Accetta il prefisso corrispondente più lungo.
4. Se un token viene rifiutato, campiona il sostituto dalla distribuzione corretta e fermati. Altrimenti campiona un token bonus da `p(· | x_1...x_K)`.

Se il draft coincide perfettamente con il target, ottieni K+1 token per forward del target. Se il draft sbaglia alla posizione 1, ne ottieni solo 1.

### La regola di esattezza

La speculative decoding è **dimostrabilmente equivalente in distribuzione al campionare da p**. La regola di rifiuto:

```
For each drafted token x_t:
    r ~ Uniform(0, 1)
    if r < p(x_t) / q(x_t):
        accept x_t
    else:
        sample replacement from residual: (p - q)+ / ||(p - q)+||_1
        stop
```

dove `(p - q)+` indica la parte positiva della differenza punto per punto. Quando draft e target concordano (`p ≈ q`) l'accettazione è quasi 1. Quando discordano, la distribuzione residua è costruita in modo che il campione complessivo sia comunque esattamente `p`.

**Caso greedy.** Per il campionamento con temperature=0 basta controllare `argmax(p) == x_t`. Se sì, accetta; se no, emetti `argmax(p)` e fermati.

### Speedup atteso

Se il tasso di accettazione per token del modello draft è `α`, il numero atteso di token prodotti per forward pass del target è:

```math
\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{K+1}}{1 - \alpha} \qquad K = \text{draft length}, \ \alpha \in [0, 1]
```

Con `α = 0.8, K = 4`: `(1 - 0.8^5)/(1 - 0.8) = 3.36` token per forward. Un singolo forward del target costa circa `cost_q * K + cost_p` (K passi di draft più una verifica del target). Se `cost_p >> cost_q * K` il rapporto di speedup è `3.36× / 1 = 3.36×` sul throughput.

L'unico parametro reale è `α`, che dipende interamente dall'allineamento tra draft e target. Un buon draft è tutto.

### Addestrare il draft: distillazione

Un modello piccolo casuale è un cattivo draft. La ricetta standard è distillare dal target:

1. Scegli una piccola architettura (~1B per un target da 70B, ~500M per un target da 7B).
2. Esegui il modello target su un grande corpus di testo; memorizza le sue distribuzioni del token successivo.
3. Addestra il draft con la divergenza KL rispetto alla distribuzione del target (non rispetto ai token ground-truth).

Il risultato: `α` tipicamente 0.6-0.8 sul codice, 0.7-0.85 sulla chat in linguaggio naturale. Speedup di 2-3× in produzione.

### EAGLE: tree drafting + riuso delle feature

Li, Wei, Zhang, Zhang (2024, "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty") hanno osservato due inefficienze nella speculative decoding standard:

1. Il draft esegue K passi seriali, ciascuno con l'intero stack. Ma il draft potrebbe riusare le feature (stati nascosti) del target dalla verifica più recente: il target ha già calcolato rappresentazioni ricche che il draft sta ricavando da zero.
2. Il draft produce una catena lineare. Se il draft potesse produrre un *albero* di candidati (ogni nodo con più ipotesi), il singolo forward pass del target potrebbe verificare più percorsi candidati in parallelo tramite una tree attention mask, e scegliere il ramo accettato più lungo.

Modifiche di EAGLE-1:
- Input del draft = stato nascosto finale del target alla posizione t, non i token grezzi.
- Architettura del draft = 1 layer transformer decoder (non un modello piccolo separato).
- Output = albero di K = 4-8 candidati per profondità, profondità 4-6.

EAGLE-2 (2024) aggiunge una topologia dell'albero dinamica: l'albero si allarga dove il draft è incerto e resta stretto dove è sicuro. Aumenta `α_effective` senza aumentare il costo della verifica.

EAGLE-3 (Li et al. 2025, "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test") elimina la dipendenza fissa dalle feature dell'ultimo layer e addestra il draft con una nuova loss di "simulazione al test-time": il draft è addestrato su output che corrispondono alla distribuzione al test-time del target anziché alla distribuzione di addestramento con teacher forcing. Il tasso di accettazione sale da 0.75 (EAGLE-2) a 0.82 (EAGLE-3), e i token medi per verifica da 3.0 a 4.5. Queste cifre vengono da una singola configurazione di riferimento. L'accettazione dipende dalla coppia di modelli, dall'albero di draft e dal traffico: la Phase 10 · 15 riporta da 0.88 a 0.92 per token del percorso accettato nei benchmark di chat, e la Phase 17 · 05 pianifica con 0.6-0.8 sulla chat generica in produzione.

### Verifica con tree attention

Quando il draft produce un albero, il modello target lo verifica in un singolo forward pass usando una **tree attention mask**: una maschera causale che codifica la topologia dell'albero anziché una pura linea. Ogni token presta attenzione solo ai propri antenati nell'albero. Il passo di verifica resta un forward, un matmul; la maschera topologica costa solo qualche voce KV in più.

```
        root
       /    \
      a      b
     / \    / \
    c  d   e   f
```

Se `a, b` sono candidati concorrenti per il primo token e `c, d, e, f` sono candidati per il secondo token, tutte e sei le posizioni sono verificate in un solo forward pass. L'output è il prefisso più lungo lungo un qualsiasi percorso accettato.

### Quando vince, quando no

**Vince:**
- Chat / completamento con testo prevedibile (codice, inglese comune, output strutturato). `α` è alto.
- Contesti con calcolo GPU inutilizzato durante la decodifica (fase memory-bound). Il tree drafting usa i FLOP disponibili.

**Perde / nessun vantaggio:**
- Output molto stocastici (scrittura creativa ad alta temperatura). `α` scende verso `1/|vocab|`.
- Serving in batch con concorrenza molto alta: il batching riempie già i FLOP, poco spazio per la verifica ad albero.
- Modelli target molto piccoli, in cui il draft non è molto più piccolo.

Le realtà in produzione riportano tipicamente uno speedup in tempo reale di 2-3× sulla chat, 3-5× sulla generazione di codice e quasi zero sulla scrittura creativa.

```figure
speculative-decoding
```

## Costruiscilo

`code/main.py`:

- Una `speculative_decode(target, draft, prompt, K, temperature)` di riferimento che implementa la regola di rifiuto esatta e verifica che preservi la distribuzione del target (KL empirica < 0.01 rispetto al campionamento semplice del target).
- Un drafter ad albero in stile EAGLE che costruisce un albero di profondità K con ramificazione top-p.
- Un costruttore di tree attention mask che produce il corretto schema causale per un verificatore.
- Un harness per il tasso di accettazione che esegue entrambi su un piccolo LM (distilla un GPT-2-small da un target GPT-2-medium).

```python
def speculative_step(p_target, q_draft, K, temperature=1.0):
    """One round of speculative decoding. Returns list of accepted tokens."""
    # 1. Draft K tokens
    draft_tokens = []
    q_dists = []
    state = draft_state_init()
    for _ in range(K):
        probs = softmax(q_draft(state) / temperature)
        t = np.random.choice(len(probs), p=probs)
        draft_tokens.append(t)
        q_dists.append(probs)
        state = draft_step(state, t)

    # 2. Target computes p at every drafted position + 1 extra
    p_probs_all = target_forward_batched(p_target, draft_tokens, temperature)

    # 3. Accept/reject left-to-right
    accepted = []
    for k, tok in enumerate(draft_tokens):
        r = np.random.uniform()
        if r < p_probs_all[k][tok] / q_dists[k][tok]:
            accepted.append(tok)
        else:
            residual = np.maximum(p_probs_all[k] - q_dists[k], 0)
            residual /= residual.sum()
            accepted.append(np.random.choice(len(residual), p=residual))
            return accepted
    # 4. All K accepted → sample bonus token from target
    accepted.append(np.random.choice(len(p_probs_all[-1]), p=p_probs_all[-1]))
    return accepted
```

## Usalo

- **vLLM** e **SGLang** offrono la speculative decoding come funzionalità di prima classe. In vLLM, passa a `--speculative-config` un oggetto JSON con `method`, `model` e `num_speculative_tokens`; EAGLE-3 è `"method": "eagle3"`.
- **NVIDIA TensorRT-LLM** supporta nativamente gli alberi Medusa ed EAGLE.
- **Modelli draft di riferimento**: `Qwen/Qwen3-0.6B` (fa da draft per Qwen3-32B), `meta-llama/Llama-3.2-1B-Instruct` (fa da draft per Llama 3.x 70B).
- **Head Medusa** (Cai et al. 2024, "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads"): invece di un modello draft, aggiungi al target stesso K head di previsione parallele. Più semplice da distribuire, accettazione leggermente inferiore a EAGLE.

## Mettilo in produzione

Questa lezione produce `outputs/skill-speculative-tuning.md`: una skill che profila il carico di lavoro di un modello target e sceglie: modello draft, K (lunghezza del draft), larghezza dell'albero, temperatura e quando tornare alla decodifica semplice.

## Esercizi

1. Implementa la regola di rifiuto esatta e verificala empiricamente. Esegui 10K campioni tramite `speculative_decode` e tramite campionamento semplice del target; calcola la distanza TV tra le due distribuzioni di output. Dovrebbe essere < 0.01.

2. Calcola la formula dello speedup. Dati `α` e `K` fissi, traccia i token attesi per forward del target. Trova il $K$ ottimale per $\alpha \in \lbrace 0.5, 0.7, 0.9 \rbrace$.

3. Addestra un piccolo draft. Prendi un target GPT-2 da 124M e distilla un draft GPT-2 da 30M su 100M token con loss KL. Misura `α` su testo di test. Atteso: 0.6-0.7.

4. Implementa il tree drafting in stile EAGLE. Invece di una catena, fai produrre al draft i primi 3 rami a ogni profondità. Costruisci la tree attention mask. Verifica che il target accetti il ramo corretto più lungo.

5. Misura le modalità di fallimento. Esegui la speculative decoding a temperature=1.5 (alta stocasticità). Mostra che α collassa e che l'algoritmo è più lento della decodifica semplice a causa dell'overhead del draft.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Modello target | "Il modello grande" | Il modello lento e di alta qualità da cui vuoi i campioni (distribuzione p) |
| Modello draft | "Lo speculatore" | Il predittore piccolo e veloce (distribuzione q); da 5 a 30x più piccolo |
| K / lunghezza del draft | "Look-ahead" | Numero di token speculati per passaggio di verifica |
| α / tasso di accettazione | "Hit rate" | Probabilità per token che la proposta del draft venga accettata |
| Regola di rifiuto esatta | "Il test di accettazione" | Confronto r < p/q che preserva la distribuzione del target |
| Distribuzione residua | "p-q corretta" | (p - q)+ / ||(p - q)+||_1, la distribuzione da cui campionare in caso di rifiuto |
| Tree drafting | "Speculazione ramificata" | Il draft produce un albero di candidati, verificato in un solo passaggio con una maschera di attenzione strutturata ad albero |
| Tree attention mask | "Maschera topologica" | Maschera causale che codifica la topologia dell'albero, così ogni nodo presta attenzione solo ai propri antenati |
| Head Medusa | "Head parallele" | K head di previsione extra sul target stesso; nessun modello draft separato |
| Riuso delle feature di EAGLE | "Draft sugli stati nascosti" | L'input del draft è l'ultimo stato nascosto del target, non i token grezzi, il che rimpicciolisce il draft |
| Loss di simulazione al test-time | "Addestramento di EAGLE-3" | Addestra il draft su output che corrispondono alla distribuzione al test-time del target, non al teacher forcing |

## Letture consigliate

- [Leviathan, Kalai, Matias, 2023 — "Fast Inference from Transformers via Speculative Decoding"](https://arxiv.org/abs/2211.17192) — la regola di rifiuto esatta e l'analisi teorica dello speedup
- [Chen, Borgeaud, Irving et al., 2023 — "Accelerating Large Language Model Decoding with Speculative Sampling"](https://arxiv.org/abs/2302.01318) — il paper concorrente sullo speculative sampling di DeepMind
- [Cai, Li, Geng, Wang, Wang, Zhu, Dao, 2024 — "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads"](https://arxiv.org/abs/2401.10774) — l'alternativa a head parallele al modello draft
- [Li, Wei, Zhang, Zhang, 2024 — "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty"](https://arxiv.org/abs/2401.15077) — riuso delle feature e tree drafting
- [Li et al., 2024 — "EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees"](https://arxiv.org/abs/2406.16858) — topologia dell'albero dinamica
- [Li et al., 2025 — "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test"](https://arxiv.org/abs/2503.01840) — allineamento tra addestramento e test-time
- [Fu, Haotian, Peng et al., 2024 — "Break the Sequential Dependency of LLM Inference Using Lookahead Decoding"](https://arxiv.org/abs/2402.02057) — decodifica Jacobi/lookahead, un'alternativa senza speculatore
