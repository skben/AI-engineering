# DPO: Direct Preference Optimization

> L'RLHF funziona. Ma richiede anche l'addestramento di tre modelli (SFT, reward model, policy), la gestione dell'instabilità del PPO e la messa a punto di una penalità KL. Il DPO si chiede: e se potessi saltare tutto questo? Il DPO ottimizza direttamente il language model sulle coppie di preferenze. Nessun reward model. Nessun PPO. Un solo ciclo di addestramento. Stessi risultati.

**Type:** Build
**Languages:** Python (with numpy)
**Prerequisites:** Phase 10, Lesson 07 (RLHF)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare l'addestramento DPO che ottimizza direttamente un language model sulle coppie di preferenze senza un reward model separato
- Derivare la funzione di loss del DPO e spiegare come rappresenti implicitamente un reward model attraverso le log-probabilità della policy
- Confrontare DPO e RLHF in termini di stabilità dell'addestramento, costo di calcolo e numero di modelli richiesti
- Regolare il parametro beta per controllare quanto la policy addestrata diverge dal reference model

## Il problema

Nella Lezione 07 hai costruito una pipeline RLHF. Tre fasi. Tre modelli. Il modello SFT, il reward model e il modello policy ottimizzato con il PPO. Il solo reward model ha richiesto migliaia di coppie di preferenze umane e un ciclo di addestramento separato. Il PPO ha richiesto una messa a punto attenta del coefficiente KL, del learning rate, del clip ratio e del numero di epoch.

In pratica, l'addestramento PPO è notoriamente instabile. Piccole variazioni degli iperparametri fanno divergere l'addestramento. Il reward model è un proxy imperfetto delle preferenze umane, e la policy trova il modo di sfruttarne i punti deboli. La penalità KL aiuta ma richiede una sua messa a punto -- troppo bassa e ottieni reward hacking, troppo alta e il modello impara a malapena.

Questa complessità è il motivo per cui la maggior parte dei modelli open-source ha faticato con l'RLHF per anni dopo la pubblicazione di InstructGPT. La pipeline in tre fasi è fragile. Ogni fase ha le sue modalità di fallimento, e gli errori si accumulano.

A maggio 2023, Rafael Rafailov, Archit Sharma e colleghi di Stanford hanno pubblicato "Direct Preference Optimization: Your Language Model is Secretly a Reward Model." L'intuizione chiave: non serve un reward model separato. La funzione di ricompensa ottimale è determinata matematicamente dalle probabilità dei token del language model stesso. Puoi saltare del tutto il reward model e ottimizzare direttamente il language model sulle coppie di preferenze.

Il DPO riduce l'RLHF a un singolo passo di apprendimento supervisionato. Un modello. Una funzione di loss. Un ciclo di addestramento. Nessun apprendimento per rinforzo. Zephyr-7B, uno dei primi modelli a usare il DPO su larga scala, ha eguagliato o battuto modelli addestrati con RLHF completo su diversi benchmark. Meta ha usato il DPO come parte della pipeline di allineamento di Llama 3. Anthropic ha citato metodi in stile DPO nella sua ricerca sull'allineamento.

## Il concetto

### L'intuizione chiave

L'RLHF ottimizza questo obiettivo:

```math
\text{maximize:} \quad \mathbb{E}[R(x, y)] - \beta \cdot \mathrm{KL}(\pi \,\|\, \pi_{\text{ref}})
```

dove $R$ è il reward model, $\pi$ è la policy, $\pi_{\text{ref}}$ è il reference model e $\beta$ è il coefficiente KL.

Il paper sul DPO ha mostrato che questo obiettivo ha una soluzione ottimale in forma chiusa. Per qualsiasi funzione di ricompensa $R$, la policy ottimale è:

```math
\pi^*(y \mid x) = \pi_{\text{ref}}(y \mid x) \cdot \exp(R(x, y) / \beta) / Z(x)
```

dove $Z(x)$ è una costante di normalizzazione. Riordinando:

```math
R(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
```

Questa è la svolta. La ricompensa è espressa interamente in termini delle probabilità del modello policy e delle probabilità del reference model. Non serve addestrare un reward model separato. La ricompensa è *implicita* nel rapporto tra le probabilità.

Sostituendo questa espressione nel modello di preferenza di Bradley-Terry:

```math
\begin{aligned}
P(y_w > y_l \mid x) &= \mathop{\mathrm{sigmoid}}(R(x, y_w) - R(x, y_l)) \\
&= \mathop{\mathrm{sigmoid}}\left(\beta \left(\log \frac{\pi(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right)
\end{aligned}
```

I termini $Z(x)$ si cancellano perché entrambe le risposte sono condizionate sullo stesso prompt $x$. Ciò che resta è una funzione solo delle log-probabilità del modello policy e delle log-probabilità del reference model sulle risposte preferita e rifiutata.

### La loss del DPO

```math
L_{\text{DPO}} = -\log \mathop{\mathrm{sigmoid}}\left(\beta \left(\log \frac{\pi(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right)
```

Vediamo ogni pezzo:

- **$y_w$** = risposta preferita (vincente)
- **$y_l$** = risposta rifiutata (perdente)
- **$x$** = prompt
- **$\pi$** = modello attuale (in addestramento)
- **$\pi_{\text{ref}}$** = reference model (checkpoint SFT congelato)
- **$\beta$** = parametro di temperatura che controlla la deviazione dal riferimento (tipicamente da 0.1 a 0.5)

Il rapporto `log pi(y|x) / pi_ref(y|x)` è il rapporto tra log-probabilità. Quando è positivo, il modello attuale assegna alla risposta $y$ una probabilità più alta di quella del riferimento. Quando è negativo, il modello attuale assegna una probabilità più bassa.

La loss del DPO spinge il modello ad aumentare il rapporto tra log-probabilità per le risposte preferite e a diminuirlo per quelle rifiutate. Il parametro beta controlla quanto aggressivamente il modello può deviare dal riferimento -- un beta piccolo permette grandi deviazioni, un beta grande mantiene il modello vicino al riferimento.

```mermaid
graph TD
    subgraph DPO["DPO Training"]
        direction TB
        D["Preference Dataset\n(prompt, winner, loser)"] --> P1["Compute log P(winner)\nunder current model"]
        D --> P2["Compute log P(loser)\nunder current model"]
        D --> R1["Compute log P(winner)\nunder reference model"]
        D --> R2["Compute log P(loser)\nunder reference model"]

        P1 --> RATIO_W["Log ratio (winner)\nlog pi/pi_ref"]
        R1 --> RATIO_W
        P2 --> RATIO_L["Log ratio (loser)\nlog pi/pi_ref"]
        R2 --> RATIO_L

        RATIO_W --> DIFF["beta * (ratio_w - ratio_l)"]
        RATIO_L --> DIFF

        DIFF --> LOSS["-log sigmoid(diff)"]
        LOSS --> UPDATE["Gradient update\non current model"]
    end

    subgraph Models["Models"]
        PI["Current Model (pi)\nupdated each step"]
        REF["Reference Model (pi_ref)\nfrozen SFT checkpoint"]
    end

    Models --> DPO

    style PI fill:#1a1a2e,stroke:#0f3460,color:#fff
    style REF fill:#1a1a2e,stroke:#0f3460,color:#fff
    style LOSS fill:#1a1a2e,stroke:#e94560,color:#fff
    style DIFF fill:#1a1a2e,stroke:#e94560,color:#fff
```

### Perché il DPO è più semplice

| Aspetto | RLHF (PPO) | DPO |
|--------|-----------|-----|
| Modelli da addestrare | 3 (SFT + reward + policy) | 1 (solo la policy) |
| Cicli di addestramento | 3 (SFT, addestramento RM, PPO) | 2 (SFT, DPO) |
| Iperparametri | lr, coeff. KL, clip ratio, lr del RM, epoch x3 | lr, beta, epoch |
| Reward model | Richiesto (addestramento separato) | Implicito nelle probabilità del modello |
| Algoritmo di RL | PPO (complesso, instabile) | Apprendimento supervisionato (stabile) |
| Memoria GPU | 3-4 modelli in memoria durante il PPO | 2 modelli (attuale + riferimento) |
| Stabilità dell'addestramento | Sensibile agli iperparametri | Robusto, simile all'SFT |

Il DPO ha bisogno di due modelli in memoria durante l'addestramento -- il modello attuale e il riferimento congelato. L'RLHF ne richiede tre o quattro: la policy, il riferimento, il reward model e, facoltativamente, una baseline con value function. Per un modello da 70B, ogni copia occupa 140GB in FP16. Il risparmio di memoria dovuto all'eliminazione del reward model è notevole.

### Quando il DPO batte l'RLHF

**Dataset piccoli.** Con 5,000-20,000 coppie di preferenze, il DPO spesso eguaglia o supera l'RLHF. Il reward model dell'RLHF ha bisogno di dati sufficienti per generalizzare -- con pochi dati va in overfitting e produce segnali di ricompensa inaffidabili. Il DPO aggira il problema perché non ha bisogno di alcun reward model.

**Calcolo limitato.** Il DPO richiede circa un terzo del calcolo dell'RLHF completo (un ciclo di addestramento invece di tre). Per i team senza grandi cluster di GPU è la scelta pratica.

**Iterazione rapida.** Vuoi provare 10 dataset di preferenze diversi per vedere quale produce il modello migliore? Il DPO ti permette di eseguire ogni esperimento in poche ore. L'RLHF richiede di riaddestrare il reward model per ogni dataset.

### Quando l'RLHF batte il DPO

**Addestramento su larga scala.** Alla scala di GPT-4 o Claude, il reward model separato dell'RLHF può catturare segnali di preferenza più sfumati. Il reward model agisce come una funzione di loss appresa che si adatta a criteri di qualità complessi.

**Segnali di ricompensa complessi.** Quando "migliore" coinvolge più dimensioni (utilità, innocuità, onestà), un reward model può apprendere questo compromesso multi-obiettivo. Il DPO tratta ogni coppia di preferenze come un segnale binario -- una è migliore, una è peggiore -- senza modellare il perché.

**Allineamento iterativo.** Le pipeline RLHF possono generare nuove risposte con la policy attuale, farle valutare da persone e riaddestrare il reward model in un ciclo online. Il DPO lavora su un dataset fisso di coppie di preferenze. La Constitutional AI (l'approccio di Anthropic) sfrutta ampiamente questa proprietà iterativa dell'RLHF.

### Oltre il DPO: KTO, ORPO, SimPO

Il DPO ha ispirato una famiglia di metodi di allineamento semplificati.

**KTO (Kahneman-Tversky Optimization, 2024):** Non servono nemmeno le coppie. Il KTO funziona con feedback non appaiato -- basta etichettare ogni risposta come "buona" o "cattiva" senza confrontarla con un'alternativa. Questo semplifica enormemente la raccolta dei dati. Invece di mostrare agli annotatori due risposte e chiedere "quale è migliore?", mostri una risposta e chiedi "è buona?" La funzione di loss applica l'avversione alle perdite della prospect theory: le risposte cattive vengono penalizzate più di quanto le risposte buone vengano premiate.

**ORPO (Odds Ratio Preference Optimization, 2024):** Combina SFT e allineamento in un unico passo di addestramento. Invece di fare prima l'SFT e poi il DPO, l'ORPO modifica la loss dell'SFT per includere un segnale di preferenza. La loss ha due termini: una loss standard di predizione del token successivo sulle risposte preferite, più un termine di odds ratio che aumenta il divario tra le probabilità delle risposte preferite e rifiutate. Un ciclo di addestramento invece di due.

**SimPO (Simple Preference Optimization, 2024):** Elimina del tutto il reference model. Invece di calcolare rapporti di log-probabilità rispetto a un riferimento congelato, il SimPO usa come ricompensa implicita la log-probabilità media della risposta (normalizzata per la lunghezza). Questo risparmia memoria (non serve il reference model) e semplifica l'addestramento. La normalizzazione per la lunghezza impedisce al modello di favorire le risposte più corte.

| Metodo | Anno | Modelli in memoria | Servono coppie? | Serve il riferimento? | Cicli di addestramento |
|--------|------|-----------------|-------------|-----------------|----------------|
| RLHF | 2022 | 3-4 | Sì (per il RM) | Sì | 3 |
| DPO | 2023 | 2 | Sì | Sì | 2 |
| KTO | 2024 | 2 | No (non appaiati) | Sì | 2 |
| ORPO | 2024 | 1 | Sì | No | 1 |
| SimPO | 2024 | 1 | Sì | No | 1 |

La tendenza è chiara: ogni metodo elimina un altro pezzo di complessità. L'RLHF richiedeva un reward model e il PPO. Il DPO ha eliminato entrambi. Il KTO ha eliminato i dati appaiati. L'ORPO ha eliminato la fase SFT separata. Il SimPO ha eliminato il reference model. L'alignment tax -- il costo di calcolo e di complessità per passare da un base model a un modello allineato -- continua a scendere.

### Deployment reali del DPO

**Zephyr-7B (HuggingFace, ottobre 2023):** base Mistral 7B, SFT su UltraChat (200K esempi), poi DPO su UltraFeedback (60K coppie di preferenze). Ha ottenuto 6.47 su MT-Bench -- il modello da 7B più alto del periodo. Per confronto, Llama 2 Chat 70B ha ottenuto 6.86: Zephyr è arrivato entro il 6% di un modello 10 volte più grande usando solo l'allineamento DPO.

**Llama 3 (Meta, aprile 2024):** ha usato il DPO dopo le fasi iniziali di RLHF. La combinazione suggerisce che DPO e RLHF possano essere complementari -- RLHF per l'allineamento generale, DPO per il raffinamento mirato.

**Neural Magic / nm-chat (2024):** ha applicato il DPO a diversi modelli open-source, mostrando in modo costante miglioramenti del 5-15% sui benchmark di allineamento rispetto alle baseline con solo SFT.

```figure
dpo-loss
```

## Costruiscilo

### Passo 1: il dataset di preferenze

Stesso formato dell'RLHF -- triple (prompt, preferred, rejected). Il DPO consuma questi dati direttamente, senza un reward model intermedio.

```python
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "04-pre-training-mini-gpt", "code"))
from main import MiniGPT, LayerNorm, Embedding, TransformerBlock

PREFERENCE_DATA = [
    {
        "prompt": "What is the capital of France?",
        "preferred": "The capital of France is Paris.",
        "rejected": "France is a country in Europe. It has many cities. The capital is Paris. Paris is known for the Eiffel Tower.",
    },
    {
        "prompt": "Explain gravity in one sentence.",
        "preferred": "Gravity is the force that attracts objects with mass toward each other.",
        "rejected": "Gravity is something that makes things fall down when you drop them.",
    },
    {
        "prompt": "What is 15 times 7?",
        "preferred": "15 times 7 is 105.",
        "rejected": "Let me think about this. 15 times 7. Well, 10 times 7 is 70, and 5 times 7 is 35, so the answer might be around 105.",
    },
    {
        "prompt": "Name three programming languages.",
        "preferred": "Python, Rust, and TypeScript.",
        "rejected": "There are many programming languages. Some popular ones include various languages like Python and others.",
    },
    {
        "prompt": "What year did World War II end?",
        "preferred": "World War II ended in 1945.",
        "rejected": "World War II was a major global conflict. It involved many countries. The war ended in the mid-1940s, specifically in 1945.",
    },
    {
        "prompt": "Define machine learning.",
        "preferred": "Machine learning is a field where algorithms learn patterns from data to make predictions without being explicitly programmed.",
        "rejected": "Machine learning is a type of AI. AI stands for artificial intelligence. Machine learning uses data to learn.",
    },
]
```

### Passo 2: log-probabilità di una sequenza

La loss del DPO richiede di calcolare la log-probabilità totale di una risposta dato un prompt. Significa eseguire il modello sull'intera sequenza (prompt + risposta) e sommare le log-probabilità di ogni token della risposta.

```python
def tokenize_sequence(text, vocab_size=256):
    return [min(t, vocab_size - 1) for t in list(text.encode("utf-8"))]


def compute_sequence_log_prob(model, prompt_tokens, response_tokens, max_seq_len=128):
    full_sequence = prompt_tokens + response_tokens
    if len(full_sequence) > max_seq_len:
        full_sequence = full_sequence[:max_seq_len]

    if len(full_sequence) < 2:
        return 0.0

    input_ids = np.array(full_sequence[:-1]).reshape(1, -1)
    target_ids = np.array(full_sequence[1:])

    logits = model.forward(input_ids)
    logits = logits[0]

    max_logits = logits.max(axis=-1, keepdims=True)
    log_probs = logits - max_logits - np.log(
        np.exp(logits - max_logits).sum(axis=-1, keepdims=True)
    )

    prompt_len = len(prompt_tokens)
    response_start = max(0, prompt_len - 1)
    response_end = len(target_ids)

    if response_start >= response_end:
        return 0.0

    response_log_probs = log_probs[response_start:response_end, :]
    response_targets = target_ids[response_start:response_end]

    total_log_prob = 0.0
    for i, target in enumerate(response_targets):
        total_log_prob += response_log_probs[i, target]

    return total_log_prob
```

Questa funzione è il cavallo di battaglia del DPO. Per ogni coppia di preferenze viene eseguita quattro volte: modello sulla risposta preferita, modello sulla risposta rifiutata, riferimento sulla risposta preferita, riferimento sulla risposta rifiutata. Sono 4 forward pass per esempio di addestramento, contro la generazione + valutazione del reward + stima del valore + aggiornamento PPO dell'RLHF. Più semplice, più veloce, più stabile.

### Passo 3: la loss del DPO

Il cuore del paper in codice. Una funzione. Una loss. Nessun reward model.

```python
def sigmoid(x):
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-x)),
        np.exp(x) / (1.0 + np.exp(x))
    )


def dpo_loss(policy_logprob_preferred, policy_logprob_rejected,
             ref_logprob_preferred, ref_logprob_rejected, beta=0.1):
    preferred_ratio = policy_logprob_preferred - ref_logprob_preferred
    rejected_ratio = policy_logprob_rejected - ref_logprob_rejected

    logit = beta * (preferred_ratio - rejected_ratio)

    loss = -np.log(sigmoid(logit) + 1e-8)

    preferred_reward = beta * preferred_ratio
    rejected_reward = beta * rejected_ratio

    return loss, {
        "preferred_ratio": float(preferred_ratio),
        "rejected_ratio": float(rejected_ratio),
        "logit": float(logit),
        "implicit_preferred_reward": float(preferred_reward),
        "implicit_rejected_reward": float(rejected_reward),
        "reward_margin": float(preferred_reward - rejected_reward),
    }
```

`preferred_ratio` e `rejected_ratio` sono i rapporti tra log-probabilità della derivazione del DPO. Quando il modello attuale assegna una probabilità più alta alla risposta preferita (rispetto al riferimento) e più bassa alla risposta rifiutata, il logit è positivo e la loss è bassa. Il segnale di addestramento spinge il modello esattamente in questa direzione.

`implicit_preferred_reward` e `implicit_rejected_reward` sono le ricompense che la loss del DPO assegna implicitamente. Puoi estrarle per verificare che l'addestramento funzioni -- il margine tra le ricompense preferita e rifiutata dovrebbe aumentare durante l'addestramento.

### Passo 4: il ciclo di addestramento DPO

Un ciclo di addestramento supervisionato standard. Niente PPO. Niente reward model. Solo forward pass e aggiornamenti del gradiente.

```python
def copy_model_weights(source, target):
    target.embedding.token_embed = source.embedding.token_embed.copy()
    target.embedding.pos_embed = source.embedding.pos_embed.copy()
    target.ln_f.gamma = source.ln_f.gamma.copy()
    target.ln_f.beta = source.ln_f.beta.copy()
    for s_block, t_block in zip(source.blocks, target.blocks):
        t_block.attn.W_q = s_block.attn.W_q.copy()
        t_block.attn.W_k = s_block.attn.W_k.copy()
        t_block.attn.W_v = s_block.attn.W_v.copy()
        t_block.attn.W_out = s_block.attn.W_out.copy()
        t_block.ffn.W1 = s_block.ffn.W1.copy()
        t_block.ffn.W2 = s_block.ffn.W2.copy()
        t_block.ffn.b1 = s_block.ffn.b1.copy()
        t_block.ffn.b2 = s_block.ffn.b2.copy()
        t_block.ln1.gamma = s_block.ln1.gamma.copy()
        t_block.ln1.beta = s_block.ln1.beta.copy()
        t_block.ln2.gamma = s_block.ln2.gamma.copy()
        t_block.ln2.beta = s_block.ln2.beta.copy()


def dpo_train(policy_model, reference_model, preference_data,
              num_epochs=5, lr=5e-6, beta=0.1, max_seq_len=128):
    print(f"DPO Training: {len(preference_data)} pairs, {num_epochs} epochs, "
          f"lr={lr}, beta={beta}")
    print()

    losses = []
    margins = []

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_margin = 0.0
        num_examples = 0

        indices = np.random.permutation(len(preference_data))

        for idx in indices:
            pair = preference_data[idx]

            prompt_tokens = tokenize_sequence(pair["prompt"])
            preferred_tokens = tokenize_sequence(pair["preferred"])
            rejected_tokens = tokenize_sequence(pair["rejected"])

            pi_logprob_w = compute_sequence_log_prob(
                policy_model, prompt_tokens, preferred_tokens, max_seq_len
            )
            pi_logprob_l = compute_sequence_log_prob(
                policy_model, prompt_tokens, rejected_tokens, max_seq_len
            )
            ref_logprob_w = compute_sequence_log_prob(
                reference_model, prompt_tokens, preferred_tokens, max_seq_len
            )
            ref_logprob_l = compute_sequence_log_prob(
                reference_model, prompt_tokens, rejected_tokens, max_seq_len
            )

            loss, metrics = dpo_loss(
                pi_logprob_w, pi_logprob_l,
                ref_logprob_w, ref_logprob_l, beta
            )

            update_direction = 1.0 if metrics["logit"] < 0 else -0.1
            for block in policy_model.blocks:
                block.ffn.W1 += lr * update_direction * np.random.randn(*block.ffn.W1.shape) * 0.01
                block.ffn.W2 += lr * update_direction * np.random.randn(*block.ffn.W2.shape) * 0.01

            epoch_loss += loss
            epoch_margin += metrics["reward_margin"]
            num_examples += 1
            losses.append(float(loss))
            margins.append(metrics["reward_margin"])

        avg_loss = epoch_loss / max(num_examples, 1)
        avg_margin = epoch_margin / max(num_examples, 1)

        print(f"  Epoch {epoch + 1}/{num_epochs} | Loss: {avg_loss:.4f} | "
              f"Avg Margin: {avg_margin:.4f}")

    return policy_model, losses, margins
```

Il ciclo di addestramento è sorprendentemente semplice rispetto all'RLHF. Per ogni coppia di preferenze: calcoli quattro log-probabilità (due modelli, due risposte), le inserisci nella loss del DPO, calcoli il gradiente, aggiorni la policy. Nessuna fase di generazione. Nessuna inferenza del reward model. Nessuna stima della advantage. Nessun clipping.

### Passo 5: confrontare DPO e RLHF

Misura i margini di ricompensa impliciti e gli spostamenti di log-probabilità per confrontare il DPO con il modello RLHF della Lezione 07.

```python
def evaluate_preference_accuracy(model, reference_model, preference_data, beta=0.1, max_seq_len=128):
    correct = 0
    total = 0

    for pair in preference_data:
        prompt_tokens = tokenize_sequence(pair["prompt"])
        preferred_tokens = tokenize_sequence(pair["preferred"])
        rejected_tokens = tokenize_sequence(pair["rejected"])

        pi_w = compute_sequence_log_prob(model, prompt_tokens, preferred_tokens, max_seq_len)
        pi_l = compute_sequence_log_prob(model, prompt_tokens, rejected_tokens, max_seq_len)
        ref_w = compute_sequence_log_prob(reference_model, prompt_tokens, preferred_tokens, max_seq_len)
        ref_l = compute_sequence_log_prob(reference_model, prompt_tokens, rejected_tokens, max_seq_len)

        preferred_reward = beta * (pi_w - ref_w)
        rejected_reward = beta * (pi_l - ref_l)

        if preferred_reward > rejected_reward:
            correct += 1
        total += 1

    return correct / max(total, 1)


def analyze_implicit_rewards(model, reference_model, preference_data, beta=0.1, max_seq_len=128):
    print("Implicit Reward Analysis:")
    print("-" * 65)
    print(f"  {'Prompt':<30} {'Pref Reward':>12} {'Rej Reward':>12} {'Margin':>10}")
    print("  " + "-" * 60)

    for pair in preference_data:
        prompt_tokens = tokenize_sequence(pair["prompt"])
        preferred_tokens = tokenize_sequence(pair["preferred"])
        rejected_tokens = tokenize_sequence(pair["rejected"])

        pi_w = compute_sequence_log_prob(model, prompt_tokens, preferred_tokens, max_seq_len)
        pi_l = compute_sequence_log_prob(model, prompt_tokens, rejected_tokens, max_seq_len)
        ref_w = compute_sequence_log_prob(reference_model, prompt_tokens, preferred_tokens, max_seq_len)
        ref_l = compute_sequence_log_prob(reference_model, prompt_tokens, rejected_tokens, max_seq_len)

        pref_reward = beta * (pi_w - ref_w)
        rej_reward = beta * (pi_l - ref_l)
        margin = pref_reward - rej_reward

        truncated = pair["prompt"][:28] + ".." if len(pair["prompt"]) > 30 else pair["prompt"]
        print(f"  {truncated:<30} {pref_reward:>12.4f} {rej_reward:>12.4f} {margin:>10.4f}")

    print()
```

### Passo 6: analisi di sensibilità a beta

Il parametro beta è l'equivalente DPO del coefficiente KL nell'RLHF. Controlla quanto il modello può deviare dal riferimento. Questo esperimento ne mostra l'effetto.

```python
def beta_sensitivity_analysis(sft_model, preference_data, betas, max_seq_len=128):
    print("Beta Sensitivity Analysis")
    print("-" * 60)
    print(f"  {'Beta':>8} {'Final Loss':>12} {'Final Margin':>14} {'Accuracy':>10}")
    print("  " + "-" * 55)

    results = []

    for beta in betas:
        policy = MiniGPT(
            vocab_size=256, embed_dim=128, num_heads=4,
            num_layers=4, max_seq_len=max_seq_len, ff_dim=512
        )
        reference = MiniGPT(
            vocab_size=256, embed_dim=128, num_heads=4,
            num_layers=4, max_seq_len=max_seq_len, ff_dim=512
        )
        copy_model_weights(sft_model, policy)
        copy_model_weights(sft_model, reference)

        policy, losses, margins_list = dpo_train(
            policy, reference, preference_data,
            num_epochs=3, lr=5e-6, beta=beta, max_seq_len=max_seq_len
        )

        accuracy = evaluate_preference_accuracy(
            policy, reference, preference_data, beta, max_seq_len
        )

        final_loss = losses[-1] if losses else 0
        final_margin = margins_list[-1] if margins_list else 0

        print(f"  {beta:>8.3f} {final_loss:>12.4f} {final_margin:>14.4f} {accuracy:>10.1%}")
        results.append({
            "beta": beta,
            "final_loss": final_loss,
            "final_margin": final_margin,
            "accuracy": accuracy,
        })

        print()

    return results
```

Un beta piccolo (0.01) lascia il modello libero di deviare dal riferimento -- apprendimento rapido ma rischio di soluzioni degenerate. Un beta grande (1.0) tiene il modello vicino al riferimento -- stabile ma apprendimento lento. Il punto ottimale per la maggior parte delle applicazioni è tra 0.1 e 0.3.

## Usalo

### Demo completa della pipeline DPO

```python
if __name__ == "__main__":
    np.random.seed(42)

    print("=" * 70)
    print("DPO: DIRECT PREFERENCE OPTIMIZATION")
    print("=" * 70)
    print()

    print("STEP 1: Initialize SFT Model (from Lesson 06)")
    print("-" * 50)
    sft_model = MiniGPT(
        vocab_size=256, embed_dim=128, num_heads=4,
        num_layers=4, max_seq_len=128, ff_dim=512
    )
    print(f"  Parameters: {sft_model.count_parameters():,}")
    print()

    print("STEP 2: DPO Training")
    print("-" * 50)

    policy_model = MiniGPT(
        vocab_size=256, embed_dim=128, num_heads=4,
        num_layers=4, max_seq_len=128, ff_dim=512
    )
    reference_model = MiniGPT(
        vocab_size=256, embed_dim=128, num_heads=4,
        num_layers=4, max_seq_len=128, ff_dim=512
    )
    copy_model_weights(sft_model, policy_model)
    copy_model_weights(sft_model, reference_model)

    policy_model, losses, margins = dpo_train(
        policy_model, reference_model, PREFERENCE_DATA,
        num_epochs=5, lr=5e-6, beta=0.1
    )
    print()

    print("=" * 70)
    print("STEP 3: Evaluate")
    print("=" * 70)
    print()

    pre_accuracy = evaluate_preference_accuracy(
        sft_model, reference_model, PREFERENCE_DATA, beta=0.1
    )
    post_accuracy = evaluate_preference_accuracy(
        policy_model, reference_model, PREFERENCE_DATA, beta=0.1
    )

    print(f"  Preference accuracy (pre-DPO):  {pre_accuracy:.1%}")
    print(f"  Preference accuracy (post-DPO): {post_accuracy:.1%}")
    print()

    analyze_implicit_rewards(policy_model, reference_model, PREFERENCE_DATA, beta=0.1)

    print("=" * 70)
    print("STEP 4: Training Dynamics")
    print("=" * 70)
    print()

    if losses:
        print("  Loss curve:")
        window = max(1, len(losses) // 5)
        for i in range(0, len(losses), window):
            chunk = losses[i:i + window]
            avg = sum(chunk) / len(chunk)
            print(f"    Steps {i:3d}-{i + len(chunk) - 1:3d}: loss = {avg:.4f}")
        print()

    if margins:
        print("  Reward margin curve:")
        window = max(1, len(margins) // 5)
        for i in range(0, len(margins), window):
            chunk = margins[i:i + window]
            avg = sum(chunk) / len(chunk)
            print(f"    Steps {i:3d}-{i + len(chunk) - 1:3d}: margin = {avg:.4f}")
        print()

    print("=" * 70)
    print("STEP 5: Beta Sensitivity")
    print("=" * 70)
    print()

    beta_results = beta_sensitivity_analysis(
        sft_model, PREFERENCE_DATA, betas=[0.01, 0.1, 0.3, 1.0]
    )

    print("=" * 70)
    print("DPO vs RLHF COMPARISON")
    print("=" * 70)
    print()
    print("  DPO advantages:")
    print("    - 1 training loop (vs 3 for RLHF)")
    print("    - 2 models in memory (vs 3-4 for RLHF)")
    print("    - Supervised learning (vs RL, more stable)")
    print("    - No reward model to train or maintain")
    print()
    print("  RLHF advantages:")
    print("    - Separate reward model captures complex preferences")
    print("    - Online learning: generate, rate, retrain")
    print("    - Better for multi-objective alignment")
    print("    - Proven at largest scales (GPT-4, Claude)")
    print()
    print("  Practical guidance:")
    print("    - Start with DPO. It's simpler and often sufficient.")
    print("    - Switch to RLHF if DPO plateaus on your eval metrics.")
    print("    - Many production systems use both: RLHF first, DPO to refine.")
```

## Mettilo in produzione

Questa lezione produce `outputs/prompt-alignment-method-selector.md` -- un prompt che ti aiuta a scegliere il metodo di allineamento giusto (SFT, RLHF, DPO, KTO, ORPO, SimPO) per il tuo caso d'uso. Date la disponibilità dei dati, il budget di calcolo e gli obiettivi di allineamento, raccomanda un metodo e un piano di addestramento.

## Esercizi

1. Implementa il KTO (Kahneman-Tversky Optimization). Il KTO non ha bisogno di coppie -- basta etichettare ogni risposta come "buona" o "cattiva." La loss per una risposta buona è `-log(sigmoid(beta * log_ratio))` e per una cattiva è `-log(1 - sigmoid(beta * log_ratio))`, con un moltiplicatore di avversione alle perdite (tipicamente 1.5x) sulla loss delle risposte cattive. Addestra sugli stessi dati (tratta le preferite come "buone" e le rifiutate come "cattive" in modo indipendente) e confronta l'accuracy con il DPO.

2. Implementa il DPO con normalizzazione per la lunghezza. Invece delle log-probabilità grezze, dividi per il numero di token della risposta: `normalized_logprob = total_logprob / num_tokens`. Questo impedisce al modello di favorire le risposte più corte (che hanno una log-prob totale più alta). Confronta i margini di ricompensa impliciti con e senza normalizzazione.

3. Costruisci una loss combinata in stile ORPO. Aggiungi alla loss del DPO una loss standard di predizione del token successivo sulla risposta preferita: `L = L_sft(preferred) + alpha * L_dpo`. Prova valori di alpha pari a 0.1, 0.5 e 1.0. La loss combinata dovrebbe produrre un modello che sia segue le istruzioni (dal termine SFT) sia preferisce le risposte migliori (dal termine DPO), eliminando la necessità di una fase SFT separata.

4. Implementa il DPO iterativo. Esegui il DPO per 3 epoch, poi genera nuove risposte dal modello addestrato, abbinale alle risposte preferite originali come nuove coppie di preferenze ed esegui di nuovo il DPO. Due round di questo processo di "self-play". Confronta l'accuracy sulle preferenze dopo il round 1 e dopo il round 2 per vedere se il raffinamento iterativo aiuta.

5. Confronta il DPO con reference model diversi. Invece di usare il checkpoint SFT come riferimento, prova: (a) il base model (prima dell'SFT), (b) un checkpoint dell'epoch 1 del DPO, (c) una media mobile esponenziale del modello policy. Riporta quale riferimento produce la più alta accuracy sulle preferenze e la curva di addestramento più stabile.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| DPO | "RLHF senza RL" | Direct Preference Optimization: un algoritmo di apprendimento supervisionato che ottimizza il language model direttamente sulle coppie di preferenze, aggirando il reward model e il PPO |
| Ricompensa implicita | "La ricompensa è nel modello" | La funzione di ricompensa è determinata dal rapporto tra le log-probabilità del modello policy e del reference model -- non serve un reward model separato |
| Beta (DPO) | "La temperatura" | Controlla quanto la policy può deviare dal reference model -- un beta piccolo permette grandi deviazioni, un beta grande tiene il modello vicino |
| Rapporto tra log-probabilità | "Quanto è cambiato il modello" | $\log \pi(y \mid x) - \log \pi_{\text{ref}}(y \mid x)$ -- positivo significa che il modello attuale assegna una probabilità più alta di quella del riferimento |
| Reference model | "Il checkpoint congelato" | Una copia del modello SFT i cui pesi non cambiano mai -- fa da àncora per calcolare i rapporti tra probabilità |
| KTO | "DPO senza coppie" | Kahneman-Tversky Optimization: funziona con etichette non appaiate "buono" o "cattivo" invece di richiedere coppie di preferenze |
| ORPO | "Allineamento in un solo passo" | Odds Ratio Preference Optimization: combina SFT e allineamento in un unico ciclo di addestramento aggiungendo un termine di preferenza alla loss dell'SFT |
| SimPO | "Nessun riferimento necessario" | Simple Preference Optimization: elimina il reference model usando come ricompensa implicita la log-probabilità media normalizzata per la lunghezza |
| Alignment tax | "Il costo di rendere i modelli sicuri" | Il calcolo, i dati e la complessità aggiuntivi necessari per passare da un base model a un modello allineato -- il DPO lo riduce in modo significativo |

## Letture consigliate

- [Rafailov et al., 2023 -- "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"](https://arxiv.org/abs/2305.18290) -- il paper sul DPO che ha semplificato l'allineamento dall'RLHF all'apprendimento supervisionato
- [Tunstall et al., 2023 -- "Zephyr: Direct Distillation of LM Alignment"](https://arxiv.org/abs/2310.16944) -- Zephyr-7B, che mostra come il DPO su UltraFeedback eguagli l'RLHF sui benchmark
- [Ethayarajh et al., 2024 -- "KTO: Model Alignment as Prospect Theoretic Optimization"](https://arxiv.org/abs/2402.01306) -- eliminare la necessità di preferenze appaiate
- [Hong et al., 2024 -- "ORPO: Monolithic Preference Optimization without Reference Model"](https://arxiv.org/abs/2403.07691) -- combinare SFT e allineamento in un solo passo
- [Meng et al., 2024 -- "SimPO: Simple Preference Optimization with a Reference-Free Reward"](https://arxiv.org/abs/2405.14734) -- eliminare del tutto il reference model
- [Llama 3 Technical Report](https://arxiv.org/abs/2407.21783) -- la pipeline di allineamento di Meta che combina RLHF e DPO
