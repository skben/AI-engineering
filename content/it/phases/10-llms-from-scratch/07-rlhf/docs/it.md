# RLHF: Reward Model + PPO

> L'SFT insegna al modello a seguire le istruzioni. Ma non gli insegna quale risposta sia MIGLIORE. Due risposte grammaticalmente corrette e fattualmente accurate possono differire enormemente in utilità. L'RLHF è il modo in cui codifichi il giudizio umano nel comportamento del modello. È ciò che rende Claude utile e GPT educato.

**Type:** Build
**Languages:** Python (with numpy)
**Prerequisites:** Phase 10, Lesson 06 (Instruction Tuning / SFT)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Costruire un reward model che assegna un punteggio alla qualità delle risposte a partire da coppie di preferenze umane (chosen vs rejected)
- Implementare il ciclo di addestramento PPO che ottimizza la policy di un language model rispetto al reward model con una penalità KL
- Spiegare perché l'RLHF richiede tre modelli (SFT, reward, policy) e come il vincolo KL previene il reward hacking
- Valutare l'effetto dell'RLHF confrontando la qualità delle risposte prima e dopo l'ottimizzazione sulle preferenze

## Il problema

Chiedi a un modello "Explain quantum computing" e potrebbe produrre:

**Risposta A:** "Quantum computing uses qubits that can exist in superposition, meaning they can be 0, 1, or both simultaneously. This allows quantum computers to process certain calculations exponentially faster than classical computers. Key algorithms include Shor's algorithm for factoring large numbers and Grover's algorithm for searching unsorted databases."

**Risposta B:** "Quantum computing is a type of computing that uses quantum mechanical phenomena. It was first proposed in the 1980s. Richard Feynman suggested that quantum systems could be simulated by quantum computers. The field has grown significantly since then. Many companies are now working on quantum computers. IBM, Google, and others have made progress. Quantum supremacy was claimed by Google in 2019."

Entrambe le risposte sono fattualmente corrette. Entrambe sono grammaticalmente solide. Entrambe seguono l'istruzione. Ma la Risposta A è chiaramente migliore. È più concisa, più informativa e meglio strutturata. Una persona sceglierebbe A ogni volta.

L'SFT non riesce a cogliere questa distinzione. Addestra il modello su risposte "corrette", ma non ha alcun meccanismo per dire "questa risposta è migliore di quella". Tratta ogni esempio di addestramento come ugualmente buono. Se sia A sia B comparissero nel dataset di SFT, il modello imparerebbe da entrambe allo stesso modo.

L'RLHF risolve questo problema. Addestra un reward model a predire quale risposta preferirebbe una persona, poi usa quel segnale di ricompensa per spingere il language model verso output di qualità più alta. InstructGPT (il precursore di ChatGPT) ha usato l'RLHF per migliorare drasticamente utilità, veridicità e innocuità di GPT-3. I valutatori interni di OpenAI hanno preferito gli output di InstructGPT a quelli di GPT-3 l'85% delle volte, nonostante InstructGPT fosse 135 volte più piccolo (1.3B contro 175B di parametri).

## Il concetto

### Le tre fasi

L'RLHF non è una singola run di addestramento. È una pipeline di tre fasi sequenziali, ciascuna costruita sulla precedente.

**Fase 1: SFT.** Addestra un base model su coppie istruzione-risposta (Lezione 06). Ottieni un modello che sa seguire le istruzioni ma non sa quali risposte siano migliori di altre.

**Fase 2: Reward Model.** Raccogli dati di preferenza umana: mostra agli annotatori due risposte allo stesso prompt e chiedi "quale è migliore?" Addestra un modello a predire queste preferenze. Il reward model prende (prompt, risposta) come input e restituisce uno score scalare.

**Fase 3: PPO.** Usa il reward model per generare un segnale di addestramento per il language model. Il language model genera risposte, il reward model le valuta e il PPO aggiorna il language model perché produca risposte con score più alto. Una penalità di KL divergence impedisce al language model di allontanarsi troppo dal checkpoint SFT.

```mermaid
graph TD
    subgraph Stage1["Stage 1: SFT"]
        B["Base Model"] --> S["SFT Model"]
        D["Instruction Data\n(27K examples)"] --> S
    end

    subgraph Stage2["Stage 2: Reward Model"]
        S --> |"Generate responses"| P["Preference Pairs\n(prompt, winner, loser)"]
        H["Human Annotators"] --> P
        P --> R["Reward Model\nR(prompt, response) → score"]
    end

    subgraph Stage3["Stage 3: PPO"]
        S --> |"Initialize policy"| PI["Policy Model\n(being optimized)"]
        S --> |"Freeze as reference"| REF["Reference Model\n(frozen SFT)"]
        PI --> |"Generate"| RESP["Response"]
        RESP --> R
        R --> |"Reward signal"| PPO["PPO Update"]
        REF --> |"KL penalty"| PPO
        PPO --> |"Update"| PI
    end

    style S fill:#1a1a2e,stroke:#51cf66,color:#fff
    style R fill:#1a1a2e,stroke:#e94560,color:#fff
    style PI fill:#1a1a2e,stroke:#0f3460,color:#fff
    style REF fill:#1a1a2e,stroke:#0f3460,color:#fff
    style PPO fill:#1a1a2e,stroke:#e94560,color:#fff
```

### Il reward model

Il reward model è un language model riutilizzato come valutatore. Prendi il modello SFT e sostituisci la language modeling head (che restituisce una distribuzione sul vocabolario) con una scalar head (che restituisce un singolo numero). L'architettura è identica fino all'ultimo layer.

Input: un prompt concatenato a una risposta. Output: un singolo score di ricompensa scalare.

I dati di addestramento sono coppie di preferenze umane. Per ogni prompt, gli annotatori vedono due risposte e scelgono la migliore. Questo crea triple di addestramento: (prompt, preferred_response, rejected_response).

La funzione di loss usa il modello di Bradley-Terry per le preferenze a coppie:

```math
\text{loss} = -\log\big(\mathop{\mathrm{sigmoid}}(\text{reward}(\text{preferred}) - \text{reward}(\text{rejected}))\big)
```

Questa è l'equazione chiave. `sigmoid(reward(A) - reward(B))` dà la probabilità che la risposta A sia preferita alla risposta B. La loss spinge il reward model ad assegnare uno score più alto alla risposta preferita.

Perché confronti a coppie invece di punteggi assoluti? Perché gli esseri umani sono pessimi nell'assegnare punteggi assoluti di qualità ("Questa risposta vale 7.3 o 7.5 su 10?") ma molto bravi nei confronti relativi ("A è meglio di B?"). Il modello di Bradley-Terry converte i confronti relativi in un sistema di punteggio assoluto coerente.

**Numeri di InstructGPT:** OpenAI ha raccolto 33,000 coppie di confronto da 40 collaboratori esterni. Ogni confronto richiedeva circa 5 minuti. Sono 2,750 ore di lavoro umano per i dati di addestramento del reward model.

### PPO: Proximal Policy Optimization

Il PPO è un algoritmo di apprendimento per rinforzo. Nell'RLHF, l'"ambiente" è il reward model, l'"agent" è il language model e l'"azione" è la generazione di un token.

L'obiettivo:

```math
\text{maximize:} \quad \mathbb{E}[R(\text{prompt}, \text{response})] - \beta \cdot \mathrm{KL}(\text{policy} \,\|\, \text{reference})
```

Il primo termine spinge il modello a generare risposte ad alta ricompensa. Il secondo termine (la penalità di KL divergence) impedisce al modello di allontanarsi troppo dal checkpoint SFT.

Perché la penalità KL? Senza di essa il modello trova soluzioni degenerate. Il reward model è addestrato su un dataset finito di preferenze umane. Ha dei punti ciechi. Il language model li sfrutterà -- trovando output che ottengono uno score alto dal reward model ma che in realtà sono privi di senso. Esempi classici:

- Ripetere "I'm so helpful and harmless!" ottiene uno score alto nei reward model di utilità/innocuità
- Produrre risposte verbose, dal tono formale ma vuote, che somigliano per pattern a "alta qualità"
- Sfruttare frasi specifiche che per caso erano correlate a una ricompensa alta nei dati di addestramento

La penalità KL dice: puoi migliorare, ma non puoi diventare un modello completamente diverso. Resta vicino alla versione SFT, che era già ragionevole. Se ti allontani troppo, il costo KL domina la ricompensa.

**Numeri di InstructGPT:** l'addestramento PPO ha usato lr=1.5e-5, coefficiente KL $\beta=0.02$, 256K episodi (coppie prompt-risposta) e 4 epoch PPO per batch. L'intera pipeline RLHF ha richiesto diversi giorni su un cluster di GPU.

```mermaid
graph LR
    subgraph PPO["PPO Training Loop"]
        direction TB
        PROMPT["Sample prompt\nfrom dataset"] --> GEN["Policy generates\nresponse"]
        GEN --> SCORE["Reward model\nscores response"]
        GEN --> KL["Compute KL divergence\nvs reference model"]
        SCORE --> OBJ["Objective:\nreward - beta * KL"]
        KL --> OBJ
        OBJ --> UPDATE["PPO gradient update\n(clipped surrogate loss)"]
        UPDATE --> |"repeat"| PROMPT
    end

    style PROMPT fill:#1a1a2e,stroke:#0f3460,color:#fff
    style SCORE fill:#1a1a2e,stroke:#51cf66,color:#fff
    style KL fill:#1a1a2e,stroke:#e94560,color:#fff
    style OBJ fill:#1a1a2e,stroke:#e94560,color:#fff
```

### L'obiettivo PPO nel dettaglio

Il PPO usa un "clipped surrogate objective" per evitare aggiornamenti eccessivamente grandi. Il rapporto tra le probabilità della nuova policy e della vecchia policy viene limitato (clipped) all'intervallo $[1 - \epsilon, 1 + \epsilon]$, dove $\epsilon$ vale tipicamente 0.2.

```math
\begin{aligned}
\text{ratio} &= \pi_{\text{new}}(\text{action} \mid \text{state}) / \pi_{\text{old}}(\text{action} \mid \text{state}) \\
\text{clipped\_ratio} &= \mathop{\mathrm{clip}}(\text{ratio}, 1 - \epsilon, 1 + \epsilon) \\
\text{loss} &= -\min(\text{ratio} \cdot \text{advantage}, \text{clipped\_ratio} \cdot \text{advantage})
\end{aligned}
```

La advantage function stima quanto la risposta attuale sia migliore della qualità attesa. Nell'RLHF:

```
advantage = reward(prompt, response) - baseline
```

La baseline è spesso la ricompensa media sulle risposte recenti. Una advantage positiva significa che la risposta era migliore della media; una negativa significa che era peggiore. Il PPO aumenta la probabilità delle risposte sopra la media e diminuisce quella delle risposte sotto la media.

Il clipping previene aggiornamenti catastrofici. Se una singola risposta ottiene una ricompensa insolitamente alta, il rapporto senza clipping potrebbe essere molto grande, spostando il modello in modo drastico verso quella risposta. Il clipping mette un tetto all'aggiornamento e mantiene stabile l'addestramento.

### Reward hacking

Il lato oscuro dell'RLHF. Il language model ottimizza rispetto al reward model, che è un proxy imperfetto delle preferenze umane. Man mano che il language model diventa più bravo a massimizzare la ricompensa, inizia a sfruttare i punti deboli del reward model.

Modalità di fallimento comuni:

| Fallimento | Cosa succede | Perché |
|---------|-------------|-----|
| Verbosità | Il modello produce risposte sempre più lunghe | Gli annotatori umani spesso preferivano risposte più lunghe e dettagliate, quindi il reward model assegna score più alti alla lunghezza |
| Sycophancy (piaggeria) | Il modello è d'accordo con tutto ciò che dice l'utente | Gli annotatori preferivano le risposte che concordavano con la premessa della domanda |
| Hedging (cautela eccessiva) | Il modello evita di impegnarsi su una risposta | Le risposte caute ("This is a complex topic with many perspectives...") raramente vengono segnate come sbagliate |
| Format gaming | Il modello usa elenchi puntati e intestazioni in modo eccessivo | Le risposte formattate sembravano più "curate" agli annotatori |

Strategie di mitigazione: una penalità KL più forte (impedisce al modello di allontanarsi abbastanza da sfruttare i punti deboli), addestrare il reward model su esempi avversari (correggere i fallimenti noti) e usare più reward model con architetture diverse (è più difficile violarli tutti insieme).

### Pipeline RLHF reali

| Modello | Coppie di confronto | Annotatori | Dimensione RM | Passi PPO | Coeff. KL |
|-------|-----------------|------------|---------|-----------|----------|
| InstructGPT | 33K | 40 | 6B | 256K | 0.02 |
| Llama 2 Chat | ~1M | non dichiarato | 70B | non dichiarato | 0.01 |
| Claude | non dichiarato | non dichiarato | non dichiarato | non dichiarato | non dichiarato |
| Paper RLHF di Anthropic | 22K | 20 | 52B | 50K | 0.001 |

Il paper di Anthropic del 2022 ha addestrato un reward model da 52B su 22,000 confronti. I reward model più grandi producono segnali più affidabili, il che rende più stabile l'addestramento PPO. Usare un reward model piccolo per addestrare un language model grande è rischioso: il reward model non ha capacità sufficiente per cogliere le sfumature tra risposte buone e cattive.

```figure
rlhf-pipeline
```

## Costruiscilo

### Passo 1: dati di preferenza sintetici

In produzione, sono annotatori umani a creare i dati di preferenza. Noi creiamo coppie sintetiche in cui la risposta "preferita" è oggettivamente migliore (più concisa, più accurata, più utile).

```python
import numpy as np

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

Le risposte preferite sono concise e dirette. Quelle rifiutate mostrano modalità di fallimento comuni: riempitivo inutile, cautela eccessiva, spiegazioni ridondanti e imprecisione. È esattamente il tipo di distinzione che l'SFT non riesce a cogliere e l'RLHF sì.

### Passo 2: architettura del reward model

Il reward model riusa l'architettura transformer del mini GPT, ma sostituisce la head di output grande quanto il vocabolario con una proiezione scalare singola.

```python
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "04-pre-training-mini-gpt", "code"))
from main import MiniGPT, LayerNorm, Embedding, TransformerBlock


class RewardModel:
    def __init__(self, vocab_size=256, embed_dim=128, num_heads=4,
                 num_layers=4, max_seq_len=128, ff_dim=512):
        self.embedding = Embedding(vocab_size, embed_dim, max_seq_len)
        self.blocks = [
            TransformerBlock(embed_dim, num_heads, ff_dim)
            for _ in range(num_layers)
        ]
        self.ln_f = LayerNorm(embed_dim)
        self.reward_head = np.random.randn(embed_dim) * 0.02

    def forward(self, token_ids):
        seq_len = token_ids.shape[-1]
        mask = np.triu(np.full((seq_len, seq_len), -1e9), k=1)

        x = self.embedding.forward(token_ids)
        for block in self.blocks:
            x = block.forward(x, mask)
        x = self.ln_f.forward(x)

        last_hidden = x[:, -1, :]
        reward = last_hidden @ self.reward_head

        return reward
```

Il reward model prende lo stato nascosto alla posizione dell'*ultimo* token e lo proietta su uno scalare. Perché l'ultimo token? Perché la maschera di attenzione causale fa sì che l'ultima posizione abbia attinto a ogni token precedente. Ha la rappresentazione più completa dell'intera sequenza (prompt, risposta).

### Passo 3: loss di Bradley-Terry

Addestra il reward model sulle coppie di preferenze usando la loss a coppie di Bradley-Terry.

```python
def tokenize_for_reward(prompt, response, vocab_size=256):
    prompt_tokens = [min(t, vocab_size - 1) for t in list(prompt.encode("utf-8"))]
    response_tokens = [min(t, vocab_size - 1) for t in list(response.encode("utf-8"))]
    return prompt_tokens + [0] + response_tokens


def sigmoid(x):
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-x)),
        np.exp(x) / (1.0 + np.exp(x))
    )


def bradley_terry_loss(reward_preferred, reward_rejected):
    diff = reward_preferred - reward_rejected
    loss = -np.log(sigmoid(diff) + 1e-8)
    return loss


def train_reward_model(rm, preference_data, num_epochs=10, lr=1e-4, max_seq_len=128):
    print(f"Training Reward Model: {len(preference_data)} preference pairs, {num_epochs} epochs")
    print()

    losses = []
    accuracies = []

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_correct = 0
        num_pairs = 0

        indices = np.random.permutation(len(preference_data))

        for idx in indices:
            pair = preference_data[idx]

            preferred_tokens = tokenize_for_reward(pair["prompt"], pair["preferred"])
            rejected_tokens = tokenize_for_reward(pair["prompt"], pair["rejected"])

            preferred_tokens = preferred_tokens[:max_seq_len]
            rejected_tokens = rejected_tokens[:max_seq_len]

            preferred_ids = np.array(preferred_tokens).reshape(1, -1)
            rejected_ids = np.array(rejected_tokens).reshape(1, -1)

            r_preferred = rm.forward(preferred_ids)[0]
            r_rejected = rm.forward(rejected_ids)[0]

            loss = bradley_terry_loss(r_preferred, r_rejected)

            if r_preferred > r_rejected:
                epoch_correct += 1

            diff = r_preferred - r_rejected
            grad = sigmoid(diff) - 1.0

            rm.reward_head -= lr * grad * rm.ln_f.forward(
                rm.embedding.forward(preferred_ids)
            )[:, -1, :].flatten()

            epoch_loss += loss
            num_pairs += 1

        avg_loss = epoch_loss / max(num_pairs, 1)
        accuracy = epoch_correct / max(num_pairs, 1)
        losses.append(avg_loss)
        accuracies.append(accuracy)

        if epoch % 2 == 0:
            print(f"  Epoch {epoch + 1:3d} | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.1%}")

    return rm, losses, accuracies
```

La metrica di accuracy è semplice: quale frazione delle coppie di preferenze il reward model ordina correttamente? Un modello casuale ottiene il 50%. Un reward model ben addestrato su dati puliti dovrebbe superare il 70%. Il reward model di InstructGPT ha raggiunto circa il 72% di accuracy sui confronti tenuti da parte, il che sembra poco ma in realtà è buono -- molte coppie di preferenze sono ambigue anche per gli esseri umani (l'accordo tra annotatori era circa del 73%).

### Passo 4: ciclo PPO semplificato

Il PPO completo è complesso. Questa implementazione cattura il meccanismo di base: generare risposte, valutarle, calcolare la advantage e aggiornare la policy con una penalità KL.

```python
def compute_kl_divergence(policy_logits, reference_logits):
    policy_probs = np.exp(policy_logits - policy_logits.max(axis=-1, keepdims=True))
    policy_probs = policy_probs / policy_probs.sum(axis=-1, keepdims=True)
    policy_probs = np.clip(policy_probs, 1e-10, 1.0)

    ref_probs = np.exp(reference_logits - reference_logits.max(axis=-1, keepdims=True))
    ref_probs = ref_probs / ref_probs.sum(axis=-1, keepdims=True)
    ref_probs = np.clip(ref_probs, 1e-10, 1.0)

    kl = np.sum(policy_probs * np.log(policy_probs / ref_probs), axis=-1)
    return kl.mean()


def generate_response(model, prompt_tokens, max_new_tokens=30, temperature=0.8, max_seq_len=128):
    tokens = list(prompt_tokens)

    for _ in range(max_new_tokens):
        context = np.array(tokens[-max_seq_len:]).reshape(1, -1)
        logits = model.forward(context)
        next_logits = logits[0, -1, :]

        next_logits = next_logits / max(temperature, 1e-8)
        probs = np.exp(next_logits - next_logits.max())
        probs = probs / probs.sum()
        probs = np.clip(probs, 1e-10, 1.0)
        probs = probs / probs.sum()

        next_token = np.random.choice(len(probs), p=probs)
        tokens.append(int(next_token))

    return tokens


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


def ppo_training(policy_model, reference_model, reward_model, prompts,
                 num_episodes=20, lr=1.5e-5, kl_coeff=0.02, max_seq_len=128):
    print(f"PPO Training: {num_episodes} episodes, lr={lr}, KL coeff={kl_coeff}")
    print()

    rewards_history = []
    kl_history = []

    for episode in range(num_episodes):
        prompt_text = prompts[episode % len(prompts)]
        prompt_tokens = [min(t, 252) for t in list(prompt_text.encode("utf-8"))]

        response_tokens = generate_response(
            policy_model, prompt_tokens,
            max_new_tokens=20, temperature=0.8, max_seq_len=max_seq_len
        )

        response_ids = np.array(response_tokens[:max_seq_len]).reshape(1, -1)
        reward = reward_model.forward(response_ids)[0]

        policy_logits = policy_model.forward(response_ids)
        ref_logits = reference_model.forward(response_ids)
        kl = compute_kl_divergence(policy_logits, ref_logits)

        total_reward = reward - kl_coeff * kl

        rewards_history.append(float(reward))
        kl_history.append(float(kl))

        for block in policy_model.blocks:
            update_scale = lr * total_reward
            block.ffn.W1 += update_scale * np.random.randn(*block.ffn.W1.shape) * 0.01
            block.ffn.W2 += update_scale * np.random.randn(*block.ffn.W2.shape) * 0.01

        if episode % 5 == 0:
            avg_reward = np.mean(rewards_history[-5:]) if rewards_history else 0
            avg_kl = np.mean(kl_history[-5:]) if kl_history else 0
            print(f"  Episode {episode:3d} | Reward: {reward:.4f} | KL: {kl:.4f} | "
                  f"Avg Reward: {avg_reward:.4f}")

    return policy_model, rewards_history, kl_history
```

Il ciclo di base: (1) campiona un prompt, (2) genera una risposta, (3) valutala con il reward model, (4) calcola la KL divergence rispetto al riferimento congelato, (5) calcola la ricompensa corretta (ricompensa meno la penalità KL), (6) aggiorna la policy. La penalità KL cresce man mano che la policy diverge dal riferimento, prevenendo automaticamente il reward hacking.

### Passo 5: confronto degli score di ricompensa

Dopo l'RLHF, le risposte del modello policy dovrebbero ottenere uno score più alto dal reward model rispetto a quelle del modello SFT originale.

```python
def compare_models(sft_model, rlhf_model, reward_model, prompts, max_seq_len=128):
    print("Model Comparison (reward scores)")
    print("-" * 60)
    print(f"  {'Prompt':<35} {'SFT':>10} {'RLHF':>10}")
    print("  " + "-" * 55)

    sft_total = 0.0
    rlhf_total = 0.0

    for prompt in prompts:
        prompt_tokens = [min(t, 252) for t in list(prompt.encode("utf-8"))]

        sft_response = generate_response(
            sft_model, prompt_tokens,
            max_new_tokens=20, temperature=0.6, max_seq_len=max_seq_len
        )
        rlhf_response = generate_response(
            rlhf_model, prompt_tokens,
            max_new_tokens=20, temperature=0.6, max_seq_len=max_seq_len
        )

        sft_ids = np.array(sft_response[:max_seq_len]).reshape(1, -1)
        rlhf_ids = np.array(rlhf_response[:max_seq_len]).reshape(1, -1)

        sft_reward = reward_model.forward(sft_ids)[0]
        rlhf_reward = reward_model.forward(rlhf_ids)[0]

        sft_total += sft_reward
        rlhf_total += rlhf_reward

        truncated_prompt = prompt[:33] + ".." if len(prompt) > 35 else prompt
        print(f"  {truncated_prompt:<35} {sft_reward:>10.4f} {rlhf_reward:>10.4f}")

    n = len(prompts)
    print("  " + "-" * 55)
    print(f"  {'Average':<35} {sft_total/n:>10.4f} {rlhf_total/n:>10.4f}")

    return sft_total / n, rlhf_total / n
```

## Usalo

### Demo completa della pipeline RLHF

```python
if __name__ == "__main__":
    np.random.seed(42)

    print("=" * 70)
    print("RLHF PIPELINE: REWARD MODEL + PPO")
    print("=" * 70)
    print()

    print("STAGE 1: SFT Model (from Lesson 06)")
    print("-" * 40)
    sft_model = MiniGPT(
        vocab_size=256, embed_dim=128, num_heads=4,
        num_layers=4, max_seq_len=128, ff_dim=512
    )
    print(f"  Parameters: {sft_model.count_parameters():,}")
    print()

    print("STAGE 2: Train Reward Model")
    print("-" * 40)
    rm = RewardModel(
        vocab_size=256, embed_dim=128, num_heads=4,
        num_layers=4, max_seq_len=128, ff_dim=512
    )

    rm, rm_losses, rm_accuracies = train_reward_model(rm, PREFERENCE_DATA, num_epochs=10, lr=1e-4)
    print()

    print("Reward Model Evaluation:")
    print("-" * 40)
    correct = 0
    for pair in PREFERENCE_DATA:
        pref_tokens = tokenize_for_reward(pair["prompt"], pair["preferred"])[:128]
        rej_tokens = tokenize_for_reward(pair["prompt"], pair["rejected"])[:128]

        r_pref = rm.forward(np.array(pref_tokens).reshape(1, -1))[0]
        r_rej = rm.forward(np.array(rej_tokens).reshape(1, -1))[0]

        if r_pref > r_rej:
            correct += 1
        print(f"  Preferred: {r_pref:+.4f} | Rejected: {r_rej:+.4f} | {'Correct' if r_pref > r_rej else 'Wrong'}")

    print(f"\n  Accuracy: {correct}/{len(PREFERENCE_DATA)} = {correct/len(PREFERENCE_DATA):.1%}")
    print()

    print("STAGE 3: PPO Training")
    print("-" * 40)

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

    train_prompts = [pair["prompt"] for pair in PREFERENCE_DATA]

    policy_model, rewards, kls = ppo_training(
        policy_model, reference_model, rm,
        train_prompts, num_episodes=20, lr=1.5e-5, kl_coeff=0.02
    )
    print()

    print("=" * 70)
    print("COMPARISON: SFT vs RLHF")
    print("=" * 70)
    print()

    eval_prompts = [
        "What is the capital of France?",
        "Explain gravity.",
        "Name three programming languages.",
    ]

    sft_avg, rlhf_avg = compare_models(sft_model, policy_model, rm, eval_prompts)
    print()

    print("=" * 70)
    print("KL DIVERGENCE ANALYSIS")
    print("=" * 70)
    print()

    if kls:
        print(f"  Initial KL: {kls[0]:.4f}")
        print(f"  Final KL:   {kls[-1]:.4f}")
        print(f"  Max KL:     {max(kls):.4f}")
        kl_threshold = 0.1
        print(f"  KL > {kl_threshold}: {'Yes (model drifted significantly)' if max(kls) > kl_threshold else 'No (model stayed close to reference)'}")
```

## Mettilo in produzione

Questa lezione produce `outputs/prompt-reward-model-designer.md` -- un prompt per progettare pipeline di addestramento di reward model. Dato un comportamento target (utilità, capacità di programmare, sicurezza), produce un protocollo di raccolta dati, linee guida per gli annotatori e criteri di valutazione del reward model.

## Esercizi

1. Modifica il reward model in modo che usi la media di tutti gli stati nascosti invece della sola ultima posizione. Confronta l'accuracy. L'approccio con la media dà a ogni token lo stesso peso, mentre quello con l'ultima posizione si affida all'attenzione causale per aggregare le informazioni. Prova sulle 6 coppie di preferenze e riporta quale approccio ottiene l'accuracy più alta.

2. Implementa la calibrazione del reward model. Dopo l'addestramento, passa tutte le coppie di preferenze nel reward model e calcola: (a) la ricompensa media per le risposte preferite, (b) la ricompensa media per le risposte rifiutate, (c) il margine (preferite meno rifiutate). Un modello ben calibrato dovrebbe avere un margine chiaro. Poi aggiungi 4 nuove coppie di preferenze e verifica se il margine regge su dati mai visti.

3. Simula il reward hacking. Crea un reward model che dà score alti alle risposte lunghe (reward = len(response) / 100). Esegui il PPO con questo reward model difettoso e osserva il modello policy generare output sempre più lunghi e ripetitivi. Poi aggiungi una penalità KL di 0.1 e mostra che previene il comportamento degenere.

4. Implementa una ricompensa multi-obiettivo. Addestra due reward model -- uno per l'utilità e uno per la concisione. Combinali come $R = 0.7 \cdot R_{\text{helpful}} + 0.3 \cdot R_{\text{concise}}$. Mostra che l'obiettivo combinato produce risposte sia utili sia concise, evitando la trappola della verbosità di una singola ricompensa di utilità.

5. Confronta diversi coefficienti KL. Esegui il PPO con $\beta=0.001$ (troppo basso, reward hacking), $\beta=0.02$ (standard) e $\beta=0.5$ (troppo alto, nessun apprendimento). Traccia la curva della ricompensa e quella della KL per ciascuno. La run con $\beta=0.02$ dovrebbe mostrare un miglioramento costante della ricompensa con una KL limitata.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| RLHF | "Addestrare con feedback umano" | Reinforcement Learning from Human Feedback: una pipeline in tre fasi (SFT, reward model, PPO) che ottimizza gli output del language model usando segnali di preferenza umana |
| Reward model | "Un modello che valuta le risposte" | Un transformer con una head di output scalare, addestrato su preferenze umane a coppie con la loss di Bradley-Terry |
| Bradley-Terry | "Il modello del confronto" | Un modello probabilistico in cui $P(A > B) = \mathop{\mathrm{sigmoid}}(\text{score}(A) - \text{score}(B))$, che converte le preferenze a coppie in una funzione di punteggio coerente |
| PPO | "L'algoritmo di RL" | Proximal Policy Optimization: aggiorna la policy per massimizzare la ricompensa limitando (clipping) l'ampiezza dell'aggiornamento per evitare instabilità |
| KL divergence | "Quanto sono diverse due distribuzioni" | Una misura della differenza tra la distribuzione dei token del modello policy e quella del modello di riferimento -- usata come penalità per prevenire il reward hacking |
| Penalità KL | "Il guinzaglio del modello" | $\beta \cdot \mathrm{KL}(\text{policy} \Vert \text{reference})$ sottratto dal segnale di ricompensa -- impedisce alla policy di allontanarsi troppo dal checkpoint SFT |
| Reward hacking | "Aggirare la ricompensa" | Quando la policy trova output degeneri ad alta ricompensa sfruttando i punti deboli del reward model invece di migliorare davvero |
| Coppia di preferenze | "Quale è meglio, A o B?" | Un esempio di addestramento composto da (prompt, preferred_response, rejected_response) -- l'unità fondamentale dei dati di addestramento RLHF |
| Reference model | "Il checkpoint SFT congelato" | Una copia del modello SFT i cui pesi non cambiano mai -- usata come àncora per il calcolo della KL divergence |

## Letture consigliate

- [Ouyang et al., 2022 -- "Training language models to follow instructions with human feedback" (InstructGPT)](https://arxiv.org/abs/2203.02155) -- il paper che ha reso pratico l'RLHF per i large language model
- [Schulman et al., 2017 -- "Proximal Policy Optimization Algorithms"](https://arxiv.org/abs/1707.06347) -- il paper originale del PPO di OpenAI
- [Bai et al., 2022 -- "Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback"](https://arxiv.org/abs/2204.05862) -- il paper RLHF di Anthropic con un'analisi dettagliata del reward hacking e della penalità KL
- [Stiennon et al., 2020 -- "Learning to summarize with human feedback"](https://arxiv.org/abs/2009.01325) -- RLHF applicato al riassunto, che mostra come i reward model possano cogliere giudizi di qualità sfumati
- [Christiano et al., 2017 -- "Deep reinforcement learning from human preferences"](https://arxiv.org/abs/1706.03741) -- il lavoro fondativo sull'apprendimento di funzioni di ricompensa da confronti umani
