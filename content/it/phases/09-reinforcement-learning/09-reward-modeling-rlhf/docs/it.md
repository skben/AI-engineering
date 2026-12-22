# Reward Modeling e RLHF

> Gli esseri umani non sanno scrivere una funzione di ricompensa per «una buona risposta dell'assistente», ma sanno confrontare due risposte e scegliere la migliore. Si addestra un reward model su questi confronti, poi si applica l'RL al modello linguistico usando quel reward model. Christiano 2017. InstructGPT 2022. La ricetta che ha trasformato GPT-3 in ChatGPT. Nel 2026 viene per lo più sostituita da DPO, ma il modello mentale resta.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 05 (Sentiment), Phase 9 · 08 (PPO)
**Time:** ~45 minutes

## Il problema

Hai addestrato un modello linguistico con l'obiettivo di predizione del token successivo. Scrive un inglese grammaticalmente corretto. Ma mente, divaga e non sa rifiutarsi. Non puoi risolverlo con più pretraining: il testo del web è il problema, non la cura.

Vuoi una *ricompensa scalare* che dica «la risposta A è meglio della risposta B per l'istruzione X». Scrivere a mano quella funzione di ricompensa è impossibile. L'«utilità» non è un'espressione in forma chiusa sui token. Ma gli esseri umani sanno confrontare due output e indicare una preferenza. È economico da raccogliere su larga scala.

L'RLHF (Christiano et al. 2017; Ouyang et al. 2022) converte le preferenze in un reward model, poi ottimizza l'LM con PPO contro quella ricompensa. In tre passi: SFT → RM → PPO. È la ricetta con cui sono stati rilasciati ChatGPT, Claude, Gemini e ogni altro LLM allineato tra il 2023 e il 2025.

Nel 2026 il passo PPO è per lo più sostituito da DPO (Phase 10 · 08), perché costa meno ed è quasi altrettanto valido per il tuning di allineamento. Ma il *reward model* resta alla base di ogni sampler Best-of-N, di ogni pipeline di RL da ricompense verificabili e di ogni modello di ragionamento che usa un process reward model. Capisci l'RLHF e capisci l'intero stack di allineamento.

## Il concetto

![Three-stage RLHF: SFT, RM training on pairwise prefs, PPO with KL penalty](../assets/rlhf.svg)

**Fase 1: Supervised Fine-Tuning (SFT).** Parti da un modello base preaddestrato. Fai fine-tuning su dimostrazioni scritte da esseri umani del comportamento desiderato (risposte che seguono le istruzioni, risposte utili e così via). Risultato: un modello $\pi_{\text{SFT}}$ che è *orientato verso il buon comportamento* ma ha ancora uno spazio delle azioni illimitato.

**Fase 2: addestramento del Reward Model.**

- Raccogli coppie di risposte $(y_+, y_-)$ ai prompt $x$, etichettate dagli esseri umani come «y_+ è preferita a y_-».
- Addestra un reward model $R_\phi(x, y)$ ad assegnare punteggi più alti a $y_+$.
- Loss: la **logistica a coppie di Bradley-Terry**:

  $L(\phi) = -\mathbb{E}[ \log \sigma(R_\phi(x, y_+) - R_\phi(x, y_-)) ]$

  $\sigma$ è la sigmoide. La differenza di ricompensa implica un log-odds di preferenza. BT è lo standard dal 1952 (Bradley-Terry) ed è la scelta dominante nell'RLHF moderno.

- $R_\phi$ di solito viene inizializzato dal modello SFT con una testa scalare in cima. Stesso backbone transformer; un singolo layer lineare produce la ricompensa.

**Fase 3: PPO contro l'RM con penalità KL.**

- Inizializza la policy addestrabile $\pi_\theta$ da $\pi_{\text{SFT}}$. Mantieni un *riferimento* congelato $\pi_{\text{ref}} = \pi_{\text{SFT}}$.
- Ricompensa alla fine di una risposta $y$:

  $r_{\text{total}}(x, y) = R_\phi(x, y) - \beta \cdot \mathrm{KL}(\pi_\theta(\cdot \mid x) \Vert \pi_{\text{ref}}(\cdot \mid x))$

  La penalità KL impedisce a $\pi_\theta$ di allontanarsi arbitrariamente da $\pi_{\text{SFT}}$: è un *regolarizzatore*, non una trust region rigida. $\beta$ è tipicamente 0.01-0.05.
- Esegui PPO (Lezione 08) con questa ricompensa. I vantaggi sono calcolati sulla traiettoria a livello di token, ma l'RM assegna un punteggio solo alla risposta completa.

**Perché la KL?** Senza di essa, PPO trova volentieri strategie di reward hacking: l'RM è stato addestrato solo su completamenti in-distribution. Una risposta fuori distribuzione potrebbe ottenere un punteggio più alto di qualunque risposta scritta da un umano. La KL mantiene $\pi_\theta$ vicino alla varietà su cui l'RM è stato addestrato. È la manopola più importante dell'RLHF.

**Stato nel 2026:**

- **DPO** (Rafailov 2023): un'algebra in forma chiusa riduce le Fasi 2 e 3 a un'unica loss supervisionata sui dati di preferenza. Niente RM, niente PPO. Stessa qualità sui benchmark di allineamento con una frazione del calcolo. Trattato in Phase 10 · 08.
- **GRPO** (DeepSeek 2024–2025): PPO con una baseline relativa al gruppo al posto di un critic, con ricompensa da un *verificatore* (il codice gira / la risposta matematica coincide) invece che da un RM addestrato da umani. Dominante per i modelli di ragionamento. Trattato in Phase 9 · 12.
- **Process reward model (PRM):** assegnano un punteggio alle soluzioni parziali (ogni passo di ragionamento) e sono usati sia nell'RLHF sia nelle varianti di GRPO per il ragionamento.
- **Constitutional AI / RLAIF:** usano un LLM allineato per generare le preferenze al posto degli umani. Fanno scalare il budget di preferenze.

```figure
reward-model
```

## Costruiscilo

Questa lezione usa piccoli «prompt» e «risposte» sintetici rappresentati come stringhe. L'RM è uno scorer lineare su una rappresentazione bag-of-tokens. Nessun vero LLM: conta la *forma* della pipeline, non la scala. Vedi `code/main.py`.

### Passo 1: dati di preferenza sintetici

```python
PROMPTS = ["help me", "answer me", "explain this"]
GOOD_WORDS = {"clear", "specific", "kind", "thorough"}
BAD_WORDS = {"vague", "rude", "wrong", "short"}

def make_pair(rng):
    x = rng.choice(PROMPTS)
    y_good = rng.choice(list(GOOD_WORDS)) + " " + rng.choice(list(GOOD_WORDS))
    y_bad = rng.choice(list(BAD_WORDS)) + " " + rng.choice(list(BAD_WORDS))
    return (x, y_good, y_bad)
```

Nell'RLHF reale questo è sostituito da annotatori umani. La forma, `(prompt, preferred_response, rejected_response)`, è identica.

### Passo 2: reward model Bradley-Terry

Punteggio lineare: `R(x, y) = w · bag(y)`. Addestralo a minimizzare la log-loss a coppie BT:

```python
def rm_train_step(w, x, y_pos, y_neg, lr):
    r_pos = dot(w, bag(y_pos))
    r_neg = dot(w, bag(y_neg))
    p = sigmoid(r_pos - r_neg)
    for tok, cnt in bag(y_pos).items():
        w[tok] += lr * (1 - p) * cnt
    for tok, cnt in bag(y_neg).items():
        w[tok] -= lr * (1 - p) * cnt
```

Dopo qualche centinaio di aggiornamenti, `w` assegna pesi positivi ai token delle parole buone e negativi a quelli delle parole cattive.

### Passo 3: una policy in stile PPO sopra l'RM

La nostra policy giocattolo produce un singolo token da un vocabolario. Valutiamo il token con l'RM, calcoliamo $\log \pi_\theta(\text{token} \mid \text{prompt})$, aggiungiamo una penalità KL rispetto al riferimento e applichiamo il surrogato PPO con clipping.

```python
def rlhf_step(theta, ref, w, prompt, rng, eps=0.2, beta=0.1, lr=0.05):
    logits_theta = policy_logits(theta, prompt)
    probs = softmax(logits_theta)
    token = sample(probs, rng)
    logits_ref = policy_logits(ref, prompt)
    probs_ref = softmax(logits_ref)
    reward = dot(w, bag([token])) - beta * kl(probs, probs_ref)
    # ppo-style update on theta, treating reward as the return
    ...
```

### Passo 4: monitora la KL

Tieni traccia della $\mathrm{KL}(\pi_\theta \Vert \pi_{\text{ref}})$ media a ogni aggiornamento. Se supera `~5-10` (KL per risposta in nat, sommata sui token, l'unità che TRL registra) la policy si è allontanata molto da $\pi_{\text{SFT}}$: o $\beta$ è troppo basso (alzalo per riportare indietro la policy) o sta iniziando il reward hacking. È la diagnostica principale nell'RLHF reale.

### Passo 5: la ricetta di produzione con TRL

Una volta capita la pipeline giocattolo, ecco lo stesso ciclo come lo scrive chi usa una libreria vera. [TRL](https://huggingface.co/docs/trl) di Hugging Face è l'implementazione di riferimento: `RewardTrainer` per la Fase 2 e `PPOTrainer` (con una KL verso il riferimento già integrata) per la Fase 3.

```python
# Stage 2: reward model from pairwise preferences
from trl import RewardTrainer, RewardConfig
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
rm = AutoModelForSequenceClassification.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct", num_labels=1
)

# dataset rows: {"prompt", "chosen", "rejected"} — Bradley-Terry format
trainer = RewardTrainer(
    model=rm,
    tokenizer=tok,
    train_dataset=preference_data,
    args=RewardConfig(output_dir="./rm", num_train_epochs=1, learning_rate=1e-5),
)
trainer.train()
```

```python
# Stage 3: PPO against the RM with KL penalty to the SFT reference
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead

policy = AutoModelForCausalLMWithValueHead.from_pretrained("./sft-checkpoint")
ref    = AutoModelForCausalLMWithValueHead.from_pretrained("./sft-checkpoint")  # frozen

ppo = PPOTrainer(
    config=PPOConfig(learning_rate=1.41e-5, batch_size=64, init_kl_coef=0.05,
                     target_kl=6.0, adap_kl_ctrl=True),
    model=policy, ref_model=ref, tokenizer=tok,
)

for batch in dataloader:
    responses = ppo.generate(batch["query_ids"], max_new_tokens=128)
    rewards   = rm(torch.cat([batch["query_ids"], responses], dim=-1)).logits[:, 0]
    stats     = ppo.step(batch["query_ids"], responses, rewards)
    # stats includes: mean_kl, clip_frac, value_loss — the three PPO diagnostics
```

Tre cose che la libreria fa per te. `adap_kl_ctrl=True` implementa la schedule adattiva di β: se la KL osservata supera `target_kl`, β raddoppia; se è sotto la metà, β si dimezza. Il modello di riferimento è congelato per convenzione: non devi condividere per errore i parametri con `policy`. E la value head vive sullo stesso backbone della policy (`AutoModelForCausalLMWithValueHead` aggancia una testa MLP scalare), ed è per questo che TRL riporta separatamente `policy/kl` e `value/loss`.

## Insidie

- **Over-optimization / reward hacking.** L'RM è imperfetto; $\pi_\theta$ trova completamenti avversari che ottengono un punteggio alto ma sono scadenti. Sintomi: la ricompensa sale all'infinito mentre il punteggio della valutazione umana si stabilizza o cala. Rimedio: fermarsi in anticipo, alzare $\beta$, ampliare i dati di addestramento dell'RM.
- **Length hacking.** Gli RM addestrati su risposte utili spesso premiano implicitamente la lunghezza. La policy impara a gonfiare le risposte. Rimedio: ricompensa normalizzata per la lunghezza, oppure RLAIF con un RM che tenga conto della lunghezza.
- **RM troppo piccolo.** L'RM deve essere grande almeno quanto la policy. Un RM minuscolo non riesce a valutare in modo fedele gli output della policy.
- **Tuning della KL.** β troppo basso → deriva e reward hacking. β troppo alto → la policy cambia appena. Il trucco standard è un β *adattivo* che punta a una KL fissa per passo.
- **Rumore nei dati di preferenza.** Circa il 30% delle etichette umane è rumoroso o ambiguo. Calibra addestrando l'RM su dati filtrati per accordo oppure usa una temperatura su BT.
- **Problemi off-policy.** I dati PPO sono leggermente off-policy dopo la prima epoch. Monitora la clip fraction come nella Lezione 08.

## Usalo

L'RLHF nel 2026 è stratificato:

| Livello | Obiettivo | Metodo |
|-------|--------|--------|
| Seguire le istruzioni, utilità, innocuità | Allineamento | DPO (Phase 10 · 08) preferito a RLHF-PPO. |
| Correttezza del ragionamento (matematica, codice) | Capacità | GRPO con ricompensa da verificatore (Phase 9 · 12). |
| Compiti multi-step a lungo orizzonte | Agentico | PPO / GRPO con process reward model sui passi. |
| Sicurezza / comportamento di rifiuto | Sicurezza | RLHF-PPO con un RM di sicurezza separato, oppure Constitutional AI. |
| Best-of-N in inferenza | Allineamento veloce | Usa l'RM al momento della decodifica; nessun addestramento della policy. |
| Distillazione della ricompensa | Calcolo in inferenza | Addestra una piccola «reward head» sopra un LM congelato. |

L'RLHF è stato *il* metodo nel 2022–2024. Nel 2026 le pipeline di allineamento in produzione partono da DPO e usano PPO solo per i passi che richiedono molto RM o che sono critici per la sicurezza.

## Mettilo in produzione

Salva come `outputs/skill-rlhf-architect.md`:

```markdown
---
name: rlhf-architect
description: Design an RLHF / DPO / GRPO alignment pipeline for a language model, including RM, KL, and data strategy.
version: 1.0.0
phase: 9
lesson: 9
tags: [rl, rlhf, alignment, llm]
---

Given a base LM, a target behavior (alignment / reasoning / refusal / agent), and a preference or verifier budget, output:

1. Stage. SFT? RM? DPO? GRPO? With justification.
2. Preference or verifier source. Humans, AI feedback, rule-based, unit-test-pass, or reward distillation.
3. KL strategy. Fixed β, adaptive β, or DPO (implicit KL).
4. Diagnostics. Mean KL, reward stability, over-optimization guard (holdout human eval).
5. Safety gate. Red-team set, refusal rate, safety RM separate from helpfulness RM.

Refuse to ship RLHF-PPO without a KL monitor. Refuse to use an RM smaller than the target policy. Refuse length-only rewards. Flag any pipeline that does not hold back a blind human-eval set as lacking over-optimization protection.
```

## Esercizi

1. **Facile.** Addestra il reward model Bradley-Terry in `code/main.py` su 500 coppie di preferenza sintetiche. Misura l'accuratezza a coppie su 100 coppie di test. Dovrebbe superare il 90%.
2. **Medio.** Esegui il ciclo PPO-RLHF giocattolo con $\beta \in \lbrace 0.0, 0.1, 1.0 \rbrace$. Per ciascuno, traccia il punteggio RM rispetto alla KL dal riferimento nel corso degli aggiornamenti. Quali esecuzioni fanno reward hacking?
3. **Difficile.** Implementa DPO (loss di preference-likelihood in forma chiusa) sugli stessi dati di preferenza e confrontala con la pipeline RLHF-PPO per calcolo usato e punteggio RM finale ottenuto.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| RLHF | «RL di allineamento» | Pipeline a tre fasi SFT + RM + PPO (Christiano 2017, Ouyang 2022). |
| Reward Model (RM) | «La rete che dà i punteggi» | Funzione scalare appresa, adattata a preferenze a coppie tramite Bradley-Terry. |
| Bradley-Terry | «Loss logistica a coppie» | $P(y_+ \succ y_-) = \sigma(R(y_+) - R(y_-))$; l'obiettivo standard dell'RM. |
| Penalità KL | «Resta vicino al riferimento» | $\beta \cdot \mathrm{KL}(\pi_\theta \Vert \pi_{\text{ref}})$ nella ricompensa; il regolarizzatore contro il reward hacking. |
| Reward hacking | «Legge di Goodhart» | La policy sfrutta i difetti dell'RM; sintomi: ricompensa in salita, valutazione umana piatta. |
| RLAIF | «Preferenze etichettate dall'AI» | RLHF in cui le etichette vengono da un altro LM invece che dagli umani. |
| PRM | «Process Reward Model» | Valuta i passi di ragionamento parziali; usato nelle pipeline di ragionamento. |
| Constitutional AI | «Il metodo di Anthropic» | Preferenze generate dall'AI e guidate da regole esplicite. |

## Letture consigliate

- [Christiano et al. (2017). Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741) — il paper che ha dato inizio all'RLHF.
- [Ouyang et al. (2022). InstructGPT — Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) — la ricetta dietro ChatGPT.
- [Stiennon et al. (2020). Learning to summarize with human feedback](https://arxiv.org/abs/2009.01325) — un RLHF precedente, per il riassunto.
- [Rafailov et al. (2023). Direct Preference Optimization](https://arxiv.org/abs/2305.18290) — DPO; il default post-RLHF nel 2026.
- [Bai et al. (2022). Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) — RLAIF e ciclo di autocritica.
- [Anthropic RLHF paper (Bai et al. 2022). Training a Helpful and Harmless Assistant](https://arxiv.org/abs/2204.05862) — il paper HH.
- [Hugging Face TRL library](https://huggingface.co/docs/trl) — `RewardTrainer` e `PPOTrainer` di livello produzione. Leggi il sorgente dei trainer per i dettagli su KL adattiva e value head.
- [Hugging Face — Illustrating Reinforcement Learning from Human Feedback](https://huggingface.co/blog/rlhf) di Lambert, Castricato, von Werra, Havrilla — la guida di riferimento alla pipeline a tre fasi, con diagrammi.
- [von Werra et al. (2020). TRL: Transformer Reinforcement Learning](https://github.com/huggingface/trl) — la libreria; `examples/` contiene script RLHF end-to-end per Llama, Mistral e Qwen.
- [Sutton & Barto (2018). Ch. 17.4 — Designing Reward Signals](http://incompleteideas.net/book/RLbook2020.pdf) — la visione dell'ipotesi della ricompensa; prerequisito essenziale per ragionare sul reward hacking.
