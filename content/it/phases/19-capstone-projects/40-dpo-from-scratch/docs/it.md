# Capstone Lesson 40: Direct Preference Optimization da zero

> I reward model e PPO sono lo stack RLHF classico. DPO comprime quello stack in un'unica loss supervisionata che adatta una policy direttamente alle coppie di preferenze. Questa lezione ricava la loss DPO dall'identità della differenza di ricompensa, fornisce un modello di riferimento e un modello policy funzionanti, calcola le log-probabilità per token e addestra un piccolo transformer su una fixture di preferenze con completamenti chosen e rejected. I test fissano la matematica della loss e la direzione del gradiente, così sai che l'implementazione corrisponde al paper.

**Type:** Build
**Languages:** Python (torch, numpy)
**Prerequisites:** Phase 19 lessons 30-37 (NLP LLM track: tokenizer, embedding table, attention block, transformer body, pre-training loop, checkpointing, generation, perplexity)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Ricavare la loss DPO come sigmoide di una differenza di log-rapporti scalata e collegarla alla ricompensa implicita.
- Costruire una coppia modello di riferimento + modello policy, con riferimento congelato e policy addestrabile.
- Calcolare le log-probabilità a livello di sequenza con entrambi i modelli, mascherando i token del prompt.
- Addestrare la policy su triple `(prompt, chosen, rejected)` e osservare la log-prob di chosen salire rispetto a quella di rejected.
- Fissare il comportamento con test sulla matematica della loss, sul segno del gradiente e sull'invarianza del riferimento.

## Il problema

Hai un modello SFT. Segue le istruzioni, ma i suoi output sono irregolari: alcuni completamenti sono chiari, altri prolissi o sbagliati. Hai anche un piccolo dataset di coppie di preferenze: per lo stesso prompt, una persona ha segnato un completamento come chosen e l'altro come rejected.

La risposta classica di RLHF è una pipeline in due fasi. Addestri un reward model sulle preferenze. Ottimizzi la policy contro la ricompensa con PPO. Funziona, ma è costoso: due modelli in memoria durante PPO, controllo della KL per tenere la policy vicina al riferimento, reward hacking quando il reward model è fragile.

DPO sostituisce entrambe le fasi con un'unica loss supervisionata. Il reward model non esiste mai esplicitamente. La policy viene addestrata direttamente sulle coppie di preferenze, con una penalità KL esplicita verso il riferimento SFT. Stessa soluzione ottimale sotto il modello di preferenza di Bradley-Terry, molto meno codice.

## Il concetto

Parti dal modello di Bradley-Terry. Dati un prompt `x` e due completamenti `y_w` (chosen) e `y_l` (rejected), la probabilità che una persona preferisca `y_w` è

```math
P(y_w > y_l \mid x) = \sigma\big( r(x, y_w) - r(x, y_l) \big)
```

dove `r` è una funzione di ricompensa latente. RLHF prima stima `r` dalle preferenze, poi addestra una policy `pi` a massimizzare `r` con un'ancora KL:

```math
\max_{\pi} \; \mathbb{E}_{x, y \sim \pi} \big[ r(x, y) \big] - \beta \, \mathrm{KL}(\pi \,\|\, \pi_{\text{ref}})
```

La derivazione di DPO osserva che la policy ottimale `pi*` per questo obiettivo ha una forma chiusa in termini di `r`:

```math
\pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \exp\!\left( \frac{r(x, y)}{\beta} \right)
```

Riarrangia per `r`:

```math
r(x, y) = \beta \big( \log \pi^*(y \mid x) - \log \pi_{\text{ref}}(y \mid x) \big) + \beta \log Z(x)
```

Il termine `log Z(x)` è lo stesso per `y_w` e `y_l` (dipende da `x`, non da `y`), quindi si cancella quando calcoli la differenza di preferenza:

```math
\begin{aligned}
r(x, y_w) - r(x, y_l) = \beta \big( &\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x) \\
&- \log \pi_\theta(y_l \mid x) + \log \pi_{\text{ref}}(y_l \mid x) \big)
\end{aligned}
```

Sostituisci nella sigmoide di Bradley-Terry e prendi la log-verosimiglianza negativa sulle coppie di preferenze:

```math
\begin{aligned}
L_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \Big[
  \log \sigma\big( \beta \big( &\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x) \\
  &- \log \pi_\theta(y_l \mid x) + \log \pi_{\text{ref}}(y_l \mid x) \big) \big)
\Big]
\end{aligned}
```

Questa è la loss. È una sigmoide su un singolo scalare per esempio, calcolato da quattro log-probabilità. Nessun reward model separato. Nessun PPO. Nessun termine KL nella loss; il vincolo KL è incorporato nella derivazione in forma chiusa.

```mermaid
flowchart LR
  Triple[(x, y_w, y_l)] --> Pol[policy<br/>pi_theta]
  Triple --> Ref[reference<br/>pi_ref, frozen]
  Pol --> LWP[log pi_theta y_w]
  Pol --> LLP[log pi_theta y_l]
  Ref --> LWR[log pi_ref y_w]
  Ref --> LLR[log pi_ref y_l]
  LWP --> Diff[beta * log-ratio diff]
  LLP --> Diff
  LWR --> Diff
  LLR --> Diff
  Diff --> Sig[sigmoid]
  Sig --> NLL[- log sigmoid]
```

## Il segno del gradiente

Un utile controllo di coerenza prima di qualsiasi addestramento. Prendi il gradiente rispetto a `log pi_theta(y_w | x)`:

```math
\frac{\partial L_{\text{DPO}}}{\partial \log \pi_\theta(y_w \mid x)} = -\beta \big(1 - \sigma(z)\big)
```

dove `z` è l'argomento della sigmoide. È negativo per ogni `z`, il che significa: aumentare la log-probabilità del completamento chosen da parte della policy diminuisce la loss. Simmetricamente, il gradiente rispetto a `log pi_theta(y_l | x)` è positivo: aumentare la log-probabilità del rejected aumenta la loss. L'addestramento spinge su il chosen e giù il rejected. Il riferimento è congelato; non si muove.

## I dati

Con la lezione vengono fornite dodici triple di preferenze. Ognuna è `(prompt, chosen, rejected)`. Il completamento chosen è breve e preciso. Il rejected è prolisso, fuori tema o sbagliato. Le coppie coprono le stesse famiglie di compiti della lezione 39 (capitale, aritmetica, elenco), così una policy partita da una base SFT ha un punto di partenza ragionevole.

La fixture è volutamente piccola. In produzione DPO funziona su decine di migliaia di coppie; qui il punto è che la matematica della loss e il ciclo girano end-to-end su un dataset minuscolo e il divario di log-prob tra chosen e rejected cresce in modo visibile.

## Invarianza del riferimento

Un'implementazione DPO deve gestire il modello di riferimento con attenzione. Il riferimento è il modello SFT congelato. Devono valere tre proprietà:

- I parametri del riferimento non ricevono mai gradienti.
- Le log-probabilità del riferimento non cambiano mai tra un'epoch e l'altra.
- La policy parte dagli stessi pesi del riferimento. (Il `theta` ottimale è il riferimento più un aggiornamento appreso; inizializzare la policy come copia del riferimento è il punto di partenza ben definito.)

L'implementazione le garantisce così:

- Avvolgendo il riferimento in `torch.no_grad()` durante i forward pass.
- Impostando `requires_grad=False` su ogni parametro del riferimento.
- Costruendo la policy con `policy.load_state_dict(reference.state_dict())` dopo che il riferimento è stato creato.

```figure
cap-dpo-preference
```

## Architettura

```mermaid
flowchart TD
  P[(preference triples)] --> Tok[InstructionTokenizer]
  Tok --> DS[PreferenceDataset]
  DS --> DL[DataLoader<br/>per-row decode]
  DL --> Pol[Policy TinyGPT]
  DL --> Ref[Reference TinyGPT<br/>frozen]
  Pol --> LP[log pi for chosen and rejected]
  Ref --> LR[log pi_ref for chosen and rejected]
  LP --> Loss[DPO loss<br/>sigmoid * log-ratio diff]
  LR --> Loss
  Loss --> Bwd[backward]
  Bwd --> Opt[Adam optimiser]
```

Il modello è lo stesso TinyGPT usato nella lezione 39 (solo decoder, causale, tokenizer a byte). Riferimento e policy condividono l'architettura; i pesi della policy si allontanano da quelli del riferimento durante l'addestramento mentre il riferimento resta fisso.

## Cosa costruirai

L'implementazione è un `main.py` più i test.

1. `InstructionTokenizer`: tokenizer a byte con i token speciali `INST` e `RESP`. Stessa forma della lezione 39.
2. `TinyGPT`: transformer solo decoder. Stessa forma della lezione 39, così la lezione è autosufficiente anche se hai saltato la 39.
3. `make_preferences`: restituisce dodici triple `(prompt, chosen, rejected)`.
4. `sequence_log_prob`: dati il modello, un prefisso di prompt e un completamento, restituisce la somma delle log-probabilità del token successivo sul completamento (nessun contributo dalle posizioni del prompt).
5. `dpo_loss`: prende le quattro log-probabilità e `beta`, restituisce il tensore di loss per esempio e il delta di ricompensa implicita per il logging.
6. `train_dpo`: ciclo per epoch che calcola le log-prob di chosen e rejected con policy e riferimento, applica la loss e fa il passo di Adam.
7. `evaluate_margins`: restituisce in qualsiasi momento il margine medio di log-probabilità chosen-rejected sotto la policy.
8. `run_demo`: costruisce riferimento e policy da un piccolo pretrain di warm-up, copia i pesi, addestra per trenta passi, stampa loss e margine a ogni passo ed esce con zero in caso di successo.

## Perché DPO funziona

DPO è matematicamente equivalente a RLHF sotto il modello di preferenza di Bradley-Terry, a meno della parametrizzazione della ricompensa. La ricompensa implicita `r(x, y) = beta * (log pi(y|x) - log pi_ref(y|x))` è identificabile dalle preferenze a meno di una funzione di `x`, che si cancella nella differenza. La policy in forma chiusa ti permette di saltare il reward model esplicito. Il vincolo KL è imposto strutturalmente: ogni scostamento di `pi` da `pi_ref` aumenta il log-rapporto, e la sigmoide satura, il che smorza il gradiente quando la policy si sposta troppo. Il riferimento è la tua rete di sicurezza.

## Obiettivi extra

- Aggiungi una normalizzazione per lunghezza alla somma delle log-probabilità: dividi per la lunghezza del completamento. Il bias di lunghezza è un noto modo di fallimento di DPO, in cui il modello sceglie preferibilmente completamenti più brevi perché le loro log-probabilità sono più grandi in valore assoluto.
- Aggiungi la variante IPO della loss: sostituisci sigmoide + log con `(z - 1)^2`. Confronta la convergenza sulla fixture.
- Aggiungi un parametro di label smoothing che interpola tra l'etichetta rigida chosen-rejected e uno 0.5 uniforme.
- Sostituisci il riferimento con un modello più piccolo ed economico (sapore di distillazione della conoscenza).

L'implementazione ti dà la loss, l'invarianza del riferimento e il ciclo di addestramento. La matematica è la lezione. Il codice rende concreta la matematica.
