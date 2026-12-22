# Policy Gradient — REINFORCE da zero

> Smetti di stimare il valore. Parametrizza direttamente la policy, calcola il gradiente del ritorno atteso, sali lungo il gradiente. Williams (1992) lo scrisse in un solo teorema. È il motivo per cui esistono PPO, GRPO e ogni ciclo di RL per gli LLM.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 3 · 03 (Backpropagation), Phase 9 · 03 (Monte Carlo), Phase 9 · 04 (TD Learning)
**Time:** ~75 minutes

## Il problema

Q-learning e DQN parametrizzano la funzione di *valore*. Scegli le azioni con `argmax Q`. Va bene per azioni e stati discreti. Non funziona quando le azioni sono continue (quale `argmax` su una coppia di torsione a 10 dimensioni?) o quando vuoi una policy stocastica (`argmax` è deterministico per costruzione).

I policy gradient parametrizzano invece la *policy*. $\pi_\theta(a \mid s)$ è una rete neurale che produce una distribuzione sulle azioni. Campioni da essa per agire. Calcoli il gradiente del ritorno atteso rispetto a $\theta$. Sali lungo il gradiente. Niente `argmax`. Niente ricorsione di Bellman. Solo salita del gradiente su $J(\theta) = \mathbb E_{\pi_\theta}[G]$.

Il teorema REINFORCE (Williams 1992) dice che questo gradiente è calcolabile: $\nabla J(\theta) = \mathbb E_\pi[ G \cdot \nabla_\theta \log \pi_\theta(a \mid s) ]$. Esegui un episodio. Calcola il ritorno. Moltiplicalo per $\nabla \log \pi_\theta(a \mid s)$ a ogni passo. Fai la media. Salita del gradiente. Fatto.

Ogni algoritmo di RL per LLM nel 2026 — PPO, DPO, GRPO — è un affinamento di REINFORCE. Capirlo a fondo è il prerequisito per il resto di questa fase, e per Phase 10 · 07 (implementazione di RLHF) e Phase 10 · 08 (DPO).

## Il concetto

![Policy gradient: policy softmax, gradiente di log-π, aggiornamento pesato dal ritorno](../assets/policy-gradient.svg)

**Il teorema del policy gradient.** Per qualsiasi policy $\pi_\theta$ parametrizzata da $\theta$:

```math
\nabla J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[ \sum_{t=0}^{T} G_t \cdot \nabla_\theta \log \pi_\theta(a_t \mid s_t) ]
```

dove $G_t = \sum_{k=t}^{T} \gamma^{k-t} r_{k+1}$ è il ritorno scontato dal passo $t$. Il valore atteso è sulle traiettorie complete $\tau$ campionate da $\pi_\theta$.

**La dimostrazione è breve.** Derivi $J(\theta) = \sum_\tau P(\tau; \theta) G(\tau)$ dentro il valore atteso. Usi $\nabla P(\tau; \theta) = P(\tau; \theta) \nabla \log P(\tau; \theta)$ (il trucco della derivata logaritmica). Scomponi $\log P(\tau; \theta) = \sum \log \pi_\theta(a_t \mid s_t) + \text{environment terms that do not depend on } \theta$. I termini dell'ambiente spariscono. Due righe di algebra e hai il teorema.

**Trucchi per ridurre la varianza.** REINFORCE nella sua forma base ha una varianza spaventosa: i ritorni sono rumorosi, $\nabla \log \pi$ è rumoroso, il loro prodotto lo è ancora di più. Due rimedi standard:

1. **Sottrazione di una baseline.** Sostituisci $G_t$ con $G_t - b(s_t)$ per qualsiasi baseline $b(s_t)$ che non dipenda da $a_t$. Resta non distorta perché $\mathbb{E}[b(s_t) \cdot \nabla \log \pi(a_t \mid s_t)] = 0$. Scelta tipica: $b(s_t) = \hat{V}(s_t)$ appresa da un critic → actor-critic (Lezione 07).
2. **Reward-to-go.** Sostituisci $\sum_t G_t \cdot \nabla \log \pi_\theta(a_t \mid s_t)$ con $\sum_t G_t^{\text{from } t} \cdot \nabla \log \pi_\theta(a_t \mid s_t)$. Per una data azione contano solo i ritorni futuri: le ricompense passate aggiungono solo rumore a media zero.

Combinando i due si ottiene:

```math
\nabla J \approx (1/N) \sum_{i=1}^{N} \sum_{t=0}^{T_i} [ G_t^{(i)} - \hat{V}(s_t^{(i)}) ] \cdot \nabla_\theta \log \pi_\theta(a_t^{(i)} \mid s_t^{(i)})
```

che è REINFORCE con baseline, l'antenato diretto di A2C (Lezione 07) e PPO (Lezione 08).

**Parametrizzazione softmax della policy.** Per azioni discrete, la scelta standard:

```math
\pi_\theta(a \mid s) = \exp(f_\theta(s, a)) / \sum_{a'} \exp(f_\theta(s, a'))
```

dove $f_\theta$ è una qualsiasi rete neurale che produce uno score per azione. Il gradiente ha una forma pulita:

```math
\nabla_\theta \log \pi_\theta(a \mid s) = \nabla_\theta f_\theta(s, a) - \sum_{a'} \pi_\theta(a' \mid s) \nabla_\theta f_\theta(s, a')
```

cioè lo score dell'azione scelta meno il suo valore atteso sotto la policy.

**Policy gaussiana per azioni continue.** $\pi_\theta(a \mid s) = N(\mu_\theta(s), \sigma_\theta(s))$. $\nabla \log N(a; \mu, \sigma)$ ha una forma chiusa. È tutto ciò che serve a SAC in Phase 9 · 07.

```figure
policy-gradient-landscape
```

## Costruiscilo

### Passo 1: rete di policy softmax

```python
def policy_logits(theta, state_features):
    return [dot(theta[a], state_features) for a in range(N_ACTIONS)]

def softmax(logits):
    m = max(logits)
    exps = [exp(l - m) for l in logits]
    Z = sum(exps)
    return [e / Z for e in exps]
```

Usa una policy lineare (un vettore di pesi per azione) per un ambiente tabellare. Per Atari, sostituiscila con una CNN e mantieni la testa softmax.

### Passo 2: campionamento e log-probabilità

```python
def sample_action(probs, rng):
    x = rng.random()
    cum = 0
    for a, p in enumerate(probs):
        cum += p
        if x <= cum:
            return a
    return len(probs) - 1

def log_prob(probs, a):
    return log(probs[a] + 1e-12)
```

### Passo 3: rollout con le log-probabilità registrate

```python
def rollout(theta, env, rng, gamma):
    trajectory = []
    s = env.reset()
    while not done:
        logits = policy_logits(theta, s)
        probs = softmax(logits)
        a = sample_action(probs, rng)
        s_next, r, done = env.step(s, a)
        trajectory.append((s, a, r, probs))
        s = s_next
    return trajectory
```

### Passo 4: aggiornamento REINFORCE

```python
def reinforce_step(theta, trajectory, gamma, lr, baseline=0.0):
    returns = compute_returns(trajectory, gamma)
    for (s, a, _, probs), G in zip(trajectory, returns):
        advantage = G - baseline
        grad_log_pi_a = [-p for p in probs]
        grad_log_pi_a[a] += 1.0
        for i in range(N_ACTIONS):
            for j in range(len(s)):
                theta[i][j] += lr * advantage * grad_log_pi_a[i] * s[j]
```

Il gradiente $\nabla \log \pi(a \mid s) = e_a - \pi(\cdot \mid s)$ (one-hot di $a$ meno le probabilità) è il cuore dei policy gradient softmax. Fissatelo in testa.

### Passo 5: baseline

Una media mobile di $G$ sugli episodi recenti basta come riduzione di varianza per far funzionare un GridWorld 4×4; servono circa 500 episodi per convergere. Se sostituisci la baseline con una $\hat{V}(s)$ appresa, ottieni un actor-critic.

## Insidie

- **Gradienti che esplodono.** I ritorni possono essere enormi. Normalizza sempre $G$ a `~N(0, 1)` sul batch prima di moltiplicarlo per $\nabla \log \pi$.
- **Collasso dell'entropia.** La policy converge troppo presto verso un'azione quasi deterministica, smette di esplorare e resta bloccata. Rimedio: aggiungi all'obiettivo un bonus di entropia $\beta \cdot H(\pi(\cdot \mid s))$.
- **Varianza alta.** REINFORCE base richiede migliaia di episodi. Una baseline con critic (Lezione 07) o la trust region di TRPO/PPO (Lezione 08) è il rimedio standard.
- **Inefficienza di campioni.** On-policy significa buttare via ogni transizione dopo un solo aggiornamento. Le correzioni off-policy con importance sampling recuperano i dati, al prezzo di più varianza (il rapporto di PPO è un peso IS con clipping).
- **Gradienti non stazionari.** Lo stesso gradiente di 100 episodi fa usa una vecchia $\pi$. Per questo i metodi on-policy si aggiornano ogni pochi rollout.
- **Assegnazione del merito (credit assignment).** Senza reward-to-go, le ricompense passate aggiungono rumore. Usa sempre il reward-to-go.

## Usalo

Nel 2026 REINFORCE si esegue raramente così com'è, ma la sua formula del gradiente è dappertutto:

| Caso d'uso | Metodo derivato |
|----------|---------------|
| Controllo continuo | PPO / SAC con policy gaussiana |
| RLHF per LLM | PPO con penalità KL, su una policy a livello di token |
| Ragionamento negli LLM (DeepSeek) | GRPO — REINFORCE con baseline relativa al gruppo, senza critic |
| Multi-agent | REINFORCE con critic centralizzato (MADDPG, COMA) |
| Robotica ad azioni discrete | A2C, A3C, PPO |
| Contesti con sole preferenze | DPO — REINFORCE riscritto come loss di verosimiglianza delle preferenze, senza campionamento |

Quando in uno script di addestramento del 2026 leggi `loss = -advantage * log_prob`, quello è REINFORCE con baseline. Interi paper (DPO, GRPO, RLOO) sono trucchi di riduzione della varianza costruiti sopra questa riga.

## Mettilo in produzione

Salva come `outputs/skill-policy-gradient-trainer.md`:

```markdown
---
name: policy-gradient-trainer
description: Produce a REINFORCE / actor-critic / PPO training config for a given task and diagnose variance issues.
version: 1.0.0
phase: 9
lesson: 6
tags: [rl, policy-gradient, reinforce]
---

Given an environment (discrete / continuous actions, horizon, reward stats), output:

1. Policy head. Softmax (discrete) or Gaussian (continuous) with parameter counts.
2. Baseline. None (vanilla), running mean, learned `V̂(s)`, or A2C critic.
3. Variance controls. Reward-to-go on by default, return normalization, gradient clip value.
4. Entropy bonus. Coefficient β and decay schedule.
5. Batch size. Episodes per update; on-policy data freshness contract.

Refuse REINFORCE-no-baseline on horizons > 500 steps. Refuse continuous-action control with a softmax head. Flag any run with `β = 0` and observed policy entropy < 0.1 as entropy-collapsed.
```

## Esercizi

1. **Facile.** Implementa REINFORCE su un GridWorld 4×4 con una policy softmax lineare. Addestra per 1,000 episodi senza baseline. Traccia la curva di apprendimento; misura la varianza (deviazione standard dei ritorni).
2. **Medio.** Aggiungi una baseline a media mobile. Addestra di nuovo. Confronta efficienza di campioni e varianza con la versione base. Di quanto la baseline riduce i passi necessari per convergere?
3. **Difficile.** Aggiungi un bonus di entropia $\beta \cdot H(\pi)$. Esplora $\beta \in \lbrace 0, 0.01, 0.1, 1.0 \rbrace$. Traccia ritorno finale ed entropia della policy. Dov'è il valore ottimale per questo compito?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Policy gradient | «Addestra direttamente la policy» | $\nabla J(\theta) = \mathbb{E}[G \cdot \nabla \log \pi_\theta(a \mid s)]$; deriva dal trucco della derivata logaritmica. |
| REINFORCE | «L'algoritmo PG originale» | Williams (1992); ritorni Monte Carlo moltiplicati per il gradiente del log della policy. |
| Trucco della derivata logaritmica | «Stimatore della score function» | $\nabla P(\tau;\theta) = P(\tau;\theta) \cdot \nabla \log P(\tau;\theta)$; rende trattabili i gradienti dei valori attesi. |
| Baseline | «Riduzione della varianza» | Qualsiasi $b(s)$ sottratto da $G$; non distorce perché $\mathbb{E}[b \cdot \nabla \log \pi] = 0$. |
| Reward-to-go | «Contano solo i ritorni futuri» | $G_t^{\text{from } t}$ invece dell'intero $G_0$; corretto e a varianza più bassa. |
| Bonus di entropia | «Incoraggia l'esplorazione» | Il termine $+\beta \cdot H(\pi(\cdot \mid s))$ impedisce alla policy di collassare. |
| On-policy | «Addestra su ciò che hai appena visto» | Il valore atteso del gradiente è rispetto alla policy corrente: non si possono riusare direttamente i dati vecchi. |
| Advantage (vantaggio) | «Quanto meglio della media» | $A(s, a) = G(s, a) - V(s)$; la quantità con segno che REINFORCE con baseline moltiplica. |

## Letture consigliate

- [Williams (1992). Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://link.springer.com/article/10.1007/BF00992696) — il paper originale di REINFORCE.
- [Sutton et al. (2000). Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://papers.nips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html) — il teorema del policy gradient moderno con approssimazione di funzione.
- [Sutton & Barto (2018). Ch. 13 — Policy Gradient Methods](http://incompleteideas.net/book/RLbook2020.pdf) — presentazione da manuale.
- [OpenAI Spinning Up — VPG / REINFORCE](https://spinningup.openai.com/en/latest/algorithms/vpg.html) — esposizione didattica chiara con codice PyTorch.
- [Peters & Schaal (2008). Reinforcement Learning of Motor Skills with Policy Gradients](https://homes.cs.washington.edu/~todorov/courses/amath579/reading/PolicyGradient.pdf) — riduzione della varianza e visione del gradiente naturale, che collega REINFORCE alla famiglia a trust region (TRPO, PPO).
