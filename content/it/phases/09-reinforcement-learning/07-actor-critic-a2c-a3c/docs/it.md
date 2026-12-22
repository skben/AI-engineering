# Actor-Critic — A2C e A3C

> REINFORCE è rumoroso. Aggiungi un critic che apprende $\hat{V}(s)$, sottrailo dal ritorno e ottieni un advantage con lo stesso valore atteso ma una varianza molto più bassa. Questo è l'actor-critic. A2C lo esegue in modo sincrono; A3C lo esegue su più thread. Entrambi sono il modello mentale di ogni metodo moderno di deep RL.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 9 · 04 (TD Learning), Phase 9 · 06 (REINFORCE)
**Time:** ~75 minutes

## Il problema

REINFORCE nella sua forma base funziona, ma la sua varianza è pessima. I ritorni Monte Carlo $G_t$ possono oscillare di un fattore 10 da un episodio all'altro. Moltiplicare questo rumore per $\nabla \log \pi$ e fare la media produce uno stimatore del gradiente che richiede migliaia di episodi per spostare la policy della stessa distanza che si otterrebbe con molti meno aggiornamenti di DQN.

La varianza nasce dall'uso dei ritorni grezzi. Se sottrai una baseline $b(s_t)$ — qualsiasi funzione dello stato, anche un valore appreso — il valore atteso non cambia e la varianza cala. La miglior baseline trattabile è $\hat{V}(s_t)$. A questo punto la quantità che moltiplica $\nabla \log \pi$ è l'*advantage* (vantaggio):

```math
A(s, a) = G - \hat{V}(s)
```

Un'azione è buona se ha prodotto un ritorno sopra la media; cattiva se sotto. REINFORCE con un critic appreso è un *actor-critic*. Il critic dà all'actor un insegnante a bassa varianza. Questo è alla base di ogni metodo deep-policy dopo il 2015 (A2C, A3C, PPO, SAC, IMPALA).

## Il concetto

![Actor-critic: rete di policy più rete di valore, residuo TD come advantage](../assets/actor-critic.svg)

**Due reti, una loss condivisa:**

- **Actor** $\pi_\theta(a \mid s)$: la policy. Si campiona per agire. Si addestra con il policy gradient.
- **Critic** $V_\phi(s)$: stima il ritorno atteso a partire da uno stato. Si addestra minimizzando $(V_\phi(s) - \text{target})^2$.

**L'advantage.** Due forme standard:

- *Advantage MC:* $A_t = G_t - V_\phi(s_t)$. Non distorto, varianza più alta.
- *Advantage TD:* $A_t = r_{t+1} + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$. Distorto (usa $V_\phi$), varianza molto più bassa. Si chiama anche *residuo TD* $\delta_t$.

**Advantage a n passi.** Interpola fra i due:

```math
A_t^{(n)} = r_{t+1} + \gamma r_{t+2} + \ldots + \gamma^{n-1} r_{t+n} + \gamma^n V_\phi(s_{t+n}) - V_\phi(s_t)
```

$n = 1$ è TD puro. $n = \infty$ è MC. La maggior parte delle implementazioni usa $n = 5$ per Atari, $n = 2048$ per PPO su MuJoCo.

**Generalized Advantage Estimation (GAE).** Schulman et al. (2016) hanno proposto una media a pesi esponenziali su tutti gli advantage a n passi:

```math
A_t^{\text{GAE}} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}
```

con $\lambda \in [0, 1]$. $\lambda = 0$ è TD (varianza bassa, bias alto). $\lambda = 1$ è MC (varianza alta, non distorto). $\lambda = 0.95$ è il default del 2026: regola finché la manopola bias/varianza non è dove vuoi.

**A2C: advantage actor-critic sincrono.** Raccogli $T$ passi su $N$ ambienti paralleli. Calcola gli advantage per ogni passo. Aggiorna actor e critic sul batch combinato. Ripeti. È il fratello più semplice e più scalabile di A3C.

**A3C: advantage actor-critic asincrono.** Mnih et al. (2016). Avvia $N$ thread worker, ciascuno con un proprio ambiente. Ogni worker calcola i gradienti in locale sul proprio rollout, poi li applica in modo asincrono a un parameter server condiviso. Non serve un replay buffer: i worker si decorrelano eseguendo traiettorie diverse. A3C ha dimostrato che si poteva addestrare su CPU su larga scala. Nel 2026 domina A2C su GPU (ambienti paralleli in batch), perché le GPU vogliono batch grandi.

**La loss combinata.**

```math
L(\theta, \phi) = -\mathbb{E}[ A_t \cdot \log \pi_\theta(a_t \mid s_t) ] + c_v \cdot \mathbb{E}[(V_\phi(s_t) - G_t)^2] - c_e \cdot \mathbb{E}[H(\pi_\theta(\cdot \mid s_t))]
```

Tre termini: loss del policy gradient, regressione del valore, bonus di entropia. `c_v ~ 0.5`, `c_e ~ 0.01` sono i punti di partenza canonici.

```figure
actor-critic
```

## Costruiscilo

### Passo 1: un critic

Critic lineare $V_\phi(s) = w \cdot \text{features}(s)$ aggiornato con MSE:

```python
def critic_update(w, x, target, lr):
    v_hat = dot(w, x)
    err = target - v_hat
    for j in range(len(w)):
        w[j] += lr * err * x[j]
    return v_hat
```

Su un ambiente tabellare il critic converge in poche centinaia di episodi. Su Atari, sostituisci il critic lineare con un tronco CNN condiviso + testa di valore.

### Passo 2: advantage a n passi

Dato un rollout di lunghezza $T$ e un $V(s_T)$ finale ottenuto per bootstrap:

```python
def compute_advantages(rewards, values, gamma=0.99, lam=0.95, last_value=0.0):
    advantages = [0.0] * len(rewards)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        next_v = values[t + 1] if t + 1 < len(values) else last_value
        delta = rewards[t] + gamma * next_v - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
    returns = [a + v for a, v in zip(advantages, values)]
    return advantages, returns
```

`returns` è il target del critic. `advantages` è ciò che moltiplica $\nabla \log \pi$.

### Passo 3: aggiornamento combinato

```python
for step_i, (x, a, _r, probs) in enumerate(traj):
    adv = advantages[step_i]
    target_v = returns[step_i]

    # critic
    critic_update(w, x, target_v, lr_v)

    # actor
    for i in range(N_ACTIONS):
        grad_logpi = (1.0 if i == a else 0.0) - probs[i]
        for j in range(N_FEAT):
            theta[i][j] += lr_a * adv * grad_logpi * x[j]
```

On-policy, un rollout per aggiornamento, learning rate separati per actor e critic.

### Passo 4: parallelizzazione (A3C contro A2C)

- **A3C:** avvia $N$ thread. Ognuno esegue il proprio ambiente e il proprio forward pass. Di tanto in tanto invia gli aggiornamenti dei gradienti a un master condiviso. Nessun lock sul master: le race condition vanno bene, aggiungono solo rumore.
- **A2C:** esegui $N$ istanze di ambiente in un solo processo, impila le osservazioni in un batch `[N, obs_dim]`, forward pass in batch, backward pass in batch. Maggiore utilizzo della GPU, deterministico, più facile da analizzare. È il default nel 2026.

Il nostro codice di esempio è a thread singolo per chiarezza; riscriverlo come A2C in batch richiede tre righe di numpy.

## Insidie

- **Bias del critic prima del gradiente dell'actor.** Se il critic è casuale, la sua baseline non è informativa e stai addestrando su puro rumore. Fai un warm-up del critic per qualche centinaio di passi prima di attivare il policy gradient, oppure usa un learning rate lento per l'actor.
- **Normalizzazione degli advantage.** Normalizza gli advantage a media zero e deviazione standard unitaria per batch. Stabilizza enormemente l'addestramento a costo quasi nullo.
- **Tronco condiviso.** Con input a immagini, usa un estrattore di feature condiviso per actor e critic, con teste separate. Le feature condivise traggono vantaggio da entrambe le loss.
- **Contratto on-policy.** A2C riusa i dati per un solo aggiornamento. Con di più, il gradiente è distorto (la correzione con importance sampling è ciò che aggiunge PPO).
- **Collasso dell'entropia.** Senza $c_e > 0$, la policy diventa quasi deterministica in poche centinaia di aggiornamenti e smette di esplorare.
- **Scala della ricompensa.** L'ordine di grandezza degli advantage dipende dalla scala della ricompensa. Normalizza le ricompense (ad es. dividendo per la deviazione standard mobile) per avere gradienti di entità coerente tra i compiti.

## Usalo

A2C/A3C raramente sono la scelta finale nel 2026, ma sono l'architettura che tutto il resto affina:

| Metodo | Relazione con A2C |
|--------|----------------|
| PPO | A2C + rapporto di importanza con clipping per aggiornamenti multi-epoch |
| IMPALA | A3C + correzione off-policy V-trace |
| SAC (Phase 9 · 07) | A2C off-policy con un critic a soft-value (prossima lezione) |
| GRPO (Phase 9 · 12) | A2C senza critic — advantage relativo al gruppo |
| DPO | A2C ridotto a una loss di ranking delle preferenze, senza campionamento |
| AlphaStar / OpenAI Five | A2C con league training + pre-addestramento per imitazione |

Se in un paper del 2026 vedi «advantage», pensa all'actor-critic.

## Mettilo in produzione

Salva come `outputs/skill-actor-critic-trainer.md`:

```markdown
---
name: actor-critic-trainer
description: Produce an A2C / A3C / GAE configuration for a given environment, with advantage estimation and loss weights specified.
version: 1.0.0
phase: 9
lesson: 7
tags: [rl, actor-critic, gae]
---

Given an environment and compute budget, output:

1. Parallelism. A2C (GPU batched) vs A3C (CPU async) and the number of workers.
2. Rollout length T. Steps per env per update.
3. Advantage estimator. n-step or GAE(λ); specify λ.
4. Loss weights. `c_v` (value), `c_e` (entropy), gradient clip.
5. Learning rates. Actor and critic (separate if using).

Refuse single-worker A2C on environments with horizon > 1000 (too on-policy, too slow). Refuse to ship without advantage normalization. Flag any run with `c_e = 0` and observed entropy < 0.1 as entropy-collapsed.
```

## Esercizi

1. **Facile.** Addestra un actor-critic con advantage MC $(G_t - V(s_t))$ su un GridWorld 4×4. Confronta l'efficienza di campioni con REINFORCE a baseline a media mobile della Lezione 06.
2. **Medio.** Passa all'advantage con residuo TD $(r + \gamma V(s') - V(s))$. Misura la varianza dei batch di advantage. Di quanto scende?
3. **Difficile.** Implementa GAE(λ). Esplora $\lambda \in \lbrace 0, 0.5, 0.9, 0.95, 1.0 \rbrace$. Traccia ritorno finale contro efficienza di campioni. Dov'è il punto ottimale fra bias e varianza per questo compito?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Actor | «La rete di policy» | $\pi_\theta(a \mid s)$, aggiornata con il policy gradient. |
| Critic | «La rete di valore» | $V_\phi(s)$, aggiornata con regressione MSE verso ritorni / target TD. |
| Advantage (vantaggio) | «Quanto meglio della media» | $A(s, a) = Q(s, a) - V(s)$ o i suoi stimatori. Moltiplicatore di $\nabla \log \pi$. |
| Residuo TD | «δ» | $\delta_t = r + \gamma V(s') - V(s)$; stima dell'advantage a un passo. |
| GAE | «La manopola di interpolazione» | Somma a pesi esponenziali degli advantage a n passi, parametrizzata da $\lambda$. |
| A2C | «Actor-critic sincrono» | In batch sugli ambienti; un passo di gradiente per rollout. |
| A3C | «Actor-critic asincrono» | I thread worker inviano i gradienti a un parameter server condiviso. Paper originale; meno comune nel 2026. |
| Bootstrap | «Usa V all'orizzonte» | Tronca il rollout, aggiungi $\gamma^n V(s_{t+n})$ per chiudere la somma. |

## Letture consigliate

- [Mnih et al. (2016). Asynchronous Methods for Deep Reinforcement Learning](https://arxiv.org/abs/1602.01783) — A3C, il paper originale sull'actor-critic asincrono.
- [Schulman et al. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) — GAE.
- [Sutton & Barto (2018). Ch. 13 — Actor-Critic Methods](http://incompleteideas.net/book/RLbook2020.pdf) — fondamenti; affiancalo al Cap. 9 sull'approssimazione di funzione quando il critic è una rete neurale.
- [Espeholt et al. (2018). IMPALA](https://arxiv.org/abs/1802.01561) — actor-critic distribuito e scalabile con correzione off-policy V-trace.
- [OpenAI Baselines / Stable-Baselines3](https://stable-baselines3.readthedocs.io/) — implementazioni di A2C/PPO di livello produttivo, da leggere.
- [Konda & Tsitsiklis (2000). Actor-Critic Algorithms](https://papers.nips.cc/paper/1786-actor-critic-algorithms) — il risultato fondamentale di convergenza per la scomposizione actor-critic a due scale temporali.
