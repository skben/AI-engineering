# Metodi Monte Carlo — Imparare da episodi completi

> La programmazione dinamica richiede un modello. Monte Carlo richiede solo episodi. Esegui la policy, osserva i return, fanne la media. L'idea più semplice dell'RL, e quella che sblocca tutto ciò che viene dopo.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 9 · 01 (MDPs), Phase 9 · 02 (Dynamic Programming)
**Time:** ~75 minutes

## Il problema

La programmazione dinamica è elegante, ma presuppone di poter interrogare $P(s' \mid s, a)$ per ogni stato e azione. Quasi nulla nel mondo reale funziona così. Un robot non può calcolare analiticamente la distribuzione dei pixel della telecamera dopo una coppia applicata a un giunto. Un algoritmo di pricing non può integrare su ogni possibile reazione dei clienti. Un LLM non può enumerare tutte le possibili continuazioni dopo un token.

Ti serve un metodo che richieda soltanto la capacità di *campionare* dall'ambiente. Esegui la policy. Ottieni una traiettoria `s_0, a_0, r_1, s_1, a_1, r_2, …, s_T`. Usala per stimare i valori. Questo è Monte Carlo.

Il passaggio da DP a MC è importante dal punto di vista filosofico: si passa da *modello noto + backup esatto* a *rollout campionati + return mediato*. La varianza sale, ma l'applicabilità esplode. Ogni algoritmo di RL dopo questa lezione (TD, Q-learning, REINFORCE, PPO, GRPO) è nel profondo uno stimatore Monte Carlo, a volte con il bootstrapping sovrapposto.

## Il concetto

![Monte Carlo: rollout, calcolo dei return, media; first-visit contro every-visit](../assets/monte-carlo.svg)

**L'idea centrale, in una riga:** $V^\pi(s) = \mathbb E_\pi[G_t \mid s_t = s] \approx (1/N) \sum_i G^{(i)}(s)$, dove $G^{(i)}(s)$ sono i return osservati dopo le visite a $s$ sotto la policy $\pi$.

**MC first-visit contro every-visit.** Dato un episodio che visita lo stato $s$ più volte, l'MC first-visit conta solo il return della prima visita; l'MC every-visit conta tutte le visite. L'MC first-visit è non distorto. L'MC every-visit può essere leggermente distorto dopo un numero finito di episodi, perché fa la media di un numero casuale di return per episodio e quel numero può correlare con i return; ma entrambi convergono a $V^\pi(s)$ quando il numero di visite tende all'infinito. Il first-visit è più semplice da analizzare (campioni iid). L'every-visit usa più dati per episodio e in pratica di solito converge più in fretta.

**Media incrementale.** Invece di conservare tutti i return, aggiorna la media corrente:

```math
V_n(s) = V_{n-1}(s) + (1/n) [G_n - V_{n-1}(s)]
```

Riorganizzando: $V_{\text{new}} = V_{\text{old}} + \alpha \cdot (\text{target} - V_{\text{old}})$ con $\alpha = 1/n$. Sostituisci $1/n$ con uno step-size costante $\alpha \in (0, 1)$ e ottieni uno stimatore MC non stazionario che segue i cambiamenti di $\pi$. Questa mossa è l'intero salto da MC a TD a ogni algoritmo di RL moderno.

**Ora l'esplorazione è un problema.** La DP toccava ogni stato per enumerazione. L'MC vede solo gli stati che la policy visita. Se $\pi$ è deterministica, intere regioni dello spazio degli stati non vengono mai campionate e le loro stime di valore restano a zero per sempre. Tre soluzioni, in ordine storico:

1. **Exploring starts.** Fai partire ogni episodio da una coppia (s, a) casuale. Garantisce la copertura; poco realistico in pratica (non puoi «resettare» un robot in uno stato arbitrario).
2. **ε-greedy.** Agisci in modo greedy rispetto al Q corrente, ma con probabilità $\epsilon$ scegli un'azione casuale. Tutte le coppie stato-azione vengono campionate asintoticamente.
3. **MC off-policy.** Raccogli dati con una behavior policy $\mu$, impara sulla target policy $\pi$ tramite importance sampling. Varianza alta, ma è il ponte verso i metodi con replay buffer come DQN.

**Controllo Monte Carlo.** Valuta → migliora → valuta, proprio come la policy iteration, ma con una valutazione basata sul campionamento:

1. Esegui $\pi$, ottieni un episodio.
2. Aggiorna $Q(s, a)$ dai return osservati.
3. Rendi $\pi$ ε-greedy rispetto a $Q$.
4. Ripeti.

Converge a $Q^{\ast}$ e $\pi^{\ast}$ con probabilità 1 sotto condizioni blande (ogni coppia visitata infinite volte, $\alpha$ che soddisfa Robbins-Monro).

```figure
epsilon-greedy
```

## Costruiscilo

### Passo 1: rollout → lista di (s, a, r)

```python
def rollout(env, policy, max_steps=200):
    trajectory = []
    s = env.reset()
    for _ in range(max_steps):
        a = policy(s)
        s_next, r, done = env.step(s, a)
        trajectory.append((s, a, r))
        s = s_next
        if done:
            break
    return trajectory
```

Nessun modello, solo `env.reset()` e `env.step(s, a)`. Stessa interfaccia di un ambiente gym ma ridotta all'osso.

### Passo 2: calcola i return (sweep all'indietro)

```python
def returns_from(trajectory, gamma):
    returns = []
    G = 0.0
    for _, _, r in reversed(trajectory):
        G = r + gamma * G
        returns.append(G)
    return list(reversed(returns))
```

Un solo passaggio, $O(T)$. La ricorrenza all'indietro $G_t = r_{t+1} + \gamma G_{t+1}$ evita di risommare.

### Passo 3: valutazione MC first-visit

```python
def mc_policy_evaluation(env, policy, episodes, gamma=0.99):
    V = defaultdict(float)
    counts = defaultdict(int)
    for _ in range(episodes):
        trajectory = rollout(env, policy)
        returns = returns_from(trajectory, gamma)
        seen = set()
        for t, ((s, _, _), G) in enumerate(zip(trajectory, returns)):
            if s in seen:
                continue
            seen.add(s)
            counts[s] += 1
            V[s] += (G - V[s]) / counts[s]
    return V
```

Tre righe fanno il lavoro: segna lo stato come visto alla prima visita, incrementa il contatore, aggiorna la media corrente.

### Passo 4: controllo MC ε-greedy (on-policy)

```python
def mc_control(env, episodes, gamma=0.99, epsilon=0.1):
    Q = defaultdict(lambda: {a: 0.0 for a in ACTIONS})
    counts = defaultdict(lambda: {a: 0 for a in ACTIONS})

    def policy(s):
        if random() < epsilon:
            return choice(ACTIONS)
        return max(Q[s], key=Q[s].get)

    for _ in range(episodes):
        trajectory = rollout(env, policy)
        returns = returns_from(trajectory, gamma)
        seen = set()
        for (s, a, _), G in zip(trajectory, returns):
            if (s, a) in seen:
                continue
            seen.add((s, a))
            counts[s][a] += 1
            Q[s][a] += (G - Q[s][a]) / counts[s][a]
    return Q, policy
```

### Passo 5: confronto con il riferimento DP

La tua stima MC di $V^\pi$ dovrebbe concordare con il risultato DP della Lezione 02 per episodi → ∞. In pratica: 50.000 episodi sul GridWorld 4×4 ti portano entro `~0.1` dalla risposta della DP.

## Insidie

- **Episodi infiniti.** L'MC richiede che gli episodi *terminino*. Se la tua policy può andare in loop per sempre, limita `max_steps` e tratta il limite come un fallimento implicito. Il GridWorld con una policy casuale va regolarmente in timeout: è normale, assicurati solo di contarlo correttamente.
- **Varianza.** L'MC usa i return completi. Sugli episodi lunghi la varianza è enorme: una sola ricompensa sfortunata alla fine sposta $V(s_0)$ della stessa quantità. I metodi TD (Lezione 04) la riducono con il bootstrapping.
- **Copertura degli stati.** L'MC greedy su un Q appena inizializzato, con pareggi, proverà sempre una sola azione. *Devi* esplorare (ε-greedy, exploring starts, UCB).
- **Policy non stazionarie.** Se $\pi$ cambia (come nel controllo MC), i vecchi return vengono da una policy diversa. L'MC con α costante lo gestisce; l'MC con media campionaria no.
- **Importance sampling off-policy.** I pesi $\pi(a \mid s)/\mu(a \mid s)$ si moltiplicano lungo la traiettoria. La varianza esplode con l'orizzonte. Limitala con l'IS pesato per decisione, oppure passa al TD.

## Usalo

Il ruolo dei metodi Monte Carlo nel 2026:

| Caso d'uso | Perché MC |
|----------|--------|
| Giochi a orizzonte breve (blackjack, poker) | Gli episodi terminano naturalmente; i return sono puliti. |
| Valutazione offline di una policy registrata | Media dei return scontati sulle traiettorie salvate. |
| Monte Carlo Tree Search (AlphaZero) | I rollout MC dalle foglie dell'albero guidano la selezione. |
| Valutazione RL per LLM | Calcola la ricompensa media sui completamenti campionati per una data policy. |
| Stima del baseline in PPO | Il target di advantage $A_t = G_t - V(s_t)$ usa un $G_t$ MC. |
| Insegnare l'RL | L'algoritmo più semplice che funzioni davvero: togli il bootstrapping e vedi il nucleo. |

Gli algoritmi di deep RL moderni (PPO, SAC) interpolano tra MC puro (return completi) e TD puro (bootstrap a un passo) tramite i return a $n$ passi o GAE. Entrambi gli estremi sono istanze dello stesso stimatore.

## Mettilo in produzione

Salva come `outputs/skill-mc-evaluator.md`:

```markdown
---
name: mc-evaluator
description: Evaluate a policy via Monte Carlo rollouts and produce a convergence report with DP-comparison if available.
version: 1.0.0
phase: 9
lesson: 3
tags: [rl, monte-carlo, evaluation]
---

Given an environment (episodic, with reset+step API) and a policy, output:

1. Method. First-visit vs every-visit MC. Reason.
2. Episode budget. Target number, variance diagnostic, expected standard error.
3. Exploration plan. ε schedule (if needed) or exploring starts.
4. Gold-standard comparison. DP-optimal V* if tabular; otherwise a bound from a Q-learning / PPO baseline.
5. Termination check. Max-step cap, timeouts, handling of non-terminating trajectories.

Refuse to run MC on non-episodic tasks without a finite horizon cap. Refuse to report V^π estimates from fewer than 100 episodes per state for tabular tasks. Flag any policy with zero-variance actions as an exploration risk.
```

## Esercizi

1. **Facile.** Implementa la valutazione MC first-visit della policy casuale uniforme sul GridWorld 4×4. Esegui 10.000 episodi. Traccia $V(0,0)$ in funzione del numero di episodi confrontandolo con la risposta della DP.
2. **Medio.** Implementa il controllo MC ε-greedy con $\epsilon \in \lbrace 0.01, 0.1, 0.3 \rbrace$. Confronta il return medio dopo 20.000 episodi. Che forma ha la curva? Dove vive il compromesso bias-varianza?
3. **Difficile.** Implementa l'MC *off-policy* con importance sampling: raccogli dati con la policy casuale uniforme $\mu$, stima $V^\pi$ per la policy ottima deterministica $\pi$. Confronta IS semplice, IS per decisione e IS pesato. Quale ha la varianza più bassa?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Monte Carlo | «Campionamento casuale» | Stimare i valori attesi facendo la media su campioni iid dalla distribuzione. |
| Return $G_t$ | «Ricompensa futura» | Somma delle ricompense scontate dal passo $t$ alla fine dell'episodio: $\sum_{k\ge 0} \gamma^k r_{t+k+1}$. |
| MC first-visit | «Conta ogni stato una volta» | Solo la prima visita in un episodio contribuisce alla stima del valore. |
| MC every-visit | «Usa tutte le visite» | Ogni visita contribuisce; leggermente distorto su campioni finiti, consistente al limite e più efficiente nei campioni. |
| ε-greedy | «Rumore di esplorazione» | Sceglie l'azione greedy con prob. $1-\epsilon$; un'azione casuale con prob. $\epsilon$. |
| Importance sampling | «Correggere il campionamento dalla distribuzione sbagliata» | Riponderare i return con i prodotti $\pi(a \mid s)/\mu(a \mid s)$ per stimare $V^\pi$ da dati di $\mu$. |
| On-policy | «Imparo dai miei dati» | Target policy = behavior policy. MC classico, PPO, SARSA. |
| Off-policy | «Imparo dai dati di qualcun altro» | Target policy ≠ behavior policy. MC con importance sampling, Q-learning, DQN. |

## Letture consigliate

- [Sutton & Barto (2018). Ch. 5 — Monte Carlo Methods](http://incompleteideas.net/book/RLbook2020.pdf) — la trattazione canonica.
- [Singh & Sutton (1996). Reinforcement Learning with Replacing Eligibility Traces](https://link.springer.com/article/10.1007/BF00114726) — analisi di first-visit contro every-visit.
- [Precup, Sutton, Singh (2000). Eligibility Traces for Off-Policy Policy Evaluation](http://incompleteideas.net/papers/PSS-00.pdf) — MC off-policy e controllo della varianza.
- [Mahmood et al. (2014). Weighted Importance Sampling for Off-Policy Learning](https://arxiv.org/abs/1404.6362) — stimatori IS moderni a bassa varianza.
- [Tesauro (1995). TD-Gammon, A Self-Teaching Backgammon Program](https://dl.acm.org/doi/10.1145/203330.203343) — la prima dimostrazione empirica su larga scala di self-play MC/TD che converge a un gioco sovrumano; precursore concettuale di ogni lezione della seconda metà di questa fase.
