# Programmazione dinamica — Policy Iteration e Value Iteration

> La programmazione dinamica è RL con il trucco. Conosci già le funzioni di transizione e di ricompensa: devi solo iterare l'equazione di Bellman finché $V$ o $\pi$ smettono di muoversi. È il benchmark a cui ogni metodo basato sul campionamento cerca di avvicinarsi.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 9 · 01 (MDPs)
**Time:** ~75 minutes

## Il problema

Hai un MDP con un modello noto: puoi interrogare $P(s' \mid s, a)$ e $R(s, a, s')$ per qualsiasi coppia stato-azione. Un gestore di magazzino conosce la distribuzione della domanda. Un gioco da tavolo ha transizioni deterministiche. Un gridworld sono quattro righe di Python. Hai un *modello*.

L'RL model-free (Q-learning, PPO, REINFORCE) è stato inventato per il caso in cui un modello non ce l'hai: puoi solo campionare dall'ambiente. Ma quando ce l'hai, esistono metodi più veloci e migliori: la programmazione dinamica. Bellman li ha progettati nel 1957. Definiscono ancora la correttezza: quando si dice «policy ottima per questo MDP», si intende la policy che restituirebbe la DP.

Ti servono nel 2026 per tre motivi. Primo, ogni ambiente tabulare nella ricerca RL (GridWorld, FrozenLake, CliffWalking) si risolve con la DP per ottenere la policy di riferimento. Secondo, i valori esatti permettono di fare *debug* dei metodi a campionamento: se la stima di Q-learning per $V^{\ast}(s_0)$ differisce del 30% dalla risposta della DP, il tuo Q-learning ha un bug. Terzo, i metodi moderni di offline RL e di pianificazione (MCTS, la ricerca di AlphaZero, il model-based RL della Phase 9 · 10) iterano tutti un backup di Bellman su un modello appreso o dato.

## Il concetto

![Policy iteration e value iteration, affiancate](../assets/dp.svg)

**Due algoritmi, entrambi iterazioni di punto fisso su Bellman.**

**Policy iteration.** Alterna due passi finché la policy smette di cambiare.

1. *Valutazione:* data la policy $\pi$, calcola $V^\pi$ applicando ripetutamente $V(s) \leftarrow \sum_a \pi(a \mid s) \sum_{s',r} P(s',r \mid s,a) [r + \gamma V(s')]$ fino alla convergenza.
2. *Miglioramento:* dato $V^\pi$, rendi $\pi$ greedy rispetto a $V^\pi$: $\pi(s) \leftarrow \arg\max_a \sum_{s',r} P(s',r \mid s,a) [r + \gamma V(s')]$.

La convergenza è garantita perché (a) ogni passo di miglioramento o lascia $\pi$ invariata o aumenta strettamente $V^\pi$ per qualche stato, (b) lo spazio delle policy deterministiche è finito. Di solito converge in ~5–20 iterazioni esterne anche per spazi di stato grandi.

**Value iteration.** Fonde valutazione e miglioramento in un unico sweep. Applica l'equazione di *ottimalità* di Bellman:

```math
V(s) \leftarrow \max_a \sum_{s',r} P(s',r \mid s,a) [r + \gamma V(s')]
```

Ripeti finché $\max_s \lvert V_{\text{new}}(s) - V(s) \rvert < \epsilon$. Alla fine estrai la policy scegliendo l'azione greedy. Per ogni iterazione è strettamente più veloce (nessun ciclo interno di valutazione), ma di solito servono più iterazioni per convergere.

**Generalized policy iteration (GPI).** La cornice unificante. La funzione di valore e la policy sono legate in un ciclo di miglioramento reciproco; qualsiasi metodo che porti entrambe verso la coerenza reciproca (value iteration asincrona, policy iteration modificata, Q-learning, actor-critic, PPO) è un'istanza di GPI.

**Perché $\gamma < 1$ conta.** L'operatore di Bellman è una $\gamma$-contrazione nella norma del sup: $\lVert T V - T V' \rVert_\infty \le \gamma \lVert V - V' \rVert_\infty$. La contrazione implica un unico punto fisso e convergenza geometrica. Se rinunci a $\gamma < 1$ perdi la garanzia: ti serve un orizzonte finito o uno stato terminale assorbente.

```figure
value-iteration-gamma
```

## Costruiscilo

### Passo 1: costruisci il modello MDP del GridWorld

Usa lo stesso GridWorld 4×4 della Lezione 01. Aggiungiamo una variante stocastica: con probabilità `0.1` l'agent scivola in una direzione perpendicolare casuale.

```python
SLIP = 0.1

def transitions(state, action):
    if state == TERMINAL:
        return [(state, 0.0, 1.0)]
    outcomes = []
    for direction, prob in action_probs(action):
        outcomes.append((apply_move(state, direction), -1.0, prob))
    return outcomes
```

`transitions(s, a)` restituisce una lista di `(s', r, p)`. Questo è l'intero modello.

### Passo 2: valutazione della policy

Data una policy `π(s) = {action: prob}`, itera l'equazione di Bellman finché $V$ smette di muoversi:

```python
def policy_evaluation(policy, gamma=0.99, tol=1e-6):
    V = {s: 0.0 for s in states()}
    while True:
        delta = 0.0
        for s in states():
            v = sum(pi_a * sum(p * (r + gamma * V[s_prime])
                              for s_prime, r, p in transitions(s, a))
                   for a, pi_a in policy(s).items())
            delta = max(delta, abs(v - V[s]))
            V[s] = v
        if delta < tol:
            return V
```

### Passo 3: miglioramento della policy

Sostituisci $\pi$ con la policy greedy rispetto a $V$. Se $\pi$ non è cambiata, termina: siamo all'ottimo.

```python
def policy_improvement(V, gamma=0.99):
    new_policy = {}
    for s in states():
        best_a = max(
            ACTIONS,
            key=lambda a: sum(p * (r + gamma * V[s_prime])
                              for s_prime, r, p in transitions(s, a)),
        )
        new_policy[s] = best_a
    return new_policy
```

### Passo 4: mettili insieme

```python
def policy_iteration(gamma=0.99):
    policy = {s: "up" for s in states()}   # arbitrary start
    for _ in range(100):
        V = policy_evaluation(lambda s: {policy[s]: 1.0}, gamma)
        new_policy = policy_improvement(V, gamma)
        if new_policy == policy:
            return V, policy
        policy = new_policy
```

Convergenza tipica su 4×4: 4–6 iterazioni esterne. Restituisce $V^{\ast}(0,0) \approx -6$ e una policy che riduce strettamente il numero di passi.

### Passo 5: value iteration (la versione a un solo ciclo)

```python
def value_iteration(gamma=0.99, tol=1e-6):
    V = {s: 0.0 for s in states()}
    while True:
        delta = 0.0
        for s in states():
            v = max(sum(p * (r + gamma * V[s_prime])
                       for s_prime, r, p in transitions(s, a))
                   for a in ACTIONS)
            delta = max(delta, abs(v - V[s]))
            V[s] = v
        if delta < tol:
            break
    policy = policy_improvement(V, gamma)
    return V, policy
```

Stesso punto fisso, meno righe di codice.

## Insidie

- **Dimenticare di gestire i terminali.** Se applichi Bellman a uno stato assorbente, trova comunque una «migliore azione» che non cambia nulla. Proteggi con `if s == terminal: V[s] = 0`.
- **Convergenza in norma sup contro L2.** Usa `max |V_new - V|`, non la media. La garanzia teorica è sulla norma sup.
- **Aggiornamenti in place contro sincroni.** Aggiornare `V[s]` in place (Gauss-Seidel) converge più in fretta di un dizionario `V_new` separato (Jacobi). Il codice di produzione usa l'in place.
- **Pareggi tra azioni.** Se due azioni hanno lo stesso Q-value, `argmax` può risolvere il pareggio in modo diverso a ogni iterazione, facendo oscillare il controllo «policy stabile». Usa uno spareggio stabile (la prima azione in un ordine fisso).
- **Esplosione dello spazio degli stati.** La DP costa $O(\lvert S \rvert \cdot \lvert A \rvert)$ per sweep. Funziona fino a ~10⁷ stati. Oltre, serve l'approssimazione di funzione (Phase 9 · 05 in poi).

## Usalo

Nel 2026 la DP è il riferimento di correttezza e il ciclo interno dei planner:

| Caso d'uso | Metodo |
|----------|--------|
| Risolvere esattamente un piccolo MDP tabulare | Value iteration (più semplice) o policy iteration (meno passi esterni) |
| Verificare un'implementazione di Q-learning / PPO | Confrontare con il $V^{\ast}$ ottimo della DP su un ambiente giocattolo |
| RL model-based (Phase 9 · 10) | Backup di Bellman su un modello di transizione appreso |
| Pianificazione in AlphaZero / MuZero | Monte Carlo Tree Search = backup di Bellman asincrono |
| Offline RL (CQL, IQL) | Q-iteration conservativa: DP con una penalità sulle azioni OOD |

Ogni volta che qualcuno dice «la funzione di valore ottima», intende «il punto fisso della DP». Quando vedi $V^{\ast}$ o $Q^{\ast}$ in un paper, immagina questo ciclo.

## Mettilo in produzione

Salva come `outputs/skill-dp-solver.md`:

```markdown
---
name: dp-solver
description: Solve a small tabular MDP exactly via policy iteration or value iteration. Report convergence behavior.
version: 1.0.0
phase: 9
lesson: 2
tags: [rl, dynamic-programming, bellman]
---

Given an MDP with a known model, output:

1. Choice. Policy iteration vs value iteration. Reason tied to |S|, |A|, γ.
2. Initialization. V_0, starting policy. Convergence sensitivity.
3. Stopping. Sup-norm tolerance ε. Expected number of sweeps.
4. Verification. V*(s_0) computed exactly. Greedy policy extracted.
5. Use. How this baseline will be used to debug/evaluate sampling-based methods.

Refuse to run DP on state spaces > 10⁷. Refuse to claim convergence without a sup-norm check. Flag any γ ≥ 1 on an infinite-horizon task as a guarantee violation.
```

## Esercizi

1. **Facile.** Esegui la value iteration sul GridWorld 4×4 con $\gamma \in \lbrace 0.9, 0.99 \rbrace$. Quanti sweep servono perché $\max \lvert \Delta V \rvert < 10^{-6}$? Stampa $V^{\ast}$ come griglia 4×4.
2. **Medio.** Confronta policy iteration e value iteration sul GridWorld *stocastico* (probabilità di scivolamento `0.1`). Conta: sweep, tempo reale, $V^{\ast}(0,0)$ finale. Quale converge più in fretta in iterazioni? E in tempo reale?
3. **Difficile.** Costruisci la policy iteration modificata: nel passo di valutazione esegui solo $k$ sweep invece di arrivare a convergenza. Traccia l'errore su $V^{\ast}(0,0)$ in funzione di $k$ per $k \in \lbrace 1, 2, 5, 10, 50 \rbrace$. Cosa ti dice la curva sul compromesso tra valutazione e miglioramento?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Policy iteration | «Un algoritmo di DP» | Alternanza di valutazione ($V^\pi$) e miglioramento ($\pi$ greedy rispetto a $V^\pi$) finché la policy smette di cambiare. |
| Value iteration | «DP più veloce» | Backup di ottimalità di Bellman applicato in un solo sweep; converge geometricamente a $V^{\ast}$. |
| Operatore di Bellman | «La ricorsione» | $(T V)(s) = \max_a \sum P (r + \gamma V(s'))$; una $\gamma$-contrazione nella norma sup. |
| Contrazione | «Perché la DP converge» | Qualsiasi operatore $T$ con $\lVert T x - T y \rVert \le \gamma \lVert x - y \rVert$ ha un unico punto fisso. |
| GPI | «Tutto è DP» | Generalized Policy Iteration: qualsiasi metodo che porta $V$ e $\pi$ alla coerenza reciproca. |
| Aggiornamento sincrono | «Stile Jacobi» | Usa il vecchio $V$ per tutto lo sweep; si analizza bene ma è più lento. |
| Aggiornamento in place | «Stile Gauss-Seidel» | Usa $V$ man mano che viene aggiornato; in pratica converge più in fretta. |

## Letture consigliate

- [Sutton & Barto (2018). Ch. 4 — Dynamic Programming](http://incompleteideas.net/book/RLbook2020.pdf) — la presentazione canonica di policy iteration e value iteration.
- [Bertsekas (2019). Reinforcement Learning and Optimal Control](http://www.athenasc.com/rlbook_athena.html) — trattazione rigorosa degli argomenti di contrazione.
- [Puterman (2005). Markov Decision Processes](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316887) — la policy iteration modificata e la sua analisi di convergenza.
- [Howard (1960). Dynamic Programming and Markov Processes](https://mitpress.mit.edu/9780262582300/dynamic-programming-and-markov-processes/) — il paper originale sulla policy iteration.
- [Bertsekas & Tsitsiklis (1996). Neuro-Dynamic Programming](http://www.athenasc.com/ndpbook.html) — il ponte dalla DP alla DP approssimata / deep RL usato da ogni lezione successiva.
