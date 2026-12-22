# Differenza temporale: Q-Learning e SARSA

> Monte Carlo aspetta la fine dell'episodio. TD aggiorna dopo ogni passo, facendo bootstrapping sulla stima del valore successivo. Q-learning è off-policy e ottimista; SARSA è on-policy e prudente. Entrambi stanno in una riga di codice. Entrambi sono alla base di ogni metodo di deep RL di questa fase.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 9 · 01 (MDPs), Phase 9 · 02 (Dynamic Programming), Phase 9 · 03 (Monte Carlo)
**Time:** ~75 minutes

## Il problema

Monte Carlo funziona, ma ha due richieste costose. Ha bisogno di episodi che terminano e aggiorna solo quando il ritorno finale è disponibile. Se il tuo episodio dura 1,000 passi, MC aspetta 1,000 passi prima di aggiornare qualsiasi cosa. Ha alta varianza, basso bias ed è lento in pratica.

La programmazione dinamica ha il profilo opposto (backup con bootstrapping a varianza zero), ma richiede un modello noto.

L'apprendimento per differenza temporale (temporal difference, TD) sta nel mezzo. Da una singola transizione $(s, a, r, s')$ costruisci un target a un passo $r + \gamma V(s')$ e sposti $V(s)$ un po' verso di esso. Nessun modello. Nessun episodio completo. C'è un bias, perché a destra usi una $V$ approssimata, ma la varianza è molto più bassa che in MC e gli aggiornamenti sono online fin dal primo passo.

Questo è il perno su cui gira tutto l'RL moderno: DQN, A2C, PPO, SAC. Il resto della Fase 9 è fatto di strati di approssimazione di funzione e di trucchi costruiti sopra l'aggiornamento TD a un passo che scriverai in questa lezione.

## Il concetto

![Q-learning contro SARSA: max off-policy contro Q(s', a') on-policy](../assets/td.svg)

**L'aggiornamento TD(0) per V:**

```math
V(s) \leftarrow V(s) + \alpha [r + \gamma V(s') - V(s)]
```

La quantità tra parentesi quadre è l'errore TD $\delta = r + \gamma V(s') - V(s)$. È l'analogo online di $G_t - V(s_t)$ in MC. La convergenza richiede un $\alpha$ che soddisfi le condizioni di Robbins-Monro ($\sum \alpha = \infty$, $\sum \alpha^2 < \infty$) e che tutti gli stati vengano visitati infinite volte.

**Q-learning.** Un metodo TD off-policy per il controllo:

```math
Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma \max_{a'} Q(s', a') - Q(s, a)]
```

Il `max` presuppone che da $s'$ in poi venga seguita la policy *greedy*, qualunque azione l'agent compia davvero. Questo disaccoppiamento fa sì che Q-learning impari $Q^{\ast}$ mentre l'agent esplora con ε-greedy. Mnih et al. (2015) l'hanno trasformato nel deep Q-learning su Atari (Lezione 05).

**SARSA.** Un metodo TD on-policy:

```math
Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma Q(s', a') - Q(s, a)]
```

Il nome viene dalla tupla $(s, a, r, s', a')$. SARSA usa l'azione $a'$ che l'agent compie *davvero* dopo, non l'`argmax` greedy. Converge a $Q^\pi$ per qualunque policy ε-greedy $\pi$ sia in esecuzione, che nel limite $\epsilon \to 0$ diventa $Q^{\ast}$.

**La differenza nel cliff-walking.** Nel classico compito del cliff-walking (cadere dalla scogliera = ricompensa -100), Q-learning impara il percorso ottimo lungo il bordo della scogliera, ma durante l'esplorazione ogni tanto prende la penalità. SARSA impara un percorso più sicuro, a un passo di distanza dalla scogliera, perché incorpora il rumore dell'esplorazione nei suoi Q-value. Con l'addestramento, entrambi diventano ottimi per $\epsilon \to 0$. In pratica la differenza conta: quando l'esplorazione avviene davvero durante il deploy, il comportamento di SARSA è più conservativo.

**Expected SARSA.** Sostituisci $Q(s', a')$ con il suo valore atteso sotto $\pi$:

```math
Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma \sum_{a'} \pi(a' \mid s') Q(s', a') - Q(s, a)]
```

Varianza più bassa di SARSA (nessun campione di $a'$), stesso target on-policy. Nei libri di testo moderni è spesso la scelta predefinita.

**TD a n passi e TD(λ).** Interpolano tra TD(0) e MC aspettando $n$ passi prima del bootstrapping. $n=1$ è TD, $n=\infty$ è MC. TD(λ) fa la media su tutti gli $n$ con pesi geometrici $(1-\lambda)\lambda^{n-1}$. La maggior parte del deep RL usa un $n$ tra 3 e 20.

```figure
qlearning-gridworld
```

## Costruiscilo

### Passo 1: SARSA con policy ε-greedy

```python
def sarsa(env, episodes, alpha=0.1, gamma=0.99, epsilon=0.1):
    Q = defaultdict(lambda: {a: 0.0 for a in ACTIONS})

    def choose(s):
        if random() < epsilon:
            return choice(ACTIONS)
        return max(Q[s], key=Q[s].get)

    for _ in range(episodes):
        s = env.reset()
        a = choose(s)
        while True:
            s_next, r, done = env.step(s, a)
            a_next = choose(s_next) if not done else None
            target = r + (gamma * Q[s_next][a_next] if not done else 0.0)
            Q[s][a] += alpha * (target - Q[s][a])
            if done:
                break
            s, a = s_next, a_next
    return Q
```

Otto righe. L'*unica* differenza rispetto a Q-learning è la riga del target.

### Passo 2: Q-learning

```python
def q_learning(env, episodes, alpha=0.1, gamma=0.99, epsilon=0.1):
    Q = defaultdict(lambda: {a: 0.0 for a in ACTIONS})
    for _ in range(episodes):
        s = env.reset()
        while True:
            a = choose(s, Q, epsilon)
            s_next, r, done = env.step(s, a)
            target = r + (gamma * max(Q[s_next].values()) if not done else 0.0)
            Q[s][a] += alpha * (target - Q[s][a])
            if done:
                break
            s = s_next
    return Q
```

Il `max` disaccoppia il target dal comportamento. Quel singolo simbolo è la differenza tra on-policy e off-policy.

### Passo 3: curve di apprendimento

Registra il ritorno medio ogni 100 episodi. Q-learning converge più in fretta sulla GridWorld semplice e deterministica; SARSA è più conservativo nel cliff-walking. Sulla GridWorld 4×4 in `code/main.py`, entrambi sono quasi ottimi dopo ~2,000 episodi con $\alpha=0.1, \epsilon=0.1$.

### Passo 4: confronto con la verità della DP

Esegui la value iteration (Lezione 02) per ottenere $Q^{\ast}$. Controlla $\max_{s,a} \lvert Q_{\text{learned}}(s,a) - Q^{\ast}(s,a) \rvert$. Un agent TD tabellare in salute arriva entro `~0.5` sulla GridWorld 4×4 dopo 10,000 episodi.

## Insidie

- **I valori Q iniziali contano.** Un'inizializzazione ottimista ($Q = 0$ per un compito con ricompense negative) incoraggia l'esplorazione. Un'inizializzazione pessimista può intrappolare per sempre una policy greedy.
- **Schedule di α.** Un $\alpha$ costante va bene per problemi non stazionari. Un $\alpha_n = 1/n$ decrescente garantisce la convergenza in teoria, ma in pratica è troppo lento: fissa $\alpha$ in `[0.05, 0.3]` e tieni d'occhio la curva di apprendimento.
- **Schedule di ε.** Parti alto ($\epsilon=1.0$) e scendi fino a $\epsilon=0.05$. "GLIE" (greedy in the limit with infinite exploration, cioè greedy al limite con esplorazione infinita) è la condizione di convergenza.
- **Bias del max in Q-learning.** L'operatore `max` è distorto verso l'alto quando $Q$ è rumoroso. Questo porta a sovrastima: il Double Q-learning di Hasselt (usato da DDQN nella Lezione 05) lo corregge con due tabelle Q.
- **Episodi che non terminano.** TD può imparare senza stati terminali, ma devi limitare il numero di passi oppure gestire correttamente il bootstrap al limite. La prassi standard: tratta il limite come non terminale e continua a fare bootstrapping.
- **Hashing degli stati.** Se gli stati sono tuple o tensori, usa una chiave hashable (tupla, non lista; tupla di float arrotondati, non grezzi).

## Usalo

Il panorama TD nel 2026:

| Compito | Metodo | Motivo |
|------|--------|--------|
| Piccoli ambienti tabellari | Q-learning | Impara direttamente la policy ottima. |
| On-policy critico per la sicurezza | SARSA / Expected SARSA | Conservativo durante l'esplorazione. |
| Stato ad alta dimensionalità | DQN (Phase 9 · 05) | Funzione Q come rete neurale, con replay e target net. |
| Azioni continue | SAC / TD3 (Phase 9 · 07) | Aggiornamento TD su una Q-network; una policy net emette le azioni. |
| RL per LLM (basato su reward model) | PPO / GRPO (Phase 9 · 08, 12) | Actor-critic con vantaggio in stile TD tramite GAE. |
| RL offline | CQL / IQL (Phase 9 · 08) | Q-learning con regolarizzazione conservativa. |

Il novanta per cento dell'"RL" di cui leggi nei paper del 2026 è un'elaborazione di Q-learning o SARSA. Fatti entrare l'aggiornamento tabellare nelle dita prima di andare più a fondo.

## Mettilo in produzione

Salva come `outputs/skill-td-agent.md`:

```markdown
---
name: td-agent
description: Pick between Q-learning, SARSA, Expected SARSA for a tabular or small-feature RL task.
version: 1.0.0
phase: 9
lesson: 4
tags: [rl, td-learning, q-learning, sarsa]
---

Given a tabular or small-feature environment, output:

1. Algorithm. Q-learning / SARSA / Expected SARSA / n-step variant. One-sentence reason tied to on-policy vs off-policy and variance.
2. Hyperparameters. α, γ, ε, decay schedule.
3. Initialization. Q_0 value (optimistic vs zero) and justification.
4. Convergence diagnostic. Target learning curve, `|Q - Q*|` check if DP is possible.
5. Deployment caveat. How will exploration behave at inference? Is SARSA's conservatism needed?

Refuse to apply tabular TD to state spaces > 10⁶. Refuse to ship a Q-learning agent without a max-bias caveat. Flag any agent trained with ε held at 1.0 throughout (no exploitation phase).
```

## Esercizi

1. **Facile.** Implementa Q-learning e SARSA sulla GridWorld 4×4. Traccia le curve di apprendimento (ritorno medio ogni 100 episodi) per 2,000 episodi. Chi converge più in fretta?
2. **Medio.** Costruisci un ambiente di cliff-walking (4×12, l'ultima riga è la scogliera con ricompensa -100 e ritorno alla partenza). Confronta le policy finali di Q-learning e SARSA. Fai uno screenshot dei percorsi che seguono. Quale passa più vicino alla scogliera?
3. **Difficile.** Implementa il Double Q-learning. Su una GridWorld con ricompense rumorose (rumore gaussiano $\sigma=5$ aggiunto alla ricompensa di ogni passo), mostra che Q-learning sovrastima $V^{\ast}(0,0)$ di una quantità significativa mentre il Double Q-learning no.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Errore TD | "Il segnale di aggiornamento" | $\delta = r + \gamma V(s') - V(s)$, il residuo con bootstrapping. |
| TD(0) | "TD a un passo" | Aggiorna dopo ogni transizione usando solo la stima dello stato successivo. |
| Q-learning | "RL off-policy di base" | Aggiornamento TD con `max` sulle azioni dello stato successivo; impara $Q^{\ast}$ qualunque sia la policy di comportamento. |
| SARSA | "Q-learning on-policy" | Aggiornamento TD che usa l'azione successiva effettiva; impara $Q^\pi$ per la policy ε-greedy π corrente. |
| Expected SARSA | "Il SARSA a bassa varianza" | Sostituisce $a'$ campionato con il suo valore atteso sotto π. |
| GLIE | "Lo schedule di esplorazione corretto" | Greedy in the Limit with Infinite Exploration; serve per la convergenza di Q-learning. |
| Bootstrapping | "Usare la stima corrente nel target" | Ciò che distingue TD da MC. Fonte di bias, ma con un'enorme riduzione della varianza. |
| Bias di massimizzazione | "Q-learning sovrastima" | Il `max` su stime rumorose è distorto verso l'alto; si corregge con il Double Q-learning. |

## Letture consigliate

- [Watkins & Dayan (1992). Q-learning](https://link.springer.com/article/10.1007/BF00992698): il paper originale con la dimostrazione di convergenza.
- [Sutton & Barto (2018). Cap. 6 — Temporal-Difference Learning](http://incompleteideas.net/book/RLbook2020.pdf): TD(0), SARSA, Q-learning, Expected SARSA.
- [Hasselt (2010). Double Q-learning](https://papers.nips.cc/paper_files/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html): la correzione del bias di massimizzazione.
- [Seijen, Hasselt, Whiteson, Wiering (2009). A Theoretical and Empirical Analysis of Expected SARSA](https://ieeexplore.ieee.org/document/4927542): la motivazione di Expected SARSA.
- [Rummery & Niranjan (1994). On-line Q-learning using connectionist systems](https://www.researchgate.net/publication/2500611_On-Line_Q-Learning_Using_Connectionist_Systems): il paper che ha introdotto SARSA (allora chiamato "modified connectionist Q-learning").
- [Sutton & Barto (2018). Cap. 7 — n-step Bootstrapping](http://incompleteideas.net/book/RLbook2020.pdf): generalizza TD(0) a TD(n), il percorso che porta da Q-learning alle eligibility trace e, più avanti, alla GAE in PPO.
