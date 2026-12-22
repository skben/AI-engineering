# Multi-Agent RL

> L'RL a singolo agent assume che l'ambiente sia stazionario. Metti due agent che apprendono nello stesso mondo e questa assunzione cade: ogni agent fa parte dell'ambiente dell'altro, ed entrambi cambiano. Il multi-agent RL è l'insieme di accorgimenti che fanno convergere l'apprendimento quando l'assunzione di Markov non vale più.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 9 · 04 (Q-learning), Phase 9 · 06 (REINFORCE), Phase 9 · 07 (Actor-Critic)
**Time:** ~45 minutes

## Il problema

Un robot che impara a muoversi in una stanza è un problema di RL a singolo agent. Una squadra di calcio no. AlphaStar contro gli avversari di StarCraft no. Un mercato di agent che fanno offerte no. Due auto che si accordano a un incrocio con stop in ogni direzione no. Molti problemi del mondo reale, con tanti agent contro tanti, non lo sono.

In ogni scenario multi-agent, dal punto di vista di un singolo agent, gli altri agent *fanno parte* dell'ambiente. Mentre apprendono e cambiano comportamento, l'ambiente diventa non stazionario. La proprietà di Markov, «lo stato successivo dipende solo dallo stato corrente e dalla mia azione», viene violata perché lo stato successivo dipende anche da ciò che hanno scelto gli *altri* agent, e le loro policy sono bersagli mobili.

Questo manda in crisi le dimostrazioni di convergenza tabulari (la garanzia del Q-learning assume un ambiente stazionario). Mette in crisi anche il deep RL ingenuo: gli agent si inseguono in cicli e non convergono mai a una policy stabile. Servono tecniche specifiche per il multi-agent: addestramento centralizzato / esecuzione decentralizzata, baseline controfattuali, league play, self-play.

Applicazioni nel 2026: sciami di robot, instradamento del traffico, flotte di veicoli autonomi, simulatori di mercato, sistemi LLM multi-agent (Phase 16) e qualunque gioco con più di un giocatore intelligente.

## Il concetto

![Four MARL regimes: indep, centralized critic, self-play, league](../assets/marl.svg)

**Formalismo: Markov Game.** Una generalizzazione dell'MDP: stati $S$, un'azione congiunta $a = (a_1, \ldots, a_n)$, transizione $P(s' \mid s, a)$ e ricompense per agent $R_i(s, a, s')$. Ogni agent $i$ massimizza il proprio ritorno con la propria policy $\pi_i$. Se le ricompense sono identiche, il gioco è **completamente cooperativo**. Se è a somma zero, è **avversario**. Se è misto, è **a somma generale**.

**Sfide principali:**

- **Non stazionarietà.** $P(s' \mid s, a_i)$ dal punto di vista dell'agent $i$ dipende da $\pi_{-i}$, che sta cambiando.
- **Credit assignment.** Con una ricompensa condivisa, quale agent l'ha causata?
- **Coordinamento dell'esplorazione.** Gli agent devono esplorare strategie complementari, non esplorare in modo ridondante lo stesso stato.
- **Scalabilità.** Lo spazio delle azioni congiunte cresce in modo esponenziale in $n$.
- **Osservabilità parziale.** Ogni agent vede solo la propria osservazione; lo stato globale è nascosto.

**Quattro regimi dominanti:**

**1. Independent Q-learning / independent PPO (IQL, IPPO).** Ogni agent impara la propria Q o la propria policy, trattando gli altri come parte dell'ambiente. Semplice, a volte funziona (soprattutto con l'experience replay che agisce da trucco di modellazione dell'agent, uno smoothing). Convergenza teorica: nessuna. In pratica: va bene per compiti debolmente accoppiati, male per quelli strettamente accoppiati.

**2. Addestramento centralizzato, esecuzione decentralizzata (CTDE).** Il paradigma moderno più comune. Ogni agent ha una propria *policy* $\pi_i$ che dipende dall'osservazione locale $o_i$: esecuzione decentralizzata standard al deploy. Durante l'*addestramento*, un critic centralizzato $Q(s, a_1, \ldots, a_n)$ dipende dallo stato globale completo e dall'azione congiunta. Esempi:
- **MADDPG** (Lowe et al. 2017): DDPG con un critic centralizzato per ogni agent.
- **COMA** (Foerster et al. 2017): baseline controfattuale. Chiede «quale sarebbe stata la mia ricompensa se avessi scelto l'azione $a'$?» e così isola il mio contributo.
- **MAPPO** / **IPPO** con critic condiviso (Yu et al. 2022): PPO con una funzione di valore centralizzata. Dominante nel 2026 per il MARL cooperativo.
- **QMIX** (Rashid et al. 2018): scomposizione del valore, $Q_{\text{tot}}(s, a) = f(Q_1(s, a_1), \ldots, Q_n(s, a_n))$ con mixing monotono.

**3. Self-play.** Due copie dello stesso agent giocano l'una contro l'altra. La policy dell'avversario *è* la mia policy, da uno snapshot passato. AlphaGo / AlphaZero / MuZero. OpenAI Five. Funziona meglio per i giochi a somma zero; il segnale di addestramento è simmetrico.

**4. League play.** Un'estensione del self-play ad ambienti a somma generale / avversari: si mantiene una popolazione di policy passate e correnti, si campiona un avversario dalla lega e ci si allena contro di lui. Aggiunge gli exploiter (specializzati nel battere il migliore corrente) e i main exploiter (specializzati nel battere gli exploiter). AlphaStar (StarCraft II). Serve quando il gioco ammette cicli di strategie tipo «sasso-carta-forbici».

**Comunicazione.** Permetti agli agent di scambiarsi messaggi appresi $m_i$. Funziona in contesti cooperativi. Foerster et al. (2016) hanno mostrato che la comunicazione differenziabile tra agent si può addestrare end-to-end. Gli odierni sistemi multi-agent basati su LLM (Phase 16) comunicano in sostanza in linguaggio naturale.

```figure
f3-marl-orbit
```

## Costruiscilo

Questa lezione usa un GridWorld 6×6 con due agent cooperativi. Partono da angoli opposti e devono raggiungere un obiettivo condiviso. Ricompensa condivisa: `-1` per passo finché uno dei due agent si sta ancora muovendo, `+10` quando arrivano entrambi. Vedi `code/main.py`.

### Passo 1: l'ambiente multi-agent

```python
class CoopGridWorld:
    def __init__(self):
        self.size = 6
        self.goal = (5, 5)

    def reset(self):
        return ((0, 0), (5, 0))  # two agents

    def step(self, state, actions):
        a1, a2 = state
        new1 = move(a1, actions[0])
        new2 = move(a2, actions[1])
        done = (new1 == self.goal) and (new2 == self.goal)
        reward = 10.0 if done else -1.0
        return (new1, new2), reward, done
```

Lo spazio delle azioni *congiunte* è `|A|² = 16`. Lo stato globale è fatto di due posizioni.

### Passo 2: independent Q-learning

Ogni agent usa una propria Q-table indicizzata sullo stato congiunto. A ogni passo: entrambi scelgono azioni ε-greedy, si raccoglie la transizione congiunta e ciascuno aggiorna la propria Q con la ricompensa condivisa.

```python
def independent_q(env, episodes, alpha, gamma, epsilon):
    Q1, Q2 = defaultdict(default_q), defaultdict(default_q)
    for _ in range(episodes):
        s = env.reset()
        done = False
        while not done:
            a1 = epsilon_greedy(Q1, s, epsilon)
            a2 = epsilon_greedy(Q2, s, epsilon)
            s_next, r, done = env.step(s, (a1, a2))
            if done:
                Q1[s][a1] += alpha * (r - Q1[s][a1])
                Q2[s][a2] += alpha * (r - Q2[s][a2])
                break
            target1 = r + gamma * max(Q1[s_next].values())
            target2 = r + gamma * max(Q2[s_next].values())
            Q1[s][a1] += alpha * (target1 - Q1[s][a1])
            Q2[s][a2] += alpha * (target2 - Q2[s][a2])
            s = s_next
```

Funziona su questo compito perché le ricompense sono dense e allineate. Fallisce sui compiti strettamente accoppiati (per esempio quando un agent deve *aspettare* l'altro).

### Passo 3: Q centralizzata con aggiornamento a valore scomposto

Usa un'unica Q sulle azioni congiunte $Q(s, a_1, a_2)$. Aggiornala dalla ricompensa condivisa. Decentralizza in esecuzione marginalizzando: $\pi_i(s) = \arg\max_{a_i} \max_{a_{-i}} Q(s, a_1, a_2)$. Si scambia lo spazio delle azioni congiunte, esponenziale, con una visione globale *corretta*.

### Passo 4: self-play semplice (2 agent avversari)

Stesso agent, due ruoli. Addestra l'agent A contro l'agent B; dopo $K$ episodi, copia i pesi di A in B. Addestramento simmetrico, progresso coerente. La ricetta di AlphaZero in miniatura.

## Insidie

- **Replay non stazionario.** L'experience replay con agent indipendenti è peggio che nel singolo agent, perché le vecchie transizioni sono state generate da avversari ormai obsoleti. Rimedio: rietichettare o pesare per recenza.
- **Ambiguità nel credit assignment.** Ricompensa condivisa dopo un episodio lungo; nessun modo chiaro di dire quale agent abbia contribuito. Rimedio: baseline controfattuali (COMA) o reward shaping per agent.
- **Deriva della policy / inseguimento.** La migliore risposta di ogni agent cambia a ogni aggiornamento degli altri. Rimedio: critic centralizzato, learning rate bassi o congelare un agent alla volta.
- **Reward hacking tramite coordinamento.** Gli agent trovano exploit coordinati che il progettista non aveva previsto. Gli agent d'asta convergono a offrire zero. Rimedio: progettazione attenta della ricompensa, vincoli comportamentali.
- **Ridondanza nell'esplorazione.** Entrambi gli agent esplorano le stesse coppie stato-azione. Rimedio: bonus di entropia per agent o condizionamento sul ruolo.
- **Cicli nella lega.** Il self-play puro può rimanere bloccato in un ciclo di dominanza. Rimedio: league play con avversari diversificati.
- **Esplosione dei campioni.** `n` agent × spazio degli stati × azioni congiunte. Si approssima con l'approssimazione di funzione; spazi delle azioni fattorizzati (una testa di output della policy per agent).

## Usalo

La mappa delle applicazioni MARL nel 2026:

| Dominio | Metodo | Note |
|--------|--------|-------|
| Navigazione / manipolazione cooperativa | MAPPO / QMIX | CTDE; critic condiviso + actor decentralizzati. |
| Giochi a due giocatori (scacchi, Go, poker) | Self-play con MCTS (AlphaZero) | Somma zero; addestramento simmetrico. |
| Multigiocatore complesso (Dota, StarCraft) | League play + preaddestramento per imitazione | OpenAI Five, AlphaStar. |
| Flotte di veicoli autonomi | CTDE MAPPO / PPO con attenzione | Osservazioni parziali; dimensioni di squadra variabili. |
| Mercati d'asta | Equilibrio teorico dei giochi + RL | Mean-field RL quando `n` → ∞. |
| Sistemi LLM multi-agent (Phase 16) | Comunicazione in linguaggio naturale + condizionamento sul ruolo | Ciclo RL al livello di pianificazione dell'agent. |

Nel 2026 l'area di maggiore crescita del MARL è quella basata su LLM: sciami di agent a modello linguistico che negoziano, dibattono, costruiscono software. L'RL compare come ottimizzazione delle preferenze su output a livello di *traiettoria*, non di token (Phase 16 · 03).

## Mettilo in produzione

Salva come `outputs/skill-marl-architect.md`:

```markdown
---
name: marl-architect
description: Pick the right multi-agent RL regime (IPPO, CTDE, self-play, league) for a given task.
version: 1.0.0
phase: 9
lesson: 10
tags: [rl, multi-agent, marl, self-play]
---

Given a task with `n` agents, output:

1. Regime classification. Cooperative / adversarial / general-sum. Justify.
2. Algorithm. IPPO / MAPPO / QMIX / self-play / league. Reason tied to coupling tightness and reward structure.
3. Information access. Centralized training (what global info goes to the critic)? Decentralized execution?
4. Credit assignment. Counterfactual baseline, value decomposition, or reward shaping.
5. Exploration plan. Per-agent entropy, population-based training, or league.

Refuse independent Q-learning on tightly-coupled cooperative tasks. Refuse to recommend self-play for general-sum with cycle risks. Flag any MARL pipeline without a fixed-opponent eval (cherry-picked self-play numbers are common).
```

## Esercizi

1. **Facile.** Addestra l'independent Q-learning sul GridWorld cooperativo a 2 agent. Quanti episodi servono perché il ritorno medio superi 0? Traccia la curva di apprendimento congiunta.
2. **Medio.** Aggiungi un compito di «coordinamento»: l'obiettivo si raggiunge solo se entrambi gli agent ci mettono piede nello stesso turno. La Q indipendente converge ancora? Cosa si rompe?
3. **Difficile.** Implementa un critic centralizzato per un addestramento in stile MAPPO e confronta la velocità di convergenza con PPO indipendente sul compito di coordinamento.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Markov game | «MDP multi-agent» | $(S, A_1, \ldots, A_n, P, R_1, \ldots, R_n)$; ogni agent ha la propria ricompensa. |
| CTDE | «Addestramento centralizzato, esecuzione decentralizzata» | Critic congiunto in fase di addestramento; la policy di ogni agent usa solo le osservazioni locali. |
| IPPO | «PPO indipendente» | Ogni agent esegue PPO separatamente. Baseline semplice; spesso sottovalutata. |
| MAPPO | «PPO multi-agent» | PPO con una funzione di valore centralizzata condizionata sullo stato globale. |
| QMIX | «Scomposizione monotona del valore» | $Q_{\text{tot}} = f_{\text{monotone}}(Q_1, \ldots, Q_n)$ permette un argmax decentralizzato. |
| COMA | «Multi-agent controfattuale» | Vantaggio = la mia Q meno la Q attesa marginalizzando sulla mia azione. |
| Self-play | «L'agent contro il suo passato» | Un solo agent, due ruoli; standard per i giochi a somma zero. |
| League play | «Addestramento a popolazione» | Si conservano le policy passate e si campionano gli avversari dal pool; gestisce i cicli di strategie. |

## Letture consigliate

- [Lowe et al. (2017). Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments (MADDPG)](https://arxiv.org/abs/1706.02275) — CTDE con un critic centralizzato.
- [Foerster et al. (2017). Counterfactual Multi-Agent Policy Gradients (COMA)](https://arxiv.org/abs/1705.08926) — baseline controfattuali per il credit assignment.
- [Rashid et al. (2018). QMIX: Monotonic Value Function Factorisation](https://arxiv.org/abs/1803.11485) — scomposizione del valore con monotonicità.
- [Yu et al. (2022). The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games (MAPPO)](https://arxiv.org/abs/2103.01955) — PPO è sorprendentemente forte per il MARL.
- [Vinyals et al. (2019). Grandmaster level in StarCraft II using multi-agent reinforcement learning (AlphaStar)](https://www.nature.com/articles/s41586-019-1724-z) — league play su larga scala.
- [Silver et al. (2017). Mastering the game of Go without human knowledge (AlphaGo Zero)](https://www.nature.com/articles/nature24270) — self-play puro nei giochi a somma zero.
- [Sutton & Barto (2018). Ch. 15 — Neuroscience & Ch. 17 — Frontiers](http://incompleteideas.net/book/RLbook2020.pdf) — include la breve trattazione del libro sugli scenari multi-agent e sul problema della non stazionarietà che il CTDE vuole risolvere.
- [Zhang, Yang & Başar (2021). Multi-Agent Reinforcement Learning: A Selective Overview](https://arxiv.org/abs/1911.10635) — rassegna sul MARL cooperativo, competitivo e misto, con risultati di convergenza.
