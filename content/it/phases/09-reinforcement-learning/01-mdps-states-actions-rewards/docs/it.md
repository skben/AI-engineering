# MDP, stati, azioni e ricompense

> Un processo decisionale di Markov è fatto di cinque elementi: stati, azioni, transizioni, ricompense e uno sconto. Tutto l'RL — Q-learning, PPO, DPO, GRPO — ottimizza su questa struttura. Impara questa forma una volta sola e capirai il resto dell'apprendimento per rinforzo quasi gratis.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1 · 06 (Probability & Distributions), Phase 2 · 01 (ML Taxonomy)
**Time:** ~45 minutes

## Il problema

Stai scrivendo un bot per gli scacchi. Oppure un pianificatore di magazzino. Oppure un agent di trading. Oppure il ciclo PPO che addestra un modello di ragionamento. Quattro domini diversi e un fatto sorprendente: tutti e quattro si riducono allo stesso oggetto matematico.

L'apprendimento supervisionato ti dà coppie `(x, y)` e ti chiede di adattare una funzione. L'apprendimento per rinforzo non ti dà etichette: solo un flusso di stati, le azioni che hai scelto e una ricompensa scalare. La mossa ha vinto la partita? La decisione di rifornimento ha fatto risparmiare? L'operazione ha generato profitto? Il token appena prodotto dall'LLM ha portato a una ricompensa più alta da parte del giudice?

Non puoi imparare da questo flusso finché non lo formalizzi. «Ciò che ho visto», «ciò che ho fatto», «ciò che è successo dopo», «quanto è stato buono» devono diventare oggetti su cui si può ragionare. Questa formalizzazione è un processo decisionale di Markov (Markov Decision Process, MDP). Ogni algoritmo di RL di questa fase, compresi i cicli RLHF e GRPO alla fine, ottimizza su questa struttura.

## Il concetto

![Processo decisionale di Markov: stati, azioni, transizioni, ricompense, sconto](../assets/mdp.svg)

**I cinque oggetti.**

- **Stati** $S$. Tutto ciò che serve all'agent per decidere. In GridWorld, la cella. Negli scacchi, la scacchiera. In un LLM, la finestra di contesto più l'eventuale memoria.
- **Azioni** $A$. Le scelte. Muoversi su/giù/sinistra/destra. Giocare una mossa. Emettere un token.
- **Transizioni** $P(s' \mid s, a)$. Dati lo stato $s$ e l'azione $a$, la distribuzione sullo stato successivo. Deterministiche negli scacchi, stocastiche nella gestione del magazzino, quasi deterministiche nella decodifica di un LLM.
- **Ricompense** $R(s, a, s')$. Il segnale scalare. Vittoria = +1, sconfitta = -1. Ricavi meno costi. Il termine del rapporto di log-verosimiglianza in GRPO.
- **Sconto** $\gamma \in [0, 1)$. Quanto pesa la ricompensa futura rispetto a quella presente. $\gamma = 0.99$ compra un orizzonte di ~100 passi; $\gamma = 0.9$ ne compra ~10.

**La proprietà di Markov** $P(s_{t+1} \mid s_t, a_t) = P(s_{t+1} \mid s_0, a_0, \ldots, s_t, a_t)$. Il futuro dipende solo dallo stato presente. Se non è così, la rappresentazione dello stato è incompleta: non è un fallimento del metodo, è un fallimento dello stato.

**Policy e return.** Una policy $\pi(a \mid s)$ associa a ogni stato una distribuzione sulle azioni. Il return $G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \ldots$ è la somma scontata delle ricompense future. Il valore $V^\pi(s) = \mathbb{E}[G_t \mid s_t = s]$ è il return atteso partendo da $s$ con la policy $\pi$. Il Q-value $Q^\pi(s, a) = \mathbb{E}[G_t \mid s_t = s, a_t = a]$ è il return atteso partendo con una specifica azione. Ogni algoritmo di RL stima una di queste due quantità, poi migliora di conseguenza $\pi$.

**Le equazioni di Bellman.** Le equazioni di punto fisso che tutta questa fase usa:

```math
\begin{aligned}
V^\pi(s) &= \sum_a \pi(a \mid s) \sum_{s', r} P(s', r \mid s, a) [r + \gamma V^\pi(s')] \\
Q^\pi(s, a) &= \sum_{s', r} P(s', r \mid s, a) [r + \gamma \sum_{a'} \pi(a' \mid s') Q^\pi(s', a')]
\end{aligned}
```

Dividono il return atteso in «la ricompensa di questo passo» più «il valore scontato di dove atterri». Sono ricorsive. Ogni algoritmo della Phase 9 o itera questa equazione fino alla convergenza (programmazione dinamica), o la campiona (Monte Carlo), o la applica con bootstrap di un passo (temporal difference).

```figure
discount-horizon
```

## Costruiscilo

### Passo 1: un piccolo MDP deterministico

Un GridWorld 4×4. L'agent parte in alto a sinistra, lo stato terminale è in basso a destra, la ricompensa è -1 per passo, le azioni sono `{up, down, left, right}`. Vedi `code/main.py`.

```python
GRID = 4
TERMINAL = (3, 3)
ACTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}

def step(state, action):
    if state == TERMINAL:
        return state, 0.0, True
    dr, dc = ACTIONS[action]
    r, c = state
    nr = min(max(r + dr, 0), GRID - 1)
    nc = min(max(c + dc, 0), GRID - 1)
    return (nr, nc), -1.0, (nr, nc) == TERMINAL
```

Cinque righe. Questo è l'intero ambiente. Transizioni deterministiche, penalità costante per passo, stato terminale assorbente.

### Passo 2: esegui una policy

Una policy è una funzione da stato a distribuzione sulle azioni. La più semplice: casuale uniforme.

```python
def uniform_policy(state):
    return {a: 0.25 for a in ACTIONS}

def rollout(policy, max_steps=200):
    s, total, steps = (0, 0), 0.0, 0
    for _ in range(max_steps):
        a = sample(policy(s))
        s, r, done = step(s, a)
        total += r
        steps += 1
        if done:
            break
    return total, steps
```

Esegui la policy casuale 1000 volte. Il return medio è circa -60/-80 per questa scacchiera 4×4. Il return ottimo è -6 (percorso in linea retta verso il basso e a destra). Colmare questa distanza è tutta la Phase 9.

### Passo 3: calcola `V^π` esattamente con l'equazione di Bellman

Per gli MDP piccoli l'equazione di Bellman è un sistema lineare. Enumera gli stati, applica il valore atteso e itera finché i valori smettono di cambiare.

```python
def policy_evaluation(policy, gamma=0.99, tol=1e-6):
    V = {s: 0.0 for s in all_states()}
    while True:
        delta = 0.0
        for s in all_states():
            if s == TERMINAL:
                continue
            v = 0.0
            for a, pi_a in policy(s).items():
                s_next, r, _ = step(s, a)
                v += pi_a * (r + gamma * V[s_next])
            delta = max(delta, abs(v - V[s]))
            V[s] = v
        if delta < tol:
            return V
```

Questa è la valutazione iterativa della policy. È il primo algoritmo di Sutton & Barto e il fondamento teorico di ogni metodo di RL che segue.

### Passo 4: `γ` è un iperparametro con un significato fisico

L'orizzonte effettivo è circa $1 / (1 - \gamma)$. $\gamma = 0.9$ → 10 passi. $\gamma = 0.99$ → 100 passi. $\gamma = 0.999$ → 1000 passi.

Troppo basso e l'agent agisce in modo miope. Troppo alto e il credit assignment diventa rumoroso, perché molti passi iniziali condividono la responsabilità di una ricompensa lontana nel futuro. L'RLHF per LLM di solito usa $\gamma = 1$ perché gli episodi sono brevi e limitati. I task di controllo usano `0.95–0.99`. I giochi strategici a lungo orizzonte usano `0.999`.

## Insidie

- **Stato non markoviano.** Se per decidere ti servono le ultime tre osservazioni, lo «stato» non è solo l'osservazione corrente. Soluzione: impila i frame (DQN su Atari ne impila 4) oppure usa uno stato ricorrente (LSTM/GRU sulle osservazioni).
- **Ricompense sparse.** Le ricompense solo-vittoria rendono l'apprendimento quasi impossibile in spazi di stato grandi. Modella le ricompense (segnale intermedio) oppure parti da un'imitazione (Phase 9 · 09).
- **Reward hacking.** Ottimizzare una ricompensa proxy spesso produce comportamenti patologici. L'agent di OpenAI per le corse in barca girava in tondo raccogliendo potenziamenti all'infinito invece di finire la gara. Definisci sempre la ricompensa dal risultato desiderato, non dal proxy.
- **Sconto mal specificato.** $\gamma = 1$ su un task a orizzonte infinito rende infiniti tutti i valori. Limita sempre con un orizzonte finito oppure con $\gamma < 1$.
- **Scala delle ricompense.** Ricompense {+100, -100} oppure {+1, -1} danno policy ottime identiche, ma magnitudini del gradiente molto diverse. Normalizza a circa `[-1, 1]` prima di passarle a PPO/DQN.

## Usalo

Lo stack del 2026 riduce ogni pipeline di RL a un MDP prima di toccare il codice:

| Situazione | Stato | Azione | Ricompensa | γ |
|-----------|-------|--------|--------|---|
| Controllo (locomozione, manipolazione) | Angoli dei giunti + velocità | Coppie continue | Modellata sul task | 0.99 |
| Giochi (scacchi, Go, poker) | Scacchiera + storia | Mossa legale | Vittoria=+1 / sconfitta=-1 | 1.0 (finito) |
| Magazzino / prezzi | Scorte + domanda | Quantità ordinata | Ricavi - costi | 0.95 |
| RLHF per LLM | Token di contesto | Token successivo | Score del reward model alla fine | 1.0 (episodio ~200 token) |
| GRPO per il ragionamento | Prompt + risposta parziale | Token successivo | Verificatore 0/1 alla fine | 1.0 |

Scrivi la tupla dei cinque elementi prima di scrivere qualsiasi ciclo di addestramento. La maggior parte dei bug report del tipo «l'RL non funziona» risale a una formulazione dell'MDP già sbagliata sulla carta.

## Mettilo in produzione

Salva come `outputs/skill-mdp-modeler.md`:

```markdown
---
name: mdp-modeler
description: Given a task description, produce a Markov Decision Process spec and flag formulation risks before training.
version: 1.0.0
phase: 9
lesson: 1
tags: [rl, mdp, modeling]
---

Given a task (control / game / recommendation / LLM fine-tuning), output:

1. State. Exact feature vector or tensor spec. Justify Markov property.
2. Action. Discrete set or continuous range. Dimensionality.
3. Transition. Deterministic, stochastic-with-known-model, or sample-only.
4. Reward. Function and source. Sparse vs shaped. Terminal vs per-step.
5. Discount. Value and horizon justification.

Refuse to ship any MDP where the state is non-Markovian without explicit mention of frame-stacking or recurrent state. Refuse any reward that was not defined in terms of the target outcome. Flag any `γ ≥ 1.0` on an infinite-horizon task. Flag any reward range >100x the typical step reward as a likely gradient-explosion source.
```

## Esercizi

1. **Facile.** Implementa il GridWorld 4×4 e il rollout con policy casuale in `code/main.py`. Esegui 10.000 episodi. Riporta media e deviazione standard del return. Confrontale con il return ottimo (-6).
2. **Medio.** Esegui `policy_evaluation` con $\gamma \in \lbrace 0.5, 0.9, 0.99 \rbrace$ per la policy casuale uniforme. Stampa `V` come griglia 4×4 per ciascun valore. Spiega perché i valori degli stati vicini al terminale crescono più in fretta con $\gamma$ più grande.
3. **Difficile.** Rendi stocastico il GridWorld: ogni azione scivola in una direzione adiacente con probabilità $p = 0.1$. Rivaluta la policy uniforme. `V[start]` migliora o peggiora? Perché?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| MDP | «Il setup dell'apprendimento per rinforzo» | Tupla $(S, A, P, R, \gamma)$ che soddisfa la proprietà di Markov. |
| Stato | «Ciò che l'agent vede» | Statistica sufficiente per la dinamica futura sotto la classe di policy scelta. |
| Policy | «Il comportamento dell'agent» | Distribuzione condizionale $\pi(a \mid s)$ oppure mappa deterministica $s \to a$. |
| Return | «La ricompensa totale» | Somma scontata $\sum \gamma^t r_t$ dal passo corrente. |
| Valore | «Quanto è buono uno stato» | Return atteso sotto $\pi$ partendo da $s$. |
| Q-value | «Quanto è buona un'azione» | Return atteso sotto $\pi$ partendo da $s$ con prima azione $a$. |
| Equazione di Bellman | «La ricorsione della programmazione dinamica» | Scomposizione di punto fisso di valore / Q in ricompensa a un passo più valore scontato del successore. |
| Sconto $\gamma$ | «Futuro contro presente» | Peso geometrico sulla ricompensa lontana; orizzonte effettivo $\approx 1/(1-\gamma)$. |

## Letture consigliate

- [Sutton & Barto (2018). Reinforcement Learning: An Introduction, 2nd ed.](http://incompleteideas.net/book/RLbook2020.pdf) — il libro di testo. Il cap. 3 tratta MDP ed equazioni di Bellman; il cap. 1 motiva l'ipotesi della ricompensa che sta alla base di ogni lezione successiva.
- [Bellman (1957). Dynamic Programming](https://press.princeton.edu/books/paperback/9780691146683/dynamic-programming) — l'origine dell'equazione di Bellman.
- [OpenAI Spinning Up — Part 1: Key Concepts](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) — un'introduzione concisa agli MDP dal punto di vista del deep RL.
- [Puterman (2005). Markov Decision Processes](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316887) — il riferimento di ricerca operativa su MDP e metodi di soluzione esatta.
- [Littman (1996). Algorithms for Sequential Decision Making (PhD thesis)](https://cs.brown.edu/media/filer_public/d1/a6/d1a6f66a-289a-4b81-9596-417114843489/littman.pdf) — la derivazione più chiara degli MDP come specializzazione della programmazione dinamica.
