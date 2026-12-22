# Deep Q-Network (DQN)

> 2013: Mnih addestra un'unica rete di Q-learning su pixel grezzi e batte ogni agent di RL classico su sette giochi Atari. 2015: l'esperimento si estende a 49 giochi, viene pubblicato su Nature e dà il via all'era del deep RL. DQN è Q-learning più tre trucchi che rendono stabile l'approssimazione di funzione.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 3 · 03 (Backpropagation), Phase 9 · 04 (Q-learning, SARSA)
**Time:** ~75 minutes

## Il problema

Il Q-learning tabellare ha bisogno di un Q-value separato per ogni coppia (stato, azione). Una scacchiera ha ~10⁴³ stati. Un frame Atari ha 210×160×3 = 100,800 feature. L'RL tabellare muore già con migliaia di stati, figurarsi con miliardi.

A posteriori la soluzione è ovvia: sostituisci la Q-table con una rete neurale, $Q(s, a; \theta)$. Ma questa ovvietà a posteriori ha richiesto decenni. L'approssimazione di funzione ingenua con Q-learning diverge a causa della "deadly triad" (triade mortale): approssimazione di funzione + bootstrapping + apprendimento off-policy. Mnih et al. (2013, 2015) hanno individuato tre trucchi ingegneristici che stabilizzano l'apprendimento:

1. L'**experience replay** decorrela le transizioni.
2. La **target network** congela il target del bootstrap.
3. Il **reward clipping** normalizza l'ampiezza dei gradienti.

DQN su Atari è stata la prima volta in cui un'unica architettura, con un unico set di iperparametri, ha risolto decine di problemi di controllo partendo dai pixel grezzi. Tutto il "deep RL" costruito da allora (DDQN, Rainbow, Dueling, Distributional, R2D2, Agent57) poggia su questa base a tre trucchi.

## Il concetto

![Ciclo di addestramento di DQN: ambiente, replay buffer, rete online, target net, loss TD di Bellman](../assets/dqn.svg)

**L'obiettivo.** DQN minimizza la loss TD a un passo su una funzione Q neurale:

```math
L(\theta) = \mathbb{E}_{(s,a,r,s') \sim D}[ (r + \gamma \max_{a'} Q(s', a'; \theta^-) - Q(s, a; \theta))^2 ]
```

$\theta$ = rete online, aggiornata a ogni passo con la discesa del gradiente. $\theta^-$ = target network, copiata periodicamente da $\theta$ (ogni ~10,000 passi). $D$ = replay buffer delle transizioni passate.

**I tre trucchi, in ordine di importanza:**

**Experience replay.** Un buffer circolare di `~10⁶` transizioni. A ogni passo di addestramento si campiona un minibatch in modo uniforme e casuale. Questo rompe la correlazione temporale (frame successivi sono quasi identici), permette alla rete di imparare molte volte dalle rare transizioni con ricompensa e decorrela aggiornamenti del gradiente consecutivi. Senza replay, il TD on-policy con una rete neurale diverge su Atari.

**Target network.** Usare la stessa rete $Q(\cdot; \theta)$ su entrambi i lati dell'equazione di Bellman fa muovere il target a ogni aggiornamento: è come "inseguire la propria coda". La soluzione: tieni una seconda rete $Q(\cdot; \theta^-)$ con pesi congelati. Ogni $C$ passi copia $\theta \to \theta^-$. Così il target della regressione resta stabile per migliaia di passi di gradiente alla volta. Gli aggiornamenti soft $\theta^- \leftarrow \tau \theta + (1-\tau) \theta^-$ (usati in DDPG e SAC) sono una variante più morbida.

**Reward clipping.** Le ricompense di Atari variano da 1 a oltre 1000. Tagliarle a $\lbrace-1, 0, +1 \rbrace$ impedisce a un singolo gioco di dominare il gradiente. È sbagliato quando l'ampiezza della ricompensa conta; va bene per Atari, dove conta solo il segno.

**Double DQN.** Hasselt (2016) corregge il bias di massimizzazione: usa la rete online per *selezionare* l'azione e la target net per *valutarla*.

```math
\text{target} = r + \gamma Q(s', \arg\max_{a'} Q(s', a'; \theta); \theta^-)
```

È un sostituto diretto e funziona sempre meglio. Usalo come impostazione predefinita.

**Altri miglioramenti (Rainbow, 2017):** prioritized replay (campiona più spesso le transizioni con errore TD alto), architettura dueling (head separate per $V(s)$ e per il vantaggio), noisy network (esplorazione appresa), ritorni a n passi, Q distribuzionale (C51/QR-DQN), bootstrapping a più passi. Ognuno aggiunge qualche punto percentuale; i guadagni sono grosso modo additivi.

```figure
f3-dqn-stability
```

## Costruiscilo

Il codice qui usa solo la libreria standard, senza numpy: usiamo un MLP scritto a mano con un solo layer nascosto su una minuscola GridWorld continua, così ogni passo di addestramento gira in microsecondi. L'algoritmo è identico al DQN su Atari in scala.

### Passo 1: replay buffer

```python
class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = []
        self.capacity = capacity
    def push(self, s, a, r, s_next, done):
        if len(self.buf) == self.capacity:
            self.buf.pop(0)
        self.buf.append((s, a, r, s_next, done))
    def sample(self, batch, rng):
        return rng.sample(self.buf, batch)
```

Capacità di ~10⁶ per Atari, come nel DQN originale (che raccoglie 50,000 transizioni prima di iniziare ad apprendere); 5,000 bastano per il nostro ambiente giocattolo.

### Passo 2: una minuscola Q-network (MLP manuale)

```python
class QNet:
    def __init__(self, n_in, n_hidden, n_actions, rng):
        self.W1 = [[rng.gauss(0, 0.3) for _ in range(n_in)] for _ in range(n_hidden)]
        self.b1 = [0.0] * n_hidden
        self.W2 = [[rng.gauss(0, 0.3) for _ in range(n_hidden)] for _ in range(n_actions)]
        self.b2 = [0.0] * n_actions
    def forward(self, x):
        h = [max(0.0, sum(w * xi for w, xi in zip(row, x)) + b) for row, b in zip(self.W1, self.b1)]
        q = [sum(w * hi for w, hi in zip(row, h)) + b for row, b in zip(self.W2, self.b2)]
        return q, h
```

Forward pass: lineare → ReLU → lineare. Questa è tutta la rete.

### Passo 3: l'aggiornamento DQN

```python
def train_step(online, target, batch, gamma, lr):
    grads = zeros_like(online)
    for s, a, r, s_next, done in batch:
        q, h = online.forward(s)
        if done:
            y = r
        else:
            q_next, _ = target.forward(s_next)
            y = r + gamma * max(q_next)
        td_error = q[a] - y
        accumulate_grads(grads, online, s, h, a, td_error)
    apply_sgd(online, grads, lr / len(batch))
```

La struttura è quella del Q-learning della Lezione 04, con due differenze: (a) facciamo backpropagation attraverso una $Q(\cdot; \theta)$ differenziabile invece di indicizzare una tabella, (b) il target usa $Q(\cdot; \theta^-)$.

### Passo 4: il ciclo esterno

Per ogni episodio, agisci in modo ε-greedy su $Q(\cdot; \theta)$, inserisci le transizioni nel buffer, campiona un minibatch, fai un passo di gradiente e sincronizza periodicamente $\theta^- \leftarrow \theta$. Lo schema:

```python
for episode in range(N):
    s = env.reset()
    while not done:
        a = epsilon_greedy(online, s, epsilon)
        s_next, r, done = env.step(s, a)
        buffer.push(s, a, r, s_next, done)
        if len(buffer) >= batch:
            train_step(online, target, buffer.sample(batch), gamma, lr)
        if steps % sync_every == 0:
            target = copy(online)
        s = s_next
```

Sulla nostra minuscola GridWorld con stato one-hot a 16 dimensioni, l'agent impara una policy quasi ottima in ~500 episodi. Su Atari, porta tutto a 200M frame e aggiungi un estrattore di feature CNN.

## Insidie

- **Deadly triad.** Approssimazione di funzione + off-policy + bootstrapping possono divergere. DQN mitiga il problema con target net + replay; non togliere nessuno dei due.
- **Esplorazione.** ε deve decrescere, di solito da 1.0 a 0.01 nel primo ~10% dell'addestramento. Senza abbastanza esplorazione iniziale, la Q-net converge in un bacino locale.
- **Sovrastima.** Il `max` su Q rumorose è distorto verso l'alto. In produzione usa sempre Double DQN.
- **Scala della ricompensa.** Taglia o normalizza le ricompense; l'ampiezza del gradiente è proporzionale all'ampiezza della ricompensa.
- **Avvio a freddo del replay buffer.** Non addestrare finché il buffer non contiene qualche migliaio di transizioni. I primi gradienti su ~20 campioni vanno in overfitting.
- **Frequenza di sincronizzazione del target.** Troppo frequente ≈ nessuna target net; troppo rara ≈ target obsoleti. Il DQN su Atari usa 10,000 passi di ambiente. Regola pratica: sincronizza ogni ~1/100 dell'orizzonte di addestramento.
- **Preprocessing delle osservazioni.** Il DQN su Atari impila 4 frame per rendere lo stato markoviano. Qualsiasi ambiente con informazioni sulla velocità ha bisogno di frame-stacking o di uno stato ricorrente.

## Usalo

Nel 2026 DQN è raramente lo stato dell'arte, ma resta l'algoritmo off-policy di riferimento:

| Compito | Metodo preferito | Perché non DQN? |
|------|------------------|--------------|
| Azioni discrete, tipo Atari | Rainbow DQN o Muesli | Stesso framework, più trucchi. |
| Controllo continuo | SAC / TD3 (Phase 9 · 07) | DQN non ha una rete di policy. |
| On-policy / throughput elevato | PPO (Phase 9 · 08) | Niente replay buffer; più facile da scalare. |
| RL offline | CQL / IQL / Decision Transformer | Target Q conservativi, niente esplosioni da bootstrapping. |
| Grandi spazi di azioni discrete (recommender) | DQN con embedding delle azioni, oppure IMPALA | Va bene; contano i dettagli. |
| RL per LLM | PPO / GRPO | A livello di sequenza, non di passo; loss diversa. |

Le lezioni restano valide altrove. Replay e target network compaiono in SAC, TD3, DDPG, SAC-X, nel buffer di self-play di AlphaZero e in ogni metodo di RL offline. Il reward clipping sopravvive come normalizzazione del vantaggio in PPO. L'architettura è il progetto di riferimento.

## Mettilo in produzione

Salva come `outputs/skill-dqn-trainer.md`:

```markdown
---
name: dqn-trainer
description: Produce a DQN training config (buffer, target sync, ε schedule, reward clipping) for a discrete-action RL task.
version: 1.0.0
phase: 9
lesson: 5
tags: [rl, dqn, deep-rl]
---

Given a discrete-action environment (observation shape, action count, horizon, reward scale), output:

1. Network. Architecture (MLP / CNN / Transformer), feature dim, depth.
2. Replay buffer. Capacity, minibatch size, warmup size.
3. Target network. Sync strategy (hard every C steps or soft τ).
4. Exploration. ε start / end / schedule length.
5. Loss. Huber vs MSE, gradient clip value, reward clipping rule.
6. Double DQN. On by default unless explicit reason to disable.

Refuse to ship a DQN with no target network, no replay buffer, or ε held at 1. Refuse continuous-action tasks (route to SAC / TD3). Flag any reward range > 10× per-step mean as needing clipping or scale normalization.
```

## Esercizi

1. **Facile.** Esegui `code/main.py`. Traccia la curva del ritorno per episodio. Quanti episodi servono perché la media mobile superi -10?
2. **Medio.** Disattiva la target network (usa la rete online su entrambi i lati del target di Bellman). Misura l'instabilità dell'addestramento: il ritorno oscilla o diverge?
3. **Difficile.** Aggiungi Double DQN: usa la rete online per scegliere `argmax a'` e la target net per valutare. Confronta il bias di `Q(s_0, best_a)` rispetto al vero $V^{\ast}(s_0)$ dopo 1,000 episodi, con e senza Double DQN, su una GridWorld con ricompense rumorose.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| DQN | "Deep Q-learning" | Q-learning con una funzione Q neurale, un replay buffer e una target network. |
| Experience replay | "Transizioni mescolate" | Buffer circolare campionato in modo uniforme a ogni passo di gradiente; decorrela i dati. |
| Target network | "Bootstrap congelato" | Copia periodica di Q usata nel target di Bellman; stabilizza l'addestramento. |
| Deadly triad | "Perché l'RL diverge" | Approssimazione di funzione + bootstrapping + off-policy = nessuna garanzia di convergenza. |
| Double DQN | "La correzione del bias di massimizzazione" | La rete online seleziona l'azione, la target net la valuta. |
| Dueling DQN | "Head V e A" | Scompone Q = V + A - mean(A); stesso output, flusso del gradiente migliore. |
| Rainbow | "Tutti i trucchi" | DDQN + PER + dueling + n-step + noisy + distributional insieme. |
| PER | "Prioritized Replay" | Campiona le transizioni in proporzione all'ampiezza dell'errore TD. |

## Letture consigliate

- [Mnih et al. (2013). Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602): il paper del workshop NeurIPS 2013 che ha dato il via al deep RL.
- [Mnih et al. (2015). Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236): il paper su Nature, DQN su 49 giochi.
- [Hasselt, Guez, Silver (2016). Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461): DDQN.
- [Wang et al. (2016). Dueling Network Architectures](https://arxiv.org/abs/1511.06581): dueling DQN.
- [Hessel et al. (2018). Rainbow: Combining Improvements in Deep RL](https://arxiv.org/abs/1710.02298): il paper che impila tutti i trucchi.
- [Sutton & Barto (2018). Cap. 9 — On-policy Prediction with Approximation](http://incompleteideas.net/book/RLbook2020.pdf): la trattazione da manuale della "deadly triad" (approssimazione di funzione + bootstrapping + off-policy) che la target network e il replay buffer di DQN sono pensati per domare.
- [Implementazione DQN di CleanRL](https://docs.cleanrl.dev/rl-algorithms/dqn/): DQN di riferimento in un singolo file, usato negli studi di ablazione; utile da leggere accanto alla versione da zero di questa lezione.
