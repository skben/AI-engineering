# RL per i giochi — AlphaZero, MuZero e l'era del ragionamento negli LLM

> 1992: TD-Gammon batte i campioni umani di backgammon con puro TD. 2016: AlphaGo batte Lee Sedol. 2017: AlphaZero domina scacchi, shogi e Go partendo da zero. 2025: DeepSeek-R1 dimostra che la stessa ricetta, con GRPO al posto di PPO, funziona sul ragionamento. I giochi sono il banco di prova che guida ogni svolta di questa fase.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 9 · 05 (DQN), Phase 9 · 08 (PPO), Phase 9 · 09 (RLHF), Phase 9 · 10 (MARL)
**Time:** ~120 minutes

## Il problema

I giochi hanno tutto ciò che l'RL desidera. Ricompensa pulita (vittoria/sconfitta). Episodi infiniti (il self-play si resetta). Simulazione perfetta (il gioco *è* il simulatore). Spazi di azione discreti o piccoli e continui. Una struttura multi-agent che impone robustezza agli avversari.

E i giochi sono il modo in cui è stata provata ogni grande svolta dell'RL. TD-Gammon (backgammon, 1992). Atari-DQN (2013). AlphaGo (2016). AlphaZero (2017). OpenAI Five (Dota 2, 2019). AlphaStar (StarCraft II, 2019). MuZero (modello appreso, 2019). AlphaTensor (moltiplicazione di matrici, 2022). AlphaDev (algoritmi di ordinamento, 2023). DeepSeek-R1 (ragionamento matematico, 2025) — l'ultima dimostrazione che le tecniche di RL per i giochi funzionano sul testo.

Questo progetto finale passa in rassegna le tre architetture di riferimento — AlphaZero, MuZero e GRPO — attraverso un'unica lente: **self-play + ricerca + miglioramento della policy**. Ciascuna generalizza la precedente; GRPO in particolare è la ricetta di AlphaZero applicata al ragionamento degli LLM, con i token come azioni e la verifica matematica come segnale di vittoria.

## Il concetto

![AlphaZero ↔ MuZero ↔ GRPO: stesso ciclo, ambienti diversi](../assets/rl-games.svg)

**Il ciclo unificante.**

```
while True:
    trajectory = self_play(current_policy, search)     # play game against self
    policy_target = search.improved_policy(trajectory) # search improves raw policy
    policy_net.update(policy_target, value_target)     # supervised on search output
```

**AlphaZero (2017).** Silver et al. Dato un gioco (scacchi, shogi, Go) con regole note:

- Rete policy-value: una sola torre $f_\theta(s) \to (p, v)$. $p$ è un prior sulle mosse legali. $v$ è l'esito atteso della partita.
- Monte Carlo Tree Search (MCTS): a ogni mossa espande un albero di possibili continuazioni. Usa $(p, v)$ come prior + bootstrap. Seleziona i nodi con UCB (PUCT): $a^{\ast} = \arg\max_a Q(s, a) + c \cdot p(a \mid s) \cdot \sqrt{N(s)} / (1 + N(s, a))$.
- Self-play: si giocano partite agent contro agent. Alla mossa $t$, la distribuzione delle visite di MCTS $\pi_t$ diventa il target di addestramento della policy.
- Loss: $L = (v - z)^2 - \pi \cdot \log p + c \cdot \lVert \theta \rVert^2$. $z$ è l'esito della partita (+1 / 0 / -1).

Zero conoscenza umana. Zero euristiche scritte a mano. Un'unica ricetta che ha padroneggiato scacchi, shogi e Go dopo alcune decine di milioni di partite di self-play ciascuno.

**MuZero (2019).** Schrittwieser et al. Elimina il requisito che le regole siano note.

- Invece di un ambiente fisso, impara un *modello di dinamica latente* $(h, g, f)$:
  - $h(s)$: codifica l'osservazione in uno stato latente.
  - $g(s_{\text{latent}}, a)$: predice lo stato latente successivo + la ricompensa.
  - $f(s_{\text{latent}})$: predice il prior della policy + il valore.
- MCTS gira nello *spazio latente appreso*. Stessa ricerca, stesso ciclo di addestramento.
- Funziona su Go, scacchi, shogi *e* Atari — un solo algoritmo, nessuna conoscenza delle regole.

**Stochastic MuZero (2022).** Aggiunge dinamiche stocastiche e nodi di caso; si estende ai giochi della classe del backgammon.

**Muesli, Gumbel MuZero (2022-2024).** Miglioramenti su efficienza di campioni e ricerca deterministica.

**GRPO (2024-2025).** La ricetta di DeepSeek-R1. Lo stesso ciclo a forma di AlphaZero, applicato al ragionamento dei modelli linguistici:

- «Gioco»: rispondere a un problema di matematica / codice / ragionamento. «Vittoria» = il verificatore (il test case passa, la risposta numerica coincide) restituisce 1.
- Policy: l'LLM. Azioni: token. Stato: prompt + risposta finora.
- Nessun critic (il $V_\phi$ in stile PPO). Invece, per ogni prompt, campiona $G$ completamenti dalla policy. Calcola la ricompensa per ciascuno. Usa l'**advantage relativo al gruppo** $A_i = (r_i - \text{mean}_r) / \text{std}_r$ come segnale per un aggiornamento in stile REINFORCE.
- Penalità KL verso la policy di riferimento per evitare derive (come in RLHF).
- Loss completa:

  $L_{\text{GRPO}}(\theta) = -\mathbb E_{q, \lbrace o_i \rbrace} \left[ \frac{1}{G} \sum_i A_i \cdot \log \pi_\theta(o_i \mid q) \right] + \beta \cdot \mathrm{KL}(\pi_\theta \Vert \pi_{\text{ref}})$

Nessun reward model appreso, nessun critic, nessun MCTS. Un verificatore basato su regole fornisce la ricompensa, la baseline relativa al gruppo sostituisce il critic e il passo di ricerca viene eliminato. Eguaglia o supera la qualità di PPO-RLHF sui benchmark di ragionamento con una frazione del calcolo.

**La ricetta R1 per intero.** DeepSeek-R1 (DeepSeek 2025) sono due modelli in un solo paper:

- **R1-Zero.** Parte dal modello base DeepSeek-V3. Nessun SFT. Applica GRPO direttamente con due componenti di ricompensa: *ricompensa di accuratezza* (basata su regole — la risposta finale viene interpretata come il numero corretto / il codice ha superato gli unit test) e *ricompensa di formato* (il completamento ha racchiuso la catena di ragionamento fra i tag `<think>…</think>`). Nel corso di migliaia di passi, la lunghezza media delle risposte cresce da ~100 a ~10,000 token e i punteggi sui benchmark di matematica salgono fino a livelli prossimi a o1-preview. Il modello impara a ragionare da zero. Il rovescio: le sue catene di ragionamento sono spesso illeggibili, mescolano lingue e mancano di rifinitura stilistica.
- **R1.** Risolve i problemi di leggibilità di R1-Zero con una pipeline in quattro fasi:
  1. **SFT di cold-start.** Raccogli alcune migliaia di dimostrazioni di CoT lunghe con formattazione pulita. Fai supervised fine-tuning del modello base su di esse. Si ottiene un punto di partenza leggibile.
  2. **GRPO orientato al ragionamento.** Applica GRPO con le ricompense di accuratezza+formato più una ricompensa di *coerenza linguistica* per evitare il code-switching.
  3. **Rejection sampling + SFT, secondo giro.** Campiona ~600K traiettorie di ragionamento dal checkpoint di RL, tieni solo quelle con risposta finale corretta e CoT leggibile, e uniscile a ~200K esempi SFT non di ragionamento (scrittura, QA, autoconoscenza). Fai di nuovo fine-tuning del modello base.
  4. **GRPO a spettro completo.** Un ultimo giro di RL che copre sia il ragionamento (ricompense basate su regole) sia l'allineamento generale (ricompense basate su preferenze di utilità/innocuità).

Il risultato eguaglia o1 su AIME e MATH-500 con pesi aperti, ed è abbastanza piccolo da essere distillato. Lo stesso paper rilascia anche sei modelli densi distillati (da Qwen-1.5B a Llama-70B) tramite SFT sulle tracce di ragionamento di R1 — nessun RL sullo student. La distillazione di un teacher forte addestrato con RL batte con costanza l'RL da zero alla scala dello student.

**Perché GRPO invece di PPO per il ragionamento.** Tre motivi nel paper DeepSeekMath (febbraio 2024): (1) nessuna rete di valore da addestrare, il che dimezza la memoria; (2) la baseline di gruppo gestisce in modo naturale la ricompensa sparsa a fine traiettoria che producono i compiti di ragionamento; (3) la normalizzazione per prompt rende gli advantage confrontabili fra problemi di difficoltà molto diversa, cosa che il critic singolo di PPO non può fare.

**Senza ricerca contro con ricerca.** I giochi si sono biforcati:

- *Giochi a informazione perfetta con orizzonti lunghi* (Go, scacchi): ancora basati sulla ricerca. Dominano AlphaZero / MuZero.
- *Ragionamento negli LLM*: ancora nessun MCTS in produzione; GRPO su rollout completi, best-of-N per il calcolo in inferenza. I process reward model (PRM) lasciano intendere che la ricerca a livello di passo verrà reintrodotta.

```figure
f3-selfplay-ladder
```

## Costruiscilo

Il codice in `code/main.py` implementa **GRPO in miniatura**: un bandit con più gruppi di campioni. L'algoritmo è lo stesso che su un LLM; solo la policy e l'ambiente sono più semplici. Insegna la *loss* e l'*advantage relativo al gruppo*, che è l'innovazione del 2024 di DeepSeekMath.

### Passo 1: un piccolo ambiente con verificatore

```python
QUESTIONS = [
    {"prompt": "q1", "correct": 3},
    {"prompt": "q2", "correct": 1},
]

def verify(prompt_idx, answer_token):
    return 1.0 if answer_token == QUESTIONS[prompt_idx]["correct"] else 0.0
```

In un vero GRPO il verificatore esegue unit test o controlla l'uguaglianza matematica.

### Passo 2: policy: softmax su K token di risposta per prompt

```python
def policy_probs(theta, p_idx):
    return softmax(theta[p_idx])
```

Equivale all'output dell'ultimo layer di un LLM condizionato da un prompt.

### Passo 3: campionamento di gruppo e advantage relativo al gruppo

```python
def grpo_step(theta, p_idx, G=8, beta=0.01, lr=0.1, rng=None):
    probs = policy_probs(theta, p_idx)
    samples = [sample(probs, rng) for _ in range(G)]
    rewards = [verify(p_idx, s) for s in samples]
    mean_r = sum(rewards) / G
    std_r = stddev(rewards) + 1e-8
    advs = [(r - mean_r) / std_r for r in rewards]

    for a, A in zip(samples, advs):
        grad = onehot(a) - probs
        for i in range(len(probs)):
            theta[p_idx][i] += lr * A * grad[i]
    # KL penalty: pull theta toward reference
    for i in range(len(probs)):
        theta[p_idx][i] -= beta * (theta[p_idx][i] - reference[p_idx][i])
```

L'advantage relativo al gruppo è il trucco di DeepSeek del 2024. Non serve un critic. La «baseline» è la media del gruppo e la normalizzazione usa la deviazione standard del gruppo.

### Passo 4: confronto con la baseline REINFORCE (senza valore)

Stesso setup, stesso calcolo, REINFORCE semplice. GRPO converge più in fretta e in modo più stabile.

### Passo 5: osserva entropia e KL

Stessa diagnostica di RLHF: KL media verso il riferimento, entropia della policy, ricompensa nel tempo. Quando si stabilizzano, l'addestramento è finito.

## Insidie

- **Reward hacking tramite raggiro del verificatore.** GRPO eredita il rischio di RLHF: se il verificatore è sbagliato o sfruttabile, l'LLM troverà l'exploit. Contano verificatori robusti (più test case, dimostrazioni formali).
- **Gruppo troppo piccolo.** La varianza della baseline a media di gruppo va come $1/G$ (il suo errore standard come $1/\sqrt{G}$). Sotto $G = 4$ il segnale dell'advantage è rumoroso; la scelta standard è $G = 8$ fino a 64.
- **Bias di lunghezza.** I completamenti di un LLM di lunghezze diverse hanno log-probabilità diverse. Normalizza per numero di token, oppure usa la log-prob a livello di sequenza, oppure tronca a una lunghezza massima.
- **Cicli di puro self-play.** L'addestramento in stile AlphaZero può restare bloccato in cicli di dominanza nei giochi a somma generale. Si mitiga con pool di avversari diversificati (league play, Lezione 10).
- **Disallineamento fra ricerca e policy.** AlphaZero addestra la policy a imitare l'output della ricerca. Se la rete di policy è troppo piccola per rappresentare la distribuzione della ricerca, l'addestramento si blocca.
- **Soglia di calcolo.** MuZero / AlphaZero richiedono un calcolo enorme. Una singola ablazione costa spesso centinaia di ore di GPU. Esistono demo in miniatura (ad es. AlphaZero su Forza 4) per imparare.
- **Copertura del verificatore.** Gli unit test che passano per una soluzione con un bug rinforzano il bug. Progetta verificatori che catturino i casi limite.

## Usalo

Il panorama dell'RL per i giochi nel 2026, per dominio:

| Dominio | Metodo dominante |
|--------|-----------------|
| Giochi da tavolo a due giocatori a somma zero (Go, scacchi, shogi) | AlphaZero / MuZero / KataGo |
| Giochi di carte a informazione imperfetta (poker) | CFR + deep learning (DeepStack, Libratus, Pluribus) |
| Atari / giochi a pixel | Muesli / MuZero / IMPALA-PPO |
| Grandi strategici multigiocatore (Dota, StarCraft) | PPO + self-play + league (OpenAI Five, AlphaStar) |
| Ragionamento matematico/di codice negli LLM | GRPO (DeepSeek-R1, Qwen-RL, repliche aperte) |
| Allineamento degli LLM | DPO / RLHF-PPO (non GRPO; il verificatore è una preferenza, non verificabile) |
| Robotica | PPO + DR (non è RL per giochi, ma usa gli stessi strumenti di policy gradient) |
| Problemi combinatori | Varianti di AlphaZero (AlphaTensor, AlphaDev) |

La *ricetta* — self-play, miglioramento potenziato dalla ricerca, distillazione della policy — attraversa testo, pixel e controllo fisico. GRPO è l'istanza più giovane; ne arriveranno altre.

## Mettilo in produzione

Salva come `outputs/skill-game-rl-designer.md`:

```markdown
---
name: game-rl-designer
description: Design a game-RL or reasoning-RL training pipeline (AlphaZero / MuZero / GRPO) for a given domain.
version: 1.0.0
phase: 9
lesson: 12
tags: [rl, alphazero, muzero, grpo, self-play]
---

Given a target (perfect-info game / imperfect-info / Atari / LLM reasoning / combinatorial), output:

1. Environment fit. Known rules? Markov? Stochastic? Multi-agent? Informs AlphaZero vs MuZero vs GRPO.
2. Search strategy. MCTS (PUCT with learned prior), Gumbel-sampled, best-of-N, or none.
3. Self-play plan. Symmetric self-play / league / offline data / verifier-generated.
4. Target signal. Game outcome / verifier reward / preference / learned model. Include robustness plan.
5. Diagnostics. Win rate vs baseline, ELO curve, verifier pass rate, KL to reference.

Refuse AlphaZero on imperfect-info games (route to CFR). Refuse GRPO without a trusted verifier. Refuse any game-RL pipeline without a fixed baseline opponent set (self-play ELO is uncalibrated otherwise).
```

## Esercizi

1. **Facile.** Implementa il bandit GRPO in `code/main.py`. Addestra su 2 prompt × 4 token di risposta ciascuno. Converge in < 1,000 aggiornamenti con $G=8$.
2. **Medio.** Collega PPO (con clipping) e REINFORCE semplice. Confronta efficienza di campioni e varianza della ricompensa con GRPO sullo stesso bandit.
3. **Difficile.** Estendi a una «catena di ragionamento» di lunghezza 2: l'agent emette due token e il verificatore ricompensa la coppia. Misura come GRPO gestisce l'assegnazione del merito su sequenze di due passi. (Suggerimento: calcola l'advantage di gruppo per *sequenza completa* e propagalo a entrambe le posizioni dei token.)

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| MCTS | «Ricerca ad albero con rete appresa» | Monte Carlo Tree Search; selezione UCB1/PUCT con prior $(p, v)$ appresi. |
| AlphaZero | «Self-play + MCTS» | Rete policy-value addestrata a imitare le visite di MCTS e l'esito della partita. |
| MuZero | «AlphaZero con modello appreso» | Stesso ciclo, ma nello spazio latente tramite dinamica appresa. |
| GRPO | «PPO senza critic» | Group Relative Policy Optimization; REINFORCE con baseline a media di gruppo + KL. |
| PUCT | «L'UCB di AlphaZero» | $Q + c \cdot p \cdot \sqrt{N} / (1 + N_a)$ — bilancia la stima del valore con il prior. |
| Self-play | «Agent contro il proprio passato» | Standard per i giochi a somma zero; segnale di addestramento simmetrico. |
| League play | «Self-play basato su popolazione» | Passato + presente + exploiter campionati come avversari. |
| Ricompensa da verificatore | «RL verificabile» | La ricompensa viene da un controllore deterministico (test superati, risposta coincidente). |
| Process reward | «PRM» | Valuta ogni passo del ragionamento, non solo la risposta finale. |

## Letture consigliate

- [Silver et al. (2017). Mastering the game of Go without human knowledge (AlphaGo Zero)](https://www.nature.com/articles/nature24270).
- [Silver et al. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play (AlphaZero)](https://www.science.org/doi/10.1126/science.aar6404).
- [Schrittwieser et al. (2020). Mastering Atari, Go, chess and shogi by planning with a learned model (MuZero)](https://www.nature.com/articles/s41586-020-03051-4).
- [Vinyals et al. (2019). Grandmaster level in StarCraft II (AlphaStar)](https://www.nature.com/articles/s41586-019-1724-z).
- [DeepSeek-AI (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)](https://arxiv.org/abs/2402.03300) — il paper che ha introdotto GRPO e la baseline relativa al gruppo.
- [DeepSeek-AI (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) — la ricetta R1 completa in quattro fasi più l'ablazione R1-Zero.
- [Brown et al. (2019). Superhuman AI for multiplayer poker (Pluribus)](https://www.science.org/doi/10.1126/science.aay2400) — CFR + deep learning su larga scala.
- [Tesauro (1995). Temporal Difference Learning and TD-Gammon](https://dl.acm.org/doi/10.1145/203330.203343) — il paper da cui tutto è cominciato.
- [Hugging Face TRL — GRPOTrainer](https://huggingface.co/docs/trl/main/en/grpo_trainer) — il riferimento di produzione per applicare GRPO con funzioni di ricompensa personalizzate.
- [Qwen Team (2024). Qwen2.5-Math — GRPO replication](https://github.com/QwenLM/Qwen2.5-Math) — replica aperta della ricetta R1 a più scale.
- [Sutton & Barto (2018). Ch. 17 — Frontiers of Reinforcement Learning](http://incompleteideas.net/book/RLbook2020.pdf) — l'impostazione da manuale per self-play, ricerca e «ricompensa progettata» che R1 realizza alla scala degli LLM.
