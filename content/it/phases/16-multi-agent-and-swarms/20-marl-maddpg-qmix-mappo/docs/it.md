# MARL: MADDPG, QMIX, MAPPO

> L'eredità dell'apprendimento per rinforzo nella coordinazione multi-agent, che nel 2026 informa ancora i sistemi di agent LLM. **MADDPG** (Lowe et al., NeurIPS 2017, arXiv:1706.02275) ha introdotto il Centralized Training, Decentralized Execution (CTDE): ogni critic vede gli stati e le azioni di tutti gli agent durante l'addestramento; al momento del test girano solo gli actor locali. Funziona in contesti cooperativi, competitivi e misti. **QMIX** (Rashid et al., ICML 2018, arXiv:1803.11485) è una value-decomposition con una rete di mixing monotona; i Q dei singoli agent si combinano in un Q congiunto così che l'`argmax` si distribuisca in modo pulito: domina sulla StarCraft Multi-Agent Challenge (SMAC). **MAPPO** (Yu et al., NeurIPS 2022, arXiv:2103.01955) è PPO con una funzione di valore centralizzata; "sorprendentemente efficace" su particle-world, SMAC, Google Research Football, Hanabi con una taratura minima. Questi algoritmi sono alla base dell'addestramento di policy per team di agent che devono agire in modo decentralizzato. MAPPO è la **baseline MARL cooperativa predefinita del 2026**. Questa lezione costruisce ciascuno da un piccolo giocattolo in grid-world e fissa le tre idee a memoria prima di toccare l'addestramento degli agent LLM.

**Type:** Learn
**Languages:** Python (stdlib, small NumPy-free implementations), TypeScript
**Prerequisites:** Phase 09 (Reinforcement Learning), Phase 16 · 09 (Parallel Swarm Networks)
**Time:** ~90 minutes

## Problema

I sistemi di agent LLM addestrano sempre più spesso policy per la coordinazione tra agent: quando delegare, quando agire, quale pari chiamare. La letteratura che ti dice come addestrare queste policy è il Multi-Agent Reinforcement Learning (MARL), che precede l'ondata degli LLM e ha un piccolo insieme di algoritmi dominanti.

Leggere i paper di MARL senza il vocabolario dei pattern è faticoso. L'addestramento centralizzato con esecuzione decentralizzata (CTDE), la value decomposition e i critic centralizzati non sono parole d'ordine: sono risposte specifiche a problemi specifici:

- L'RL indipendente (ogni agent impara da solo) è non stazionario dal punto di vista di ciascun agent. Male.
- L'RL centralizzato (un solo agent controlla tutti) non scala e viola i vincoli di esecuzione.
- Il CTDE prende il meglio di entrambi: addestra con informazione globale, distribuisci con policy locali.

## Concetto

### Tre ambienti usati dai paper

- **Particle World (multi-agent particle env).** Fisica 2D semplice con task cooperativi/competitivi. Il banco di prova originale di MADDPG.
- **StarCraft Multi-Agent Challenge (SMAC).** Micro-gestione cooperativa, osservazione parziale. Il banco di prova di QMIX. Azioni discrete, stati continui.
- **Google Research Football, Hanabi, MPE.** Baseline di MAPPO.

Ambienti diversi hanno tipi di azione/osservazione diversi. Gli algoritmi si scelgono di conseguenza.

### MADDPG (2017): il pattern CTDE

Ogni agent `i` ha un actor `mu_i(o_i)` che mappa la propria osservazione in un'azione. Ogni agent ha anche un critic `Q_i(x, a_1, ..., a_n)` che durante l'addestramento vede tutte le osservazioni e tutte le azioni. L'actor viene aggiornato con il gradiente della policy rispetto alla valutazione del critic.

```
actor update:    grad_theta_i J = E[grad_theta mu_i(o_i) * grad_a_i Q_i(x, a_1..n) at a_i=mu_i(o_i)]
critic update:   TD on Q_i(x, a_1..n) given next-state joint estimate
```

Perché CTDE: in fase di addestramento conosciamo le azioni di tutti; lo usiamo per ridurre la varianza di ogni critic. In fase di deploy ogni agent vede solo `o_i` e chiama `mu_i(o_i)`.

Modalità di fallimento: i critic crescono con gli N agent (l'input include tutte le azioni). Non scala oltre ~10 agent senza approssimazioni.

### QMIX (2018): value decomposition

Solo cooperativo. Il valore d'azione congiunto `Q_tot` è una funzione di mixing monotona dei Q dei singoli agent:

```math
Q_{\text{tot}}(\tau, a) = f\big(Q_1(\tau_1, a_1), \ldots, Q_n(\tau_n, a_n)\big), \quad \frac{\partial f}{\partial Q_i} \ge 0
```

La monotonicità garantisce che `argmax_a Q_tot` si possa calcolare facendo scegliere a ogni agent `argmax_{a_i} Q_i` in modo indipendente. È **esattamente la proprietà di esecuzione decentralizzata** che ti serve. In fase di addestramento, una rete di mixing produce `Q_tot` dai Q dei singoli agent.

Perché QMIX vince su SMAC: la micro-gestione cooperativa di StarCraft ha agent omogenei, osservazioni locali, ricompensa globale: un adattamento perfetto per la value decomposition.

Modalità di fallimento: il vincolo di monotonicità è restrittivo; alcuni task hanno strutture di ricompensa non scomponibili in modo monotono (un agent che si sacrifica per il team). Le estensioni (QTRAN, QPLEX) lo allentano.

### MAPPO (2022): il default trascurato

Multi-Agent PPO: PPO con una funzione di valore centralizzata. Ogni agent ha la propria policy; tutti gli agent condividono (o hanno per-agent) funzioni di valore che vedono lo stato completo. Yu et al. 2022 hanno confrontato MAPPO con MADDPG, QMIX e le loro estensioni su cinque benchmark e hanno trovato che:

- MAPPO eguaglia o batte i metodi MARL off-policy su particle-world, SMAC, Google Research Football, Hanabi, MPE.
- Richiede una taratura minima degli iperparametri.
- Addestramento stabile; riproducibile tra i seed.

La comunità ha sottovalutato il MARL on-policy fino a questo paper. Nel 2026 MAPPO è la baseline predefinita per il MARL cooperativo; ogni nuovo metodo deve batterla.

### Perché dovrebbe interessare a chi sviluppa agent LLM

Tre usi diretti:

1. **Addestramento del router.** Un meta-agent sceglie quale sotto-agent gestisce un task. È un problema MARL con N sotto-agent decentralizzati e un router centralizzato. MAPPO si adatta.
2. **Emergere dei ruoli.** Nelle simulazioni di generative agent, addestrare gli agent ad adottare ruoli complementari nel tempo è un problema MARL sotto mentite spoglie. La value decomposition in stile QMIX forza la complementarità per costruzione.
3. **Uso degli strumenti multi-agent.** Quando gli agent condividono strumenti e competono per il budget, addestrarli con CTDE produce policy locali distribuibili che rispettano i vincoli di risorse.

Avvertenza pratica: nel 2026 la maggior parte dei sistemi di agent LLM in produzione impartisce le policy tramite prompt anziché addestrarle. Il MARL entra in gioco quando hai (a) molti dati di interazione, (b) un chiaro segnale di ricompensa e (c) la volontà di investire in infrastruttura di addestramento.

### CTDE come design pattern oltre l'RL

Anche senza addestramento, il CTDE è un utile pattern architetturale:

- In fase di *design*, assumi la piena visibilità del team.
- A *runtime*, imponi l'esecuzione decentralizzata: ogni agent vede solo `o_i`.

Il pattern ti costringe a tenere esplicito lo stato di ciascun agent e a pensare fin dall'inizio all'osservabilità parziale. Molti sistemi multi-agent di produzione assumono in silenzio uno stato condiviso ovunque: la disciplina CTDE lo previene.

### Il problema della non stazionarietà

Quando più agent imparano contemporaneamente, l'ambiente di ciascun agent (che include le policy degli altri) è non stazionario. Le dimostrazioni classiche dell'RL a singolo agent si rompono. Gli algoritmi MARL di questa lezione lo affrontano tutti:

- MADDPG: il critic globale vede tutte le azioni, quindi la sua stima di valore è stazionaria.
- QMIX: la value decomposition sposta l'apprendimento in uno spazio di Q congiunto dove l'ottimalità è ben definita.
- MAPPO: la funzione di valore centralizzata smorza la varianza dovuta ai cambiamenti di policy degli altri.

Nei sistemi di agent LLM la non stazionarietà si manifesta come "il mio agent funzionava il mese scorso, ora che quell'altro agent a monte è cambiato, il mio si comporta male". Addestrare il MARL con CTDE è la soluzione di principio; le correzioni a livello di prompt sono più rapide ma meno durature.

### Cosa questa lezione NON copre

Addestrare reti vere è un argomento della Phase 09. Questa lezione costruisce versioni con policy scriptate che dimostrano i pattern CTDE, value-decomposition e centralized-value senza aggiornamenti del gradiente. L'obiettivo è interiorizzare i pattern prima di passare a una libreria MARL completa (PyMARL, MARLlib, RLlib multi-agent).

```figure
sw-ctde
```

## Costruiscilo

`code/main.py` implementa tre dimostrazioni di pattern, tutte su un minuscolo grid-world cooperativo a 2 agent:

- Ambiente: 2 agent su una griglia 4x4, un pellet di ricompensa. Ricompensa = 1 se un qualsiasi agent raggiunge il pellet; il task finisce.
- `IndependentAgents`: ogni agent tratta gli altri come ambiente. Baseline.
- `MADDPGStyle`: un critic centralizzato calcola un valore congiunto; le policy degli actor si aggiornano da esso. Miglioramento della policy scriptato.
- `QMIXStyle`: value decomposition con un mixer monotono.
- `MAPPOStyle`: funzione di valore centralizzata; le policy si aggiornano rispetto alla baseline condivisa.

Tutti e quattro eseguono gli stessi episodi e riportano la media dei passi fino all'obiettivo. Le varianti CTDE convergono verso percorsi più brevi rispetto alla baseline indipendente.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

Output atteso: gli agent indipendenti impiegano in media ~6 passi; le varianti CTDE convergono verso ~3.5 passi (l'ottimo per la griglia 4x4 è 3). La differenza di pattern emerge nonostante le policy scriptate.

## Usalo

`outputs/skill-marl-picker.md` è una skill che sceglie un algoritmo MARL per un dato task multi-agent: cooperativo o competitivo, omogeneo o eterogeneo, tipo di spazio delle azioni, scala, segnale di ricompensa.

## Mettilo in produzione

Il MARL in produzione è raro. Quando lo usi:

- **Parti da MAPPO.** Il paper del 2022 lo ha stabilito come baseline; riprodurlo per primo fa risparmiare settimane di rincorsa a metodi più sofisticati.
- **Registra il flusso di osservazioni e azioni di ogni agent.** Fare il debug del MARL senza tracce per agent è senza speranza.
- **Separa il codice di addestramento dal codice di esecuzione.** Il CTDE è una disciplina; fai in modo che il percorso di esecuzione veda davvero solo `o_i`.
- **Avvertenza sul reward shaping.** Il MARL è estremamente sensibile al design della ricompensa. Un solo bug di coordinazione nello shaping e gli agent imparano a sfruttarlo. Esegui test avversari.
- **Per gli agent LLM**, considera prima le policy a livello di prompt. Investi nell'addestramento MARL solo quando dati di interazione + segnale di ricompensa + infrastruttura sono tutti presenti.

## Esercizi

1. Esegui `code/main.py`. Misura il divario nei passi fino all'obiettivo tra agent indipendenti e agent in stile MAPPO. Il divario cresce o si riduce su una griglia 6x6?
2. Implementa una variante competitiva: due agent, un pellet, riceve la ricompensa solo il primo che lo raggiunge. Quale pattern gestisce la competizione in modo pulito? Storicamente MADDPG.
3. Leggi MADDPG (arXiv:1706.02275), Sezione 3. Implementa la regola esatta di aggiornamento del critic in modo simbolico, in pseudocodice con parole tue.
4. Leggi MAPPO (arXiv:2103.01955). Perché gli autori sostengono che valore centralizzato + PPO batte il MARL off-policy sui loro benchmark? Elenca le tre affermazioni più forti.
5. Applica il CTDE come design pattern a un ipotetico sistema di agent LLM (ad es. agent di ricerca + summarizer + coder). Quale informazione congiunta è disponibile in fase di design ma non a runtime?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| MARL | "Multi-Agent RL" | Apprendimento per rinforzo per sistemi multi-agent. |
| CTDE | "Centralized Training, Decentralized Execution" | Addestra con informazione globale; distribuisci con policy locali. |
| MADDPG | "Multi-Agent DDPG" | CTDE con un critic per agent che vede tutte le osservazioni + azioni. |
| QMIX | "Value decomposition" | Mixing monotono dei Q dei singoli agent. Cooperativo. |
| MAPPO | "Multi-Agent PPO" | PPO con funzione di valore centralizzata. Baseline predefinita del 2026. |
| Value decomposition | "Somma dei Q individuali" | Q congiunto rappresentato come funzione monotona dei Q dei singoli agent. |
| Non-stationarity | "Bersagli mobili" | L'ambiente di ogni agent cambia man mano che gli altri imparano. Il problema centrale del MARL. |
| On-policy / off-policy | "Impara dalla corrente / dal replay" | PPO è on-policy (MAPPO); DDPG e Q-learning sono off-policy. |
| SMAC | "StarCraft Multi-Agent Challenge" | Benchmark di micro-gestione cooperativa; il terreno di casa di QMIX. |

## Letture consigliate

- [Lowe et al. — Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments](https://arxiv.org/abs/1706.02275) — MADDPG; NeurIPS 2017
- [Rashid et al. — QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning](https://arxiv.org/abs/1803.11485) — QMIX; ICML 2018
- [Yu et al. — The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955) — MAPPO; NeurIPS 2022
- [BAIR blog post on MAPPO](https://bair.berkeley.edu/blog/2021/07/14/mappo/) — inquadramento leggibile del risultato di MAPPO
- [SMAC repository](https://github.com/oxwhirl/smac) — StarCraft Multi-Agent Challenge
