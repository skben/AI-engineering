# Trasferimento da simulazione a realtà (Sim-to-Real)

> Una policy addestrata in un simulatore che fallisce sull'hardware è una policy che ha memorizzato il simulatore. Domain randomization, domain adaptation e system identification sono i tre strumenti per far attraversare ai controllori appresi il divario con la realtà.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 9 · 08 (PPO), Phase 2 · 10 (Bias/Variance)
**Time:** ~45 minutes

## Il problema

Addestrare un robot reale è lento, pericoloso e costoso. Un bipede ha bisogno di milioni di episodi di addestramento per imparare a camminare; un bipede reale che cade anche una sola volta rompe l'hardware. La simulazione offre reset illimitati, riproducibilità deterministica, ambienti paralleli e nessun danno fisico.

Ma i simulatori sbagliano. I cuscinetti hanno più attrito di quanto MuJoCo modelli. Le telecamere hanno una distorsione delle lenti che il simulatore non include. I motori hanno ritardi, giochi meccanici e saturazioni che il 99% dei modelli di simulazione ignora. Vento, polvere e illuminazione variabile sabotano una policy addestrata su un rendering sterile. Il **reality gap** (divario con la realtà) — la differenza sistematica fra la distribuzione simulata e quella reale — è il problema centrale dell'RL in produzione per la robotica.

Ti serve una policy *robusta al cambio di distribuzione fra simulazione e realtà*. Tre approcci storici: randomizzare il simulatore (domain randomization), adattare la policy con pochi dati reali (domain adaptation / fine-tuning), oppure identificare i parametri del sistema reale e farli coincidere (system identification). Nel 2026 la ricetta dominante combina tutti e tre con una simulazione massicciamente parallela (Isaac Sim, Isaac Lab, Mujoco MJX su GPU).

## Il concetto

![Tre regimi sim-to-real: domain randomization, adattamento, system identification](../assets/sim-to-real.svg)

**Domain Randomization (DR).** Tobin et al. 2017, Peng et al. 2018. Durante l'addestramento, randomizza ogni parametro della simulazione che potrebbe differire sul robot reale: masse, coefficienti di attrito, guadagni PD dei motori, rumore dei sensori, posizione della telecamera, illuminazione, texture, modelli di contatto. La policy apprende una distribuzione condizionale su «in quale simulazione mi trovo oggi» e generalizza sull'intero intervallo. Se il robot reale rientra nell'intervallo di addestramento, la policy funziona.

- **Vantaggio:** non servono dati reali. Una sola ricetta, molti robot.
- **Svantaggio:** un addestramento con troppa randomizzazione produce una policy «universale» ma troppo prudente. Troppo rumore ≈ troppa regolarizzazione.

**System Identification (SI).** Adatta i parametri del simulatore ai dati del mondo reale prima dell'addestramento. Se riesci a misurare l'attrito dei giunti del braccio sul robot reale, inseriscilo nella simulazione. Poi addestra una policy che si aspetta quei valori. Richiede l'accesso al sistema reale, ma riduce direttamente il reality gap.

- **Vantaggio:** obiettivo di addestramento preciso e a basso rumore.
- **Svantaggio:** l'errore residuo del modello è invisibile alla policy; piccoli effetti non identificati (ad es. la zona morta del motore) rompono comunque il deploy.

**Domain Adaptation.** Addestra in simulazione, poi fai fine-tuning con una piccola quantità di dati reali. Due varianti:

- **Real2Sim2Real:** impara un simulatore residuo $f(s, a, z) - f_{\text{sim}}(s, a)$ usando rollout reali, e addestra nella simulazione corretta. Chiude il divario senza molti dati reali.
- **Adattamento delle osservazioni:** addestra una policy che mappa le osservazioni reali in osservazioni simili a quelle simulate tramite un estrattore di feature appreso (ad es. GAN da pixel a pixel). Il controllore resta nella simulazione.

**Apprendimento privilegiato / teacher-student.** Miki et al. 2022 (quadrupede ANYmal). Addestra in simulazione un *teacher* con accesso a informazioni privilegiate (attrito reale, altezza del terreno, deriva dell'IMU). Distilla uno *student* che vede solo le osservazioni dei sensori reali. Lo student impara a ricavare le feature privilegiate dalla storia, in modo robusto rispetto ai parametri fisici.

**Simulazione massicciamente parallela.** 2024–2026. Isaac Lab, Mujoco MJX e Brax eseguono migliaia di robot in parallelo su una sola GPU. PPO con 4,096 umanoidi paralleli raccoglie anni di esperienza in poche ore. Il «reality gap» si riduce man mano che la distribuzione di addestramento si allarga; la DR diventa quasi gratuita quando ognuno di quei 4,096 ambienti ha parametri randomizzati diversi.

**La ricetta reale del 2026 (esempio: camminata di un quadrupede):**

1. Simulazione massicciamente parallela con gravità, attrito, guadagni dei motori e carico utile randomizzati.
2. Policy teacher addestrata con informazioni privilegiate (mappa del terreno, velocità reale del corpo).
3. Policy student distillata dal teacher usando solo la propriocezione (encoder dei giunti delle gambe).
4. Facoltativo: adattamento delle osservazioni con un autoencoder sull'IMU reale.
5. Deploy. Zero-shot su più di 10 ambienti. Se fallisce, qualche minuto di fine-tuning nel mondo reale con PPO vincolato dalla sicurezza.

```figure
f3-reality-gap
```

## Costruiscilo

Il codice di questa lezione è una piccola dimostrazione di domain randomization su un GridWorld con transizioni *rumorose*. Addestriamo una policy che sperimenta probabilità di slittamento randomizzate in «sim» e la valutiamo nel «reale» con un livello di slittamento mai visto in addestramento. La struttura corrisponde direttamente al trasferimento da MuJoCo all'hardware.

### Passo 1: simulazione parametrizzata

```python
def step(state, action, slip):
    if rng.random() < slip:
        action = random_perpendicular(action)
    ...
```

`slip` è un parametro che il simulatore espone. In robotica reale potrebbe essere l'attrito, la massa, il guadagno del motore: qualsiasi cosa cambi fra simulazione e realtà.

### Passo 2: addestra con DR

All'inizio di ogni episodio, campiona `slip ~ Uniform[0.0, 0.4]`. Addestra PPO / Q-learning / quello che preferisci. Fallo per molti episodi.

### Passo 3: valuta zero-shot su slittamenti «reali»

Valuta su `slip ∈ {0.0, 0.1, 0.2, 0.3, 0.5, 0.7}`. I primi quattro rientrano nel supporto di addestramento; `0.5` e `0.7` ne sono fuori. Una policy addestrata con DR dovrebbe restare quasi ottimale dentro il supporto e degradare in modo graduale fuori. Una policy addestrata con slittamento fisso sarà fragile fuori dal proprio slittamento di addestramento.

### Passo 4: confronta con l'addestramento ristretto

Addestra una seconda policy solo con `slip = 0.0`. Valutala sullo stesso intervallo di `slip`. Dovresti vedere un crollo catastrofico non appena lo slittamento reale è > 0.

## Insidie

- **Troppa randomizzazione.** Se addestri su `slip ∈ [0, 0.9]`, la policy diventa così avversa al rischio da non provare mai il percorso ottimale. Fai coincidere la distribuzione reale *attesa*, non «può succedere di tutto».
- **Troppo poca randomizzazione.** Se addestri su una fetta sottile, la policy non generalizza affatto. Usa un curriculum adattivo (Automatic Domain Randomization) che allarga la distribuzione man mano che la policy migliora.
- **Spazio dei parametri sbagliato.** Se randomizzi la cosa sbagliata (la tinta della telecamera quando il divario reale è il ritardo del motore), la DR non aiuta. Misura prima il robot reale.
- **Fuga di informazioni privilegiate.** Un teacher che usa lo stato globale per le azioni, e non solo per le osservazioni, può produrre uno student che non riesce a raggiungerlo. Assicurati che la policy del teacher sia realizzabile dallo student data la storia delle osservazioni.
- **Fallimento del trasferimento sim-to-sim.** Se la tua policy non è robusta a una variante più difficile della simulazione, non sarà robusta nemmeno al mondo reale. Prova sempre su una variante di simulazione tenuta da parte prima del deploy.
- **Nessun margine di sicurezza nel mondo reale.** Una policy che funziona in simulazione e «funziona nel reale» senza uno scudo di sicurezza a basso livello può comunque rompere l'hardware. Aggiungi limiti di velocità, di coppia e dei giunti in un controllore non appreso.

## Usalo

Lo stack sim-to-real del 2026:

| Dominio | Stack |
|--------|-------|
| Locomozione con gambe (ANYmal, Spot, umanoidi) | Isaac Lab + DR + teacher / student privilegiato |
| Manipolazione (mani destre, pick-and-place) | Isaac Lab + DR + DR-GAN per la visione |
| Guida autonoma | CARLA / NVIDIA DRIVE Sim + DR + fine-tuning reale |
| Corse di droni | RotorS / Flightmare + DR + adattamento online |
| Manipolazione con le dita / in mano | OpenAI Dactyl (DR su scala senza precedenti) |
| Bracci industriali | MuJoCo-Warp + SI + piccolo fine-tuning reale |

Per il controllo a ogni scala il flusso di lavoro è coerente: adatta la simulazione al meglio, randomizza ciò che non riesci ad adattare, addestra policy enormi, distilla, fai il deploy con uno scudo di sicurezza.

## Mettilo in produzione

Salva come `outputs/skill-sim2real-planner.md`:

```markdown
---
name: sim2real-planner
description: Plan a sim-to-real transfer pipeline for a given robot + task, covering DR, SI, and safety.
version: 1.0.0
phase: 9
lesson: 11
tags: [rl, sim2real, robotics, domain-randomization]
---

Given a robot platform, a task, and access to real hardware time, output:

1. Reality gap inventory. Suspected sources ranked by expected impact (contact, sensing, actuation delay, vision).
2. DR parameters. Exact list, ranges, distribution. Justify each range against real measurements.
3. SI steps. Which parameters to measure; measurement method.
4. Teacher/student split. What privileged info the teacher uses; what obs the student uses.
5. Safety envelope. Low-level limits, emergency stops, backup controller.

Refuse to deploy without (a) a zero-shot sim-variant test, (b) a safety shield, (c) a rollback plan. Flag any DR range wider than 3× measured real variability as likely over-randomized.
```

## Esercizi

1. **Facile.** Addestra un agent Q-learning sul GridWorld a slittamento fisso (slip=0.0). Valutalo su $\text{slip} \in \lbrace 0.0, 0.1, 0.3, 0.5 \rbrace$. Traccia ritorno contro slittamento.
2. **Medio.** Addestra un agent Q-learning con DR campionando `slip ~ Uniform[0, 0.3]`. Valutalo sullo stesso intervallo. Quanto guadagna la DR a slip=0.5 (fuori distribuzione)?
3. **Difficile.** Implementa un curriculum: parti da slip=0.0 e allarga l'intervallo di DR ogni volta che la policy raggiunge il 90% dell'ottimo. Misura i passi d'ambiente totali per arrivare a slip=0.3 zero-shot rispetto a una baseline con DR fissa.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Reality gap | «Differenza sim-reale» | Cambio di distribuzione fra fisica/sensori di addestramento e di deploy. |
| Domain randomization (DR) | «Addestra su simulazioni casuali» | Randomizza i parametri della simulazione durante l'addestramento perché la policy generalizzi. |
| System identification (SI) | «Misura il reale e adatta la simulazione» | Stima i parametri fisici reali; imposta la simulazione perché coincida. |
| Domain adaptation | «Fine-tuning su dati reali» | Piccolo fine-tuning nel mondo reale dopo l'addestramento in simulazione; può adattare osservazioni o dinamica. |
| Informazioni privilegiate | «Ground truth per il teacher» | Informazioni che solo la simulazione ha; lo student deve ricavarle dalla storia delle osservazioni. |
| Teacher/student | «Distilla da privilegiato a osservabile» | Il teacher è addestrato con scorciatoie; lo student impara a imitarlo senza. |
| ADR | «Automatic Domain Randomization» | Curriculum che allarga gli intervalli di DR man mano che la policy migliora. |
| Real2Sim | «Chiudi il divario con dati reali» | Impara un residuo per far imitare alla simulazione i rollout reali. |

## Letture consigliate

- [Tobin et al. (2017). Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907) — il paper originale sulla DR (visione per la robotica).
- [Peng et al. (2018). Sim-to-Real Transfer of Robotic Control with Dynamics Randomization](https://arxiv.org/abs/1710.06537) — DR per la dinamica, locomozione di quadrupedi.
- [OpenAI et al. (2019). Solving Rubik's Cube with a Robot Hand](https://arxiv.org/abs/1910.07113) — Dactyl, ADR su larga scala.
- [Miki et al. (2022). Learning robust perceptive locomotion for quadrupedal robots in the wild](https://www.science.org/doi/10.1126/scirobotics.abk2822) — teacher-student per ANYmal.
- [Makoviychuk et al. (2021). Isaac Gym: High Performance GPU Based Physics Simulation for Robot Learning](https://arxiv.org/abs/2108.10470) — la simulazione massicciamente parallela che guida i deploy 2025–2026.
- [Akkaya et al. (2019). Automatic Domain Randomization](https://arxiv.org/abs/1910.07113) — metodo di curriculum ADR.
- [Sutton & Barto (2018). Ch. 8 — Planning and Learning with Tabular Methods](http://incompleteideas.net/book/RLbook2020.pdf) — l'impostazione Dyna (usare un modello per pianificare + rollout) che sta alla base delle moderne pipeline sim-to-real.
- [Zhao, Queralta & Westerlund (2020). Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: a Survey](https://arxiv.org/abs/2009.13303) — tassonomia dei metodi sim-to-real con risultati di benchmark.
