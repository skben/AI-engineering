# Ottimizzazione a sciame per gli LLM (PSO, ACO)

> L'ottimizzazione bio-ispirata sta tornando in scena con gli LLM. **LMPSO** (arXiv:2504.09247) usa il PSO in cui la velocità di ogni particella è un prompt e l'LLM genera il candidato successivo; funziona bene su output a sequenza strutturata (espressioni matematiche, programmi). **Model Swarms** (arXiv:2410.11163) tratta ogni esperto LLM come una particella PSO su una varietà dei pesi del modello e riporta un **guadagno medio del 13.3%** su 12 baseline in 9 dataset con soli 200 esempi. **SwarmPrompt** (ICAART 2025) ibrida PSO + Grey Wolf per l'ottimizzazione dei prompt. **AMRO-S** (arXiv:2603.12933) usa specialisti con feromoni ispirati all'ACO per il routing multi-agent LLM: **speedup di 4.7x**, evidenza di routing interpretabile, aggiornamento asincrono con quality gate che separa l'inferenza dall'apprendimento. Questa lezione implementa il PSO sullo spazio dei parametri del prompt e l'ACO sul routing degli agent, misura perché questi algoritmi classici si adattano all'era degli LLM e quando invece no.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 09 (Parallel Swarm Networks), Phase 16 · 14 (Consensus and BFT)
**Time:** ~75 minutes

## Problema

Hai un prompt che ottiene il 62% sulla valutazione del tuo task. Vuoi migliorarlo. La mossa ingenua è il ritocco manuale senza gradiente, che scala male. L'apprendimento per rinforzo richiede segnali di ricompensa e abbastanza rollout per addestrare. La backpropagation attraverso i prompt non è davvero possibile: il prompt è una stringa discreta, non un parametro differenziabile.

L'ottimizzazione bio-ispirata classica (PSO per spazi di ricerca continui, ACO per la selezione di percorsi) è stata progettata proprio per questo regime: senza gradiente, basata su popolazione, economica per valutazione. Abbinala agli LLM per il passo di ricerca senza gradiente e ottieni un ottimizzatore sorprendentemente pratico.

Gli stessi pattern si applicano al *routing* degli agent nei sistemi multi-agent. Una traccia di feromoni in stile ACO registra quale agent ha funzionato meglio su quale tipo di task, permette al router di sfruttare la traccia e fa decadere i feromoni così che le rotte possano essere riscoperte.

## Concetto

### Ripasso del PSO (Kennedy & Eberhart 1995)

Particle Swarm Optimization: una popolazione di particelle in uno spazio di ricerca continuo. Ogni particella ha posizione `x_i` e velocità `v_i`. A ogni iterazione:

```
v_i <- w * v_i + c1 * r1 * (p_best_i - x_i) + c2 * r2 * (g_best - x_i)
x_i <- x_i + v_i
evaluate fitness(x_i)
update p_best_i if improved
update g_best if global best
```

Dove `p_best` è il migliore della singola particella, `g_best` è il migliore dello sciame, `w, c1, c2` sono i pesi di inerzia + cognitivo + sociale, `r1, r2` sono fattori casuali.

### PSO sugli output degli LLM: LMPSO

arXiv:2504.09247 adatta il PSO agli output strutturati generati da LLM (espressioni matematiche, programmi). Ogni particella è un output candidato. La velocità è un *prompt* che descrive come modificare l'output corrente verso il migliore personale/globale. L'LLM genera il nuovo output a partire dal prompt di velocità. L'"inerzia" della velocità è un prompt come "make small incremental changes".

Funziona bene quando:
- L'output è strutturato (analizzabile, valutabile).
- La fitness è automatica (esecuzione di test, valutazione aritmetica).
- La popolazione è piccola (~10-30 particelle) così che le chiamate LLM totali restino gestibili.

Non funziona bene quando la fitness richiede una revisione umana: il costo per iterazione diventa proibitivo.

### Model Swarms

arXiv:2410.11163 porta il PSO fuori dal livello degli output e dentro il livello del *modello*. Ogni "particella" è un LLM esperto (parametri). Lo sciame sposta i parametri verso il migliore collettivo con un aggiornamento senza gradiente. Riportato: guadagno medio del 13.3% su 12 baseline in 9 dataset, con soli 200 esempi per iterazione.

L'intuizione chiave è che i modelli LLM esperti sono già vicini in una varietà di parametri condivisa (pesi di adapter, delta LoRA). Il PSO su questo sottospazio a bassa dimensione è economico ed efficace.

### Ripasso dell'ACO (Dorigo 1992)

Ant Colony Optimization: le formiche attraversano un grafo; ogni percorso ha una traccia di feromoni. Le probabilità di movimento delle formiche sono pesate dalla forza del feromone. Le formiche che completano il task depositano feromone proporzionale alla qualità della soluzione. Il feromone decade nel tempo.

### AMRO-S: ACO per il routing degli agent

arXiv:2603.12933 usa l'ACO per il routing multi-agent. Ogni tipo di task è una "destinazione"; ogni agent è una possibile rotta. I feromoni rafforzano le rotte che producono buoni output. Contributi chiave:

- **Evidenza di routing interpretabile.** La forza del feromone è un segnale leggibile da un essere umano.
- **Aggiornamento asincrono con quality gate.** I feromoni si aggiornano solo dopo che i controlli di qualità sono superati, separando l'inferenza dall'apprendimento.
- **Speedup di 4.7x** sul benchmark di routing multi-agent.

Il quality gate è importante: senza, gli agent veloci-ma-sbagliati accumulano feromone e il sistema si blocca su rotte cattive.

### Quando usare PSO / ACO per gli LLM

**Usa il PSO quando:**
- Lo spazio di ricerca è continuo o si mappa su parametri continui (embedding di prompt, pesi LoRA, parametri numerici di generazione).
- La fitness è economica e automatica.
- La popolazione può essere piccola (10-30).

**Usa l'ACO quando:**
- Hai un problema di routing o di selezione di percorso.
- Le decisioni si rinforzano nel tempo (gli stessi tipi di task ritornano).
- Ti serve evidenza interpretabile per le decisioni di routing.

**Non usare nessuno dei due quando:**
- La fitness richiede una revisione umana (troppo costosa per iterazione).
- Lo spazio di ricerca è discreto e combinatorio in un modo che il PSO non copre (usa invece gli algoritmi genetici).
- Le decisioni in tempo reale richiedono una latenza stretta (PSO/ACO convergono lentamente rispetto alle euristiche a passaggio singolo).

### Perché il bio-ispirato vince ancora

I metodi basati su gradiente richiedono segnali differenziabili. Gli output degli LLM e le decisioni di routing non sono banalmente differenziabili. I metodi a pseudo-gradiente (router addestrati con apprendimento per rinforzo, tuner di prompt in stile DPO) funzionano ma richiedono un addestramento costoso.

PSO e ACO richiedono solo una funzione *valutatrice*. Se puoi dare un punteggio a un output candidato o a una decisione di routing, puoi ottimizzare sullo spazio. Questo abbassa molto la soglia di applicabilità.

### Limiti pratici

- **Budget della popolazione.** N particelle × T iterazioni × costo per valutazione. Per valutazioni LLM a ~$0.02 / chiamata, un PSO a 20 particelle con 50 iterazioni costa ~$20. Pianifica di conseguenza.
- **Esplorazione contro sfruttamento.** Il tasso di decadimento dei feromoni e l'inerzia del PSO si compensano; decadimento troppo veloce → dimentichi le soluzioni; troppo lento → resti bloccato su ottimi locali iniziali.
- **Deriva catastrofica.** Entrambi gli algoritmi possono convergere e poi divergere se il paesaggio di fitness cambia (nuova distribuzione dei dati). Monitora la stabilità della best-fitness.

```figure
swarm-stigmergy
```

## Costruiscilo

`code/main.py` implementa:

- `LMPSO`: PSO sui parametri numerici del prompt (temperature, pesi top_k). La "generazione LLM" di ogni particella è simulata come funzione di fitness scriptata. Esegue l'algoritmo per 30 iterazioni e mostra la convergenza di g_best.
- `AMRO_S`: routing in stile ACO. 3 agent, 4 tipi di task, matrice dei feromoni, 100 task instradati. Stampa la distribuzione (tipo di task → scelte dell'agent) nel tempo per mostrare la formazione delle tracce.
- Confronto: routing casuale contro routing ACO sullo stesso flusso di task. Misura qualità e latenza.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

Output atteso:
- LMPSO: la fitness di g_best migliora da casuale a quasi ottimale in 30 iterazioni.
- AMRO-S: la tabella dei feromoni si stabilizza sull'agent giusto per ogni tipo di task; il routing ACO batte quello casuale del ~30-40% in qualità e riduce anche la latenza (meno retry).

## Usalo

`outputs/skill-swarm-optimizer.md` aiuta a scegliere tra PSO, ACO, algoritmi genetici e ottimizzatori basati su gradiente per i problemi di ottimizzazione di LLM / agent.

## Mettilo in produzione

- **Parti in piccolo.** 10-20 particelle, 20-50 iterazioni. Scala solo se la curva di convergenza mostra un guadagno chiaro.
- **Registra i feromoni o g_best a ogni iterazione.** Fare il debug degli ottimizzatori a sciame senza una traccia è penoso.
- **Aggiornamenti con quality gate.** Soprattutto per il routing ACO: gli agent veloci-e-sbagliati non devono accumulare feromone.
- **Reimposta il decadimento in caso di distribution shift.** Quando cambia la distribuzione della tua valutazione, i feromoni invecchiati sono obsoleti; reimpostali o raddoppia temporaneamente il tasso di decadimento.
- **Limita il costo per iterazione.** Emetti una metrica di costo per iterazione. Un PSO che costa $500 / iterazione e guadagna lo 0.5% non è rilasciabile.

## Esercizi

1. Esegui `code/main.py`. Osserva la convergenza di LMPSO. Varia la dimensione della popolazione: 5, 10, 20, 50. A quale dimensione il tempo di convergenza satura?
2. Implementa un esperimento di "deriva catastrofica": dopo l'iterazione 30, cambia la funzione di fitness. Quanto in fretta si adatta il PSO? Reimpostare `p_best` aiuta?
3. Aggiungi un quality gate ad AMRO-S: deposito di feromone solo sulle esecuzioni con punteggio di valutazione > 0.7. Come cambia la convergenza rispetto alla versione senza gate?
4. Leggi LMPSO (arXiv:2504.09247). Riporta la "velocità come prompt" del paper alla tua velocità numerica. Cosa si perde nella simulazione e cosa si conserva?
5. Leggi AMRO-S (arXiv:2603.12933). Implementa il "fast-path di inferenza" separato con aggiornamento asincrono dei feromoni. Come cambia la latenza del sistema sotto carico sostenuto?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| PSO | "Particle Swarm Optimization" | Kennedy-Eberhart 1995. Ottimizzatore senza gradiente basato su popolazione. |
| ACO | "Ant Colony Optimization" | Dorigo 1992. Ottimizzazione di percorsi/rotte tramite tracce di feromoni. |
| LMPSO | "PSO con generazione LLM" | arXiv:2504.09247. La velocità è un prompt; l'LLM produce i candidati. |
| Model Swarms | "PSO sui pesi degli esperti" | arXiv:2410.11163. Aggiornamento senza gradiente sul sottospazio dei parametri del modello. |
| AMRO-S | "ACO per il routing degli agent" | arXiv:2603.12933. Matrice dei feromoni su tipo di task × agent. |
| p_best / g_best | "Migliore personale / globale" | Le migliori soluzioni trovate finora per particella e per l'intero sciame. |
| Pheromone | "Memoria di routing" | Forza su un arco; decade nel tempo; i depositi dipendono dalla qualità. |
| Quality-gated update | "Impara solo dalle esecuzioni buone" | Deposito di feromone condizionato a un controllo di qualità. |
| Catastrophic drift | "Distribution shift" | Il paesaggio di fitness cambia; i vecchi p_best e feromoni diventano obsoleti. |

## Letture consigliate

- [Kennedy & Eberhart — Particle Swarm Optimization](https://ieeexplore.ieee.org/document/488968) — il paper sul PSO del 1995
- [Dorigo — Ant Colony Optimization](https://www.aco-metaheuristic.org/about.html) — fondamenti dell'ACO, 1992
- [LMPSO — Language Model Particle Swarm Optimization](https://arxiv.org/abs/2504.09247) — PSO per output LLM strutturati
- [Model Swarms — gradient-free LLM expert optimization](https://arxiv.org/abs/2410.11163) — PSO sul sottospazio dei pesi del modello
- [AMRO-S — ant-colony multi-agent routing](https://arxiv.org/abs/2603.12933) — routing guidato dai feromoni con quality gate
