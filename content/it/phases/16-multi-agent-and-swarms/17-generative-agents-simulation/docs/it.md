# Generative agent e simulazione emergente

> Park et al. 2023 (UIST '23, arXiv:2304.03442) hanno popolato **Smallville**, una sandbox di 25 agent, con un'architettura in tre parti: **memory stream** (log in linguaggio naturale), **reflection** (sintesi di livello superiore che l'agent genera sul proprio stream) e **plan** (comportamento a livello di giornata, poi sotto-piani). Il risultato storico è l'emergere della festa di San Valentino: un agent con il seme "vuole organizzare una festa di San Valentino", senza ulteriori script, ha prodotto inviti diffusi nella popolazione, date coordinate e la festa si è svolta, con 24 agent che all'inizio non ne sapevano nulla. Le ablazioni mostrano che tutti e tre i componenti sono necessari per la credibilità. I fallimenti documentati sono errori di norme spaziali (entrare in negozi chiusi, condividere bagni per una sola persona). È l'architettura di riferimento per le simulazioni di agent e la valutazione sociale multi-agent nel 2026.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 04 (Primitive Model), Phase 16 · 13 (Shared Memory)
**Time:** ~75 minutes

## Problema

La maggior parte dei sistemi multi-agent sono team rigidamente scriptati: il planner pianifica, il coder scrive codice, il reviewer revisiona. Funziona per i task ben definiti. Non cattura il comportamento emergente e non scriptato che nasce quando gli agent hanno memoria, priorità e un mondo aperto. La ricerca, la simulazione sociale e sempre più la game AI hanno bisogno di questo secondo tipo.

L'architettura Smallville è il benchmark in questo campo. Prima di Park 2023 le migliori simulazioni di agent erano esecutori superficiali di script; dopo, questo pattern è lo standard per i generative agent nei mondi aperti. Se costruisci una simulazione di agent nel 2026, o usi i tre componenti di Smallville o giustifichi esplicitamente perché non lo fai.

## Concetto

### I tre componenti

**Memory stream.** Un log append-only di osservazioni, azioni, riflessioni e piani. Ogni voce ha un timestamp, un tipo, una descrizione (in linguaggio naturale) e metadati derivati: **recency**, **importance** (autovalutata dall'agent da 1 a 10) e **relevance** (similarità del coseno rispetto alla query corrente).

```
[2026-02-14 09:12:03] observation: Isabella Rodriguez asked me if I like jazz
[2026-02-14 09:14:22] reflection:   I enjoy long conversations about music
[2026-02-14 10:05:00] plan:         Attend Isabella's Valentine's Day party tonight
```

Il recupero dalla memoria combina i tre punteggi: `score = w_recency * e^(-decay * age) + w_importance * importance + w_relevance * cos_sim`. Le prime k voci entrano nel prompt corrente.

**Reflection.** Periodicamente (ogni N memorie o su eventi importanti) l'agent genera sintesi di ordine superiore a partire dalle memorie recenti. Le voci di riflessione tornano nello stream e sono recuperabili come qualsiasi altra memoria. È così che gli agent costruiscono "comprensioni": l'equivalente architetturale delle convinzioni a lungo termine.

**Plan.** Scomposizione dall'alto verso il basso. Prima un piano a livello di giornata a grandi linee ("vai al lavoro, cena con Klaus"). Poi piani a livello di ora. Poi piani a livello di azione. I piani sono rivedibili: quando un'osservazione contraddice un piano, l'agent ripianifica il segmento interessato.

### Perché servono tutti e tre (ablazione)

Park et al. hanno eseguito ablazioni eliminando a turno osservazione, riflessione e piano. Ogni ablazione danneggia la credibilità:

- Senza **observation** l'agent perde il contesto e agisce su convinzioni obsolete.
- Senza **reflection** l'agent non riesce a formare convinzioni di ordine superiore; le interazioni restano superficiali.
- Senza **plan** il comportamento diventa rumore reattivo; gli obiettivi si dissolvono.

I punteggi di credibilità assegnati da valutatori umani sono più alti con tutti e tre; eliminarne uno produce una regressione misurabile.

### L'emergere della festa di San Valentino

Un agent, Isabella Rodriguez, riceve come seme l'obiettivo "wants to throw a Valentine's Day party at Hobbs Cafe on Feb 14 at 5pm". Gli altri 24 agent non ricevono alcun seme del genere. Nel corso dei giorni simulati:

1. Il piano di Isabella include invitare le persone.
2. Ogni invito diventa un'osservazione nel memory stream di un vicino.
3. La reflection di quel vicino genera convinzioni: "Isabella is throwing a party."
4. Il piano del vicino incorpora "attend party on Feb 14."
5. I vicini lo dicono ad altri vicini. L'invito si diffonde senza coordinazione centrale.
6. Alle 17 del 14 febbraio diversi agent convergono all'Hobbs Cafe.

È emergenza in senso tecnico: un comportamento a livello di sistema (una festa) è nato da interazioni locali (inviti bilaterali + pianificazione individuale) senza un orchestratore centrale.

### Le modalità di fallimento documentate

Park et al. documentano esplicitamente:

- **Errori di norme spaziali.** Gli agent entrano in negozi chiusi. Gli agent cercano di usare lo stesso bagno per una sola persona. Gli agent mangiano in stanze non destinate a mangiare. Il modello non inferisce le norme socio-fisiche dal solo ambiente.
- **Overflow della memoria.** Le simulazioni lunghe fanno crescere il costo di recupero dalla memoria. Rimedio pratico: compattazione periodica della memoria (riassumi e pota) e decadimento sulle voci a bassa importanza.
- **Allucinazione nella reflection.** Le riflessioni possono inventare relazioni che non esistono nel memory stream. Mitigazione: includi gli id delle memorie sorgente nei prompt di riflessione e verifica al momento del recupero.

Sono modalità di fallimento rilevanti in produzione: qualsiasi simulazione di agent del 2026 le eredita.

### Regole di implementazione dei tre componenti

1. **La memoria è append-only.** Non modificare mai una voce di memoria. Le correzioni sono nuove voci.
2. **I punteggi di importanza costano poco.** Chiama l'LLM per valutare l'importanza da 1 a 10 al momento della scrittura. Metti il punteggio in cache.
3. **Il recupero è ordinato, non filtrato.** Top-k per punteggio combinato; non usare filtri rigidi (che perdono contesto).
4. **La reflection gira periodicamente.** Attivala quando la somma delle importanze delle memorie non elaborate supera una soglia (es. 150).
5. **I piani sono rivedibili.** Quando una nuova osservazione contraddice un piano, rigenera solo il segmento interessato, non l'intero piano.

### Generative agent oltre Smallville

La letteratura di seguito del 2024-2026 estende l'architettura:

- **Simulazione sociale multi-agent per policy / ricerca di mercato.** Popolazioni in stile Smallville simulano il comportamento degli utenti in risposta alle feature. Più veloci degli A/B test; l'accuratezza è contestata.
- **NPC AI per i giochi.** Gli RPG con agent Smallville producono trame emergenti invece di missioni scriptate.
- **Benchmark di valutazione dei generative agent.** Invece dell'accuratezza sul task, la metrica diventa credibilità + coerenza del comportamento su esecuzioni lunghe.

L'architettura è il riferimento. Le estensioni sostituiscono i componenti (vector store per la memoria, reflection potenziata dal recupero, piano neurosimbolico) ma mantengono la struttura in tre parti.

### Perché conta per l'ingegneria multi-agent

Smallville è la prova di concetto che l'emergenza multi-agent costa poco quando i componenti sono giusti. L'architettura è stata ormai replicata su modelli open source (gli LLM più piccoli perdono credibilità in modo graduale, non brusco). Qualsiasi sistema di produzione che richieda **comportamento sociale emergente** usa questa forma. Qualsiasi sistema che richieda **esecuzione di task rigorosa** usa i pattern supervisor / ruoli / primitive visti prima in questa fase.

```figure
a5-memory-reflection
```

## Costruiscilo

`code/main.py` implementa i tre componenti in Python stdlib con policy degli agent scriptate (nessun LLM reale). La demo riproduce in miniatura l'emergere della festa di San Valentino:

- `MemoryStream`: log append-only con recupero per recency/importance/relevance.
- `reflect(stream)`: reflection scriptata sulle memorie recenti ad alta importanza.
- `plan(agent_state)`: piani a livello di giornata e di ora basati sulle convinzioni correnti.
- Scenario: 5 agent. L'agent 1 parte con "throw party at 5pm". Nei tick simulati l'invito si diffonde e gli agent convergono.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

Output atteso: una traccia tick per tick. All'ultimo tick almeno 3 dei 5 agent hanno la festa nel loro piano e convergono nel luogo della festa. Il singolo seme ha prodotto l'arrivo coordinato senza alcun orchestratore.

## Usalo

`outputs/skill-simulation-designer.md` progetta una simulazione di generative agent: numero di agent, schema della memoria, cadenza della reflection, orizzonte del piano e metrica di valutazione.

## Mettilo in produzione

Regole per le simulazioni in produzione:

- **La memoria è il database.** Scegli uno store vero (database vettoriale, Postgres) su larga scala. La stdlib in memoria è per i prototipi.
- **Registra la traccia di recupero.** Per ogni azione, registra le top-k memorie che l'hanno guidata. È la tua capacità di debug.
- **Imposta un budget di token per agent.** Il recupero + reflection + piano di ogni agent per tick richiede $O(k)$ chiamate LLM. N agent × T tick × chiamate-per-tick possono superare di molto il tuo budget.
- **Compatta periodicamente la memoria.** Riassumi e pota le voci a bassa importanza. La policy di retention è una decisione di design, non un dettaglio.
- **Rileva esplicitamente le violazioni di norme spaziali / sociali.** L'architettura non le impara.

## Esercizi

1. Esegui `code/main.py`. Conferma che 3+ agent convergono alla festa. Porta gli agent a 10: l'emergenza avviene ancora?
2. Rimuovi il passo di reflection. Che aspetto ha il comportamento? Collegalo al risultato dell'ablazione in Park 2023.
3. Introduci un obiettivo concorrente con seme ("Klaus wants to give a research talk at 5pm"). Gli agent si dividono o un obiettivo domina? Che cosa lo determina?
4. Aggiungi vincoli spaziali: l'Hobbs Cafe ospita al massimo 4 agent. La simulazione gestisce l'overflow in modo corretto o cade nel pattern di fallimento del "bagno per una sola persona"?
5. Leggi Park et al. (arXiv:2304.03442), Sezione 6 (esperimenti sul comportamento emergente). Individua un comportamento non riproducibile nella tua miniatura. Quale componente dell'architettura dovresti potenziare?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Memory stream | "Il diario dell'agent" | Log append-only di osservazioni, azioni, riflessioni, piani. |
| Recency | "Quanto è recente la memoria" | Punteggio a decadimento esponenziale in base all'età. |
| Importance | "Quanto sta a cuore all'agent" | Autovalutata da 1 a 10 al momento della scrittura. In cache. |
| Relevance | "Quanto è legata alla query corrente" | Similarità del coseno (basata su embedding). |
| Reflection | "Convinzione di ordine superiore" | Sintesi generata dalle memorie recenti, reinserita come nuova memoria. |
| Plan | "Scomposizione giorno/ora/azione" | Albero di piani dall'alto verso il basso. Rivedibile quando le osservazioni lo contraddicono. |
| Smallville | "La sandbox di Park 2023" | Simulazione a 25 agent che ha prodotto l'emergere della festa di San Valentino. |
| Believability | "La metrica di qualità" | Punteggio assegnato da valutatori umani su quanto il comportamento sembri quello di un agent plausibile. |

## Letture consigliate

- [Park et al. — Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442) — l'architettura di riferimento
- [UIST '23 paper page](https://dl.acm.org/doi/10.1145/3586183.3606763) — sede di pubblicazione
- [Smallville code release](https://github.com/joonspk-research/generative_agents) — implementazione Python di riferimento
- [Hayes-Roth 1985 — A Blackboard Architecture for Control](https://www.sciencedirect.com/science/article/abs/pii/0004370285900639) — antecedente per gli agent con memoria strutturata
