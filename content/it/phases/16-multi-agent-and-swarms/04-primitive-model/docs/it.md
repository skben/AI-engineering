# Il modello delle primitive multi-agent

> Quattro primitive, niente di più — l'agent, l'handoff, lo stato condiviso, l'orchestrator — coprono uno spazio di progettazione a quattro dimensioni, e i principali framework multi-agent in circolazione nel 2026 (AutoGen, LangGraph, CrewAI, OpenAI Agents SDK, Microsoft Agent Framework) ne sono punti. Questa lezione costruisce le primitive da zero, esegue un sistema giocattolo su tutte e quattro, poi mappa ogni framework importante sugli stessi assi, così puoi leggere qualunque nuova release in un paragrafo.

**Type:** Learn
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 (Agent Engineering), Phase 16 · 01 (Why Multi-Agent)
**Time:** ~60 minutes

## Problema

Ogni sei mesi esce un nuovo framework multi-agent. AutoGen nel 2023. CrewAI nel 2024. LangGraph e OpenAI Swarm nel 2024. Google ADK nell'aprile 2025. Microsoft Agent Framework RC nel febbraio 2026. Ogni comunicato stampa sostiene di essere "l'astrazione giusta."

Se provi a impararli uno alla volta ti esaurisci. Le API sembrano diverse. La documentazione non è d'accordo su cosa sia un "agent." Un framework chiama la sua memoria condivisa "blackboard," un altro la chiama "message pool," un terzo "StateGraph." Cominci a sospettare che il settore giri semplicemente a vuoto.

Non è così. Sotto il marketing, le quattro primitive sono stabili. Imparale una volta e leggi ogni nuovo framework in un paragrafo.

## Concetto

### Le quattro primitive

1. **Agent** — un system prompt più una lista di strumenti. Senza stato: ogni esecuzione parte dal suo system prompt e dalla cronologia corrente dei messaggi.
2. **Handoff** — un trasferimento strutturato del controllo da un agent a un altro. Meccanicamente, una tool call che restituisce un nuovo agent oppure un arco del grafo che segue una condizione.
3. **Stato condiviso** — qualunque struttura dati che più di un agent può leggere (a volte scrivere). Message pool, blackboard, key-value store, memoria vettoriale.
4. **Orchestrator** — chi decide chi parla dopo. Le opzioni: un grafo esplicito (deterministico), un selettore di speaker basato su LLM (morbido), la chiamata di handoff dell'ultimo speaker (OpenAI Swarm) oppure uno scheduler su una coda (architettura swarm).

Questo è l'intero spazio di progettazione. Ogni framework sceglie dei default per ciascun asse; il resto è sintassi di superficie.

### Come ogni framework del 2026 si mappa su queste primitive

| Framework | Agent | Handoff | Stato condiviso | Orchestrator |
|-----------|-------|---------|--------------|--------------|
| OpenAI Swarm / Agents SDK | `Agent(instructions, tools)` | lo strumento restituisce un Agent | problema di chi chiama | la prossima chiamata di handoff dell'LLM |
| AutoGen v0.4 / AG2 | `ConversableAgent` | speaker-selector su GroupChat | message pool | funzione di selezione (LLM o round-robin) |
| CrewAI | `Agent(role, goal, backstory)` | `Process.Sequential / Hierarchical` | output dei Task concatenati | manager LLM o ordine statico |
| LangGraph | funzione nodo | arco del grafo + condizione | reducer di `StateGraph` | il grafo, deterministico |
| Microsoft Agent Framework | agent + pattern di orchestrazione | specifico del pattern | thread / contesto | specifico del pattern |
| Google ADK | agent + card A2A | task A2A | artifact A2A | decide l'host |

Le differenze di superficie sembrano enormi. Sotto: le stesse quattro manopole.

### Perché è importante

Una volta viste le primitive, il confronto tra framework diventa una breve checklist:

- L'orchestrator si fida dell'LLM per instradare (Swarm) o fissa l'instradamento nel codice (LangGraph)?
- Lo stato condiviso è a cronologia completa (GroupChat) o proiettato (reducer di StateGraph)?
- Gli agent possono modificare i prompt l'uno dell'altro (manager di CrewAI) o possono solo fare handoff (Swarm)?

Queste tre domande rispondono all'80% di quale framework si adatti a un dato problema. Smetti di cercare "il miglior framework multi-agent" e cominci a progettare sull'asse che ti interessa davvero.

### L'intuizione sull'assenza di stato

Ogni primitiva tranne lo stato condiviso è senza stato. L'agent è una funzione di (prompt, strumenti). L'handoff è una chiamata di funzione. L'orchestrator è uno scheduler. **L'unica cosa con stato nel sistema è lo stato condiviso.** È lì che vivono tutti i bug interessanti: memory poisoning (Lesson 15), ordinamento dei messaggi, versionamento, contesa in scrittura.

I framework che nascondono lo stato condiviso (Swarm) scaricano il problema su chi chiama. I framework che lo centralizzano (checkpoint di LangGraph, pool di AutoGen) lo rendono ispezionabile, ma spostano il costo di coordinamento sull'implementazione dello stato condiviso.

### Anatomia di una singola primitiva

#### Agent

```
Agent = (system_prompt, tools, model, optional_name)
```

Nessuna memoria. Nessuno stato. Due agent con lo stesso system prompt e gli stessi strumenti sono intercambiabili. Tutto ciò che sembra stato per-agent è in realtà nello stato condiviso o nel protocollo di handoff.

#### Handoff

```
Handoff = (from_agent, to_agent, reason, payload)
```

Dominano tre implementazioni:

- **Valore di ritorno di una funzione** — lo strumento restituisce l'agent successivo. È il pattern di OpenAI Swarm. Gli agent portano l'instradamento nei propri schemi degli strumenti.
- **Arco del grafo** — LangGraph. Gli archi sono dichiarativi. L'LLM produce un valore; una condizione seleziona il nodo successivo.
- **Selezione dello speaker** — AutoGen GroupChat. Una funzione di selezione (a volte essa stessa una chiamata LLM) legge il pool e sceglie chi parla dopo.

#### Stato condiviso

```
SharedState = { messages: [], artifacts: {}, context: {} }
```

Come minimo, una lista di messaggi. Spesso di più: artifact strutturati (output dei Task di CrewAI), contesto tipizzato (reducer di LangGraph), memoria esterna (MCP, database vettoriale).

Due topologie: **pool completo** (ogni agent vede ogni messaggio) e **proiettato** (gli agent vedono una vista limitata al proprio ruolo). I pool completi sono semplici e scalano male. I pool proiettati scalano ma richiedono una progettazione dello schema in anticipo.

#### Orchestrator

```
Orchestrator = ({state, last_speaker}) -> next_agent
```

Quattro varianti:

- **Statico** — il grafo è fissato in fase di build (LangGraph deterministico, CrewAI Sequential).
- **Selezionato da LLM** — un LLM legge il pool e sceglie lo speaker successivo (AutoGen, CrewAI Hierarchical).
- **Guidato dall'handoff** — l'agent corrente decide chiamando uno strumento di handoff (Swarm).
- **Guidato dalla coda** — i worker prelevano da una coda condivisa; nessuno speaker successivo esplicito (architetture swarm, Matrix).

### Cosa cambia tra i framework

Una volta fissate le primitive, le decisioni di progetto rimanenti sono:

- **Strategia di memoria** — checkpointing effimero o durevole (checkpointer di LangGraph).
- **Confine di sicurezza** — chi può approvare un handoff (human-in-the-loop).
- **Contabilità dei costi** — budget di token per agent.
- **Osservabilità** — tracciare gli handoff, persistere lo stato per il replay.

Tutte implementabili sopra le primitive. Nessuna è una nuova primitiva.

```figure
a5-primitive-radar
```

## Costruiscilo

`code/main.py` implementa le quattro primitive in ~150 righe di Python stdlib. Nessun vero LLM — ogni agent è una policy scriptata, così l'attenzione resta sulla struttura di coordinamento.

Il file esporta:

- `Agent` — una dataclass con nome, system prompt, strumenti, funzione di policy.
- `Handoff` — una funzione che restituisce un nuovo agent.
- `SharedState` — un message pool thread-safe.
- `Orchestrator` — tre varianti: `StaticOrchestrator`, `HandoffOrchestrator`, `LLMSelectorOrchestrator` (simulato).

La demo esegue la stessa pipeline a tre agent (ricerca → scrittura → revisione) con tutti e tre i tipi di orchestrator e stampa il message pool alla fine. Puoi vedere che gli output differiscono solo per *chi sceglie il successivo*; gli agent e lo stato condiviso sono identici tra le esecuzioni.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output atteso: tre esecuzioni degli orchestrator, una per pattern. Ognuna stampa il message pool finale. L'esecuzione guidata dall'handoff raggiunge meno agent se il ricercatore decide di aver finito in anticipo — è il compromesso dell'instradamento via LLM in miniatura.

## Usalo

`outputs/skill-primitive-mapper.md` è una skill che legge qualunque codebase o documentazione di un framework multi-agent e restituisce la mappatura sulle quattro primitive. Eseguila su una nuova release di un framework per ottenere una comprensione in un paragrafo prima di leggere la documentazione in profondità.

## Mettilo in produzione

Prima di adottare un nuovo framework, scrivi la mappatura delle primitive per esso. Se non ci riesci, la documentazione è incompleta oppure il framework sta inventando una quinta primitiva (raro — cerca un tipo di stato condiviso che non hai ancora visto).

Fissa la mappatura nel tuo documento di architettura. Quando entra un nuovo membro del team, mandagli la mappatura prima della documentazione delle API. Quando cambiano le versioni del framework, fai il diff della mappatura, non del changelog.

## Esercizi

1. Esegui `code/main.py` tre volte con policy degli agent diverse. Osserva come la scelta dell'orchestrator cambia quali agent vengono eseguiti.
2. Implementa un quarto tipo di orchestrator: uno guidato dalla coda in cui gli agent fanno polling sullo stato condiviso per cercare lavoro. Quale deadlock può verificarsi e come lo rilevi?
3. Prendi il quickstart di LangGraph (https://docs.langchain.com/oss/python/langgraph/workflows-agents) e riscrivilo con le quattro primitive. Quali astrazioni di LangGraph si mappano 1:1 e quali sono wrapper di comodo?
4. Leggi il cookbook di OpenAI Swarm (https://developers.openai.com/cookbook/examples/orchestrating_agents). Individua quale delle quattro primitive Swarm rende più ergonomica e quale scarica su chi chiama.
5. Trova un framework in questa tabella che nasconda del tutto lo stato condiviso. Spiega cosa si rompe quando gli agent devono coordinarsi attraverso gli handoff senza rileggere la cronologia.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Agent | "Un LLM con strumenti" | Una tripla `(system_prompt, tools, model)`. Senza stato. |
| Handoff | "Trasferimento del controllo" | Una chiamata strutturata che nomina l'agent successivo e un payload opzionale. Tre implementazioni: valore di ritorno di funzione, arco del grafo, selezione dello speaker. |
| Stato condiviso | "Memoria" / "contesto" | L'unica parte con stato di un sistema multi-agent. Message pool o blackboard. |
| Orchestrator | "Coordinatore" | Chi decide chi esegue dopo. Grafo statico, selettore LLM, guidato dall'handoff o guidato dalla coda. |
| Primitiva | "Astrazione" | Uno dei quattro assi che ogni framework parametrizza. Non è una funzionalità di un framework. |
| Message pool | "Cronologia di chat condivisa" | Stato condiviso a cronologia completa. Facile da ragionare, scala male. |
| Stato proiettato | "Vista limitata" | Vista specifica per ruolo sullo stato condiviso. Scala, richiede progettazione dello schema. |
| Selezione dello speaker | "Chi parla dopo" | Pattern di orchestrator in cui una funzione (spesso un LLM) sceglie l'agent successivo da un gruppo. |

## Letture consigliate

- [OpenAI cookbook: Orchestrating Agents — Routines and Handoffs](https://developers.openai.com/cookbook/examples/orchestrating_agents) — la formulazione più chiara dell'orchestrazione guidata dall'handoff
- [AutoGen stable docs](https://microsoft.github.io/autogen/stable/) — GroupChat + selezione dello speaker è il riferimento per l'orchestrazione selezionata da LLM
- [LangGraph workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — orchestrazione ad archi del grafo e stato condiviso basato su reducer
- [CrewAI introduction](https://docs.crewai.com/en/introduction) — agent con role-goal-backstory, processi Sequential / Hierarchical
- [AG2 (community AutoGen continuation)](https://github.com/ag2ai/ag2) — la linea AutoGen v0.2 ancora attiva dopo che Microsoft ha portato la v0.4 in manutenzione
