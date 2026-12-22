# Pattern di orchestrazione: supervisor, swarm, gerarchico

> Quattro pattern di orchestrazione ricorrono nei framework del 2026: supervisor-worker, swarm / peer-to-peer, gerarchico, debate. L'indicazione di Anthropic: "It's about building the right system for your needs." Parti semplice; aggiungi topologia solo quando un singolo agent più cinque workflow pattern non bastano.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 12 (Workflow Patterns), Phase 14 · 25 (Multi-Agent Debate)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Nominare i quattro pattern di orchestrazione ricorrenti e quando si adatta ciascuno.
- Descrivere la raccomandazione di LangChain per il 2026: supervisione basata su tool call contro librerie di supervisor.
- Spiegare la regola "build the right system" di Anthropic e come condiziona la scelta della topologia.
- Implementare tutti e quattro in stdlib contro un comune LLM da copione.

## Il problema

I team ricorrono al "multi-agent" prima di averne bisogno. Quattro pattern ricorrono nei framework; una volta che sai nominarli, puoi scegliere quello giusto, oppure saltare del tutto la topologia.

## Il concetto

### Supervisor-worker

- Un LLM centrale di routing smista verso agent specialisti.
- Decide: tornare su se stesso, passare a uno specialista, terminare.
- Gli specialisti non parlano tra loro; tutto il routing passa per il supervisor.

Framework: `create_supervisor` di LangGraph, orchestrator-workers di Anthropic, Hierarchical Process di CrewAI.

**Raccomandazione di LangChain per il 2026:** fai la supervisione tramite tool call dirette invece di `create_supervisor`. Dà un controllo più fine sul context engineering: decidi esattamente che cosa vede ciascuno specialista.

### Swarm / peer-to-peer

- Gli agent si passano il controllo direttamente tramite una superficie di strumenti condivisa.
- Nessun router centrale.
- Latenza più bassa del supervisor (meno salti).
- Più difficile da ragionare (nessun punto di controllo unico).

Framework: topologia swarm di LangGraph, handoff di OpenAI Agents SDK (quando tutti gli agent possono passare il controllo a tutti gli altri).

### Gerarchico

- Supervisor che gestiscono sotto-supervisor che gestiscono worker.
- Implementato come sottografi annidati in LangGraph; crew annidate in CrewAI.
- Scala a popolazioni numerose di agent al prezzo di una maggiore complessità operativa.

Quando serve: quando il budget di contesto di un singolo supervisor non riesce a contenere le descrizioni di tutti gli specialisti.

### Debate

- Proponenti paralleli + critica incrociata iterativa (Lezione 25).
- Non è davvero orchestrazione, è più verifica, ma compare come scelta di topologia nei framework.

### Crew autonome contro flow deterministici

CrewAI formalizza due modalità di deployment:

- **Flow** per l'automazione deterministica guidata da eventi (punto di partenza consigliato per la produzione).
- **Crew** per la collaborazione autonoma basata su ruoli.

È ortogonale ai quattro pattern sopra, ma si mappa sulla topologia: il Flow è tipicamente supervisor o gerarchico; la Crew è tipicamente un supervisor con un router LLM.

### L'indicazione di Anthropic

"Success in the LLM space isn't about building the most sophisticated system. It's about building the right system for your needs."

Ordine di decisione:

1. Singolo agent + workflow pattern (Lezione 12): parti da qui.
2. Supervisor-worker: quando hai 2-4 specialisti.
3. Swarm: quando la latenza conta più della chiarezza del ragionamento.
4. Gerarchico: solo quando il budget di contesto del supervisor non regge.
5. Debate: quando l'accuratezza conta più del costo.

### Dove va storto questo pattern

- **Pensare prima alla topologia.** "Ci serve il multi-agent" prima di aver individuato quale problema risolve il multi-agent.
- **Handoff che rimbalzano nello swarm.** A -> B -> A -> B. Usa contatori di salti.
- **Gerarchia finta.** Tre livelli perché "enterprise"; due team reali. Comprimi.

```figure
orchestration-pattern
```

## Costruiscilo

`code/main.py` implementa tutti e quattro i pattern in stdlib contro un LLM da copione:

- `Supervisor` — router centrale.
- `Swarm` — peer-to-peer con handoff diretti.
- `Hierarchical` — supervisor di supervisor.
- `Debate` — proponenti paralleli + critica.

Ogni pattern gestisce lo stesso task con tre intenti (rimborso / bug / vendite). Le forme delle trace differiscono.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: traccia per pattern + numero di operazioni. Il supervisor è il più pulito; lo swarm il più breve; il gerarchico il più profondo; il debate il più costoso.

## Usalo

- **LangGraph** per supervisor e gerarchico (sottografi annidati).
- **OpenAI Agents SDK** per handoff-come-strumenti (a forma di supervisor).
- **CrewAI Flow** per la produzione deterministica.
- **Soluzione custom** per il debate o quando vuoi un controllo esatto.

## Mettilo in produzione

`outputs/skill-orchestration-picker.md` sceglie una topologia e la implementa.

## Esercizi

1. Converti un supervisor-worker in uno swarm eliminando il router. Che cosa si rompe? Che cosa migliora?
2. Aggiungi allo swarm un contatore di salti: rifiuta dopo 3 handoff. Intercetta il rimbalzo A->B->A?
3. Costruisci un sistema gerarchico a due livelli per un dominio con 12 specialisti. Dove cede il budget di contesto senza annidamento?
4. Fai il profiling dei quattro pattern su un workload in stile produzione. Quale vince su quale metrica (latenza, costo, accuratezza, debuggabilità)?
5. Leggi il post "Building Effective Agents" di Anthropic. Mappa ciascuno dei tuoi flussi di produzione su uno dei quattro. Qualcuno non si mappa in modo pulito?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Supervisor-worker | "Router + specialisti" | Un LLM centrale smista verso gli specialisti; loro non parlano tra loro |
| Swarm | "Peer-to-peer" | Handoff diretti tramite strumenti condivisi; nessun router centrale |
| Gerarchico | "Supervisor di supervisor" | Sottografi annidati per popolazioni numerose |
| Debate | "Proponente + critica" | Proponenti paralleli, critica incrociata (Lezione 25) |
| Supervisione basata su tool call | "Supervisor senza libreria" | Implementare il supervisor come tool call dirette per controllare il contesto |
| Crew | "Team autonomo" | Modalità di collaborazione basata su ruoli di CrewAI |
| Flow | "Workflow deterministico" | Modalità di produzione guidata da eventi di CrewAI |

## Letture consigliate

- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — cinque pattern + agent contro workflow
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) — supervisor, swarm, gerarchico
- [CrewAI docs](https://docs.crewai.com/en/introduction) — Crew contro Flow
- [Du et al., Society of Minds (arXiv:2305.14325)](https://arxiv.org/abs/2305.14325) — il pattern debate
