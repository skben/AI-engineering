# Runtime di produzione: coda, eventi, cron

> Gli agent in produzione girano su sei forme di runtime: request-response, streaming, esecuzione durevole, background basato su coda, guidato da eventi e schedulato. Scegli la forma prima di scegliere il framework. L'observability è portante a ogni forma.

**Type:** Learn
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 13 (LangGraph), Phase 14 · 22 (Voice)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Nominare le sei forme di runtime di produzione e associare ciascuna a un framework o a un pattern di prodotto.
- Spiegare perché l'esecuzione durevole (LangGraph) conta per i task a lungo orizzonte.
- Descrivere il runtime guidato da eventi e quando è adatto Claude Managed Agents.
- Spiegare l'affermazione secondo cui l'observability è portante per gli agent a più passi.

## Il problema

Gli agent in produzione falliscono in modi che un notebook Jupyter non fa emergere: timeout di rete al passo 37, l'utente riattacca nel mezzo di una chiamata vocale, un job cron muore al riavvio della macchina, un worker in background esaurisce la memoria. La forma del runtime determina quali fallimenti sono sopravvivibili.

## Il concetto

### Request-response

- HTTP sincrono. L'utente aspetta il completamento.
- Praticabile solo per task brevi (<30s).
- Stack: Agno (Python + FastAPI), Mastra (TypeScript + Express/Hono/Fastify/Koa).
- Observability: access log HTTP standard + span OTel.

### Streaming

- SSE o WebSocket per un output progressivo.
- LiveKit lo estende a WebRTC per voce/video (Lezione 22).
- Stack: qualsiasi framework con supporto allo streaming + un frontend che gestisca SSE/WS.
- Observability: tempi per chunk, latenza del primo token, latenza di coda.

### Esecuzione durevole

- Lo stato viene salvato in checkpoint dopo ogni passo; riprende automaticamente dopo un fallimento.
- Il modello ad attori di AutoGen v0.4 isola i fallimenti a un solo agent (Lezione 14).
- Il principale elemento distintivo di LangGraph (Lezione 13).
- Essenziale quando il numero di passi è ignoto e il costo di recupero è alto.

### Basato su coda / background

- Il job entra in una coda, i worker lo prelevano, i risultati tornano tramite webhook o pub/sub.
- Essenziale per gli agent a lungo orizzonte (decine o centinaia di passi per task, secondo l'annuncio di Anthropic sul computer use).
- Stack: Celery (Python), BullMQ (Node), SQS + Lambda (AWS), soluzioni custom.
- Observability: profondità della coda, distribuzione della latenza per job, dimensione della DLQ.

### Guidato da eventi

- Gli agent si iscrivono a trigger: nuova email, PR aperta, scatto di un cron.
- Claude Managed Agents lo copre già di serie (Lezione 17).
- CrewAI Flows (Lezione 15) struttura workflow deterministici guidati da eventi.
- Observability: sorgente del trigger, latenza dall'evento all'avvio, latenza dell'agent.

### Schedulato

- Agent a forma di cron che girano periodicamente.
- Si combinano con l'esecuzione durevole, così un'esecuzione notturna fallita riprende al tick successivo.
- Stack: CronJob di Kubernetes + un framework durevole; soluzioni hosted (cron di Render, cron di Vercel).

### Pattern di deployment del 2026

- **CrewAI Flows** per la produzione guidata da eventi.
- **Agno** con FastAPI stateless per microservizi Python.
- **Server adapter di Mastra** (Express, Hono, Fastify, Koa) per l'integrazione.
- **Pipecat Cloud / LiveKit Cloud** per la voce gestita (Lezione 22).
- **Claude Managed Agents** per l'esecuzione asincrona di lunga durata ospitata.

### L'observability è portante

Senza gli span OpenTelemetry GenAI (Lezione 23) più un backend Langfuse/Phoenix/Opik (Lezione 24), non puoi fare il debug di un agent a più passi che è fallito al passo 40. Per la produzione non è opzionale. È la differenza tra "facciamo il debug in fretta" e "rieseguiamo da zero con più logging".

### Dove i runtime di produzione falliscono

- **Scelta sbagliata della forma.** Scegliere request-response per un task di 5 minuti. Gli utenti riattaccano; i worker si accumulano; i retry si compongono.
- **Nessuna DLQ.** Worker di coda senza dead-letter. I job falliti spariscono.
- **Lavoro in background opaco.** Un agent in background gira senza esportare le trace. I fallimenti restano invisibili finché non li segnala l'utente.
- **Saltare lo stato durevole.** Ogni esecuzione > 30 secondi che non puoi permetterti di riavviare richiede un'esecuzione durevole.

```figure
wb-runtime-shapes
```

## Costruiscilo

`code/main.py` è una demo multi-forma in stdlib:

- Endpoint request-response (funzione semplice).
- Handler di streaming (generatore).
- Worker basato su coda con DLQ.
- Registro dei trigger a eventi.
- Scheduler a forma di cron.

Eseguilo:

```bash
python3 code/main.py
npx tsx code/main.ts
```

Output: cinque trace che mostrano il comportamento di ciascuna forma sullo stesso task. Stessa logica dell'agent, gusci esterni diversi. L'esecuzione durevole (la sesta forma) è coperta di proposito nella Lezione 13 con i checkpoint di LangGraph.

## Usalo

- **Request-response** per una UX in stile chat.
- **Streaming** per risposte progressive.
- **Durevole** per task a lungo orizzonte.
- **Coda** per batch / asincrono / lunga durata.
- **Eventi** per la reattività dell'agent.
- **Cron** per le manutenzioni (consolidamento della memoria, eval, report dei costi).

## Mettilo in produzione

`outputs/skill-runtime-shape.md` sceglie una forma di runtime per un task e collega i requisiti di observability.

## Esercizi

1. Porta il tuo ciclo ReAct della Lezione 01 su tutte e sei le forme nel tuo stack. Quale forma si adatta a quale superficie di prodotto?
2. Aggiungi una DLQ alla demo basata su coda. Simula il 10% di job falliti; fai emergere la dimensione della DLQ.
3. Scrivi un agent di eval attivato da cron che giri ogni notte sulle tue 20 trace principali della giornata.
4. Implementa lo streaming con backpressure: se il client è lento, metti in pausa l'agent. Come interagisce con un budget di turni?
5. Leggi la documentazione di Claude Managed Agents. Quando sposteresti un agent a lungo orizzonte self-hosted su una soluzione gestita?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Request-response | "Sincrono" | L'utente aspetta; solo task brevi |
| Streaming | "SSE / WS" | Output progressivo; UX migliore; latenza osservabile per chunk |
| Esecuzione durevole | "Riprendi dopo il fallimento" | Stato in checkpoint; ripartenza dall'ultimo passo |
| Basato su coda | "Job in background" | Producer / pool di worker / DLQ |
| Guidato da eventi | "Basato su trigger" | L'agent reagisce a eventi esterni |
| DLQ | "Dead-letter queue" | Parcheggio per i job falliti |
| Claude Managed Agents | "Harness ospitato" | Esecuzione asincrona di lunga durata ospitata da Anthropic, con caching + compattazione |

## Letture consigliate

- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) — dettagli sull'esecuzione durevole
- [Claude Managed Agents overview](https://platform.claude.com/docs/en/managed-agents/overview) — esecuzione asincrona di lunga durata ospitata
- [Anthropic, Introducing computer use](https://www.anthropic.com/news/3-5-models-and-computer-use) — "dozens-to-hundreds of steps per task"
- [AutoGen v0.4 (Microsoft Research)](https://www.microsoft.com/en-us/research/articles/autogen-v0-4-reimagining-the-foundation-of-agentic-ai-for-scale-extensibility-and-robustness/) — isolamento dei guasti con il modello ad attori
