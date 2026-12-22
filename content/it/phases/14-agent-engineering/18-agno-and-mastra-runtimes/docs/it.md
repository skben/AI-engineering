# Runtime di agent per la produzione — istanziazione rapida e workflow tipizzati

> Un runtime di agent per la produzione ottimizza ciò che i framework di prototipazione ignorano: il costo di istanziazione, le superfici di workflow tipizzate e un backend pronto per il serving. L'accoppiata del 2026: Agno (Python) punta a un'istanziazione degli agent in microsecondi e a backend FastAPI stateless. Mastra offre agent, strumenti, workflow, routing unificato dei modelli e storage composito sul substrato di Vercel AI SDK.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 14 · 01 (Agent Loop), Phase 14 · 13 (LangGraph)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Identificare gli obiettivi di prestazioni di Agno e quando contano.
- Nominare le tre primitive di Mastra — Agents, Tools, Workflows — e gli adapter server supportati.
- Spiegare perché un backend FastAPI stateless con ambito di sessione è il percorso di produzione raccomandato per Agno.
- Scegliere tra Agno e Mastra per un dato stack (Python-first o TypeScript-first).

## Il problema

LangGraph, AutoGen, CrewAI sono framework pesanti. I team che vogliono "solo l'agent loop, veloce, nel mio runtime" si rivolgono ad Agno (Python) o Mastra (TypeScript). Entrambi cedono alcune delle primitive gestite dal framework in cambio di velocità pura e di un'aderenza più stretta allo stack circostante.

## Il concetto

### Agno

- Runtime Python, in precedenza Phi-data.
- "No graphs, chains, or convoluted patterns — just pure python."
- Obiettivi di prestazioni dalla loro documentazione: ~2μs di istanziazione per agent, ~3.75 KiB di memoria per agent, ~23 provider di modelli.
- Percorso di produzione: backend FastAPI stateless con ambito di sessione. Ogni richiesta avvia un agent nuovo; lo stato di sessione sta in un DB.
- Multimodale nativo (testo, immagine, audio, video, file) e RAG agentico.

Gli obiettivi di velocità contano quando hai migliaia di agent di breve durata al secondo (fan-in di chat, pipeline di valutazione). Contano meno quando un solo agent gira per 10 minuti.

### Mastra

- TypeScript, costruito su Vercel AI SDK.
- Tre primitive: **Agents**, **Tools** (tipizzati con Zod), **Workflows**.
- Unified Model Router — oltre 3,300 modelli di 94 provider (marzo 2026).
- Storage composito: memoria, workflow, osservabilità su backend diversi; ClickHouse raccomandato per l'osservabilità su larga scala.
- Apache 2.0 con directory `ee/` sotto licenza enterprise source-available.
- Adapter server per Express, Hono, Fastify, Koa; integrazione di prima classe con Next.js e Astro.
- Include Mastra Studio (localhost:4111) per il debug.
- Oltre 22k stelle su GitHub, oltre 300k download npm settimanali alla 1.0 (gen 2026).

### Posizionamento

Nessuno dei due cerca di essere LangGraph. Competono su:

- **Aderenza al linguaggio.** Agno per team Python-first; Mastra per TypeScript-first.
- **Ergonomia del runtime.** Agno = overhead quasi zero; Mastra = integrato con l'ecosistema Vercel.
- **Osservabilità.** Entrambi si integrano con Langfuse/Phoenix/Opik (Lezione 24), ma Mastra Studio è di prima parte.

### Quando scegliere ciascuno

- **Agno** — backend Python, molti agent di breve durata, requisiti di prestazioni elevati, team che usa FastAPI.
- **Mastra** — backend TypeScript, deploy su Next.js / Vercel, routing unificato multi-provider dei modelli, strumenti tipizzati con Zod.
- **LangGraph** (Lezione 13) — quando stato durevole e ragionamento esplicito sul grafo contano più della velocità pura.
- **OpenAI / Claude Agent SDK** — quando vuoi la forma resa prodotto dal provider (Lezioni 16–17).

### Dove questo pattern va storto

- **Prestazioni fini a sé stesse.** Scegliere Agno perché "2μs" suona bene quando il carico è una sola lenta chiamata di agent per richiesta. L'overhead non è il collo di bottiglia.
- **Lock-in dell'ecosistema.** L'integrazione di Mastra in stile Vercel è un vantaggio su Vercel, uno svantaggio altrove.
- **Confusione sulla licenza enterprise.** Le directory `ee/` di Mastra sono source-available, non Apache 2.0. Leggi le licenze se pensi di fare un fork.

```figure
wb-runtime-spawn
```

## Costruiscilo

Questa lezione è soprattutto comparativa — nessun singolo artefatto di codice renderebbe giustizia a entrambi i framework. Vedi `code/main.py` per un toy affiancato: un flusso minimale "esegui un agent, trasmetti l'output in streaming, persisti la sessione" implementato due volte (una in forma Agno, una in forma Mastra).

Eseguilo:

```
python3 code/main.py
```

Due tracce strutturalmente diverse ma funzionalmente equivalenti.

## Usalo

- **Agno** — backend Python che ha bisogno di velocità e della forma FastAPI.
- **Mastra** — backend TypeScript con molti provider e primitive di workflow.
- Entrambi includono hook di osservabilità di prima parte. Entrambi si integrano con Langfuse.

## Mettilo in produzione

`outputs/skill-runtime-picker.md` sceglie Agno, Mastra, LangGraph o un SDK di provider in base a stack, budget di latenza e forma operativa.

## Esercizi

1. Leggi la documentazione di Agno. Porta il loop ReAct stdlib (Lezione 01) su Agno. Cosa è scomparso? Cosa è rimasto?
2. Leggi la documentazione di Mastra. Porta lo stesso loop su Mastra. Cosa cambia nella tipizzazione degli strumenti (Zod contro niente)?
3. Benchmark: misura la latenza di istanziazione degli agent sul tuo stack. I 2μs di Agno contano per il tuo carico?
4. Progetta una migrazione: se finora hai eseguito CrewAI in Python, cosa si rompe passando ad Agno?
5. Leggi i termini della licenza `ee/` di Mastra. Quali restrizioni colpirebbero un fork open source?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Agno | "Agent Python veloci" | Runtime di agent stateless con ambito di sessione |
| Mastra | "Agent TypeScript su Vercel AI SDK" | Agents + Tools + Workflows + Model Router |
| Unified Model Router | "Accesso multi-provider" | Un solo client per oltre 3,300 modelli di 94 provider |
| Composite storage | "Più backend" | Memoria/workflow/osservabilità ciascuno su un archivio diverso |
| Mastra Studio | "Debugger locale" | UI su localhost:4111 per ispezionare gli agent |
| Source-available | "Non OSS" | La licenza permette di leggere il sorgente ma limita l'uso commerciale |

## Letture consigliate

- [Agno Agent Framework docs](https://www.agno.com/agent-framework) — obiettivi di prestazioni, integrazione FastAPI
- [Mastra docs](https://mastra.ai/docs) — primitive, adapter server, Model Router
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) — l'alternativa a grafo a stato
- [Comet Opik](https://www.comet.com/site/products/opik/) — confronti di osservabilità citati dalle integrazioni di Mastra
