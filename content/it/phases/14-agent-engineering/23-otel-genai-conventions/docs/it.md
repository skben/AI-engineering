# Convenzioni semantiche OpenTelemetry GenAI

> Il GenAI SIG di OpenTelemetry (avviato ad aprile 2024) definisce lo schema standard per la telemetria degli agent. Nomi degli span, attributi e regole di cattura dei contenuti convergono tra i vendor, così le trace degli agent significano la stessa cosa in Datadog, Grafana, Jaeger e Honeycomb.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 13 (LangGraph), Phase 14 · 24 (Observability Platforms)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Nominare le categorie di span GenAI: modello/client, agent, strumento.
- Distinguere gli span `invoke_agent` CLIENT da quelli INTERNAL e quando si applica ciascuno.
- Elencare gli attributi GenAI di primo livello: nome del provider, modello richiesto, ID della sorgente dati.
- Spiegare il contratto di cattura dei contenuti: opt-in, `OTEL_SEMCONV_STABILITY_OPT_IN`, raccomandazione del riferimento esterno.

## Il problema

Ogni vendor inventa i propri nomi di span. I team operativi finiscono per costruire dashboard per ogni framework. Il GenAI SIG di OpenTelemetry risolve il problema definendo un unico standard a cui punta tutto l'ecosistema.

## Il concetto

### Categorie di span

1. **Span di modello / client.** Coprono le chiamate LLM grezze. Emessi dagli SDK dei provider (Anthropic, OpenAI, Bedrock) e dagli adapter di modello dei framework.
2. **Span di agent.** `create_agent` (quando l'agent viene costruito) e `invoke_agent` (quando viene eseguito).
3. **Span di strumento.** Uno per ogni invocazione di strumento; collegato allo span dell'agent da una relazione padre-figlio.

### Nomi degli span di agent

- Nome dello span: `invoke_agent {gen_ai.agent.name}` se ha un nome; altrimenti `invoke_agent`.
- Tipo di span:
  - **CLIENT** — per i servizi di agent remoti (OpenAI Assistants API, Bedrock Agents).
  - **INTERNAL** — per i framework di agent in-process (LangChain, CrewAI, ReAct locale).

### Attributi chiave

- `gen_ai.provider.name` — `anthropic`, `openai`, `aws.bedrock`, `google.vertex`.
- `gen_ai.request.model` — l'ID del modello.
- `gen_ai.response.model` — il modello risolto (può differire da quello richiesto a causa del routing).
- `gen_ai.agent.name` — identificatore dell'agent.
- `gen_ai.operation.name` — `chat`, `completion`, `invoke_agent`, `tool_call`.
- `gen_ai.data_source.id` — per il RAG: quale corpus o archivio è stato consultato.

Esistono convenzioni specifiche per tecnologia per Anthropic, Azure AI Inference, AWS Bedrock, OpenAI.

### Cattura dei contenuti

La regola di default: le strumentazioni NON DOVREBBERO catturare input/output per impostazione predefinita. La cattura è opt-in tramite:

- `gen_ai.system_instructions`
- `gen_ai.input.messages`
- `gen_ai.output.messages`

Pattern di produzione raccomandato: salva i contenuti all'esterno (S3, il tuo log store), registra sugli span solo i riferimenti (ID puntatore, non prosa). È la difesa dalla contaminazione dei contenuti della Lezione 27 collegata all'osservabilità.

### Stabilità

La maggior parte delle convenzioni è sperimentale a marzo 2026. Attiva l'anteprima stabile con:

```
OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental
```

Datadog v1.37+ mappa nativamente gli attributi GenAI nel suo schema di LLM Observability. Altri backend (Grafana, Honeycomb, Jaeger) supportano gli attributi grezzi.

### Dove questo pattern va storto

- **Catturare i prompt completi negli span.** PII, segreti, dati dei clienti in trace che il team operativo può leggere. Salva all'esterno.
- **Nessun `gen_ai.provider.name`.** Le dashboard multi-provider si rompono quando manca l'attribuzione.
- **Span senza collegamenti al padre.** Span di strumento orfani. Propaga sempre il contesto.
- **Non impostare l'opt-in di stabilità.** I tuoi attributi potrebbero essere rinominati a un aggiornamento del backend.

```figure
ae-genai-span-tree
```

## Costruiscilo

`code/main.py` implementa un emettitore di span con la sola stdlib conforme alle convenzioni GenAI:

- `Span` con lo schema di attributi GenAI.
- `Tracer` con `start_span` e contesti annidati.
- Un'esecuzione scriptata di agent che emette: `create_agent`, `invoke_agent` (INTERNAL), span per strumento, span `chat` per le chiamate LLM.
- Una modalità di cattura dei contenuti che salva i prompt all'esterno e registra gli ID sugli span.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: un albero di span con tutti gli attributi GenAI richiesti e un "archivio esterno" che mostra i riferimenti ai contenuti in opt-in.

## Usalo

- **Datadog LLM Observability** (v1.37+) mappa gli attributi nativamente.
- **Langfuse / Phoenix / Opik** (Lezione 24) — strumentano automaticamente l'ecosistema.
- **Jaeger / Honeycomb / Grafana Tempo** — trace OTel grezze; costruisci dashboard dagli attributi GenAI.
- **Self-hosted** — esegui l'OTel Collector con un processor GenAI.

## Mettilo in produzione

`outputs/skill-otel-genai.md` collega gli span OTel GenAI a un agent esistente con default di cattura dei contenuti e archiviazione dei riferimenti esterni.

## Esercizi

1. Strumenta il tuo loop ReAct della Lezione 01 con `invoke_agent` (INTERNAL) + span per strumento. Invia a un'istanza Jaeger.
2. Aggiungi la cattura dei contenuti in modalità "solo riferimenti": prompt in SQLite, gli attributi degli span portano solo gli ID di riga.
3. Leggi la specifica di `gen_ai.data_source.id`. Collegala alla tua ricerca Mem0 della Lezione 09.
4. Imposta `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental` e verifica che i tuoi attributi non vengano rinominati dal collector.
5. Costruisci una dashboard: "quali errori degli strumenti sono correlati a quali modelli" usando solo gli attributi GenAI.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| GenAI SIG | "Gruppo OpenTelemetry GenAI" | Gruppo di lavoro OTel che definisce lo schema |
| invoke_agent | "Span dell'agent" | Nome dello span che rappresenta l'esecuzione di un agent |
| CLIENT span | "Chiamata remota" | Span per una chiamata a un servizio di agent remoto |
| INTERNAL span | "In-process" | Span per l'esecuzione di un agent in-process |
| gen_ai.provider.name | "Provider" | anthropic / openai / aws.bedrock / google.vertex |
| gen_ai.data_source.id | "Sorgente RAG" | Quale corpus/archivio ha prodotto un risultato di recupero |
| Content capture | "Logging dei prompt" | Cattura dei messaggi in opt-in; in produzione salva all'esterno |
| Stability opt-in | "Modalità anteprima" | Variabile d'ambiente per fissare le convenzioni sperimentali |

## Letture consigliate

- [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — la specifica
- [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) — span GenAI di default
- [AutoGen v0.4 (Microsoft Research)](https://www.microsoft.com/en-us/research/articles/autogen-v0-4-reimagining-the-foundation-of-agentic-ai-for-scale-extensibility-and-robustness/) — span OTel integrati
- [Claude Agent SDK](https://platform.claude.com/docs/en/agent-sdk/overview) — propagazione del W3C trace context
