# OpenTelemetry GenAI — tracciare le chiamate agli strumenti end-to-end

> Un agent chiama cinque strumenti, tre server MCP e due sub-agent. Ti serve una sola trace che copra tutto. Le convenzioni semantiche OpenTelemetry GenAI (attributi stabili dalla v1.37 in su) sono lo standard del 2026, supportato nativamente da Datadog, Langfuse, Arize Phoenix, OpenLLMetry e AgentOps. Questa lezione nomina gli attributi obbligatori, percorre la gerarchia degli span (agent → LLM → strumento) e fornisce un emettitore di span in sola stdlib che puoi collegare a qualsiasi exporter OTel.

**Type:** Build
**Languages:** Python (stdlib, OTel span emitter), TypeScript
**Prerequisites:** Phase 13 · 07 (MCP server), Phase 13 · 08 (MCP client)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Indica gli attributi OTel GenAI obbligatori per uno span LLM e per uno span di esecuzione di uno strumento.
- Costruisci una gerarchia di trace che copra il ciclo dell'agent, la chiamata LLM, la chiamata allo strumento e il dispatch del client MCP.
- Decidi quali contenuti catturare (opt-in) e quali oscurare (impostazione predefinita).
- Emetti span verso un collector locale (Jaeger, Langfuse) senza riscrivere il codice degli strumenti.

## Il problema

Un debug di febbraio 2026: un utente segnala "il mio agent a volte impiega 30 secondi a rispondere, altre volte 3". Nessuna trace. I log mostrano la chiamata LLM, ma non il dispatch dello strumento, né il round-trip verso il server MCP, né il sub-agent. Vai a tentativi. Alla fine scopri che un server MCP a volte si blocca in fase di cold start.

Senza tracing end-to-end non puoi trovarlo. OTel GenAI risolve il problema.

Le convenzioni si sono consolidate nel 2025-2026 nel gruppo OpenTelemetry semantic-conventions. Definiscono nomi di attributi stabili, così Datadog, Langfuse, Phoenix, OpenLLMetry e AgentOps interpretano tutti gli stessi span. Strumenti il codice una volta sola e spedisci i dati a qualsiasi backend.

## Il concetto

### Gerarchia degli span

```
agent.invoke_agent  (top, INTERNAL span)
 ├── llm.chat       (CLIENT span)
 ├── tool.execute   (INTERNAL)
 │    └── mcp.call  (CLIENT span)
 ├── llm.chat       (CLIENT span)
 └── subagent.invoke (INTERNAL)
```

Tutto è annidato sotto un unico trace id. Gli span id collegano le relazioni padre-figlio.

### Attributi obbligatori

Secondo la semconv 2025-2026:

- `gen_ai.operation.name` — `"chat"`, `"text_completion"`, `"embeddings"`, `"execute_tool"`, `"invoke_agent"`.
- `gen_ai.provider.name` — `"openai"`, `"anthropic"`, `"google"`, `"azure_openai"`.
- `gen_ai.request.model` — la stringa del modello richiesto (ad es. `"gpt-4o-2024-08-06"`).
- `gen_ai.response.model` — il modello effettivamente servito.
- `gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens`.
- `gen_ai.response.id` — l'id di risposta del provider, per la correlazione.

Per gli span degli strumenti:

- `gen_ai.tool.name` — identificatore dello strumento.
- `gen_ai.tool.call.id` — l'id della specifica chiamata.
- `gen_ai.tool.description` — descrizione dello strumento (facoltativo).

Per gli span degli agent:

- `gen_ai.agent.name` / `gen_ai.agent.id` / `gen_ai.agent.description`.

### Tipi di span

- `SpanKind.CLIENT` per le chiamate che attraversano il confine di un processo (provider LLM, server MCP).
- `SpanKind.INTERNAL` per i passi del ciclo dell'agent e per l'esecuzione degli strumenti.

### Cattura dei contenuti opt-in

Per impostazione predefinita, gli span portano metriche e tempi, non prompt né completamenti. I payload di grandi dimensioni e i dati personali (PII) sono disattivati di default. Imposta `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental` e le specifiche variabili d'ambiente di cattura dei contenuti per includerli. Valuta con attenzione prima di abilitarli in produzione.

### Eventi sugli span

Gli eventi a livello di token possono essere aggiunti come eventi dello span:

- `gen_ai.content.prompt` — messaggi di input.
- `gen_ai.content.completion` — messaggi di output.
- `gen_ai.content.tool_call` — la chiamata allo strumento così come registrata.

Gli eventi sono ordinati nel tempo dentro uno span, per un replay dettagliato.

### Exporter

Gli span OTel si esportano verso:

- **Jaeger / Tempo.** OSS, on-prem.
- **Langfuse.** Specifico per l'osservabilità degli LLM; visualizza l'uso dei token.
- **Arize Phoenix.** Eval e tracing insieme.
- **Datadog.** Commerciale; interpreta nativamente gli attributi `gen_ai.*`.
- **Honeycomb.** Orientato alle colonne; comodo da interrogare.

Tutti parlano OTLP, il formato di trasmissione. Il tuo codice non se ne preoccupa.

### Propagazione attraverso MCP

Quando un client MCP chiama un server, inietta l'header W3C traceparent nella richiesta. Streamable HTTP supporta gli header standard. Stdio non trasporta nativamente header HTTP; la roadmap 2026 della specifica discute l'aggiunta di un campo `_meta.traceparent` sulle chiamate JSON-RPC.

Finché non arriva: includi a mano il traceparent nel `_meta` di ogni richiesta. Il server registra il trace id.

### Metriche

Oltre agli span, la semconv GenAI definisce delle metriche:

- `gen_ai.client.token.usage` — istogramma.
- `gen_ai.client.operation.duration` — istogramma.
- `gen_ai.tool.execution.duration` — istogramma.

Usale per dashboard che non richiedono il dettaglio per singola chiamata.

### Il livello AgentOps

AgentOps (fondata nel 2024) è specializzata nell'osservabilità GenAI. Incapsula i framework più diffusi (LangGraph, Pydantic AI, CrewAI) per emettere automaticamente span OTel. È utile se il tuo stack usa un framework supportato; altrimenti usa la strumentazione manuale.

```figure
t3-span-waterfall
```

## Usalo

`code/main.py` emette span in forma OTel su stdout (in un formato simile a OTLP-JSON) per un agent che chiama un LLM, esegue il dispatch di due strumenti e fa un round-trip MCP. Nessun exporter reale: la lezione si concentra sulla forma degli span e sull'insieme di attributi. Incolla l'output in un visualizzatore compatibile con OTLP, oppure leggilo e basta.

Cosa osservare:

- Il trace id è condiviso da tutti gli span.
- I legami padre-figlio sono codificati tramite `parentSpanId`.
- Gli attributi `gen_ai.*` obbligatori sono popolati.
- La cattura dei contenuti è disattivata di default; uno scenario la attiva tramite variabile d'ambiente.

## Mettilo in produzione

Questa lezione produce `outputs/skill-otel-genai-instrumentation.md`. Dato il codice di un agent, la skill produce un piano di strumentazione: dove aggiungere span, quali attributi popolare e quali exporter usare come destinazione.

## Esercizi

1. Esegui `code/main.py`. Conta gli span e individua quali sono CLIENT e quali INTERNAL.

2. Attiva la cattura dei contenuti (variabile d'ambiente) e conferma che compaiono gli eventi `gen_ai.content.prompt` e `gen_ai.content.completion`. Annota le implicazioni per i dati personali (PII).

3. Aggiungi la metrica di esecuzione dello strumento `gen_ai.tool.execution.duration` ed emettila come campione di istogramma a ogni chiamata.

4. Propaga un traceparent da uno span dell'agent padre al campo `_meta.traceparent` di una richiesta MCP. Verifica che il server MCP vedrebbe lo stesso trace id.

5. Leggi la specifica semconv OTel GenAI. Individua un attributo elencato nella semconv che il codice di questa lezione NON emette. Aggiungilo.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| OTel | "OpenTelemetry" | Standard aperto per trace, metriche e log |
| GenAI semconv | "Le convenzioni semantiche GenAI" | Nomi di attributi stabili per gli span di LLM, strumenti e agent |
| `gen_ai.*` | "Il namespace degli attributi" | Tutti gli attributi GenAI condividono questo prefisso |
| Span | "Operazione temporizzata" | Un'unità di lavoro con inizio, fine e attributi |
| Trace | "Discendenza tra span" | Albero di span che condividono un trace id |
| SpanKind | "CLIENT / SERVER / INTERNAL" | Indicazioni sulla direzione dello span |
| OTLP | "OpenTelemetry Protocol" | Formato di trasmissione per gli exporter |
| Contenuto opt-in | "Cattura di prompt / completamenti" | Disattivata di default; si abilita con una variabile d'ambiente |
| traceparent | "L'header W3C" | Propaga il contesto della trace tra i servizi |
| Exporter | "Spedizioniere specifico del backend" | Componente che invia gli span a Jaeger / Datadog / ecc. |

## Letture consigliate

- [OpenTelemetry — GenAI semconv](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — convenzioni canoniche per span, metriche ed eventi GenAI
- [OpenTelemetry — GenAI spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/) — elenco degli attributi degli span LLM e di esecuzione degli strumenti
- [OpenTelemetry — GenAI agent spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/) — lo span `invoke_agent` a livello di agent
- [open-telemetry/semantic-conventions — GenAI spans](https://github.com/open-telemetry/semantic-conventions/blob/main/docs/gen-ai/gen-ai-spans.md) — fonte di verità ospitata su GitHub
- [Datadog — LLM OTel semantic convention](https://www.datadoghq.com/blog/llm-otel-semantic-convention/) — guida all'integrazione in produzione
