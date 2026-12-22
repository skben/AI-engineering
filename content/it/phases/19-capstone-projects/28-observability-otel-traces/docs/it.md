# Lezione capstone 28: osservabilità con span OTel GenAI e metriche Prometheus

> Un harness di agent senza osservabilità è una scatola nera che costa denaro. Questa lezione costruisce a mano un span builder che emette record conformi alle convenzioni semantiche OpenTelemetry GenAI, li scrive in un file JSON-Lines con uno span per riga ed espone contatori e istogrammi nel formato testuale di Prometheus. Il tutto è Python stdlib e gira offline.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 19 · 25 (verification gates), Phase 19 · 26 (sandbox), Phase 19 · 27 (eval harness), Phase 13 · 20 (OpenTelemetry GenAI), Phase 14 · 23 (OTel GenAI conventions)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Costruire una classe dati per gli span modellata sulle convenzioni semantiche OpenTelemetry GenAI.
- Implementare un exporter JSONL che scrive uno span autonomo per riga.
- Costruire contatori e istogrammi con etichette ed esposizione nel formato testuale di Prometheus.
- Avvolgere qualsiasi callable in un context manager di span che registra durata, stato ed eccezioni.
- Verificare che gli span emessi facciano round trip con `json.loads` e rispettino la forma della specifica.

## Il problema

Un agent di coding in produzione genera tre classi di artefatti a ogni turno: una chiamata al modello, l'esecuzione di uno strumento e la decisione di un gate di verifica. Nessuno di questi è utile senza telemetria strutturata.

La prima modalità di fallimento è la trace mancante. Martedì qualcosa è andato storto ma l'unica traccia è un log di chat di 500 righe. Non c'è alcun record di quale strumento sia girato, quanto ci abbia messo, quanti token siano entrati nel prompt o se il gate abbia rifiutato qualcosa. L'autore dell'agent deve tirare a indovinare.

La seconda modalità di fallimento è la trace non analizzabile. L'harness ha scritto span ma ha usato nomi di campo ad hoc. Niente in Grafana, Honeycomb, Jaeger o nella CLI locale li sa leggere. Qualsiasi strumento esista nello stack del team è sprecato perché gli span non sono standard.

La terza modalità di fallimento è la metrica non aggregata. Puoi vedere una chiamata lenta a uno strumento nella trace, ma non puoi rispondere a "qual è la latenza p95 delle chiamate read_file nell'ultima ora?", perché non ci sono metriche, solo trace.

Le convenzioni semantiche OpenTelemetry GenAI esistono proprio per questo. Definiscono un piccolo insieme di attributi standard condivisi dagli emettitori di span nei vari framework LLM. Se il tuo harness scrive quegli attributi, ogni backend compatibile con OTel può leggerli.

## Il concetto

```mermaid
flowchart TD
  Call[tool call / model call / gate decision] --> Span["SpanBuilder.span()<br/>context manager"]
  Span --> GenAI[GenAISpan<br/>trace_id / span_id / name<br/>attributes:<br/>gen_ai.system<br/>gen_ai.request.*<br/>gen_ai.usage.*<br/>start, end, status]
  GenAI --> Writer[JSONLWriter]
  GenAI --> Metrics[MetricsRegistry]
  Writer --> Traces[traces.jsonl]
  Metrics --> Prom[/metrics text/]
```

Ogni operazione nell'harness produce uno span. Uno span ha un trace id (l'intera invocazione dell'agent), uno span id (questa singola operazione), un nome (per esempio `gen_ai.chat`, `gen_ai.tool.execution`), attributi che seguono le convenzioni GenAI, un tempo di inizio e di fine e uno stato.

Le convenzioni GenAI standardizzano queste chiavi di attributo: `gen_ai.system` (quale provider, per esempio `anthropic`, `openai`), `gen_ai.request.model` (l'id del modello), `gen_ai.request.max_tokens`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.response.model`, `gen_ai.response.id`, `gen_ai.operation.name`, più le chiavi specifiche degli strumenti `gen_ai.tool.name` e `gen_ai.tool.call.id`.

L'exporter scrive JSONL. Un oggetto JSON per riga. È il formato più semplice possibile che gli strumenti a valle possano leggere in streaming, cercare con grep e importare. Un vero exporter OTel parlerebbe OTLP gRPC; l'exporter JSONL della lezione è l'equivalente offline e termina con zero su qualsiasi workstation.

Le metriche vivono accanto alle trace. Un contatore si incrementa a ogni chiamata a uno strumento: `tools_called_total{tool="read_file"}`. Un istogramma registra la latenza osservata: `tool_latency_ms{tool="read_file"}`. Entrambi si serializzano nel formato di esposizione testuale di Prometheus, lo standard de facto per le metriche in pull.

```figure
trace-spans
```

## Architettura

```mermaid
flowchart LR
  Harness[AgentHarness<br/>lessons 25-27] --> Span[SpanBuilder<br/>context mgr / attrs / status]
  Span --> Exporter[JSONLExporter<br/>traces.jsonl]
  Span --> Metrics[MetricsRegistry<br/>counters / histograms]
  Metrics --> Prom[Prometheus text<br/>exposition]
```

Lo span builder è una piccola classe con un metodo `span(name, attrs)` che restituisce un context manager. Il context manager registra il tempo di inizio all'ingresso, registra il tempo di fine all'uscita, allega un'eccezione se ne è stata sollevata una e spinge lo span finalizzato verso l'exporter.

Il registro delle metriche è fatto di due dict. I contatori sono `{(name, frozen_labels): int}`. Gli istogrammi tengono i campioni grezzi in una lista e si serializzano nei bucket di istogramma di Prometheus al momento dell'esposizione.

## Cosa costruirai

`main.py` include:

1. Dataclass `GenAISpan`: trace_id, span_id, parent_span_id, name, attributes, start_unix_nano, end_unix_nano, status, status_message, events.
2. Classe `SpanBuilder` con il context manager `span(name, attrs, parent=None)`.
3. Classe `JSONLExporter` con `export(span)` che aggiunge una riga.
4. Classi `Counter` e `Histogram` più `MetricsRegistry`.
5. `prometheus_exposition(registry)` che produce output in formato testuale.
6. Decorator `wrap_tool_call(name)` che emette uno span e aggiorna le metriche.
7. Demo: sintetizza un'invocazione completa di un agent (uno span gen_ai.chat attorno agli span degli strumenti), scrive traces.jsonl, stampa l'esposizione Prometheus ed esce con zero.

Il trace id è un valore di 16 byte (32 caratteri esadecimali) e lo span id è un valore di 8 byte (16 caratteri esadecimali), entrambi ricavati dall'esadecimale di `uuid4` casuali. Corrisponde alle dimensioni del W3C Trace Context usate da OTel. L'exporter non solleva mai eccezioni; gli errori di IO vengono segnalati ma l'harness continua a girare.

L'istogramma ha un insieme fisso di bucket per la latenza in millisecondi: 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, +Inf. È una versione ridotta dei confini predefiniti dell'SDK OTel, che includono anche 0, 75, 750 e 7500. I campioni sono memorizzati come lista; l'esposizione calcola i conteggi per bucket su richiesta.

## Perché a mano invece di opentelemetry-sdk

L'SDK Python di OTel è una vera dipendenza. È anche alcune migliaia di righe di codice, un thread di export in background per l'exporter OTLP e un costo a runtime che travolge il budget di una lezione. La versione scritta a mano insegna il formato sul cavo. In produzione colleghi gli stessi attributi all'SDK vero e ottieni gratis l'exporter OTLP, il batching e il rilevamento delle risorse.

Le convenzioni GenAI sono ancora contrassegnate come Development nella specifica e in passato hanno rinominato attributi: `gen_ai.usage.prompt_tokens` è diventato `gen_ai.usage.input_tokens`. Fissa la versione delle convenzioni semantiche che emetti e controllala quando aggiorni l'SDK.

## Come si compone con il resto del Track A

La lezione 25 ha prodotto la catena di gate. La lezione 26 ha prodotto la sandbox. La lezione 27 ha prodotto l'eval harness. La lezione 28 rende osservabili tutti e tre. La lezione 29 avvolge ogni passo della demo end-to-end in span e stampa alla fine il testo Prometheus.

## Eseguirlo

```bash
cd phases/19-capstone-projects/28-observability-otel-traces
python3 code/main.py
npx tsx code/main.ts
python3 -m pytest code/tests/ -v
```

La demo emette un `traces.jsonl` nella directory di lavoro della lezione (ripulito alla fine), poi stampa un campione di tre span, poi stampa l'esposizione Prometheus per i contatori e gli istogrammi. I test verificano che gli span si serializzino con round trip, che gli attributi GenAI canonici siano presenti, che i contatori si incrementino correttamente e che l'esposizione dell'istogramma contenga i conteggi di bucket attesi.
