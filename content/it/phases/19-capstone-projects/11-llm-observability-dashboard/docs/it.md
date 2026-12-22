# Capstone 11 — Dashboard di osservabilità ed eval per LLM

> Langfuse è diventato open-core. Arize Phoenix ha pubblicato le mappature semconv GenAI del 2026. Helicone e Braintrust hanno entrambi puntato sull'attribuzione dei costi per utente. OpenLLMetry di Traceloop è diventato de facto l'SDK di instrumentation. La forma di produzione è ClickHouse per le trace, Postgres per i metadati, Next.js per la UI e un piccolo esercito di job di eval (DeepEval, RAGAS, LLM-judge) che girano su trace campionate. Costruiscine uno self-hosted, fai ingestione da almeno quattro famiglie di SDK e dimostra di intercettare una regressione iniettata in meno di cinque minuti.

**Type:** Capstone
**Languages:** TypeScript (UI), Python / TypeScript (ingest + evals), SQL (ClickHouse)
**Prerequisites:** Phase 11 (LLM engineering), Phase 13 (tools), Phase 17 (infrastructure), Phase 18 (safety)
**Phases exercised:** P11 · P13 · P17 · P18
**Time:** 25 hours

## Problema

Ogni team AI che gestisce traffico di produzione nel 2026 tiene un piano di osservabilità accanto al modello. Attribuzione dei costi. Rilevamento delle allucinazioni. Monitoraggio del drift. Segnali di jailbreak. Dashboard di SLO. Alert di perdita di PII. I riferimenti open source (Langfuse, Phoenix, OpenLLMetry) sono convergenti sulle convenzioni semantiche GenAI di OpenTelemetry come schema di ingestione. Ora puoi instrumentare OpenAI, Anthropic, Google, LangChain, LlamaIndex e vLLM con un solo SDK ed emettere span compatibili.

Costruirai una dashboard self-hosted che fa ingestione da almeno quattro famiglie di SDK, esegue un piccolo insieme di job di eval su trace campionate, rileva il drift e manda alert. La soglia di misura: data una regressione iniettata di proposito (un prompt che inizia a produrre PII), la dashboard la intercetta e fa scattare un alert in meno di cinque minuti.

## Concetto

L'ingestione è OTLP HTTP. L'SDK produce span GenAI-semconv: `gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.response.id`, `llm.prompts`, `llm.completions`. Gli span arrivano in ClickHouse per l'analisi colonnare; i metadati (utenti, sessioni, app) finiscono in Postgres.

Le eval girano come job batch su trace campionate. DeepEval valuta faithfulness, tossicità e answer relevance. RAGAS valuta le metriche di retrieval quando la trace porta il contesto di retrieval. Gli LLM-judge personalizzati eseguono controlli specifici del dominio (perdita di PII, risposta fuori policy). Le esecuzioni di eval riscrivono nello stesso ClickHouse come span di eval collegati alla trace genitore.

Il rilevamento del drift osserva nel tempo le distribuzioni nello spazio degli embedding (PSI o divergenza KL sugli embedding dei prompt) più i trend degli score di eval. Gli alert alimentano Prometheus Alertmanager e poi Slack / PagerDuty. La UI è Next.js 15 con Recharts.

## Architettura

```
production apps:
  OpenAI SDK  +  Anthropic SDK  +  Google GenAI SDK
  LangChain + LlamaIndex + vLLM
       |
       v
  OpenTelemetry SDK with GenAI semconv
       |
       v  OTLP HTTP
  collector (ingest, sample, fan-out)
       |
       +-------------+-----------+
       v             v           v
   ClickHouse    Postgres    S3 archive
   (spans)       (metadata)  (raw events)
       |
       +---> eval jobs (DeepEval, RAGAS, LLM-judge)
       |     sampled or all-trace
       |     write eval spans back
       |
       +---> drift detector (PSI / KL on prompt embeddings)
       |
       +---> Prometheus metrics -> Alertmanager -> Slack / PagerDuty
       |
       v
   Next.js 15 dashboard (Recharts)
```

## Stack

- Ingestione: SDK OpenTelemetry + convenzioni semantiche GenAI; trasporto OTLP HTTP
- Collector: OpenTelemetry Collector con processor di tail-sampling (per il controllo dei costi)
- Storage: ClickHouse per gli span, Postgres per i metadati, S3 per l'archivio degli eventi grezzi
- Eval: DeepEval, RAGAS 0.2, pacchetto di evaluator di Arize Phoenix, LLM-judge personalizzato
- Drift: PSI / KL sugli embedding dei prompt aggregati (sentence-transformers) con cadenza settimanale
- Alerting: Prometheus Alertmanager -> Slack / PagerDuty
- UI: Next.js 15 App Router + Recharts + server action
- SDK supportati di default: OpenAI, Anthropic, Google GenAI, LangChain, LlamaIndex, vLLM

```figure
ce-otel-drift
```

## Costruiscilo

1. **Config del collector.** OpenTelemetry Collector con il receiver OTLP HTTP, un tail-sampler che mantiene il 100% delle trace in errore e il 10% di quelle riuscite, e exporter verso ClickHouse e S3.

2. **Schema ClickHouse.** Tabella `spans` con colonne che rispecchiano la semconv GenAI: `gen_ai_system`, `gen_ai_request_model`, `input_tokens`, `output_tokens`, `latency_ms`, `prompt_hash`, `trace_id`, `parent_span_id`, più un contenitore JSON per i payload lunghi. Aggiungi indici secondari per user_id e app_id.

3. **Test di copertura degli SDK.** Scrivi una piccola app client con ciascun SDK (OpenAI, Anthropic, Google, LangChain, LlamaIndex, vLLM) con l'auto-instrument di OpenLLMetry. Verifica che ognuno produca span GenAI canonici che arrivano in ClickHouse.

4. **Job di eval.** Un job pianificato legge le trace campionate degli ultimi 15 minuti ed esegue DeepEval per faithfulness, tossicità e answer relevance. Gli output sono span di eval collegati alla trace genitore.

5. **LLM-judge personalizzato.** Un judge di perdita di PII: data una risposta, chiama un LLM di guardia per valutare la probabilità di perdita di PII. Le risposte con score alto finiscono in una coda di triage.

6. **Rilevamento del drift.** Un job settimanale calcola il PSI tra gli embedding dei prompt aggregati di questa settimana e la baseline delle 4 settimane precedenti. Se il PSI supera la soglia, manda un alert.

7. **Dashboard.** Next.js 15 con le pagine: panoramica (span/s, costo/utente, latenza p95), trace (ricerca + waterfall), eval (trend di faithfulness, tossicità), drift (PSI nel tempo), alert.

8. **Catena di alerting.** L'exporter Prometheus legge gli aggregati degli score di eval e i percentili di latenza; Alertmanager instrada su Slack i warning e su PagerDuty le violazioni critiche.

9. **Sonda di regressione.** Inietta un bug: il chatbot valutato inizia a far trapelare SSN finti nell'1% dei casi. Misura il tempo di rilevamento (MTTD): da quando il bug viene distribuito all'alert su Slack. Il rilevamento è la parte di MTTR che spetta alla dashboard; la correzione e il redeploy vengono dopo.

## Usalo

```
$ curl -X POST https://my-otel-collector/v1/traces -d @trace.json
[collector]  accepted 1 trace, 3 spans
[clickhouse] inserted 3 spans (app=chat, user=u_42)
[eval]       DeepEval faithfulness 0.82, toxicity 0.03
[drift]      weekly PSI 0.08 (below 0.2 threshold)
[ui]         live at https://obs.example.com
```

## Mettilo in produzione

`outputs/skill-llm-observability.md` è il deliverable. Data un'applicazione LLM, la dashboard ne fa ingestione delle trace, esegue le eval, manda alert sul drift e mostra in Next.js la ripartizione di costo/utente.

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | Copertura dello schema delle trace | Numero di famiglie di SDK che producono span GenAI canonici (obiettivo: 6+) |
| 20 | Correttezza delle eval | Score DeepEval / RAGAS rispetto a un set etichettato a mano |
| 20 | UX della dashboard | MTTD sulla regressione iniettata (obiettivo: sotto i 5 minuti) |
| 20 | Costo / scala | Ingestione sostenuta di 1k span/s senza backlog |
| 15 | Alerting + rilevamento del drift | Catena Prometheus/Alertmanager esercitata end to end |
| **100** | | |

## Esercizi

1. Aggiungi instrumentation personalizzata per il framework Haystack. Verifica che gli span canonici arrivino in ClickHouse con attributi `gen_ai.*` fedeli.

2. Sostituisci DeepEval con gli evaluator di Phoenix sulle stesse trace. Misura lo scarto di score tra i due motori di eval.

3. Affina il rilevatore di drift: calcola il PSI per app-id invece che globalmente. Mostra le tracce di drift per app.

4. Aggiungi una pagina "impatto sull'utente": costo per utente e tasso di fallimento per utente con sparkline.

5. Costruisci una policy di tail-sampling che mantenga il 100% delle trace con tossicità > 0.5 più un campione stratificato del 10% del resto. Misura il bias di campionamento introdotto.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| GenAI semconv | "Attributi OTel per LLM" | Specifica OpenTelemetry del 2025 per gli attributi degli span LLM (sistema, modello, token) |
| Tail sampling | "Campione post-trace" | Il collector decide se tenere o scartare una trace dopo che è terminata (può guardare gli errori) |
| PSI | "Population stability index" | Metrica di drift che confronta due distribuzioni; > 0.2 di solito segnala un drift significativo |
| LLM-judge | "Eval come modello" | Un LLM che valuta l'output di un altro LLM su una rubrica (faithfulness, tossicità, PII) |
| Tail-sampling policy | "Regola di conservazione" | Regola che decide quali trace conservare e quali scartare; errori + tasso di campionamento |
| Eval span | "Trace di eval collegata" | Span figlio che porta uno score di eval collegato allo span della chiamata LLM originale |
| Cost per user | "Unit economics" | Costo in dollari attribuito a uno user_id in una finestra; metrica chiave di prodotto |

## Letture consigliate

- [Langfuse](https://github.com/langfuse/langfuse) — la piattaforma di osservabilità open-core di riferimento
- [Arize Phoenix](https://github.com/Arize-ai/phoenix) — riferimento alternativo con un forte supporto al drift
- [OpenLLMetry (Traceloop)](https://github.com/traceloop/openllmetry) — famiglia di SDK di auto-instrumentation
- [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — lo schema di ingestione
- [Helicone](https://www.helicone.ai) — osservabilità hosted alternativa
- [Braintrust](https://www.braintrust.dev) — piattaforma alternativa centrata sulle eval
- [ClickHouse documentation](https://clickhouse.com/docs) — archivio colonnare degli span
- [DeepEval](https://github.com/confident-ai/deepeval) — libreria di evaluator
