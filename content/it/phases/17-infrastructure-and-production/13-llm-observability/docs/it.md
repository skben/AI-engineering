# Scegliere lo stack di observability per LLM

> Nel 2026 il mercato dell'observability si divide in due categorie. Le piattaforme di sviluppo (LangSmith, Langfuse, Comet Opik) uniscono il monitoraggio a eval, gestione dei prompt e replay delle sessioni. Gli strumenti di gateway/strumentazione (Helicone, SigNoz, OpenLLMetry, Phoenix) si concentrano sulla telemetria. Langfuse ha un core con licenza MIT e un buon equilibrio OSS (50K eventi al mese gratis sul cloud). Phoenix è nativo OpenTelemetry con Elastic License 2.0: eccellente per la visualizzazione di drift e RAG, ma non è un backend di produzione persistente. Arize AX usa un'integrazione Iceberg/Parquet a copia zero e dichiara un costo 100 volte inferiore all'observability monolitica. LangSmith guida per LangChain/LangGraph, 39 $/utente/mese, self-host solo in Enterprise. Helicone è basato su proxy, con 15-30 minuti di setup e 100K richieste/mese gratis, ma meno profondità sulle trace degli agent. Pattern di produzione comune: gateway (Helicone/Portkey) + piattaforma di eval (Phoenix/TruLens) uniti da OpenTelemetry.

**Type:** Learn
**Languages:** Python (stdlib, toy trace-sampling simulator)
**Prerequisites:** Phase 17 · 08 (Inference Metrics), Phase 14 (Agent Engineering)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Distinguere le piattaforme di sviluppo (integrate: eval + prompt + sessioni) dagli strumenti di gateway/telemetria (solo trace + metriche).
- Associare sei strumenti principali (Langfuse, LangSmith, Phoenix, Arize AX, Helicone, Opik) alla loro licenza, al prezzo e ai casi d'uso ideali.
- Spiegare il pattern di collante OpenTelemetry che permette di combinare uno strumento di gateway con una piattaforma di eval separata.
- Indicare il fattore di differenziazione dei costi nel 2026 (l'approccio a copia zero di Arize AX contro l'ingestione monolitica) e il moltiplicatore approssimativo di 100x.

## Il problema

Hai messo in produzione una funzionalità LLM. Funziona. Non hai alcuna visibilità su fallimenti dei prompt, loop degli strumenti, regressioni di latenza, picchi di costo o tasso di hit della prompt cache. Cerchi "LLM observability" su Google e trovi otto strumenti che dichiarano tutti di risolvere lo stesso problema a tre fasce di prezzo diverse.

Non risolvono lo stesso problema. LangSmith risponde a "perché è fallita questa esecuzione di LangGraph?". Phoenix risponde a "la mia pipeline RAG sta andando in drift?". Helicone risponde a "quale app sta bruciando token?". Langfuse risponde a "posso fare self-host di tutto?". Strumenti diversi, pubblici diversi.

La scelta riguarda quattro assi: stack (LangChain? SDK diretto? multi-vendor?), tolleranza sulle licenze (solo MIT? Elastic va bene? il commerciale va bene?), budget (piano gratuito? 100 $/mese? 1000 $/mese?) e self-host (obbligatorio? preferibile? mai?).

## Il concetto

### Due categorie

Le **piattaforme di sviluppo** uniscono l'observability a eval, gestione dei prompt, versionamento dei dataset e replay delle sessioni. Esegui esperimenti, vedi quale prompt ha funzionato, fai regression test di un nuovo prompt su un dataset contro i vincitori precedenti. LangSmith, Langfuse, Comet Opik.

Gli **strumenti di gateway/telemetria** strumentano le chiamate di inferenza: prompt, risposta, token, latenza, modello, costo. Helicone, SigNoz, OpenLLMetry, Phoenix. Minimalisti. Si possono combinare con uno strumento di eval separato tramite OpenTelemetry.

### Langfuse — equilibrio OSS

- Core con licenza Apache / MIT; self-host via Docker.
- Piano cloud gratuito: 50K eventi/mese. A pagamento: 29 $/mese per il team.
- Eval, gestione dei prompt, trace, dataset. Copertura ragionevole di tutte e quattro le funzionalità di una piattaforma di sviluppo.
- Caso ideale: vuoi funzionalità della classe di LangSmith ma devi fare self-host o restare su licenza OSS.

### Phoenix (Arize) — prima di tutto telemetria, nativo OpenTelemetry

- Elastic License 2.0; il self-host è banale.
- Eccellente per la visualizzazione di RAG e drift. Gli scatter plot nello spazio degli embedding sono una funzione di prima classe.
- Non è pensato come backend di produzione persistente: è soprattutto observability in fase di sviluppo.
- Caso ideale: sviluppo di pipeline RAG, debug del drift; in produzione si affianca a un gateway separato.

### Arize AX — la scommessa sulla scala

- Commerciale. Integrazione con il data lake a copia zero via Iceberg/Parquet.
- Dichiara un costo ~100 volte inferiore all'observability monolitica (classe Datadog) su larga scala. Il conto: salvi le trace nel tuo Parquet su S3; Arize legge direttamente.
- Caso ideale: >10M di trace al giorno, data lake esistente, dashboard specifiche per LLM senza i prezzi di Datadog.

### LangSmith — prima di tutto LangChain/LangGraph

- Commerciale, 39 $/utente/mese. Self-host solo in Enterprise.
- Il migliore della categoria per gli stack LangChain e LangGraph. Se non usi nessuno dei due, è meno convincente.
- Caso ideale: team impegnato su LangChain e disposto a pagare.

### Helicone — il minimo praticabile via proxy

- 15-30 minuti di setup sostituendo il tuo `OPENAI_API_BASE` con il proxy di Helicone.
- Licenza MIT; 100K richieste/mese gratis, a pagamento da 20 $/mese.
- Include failover, caching e rate limit: fa anche da gateway.
- Meno profondità sulle trace di agent e multi-step.
- Caso ideale: avvio rapido, app con un solo stack, serve gateway + observability in uno.

### Opik (Comet) — piattaforma di sviluppo OSS

- Apache 2.0, interamente OSS.
- Insieme di funzionalità simile a Langfuse, con l'eredità di Comet.
- Caso ideale: team ML già su Comet che vogliono l'observability LLM nello stesso pannello.

### SigNoz — APM completo, prima di tutto OpenTelemetry

- Apache 2.0. Gestisce l'APM generale più gli LLM tramite OpenTelemetry.
- Caso ideale: observability unificata tra servizi e chiamate LLM.

### Il collante: OpenTelemetry + convenzioni semantiche GenAI

OpenTelemetry ha pubblicato le convenzioni semantiche GenAI a fine 2025 (`gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`). Gli strumenti che consumano OTel possono interoperare. Il pattern di produzione che si sta affermando:

1. Emetti OTel con le convenzioni GenAI da ogni chiamata LLM.
2. Instrada verso un gateway (Helicone / Portkey) per l'uso quotidiano.
3. Spedisci in doppia copia a una piattaforma di eval (Phoenix / Langfuse) per le regressioni.
4. Archivia in un data lake (Iceberg) per l'analisi a lungo termine tramite Arize AX o DuckDB.

### La trappola: strumentare al livello sbagliato

Strumentare dentro il tuo framework di agent (per esempio aggiungendo le trace di LangSmith) ti lega a quel framework. Strumentare al livello HTTP/SDK di OpenAI (tramite OpenLLMetry o il tuo gateway) è portabile.

### Campionamento — non puoi tenere tutto

Oltre 1M di richieste al giorno, conservare le trace complete costa più delle chiamate LLM. Campiona con regole: 100% degli errori, 100% delle chiamate ad alto costo, 5% dei successi. Tieni sempre gli aggregati; conserva i dati grezzi per la coda lunga.

### Numeri da ricordare

- Langfuse cloud gratuito: 50K eventi/mese.
- LangSmith: 39 $/utente/mese.
- Helicone gratuito: 100K richieste/mese.
- Dichiarazione di Arize AX: ~100x più economico del monolitico su larga scala.
- Convenzioni GenAI di OpenTelemetry: rilasciate nel 2025, ampiamente adottate nel 2026.

```figure
i4-otel-glue
```

## Usalo

`code/main.py` simula una giornata da 1M di trace con diverse strategie di retention (ingestione al 100%, campionamento, campionamento + errori). Riporta il costo di storage e ciò che si perde in ciascun caso.

## Mettilo in produzione

Questa lezione produce `outputs/skill-observability-stack.md`. Dati stack, scala, budget e posizione sulle licenze, sceglie lo o gli strumenti.

## Esercizi

1. Il tuo team su LangChain vuole observability OSS in self-host. Scegli Langfuse oppure Opik e motiva la scelta.
2. A 5M di trace al giorno, con un preventivo Datadog di 150K $/mese, calcola il punto di pareggio per Arize AX.
3. Progetta un insieme di attributi OpenTelemetry GenAI che la linea guida della tua organizzazione dovrebbe rendere obbligatorio su ogni chiamata LLM.
4. Discuti se Phoenix da solo basta per la produzione. Quando non basta?
5. Helicone introduce 20 ms di overhead del proxy. Con un TTFT P99 di 300 ms, è accettabile? E se lo SLA è 100 ms?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| OpenLLMetry | "OTel per gli LLM" | Strumentazione OpenTelemetry open source per gli LLM |
| Convenzioni GenAI | "Attributi OTel" | Nomi standard degli attributi OTel per le chiamate LLM |
| LangSmith | "Observability di LangChain" | Piattaforma commerciale integrata nell'ecosistema LangChain |
| Langfuse | "LangSmith open source" | OSS con licenza MIT e funzionalità simili |
| Phoenix | "Lo strumento dev di Arize" | Piattaforma di sviluppo/eval nativa OpenTelemetry |
| Arize AX | "Observability su larga scala" | Observability commerciale a copia zero su Iceberg/Parquet |
| Helicone | "Observability via proxy" | Proxy HTTP che raccoglie telemetria LLM + funzioni di gateway |
| Opik | "LLM di Comet" | Piattaforma di sviluppo OSS Apache 2.0 di Comet |
| Replay di sessione | "Riesecuzione della trace" | Rieseguire una sessione completa di un agent con le chiamate agli strumenti |
| Eval | "Test offline" | Eseguire un modello/prompt candidato su un dataset etichettato |

## Letture consigliate

- [SigNoz — Top LLM Observability Tools 2026](https://signoz.io/comparisons/llm-observability-tools/)
- [Langfuse — Arize AX Alternative analysis](https://langfuse.com/faq/all/best-phoenix-arize-alternatives)
- [PremAI — Setting Up Langfuse, LangSmith, Helicone, Phoenix](https://blog.premai.io/llm-observability-setting-up-langfuse-langsmith-helicone-phoenix/)
- [OpenTelemetry GenAI Semantic Conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
- [Arize Phoenix docs](https://docs.arize.com/phoenix)
- [Helicone docs](https://docs.helicone.ai/)
