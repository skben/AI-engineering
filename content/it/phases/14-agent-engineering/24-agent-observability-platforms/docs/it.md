# Observability degli agent: Langfuse, Phoenix, Opik

> Nel 2026 dominano tre piattaforme di observability per agent che si possono ospitare in proprio. Langfuse (MIT): più di 6M di installazioni al mese, tracing + gestione dei prompt + eval + session replay. Arize Phoenix (Elastic 2.0): eval profonde specifiche per agent, rilevanza per RAG, auto-instrumentation OpenInference. Comet Opik (Apache 2.0): ottimizzazione automatica dei prompt, guardrail, rilevamento di allucinazioni con LLM-judge.

**Type:** Learn
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 23 (OTel GenAI)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Nominare le tre principali piattaforme di observability per agent self-hostable e le loro licenze, e dire quale licenza non è open source secondo l'OSI.
- Distinguere in che cosa è più forte ciascuna: Langfuse (gestione dei prompt + sessioni), Phoenix (RAG + auto-instrumentation), Opik (ottimizzazione + guardrail).
- Spiegare perché entro il 2026 l'89% delle organizzazioni dichiara di avere un'observability degli agent.
- Implementare in stdlib una pipeline da trace a dashboard con valutazione tramite LLM-judge.

## Il problema

OTel GenAI (Lezione 23) ti dà lo schema. Ti serve ancora la piattaforma che ingerisce gli span, esegue le valutazioni, conserva le versioni dei prompt e fa emergere le regressioni. I tre concorrenti enfatizzano parti diverse del ciclo di vita.

## Il concetto

### Langfuse (MIT)

- Più di 6M di installazioni SDK al mese, più di 19k stelle su GitHub.
- Funzionalità: tracing, gestione dei prompt con versionamento + playground, valutazioni (LLM-as-judge, feedback degli utenti, personalizzate), session replay.
- Giugno 2025: i moduli prima commerciali (LLM-as-a-judge, annotation queue, esperimenti sui prompt, Playground) sono stati rilasciati open source con licenza MIT.
- Più forte per: observability end-to-end con un ciclo stretto di gestione dei prompt.

### Arize Phoenix (Elastic License 2.0)

- Valutazione più profonda e specifica per agent: clustering delle trace, rilevamento di anomalie, rilevanza del retrieval per RAG.
- Auto-instrumentation nativa OpenInference.
- Si abbina ad Arize AX gestito per la produzione.
- Nessun versionamento dei prompt: è posizionato come strumento di drift e regressione comportamentale accanto a piattaforme più ampie.
- Più forte per: rilevanza nei RAG, drift comportamentale, rilevamento di anomalie.

### Comet Opik (Apache 2.0)

- Ottimizzazione automatica dei prompt tramite esperimenti A/B.
- Guardrail (redazione di PII, vincoli tematici).
- Rilevamento di allucinazioni con LLM-judge.
- Benchmark dalle misurazioni di Comet stessa: Opik registra log + eval in 23.44s contro i 327.15s di Langfuse (divario di ~14x); prendi i benchmark dei vendor come indicativi.
- Più forte per: ciclo di ottimizzazione, sperimentazione automatica, applicazione dei guardrail.

### Dati di settore

Secondo Maxim (analisi sul campo 2026): l'89% delle organizzazioni ha un'observability degli agent; i problemi di qualità sono il primo ostacolo in produzione (li cita il 32% degli intervistati).

### Sceglierne una

| Esigenza | Scegli |
|------|------|
| Tutto in uno con gestione dei prompt | Langfuse |
| Valutazione RAG profonda + drift | Phoenix |
| Ottimizzazione automatica + guardrail | Opik |
| Licenza aperta, niente ELv2 | Langfuse (MIT) oppure Opik (Apache 2.0) |
| Integrazione con Datadog / New Relic | Una qualsiasi: esportano tutte OTel |

### Dove va storto questo pattern

- **Nessuna strategia di eval.** Il tracing senza valutazione è solo logging costoso.
- **LLM-judge fatto in casa senza ancoraggio.** Vale il pattern CRITIC (Lezione 05): i giudici hanno bisogno di strumenti esterni per la verifica fattuale.
- **Versioni dei prompt non legate alle trace.** Quando la produzione regredisce, non puoi isolare con una bisezione il prompt che l'ha causato.

```figure
wb-trace-ingest
```

## Costruiscilo

`code/main.py` implementa in stdlib un collector di trace + un valutatore LLM-judge:

- Ingerisce span nel formato GenAI.
- Raggruppa per sessione, etichetta le esecuzioni fallite (guardrail scattati, eval a bassa confidenza).
- Un LLM-judge da copione che assegna uno score alle risposte dell'agent secondo una rubrica.
- Un riepilogo in stile dashboard: tasso di fallimento, principali motivi di fallimento, distribuzione degli score di eval.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: score di eval per sessione e categorizzazione dei fallimenti, in linea con ciò che mostrerebbero Langfuse/Phoenix/Opik.

## Usalo

- **Langfuse** self-hosted o cloud; collegalo via OTel o con il loro SDK.
- **Arize Phoenix** self-hosted; auto-instrumentation OpenInference.
- **Comet Opik** self-hosted o cloud; ciclo di ottimizzazione automatica.
- **Datadog LLM Observability** per team misti ops+ML che usano già Datadog.

## Mettilo in produzione

`outputs/skill-obs-platform-wiring.md` sceglie una piattaforma e collega trace + eval + versioni dei prompt a un agent esistente.

## Esercizi

1. Esporta una settimana di trace OTel su Langfuse cloud (piano gratuito). Quali sessioni sono fallite? Perché?
2. Scrivi una rubrica LLM-judge per il tuo dominio (correttezza fattuale, tono, aderenza all'ambito). Provala su 50 trace.
3. Confronta il versionamento dei prompt di Langfuse con il clustering delle trace di Phoenix. Quale ti dice più in fretta che cosa si è rotto?
4. Leggi la documentazione dei guardrail di Opik. Collega un guardrail di redazione delle PII a una delle esecuzioni del tuo agent.
5. Fai il benchmark dei tre sul tuo corpus. Ignora i numeri pubblicati dai vendor; misura i tuoi.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Tracing | "Collector di span" | Ingerire span OTel / SDK; indicizzare per sessione |
| Prompt management | "CMS dei prompt" | Prompt versionati legati alle trace |
| LLM-as-judge | "Eval automatica" | Un LLM separato assegna uno score all'output dell'agent secondo una rubrica |
| Session replay | "Riproduzione delle trace" | Ripercorrere passo passo esecuzioni passate per il debug |
| Rilevanza RAG | "Qualità del retrieval" | Il contesto recuperato corrisponde alla query? |
| Trace clustering | "Raggruppamento comportamentale" | Raggruppare esecuzioni simili per rilevare il drift |
| Applicazione dei guardrail | "Policy al momento del log" | Controlli su PII/tossicità/ambito sul contenuto registrato |

## Letture consigliate

- [Langfuse docs](https://langfuse.com/) — tracing, eval, gestione dei prompt
- [Arize Phoenix docs](https://docs.arize.com/phoenix) — auto-instrumentation, drift
- [Comet Opik](https://www.comet.com/site/products/opik/) — ottimizzazione + guardrail
- [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — lo schema che tutte e tre consumano
