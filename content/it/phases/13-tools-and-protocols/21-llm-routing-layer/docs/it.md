# Livello di routing degli LLM — LiteLLM, OpenRouter, Portkey

> Il lock-in su un provider costa caro. Carichi di lavoro diversi di tool calling si adattano a modelli diversi. I gateway di routing offrono un'unica superficie API, retry, failover, tracciamento dei costi e guardrail. Nel 2026 dominano tre archetipi: LiteLLM (open source, self-hosted), OpenRouter (SaaS gestito), Portkey (di livello production, reso open source a marzo 2026). Questa lezione indica i criteri di scelta e percorre un gateway di routing in sola stdlib.

**Type:** Learn
**Languages:** Python (stdlib, routing + failover + cost tracker), TypeScript
**Prerequisites:** Phase 13 · 02 (function calling), Phase 13 · 17 (gateways)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Distingui le opzioni di routing self-hosted, gestite e di livello production.
- Implementa una catena di fallback che riprova in caso di errori del provider, secondo un ordine di priorità definito.
- Traccia il costo e l'uso dei token per ogni richiesta, tra provider diversi.
- Scegli tra LiteLLM, OpenRouter e Portkey in base a un vincolo di produzione dato.

## Il problema

Scenari in cui il routing tra provider conta:

1. **Costo.** Claude Sonnet costa 3 volte Haiku. Per un compito di triage Haiku basta; per un compito di sintesi Sonnet vale la spesa. Fai il routing per singola richiesta.

2. **Failover.** OpenAI ha un'ora storta. Ogni richiesta fallisce. Vuoi un fallback automatico su Anthropic senza rifare il deploy.

3. **Latenza.** Una UI di chat dal vivo ha bisogno di un time-to-first-token rapido. Un riassuntore batch no. Fai il routing in base allo SLA di latenza.

4. **Conformità.** Gli utenti UE devono restare nelle regioni UE. Fai il routing per regione.

5. **Sperimentazione.** Confronta due modelli in A/B sullo stesso carico di lavoro. Fai il routing per bucket di test.

Scrivere tutto questo a mano per ogni integrazione è ripetitivo. Un gateway di routing offre un'unica API compatibile con OpenAI e gestisce il resto.

## Il concetto

### La forma del proxy compatibile con OpenAI

Tutti parlano la forma OpenAI. Il gateway di routing espone `/v1/chat/completions`, accetta lo schema OpenAI e internamente fa da proxy verso Anthropic / Gemini / Cohere / Ollama / qualsiasi altro. Al client non importa.

### Alias di modello

Invece dell'id di uno snapshot fissato, il tuo codice dice `our_smart_model`. Il gateway mappa gli alias sui modelli reali. Quando un provider rilascia una nuova generazione, cambi l'alias lato server; il tuo codice non cambia affatto.

### Catene di fallback

```
primary: openai/gpt-4o
on 5xx: anthropic/claude-3-5-sonnet
on 5xx: google/gemini-1.5-pro
on 5xx: refuse
```

I gateway definiscono tutto questo in una configurazione. I retry contano su un budget, così le cascate di fallback non fanno esplodere i costi.

### Caching semantico

I prompt identici o quasi identici colpiscono una cache invece del provider. Il risparmio sui cicli ripetuti degli agent può essere dal 30 al 60 percento. Le chiavi sono basate sugli embedding; i prompt quasi identici condividono lo stesso slot di cache.

### Guardrail

A livello di gateway:

- **Oscuramento dei dati personali (PII).** Un passaggio basato su regex o ML prima di inviare i prompt.
- **Violazioni di policy.** Rifiuta i prompt con contenuti vietati.
- **Filtri sull'output.** Ripulisci i completamenti dalle fughe di dati.

Portkey e Kong offrono entrambi guardrail già configurati. LiteLLM li lascia facoltativi.

### Rate limit per chiave

Una chiave API = un team. I budget per chiave impediscono a un team di consumare la quota condivisa. La maggior parte dei gateway lo supporta.

### Compromessi: self-hosted o gestito

| Fattore | LiteLLM (self-hosted) | OpenRouter (gestito) | Portkey (production) |
|--------|----------------------|----------------------|----------------------|
| Codice | Open source, Python | SaaS gestito | Open source (mar 2026) + gestito |
| Setup | Deploy di un proxy | Registrazione | Entrambi |
| Provider | 100+ | 300+ | 100+ |
| Fatturazione | Le tue chiavi | Crediti OpenRouter | Le tue chiavi |
| Osservabilità | OpenTelemetry | Dashboard | OTel completo + oscuramento PII |
| Ideale per | Team che vogliono il pieno controllo | Prototipazione rapida | Production con requisiti di conformità |

LiteLLM vince quando hai un team SRE e vuoi la sovranità sui dati. OpenRouter vince quando vuoi un solo abbonamento e nessuna infrastruttura. Portkey vince quando servono guardrail e conformità già pronti.

### Tracciamento dei costi

Ogni richiesta porta `provider`, `model`, `input_tokens`, `output_tokens`. Moltiplica per i prezzi per token di ciascun modello (presi da un listino che il gateway mantiene). Aggregazione per utente / team / progetto.

### MCP più routing

Un gateway può instradare sia le chiamate LLM SIA le richieste di sampling MCP. Quando le modelPreferences di una richiesta di sampling preferiscono un modello specifico, il gateway le traduce nel backend giusto. È qui che la Phase 13 · 17 (gateway MCP) e il gateway di routing di questa lezione a volte si fondono in un unico servizio.

### Strategie di routing

- **Priorità statica.** Il primo della lista; fallback in caso di errore.
- **Load balancing.** Round-robin o pesato.
- **Basato sul costo.** Scegli il modello più economico che rispetta latenza / qualità.
- **Basato sulla latenza.** Scegli il modello più veloce negli ultimi N minuti.
- **Basato sul compito.** Un classificatore di prompt instrada il codice verso un modello e la sintesi verso un altro.

```figure
tp-router-failover
```

## Usalo

`code/main.py` implementa un gateway di routing in circa 150 righe: accetta richieste in forma OpenAI, le traduce in stub per provider, esegue una catena di fallback per priorità, traccia il costo per richiesta e applica un passaggio di oscuramento PII sugli input. Eseguilo con tre scenari: richiesta normale, outage del provider primario che fa scattare il fallback, fuga di PII intercettata dall'oscuramento.

Cosa osservare:

- Il dizionario `ROUTES`: alias -> lista ordinata per priorità di provider concreti.
- Il ciclo di fallback riprova sugli errori 5xx.
- Il cost tracker moltiplica l'uso dei token per le tariffe di ciascun modello.
- Il redattore PII ripulisce i pattern a forma di SSN prima dell'inoltro.

## Mettilo in produzione

Questa lezione produce `outputs/skill-routing-config-designer.md`. Dato il profilo di un carico di lavoro (latenza, costo, conformità), la skill sceglie LiteLLM / OpenRouter / Portkey e produce una configurazione di routing.

## Esercizi

1. Esegui `code/main.py`. Attiva lo scenario di outage; conferma che il fallback finisce sul secondo provider e che il costo è attribuito correttamente.

2. Aggiungi il caching semantico: lo SHA256 del prompt è la chiave di ricerca; i cache hit restituiscono subito. Misura il risparmio di costo su una chiamata ripetuta.

3. Aggiungi un classificatore di prompt che instrada i prompt "code ..." verso un alias che privilegia l'intelligenza e i prompt "summarize ..." verso un alias che privilegia la velocità.

4. Progetta budget per team: ogni team ha un tetto di spesa mensile; il gateway rifiuta le richieste una volta raggiunto il tetto. Scegli una granularità di applicazione (per richiesta o a finestra).

5. Leggi affiancate le documentazioni di LiteLLM, OpenRouter e Portkey. Indica la funzione che ciascuno offre e che gli altri due non offrono.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Gateway di routing | "Proxy LLM" | Livello con un'unica superficie API davanti a molti provider |
| Compatibile con OpenAI | "Parla lo schema OpenAI" | Accetta la forma `/v1/chat/completions` e la traduce per qualsiasi backend |
| Alias di modello | "our_smart_model" | Nome nel tuo codice che il gateway mappa su un modello concreto |
| Catena di fallback | "Lista di retry" | Elenco ordinato di provider tentati in caso di errore |
| Caching semantico | "Cache sugli embedding del prompt" | La chiave è l'embedding del prompt; i quasi duplicati condividono un cache hit |
| Guardrail | "Filtri di input/output" | Oscurano i dati personali (PII), rifiutano le violazioni di policy |
| Rate limit per chiave | "Budget del team" | Quota associata a una chiave API |
| Tracciamento dei costi | "Spesa per richiesta" | Uso aggregato dei token x prezzo per modello |
| LiteLLM | "Il proxy aperto" | Gateway di routing OSS ospitabile in proprio |
| OpenRouter | "Il SaaS gestito" | Gateway ospitato con fatturazione a crediti |
| Portkey | "L'opzione production" | Open source + gestito, con guardrail integrati |

## Letture consigliate

- [LiteLLM — docs](https://docs.litellm.ai/) — gateway di routing self-hosted
- [OpenRouter — quickstart](https://openrouter.ai/docs/quickstart) — SaaS di routing gestito
- [Portkey — docs](https://portkey.ai/docs) — routing production con guardrail
- [TrueFoundry — LiteLLM vs OpenRouter](https://www.truefoundry.com/blog/litellm-vs-openrouter) — guida alla scelta
- [Relayplane — LLM gateway comparison 2026](https://relayplane.com/blog/llm-gateway-comparison-2026) — panoramica dei fornitori
