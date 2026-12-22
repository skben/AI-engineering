# AI Gateway — LiteLLM, Portkey, Kong AI Gateway, Bifrost

> Un gateway si colloca tra le tue app e i provider di modelli. Le funzioni principali sono routing tra provider, fallback, retry, rate limiting, riferimenti ai segreti, osservabilità, guardrail. La divisione del mercato nel 2026: **LiteLLM** è OSS con licenza MIT, con oltre 100 provider, compatibile con OpenAI, ma cede intorno a ~2000 RPS (8 GB di memoria, guasti a cascata nei benchmark pubblicati); ideale per Python, <500 RPS, sviluppo/prototipazione. **Portkey** è posizionato come control plane (guardrail, redazione di PII, rilevamento di jailbreak, audit trail), è diventato open source Apache 2.0 a marzo 2026, ha 20-40 ms di overhead di latenza e un livello di produzione a $49/mese. **Kong AI Gateway** è costruito su Kong Gateway: il benchmark di Kong stessa sugli stessi 12 CPU dice 228% più veloce di Portkey, 859% più veloce di LiteLLM; prezzo di $100/modello/mese (max 5 nel livello Plus); adatto all'enterprise se usi già Kong. **Bifrost** (Maxim AI) — retry automatici con backoff configurabile, fallback su Anthropic in caso di 429 di OpenAI. **Cloudflare / Vercel AI Gateway** — gestiti, zero-ops, retry di base. La residenza dei dati guida la scelta del self-hosting; Portkey e Kong stanno nel mezzo con OSS + gestione opzionale.

**Type:** Learn
**Languages:** Python (stdlib, toy gateway-routing simulator)
**Prerequisites:** Phase 17 · 01 (Managed LLM Platforms), Phase 17 · 16 (Model Routing)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Elencare le sette funzioni principali di un gateway (routing, fallback, retry, rate limit, segreti, osservabilità, guardrail).
- Associare quattro gateway del 2026 (LiteLLM, Portkey, Kong AI, Bifrost) a limiti di scala e casi d'uso.
- Citare il benchmark di Kong (228% rispetto a Portkey, 859% rispetto a LiteLLM) e spiegare perché conta oltre 500 RPS.
- Scegliere tra self-hosted e gestito in base a residenza dei dati e budget operativo.

## Il problema

Il tuo prodotto chiama OpenAI, Anthropic e un Llama self-hosted. Ogni provider ha un SDK, un modello di errori, un rate limit e uno schema di autenticazione diversi. Vuoi il failover (se OpenAI risponde 429, prova Anthropic), un unico archivio di credenziali, un'osservabilità unificata e rate limit per tenant.

Reinventare tutto questo a livello di app accoppia ogni servizio a ogni provider. Un livello gateway lo consolida in un solo processo con un'unica API (di solito compatibile con OpenAI) che si dirama verso i provider.

## Il concetto

### Sette funzioni principali

1. **Routing tra provider** — OpenAI, Anthropic, Gemini, self-hosted, ecc. dietro un'unica API.
2. **Fallback** — su 429, 5xx o fallimento di qualità, riprova altrove.
3. **Retry** — backoff esponenziale, tentativi limitati.
4. **Rate limit** — per tenant, per chiave, per modello.
5. **Riferimenti ai segreti** — recupera le credenziali da un vault a runtime (mai nell'app).
6. **Osservabilità** — OTel + attributi GenAI (Phase 17 · 13) + attribuzione dei costi.
7. **Guardrail** — redazione di PII, rilevamento di jailbreak, filtri sugli argomenti consentiti.

### LiteLLM — OSS MIT, Python

- Oltre 100 provider, compatibile con OpenAI, configurazione del router, fallback, osservabilità di base.
- Cede intorno a 2000 RPS nel benchmark di Kong; 8 GB di memoria, guasti a cascata sotto carico sostenuto.
- Adatto a: app Python, <500 RPS, gateway di dev/staging, routing sperimentale.
- Costo: $0 per l'OSS; esiste un livello cloud gratuito.

### Portkey — posizionamento da control plane

- OSS Apache 2.0 da marzo 2026. Guardrail, redazione di PII, rilevamento di jailbreak, audit trail.
- 20-40 ms di overhead di latenza per richiesta.
- $49/mese per il livello di produzione con retention + SLA.
- Adatto a: settori regolamentati che vogliono guardrail e osservabilità insieme.

### Kong AI Gateway — la scelta per la scala

- Costruito su Kong Gateway (prodotto API gateway maturo, lua+OpenResty).
- Il benchmark di Kong stessa su un equivalente a 12 CPU: 228% più veloce di Portkey, 859% più veloce di LiteLLM.
- Prezzo: $100/modello/mese, max 5 nel livello Plus.
- Adatto a: chi usa già Kong; >1000 RPS; disposti a pagare la licenza.

### Bifrost (Maxim AI)

- Retry automatici con backoff configurabile.
- Il fallback su Anthropic in caso di 429 di OpenAI è una ricetta canonica.
- Nuovo arrivato; commerciale.

### Cloudflare AI Gateway / Vercel AI Gateway

- Gestiti, zero-ops. Retry e osservabilità di base.
- Adatti a: app JavaScript servite all'edge su Cloudflare/Vercel.
- Limitati rispetto a Kong/Portkey su guardrail e rate limit.

### Self-hosted vs gestito

La residenza dei dati è il fattore che forza la scelta. Sanità e finanza scelgono per default il self-host (LiteLLM, Portkey OSS o Kong). I prodotti consumer scelgono per default il gestito (Cloudflare AI Gateway) o il livello intermedio (Portkey gestito). Ibrido: self-hosted per il tenant regolamentato, gestito per gli altri.

### Budget di latenza

- LiteLLM: tipicamente 5-15 ms di overhead.
- Portkey: 20-40 ms di overhead.
- Kong: 3-8 ms di overhead.
- Cloudflare/Vercel: 1-3 ms di overhead (vantaggio dell'edge).

La latenza del gateway si somma direttamente al TTFT. Per uno SLA di TTFT P99 < 100 ms, Kong o Cloudflare. Per P99 < 500 ms, qualsiasi.

### La semantica del rate limit conta

Un semplice token-bucket funziona fino a una scala moderata. Il multi-tenant richiede sliding-window + tolleranza ai burst + livelli per tenant. LiteLLM include il token-bucket; Kong include lo sliding-window; Portkey include i livelli.

### Gateway + osservabilità + routing si compongono

Phase 17 · 13 (osservabilità) + 16 (model routing) + 19 (gateway) sono lo stesso livello in produzione. Scegli uno strumento che le copra tutte e tre, oppure collegale con cura: la maggior parte dei deployment 2026 combina Helicone (osservabilità) o Portkey (guardrail) con Kong (scala), dividendo i ruoli.

### Numeri da ricordare

- LiteLLM: cede a ~2000 RPS, 8 GB di memoria.
- Portkey: 20-40 ms di overhead; Apache 2.0 da marzo 2026.
- Kong: 228% più veloce di Portkey, 859% più veloce di LiteLLM.
- Prezzo di Kong: $100/modello/mese, 5 al massimo nel livello Plus.
- Cloudflare/Vercel: 1-3 ms di overhead all'edge.

```figure
mx-gateway-fallback
```

## Usalo

`code/main.py` simula il routing del gateway con fallback su 3 provider con iniezione di 429/5xx. Riporta latenza, tasso di retry e hit rate del fallback.

## Mettilo in produzione

Questa lezione produce `outputs/skill-gateway-picker.md`. Dati scala, assetto operativo, compliance e budget di latenza, sceglie un gateway.

## Esercizi

1. Esegui `code/main.py`. Configura il fallback OpenAI→Anthropic→self-hosted. Qual è l'hit rate atteso con un tasso di errore del provider del 5%?
2. Il tuo SLA è TTFT P99 < 320 ms e il solo modello misura 300 ms al P99. Quali gateway restano nel budget?
3. Un cliente della sanità richiede self-hosted + redazione di PII + audit. Scegli Portkey OSS o Kong.
4. Confronta LiteLLM e Kong: a quale limite di RPS un team dovrebbe migrare?
5. Progetta una policy di rate limit per un SaaS multi-tenant: livello free, livello trial, livello a pagamento. Token-bucket o sliding-window?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Gateway | "API broker" | Processo che sta tra le app e i provider |
| LiteLLM | "the MIT one" | OSS Python, oltre 100 provider, cede a 2K RPS |
| Portkey | "guardrails gateway" | Control plane + osservabilità, Apache 2.0 |
| Kong AI Gateway | "the scale one" | Costruito su Kong Gateway, leader nei benchmark |
| Bifrost | "Maxim's gateway" | Retry + ricetta di fallback su Anthropic |
| Cloudflare AI Gateway | "edge managed" | Gateway gestito distribuito all'edge, zero-ops |
| PII redaction | "data scrub" | Mascheramento con regex + NER prima dell'invio al modello |
| Jailbreak detection | "prompt injection guard" | Classificatore sull'input dell'utente |
| Audit trail | "regulated log" | Registro immutabile di ogni chiamata LLM |
| Token-bucket | "simple rate limit" | Rate limiter basato sul ripristino dei token |
| Sliding-window | "precise rate limit" | Rate limiter a finestra temporale; maggiore equità |

## Letture consigliate

- [Kong AI Gateway Benchmark](https://konghq.com/blog/engineering/ai-gateway-benchmark-kong-ai-gateway-portkey-litellm)
- [TrueFoundry — AI Gateways 2026 Comparison](https://www.truefoundry.com/blog/a-definitive-guide-to-ai-gateways-in-2026-competitive-landscape-comparison)
- [Techsy — Top LLM Gateway Tools 2026](https://techsy.io/en/blog/best-llm-gateway-tools)
- [LiteLLM GitHub](https://github.com/BerriAI/litellm)
- [Portkey GitHub](https://github.com/Portkey-AI/gateway)
- [Kong AI Gateway docs](https://docs.konghq.com/gateway/latest/ai-gateway/)
