# Chaos engineering per gli LLM in produzione

> Nel 2026 il chaos engineering per gli LLM è una disciplina a sé. Prerequisiti prima di eseguire esperimenti in produzione: SLI/SLO definiti, osservabilità di trace+metriche+log, rollback automatizzato, runbook, on-call. L'architettura ha quattro piani: controllo (scheduler degli esperimenti), target (servizi, infrastruttura, data store), sicurezza (guardie + abort + filtri del traffico), osservabilità (metriche + trace + log), feedback (verso gli aggiustamenti degli SLO). I guardrail sono obbligatori: gli alert di burn-rate mettono in pausa gli esperimenti se il consumo giornaliero dell'error budget supera 2x l'atteso; finestre di soppressione + correlazione per trace ID eliminano i duplicati del rumore degli alert. Cadenza: canary settimanale piccolo + revisione degli SLO; game day mensile + postmortem; audit trimestrale di resilienza tra team + mappatura delle dipendenze. Esperimenti specifici per gli LLM: sovraccarico di memoria, guasti di rete, outage dei provider, prompt malformati, tempeste di eviction della KV cache. Strumenti: Harness Chaos Engineering (raccomandazioni derivate da LLM, riduzione del blast radius, integrazione di strumenti MCP); LitmusChaos (CNCF); Chaos Mesh (CNCF, nativo Kubernetes).

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy chaos experiment runner)
**Prerequisites:** Phase 17 · 23 (SRE for AI), Phase 17 · 13 (Observability)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Nominare i cinque prerequisiti del chaos engineering (SLI/SLO, osservabilità, rollback, runbook, on-call) e spiegare perché saltarne uno manda a monte la pratica.
- Disegnare i quattro piani (controllo, target, sicurezza, osservabilità) e il ciclo di feedback verso gli SLO.
- Elencare cinque esperimenti specifici per gli LLM (sovraccarico di memoria, guasto di rete, outage del provider, prompt malformato, tempesta di eviction della KV).
- Scegliere uno strumento — Harness, LitmusChaos, Chaos Mesh — in base allo stack.

## Il problema

Il chaos testing negli stack tradizionali è consolidato. Gli stack LLM aggiungono nuove modalità di fallimento. Un prompt da 4K token con un carattere velenoso blocca il tokenizer per 12 secondi. Un provider upstream risponde 429; il tuo gateway riprova; il tuo servizio va in OOM per la concorrenza amplificata dai retry. Una tempesta di eviction della KV cache sotto carico a raffica causa cascate di re-prefill che saturano il calcolo.

Nulla di tutto questo emerge negli unit test. Il chaos engineering è il modo per scoprirlo prima degli utenti.

## Il concetto

### Prerequisiti

Non eseguire chaos in produzione senza:

1. **SLI/SLO** — indicatori e obiettivi di livello di servizio definiti.
2. **Osservabilità** — trace, metriche, log, collegati alle dashboard.
3. **Rollback automatizzato** — rollback con policy flag della Phase 17 · 20.
4. **Runbook** — strutturati, Phase 17 · 23.
5. **On-call** — qualcuno che risponda.

Se ne manca uno, il chaos diventa un incidente reale.

### Quattro piani + feedback

**Piano di controllo** — scheduler degli esperimenti (workflow Litmus, schedule Chaos Mesh, UI Harness).

**Piano target** — servizi, pod, nodi, load balancer, data store.

**Piano di sicurezza** — kill switch, finestre di soppressione, limiti del blast radius, gate sull'error budget.

**Piano di osservabilità** — metriche normali + correlazione per trace ID per distinguere i guasti indotti dal chaos da quelli naturali.

**Ciclo di feedback** — i risultati rientrano nell'aggiustamento degli SLO, negli aggiornamenti dei runbook, nelle correzioni al codice.

### I guardrail sono obbligatori

- **Alert di burn-rate**: metti in pausa l'esperimento se il consumo giornaliero dell'error budget supera 2x l'atteso.
- **Finestre di soppressione**: silenzia gli alert non legati all'esperimento nel blast radius durante l'esperimento.
- **Correlazione per trace ID**: tutti gli errori indotti dall'esperimento portano un tag, così l'on-call può deduplicare.

### Cinque esperimenti specifici per gli LLM

1. **Sovraccarico di memoria** — forza una tempesta di preemption della KV cache inviando richieste a contesto lungo con alta concorrenza. Osserva: il servizio scarta il carico con grazia o va in crash?

2. **Guasto di rete** — taglia la connettività tra il gateway di inferenza e il provider. Osserva: il fallback scatta entro lo SLA? (Phase 17 · 19)

3. **Simulazione di outage del provider** — 100% di 429 da OpenAI. Osserva: il routing fa failover su Anthropic? (Phase 17 · 16, 19)

4. **Prompt malformato** — inietta un payload che blocca il tokenizer (ad es. unicode profondamente annidato, un enorme codepoint UTF-8). Osserva: una singola richiesta blocca un worker?

5. **Tempesta di eviction della KV** — forza l'eviction saturando il budget di blocchi di vLLM. Osserva: LMCache si riprende o il servizio degrada?

### Cadenza

- **Settimanale** — piccoli esperimenti canary in staging, magari il 5% della prod.
- **Mensile** — game day programmato su uno scenario specifico; partecipazione tra team; postmortem.
- **Trimestrale** — audit di resilienza tra team; aggiornamento della mappa delle dipendenze.

### Strumenti

- **Harness Chaos Engineering** — commerciale; raccomandazioni di esperimenti derivate da AI; riduzione del blast radius; integrazione di strumenti MCP.
- **LitmusChaos** — CNCF graduated; basato su workflow Kubernetes.
- **Chaos Mesh** — CNCF sandbox; stile CRD nativo Kubernetes.
- **Gremlin** — commerciale; ampio supporto.
- **AWS FIS** / **Azure Chaos Studio** — offerte cloud gestite.

### Iniziare in piccolo

Primo esperimento: pod-kill di una replica di decode sotto traffico costante. Osserva il re-routing e il recupero. Se funziona e sembra sicuro, passa al chaos di rete.

Primo esperimento specifico per gli LLM: inietta un 429 del provider per 5 minuti. Osserva il fallback. La maggior parte dei team scopre che il proprio fallback non era stato testato fino in fondo.

### Numeri da ricordare

- Quattro piani: controllo, target, sicurezza, osservabilità.
- Pausa per burn-rate: 2x il consumo giornaliero atteso del budget.
- Cadenza: canary settimanale, game day mensile, audit trimestrale.
- Cinque esperimenti LLM: memoria, rete, provider, prompt malformato, tempesta KV.

```figure
i4-chaos-guard
```

## Usalo

`code/main.py` simula tre esperimenti di chaos con i gate del piano di sicurezza. Riporta quali esperimenti farebbero scattare l'abort per burn-rate.

## Mettilo in produzione

Questa lezione produce `outputs/skill-chaos-plan.md`. Dati stack e maturità, sceglie i primi tre esperimenti e gli strumenti.

## Esercizi

1. Esegui `code/main.py`. Quale esperimento fa scattare il gate di burn-rate e perché?
2. Progetta i primi cinque esperimenti di chaos per un servizio RAG basato su vLLM. Includi i criteri di successo.
3. Il tuo alert di burn-rate ha messo in pausa un esperimento. Come determini la causa radice: chaos o naturale?
4. Argomenta se il chaos debba girare in produzione o solo in staging. Quando la produzione è la risposta giusta?
5. Indica tre modalità di fallimento specifiche degli LLM che il chaos di rete generico non può riprodurre.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| SLI / SLO | "service targets" | Indicatore + obiettivo; prerequisito obbligatorio |
| Blast radius | "scope" | Insieme di servizi / utenti colpiti dall'esperimento |
| Burn-rate alert | "budget gate" | Scatta quando il burn rate dell'error budget > 2x l'atteso |
| Game day | "monthly drill" | Esercitazione di chaos programmata tra team |
| LitmusChaos | "CNCF workflow" | Strumento di chaos Kubernetes graduated della CNCF |
| Chaos Mesh | "CNCF CRD" | Chaos nativo Kubernetes, sandbox CNCF |
| Harness CE | "commercial AI-assisted" | Chaos di Harness con raccomandazioni AI |
| Malformed prompt | "tokenizer bomb" | Input che blocca la tokenizzazione |
| KV eviction storm | "preemption cascade" | Eviction di massa che innesca re-prefill |

## Letture consigliate

- [DevSecOps School — Chaos Engineering 2026 Guide](https://devsecopsschool.com/blog/chaos-engineering/)
- [Ankush Sharma — Observability for Large Language Models (Apress, 2026)](https://link.springer.com/book/10.1007/979-8-8688-2827-0)
- [LitmusChaos (CNCF)](https://litmuschaos.io/)
- [Chaos Mesh (CNCF)](https://chaos-mesh.org/)
- [Harness Chaos Engineering](https://www.harness.io/products/chaos-engineering)
- [AWS FIS](https://aws.amazon.com/fis/)
