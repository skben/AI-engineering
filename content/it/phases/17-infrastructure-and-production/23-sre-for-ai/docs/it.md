# SRE per l'AI — risposta agli incidenti multi-agent, runbook, rilevamento predittivo

> L'AI SRE usa LLM ancorati a dati dell'infrastruttura (log, runbook, topologia dei servizi) tramite RAG per automatizzare le fasi di indagine, documentazione e coordinamento. Il pattern architetturale del 2026 è l'orchestrazione multi-agent: agent specializzati (log, metriche, runbook) coordinati da un supervisor; l'AI propone ipotesi e query, gli umani approvano le decisioni di giudizio. Datadog Bits AI e Azure SRE Agent lo offrono come prodotti gestiti. I runbook si evolvono: NeuBird Hawkeye usa la valutazione avversariale (due modelli analizzano lo stesso incidente; accordo = confidenza, disaccordo = incertezza); la memoria operativa persiste ai cambi di team. L'auto-remediation resta prudente: l'AI suggerisce, gli umani approvano. L'azione completamente autonoma è ristretta (riavviare un pod, fare rollback di uno specifico deploy) con guardrail rigidi: chi vende "imposta e dimentica" sta promettendo troppo. Frontiera emergente: la predizione pre-incidente. Una ricerca del MIT riporta che un LLM addestrato su log storici + temperature delle GPU + pattern di errori API ha predetto l'89% dei guasti con 10-15 min di anticipo. Proiezione: il 95% degli LLM enterprise avrà un failover automatico entro fine 2026.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy multi-agent incident triage simulator)
**Prerequisites:** Phase 17 · 13 (Observability), Phase 17 · 24 (Chaos Engineering)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Disegnare l'architettura AI SRE multi-agent: supervisor + agent specializzati (log, metriche, runbook) + gate di approvazione umana.
- Spiegare perché l'auto-remediation è ristretta (riavviare un pod, annullare un deploy) e non ampia (riprogettare il servizio).
- Nominare il pattern di valutazione avversariale (NeuBird Hawkeye): due modelli concordano = confidenza; discordano = escalation.
- Citare il risultato del MIT sull'89% di rilevamento anticipato e il vincolo operativo: le predizioni senza attuazione sono solo dashboard.

## Il problema

Un ingegnere on-call riceve un page alle 3 di notte. "Alto tasso di errori nel checkout." Controlla Datadog, Loki, tre runbook, il log dei deploy. 30 minuti dopo capisce che la causa radice è un OOM di vLLM dovuto a un picco della KV cache. Riavvia il pod; l'errore sparisce.

Nel 2026 i primi 20 minuti di quell'indagine sono automatizzabili. Raggruppare i log per servizio, correlarli ai deploy recenti, confrontarli con i runbook: è tutto RAG + uso degli strumenti. Un agent supervisionato può fare il triage di primo passaggio e presentare un'ipotesi prima che l'umano apra Datadog.

La remediation completamente autonoma è un problema diverso. Riavviare un pod: sicuro. Scalare il pool GPU: sicuro se la policy lo consente. Riprogettare il servizio: assolutamente no. La disciplina sta nel tracciare quella linea stretta.

## Il concetto

### Architettura multi-agent

```
          Incident
             │
             ▼
        Supervisor
        /    |    \
       ▼     ▼     ▼
  Log agent  Metric agent  Runbook agent
       │     │     │
       └─────┴─────┘
             │
             ▼
        Hypothesis + evidence
             │
             ▼
        Human approval
             │
             ▼
        Action (narrow set)
```

Il supervisor scompone l'incidente in sotto-query. Gli agent specializzati hanno accesso a strumenti (ricerca nei log, PromQL, recupero di documenti). Il supervisor sintetizza, presenta ipotesi + evidenze all'umano. L'umano approva o reindirizza.

### Ambito dell'auto-remediation

**Sicura (ristretta)**: riavviare un pod, annullare uno specifico deploy, scalare il pool entro limiti pre-approvati, attivare un feature flag pre-approvato.

**Non sicura (ampia)**: cambiare la topologia del servizio, modificare i limiti di risorse, rilasciare nuovo codice, cambiare IAM, alterare i database.

Chi vende "imposta e dimentica" sta promettendo troppo. L'insieme sicuro cresce con la maturità dell'AI SRE, ma il confine esiste davvero.

### Valutazione avversariale (NeuBird Hawkeye)

Due modelli analizzano in modo indipendente lo stesso incidente. Se concordano sulla causa radice, la confidenza è alta. Se discordano, si passa all'umano con entrambe le ipotesi visibili. Un pattern semplice, un filtro efficace contro le cause radice allucinate.

### Memoria operativa

Il ricambio del personale è il killer silenzioso dell'SRE tradizionale: la conoscenza tribale se ne va. L'AI SRE conserva runbook + post-mortem in un database vettoriale; gli agent li recuperano a ogni nuovo incidente. Quando arrivano nuovi ingegneri, l'AI ha l'intero storico.

### Predizione pre-incidente

Ricerca MIT 2025: un LLM addestrato su log storici, temperature delle GPU e pattern di errori API ha predetto l'89% dei guasti 10-15 minuti prima che accadessero, sul test set.

Verifica di realtà: le predizioni senza attuazione sono dashboard. La domanda operativa è "quando prevediamo, cosa facciamo?" Drain preventivo? Pager? Auto-scale? La risposta dipende dalla policy.

### Prodotti nel 2026

- **Datadog Bits AI** — copilota SRE gestito dentro Datadog.
- **Azure SRE Agent** — nativo Azure.
- **NeuBird Hawkeye** — valutazione avversariale + memoria operativa.
- **PagerDuty AIOps** — triage + deduplicazione.
- **Incident.io Autopilot** — incident commander + coordinamento.

### Runbook come codice

I runbook evolvono da pagine Confluence a markdown versionato con sezioni strutturate (sintomo, ipotesi, verifica, azione). I runbook strutturati alimentano un recupero RAG migliore. Inizia qualsiasi rollout di AI SRE trasformando i runbook non strutturati in strutturati.

### Numeri da ricordare

- Rilevamento anticipato del MIT: 89% dei guasti, 10-15 min di anticipo.
- Triage multi-agent: supervisor + (log, metriche, runbook) + umano.
- Insieme sicuro di auto-remediation: riavviare un pod, annullare un deploy, scalare entro i limiti.
- Valutazione avversariale: due modelli indipendenti; accordo = confidenza.

```figure
i4-incident-agents
```

## Usalo

`code/main.py` simula un triage multi-agent: l'agent dei log trova l'errore, l'agent delle metriche trova il picco di CPU, l'agent dei runbook lo associa a un problema noto. Il supervisor classifica le ipotesi.

## Mettilo in produzione

Questa lezione produce `outputs/skill-ai-sre-plan.md`. Dati l'on-call attuale, il volume di incidenti e la maturità del team, progetta un rollout di AI SRE.

## Esercizi

1. Esegui `code/main.py`. Cosa succede se gli agent dei log e delle metriche non concordano? Come lo risolve il supervisor?
2. Definisci tre azioni di auto-remediation "sicure" per il tuo servizio. Giustifica ciascuna.
3. Scrivi un template di runbook strutturato: sezioni, campi obbligatori, comandi di verifica.
4. Il rilevamento predittivo scatta con 12 min di anticipo. Qual è la tua policy: pager, pre-drain o entrambi?
5. Argomenta se un team di 3 persone dovrebbe adottare l'AI SRE nel 2026 o aspettare. Considera maturità, volume, rischio.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| AI SRE | "agent for on-call" | Indagine e coordinamento degli incidenti basati su LLM |
| Supervisor agent | "the orchestrator" | Agent di livello superiore che scompone gli incidenti in sotto-query |
| Specialized agent | "domain agent" | Sotto-agent con accesso a strumenti (log, metriche, runbook) |
| Auto-remediation | "AI fixes it" | Azione ristretta pre-approvata; NON una riprogettazione ampia |
| Operational memory | "vector runbooks" | Post-mortem + runbook in un database vettoriale per il RAG |
| Adversarial eval | "two-model check" | Analisi indipendenti; accordo = confidenza |
| NeuBird Hawkeye | "the adversarial one" | Prodotto con il pattern di valutazione avversariale + memoria |
| Bits AI | "Datadog's SRE agent" | AI SRE gestito da Datadog |
| Pre-incident prediction | "early detection" | 10-15 min di anticipo nella predizione dei guasti |

## Letture consigliate

- [incident.io — AI SRE Complete Guide 2026](https://incident.io/blog/what-is-ai-sre-complete-guide-2026)
- [InfoQ — Human-Centred AI for SRE](https://www.infoq.com/news/2026/01/opsworker-ai-sre/)
- [DZone — AI in SRE 2026](https://dzone.com/articles/ai-in-sre-whats-actually-coming-in-2026)
- [Datadog Bits AI](https://www.datadoghq.com/product/bits-ai/)
- [NeuBird Hawkeye](https://www.neubird.ai/)
- [awesome-ai-sre](https://github.com/agamm/awesome-ai-sre)
