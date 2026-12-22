# FinOps per gli LLM — Unit economics e attribuzione multi-tenant

> Il FinOps tradizionale non regge sulla spesa per gli LLM. I costi sono transazioni di token, non uptime di risorse. I tag non funzionano: una chiamata API è una transazione, non un asset. Le decisioni di engineering (progettazione del prompt, finestra di contesto, lunghezza dell'output) sono decisioni finanziarie. Il playbook 2026 prevede tre dimensioni di attribuzione da strumentare fin dal primo giorno: per utente (`user_id`) per il pricing a seat e l'espansione, per task (`task_id` + `route`) per il costo della superficie di prodotto e le priorità, per tenant (`tenant_id`) per le unit economics e il rinnovo. Quattro livelli di token — prompt, tool, memoria, risposta — perché un unico bucket nasconde la spesa. Scala di enforcement per i prodotti multi-tenant: rate limit per tenant (2-3x il picco atteso, 429 chiaro + retry-after); tetto di spesa giornaliero (1.5-3x il massimale contrattuale; attiva restrizione del rate + alert); kill switch sullo z-score della spesa > 4 (pausa automatica + page al reperibile). Pattern di attribuzione: tag-and-aggregate, telemetry-joiner (trace-ID → fatturazione; massima accuratezza), sampling-and-extrapolation, allocazione basata su modello, event-sourced, streaming in tempo reale. Metrica unitaria: costo per query risolta, costo per artefatto generato — non $/M di token. Il tagging retroattivo manca sempre qualcosa: strumenta alla creazione della richiesta.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy cost-attribution simulator with kill switch)
**Prerequisites:** Phase 17 · 13 (Observability), Phase 17 · 14 (Caching)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Spiega perché il FinOps tradizionale (tag + fasce) non regge sulla spesa per gli LLM e nomina le tre nuove dimensioni di attribuzione.
- Elenca i quattro livelli di token (prompt, tool, memoria, risposta) e spiega perché la fatturazione a bucket unico nasconde i costi.
- Progetta una scala di enforcement (rate → tetto di spesa → kill switch) per un prodotto multi-tenant.
- Scegli una metrica unitaria (costo per query / artefatto risolto) al posto di $/M di token.

## Il problema

La tua fattura dice 40.000 $. Non sai:
- Quale tenant li ha spesi.
- Quale funzionalità di prodotto ha generato la spesa.
- Se qualche singolo utente ha abusato del servizio.
- Se il colpevole è il prompt gonfiato, le chiamate ai tool o l'amplificazione della memoria.

Il tag-and-aggregate lato provider funziona per le risorse cloud (EC2, S3), dove i tag si propagano alle voci di fattura. Le chiamate alle API degli LLM non si taggano da sole: devi apporre user/task/tenant nel punto di chiamata e portarli fino in fondo. L'attribuzione retroattiva manca sempre i casi limite.

## Il concetto

### Tre dimensioni di attribuzione

**Per utente** (`user_id`): chi costa quanto. Guida il pricing a seat, le conversazioni di espansione, e individua i power user.

**Per task** (`task_id` + `route`): quale superficie di prodotto costa quanto. Guida la priorità delle funzionalità e le decisioni di eliminare quelle costose.

**Per tenant** (`tenant_id`): quale cliente è profittevole. Guida le unit economics, il pricing di rinnovo, le soglie delle fasce.

Strumenta tutte e tre nel punto di chiamata fin dal primo giorno. Farlo dopo è sempre peggio.

### Quattro livelli di token

| Livello | Esempio | % tipica del totale |
|-------|---------|---------------------|
| Prompt | system + input utente | 40-60% |
| Tool | risultati delle chiamate ai tool rimandati al modello | 20-40% (carichi di lavoro agentici) |
| Memoria | conversazione precedente / documenti recuperati | 10-30% |
| Risposta | output del modello | 10-30% |

Aggregare tutti e quattro insieme rende l'ottimizzazione cieca. Separali nel tuo schema di attribuzione.

### Scala di enforcement

1. **Rate limit** per tenant. 2-3x il picco atteso. Restituisci 429 con `Retry-After`. Il tenant percepisce attrito, ma nessuna fattura a sorpresa.

2. **Tetto di spesa giornaliero** per tenant. 1.5-3x il massimale contrattuale. Trigger: restringi il rate limit + avvisa il customer success.

3. **Kill switch** sullo z-score della spesa > 4 rispetto alla baseline del tenant. Pausa automatica del tenant; page al reperibile; escalation a ops + CS.

### Pattern di attribuzione

- **Tag-and-aggregate**: apponi header di metadati; aggrega dopo. Semplice; approssimativo.
- **Telemetry joiner**: collega le trace alla fatturazione tramite trace ID. Massima accuratezza. È ciò che fanno i team maturi.
- **Sampling + extrapolation**: campiona il 5-10%, moltiplica. Economico per una stima grossolana della spesa; perde le code.
- **Allocazione basata su modello**: regressione per inferire il driver di costo. Per dati legacy senza tag.
- **Event-sourced**: il costo come eventi in uno stream (Kafka / Kinesis). Tempo reale.
- **Streaming in tempo reale**: la dashboard si aggiorna in meno di un secondo.

### Il costo per X è la metrica unitaria

$/M di token è il linguaggio del vendor. Metriche di prodotto:

- Costo per ticket di supporto risolto.
- Costo per articolo generato.
- Costo per task dell'agent completato con successo.
- Costo per minuto di sessione utente.

Collega il costo a un risultato di prodotto. Altrimenti l'ottimizzazione resta senza ancoraggio.

### Forma della trace di attribuzione dei costi

```
trace_id: abc123
  user_id: u_42
  tenant_id: t_7
  task_id: task_classify_doc
  route: model_haiku
  layers:
    prompt_tokens: 1800
    tool_tokens: 600
    memory_tokens: 400
    response_tokens: 150
  cost_usd: 0.0135
  cached_input: true
  batch: false
```

Emettila a ogni chiamata. Salvala in un data lake. Aggrega per ogni dimensione. Lo stack di observability della Phase 17 · 13 è il suo posto.

### Lo stack dei risparmi composti

Stack: cache + batch + route + gateway. Con tutti e quattro:
- Cache L2 (Phase 17 · 14): input ~10x più economico.
- Batch (Phase 17 · 15): 50% di sconto.
- Instradamento verso un modello economico (Phase 17 · 16): 60% di riduzione dei costi.
- Efficienza del gateway (Phase 17 · 19): ridondanza + retry.

Caso migliore con tutto in stack: ~5-10% della baseline ingenua. La maggior parte dei team ha 2-3 leve attive; pochi le impilano tutte e quattro.

### Numeri da ricordare

- Dimensioni di attribuzione: per utente, per task, per tenant.
- Quattro livelli di token: prompt, tool, memoria, risposta.
- Kill switch: z-score della spesa > 4.
- Metrica unitaria: costo per query risolta, non $/M di token.
- Ottimizzazioni in stack: possibile ~5-10% della baseline.

```figure
i4-spend-ladder
```

## Usalo

`code/main.py` simula un servizio LLM multi-tenant con la scala di enforcement a tre livelli. Inietta un tenant abusivo e mostra il kill switch che scatta.

## Mettilo in produzione

Questa lezione produce `outputs/skill-finops-plan.md`. Dati prodotto e scala, progetta lo schema di attribuzione e la scala di enforcement.

## Esercizi

1. Esegui `code/main.py`. A quale z-score scatta il kill switch? Come scegli la soglia?
2. Progetta una dashboard dei costi per tenant e per task. Quali sono le 5 viste che costruisci per prime?
3. Il tuo tenant più grande ha unit economics negative. Proponi tre interventi ordinati per impatto sul cliente.
4. Calcola il costo per ticket risolto per un prodotto di supporto: 3M di token/ticket, ~800 ticket/giorno, tutto l'input alla tariffa cached di GPT-5 di $0.125/M (prezzo di listino al lancio; controlla il listino aggiornato).
5. Discuti se il tagging retroattivo possa mai funzionare. Quando è accettabile?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Attribuzione per utente | "costo a livello utente" | `user_id` apposto a ogni chiamata |
| Attribuzione per task | "costo della funzionalità" | `task_id` + `route` identificano la superficie di prodotto |
| Attribuzione per tenant | "costo del cliente" | `tenant_id`; guida le unit economics |
| Quattro livelli di token | "livelli di costo" | prompt + tool + memoria + risposta |
| Rate limit | "guardia 429" | Massimale per tenant applicato al gateway |
| Tetto di spesa giornaliero | "massimale giornaliero" | Budget a livello di tenant con alert |
| Kill switch | "pausa automatica" | Uno z-score della spesa > 4 innesca la sospensione automatica |
| Costo per risolto | "metrica unitaria di prodotto" | Costo legato a un risultato di prodotto, non ai token |
| Telemetry joiner | "trace-to-billing" | Pattern di attribuzione di massima accuratezza |
| Ottimizzazione in stack | "cache+batch+route+gateway" | Risparmi composti fino a ~5-10% della baseline |

## Letture consigliate

- [FinOps Foundation — FinOps for AI Overview](https://www.finops.org/wg/finops-for-ai-overview/)
- [FinOps School — Cost per Unit 2026 Guide](https://finopsschool.com/blog/cost-per-unit/)
- [Digital Applied — LLM Agent Cost Attribution 2026](https://www.digitalapplied.com/blog/llm-agent-cost-attribution-guide-production-2026)
- [PointFive — Managed LLMs in Azure OpenAI](https://www.pointfive.co/blog/finops-for-ai-economics-of-managed-llms-in-azure-open-ai)
