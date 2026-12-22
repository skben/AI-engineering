# Scalabilità in produzione: code, checkpoint, durabilità

> Portare i sistemi multi-agent a migliaia di esecuzioni concorrenti richiede **durable execution**: code di lavoro più checkpoint, in modo che qualsiasi worker possa riprendere qualsiasi esecuzione dopo qualsiasi crash, a patto di avere gestione dei lease, side effect idempotenti e replay deterministico. Il runtime di LangGraph è l'esempio di riferimento: scrive un checkpoint dopo ogni super-step, con chiave `thread_id` (Postgres di default); se un worker va in crash rilascia un lease e un altro worker riprende. Gli agent possono restare in attesa indefinitamente di un input umano. **MegaAgent** (arXiv:2408.09955) usava una coda producer-consumer per agent con tre stati (Idle / Processing / Response) e un coordinamento a due livelli (chat intra-gruppo + chat admin inter-gruppo). **Fiber/async** batte il thread-per-job per lo streaming degli LLM: i thread restano inattivi il 99% del tempo in attesa dei token, mentre i fiber cedono il controllo in modo cooperativo durante l'I/O. Controargomento: "Scaling Agentic Software" di Ashpreet Bedi sostiene **FastAPI + Postgres e nient'altro** finché il carico non dimostra il contrario: le architetture semplici arrivano più lontano del previsto. In questa lezione costruisci un log di checkpoint durevole, una coda di lavoro per agent con transizioni di stato, una demo async contro thread e arrivi alla regola pragmatica "parti semplice".

**Type:** Learn + Build
**Languages:** Python (stdlib, `asyncio`, `sqlite3`), TypeScript
**Prerequisites:** Phase 16 · 09 (Parallel Swarm Networks), Phase 16 · 13 (Shared Memory)
**Time:** ~75 minutes

## Problema

Un prototipo di sistema multi-agent funziona su un solo laptop, con tre agent in un event loop in memoria. Passi in produzione:

- Gli agent a volte girano per ore (ricerche lunghe, attese di intervento umano).
- I processi worker vanno in crash. Riavviare fa perdere lo stato.
- Il picco di carico è 10 volte la media: serve scalare in orizzontale.
- Gli utenti pagano per esecuzione di agent: serve una semantica exactly-once per l'addebito.

L'event loop in memoria non fa niente di tutto questo. Sotto serve uno strato di durable execution. Le opzioni canoniche del 2026 sono:

1. Un workflow engine con checkpoint (Temporal, runtime di LangGraph).
2. Una coda di messaggi con uno state store (Postgres + SQS/RabbitMQ).
3. Framework a modello ad attori (il producer-consumer per agent di MegaAgent).
4. FastAPI + Postgres fatto in casa (l'argomento di Bedi).

In questa lezione costruisci una versione in miniatura di ciascuna.

## Concetto

### Durable execution, il pattern

Un motore di durable execution rende persistente l'intero stato del programma dopo ogni "step" (super-step, nel linguaggio di LangGraph). In caso di crash:

```
worker crashes mid-step
  -> lease timeout
  -> another worker picks up the thread_id
  -> resumes from last checkpoint
  -> no duplicate side effects
```

Requisiti perché funzioni:

- **Stato serializzabile.** Tutto lo stato dell'agent deve poter essere reso persistente. Le closure di funzione con connessioni di database attive non sopravvivono.
- **Ripresa deterministica.** Dati lo stesso stato e gli stessi input, l'agent produce le stesse azioni (oppure rimanda a un oracolo deterministico esterno per le chiamate agli LLM).
- **Side effect idempotenti.** Le chiamate esterne (tool call, pagamenti) devono essere idempotenti o usare una chiave di deduplicazione.

LangGraph scrive un checkpoint dopo ogni super-step; Temporal scrive dopo ogni activity; Restate usa journal basati su event sourcing. Tutti e tre implementano lo stesso pattern.

### Un runtime con un checkpoint per step

Il runtime di LangGraph è l'esempio svolto: ogni agent ha un `thread_id`; lo stato è un dict tipizzato; ogni super-step scrive una riga nella tabella dei checkpoint. Alla ripresa, il runtime riparte dall'ultimo checkpoint, non da zero. Gli agent possono chiamare `interrupt()` per attendere un input umano; il runtime rende lo stato persistente e libera il worker. Quando l'input arriva, qualsiasi worker può riprendere.

Questo è il design di produzione di riferimento ad aprile 2026.

### La coda per agent di MegaAgent

arXiv:2408.09955 descrive un esperimento di scala: migliaia di agent concorrenti in un solo cluster. Architettura:

```
agent i:
  state ∈ {Idle, Processing, Response}
  in_queue   <- messages addressed to agent i
  out_queue  -> replies + side effects

coordinators:
  intra-group chat  (agents in the same group)
  inter-group admin chat  (high-level routing)
```

Il coordinamento a due livelli lascia che la conversazione dentro un gruppo sia fitta e quella tra gruppi resti rada: è il pattern usato per mantenere il costo lineare con migliaia di agent.

### Async contro thread-per-job

Le chiamate agli LLM sono limitate dall'I/O. Un thread in attesa del token successivo resta inattivo il 99% del tempo. Ogni thread costa ~1MB di RAM; con 10.000 chiamate concorrenti sono 10GB solo per gli stack.

I fiber (`asyncio` di Python, goroutine di Go, `tokio` di Rust) cedono il controllo in modo cooperativo durante l'I/O. Le stesse 10.000 chiamate stanno comodamente in un solo processo. Alla scala degli agent LLM, l'async non è un'ottimizzazione: è l'architettura.

Eccezione: la post-elaborazione limitata dalla CPU (embedding, trucchi del tokenizer) richiede ancora thread o processi. Separa lo strato di I/O dallo strato di CPU.

### Il controargomento di Bedi

"Scaling Agentic Software" (Ashpreet Bedi, 2026) sostiene che la maggior parte dei team fa over-engineering prima di aver misurato il carico. Il default pragmatico:

- FastAPI + Postgres.
- Ogni esecuzione di un agent è una riga; lo stato si aggiorna sul posto con concorrenza ottimistica.
- Job in background con `pg_notify` o un semplice worker Celery.
- Politica di retry nel codice applicativo.

Per carichi sotto le ~100 esecuzioni di agent concorrenti su compiti gestibili, spesso basta questo. Passa a qualcosa di più quando misuri che fallisce.

La regola: adotta i framework di durable execution quando incontri un problema concreto che le architetture semplici non riescono a risolvere. Un'adozione prematura brucia tempo in cerimonie che non ripagano.

### Semantica exactly-once

Per le esecuzioni di agent a pagamento serve un "exactly-once effettivo" (consegna at-least-once + consumer idempotente). Le mosse di ingegneria:

- **Chiave di dedup per esecuzione.** Includila in ogni chiamata con side effect.
- **Pattern outbox.** I side effect si scrivono prima in una tabella, poi un processo separato li esegue. Entrambi i passi sono idempotenti.
- **Transazioni compensative.** Quando un side effect riesce ma la scrittura che lo traccia fallisce, pianifica una compensazione.

Sono pattern di ingegneria dei database, non specifici degli LLM. La "tassa LLM" sta solo nel fatto che le chiamate agli LLM sono lente; tutto il resto è normale sistema distribuito.

### Rainbow deployment

Il sistema di ricerca multi-agent di Anthropic usa i "rainbow deployment": più versioni del runtime degli agent girano in contemporanea, così gli agent a lunga durata non devono essere terminati a ogni deploy di codice. Fai il canary delle nuove versioni su una fetta di traffico; ritira le vecchie versioni quando i loro agent hanno finito.

È pratica standard per i sistemi con stato a lunga durata; l'adattamento del 2026 è che gli agent possono vivere per ore, quindi i cicli di deploy devono tenerne conto.

### La checklist canonica di produzione

- Stato durevole (checkpoint, snapshot oppure outbox + log riproducibile).
- Side effect idempotenti.
- Strato di I/O async per le chiamate agli LLM.
- Consegna at-least-once con dedup.
- Deploy rainbow/canary per i carichi con stato.
- Osservabilità: trace per agent, audit dei super-step, contatore dei retry.

```figure
sw-checkpoint-replay
```

## Costruiscilo

`code/main.py` implementa:

- `CheckpointStore` — log di checkpoint su SQLite con chiavi thread-id. Ogni super-step aggiunge una riga.
- `run_with_checkpoint(agent, thread_id)` — simula un crash a metà esecuzione; un secondo worker riprende dall'ultimo checkpoint.
- `AgentQueue` — macchina a stati Idle / Processing / Response per agent, con una piccola coda di lavoro.
- `demo_async_vs_threads()` — esegue 500 "chiamate LLM" simulate concorrenti con asyncio e con thread; riporta il tempo reale e il picco di memoria (approssimato).

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

Output atteso: la ripresa dal checkpoint riesce dopo il crash simulato; la versione async gestisce 500 chiamate concorrenti in < 1s; la versione con thread impiega diversi secondi e usa ordini di grandezza più memoria per unità concorrente.

## Usalo

`outputs/skill-scaling-advisor.md` dà consigli sulla scelta della durable execution: FastAPI + Postgres, runtime di LangGraph, Temporal o soluzione custom. È calibrato su carico, esigenze di conservazione dello stato e frequenza dei deploy.

## Mettilo in produzione

Hardening di produzione canonico:

- **Parti semplice (regola di Bedi).** FastAPI + Postgres finché non misuri che fallisce.
- **Strumenta tutto prima di ottimizzare.** Istogramma della latenza per esecuzione, tempo per step, numero di retry, categorizzazione dei fallimenti.
- **Pattern outbox per i side effect.** Soprattutto per pagamenti e chiamate ad API esterne.
- **Deploy rainbow.** Non terminare mai le esecuzioni di agent in corso durante i deploy.
- **Adotta motori di durable execution (Temporal / LangGraph / Restate) quando** incontri problemi specifici: attese human-in-the-loop di ore, coordinamento tra regioni, politiche complesse di retry/compensazione.
- **Async per lo strato di I/O.** Thread solo per la post-elaborazione limitata dalla CPU.

## Esercizi

1. Esegui `code/main.py`. Conferma che la ripresa dal checkpoint funziona; misura la differenza di concorrenza tra async e thread.
2. Implementa una tabella **outbox**: ogni tool call scrive prima nell'outbox, poi una goroutine/task separata la esegue. Verifica l'idempotenza eseguendo la tool call due volte.
3. Simula un **deploy rainbow**: due versioni del runtime concorrenti; instrada metà dei nuovi thread_id a ciascuna; conferma che i thread in corso sulla vecchia versione non vengono interrotti.
4. Leggi la documentazione del runtime di LangGraph (linkata sotto). Individua quali funzionalità del runtime richiederebbero più tempo per essere replicate in una versione artigianale FastAPI + Postgres. È un motivo per adottarlo, o puoi rimandare?
5. Leggi MegaAgent (arXiv:2408.09955) Sezione 3. Il coordinamento a due livelli (chat intra-gruppo + chat admin inter-gruppo) è esplicito. Abbozza come lo mapperesti su una coda di messaggi con due famiglie di code.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Durable execution | "Rendi persistente lo stato del programma" | Il motore scrive lo stato dopo ogni super-step; il recupero dopo un crash è deterministico. |
| Super-step | "Confine transazionale" | Unità di lavoro tra un checkpoint e l'altro. Termine di LangGraph. |
| thread_id | "Identificatore dell'esecuzione dell'agent" | Chiave che lega checkpoint e logica di ripresa. |
| Idempotency | "Sicuro da ritentare" | Ripetere un side effect dà lo stesso risultato di un solo tentativo. |
| Outbox pattern | "Disaccoppia i side effect" | Scrivi l'intenzione in una tabella; un esecutore separato la compie e la segna come fatta. |
| At-least-once delivery | "Possibili duplicati" | Semantica delle code di messaggi; la chiave di dedup rende il consumer effettivamente once. |
| Rainbow deploy | "Versioni sovrapposte" | Più versioni del runtime in contemporanea durante carichi a lunga durata. |
| Async fiber | "Cessione cooperativa" | Concorrenza in user mode; economica rispetto ai thread per carichi limitati dall'I/O. |
| Checkpoint | "Snapshot dello stato" | Stato serializzato al confine di un super-step; chiave per la ripresa. |

## Letture consigliate

- [LangChain — The runtime behind production deep agents](https://www.langchain.com/conceptual-guides/runtime-behind-production-deep-agents) — design del runtime di LangGraph
- [MegaAgent](https://arxiv.org/abs/2408.09955) — coda producer-consumer per agent; coordinamento a due livelli con migliaia di agent concorrenti
- [Matrix](https://arxiv.org/abs/2511.21686) — framework decentralizzato con code di messaggi come substrato di coordinamento
- [Temporal docs](https://docs.temporal.io/) — il workflow engine di riferimento per la durable execution
- [Anthropic — Multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) — lezioni di produzione, incluso il rainbow deployment
