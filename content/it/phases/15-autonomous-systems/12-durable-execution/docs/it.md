# Agent in background di lunga durata: esecuzione durevole

> Gli agent a lungo orizzonte in produzione non girano in un `while True`. Ogni chiamata a un LLM diventa un'attività con checkpoint, retry e replay. L'integrazione di Temporal con l'OpenAI Agents SDK è diventata GA a marzo 2026. Claude Code Routines (Anthropic) esegue invocazioni pianificate di Claude Code senza un processo locale persistente. Le sessioni si mettono in pausa in attesa di input umano, sopravvivono ai deploy e riprendono dall'ultimo checkpoint identificato da `thread_id`. Dietro la nuova ergonomia c'è un vecchio schema, l'orchestrazione di workflow, con un solo ingresso nuovo: le chiamate agli LLM come attività non deterministiche che al recupero devono essere riprodotte in modo deterministico.

**Type:** Learn
**Languages:** Python (stdlib, minimal durable-execution state machine), TypeScript
**Prerequisites:** Phase 15 · 10 (Permission modes), Phase 15 · 01 (Long-horizon agents)
**Time:** ~60 minutes

## Il problema

Pensa a un agent che gira per quattro ore. Chiama tre strumenti, interpella l'utente due volte e fa quaranta chiamate a un LLM. A metà strada, l'host su cui gira si riavvia. Che cosa succede?

- In un semplice ciclo `while True`: va perso tutto. L'esecuzione riparte da zero. Le tre chiamate a strumenti (con effetti collaterali reali) vengono eseguite di nuovo. All'utente vengono richieste di nuovo cose che aveva già approvato. Quaranta chiamate a un LLM vengono fatturate di nuovo.
- Con l'esecuzione durevole: l'esecuzione riprende dal checkpoint più recente. Le attività già completate non vengono rieseguite; i loro risultati sono riprodotti dal log durevole. L'utente non riapprova ciò che aveva già approvato. Le chiamate a LLM già fatte non vengono fatturate di nuovo.

È lo stesso schema che i motori di workflow offrono da un decennio (Temporal, Cadence, Cherami di Uber). La novità è che le chiamate a un LLM sono ora un tipo di attività — non deterministica, costosa, con effetti collaterali — e si adattano bene a questo schema.

Il filo conduttore della lezione: l'affidabilità a lungo orizzonte decade (METR osserva una «degradazione a 35 minuti»: il tasso di successo scende all'incirca in modo quadratico con l'orizzonte). L'esecuzione durevole permette esecuzioni più lunghe di quanto il profilo di affidabilità sostenga, e questo è un nuovo modo di fallire in sicurezza se il progetto è giusto e senza sicurezza se è sbagliato.

## Il concetto

### Attività, workflow e replay

- **Workflow**: codice di orchestrazione deterministico. Definisce la sequenza delle attività, i rami, le attese. Deve essere deterministico per poter essere riprodotto dal log degli eventi senza divergenze impreviste.
- **Attività**: un'unità di lavoro non deterministica e potenzialmente fallibile. Chiamata a un LLM, chiamata a uno strumento, scrittura di file, richiesta HTTP. Ogni attività è registrata con i suoi input e (a completamento) i suoi output.
- **Log degli eventi**: il supporto durevole. Vengono registrati ogni avvio, completamento, fallimento e retry di un'attività, e ogni decisione del workflow.
- **Replay**: al recupero, il codice del workflow riparte dall'inizio; ogni attività già completata restituisce il risultato registrato senza essere rieseguita. Vengono davvero eseguite solo le attività non ancora completate.

Ha la stessa forma di React che ri-renderizza rispetto a un DOM virtuale, o di Git che ricostruisce un working tree dai commit. È il determinismo nell'orchestratore a rendere economica la durabilità.

### Perché le chiamate agli LLM si adattano allo schema

Le chiamate agli LLM sono:
- Non deterministiche (temperature > 0; anche con temperature 0 c'è deriva tra versioni del modello).
- Costose (in denaro e in latenza).
- Potenzialmente fallibili (rate limit, timeout).
- Con effetti collaterali (se invocano strumenti).

È esattamente il profilo di un'attività. Incapsulare ogni chiamata a un LLM come attività dà retry con exponential backoff, checkpoint attraverso i riavvii e una traccia riproducibile per il debug.

### Checkpoint identificati da `thread_id`

LangGraph, Microsoft Agent Framework, Cloudflare Durable Objects e Claude Code Routines sono convergenti sulla stessa forma di API: un `thread_id` (o equivalente) identifica la sessione; ogni transizione di stato viene persistita su un backend (PostgreSQL di default, SQLite per lo sviluppo, Redis per la cache); la ripresa legge l'ultimo checkpoint.

La scelta del backend conta:

- **PostgreSQL**: durevole, interrogabile, sopravvive ai deploy. Predefinito per LangGraph.
- **SQLite**: solo per sviluppo locale; perde i dati tra host diversi.
- **Redis**: veloce ma effimero a meno che non siano configurati AOF o snapshot.
- **Cloudflare Durable Objects**: distribuiti in modo trasparente; delimitati da una chiave univoca; sopravvivono da ore a settimane.

### L'input umano come stato di prima classe

Il pattern proponi-poi-conferma (lezione 15) richiede uno stato durevole «in attesa di una persona». Il workflow si mette in pausa, la coda esterna conserva la richiesta in sospeso e un'approvazione riprende esattamente da quel punto. Senza durabilità è un best effort; con la durabilità, un'approvazione che arriva nella notte permette al workflow di ripartire al mattino.

### La degradazione a 35 minuti

METR ha osservato che ogni classe di agent misurata mostra un decadimento di affidabilità oltre circa 35 minuti di funzionamento continuo. Raddoppiare la durata del task quadruplica all'incirca il tasso di fallimento. L'esecuzione durevole non risolve il problema; permette di eseguire più a lungo di quanto il profilo di affidabilità sostenga. Lo schema sicuro è combinare la durabilità con checkpoint che richiedono un nuovo HITL al rientro e con kill switch di budget (lezione 13) che limitano il calcolo totale a prescindere dal tempo trascorso.

### Quando l'esecuzione durevole è la risposta sbagliata

- Esecuzioni più brevi di qualche minuto e senza input umano. Il sovraccarico supera il beneficio.
- Recupero di informazioni strettamente in sola lettura.
- Task in cui la correttezza richiede di restare end-to-end dentro una sola finestra di contesto (alcuni task di ragionamento; alcune generazioni in un colpo solo).

```figure
memory-consolidation
```

## Usalo

`code/main.py` implementa un motore minimo di esecuzione durevole in Python stdlib. Supporta:

- un decoratore `@activity` che registra input e output in un log degli eventi JSON.
- una funzione workflow che mette in sequenza le attività.
- una funzione `run_or_replay(workflow, event_log)` che riproduce le attività completate senza rieseguirle.

Il driver simula un workflow di tre attività, lo fa andare in crash a metà e mostra (a) un retry ingenuo che riesegue tutto contro (b) un replay che esegue solo l'attività mancante.

## Mettilo in produzione

`outputs/skill-durable-execution-review.md` verifica un deployment di agent a lunga durata proposto rispetto alla corretta forma dell'esecuzione durevole: attività, determinismo, backend dei checkpoint, stato di input umano e politica di HITL alla ripresa.

## Esercizi

1. Esegui `code/main.py`. Osserva la differenza nel numero di attività eseguite tra retry ingenuo e replay. Cambia il punto del crash e mostra che il conteggio del replay cambia di conseguenza.

2. Converti il motore giocattolo per usare `thread_id` in modo esplicito. Simula due sessioni concorrenti che condividono il motore e conferma che i loro log degli eventi non collidono.

3. Prendi un'attività del motore giocattolo. Introduci un'indeterminazione (un timestamp dell'orologio di sistema dentro una decisione del workflow). Mostra la divergenza al replay. Spiega come la gestiscono i motori reali (registrazione degli effetti collaterali, API `Workflow.now()`).

4. Leggi il post di LangChain «Runtime behind production deep agents». Elenca ogni stato che il runtime rende persistente e indica quale modalità di fallimento copre ciascuno.

5. Progetta una politica di checkpoint per un task di coding autonomo di 6 ore. Dove fai i checkpoint? Come appare la ripresa dopo un crash? Che cosa richiede un nuovo HITL?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Workflow | «Lo script dell'agent» | Codice di orchestrazione deterministico; riproducibile dal log degli eventi |
| Attività | «Un passo» | Unità non deterministica (chiamata a un LLM, a uno strumento); registrata prima e dopo |
| Log degli eventi | «Il supporto di archiviazione» | Registro durevole di ogni transizione di stato |
| Replay | «Ripresa» | Si riesegue il workflow; le attività completate restituiscono i risultati registrati senza rieseguirle |
| Checkpoint | «Punto di salvataggio» | Stato persistito identificato da thread_id; alla ripresa vince l'ultimo |
| thread_id | «Chiave di sessione» | Identificatore che delimita lo stato durevole |
| Degradazione a 35 minuti | «Decadimento di affidabilità» | METR: il tasso di successo scende all'incirca in modo quadratico con l'orizzonte |
| Non determinismo | «Deriva al replay» | Orologio di sistema, casualità, output dell'LLM; va registrato come effetto collaterale |

## Letture consigliate

- [Anthropic — Claude Code Agent SDK: agent loop](https://code.claude.com/docs/en/agent-sdk/agent-loop) — budget, turni e semantica di ripresa.
- [Microsoft — Agent Framework: human-in-the-loop and checkpointing](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop) — la forma di RequestInfoEvent.
- [LangChain — The Runtime Behind Production Deep Agents](https://www.langchain.com/conceptual-guides/runtime-behind-production-deep-agents) — requisiti concreti del runtime.
- [OpenAI Agents SDK + Temporal integration (Trigger.dev announcement)](https://trigger.dev) — la forma dell'attività per le chiamate agli LLM.
- [Anthropic — Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy) — il riferimento per la degradazione a 35 minuti.
