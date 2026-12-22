# Memoria del repo e stato durevole

> La cronologia della chat è volatile. Il repo è durevole. Il workbench conserva lo stato dell'agent in file versionati, così la sessione successiva, l'agent successivo e il reviewer successivo leggono tutti dalla stessa fonte di verità.

**Type:** Build
**Languages:** Python (stdlib + `jsonschema` optional), TypeScript
**Prerequisites:** Phase 14 · 32 (Minimal Workbench)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Definire cosa appartiene alla memoria del repo e cosa alla cronologia della chat.
- Scrivere JSON Schema per `agent_state.json` e `task_board.json`.
- Costruire uno state manager che carica, valida, modifica e persiste lo stato in modo atomico.
- Usare lo schema per rifiutare le scritture errate prima che corrompano il workbench.

## Il problema

L'agent termina una sessione. La chat si chiude. La sessione successiva si apre e chiede da dove iniziare. Il modello dice "controllo i file", legge appunti non aggiornati e rifà lavoro già completato. O peggio, riscrive un file finito perché nessuno gli aveva detto che era finito.

La soluzione del workbench è la memoria del repo: lo stato vive in file JSON nel repo, scritti secondo uno schema, persistiti in modo atomico, adatti ai diff nella code review. La chat è un flusso transitorio; il repo è il sistema di riferimento.

## Il concetto

```mermaid
flowchart LR
  Agent[Agent Loop] --> Manager[StateManager]
  Manager --> Schema[agent_state.schema.json]
  Schema --> Validate{valid?}
  Validate -- yes --> Write[agent_state.json]
  Validate -- no --> Reject[refuse + raise]
  Write --> Manager
```

### Cosa appartiene alla memoria del repo

| Appartiene | Non appartiene |
|---------|-----------------|
| Id del task attivo | Trascrizioni grezze della chat |
| File toccati in questa sessione | Tracce di ragionamento a livello di token |
| Assunzioni fatte dall'agent | "L'utente sembrava frustrato" |
| Blocchi aperti | Completamenti campionati |
| Prossima azione | Id di modello specifici del vendor |

Il test è la durevolezza: sarebbe utile tra tre mesi in un rerun di CI? Se sì, repo. Se no, telemetria.

### Stato guidato dallo schema

JSON Schema è il contratto. Senza, ogni agent inventa nuovi campi, ogni reviewer impara una nuova forma e ogni script di CI deve gestire come caso speciale le versioni passate. Con lo schema, una scrittura errata è una scrittura rifiutata.

Lo schema copre:

- Chiavi obbligatorie.
- Valori ammessi per `status`.
- Valori vietati (es. `null` per gli array).
- Vincoli di pattern (gli id dei task corrispondono a `T-\d{3,}`).
- Campo di versione per le migrazioni.

### Scritture atomiche

Le scritture dello stato devono sopravvivere ai fallimenti parziali: scrivi in un file temporaneo, fai fsync, rinomina sopra il file di destinazione. Il file di stato è la fonte di verità; uno scritto a metà è peggio di nessun file.

### Migrazioni

Quando lo schema cambia, distribuisci uno script di migrazione insieme all'aggiornamento dello schema. Il file di stato porta un campo `schema_version`; il manager rifiuta di caricare un file di una versione che non sa migrare.

```figure
wb-state-persist
```

## Costruiscilo

`code/main.py` implementa:

- `agent_state.schema.json` e `task_board.schema.json`.
- Un validatore solo stdlib (sottoinsieme di JSON Schema: required, type, enum, pattern, items).
- `StateManager.load`, `StateManager.update`, `StateManager.commit` con scritture atomiche temp-and-rename.
- Una demo che modifica lo stato, lo persiste, lo ricarica e dimostra il round-trip.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Lo script scrive `workdir/agent_state.json` e `workdir/task_board.json`, li modifica nell'arco di due turni e stampa lo stato validato a ogni passo.

## Pattern di produzione sul campo

Quattro pattern trasformano il minimo della lezione in qualcosa che un monorepo multi-agent può reggere.

**Il temp-and-rename atomico non è opzionale.** Una segnalazione di bug di marzo 2026 sul progetto Hive documenta bene la modalità di fallimento: `state.json` veniva scritto con `write_text()` e le eccezioni venivano catturate e silenziate. Le scritture parziali lasciavano le sessioni a riprendere da uno stato corrotto senza alcun segnale. La soluzione è sempre la stessa: `tempfile.mkstemp` nella stessa directory della destinazione, scrivi, `fsync`, `os.replace` (rinomina atomica su POSIX e Windows). L'`atomic_write` di questa lezione fa esattamente questo.

**Chiavi di idempotenza su ogni chiamata a strumenti non idempotenti.** Se un agent va in crash dopo aver chiamato uno strumento ma prima di fare il checkpoint del risultato, il recupero ritenta la chiamata. È sicuro per le letture; pericoloso per email, insert nel DB, upload di file. Il pattern: registra l'ID di ogni chiamata a uno strumento prima dell'esecuzione in un `pending_calls.jsonl`. Al nuovo tentativo, cerca l'ID; se presente, salta la chiamata e usa il risultato in cache. Anthropic e LangChain lo indicano entrambi nelle linee guida del 2026; il checkpointer di LangGraph persiste le scritture in sospeso per lo stesso motivo.

**Separa gli artefatti grandi dallo stato.** Non memorizzare CSV, trascrizioni lunghe o file generati in `agent_state.json`. Salva l'artefatto come file separato (o caricalo su object storage) e tieni nello stato solo il percorso. I checkpoint restano piccoli e veloci; gli artefatti crescono in modo indipendente.

**Event sourcing per l'audit, snapshot per la ripresa.** Aggiungi a un event log (`state.events.jsonl`) a ogni modifica; periodicamente fai uno snapshot in `state.json`. La ripresa legge lo snapshot, poi riesegue gli eventi successivi al timestamp dello snapshot. Costa più disco, ma permette di rieseguire le decisioni dell'agent alla lettera, il che è essenziale per fare debug di esecuzioni a lungo orizzonte. Postgres usa la stessa idea di log più checkpoint a livello di storage con il suo WAL, anche se a un livello molto più basso rispetto agli eventi applicativi.

**Migrazioni di schema, oppure rifiuta di caricare.** L'intero `schema_version` è il contratto. Quando il manager carica un file con una versione sconosciuta, rifiuta di leggerlo. Distribuisci uno script di migrazione insieme all'aggiornamento dello schema; `tools/migrate_state.py` viene eseguito in modo idempotente a ogni avvio.

## Usalo

In produzione:

- **Checkpointer di LangGraph.** Stessa idea, storage diverso. Il checkpointer persiste lo stato del grafo su SQLite, Postgres o un backend personalizzato. Lo schema che insegna questa lezione è ciò a cui ricorri quando il checkpointer muore e devi leggere lo stato a mano.
- **Memory block di Letta.** Blocchi persistenti con schemi strutturati (Phase 14 · 08). Stessa disciplina applicata a personaggi di lunga durata.
- **Session store dell'OpenAI Agents SDK.** Backend collegabili, consapevoli dello schema. Il file di stato di questa lezione è il backend a file locale.

## Mettilo in produzione

`outputs/skill-state-schema.md` genera una coppia di JSON Schema specifica per il progetto (stato + board), uno `StateManager` Python collegato alle scritture atomiche e uno scaffold di migrazione, così il prossimo aggiornamento dello schema non rompe il workbench.

## Esercizi

1. Aggiungi un timestamp `last_human_touch`. Rifiuta qualsiasi scrittura dell'agent entro cinque secondi da una modifica umana.
2. Estendi il validatore per supportare `oneOf`, così un task può essere o un task di build o un task di review con campi obbligatori diversi.
3. Aggiungi un campo `schema_version` e scrivi la migrazione dalla v1 alla v2 (rinomina `blockers` in `risks`).
4. Sposta il backend di storage da un file locale a SQLite. Mantieni identica l'API di `StateManager`.
5. Esegui due agent sullo stesso file di stato con una race di scrittura di 50 ms. Cosa va storto e come ti salva la rinomina atomica?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Memoria del repo | "File di appunti" | Stato memorizzato in file tracciati nel repo, secondo uno schema |
| Schema-first | "Valida gli input" | Definisci il contratto prima di chi scrive, rifiuta la deriva |
| Scrittura atomica | "Basta rinominare" | Scrivi in un file temporaneo, fsync, rinomina, così i fallimenti parziali non possono corrompere |
| Migrazione | "Aggiornamento dello schema" | Uno script che trasforma lo stato vN in stato v(N+1) |
| Sistema di riferimento | "Fonte di verità" | L'artefatto che il workbench considera autorevole |

## Letture consigliate

- [JSON Schema specification](https://json-schema.org/specification.html)
- [LangGraph checkpointers](https://langchain-ai.github.io/langgraph/concepts/persistence/)
- [Letta memory blocks](https://docs.letta.com/v1-sdk/memory/memory-blocks)
- [Fast.io, AI Agent State Checkpointing: A Practical Guide](https://fast.io/resources/ai-agent-state-checkpointing/) — checkpointing schema-first con idempotenza
- [Fast.io, AI Agent Workflow State Persistence: Best Practices 2026](https://fast.io/resources/ai-agent-workflow-state-persistence/) — controllo della concorrenza, TTL, event sourcing
- [Hive Issue #6263 — non-atomic state.json writes silently ignored](https://github.com/aden-hive/hive/issues/6263) — la modalità di fallimento in un progetto reale
- [eunomia, Checkpoint/Restore Systems: Evolution, Techniques, Applications](https://eunomia.dev/blog/2025/05/11/checkpointrestore-systems-evolution-techniques-and-applications-in-ai-agents/) — primitive di checkpoint/restore dalla storia dei sistemi operativi applicate agli agent
- [Indium, 7 State Persistence Strategies for Long-Running AI Agents in 2026](https://www.indium.tech/blog/7-state-persistence-strategies-ai-agents-2026/)
- [Microsoft Agent Framework, Compaction](https://learn.microsoft.com/en-us/agent-framework/agents/conversations/compaction) — checkpoint manager del vendor
- Phase 14 · 08 — memory block e sleep-time compute
- Phase 14 · 32 — il minimo a tre file che questa lezione schematizza
- Phase 14 · 40 — i pacchetti di handoff leggono dallo stesso schema
