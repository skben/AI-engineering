# Cicli di feedback a runtime

> Gli agent che non vedono l'output reale dei comandi tirano a indovinare. Un feedback runner cattura stdout, stderr, exit code e tempi in un record strutturato che il turno successivo può leggere. Così l'agent reagisce ai fatti invece che alla propria previsione dei fatti.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 32 (Minimal Workbench), Phase 14 · 35 (Init Script)
**Time:** ~50 minutes

## Obiettivi di apprendimento

- Distinguere il feedback a runtime dalla telemetria di osservabilità.
- Costruire un feedback runner che avvolge i comandi shell e persiste record strutturati.
- Troncare in modo deterministico gli output grandi, così il ciclo resta entro il budget di token.
- Rifiutare di far avanzare il ciclo quando manca il feedback.

## Il problema

L'agent dice "eseguo i test ora". Il messaggio successivo dice "tutti i test passano". In realtà nessun test è stato eseguito. L'agent ha immaginato l'output, oppure ha eseguito il comando senza mai leggere il risultato, oppure ha letto il risultato e ha troncato in silenzio la riga del fallimento.

Un feedback runner elimina quel divario. Ogni comando passa dal runner. Ogni record contiene il comando, stdout e stderr catturati, l'exit code, la durata in tempo reale e una nota di una riga dell'agent. L'agent legge il record al turno successivo. Il gate di verifica legge i record alla fine del task.

## Il concetto

```mermaid
flowchart LR
  Agent[Agent Loop] --> Runner[run_with_feedback.py]
  Runner --> Shell[subprocess]
  Shell --> Capture[stdout / stderr / exit / duration]
  Capture --> Record[feedback_record.jsonl]
  Record --> Agent
  Record --> Gate[Verification Gate]
```

### Cosa contiene un record di feedback

| Campo | Perché conta |
|-------|----------------|
| `command` | Argv esatto, senza sorprese di espansione della shell |
| `stdout_tail` | Ultime N righe, troncamento deterministico |
| `stderr_tail` | Ultime N righe, separate da stdout |
| `exit_code` | Il segnale di successo non ambiguo |
| `duration_ms` | Fa emergere probe lenti e processi fuori controllo |
| `started_at` | Timestamp per il replay |
| `agent_note` | Una riga che l'agent scrive su ciò che si aspettava |

### Il troncamento è deterministico

Un log da 50 MB distrugge il ciclo. Il runner tronca testa e coda con un marcatore `...truncated N lines...`, in modo deterministico, così lo stesso output produce sempre lo stesso record. Niente campionamento; le parti che l'agent deve vedere (errore finale, riepilogo finale) stanno in coda.

### Feedback contro telemetria

La telemetria (Phase 14 · 23, convenzioni OTel GenAI) serve agli operatori umani che rivedono le esecuzioni nel tempo. Il feedback serve al turno successivo di questa esecuzione. Condividono dei campi, ma vivono in file diversi con retention diversa.

### Rifiutare di avanzare senza feedback

Se il runner va in errore prima di catturare l'exit, il record contiene `exit_code: null` e `error: <reason>`. Il ciclo dell'agent deve rifiutarsi di dichiarare successo con un exit `null`. Niente exit, niente progresso.

```figure
wb-feedback-loop
```

## Costruiscilo

`code/main.py` implementa:

- `run_with_feedback(command, agent_note)` che avvolge `subprocess.run`, cattura stdout/stderr/exit/durata, tronca in modo deterministico e accoda a `feedback_record.jsonl`.
- Un piccolo loader che legge in streaming il JSONL in una lista Python.
- Una demo che esegue tre comandi (successo, fallimento, lento) e stampa l'ultimo record per ciascun comando.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: tre record di feedback accodati a `feedback_record.jsonl`, con l'ultimo di ciascuno stampato in linea. Segui la coda del file a ogni riesecuzione per vedere il ciclo accumularsi.

## Pattern di produzione sul campo

Tre pattern irrobustiscono il runner abbastanza da distribuirlo.

**Redigi in scrittura, non in lettura.** Qualsiasi record che tocca stdout o stderr può far trapelare segreti. Il runner include un passaggio di redazione prima dell'append al JSONL: elimina le righe che corrispondono a `^Bearer `, `password=`, `api[_-]?key=`, `AKIA[0-9A-Z]{16}` (AWS), `xox[baprs]-` (Slack). Redigere in lettura è una trappola; il file su disco è ciò che raggiunge un attaccante. Controlla i pattern di redazione ogni trimestre rispetto ai formati di segreti osservati nel runtime di produzione.

**Una politica di rotazione, non un file unico.** Limita `feedback_record.jsonl` a 1 MB per file; all'overflow ruota su `.1`, `.2` ed elimina `.5`. Il ciclo dell'agent legge solo il file corrente, quindi il costo a runtime è limitato. Lo storage degli artefatti di CI riceve l'intero insieme ruotato. Senza rotazione il file diventa il collo di bottiglia a ogni chiamata del loader.

**Id del comando padre per le catene di retry.** Ogni record riceve un `command_id`; i retry portano un `parent_command_id` che punta al tentativo precedente. L'elenco dei "tentativi falliti" del reviewer (Phase 14 · 40) e l'audit del gate di verifica seguono entrambi la catena. Senza questo collegamento, i retry sembrano successi indipendenti e l'audit nasconde la cronologia dei fallimenti.

## Usalo

Pattern di produzione:

- **Strumento Bash di Claude Code.** Lo strumento cattura già stdout, stderr, exit e durata. Il runner di questa lezione è l'equivalente indipendente dal framework per qualsiasi prodotto agent.
- **Nodi LangGraph.** Avvolgi qualsiasi nodo shell nel runner, così il record persiste fuori dallo stato del grafo.
- **Log di CI.** Invia il JSONL con una pipe al tuo store di artefatti di CI; i reviewer possono rieseguire qualsiasi comando in replay senza rieseguire la sessione.

Il runner è un wrapper sottile che sopravvive a ogni migrazione di framework perché possiede la forma del record.

## Mettilo in produzione

`outputs/skill-feedback-runner.md` genera un `run_with_feedback.py` specifico per il progetto con il giusto budget di troncamento, uno scrittore JSONL collegato al workbench e un loader che l'agent legge a ogni turno.

## Esercizi

1. Aggiungi un campo `cwd` per record, così lo stesso comando eseguito da directory diverse è distinguibile.
2. Aggiungi un passaggio `redaction` che elimina le righe che corrispondono a `^Bearer ` o `password=`. Testalo su un record fixture.
3. Limita a 1 MB la dimensione totale di `feedback_record.jsonl` ruotando su file `.1`, `.2`. Difendi la politica di rotazione.
4. Aggiungi un `parent_command_id`, così le catene di retry sono visibili: quale comando ha prodotto l'input che il comando successivo ha consumato.
5. Invia il JSONL con una pipe a una piccola TUI che evidenzia l'ultimo exit diverso da zero. Elenca otto funzionalità chiave che la TUI deve mostrare per essere utile in una review.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Record di feedback | "Log di esecuzione" | Voce JSONL strutturata con comando, output, exit, durata |
| Troncamento in coda | "Taglia il log" | Cattura deterministica di testa+coda, così i record stanno nel budget di token |
| Refuse-on-null | "Blocca se mancano dati" | Il ciclo non deve avanzare quando `exit_code` è null |
| Nota dell'agent | "Etichetta di aspettativa" | La previsione di una riga che l'agent scrive prima di leggere il risultato |
| Separazione della telemetria | "Due file di log" | Feedback per il turno successivo, telemetria per l'operatore |

## Letture consigliate

- [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
- [Anthropic, Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- [Guardrails AI x MLflow — deterministic safety, PII, quality validators](https://guardrailsai.com/blog/guardrails-mlflow) — pattern di redazione come test di regressione
- [Aport.io, Best AI Agent Guardrails 2026: Pre-Action Authorization Compared](https://aport.io/blog/best-ai-agent-guardrails-2026-pre-action-authorization-compared/) — cattura pre/post-strumento
- [Andrii Furmanets, AI Agents in 2026: Practical Architecture for Tools, Memory, Evals, Guardrails](https://andriifurmanets.com/blogs/ai-agents-2026-practical-architecture-tools-memory-evals-guardrails) — superfici di osservabilità
- Phase 14 · 23 — convenzioni OTel GenAI per il lato telemetria
- Phase 14 · 24 — piattaforme di osservabilità per agent (Langfuse, Phoenix, Opik)
- Phase 14 · 33 — la regola che richiede feedback prima di dichiarare il lavoro finito
- Phase 14 · 38 — il gate di verifica che legge il JSONL
