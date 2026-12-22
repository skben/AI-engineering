# Contratti di scope e confini dei task

> Il modello non sa dove finisce il lavoro. Un contratto di scope è un file per task che dice dove il lavoro inizia, dove finisce e come tornare indietro se sconfina. Il contratto trasforma "resta nello scope" da desiderio a controllo.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 32 (Minimal Workbench), Phase 14 · 33 (Rules as Constraints)
**Time:** ~50 minutes

## Obiettivi di apprendimento

- Scrivere un contratto di scope che l'agent legge all'inizio del task e che un verificatore legge alla fine.
- Specificare file consentiti, file vietati, criteri di accettazione, piano di rollback e confini di approvazione.
- Implementare uno scope checker che confronta un diff con il contratto e segnala le violazioni.
- Rendere lo scope creep visibile, automatico e revisionabile.

## Il problema

Gli agent sconfinano. Il task è "correggi il bug del login". Il diff tocca la route di login, l'helper delle email, il driver del database, il README e lo script di release. Ogni modifica aveva un motivo plausibile sul momento. Insieme sono una modifica diversa da quella che era stata rivista.

Lo scope creep è la modalità di fallimento meno monitorata nel lavoro con gli agent, perché l'agent racconta ogni passo in buona fede. La soluzione non è un prompt più severo. La soluzione è un contratto su disco che dice cosa era stato promesso e un controllo che confronta il risultato con la promessa.

## Il concetto

```mermaid
flowchart LR
  Task[Task] --> Contract[scope_contract.json]
  Contract --> Agent[Agent Loop]
  Agent --> Diff[final diff]
  Diff --> Checker[scope_checker.py]
  Contract --> Checker
  Checker --> Verdict{in scope?}
  Verdict -- yes --> Verify[Verification Gate]
  Verdict -- no --> Block[block + open question]
```

### Cosa contiene un contratto di scope

| Campo | Scopo |
|-------|---------|
| `task_id` | Collega al task sulla board |
| `goal` | Una frase che il reviewer può verificare |
| `allowed_files` | Glob che l'agent può scrivere |
| `forbidden_files` | Glob che l'agent non deve toccare nemmeno per sbaglio |
| `acceptance_criteria` | Comandi di test o righe di asserzione che provano il completamento |
| `rollback_plan` | Un paragrafo che l'operatore può eseguire se serve fermarsi |
| `approvals_required` | Azioni fuori scope che richiedono l'approvazione esplicita di un umano |

Un contratto senza `forbidden_files` è incompleto. Lo spazio negativo è metà del contratto.

### Glob, non percorsi grezzi

I repo reali spostano i file. Ancora i contratti ai glob (`app/**/*.py`, `tests/test_signup*.py`), così un refactor tra una sessione e l'altra non invalida il contratto.

### Il rollback fa parte dello scope

Elencare come tornare indietro costringe chi scrive il contratto a pensare a cosa potrebbe andare storto. Un contratto da cui non si può fare rollback è un contratto che non dovrebbe essere approvato.

### Il controllo dello scope è un controllo del diff

L'agent scrive un diff. Il checker legge il diff, i glob consentiti, i glob vietati e l'elenco degli eventuali comandi di accettazione eseguiti. Ogni violazione è un finding etichettato che il gate di verifica può rifiutare.

### Due altitudini di scope: la lista delle feature e il contratto del task

Il contratto di scope delimita un task. Non delimita il progetto. Un agent può restare perfettamente dentro un contratto per la correzione del login e comunque, al turno successivo, decidere che al progetto serve anche una pagina delle impostazioni, un toggle per la dark mode e una riscrittura del router. Al contratto non è mai stato chiesto quale lavoro fosse nello scope del progetto, ma solo quali file fossero nello scope del task.

Quella seconda altitudine richiede una primitiva propria: un `feature_list.json` che l'agent legge all'avvio della sessione. È il backlog del progetto come file ordinato e leggibile dalla macchina. L'agent sceglie esattamente una feature con `status` uguale a `todo`, scrive il suo `id` nel contratto di scope attivo e gli è vietato iniziare una seconda feature nella stessa sessione. "Una feature alla volta" smette di essere una riga nel prompt che l'agent può razionalizzare e diventa un valore che legge dal disco e un controllo che il gate fa rispettare.

```json
{
  "project": "knowledge-base",
  "active": "import-pdf",
  "features": [
    { "id": "import-pdf",   "status": "in_progress", "goal": "import a PDF into the library",        "done_when": "pytest tests/test_import.py && a sample PDF appears in the library view" },
    { "id": "full-text-search", "status": "todo",     "goal": "search document text and rank hits",   "done_when": "query returns ranked results with snippets" },
    { "id": "cite-answers", "status": "todo",         "goal": "answers carry source citations",        "done_when": "every answer renders at least one clickable citation" }
  ]
}
```

| Campo | Scopo |
|-------|---------|
| `active` | L'unica feature che la sessione corrente può toccare; vuoto significa sceglierne una e impostarla |
| `features[].id` | Slug stabile a cui punta il `task_id` del contratto di scope |
| `features[].status` | `todo`, `in_progress`, `done`, `blocked`; una sola `in_progress` alla volta |
| `features[].goal` | Una frase che il reviewer può verificare |
| `features[].done_when` | La riga di accettazione che fa passare `in_progress` a `done` |

Due regole rendono la lista portante invece che decorativa. Primo, l'invariante "al massimo una `in_progress`" è essa stessa un controllo di avvio (Phase 14 · 33): se la lista ne mostra due, la sessione rifiuta di partire finché un umano non risolve. Secondo, la lista delle feature è un file, non un messaggio di chat, perché la chat esce dal contesto scorrendo mentre il file persiste tra sessioni e tra agent. L'handoff (Phase 14 · 40) riscrive lo stato della feature completata a `done`, così la sessione successiva si apre su una board accurata invece di ricavare di nuovo cosa resta.

Il contratto e la lista si compongono per privilegio minimo, con lo stesso merge descritto più avanti: gli `allowed_files` del contratto del task devono stare dentro ciò che la feature attiva tocca, mai fuori.

```figure
wb-scope-bounce
```

## Costruiscilo

`code/main.py` implementa:

- Lo schema di `scope_contract.json` (sottoinsieme di JSON Schema, array di glob).
- Un parser di diff che trasforma un elenco di file toccati più un elenco di comandi eseguiti in un `RunSummary`.
- Uno `scope_check` che restituisce `(violations, in_scope, off_scope)` rispetto al contratto.
- Due esecuzioni demo: una che resta nello scope, una che sconfina. Il checker segnala lo sconfinamento con il file esatto e il motivo.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: il contratto, le due esecuzioni, i verdetti per esecuzione e uno `scope_report.json` salvato.

## Pattern di produzione sul campo

Un professionista che pratica lo "specsmaxxing" (contratti di scope in YAML prima di invocare l'agent) riporta che il tasso di rabbit-hole è sceso dal 52% al 21% in tre settimane senza cambiare l'agent. Ha fatto il lavoro il contratto, non il modello. Tre pattern rendono il guadagno duraturo.

**Budget di violazioni, non fallimenti binari.** `agent-guardrails` (il merge gate open source usato da Claude Code, Cursor, Windsurf e Codex via MCP) include un `violationBudget` per task: gli scivolamenti di scope minori entro il budget vengono segnalati come avvisi; solo quando il budget è superato il merge gate rifiuta. Abbinalo a `violationSeverity: "error" | "warning"`. Il budget è la differenza tra un gate che viene distribuito e un gate che viene disattivato dal team che lo detestava.

**Asimmetria di severità per famiglia di percorsi.** Le scritture fuori scope in `docs/**` di solito sono `warn`; le scritture fuori scope in `scripts/**`, `migrations/**`, `config/prod/**` sono sempre `block`. Questa asimmetria deve vivere nel contratto, non nel runtime, perché è specifica del progetto e cambia per task.

**Budget di tempo e di rete accanto ai budget sui file.** Un campo `time_budget_minutes` limita il tempo reale; il runtime rifiuta di proseguire oltre senza una nuova approvazione. Una allowlist `network_egress` sugli hostname impedisce all'agent di chiamare in silenzio un'API esterna che non faceva parte del task. Anche queste sono dimensioni di scope; i glob sui file sono necessari, non sufficienti.

**Semantica di merge tra più contratti (privilegio minimo).** Quando si applicano due contratti di scope (es. un contratto a livello di progetto più uno specifico del task), il merge è: **intersezione** di `allowed_files` (entrambi i contratti devono permettere il percorso), **unione** di `forbidden_files` (uno qualsiasi può vietare), `time_budget_minutes` è il più restrittivo (min), `approvals_required` si accumula. `network_egress` è `None` per nessun controllo, `[]` per negare tutto, `[...]` come allowlist; nel merge, `None` cede all'altro lato, due liste si intersecano e il deny-all resta deny-all. Scrivilo nello schema del contratto, così il merge è meccanico e revisionabile.

## Usalo

Pattern di produzione:

- **Slash command di Claude Code.** Un comando `/scope` scrive il contratto e lo fissa come contesto di sessione. I subagent leggono il contratto prima di agire.
- **PR di GitHub.** Pubblica il contratto come file JSON nel corpo della PR o come artefatto nel repo. La CI esegue lo scope checker sul diff del merge.
- **Interrupt di LangGraph.** Una violazione di scope fa scattare un interrupt; l'handler chiede all'umano se il contratto deve crescere o se l'agent deve fare un passo indietro.

Il contratto viaggia con il task. Quando il task si chiude, il contratto viene archiviato in `outputs/scope/closed/`.

## Mettilo in produzione

`outputs/skill-scope-contract.md` genera un contratto di scope a partire dalla descrizione di un task e un checker consapevole dei glob che gira in CI su ogni diff dell'agent.

## Esercizi

1. Aggiungi un campo `network_egress` che elenca gli host esterni consentiti. Rifiuta le esecuzioni che toccano altri host.
2. Estendi il checker in modo che fallisca in modo morbido su `docs/**` e in modo duro su `scripts/**`. Giustifica l'asimmetria.
3. Fai in modo che il contratto ricavi `allowed_files` da un campo `goal` usando un insieme di regole statico (senza LLM). Cosa va storto al primo caso limite?
4. Aggiungi un `time_budget_minutes` e rifiuta di proseguire quando il tempo reale lo supera.
5. Esegui due contratti sullo stesso diff. Qual è la semantica di merge corretta quando si applicano entrambi?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Contratto di scope | "Il brief del task" | JSON per task che elenca file consentiti/vietati, accettazione, rollback |
| Scope creep | "Ha toccato anche..." | File fuori dal contratto modificati nello stesso task |
| Piano di rollback | "Possiamo fare revert" | Il runbook di un paragrafo per l'operatore per fermarsi |
| Confine di approvazione | "Serve l'ok" | Un'azione elencata nel contratto come bisognosa di approvazione esplicita da parte di un umano |
| Controllo del diff | "Audit dei percorsi" | Confronto tra i file toccati e i glob del contratto |

## Letture consigliate

- [LangGraph human-in-the-loop interrupts](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/)
- [OpenAI Agents SDK tool approval policies](https://platform.openai.com/docs/guides/agents-sdk)
- [logi-cmd/agent-guardrails — merge gates and scope validation](https://github.com/logi-cmd/agent-guardrails) — budget di violazioni, livelli di severità
- [Dev|Journal, Preventing AI Agent Configuration Drift with Agent Contract Testing](https://earezki.com/ai-news/2026-05-05-i-built-a-tiny-ci-tool-to-keep-ai-agent-configs-from-drifting-in-my-repo/) — modalità `--strict` senza dipendenze esterne
- [Agentic Coding Is Not a Trap (production logs)](https://dev.to/jtorchia/agentic-coding-is-not-a-trap-i-answered-the-viral-hn-post-with-my-own-production-logs-33d9) — le prove dello specsmaxxing: 52% → 21%
- [OpenCode permission globs](https://opencode.ai/docs/agents/) — scope granulare per singolo permesso
- [Knostic, AI Coding Agent Security: Threat Models and Protection Strategies](https://www.knostic.ai/blog/ai-coding-agent-security) — lo scope come parte del privilegio minimo
- [Augment Code, AI Spec Template](https://www.augmentcode.com/guides/ai-spec-template) — sistema di confini a tre livelli (must/ask/never)
- Phase 14 · 27 — difese contro la prompt injection che si abbinano ai lock di scope
- Phase 14 · 33 — l'insieme di regole che questo contratto specializza per task
- Phase 14 · 38 — il gate di verifica in cui il checker riporta
