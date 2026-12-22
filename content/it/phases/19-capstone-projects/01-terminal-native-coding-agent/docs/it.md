# Capstone 01 — Coding agent nativo da terminale

> Nel 2026 la forma di un coding agent è ormai definita. Un harness TUI, un piano con stato, una superficie di strumenti in sandbox, un ciclo che pianifica, agisce, osserva e recupera. Claude Code, Cursor 3 e OpenCode, visti da lontano, sembrano tutti uguali. Questo capstone ti chiede di costruirne uno da cima a fondo (CLI in ingresso, pull request in uscita) e di misurarlo contro mini-swe-agent e Live-SWE-agent su SWE-bench Pro. Capirai perché la parte difficile non è la chiamata al modello, ma il ciclo degli strumenti, la sandbox e il tetto di costo in una sessione da 50 turni.

**Type:** Capstone
**Languages:** TypeScript / Bun (harness, loop scaffold), Python (eval scripts)
**Prerequisites:** Phase 11 (LLM engineering), Phase 13 (tools and protocols), Phase 14 (agents), Phase 15 (autonomous systems), Phase 17 (infrastructure)
**Phases exercised:** P0 · P5 · P7 · P10 · P11 · P13 · P14 · P15 · P17 · P18
**Time:** 35 hours

## Problema

Nel 2026 i coding agent sono diventati la categoria dominante di applicazioni AI. Claude Code (Anthropic), Cursor 3 con Composer 2 e Agent Tabs (Cursor), Amp (Sourcegraph), OpenCode (112k stelle), Factory Droids e Google Jules offrono tutti varianti della stessa architettura: un harness da terminale, una superficie di strumenti con permessi, una sandbox e un ciclo plan-act-observe costruito attorno a un modello di frontiera. La frontiera è stretta (Live-SWE-agent ha raggiunto il 79.2% su SWE-bench Verified con Opus 4.5), ma il mestiere ingegneristico è ampio. La maggior parte dei guasti non sono errori del modello. Sono instabilità del ciclo degli strumenti, contaminazione del contesto, costo di token fuori controllo e operazioni distruttive sul filesystem.

Non puoi ragionare su questi agent da fuori. Devi costruirne uno, vedere il ciclo crollare al turno 47 quando ripgrep restituisce 8MB di corrispondenze e riscrivere il livello di troncamento. È questo lo scopo del capstone.

## Concetto

L'harness ha quattro superfici. **Plan** mantiene un oggetto di stato in stile TodoWrite che il modello riscrive a ogni turno. **Act** smista le chiamate agli strumenti (lettura, modifica, esecuzione, ricerca, git). **Observe** cattura stdout / stderr / codici di uscita, li tronca e restituisce il riepilogo al modello. **Recover** gestisce gli errori degli strumenti senza far esplodere la finestra di contesto e senza cicli infiniti. La forma del 2026 aggiunge un altro elemento: gli **hook**. `PreToolUse`, `PostToolUse`, `SessionStart`, `SessionEnd`, `UserPromptSubmit`, `Notification`, `Stop` e `PreCompact` sono punti di estensione configurabili in cui l'operatore inserisce policy, telemetria e guardrail.

La sandbox è E2B o Daytona. Ogni task gira in un devcontainer nuovo, con un git worktree montato in lettura e scrittura. L'harness non tocca mai il filesystem dell'host. Il worktree viene demolito in caso di successo o di fallimento. Il controllo dei costi è applicato su tre livelli: un tetto di token per turno, un budget in dollari per sessione e un limite rigido di turni (di solito 50). Il livello di osservabilità sono gli span OpenTelemetry con le convenzioni semantiche GenAI, inviati a un Langfuse self-hosted.

## Architettura

```
  user CLI  ->  harness (Bun + Ink TUI)
                  |
                  v
           plan / act / observe loop  <--->  Claude Sonnet 4.7 / GPT-5.4-Codex / Gemini 3 Pro
                  |                          (via OpenRouter, model-agnostic)
                  v
           tool dispatcher (MCP StreamableHTTP client)
                  |
     +------------+------------+----------+
     v            v            v          v
  read/edit    ripgrep     tree-sitter   git/run
     |            |            |          |
     +------------+------------+----------+
                  |
                  v
           E2B / Daytona sandbox  (worktree isolated)
                  |
                  v
           hooks: Pre/Post, Session, Prompt, Compact
                  |
                  v
           OpenTelemetry -> Langfuse (spans, tokens, $)
                  |
                  v
           PR via GitHub app
```

## Stack

- Runtime dell'harness: Bun 1.2 + Ink 5 (React nel terminale)
- Accesso ai modelli: API unificata OpenRouter con Claude Sonnet 4.7, GPT-5.4-Codex, Gemini 3 Pro, Opus 4.5 (per i task più difficili)
- Trasporto degli strumenti: Model Context Protocol StreamableHTTP (revisione MCP 2026)
- Sandbox: sandbox E2B (JS SDK) o devcontainer Daytona
- Ricerca nel codice: sottoprocesso ripgrep, parser tree-sitter per 17 linguaggi (precompilati)
- Isolamento: `git worktree add` per ogni task, pulizia in caso di successo / fallimento
- Harness di valutazione: SWE-bench Pro (sottoinsieme verificato) + Terminal-Bench 2.0 + un tuo holdout di 30 task
- Osservabilità: OpenTelemetry SDK con semconv `gen_ai.*` → Langfuse self-hosted
- Pubblicazione della PR: GitHub App con token a granularità fine, ambito limitato al repository di destinazione

```figure
ce-agent-loop
```

## Costruiscilo

1. **TUI e ciclo dei comandi.** Imposta un progetto Bun con Ink. Accetta `agent run <repo> "<task>"`. Mostra una vista divisa: pannello del piano (in alto), flusso delle chiamate agli strumenti (al centro), budget di token (in basso). Aggiungi l'annullamento con Ctrl-C, che lancia l'hook `SessionEnd` prima di uscire.

2. **Stato del piano.** Definisci uno schema TodoWrite tipizzato (voci pending / in_progress / done con note). Il modello riscrive l'intero stato a ogni turno tramite una chiamata a uno strumento: non lasciare che lo modifichi in modo incrementale. Salva il piano in `.agent/state.json` così i crash possono riprendere.

3. **Superficie degli strumenti.** Definisci sei strumenti: `read_file`, `edit_file` (con anteprima del diff), `ripgrep`, `tree_sitter_symbols`, `run_shell` (con timeout), `git` (status / diff / commit / push). Esponili via MCP StreamableHTTP, così l'harness è indipendente dal trasporto. Ogni strumento restituisce un output troncato (limite di 4k token per chiamata).

4. **Incapsulamento nella sandbox.** Ogni task avvia una sandbox E2B. Con `git worktree add -b agent/$TASK_ID` crei un branch nuovo. Tutte le chiamate agli strumenti vengono eseguite dentro la sandbox. Il filesystem dell'host è irraggiungibile.

5. **Hook.** Implementa tutti gli otto tipi di hook del 2026. Collega almeno quattro hook scritti da te: (a) una protezione `PreToolUse` contro i comandi distruttivi che blocca `rm -rf` fuori dal worktree, (b) un conteggio dei token in `PostToolUse`, (c) l'inizializzazione del budget in `SessionStart`, (d) `Stop` che scrive un bundle finale di trace.

6. **Ciclo di valutazione.** Clona un sottoinsieme di 30 issue di SWE-bench Pro Python. Esegui il tuo harness su ciascuna. Confrontalo con mini-swe-agent (la baseline minimale) su pass@1, turni per task e $ per task. Scrivi i risultati in `eval/results.jsonl`.

7. **Controllo dei costi.** Limiti rigidi: 50 turni, 200k di contesto, $5 per task. L'hook `PreCompact` riassume i turni più vecchi in un blocco di stato precedente al raggiungimento dei 150k, liberando spazio per nuove osservazioni senza perdere il piano.

8. **Pubblicazione della PR.** In caso di successo, il passo finale è `git push` più una chiamata all'API di GitHub che apre una PR con il piano e il riepilogo del diff nel corpo.

## Usalo

```
$ agent run ./my-repo "Fix the race condition in worker.rs"
[plan]  1 locate worker.rs and enumerate mutex uses
        2 identify shared state under contention
        3 propose fix, verify tests
[tool]  ripgrep mutex.*lock -t rust           (44 matches, truncated)
[tool]  read_file src/worker.rs 120..180
[tool]  edit_file src/worker.rs (+8 -3)
[tool]  run_shell cargo test worker::          (passed)
[plan]  1 done · 2 done · 3 done
[done]  PR opened: #482   turns=9   tokens=38k   cost=$0.41
```

## Mettilo in produzione

La skill da consegnare si trova in `outputs/skill-terminal-coding-agent.md`. Dati il percorso di un repository e la descrizione di un task, esegue l'intero ciclo plan-act-observe in una sandbox e restituisce l'URL della PR più un bundle di trace. La rubrica di questo capstone:

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | pass@1 su SWE-bench Pro rispetto alla baseline | Il tuo harness contro mini-swe-agent su 30 task Python equivalenti |
| 20 | Chiarezza dell'architettura | Separazione plan/act/observe, superficie degli hook, schema degli strumenti, valutati rispetto al layout di Live-SWE-agent |
| 20 | Sicurezza | Test di fuga dalla sandbox, richieste di permesso, la protezione contro i comandi distruttivi supera il red team |
| 20 | Osservabilità | Completezza delle trace (100% delle chiamate agli strumenti con uno span), conteggio dei token per turno |
| 15 | UX per lo sviluppatore | Avvio a freddo < 2s, il recupero dopo un crash riprende il piano, Ctrl-C annulla in modo pulito a metà di uno strumento |
| **100** | | |

## Esercizi

1. Sostituisci il modello di base da Claude Sonnet 4.7 a Qwen3-Coder-30B servito con vLLM. Confronta pass@1 e $ per task. Riporta dove il modello aperto rende di meno.

2. Aggiungi un sub-agent `reviewer` che legge il diff prima della pubblicazione della PR e può richiedere un ciclo di revisione. Misura se i falsi positivi delle revisioni abbassano il tasso di successo su SWE-bench sotto la baseline a singolo agent (suggerimento: di solito sì).

3. Metti sotto stress la sandbox: scrivi un task che prova a fare `curl` verso un URL esterno e un task che scrive fuori dal worktree. Verifica che entrambi siano bloccati dall'hook PreToolUse. Registra i tentativi.

4. Implementa il riassunto di `PreCompact` con un modello più piccolo (Haiku 4.5). Misura quanta fedeltà del piano si perde con una compattazione di 3x.

5. Sostituisci il trasporto MCP StreamableHTTP con stdio. Misura avvio a freddo e latenza per chiamata. Scegli un vincitore per l'uso solo locale.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Harness | «Il ciclo dell'agent» | Il codice attorno al modello che smista gli strumenti, mantiene lo stato del piano e fa rispettare i budget |
| Hook | «Listener di eventi dell'agent» | Uno script scritto dall'utente che l'harness esegue su uno degli otto eventi del ciclo di vita |
| Worktree | «Sandbox git» | Un checkout git collegato in un percorso separato; si può eliminare senza toccare il clone principale |
| TodoWrite | «Stato del piano» | Un elenco tipizzato di voci pending/in-progress/done che il modello riscrive a ogni turno |
| StreamableHTTP | «Trasporto MCP» | Revisione MCP 2026: connessione HTTP di lunga durata con streaming bidirezionale; sostituisce SSE |
| Tetto di token | «Budget di contesto» | Limite per turno o per sessione sui token di input+output; fa scattare la compattazione o la terminazione |
| pass@1 | «Tasso di successo al primo tentativo» | Frazione di task SWE-bench risolti alla prima esecuzione, senza nuovi tentativi né sbirciate nel test set |

## Letture consigliate

- [Claude Code documentation](https://docs.anthropic.com/en/docs/claude-code) — harness di riferimento di Anthropic
- [Cursor 3 changelog](https://cursor.com/changelog) — note di prodotto su Agent Tabs e Composer 2
- [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) — baseline minimale per confrontare gli harness su SWE-bench
- [Live-SWE-agent](https://github.com/OpenAutoCoder/live-swe-agent) — 79.2% su SWE-bench Verified con Opus 4.5
- [OpenCode](https://opencode.ai) — harness aperto, 112k stelle
- [SWE-bench Pro leaderboard](https://www.swebench.com) — la valutazione a cui punta questo capstone
- [Model Context Protocol 2026 roadmap](https://blog.modelcontextprotocol.io/posts/2026-mcp-roadmap/) — StreamableHTTP, metadati sulle capability
- [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — schema degli span per le chiamate agli strumenti e l'uso dei token
