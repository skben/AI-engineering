# Il workbench minimo per agent

> Il workbench utile più piccolo è fatto di tre file: un router di istruzioni alla radice, un file di stato e una task board. Tutto il resto si costruisce sopra. Se un repo non riesce a reggere questi tre file, nessun modello lo salverà.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 31 (Why Capable Models Still Fail)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Definire i tre file che formano il workbench minimo funzionante.
- Spiegare perché un router breve alla radice batte un lungo `AGENTS.md` monolitico.
- Costruire un file di stato che l'agent legge a ogni turno e scrive alla fine.
- Costruire una task board che regge il lavoro su più sessioni senza la cronologia della chat.

## Il problema

Molti team arrivano al workbench scrivendo un `AGENTS.md` di 3000 righe e dichiarando il lavoro finito. Il modello lo carica, ignora le parti che non riesce a riassumere e continua a fallire sulle stesse superfici di sempre.

Serve l'opposto. Un file radice minuscolo che manda l'agent verso file più profondi solo quando servono. Uno stato durevole che l'agent legge prima di agire e scrive dopo. Una task board che dice cosa è in corso, cosa è bloccato e cosa viene dopo.

Tre file. Ognuno con un compito. Ognuno abbastanza leggibile dalla macchina da evolversi più avanti in un sistema vero.

## Il concetto

```mermaid
flowchart LR
  Agent[Agent Loop] --> Router[AGENTS.md]
  Router --> State[agent_state.json]
  Router --> Board[task_board.json]
  State --> Agent
  Board --> Agent
```

### AGENTS.md è un router, non un manuale

Un buon `AGENTS.md` è breve. Indirizza l'agent verso:

- Il file di stato (dove sei).
- La task board (cosa resta da fare).
- Le regole di dettaglio (in `docs/agent-rules.md`).
- Il comando di verifica (come sapere che funziona).

Tutto ciò che è più lungo va in documenti più profondi, caricati solo quando servono. I manuali lunghi vengono ignorati. I router brevi vengono seguiti.

### agent_state.json è il sistema di riferimento

Lo stato contiene: l'id del task attivo, i file toccati, le assunzioni fatte, i blocchi e la prossima azione. L'agent lo legge a ogni turno. La sessione successiva lo legge invece di rieseguire la chat.

Lo stato vive in un file perché la cronologia della chat non è affidabile. Le sessioni muoiono. Le conversazioni vengono tagliate. Il file no.

### task_board.json è la coda

La task board contiene ogni task con stato `todo | in_progress | done | blocked`. È la coda da cui l'agent attinge quando lo stato è vuoto, ed è la coda che leggi tu quando vuoi sapere se l'agent è sulla strada giusta.

Un task sulla board ha un id, un obiettivo, un responsabile (`builder`, `reviewer` o `human`) e dei criteri di accettazione. La board è piccola di proposito: quando supera una schermata, hai un problema di pianificazione, non un problema di board.

### Tre file sono il minimo, non il massimo

Le lezioni successive aggiungono contratti di scope, runner di feedback, gate di verifica, checklist per il reviewer e pacchetti di passaggio di consegne. I tre file di questa lezione sono ciò che tutti loro presuppongono.

```figure
wb-three-files
```

## Costruiscilo

`code/main.py` scrive il workbench minimo in un repo vuoto e mostra un singolo turno dell'agent che:

1. Legge `agent_state.json`.
2. Prende il task successivo da `task_board.json` se lo stato è vuoto.
3. Tocca un singolo file dentro lo scope.
4. Riscrive lo stato aggiornato.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Lo script crea `workdir/` accanto a sé, scrive i tre file, esegue un turno e stampa il diff. Rieseguilo per vedere come il secondo turno riprende da dove si era fermato il primo.

## Usalo

Dentro i prodotti agent di produzione, gli stessi tre file compaiono con nomi diversi:

- **Claude Code:** `AGENTS.md` o `CLAUDE.md` per il router, archivi in stile `.claude/state.json` per lo stato, hook per la board.
- **Codex / Cursor:** regole del workspace per il router, memoria di sessione per lo stato, task in coda nella barra laterale della chat per la board.
- **Agent Python personalizzato:** gli stessi file che hai appena scritto.

I nomi cambiano. La forma no.

## Pattern di produzione sul campo

Il workbench minimo sopravvive al contatto con monorepo reali quando gli si sovrappongono tre pattern. Sono indipendenti: scegli quelli di cui il tuo repo ha davvero bisogno.

**`AGENTS.md` annidati con precedenza al più vicino.** OpenAI distribuisce 88 file `AGENTS.md` nel suo repo principale, uno per sottocomponente. Codex, Cursor, Claude Code e Copilot risalgono tutti dal file di lavoro verso la radice del repo e concatenano ogni `AGENTS.md` che trovano lungo la strada. I file nelle sottodirectory estendono il file radice. Codex aggiunge `AGENTS.override.md` per sostituire invece di estendere; il meccanismo di override è specifico di Codex, quindi evitalo nel lavoro cross-tool. La misurazione di Augment Code è quella che conta: i migliori file `AGENTS.md` danno un salto di qualità equivalente al passaggio da Haiku a Opus; i peggiori rendono l'output peggiore che senza alcun file.

**Anti-pattern da rifiutare, anche quando sembrano copertura.** Istruzioni in conflitto fanno scivolare in silenzio l'agent dalla modalità interattiva a quella greedy (ICLR 2026 AMBIG-SWE: tasso di risoluzione dal 48.8% al 28%); numera le priorità invece di impilarle in modo piatto. Regole di stile non verificabili ("segui la Google Python Style Guide") senza un comando che le faccia rispettare lasciano all'agent la libertà di inventarsi la conformità; abbina a ogni regola di stile l'esatto comando di lint. Aprire con lo stile invece che con i comandi seppellisce il percorso di verifica; prima i comandi, lo stile per ultimo. Scrivere per gli umani invece che per gli agent spreca budget di contesto; la concisione è un pregio.

**Symlink cross-tool.** Un unico file radice con dei symlink (`ln -s AGENTS.md CLAUDE.md`, `ln -s AGENTS.md .github/copilot-instructions.md`, `ln -s AGENTS.md .cursorrules`) mantiene ogni coding agent sulla stessa fonte di verità. `nx ai-setup` di Nx automatizza tutto questo su Claude Code, Cursor, Copilot, Gemini, Codex e OpenCode a partire da un'unica configurazione.

## Mettilo in produzione

`outputs/skill-minimal-workbench.md` genera il workbench a tre file per qualsiasi nuovo repo: un router `AGENTS.md` adattato al progetto, un `agent_state.json` con le chiavi giuste e un `task_board.json` popolato con il backlog attuale.

## Esercizi

1. Aggiungi un timestamp `last_run` a `agent_state.json`. Rifiuta di eseguire se il file ha più di 24 ore, a meno che un operatore confermi.
2. Aggiungi un campo `priority` alla task board e modifica il puller in modo che scelga sempre il `todo` con priorità più alta.
3. Migra `task_board.json` a JSON Lines, così ogni task è una riga e i diff nel controllo di versione restano puliti.
4. Scrivi un `lint_workbench.py` che fallisce se `AGENTS.md` supera le 80 righe o fa riferimento a un file che non esiste.
5. Decidi quale dei tre file farebbe più male perdere. Difendi la tua scelta.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Router | `AGENTS.md` | File radice breve che indirizza l'agent verso documenti e file più profondi |
| File di stato | "Gli appunti" | Registro leggibile dalla macchina di dove si trova l'agent, scritto a ogni turno |
| Task board | "Il backlog" | Coda JSON di lavoro con stato, responsabile e accettazione |
| Sistema di riferimento | "Fonte di verità" | Il file che il workbench considera autorevole quando la chat non c'è più |

## Letture consigliate

- [agents.md — the open spec](https://agents.md/) — adottato da Cursor, Codex, Claude Code, Copilot, Gemini, OpenCode
- [Augment Code, A good AGENTS.md is a model upgrade. A bad one is worse than no docs at all](https://www.augmentcode.com/blog/how-to-write-good-agents-dot-md-files) — salti di qualità misurati
- [Blake Crosley, AGENTS.md Patterns: What Actually Changes Agent Behavior](https://blakecrosley.com/blog/agents-md-patterns) — cosa funziona empiricamente e cosa no
- [Datadog Frontend, Steering AI Agents in Monorepos with AGENTS.md](https://dev.to/datadog-frontend-dev/steering-ai-agents-in-monorepos-with-agentsmd-13g0) — la precedenza annidata in pratica
- [Nx Blog, Teach Your AI Agent How to Work in a Monorepo](https://nx.dev/blog/nx-ai-agent-skills) — generazione da un'unica fonte su sei strumenti
- [The Prompt Shelf, AGENTS.md Best Practices: Structure, Scope, and Real Examples](https://thepromptshelf.dev/blog/agents-md-best-practices/) — un ordine delle sezioni che regge alla revisione
- [Anthropic, Claude Code subagents](https://code.claude.com/docs/en/sub-agents)
- Phase 14 · 31 — le modalità di fallimento che questo minimo assorbe
- Phase 14 · 34 — lo schema di stato durevole che questa lezione anticipa
