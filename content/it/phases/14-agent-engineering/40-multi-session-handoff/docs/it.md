# Handoff multi-sessione

> La sessione finirà. Il lavoro no. Il pacchetto di handoff è l'artefatto che trasforma "l'agent ha lavorato per un'ora" in "la sessione successiva è produttiva fin dal primo minuto". Costruiscilo di proposito, non come ripensamento.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 34 (Repo Memory), Phase 14 · 38 (Verification), Phase 14 · 39 (Reviewer)
**Time:** ~50 minutes

## Obiettivi di apprendimento

- Individuare i sette campi di cui ogni pacchetto di handoff ha bisogno.
- Generare un handoff dagli artefatti del workbench senza scrivere prosa a mano.
- Ridurre i grandi log di feedback a un riepilogo della dimensione di un handoff.
- Rendere deterministica la prima azione della sessione successiva.

## Il problema

La sessione finisce. L'agent dice "bene, abbiamo fatto progressi". Si apre la sessione successiva. Il nuovo agent chiede "dove eravamo rimasti?". La risposta del primo agent è andata perduta. Il nuovo agent riscopre, riesegue gli stessi comandi, rifà all'umano le stesse domande e brucia trenta minuti per recuperare gli ultimi trenta secondi della sessione precedente.

Il costo di un cattivo handoff si paga a ogni sessione per tutta la vita del task. La soluzione è un pacchetto generato automaticamente a fine sessione: cosa è cambiato, perché, cosa è stato provato, cosa è fallito, cosa resta, cosa fare per primo la volta successiva.

## Il concetto

```mermaid
flowchart LR
  State[agent_state.json] --> Generator[generate_handoff.py]
  Verdict[verification_report.json] --> Generator
  Review[review_report.json] --> Generator
  Feedback[feedback_record.jsonl] --> Generator
  Generator --> Handoff[handoff.md + handoff.json]
  Handoff --> Next[Next Session]
```

### Sette campi che ogni handoff contiene

| Campo | Domanda a cui risponde |
|-------|---------------------|
| `summary` | Un paragrafo su cosa è stato fatto |
| `changed_files` | Il diff a colpo d'occhio |
| `commands_run` | Cosa è stato effettivamente eseguito |
| `failed_attempts` | Cosa è stato provato e perché non ha funzionato |
| `open_risks` | Cosa potrebbe mordere la sessione successiva, con severità |
| `next_action` | Il primo passo concreto della sessione successiva |
| `verdict_pointer` | Percorso ai report di verifica + review |

Il campo `next_action` è quello portante. Un handoff con tutto tranne `next_action` è un report di stato, non un handoff.

### Gli handoff si generano, non si scrivono

Un handoff scritto a mano è un handoff che viene saltato in una giornata difficile. Il generatore legge gli artefatti del workbench ed emette il pacchetto. Il compito dell'agent è lasciare il workbench in uno stato che il generatore possa riassumere, non scrivere il riepilogo.

### Due forme: leggibile dall'umano e leggibile dalla macchina

`handoff.md` è ciò che legge l'umano. `handoff.json` è ciò che carica l'agent successivo. Entrambi derivano dagli stessi artefatti sorgente. Se divergono, vince il JSON.

### Riduzione del log di feedback

L'intero `feedback_record.jsonl` può contenere centinaia di voci. L'handoff porta solo le ultime K più ogni voce con exit diverso da zero. La sessione successiva carica il log completo se serve, ma il pacchetto resta piccolo.

### Lascia uno stato pulito

Un handoff descrive il lavoro. Uno stato pulito rende il lavoro riprendibile. Non sono la stessa cosa. Un `handoff.md` perfetto è inutile se la sessione successiva si apre su un diff applicato a metà, un file temporaneo dimenticato dall'agent, un branch vagante e test che vanno in errore prima ancora di partire. Il nuovo agent passa allora i primi dieci minuti a ripulire dopo il precedente invece di costruire, e il costo si compone a ogni sessione per tutta la vita del task.

Quindi la sessione non finisce quando la feature funziona. Finisce quando il workbench è in uno stato che il generatore può riassumere e di cui la sessione successiva può fidarsi. La pulizia è una fase a sé, eseguita prima dell'handoff, ed è un controllo, non un'abitudine, perché un'abitudine è la cosa che viene saltata in una giornata difficile.

| Controllo | Pulito significa | Sporco blocca perché |
|-------|-------------|----------------------|
| Working tree | Ogni modifica è committata o messa in stash esplicitamente con una nota | Un diff applicato a metà sembra lavoro intenzionale al nuovo agent |
| Artefatti temporanei | Nessun `*.tmp`, directory di appoggio, print di debug o blocchi commentati lasciati in giro | I file vaganti inquinano il diff e il modello mentale del nuovo agent |
| Test | Verdi, o rossi con il fallimento indicato in `open_risks` | Un test rosso silenzioso è una trappola in cui inciampa la sessione successiva |
| Feature board | Lo stato di `feature_list.json` riflette la realtà (Phase 14 · 36) | Una board obsoleta manda la sessione successiva su lavoro già fatto |
| Branch | Sul branch previsto, nessun HEAD detached, nessun branch orfano | Un branch sbagliato significa che il primo commit della sessione successiva finisce nel posto sbagliato |

La fase di pulizia emette un `clean_state.json` con i problemi bloccanti; una lista vuota è la precondizione che il generatore di handoff verifica prima di scrivere un pacchetto. Un handoff costruito su un tree sporco non è un handoff, è un disordine inoltrato. I due artefatti vanno in coppia: la pulizia prova che il workbench è sicuro da lasciare, l'handoff prova che la sessione successiva sa da dove partire.

```figure
wb-handoff-packet
```

## Costruiscilo

`code/main.py` implementa:

- Un loader che raccoglie stato, verdetto, review e feedback in un unico `WorkbenchSnapshot`.
- Una funzione `generate_handoff(snapshot) -> (markdown, payload)`.
- Un filtro che sceglie le ultime K voci di feedback più tutti gli exit diversi da zero.
- Un'esecuzione demo che scrive `handoff.md` e `handoff.json` accanto allo script.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: il corpo dell'handoff stampato, più entrambi i file su disco.

## Pattern di produzione sul campo

Codex CLI, Claude Code e OpenCode offrono ciascuno una diversa soluzione di compattazione; il pacchetto di handoff strutturato si appoggia su tutti e tre.

**Le strategie di compattazione variano; lo schema del pacchetto no.** Il POST /v1/responses/compact di Codex CLI è un blob AES opaco lato server (percorso veloce per i modelli OpenAI); il fallback è un "handoff summary" locale aggiunto come messaggio `_summary` con ruolo utente. Claude Code esegue una compattazione progressiva in cinque fasi al 95% del contesto. OpenCode nasconde i messaggi in base al timestamp più un riepilogo LLM con 5 intestazioni. Tre meccanismi diversi, stessa esigenza: serializzare ciò che sopravvive alla compressione in un artefatto portabile. Il pacchetto è quell'artefatto.

**L'handoff a sessione nuova non è compattazione.** La compattazione estende una sessione; l'handoff ne chiude una in modo pulito e ne avvia un'altra. L'impostazione di Hermes Issue #20372 (aprile 2026) è giusta: quando la compressione in loco comincia a degradare, l'agent dovrebbe scrivere un handoff compatto, terminare la sessione e riprendere in un contesto fresco. Il pacchetto è ciò che rende economica quella transizione. L'errore è continuare a comprimere finché la qualità collassa; la soluzione è prevedere un handoff pulito e anticipato.

**Un solo handoff attivo per branch e argomento.** Il coordinamento multi-agent si rompe più per handoff obsoleti che per cattivo output del modello. Includi sempre `branch`, `last_known_good_commit` e uno `status` tra `active | superseded | archived`. Gli handoff obsoleti vengono archiviati; solo quello attivo guida la sessione successiva. È la differenza tra handoff-come-appunti e handoff-come-stato.

**Concludi prima del 50-75% del contesto, non contro il muro.** Il playbook del pattern scritto a mano (CLAUDE.md + HANDOVER.md) riporta i risultati migliori quando la sessione termina al 50-75% del budget di contesto invece che al 95%. Il generatore del pacchetto gira pulito prima che gli artefatti della compressione inquinino lo stato sorgente. Costa poco da scrivere finché il contesto è intatto; costa caro quando il modello sta già perdendo il filo.

## Usalo

Pattern di produzione:

- **Hook di fine sessione.** Il runtime attiva il generatore quando l'utente chiude la chat. Il pacchetto finisce in `outputs/handoff/<session_id>/`.
- **Template di PR.** Il markdown del generatore è anche un corpo di PR. I reviewer lo leggono senza aprire altri cinque file.
- **Handoff tra agent diversi.** Costruisci con un prodotto (Claude Code), continua con un altro (Codex). Il pacchetto è la lingua franca.

Il pacchetto è piccolo, regolare ed economico da produrre. Il risparmio si compone a ogni sessione.

## Mettilo in produzione

`outputs/skill-handoff-generator.md` produce un generatore adattato ai percorsi degli artefatti di un progetto, un hook di fine sessione che lo esegue e uno schema `handoff.json` che l'agent successivo legge all'avvio.

## Esercizi

1. Aggiungi un campo `assumptions_to_validate` che fa emergere ogni assunzione registrata dal builder a cui il reviewer non ha dato un punteggio superiore a 1.
2. Riduci il riepilogo del feedback in modo diverso per le esecuzioni fallite rispetto a quelle riuscite. Difendi l'asimmetria.
3. Includi un elenco di "domande per l'umano". Qual è la soglia perché una domanda finisca nel pacchetto invece che in un messaggio di chat?
4. Rendi il generatore idempotente: eseguirlo due volte produce lo stesso pacchetto. Cosa deve essere stabile perché questo valga?
5. Aggiungi una sezione "prerequisiti della prossima sessione" che elenca esattamente gli artefatti che la sessione successiva deve caricare prima di agire.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Pacchetto di handoff | "Riepilogo di sessione" | Artefatto generato che porta i sette campi, sia in markdown sia in JSON |
| Next action | "Cosa fare per primo" | L'unico passo concreto con cui parte la sessione successiva |
| Riduzione del feedback | "Riepilogo del log" | Ultimi K record più ogni exit diverso da zero |
| Report di stato | "Cosa abbiamo fatto" | Un documento privo di `next_action`; utile, ma non un handoff |
| Verdict pointer | "Ricevuta" | Percorso ai report di verifica + review per la tracciabilità |

## Letture consigliate

- [Anthropic, Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- [OpenAI Agents SDK handoffs](https://openai.github.io/openai-agents-python/handoffs/)
- [Codex Blog, Codex CLI Context Compaction: Architecture, Configuration, Managing Long Sessions](https://codex.danielvaughan.com/2026/03/31/codex-cli-context-compaction-architecture/) — POST /v1/responses/compact e fallback locale
- [Justin3go, Shedding Heavy Memories: Context Compaction in Codex, Claude Code, OpenCode](https://justin3go.com/en/posts/2026/04/09-context-compaction-in-codex-claude-code-and-opencode) — confronto della compattazione tra tre vendor
- [JD Hodges, Claude Handoff Prompt: How to Keep Context Across Sessions (2026)](https://www.jdhodges.com/blog/ai-session-handoffs-keep-context-across-conversations/) — CLAUDE.md + HANDOVER.md, budget di contesto 50-75%
- [Mervin Praison, Managing Handoffs in Multi-Agent Coding Sessions: Fresh Context Without Losing Continuity](https://mer.vin/2026/04/managing-handoffs-in-multi-agent-coding-sessions-fresh-context-without-losing-continuity/) — impostazione da sistemi distribuiti
- [Hermes Issue #20372 — automatic fresh-session handoff when compression becomes risky](https://github.com/NousResearch/hermes-agent/issues/20372)
- [Hermes Issue #499 — Context Compaction Quality Overhaul](https://github.com/NousResearch/hermes-agent/issues/499) — prompt orientati all'handoff in Codex CLI
- [Microsoft Agent Framework, Compaction](https://learn.microsoft.com/en-us/agent-framework/agents/conversations/compaction)
- [OpenCode, Context Management and Compaction](https://deepwiki.com/sst/opencode/2.4-context-management-and-compaction)
- [LangChain, Context Engineering for Agents](https://www.langchain.com/blog/context-engineering-for-agents)
- Phase 14 · 34 — il file di stato che il generatore legge
- Phase 14 · 38 — il verdetto di verifica a cui punta il pacchetto
- Phase 14 · 39 — il report del reviewer incluso nel pacchetto
