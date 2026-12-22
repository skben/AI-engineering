# Gate di verifica

> L'agent non può segnare da solo il proprio lavoro come completato. Un gate di verifica legge il contratto di scope, il log di feedback, il report delle regole e il diff, e risponde a una sola domanda: questo task è davvero completo? Se il gate dice di no, il task non è finito, qualunque cosa dica la chat.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 33 (Rules), Phase 14 · 36 (Scope), Phase 14 · 37 (Feedback)
**Time:** ~55 minutes

## Obiettivi di apprendimento

- Definire un gate di verifica come una funzione deterministica sugli artefatti del workbench.
- Combinare report delle regole, report di scope, record di feedback e diff in un unico verdetto.
- Emettere un `verification_report.json` che sia il reviewer agent sia la CI possono leggere.
- Rifiutare di far avanzare un task a fronte di qualsiasi fallimento di severità block, senza eccezioni.

## Il problema

Gli agent dichiarano successo troppo facilmente. Dominano tre forme di fallimento:

- "Sembra a posto." Il modello ha letto il proprio diff e ha deciso che fosse corretto.
- "I test sono passati." Detto con sicurezza. Nessuna traccia che il test sia stato davvero eseguito.
- "Accettazione soddisfatta." Criteri di accettazione interpretati in modo così lasco da significare "qualsiasi cosa somigli al finito".

La soluzione del workbench è un unico gate di verifica che legge gli artefatti che l'agent ha già prodotto e prende la decisione. Il gate è deterministico. Il gate è nel controllo di versione. Il gate è collegato alla CI. L'agent non può corromperlo.

## Il concetto

```mermaid
flowchart TD
  Diff[Diff] --> Gate[verify_agent.py]
  Scope[scope_report.json] --> Gate
  Rules[rule_report.json] --> Gate
  Feedback[feedback_record.jsonl] --> Gate
  Gate --> Verdict[verification_report.json]
  Verdict --> Pass{passed?}
  Pass -- yes --> Review[Reviewer Agent]
  Pass -- no --> Refuse[refuse done + surface to human]
```

### Cosa controlla il gate

| Controllo | Artefatto sorgente | Severità |
|-------|-----------------|----------|
| Tutti i comandi di accettazione sono stati eseguiti | `feedback_record.jsonl` | block |
| Tutti i comandi di accettazione sono usciti con zero | `feedback_record.jsonl` | block |
| Il controllo di scope non ha scritture vietate | `scope_report.json` | block |
| Il controllo di scope non ha scritture fuori scope | `scope_report.json` | block o warn |
| Tutte le regole di severità block passano | `rule_report.json` | block |
| Nessun exit code `null` nel feedback | `feedback_record.jsonl` | block |
| I file toccati corrispondono a `scope.allowed_files` | entrambi | warn |

Un finding `warn` annota il verdetto; un finding `block` impedisce `passed: true`.

### Deterministico, non probabilistico

Il gate deve produrre lo stesso verdetto per lo stesso insieme di artefatti ogni volta. Niente giudici LLM. I giudici LLM appartengono al lato reviewer (Phase 14 · 39), dove l'obiettivo è la valutazione qualitativa, non lo stato.

### Un report, un percorso

Il gate emette un `verification_report.json` per ogni chiusura di task, scritto in `outputs/verification/<task_id>.json`. La CI consuma lo stesso percorso. Più gate con percorsi diversi biforcano la fonte di verità.

### Rifiutare senza eccezioni

I finding di severità block non possono essere scavalcati dall'agent. Possono essere scavalcati solo da un umano, con un `override_reason` registrato e un id utente `overridden_by`. L'override è una modifica firmata, non una decisione dell'agent.

```figure
wb-gate-sequence
```

## Costruiscilo

`code/main.py` implementa:

- Un loader per ogni artefatto di input, tutti simulati in locale così la lezione è autosufficiente.
- Una funzione pura `verify(task_id, artifacts) -> VerdictReport`.
- Un printer che mostra i risultati per controllo e il pass/fail finale.
- Una demo con tre scenari di task: passaggio pulito, scope creep, accettazione mancante.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: tre report di verdetto, ciascuno salvato accanto allo script.

## Pattern di produzione sul campo

Cinque pattern elevano il gate da "un altro job di lint" a "il confine decisivo".

**Difesa in profondità, non un gate singolo.** Hook di pre-commit → status check di CI → hook di autorizzazione pre-strumento → gate pre-merge. Ogni livello è deterministico, così un fallimento in un livello viene intercettato dal successivo. Il playbook di marzo 2026 di microservices.io è esplicito: l'hook di pre-commit non è aggirabile perché, a differenza di una skill lato modello, non dipende dal fatto che l'agent segua le istruzioni. Il gate di verifica sta al livello CI / pre-merge.

**Difesa tramite controllo deterministico, giudice modello solo per le sfumature.** L'abbinamento Hybrid Norm di Anthropic del 2026: le ricompense verificabili (unit test, controlli di schema, exit code) rispondono a "il codice ha risolto il problema?", mentre le rubriche LLM rispondono a "il codice è leggibile, sicuro, nello stile giusto?". Il gate esegue la prima classe; il reviewer (Phase 14 · 39) esegue la seconda. Mescolarle fa collassare il segnale.

**Log di override firmato, non thread su Slack.** Ogni override emette una riga in `outputs/verification/overrides.jsonl` con: timestamp, codice del finding, motivo, utente firmatario, commit HEAD corrente. Il runtime rifiuta qualsiasi override privo di firma; la traccia di audit è tracciata in git. È la linea tra una politica di override e un teatro dell'override.

**La soglia di coverage come controllo di prima classe.** Un `coverage_report.json` alimenta un controllo `coverage_floor` (default 80%). Il gate fallisce se la coverage misurata scende sotto la soglia o sotto la soglia del merge precedente di più di 1 punto percentuale. Senza questo controllo, gli agent cancellano in silenzio i test che falliscono e i report di verifica restano verdi.

**La modalità `--strict` promuove i warn a block.** Per i branch di release, le PR che bloccano la spedizione o il triage post-incidente, `--strict` trasforma ogni avviso in un fallimento duro. Il flag è opt-in per branch; non è il default globale, perché strict su tutto corrode il flusso quotidiano.

## Usalo

Pattern di produzione:

- **Step di CI.** Un job `verify_agent` esegue il gate sugli artefatti finali dell'agent. La protezione del merge rifiuta senza `passed: true`.
- **Hook pre-handoff.** Il runtime dell'agent chiama il gate prima di generare il documento di handoff. Nessun verdetto verde, nessun handoff.
- **Triage manuale.** Gli operatori leggono il report quando un agent dichiara successo e un umano ne dubita.

Il gate è il confine decisivo nel flusso del workbench. Ogni altra superficie sta a monte di esso.

## Mettilo in produzione

`outputs/skill-verification-gate.md` collega il gate a un progetto specifico: quali comandi di accettazione lo alimentano, quali regole sono di severità block, quali scritture fuori scope sono tollerate, come viene conservato il log di audit degli override.

## Esercizi

1. Aggiungi un controllo `coverage_floor`: il comando di test deve produrre un report di coverage di almeno l'80%. Decidi quale artefatto porta la soglia.
2. Supporta una modalità `--strict` che promuove ogni `warn` a `block`. Documenta i casi in cui la modalità strict è il default giusto.
3. Fai in modo che il gate produca un riepilogo Markdown oltre al JSON. Difendi quali campi appartengono al riepilogo.
4. Aggiungi un controllo `time_since_last_human_touch`: qualsiasi file modificato entro 60 secondi da un tasto premuto da un umano è esente dai flag di fuori scope.
5. Esegui il gate su un vero diff di un agent del tuo prodotto. Quanti finding sono reali e quanti sono rumore? Dove deve crescere il gate?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Gate di verifica | "Il controllo che ferma le cose" | Funzione deterministica sugli artefatti del workbench che produce un verdetto pass/fail |
| Severità block | "Fallimento duro" | Un finding che impedisce `passed: true` e richiede un override firmato |
| Log degli override | "Perché l'abbiamo lasciato passare" | Voci firmate con motivo e id utente, sottoposte ad audit nella review |
| Comando di accettazione | "La prova" | Un comando shell il cui exit zero è ciò che significa `done` |
| Un solo percorso di report | "Fonte di verità" | `outputs/verification/<task_id>.json`, consumato sia dalla CI sia dagli umani |

## Letture consigliate

- [Anthropic, Harness design for long-running application development](https://www.anthropic.com/engineering/harness-design-long-running-apps)
- [OpenAI Agents SDK guardrails](https://openai.github.io/openai-agents-python/guardrails/)
- [microservices.io, GenAI dev platform: guardrails](https://microservices.io/post/architecture/2026/03/09/genai-development-platform-part-1-development-guardrails.html) — difesa in profondità tra pre-commit e CI
- [ICMD, The 2026 Playbook for Agentic AI Ops](https://icmd.app/article/the-2026-playbook-for-agentic-ai-ops-guardrails-costs-and-reliability-at-scale-1776661990431) — scala di approval gate (bozza → approvazione → automatico sotto soglia)
- [Type-Checked Compliance: Deterministic Guardrails (arXiv 2604.01483)](https://arxiv.org/pdf/2604.01483) — Lean 4 come limite superiore del gating deterministico
- [logi-cmd/agent-guardrails — merge gate spec](https://github.com/logi-cmd/agent-guardrails) — gate di scope + mutation testing
- [Guardrails AI x MLflow](https://guardrailsai.com/blog/guardrails-mlflow) — validatori deterministici come scorer di CI
- Phase 14 · 27 — difese contro la prompt injection (la controparte avversariale del gate)
- Phase 14 · 36 — il contratto di scope che questo gate fa rispettare
- Phase 14 · 37 — il log di feedback che questo gate valuta
- Phase 14 · 39 — il reviewer agent a cui il gate passa il testimone
