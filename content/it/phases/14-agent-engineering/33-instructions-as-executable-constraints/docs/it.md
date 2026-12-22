# Le istruzioni dell'agent come vincoli eseguibili

> Le istruzioni scritte come prosa sono desideri. Le istruzioni scritte come vincoli sono test. Il workbench trasforma ogni regola in qualcosa che un agent può verificare a runtime e che un reviewer può controllare a posteriori.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 32 (Minimal Workbench)
**Time:** ~50 minutes

## Obiettivi di apprendimento

- Separare la prosa di instradamento dalle regole operative.
- Esprimere regole di avvio, azioni vietate, definizione di completamento, gestione dell'incertezza e confini di approvazione come vincoli verificabili dalla macchina.
- Implementare un rule checker che valuta un'esecuzione rispetto all'insieme di regole.
- Rendere l'insieme di regole adatto ai diff, così la revisione vede cosa è cambiato.

## Il problema

Un tipico `AGENTS.md` si legge come una documentazione di onboarding. Dice all'agent di "fare attenzione", di "testare a fondo" e di "chiedere se non è sicuro". Tre giorni dopo, l'agent consegna una modifica senza test, scrive in una directory vietata e non chiede mai nulla, perché non ha mai saputo dove fosse il limite.

Le istruzioni sono potenti quando sono operative e deboli quando sono aspirazionali. La soluzione è scrivere regole che il workbench sappia interpretare e che il reviewer possa valutare.

## Il concetto

Le regole stanno in `docs/agent-rules.md`, lontano dal breve router radice. Ogni regola ha un nome, una categoria e un controllo.

```mermaid
flowchart LR
  Router[AGENTS.md] --> Rules[docs/agent-rules.md]
  Rules --> Checker[rule_checker.py]
  Checker --> Report[rule_report.json]
  Report --> Reviewer[Reviewer]
```

### Cinque categorie che coprono la maggior parte delle regole

| Categoria | Domanda a cui risponde la regola | Esempio |
|----------|---------------------------|---------|
| Avvio | Cosa deve essere vero prima di iniziare il lavoro? | "il file di stato esiste ed è recente" |
| Vietato | Cosa non deve mai succedere? | "non modificare `scripts/release.sh`" |
| Definizione di completamento | Cosa prova che il task è completo? | "pytest termina con 0 e la riga di accettazione passa" |
| Incertezza | Cosa fa l'agent quando non è sicuro? | "apri una nota di domanda invece di tirare a indovinare" |
| Approvazione | Cosa richiede l'approvazione di un umano? | "qualsiasi nuova dipendenza, qualsiasi scrittura in produzione" |

Una regola che non rientra in nessuna di queste cinque di solito vuole essere due regole. Forza la divisione.

### Le regole sono leggibili dalla macchina

Ogni regola ha uno slug, una categoria, una descrizione di una riga e un campo `check` che indica una funzione in `rule_checker.py`. Aggiungere una regola significa aggiungere un controllo: il checker cresce insieme al workbench.

### Le regole sono adatte ai diff

Le regole vivono una per titolo in un unico file markdown. Le rinominazioni sono visibili nei diff. Le nuove regole stanno in cima alla propria categoria. Le regole obsolete vengono cancellate, non commentate, perché il workbench è la fonte di verità, non il registro di chat di come si sentiva il team lo scorso trimestre.

### Regole contro guardrail dei framework

I guardrail dei framework (guardrail dell'OpenAI Agents SDK, interrupt di LangGraph) fanno rispettare le regole a livello di runtime. L'insieme di regole di questa lezione è il contratto leggibile e revisionabile che quei guardrail implementano. Servono entrambi: il runtime intercetta le violazioni durante un turno, l'insieme di regole dimostra che il runtime fa la cosa giusta.

### Divulgazione progressiva: una mappa, non un'enciclopedia

`AGENTS.md` continua a crescere perché ogni incidente aggiunge una regola e nessun incidente ne toglie una. Dopo un anno il file è lungo duemila righe e l'agent legge la prima schermata, esaurisce il budget di attenzione e agisce su una frazione di ciò che gli è stato detto. Un file di istruzioni gigante fallisce per lo stesso motivo per cui fallisce un documento di onboarding di quaranta pagine: chi legge lo scorre una volta e non torna mai sulla parte che contava.

La soluzione non è un file più corto. È un file a strati. Il router radice resta abbastanza piccolo da essere letto a ogni sessione e contiene solo puntatori. La profondità sta in file per argomento che l'agent carica solo quando il task li tocca. Dai all'agent una mappa, non l'intera enciclopedia, e lascia che arrivi da solo alla pagina che gli serve.

```
AGENTS.md                  # router, < 50 lines: what this repo is, where to look, the 5 hard rules
docs/
  agent-rules.md           # the full rule set (this lesson)
  architecture.md          # loaded when the task touches module boundaries
  testing.md               # loaded when the task writes or runs tests
  deploy.md                # loaded only for release work, gated behind an approval rule
feature_list.json          # the backlog (Phase 14 · 36)
```

| Livello | Si trova in | Si legge quando | Budget di dimensione |
|------|----------|-----------|-------------|
| Router | `AGENTS.md` | A ogni sessione, sempre | Sotto le ~50 righe |
| Regole | `docs/agent-rules.md` | A ogni sessione, all'avvio | Una schermata per categoria |
| Documenti per argomento | `docs/<topic>.md` | Solo quando il task tocca quell'argomento | Profondi quanto serve |

Due test mantengono onesta la stratificazione. Il test di raggiungibilità: un agent deve raggiungere qualsiasi regola in al massimo due salti dal router, quindi il router deve linkare ogni documento per argomento tramite percorso, non descriverlo in prosa. Il test di freschezza: il router è abbastanza corto da essere riletto da un reviewer a ogni PR, ed è l'unica cosa che gli impedisce di ricrescere in silenzio fino a diventare l'enciclopedia che ha sostituito. Un puntatore che non si risolve più è un fallimento peggiore di una regola mancante, quindi un link rotto nel router è esso stesso una violazione del controllo di avvio.

```figure
wb-rule-checkoff
```

## Costruiscilo

`code/main.py` include:

- Un parser di `agent-rules.md` che carica le regole in una dataclass.
- Funzioni di controllo in stile `rule_checker.py`, una per ogni riferimento `check`.
- Un'esecuzione demo dell'agent che viola due regole e un passaggio di controllo che le intercetta.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: l'insieme di regole analizzato, la traccia dell'esecuzione, esito pass/fail per ogni regola e un `rule_report.json` salvato accanto allo script.

## Pattern di produzione sul campo

Tre pattern distinguono un insieme di regole che dura un trimestre da uno che decade in una settimana.

**Tag di severità al momento della scrittura.** Ogni regola ha una `severity`: `block`, `warn` o `info`. Il checker riporta tutte e tre; il runtime rifiuta solo su `block`. Molti team sovrastimano la severità all'inizio e poi la indeboliscono in silenzio sotto la pressione delle scadenze; assegnarla al momento della scrittura costringe a calibrarla subito. Abbinala al gate di verifica (Phase 14 · 38), che registra ogni override di una regola `block` in un log di audit `overrides.jsonl`.

**La scadenza delle regole come meccanismo di costrizione.** Ogni regola ha una data `expires_at` (di default 90 giorni dalla scrittura). Il checker emette un avviso quando una regola non scaduta non ha avuto alcuna violazione per 60 giorni consecutivi; la revisione trimestrale successiva giustifica il mantenerla, la indebolisce a `info` oppure la cancella. I dati di AI Code Review in produzione di Cloudflare (aprile 2026, 131,246 esecuzioni di review su 5,169 repo in 30 giorni) hanno mostrato che gli insiemi di regole con scadenza esplicita restavano sotto le 30 regole per repo; quelli senza crescevano oltre 80, con la maggior parte delle regole che non scattava mai.

**Markdown come sorgente, JSON come cache.** `agent-rules.md` è il file scritto a mano; `agent-rules.lock.json` è una cache che il checker legge nel percorso critico. Il lock viene rigenerato da un hook di pre-commit. I diff markdown sono revisionabili; il parsing del markdown resta fuori da ogni turno, perché il checker carica solo il piccolo JSON precostruito. Stessa forma di `package.json` / `package-lock.json` e di `Cargo.toml` / `Cargo.lock`.

## Usalo

In produzione:

- Claude Code, Codex e Cursor leggono le regole all'avvio della sessione e le citano quando rifiutano un'azione. Il checker le riesegue in CI per intercettare derive silenziose.
- I guardrail dell'OpenAI Agents SDK registrano gli stessi controlli come guardrail di input e di output. Il markdown è la superficie documentale; l'SDK è la superficie di runtime.
- Gli interrupt di LangGraph scattano quando un nodo in esecuzione viola una regola. L'handler dell'interrupt legge la regola, chiede all'umano e riprende.

L'insieme di regole è portabile su tutti e tre perché è solo markdown più nomi di funzioni.

## Mettilo in produzione

`outputs/skill-rule-set-builder.md` intervista il responsabile di un progetto, classifica le sue istruzioni in prosa esistenti nelle cinque categorie ed emette un `agent-rules.md` versionato più uno stub del checker.

## Esercizi

1. Aggiungi una sesta categoria se il tuo prodotto ne ha davvero bisogno. Difendi il motivo per cui non si riduce a una delle cinque.
2. Estendi il checker in modo che una regola possa avere una severità (`block`, `warn`, `info`) e il report aggreghi di conseguenza.
3. Collega il checker alla CI: fai fallire la build se una regola con severità block fallisce nell'ultima esecuzione dell'agent.
4. Aggiungi un campo "expiry" per ogni regola. Dopo 90 giorni senza un controllo fallito, la regola va rivista.
5. Trova un vero `AGENTS.md` e riscrivilo come regole nelle cinque categorie. Quante delle sue righe erano operative? Quante erano aspirazionali?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Regola operativa | "Un'istruzione vera" | Una regola che il workbench può verificare a runtime |
| Regola aspirazionale | "Fai attenzione" | Una regola senza controllo; da cancellare o da potenziare |
| Definizione di completamento | "Accettazione" | Una prova oggettiva, basata su file, che il task è completo |
| Severità block | "Regola ferrea" | La violazione ferma l'esecuzione; non si può silenziare senza un operatore |
| Scadenza della regola | "Pulizia delle regole obsolete" | Una regola senza fallimenti in N giorni è candidata al ritiro |

## Letture consigliate

- [OpenAI Agents SDK guardrails](https://openai.github.io/openai-agents-python/guardrails/)
- [LangGraph interrupts](https://langchain-ai.github.io/langgraph/how-tos/human_in_the_loop/breakpoints/)
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)
- [Rick Hightower, Agent RuleZ: A Deterministic Policy Engine](https://medium.com/@richardhightower/agent-rulez-a-deterministic-policy-engine-for-ai-coding-agents-9489e0561edf) — severità block/warn/info in produzione
- [Cloudflare, Orchestrating AI Code Review at Scale](https://blog.cloudflare.com/ai-code-review/) — 131k esecuzioni di review, lezioni sulla composizione delle regole
- [microservices.io, GenAI development platform — part 1: guardrails](https://microservices.io/post/architecture/2026/03/09/genai-development-platform-part-1-development-guardrails.html) — difesa in profondità tra regole e CI
- [Type-Checked Compliance: Deterministic Guardrails (arXiv 2604.01483)](https://arxiv.org/pdf/2604.01483) — Lean 4 come limite superiore del regola-come-controllo
- [logi-cmd/agent-guardrails](https://github.com/logi-cmd/agent-guardrails) — implementazione di merge gate: scope, mutation testing, budget di violazioni
- Phase 14 · 32 — il workbench minimo in cui si inserisce questo insieme di regole
- Phase 14 · 38 — il gate di verifica che consuma il report delle regole
- Phase 14 · 39 — il reviewer agent che valuta la conformità alle regole
