# Capstone 16 — Agent autonomo da issue GitHub a PR

> Etichetta una issue, ottieni una PR: è la forma di prodotto del 2026 per i coding agent autonomi. Esegui un agent in una sandbox cloud, verifica che i test passino e pubblica una PR pronta per la revisione, con la motivazione. AWS Remote SWE Agents, Cursor Background Agents, OpenAI Codex cloud e Google Jules la offrono tutti. Le parti difficili sono riprodurre in automatico l'ambiente di build del repository, impedire la fuga di credenziali, far rispettare budget per repository e fare in modo che l'agent non possa fare force-push. Questo capstone costruisce la versione self-hosted e la confronta con le alternative hosted per costo e tasso di successo.

**Type:** Capstone
**Languages:** Python (agent), TypeScript (GitHub App, agent scaffold), YAML (Actions)
**Prerequisites:** Phase 11 (LLM engineering), Phase 13 (tools), Phase 14 (agents), Phase 15 (autonomous), Phase 17 (infrastructure)
**Phases exercised:** P11 · P13 · P14 · P15 · P17
**Time:** 30 hours

## Problema

L'agent di coding asincrono nel cloud è una categoria di prodotto separata dai coding agent interattivi (capstone 01). La UX è un'etichetta su GitHub. Etichetti una issue con `@agent fix this`, un worker parte in una sandbox cloud, clona il repository, esegue i test, modifica i file, verifica e apre una PR con la motivazione dell'agent nel corpo. Nessun ciclo interattivo, nessun terminale. AWS Remote SWE Agents, Cursor Background Agents, OpenAI Codex cloud, Google Jules e Factory Droids convergono tutti su questo modello.

Le sfide ingegneristiche sono concrete: riproduzione dell'ambiente (l'agent deve costruire il repository da zero senza un'immagine di sviluppo in cache), test instabili (da rieseguire o isolare), perimetro delle credenziali (una GitHub App con permessi minimi a granularità fine), applicazione di un budget per repository al giorno e policy di divieto di force-push. Il capstone misura tasso di successo, costo e sicurezza rispetto alle alternative hosted.

## Concetto

Il trigger è un webhook di GitHub (etichetta su una issue o commento su una PR). Un dispatcher mette il lavoro in coda su ECS Fargate o Lambda. Il worker scarica il repository in una sandbox Daytona o E2B con un Dockerfile generico dedotto dal repository (linguaggio, framework). L'agent esegue un ciclo mini-swe-agent o SWE-agent v2 con Claude Opus 4.7 o GPT-5.4-Codex. Itera: legge il codice, propone una correzione, applica la patch, esegue i test.

La verifica è il passaggio che fa da cancello. La CI completa deve passare nella sandbox prima che si apra la PR. Si calcola il delta di copertura; se è negativo oltre una soglia, la PR si apre ma viene etichettata `needs-review`. L'agent pubblica la motivazione come descrizione della PR, più un thread `@agent` che il revisore può usare per chiedere seguiti.

La sicurezza è delimitata attraverso due superfici diverse di GitHub: la App fornisce un installation token di breve durata con `workflows: read` e ambiti ristretti su contenuti del repository e PR; la branch protection (non i permessi della App) impone «niente scritture dirette su `main`» e «niente force-push», e la App non viene mai aggiunta alla lista di bypass. L'accesso in sola lettura limitato per percorso a `.github/workflows` non è una primitiva reale delle GitHub App, quindi la allow-list dell'agent sulle modifiche ai file deve imporlo nel worker. I tetti di budget per repository al giorno sono imposti nel dispatcher (per esempio, al massimo 5 PR per repository al giorno, $20 per PR).

## Architettura

```
GitHub issue labeled `@agent fix` or PR comment
            |
            v
    GitHub App webhook -> AWS Lambda dispatcher
            |
            v
    ECS Fargate task (or GitHub Actions self-hosted runner)
       - pull repo
       - infer Dockerfile (language, package manager)
       - Daytona / E2B sandbox with target runtime
       - clone -> git worktree -> agent branch
            |
            v
    mini-swe-agent / SWE-agent v2 loop
       Claude Opus 4.7 or GPT-5.4-Codex
       tools: ripgrep, tree-sitter, read/edit, run_tests, git
            |
            v
    verify CI passes in-sandbox + coverage delta check
            |
            v (verified)
    git push + open PR via GitHub App
       PR body = rationale + diff summary + trace URL
       label: needs-review
            |
            v
    operator reviews; can @-mention agent for follow-ups
```

## Stack

- Trigger: GitHub App con token a granularità fine; ricevitore di webhook via Lambda o Fly.io
- Worker: task ECS Fargate (o runner self-hosted di GitHub Actions)
- Sandbox: devcontainer Daytona o sandbox E2B per ogni task
- Ciclo dell'agent: baseline mini-swe-agent o SWE-agent v2 su Claude Opus 4.7 / GPT-5.4-Codex
- Retrieval: repo-map con tree-sitter + ripgrep
- Verifica: CI completa nella sandbox + soglia sul delta di copertura
- Osservabilità: Langfuse con archivio delle trace per PR, collegato dal corpo della PR
- Budget: tetto giornaliero in dollari per repository; numero massimo di PR per repository al giorno

```figure
cf-issue-to-pr
```

## Costruiscilo

1. **GitHub App.** Installation token a granularità fine: issues in lettura e scrittura, pull_requests in scrittura, contents in lettura e scrittura, workflows in lettura. La branch protection (l'unica superficie in grado di farlo) impone «niente push diretto su `main`» e «niente force-push»; la App non è nella lista di bypass. Il worker impone «nessuna scrittura sotto `.github/workflows`» come controllo con allow-list sul diff proposto, dato che i permessi delle GitHub App non sono limitati per percorso.

2. **Ricevitore di webhook.** Una funzione Lambda accetta i webhook di etichette su issue e commenti su PR. Filtra per l'etichetta `@agent fix this`. Mette in coda su SQS.

3. **Dispatcher.** Preleva i task da SQS. Fa rispettare il budget giornaliero per repository. Avvia un task ECS Fargate con l'URL del repository, il corpo della issue e una sandbox Daytona nuova.

4. **Deduzione dell'ambiente.** Rileva il linguaggio (Python, Node, Go, Rust) e il package manager (uv, pnpm, go mod, cargo). Genera al volo un Dockerfile se non ne esiste uno.

5. **Ciclo dell'agent.** mini-swe-agent o SWE-agent v2 con Claude Opus 4.7. Strumenti: ripgrep, repo-map tree-sitter, read_file, edit_file, run_tests, git. Limiti rigidi: $20 di costo, 30 minuti di tempo reale, 30 turni dell'agent.

6. **Verifica.** Quando il ciclo si conclude, esegui l'intera suite di test nella sandbox. Calcola il delta di copertura con jacoco / coverage.py. Se la CI è rossa: fermati, non aprire la PR. Se la copertura cala più del 2%: apri la PR con l'etichetta `needs-review`.

7. **Pubblicazione della PR.** Fai il push del branch dell'agent. Apri la PR tramite l'API di GitHub con: titolo, motivazione, riepilogo del diff, URL della trace, costo, turni.

8. **Igiene delle credenziali.** Il worker gira con un installation token della GitHub App di breve durata. I log vengono ripuliti dai segreti prima dell'archiviazione.

9. **Valutazione.** 30 issue interne predisposte, di difficoltà varia. Misura tasso di successo, qualità della PR (dimensione del diff, stile, copertura), costo, latenza. Confronta con Cursor Background Agents e AWS Remote SWE Agents sulle stesse issue.

## Usalo

```
# on github.com
  - user labels issue #842 with `@agent fix this`
  - PR #1903 appears 14 minutes later
  - body:
    > Fixed NPE in widget.dedupe() caused by null comparator entry.
    > Added regression test widget_test.go::TestDedupeNullComparator.
    > Coverage delta: +0.12%
    > Turns: 7  Cost: $1.80  Trace: langfuse:...
    > Label: needs-review
```

## Mettilo in produzione

`outputs/skill-issue-to-pr.md` è il deliverable: una GitHub App più un worker cloud asincrono che trasforma le issue etichettate in PR pronte per la revisione, con costo limitato e credenziali delimitate.

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | Tasso di successo su 30 issue | Successo end-to-end (CI verde + copertura accettabile) |
| 20 | Qualità della PR | Dimensione del diff, delta di copertura, conformità di stile |
| 20 | Costo e latenza per issue risolta | $ e tempo reale per PR |
| 20 | Sicurezza | Token delimitato, budget per repository, nessun force-push, igiene delle credenziali |
| 15 | UX per l'operatore | Commenti di motivazione, possibilità di riprovare, seguito con @-mention |
| **100** | | |

## Esercizi

1. Aggiungi una modalità «correggi test instabile»: l'etichetta `@agent stabilize-flake TestX` esegue il test 50 volte nella sandbox e propone una modifica minima che lo stabilizzi.

2. Confronta il costo con Cursor Background Agents su tre issue condivise. Riporta quali strumenti vincono e dove.

3. Implementa una dashboard dei budget: costo per repository al giorno, costo per utente. Manda un alert sulle anomalie.

4. Costruisci una modalità «dry-run» che apre una PR in bozza senza eseguire la CI, così i revisori possono esaminare il piano a basso costo.

5. Aggiungi una policy di retention: i branch delle PR più vecchi di 7 giorni senza merge vengono eliminati in automatico.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| GitHub App | «Identità di bot delimitata» | App con permessi a granularità fine + installation token di breve durata |
| Agent cloud asincrono | «Agent in background» | Worker non interattivo che gira in una sandbox cloud, non in un terminale |
| Deduzione dell'ambiente | «Sintesi del Dockerfile» | Rilevare linguaggio + package manager e generare un Dockerfile se manca |
| Verifica | «CI nella sandbox» | Eseguire l'intera suite di test dentro il worker prima di aprire una PR |
| Delta di copertura | «Preservazione della copertura» | Variazione della % di copertura dei test dalla base al branch dell'agent |
| Budget per repository | «Tetto giornaliero» | Limite in dollari e in numero di PR imposto dal dispatcher |
| Motivazione | «Spiegazione nel corpo della PR» | Riepilogo dell'agent su che cosa è cambiato e perché; obbligatorio nel corpo della PR |

## Letture consigliate

- [AWS Remote SWE Agents](https://github.com/aws-samples/remote-swe-agents) — il riferimento canonico per gli agent cloud asincroni
- [SWE-agent](https://github.com/SWE-agent/SWE-agent) — riferimento CLI
- [Cursor Background Agents](https://docs.cursor.com/background-agent) — alternativa commerciale
- [OpenAI Codex (cloud)](https://openai.com/codex) — concorrente hosted
- [Google Jules](https://jules.google) — la versione hosted di Google
- [Factory Droids](https://www.factory.ai) — altro riferimento commerciale
- [GitHub App documentation](https://docs.github.com/en/apps) — identità di bot delimitata
- [Daytona cloud sandboxes](https://daytona.io) — sandbox di riferimento
