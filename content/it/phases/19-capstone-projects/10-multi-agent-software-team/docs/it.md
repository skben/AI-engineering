# Capstone 10 — Team di ingegneria software multi-agent

> La forma di un team di ingegneria multi-agent nel 2026 è convergente: un architect pianifica, N coder lavorano in parallelo su worktree separati, un reviewer fa da gate, un tester verifica. L'architettura "factory" di SWE-AF, il prompting a ruoli di MetaGPT, il grafo di actor tipizzati di AutoGen 0.4, Devin di Cognition e i Droid di Factory ci sono arrivati in modo indipendente. I worktree paralleli convertono il tempo di wall-clock in throughput. Lo stato condiviso e i protocolli di handoff diventano la superficie dei guasti. Il capstone consiste nel costruire il team, valutarlo su SWE-bench Pro e riportare quali handoff si rompono e con che frequenza.

**Type:** Capstone
**Languages:** Python / TypeScript (agents, task board scaffold), Shell (worktree scripts)
**Prerequisites:** Phase 11 (LLM engineering), Phase 13 (tools), Phase 14 (agents), Phase 15 (autonomous), Phase 16 (multi-agent), Phase 17 (infrastructure)
**Phases exercised:** P11 · P13 · P14 · P15 · P16 · P17
**Time:** 40 hours

## Problema

Gli harness di coding a singolo agent raggiungono un tetto sui task grandi. Non perché un singolo agent sia debole, ma perché un contesto da 200k token non riesce a contenere un piano di architettura più quattro porzioni parallele del codebase più i commenti del reviewer più l'output dei test. Le factory multi-agent dividono il problema: un architect possiede il piano, i coder possiedono l'implementazione in worktree paralleli, un reviewer fa da gate, un tester verifica. L'architettura "factory" di SWE-AF, i ruoli di MetaGPT, il grafo di actor tipizzati di AutoGen: tutte e tre le impostazioni descrivono la stessa forma.

La superficie dei guasti è l'handoff. L'architect pianifica qualcosa che i coder non possono implementare. I coder producono diff in conflitto. Il reviewer approva una correzione allucinata. Il tester entra in gara con un coder che sta ancora scrivendo. Costruirai uno di questi team, lo eseguirai su 50 issue di SWE-bench Pro, tracerai ogni handoff e pubblicherai il post-mortem.

## Concetto

I ruoli sono agent tipizzati. L'**Architect** (Claude Opus 4.7) legge l'issue, scrive un piano e lo scompone in sottotask con interfacce esplicite. I **Coder** (Claude Sonnet 4.7, N istanze parallele, ciascuna in un `git worktree` + sandbox Daytona) implementano i sottotask in modo indipendente. Il **Reviewer** (GPT-5.4) legge il diff unito e lo approva oppure richiede modifiche specifiche. Il **Tester** (Gemini 2.5 Pro) esegue la suite di test in isolamento e riporta pass/fail con gli artefatti.

La comunicazione passa da una task board condivisa (su file o Redis). Ogni ruolo consuma i task che può gestire. Gli handoff sono messaggi tipizzati dal protocollo A2A. Aspetti di coordinamento: risoluzione dei merge conflict (ruolo di coordinatore o three-way merge automatico), sincronizzazione dello stato condiviso (il piano è congelato quando i coder partono; i ripianificazioni sono eventi separati) e controllo del reviewer (il reviewer non può approvare le proprie modifiche o quelle che ha proposto).

L'amplificazione dei token è il costo nascosto. Ogni confine tra ruoli aggiunge prompt di riassunto e contesto di handoff. Un'esecuzione a singolo agent di 40 turni diventa 160 turni totali tra quattro ruoli. La rubrica pesa in modo specifico l'efficienza dei token rispetto alla baseline a singolo agent, perché la domanda non è "il multi-agent funziona" ma "vince a parità di dollari".

## Architettura

```
GitHub issue URL
      |
      v
Architect (Opus 4.7)
   reads issue, produces plan with subtasks + interfaces
      |
      v
Task board (file / Redis)
      |
   +-- subtask 1 ---+-- subtask 2 ---+-- subtask 3 ---+-- subtask 4 ---+
   v                v                v                v                v
Coder A          Coder B          Coder C          Coder D          (4 parallel)
 (Sonnet)         (Sonnet)         (Sonnet)         (Sonnet)
 worktree A       worktree B       worktree C       worktree D
 Daytona          Daytona          Daytona          Daytona
      |                |                |                |
      +--------+-------+-------+--------+
               v
           merge coordinator  (three-way merge + conflict resolution)
               |
               v
           Reviewer (GPT-5.4)
               |
               v
           Tester  (Gemini 2.5 Pro)  -> passes? -> open PR
                                     -> fails?  -> route back to coder
```

## Stack

- Orchestrazione: LangGraph con stato condiviso + sotto-grafi per agent
- Messaggistica: protocollo A2A (Google 2025) per messaggi tipizzati tra agent
- Modelli: Opus 4.7 (architect), Sonnet 4.7 (coder), GPT-5.4 (reviewer), Gemini 2.5 Pro (tester)
- Isolamento dei worktree: `git worktree add` per coder + sandbox Daytona
- Merge coordinator: three-way merge personalizzato + risoluzione dei conflitti mediata da LLM
- Eval: SWE-bench Pro (50 issue), scenari SWE-AF, HumanEval++ per i test unitari
- Osservabilità: Langfuse con span etichettati per ruolo, conteggio dei token per agent
- Deployment: K8s con ogni ruolo come Deployment separato + HPA sul backlog

```figure
ce-team-handoff
```

## Costruiscilo

1. **Task board.** JSONL su file con messaggi tipizzati: `plan_request`, `subtask`, `diff_ready`, `review_needed`, `test_needed`, `approved`, `rejected`, `replan_needed`. Gli agent si iscrivono ai tag.

2. **Architect.** Legge l'issue di GitHub, esegue Opus 4.7 con un template di piano che richiede interfacce esplicite dei sottotask (file toccati, funzioni pubbliche, impatto sui test). Emette un `plan_request` con un DAG di sottotask.

3. **Coder.** N worker paralleli, ognuno prende un sottotask dalla board. Ognuno crea un nuovo branch con `git worktree add` più una sandbox Daytona. Implementa il sottotask. Emette `diff_ready` con la patch + i delta dei test.

4. **Merge coordinator.** Quando tutti i coder hanno finito, fa il three-way merge degli N branch in un branch di staging. Risoluzione dei conflitti mediata da LLM solo quando c'è sovrapposizione a livello di file.

5. **Reviewer.** GPT-5.4 legge il diff unito. Non può approvare diff scritti da lui. Emette `approved` (no-op) o `review_feedback` con richieste di modifica specifiche instradate al coder pertinente.

6. **Tester.** Gemini 2.5 Pro esegue la suite di test in una sandbox pulita. Cattura gli artefatti. Emette `test_passed` o `test_failed` con gli stacktrace. I test falliti tornano al coder che possiede il sottotask in errore.

7. **Contabilità degli handoff.** Ogni messaggio che attraversa un confine tra ruoli riceve uno span in Langfuse con dimensione del payload e modello usato. Calcola l'amplificazione dei token per sottotask (coder_tokens + reviewer_tokens + tester_tokens + quota dell'architect / coder_tokens).

8. **Eval.** Esegui su 50 issue di SWE-bench Pro. Confronta pass@1 e $ per issue risolta con una baseline a singolo agent (un solo Sonnet 4.7 in un singolo worktree).

9. **Post-mortem.** Per ogni issue fallita, individua l'handoff che si è rotto (piano troppo vago, merge conflict, falsa approvazione del reviewer, test flaky). Produci un istogramma dei fallimenti degli handoff.

## Usalo

```
$ team run --issue https://github.com/acme/widget/issues/842
[architect] plan: 4 subtasks (parser, cache, api, migration)
[board]     dispatched to 4 coders in parallel worktrees
[coder-A]   subtask parser  -> 42 lines, tests pass locally
[coder-B]   subtask cache   -> 88 lines, tests pass locally
[coder-C]   subtask api     -> 31 lines, tests pass locally
[coder-D]   subtask migration -> 19 lines, tests pass locally
[merge]     3-way merge: 0 conflicts
[reviewer]  comments on cache (thread pool sizing); routed to coder-B
[coder-B]   revision: 92 lines; submits
[reviewer]  approved
[tester]    all 412 tests pass
[pr]        opened #3382   4 coders, 1 revision, $4.90, 18m
```

## Mettilo in produzione

`outputs/skill-multi-agent-team.md` è il deliverable. Dati l'URL di un'issue e il livello di parallelismo, il team produce una PR pronta al merge con il conteggio dei token per ruolo.

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | pass@1 su SWE-bench Pro | Sottoinsieme abbinato di 50 issue, pass@1 |
| 20 | Speedup parallelo | Wall-clock rispetto alla baseline a singolo agent |
| 20 | Qualità della review | Tasso di falsa approvazione su una sonda con bug iniettati |
| 20 | Efficienza dei token | Token totali per issue risolta rispetto al singolo agent |
| 15 | Ingegneria del coordinamento | Risoluzione dei merge conflict, istogramma dei fallimenti degli handoff |
| **100** | | |

## Esercizi

1. Inietta un bug evidente in un diff a metà esecuzione (un `return None` in più prima del corpo principale). Misura il tasso di falsa approvazione del reviewer. Metti a punto il prompt del reviewer finché la falsa approvazione scende sotto il 5%.

2. Riduci a due coder (architect + due coder + reviewer + tester, ogni coder esegue due sottotask in sequenza). Confronta wall-clock e tasso di successo.

3. Sostituisci il merge coordinator con un vincolo di scrittore unico (i sottotask toccano insiemi di file disgiunti). Misura il carico di pianificazione sull'architect.

4. Sostituisci il reviewer da GPT-5.4 a Claude Opus 4.7. Misura la variazione del tasso di falsa approvazione e del costo in token.

5. Aggiungi un quinto ruolo: il documenter (Haiku 4.5). Dopo la review, produce una voce di changelog. Misura se la qualità della documentazione giustifica la spesa extra di token.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Parallel worktree | "Branch isolato" | `git worktree add` che produce un working tree nuovo per ogni coder |
| Task board | "Bus di messaggi condiviso" | Archivio su file o Redis di messaggi tipizzati a cui gli agent si iscrivono |
| Handoff | "Confine di ruolo" | Qualsiasi messaggio che passa dal contesto di un ruolo a quello di un altro |
| Token amplification | "Overhead multi-agent" | Token totali tra i ruoli / token del singolo agent per lo stesso task |
| A2A protocol | "Agent-to-agent" | Specifica di Google del 2025 per messaggi tipizzati tra agent |
| Merge coordinator | "Integratore" | Componente che esegue il three-way merge e media i conflitti |
| False approval | "Allucinazione del reviewer" | Il reviewer approva un diff con bug noti |

## Letture consigliate

- [SWE-AF factory architecture](https://github.com/Agent-Field/SWE-AF) — la factory multi-agent di riferimento del 2026
- [MetaGPT](https://github.com/FoundationAgents/MetaGPT) — framework multi-agent a ruoli
- [AutoGen v0.4](https://github.com/microsoft/autogen) — il framework di actor tipizzati di Microsoft
- [Cognition AI (Devin)](https://cognition.ai) — prodotto di riferimento
- [Factory Droids](https://www.factory.ai) — prodotto di riferimento alternativo
- [Google A2A protocol](https://a2a-protocol.org/latest/) — specifica di messaggistica tra agent
- [git worktree documentation](https://git-scm.com/docs/git-worktree) — il substrato di isolamento
- [SWE-bench Pro](https://www.swebench.com) — il bersaglio della valutazione
