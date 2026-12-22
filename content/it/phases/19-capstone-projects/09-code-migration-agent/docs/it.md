# Capstone 09 — Agent di migrazione del codice (upgrade di linguaggio / runtime a livello di repository)

> MigrationBench di Amazon (da Java 8 a 17) e il migratore Py2-to-Py3 di Google App Engine hanno fissato l'asticella del 2026. OpenRewrite di Moderne esegue riscritture AST deterministiche su larga scala. Grit affronta lo stesso problema con un DSL in stile codemod. Il pattern di produzione combina entrambi: un substrato deterministico per le riscritture sicure più un livello di agent per i casi ambigui, una sandbox per le build di ogni branch e un harness di test che diventa verde prima che la PR venga aperta. Il capstone consiste nel migrare 50 repo reali e pubblicare un tasso di successo con una tassonomia dei fallimenti.

**Type:** Capstone
**Languages:** Python (agent), Java / Python (targets), TypeScript (dashboard, agent scaffold)
**Prerequisites:** Phase 5 (NLP), Phase 7 (transformers), Phase 11 (LLM engineering), Phase 13 (tools), Phase 14 (agents), Phase 15 (autonomous), Phase 17 (infrastructure)
**Phases exercised:** P5 · P7 · P11 · P13 · P14 · P15 · P17
**Time:** 30 hours

## Problema

La migrazione di codice su larga scala è una delle applicazioni di produzione più pulite degli agent di coding del 2026. La ground truth è ovvia (la suite di test passa dopo la migrazione?), i benefici sono reali (la migrazione di una flotta Java 8 è un progetto da molte persone), e i benchmark sono pubblici (il sottoinsieme da 50 repo di MigrationBench). OpenRewrite di Moderne gestisce il lato deterministico. Il livello di agent gestisce tutto ciò che le ricette di OpenRewrite non riescono a fare: riscritture ambigue, deriva del sistema di build, sintassi della coda lunga, rotture di dipendenze transitive.

Costruirai un agent che prende un repo Java 8 (o Python 2) e produce un branch migrato con CI verde. Misurerai il tasso di successo, la conservazione della copertura dei test, il costo per repo e costruirai una tassonomia dei fallimenti. Il confronto affiancato con una baseline solo deterministica ti dice dove sta davvero il valore dell'agent.

## Concetto

La pipeline ha due livelli. Il **substrato deterministico** (OpenRewrite per Java, libcst per Python) esegue in sicurezza la maggior parte delle riscritture meccaniche: import, firme dei metodi, modifiche di null-safety, try-with-resources, sostituzioni di API deprecate. È veloce e produce diff verificabili. Il **livello di agent** (OpenAI Agents SDK o LangGraph su Claude Opus 4.7 e GPT-5.4-Codex) gestisce i casi che le ricette non coprono: upgrade dei file di build (Maven/Gradle/pyproject), conflitti di dipendenze transitive, test flaky, annotazioni personalizzate.

Ogni repo riceve una sandbox Daytona con il runtime di destinazione preinstallato. L'agent itera: esegue la build, classifica i fallimenti, applica la correzione, riesegue. Limiti rigidi: 30 minuti per repo, 8 $ per repo, 20 turni di agent. Se tutti i test passano e la copertura cala di non più di 2 punti percentuali, il branch apre una PR. In caso contrario, il repo viene archiviato sotto una classe di fallimento con le prove.

La tassonomia dei fallimenti è il deliverable. Su 50 repo, cosa si è rotto? Dipendenze transitive? Annotazioni personalizzate? Versione del build tool? Test flaky non legati alla migrazione? Ogni classe riceve un conteggio e un diff esemplare. Chi scrive ricette in futuro potrà puntare alle prime tre.

## Architettura

```
target repo
      |
      v
OpenRewrite / libcst deterministic recipes
   (safe, fast, auditable, ~70-80% of fixes)
      |
      v
Daytona sandbox per branch
      |
      v
agent loop (Claude Opus 4.7 / GPT-5.4-Codex):
   - run build -> capture failures
   - classify failures (build, test, lint)
   - apply fix (patch or retry recipe)
   - rerun
   - budget: 30 min, $8, 20 turns
      |
      v
test + coverage delta gate
      |
      v (passed)
open PR
      |
      v (failed)
file under failure class + attach repro
```

## Stack

- Substrato deterministico: OpenRewrite (Java) o libcst (Python)
- Agent: OpenAI Agents SDK o LangGraph su Claude Opus 4.7 + GPT-5.4-Codex
- Sandbox: devcontainer Daytona per branch, runtime di destinazione preinstallato (Java 17 / Python 3.12)
- Sistemi di build: Maven, Gradle, uv (Python)
- Benchmark: sottoinsieme da 50 repo di Amazon MigrationBench (da Java 8 a 17), repo Py2-to-Py3 di Google App Engine
- Harness di test: runner parallelo, copertura con Jacoco (Java) o coverage.py (Python)
- Osservabilità: Langfuse + bundle di trace per repo con ogni frammento di diff
- Dashboard: dashboard della tassonomia dei fallimenti con conteggi per classe e diff esemplari

```figure
ce-migration-funnel
```

## Costruiscilo

1. **Passata di ricette.** Esegui prima le ricette OpenRewrite (Java) o libcst (Python). Cattura il 70-80% delle migrazioni che sono meccaniche. Fai commit come commit "recipe".

2. **Prova di build.** Sandbox Daytona: installa il runtime di destinazione, esegui la build. Se è verde, passa ai test. Se è rossa, passa la mano all'agent.

3. **Ciclo dell'agent.** LangGraph con gli strumenti: `run_build`, `read_file`, `edit_file`, `run_test`, `git_diff`. L'agent classifica il fallimento (dipendenza, sintassi, test, build-tool) e applica una correzione mirata. Riesegui.

4. **Tetti di budget.** 30 minuti di wall-clock per repo, 8 $ di costo, 20 turni di agent. Qualsiasi sforamento interrompe e archivia sotto "budget_exhausted" con il diff corrente.

5. **Gate di test + copertura.** Dopo che la build diventa verde, esegui la suite di test. Confronta la copertura con il repo di base. Se la copertura è calata di più di 2 punti percentuali, archivia sotto "coverage_regression".

6. **Apertura della PR.** In caso di successo, fai il push del branch, apri la PR con il diff e un riassunto di quali ricette sono state applicate e quali commit ha scritto l'agent.

7. **Tassonomia dei fallimenti.** Per ogni repo fallito, assegna una classe: `dep_upgrade_required`, `build_tool_drift`, `custom_annotation`, `test_flake`, `syntax_edge_case`, `budget_exhausted`. Costruisci una dashboard.

8. **Esecuzione su 50 repo.** Esegui sul sottoinsieme di MigrationBench. Riporta il tasso di successo per classe, il costo per repo, la conservazione della copertura e un confronto con la baseline solo deterministica.

## Usalo

```
$ migrate legacy-java-service --target java17
[recipe]   27 rewrites applied (JUnit 4->5, HashMap initializer, try-with-resources)
[build]    FAIL: cannot find symbol sun.misc.BASE64Encoder
[agent]    turn 1 classify: removed_jdk_api
[agent]    turn 2 apply: sun.misc.BASE64Encoder -> java.util.Base64
[build]    OK
[tests]    412/412 passing; coverage 84.1% -> 84.3%
[pr]       opened #1841  cost=$3.20  turns=4
```

## Mettilo in produzione

`outputs/skill-migration-agent.md` è il deliverable. Dato un repo, esegue le ricette deterministiche e poi un ciclo di agent per produrre un branch migrato verde, oppure archivia il repo sotto una classe della tassonomia.

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | Tasso di successo su MigrationBench | pass@1 sul sottoinsieme da 50 repo |
| 20 | Conservazione della copertura dei test | Delta medio di copertura rispetto alla base |
| 20 | Costo per repo migrato | $/repo sulle esecuzioni riuscite |
| 20 | Integrazione agent / strumento deterministico | Frazione di correzioni gestite da OpenRewrite vs scritte dall'agent |
| 15 | Relazione di analisi dei fallimenti | Completezza della tassonomia con esempi |
| **100** | | |

## Esercizi

1. Esegui la pipeline di migrazione solo con OpenRewrite (senza agent). Confronta il tasso di successo con la pipeline completa. Individua i casi in cui il solo agent fa la differenza.

2. Implementa un controllo "lint-clean": dopo la migrazione, esegui un linter di stile (spotless per Java, ruff per Python). Fai fallire la PR se compaiono nuovi errori di lint. Misura il tasso di casi con copertura conservata ma stile peggiorato.

3. Aggiungi un ottimizzatore "minimal-diff": dopo che il branch dell'agent supera i test, elimina le modifiche non necessarie con una seconda passata. Riporta la riduzione della dimensione del diff.

4. Estendi a una terza migrazione: da Node 18 a Node 22. Riusa il wrapping della sandbox; sostituisci il livello di ricette con un codemod personalizzato.

5. Misura il time-to-first-green-build (TTFGB) come metrica di UX. Obiettivo: p50 sotto i 10 minuti.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Deterministic substrate | "Motore di ricette" | OpenRewrite / libcst: riscritture AST dichiarative con garanzie di sicurezza |
| Codemod | "Programma che modifica il codice" | Una regola di riscrittura che cambia il codice sorgente in modo meccanico |
| Build drift | "Disallineamento di versione degli strumenti" | Cambi sottili di comportamento di Maven / Gradle / uv tra versioni major |
| Failure class | "Categoria della tassonomia" | Un motivo etichettato per cui un repo non è stato migrato: dep, sintassi, test, build-tool, budget |
| Coverage delta | "Conservazione della copertura" | Variazione della copertura dei test in % dalla base al branch migrato |
| Agent turn | "Round di tool call" | Un ciclo pianifica -> agisci -> osserva nel ciclo dell'agent |
| Budget exhaustion | "Tetto raggiunto" | Il repo ha consumato il limite di 30 min / 8 $ / 20 turni senza passare |

## Letture consigliate

- [Amazon MigrationBench](https://aws.amazon.com/blogs/devops/amazon-introduces-two-benchmark-datasets-for-evaluating-ai-agents-ability-on-code-migration/) — il benchmark canonico del 2026
- [Moderne.io OpenRewrite platform](https://www.moderne.io) — il riferimento per il substrato deterministico
- [OpenRewrite documentation](https://docs.openrewrite.org) — scrittura di ricette
- [Grit.io](https://www.grit.io) — DSL di codemod alternativo
- [OpenAI sandboxed migration cookbook](https://developers.openai.com/cookbook/examples/agents_sdk/sandboxed-code-migration/sandboxed_code_migration_agent) — il riferimento per l'Agents SDK
- [Google App Engine Py2 to Py3 migrator](https://cloud.google.com/appengine) — benchmark di migrazione alternativo
- [libcst](https://github.com/Instagram/LibCST) — substrato deterministico per Python
- [Daytona sandboxes](https://daytona.io) — sandbox per branch di riferimento
