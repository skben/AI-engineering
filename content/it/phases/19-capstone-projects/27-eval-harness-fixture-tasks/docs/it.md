# Lezione capstone 27: eval harness con task fixture

> Un agent di coding vale quanto la suite di compiti con cui lo misuri. Questa lezione costruisce un harness di valutazione che prende una cartella di task fixture, esegue ciascuno con un agent candidato, assegna pass o fail tramite un verificatore deterministico e aggrega i risultati in pass@1, pass@k, latenza media e costo medio. L'harness è la fonte di verità che ti permette di distinguere una regressione da un refactoring.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 19 · 25 (verification gates), Phase 19 · 26 (sandbox runner), Phase 14 · 30 (eval-driven agent development), Phase 14 · 19 (SWE-bench and GAIA benchmarks)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Definire un task fixture come terna di obiettivo, setup e verificatore.
- Valutare più esecuzioni campione per task e calcolare pass@1 e pass@k.
- Aggregare latenza e costo in metriche di media e 95° percentile.
- Collegare verificatori deterministici (diff di file, codice di uscita, match con regex) in funzioni riutilizzabili.
- Emettere un report JSON strutturato che uno script di tracciamento delle regressioni possa ingerire.

## Il problema

Tre modalità di fallimento affliggono i benchmark di agent costruiti senza un eval harness.

La prima è il pass non verificato. L'agent dice di aver corretto il bug, l'umano dà un'occhiata al diff, la suite viene segnata verde e tre settimane dopo il test di regressione fa riemergere lo stesso bug. L'agent aveva ragionato in modo plausibile senza correggere nulla.

La seconda è la regressione non rilevata. Una modifica al template del prompt rende l'agent il 4% migliore sul compito rumoroso e il 14% peggiore su quello silenzioso. Senza un goldset e un punteggio per task, la regressione arriva in main ed emerge solo quando un cliente si lamenta.

La terza è la deriva per task. La valutazione è stata eseguita lunedì con 100 task e venerdì con 95 di essi, perché qualcuno ha rinominato cinque fixture. Il tasso di pass sembra un miglioramento del 5%. Non lo è.

L'harness è il programma che trasforma questi fallimenti in fatti. Esegue ogni fixture, ogni volta, in un ordine riproducibile, contro un verificatore che restituisce vero o falso su un controllo deterministico.

## Il concetto

```mermaid
flowchart LR
  F1[fixtures/task_001/<br/>task.json + expected/] --> Harness
  F2[fixtures/task_002/<br/>...] --> Harness
  Harness[Harness<br/>for each task:<br/>setup / run agent k samples /<br/>verify each sample /<br/>record latency, cost]
  Harness --> Report[EvalReport<br/>pass@1 / pass@k<br/>mean ms / p95 ms<br/>mean cost]
```

Un `FixtureTask` è un piccolo file JSON più una directory opzionale `expected/`. Il JSON dichiara un `id`, un `goal` (il prompt dato all'agent), un blocco `setup` (file da mettere nella directory di scratch) e un blocco `verifier`. Il blocco verifier indica una funzione nel registro dei verificatori dell'harness e ne fornisce gli argomenti.

Tre forme di verificatore coprono la maggior parte dei compiti utili.

La prima è `file_equals`. Dopo l'esecuzione dell'agent, confronta un file indicato con un contenuto atteso. Cattura i compiti del tipo "correggi questo bug esattamente in questo modo".

La seconda è `regex_match`. Il contenuto del file indicato viene confrontato con una regex. Cattura i compiti del tipo "la funzione deve esistere e restituire X", dove le soluzioni accettabili sono molte.

La terza è `shell_exit_zero`. L'harness esegue un comando shell (tramite la sandbox della lezione 26) e supera il task solo se il comando esce con zero. Cattura i compiti del tipo "i test devono passare".

L'harness esegue ogni task `k` volte. Pass@k è `1 - (1 - p)^k` dove p è il tasso di pass empirico; l'harness riporta anche i conteggi grezzi, così puoi individuare la varianza. È la stima plug-in: usa il tasso misurato p come se fosse il tasso vero. La lezione 72 usa lo stimatore non distorto `1 - C(n - c, k) / C(n, k)` per `n` campioni con `c` pass. La stima plug-in è distorta verso il basso. Con `n = k` campioni, come in questo harness, lo stimatore non distorto vale 1 quando un campione qualsiasi passa e 0 quando nessuno passa, quindi mostra solo se un campione è passato. Per pubblicare un numero pass@k, estrai `n > k` campioni e usa lo stimatore della lezione 72. La latenza è il tempo reale per campione. Il costo è ciò che l'agent dichiara da sé (numero di token, USD o entrambi); l'harness lo somma sui campioni e presenta i numeri per task e aggregati.

```figure
pass-at-k
```

## Architettura

```mermaid
flowchart TD
  Harness[EvalHarness] -->|load| Task[FixtureTask<br/>goal / setup / verifier]
  Harness --> Loop[for each task:<br/>prepare scratch dir from setup<br/>for sample in range k:<br/>run candidate task, scratch_dir -> SampleResult<br/>verify sample, task -> bool<br/>record per-task aggregate]
  Loop --> TaskReport[TaskReport<br/>task_id / k / passes / pass_rate<br/>mean_latency / mean_cost]
  TaskReport -->|aggregate| EvalReport[EvalReport<br/>total tasks / pass@1 / pass@k / p95 latency]
```

Il candidato è un callable: `Callable[[FixtureTask, str], SampleResult]`. L'harness crea la directory di scratch con `tempfile.mkdtemp()` e ne passa il percorso come semplice stringa. All'harness non importa come funzioni il candidato. Il candidato potrebbe essere un applicatore di patch deterministico (utile per i self-test dell'harness), un vero agent LLM, un fuzzer. Il contratto è il SampleResult.

## Cosa costruirai

`main.py` include:

1. Dataclass `FixtureTask`.
2. Dataclass `SampleResult`: success_self_reported, latency_ms, cost_units, edits.
3. Dataclass `TaskReport`, `EvalReport` con `to_dict()`.
4. `VerifierRegistry` che mappa il nome del verificatore a una funzione. Verificatori integrati: file_equals, regex_match, shell_exit_zero.
5. Classe `EvalHarness`. Esegue una directory di task contro un candidato. Restituisce EvalReport.
6. Cinque task fixture inclusi in `tasks/`:
   - errore off-by-one in `fizzbuzz`
   - return mancante in `factorial`
   - refuso in un messaggio di errore
   - corpo di funzione vuoto
   - errore off-by-one nell'attraversamento di una linked list
7. Un candidato di riferimento deterministico (`apply_known_fixes`) che l'harness usa per dimostrare un pass@1 pulito di 1.0.
8. La demo stampa il JSON di EvalReport ed esce con zero.

I task fixture sono inclusi come file JSON in `tasks/` più file sorgente accoppiati in `tasks/<id>/buggy/` e `tasks/<id>/expected/`. L'harness copia buggy in una directory di scratch, la passa al candidato e verifica rispetto a expected.

## Perché pass@k e non solo pass@1

I veri agent LLM sono stocastici. Un pass@1 di 0.6 sembra un fallimento. Un pass@5 di 0.95 dice che l'agent trova la risposta giusta la maggior parte delle volte ma sceglie male nei primi campioni. La soluzione è campionare e ordinare, non sempre più addestramento. Pass@k lo rende visibile.

Pass@k viene riportato accanto a pass@1 perché pass@k nasconde un fallimento reale: se il modello trova la risposta giusta una volta su venti, non hai un agent utile. L'harness mostra entrambi.

## Come si compone con il resto del Track A

La lezione 25 ha prodotto la catena di gate. La lezione 26 ha prodotto la sandbox. L'harness usa la sandbox per ogni verificatore `shell_exit_zero`. La lezione 28 avvolge ogni esecuzione dell'harness in una trace OTel. La lezione 29 esegue la demo end-to-end su una delle fixture incluse e verifica che pass@1 = 1.0 per il candidato di riferimento.

## Eseguirlo

```bash
cd phases/19-capstone-projects/27-eval-harness-fixture-tasks
python3 code/main.py
npx tsx code/main.ts
python3 -m pytest code/tests/ -v
```

La demo stampa l'EvalReport in JSON, inclusi pass@1, pass@5, latenza media e dettaglio per task. Il codice di uscita è zero. I test coprono le funzioni dei verificatori, la matematica di pass@k, il caricamento delle fixture e l'harness end-to-end rispetto al candidato di riferimento incluso.
