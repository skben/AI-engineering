# End-to-End Research Demo

> Una demo è il luogo in cui ogni contratto scritto in precedenza deve comporsi con gli altri. Se anche uno solo perde, la demo è la lezione che lo scopre.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 50-53
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Collegare il loop di auto-ricerca da un capo all'altro: seed delle ipotesi, runner degli esperimenti, scheduler, critic loop, paper writer.
- Comporre le primitive delle quattro lezioni precedenti della Track D con semplici import Python, non con un framework.
- Eseguire il loop fino a una fine autonoma ed emettere un unico report di demo che elenca l'output di ogni stadio.
- Mantenere la demo deterministica, così la suite di test può verificare la forma finale.
- Esporre una modalità di errore chiara quando il contratto di uno stadio si rompe, così lo stadio successivo non gira con un input difettoso.

```figure
ch-research-pipeline
```

## Cosa si compone qui

```mermaid
flowchart LR
    Seed[Seed hypotheses] --> Sched[Iteration scheduler]
    Sched --> Exp[Experiment runner]
    Exp --> Bus[Result bus]
    Bus --> Sched
    Bus --> Trig[Paper trigger]
    Trig --> Pick[Best result picker]
    Pick --> Critic[Critic loop]
    Critic --> Writer[Paper writer]
    Writer --> Report[Demo report]
```

Sei stadi. Il seed è una lista di tre ipotesi. Lo scheduler esegue sei esperimenti su di esse con tre slot paralleli. Il bus segnala uno o più trigger del paper. Il picker seleziona il singolo risultato migliore. Il critic loop itera su una bozza costruita da quel risultato. Il paper writer emette il LaTeX finale, il BibTeX e il manifest.

## Perché importare e non copiare

Ogni lezione precedente fornisce un `main.py` con dataclass e funzioni pubbliche. La demo le importa modificando `sys.path` verso la directory padre di ciascuna lezione. Non è un collegamento di framework; è lo stesso import che i file di test delle lezioni precedenti già usano.

```mermaid
flowchart TB
    Demo[57: end-to-end demo] --> A[54: PaperWriter]
    Demo --> B[55: CriticLoop]
    Demo --> C[56: IterationScheduler]
    Demo --> Inline[Inline stub: seed and runner]
```

Lo stub inline sostituisce le lezioni da cinquanta a cinquantatré: un piccolo generatore di ipotesi seed e una funzione di ricompensa sincrona. L'utente può sostituire lo stub inline con le vere primitive di quelle lezioni modificando due import.

## Garanzie di determinismo

La demo è deterministica per costruzione. Il runner degli esperimenti usa numpy con seed. Il reviser del critic loop percorre dimensioni fisse in ordine fisso. Il generatore di prosa del paper writer è quello mockato della lezione cinquantaquattro. Il selettore UCB dello scheduler risolve i pareggi in base all'ordine di iterazione, non a una scelta casuale.

Dato lo stesso seed, la demo emette lo stesso report. Il test verifica questa proprietà eseguendo la demo due volte e confrontando il manifest.

## La forma del report della demo

```mermaid
flowchart TB
    Rep[DemoReport] --> Sch[scheduler_report]
    Rep --> Pick[best_branch and best_reward]
    Rep --> Cri[critic_result]
    Rep --> Pap[paper_manifest]
    Rep --> Term[stop_reason]
```

Ogni campo arriva alla lettera dallo stadio a monte. La demo non trasforma alcun output; li compone. Questo è il test che la demo rappresenta.

## Gestione delle modalità di errore

Ogni stadio o ha successo o solleva un errore tipizzato.

```text
Scheduler ........ returns SchedulerReport with stop_reason
                   in {queue_empty, max_experiments, deadline}
Best-result pick . raises NoTriggerError if no paper trigger fired
Critic loop ...... returns LoopResult with status converged or stopped
Paper writer ..... raises PaperValidationError on contract break
```

Un errore in qualsiasi stadio interrompe la demo con un'eccezione tipizzata. I test fissano questo contratto: `test_no_triggers_raises_typed_error` e `test_best_picker_raises_when_no_triggers` verificano che il picker sollevi `NoTriggerError` / `BestResultError` quando nessun ramo ha fatto scattare un trigger, e che il writer non venga mai invocato.

## Il picker del risultato migliore

Lo scheduler emette trigger del paper per ramo. Il picker seleziona il ramo con la ricompensa media più alta tra tutti i trigger. I pareggi si risolvono in ordine alfabetico per id del ramo, così la demo è deterministica. Il picker è una piccola funzione pura; il test lo fissa su un report dello scheduler costante.

## Collegare il critic loop

Il critic loop della lezione cinquantacinque opera su un `MiniPaper`. La demo costruisce un `MiniPaper` dal ramo scelto popolando l'abstract con l'id del ramo, creando due sezioni iniziali (Introduction e Results) e impostando `originality_tag` in base alla ricompensa media del ramo (high se `>= 0.8`, medium se `>= 0.6`, low altrimenti).

Poi il reviser itera la bozza fino alla convergenza. L'output va al paper writer.

## Collegare il paper writer

Il paper writer della lezione cinquantaquattro opera sulla forma completa di `Paper`, con figure e bibliografia. La demo promuove il `MiniPaper` convergente tramite `mini_to_full_paper`, che allega una figura per il ramo selezionato e una piccola bibliografia sintetica costruita dall'unione delle chiavi di citazione suggerite dal critic. Ogni citazione aggiunta dalla demo viene aggiunta anche alla lista della bibliografia, così la validazione passa.

## Come leggere il codice

`code/main.py` definisce `BestResultError`, `NoTriggerError`, `DemoReport`, `pick_best_branch`, `build_mini_paper`, `mini_to_full_paper` e `run_demo`. Gli import in cima modificano `sys.path` una sola volta e prendono `PaperWriter`, `CriticLoop` e `IterationScheduler` dalle rispettive lezioni.

`code/tests/test_e2e.py` copre: la demo gira end to end ed emette un report con tutti e cinque i campi popolati, determinismo su due esecuzioni, NoTriggerError quando nessun ramo supera la soglia, PaperValidationError quando il contratto del writer si rompe, il manifest del paper contiene la figura del ramo scelto e il motivo di stop dello scheduler è uno dei valori attesi.

## Per andare oltre

Tre estensioni da collegare quando la demo è verde. Primo, stato persistente: il risultato di ogni stadio viene scritto in un piccolo store JSON, così un riavvio può riprendere senza rieseguire gli stadi economici. Secondo, una dashboard: gli eventi di trace dello scheduler e del critic loop vengono mostrati come un'unica timeline. Terzo, chiamate reali a un modello: sostituisci il generatore di prosa mockato e il critic deterministico con versioni guidate da un modello; il collegamento non cambia.

Il compito della demo è dimostrare che la composizione è l'architettura. Cinque lezioni, quattro import, un report. La prossima volta che aggiungi uno stadio, il collegamento cresce di esattamente una riga.
