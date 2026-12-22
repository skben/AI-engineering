# Iteration Scheduler

> Un loop di ricerca senza scheduler è una coda con manie di grandezza. Lo scheduler è il punto in cui il loop decide cosa smettere di esplorare, e quella decisione è tutto il gioco.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 50-53
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Modellare un workflow di ricerca come una coda di ipotesi che alimenta slot di esperimenti paralleli, i cui risultati confluiscono di nuovo insieme.
- Eseguire più esperimenti in concorrenza con asyncio, così lo scheduler può tenere occupati tutti gli slot.
- Assegnare un punteggio a ogni ramo di ipotesi con UCB, così lo scheduler può potare i rami a basso rendimento senza rinunciare all'esplorazione.
- Distribuire i risultati finiti verso uno stadio di scrittura del paper e verso uno stadio di re-queue, così un ramo ad alto rendimento genera ipotesi di follow-up.
- Esporre una trace per iterazione con i punteggi dei rami, l'occupazione degli slot e le decisioni di pruning.

```figure
ch-ucb-scheduler
```

## Perché uno scheduler e non una worklist

Una worklist piatta esegue i job nell'ordine di invio. Va bene quando ogni job è indipendente. La ricerca non è indipendente: un risultato dell'esperimento tre cambia la priorità degli esperimenti quattro e cinque. Uno scheduler che legge il fan-in dei risultati e riordina la coda ottiene più lavoro utile per unità di calcolo.

La scelta di design interessante è la regola di punteggio. Uno scorer greedy sceglie sempre il leader corrente e non esplora mai. Uno scorer uniforme non sfrutta mai. UCB (upper confidence bound) è la via di mezzo: sfrutta il leader riservando capacità ai rami provati meno.

## La forma del sistema

```mermaid
flowchart LR
    Queue[Hypothesis queue] --> Sched[Scheduler]
    Sched --> Slot1[Slot 1]
    Sched --> Slot2[Slot 2]
    Sched --> Slot3[Slot 3]
    Slot1 --> Bus[Result bus]
    Slot2 --> Bus
    Slot3 --> Bus
    Bus --> Score[UCB scorer]
    Score --> Queue
    Bus --> Paper[Paper write fan-out]
```

La coda contiene le ipotesi. Lo scheduler sceglie l'ipotesi con UCB più alto quando si libera uno slot. Ogni slot esegue un esperimento in modo asincrono. Gli esperimenti finiti inviano il risultato sul bus. Il bus aggiorna le statistiche UCB del ramo di origine e distribuisce verso lo stadio di scrittura del paper quando il rendimento di un ramo supera una soglia.

## La forma di Hypothesis

```mermaid
flowchart TB
    Hyp[Hypothesis] --> Id[id]
    Hyp --> Branch[branch id]
    Hyp --> Payload[payload dict]
    Hyp --> Stats[runs and reward sum]
    Stats --> Runs[runs int]
    Stats --> Sum[reward sum float]
```

`branch` è la chiave per le statistiche UCB. Più ipotesi possono condividere un ramo (il ramo è la direzione di ricerca; l'ipotesi è una prova al suo interno). `runs` è il numero di esperimenti completati per quel ramo, `reward_sum` è la ricompensa cumulativa. UCB legge entrambi.

## Punteggio UCB

La formula UCB usata in questa lezione è la classica UCB1.

```math
\text{ucb}(\text{branch}) = \text{mean\_reward}(\text{branch}) + c \sqrt{ \frac{\ln(\text{total\_runs})}{\text{runs}(\text{branch})} }
```

`total_runs` è il numero di tutti gli esperimenti completati su tutti i rami. `c` è il peso dell'esplorazione; la lezione usa come default `sqrt(2)`. Un ramo con zero run riceve `+inf`, così i rami mai provati vengono sempre schedulati per primi. Un ramo con ricompensa media alta mantiene un punteggio alto finché gli altri rami non lo raggiungono; un ramo che gira molte volte senza molta ricompensa viene eclissato da alternative eseguite meno.

Il gate di pruning è separato dal selettore. Il pruning rimuove un ramo dalla schedulazione futura quando la sua ricompensa media scende sotto una soglia minima assoluta (default `0.2`) dopo almeno `prune_after_runs` prove (default `3`). Questo mantiene la coda limitata.

## Slot paralleli con asyncio

Lo scheduler guida gli esperimenti con `asyncio.create_task`. Ogni task esegue il runner dell'esperimento (un callable `async def`) che restituisce un `Result`. Il loop principale attende l'insieme dei task in volo con `asyncio.wait(..., return_when=asyncio.FIRST_COMPLETED)` e lancia l'aggiornamento dei punteggi a ogni completamento.

```mermaid
sequenceDiagram
    autonumber
    participant S as Scheduler
    participant Q as Hypothesis queue
    participant R as Experiment runner
    participant T as In-flight tasks
    S->>Q: pop highest UCB
    S->>R: create_task(run(hypothesis))
    R-->>T: Result (task completes)
    S->>T: await wait(FIRST_COMPLETED)
    S->>S: update UCB stats
    S->>Q: re-queue follow-ups
```

Tre slot girano in concorrenza. Il loop principale non si blocca mai su un singolo esperimento. Lo scheduler continua ad avviare nuovi task appena si libera uno slot, finché la coda è vuota e non ci sono più task in volo.

## Fan-out: trigger del paper

Quando la ricompensa media di un ramo supera `paper_threshold` (default `0.7`) e quel ramo non ha ancora prodotto un paper, lo scheduler distribuisce un evento `paper.trigger` su una lista di output. A valle, il paper writer della lezione cinquantaquattro lo raccoglierebbe. In questa lezione il trigger viene catturato in una lista, così i test possono verificarlo.

## Fan-out: ipotesi di follow-up

Quando arriva un risultato ad alto rendimento, lo scheduler può chiamare l'`expander` fornito dall'utente per produrre una o più ipotesi di follow-up sullo stesso ramo. L'expander è una funzione pura da `Result` a `list[Hypothesis]`. La lezione include un expander deterministico che produce due follow-up per qualsiasi risultato la cui ricompensa supera la soglia del paper.

## Budget

Due budget proteggono lo scheduler dai loop fuori controllo.

```text
max_experiments    : total count of experiments run across all branches
max_seconds        : wall-clock cap (asyncio time)
```

Quando uno dei due scatta, lo scheduler smette di schedulare nuovi task, attende quelli in volo e restituisce la trace finale. La trace include uno `stop_reason`.

## La Trace e il report finale

Ogni decisione di scheduling (pick, dispatch, result, prune, fan-out) emette un evento. Il report finale riassume le statistiche per ramo, i run totali, il tempo totale di wall-clock e i trigger del paper scattati. La lezione successiva, la demo end-to-end, legge questo report per guidare il paper writer.

## Come leggere il codice

`code/main.py` definisce `Hypothesis`, `Result`, `BranchStats`, `IterationScheduler` e una factory `make_deterministic_runner` che restituisce un runner di esperimenti asyncio con ricompense prevedibili. Il runner dorme per un `delay_ms` fisso (default `5ms`), così la concorrenza è osservabile.

`code/tests/test_scheduler.py` copre: UCB sceglie per primi i rami mai provati, occupazione degli slot paralleli, trigger del paper quando la soglia viene superata, pruning dei rami dopo prove a basso rendimento, ipotesi di follow-up in fan-out e uscita per budget (sia per numero di esperimenti sia per wall clock).

## Per andare oltre

Tre estensioni che un'implementazione reale vorrà. Primo, statistiche UCB persistenti tra le sessioni: oggi le statistiche vivono in memoria; uno scheduler reale ne farebbe un checkpoint, così un riavvio preserva il budget di esplorazione già speso. Secondo, punteggio multi-obiettivo: invece di una ricompensa scalare, ogni risultato emette un vettore e UCB diventa un selettore in stile Pareto. Terzo, i contextual bandit: il selettore si condiziona sulle feature dell'ipotesi (lunghezza, complessità), così ipotesi simili condividono l'esplorazione.

Lo scheduler è il punto in cui la ricerca diventa più di una worklist. Una volta collegato UCB e fatti girare gli slot in parallelo, ogni altro miglioramento si compone sopra di essi.
