# Dispatcher delle chiamate di funzione

> Il dispatcher è il punto in cui l'harness paga ogni promessa fatta dallo schema. Timeout, retry, deduplicazione, mappatura degli errori. Tutto su un'unica giuntura.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 lessons 01-07, Phase 14 lesson 01
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Avvolgere l'handler di uno strumento in un timeout per chiamata che restituisce un errore tipizzato invece di bloccare il loop.
- Applicare un retry con backoff esponenziale, jitter e un numero massimo di tentativi.
- Deduplicare i retry con una chiave di idempotenza, così un retry in competizione con un originale lento non viene eseguito due volte.
- Mappare le eccezioni degli handler e i guasti del trasporto su un unico envelope di errore che il loop dell'harness già comprende.
- Limitare il dispatch parallelo con un limite di concorrenza, così un fan-out di quaranta chiamate agli strumenti non esaurisce l'event loop.

```figure
cf-dispatch-retry
```

## Dove sta il dispatcher

Tra il loop dell'harness (lezione venti) e il registro degli strumenti (lezione ventuno). Il trasporto (lezione ventidue) alimenta il loop. Il loop passa una chiamata di strumento al dispatcher. Il dispatcher chiama il registro, esegue l'handler e restituisce un risultato oppure un envelope di errore nella forma JSON-RPC.

```mermaid
flowchart TD
    loop[harness loop]
    disp[dispatcher]
    reg[tool registry]
    handler[handler]
    loop --> disp
    disp -->|get name| reg
    disp -->|validate args| reg
    disp -->|asyncio.wait_for handler args timeout| handler
    handler -->|success| disp
    handler -->|TimeoutError -> retry or fail| disp
    handler -->|Exception -> map to error code| disp
    disp -->|Ok result or DispatchError| loop
```

Il dispatcher è l'unico livello che conosce timer, retry e idempotenza. Il loop no. Il registro no. L'handler no. Questo isolamento è il punto.

## Timeout

Ogni strumento ha un timeout predefinito. Il record del registro porta `timeout_ms`. Il dispatcher lo sovrascrive con un override per chiamata quando l'harness ne passa uno. Usiamo `asyncio.wait_for`. Al timeout, il task dell'handler viene cancellato e il dispatcher restituisce `DispatchError(kind="timeout")`.

Un timeout per impostazione predefinita non è un errore da ritentare per gli strumenti non idempotenti. Un `db.write` andato in timeout può aver fatto commit oppure no. Ritentare duplica la scrittura. Il dispatcher rispetta il flag `idempotent` del record del registro. Gli strumenti idempotenti vengono ritentati. Quelli non idempotenti no.

## Retry con backoff esponenziale

La policy di retry prevede al massimo tre tentativi. Il backoff è esponenziale con jitter.

```text
attempt 1  -> delay 0
attempt 2  -> delay 0.1s * (1 + random[0..0.5])
attempt 3  -> delay 0.4s * (1 + random[0..0.5])
```

Vengono ritentati solo gli errori `timeout` e `transient`. Un errore `schema`, un `not_found` o un errore `internal` non vengono ritentati. Gli errori di schema sono deterministici. Ritentare non cambia l'esito e brucia il budget.

Il ciclo di retry rispetta il budget dell'harness. Se il budget del chiamante ha zero chiamate agli strumenti rimaste, il dispatcher fallisce subito al primo tentativo e restituisce `kind="budget_exceeded"`.

## Deduplicazione con chiave di idempotenza

Un retry che parte mentre l'originale è ancora in corso è un vero bug di produzione. La prima chiamata si blocca a quattro secondi e nove (appena sotto il timeout). Il retry parte a cinque secondi. Ora due richieste sono in competizione sullo stesso backend. Se lo strumento è `payments.charge`, hai addebitato due volte.

Il dispatcher accetta una `idempotency_key` opzionale. Se la stessa chiave è già in corso quando arriva una chiamata, il dispatcher attende il future in corso e ne restituisce il risultato. La cache conserva le chiavi per sessanta secondi dopo il completamento, per assorbire i retry tardivi.

La chiave è responsabilità del chiamante. L'harness la deriva dal planner: `f"{step_id}:{tool_name}:{hash(args)}"`. Il dispatcher non inventa chiavi, perché derivare una chiave dai soli argomenti fa sembrare uguali due chiamate semanticamente diverse.

## Envelope di errore

Un dispatch fallito restituisce una forma unica.

```text
DispatchError
  kind        : "timeout" | "transient" | "schema" | "not_found" | "internal" | "budget_exceeded"
  message     : str
  attempts    : int
  jsonrpc_code: int   (one of -32601, -32602, -32603)
```

Il loop dell'harness mappa `kind` sullo stato successivo. `schema` e `not_found` vanno a `on_error` e fanno scattare un replan. `timeout` e `transient` vanno a `on_error` e possono o no fare replan a seconda dei tentativi. `budget_exceeded` fa scattare `on_budget_exceeded`.

## Limite di concorrenza sul fan-out

`gather(*calls)` esegue tutte le coroutine contemporaneamente. Con quaranta chiamate agli strumenti, sono quaranta socket aperti o quaranta pipe di sottoprocesso. Alla maggior parte dei backend non piacciono quaranta connessioni parallele da un solo client.

Il dispatcher avvolge `gather` in un semaforo. Il limite di concorrenza predefinito è otto. Ogni chiamata acquisisce il semaforo prima del dispatch e lo rilascia al completamento. Il chiamante vede un output nella forma di `gather`, ma lo scheduling effettivo è limitato.

## Flusso per una chiamata

```mermaid
flowchart TD
    start([caller: dispatch name, args, opts])
    validate[registry.validate name, args]
    schema_err[DispatchError kind=schema]
    idem_check{idempotency cache?}
    in_flight[await existing future]
    cached[return cached result]
    attempt[asyncio.wait_for handler args, timeout]
    success[cache + return result]
    timeout_branch{TimeoutError + idempotent?}
    retry[retry with backoff]
    fail[DispatchError]
    transient_branch{TransientError?}
    other[map Exception to kind, no retry]
    exhausted[DispatchError]

    start --> validate
    validate -->|errors| schema_err
    validate -->|ok| idem_check
    idem_check -->|hit in flight| in_flight
    idem_check -->|hit recent| cached
    idem_check -->|miss| attempt
    attempt --> success
    attempt --> timeout_branch
    timeout_branch -->|yes| retry
    timeout_branch -->|no| fail
    attempt --> transient_branch
    transient_branch -->|yes, attempts left| retry
    transient_branch -->|exhausted| exhausted
    attempt --> other
    retry --> attempt
```

## Come leggere il codice

`code/main.py` definisce `Dispatcher`, `DispatchError` e `TransientError`. Il dispatcher riceve un registro alla costruzione. La `dispatch(name, args, ...)` asincrona è l'unico punto di ingresso. I timeout per tentativo sono applicati inline dentro `_run_with_retries` con `asyncio.wait_for`. `gather_bounded(calls)` esegue molti dispatch con il limite di concorrenza.

`code/tests/test_dispatcher.py` copre lo scatto del timeout, il retry su errore transient, l'assenza di retry su errore di schema, la deduplicazione per idempotenza (due chiamate concorrenti con la stessa chiave si riducono a una sola invocazione dell'handler) e il limite di concorrenza (il semaforo in azione).

I test usano `asyncio.sleep(0)` e handler deterministici basati su `Counter`, quindi finiscono in millisecondi e non dipendono dai tempi reali.

## Per andare oltre

Due estensioni che i dispatcher di produzione aggiungono. Prima, logging strutturato a ogni transizione (che lo stream di eventi del loop ti dà già, ma il dispatcher dovrebbe emettere anche gli eventi `dispatch.attempt` e `dispatch.retry`). Seconda, i circuit breaker: dopo N fallimenti in una finestra, uno strumento ottiene un periodo di cool-down in cui i dispatch ritornano subito con `kind="circuit_open"` invece di tentare l'handler. Entrambe si innestano su questo dispatcher senza cambiare il contratto.

La lezione ventiquattro incolla il dispatcher a un agent plan-and-execute, così vedi in movimento tutti e quattro i pezzi.
