# Contratto del loop dell'harness di un agent

> L'harness è l'agent. Il modello è un coprocessore. Questa lezione fissa il contratto del loop in cui puoi collegare qualsiasi modello.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 lessons 01-07, Phase 14 lesson 01
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Specificare il loop di un harness di agent come una macchina a stati deterministica con transizioni esplicite.
- Implementare dieci topic di hook del ciclo di vita in cui gli operatori collegano policy, telemetria e guardrail.
- Definire due pull point in cui il loop restituisce il controllo al chiamante e riprende con un nuovo input.
- Applicare budget per sessione (turni, chiamate agli strumenti, tempo reale) senza lasciare stato parziale al superamento.
- Emettere uno stream tipizzato di undici tipi di evento, così UI e tracer a valle possono sottoscriversi senza ispezionare direttamente il loop.

```figure
cf-loop-contract
```

## Il quadro

Un agent di coding che gira senza supervisione per quaranta turni non è un loop di chat. È una macchina a stati i cui nodi l'operatore può intercettare e i cui archi può controllare. Una volta scritto il contratto, cambiare modelli, strumenti o policy smette di essere un refactoring. Diventa una chiamata di registrazione.

Questa lezione costruisce quel contratto. Definiamo sei stati, dieci topic di hook, due pull point, undici tipi di evento e un envelope di budget. Tutto il resto dell'harness (registro degli strumenti, trasporto JSON-RPC, dispatcher, planner) si innesta su questa forma.

## Gli stati

Il loop ha sei stati. Cinque sono attivi. Uno è terminale.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> PLANNING: run(goal)
    PLANNING --> EXECUTING: plan committed
    EXECUTING --> AWAITING_TOOL: tool_call needed
    AWAITING_TOOL --> REFLECTING: result
    EXECUTING --> REFLECTING: no_tool step done
    REFLECTING --> EXECUTING: next step
    REFLECTING --> PLANNING: replan
    REFLECTING --> DONE: goal_met
    PLANNING --> DONE: no_plan
    DONE --> [*]
```

`IDLE` è l'unico punto di ingresso legale. `DONE` è l'unica uscita legale. `AWAITING_TOOL` è l'unico stato che genera da solo un pull point. Il secondo pull point, `on_pause`, non è uno stato: scatta da qualsiasi stato attivo quando il budget si esaurisce o un hook chiede una revisione. Ogni altra transizione è interna.

La macchina a stati è deterministica. Dato lo stesso log di eventi, l'harness rientra nello stesso stato. Questa proprietà ti permette di rieseguire le sessioni per il debug senza richiamare il modello.

## I topic degli hook

Gli hook sono il punto di innesto dell'operatore nel loop. L'harness emette dieci topic. Ogni topic accetta un numero qualsiasi di sottoscrittori. I sottoscrittori scattano in ordine di registrazione. Un sottoscrittore può modificare il payload, sollevare un'eccezione per interrompere il turno o restituire un sentinel per saltare il passo successivo.

```text
before_plan         after_plan
before_tool_call    after_tool_call
before_step         after_step
on_error
on_pause
on_budget_exceeded
on_complete
```

La forma rispecchia ciò su cui Claude Code, Cursor e OpenCode sono convergiti entro metà 2025. I nomi sono funzionali, non legati a un marchio. Un hook che blocca `rm -rf` sta in `before_tool_call`. Un hook che spedisce uno span OpenTelemetry sta in `after_step`. Un hook che riprende una sessione in pausa sta in `on_pause`.

## I pull point

Il loop cede il controllo due volte. La prima su `AWAITING_TOOL`, quando non può progredire senza il risultato di uno strumento. La seconda su `on_pause`, quando il budget è esaurito o un hook richiede esplicitamente una revisione umana.

Un pull point non è un'eccezione. È un return. Il chiamante ispeziona lo stato dell'harness, recupera ciò che l'harness ha chiesto e chiama `resume(payload)`. L'harness riparte da dove si era fermato. È la stessa forma di un generatore Python. Il trasporto sul pull point è una tua scelta. In una TUI è la pressione di un tasto. Su MCP è `tools/call`. Su una coda è un job poll.

## Lo stream di eventi

Il loop aggiunge eventi a uno stream tipizzato in punti precisi del contratto. Lo stream è append-only e i sottoscrittori possono rieseguire da qualsiasi offset. Gli undici tipi di evento implementati sono:

- `session.start` — emesso una volta quando viene chiamato `run(goal)`
- `plan.draft` — emesso quando il planner restituisce una bozza di piano
- `plan.commit` — emesso dopo che la bozza è confermata come piano attivo
- `step.start` — emesso all'inizio di ogni passo in esecuzione
- `step.end` — emesso alla fine di ogni passo in esecuzione
- `tool.call` — emesso quando un passo che richiede uno strumento cede il controllo al chiamante
- `tool.result` — emesso alla ripresa con il risultato di uno strumento
- `tool.error` — emesso alla ripresa con un errore o quando un hook interrompe la chiamata
- `budget.warn` — emesso quando si raggiunge un limite di budget
- `session.pause` — emesso quando il loop cede il controllo per una pausa (budget o hook)
- `session.complete` — emesso una volta quando il loop raggiunge `DONE`

Gli eventi non duplicano i payload degli hook. Gli hook sono imperativi (modificano, interrompono). Gli eventi sono osservazionali (registrano, spediscono). Trattali come ortogonali.

## L'envelope di budget

Una sessione porta tre limiti. Numero di turni, numero di chiamate agli strumenti, secondi di tempo reale. Ogni turno incrementa i turni di uno. Ogni chiamata a uno strumento incrementa le chiamate di uno. Il tempo reale viene controllato a ogni transizione di stato. Quando si raggiunge un limite qualsiasi, il loop emette `on_budget_exceeded`, emette `budget.warn`, poi passa a `IDLE` con un motivo di budget superato al pull point successivo.

Il budget non è un kill switch. È una cessione di controllo. Il chiamante decide se estendere il budget e riprendere, o chiudere la sessione.

## Cosa non fa questa lezione

Non chiama un modello. Non registra strumenti reali. Non implementa un trasporto. Quelli sono le prossime quattro lezioni. Questa lezione fissa il contratto in modo che le prossime quattro possano innestarsi senza riscriverlo.

Il planner deterministico in `main.py` è un segnaposto. Restituisce un piano fisso di tre passi, due dei quali richiedono il risultato di uno strumento. Il punto è il loop, non il piano.

## Come leggere il codice

`HarnessLoop` è la classe principale. Tiene lo stato, fa scattare gli hook, emette eventi. `Budget` tiene traccia dei limiti. `Event` è l'envelope tipizzato sullo stream. `HookRegistry` è la tabella di dispatch. `_transition` è l'unica funzione che cambia lo stato, quindi gli invarianti della macchina a stati vivono in un solo posto.

Leggi `main.py` dall'alto in basso. Poi leggi `code/tests/test_loop.py`. I test fissano ogni transizione e ogni ordine di scatto degli hook.

## Per andare oltre

La parte più difficile nel costruire un harness in produzione non è la macchina a stati. È rendere il contratto applicabile. Il contratto deve sopravvivere a un hot reload del planner. Deve sopravvivere a uno strumento che restituisce JSON malformato. Deve sopravvivere a un hook che solleva un'eccezione in `before_tool_call` a due terzi di una sessione di quaranta turni. I test di questa lezione esercitano questi casi di errore. Eseguili. Rompili. Aggiungi casi.

La prossima lezione aggiunge il registro degli strumenti. Dopo, il trasporto JSON-RPC. Dopo ancora, il dispatcher. Entro la lezione ventiquattro, il loop in questo file eseguirà un piano reale su strumenti reali con budget reali applicati.
