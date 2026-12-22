# Flusso di controllo plan-execute

> Un piano che non sopravvive a un fallimento è uno script. Uno script che sa rifare il piano è un agent. Costruisci prima il replanner.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 lessons 01-07, Phase 14 lesson 01
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Rappresentare un piano come lista ordinata di passi tipizzati, così l'esecutore può ragionare su avanzamento ed esito.
- Eseguire i passi in sequenza con un passaggio di consegne controllato verso il planner in caso di fallimento.
- Rifare il piano dal cursore corrente con l'errore precedente nel contesto, così il piano successivo è informato.
- Emettere un diff del piano a ogni revisione, così un tracer o una UI a valle possono mostrare perché il piano è cambiato.
- Applicare due budget: un tetto rigido sui passi e un tetto rigido sui replan.

```figure
cg-plan-replan
```

## Plan and execute, non chain-of-thought

Un agent chain-of-thought emette token e lascia che il loop indovini dove finisce la chiamata allo strumento. Un agent plan-and-execute emette prima un piano strutturato, poi esegue ogni passo in modo deterministico. Il piano è un dato che l'harness può ispezionare. L'esecuzione è l'harness che fa passare quel dato attraverso un dispatcher.

Due pezzi. Un planner che produce un piano. Un esecutore che lo esegue. Il lavoro interessante è cosa succede quando l'esecutore incontra un fallimento. Tre opzioni:

```text
1. Abort         (return failed, surface the error)
2. Skip          (mark step failed, continue with the rest)
3. Replan        (hand the error to the planner, get a new plan from the cursor)
```

Il replan è ciò che trasforma uno script in un agent.

## La forma dello Step

```text
Step
  id              : int           (monotonic within a plan revision)
  tool_name       : str
  args            : dict
  expected_outcome: str           (planner's stated success condition)
  result          : Any | None
  error           : str | None
```

`expected_outcome` è una breve frase che il planner emette insieme al passo. L'esecutore non la applica. Serve a due cose: il replanner la legge quando rivede il piano; lo stream di eventi la emette, così un tracer può mostrare "questo passo doveva fare X".

## La forma del planner

```python
def planner(goal: str, history: list[Step], last_error: str | None) -> list[Step]:
    ...
```

Una funzione pura. `goal` è l'obiettivo dell'utente. `history` sono i passi già eseguiti (con risultati ed errori compilati). `last_error` è None alla prima chiamata e il messaggio dell'ultimo fallimento a ogni chiamata successiva. Il planner restituisce il piano successivo a partire dal cursore.

Il planner non conosce l'esecutore. Non conosce i retry. Non conosce i timeout. Produce un piano. Tutto qui.

## L'esecutore

L'esecutore è una piccola macchina a stati. Ogni passo passa dal dispatcher. L'esito è uno di tre: successo, fallimento con possibile replan, fallimento fatale. I fallimenti con replan tornano al planner. I fallimenti fatali (budget superato, tetto di replan raggiunto) restituiscono un risultato di sessione `FAILED`.

```mermaid
stateDiagram-v2
    [*] --> EXEC
    EXEC --> NEXT: success
    NEXT --> EXEC: n+1 < len(plan)
    NEXT --> DONE: n+1 == len(plan)
    EXEC --> REPLAN: failure
    REPLAN --> EXEC: new plan, replans_used < max_replans
    REPLAN --> FAILED: replans_used >= max_replans
    FAILED --> [*]
    DONE --> [*]
```

## Diff del piano alla revisione

Quando il planner restituisce un nuovo piano dopo un fallimento, l'esecutore emette un evento `plan.diff` con tre campi.

```text
removed: list of step ids that were in the old plan and are not in the new
added  : list of step ids in the new plan that were not in the old
revised: list of step ids whose tool_name or args changed
```

Un tracer o una UI possono renderizzarlo come barrato sui passi rimossi e evidenziato su quelli aggiunti. Il punto non è il formato del diff. Il punto è che la revisione è un evento visibile, non una riscrittura silenziosa.

## Due budget, entrambi rigidi

`max_steps` limita le esecuzioni totali di passi nell'intera sessione, replan inclusi. Il valore predefinito è dodici. Anche i tentativi falliti contano. Un piano di cinque passi che fallisce all'ultimo passo ha speso cinque esecuzioni. Se ogni replan ritenta quel passo e ne aggiunge tre nuovi, e l'ultimo passo della prima revisione fallisce di nuovo, il conteggio è nove, e la seconda revisione richiede altri quattro: tredici. L'esecutore esegue il dodicesimo, rifiuta il tredicesimo e restituisce FAILED con motivo `step_budget`.

`max_replans` limita il numero di volte in cui il planner viene chiamato dopo il primo piano. Il valore predefinito è cinque. È il limite più importante. Un planner che restituisce lo stesso piano rotto cinque volte di fila altrimenti girerebbe finché non lo ferma il budget dei passi. Limitare i replan rende il fallimento più veloce e il motivo più chiaro.

## Il planner deterministico di questa lezione

In questa lezione non chiamiamo un modello. La lezione include un planner deterministico che sceglie un piano in base a `last_error`.

```text
last_error is None    -> emit a four-step plan
last_error matches X  -> emit a three-step plan that routes around X
last_error matches Y  -> emit a two-step plan that gives up gracefully
otherwise             -> return [] (signals nothing to replan)
```

Basta per testare il comportamento dell'esecutore su ogni percorso di transizione: successo, replan una volta, replan due volte, esaurimento dei replan ed esaurimento del budget dei passi.

## Forma del risultato

```text
SessionResult
  status      : "completed" | "failed"
  reason      : str     ("goal_met" | "step_budget" | "replan_budget" | "no_plan")
  history     : list[Step]
  revisions   : list[PlanDiff]
  events      : list[Event]
```

Il loop dell'harness della lezione venti può leggerlo direttamente. Il dispatcher della lezione ventitré è ciò che esegue ogni passo. Il registro della lezione ventuno valida gli argomenti di ogni passo. Il trasporto della lezione ventidue esporrebbe l'intero flusso via JSON-RPC a un client del modello.

## Come leggere il codice

`code/main.py` definisce `PlanExecuteAgent`, `Step`, `PlanDiff`, `SessionResult` e il planner deterministico. L'esecutore è un singolo metodo `run(goal)` che restituisce un `SessionResult`. Il diff del piano si calcola confrontando gli id dei passi e le tuple `(tool_name, args)`.

`code/tests/test_agent.py` copre un successo lineare, un fallimento a metà piano che fa replan una volta, l'esaurimento dei replan che restituisce `failed:replan_budget`, l'esaurimento del budget dei passi e il formato dell'evento plan-diff.

## Per andare oltre

Due estensioni che vorrai quando collegherai tutto a un modello reale. Prima, la cache di piani parziali: quando un piano riesce per i primi tre passi su sei e poi fallisce, non vuoi rieseguire i primi tre. L'esecutore tiene già la history; il planner deve solo leggerla. Seconda, i rami paralleli: l'esecutore attuale è strettamente sequenziale. Un planner che emette un ramo indipendente (`gather_step` invece di `next_step`) può eseguire due chiamate agli strumenti in concorrenza attraverso il dispatcher.

Entrambe aggiungono complessità reale. Entrambe sono più facili da aggiungere una volta fissato l'esecutore lineare. Questo è ciò che fa questa lezione.
