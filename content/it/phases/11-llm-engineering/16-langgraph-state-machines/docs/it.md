# Macchine a stati per agent: grafi, nodi, checkpoint

> Un loop ReAct scritto a mano è un `while True`. Lo stesso loop scritto come grafo esplicito è qualcosa su cui puoi fare checkpoint, interruzioni, ramificazioni e viaggi nel tempo. L'agent non è cambiato. È cambiato l'harness che lo circonda.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 11 · 09 (Function Calling), Phase 11 · 14 (Model Context Protocol)
**Time:** ~75 minutes

## Il problema

Rilasci un agent con function calling. Funziona per tre turni, poi qualcosa va storto: il modello prova uno strumento che restituisce 500, l'utente cambia idea a metà compito, oppure l'agent decide di rimborsare un ordine senza che un umano dia il via libera. Il loop `while True:` non ha punti di aggancio. Non puoi metterlo in pausa, non puoi riavvolgerlo e non puoi ramificare in "e se il modello avesse scelto l'altro strumento". Nel momento in cui lo porti oltre una demo, l'agent diventa una scatola nera che o ha funzionato o non ha funzionato.

Il passo successivo è ovvio, una volta che lo vedi. L'agent è già una macchina a stati: system prompt più cronologia dei messaggi più chiamate a strumenti in sospeso più l'azione successiva. Rendi esplicita la macchina a stati: nodi per "il modello pensa", "uno strumento viene eseguito", "un umano approva", e archi per le transizioni condizionali tra di essi. Quando il grafo è esplicito, l'harness ottiene quattro cose gratis: checkpointing (salvare lo stato tra un passo e l'altro), interruzioni (pausa per un umano), streaming (token ed eventi intermedi) e time-travel (riavvolgere a uno stato precedente e provare un ramo diverso).

L'implementazione di riferimento di questa astrazione è LangGraph. Non è un framework per agent nel senso di LangChain ("ecco un AgentExecutor, buona fortuna"). È un runtime a grafo con stato di prima classe, persistenza di prima classe e interruzioni di prima classe. Il loop dell'agent è qualcosa che disegni, non che scrivi a mano.

## Il concetto

![StateGraph di LangGraph: nodi, archi e checkpointer](../assets/langgraph-stategraph.svg)

Uno `StateGraph` ha tre elementi.

1. **Stato.** Un dict tipizzato (TypedDict o modello Pydantic) che scorre attraverso il grafo. Ogni nodo riceve lo stato completo e restituisce un aggiornamento parziale, che LangGraph unisce usando un *reducer* per ogni campo: `operator.add` per le liste che devono accumulare, sovrascrittura per default.
2. **Nodi.** Funzioni Python `state -> partial_state`. Ognuna è un passo discreto: "chiama il modello", "esegui gli strumenti", "riassumi".
3. **Archi.** Transizioni tra nodi. Gli archi statici vanno in un solo posto. Gli archi condizionali prendono una funzione router `state -> next_node_name`, così il grafo può ramificare in base all'output del modello.

Compili il grafo. La compilazione fissa la topologia, collega un checkpointer (facoltativo ma essenziale in produzione) e restituisce un oggetto eseguibile. Lo invochi con uno stato iniziale e un `thread_id`. Ogni passo dell'esecuzione salva un checkpoint con chiave `(thread_id, checkpoint_id)`.

### I quattro superpoteri

**Checkpointing.** Ogni transizione di nodo scrive il nuovo stato in uno store (in memoria per i test, Postgres/Redis/SQLite in produzione). Riprendi richiamando il grafo con lo stesso `thread_id`. Il grafo riparte da dove si era fermato.

**Interruzioni.** Marca un nodo con `interrupt_before=["human_review"]` e l'esecuzione si ferma prima che quel nodo giri. Lo stato persiste. La tua API risponde all'utente con "in attesa di approvazione". Una richiesta successiva allo stesso `thread_id` con `Command(resume=...)` riprende l'esecuzione. La documentazione attuale di LangGraph descrive anche una chiamata dinamica `interrupt()` posta dentro un nodo, e scrive il saver in memoria come `InMemorySaver`; `MemorySaver`, usato più sotto, è la stessa classe con il suo nome precedente.

**Streaming.** `graph.stream(state, mode="updates")` produce i delta di stato man mano che avvengono. `mode="messages"` fa lo streaming dei token dell'LLM dentro i nodi del modello. `mode="values"` produce snapshot completi. Scegli tu cosa mostrare nella tua UI.

**Time-travel.** `graph.get_state_history(thread_id)` restituisce il log completo dei checkpoint. Passa un qualsiasi `checkpoint_id` precedente a `graph.invoke` e fai un fork da quel punto. Ottimo per il debug ("e se il modello avesse scelto lo strumento B?") e per i test di regressione che riproducono trace di produzione.

### I reducer sono il punto centrale

Ogni campo di stato ha un reducer. La maggior parte dei default va bene: un nuovo valore sovrascrive il vecchio. Ma le liste di messaggi hanno bisogno di `operator.add`, così i nuovi messaggi si accodano invece di sostituire. Gli archi paralleli uniscono i loro aggiornamenti tramite il reducer. Se due nodi aggiornano entrambi `messages` e hai dimenticato `Annotated[list, add_messages]`, vince il secondo in silenzio e perdi metà del turno. Il reducer è l'unica cosa sottile della libreria; se lo fai bene, il resto si compone da solo.

### Il grafo ReAct in quattro nodi

Un agent ReAct di produzione è fatto di quattro elementi e due archi:

1. `agent` — chiama l'LLM con la cronologia dei messaggi corrente. Restituisce il messaggio dell'assistente (che può contenere tool_calls).
2. `tools` — esegue le tool_calls nell'ultimo messaggio dell'assistente, accoda i risultati degli strumenti come messaggi di tipo tool.
3. Un arco condizionale da `agent` che instrada a `tools` se l'ultimo messaggio ha tool_calls, altrimenti a `END`.
4. Un arco statico da `tools` di nuovo ad `agent`.

Ecco tutto. Ottieni il loop ReAct completo (Thought → Action → Observation → Thought → …) con checkpointing, interruzioni e streaming, in circa 40 righe di codice.

### StateGraph contro Send (fanout)

`Send(node_name, state)` permette a un nodo di inviare sottografi in parallelo. Esempio: l'agent decide di interrogare tre retriever insieme. Ogni `Send` avvia un'esecuzione parallela del nodo di destinazione; i loro output si uniscono tramite il reducer dello stato. È così che LangGraph esprime il pattern orchestrator-workers senza primitive di threading.

### Sottografi

Un grafo compilato può essere un nodo in un altro grafo. Il grafo esterno vede un singolo nodo; il grafo interno ha il proprio stato e i propri checkpoint. È così che i team costruiscono agent supervisor-worker: il grafo supervisore instrada l'intento dell'utente a un sottografo worker per dominio.

```figure
l5-state-graph-ledger
```

## Costruiscilo

### Passo 1: stato e nodi

```python
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def agent_node(state: State) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: State) -> str:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END

tool_node = ToolNode(tools=[search_web, read_file])

graph = StateGraph(State)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")

app = graph.compile(checkpointer=MemorySaver())
```

`add_messages` è il reducer che fa accumulare la lista dei messaggi invece di sovrascriverla. Dimenticarlo è il bug più comune in LangGraph.

### Passo 2: esegui con un thread

```python
config = {"configurable": {"thread_id": "user-42"}}
for event in app.stream(
    {"messages": [HumanMessage("find the Anthropic headquarters address")]},
    config,
    stream_mode="updates",
):
    print(event)
```

Ogni aggiornamento è un dict `{node_name: state_delta}`. Il tuo frontend può inoltrarli alla UI, così gli utenti vedono "l'agent sta pensando… chiama search_web… risultato ottenuto… sta rispondendo."

### Passo 3: aggiungi un'interruzione human-in-the-loop

Marca un nodo in modo che l'esecuzione si metta in pausa prima che giri.

```python
app = graph.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["tools"],  # pause before every tool call
)

state = app.invoke({"messages": [HumanMessage("delete the production database")]}, config)
# state["__interrupt__"] is set. Inspect proposed tool calls.
# If approved:
from langgraph.types import Command
app.invoke(Command(resume=True), config)
# If denied: write a rejection message and resume
app.update_state(config, {"messages": [AIMessage("Blocked by human reviewer.")]})
```

Lo stato, il checkpoint e il thread persistono tutti attraverso l'interruzione. Nulla resta in memoria se non durante l'esecuzione.

### Passo 4: time-travel per il debug

```python
history = list(app.get_state_history(config))
for snapshot in history:
    print(snapshot.values["messages"][-1].content[:80], snapshot.config)

# Fork from a prior checkpoint
target = history[3].config  # three steps back
for event in app.stream(None, target, stream_mode="values"):
    pass  # replay from that point forward
```

Passare `None` come input riproduce dal checkpoint indicato; passare un valore lo accoda come aggiornamento allo stato di quel checkpoint prima di riprendere. È così che riproduci una brutta esecuzione dell'agent senza rieseguire l'intera conversazione.

### Passo 5: sostituisci il checkpointer per la produzione

```python
from langgraph.checkpoint.postgres import PostgresSaver

with PostgresSaver.from_conn_string("postgresql://...") as checkpointer:
    checkpointer.setup()
    app = graph.compile(checkpointer=checkpointer)
```

SQLite, Redis e Postgres sono forniti. `MemorySaver` è per i test. Tutto ciò che deve persistere tra i riavvii richiede uno store vero.

## La competenza

> Costruisci gli agent come grafi, non come loop `while True`.

Prima di prendere LangGraph, fai un design di 60 secondi:

1. **Dai un nome ai nodi.** Ogni decisione discreta o azione con effetti collaterali è un nodo. "L'agent pensa", "lo strumento gira", "il revisore approva", "la risposta va in streaming". Se non riesci a elencarli, il compito non ha ancora la forma di un agent.
2. **Dichiara lo stato.** Un TypedDict minimo con un reducer per ogni campo lista. Non infilare tutto in `messages`; porta i campi specifici del compito (un `plan` di lavoro, un contatore `budget`, una lista `retrieved_docs`) al livello superiore.
3. **Disegna gli archi.** Statici, a meno che il passo successivo non dipenda dall'output del modello. Ogni arco condizionale ha bisogno di una funzione router con rami nominati.
4. **Scegli subito un checkpointer.** `MemorySaver` per i test, Postgres/Redis/SQLite per tutto il resto. Non rilasciare senza: nessun checkpointer significa nessuna ripresa, nessuna interruzione, nessun time-travel.
5. **Decidi le interruzioni prima che gli strumenti girino, non dopo.** Le approvazioni vanno sull'arco in ingresso a un nodo con effetti collaterali, così puoi annullare prima del danno; la validazione va sull'arco in uscita dal modello, così puoi rifiutare le chiamate sbagliate a basso costo.
6. **Fai streaming per default.** `mode="updates"` per la UI, `mode="messages"` per lo streaming a livello di token dentro i nodi del modello, `mode="values"` per gli snapshot completi durante la valutazione.

Rifiuta di rilasciare un agent LangGraph che non ha un checkpointer. Rifiuta di rilasciarne uno che interrompe *dopo* l'effetto collaterale. Rifiuta di rilasciare un campo `messages` senza `add_messages` come reducer.

## Esercizi

1. **Facile.** Implementa il grafo ReAct a quattro nodi qui sopra con uno strumento calcolatrice e uno di ricerca web. Verifica che `list(app.get_state_history(config))` restituisca almeno quattro checkpoint per una conversazione di due turni.
2. **Medio.** Aggiungi un nodo `planner` che gira prima di `agent` e scrive nello stato un `plan: list[str]` strutturato. Fai in modo che `agent` segni come completati i passi del piano. Fai fallire il test se `plan` va perso dopo una ripresa da checkpoint (reducer sbagliato).
3. **Difficile.** Costruisci un grafo supervisore che instrada tra tre sottografi (`researcher`, `writer`, `reviewer`) usando `Send`. Ogni sottografo ha il proprio stato e il proprio checkpointer. Aggiungi `interrupt_before=["writer"]` sul grafo esterno, così un umano può approvare il brief di ricerca. Conferma che il time-travel da un checkpoint precedente riesegue solo il ramo biforcato.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| StateGraph | "Il grafo di LangGraph" | L'oggetto builder a cui aggiungi nodi e archi prima della compilazione. |
| Reducer | "Come si unisce il campo" | Una funzione `(old, new) -> merged` applicata quando un nodo restituisce un aggiornamento per quel campo; il default è la sovrascrittura, `add_messages` accoda. |
| Thread | "L'ID di una conversazione" | Una stringa `thread_id` che delimita tutti i checkpoint di una sessione. |
| Checkpoint | "Uno stato in pausa" | Uno snapshot persistito dell'intero stato del grafo dopo una transizione di nodo, con chiave `(thread_id, checkpoint_id)`. |
| Interrupt | "Pausa per un umano" | `interrupt_before` / `interrupt_after` fermano l'esecuzione al confine di un nodo; si riprende con `Command(resume=...)`. |
| Time-travel | "Fork da un passo precedente" | `graph.invoke(None, config_with_old_checkpoint_id)` riproduce da quel checkpoint in avanti. |
| Send | "Invio parallelo di sottografi" | Un costruttore che un nodo può restituire per avviare N esecuzioni parallele di un nodo di destinazione. |
| Subgraph | "Un grafo compilato come nodo" | Uno StateGraph compilato usato come nodo in un altro grafo; mantiene il proprio ambito di stato. |

## Letture consigliate

- [LangGraph documentation](https://langchain-ai.github.io/langgraph/) — riferimento canonico per StateGraph, reducer, checkpointer e interruzioni.
- [LangGraph concepts: state, reducers, checkpointers](https://langchain-ai.github.io/langgraph/concepts/low_level/) — il modello mentale usato in questa lezione, direttamente dalla fonte.
- [LangGraph Persistence and Checkpoints](https://langchain-ai.github.io/langgraph/concepts/persistence/) — il dettaglio sugli store Postgres/SQLite/Redis, i namespace dei checkpoint e i thread ID.
- [LangGraph Human-in-the-loop](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/) — `interrupt_before`, `interrupt_after`, `Command(resume=...)` e il pattern di modifica dello stato.
- [Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (ICLR 2023)](https://arxiv.org/abs/2210.03629) — il pattern che ogni agent LangGraph implementa; leggilo per la logica della traccia di ragionamento.
- [Anthropic — Building effective agents (Dec 2024)](https://www.anthropic.com/research/building-effective-agents) — quali forme di grafo (chain, router, orchestrator-workers, evaluator-optimizer) preferire e quando.
- Phase 11 · 09 (Function Calling) — la primitiva di chiamata agli strumenti che ogni nodo agent di LangGraph riutilizza.
- Phase 11 · 14 (Model Context Protocol) — scoperta di strumenti esterni che si collega a un `ToolNode` di LangGraph tramite l'adapter MCP.
- Phase 11 · 17 (Agent framework tradeoffs) — quando scegliere LangGraph al posto di CrewAI, AutoGen o Agno.
