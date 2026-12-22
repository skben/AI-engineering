# Orchestrazione con grafi a stato — esecuzione durevole e checkpoint

> L'agent è una macchina a stati; i nodi sono funzioni; gli archi sono transizioni; lo stato viene salvato in un checkpoint dopo ogni nodo. Riprendi da qualsiasi errore dall'ultimo checkpoint riuscito. LangGraph è il riferimento 2026 per questo modello di orchestrazione stateful a basso livello.

**Type:** Learn + Build
**Languages:** Python (stdlib)
**Prerequisites:** Phase 14 · 01 (Agent Loop), Phase 14 · 12 (Workflow Patterns)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Descrivere il modello di base di LangGraph: macchina a stati con stato tipizzato, nodi-funzione, archi condizionali e checkpoint dopo ogni nodo.
- Nominare le quattro capacità evidenziate dalla documentazione: esecuzione durevole, streaming, human-in-the-loop, memoria completa.
- Spiegare le tre topologie di orchestrazione supportate da LangGraph: supervisor, peer-to-peer (swarm), gerarchica (sottografi annidati).
- Implementare un grafo a stato con sola stdlib, con stato tipizzato, archi condizionali e un ciclo di checkpoint/ripresa.

## Il problema

Agent e workflow condividono un problema: quando un'esecuzione di 40 passi fallisce al passo 38, vuoi riprendere dal passo 38, non ricominciare da capo. I modelli di stato di seconda classe costringono chi gestisce il sistema a inventare retry attorno a una libreria che presume esecuzioni sempre nuove.

La risposta di design di LangGraph: lo stato è un oggetto tipizzato di prima classe, le mutazioni sono esplicite e i checkpoint vengono salvati dopo ogni nodo. La ripresa è una chiamata a `load_state(session_id)`.

## Il concetto

### Il grafo

Un grafo è definito da:

- **Tipo di stato.** Un dict tipizzato (o un modello Pydantic) che ogni nodo legge e modifica.
- **Nodi.** Funzioni pure `(state) -> state_update`. Gli aggiornamenti vengono fusi nello stato dopo il return.
- **Archi.** Transizioni condizionali o dirette tra i nodi.
- **Ingresso e uscita.** I nodi sentinella `START` e `END` segnano il confine.

Esempio: un agent con i nodi `classify`, `refund`, `bug`, `sales`, `done` — un workflow di routing espresso come grafo.

### Esecuzione durevole

Dopo che ogni nodo ha restituito il risultato, il runtime serializza lo stato e lo scrive in un checkpointer (SQLite, Postgres, Redis, personalizzato). In caso di errore al passo N, il runtime può eseguire `resume(session_id)` e ripartire dal passo N+1 con lo stato esatto.

La documentazione di LangGraph evidenzia esplicitamente utenti in produzione per cui questo conta: Klarna, Uber, J.P. Morgan. Il punto non è la forma del grafo; è che la forma del grafo unita al checkpointing rende economico il recupero.

### Streaming

Ogni nodo può emettere output parziale. Il grafo invia al chiamante eventi con i delta per nodo, così le UI si aggiornano mentre il grafo gira.

### Human-in-the-loop

Ispezioni e modifichi lo stato tra un nodo e l'altro. Implementazioni: metti in pausa prima di un nodo critico, mostra lo stato a una persona, accetta le modifiche, riprendi. Il checkpointer rende tutto semplice perché lo stato è già serializzato.

### Memoria

A breve termine (dentro un'esecuzione — la cronologia della conversazione nello stato) e a lungo termine (tra esecuzioni — persistente tramite il checkpointer più un archivio separato a lungo termine). LangGraph si integra con sistemi di memoria esterni (Mem0, personalizzati) tramite strumenti.

### Tre topologie

1. **Supervisor.** Un LLM router centrale smista il lavoro a subagent specializzati. `create_supervisor()` in `langgraph-supervisor` (anche se nel 2026 il team LangChain raccomanda di farlo direttamente tramite tool call, per avere più controllo sul contesto).
2. **Swarm / peer-to-peer.** Gli agent si passano il lavoro direttamente tramite una superficie di strumenti condivisa. Nessun router centrale.
3. **Gerarchica.** Supervisor che gestiscono sub-supervisor, implementata come sottografi annidati.

### Dove questo pattern va storto

- **Checkpoint troppo piccoli.** Salvare solo i turni di conversazione lascia irrecuperabili lo stato degli strumenti e le scritture in memoria. Va serializzato lo stato completo.
- **Nodi non deterministici.** La ripresa presume che gli stessi input di un nodo producano lo stesso aggiornamento di stato. Seed casuali, orologio di sistema e API esterne vanno catturati.
- **Uso eccessivo di archi condizionali.** Un grafo in cui ogni arco è condizionale è una macchina a stati su cui non si riesce a ragionare. Preferisci catene lineari con qualche ramificazione occasionale.

```figure
langgraph-state
```

## Costruiscilo

`code/main.py` implementa un grafo a stato con la sola stdlib:

- `State` — un dict tipizzato con `messages`, `step`, `route`, `output`, `human_approval`.
- `Node` — callable che riceve lo stato e restituisce un dict di aggiornamento.
- `StateGraph` — nodi + archi + archi condizionali + esecuzione + ripresa.
- `SQLiteCheckpointer` (finto, in memoria) — serializza lo stato dopo ogni nodo; `load(session_id)` lo ripristina.
- Un grafo dimostrativo: classify -> branch(refund / bug / sales) -> human gate -> send.

Eseguilo:

```
python3 code/main.py
```

La traccia mostra la prima esecuzione che fallisce al human gate, la persistenza e poi la ripresa che produce l'output finale.

## Usalo

- **LangGraph** — il riferimento, pronto per la produzione. Usa `create_react_agent` (deprecato dalla LangGraph 1.0 in favore di `langchain.agents.create_agent`), `create_supervisor`, oppure costruisci il tuo grafo.
- **AutoGen v0.4** (Lezione 14) — alternativa basata sul modello ad attori per scenari ad alta concorrenza.
- **Claude Agent SDK** (Lezione 17) — harness gestito con session store integrato.
- **Personalizzato** — quando ti serve un controllo esatto sulla forma dello stato o sul backend del checkpointer.

## Mettilo in produzione

`outputs/skill-state-graph.md` genera un grafo a stato in stile LangGraph in qualsiasi runtime di destinazione, con checkpointing e ripresa già collegati.

## Esercizi

1. Aggiungi un arco condizionale da `classify` a `end` quando la confidenza della classificazione è sotto una soglia. Riprendi l'esecuzione dopo che una persona ha impostato `route` a mano.
2. Sostituisci il finto SQLite con un vero checkpointer SQLite. Misura l'overhead di serializzazione per passo.
3. Implementa archi paralleli: due nodi girano in concorrenza e vengono fusi da un reducer personalizzato. Cosa ti dà lo stato immutabile in questo caso?
4. Leggi il riferimento di `langgraph-supervisor`. Porta il toy su `create_supervisor`. Confronta la forma delle tracce.
5. Aggiungi lo streaming: ogni nodo emette lo stato parziale mentre gira. Stampa i delta man mano che arrivano.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| State graph | "Agent come macchina a stati" | Stato tipizzato + nodi + archi + reducer |
| Checkpointer | "Backend di persistenza" | Serializza lo stato dopo ogni nodo; abilita la ripresa |
| Reducer | "Fusore di stato" | Funzione che combina lo stato corrente con l'aggiornamento di un nodo |
| Conditional edge | "Ramo" | Arco scelto da una funzione dello stato |
| Subgraph | "Grafo annidato" | Un grafo usato come nodo dentro un altro grafo |
| Durable execution | "Riprendere dopo un errore" | Ripartire dall'ultimo nodo riuscito con lo stato esatto |
| Supervisor | "LLM router" | Dispatcher centrale per subagent specializzati |
| Swarm | "Agent P2P" | Gli agent si passano il lavoro tramite strumenti condivisi; nessun router centrale |

## Letture consigliate

- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) — la documentazione di riferimento
- [langgraph-supervisor reference](https://reference.langchain.com/python/langgraph/supervisor/) — API del pattern supervisor
- [AutoGen v0.4, Microsoft Research](https://www.microsoft.com/en-us/research/articles/autogen-v0-4-reimagining-the-foundation-of-agentic-ai-for-scale-extensibility-and-robustness/) — alternativa basata sul modello ad attori
- [Claude Agent SDK overview](https://platform.claude.com/docs/en/agent-sdk/overview) — session store e subagent
