# Compromessi tra framework per agent: orchestrazione a grafo, a ruoli e ad attori

> Ogni framework vende la stessa demo (un agent di ricerca costruisce un report) e nasconde lo stesso bug (lo schema dello stato litiga con il livello di orchestrazione). Scegli il framework le cui astrazioni corrispondono alla forma del tuo problema; tutto il resto è codice di collegamento che scrivi due volte.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 11 · 09 (Function Calling), Phase 11 · 16 (LangGraph)
**Time:** ~45 minutes

## Il problema

Hai un compito che richiede più di una chiamata a un LLM. Magari è un workflow di ricerca (pianifica, cerca, riassumi, cita). Magari è una pipeline di code review (analizza il diff, critica, correggi, valida). Magari è un assistente multi-turno che prenota voli, scrive email e compila note spese. Scegli un framework.

Tre giorni dopo scopri che le astrazioni del framework perdono. CrewAI ti dà i ruoli ma ti ostacola quando il "researcher" deve passare un piano strutturato al "writer". AutoGen ti dà la chat tra agent ma non ha uno stato di prima classe, quindi il tuo checkpoint è un pickle di un log di conversazione. LangGraph ti dà un grafo di stato ma ti obbliga a dare un nome a ogni transizione prima di sapere cosa farà l'agent. Agno ti dà un'astrazione a singolo agent che protesta quando provi a diramare su tre worker concorrenti.

La soluzione non è "scegliere il framework migliore". È far corrispondere l'astrazione centrale del framework alla forma del tuo problema. Questa lezione disegna quella mappa.

## Il concetto

![Matrice dei framework per agent: astrazione centrale contro forma del problema](../assets/framework-matrix.svg)

Quattro framework dominano il panorama del 2026. Le loro astrazioni centrali non sono le stesse.

| Framework | Astrazione centrale | Migliore adattamento | Peggiore adattamento |
|-----------|------------------|----------|-----------|
| **LangGraph** | `StateGraph` — stato tipizzato, nodi, archi condizionali, checkpointer. | Workflow con stato esplicito e interruzioni human-in-the-loop; agent di produzione che richiedono debug con time-travel. | Brainstorming libero guidato dai ruoli, dove la topologia è sconosciuta. |
| **CrewAI** | `Crew` — ruoli (obiettivo, backstory), task, processo (sequenziale o gerarchico). | Workflow basati su ruoli o personas con un piano breve, lineare o gerarchico. | Tutto ciò che ha stato oltre la cronologia dei turni della crew; ramificazioni complesse. |
| **AutoGen** | Coppia di `ConversableAgent` — due o più agent che parlano a turno finché non scatta una condizione di uscita. | *Dialogo* multi-agent (insegnante-studente, proponente-critico, attore-revisore) in cui il ragionamento emerge dalla chat. | Workflow deterministici con un DAG noto; tutto ciò che richiede stato durevole tra i riavvii. |
| **Agno** | `Agent` — un singolo LLM + strumenti + memoria, componibile in team. | Agent singoli e team leggeri veloci da costruire; forte multimodalità e driver di storage integrati. | Grafi profondi con ramificazioni esplicite e reducer personalizzati. |

### Cosa significa davvero "astrazione"

L'astrazione centrale di un framework è ciò che disegni alla lavagna quando presenti l'architettura.

- **LangGraph** → disegni un grafo. I nodi sono passi, gli archi sono transizioni e l'oggetto di stato in ogni punto è tipizzato. Il modello mentale è una macchina a stati.
- **CrewAI** → disegni un organigramma. Ogni ruolo ha una descrizione del lavoro e un manager instrada i task. Il modello mentale è un piccolo team di specialisti.
- **AutoGen** → disegni un DM di Slack. Due agent si scambiano messaggi; un terzo si unisce se serve un moderatore. Il modello mentale è la chat.
- **Agno** → disegni un singolo riquadro con gli strumenti appesi. Affianchi più riquadri per fare un team. Il modello mentale è "agent con le batterie incluse".

### La questione dello stato

Lo stato è il punto in cui la maggior parte delle scelte di framework cede in produzione.

- **LangGraph.** Stato tipizzato (`TypedDict` o modello Pydantic), reducer per campo, checkpointer di prima classe (SQLite/Postgres/Redis). Ripresa, interruzione e time-travel sono gratis. *(Vedi Phase 11 · 16.)*
- **CrewAI.** Lo stato scorre come stringhe tra i task tramite il campo `context`, oppure in forma strutturata tramite `output_pydantic`. Nessuno store durevole per crew fornito di serie; ne aggiungi uno tuo se la crew deve sopravvivere a un riavvio.
- **AutoGen.** Lo stato è la cronologia della chat più qualsiasi `context` definito dall'utente. Le trascrizioni delle conversazioni persistono; lo stato arbitrario del workflow no, a meno che tu non scriva degli adapter.
- **Agno.** Driver di storage integrati (SQLite, Postgres, Mongo, Redis, DynamoDB) collegati a un `Agent` tramite `storage=`: le sessioni di conversazione e le memorie dell'utente persistono in automatico. Non è un checkpointer di grafo completo; è uno store di sessioni.

### La questione delle ramificazioni

Ogni agent non banale ramifica. Conta chi decide il ramo.

- **LangGraph** — decidi tu, tramite archi condizionali. Il routing è una funzione Python con rami nominati. I rami sono di prima classe nel grafo compilato; il checkpointer registra quale ramo è stato preso.
- **CrewAI** — decide il manager in modalità gerarchica; in modalità sequenziale decidi tu in fase di costruzione. Il routing è implicito nella lista dei task; non esiste un "if" di prima classe al di fuori del prompt del manager.
- **AutoGen** — decidono gli agent tramite la chat. La ramificazione emerge da chi parla dopo. `GroupChatManager` seleziona il prossimo speaker; puoi scrivere a mano un `speaker_selection_method`, ma il default è guidato dall'LLM.
- **Agno** — l'agent decide in base allo strumento che chiama dopo. I team hanno una modalità coordinator/router/collaborator; la ramificazione oltre questo è responsabilità dello sviluppatore.

### La questione dell'osservabilità

- **LangGraph** — OpenTelemetry tramite LangSmith o qualsiasi exporter OTel. Ogni transizione di nodo è uno span di trace; i checkpoint fanno anche da trace riproducibili. LangSmith è l'opzione di prima parte; anche Langfuse/Phoenix hanno adapter.
- **CrewAI** — OpenTelemetry di prima classe da fine 2025; integrazioni con Langfuse, Phoenix, Opik, AgentOps.
- **AutoGen** — integrazione OpenTelemetry tramite `autogen-core`; AgentOps e Opik hanno connettori. La granularità del tracing è per messaggio dell'agent, non per nodo.
- **Agno** — flag integrato `monitoring=True` più exporter OpenTelemetry; stretta integrazione con Langfuse per le trace di sessione.

### Costo e latenza

Tutti e quattro i framework aggiungono un overhead per chiamata (logica del framework, validazione, serializzazione). Ordine approssimativo di overhead crescente: Agno ≈ LangGraph < CrewAI ≈ AutoGen. La differenza è dominata da quanto routing LLM aggiuntivo fa il framework. Il manager gerarchico di CrewAI spende token per decidere chi va dopo; lo stesso vale per il `GroupChatManager` di AutoGen. LangGraph spende token solo dove scrivi `llm.invoke`. Il percorso a singolo agent di Agno è sottile.

Quando il costo per esecuzione conta, preferisci il routing esplicito (archi di LangGraph, `speaker_selection_method` di AutoGen) al routing scelto dall'LLM.

### Interoperabilità

- **LangGraph** ↔ strumenti, retriever e LLM di **LangChain**. Adapter MCP di prima classe (strumenti importati come server MCP).
- **CrewAI** ↔ gli strumenti ereditano da `BaseTool`; strumenti LangChain, strumenti LlamaIndex e strumenti MCP si adattano tutti. Delega da crew a crew tramite `allow_delegation=True`.
- **AutoGen** → `FunctionTool` incapsula qualsiasi callable Python; adapter MCP disponibile. Forte accoppiamento con l'ecosistema AG2 per i pattern agent-to-agent.
- **Agno** → decoratore `@tool` o sottoclasse di BaseTool; adapter MCP; gli strumenti possono essere condivisi tra agent e team.

## La competenza

> Sai spiegare, in una frase, perché un dato framework è giusto per un dato problema di agent.

Checklist prima di costruire:

1. **Disegna la forma.** È un grafo (stato tipizzato, transizioni con nome)? Un gioco di ruolo (specialisti che si passano il lavoro)? Una chat (agent che parlano finché non hanno finito)? Un singolo agent con strumenti?
2. **Decidi chi ramifica.** Ramificazione decisa dallo sviluppatore → LangGraph. Decisa da un agent manager → CrewAI gerarchico. Emergente dalla chat → AutoGen. Decisa dalle chiamate agli strumenti → Agno.
3. **Controlla il budget di stato.** Ti serve la ripresa da checkpoint? Il time-travel? Interruzioni umane a metà esecuzione? Se sì, LangGraph è la scelta di default; le sessioni di Agno coprono lo stato limitato alla conversazione.
4. **Controlla il budget di costo.** Il routing scelto dall'LLM costa token extra a ogni turno. Se l'agent gira migliaia di volte al giorno, preferisci il routing esplicito.
5. **Metti a budget l'overhead del framework.** Ogni framework è un'altra dipendenza. Se il compito è due chiamate LLM e uno strumento, scrivi 30 righe di Python semplice; nessun framework costa meno di nessun framework.

Rifiuta di prendere un framework prima di poter disegnare il grafo, l'organigramma, la chat o il riquadro dell'agent. Rifiuta di sceglierne uno che ti costringe a lottare con il suo modello di stato per ciò di cui hai davvero bisogno.

## La matrice decisionale

| Forma del problema | Framework preferito | Perché |
|---------------|---------------------|-----|
| DAG di workflow con stato tipizzato, approvazioni umane, lunga durata | LangGraph | Stato, checkpointer, interruzioni e time-travel di prima classe. |
| Pipeline di ricerca / scrittura con ruoli distinti | CrewAI (sequenziale) o sottografi LangGraph | Un ruolo per task è economico da esprimere in CrewAI; passa a LangGraph quando le ramificazioni si complicano. |
| Dialogo proponente-critico o insegnante-studente | AutoGen | La chat a due agent è la sua forma nativa. |
| Singolo agent con strumenti, sessioni, memoria | Agno | Configurazione più sottile, storage e memoria integrati. |
| Migliaia di fanout paralleli con reducer | LangGraph + `Send` | L'unico con un'API di dispatch parallelo di prima classe. |
| Prototipo veloce, nessun impegno verso un framework | Python semplice + SDK del provider | Nessun framework è il framework più veloce. |

```figure
l5-framework-fit
```

## Esercizi

1. **Facile.** Prendi lo stesso compito — "ricerca la sede di Anthropic, scrivi un brief di 200 parole, cita le fonti" — e implementalo in LangGraph (quattro nodi: plan, search, write, cite) e in CrewAI (tre ruoli: researcher, writer, editor). Riporta il costo in token per esecuzione e le righe di codice.
2. **Medio.** Costruisci lo stesso compito in AutoGen (chat researcher ↔ writer, l'editor si unisce tramite `GroupChat`) e in Agno (un singolo agent con `search_tools` e `write_tools`, più uno store di sessioni). Classifica le quattro implementazioni per (a) costo per esecuzione, (b) capacità di riprendere dopo un crash, (c) capacità di inserire un'approvazione umana prima del passo di scrittura.
3. **Difficile.** Costruisci uno script ad albero decisionale `pick_framework.py` che prenda una breve descrizione del problema (JSON: `{has_typed_state, has_roles, has_dialogue, has_parallel_fanout, needs_resume}`) e restituisca una raccomandazione con una giustificazione di una frase. Verificalo su sei casi che progetti tu stesso.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Orchestration | "Come si coordinano gli agent" | Il livello che decide quale nodo/ruolo/agent gira dopo. |
| Durable state | "Riprendere dopo un riavvio" | Stato che sopravvive alla morte del processo, collegato a un checkpoint o a uno store di sessioni. |
| LLM-selected routing | "Lascia decidere al modello" | Un LLM pianificatore sceglie il passo successivo a ogni turno; flessibile, ma paga token a ogni decisione. |
| Explicit routing | "Decide lo sviluppatore" | Una funzione Python o un arco statico sceglie il passo successivo; economico e verificabile. |
| Crew | "Un team CrewAI" | Ruoli + task + processo (sequenziale o gerarchico) legati in un unico oggetto eseguibile. |
| GroupChat | "La chat multi-agent di AutoGen" | Una conversazione gestita tra N agent con un selettore di speaker. |
| Team (Agno) | "Agno multi-agent" | Modalità route / coordinate / collaborate su un insieme di agent. |
| StateGraph | "Il grafo di LangGraph" | Astrazione con stato tipizzato, nodi, archi condizionali e checkpointer. |

## Letture consigliate

- [LangGraph documentation](https://langchain-ai.github.io/langgraph/) — StateGraph, checkpointer, interruzioni, time-travel.
- [CrewAI documentation](https://docs.crewai.com/) — Crew, Flow, Agent, Task, Process.
- [AutoGen documentation](https://microsoft.github.io/autogen/) — ConversableAgent, GroupChat, team, strumenti.
- [Agno documentation](https://docs.agno.com/) — Agent, Team, Workflow, storage, memoria.
- [Anthropic — Building effective agents (Dec 2024)](https://www.anthropic.com/research/building-effective-agents) — libreria di pattern (prompt chaining, routing, parallelizzazione, orchestrator-workers, evaluator-optimizer) indipendente dal framework.
- [Yao et al., "ReAct: Synergizing Reasoning and Acting" (ICLR 2023)](https://arxiv.org/abs/2210.03629) — il loop che ogni framework riveste di altro.
- [Wu et al., "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation" (2023)](https://arxiv.org/abs/2308.08155) — il paper di design di AutoGen.
- [Park et al., "Generative Agents: Interactive Simulacra of Human Behavior" (UIST 2023)](https://arxiv.org/abs/2304.03442) — la base di role-play su cui poggiano gli stack di persona in stile CrewAI.
- Phase 11 · 16 (LangGraph) — il framework con cui questa lezione si confronta.
- Phase 11 · 19 (Reflexion) — un pattern che si mappa bene su LangGraph ma in modo goffo su CrewAI.
- Phase 11 · 22 (Production observability) — come strumentare il framework che scegli.
