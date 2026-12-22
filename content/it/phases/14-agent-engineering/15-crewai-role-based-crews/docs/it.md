# Team di agent basati su ruoli — ruoli, task, processi

> Quattro primitive: Agent, Task, Crew, Process. Due forme di primo livello: le Crew (collaborazione autonoma basata su ruoli) e i Flow (guidati dagli eventi, deterministici). CrewAI è l'implementazione di riferimento del 2026 e la sua documentazione è schietta: "per qualsiasi applicazione pronta per la produzione, parti da un Flow."

**Type:** Learn + Build
**Languages:** Python (with numpy)
**Prerequisites:** Phase 14 · 12 (Workflow Patterns), Phase 14 · 14 (Actor Model)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Nominare le quattro primitive di CrewAI (Agent, Task, Crew, Process) e cosa governa ciascuna.
- Distinguere i processi Sequential, Hierarchical e il Consensus previsto; sceglierne uno per ogni carico di lavoro.
- Distinguere le Crew (autonome, basate su ruoli) dai Flow (guidati dagli eventi, deterministici) e spiegare la raccomandazione della documentazione per la produzione.
- Collegare gli strumenti con il decoratore `@tool` e la sottoclasse `BaseTool`; ragionare su output strutturati rispetto al testo libero.
- Nominare i quattro tipi di memoria di CrewAI e quando ciascuno ripaga.
- Implementare in Python puro una crew di tre agent (researcher, writer, editor) che produce un brief.
- Riconoscere i quattro modi di fallire di CrewAI: prompt-bloat, tassa dell'LLM manager, handoff fragili, Crew-as-prod.

## Il problema

I team che adottano framework multi-agent sbattono contro lo stesso muro. La "collaborazione autonoma" fa un'ottima figura in una demo. Poi un cliente segnala un bug e ti serve un replay deterministico. Oppure l'amministrazione chiede quanto costa per esecuzione una crew instradata da LLM. Oppure chi è di turno deve capire quale agent si è bloccato alle 3 di notte.

Le crew a forma libera instradate da LLM non rispondono bene a nessuna di queste domande. I DAG puri rispondono a tutte, ma perdono la forma esplorativa di cui ha bisogno un agent che fa brainstorming.

La divisione di CrewAI è onesta sul compromesso. Crew per il lavoro collaborativo, basato su ruoli, esplorativo. Flow per la produzione guidata dagli eventi, controllata dal codice, verificabile. Stesso framework, due forme, scegli per ogni superficie.

## Il concetto

### Quattro primitive

La superficie di CrewAI è piccola. Memorizza questo e il resto è configurazione.

- **Agent.** `role + goal + backstory + tools + (optional) llm`. La backstory è portante. Dà forma al tono, al giudizio, al momento in cui l'agent si ferma. Gli strumenti sono funzioni che l'agent può chiamare (più avanti).
- **Task.** `description + expected_output + agent + (optional) context + (optional) output_pydantic`. Un'unità di lavoro riutilizzabile. `expected_output` è il contratto. `context` elenca i task a monte i cui output vengono passati in ingresso. `output_pydantic` impone una forma strutturata.
- **Crew.** Contenitore. Possiede la lista di `agents`, la lista di `tasks`, il `process` e le impostazioni opzionali `memory` + `verbose` + `manager_llm`.
- **Process.** Strategia di esecuzione. Sequential, Hierarchical, Consensus (previsto). Sceglie la forma dell'esecuzione.

Gli agent non si vedono direttamente tra loro. I task fanno riferimento agli agent. La Crew mette in sequenza i task. Il Process decide chi sceglie il task successivo. Questo è l'intero modello mentale.

> **Validated against** CrewAI 0.86 (2026-05). Le versioni più recenti potrebbero rinominare o unire i tipi di processo; controlla la [documentazione dei Process di CrewAI](https://docs.crewai.com/concepts/processes) prima di affidarti a una forma specifica.

### Sequential, Hierarchical e Consensus a confronto

- **Sequential.** I task girano nell'ordine di dichiarazione. L'output del task N è disponibile come `context` per il task N+1. Costo più basso. Più prevedibile. Usalo quando l'ordine è fisso.
- **Hierarchical.** Un Agent manager (chiamata LLM separata) instrada tra gli specialisti. CrewAI crea il manager dalla tua configurazione `manager_llm` oppure da uno predefinito. Il manager sceglie il task successivo a ogni round e può rifiutare o reindirizzare. Usalo quando hai quattro o più specialisti e l'ordine dipende davvero dall'output precedente.
- **Consensus.** Previsto, non ancora implementato nell'API pubblica. La documentazione riserva il nome a un futuro processo basato sul voto. Non farci affidamento oggi.

Hierarchical aggiunge una chiamata LLM per round (il manager) sopra ogni chiamata di specialista. Il costo in token può triplicare su un'esecuzione di cinque passi. Paga solo quando ti serve davvero l'instradamento.

### Crew e Flow

Questa è l'impostazione con cui la documentazione si apre nel 2026.

- **Crew.** Autonomia guidata dall'LLM. Il framework sceglie la forma a runtime. Adatta a: ricerca, brainstorming, prime bozze, ovunque il percorso faccia parte della risposta. Difficile da riprodurre. Difficile da testare. Economica da prototipare.
- **Flow.** Grafo guidato dagli eventi che controlli tu. `@start` segna l'ingresso. `@listen(topic)` segna un passo che scatta quando un altro passo emette quel topic. Ogni passo è Python semplice (può chiamare una Crew al suo interno). Adatto a: produzione. Osservabile. Testabile. Deterministico.

La raccomandazione 2026 della documentazione per la produzione: parti da un Flow. Integra le Crew come chiamate `Crew.kickoff()` dall'interno dei passi del Flow quando l'autonomia si guadagna il suo costo. Il Flow ti dà la traccia di audit, la Crew ti dà l'esplorazione. Componi, non scegliere.

### Integrazione degli strumenti

Tre modi per dare uno strumento a un Agent. Scegli il più semplice che va bene.

1. **Decoratore `@tool`.** Le funzioni pure diventano strumenti. La firma è lo schema; la docstring è la descrizione che vede l'LLM. Ideale per piccoli helper una tantum.

   ```python
   from crewai.tools import tool

   @tool("Search the web")
   def search(query: str) -> str:
       """Return top results for the query."""
       return run_search(query)
   ```

2. **Sottoclasse `BaseTool`.** Strumento basato su classe con schema degli argomenti esplicito, supporto async, retry. Usalo quando lo strumento ha stato (un client, una cache) o richiede argomenti strutturati.

   ```python
   from crewai.tools import BaseTool
   from pydantic import BaseModel

   class SearchArgs(BaseModel):
       query: str
       limit: int = 10

   class SearchTool(BaseTool):
       name = "web_search"
       description = "Search the web and return top results."
       args_schema = SearchArgs

       def _run(self, query: str, limit: int = 10) -> str:
           return self.client.search(query, limit=limit)
   ```

3. **Toolkit integrati.** CrewAI include adapter di prima parte: `SerperDevTool`, `FileReadTool`, `DirectoryReadTool`, `CodeInterpreterTool`, `RagTool`, `WebsiteSearchTool`. Si collegano con un solo import.

Gli output strutturati usano Pydantic. Passa `output_pydantic=MyModel` sul Task. CrewAI valida la risposta dell'LLM rispetto al modello e la corregge oppure riprova. Abbinalo a una stringa `expected_output` precisa. Gli output in testo libero vanno bene per le bozze; gli output strutturati sono ciò che i Flow a valle possono consumare.

### Hook di memoria

CrewAI include quattro tipi di memoria di serie. Si compongono: una Crew può abilitarli tutti e quattro insieme.

> **Validated against** CrewAI 0.86 (2026-05). Le release recenti instradano tutto attraverso un sistema `Memory` unificato che racchiude questi quattro archivi. Il modello concettuale qui sotto resta valido, ma la superficie pubblica delle classi potrebbe ridursi a un unico punto di ingresso `Memory` nelle versioni più nuove; consulta la [documentazione sulla memoria di CrewAI](https://docs.crewai.com/concepts/memory) per l'API corrente.

- **Short-term.** Buffer di conversazione dentro una singola esecuzione. Cancellato alla fine.
- **Long-term.** Persistita tra le esecuzioni. Salvata in un database vettoriale (Chroma di default, sostituibile). Recuperata per similarità con il task corrente.
- **Entity.** Fatti per entità. "Il cliente X ha il piano enterprise." Indicizzata per entità, non per similarità. Sopravvive tra le esecuzioni.
- **Contextual.** Recupero al momento dell'assemblaggio. Estrae la memoria rilevante nell'istante in cui serve all'Agent, senza precaricarla.

Abilita sulla Crew con `memory=True` o con configurazione per tipo. Si appoggia a un provider di embedding che configuri tu (di default OpenAI, sostituibile con uno locale). La memoria è uno dei punti in cui CrewAI si guadagna il posto rispetto a framework più sottili; con LangGraph puro devi collegare ciascuna di queste cose da solo.

### Quando i team basati su ruoli funzionano

- Da tre a sei agent con ruoli nominati e un flusso di lavoro collaborativo. Scrittura, revisione, pianificazione, brainstorming.
- Instradamento in cui il giudizio dell'LLM sul passo successivo fa parte del valore (Hierarchical).
- Ovunque il team preferisca leggere `role + goal + backstory` piuttosto che la definizione di un grafo.

### Quando non funzionano

- DAG deterministici con ordine rigoroso. Usa LangGraph (Lezione 13). La forma a grafo è l'astrazione giusta; l'impostazione per ruoli di CrewAI è solo attrito.
- Budget di latenza sotto il secondo. Hierarchical aggiunge round trip. Anche Sequential serializza prompt che includono backstory e output precedenti.
- Cicli con un singolo agent. Salta il framework; un agent loop (Lezione 1) più un registro degli strumenti è più breve.

La Lezione 28 (Orchestration Patterns) confronta le topologie fianco a fianco. In breve: CrewAI sta nell'angolo "collaborativo basato su ruoli".

### Forma delle dipendenze

Indipendente da LangChain. Python da 3.10 a 3.13. Usa `uv`. Numero di stelle: vedi [crewAIInc/crewAI](https://github.com/crewAIInc/crewAI) (istantanea al 2026-05). L'integrazione con AWS Bedrock è documentata; i benchmark dei vendor riportano un notevole aumento di velocità rispetto a LangGraph su carichi di QA, ma la metodologia (dataset, hardware, metrica di valutazione) non è pubblicata, quindi considera i numeri dei vendor di framework solo come indicativi.

### Dove questo pattern va storto

- **Prompt-bloat dalle backstory.** Una backstory di 2000 parole per agent e una crew di cinque agent bruciano il budget di contesto prima della prima tool call. Tieni le backstory sotto le 200 parole. Riusa le formule tra agent; non ripetere lo stile della casa cinque volte.
- **Tassa in token dell'LLM manager.** Il processo Hierarchical aggiunge una chiamata LLM del manager prima di ogni chiamata di specialista. Su una crew di cinque task sono dieci chiamate LLM invece di cinque, e la chiamata del manager porta l'intera lista dei task più gli output precedenti. Passa a Sequential a meno che l'instradamento non dipenda dall'output.
- **Handoff fragili.** L'`expected_output` del Task N è "an outline". Il Task N+1 lo legge come `context` e prova a parsare tre sezioni. L'LLM ne ha prodotte quattro. L'Agent a valle improvvisa. Si risolve con `output_pydantic` sul Task N, così il Task N+1 legge un oggetto tipizzato, non testo libero.
- **Crew-as-prod.** Una Crew a forma libera messa in produzione senza un Flow che la avvolga. La variabilità dell'output è alta; il replay è impossibile; chi è di turno non può confrontare un'esecuzione cattiva con una buona. Avvolgila in un Flow.

```figure
ae-crew-vs-flow
```

## Costruiscilo

`code/main.py` implementa versioni in Python puro di entrambe le forme più una crew di tre agent. L'unica dipendenza esterna alla libreria standard è numpy, per la similarità simulata.

Struttura:

- Dataclass `Agent`, `Task` che rispecchiano la superficie di CrewAI.
- `SequentialCrew.kickoff(inputs)` esegue i task nell'ordine di dichiarazione, passando gli output come `context`.
- `HierarchicalCrew.kickoff(topic)` aggiunge un Agent manager che sceglie lo specialista successivo a ogni round e si ferma a "done".
- `Flow` con i decoratori `@start` e `@listen(topic)`, un piccolo event loop e una traccia.
- Decoratore `tool(name)` che rispecchia la forma di `@tool` di CrewAI.
- `Memory` con archivi `short_term`, `long_term`, `entity`; la similarità simulata usa numpy.
- Le risposte LLM finte sono stringhe fisse indicizzate da ruolo più prefisso dell'input. Nessuna rete. Deterministico.

Demo concreta: una crew researcher, writer, editor che produce un brief su "agent engineering 2026". Il researcher recupera fonti (simulate). Il writer scrive la bozza. L'editor la rifinisce. La stessa crew gira attraverso un Flow per mostrare la forma deterministica.

Eseguilo:

```bash
python3 code/main.py
```

La traccia copre: crew sequenziale che passa gli output tramite `context`, crew gerarchica con le scelte del manager (researcher, writer, editor, poi "done"), flow che esegue gli stessi tre passi con topic espliciti (`researched`, `drafted`, `edited`), tool call instradate tramite `@tool` e memoria a lungo termine che sopravvive a due kickoff.

La traccia della Crew è fluida; il manager potrebbe in linea di principio riordinare. La traccia del Flow è fissa. Questa scelta è la lezione.

## Usalo

- **CrewAI Flow** per la produzione. Anche quando il Flow è un solo passo che chiama `Crew.kickoff()`. Il Flow dà il confine di audit.
- **CrewAI Crew (Sequential)** per lavoro collaborativo con ordine chiaro, soprattutto prime bozze e cicli di revisione.
- **CrewAI Crew (Hierarchical)** quando l'instradamento dipende dall'output e hai quattro o più specialisti.
- **LangGraph** (Lezione 13) per macchine a stati esplicite, ripresa durevole, ordine rigoroso.
- **AutoGen v0.4** (Lezione 14) per concorrenza e isolamento dei guasti con il modello ad attori.
- **OpenAI Agents SDK** (Lezione 16) per prodotti OpenAI-first con handoff e guardrail.
- **Claude Agent SDK** (Lezione 17) per prodotti Claude-first con subagent e session store.

## Mettilo in produzione

`outputs/skill-crew-or-flow.md` sceglie tra Crew e Flow per un task e prepara l'implementazione minima. Rifiuti netti per Crew senza backstory, Flow senza topic espliciti, Hierarchical con meno di tre specialisti.

## Insidie

- **Backstory come colore.** Dà forma agli output. Prova tre varianti per agent; la varianza è reale. Scegline una, congelala.
- **Saltare `expected_output`.** Senza un contratto per task, i task a valle prendono qualunque cosa l'LLM abbia prodotto. La crew gira; l'audit fallisce.
- **Memoria sempre attiva.** La memoria long-term scrive a ogni esecuzione. Il database vettoriale cresce. Il recupero diventa rumoroso. Limita le scritture ai task in cui il fatto è persistente.
- **Deriva del prompt del manager.** Il prompt del manager di Hierarchical è implicito. Se l'instradamento diventa strano, stampalo in modalità verbose e leggilo.
- **Effetti collaterali degli strumenti nelle Crew.** Una Crew può chiamare uno strumento più volte del previsto. POST, DELETE, pagamenti vanno in un passo di Flow, mai in uno strumento di Crew.

## Esercizi

1. Converti la crew Sequential in un Flow. Conta i punti di contatto in cui la variabilità cala. Annota dove è calata la leggibilità.
2. Aggiungi la entity memory alla crew: i fatti su un cliente persistono tra i kickoff. Verifica che il recupero estragga l'entità giusta.
3. Implementa un processo Hierarchical in cui il manager rifiuta di instradare all'editor finché l'output del writer non ha almeno tre paragrafi. Traccia il retry.
4. Collega una sottoclasse `BaseTool` per una ricerca web (simulata). Confronta la forma della traccia con la versione con il decoratore `@tool`.
5. Aggiungi `output_pydantic=Brief` al task dell'editor, dove `Brief` ha `title`, `summary`, `sections`. Fai produrre al task del writer un JSON malformato una volta; verifica nella traccia il comportamento di retry di CrewAI.
6. Leggi l'introduzione della documentazione di CrewAI. Porta il toy sulla vera API `crewai`. Quali garanzie ha saltato la versione stdlib?
7. Collega AgentOps o Langfuse (Lezione 24) a un'esecuzione reale. Quali tracce ti sei perso nella versione stdlib?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Agent | "Persona" | Role + goal + backstory + tools |
| Task | "Unità di lavoro" | Descrizione + output atteso + assegnatario + output strutturato opzionale |
| Crew | "Team di agent" | Contenitore per Agent + Task + Process |
| Process | "Strategia di esecuzione" | Sequential / Hierarchical / Consensus (previsto) |
| Flow | "Workflow deterministico" | Guidato dagli eventi, controllato dal codice, testabile |
| Backstory | "Prompt della persona" | Dà forma a tono e giudizio dell'Agent |
| `@tool` | "Strumento-funzione" | Decoratore che trasforma una funzione in uno strumento che l'Agent può chiamare |
| `BaseTool` | "Strumento-classe" | Strumento basato su classe con schema degli argomenti, retry, supporto async |
| Entity memory | "Fatti per entità" | Memoria circoscritta a un cliente / account / ticket |
| Long-term memory | "Memoria tra esecuzioni" | Memoria su base vettoriale che sopravvive tra i kickoff |
| Contextual memory | "Recupero just-in-time" | Memoria estratta nel momento in cui serve all'Agent |
| Manager LLM | "Agent router" | LLM aggiuntivo nel processo Hierarchical che sceglie il task successivo |
| `expected_output` | "Contratto del task" | Stringa che dice all'Agent (e all'audit) quale forma restituire |

## Letture consigliate

- [CrewAI docs introduction](https://docs.crewai.com/en/introduction): concetti e percorso di produzione raccomandato
- [CrewAI Flows guide](https://docs.crewai.com/en/concepts/flows): forma guidata dagli eventi, `@start`, `@listen`
- [CrewAI tools reference](https://docs.crewai.com/en/concepts/tools): `@tool`, `BaseTool`, toolkit integrati
- [CrewAI memory](https://docs.crewai.com/en/concepts/memory): short-term, long-term, entity, contextual
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents): quando il multi-agent aiuta e quando no
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview): l'alternativa a macchina a stati
