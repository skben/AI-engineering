# Il pattern Supervisor / Orchestrator-Worker

> Un agent principale pianifica e delega; worker specializzati eseguono in contesti paralleli e riportano i risultati. È il pattern alla base del sistema Research di Anthropic (Claude Opus 4 come lead, Sonnet 4 come subagent), misurato a +90.2% rispetto a un singolo Opus 4 sulle eval interne di ricerca. Il post di engineering di Anthropic riporta che l'80% della varianza su BrowseComp è spiegato dal solo utilizzo di token — il multi-agent vince in gran parte perché ogni subagent ottiene una finestra di contesto nuova. Questa lezione costruisce il pattern supervisor a partire dalle primitive e copre le lezioni di engineering del 2026 tratte dai deployment in produzione.

**Type:** Learn + Build
**Languages:** Python (stdlib, `threading`), TypeScript
**Prerequisites:** Phase 16 · 04 (Primitive Model)
**Time:** ~75 minutes

## Problema

La ricerca è il compito prototipico su cui i sistemi a singolo agent falliscono. Chiedi "cosa è cambiato nei sistemi multi-agent tra il 2023 e il 2026?" Un singolo agent legge cinque paper in sequenza, riempie metà del suo contesto con il loro testo, e poi deve ragionare su tutti insieme. Quando arriva al quinto ha dimenticato il primo. Non può parallelizzare.

Il pattern supervisor risolve il problema: un agent principale pianifica la ricerca, delega ogni sotto-domanda a un worker e sintetizza. Ogni worker ottiene la propria finestra da 200k token per una domanda circoscritta. Il lead non vede mai i paper grezzi — solo i riepiloghi dei worker.

Il sistema Research di Anthropic in produzione riporta +90.2% sulle eval interne di ricerca rispetto a un singolo Opus 4. Lo stesso post nota che l'80% della varianza di BrowseComp è spiegato dal *solo utilizzo di token*. Il contesto nuovo per ogni subagent è il meccanismo principale.

## Concetto

### Il pattern

```
                 ┌──────────────┐
                 │   Lead       │  plans, decomposes,
                 │  (Opus 4)    │  synthesizes
                 └──┬────┬───┬──┘
                    │    │   │
            ┌───────┘    │   └───────┐
            ▼            ▼           ▼
      ┌─────────┐  ┌─────────┐  ┌─────────┐
      │ Worker1 │  │ Worker2 │  │ Worker3 │
      │(Sonnet) │  │(Sonnet) │  │(Sonnet) │
      └─────────┘  └─────────┘  └─────────┘
         fresh       fresh        fresh
         context     context      context
```

Il lead non legge mai i materiali grezzi. I worker non vedono il lavoro l'uno dell'altro finché il lead non sintetizza. Ogni freccia è un handoff con un artifact circoscritto.

### Perché vince

Tre meccanismi:

1. **Contesto nuovo per ogni subagent.** Un worker che esplora "l'eredità di FIPA-ACL" non si porta dietro i 40k token che il lead ha speso nella pianificazione. Ottiene una finestra da 200k per una domanda.
2. **Specializzazione tramite prompt.** Il prompt del lead è "scomponi e sintetizza," non "fai ricerca." Il prompt di ogni worker è circoscritto: "scopri cosa è cambiato in X." Prompt focalizzati producono output focalizzati.
3. **Parallelismo.** I worker girano in concorrenza. Il tempo reale è circa `max(worker_times) + plan + synthesis`, non `sum(worker_times)`.

### Lezioni di engineering (Anthropic 2025)

Il post di Anthropic elenca diverse lezioni di produzione ancora valide nel 2026:

- **Dimensiona lo sforzo sulla complessità della query.** Query semplici: un agent, 3-10 tool call. Query complesse: più di 10 agent. A stimarlo deve essere il lead, non chi chiama.
- **Prima ampio, poi stretto.** Scomponi prima in sotto-domande ampie, poi avvia più worker per ogni sotto-domanda se la risposta merita approfondimento.
- **Rainbow deployment.** Gli agent sono di lunga durata e con stato. Il blue-green tradizionale non funziona. Anthropic usa il rainbow: rollout graduale delle nuove versioni mentre le vecchie si esauriscono.
- **L'uso di token domina.** Il multi-agent costa ~15× i token del singolo agent. Usalo solo quando il valore del compito giustifica il costo.

### La svolta graph-native

LangGraph aveva inizialmente rilasciato una libreria `langgraph-supervisor` con un helper di alto livello `create_supervisor`. Nel 2025 LangChain ha spostato la raccomandazione verso l'implementazione del pattern supervisor direttamente via tool calling, perché le tool call danno più controllo su *cosa vede il supervisor* (context engineering). La libreria funziona ancora; la documentazione ora raccomanda la forma con tool calling.

### Le modalità di fallimento

- **Il lead allucina il piano.** Se il lead genera sotto-domande che non scompongono la domanda reale, i worker fanno ricerca precisa sul bersaglio sbagliato.
- **I worker esplorano troppo.** Senza confini di scope espliciti, i worker si allontanano dalla sotto-domanda assegnata e inquinano il passo di sintesi.
- **Conflitti di sintesi.** Due worker restituiscono fatti contraddittori. Il lead deve o richiedere di nuovo (aggiungendo un round) o annotare esplicitamente il disaccordo. Scegliere in silenzio un lato è il fallimento peggiore: l'utente non sa mai che c'è stato un disaccordo.

### Quando il supervisor è sbagliato

- **Compiti sequenziali.** Se il passo 2 ha letteralmente bisogno dell'output del passo 1, il parallelismo non porta nulla. Usa una pipeline (CrewAI Sequential, grafo lineare di LangGraph).
- **Query semplici.** Un singolo agent le gestisce più in fretta e a minor costo. Usa il controllo "scale effort" del lead prima di avviare i worker.
- **Determinismo rigoroso.** Il supervisor usa una delega selezionata da LLM. I grafi statici sono migliori quando audit e replay contano più dell'adattabilità.

```figure
supervisor-hierarchy
```

## Costruiscilo

`code/main.py` implementa un supervisor con tre worker paralleli usando `threading`. Il lead scompone una query in sotto-domande, i worker girano in concorrenza su ciascuna sotto-domanda e il lead sintetizza. Nessun vero LLM — i worker sono scriptati per simulare fetch-e-riassunto.

Struttura principale:

- `Lead.plan(query)` divide una query in 3 sotto-domande.
- `Worker.run(sub_q)` restituisce un riassunto finto (in produzione potrebbe essere qualunque agent che usa strumenti).
- `Lead.run(query)` avvia i worker in thread, fa il join e sintetizza.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

L'output mostra il piano, le tracce dei worker paralleli con timestamp di inizio/fine e la sintesi finale. Puoi vedere i vantaggi in tempo reale: tre worker da 0.3 secondi girano in ~0.35 secondi, non 0.9.

## Usalo

`outputs/skill-supervisor-designer.md` prende una query utente e produce un design del pattern supervisor: system prompt del lead, ruoli dei worker, regole di scomposizione in sotto-domande e template di sintesi. Usalo prima di costruire un nuovo sistema di agent in stile ricerca.

## Mettilo in produzione

Checklist prima di fare il deploy di un pattern supervisor:

- **Abbinamento dei modelli.** Lead su un modello di fascia reasoning (classe Opus, classe `o3`). Worker su un modello più veloce ed economico (Sonnet, `o4-mini`).
- **Timeout dei worker.** Qualunque worker che superi 2× il tempo mediano viene terminato; il lead o lo riavvia con uno scope più stretto o procede senza.
- **Tetto di token per worker.** Un limite rigido (diciamo 10× l'input di sintesi previsto) impedisce a un worker fuori controllo di far saltare il budget.
- **Osservabilità.** Traccia il piano del lead, le tool call di ogni worker e la sintesi. È la base di qualunque debug a posteriori.
- **Rainbow rollout.** Agent di lunga durata con stato richiedono una transizione graduale tra versioni, non uno scambio a caldo.

## Esercizi

1. Esegui `code/main.py`, poi modifica il lead perché avvii 5 worker invece di 3. Osserva l'effetto sul tempo reale. A quale numero di worker l'overhead di avvio supera il risparmio del parallelismo in questa demo?
2. Implementa un timeout dei worker: termina qualunque worker che giri per più di 0.5 secondi e fai sintetizzare al lead i risultati rimanenti. Quale osservabilità ti serve per sapere che un worker è stato interrotto?
3. Aggiungi un passo di rilevamento dei conflitti alla sintesi del lead: se due worker restituiscono risposte contraddittorie, il lead annota il disaccordo invece di sceglierne una. Come rilevi una contraddizione senza chiamare un LLM?
4. Leggi il post di engineering di Anthropic sul sistema Research. Elenca tre pratiche che questa demo giocattolo dovrebbe adottare per girare in produzione.
5. Confronta `create_supervisor` di LangGraph (legacy) con la nuova raccomandazione basata su tool calling. Quale ti dà un controllo migliore su ciò che il supervisor vede? Perché Anthropic passa esplicitamente alla sintesi solo le sotto-risposte e non il contesto grezzo dei worker?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Supervisor | "Agent principale" | Un agent orchestrator che pianifica, delega e sintetizza. Non fa il lavoro da sé. |
| Worker | "Subagent" | Un agent focalizzato invocato dal supervisor con scope ristretto e una propria finestra di contesto. |
| Orchestrator-worker | "Pattern supervisor" | La stessa cosa con un nome diverso. La letteratura del 2026 usa entrambi. |
| Contesto nuovo | "Finestra pulita" | Il contesto di un worker parte dal suo system prompt e dalla domanda assegnata, non dalla cronologia del lead. |
| Rainbow deployment | "Rollout graduale" | Gli agent di lunga durata con stato richiedono uno svuotamento e una sostituzione versionati, non il blue-green. |
| Dominanza dei token | "Il contesto è la variabile" | L'80% della varianza nelle eval di ricerca deriva dal totale di token usati, non dalla scelta del modello, secondo Anthropic. |
| Scale effort | "Adatta il numero di agent alla complessità" | Il lead stima la difficoltà della query e avvia 1 oppure più di 10 worker di conseguenza. |
| Conflitto di sintesi | "I worker non concordano" | Due worker restituiscono fatti contraddittori; il lead deve far emergere il disaccordo, non sceglierne uno in silenzio. |

## Letture consigliate

- [Anthropic engineering — How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) — il riferimento di produzione per il pattern supervisor
- [LangGraph workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — il supervisor con tool calling è ora la forma raccomandata
- [LangGraph supervisor reference](https://reference.langchain.com/python/langgraph-supervisor) — l'helper legacy, ancora usato in produzione nel 2026
- [OpenAI cookbook — Orchestrating Agents: Routines and Handoffs](https://developers.openai.com/cookbook/examples/orchestrating_agents) — variante di supervisor basata su handoff
