# Il modello ad attori per gli agent — messaggi asincroni e runtime tipizzati

> Gli agent come attori: scambio asincrono di messaggi, handler guidati dagli eventi, isolamento dei guasti, concorrenza naturale. AutoGen v0.4 (Microsoft Research, gen 2025) ha riprogettato l'orchestrazione degli agent attorno a questo modello; il framework è ora in modalità manutenzione, con Microsoft Agent Framework (public preview a ott 2025) come successore pronto per la produzione.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 01 (Agent Loop), Phase 14 · 12 (Workflow Patterns)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Descrivere il modello ad attori: agent come attori, messaggi come unica forma di IPC, isolamento dei guasti per ogni attore.
- Nominare i tre livelli API di AutoGen v0.4 — Core, AgentChat, Extensions — e a cosa serve ciascuno.
- Spiegare perché separare la consegna dei messaggi dalla loro gestione dà isolamento dei guasti e concorrenza naturale.
- Implementare un runtime ad attori con la sola stdlib in Python e portarci sopra un flusso di code review con due agent.

## Il problema

La maggior parte dei framework per agent è sincrona: un agent produce, un agent consuma, in un call stack. Gli errori fanno crollare lo stack. La concorrenza è un'aggiunta posticcia. La distribuzione richiede una riscrittura.

La risposta di AutoGen v0.4 è il modello ad attori. Ogni agent è un attore con una inbox privata. I messaggi sono l'unica interazione. Il runtime separa la consegna dalla gestione. I guasti restano isolati a un solo attore. La concorrenza è nativa. La distribuzione è semplicemente un trasporto diverso.

## Il concetto

### Attori

Un attore ha:

- Uno stato privato (mai toccato direttamente dall'esterno).
- Una inbox (coda di messaggi).
- Un handler: `receive(message) -> effects`, dove gli effetti possono essere "rispondi," "invia a un altro attore," "crea un nuovo attore," "aggiorna lo stato," "fermati."

Due attori non possono condividere memoria. Possono solo scambiarsi messaggi.

### Tre livelli API

AutoGen v0.4 divide la sua superficie in tre:

1. **Core.** Framework ad attori di basso livello. `AgentRuntime`, `Agent`, `Message`, `Topic`. Scambio asincrono di messaggi, guidato dagli eventi.
2. **AgentChat.** API di alto livello orientata ai task (sostituisce ConversableAgent della v0.2). `AssistantAgent`, `UserProxyAgent`, `RoundRobinGroupChat`, `SelectorGroupChat`.
3. **Extensions.** Integrazioni — OpenAI, Anthropic, Azure, strumenti, memoria.

### Perché la separazione conta

Nel modello v0.2, chiamare `agent_a.chat(agent_b)` blocca in modo sincrono agent_a finché agent_b non restituisce il risultato. Nella v0.4, `send(agent_b, msg)` mette il messaggio nella inbox di agent_b e ritorna. Il runtime lo consegna più tardi. Tre conseguenze:

- **Isolamento dei guasti.** Se l'agent B va in crash, l'agent A non crolla — il runtime intercetta l'errore nell'handler di B e decide cosa fare (log, retry, dead-letter).
- **Concorrenza naturale.** Molti messaggi in volo contemporaneamente; gli attori elaborano la propria inbox in modo concorrente.
- **Pronto per la distribuzione.** Inbox + trasporto è la stessa astrazione sia che l'attore stia nello stesso processo sia che stia su un altro host.

### Topologie

- **RoundRobinGroupChat.** Gli agent si alternano con una rotazione fissa.
- **SelectorGroupChat.** Un agent selettore sceglie chi va dopo in base al contesto della conversazione.
- **Magentic-One.** Team multi-agent di riferimento per navigazione web, esecuzione di codice, gestione di file. Costruito su AgentChat.

### Osservabilità

Il supporto a OpenTelemetry è integrato. Ogni messaggio emette uno span; le tool call portano attributi `gen_ai.*` secondo le convenzioni semantiche OTel GenAI 2026 (Lezione 23).

### Stato: modalità manutenzione

Inizio 2026: AutoGen v0.7.x è stabile per ricerca e prototipazione. Microsoft ha spostato lo sviluppo attivo su Microsoft Agent Framework, il successore pronto per la produzione (public preview il 1 ott 2025; la 1.0 GA era prevista per fine Q1 2026). I pattern di AutoGen si portano avanti senza problemi — il modello ad attori è l'idea che dura.

```figure
actor-mailbox
```

## Costruiscilo

`code/main.py` implementa un runtime ad attori con la sola stdlib:

- `Message` — payload tipizzato con `sender`, `recipient`, `topic`, `body`.
- `Actor` — classe astratta con `receive(message, runtime)`.
- `Runtime` — event loop con una coda condivisa, consegna, isolamento dei guasti.
- Una demo con due attori: `ReviewerAgent` rivede il codice, `ChecklistAgent` esegue una checklist; si scambiano messaggi finché non raggiungono il consenso.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

La traccia mostra la consegna dei messaggi, un guasto simulato in un attore che non manda in crash l'altro e la convergenza su un verdetto condiviso.

## Usalo

- **AutoGen v0.4/v0.7** (manutenzione) — stabile per ricerca, prototipazione, pattern multi-agent.
- **Microsoft Agent Framework** — il successore pronto per la produzione (public preview a ott 2025); stesse idee del modello ad attori in un'API rinnovata.
- **Topologia swarm di LangGraph** (Lezione 13) — pattern simile tramite passaggi di mano con strumenti condivisi.
- **Runtime ad attori personalizzato** — quando ti serve un trasporto specifico (NATS, RabbitMQ, gRPC).

## Mettilo in produzione

`outputs/skill-actor-runtime.md` genera un runtime ad attori minimale più un template di team (RoundRobin o Selector) per un dato task multi-agent.

## Esercizi

1. Aggiungi una dead-letter queue: quando un handler solleva un'eccezione, parcheggia il messaggio fallito per l'ispezione umana. Quanto spesso viene usata la DLQ nel tuo toy?
2. Implementa `SelectorGroupChat`: un attore selettore sceglie chi elabora il messaggio successivo in base allo stato della conversazione.
3. Aggiungi un trasporto distribuito: sostituisci la coda in-process con un server JSON-over-HTTP, così gli attori possono girare in processi separati.
4. Collega uno span OTel per ogni messaggio (o un sostituto no-op). Emetti `gen_ai.agent.name`, `gen_ai.operation.name` secondo la Lezione 23.
5. Leggi il post sull'architettura di AutoGen v0.4. Porta il tuo toy sulla vera API `autogen_core`. Cosa hai saltato che in produzione conta?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Actor | "Agent" | Stato privato + inbox + handler; nessuna memoria condivisa |
| Message | "Evento" | Payload tipizzato; l'unico modo in cui gli attori interagiscono |
| Inbox | "Mailbox" | Coda per attore dei messaggi in attesa |
| Runtime | "Host degli agent" | Event loop che instrada i messaggi e isola i guasti |
| Topic | "Canale" | Percorso publish-subscribe con nome tra attori |
| Fault isolation | "Let it crash" | Il guasto di un attore non fa crollare gli altri |
| RoundRobinGroupChat | "Team a rotazione fissa" | Gli agent si alternano in ordine |
| SelectorGroupChat | "Team instradato dal contesto" | Un selettore sceglie chi va dopo |
| Magentic-One | "Team di riferimento" | Squadra multi-agent per web + codice + file |

## Letture consigliate

- [AutoGen v0.4, Microsoft Research](https://www.microsoft.com/en-us/research/articles/autogen-v0-4-reimagining-the-foundation-of-agentic-ai-for-scale-extensibility-and-robustness/) — il post sulla riprogettazione
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) — alternativa a forma di grafo
- [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — gli span che AutoGen emette di default
