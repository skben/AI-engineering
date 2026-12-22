# Architetture parallele, a sciame e in rete

> A differenza del supervisor, qui non c'è un decisore centrale. Gli agent leggono un event bus condiviso, prendono il lavoro in modo asincrono e riscrivono i risultati. LangGraph supporta in modo esplicito la "Swarm Architecture" per ambienti decentralizzati e dinamici. Matrix (arXiv:2511.21686) rappresenta sia il flusso di controllo sia quello dei dati come messaggi serializzati che passano per code distribuite, per eliminare il collo di bottiglia dell'orchestratore. Il compromesso è esplicito: si cede determinismo e tracciabilità in cambio di scalabilità. Lo swarm si adatta ai task con molti sotto-problemi indipendenti, non a quelli che richiedono un unico piano coerente.

**Type:** Learn + Build
**Languages:** Python (stdlib, `threading`, `queue`), TypeScript
**Prerequisites:** Phase 16 · 05 (Supervisor Pattern), Phase 16 · 04 (Primitive Model)
**Time:** ~75 minutes

## Problema

Il supervisor scala fino a pochi worker. E con centinaia? Il supervisor stesso diventa il collo di bottiglia: ogni decisione su chi fa che cosa passa da un solo agent. Un singolo passo lento del piano blocca l'intero sistema.

Le architetture swarm ribaltano il progetto. Invece di un pianificatore centrale che smista il lavoro, i worker prelevano il lavoro da una coda condivisa. Il "coordinamento" è incorporato nella semantica dell'event bus. Non c'è un orchestratore, e il sistema scala finché regge la coda.

## Concetto

### La forma

```
                ┌──── shared queue ────┐
                │                      │
       ┌────────┼────────┐  ◄──────┬───┘
       ▼        ▼        ▼         │
     Worker  Worker  Worker   Worker
      A       B       C        D
       │        │        │         │
       └────────┴────────┴─────────┘
                 │
                 ▼
            results pool
```

Nessun orchestratore. Ogni worker ripete: preleva un task, lo elabora, scrive il risultato (e, se serve, mette in coda dei seguiti).

### Quando lo swarm si adatta

- **Molti task indipendenti.** Scraping, trasformazione, classificazione. I task non dipendono l'uno dall'altro.
- **Lavoro di durata variabile.** Se alcuni task durano 100ms e altri 10s, uno swarm bilancia il carico da solo: i worker veloci prelevano i lavori successivi. Un supervisor deve prevedere la durata.
- **Throughput prima del determinismo.** Ti interessa il tempo totale di completamento, non un ordinamento rigido.

### Quando lo swarm fallisce

- **Flussi ordinati.** Se il passo 3 ha bisogno dell'output del passo 2, uno swarm rischia di far partire il passo 3 prima che il passo 2 sia finito.
- **Task con un piano globale.** Le domande di ricerca complesse traggono vantaggio da un pianificatore. Uno swarm di ricercatori produce fatti indipendenti, non un report coerente.
- **Debugging.** Senza un log centrale e con lavoro asincrono, riprodurre un bug costa caro.

### Matrix (arXiv:2511.21686)

Matrix è il paper del 2025 che porta lo swarm alla sua conclusione naturale: sia il flusso di controllo sia il flusso dei dati sono messaggi serializzati su code distribuite. Nessun coordinatore centrale. La tolleranza ai guasti deriva dalla durabilità dei messaggi. La scalabilità è un problema del message broker, non del sistema.

Contributo: un modello di programmazione in cui il coordinamento multi-agent diventa "a quale topic di messaggi si iscrive questo agent?" invece di "quale agent sceglie dopo il supervisor?". Così il sistema somiglia a una mesh di eventi pub/sub.

### Swarm nei framework a grafo

La documentazione di LangGraph del 2025 descrive in modo esplicito la "Swarm Architecture" come uno dei pattern multi-agent: gli agent sono nodi, ma gli archi formano un grafo diretto con cicli e qualsiasi nodo può essere attivato dal pool. Un worker sceglie tra il lavoro disponibile in base a una condizione, non per assegnazione del supervisor.

### Modalità di fallimento: starvation e hot-spotting

Se tutti i worker prelevano il task disponibile più veloce, i task di lunga durata non vengono mai scelti finché non restano gli unici. È la classica starvation delle code.

Mitigazioni:
- Code con priorità e aging esplicito (la priorità cresce con il tempo di attesa).
- Specializzazione dei worker: alcuni worker prendono solo task "lunghi".
- Back-pressure: limita quanti task veloci entrano nella coda.

### Il legame con il routing basato sul contenuto

Lo swarm si abbina bene al routing basato sul contenuto (Lesson 22). Invece di una coda generica, usa una coda per ogni tipo di messaggio. I worker specialisti si iscrivono solo al proprio tipo. È la base delle architetture a message bus che scalano a migliaia di agent.

```figure
sw-work-stealing
```

## Costruiscilo

`code/main.py` implementa uno swarm di 4 thread worker che prelevano da una `queue.Queue` condivisa. I task hanno durate variabili (alcuni veloci, altri lenti). La demo mette a confronto:

- **Baseline sequenziale:** un solo worker elabora tutti i task in serie.
- **Assegnazione fissa:** ogni task è pre-assegnato a un worker specifico (stile supervisor).
- **Swarm:** i worker prelevano da una coda condivisa.

Lo swarm bilancia il carico automaticamente. L'assegnazione fissa lascia inattivi i worker veloci quando il loro task assegnato è lento.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

L'output mostra il numero di task per worker (lo swarm distribuisce in modo disomogeneo ma ottimale) e i tempi reali.

## Usalo

`outputs/skill-swarm-fit.md` valuta se un task debba usare uno swarm o un supervisor. Input: indipendenza dei task, varianza della durata, requisiti di ordinamento, esigenze di debuggabilità.

## Mettilo in produzione

Checklist:

- **Coda con priorità e aging.** Previene la starvation dei task lunghi.
- **Idempotenza dei worker.** Un task può essere prelevato più di una volta se un worker va in crash a metà esecuzione. I worker devono essere idempotenti.
- **Coda durevole.** In produzione usa Kafka, Redis Streams o una coda basata su database. `queue.Queue` esiste solo in memoria.
- **Osservabilità per task.** Ogni task ha un trace ID, e ogni worker registra inizio e fine con quell'ID.
- **Back-pressure.** Se la coda cresce più in fretta di quanto i worker la svuotino, rallenta il produttore.

## Esercizi

1. Esegui `code/main.py`. Quanto è più veloce lo swarm del sequenziale sul carico a durata variabile? E quanto rispetto all'assegnazione fissa?
2. Aggiungi una variante con coda a priorità (usa `queue.PriorityQueue`). Assegna la priorità in base al campo "importance" del task. Osserva se i task a bassa priorità subiscono starvation sotto carico continuo.
3. Implementa un rilevatore di hot-spot: registra quando un worker elabora 3× più task del worker più lento. Che cosa indica sulla distribuzione delle durate dei task?
4. Leggi l'abstract del paper di Matrix (arXiv:2511.21686) e la Sezione 3. Individua un compromesso specifico che Matrix accetta (il guadagno in scalabilità) e uno a cui rinuncia (tracciabilità, determinismo).
5. Converti la demo dello swarm in modo che usi una `queue.Queue` di tuple (task_type, payload), con worker iscritti solo a tipi specifici. Quali regole di routing hanno senso quando i task sono eterogenei?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Swarm architecture | "Agent decentralizzati" | I worker prelevano da una coda condivisa, senza un orchestratore centrale. |
| Event bus | "Gli agent si iscrivono ai topic" | Message broker che instrada i task ai worker per tipo o contenuto. |
| Starvation | "Il task non gira mai" | Un task a bassa priorità non viene mai scelto perché il lavoro a priorità più alta arriva di continuo. |
| Hot-spotting | "Un worker affoga" | Squilibrio di carico in cui un solo worker riceve la maggior parte dei task. |
| Back-pressure | "Rallenta il produttore" | Meccanismo che segnala a monte di smettere di produrre quando la coda si riempie. |
| Worker idempotente | "Si può rieseguire senza rischi" | Un task elaborato due volte produce lo stesso risultato. Serve perché i worker possono andare in crash a metà esecuzione. |
| Coda durevole | "Sopravvive ai crash" | Coda sostenuta da disco o da storage replicato: i task non si perdono quando un worker va in crash. |
| Framework Matrix | "Swarm a scambio di messaggi completo" | Sia i dati sia il flusso di controllo sono messaggi serializzati su code distribuite. |

## Letture consigliate

- [LangGraph workflows and agents — Swarm Architecture](https://docs.langchain.com/oss/python/langgraph/workflows-agents): supporto esplicito allo swarm
- [Matrix — A Decentralized Framework for Multi-Agent Systems](https://arxiv.org/abs/2511.21686): swarm a scambio di messaggi completo
- [Anthropic engineering — why supervisor not swarm in Research](https://www.anthropic.com/engineering/multi-agent-research-system): perché uno specifico sistema di produzione ha scelto in modo esplicito il supervisor invece dello swarm
- [AutoGen v0.4 actor-model docs](https://microsoft.github.io/autogen/stable/): la riscrittura a attori guidata dagli eventi, più vicina allo swarm del GroupChat della v0.2
