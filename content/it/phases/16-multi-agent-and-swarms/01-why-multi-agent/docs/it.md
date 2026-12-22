# Perché multi-agent?

> Un singolo agent prima o poi sbatte contro un muro. La mossa intelligente non è un agent più grande: sono più agent.

**Type:** Learn
**Languages:** TypeScript
**Prerequisites:** Phase 14 (Agent Engineering)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Individuare il limite del singolo agent (overflow del contesto, competenze miste, collo di bottiglia sequenziale) e spiegare quando dividere il lavoro tra più agent è la mossa giusta
- Confrontare i pattern di orchestrazione (pipeline, fan-out parallelo, supervisor, gerarchico) e scegliere quello giusto per la struttura di un dato task
- Progettare un sistema multi-agent con confini di ruolo chiari, stato condiviso e un contratto di comunicazione
- Analizzare i compromessi della complessità multi-agent (latenza, costo, difficoltà di debug) rispetto alla semplicità del singolo agent

## Il problema

Nella Fase 14 hai costruito un singolo agent. Funziona. Sa leggere file, eseguire comandi, chiamare API e ragionare sui risultati. Poi lo punti su una codebase reale: 200 file, tre linguaggi, test che dipendono dall'infrastruttura e il requisito di studiare API esterne prima di scrivere codice.

L'agent si strozza. Non perché l'LLM sia stupido, ma perché il task supera ciò che un solo loop di agent può gestire. La finestra di contesto si riempie di contenuti di file. L'agent dimentica ciò che ha letto 40 chiamate a strumenti fa. Prova a essere ricercatore, programmatore e revisore tutto insieme, e fa male tutte e tre le cose.

Questo è il limite del singolo agent. Lo raggiungi ogni volta che un task richiede:

- **Più contesto di quanto ne stia in una finestra**: leggere 50 file supera di slancio i 200k token
- **Competenze diverse in fasi diverse**: la ricerca richiede un prompting diverso dalla generazione di codice
- **Lavoro che può avvenire in parallelo**: perché leggere tre file in sequenza quando puoi leggerli contemporaneamente?

## Il concetto

### Il limite del singolo agent

Un singolo agent è un loop, una finestra di contesto, un system prompt. Immaginalo così:

```
┌─────────────────────────────────────────┐
│            SINGLE AGENT                 │
│                                         │
│  ┌───────────────────────────────────┐  │
│  │         Context Window            │  │
│  │                                   │  │
│  │  research notes                   │  │
│  │  + code files                     │  │
│  │  + test output                    │  │
│  │  + review feedback                │  │
│  │  + API docs                       │  │
│  │  + ...                            │  │
│  │                                   │  │
│  │  ██████████████████████ FULL ███  │  │
│  └───────────────────────────────────┘  │
│                                         │
│  One system prompt tries to cover       │
│  research + coding + review + testing   │
│                                         │
│  Result: mediocre at everything         │
└─────────────────────────────────────────┘
```

Tre cose si rompono:

1. **Saturazione del contesto**: i risultati degli strumenti si accumulano. Al turno 30, l'agent ha consumato 150k token di contenuti di file, output di comandi e ragionamenti precedenti. I dettagli critici del turno 5 si perdono.

2. **Confusione di ruolo**: un system prompt che dice "sei un ricercatore, programmatore, revisore e tester" produce un agent che fa metà ricerca, metà programmazione e non finisce mai la revisione.

3. **Collo di bottiglia sequenziale**: l'agent legge il file A, poi il file B, poi il file C. Tre chiamate LLM seriali. Tre esecuzioni di strumenti seriali. Nessun parallelismo.

### La soluzione multi-agent

Dividi il lavoro. Dai a ogni agent un compito, una finestra di contesto e un system prompt tarato su quel compito:

```
┌──────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR                          │
│                                                          │
│  "Build a REST API for user management"                  │
│                                                          │
│         ┌──────────┬──────────┬──────────┐               │
│         │          │          │          │               │
│         ▼          ▼          ▼          ▼               │
│   ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│   │RESEARCHER│ │  CODER   │ │ REVIEWER │ │  TESTER  │  │
│   │          │ │          │ │          │ │          │  │
│   │ Reads    │ │ Writes   │ │ Checks   │ │ Runs     │  │
│   │ docs,    │ │ code     │ │ code     │ │ tests,   │  │
│   │ finds    │ │ based on │ │ quality, │ │ reports  │  │
│   │ patterns │ │ research │ │ finds    │ │ results  │  │
│   │          │ │ + spec   │ │ bugs     │ │          │  │
│   └─────┬────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘  │
│         │           │            │             │         │
│         └───────────┴────────────┴─────────────┘         │
│                          │                               │
│                     Merge results                        │
└──────────────────────────────────────────────────────────┘
```

Ogni agent ha:
- Un system prompt mirato ("Sei un revisore di codice. Il tuo unico compito è trovare bug.")
- La propria finestra di contesto (non inquinata dal lavoro degli altri agent)
- Un chiaro contratto di input/output (riceve note di ricerca, produce codice)

### Sistemi reali che lo fanno

**I subagent di Claude Code**: quando Claude Code avvia un subagent con `Task`, crea un agent figlio con un task circoscritto. Il genitore mantiene pulito il proprio contesto. Il figlio fa un lavoro mirato e restituisce un riepilogo.

**Devin**: esegue un agent planner, un agent coder e un agent browser. Il planner scompone il lavoro in passi. Il coder scrive codice. Il browser cerca nella documentazione. Ognuno ha un contesto separato.

**Team di coding multi-agent (SWE-bench)**: i sistemi con le migliori prestazioni su SWE-bench usano un ricercatore che legge la codebase, un planner che progetta la correzione e un coder che la implementa. I sistemi a singolo agent ottengono punteggi più bassi.

**ChatGPT Deep Research**: avvia più agent di ricerca in parallelo, ciascuno dei quali esplora un'angolazione diversa, poi sintetizza i risultati.

### Lo spettro

Il multi-agent non è binario. È uno spettro:

```
SIMPLE ──────────────────────────────────────────── COMPLEX

 Single        Sub-         Pipeline      Team         Swarm
 Agent         agents

 ┌───┐       ┌───┐        ┌───┐───┐    ┌───┐───┐    ┌─┐┌─┐┌─┐
 │ A │       │ A │        │ A │ B │    │ A │ B │    │ ││ ││ │
 └───┘       └─┬─┘        └───┘─┬─┘    └─┬─┘─┬─┘    └┬┘└┬┘└┬┘
               │                │        │   │       ┌┴──┴──┴┐
             ┌─┴─┐          ┌───┘───┐    │   │       │shared │
             │ a │          │ C │ D │  ┌─┴───┴─┐    │ state │
             └───┘          └───┘───┘  │  msg   │    └───────┘
                                       │  bus   │
 1 loop      Parent +      Stage by    │       │    N peers,
 1 context   child tasks   stage       └───────┘    emergent
                                       Explicit      behavior
                                       roles
```

**Singolo agent**: un loop, un prompt. Adatto ai task semplici.

**Subagent**: un genitore avvia figli per sottotask mirati. Il genitore mantiene il piano. I figli riferiscono. È ciò che fa Claude Code.

**Pipeline**: gli agent girano in sequenza. L'output dell'agent A diventa l'input dell'agent B. Adatta ai workflow a stadi: ricerca -> codice -> revisione -> test.

**Team**: gli agent girano in parallelo con un bus di messaggi condiviso. Ognuno ha un ruolo. Un orchestrator coordina. Adatto quando servono competenze diverse contemporaneamente.

**Swarm**: molti agent identici o quasi con stato condiviso. Nessun orchestrator fisso. Gli agent prelevano lavoro da una coda. Adatto ai task paralleli ad alto throughput.

### I quattro pattern multi-agent

#### Pattern 1: Pipeline

```
Input ──▶ Agent A ──▶ Agent B ──▶ Agent C ──▶ Output
          (research)  (code)      (review)
```

Ogni agent trasforma i dati e li passa avanti. Semplice da ragionare. Il fallimento di uno stadio blocca il resto.

#### Pattern 2: Fan-out / Fan-in

```
                ┌──▶ Agent A ──┐
                │              │
Input ──▶ Split ├──▶ Agent B ──├──▶ Merge ──▶ Output
                │              │
                └──▶ Agent C ──┘
```

Dividi il lavoro tra agent paralleli, poi unisci i risultati. Adatto ai task che si scompongono in sottotask indipendenti.

#### Pattern 3: Orchestrator-Worker

```
                    ┌──────────┐
                    │  Orch.   │
                    └──┬───┬───┘
                  task │   │ task
                 ┌─────┘   └─────┐
                 ▼               ▼
           ┌──────────┐   ┌──────────┐
           │ Worker A │   │ Worker B │
           └──────────┘   └──────────┘
```

Un orchestrator intelligente decide che cosa fare, delega ai worker e sintetizza i risultati. L'orchestrator è a sua volta un agent con strumenti per avviare worker.

#### Pattern 4: Peer Swarm

```
         ┌───┐ ◄──── msg ────▶ ┌───┐
         │ A │                  │ B │
         └─┬─┘                  └─┬─┘
           │                      │
      msg  │    ┌───────────┐     │ msg
           └───▶│  Shared   │◄────┘
                │  State    │
           ┌───▶│  / Queue  │◄────┐
           │    └───────────┘     │
      msg  │                      │ msg
         ┌─┴─┐                  ┌─┴─┐
         │ C │ ◄──── msg ────▶ │ D │
         └───┘                  └───┘
```

Nessun orchestrator centrale. Gli agent comunicano peer-to-peer. Le decisioni emergono dall'interazione. Più difficile da debuggare, ma scala a molti agent.

### Quando NON usare il multi-agent

Il multi-agent aggiunge complessità. Ogni messaggio tra agent è un potenziale punto di fallimento. Il debug passa da "leggere una conversazione" a "tracciare messaggi tra cinque agent".

**Resta sul singolo agent quando:**
- Il task sta in una sola finestra di contesto (sotto ~100k token di dati di lavoro)
- Non ti servono system prompt diversi per fasi diverse
- L'esecuzione sequenziale è abbastanza veloce
- Il task è abbastanza semplice da far sì che dividerlo aggiunga più overhead che valore

**Il costo della complessità:**
- Ogni confine tra agent è un passo di compressione con perdita: l'intero contesto dell'agent A viene riassunto in un messaggio per l'agent B
- La logica di coordinamento (chi fa che cosa, quando, in che ordine) è una fonte di bug a sé
- La latenza aumenta: N agent significano almeno N chiamate LLM seriali, di più se devono scambiarsi messaggi avanti e indietro
- Il costo si moltiplica: ogni agent brucia token in modo indipendente

Regola pratica: se un task richiede meno di 20 chiamate a strumenti e sta in 100k token, resta sul singolo agent.

```figure
swarm-messages
```

## Costruiscilo

### Passo 1: il singolo agent sovraccarico

Ecco un singolo agent che prova a fare tutto. Ha un enorme system prompt e una finestra di contesto che contiene ricerca, codice e revisioni:

```typescript
type AgentResult = {
  content: string;
  tokensUsed: number;
  toolCalls: number;
};

async function singleAgentApproach(task: string): Promise<AgentResult> {
  const systemPrompt = `You are a full-stack developer. You must:
1. Research the requirements
2. Write the code
3. Review the code for bugs
4. Write tests
Do ALL of these in a single conversation.`;

  const contextWindow: string[] = [];
  let totalTokens = 0;
  let totalToolCalls = 0;

  const research = await fakeLLMCall(systemPrompt, `Research: ${task}`);
  contextWindow.push(research.output);
  totalTokens += research.tokens;
  totalToolCalls += research.calls;

  const code = await fakeLLMCall(
    systemPrompt,
    `Given this research:\n${contextWindow.join("\n")}\n\nNow write code for: ${task}`
  );
  contextWindow.push(code.output);
  totalTokens += code.tokens;
  totalToolCalls += code.calls;

  const review = await fakeLLMCall(
    systemPrompt,
    `Given all previous context:\n${contextWindow.join("\n")}\n\nReview the code.`
  );
  contextWindow.push(review.output);
  totalTokens += review.tokens;
  totalToolCalls += review.calls;

  return {
    content: contextWindow.join("\n---\n"),
    tokensUsed: totalTokens,
    toolCalls: totalToolCalls,
  };
}
```

Problemi di questo approccio:
- La finestra di contesto cresce a ogni stadio. Al passo di revisione contiene note di ricerca E codice E ragionamenti precedenti.
- Il system prompt è generico. Non può essere tarato per ogni stadio.
- Niente gira in parallelo.

### Passo 2: agent specialisti

Ora dividilo. Ogni agent ha un solo compito:

```typescript
type SpecialistAgent = {
  name: string;
  systemPrompt: string;
  run: (input: string) => Promise<AgentResult>;
};

function createSpecialist(name: string, systemPrompt: string): SpecialistAgent {
  return {
    name,
    systemPrompt,
    run: async (input: string) => {
      const result = await fakeLLMCall(systemPrompt, input);
      return {
        content: result.output,
        tokensUsed: result.tokens,
        toolCalls: result.calls,
      };
    },
  };
}

const researcher = createSpecialist(
  "researcher",
  "You are a technical researcher. Read documentation, find patterns, and summarize findings. Output only the facts needed for implementation."
);

const coder = createSpecialist(
  "coder",
  "You are a senior TypeScript developer. Given requirements and research notes, write clean, tested code. Nothing else."
);

const reviewer = createSpecialist(
  "reviewer",
  "You are a code reviewer. Find bugs, security issues, and logic errors. Be specific. Cite line numbers."
);
```

Ogni specialista ha un prompt mirato. Ognuno riceve una finestra di contesto pulita con il solo input che gli serve.

### Passo 3: coordinare tramite messaggi

Collega gli specialisti con un passaggio di messaggi esplicito:

```typescript
type AgentMessage = {
  from: string;
  to: string;
  content: string;
  timestamp: number;
};

async function multiAgentApproach(task: string): Promise<AgentResult> {
  const messages: AgentMessage[] = [];
  let totalTokens = 0;
  let totalToolCalls = 0;

  const researchResult = await researcher.run(task);
  messages.push({
    from: "researcher",
    to: "coder",
    content: researchResult.content,
    timestamp: Date.now(),
  });
  totalTokens += researchResult.tokensUsed;
  totalToolCalls += researchResult.toolCalls;

  const coderInput = messages
    .filter((m) => m.to === "coder")
    .map((m) => `[From ${m.from}]: ${m.content}`)
    .join("\n");

  const codeResult = await coder.run(coderInput);
  messages.push({
    from: "coder",
    to: "reviewer",
    content: codeResult.content,
    timestamp: Date.now(),
  });
  totalTokens += codeResult.tokensUsed;
  totalToolCalls += codeResult.toolCalls;

  const reviewerInput = messages
    .filter((m) => m.to === "reviewer")
    .map((m) => `[From ${m.from}]: ${m.content}`)
    .join("\n");

  const reviewResult = await reviewer.run(reviewerInput);
  messages.push({
    from: "reviewer",
    to: "orchestrator",
    content: reviewResult.content,
    timestamp: Date.now(),
  });
  totalTokens += reviewResult.tokensUsed;
  totalToolCalls += reviewResult.toolCalls;

  return {
    content: messages.map((m) => `[${m.from} -> ${m.to}]: ${m.content}`).join("\n\n"),
    tokensUsed: totalTokens,
    toolCalls: totalToolCalls,
  };
}
```

Ogni agent riceve solo i messaggi a lui indirizzati. Nessun inquinamento del contesto. I 50k token di lettura della documentazione del ricercatore non entrano mai nel contesto del revisore.

### Passo 4: confronta

```typescript
async function compare() {
  const task = "Build a rate limiter middleware for an Express.js API";

  console.log("=== Single Agent ===");
  const single = await singleAgentApproach(task);
  console.log(`Tokens: ${single.tokensUsed}`);
  console.log(`Tool calls: ${single.toolCalls}`);

  console.log("\n=== Multi-Agent ===");
  const multi = await multiAgentApproach(task);
  console.log(`Tokens: ${multi.tokensUsed}`);
  console.log(`Tool calls: ${multi.toolCalls}`);
}
```

La versione multi-agent usa più token in totale (tre agent, tre chiamate LLM separate) ma il contesto di ciascun agent resta pulito. La qualità di ogni stadio migliora perché il system prompt è specializzato.

## Usalo

Questa lezione produce un prompt riutilizzabile per decidere quando passare al multi-agent. Vedi `outputs/prompt-multi-agent-decision.md`.

## Esercizi

1. Aggiungi un quarto specialista: un agent "tester" che riceve il codice dal coder e il feedback di revisione dal reviewer, poi scrive i test
2. Modifica la pipeline in modo che il revisore possa rimandare feedback al coder per un ciclo di revisione (max 2 round)
3. Converti la pipeline sequenziale in un fan-out: esegui in parallelo il ricercatore e un agent "analista dei requisiti", poi unisci i loro output prima di passarli al coder

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Swarm | "Una mente alveare di agent IA" | Un insieme di agent paritari con stato condiviso e nessun leader fisso. Il comportamento emerge da interazioni locali. |
| Orchestrator | "L'agent capo" | Un agent i cui strumenti includono l'avvio e la gestione di altri agent. Pianifica e delega ma può non fare il lavoro vero e proprio. |
| Coordinator | "Il vigile urbano" | Un componente non-agent (spesso solo codice, non un LLM) che instrada i messaggi tra agent in base a regole. |
| Consensus | "Gli agent concordano" | Un protocollo in cui più agent devono raggiungere un accordo prima di procedere. Usato quando output in conflitto vanno risolti. |
| Emergent behavior | "Gli agent hanno fatto da soli" | Schemi a livello di sistema che nascono dalle interazioni tra agent ma non erano programmati esplicitamente. Possono essere utili o dannosi. |
| Fan-out / fan-in | "Map-reduce per gli agent" | Dividere un task tra agent paralleli (fan-out), poi combinarne i risultati (fan-in). |
| Message passing | "Gli agent si parlano" | Il meccanismo di comunicazione tra agent: dati strutturati inviati da un agent a un altro, al posto di finestre di contesto condivise. |

## Letture consigliate

- [The Landscape of Emerging AI Agent Architectures](https://arxiv.org/abs/2409.02977) - rassegna dei pattern multi-agent
- [AutoGen: Enabling Next-Gen LLM Applications](https://arxiv.org/abs/2308.08155) - il framework di conversazione multi-agent di Microsoft
- [Claude Code subagents documentation](https://docs.anthropic.com/en/docs/claude-code) - come Claude Code delega con Task
- [CrewAI documentation](https://docs.crewai.com/) - framework multi-agent basato sui ruoli
