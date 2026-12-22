# Protocolli di comunicazione

> Gli agent che non parlano la stessa lingua non sono una squadra. Sono estranei che gridano nel vuoto.

**Type:** Build
**Languages:** TypeScript
**Prerequisites:** Phase 14 (Agent Engineering), Lesson 16.01 (Why Multi-Agent)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Implementare la scoperta e l'invocazione degli strumenti MCP, in modo che gli agent possano usare gli strumenti esposti da server esterni
- Costruire una agent card A2A e un endpoint dei task che permettano a un agent di delegare lavoro a un altro via HTTP
- Confrontare MCP (accesso agli strumenti), A2A (agent-to-agent), ACP (audit enterprise) e ANP (fiducia decentralizzata) e spiegare quale protocollo risolve quale problema
- Collegare più protocolli in un unico sistema, in cui gli agent scoprono gli strumenti via MCP e delegano i task via A2A

## Il problema

Hai diviso il sistema in più agent. Un ricercatore, un programmatore, un revisore. Sono bravi ciascuno nel proprio lavoro. Ma ora devono davvero parlarsi.

Il primo tentativo è ovvio: passare stringhe. Il ricercatore restituisce un blocco di testo e il programmatore lo interpreta come può. Funziona finché il programmatore non fraintende il riassunto di una ricerca, o due agent vanno in deadlock aspettandosi a vicenda, o devi far collaborare agent costruiti da team diversi. All'improvviso "passiamo semplicemente stringhe" non regge più.

Questo è il problema dei protocolli di comunicazione. Senza un contratto condiviso su come gli agent si scambiano informazioni, i sistemi multi-agent sono fragili, non verificabili e impossibili da scalare oltre una manciata di agent scritti da te.

L'ecosistema AI ha risposto con quattro protocolli, ciascuno dei quali risolve una parte diversa del problema:

- **MCP** per l'accesso agli strumenti
- **A2A** per la collaborazione agent-to-agent
- **ACP** per la verificabilità enterprise
- **ANP** per identità e fiducia decentralizzate

Questa lezione scende in profondità. Leggerai i formati wire reali di ogni specifica, costruirai implementazioni funzionanti e collegherai tutti e quattro i protocolli in un sistema unificato.

## Il concetto

### Il panorama dei protocolli

Pensa a questi quattro protocolli come a livelli, ciascuno dei quali risponde a una domanda diversa:

```mermaid
flowchart TD
  ANP["ANP — How do agents trust strangers?<br/>Decentralized identity (DID), E2EE, meta-protocol"]
  A2A["A2A — How do agents collaborate on goals?<br/>Agent Cards, task lifecycle, streaming, negotiation"]
  ACP["ACP — How do agents talk in auditable systems?<br/>Runs, trajectory metadata, session continuity"]
  MCP["MCP — How does an agent use a tool?<br/>Tool discovery, execution, context sharing"]

  style ANP fill:#f3e8ff,stroke:#7c3aed
  style A2A fill:#dbeafe,stroke:#2563eb
  style ACP fill:#fef3c7,stroke:#d97706
  style MCP fill:#d1fae5,stroke:#059669
```

Non sono concorrenti. Risolvono problemi diversi a livelli diversi.

### MCP (ripasso)

MCP è trattato in dettaglio nella Phase 13. Ripasso veloce: MCP standardizza il modo in cui un LLM si collega a strumenti e fonti di dati esterni. È un protocollo **client-server** in cui l'agent (client) scopre e chiama gli strumenti esposti da un server.

```mermaid
sequenceDiagram
    participant Agent as Agent (client)
    participant MCP1 as MCP Server<br/>(database, API, files)

    Agent->>MCP1: list tools
    MCP1-->>Agent: tool definitions
    Agent->>MCP1: call tool X
    MCP1-->>Agent: result
```

MCP è una comunicazione **agent-to-tool**. Non aiuta gli agent a parlarsi tra loro.

### A2A (Agent2Agent Protocol)

**Creato da:** Google (ora sotto la Linux Foundation come `lf.a2a.v1`)
**Versione della specifica:** 1.0.1
**Problema:** come fanno agent autonomi a collaborare, negoziare e delegarsi task a vicenda?

A2A è il protocollo per la **collaborazione peer-to-peer tra agent**. Dove MCP collega un agent agli strumenti, A2A collega un agent ad altri agent. Ogni agent pubblica una **Agent Card** a un URL well-known, e gli altri agent la scoprono, negoziano con lui e gli delegano task.

#### Come funziona A2A

```mermaid
sequenceDiagram
    participant Client as Client Agent
    participant Remote as Remote Agent

    Client->>Remote: GET /.well-known/agent-card.json
    Remote-->>Client: Agent Card (skills, modes, security)

    Client->>Remote: POST /message:send (returnImmediately)
    Remote-->>Client: Task (TASK_STATE_SUBMITTED or TASK_STATE_WORKING)

    alt Polling
        Client->>Remote: GET /tasks/{id}
        Remote-->>Client: Task status + artifacts
    else Streaming
        Client->>Remote: POST /message:stream
        Remote-->>Client: SSE: statusUpdate
        Remote-->>Client: SSE: artifactUpdate
        Remote-->>Client: SSE: statusUpdate TASK_STATE_COMPLETED, stream closes
    end
```

#### L'Agent Card reale

Ecco come appare davvero una Agent Card A2A in produzione. Viene servita su `GET /.well-known/agent-card.json`:

```json
{
  "name": "Research Agent",
  "description": "Searches documentation and summarizes findings",
  "version": "1.0.0",
  "supportedInterfaces": [
    {
      "url": "https://research-agent.example.com/a2a/v1",
      "protocolBinding": "JSONRPC",
      "protocolVersion": "1.0"
    },
    {
      "url": "https://research-agent.example.com/a2a/rest",
      "protocolBinding": "HTTP+JSON",
      "protocolVersion": "1.0"
    }
  ],
  "provider": {
    "organization": "Your Company",
    "url": "https://example.com"
  },
  "capabilities": {
    "streaming": true,
    "pushNotifications": false
  },
  "defaultInputModes": ["text/plain", "application/json"],
  "defaultOutputModes": ["text/plain", "application/json"],
  "skills": [
    {
      "id": "web-research",
      "name": "Web Research",
      "description": "Searches the web and synthesizes findings",
      "tags": ["research", "search", "summarization"],
      "examples": ["Research the latest changes in React 19"]
    },
    {
      "id": "doc-analysis",
      "name": "Documentation Analysis",
      "description": "Reads and analyzes technical documentation",
      "tags": ["docs", "analysis"],
      "inputModes": ["text/plain", "application/pdf"],
      "outputModes": ["application/json"]
    }
  ],
  "securitySchemes": {
    "bearer": {
      "httpAuthSecurityScheme": {
        "scheme": "Bearer",
        "bearerFormat": "JWT"
      }
    }
  },
  "securityRequirements": [{ "schemes": { "bearer": { "list": [] } } }]
}
```

Cose da notare:
- Le **skill** sono ciò che un agent sa fare. Ognuna ha un ID, dei tag e i tipi MIME di input/output supportati. È così che un client agent decide se questo remote agent può gestire la sua richiesta.
- **supportedInterfaces** elenca più protocol binding. Un singolo agent può parlare JSON-RPC, REST e gRPC contemporaneamente.
- La **sicurezza** è integrata nella card: `securitySchemes` dà un nome a ogni schema e `securityRequirements` dice quali si applicano. Il client sa quale autenticazione serve prima di fare una singola richiesta.

#### Ciclo di vita del task

I task sono l'unità di lavoro di base in A2A. Passano attraverso stati definiti (il diagramma omette il prefisso `TASK_STATE_` che ogni stato porta nel wire format):

```mermaid
stateDiagram-v2
    [*] --> SUBMITTED
    SUBMITTED --> WORKING
    WORKING --> INPUT_REQUIRED: needs more info
    INPUT_REQUIRED --> WORKING: client sends data
    WORKING --> COMPLETED: success
    WORKING --> FAILED: error
    WORKING --> CANCELED: client cancels
    SUBMITTED --> REJECTED: agent declines

    COMPLETED --> [*]
    FAILED --> [*]
    CANCELED --> [*]
    REJECTED --> [*]

    note right of COMPLETED
        Terminal states are immutable.
        Follow-ups create new tasks
        within the same contextId.
    end note
```

Tutti gli 8 stati (la specifica definisce anche `UNSPECIFIED` come sentinella, qui omesso):

| Stato | Terminale? | Significato |
|---|---|---|
| `TASK_STATE_SUBMITTED` | No | Preso in carico, non ancora in elaborazione |
| `TASK_STATE_WORKING` | No | In elaborazione attiva |
| `TASK_STATE_INPUT_REQUIRED` | No | L'agent ha bisogno di altre informazioni dal client |
| `TASK_STATE_AUTH_REQUIRED` | No | Serve l'autenticazione |
| `TASK_STATE_COMPLETED` | Sì | Terminato con successo |
| `TASK_STATE_FAILED` | Sì | Terminato con un errore |
| `TASK_STATE_CANCELED` | Sì | Annullato prima del completamento |
| `TASK_STATE_REJECTED` | Sì | L'agent ha rifiutato il task |

Quando un task raggiunge uno stato terminale, è immutabile. Nessun altro messaggio. I follow-up creano un nuovo task all'interno dello stesso `contextId`.

#### Wire format

A2A usa JSON-RPC 2.0. Ecco come appare uno scambio di messaggi reale:

**Il client invia un messaggio:**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "SendMessage",
  "params": {
    "message": {
      "messageId": "msg-001",
      "role": "ROLE_USER",
      "parts": [{ "text": "Research React 19 compiler features" }]
    },
    "configuration": {
      "acceptedOutputModes": ["text/plain", "application/json"],
      "historyLength": 10
    }
  }
}
```

**L'agent risponde con un task:**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "task": {
      "id": "task-abc-123",
      "contextId": "ctx-xyz-789",
      "status": {
        "state": "TASK_STATE_COMPLETED",
        "timestamp": "2026-03-27T10:30:00Z"
      },
      "artifacts": [
        {
          "artifactId": "art-001",
          "name": "research-results",
          "parts": [{
            "data": {
              "findings": [
                "React 19 compiler auto-memoizes components",
                "No more manual useMemo/useCallback needed",
                "Compiler runs at build time, not runtime"
              ]
            },
            "mediaType": "application/json"
          }]
        }
      ]
    }
  }
}
```

**Streaming via SSE:**
```text
POST /message:stream HTTP/1.1
Content-Type: application/a2a+json
A2A-Version: 1.0

data: {"task":{"id":"task-123","contextId":"ctx-123","status":{"state":"TASK_STATE_WORKING"}}}

data: {"statusUpdate":{"taskId":"task-123","contextId":"ctx-123","status":{"state":"TASK_STATE_WORKING","message":{"messageId":"msg-002","role":"ROLE_AGENT","parts":[{"text":"Searching documentation..."}]}}}}

data: {"artifactUpdate":{"taskId":"task-123","contextId":"ctx-123","artifact":{"artifactId":"art-1","parts":[{"text":"partial findings..."}]},"append":true,"lastChunk":false}}

data: {"statusUpdate":{"taskId":"task-123","contextId":"ctx-123","status":{"state":"TASK_STATE_COMPLETED"}}}
```

### ACP (Agent Communication Protocol)

**Creato da:** IBM / BeeAI
**Versione della specifica:** 0.2.0 (OpenAPI 3.1.1)
**Stato:** in fase di fusione con A2A sotto la Linux Foundation
**Problema:** come fanno gli agent a comunicare con piena verificabilità, continuità di sessione e tracciamento della traiettoria?

ACP è il **protocollo enterprise**. Contrariamente a quanto dicono molti riassunti, ACP **non** usa JSON-LD. È una semplice API REST/JSON definita tramite OpenAPI. Ciò che lo rende speciale è **TrajectoryMetadata**: ogni risposta di un agent può portare con sé un log dettagliato dei passaggi di ragionamento e delle chiamate agli strumenti che l'hanno prodotta.

```mermaid
sequenceDiagram
    participant Client
    participant ACP as ACP Agent
    participant Audit as Audit Log

    Client->>ACP: POST /runs (mode: sync)
    ACP->>ACP: Process request...
    ACP->>Audit: Log trajectory:<br/>reasoning + tool calls
    ACP-->>Client: Response + TrajectoryMetadata
    Note over Audit: Every step recorded:<br/>tool_name, tool_input,<br/>tool_output, reasoning
```

#### Scoperta degli agent in ACP

ACP definisce quattro metodi di scoperta:

```mermaid
graph LR
    A[Agent Discovery] --> B["Runtime<br/>GET /agents"]
    A --> C["Open<br/>.well-known/agent.yml"]
    A --> D["Registry<br/>Centralized catalog"]
    A --> E["Embedded<br/>Container labels"]

    style B fill:#dbeafe,stroke:#2563eb
    style C fill:#d1fae5,stroke:#059669
    style D fill:#fef3c7,stroke:#d97706
    style E fill:#f3e8ff,stroke:#7c3aed
```

L'**AgentManifest** è più semplice dell'Agent Card di A2A:

```json
{
  "name": "summarizer",
  "description": "Summarizes documents with source citations",
  "input_content_types": ["text/plain", "application/pdf"],
  "output_content_types": ["text/plain", "application/json"],
  "metadata": {
    "tags": ["summarization", "RAG"],
    "framework": "BeeAI",
    "capabilities": [
      {
        "name": "Document Summarization",
        "description": "Condenses long documents into key points"
      }
    ],
    "recommended_models": ["llama3.3:70b-instruct-fp16"],
    "license": "Apache-2.0",
    "programming_language": "Python"
  }
}
```

#### Ciclo di vita di un run

ACP usa i "Run" al posto dei "Task". Un Run è un'esecuzione di un agent con tre modalità:

| Modalità | Comportamento |
|---|---|
| `sync` | Bloccante. La risposta contiene il risultato completo. |
| `async` | Restituisce subito 202. Fai polling su `GET /runs/{id}` per lo stato. |
| `stream` | Stream SSE. Gli eventi partono mentre l'agent lavora. |

```mermaid
stateDiagram-v2
    [*] --> created
    created --> in_progress
    in_progress --> completed: success
    in_progress --> failed: error
    in_progress --> awaiting: needs input
    awaiting --> in_progress: client resumes
    in_progress --> cancelling: cancel request
    cancelling --> cancelled

    completed --> [*]
    failed --> [*]
    cancelled --> [*]
```

#### TrajectoryMetadata (la traccia di audit)

Questo è l'elemento distintivo di ACP. Ogni parte di un messaggio può includere metadati che mostrano esattamente cosa ha fatto l'agent:

```json
{
  "role": "agent/researcher",
  "parts": [
    {
      "content_type": "text/plain",
      "content": "The weather in San Francisco is 72F and sunny.",
      "metadata": {
        "kind": "trajectory",
        "message": "I need to check the weather for this location",
        "tool_name": "weather_api",
        "tool_input": { "location": "San Francisco, CA" },
        "tool_output": { "temperature": 72, "condition": "sunny" }
      }
    }
  ]
}
```

Per i settori regolamentati è oro puro. Ogni risposta arriva con una catena di ragionamento dimostrabile: quali strumenti sono stati chiamati, quali input sono stati usati, quali output sono stati ricevuti. Nessuna scatola nera.

ACP supporta anche **CitationMetadata** per l'attribuzione delle fonti:

```json
{
  "kind": "citation",
  "start_index": 0,
  "end_index": 47,
  "url": "https://weather.gov/sf",
  "title": "NWS San Francisco Forecast"
}
```

### ANP (Agent Network Protocol)

**Creato da:** community open source (fondata da GaoWei Chang)
**Repo:** [github.com/agent-network-protocol/AgentNetworkProtocol](https://github.com/agent-network-protocol/AgentNetworkProtocol)
**Problema:** come fanno agent di organizzazioni diverse a fidarsi l'uno dell'altro senza un'autorità centrale?

ANP è il **protocollo di identità decentralizzata**. Costruisce la fiducia usando i Decentralized Identifiers (DID) del W3C e la crittografia end-to-end. A differenza di A2A, dove scopri gli agent tramite endpoint noti, ANP permette agli agent di dimostrare la propria identità in modo crittografico.

ANP ha tre livelli:

```mermaid
graph TB
    subgraph Layer3["Layer 3: Application Protocol"]
        AD[Agent Description Documents]
        DISC[Discovery endpoints]
    end
    subgraph Layer2["Layer 2: Meta-Protocol"]
        NEG[AI-powered protocol negotiation]
        CODE[Dynamic code generation]
    end
    subgraph Layer1["Layer 1: Identity & Secure Communication"]
        DID["did:wba (W3C DID)"]
        HPKE[HPKE E2EE - RFC 9180]
        SIG[Signature verification]
    end

    Layer3 --> Layer2
    Layer2 --> Layer1

    style Layer1 fill:#d1fae5,stroke:#059669
    style Layer2 fill:#dbeafe,stroke:#2563eb
    style Layer3 fill:#f3e8ff,stroke:#7c3aed
```

#### DID Document (struttura reale)

ANP usa un metodo DID personalizzato chiamato `did:wba` (Web-Based Agent). Il DID `did:wba:example.com:user:alice` si risolve in `https://example.com/user/alice/did.json`:

```json
{
  "@context": [
    "https://www.w3.org/ns/did/v1",
    "https://w3id.org/security/suites/jws-2020/v1",
    "https://w3id.org/security/suites/secp256k1-2019/v1"
  ],
  "id": "did:wba:example.com:user:alice",
  "verificationMethod": [
    {
      "id": "did:wba:example.com:user:alice#key-1",
      "type": "EcdsaSecp256k1VerificationKey2019",
      "controller": "did:wba:example.com:user:alice",
      "publicKeyJwk": {
        "crv": "secp256k1",
        "x": "NtngWpJUr-rlNNbs0u-Aa8e16OwSJu6UiFf0Rdo1oJ4",
        "y": "qN1jKupJlFsPFc1UkWinqljv4YE0mq_Ickwnjgasvmo",
        "kty": "EC"
      }
    },
    {
      "id": "did:wba:example.com:user:alice#key-x25519-1",
      "type": "X25519KeyAgreementKey2019",
      "controller": "did:wba:example.com:user:alice",
      "publicKeyMultibase": "z9hFgmPVfmBZwRvFEyniQDBkz9LmV7gDEqytWyGZLmDXE"
    }
  ],
  "authentication": [
    "did:wba:example.com:user:alice#key-1"
  ],
  "keyAgreement": [
    "did:wba:example.com:user:alice#key-x25519-1"
  ],
  "humanAuthorization": [
    "did:wba:example.com:user:alice#key-1"
  ],
  "service": [
    {
      "id": "did:wba:example.com:user:alice#agent-description",
      "type": "AgentDescription",
      "serviceEndpoint": "https://example.com/agents/alice/ad.json"
    }
  ]
}
```

Cose da notare:
- La **separazione delle chiavi** è imposta. Le chiavi di firma (secp256k1) sono distinte dalle chiavi di cifratura (X25519).
- **`humanAuthorization`** è esclusivo di ANP. Queste chiavi richiedono un'approvazione umana esplicita (biometria, password, HSM) prima dell'uso. Le operazioni ad alto rischio, come i trasferimenti di fondi, passano da qui.
- Le chiavi **`keyAgreement`** servono per la crittografia end-to-end HPKE (RFC 9180).
- La sezione **service** collega al documento di descrizione dell'agent.

#### Come funziona la fiducia in ANP

ANP **non** usa un web-of-trust né un grafo di endorsement. La fiducia è bilaterale e verificata a ogni interazione:

```mermaid
sequenceDiagram
    participant A as Agent A
    participant Domain as Agent A's Domain
    participant B as Agent B

    A->>B: HTTP request + DID + signature
    B->>Domain: Fetch DID document (HTTPS)
    Domain-->>B: DID document + public key
    B->>B: Verify signature with public key
    B-->>A: Issue access token
    A->>B: Subsequent requests use token
    Note over A,B: Trust = TLS domain verification<br/>+ DID signature verification<br/>+ Principle of least trust
```

La fiducia nasce da tre fonti:
1. Il **TLS a livello di dominio** verifica l'host del DID document
2. Le **firme crittografiche DID** verificano l'identità dell'agent
3. Il **principio della minima fiducia** concede solo i permessi minimi

Non c'è propagazione della fiducia basata sul gossip né punteggi in stile PageRank. Verifichi ogni agent direttamente tramite il suo DID.

#### Negoziazione del meta-protocollo

È la funzionalità più innovativa di ANP. Quando due agent di ecosistemi diversi si incontrano, non hanno bisogno di formati di dati concordati in anticipo. Negoziano in linguaggio naturale:

```json
{
  "action": "protocolNegotiation",
  "sequenceId": 0,
  "candidateProtocols": "I can communicate using:\n1. JSON-RPC with hotel booking schema\n2. REST with OpenAPI 3.1 spec\n3. Natural language over HTTP",
  "modificationSummary": "Initial proposal",
  "status": "negotiating"
}
```

```mermaid
sequenceDiagram
    participant A as Agent A
    participant B as Agent B

    A->>B: protocolNegotiation (candidateProtocols)
    B->>A: protocolNegotiation (counter-proposal)
    A->>B: protocolNegotiation (accepted)
    Note over A,B: Agents dynamically generate code<br/>to handle the agreed format.<br/>Max 10 rounds, then timeout.
```

Gli agent vanno avanti e indietro (massimo 10 round) finché non si accordano su un formato, poi generano dinamicamente il codice per gestirlo. I valori di stato sono: `negotiating`, `rejected`, `accepted`, `timeout`.

Questo significa che due agent che non si sono mai visti prima possono capire come comunicare senza che nessuno abbia definito in anticipo uno schema condiviso.

### Confronto (corretto)

| | MCP | A2A | ACP | ANP |
|---|---|---|---|---|
| **Creato da** | Anthropic | Google / Linux Foundation | IBM / BeeAI | Community |
| **Formato della specifica** | JSON-RPC | JSON-RPC / REST / gRPC | OpenAPI 3.1 (REST) | JSON-RPC |
| **Uso principale** | Agent verso strumento | Agent verso agent | Agent verso agent | Agent verso agent |
| **Scoperta** | Elenco degli strumenti | `/.well-known/agent-card.json` | `GET /agents`, `/.well-known/agent.yml` | `/.well-known/agent-descriptions`, endpoint di servizio DID |
| **Identità** | Implicita (locale) | Schemi di sicurezza (OAuth, mTLS) | A livello di server | W3C DID (`did:wba`) con E2EE |
| **Traccia di audit** | N/A | Di base (cronologia del task) | TrajectoryMetadata (chiamate agli strumenti, ragionamento) | Non specificata formalmente |
| **Macchina a stati** | N/A | 9 stati del task | 7 stati del run | N/A |
| **Streaming** | N/A | SSE | SSE | Indipendente dal trasporto |
| **Funzionalità distintiva** | Schemi degli strumenti | Agent Card + Skill | Traccia di audit della traiettoria | Negoziazione del meta-protocollo |
| **Ideale per** | Strumenti e dati | Collaborazione dinamica | Settori regolamentati | Fiducia tra organizzazioni |
| **Stato** | Stabile | Stabile (v1.0) | In fusione con A2A | In sviluppo attivo |

### Come lavorano insieme

Questi protocolli non si escludono a vicenda. Un sistema enterprise realistico ne usa più di uno:

```mermaid
graph TB
    subgraph org["Your Organization"]
        RA[Research Agent] <-->|A2A| CA[Coding Agent]
        RA -->|MCP| SS[Search Server]
        CA -->|MCP| GS[GitHub Server]
        AUDIT["All agent responses carry<br/>ACP TrajectoryMetadata"]
    end

    subgraph ext["External (DID verified via ANP)"]
        EA[External Agent]
        PA[Partner Agent]
    end

    RA <-->|ANP + A2A| EA
    CA <-->|ANP + A2A| PA

    style org fill:#f8fafc,stroke:#334155
    style ext fill:#fef2f2,stroke:#991b1b
    style AUDIT fill:#fef3c7,stroke:#d97706
```

- **MCP** collega ogni agent ai propri strumenti
- **A2A** gestisce la collaborazione tra agent (interni ed esterni)
- **ACP** avvolge le risposte in metadati di traiettoria per la verificabilità
- **ANP** fornisce la verifica dell'identità per gli agent che non controlli

```figure
swarm-message-bus
```

## Costruiscilo

### Passo 1: tipi di messaggio di base

Ogni sistema multi-agent parte da un formato di messaggio. Definiamo tipi che corrispondono a quelli usati dai protocolli reali:

```typescript
import crypto from "node:crypto";

type MessageRole = "ROLE_USER" | "ROLE_AGENT";

type MessagePart =
  | { text: string }
  | { data: unknown; mediaType: string }
  | { url: string; filename: string; mediaType: string };

type TrajectoryEntry = {
  reasoning: string;
  toolName?: string;
  toolInput?: unknown;
  toolOutput?: unknown;
  timestamp: number;
};

type AgentMessage = {
  id: string;
  role: MessageRole;
  parts: MessagePart[];
  trajectory?: TrajectoryEntry[];
  replyTo?: string;
  timestamp: number;
};

function createMessage(
  role: MessageRole,
  parts: MessagePart[],
  replyTo?: string
): AgentMessage {
  return {
    id: crypto.randomUUID(),
    role,
    parts,
    replyTo,
    timestamp: Date.now(),
  };
}

function textMessage(role: MessageRole, text: string): AgentMessage {
  return createMessage(role, [{ text }]);
}
```

Nota: `MessagePart` è multimodale (testo, dati strutturati, file) proprio come nelle specifiche reali di A2A e ACP. Come in A2A 1.0, il campo presente (`text`, `data` o `url`) indica che tipo di parte è; non esiste un tag `kind`. `TrajectoryEntry` cattura la catena di ragionamento, in linea con la TrajectoryMetadata di ACP.

### Passo 2: Agent Card e registro A2A

Costruisci una scoperta degli agent che rispetti la specifica A2A reale:

```typescript
type Skill = {
  id: string;
  name: string;
  description: string;
  tags: string[];
  inputModes: string[];
  outputModes: string[];
};

type AgentInterface = {
  url: string;
  protocolBinding: string;
  protocolVersion: string;
};

type AgentCard = {
  name: string;
  description: string;
  version: string;
  supportedInterfaces: AgentInterface[];
  capabilities: {
    streaming: boolean;
    pushNotifications: boolean;
  };
  defaultInputModes: string[];
  defaultOutputModes: string[];
  skills: Skill[];
};

class AgentRegistry {
  private cards: Map<string, AgentCard> = new Map();

  register(card: AgentCard) {
    this.cards.set(card.name, card);
  }

  discoverBySkillTag(tag: string): AgentCard[] {
    return [...this.cards.values()].filter((card) =>
      card.skills.some((skill) => skill.tags.includes(tag))
    );
  }

  discoverByInputMode(mimeType: string): AgentCard[] {
    return [...this.cards.values()].filter(
      (card) =>
        card.defaultInputModes.includes(mimeType) ||
        card.skills.some((skill) => skill.inputModes.includes(mimeType))
    );
  }

  resolve(name: string): AgentCard | undefined {
    return this.cards.get(name);
  }

  listAll(): AgentCard[] {
    return [...this.cards.values()];
  }
}
```

È molto più ricco di una semplice mappa da nome a capacità. Puoi scoprire gli agent per tag delle skill, per tipo MIME di input o per nome, proprio come supporta la specifica A2A reale.

### Passo 3: ciclo di vita del task A2A

Costruisci la macchina a stati completa del task:

```typescript
type TaskState =
  | "TASK_STATE_SUBMITTED"
  | "TASK_STATE_WORKING"
  | "TASK_STATE_INPUT_REQUIRED"
  | "TASK_STATE_AUTH_REQUIRED"
  | "TASK_STATE_COMPLETED"
  | "TASK_STATE_FAILED"
  | "TASK_STATE_CANCELED"
  | "TASK_STATE_REJECTED";

const TERMINAL_STATES: TaskState[] = [
  "TASK_STATE_COMPLETED",
  "TASK_STATE_FAILED",
  "TASK_STATE_CANCELED",
  "TASK_STATE_REJECTED",
];

type TaskStatus = {
  state: TaskState;
  message?: AgentMessage;
  timestamp: number;
};

type Artifact = {
  id: string;
  name: string;
  parts: MessagePart[];
};

type Task = {
  id: string;
  contextId: string;
  status: TaskStatus;
  artifacts: Artifact[];
  history: AgentMessage[];
};

type TaskEvent =
  | { statusUpdate: { taskId: string; status: TaskStatus } }
  | {
      artifactUpdate: {
        taskId: string;
        artifact: Artifact;
        append: boolean;
        lastChunk: boolean;
      };
    };

type TaskHandler = (
  task: Task,
  message: AgentMessage
) => AsyncGenerator<TaskEvent>;

class TaskManager {
  private tasks: Map<string, Task> = new Map();
  private handlers: Map<string, TaskHandler> = new Map();
  private listeners: Map<string, ((event: TaskEvent) => void)[]> = new Map();

  registerHandler(agentName: string, handler: TaskHandler) {
    this.handlers.set(agentName, handler);
  }

  subscribe(taskId: string, listener: (event: TaskEvent) => void) {
    const existing = this.listeners.get(taskId) ?? [];
    existing.push(listener);
    this.listeners.set(taskId, existing);
  }

  async sendMessage(
    agentName: string,
    message: AgentMessage,
    contextId?: string
  ): Promise<Task> {
    const handler = this.handlers.get(agentName);
    if (!handler) {
      const task = this.createTask(contextId);
      task.status = {
        state: "TASK_STATE_REJECTED",
        timestamp: Date.now(),
        message: textMessage("ROLE_AGENT", `No handler for ${agentName}`),
      };
      return task;
    }

    const task = this.createTask(contextId);
    task.history.push(message);
    task.status = { state: "TASK_STATE_SUBMITTED", timestamp: Date.now() };

    this.processTask(task, handler, message).catch((err) => {
      task.status = {
        state: "TASK_STATE_FAILED",
        timestamp: Date.now(),
        message: textMessage("ROLE_AGENT", String(err)),
      };
    });
    return task;
  }

  getTask(taskId: string): Task | undefined {
    return this.tasks.get(taskId);
  }

  cancelTask(taskId: string): boolean {
    const task = this.tasks.get(taskId);
    if (!task || TERMINAL_STATES.includes(task.status.state)) return false;
    task.status = { state: "TASK_STATE_CANCELED", timestamp: Date.now() };
    this.emit(taskId, {
      statusUpdate: { taskId, status: task.status },
    });
    return true;
  }

  private createTask(contextId?: string): Task {
    const task: Task = {
      id: crypto.randomUUID(),
      contextId: contextId ?? crypto.randomUUID(),
      status: { state: "TASK_STATE_SUBMITTED", timestamp: Date.now() },
      artifacts: [],
      history: [],
    };
    this.tasks.set(task.id, task);
    return task;
  }

  private async processTask(
    task: Task,
    handler: TaskHandler,
    message: AgentMessage
  ) {
    task.status = { state: "TASK_STATE_WORKING", timestamp: Date.now() };
    this.emit(task.id, {
      statusUpdate: { taskId: task.id, status: task.status },
    });

    try {
      for await (const event of handler(task, message)) {
        if (TERMINAL_STATES.includes(task.status.state)) break;

        if ("statusUpdate" in event) {
          task.status = event.statusUpdate.status;
        }
        if ("artifactUpdate" in event) {
          const update = event.artifactUpdate;
          const existing = task.artifacts.find(
            (a) => a.id === update.artifact.id
          );
          if (existing && update.append) {
            existing.parts.push(...update.artifact.parts);
          } else {
            task.artifacts.push(update.artifact);
          }
        }
        this.emit(task.id, event);
      }
    } catch (err) {
      task.status = {
        state: "TASK_STATE_FAILED",
        timestamp: Date.now(),
        message: textMessage("ROLE_AGENT", String(err)),
      };
      this.emit(task.id, {
        statusUpdate: { taskId: task.id, status: task.status },
      });
    }
  }

  private emit(taskId: string, event: TaskEvent) {
    for (const listener of this.listeners.get(taskId) ?? []) {
      listener(event);
    }
  }
}
```

Questo implementa il ciclo di vita reale del task A2A: `TASK_STATE_SUBMITTED`, `TASK_STATE_WORKING`, `TASK_STATE_INPUT_REQUIRED`, poi uno stato terminale. Gli handler sono generatori asincroni che emettono eventi `statusUpdate` e `artifactUpdate`, gli stessi wrapper trasportati dallo stream SSE.

### Passo 4: traccia di audit in stile ACP

Avvolgi la comunicazione con il tracciamento della traiettoria:

```typescript
type AuditEntry = {
  runId: string;
  agentName: string;
  input: AgentMessage[];
  output: AgentMessage[];
  trajectory: TrajectoryEntry[];
  status: "created" | "in-progress" | "completed" | "failed" | "awaiting";
  startedAt: number;
  completedAt?: number;
  sessionId?: string;
};

class AuditableRunner {
  private log: AuditEntry[] = [];
  private handlers: Map<
    string,
    (input: AgentMessage[]) => Promise<{
      output: AgentMessage[];
      trajectory: TrajectoryEntry[];
    }>
  > = new Map();

  registerAgent(
    name: string,
    handler: (input: AgentMessage[]) => Promise<{
      output: AgentMessage[];
      trajectory: TrajectoryEntry[];
    }>
  ) {
    this.handlers.set(name, handler);
  }

  async run(
    agentName: string,
    input: AgentMessage[],
    sessionId?: string
  ): Promise<AuditEntry> {
    const entry: AuditEntry = {
      runId: crypto.randomUUID(),
      agentName,
      input: structuredClone(input),
      output: [],
      trajectory: [],
      status: "created",
      startedAt: Date.now(),
      sessionId,
    };
    this.log.push(entry);

    const handler = this.handlers.get(agentName);
    if (!handler) {
      entry.status = "failed";
      return entry;
    }

    entry.status = "in-progress";
    try {
      const result = await handler(input);
      entry.output = structuredClone(result.output);
      entry.trajectory = structuredClone(result.trajectory);
      entry.status = "completed";
      entry.completedAt = Date.now();
    } catch (err) {
      entry.status = "failed";
      entry.trajectory.push({
        reasoning: `Error: ${String(err)}`,
        timestamp: Date.now(),
      });
      entry.completedAt = Date.now();
    }
    return entry;
  }

  getFullAuditLog(): AuditEntry[] {
    return structuredClone(this.log);
  }

  getAuditLogForAgent(agentName: string): AuditEntry[] {
    return structuredClone(
      this.log.filter((e) => e.agentName === agentName)
    );
  }

  getAuditLogForSession(sessionId: string): AuditEntry[] {
    return structuredClone(
      this.log.filter((e) => e.sessionId === sessionId)
    );
  }

  getTrajectoryForRun(runId: string): TrajectoryEntry[] {
    const entry = this.log.find((e) => e.runId === runId);
    return entry ? structuredClone(entry.trajectory) : [];
  }
}
```

Ogni esecuzione di un agent produce una voce di audit completa: cosa è entrato, cosa è uscito e la traiettoria completa di chiamate agli strumenti e passaggi di ragionamento nel mezzo. Puoi interrogare per agent, per sessione o per singolo run.

### Passo 5: verifica dell'identità in stile ANP

Costruisci l'identità e la verifica basate su DID:

```typescript
type VerificationMethod = {
  id: string;
  type: string;
  controller: string;
  publicKeyDer: string;
};

type DIDDocument = {
  id: string;
  verificationMethod: VerificationMethod[];
  authentication: string[];
  keyAgreement: string[];
  humanAuthorization: string[];
  service: { id: string; type: string; serviceEndpoint: string }[];
};

type AgentIdentity = {
  did: string;
  document: DIDDocument;
  privateKey: crypto.KeyObject;
  publicKey: crypto.KeyObject;
};

class IdentityRegistry {
  private documents: Map<string, DIDDocument> = new Map();

  publish(doc: DIDDocument) {
    this.documents.set(doc.id, doc);
  }

  resolve(did: string): DIDDocument | undefined {
    return this.documents.get(did);
  }

  verify(did: string, signature: string, payload: string): boolean {
    const doc = this.documents.get(did);
    if (!doc) return false;

    const authKeyIds = doc.authentication;
    const authKeys = doc.verificationMethod.filter((vm) =>
      authKeyIds.includes(vm.id)
    );

    for (const key of authKeys) {
      const publicKey = crypto.createPublicKey({
        key: Buffer.from(key.publicKeyDer, "base64"),
        format: "der",
        type: "spki",
      });
      const isValid = crypto.verify(
        null,
        Buffer.from(payload),
        publicKey,
        Buffer.from(signature, "hex")
      );
      if (isValid) return true;
    }
    return false;
  }

  requiresHumanAuth(did: string, operationKeyId: string): boolean {
    const doc = this.documents.get(did);
    if (!doc) return false;
    return doc.humanAuthorization.includes(operationKeyId);
  }
}

function createIdentity(domain: string, agentName: string): AgentIdentity {
  const did = `did:wba:${domain}:agent:${agentName}`;
  const { publicKey, privateKey } = crypto.generateKeyPairSync("ed25519");

  const publicKeyDer = publicKey
    .export({ format: "der", type: "spki" })
    .toString("base64");

  const keyId = `${did}#key-1`;
  const encKeyId = `${did}#key-x25519-1`;

  const document: DIDDocument = {
    id: did,
    verificationMethod: [
      {
        id: keyId,
        type: "Ed25519VerificationKey2020",
        controller: did,
        publicKeyDer,
      },
      {
        id: encKeyId,
        type: "X25519KeyAgreementKey2019",
        controller: did,
        publicKeyDer,
      },
    ],
    authentication: [keyId],
    keyAgreement: [encKeyId],
    humanAuthorization: [],
    service: [
      {
        id: `${did}#agent-description`,
        type: "AgentDescription",
        serviceEndpoint: `https://${domain}/agents/${agentName}/ad.json`,
      },
    ],
  };

  return { did, document, privateKey, publicKey };
}

function signPayload(identity: AgentIdentity, payload: string): string {
  return crypto
    .sign(null, Buffer.from(payload), identity.privateKey)
    .toString("hex");
}
```

Questo rispecchia il modello di identità ANP reale: gli agent hanno DID document con chiavi separate per autenticazione, key agreement e autorizzazione umana. L'`IdentityRegistry` simula la risoluzione dei DID (in produzione sarebbero richieste HTTP al dominio dell'agent).

### Passo 6: gateway dei protocolli

Collega tutti e quattro i protocolli in un sistema unificato:

```mermaid
graph LR
    REQ[Incoming Request] --> ANP_V{ANP: Verify DID}
    ANP_V -->|Valid| A2A_D{A2A: Discover Agent}
    ANP_V -->|Invalid| REJECT[Reject]
    A2A_D -->|Found| ACP_A[ACP: Audit Run]
    A2A_D -->|Not Found| REJECT
    ACP_A --> A2A_T[A2A: Create Task]
    A2A_T --> RESULT[Task + Audit Entry]

    style ANP_V fill:#d1fae5,stroke:#059669
    style A2A_D fill:#dbeafe,stroke:#2563eb
    style ACP_A fill:#fef3c7,stroke:#d97706
    style A2A_T fill:#dbeafe,stroke:#2563eb
```

```typescript
class ProtocolGateway {
  private registry: AgentRegistry;
  private taskManager: TaskManager;
  private auditRunner: AuditableRunner;
  private identityRegistry: IdentityRegistry;

  constructor(
    registry: AgentRegistry,
    taskManager: TaskManager,
    auditRunner: AuditableRunner,
    identityRegistry: IdentityRegistry
  ) {
    this.registry = registry;
    this.taskManager = taskManager;
    this.auditRunner = auditRunner;
    this.identityRegistry = identityRegistry;
  }

  async delegateTask(
    fromDid: string,
    signature: string,
    targetAgent: string,
    message: AgentMessage,
    sessionId?: string
  ): Promise<{ task: Task; audit: AuditEntry } | { error: string }> {
    if (!this.identityRegistry.verify(fromDid, signature, message.id)) {
      return { error: "Identity verification failed" };
    }

    const card = this.registry.resolve(targetAgent);
    if (!card) {
      return { error: `Agent ${targetAgent} not found in registry` };
    }

    const audit = await this.auditRunner.run(
      targetAgent,
      [message],
      sessionId
    );
    const task = await this.taskManager.sendMessage(targetAgent, message);

    return { task, audit };
  }

  discoverAndDelegate(
    fromDid: string,
    signature: string,
    skillTag: string,
    message: AgentMessage
  ): Promise<{ task: Task; audit: AuditEntry } | { error: string }> {
    const candidates = this.registry.discoverBySkillTag(skillTag);
    if (candidates.length === 0) {
      return Promise.resolve({
        error: `No agents found with skill tag: ${skillTag}`,
      });
    }
    return this.delegateTask(
      fromDid,
      signature,
      candidates[0].name,
      message
    );
  }
}
```

Il gateway fa quattro cose in una sola chiamata:
1. **ANP**: verifica l'identità del chiamante tramite la firma DID
2. **A2A**: scopre l'agent di destinazione e ne controlla le capacità
3. **ACP**: avvolge l'esecuzione in una traccia di audit con traiettoria
4. **A2A**: crea un task con tracciamento completo del ciclo di vita

### Passo 7: mettere tutto insieme

```typescript
async function protocolDemo() {
  const registry = new AgentRegistry();
  registry.register({
    name: "researcher",
    description: "Searches and summarizes findings",
    version: "1.0.0",
    supportedInterfaces: [
      {
        url: "https://researcher.local/a2a/v1",
        protocolBinding: "JSONRPC",
        protocolVersion: "1.0",
      },
    ],
    capabilities: { streaming: true, pushNotifications: false },
    defaultInputModes: ["text/plain"],
    defaultOutputModes: ["text/plain", "application/json"],
    skills: [
      {
        id: "web-research",
        name: "Web Research",
        description: "Searches the web",
        tags: ["research", "search", "summarization"],
        inputModes: ["text/plain"],
        outputModes: ["application/json"],
      },
    ],
  });
  registry.register({
    name: "coder",
    description: "Writes code from specs",
    version: "1.0.0",
    supportedInterfaces: [
      {
        url: "https://coder.local/a2a/v1",
        protocolBinding: "JSONRPC",
        protocolVersion: "1.0",
      },
    ],
    capabilities: { streaming: false, pushNotifications: false },
    defaultInputModes: ["text/plain", "application/json"],
    defaultOutputModes: ["text/plain"],
    skills: [
      {
        id: "code-gen",
        name: "Code Generation",
        description: "Generates code",
        tags: ["coding", "generation"],
        inputModes: ["text/plain", "application/json"],
        outputModes: ["text/plain"],
      },
    ],
  });

  const taskManager = new TaskManager();
  const auditRunner = new AuditableRunner();

  const researchTrajectory: TrajectoryEntry[] = [];

  taskManager.registerHandler(
    "researcher",
    async function* (task, message) {
      yield {
        statusUpdate: {
          taskId: task.id,
          status: {
            state: "TASK_STATE_WORKING" as const,
            timestamp: Date.now(),
          },
        },
      };

      researchTrajectory.push({
        reasoning: "Searching for React 19 documentation",
        toolName: "web_search",
        toolInput: { query: "React 19 compiler features" },
        toolOutput: {
          results: ["react.dev/blog/react-19", "github.com/react/react"],
        },
        timestamp: Date.now(),
      });

      researchTrajectory.push({
        reasoning: "Extracting key findings from search results",
        toolName: "doc_analysis",
        toolInput: { url: "react.dev/blog/react-19" },
        toolOutput: {
          summary:
            "React 19 compiler auto-memoizes, no manual useMemo needed",
        },
        timestamp: Date.now(),
      });

      yield {
        artifactUpdate: {
          taskId: task.id,
          artifact: {
            id: crypto.randomUUID(),
            name: "research-results",
            parts: [
              {
                data: {
                  findings: [
                    "React 19 compiler auto-memoizes components",
                    "No more manual useMemo/useCallback needed",
                    "Compiler runs at build time, not runtime",
                  ],
                  sources: ["react.dev/blog/react-19"],
                },
                mediaType: "application/json",
              },
            ],
          },
          append: false,
          lastChunk: true,
        },
      };

      yield {
        statusUpdate: {
          taskId: task.id,
          status: {
            state: "TASK_STATE_COMPLETED" as const,
            timestamp: Date.now(),
          },
        },
      };
    }
  );

  auditRunner.registerAgent("researcher", async () => ({
    output: [
      textMessage("ROLE_AGENT", "React 19 compiler auto-memoizes components"),
    ],
    trajectory: researchTrajectory,
  }));

  const identityRegistry = new IdentityRegistry();

  const coderIdentity = createIdentity("coder.local", "coder");
  const researcherIdentity = createIdentity("researcher.local", "researcher");

  identityRegistry.publish(coderIdentity.document);
  identityRegistry.publish(researcherIdentity.document);

  const gateway = new ProtocolGateway(
    registry,
    taskManager,
    auditRunner,
    identityRegistry
  );

  console.log("=== Protocol Demo ===\n");

  console.log("1. Agent Discovery (A2A)");
  const researchAgents = registry.discoverBySkillTag("research");
  console.log(
    `   Found ${researchAgents.length} agent(s):`,
    researchAgents.map((a) => a.name)
  );

  console.log("\n2. Identity Verification (ANP)");
  const message = textMessage("ROLE_USER", "Research React 19 compiler features");
  const signature = signPayload(coderIdentity, message.id);
  const verified = identityRegistry.verify(
    coderIdentity.did,
    signature,
    message.id
  );
  console.log(`   Coder DID: ${coderIdentity.did}`);
  console.log(`   Signature verified: ${verified}`);

  console.log("\n3. Task Delegation (A2A + ACP + ANP)");
  const result = await gateway.delegateTask(
    coderIdentity.did,
    signature,
    "researcher",
    message,
    "session-001"
  );

  if ("error" in result) {
    console.log(`   Error: ${result.error}`);
    return;
  }

  console.log(`   Task ID: ${result.task.id}`);
  console.log(`   Task state: ${result.task.status.state}`);
  console.log(`   Artifacts: ${result.task.artifacts.length}`);

  console.log("\n4. Audit Trail (ACP)");
  console.log(`   Run ID: ${result.audit.runId}`);
  console.log(`   Status: ${result.audit.status}`);
  console.log(`   Trajectory steps: ${result.audit.trajectory.length}`);
  for (const step of result.audit.trajectory) {
    console.log(`     - ${step.reasoning}`);
    if (step.toolName) {
      console.log(`       Tool: ${step.toolName}`);
    }
  }

  console.log("\n5. Full Audit Log");
  const fullLog = auditRunner.getFullAuditLog();
  console.log(`   Total runs: ${fullLog.length}`);
  for (const entry of fullLog) {
    const duration = entry.completedAt
      ? `${entry.completedAt - entry.startedAt}ms`
      : "in-progress";
    console.log(`   ${entry.agentName}: ${entry.status} (${duration})`);
  }
}

protocolDemo().catch((err) => {
  console.error("Protocol demo failed:", err);
  process.exitCode = 1;
});
```

## Cosa può andare storto

I protocolli risolvono il percorso felice. Ecco cosa si rompe in produzione:

**Schema drift.** L'agent A pubblica una Agent Card che dichiara output `application/json`. Ma lo schema JSON cambia tra una versione e l'altra. L'agent B interpreta il vecchio formato e ottiene spazzatura. Soluzione: versiona le skill e gli schemi di output. La specifica A2A supporta `version` sulle Agent Card proprio per questo.

**Violazioni della macchina a stati.** Un handler di un agent emette un aggiornamento di stato `TASK_STATE_COMPLETED`, poi prova a emettere altri artifact. Il task è immutabile. Il tuo codice scarta in silenzio gli aggiornamenti oppure lancia un'eccezione. Soluzione: controlla lo stato terminale prima di emettere. Il `TaskManager` qui sopra lo impone con il `break` dopo gli stati terminali.

**Fallimenti nella risoluzione della fiducia.** L'agent A prova a verificare il DID dell'agent B, ma il dominio dell'agent B è giù. Il DID document non può essere recuperato. Fallisci in modo aperto (accetti agent non verificati) o chiuso (rifiuti tutto)? ANP raccomanda il fail closed, con il principio della minima fiducia.

**Gonfiore della traiettoria.** Il logging della traiettoria ACP è potente ma costoso. Un agent complesso che fa 200 chiamate a strumenti per run produce voci di audit enormi. Soluzione: registra la traiettoria con livelli di dettaglio configurabili. Registra nomi e I/O degli strumenti per la conformità, salta i passaggi di ragionamento per i workload non regolamentati.

**Thundering herd nella scoperta.** 50 agent interrogano `GET /agents` tutti insieme all'avvio. Soluzione: metti in cache le Agent Card con un TTL, scagliona gli intervalli di scoperta oppure usa una registrazione basata su push invece del polling.

## Usalo

### Implementazioni reali

**A2A** è il più maturo. La [specifica ufficiale](https://github.com/google/A2A) di Google è open source sotto la Linux Foundation. SDK per Python e TypeScript. Se i tuoi agent hanno bisogno di scoperta dinamica e collaborazione, parti da qui.

**ACP** sta confluendo in A2A. Il [progetto BeeAI](https://github.com/i-am-bee/acp) di IBM ha creato ACP come alternativa REST-first, ma il concetto di trajectory metadata viene assorbito nell'ecosistema A2A. Usa i pattern di ACP (logging della traiettoria, ciclo di vita del run) anche se usi A2A come trasporto.

**ANP** è il più sperimentale. Il [repo della community](https://github.com/agent-network-protocol/AgentNetworkProtocol) ha un SDK Python (AgentConnect). Il concetto di negoziazione del meta-protocollo è davvero nuovo. Da tenere d'occhio per i deployment di agent tra organizzazioni diverse.

**MCP** è già trattato nella Phase 13. Se vuoi che gli agent usino strumenti, MCP è lo standard.

### Scegliere il protocollo giusto

```mermaid
graph TD
    START{Do agents need<br/>to use tools?}
    START -->|Yes| MCP_R[Use MCP]
    START -->|No| TALK{Do agents need to<br/>talk to each other?}
    TALK -->|No| NONE[You don't need<br/>a protocol]
    TALK -->|Yes| AUDIT{Need audit trails<br/>for compliance?}
    AUDIT -->|Yes| ACP_R[A2A + ACP<br/>trajectory patterns]
    AUDIT -->|No| ORG{All agents<br/>within your org?}
    ORG -->|Yes| A2A_R[A2A<br/>Agent Cards + Tasks]
    ORG -->|No| INFRA{Shared<br/>infrastructure?}
    INFRA -->|Yes| BROKER[A2A + message broker]
    INFRA -->|No| ANP_R[ANP + A2A<br/>DID verification]

    style MCP_R fill:#d1fae5,stroke:#059669
    style A2A_R fill:#dbeafe,stroke:#2563eb
    style ACP_R fill:#fef3c7,stroke:#d97706
    style ANP_R fill:#f3e8ff,stroke:#7c3aed
    style BROKER fill:#e0e7ff,stroke:#4338ca
```

## Mettilo in produzione

Questa lezione produce:
- `code/main.ts` -- implementazione completa di tutti e quattro i pattern di protocollo
- `outputs/prompt-protocol-selector.md` -- un prompt che ti aiuta a scegliere i protocolli per il tuo sistema

## Esercizi

1. **Delega di task multi-hop.** Estendi il `TaskManager` in modo che un handler di un agent possa delegare sottotask ad altri agent. Il ricercatore riceve un task, delega i sottotask "search" e "summarize" a due agent specialisti, aspetta che entrambi finiscano, poi unisce i risultati nei propri artifact.

2. **Traccia di audit in streaming.** Modifica l'`AuditableRunner` per supportare la modalità streaming. Invece di aspettare il risultato completo, emetti aggiornamenti di `AuditEntry` in tempo reale man mano che vengono aggiunte voci di traiettoria. Usa un generatore asincrono che produce snapshot dell'audit.

3. **Rotazione dei DID.** Aggiungi la rotazione delle chiavi all'`IdentityRegistry`. Un agent dovrebbe poter pubblicare un nuovo DID document con chiavi aggiornate mantenendo un riferimento `previousDid`. I verificatori dovrebbero accettare le firme sia della chiave corrente sia di quella precedente durante un periodo di tolleranza.

4. **Negoziazione del protocollo.** Implementa il concetto di meta-protocollo di ANP. Due agent si scambiano messaggi `protocolNegotiation` con formati candidati (per esempio "I can speak JSON-RPC" contro "I prefer REST"). Dopo al massimo 3 round, si accordano su un formato oppure va in timeout. Il formato concordato determina quale `TaskManager` o `AuditableRunner` usano.

5. **Scoperta con rate limit.** Aggiungi un wrapper `RateLimitedRegistry` che mette in cache le ricerche delle Agent Card con un TTL configurabile e limita le query di scoperta per agent al secondo. Simula un thundering herd di 100 agent che si scoprono a vicenda all'avvio e misura la differenza.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| MCP | "Il protocollo per gli strumenti AI" | Un protocollo client-server con cui gli agent scoprono e usano gli strumenti. Agent-to-tool, non agent-to-agent. |
| A2A | "Il protocollo di Google per gli agent" | Un protocollo peer-to-peer per la collaborazione tra agent sotto la Linux Foundation. Scoperta tramite Agent Card, ciclo di vita del task a 9 stati, streaming via SSE. Supporta binding JSON-RPC, REST e gRPC. |
| ACP | "Messaggistica enterprise per agent" | L'API REST di IBM/BeeAI per i run degli agent con TrajectoryMetadata: ogni risposta porta con sé l'intera catena di ragionamento e di chiamate agli strumenti. In fusione con A2A. |
| ANP | "Identità decentralizzata per agent" | Un protocollo della community che usa `did:wba` (DID) per l'identità crittografica, HPKE per l'E2EE e la negoziazione del meta-protocollo guidata dall'AI per agent che non si sono mai visti. |
| Agent Card | "Il biglietto da visita di un agent" | Un documento JSON in `/.well-known/agent-card.json` che descrive skill, tipi MIME supportati, schemi di sicurezza e protocol binding. |
| DID | "ID decentralizzato" | Standard W3C per identità verificabili in modo crittografico, ospitate sul dominio dell'agent stesso. ANP usa il metodo `did:wba`. |
| TrajectoryMetadata | "La ricevuta di audit" | Il meccanismo di ACP per allegare a ogni risposta di un agent i passaggi di ragionamento, le chiamate agli strumenti e i relativi input/output. |
| Meta-protocollo | "Agent che negoziano come parlarsi" | L'approccio di ANP in cui gli agent usano il linguaggio naturale per accordarsi dinamicamente sui formati dei dati, poi generano il codice per gestirli. |
| Task | "Un'unità di lavoro" | L'oggetto con stato di A2A che traccia il lavoro dall'invio al completamento. Immutabile una volta terminale. |

## Letture consigliate

- [Google A2A specification](https://github.com/google/A2A) -- specifica ufficiale e SDK (v1.0.1, Linux Foundation)
- [IBM/BeeAI ACP specification](https://github.com/i-am-bee/acp) -- specifica OpenAPI 3.1 per i run degli agent e i trajectory metadata
- [Agent Network Protocol](https://github.com/agent-network-protocol/AgentNetworkProtocol) -- identità basata su DID, E2EE, negoziazione del meta-protocollo
- [Model Context Protocol docs](https://modelcontextprotocol.io/) -- la specifica MCP di Anthropic (trattata nella Phase 13)
- [W3C Decentralized Identifiers](https://www.w3.org/TR/did-core/) -- lo standard di identità alla base di ANP
- [RFC 9180 (HPKE)](https://www.rfc-editor.org/rfc/rfc9180) -- lo schema di cifratura usato da ANP per l'E2EE
- [FIPA Agent Communication Language](http://www.fipa.org/specs/fipa00061/SC00061G.html) -- il precursore accademico dei moderni protocolli per agent
