# A2A — Il protocollo Agent-to-Agent

> Google ha annunciato A2A nell'aprile 2025; ad aprile 2026 la specifica si trova su https://a2a-protocol.org/latest/specification/ e più di 150 organizzazioni la sostengono. A2A è il complemento orizzontale di MCP (Lezione 13): dove MCP è verticale (agent ↔ strumenti), A2A è peer-to-peer (agent ↔ agent). Definisce le Agent Card (scoperta), i task con artefatti (testo, dati strutturati, video), cicli di vita dei task opachi e l'autenticazione. I sistemi in produzione abbinano sempre più spesso MCP e A2A. Google Cloud ha integrato il supporto ad A2A in Vertex AI Agent Builder nel corso del 2025-2026.

**Type:** Learn + Build
**Languages:** Python (stdlib, `http.server`, `json`), TypeScript
**Prerequisites:** Phase 16 · 04 (Primitive Model)
**Time:** ~75 minutes

## Problema

Il tuo agent deve chiamare un altro agent su un altro sistema. Come? Puoi esporre un endpoint HTTP, definire uno schema JSON su misura e sperare che l'altra parte lo parli. Ogni coppia di agent diventa un'integrazione personalizzata.

A2A è il protocollo universale per quella chiamata. Scoperta standard, modello di task standard, trasporto standard, artefatti standard. Come HTTP+REST, ma con gli agent come cittadini di prima classe.

## Concetto

### I quattro elementi

**Agent Card.** Un documento JSON in `/.well-known/agent-card.json` che descrive l'agent: nome, competenze (skill), `supportedInterfaces` (URL dell'endpoint, binding del protocollo, versione del protocollo), tipi di media predefiniti di input e output, e requisiti di autenticazione (`securitySchemes` più `securityRequirements`). La scoperta avviene leggendo la card.

```http
GET /.well-known/agent-card.json HTTP/1.1
Host: agent.example.com
```

```json
{
  "name": "code-review-agent",
  "description": "Reviews Python and TypeScript code.",
  "version": "1.0.0",
  "supportedInterfaces": [
    {
      "url": "https://agent.example.com",
      "protocolBinding": "HTTP+JSON",
      "protocolVersion": "1.0"
    }
  ],
  "capabilities": {"streaming": false, "pushNotifications": false},
  "securitySchemes": {
    "bearer": {"httpAuthSecurityScheme": {"scheme": "Bearer"}}
  },
  "securityRequirements": [{"schemes": {"bearer": {"list": []}}}],
  "defaultInputModes": ["text/plain", "application/json"],
  "defaultOutputModes": ["application/json"],
  "skills": [
    {
      "id": "review-python",
      "name": "Review Python",
      "description": "Reviews Python code.",
      "tags": ["code-review", "python"]
    },
    {
      "id": "review-typescript",
      "name": "Review TypeScript",
      "description": "Reviews TypeScript code.",
      "tags": ["code-review", "typescript"]
    }
  ]
}
```

**Task.** L'unità di lavoro. Un oggetto asincrono e con stato, dotato di un ciclo di vita: `TASK_STATE_SUBMITTED` → `TASK_STATE_WORKING` → `TASK_STATE_COMPLETED` / `TASK_STATE_FAILED` / `TASK_STATE_CANCELED`. Il client invia un messaggio, il server crea il task e il client fa polling o si sottoscrive per ricevere aggiornamenti.

**Artefatto (Artifact).** Il tipo di risultato prodotto da un task. Testo, JSON strutturato, immagine, video, audio. Gli artefatti sono tipizzati: ogni parte porta uno tra `text`, `raw`, `url` o `data` e può indicare il proprio `mediaType`, quindi le diverse modalità sono di prima classe.

**Ciclo di vita opaco.** A2A non prescrive *come* l'agent remoto risolve il task. Il client vede le transizioni di stato e gli artefatti; l'implementazione è libera di usare qualsiasi framework.

### La divisione tra MCP e A2A

- **MCP** (Lezione 13): agent ↔ strumento. L'agent legge e scrive via JSON-RPC verso un server di strumenti. Senza stato per impostazione predefinita.
- **A2A**: agent ↔ agent. Protocollo tra pari; entrambe le parti sono agent con un proprio ragionamento.

I sistemi multi-agent in produzione usano entrambi. Un peer A2A chiama strumenti MCP dal proprio lato. La divisione mantiene separate le due responsabilità.

### Flusso di scoperta

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Agent server
    C->>S: GET /.well-known/agent-card.json
    S-->>C: Agent Card JSON
    C->>S: POST /message:send (returnImmediately)
    S-->>C: task, TASK_STATE_SUBMITTED
    C->>S: GET /tasks/{id}
    S-->>C: TASK_STATE_WORKING
    C->>S: GET /tasks/{id}
    S-->>C: TASK_STATE_COMPLETED, artifacts
```

Queste sono le route del binding HTTP+JSON, e ogni richiesta porta `A2A-Version: 1.0`. Per impostazione predefinita `SendMessage` blocca finché il task non raggiunge uno stato terminale o interrotto, quindi un client che fa polling imposta `configuration.returnImmediately` per riavere subito il task.

Oppure con lo streaming: `POST /message:stream` restituisce Server-Sent Events (prima un `task`, poi eventi `statusUpdate` e `artifactUpdate`), e `/tasks/{id}:subscribe` si ricollega a un task in esecuzione. Lo stream si chiude quando il task raggiunge uno stato terminale; non esiste alcun flag `final`.

### Autenticazione

A2A supporta tre pattern comuni:

- **Bearer token**: OAuth2 oppure opaco (`httpAuthSecurityScheme` o `oauth2SecurityScheme`).
- **mTLS**: TLS reciproco; le organizzazioni dimostrano l'identità l'una all'altra (`mtlsSecurityScheme`).
- **API key**: una chiave in un header, in un parametro di query o in un cookie (`apiKeySecurityScheme`).

L'autenticazione è dichiarata nell'Agent Card: `securitySchemes` dà un nome a ogni schema e `securityRequirements` dice quali un client deve soddisfare. I client li scoprono e si adeguano.

### Più di 150 organizzazioni ad aprile 2026

L'adozione enterprise ha fatto crescere A2A. Il punto principale: A2A è diventato il modo in cui i sistemi di agent enterprise attraversano i confini di fiducia. Google Cloud ha rilasciato il supporto ad A2A in Vertex AI Agent Builder; Microsoft Agent Framework lo supporta; la maggior parte dei framework principali (LangGraph, CrewAI, AutoGen) offre adattatori A2A.

### Dove A2A vince

- **Chiamate tra organizzazioni.** L'agent dell'azienda A chiama l'agent dell'azienda B. Senza A2A, ogni coppia è un contratto su misura.
- **Framework eterogenei.** Un agent LangGraph chiama un agent CrewAI che chiama un agent Python personalizzato. A2A normalizza.
- **Artefatti tipizzati.** Risultato video, JSON strutturato, audio: tutti di prima classe.
- **Task di lunga durata.** Ciclo di vita opaco + polling rendono semplici i task che durano ore.

### Dove A2A fatica

- **Micro-chiamate sensibili alla latenza.** Il ciclo di vita di A2A è asincrono. La comunicazione agent-to-agent sotto il millisecondo non si adatta; usa una RPC diretta.
- **Agent strettamente accoppiati nello stesso processo.** Se entrambi gli agent girano nello stesso processo Python, il round-trip HTTP di A2A è eccessivo.
- **Piccoli team.** Il costo della specifica è reale; gli agent solo interni potrebbero non aver bisogno di tanta formalità.

### A2A contro ACP, ANP, NLIP

Tra il 2024 e il 2026 sono emerse diverse specifiche affini:

- **ACP** (IBM/Linux Foundation) — predecessore di A2A, con un ambito più ristretto.
- **ANP** (Agent Network Protocol) — molto orientato alla scoperta tra pari, decentralizzato per impostazione predefinita.
- **NLIP** (Ecma Natural Language Interaction Protocol, standardizzato a dicembre 2025) — tipo di contenuto in linguaggio naturale.

Ad aprile 2026 A2A è il protocollo tra pari più adottato. Per il confronto vedi arXiv:2505.02279 (Liu et al., "A Survey of Agent Interoperability Protocols").

```figure
sw-agent-card-discovery
```

## Costruiscilo

`code/main.py` implementa un server e un client A2A minimali con `http.server` e JSON, sul binding HTTP+JSON 1.0. Il server:

- espone `/.well-known/agent-card.json`,
- accetta `POST /message:send`,
- gestisce lo stato dei task,
- restituisce gli artefatti su `GET /tasks/{id}`.

Il client:

- recupera l'Agent Card,
- invia un messaggio con `returnImmediately`,
- fa polling fino al completamento,
- legge l'artefatto.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

Lo script avvia il server in un thread in background, poi esegue il client contro di esso. Vedi il flusso completo: scoperta, invio, polling, artefatto.

## Usalo

`outputs/skill-a2a-integrator.md` progetta un'integrazione A2A: contenuto dell'Agent Card, schemi dei task, scelta dell'autenticazione, streaming o polling.

## Mettilo in produzione

Checklist:

- **Fissa la versione della specifica.** A2A è ancora in evoluzione; ogni voce di `supportedInterfaces` dichiara il proprio `protocolVersion`, e i client inviano `A2A-Version: 1.0`.
- **Creazione dei task idempotente.** Gli invii duplicati (retry di rete) dovrebbero produrre un solo task. Deduplica sul `messageId` del client.
- **Schemi degli artefatti.** Dichiara quali forme restituisce l'agent; i consumatori dovrebbero validarle.
- **Limiti di frequenza (rate limit) + autenticazione.** A2A è esposto al pubblico; applica la normale sicurezza web.
- **Dead-letter per i task falliti.** Ispeziona i pattern nel tempo per individuare tipi di errore ricorrenti.

## Esercizi

1. Esegui `code/main.py`. Verifica che il client scopra il server e riceva l'artefatto corretto.
2. Aggiungi una seconda skill al server (per esempio "summarize"). Aggiorna l'Agent Card. Scrivi un client che scelga la skill in base al tipo di task. Una richiesta 1.0 non ha un campo skill, quindi il server instrada in base alle parti del messaggio.
3. Implementa `POST /message:stream`: rispondi con Server-Sent Events (prima un `task`, poi eventi `statusUpdate`) e chiudi lo stream in uno stato terminale. Cosa deve fare diversamente il client?
4. Leggi la specifica A2A (https://a2a-protocol.org/latest/specification/). Individua tre cose che la specifica impone e che questa demo non implementa.
5. Confronta A2A (scoperta tramite Agent Card) con MCP (elenco delle capacità lato server tramite `listTools`). Qual è il compromesso tra agent che si autodescrivono e sondaggio delle capacità?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| A2A | "Agent-to-agent" | Protocollo tra pari con cui gli agent chiamano altri agent attraverso sistemi diversi. Google 2025. |
| Agent Card | "Il biglietto da visita dell'agent" | JSON in `/.well-known/agent-card.json` che descrive skill, `supportedInterfaces`, autenticazione. |
| Task | "L'unità di lavoro" | Oggetto asincrono con stato e ciclo di vita; gli artefatti vengono prodotti al completamento. |
| Artefatto | "Il risultato" | Output tipizzato: testo, JSON strutturato, immagine, video, audio. Media di prima classe. |
| Ciclo di vita opaco | "Come si risolve è affare dell'agent" | Il client vede le transizioni di stato; il server è libero di scegliere framework e strumenti. |
| Scoperta (discovery) | "Trovare l'agent" | `GET /.well-known/agent-card.json` restituisce la card. |
| MCP contro A2A | "Strumenti contro pari" | MCP: verticale agent ↔ strumento. A2A: orizzontale agent ↔ agent. |
| ACP / ANP / NLIP | "Protocolli cugini" | Specifiche affini; A2A è la più adottata nel 2026. |

## Letture consigliate

- [A2A specification](https://a2a-protocol.org/latest/specification/) — la specifica canonica
- [A2A v1.0.1 release](https://github.com/a2aproject/A2A/tree/v1.0.1): il `docs/specification.md` e lo `specification/a2a.proto` con tag che questa lezione segue
- [Google Developers Blog — A2A announcement](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/) — il post di lancio di aprile 2025
- [A2A GitHub repo](https://github.com/a2aproject/A2A) — implementazioni di riferimento e SDK
- [Liu et al. — A Survey of Agent Interoperability Protocols](https://arxiv.org/html/2505.02279v1) — confronto tra MCP, ACP, A2A, ANP
