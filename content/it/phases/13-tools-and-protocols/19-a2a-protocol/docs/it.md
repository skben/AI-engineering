# A2A: il protocollo Agent-to-Agent

> MCP collega agent e strumenti. A2A (Agent2Agent) collega agent e agent: è un protocollo aperto che permette a agent opachi, costruiti su framework diversi, di collaborare. Rilasciato da Google nell'aprile 2025, donato alla Linux Foundation nel giugno 2025, ha raggiunto la v1.0 nell'aprile 2026 con oltre 150 sostenitori, tra cui AWS, Cisco, Microsoft, Salesforce, SAP e ServiceNow. Ha assorbito l'ACP di IBM e ha aggiunto l'estensione AP2 per i pagamenti. Questa lezione illustra l'Agent Card, il ciclo di vita dei Task e i tre binding del protocollo, usando i nomi sul wire di A2A 1.0.1.

**Type:** Build
**Languages:** Python (stdlib, Agent Card + Task harness)
**Prerequisites:** Phase 13 · 06 (MCP fundamentals), Phase 13 · 08 (MCP client)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Distinguere i casi d'uso agent-to-tool (MCP) da quelli agent-to-agent (A2A).
- Pubblicare un'Agent Card in `/.well-known/agent-card.json` con skill e metadati `supportedInterfaces`.
- Percorrere il ciclo di vita del Task: `TASK_STATE_SUBMITTED`, `TASK_STATE_WORKING`, `TASK_STATE_INPUT_REQUIRED` e gli stati terminali `TASK_STATE_COMPLETED`, `TASK_STATE_FAILED`, `TASK_STATE_CANCELED`, `TASK_STATE_REJECTED`.
- Usare Message le cui Part contengono ciascuna uno tra `text`, `raw`, `url` o `data`, e gli Artifact come output.

## Il problema

Un agent di assistenza clienti deve delegare la stesura di report a un agent scrittore specializzato. Le opzioni prima di A2A:

- API REST personalizzata. Funziona, ma ogni coppia è una soluzione una tantum.
- Codebase condiviso. Richiede che i due agent usino lo stesso framework.
- MCP. Non si adatta: MCP serve a chiamare strumenti, non a far collaborare due agent preservando il ragionamento interno opaco di ciascuno.

A2A colma il vuoto. Modella l'interazione come un agent che invia un Task a un altro, con un ciclo di vita, messaggi e artifact. Lo stato interno dell'agent chiamato resta opaco: il chiamante vede solo le transizioni di stato del task e gli output finali.

A2A è il protocollo che permette a agent di framework diversi di parlarsi. Non sostituisce MCP: i due sono complementari.

## Il concetto

### Agent Card

Ogni agent conforme ad A2A pubblica una card in `/.well-known/agent-card.json`:

```json
{
  "name": "research-agent",
  "description": "Summarizes academic papers and drafts citations.",
  "version": "1.2.0",
  "supportedInterfaces": [
    {
      "url": "https://research.example.com/a2a",
      "protocolBinding": "JSONRPC",
      "protocolVersion": "1.0"
    }
  ],
  "capabilities": {"streaming": true, "pushNotifications": true},
  "securitySchemes": {
    "bearer": {"httpAuthSecurityScheme": {"scheme": "Bearer"}}
  },
  "securityRequirements": [{"schemes": {"bearer": {"list": []}}}],
  "defaultInputModes": ["text/plain"],
  "defaultOutputModes": ["text/markdown"],
  "skills": [
    {
      "id": "summarize_paper",
      "name": "Summarize a paper",
      "description": "Read a paper PDF and produce a 3-paragraph summary.",
      "tags": ["research", "summarization"],
      "inputModes": ["text/plain", "application/pdf"],
      "outputModes": ["text/markdown"]
    }
  ]
}
```

La discovery si basa su URL: recupera la card, scegli la prima voce di `supportedInterfaces` il cui `protocolBinding` è parlato dal tuo client ed elenca le skill. Le modalità di input e output sono media type.

### Agent Card firmate

Una card può portare un array `signatures`. Ogni voce è un JWS (RFC 7515) calcolato sul JSON canonico RFC 8785 della card, escludendo il campo `signatures`. I consumatori canonicalizzano la card allo stesso modo e verificano. Previene l'impersonificazione.

### Ciclo di vita del Task

```text
TASK_STATE_SUBMITTED
  -> TASK_STATE_WORKING
  -> TASK_STATE_COMPLETED | TASK_STATE_FAILED | TASK_STATE_CANCELED | TASK_STATE_REJECTED

TASK_STATE_WORKING
  -> TASK_STATE_INPUT_REQUIRED
  -> TASK_STATE_WORKING (the client sends a message with the same taskId)
```

I client iniziano con `SendMessage`, e il server crea il Task. L'agent chiamato attraversa gli stati; i client fanno polling con `GetTask` oppure ricevono uno stream SSE con `SendStreamingMessage` e `SubscribeToTask`. Uno stream porta eventi `statusUpdate` e `artifactUpdate` e si chiude quando il task raggiunge uno stato terminale. Non esiste un flag `final`.

### Message e Part

Un messaggio ha un `messageId`, un `role` (`ROLE_USER` o `ROLE_AGENT`) e una o più Part. Ogni Part contiene esattamente un campo di contenuto, e il nome di quel campo è il tipo. Non esiste un campo `kind`.

- `text`: contenuto testuale semplice.
- `raw`: byte di un file, in base64 dentro il JSON, di solito con `filename` e `mediaType`.
- `url`: un link al contenuto di un file.
- `data`: payload JSON strutturato (input strutturato per l'agent chiamato).

Esempio:

```json
{
  "messageId": "msg-001",
  "role": "ROLE_USER",
  "parts": [
    {"text": "Summarize this paper."},
    {"raw": "...", "filename": "paper.pdf", "mediaType": "application/pdf"},
    {"data": {"targetLength": "3 paragraphs"}, "mediaType": "application/json"}
  ]
}
```

### Artifact

Gli output sono Artifact, non stringhe grezze. Un Artifact è un output con nome e tipo:

```json
{
  "artifactId": "art-001",
  "name": "summary",
  "parts": [{"text": "...", "mediaType": "text/markdown"}]
}
```

Gli Artifact possono essere trasmessi in streaming a blocchi. Ogni evento `artifactUpdate` porta l'artifact più `append` e `lastChunk`. Il chiamante accumula.

### Tre binding del protocollo

1. **JSON-RPC 2.0 su HTTP** (`JSONRPC`). POST per le richieste, SSE per lo streaming. I metodi sono in PascalCase: `SendMessage`, `SendStreamingMessage`, `GetTask`, `ListTasks`, `CancelTask`, `SubscribeToTask`, `CreateTaskPushNotificationConfig`, `GetTaskPushNotificationConfig`, `ListTaskPushNotificationConfigs`, `DeleteTaskPushNotificationConfig` e `GetExtendedAgentCard`.
2. **gRPC** (`GRPC`). Per gli ambienti enterprise in cui gRPC è nativo. Stessi nomi di metodo.
3. **HTTP+JSON/REST** (`HTTP+JSON`). URL di risorsa come `POST /message:send` e `GET /tasks/{id}`.

Tutti e tre i binding portano lo stesso modello di dati. Ogni voce di `supportedInterfaces` nomina un binding e il suo `protocolVersion`. I client inviano l'header `A2A-Version: 1.0` a ogni richiesta, perché un server legge una richiesta che ne è priva come versione 0.3.

```http
POST /a2a HTTP/1.1
Host: research.example.com
Content-Type: application/json
A2A-Version: 1.0

{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "SendMessage",
  "params": {
    "message": {
      "messageId": "msg-001",
      "role": "ROLE_USER",
      "parts": [{"text": "Summarize this paper."}]
    }
  }
}
```

### Preservazione dell'opacità

Un principio di progetto fondamentale: lo stato interno dell'agent chiamato è opaco. Il chiamante vede lo stato del task e gli artifact. La chain-of-thought dell'agent chiamato, le sue chiamate a strumenti, la delega a sub-agent: tutto invisibile. È diverso da MCP, dove le chiamate agli strumenti sono trasparenti.

Motivazione: A2A permette a concorrenti di collaborare senza rivelare i propri interni. Con A2A si può "chiamare questo agent di assistenza clienti" senza che il chiamante scopra come quell'agent implementa il servizio.

### Cronologia

- **2025-04-09.** Google annuncia A2A.
- **2025-06-23.** Donato alla Linux Foundation.
- **2025-08.** Assorbe l'ACP di IBM.
- **2025-09.** Esce l'estensione AP2 (Agent Payments).
- **2026-04.** Rilascio della v1.0 con oltre 150 organizzazioni sostenitrici.

### Relazione con MCP

| Dimensione | MCP | A2A |
|-----------|-----|-----|
| Caso d'uso | Agent-to-tool | Agent-to-agent |
| Opacità | Chiamate a strumenti trasparenti | Ragionamento interno opaco |
| Chiamante tipico | Runtime dell'agent | Un altro agent |
| Stato | Risultato della chiamata allo strumento | Task con ciclo di vita |
| Autorizzazione | OAuth 2.1 (Phase 13 · 16) | `securitySchemes` + `securityRequirements` dell'Agent Card |
| Trasporto | Stdio / Streamable HTTP | JSON-RPC / gRPC / HTTP+JSON |

Usa MCP quando vuoi invocare uno strumento specifico. Usa A2A quando vuoi delegare un intero task a un altro agent. Molti sistemi di produzione usano entrambi: un agent usa MCP per il proprio livello di strumenti e A2A per il proprio livello di collaborazione.

```figure
a2a-task-lifecycle
```

## Usalo

`code/main.py` implementa un harness A2A minimale: l'agent scrittore pubblica la propria card, l'agent di ricerca gli invia una richiesta `SendMessage` con una Part PDF e un'istruzione testuale, e il task passa da `TASK_STATE_WORKING` a `TASK_STATE_INPUT_REQUIRED`, poi di nuovo a `TASK_STATE_WORKING` e infine a `TASK_STATE_COMPLETED`, prima di restituire un artifact di testo. Tutto in stdlib; usa un trasporto in memoria per concentrarsi sulle forme dei messaggi.

Cosa osservare:

- La forma JSON dell'Agent Card.
- L'assegnazione lato server del task id e le transizioni di stato.
- Le Part tipizzate in base a quale campo di contenuto è presente.
- Il ramo `TASK_STATE_INPUT_REQUIRED` a metà task.
- La restituzione dell'artifact al completamento.

## Mettilo in produzione

Questa lezione produce `outputs/skill-a2a-agent-spec.md`. Dato un nuovo agent che deve poter essere chiamato da altri agent, la skill produce il JSON dell'Agent Card, lo schema delle skill e il progetto dell'endpoint.

## Esercizi

1. Esegui `code/main.py`. Traccia l'intero ciclo di vita del Task, compresa la pausa `TASK_STATE_INPUT_REQUIRED` in cui l'agent chiamato chiede un chiarimento.

2. Aggiungi un'Agent Card firmata. Inserisci una voce JWS in `signatures` con `alg` impostato a `HS256`, firmando il JSON canonico della card senza il campo `signatures`. Scrivi un verificatore e conferma che fallisce su una card modificata.

3. Implementa lo streaming del task con `SendStreamingMessage`: l'agent scrittore emette il `task`, tre blocchi `artifactUpdate` e uno `statusUpdate` con `TASK_STATE_COMPLETED`, poi chiude lo stream. Il chiamante accumula i blocchi.

4. Progetta un agent A2A che incapsula un server MCP. Mappa ogni strumento MCP su una skill A2A. Annota i compromessi: quale opacità si perde?

5. Leggi l'annuncio di A2A v1.0 e individua l'unica funzionalità non ancora implementata da nessun framework ad aprile 2026. (Suggerimento: riguarda la delega di task a più salti.)

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| A2A | "Protocollo Agent-to-Agent" | Protocollo aperto per la collaborazione tra agent opachi |
| Agent Card | "`/.well-known/agent-card.json`" | Metadati pubblicati che descrivono le skill e i `supportedInterfaces` di un agent |
| Skill | "Un'unità richiamabile" | Un'operazione con nome supportata dall'agent (analoga a uno strumento MCP) |
| Task | "Unità di delega" | Un elemento di lavoro con un ciclo di vita e un artifact finale |
| Message | "Input del task" | Porta Part (`text`, `raw`, `url`, `data`) |
| Part | "Blocco tipizzato" | Esattamente uno tra `text` / `raw` / `url` / `data`, più un `mediaType` opzionale; nessun campo `kind` |
| Artifact | "Output del task" | Output con nome e tipo restituito al completamento |
| AP2 | "Agent Payments Protocol" | Estensione per i pagamenti costruita su A2A; la firma delle card è parte del core A2A (`signatures`) |
| Opacità | "Collaborazione a scatola nera" | Gli interni dell'agent chiamato sono nascosti al chiamante |
| `TASK_STATE_INPUT_REQUIRED` | "Pausa del task" | Stato di interruzione quando l'agent ha bisogno di più informazioni |

## Letture consigliate

- [a2a-protocol.org](https://a2a-protocol.org/latest/) — specifica canonica di A2A
- [a2aproject/A2A — GitHub](https://github.com/a2aproject/A2A) — implementazioni di riferimento e SDK
- [A2A v1.0.1 release](https://github.com/a2aproject/A2A/tree/v1.0.1): il `docs/specification.md` taggato e il `specification/a2a.proto` normativo che questa lezione segue
- [Linux Foundation — A2A launch press release](https://www.linuxfoundation.org/press/linux-foundation-launches-the-agent2agent-protocol-project-to-enable-secure-intelligent-communication-between-ai-agents) — passaggio di governance di giugno 2025
- [Google Cloud — A2A protocol upgrade](https://cloud.google.com/blog/products/ai-machine-learning/agent2agent-protocol-is-getting-an-upgrade) — roadmap e slancio dei partner
- [Google Dev — A2A 1.0 milestone](https://discuss.google.dev/t/the-a2a-1-0-milestone-ensuring-and-testing-backward-compatibility/352258) — note di rilascio della v1.0 e indicazioni sulla retrocompatibilità
