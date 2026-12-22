# Model Context Protocol (MCP)

> MCP offre a un host AI un unico protocollo per scoprire e invocare strumenti, risorse e prompt. La revisione 2026-07-28 rende il protocollo stateless: il contesto di capacità e di versione viaggia con ogni richiesta, non in un handshake legato alla connessione.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 11 · 09 (Function Calling), Phase 11 · 03 (Structured Outputs)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Distinguere host, client, server, trasporto e primitiva del server in MCP.
- Costruire una richiesta JSON-RPC con i metadati richiesti da MCP 2026-07-28.
- Usare `server/discover` per ispezionare versioni, identità e capacità.
- Restituire risultati tipizzati e consapevoli della cache da strumenti, risorse e prompt.
- Spiegare come l'MCP stateless moderno interagisce con i server dell'era dell'handshake.
- Scegliere confini sicuri per stato, trasporto e approvazione in un server.

## Il problema

La tua applicazione ha bisogno di una query a un database, di un'operazione sul calendario e di un lettore di file. Senza un protocollo condiviso, ogni host AI richiede codice di collegamento personalizzato per scoperta, invocazione, errori, trasporto e autorizzazione di quelle stesse capacità.

MCP riduce questa matrice di integrazione. Un server pubblica una superficie JSON-RPC standard. Un client conforme può scoprire la superficie, presentarla a un modello o a un utente, invocarla e interpretare il risultato senza un adattatore specifico per quel server.

Il confine importante è facile da perdere. MCP standardizza la comunicazione. Non decide quale strumento il modello debba chiamare, non rende sicuro il contenuto non attendibile e non trasforma una richiesta stateless in uno stato applicativo duraturo. Queste decisioni restano al tuo host e al tuo server.

## Il concetto

![Host MCP, richiesta stateless e primitive del server](../assets/mcp-architecture.svg)

### Le tre primitive del server

1. **Tools** (strumenti) sono azioni richiamabili. Ogni strumento ha un nome, una descrizione, un input JSON Schema e un handler.
2. **Resources** (risorse) sono contenuti con nome, indirizzabili tramite URI, che un client può leggere.
3. **Prompts** sono template riutilizzabili che un host può esporre a un utente.

L'host è l'applicazione AI. Un client MCP dentro quell'host parla con un server. Il trasporto porta i messaggi JSON-RPC tra i due.

### Le richieste stateless sostituiscono l'handshake

MCP 2026-07-28 rimuove `initialize` e `notifications/initialized`. Rimuove anche le sessioni a livello di protocollo. Ogni richiesta porta con sé in `params._meta` il contesto necessario per interpretarla:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/list",
  "params": {
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {},
      "io.modelcontextprotocol/clientInfo": {
        "name": "lesson-client",
        "version": "1.0.0"
      }
    }
  }
}
```

La versione del protocollo e le capacità del client sono obbligatorie. L'identità del client è raccomandata. Un `_meta` mancante, un campo obbligatorio assente o un campo obbligatorio del tipo sbagliato rende la richiesta malformata e restituisce Invalid Params (`-32602`). Una stringa di versione ben formata ma non supportata dal server restituisce `UnsupportedProtocolVersionError` (`-32022`). Un server può elaborare una richiesta valida senza recuperare alcun record di negoziazione precedente.

Stateless non significa che un'applicazione non possa mai mantenere uno stato. Significa che lo stato non è nascosto dietro una connessione MCP o un `Mcp-Session-Id`. Se un flusso di lavoro ha bisogno di continuità, il server genera un handle opaco e il client lo passa come normale argomento dello strumento nelle chiamate successive. L'autorizzazione va comunque verificata a ogni richiesta.

### Scoperta e scelta della versione

Ogni server moderno implementa `server/discover`. Il risultato dichiara le versioni supportate, le capacità e l'identità del server:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "resultType": "complete",
    "supportedVersions": ["2026-07-28"],
    "capabilities": {
      "tools": {},
      "resources": {},
      "prompts": {}
    },
    "ttlMs": 3600000,
    "cacheScope": "public",
    "_meta": {
      "io.modelcontextprotocol/serverInfo": {
        "name": "demo-server",
        "version": "1.0.0"
      }
    }
  }
}
```

Un client può chiamare direttamente un altro metodo e gestire un errore di versione, ma la scoperta rende esplicite la visualizzazione delle capacità e la scelta della versione. Una versione non supportata restituisce `UnsupportedProtocolVersionError` con codice `-32022`. I suoi dati contengono `supported`, un array di revisioni del server, e `requested`, la revisione rifiutata.

Su stdio, un client dual-era sonda con `server/discover`. Un risultato di scoperta o un errore moderno riconosciuto, come `UnsupportedProtocolVersionError`, identifica un server moderno. Qualsiasi errore o timeout non riconosciuto come moderno consente il fallback al flusso `initialize` del 2025-11-25. Il comportamento legacy è codice di compatibilità, non il default moderno.

### I risultati sono espliciti

Ogni risultato core del 2026-07-28 ha `resultType`:

- `complete` significa che l'operazione è terminata.
- `input_required` significa che il server ha bisogno di un altro round trip tramite il pattern Multi Round-Trip Requests. I server core possono restituirlo solo da `tools/call`, `resources/read` o `prompts/get`.

I client devono trattare come completo un risultato legacy che omette `resultType`.

I server dovrebbero includere `io.modelcontextprotocol/serverInfo` nel `_meta` di ogni risultato. Questa identità è dichiarata dal server stesso ed è pensata per visualizzazione, logging e debug, non per decisioni di sicurezza.

I risultati di elenco e di lettura portano anche `ttlMs` e `cacheScope`. Un ordine deterministico di `tools/list` più un suggerimento di freschezza permettono ai client di mettere in cache la scoperta in sicurezza e migliorano la stabilità della prompt cache. `cacheScope: public` consente la cache condivisa; `private` limita il riuso al contesto chiamante.

### Il formato su rete e il trasporto

MCP usa JSON-RPC 2.0 su stdio o Streamable HTTP.

- Una richiesta ha `jsonrpc`, `id`, `method` e `params`.
- Una risposta ha lo stesso `id` e contiene `result` oppure `error`.
- Una notifica non ha `id` e non si aspetta alcuna risposta.

Lo Streamable HTTP moderno espone un unico endpoint che accetta POST. Ogni messaggio JSON-RPC ha il proprio POST. Un POST di richiesta riceve un singolo oggetto JSON oppure uno stream Server-Sent Events limitato alla richiesta, che termina con la risposta finale. Un POST di notifica accettato riceve HTTP 202 senza corpo di risposta; questa revisione core non definisce notifiche da client a server su Streamable HTTP.

Nel 2026-07-28 non esistono uno stream GET MCP autonomo, un endpoint DELETE di sessione, `Mcp-Session-Id` né il replay con `Last-Event-ID`. Le notifiche di cambiamento di lunga durata usano un POST `subscriptions/listen` la cui risposta resta aperta come stream SSE.

### Input del client senza richieste avviate dal server

Le revisioni precedenti permettevano a un server di inviare richieste come `sampling/createMessage`, `roots/list` o `elicitation/create` su uno stream. Il protocollo attuale usa invece le Multi Round-Trip Requests. Una chiamata a uno strumento, una lettura di risorsa o un recupero di prompt idonei restituiscono `resultType: input_required` con almeno uno tra `inputRequests` e `requestState`. Il client raccoglie l'input richiesto, ripete il metodo originale con un nuovo ID JSON-RPC e i corrispondenti `inputResponses`, e rimanda identico il `requestState` se ne è stato fornito uno. Se non c'erano `inputRequests`, il nuovo tentativo omette `inputResponses`.

Roots, Sampling e Logging restano funzionanti ma sono deprecati, quindi le nuove implementazioni non dovrebbero adottarli. Le richieste Roots o Sampling esistenti viaggiano dentro gli `inputRequests` di MRTR, mai come richieste JSON-RPC indipendenti da server a client. Preferisci parametri espliciti di file o directory, URI di risorse, configurazione del server e integrazione diretta con il provider del modello. Usa stderr per la diagnostica su stdio e OpenTelemetry per la telemetria di produzione.

```figure
mcp-nxm-collapse
```

## Costruiscilo

### Passo 1: registra la superficie di un server

La registrazione resta semplice anche se il contratto delle richieste è cambiato:

```python
server = MCPServer("demo-server")

@server.tool(
    "add",
    "Add two integers.",
    {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "integer"}
        },
        "required": ["a", "b"]
    }
)
def add(a: int, b: int) -> dict:
    return {"sum": a + b}
```

L'implementazione fornita in `code/main.py` registra anche una risorsa e un prompt. Usa deliberatamente la libreria standard, così puoi vedere ogni envelope invece di delegare il protocollo a un SDK.

### Passo 2: allega i metadati a ogni richiesta

```python
def request(method, params=None):
    body_params = dict(params or {})
    body_params["_meta"] = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {
            "name": "demo-client",
            "version": "1.0.0"
        }
    }
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": body_params
    }
```

Non mettere questi metadati in cache solo in un oggetto di connessione. Il server li valida a ogni richiesta.

### Passo 3: facoltativamente, scopri prima di elencare

Chiama `server/discover`, scegli una versione supportata, poi chiama `tools/list`. Anche un `tools/list` diretto è valido, se conosci già la versione e sai gestire `-32022`.

La demo restituisce gli elenchi di strumenti in ordine di nome e allega `ttlMs`, `cacheScope`, `resultType` e l'identità del server. Una chiamata a uno strumento restituisce un risultato completo e non cacheable, perché il suo output può dipendere dallo stato corrente.

### Passo 4: mappa la stessa richiesta su HTTP

Un POST remoto `tools/call` include header che rispecchiano il corpo JSON-RPC:

```http
POST /mcp HTTP/1.1
Content-Type: application/json
Accept: application/json, text/event-stream
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tools/call
Mcp-Name: add
```

L'header `MCP-Protocol-Version` deve corrispondere alla versione in `_meta`. `Mcp-Method` è obbligatorio su ogni richiesta JSON-RPC e deve corrispondere a `method`. `Mcp-Name` è obbligatorio solo per `tools/call`, `resources/read` e `prompts/get`, dove deve corrispondere al nome dello strumento, all'URI della risorsa o al nome del prompt. Un header obbligatorio mancante o non corrispondente restituisce HTTP 400 con `HeaderMismatch`, codice `-32020`.

### Passo 5: applica la sicurezza fuori dallo stato del protocollo

- Valida autorizzazione e audience a ogni richiesta HTTP.
- Associa i server locali a localhost e valida `Origin` su Streamable HTTP.
- Contrassegna gli strumenti che modificano dati con `destructiveHint: true` e richiedi l'approvazione dell'host.
- Passa esplicitamente l'ambito di directory e file invece di dipendere dai Roots deprecati.
- Tratta risorse e output degli strumenti come dati non attendibili.
- Riserva stdout a JSON-RPC con stdio; scrivi la diagnostica su stderr.

## Usalo

Esegui la lezione dalla sua directory:

```bash
python3 code/main.py
npx tsx code/main.ts
cd code
python3 -m unittest discover tests -v
```

La prima riga dovrebbe riportare la scoperta di `demo-server` al protocollo `2026-07-28`. Poi ispeziona `MCPClient.request`: ricostruisce `_meta` a ogni chiamata. Rimuovi i metadati da una richiesta e osserva il server rifiutarla.

## Mettilo in produzione

`outputs/skill-mcp-server-designer.md` trasforma un dominio in un design MCP stateless. Il suo criterio di accettazione richiede un risultato di scoperta, una policy sui metadati per richiesta, elenchi deterministici e consapevoli della cache, handle di stato espliciti, header di trasporto, autorizzazione e regole di approvazione.

## Continua l'approfondimento su MCP

Questa lezione ti dà il modello del protocollo. La Phase 13 trasforma quattro confini di produzione in lezioni separate di costruzione e verifica:

1. [MCP Tool Contracts and Content](../../../13-tools-and-protocols/28-mcp-tool-contracts-and-content/docs/en.md) tratta schemi di input chiusi, contenuto strutturato, metadati di routing, paginazione opaca, autorizzazione del completamento e la differenza tra errori di protocollo ed errori del dominio dello strumento.
2. [MCP Reliability, Cancellation, and Flow Control](../../../13-tools-and-protocols/29-mcp-reliability-cancellation-and-flow-control/docs/en.md) tratta cancellazione delle richieste, cancellazione di task durevoli, deadline, idempotenza, backpressure, buffering dei proxy e comportamento alla riconnessione.
3. [MCP Registry Supply Chain, Admission, Drift, and Rollback](../../../13-tools-and-protocols/30-mcp-registry-supply-chain-and-drift/docs/en.md) tratta prova del namespace, provenienza degli artefatti, pin immutabili, drift dal vivo, stato del Registry, evidenze di ammissione e rollback.
4. [MCP Conformance Engineering](../../../13-tools-and-protocols/31-mcp-conformance-versioning-and-operations/docs/en.md) tratta trascrizioni su rete golden e negative, ere di versione rigorose, differenziali tra SDK, evidenze dei proxy, redazione, health gate e rollback delle release.

Seguile in ordine quando il server attraverserà il confine di un team o di una zona di fiducia. Insieme ti portano da «il metodo funziona» a «il contratto resta sicuro e diagnosticabile lungo tutto il deployment».

## Esercizi

1. Aggiungi uno strumento `subtract` e conferma che `tools/list` resti in ordine alfabetico.
2. Rimuovi la chiave della versione del protocollo e verifica Invalid Params (`-32602`). Poi invia la versione ben formata ma non supportata `2025-11-25`, verifica `-32022`, conferma che `requested` riporti quella revisione e scegli da `supported`.
3. Aggiungi un `draftId` generato dal server a un'operazione di creazione, poi richiedilo come argomento per l'aggiornamento. Spiega perché è stato applicativo e non una sessione di protocollo.
4. Restituisci `input_required` da uno strumento che ha bisogno della conferma dell'utente. Ripeti la chiamata originale con un nuovo ID, una voce `inputResponses` e il `requestState` identico, invece di inventare una richiesta JSON-RPC da server a client.
5. Abbozza un client stdio dual-era. Tratta un risultato o un errore moderno riconosciuto come moderno e consenti il fallback a `initialize` solo per un errore non riconosciuto o per un timeout.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| MCP | "Protocollo di strumenti per gli LLM" | Protocollo JSON-RPC per scoperta dei server, strumenti, risorse, prompt ed estensioni |
| Host | "L'app AI" | Possiede il modello e l'interfaccia e monta uno o più client MCP |
| Client | "Il connettore" | Parla MCP con un server per conto di un host |
| Stateless MCP | "Senza sessione" | Ogni richiesta porta versione e capacità; nessuno stato di protocollo è legato a una connessione |
| `server/discover` | "Sonda delle capacità" | Metodo obbligatorio del server che dichiara versioni, capacità e identità |
| `resultType` | "Stato del risultato" | Indica se un risultato è `complete` o `input_required` |
| State handle | "ID del workflow" | Identificatore applicativo generato dal server e passato come normale argomento |
| Streamable HTTP | "Trasporto remoto" | Un unico endpoint POST con risposte JSON o SSE limitate alla richiesta |
| MRTR | "Chiedi e riprova" | Richiesta di input incorporata in un risultato, seguita dal nuovo tentativo dell'operazione originale |

## Letture consigliate

- [MCP 2026-07-28 key changes](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- [MCP server discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)
- [MCP Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)
- [MCP Multi Round-Trip Requests](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr)
- [MCP deprecated features](https://modelcontextprotocol.io/specification/2026-07-28/deprecated)
