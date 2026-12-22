# Estensione MCP Tasks: lavoro durevole su un core stateless

> MCP stateless non significa che ogni operazione debba concludersi in una sola richiesta. L'estensione ufficiale Tasks dà al lavoro di lunga durata un handle durevole esplicito. Un server può restituire quell'handle da `tools/call`, qualsiasi istanza può rispondere a `tasks/get`, e l'input del client arriva tramite `tasks/update` senza riportare in vita le sessioni di protocollo.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 · 09 (transports), Phase 13 · 11 (stateless MRTR), Phase 13 · 12 (elicitation)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Distinguere il trasporto di protocollo stateless dallo stato durevole dei task applicativi.
- Negoziare l'estensione `io.modelcontextprotocol/tasks` nelle capability per richiesta e in `server/discover`.
- Restituire un `CreateTaskResult` deciso dal server con `resultType: "task"` solo dopo la creazione durevole.
- Fare polling con `tasks/get`, fornire l'input del task con `tasks/update` e chiedere la cancellazione cooperativa con `tasks/cancel`.
- Eliminare i vecchi presupposti su `tasks/status`, `tasks/result` e `tasks/list`.
- Sottoscrivere le notifiche opzionali dei task tramite `subscriptions/listen` su uno stream SSE nella risposta a una POST.
- Modellare correttamente scadenza dei task, ripristino dopo il riavvio, deduplicazione delle chiavi di input ed errori di esecuzione.

## Perché i task sono un'estensione

I task sono comparsi come funzionalità sperimentale del core nella versione 2025-11-25. Il ridisegno di luglio 2026 li sposta nell'estensione ufficiale `io.modelcontextprotocol/tasks`, così client e server possono scegliere di adottare il ciclo di vita aggiuntivo senza allargare il protocollo core per tutti.

La specifica dell'estensione resta una superficie in bozza, anche se oggi è la sede ufficiale dei Tasks. Fissa la versione dell'estensione supportata dal tuo SDK, esegui scenari di conformità e isola gli adattatori di wire dal tuo dominio di worker e storage.

Usa un task quando l'operazione ha una o più di queste proprietà:

- Può durare più del normale timeout di una richiesta.
- Una coda di worker o un sistema di job esterno possiede già l'esecuzione.
- Il client deve potersi riprendere dopo il proprio riavvio.
- L'operazione si ferma in attesa di input dell'utente o del modello durante l'esecuzione.
- Cancellazione e recupero durevole del risultato sono requisiti di prodotto.

Non creare un task per una ricerca economica e deterministica. Handle, persistenza, polling, scadenza e cancellazione sono complessità reale.

## Core stateless, applicazione stateful

MCP 2026-07-28 rimuove `initialize`, `notifications/initialized`, le sessioni di protocollo e `Mcp-Session-Id`. Questo non vieta i prodotti stateful.

Un task id è stato applicativo esplicito:

- Il server lo rende persistente prima di restituirlo.
- Il client può salvarlo e fare di nuovo polling dopo un riavvio.
- L'id può essere instradato a qualsiasi replica che usi lo stesso store durevole.
- L'autorizzazione viene verificata a ogni metodo dei task.
- Scadenza e cancellazione sono definite dai campi del task, non dalla durata di un trasporto.

Operativamente è diverso da uno stato nascosto legato a una connessione.

Tieni separate quattro durate di vita:

| Stato | Durata | Dove va |
|---|---|---|
| Metadati di protocollo | Una richiesta | `params._meta`, validati di nuovo a ogni chiamata |
| Lavoro di trasporto | Una richiesta stdio o una risposta HTTP | Coordinatore in-flight con una scadenza limitata |
| Continuazione MRTR | Una sequenza di retry | `requestState` protetto da integrità, più controlli anti-replay quando servono |
| Task durevole | Attraverso richieste, repliche, riavvii e riconnessioni | Store applicativo condiviso, con chiave un `taskId` autorizzato |

Spostare il record di un task nella memoria del processo non rende MCP stateful. Rende inaffidabile l'applicazione. Il protocollo resta stateless, ma un `tasks/get` successivo instradato a un'altra replica non riesce a recuperare il record. Rendi persistente il record prima di restituire l'handle, poi fai in modo che ogni metodo dei task risolva lo stesso record condiviso con controlli su tenant e principal.

## Negoziazione delle capability

Il client dichiara il supporto a ogni richiesta idonea:

```json
{
  "_meta": {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {
      "extensions": {
        "io.modelcontextprotocol/tasks": {}
      }
    },
    "io.modelcontextprotocol/clientInfo": {
      "name": "lesson-client",
      "version": "1.0.0"
    }
  }
}
```

Il server restituisce da `server/discover` i valori esatti di `supportedVersions`, capability, `ttlMs` e `cacheScope`, con la stessa estensione tra le capability. Poiché dichiara gli strumenti, implementa anche il `tools/list` obbligatorio. Quel risultato restituisce un descrittore `generate_report` deterministico, un `inputSchema` di tipo object valido, `resultType: "complete"`, i metadati di identità del server e suggerimenti di cache pubblici.

Un metodo dei task chiamato da un client che non ha dichiarato l'estensione restituisce `-32021`, Missing Required Client Capability, con `data.requiredCapabilities` impostato a `{"extensions":{"io.modelcontextprotocol/tasks":{}}}`. Una stringa di protocollo non supportata restituisce `-32022` con i dati esatti `supported` e `requested`; una versione mancante o non stringa restituisce `-32602`.

Un envelope senza `id` JSON-RPC è una notifica. Il ricevente può elaborarla, ma non emette alcun risultato o errore JSON-RPC. Un adattatore Streamable HTTP restituisce `202 Accepted` senza corpo per una notifica accettata.

Al momento solo `tools/call` supporta l'esecuzione potenziata dai task. Progetta la tua astrazione interna in modo che i tipi di richiesta futuri non richiedano di riscrivere lo storage.

## Creazione del task decisa dal server

Il vecchio flag del client `params._meta.task.required` non esiste più. Il client dichiara il supporto all'estensione, poi è il server a decidere se una particolare `tools/call` diventa un task.

Richiesta:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "generate_report",
    "arguments": {"size": "large"},
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {
        "extensions": {
          "io.modelcontextprotocol/tasks": {}
        }
      }
    }
  }
}
```

Risposta:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "resultType": "task",
    "taskId": "tsk_786512e29e0d",
    "status": "working",
    "statusMessage": "Preparing report outline.",
    "createdAt": "2026-08-21T10:30:00Z",
    "lastUpdatedAt": "2026-08-21T10:30:00Z",
    "ttlMs": 900000,
    "pollIntervalMs": 1000
  }
}
```

Il server non deve restituire questo handle finché un `tasks/get` per quell'id non può essere risolto. In uno store a consistenza eventuale, attendi che il record sia visibile in lettura prima di rispondere. Altrimenti il client può ricevere un id dall'aspetto valido e ottenere subito "not found".

Una risposta di tipo task è non richiesta nel senso che il client non richiede la modalità task. Non è però non negoziata: la richiesta corrente deve comunque dichiarare l'estensione.

## La forma del task

Ogni task porta con sé:

- `taskId`: identificatore stabile generato dal server;
- `status`: `working`, `input_required`, `completed`, `cancelled` o `failed`;
- `createdAt` e `lastUpdatedAt`: timestamp ISO 8601;
- `ttlMs`: durata della scadenza dalla creazione, oppure `null` se non viene dichiarato alcun limite;
- `pollIntervalMs` (opzionale): la cadenza minima di polling suggerita dal server in quel momento;
- `statusMessage` (opzionale): contesto per l'utente o per il modello.

I campi specifici dello stato compaiono solo quando servono:

- `input_required` include `inputRequests`.
- `completed` include la forma `result` della richiesta originale.
- `failed` include un oggetto `error` JSON-RPC.

Il client dovrebbe rispettare `pollIntervalMs`. Un server può applicare un limite di frequenza (rate limit) a un polling più aggressivo e può cambiare l'intervallo durante la vita del task.

## Polling con `tasks/get`

Il client chiede un'istantanea corrente:

```http
POST /mcp HTTP/1.1
Content-Type: application/json
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tasks/get
Mcp-Name: tsk_786512e29e0d
```

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tasks/get",
  "params": {
    "taskId": "tsk_786512e29e0d",
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {
        "extensions": {
          "io.modelcontextprotocol/tasks": {}
        }
      }
    }
  }
}
```

`tasks/get` stessa è terminata, quindi il suo risultato ha sempre `resultType: "complete"`. Il task annidato può comunque avere `status: "working"` o `status: "input_required"`.

Questa distinzione evita un bug comune nei parser:

```text
result.resultType = complete    means the tasks/get RPC finished
result.status = working        means the represented job is still running
```

Non esiste alcuna chiamata `tasks/result`. Quando il task termina, la risposta successiva di `tasks/get` incorpora il `CallToolResult` originale sotto `result`:

```json
{
  "resultType": "complete",
  "taskId": "tsk_786512e29e0d",
  "status": "completed",
  "createdAt": "2026-08-21T10:30:00Z",
  "lastUpdatedAt": "2026-08-21T10:34:12Z",
  "ttlMs": 900000,
  "result": {
    "resultType": "complete",
    "content": [
      {"type": "text", "text": "Generated large report with approved outline."}
    ],
    "structuredContent": {"size": "large", "approved": true},
    "isError": false,
    "_meta": {
      "io.modelcontextprotocol/serverInfo": {
        "name": "tasks-demo",
        "version": "1.0.0"
      }
    }
  },
  "_meta": {
    "io.modelcontextprotocol/serverInfo": {
      "name": "tasks-demo",
      "version": "1.0.0"
    }
  }
}
```

Il `resultType` esterno dice che la RPC `tasks/get` è terminata. Il `result.resultType` annidato dice che la chiamata originale allo strumento è terminata. Quel discriminatore annidato è obbligatorio. Anche il `CallToolResult` annidato DOVREBBE portare il proprio `io.modelcontextprotocol/serverInfo`; questa lezione lo include invece di salvare un payload senza tipo.

Non esiste `tasks/list`. I server senza sessione non possono dedurre in modo sicuro quali task appartengano a un elenco legato alla connessione. Le applicazioni che hanno bisogno di uno storico dovrebbero esporre uno strumento di dominio autorizzato, con filtri espliciti e regole di proprietà.

## Input durante l'esecuzione del task

L'input dei task e l'MRTR del core si assomigliano, ma usano continuazioni diverse.

### Input necessario prima della creazione del task

Restituisci il `resultType: "input_required"` del core dalla `tools/call` originale. Il client lo soddisfa e ripete quella chiamata originale. Crea il task solo dopo che quei round MRTR sincroni sono terminati.

### Input necessario dopo la creazione del task

Imposta il task su `input_required`. `tasks/get` espone gli `inputRequests` in sospeso, e il client invia le risposte tramite `tasks/update`. Il client non ripete la `tools/call` originale.

Istantanea:

```json
{
  "resultType": "complete",
  "taskId": "tsk_786512e29e0d",
  "status": "input_required",
  "createdAt": "2026-08-21T10:30:00Z",
  "lastUpdatedAt": "2026-08-21T10:31:00Z",
  "ttlMs": 900000,
  "inputRequests": {
    "approve_outline": {
      "method": "elicitation/create",
      "params": {
        "mode": "form",
        "message": "Approve the generated report outline?",
        "requestedSchema": {
          "type": "object",
          "properties": {"approved": {"type": "boolean"}},
          "required": ["approved"]
        }
      }
    }
  }
}
```

Aggiornamento:

```http
POST /mcp HTTP/1.1
Content-Type: application/json
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tasks/update
Mcp-Name: tsk_786512e29e0d
```

```json
{
  "jsonrpc": "2.0",
  "id": 4,
  "method": "tasks/update",
  "params": {
    "taskId": "tsk_786512e29e0d",
    "inputResponses": {
      "approve_outline": {
        "action": "accept",
        "content": {"approved": true}
      }
    },
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {
        "extensions": {
          "io.modelcontextprotocol/tasks": {}
        }
      }
    }
  }
}
```

La risposta di successo è un riscontro vuoto più `resultType: "complete"`. Il cambio di stato può essere eventualmente consistente, quindi il client continua a fare polling o resta in ascolto.

Ogni chiave di `inputRequests` deve essere unica per l'intera vita del task. Istantanee ripetute di `tasks/get` possono mostrare la stessa chiave in sospeso; i client deduplicano la UI e i server ignorano le risposte per chiavi sconosciute, sostituite o già soddisfatte. Un aggiornamento parziale può lasciare il task in `input_required` finché non sono state soddisfatte tutte le chiavi richieste.

## La cancellazione è cooperativa

`tasks/cancel` segnala un'intenzione e restituisce un riscontro completo vuoto. Quel riscontro non garantisce che il worker si sia fermato. Il lavoro può finire prima, ignorare la cancellazione o cambiare stato più tardi.

```http
POST /mcp HTTP/1.1
Content-Type: application/json
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tasks/cancel
Mcp-Name: tsk_786512e29e0d
```

```json
{
  "jsonrpc": "2.0",
  "id": 5,
  "method": "tasks/cancel",
  "params": {
    "taskId": "tsk_786512e29e0d",
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {
        "extensions": {
          "io.modelcontextprotocol/tasks": {}
        }
      }
    }
  }
}
```

Per tutti e tre i metodi dei task, `Mcp-Name` rispecchia `params.taskId`. Non ripete il nome del metodo JSON-RPC. `code/main.py` centralizza questa regola in `make_http_request`.

Il worker della lezione onora subito la cancellazione, rendendo idempotenti le chiamate ripetute. Un client di produzione deve comunque trattare la cancellazione come cooperativa, invece di dedurre lo stato finale del task dal riscontro.

Non usare `notifications/cancelled` per cancellare un task. Quella notifica appartiene alla cancellazione delle richieste, non ai Tasks durevoli.

La distinzione conta al confine di instradamento. La cancellazione di una richiesta ha come bersaglio una sola operazione JSON-RPC in-flight o la sua risposta HTTP limitata alla richiesta. Se `tools/call` ha già restituito `resultType: "task"`, quella richiesta è conclusa e chiudere il suo trasporto non può nominare né fermare il job durevole. `tasks/cancel` è una nuova RPC autorizzata. Porta `params.taskId`, rispecchia quell'id in `Mcp-Name`, risolve il backend proprietario del task, registra l'intenzione di cancellazione cooperativa e restituisce un riscontro senza dichiarare che il worker si sia fermato.

Un gateway deve quindi tenere in tabelle diverse i coordinatori delle richieste e le rotte dei task. La tabella delle richieste può sparire quando la risposta finisce. La rotta del task deve sopravvivere fino allo stato terminale e alla scadenza della retention. [Lezione 29: MCP Reliability, Cancellation, and Flow Control](../../29-mcp-reliability-cancellation-and-flow-control/docs/en.md) costruisce le regole di race, timeout, idempotenza, backpressure e retry per entrambi i percorsi.

## Notifiche opzionali

Il polling è la base. Un client che vuole aggiornamenti push invia `subscriptions/listen` con gli id dei task. Per Streamable HTTP, questa è una POST la cui risposta è uno stream SSE limitato alla richiesta. Non esiste uno stream di eventi GET autonomo né una sessione di protocollo da tenere viva.

Il server conferma gli id accettati con `notifications/subscriptions/acknowledged` e può poi inviare istantanee complete tramite `notifications/tasks`. Il riscontro e ogni notifica di task portano `io.modelcontextprotocol/subscriptionId` in `_meta`, uguale all'id della richiesta `subscriptions/listen`. Ogni notifica di task è per il resto equivalente a ciò che `tasks/get` restituirebbe in quel momento.

I client devono comunque dichiarare l'estensione Tasks. Dovrebbero riconnettersi e riprendere dagli id dei task durevoli, invece di dipendere dal replay degli eventi o da `Last-Event-ID`.

## Semantica dei fallimenti

Usa correttamente i due livelli di errore.

### Errore di protocollo

Parametri di metodo non validi o un task id sconosciuto restituiscono un errore JSON-RPC, di solito `-32602`. Il supporto mancante all'estensione restituisce `-32021` con l'oggetto della capability richiesta.

### Esito dell'esecuzione del task

- Un normale risultato dello strumento con `isError: true` è comunque un task `completed`, perché la chiamata allo strumento ha prodotto il risultato che le compete.
- Un errore JSON-RPC durante l'esecuzione differita porta il task a `failed` e salva quell'errore JSON-RPC sotto `error`.
- Il rifiuto dell'utente può produrre `cancelled`, un risultato di rifiuto completato o un altro esito sicuro specifico del dominio. Documenta la scelta.

## Durabilità, scadenza e proprietà

Rendi persistenti almeno task id, stato, timestamp, ttl, intervallo di polling, proprietà dell'operazione originale, risultato o errore, richieste di input in sospeso e tutte le chiavi di input emesse.

La chiave di storage deve includere, o risolvere, un tenant e un principal autorevoli. Conoscere un task id non deve concedere l'accesso. Verifica la proprietà a ogni `tasks/get`, `tasks/update`, `tasks/cancel` e sottoscrizione.

`ttlMs` è misurato dalla creazione e può cambiare. Un client può trattarlo come rete di sicurezza quando un task ha smesso di produrre aggiornamenti osservabili. Un server può far fallire e poi eliminare un task scaduto. Non descriverlo come la promessa di conservare un risultato completato per quel numero di millisecondi dopo il completamento.

Usa scritture atomiche o transazioni. La lezione scrive un file temporaneo e lo rinomina in modo atomico. Un servizio multi-replica dovrebbe usare uno store durevole condiviso e un lease sul worker, o un controllo di concorrenza equivalente.

```figure
tp-task-lifecycle
```

## Costruiscilo

`code/main.py` implementa un servizio di task deterministico:

- `server/discover` restituisce `supportedVersions`, suggerimenti di cache e l'estensione Tasks.
- `tools/list` restituisce un descrittore `generate_report` deterministico e cacheable, con uno schema di input valido.
- `tools/call` crea e rende persistente il task prima di restituire `resultType: "task"`.
- Una nuova istanza del servizio ricarica lo stesso task, dimostrando il ripristino dopo il riavvio.
- `tasks/get` restituisce istantanee complete del task.
- Il worker passa da `working` a `input_required`.
- `tasks/update` accetta una risposta di form e restituisce un riscontro completo vuoto.
- Il worker salva un `CallToolResult` annidato con il proprio `resultType` e l'identità del server, poi passa a `completed`.
- `tasks/cancel` è idempotente in questa implementazione.
- Il builder HTTP imposta `Mcp-Name` a `params.taskId` per `tasks/get`, `tasks/update` e `tasks/cancel`.
- Gli helper di notifica usano `notifications/subscriptions/acknowledged` e `notifications/tasks`, entrambe etichettate con l'id della richiesta listen.
- Le notifiche senza id non producono alcuna risposta JSON-RPC.

Il worker avanza in modo esplicito invece di dormire in un thread in background. Così ogni transizione di stato è deterministica e l'esempio di protocollo resta separato dai meccanismi della coda.

## Usalo

Dalla radice del repository:

```bash
cd phases/13-tools-and-protocols/13-mcp-async-tasks/code
python3 main.py
npx tsx main.ts
python3 -m unittest discover tests -v
```

Sequenza di risultati attesa:

```text
id=0 resultType=complete status=ack
id=1 resultType=task status=working
id=2 resultType=complete status=working
id=3 resultType=complete status=input_required
id=4 resultType=complete status=ack
id=5 resultType=complete status=completed
```

Verifica inoltre che `tasks/status`, `tasks/result` e `tasks/list` restituiscano method-not-found nel servizio moderno.
Verifica che `tools/list` sia deterministico e che ogni metodo HTTP dei task attuali rispecchi il proprio task id tramite `Mcp-Name`.

## Mettilo in produzione

`outputs/skill-task-store-designer.md` produce ora un progetto consapevole dell'estensione: negoziazione delle capability, creazione durevole prima della restituzione, metodi attuali, flusso di aggiornamento dell'input, proprietà, scadenza, cancellazione, sottoscrizione e migrazione dai metodi sperimentali rimossi.

## Esercizi

1. Aggiungi una seconda chiave di input in sospeso. Invia un `tasks/update` parziale e dimostra che il task resta `input_required` finché entrambe le chiavi non hanno risposta.
2. Aggiungi la proprietà per tenant allo store e rifiuta un task id valido presentato dal principal autenticato sbagliato.
3. Aggiungi un lease del worker con scadenza. Dimostra che due istanze del servizio non possono completare lo stesso task in modo concorrente.
4. Implementa un adattatore SSE nella risposta a una POST per `subscriptions/listen`. Non aggiungere GET, `Last-Event-ID` né un header di sessione.
5. Aggiungi la pulizia alla scadenza. Distingui un task scaduto da un task id malformato senza rivelare l'esistenza di task di altri tenant.

## Termini chiave

| Termine | Significato nell'estensione attuale |
|------|----------------------------------|
| Estensione Tasks | Capability opzionale `io.modelcontextprotocol/tasks` per il lavoro asincrono durevole |
| `CreateTaskResult` | Risposta `resultType: "task"` decisa dal server a una richiesta idonea |
| `tasks/get` | Esegue il polling di un'istantanea corrente completa del task, incluso il risultato terminale o l'input in sospeso |
| `tasks/update` | Invia le risposte agli `inputRequests` in sospeso di un task |
| `tasks/cancel` | Riscontra l'intenzione di cancellazione cooperativa |
| `input_required` | Stato del task che indica input del client in sospeso |
| `pollIntervalMs` | Ritardo minimo suggerito dal server prima di un altro polling |
| `ttlMs` | Durata della scadenza misurata dalla creazione del task |
| Durable-before-return | Regola per cui il task id deve risolversi prima che il suo handle venga inviato |
| `notifications/tasks` | Istantanea completa opzionale del task consegnata su una risposta SSE sottoscritta |

## Compatibilità con il legacy

La superficie sperimentale 2025-11-25 usava il potenziamento dei task richiesto dal client, `tasks/status`, `tasks/result` e `tasks/list` opzionale. Tieni quei nomi solo dentro un adattatore legacy con versione fissata. Un client attuale usa la capability dell'estensione, accetta handle decisi dal server, fa polling con `tasks/get`, fornisce input con `tasks/update` e legge il risultato finale dall'istantanea del task.

## Letture consigliate

- [Official MCP Tasks extension](https://tasks.extensions.modelcontextprotocol.io/specification/draft/tasks)
- [MCP 2026-07-28 Multi Round-Trip Requests](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr)
- [MCP 2026-07-28 Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)
