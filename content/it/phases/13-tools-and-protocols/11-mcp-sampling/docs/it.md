# MCP Model Input: migrazione dal Sampling e MRTR stateless

> MCP 2026-07-28 depreca il Sampling per i nuovi progetti e rimuove il canale di richieste da server a client. Se un workflow esistente ha ancora bisogno del modello del client, il server restituisce un risultato `input_required` e il client riprova la richiesta originale con l'output del modello. Il ciclo di ragionamento diventa esplicito, limitato e stateless a livello di protocollo.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 · 07 (MCP server), Phase 13 · 10 (resources and prompts)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Spiega perché il Sampling è deprecato in MCP 2026-07-28 e scegli l'integrazione diretta con il modello come impostazione predefinita per i nuovi server.
- Implementa un workflow di compatibilità che porta `sampling/createMessage` attraverso le Multi Round-Trip Requests (MRTR).
- Inserisci la revisione del protocollo e le capability del client nell'oggetto `_meta` di ogni richiesta.
- Restituisci `resultType: "input_required"` e riprova il metodo originale con un nuovo id JSON-RPC.
- Proteggi l'integrità di `requestState` e legalo al principal, al metodo, agli argomenti e alla scadenza.
- Limita i cicli assistiti dal modello con controlli sulle capability, approvazione, validazione delle risposte e un limite di round.

## La decisione prima del protocollo

Uno strumento come `summarize_repo` richiede due tipi di lavoro:

1. Lavoro deterministico: elencare i file, leggere i file consentiti, validare i percorsi e assemblare il contenuto.
2. Lavoro del modello: scegliere i file rappresentativi e sintetizzare il riepilogo.

Ora hai due architetture valide.

### Nuovo server: integrati direttamente con un provider di modelli

Questa è l'impostazione predefinita attuale. Il server gestisce la scelta del modello, le credenziali, i budget, i retry e l'osservabilità. Restituisce al client MCP un normale risultato di `tools/call`.

Scegli questa strada quando il server è già un servizio ospitato o quando un comportamento prevedibile del modello conta più dell'uso del modello dell'host.

### Workflow Sampling esistente: migralo a MRTR

Il Sampling esiste ancora durante la sua finestra di deprecazione. Un server che punta a 2026-07-28 non può inviare al client una richiesta `sampling/createMessage` in tempo reale. La incorpora invece in un `InputRequiredResult`.

Scegli questo percorso di compatibilità solo quando usare il modello e le credenziali del client è un vero requisito di prodotto. Annota un piano di rimozione, perché le nuove implementazioni non dovrebbero adottare il Sampling deprecato.

## Il contratto stateless

Il protocollo di luglio 2026 non ha uno scambio `initialize`, né `notifications/initialized`, né `Mcp-Session-Id`. Ogni richiesta porta con sé le informazioni che prima vivevano nell'handshake:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "summarize_repo",
    "arguments": {"audience": "developer"},
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {"sampling": {}},
      "io.modelcontextprotocol/clientInfo": {
        "name": "lesson-client",
        "version": "1.0.0"
      }
    }
  }
}
```

Il server valida la revisione a ogni richiesta. Una versione mancante o non stringa è un parametro non valido, `-32602`. Una stringa non supportata restituisce `-32022` con i dati esatti `{"supported":["2026-07-28"],"requested":"<client version>"}`. Una capability Sampling mancante restituisce `-32021` con `data.requiredCapabilities` impostato a `{"sampling":{}}`.

Un envelope senza `id` JSON-RPC è una notifica. Il ricevente può elaborarla, ma non emette né una risposta di successo né una di errore. Un adapter Streamable HTTP restituisce `202 Accepted` senza corpo per una notifica accettata.

Il server implementa anche `server/discover` con la chiave esatta `supportedVersions`, le capability, `ttlMs` e `cacheScope`, così un client può conoscere e mettere in cache il contratto del server prima di chiamare uno strumento. Poiché la discovery dichiara `tools`, il server implementa anche l'obbligatorio `tools/list`. Il suo descrittore deterministico di `summarize_repo` include un `inputSchema` di tipo oggetto valido, `resultType: "complete"`, i metadati di identità del server e suggerimenti di cache pubblici.

Ogni risultato moderno di successo ha un discriminatore:

- `resultType: "complete"` significa che l'operazione è terminata.
- `resultType: "input_required"` significa che il client deve soddisfare le richieste incorporate e riprovare.
- Le estensioni possono definire altri tipi di risultato. L'estensione Tasks aggiunge `"task"` nella Lezione 13.

## Un round MRTR

Il server non può chiamare il client mentre gestisce la richiesta. Restituisce invece questo risultato:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "resultType": "input_required",
    "inputRequests": {
      "pick_files": {
        "method": "sampling/createMessage",
        "params": {
          "messages": [
            {
              "role": "user",
              "content": {
                "type": "text",
                "text": "Choose three representative files and return a JSON array."
              }
            }
          ],
          "systemPrompt": "Return only the requested value.",
          "modelPreferences": {
            "costPriority": 0.8,
            "intelligencePriority": 0.2
          },
          "maxTokens": 400
        }
      }
    },
    "requestState": "opaque-integrity-protected-value"
  }
}
```

Il client verifica di supportare il Sampling, applica le proprie policy di approvazione e di modello e ottiene una risposta dal modello. Poi invia una nuova richiesta con un id JSON-RPC diverso:

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "summarize_repo",
    "arguments": {"audience": "developer"},
    "inputResponses": {
      "pick_files": {
        "role": "assistant",
        "content": {
          "type": "text",
          "text": "[\"README.md\", \"server.py\", \"docs/intro.md\"]"
        },
        "model": "host-model",
        "stopReason": "endTurn"
      }
    },
    "requestState": "opaque-integrity-protected-value",
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {"sampling": {}}
    }
  }
}
```

Il retry non è la continuazione di una sessione di protocollo. È una nuova richiesta che ripete il metodo e gli argomenti originali, aggiunge solo gli `inputResponses` del round corrente e rimanda `requestState` byte per byte.

MRTR è consentito solo su `tools/call`, `prompts/get` e `resources/read`. Un server non deve restituire `input_required` da metodi non correlati.

## Stato su più round

Questa lezione richiede due chiamate al modello:

1. `pick_files` restituisce un array JSON.
2. `summary` restituisce la prosa finale.

Ogni retry porta solo le risposte di quel round. Il server inserisce quindi la fase e i dati intermedi validati nel `requestState` successivo.

Tratta quel valore come controllato da un attaccante. Firmare il semplice nome della fase non basta. Lega lo stato a:

- il principal autenticato, non il `clientInfo` dichiarato dal client;
- il metodo di origine;
- un digest degli argomenti originali;
- una scadenza breve;
- la fase corrente e i valori intermedi validati.

Usa HMAC quando non serve riservatezza. Usa la cifratura autenticata quando il client non deve poter leggere lo stato. Rifiuta con `-32602` una firma errata, un valore scaduto, un principal cambiato o argomenti cambiati.

Il client non deve analizzare né modificare `requestState`. Il suo unico compito è rimandare la stringa esatta nel retry.

## Le model preferences sono suggerimenti

`costPriority`, `speedPriority` e `intelligencePriority` sono preferenze indipendenti. Non sono una distribuzione di probabilità e non devono sommare a uno. Il client può ignorarle, perché la policy sui modelli spetta al client.

Se mantieni un flusso Sampling legacy, lascia `includeContext` a `"none"`. Le altre modalità di contesto aumentano il rischio di fuga di dati e sono a loro volta deprecate. Passa nella richiesta il contesto esplicito minimo.

## Invarianti di sicurezza

Il client è il confine di fiducia per le richieste Sampling incorporate.

- Mostra all'utente che cosa il server chiede al modello di fare, quando la policy richiede approvazione.
- Limita i round MRTR. Altrimenti un server malevolo può creare un ciclo di spesa sul modello.
- Valida ogni risposta di sampling prima di usarla come nome di file, URL o input di uno strumento.
- Limita i byte e i token per round.
- Rifiuta una richiesta di input che non era dichiarata nelle capability correnti del client.
- Tieni l'output del modello fuori dalle decisioni di autorizzazione.
- Registra nei log il metodo di origine e la chiave della richiesta di input, senza registrare contenuti sensibili del prompt.

`clientInfo` e `serverInfo` sono metadati di visualizzazione e diagnostica. Non usare mai nessuno dei due come identità autenticata.

```figure
t3-sampling-flip
```

## Costruiscilo

`code/main.py` implementa l'intero flusso a due round senza pacchetti di terze parti:

- `server/discover` restituisce `supportedVersions`, dichiara il supporto agli strumenti e restituisce suggerimenti di cache.
- `tools/list` restituisce un descrittore deterministico e memorizzabile in cache di `summarize_repo`, con uno schema di input di tipo oggetto.
- `tools/call` valida i metadati per richiesta.
- Il primo risultato incorpora `sampling/createMessage` per la scelta dei file.
- Il primo retry valida il risultato del modello e incorpora una seconda richiesta.
- Un `requestState` protetto con HMAC porta la fase tra richieste indipendenti.
- Il risultato finale usa `resultType: "complete"`.

Il modello host finto rende l'esempio deterministico. Quando colleghi un host reale, sostituisci solo `fake_host_model`. La macchina a stati lato server deve restare deterministica e testabile.

## Usalo

Dalla radice del repository:

```bash
cd phases/13-tools-and-protocols/11-mcp-sampling/code
python3 main.py
npx tsx main.ts
python3 -m unittest discover tests -v
```

Checkpoint attesi:

- La discovery restituisce un risultato completo con `ttlMs` e `cacheScope`.
- La discovery degli strumenti restituisce lo stesso descrittore ordinato con `resultType`, l'identità del server e i suggerimenti di cache.
- Capability mancanti e versioni non supportate usano i dati di errore esatti `-32021` e `-32022`.
- Una notifica senza id non produce alcuna risposta JSON-RPC.
- Gli id delle richieste sono `[1, 2, 3]`, a dimostrazione che ogni round MRTR è indipendente.
- I primi due risultati sono `input_required`.
- Il risultato finale è `complete` e contiene i file selezionati più il riepilogo.
- Cambiare gli argomenti originali in un retry fa fallire il controllo di request-state.

## Mettilo in produzione

`outputs/skill-sampling-loop-designer.md` è ora un pianificatore di migrazione. Per prima cosa decide se il Sampling vada rimosso a favore dell'integrazione diretta con il modello. Se serve la compatibilità, produce i round MRTR, il binding dello stato, il capability gate, il budget, la validazione e il piano di rimozione.

## Esercizi

1. Cambia la risposta di selezione dei file in un JSON non valido. Conferma che il server restituisce `-32602` invece di fidarsi dell'output del modello.
2. Cambia `audience` tra la prima chiamata e il retry. Spiega perché lo stato sigillato blocca il riuso tra richieste diverse.
3. Aggiungi un terzo round in cui l'host critica il riepilogo. Porta il riepilogo precedente dentro lo stato firmato e limita l'intero flusso a tre round.
4. Rimuovi il Sampling sostituendo la callback dell'host finto con un adapter di modello gestito dal server. Elenca quali responsabilità di approvazione, fatturazione e osservabilità passano al server.
5. Aggiungi un test di scadenza usando un valore di stato oltre la propria scadenza di un secondo.

## Termini chiave

| Term | Meaning in 2026-07-28 |
|------|------------------------|
| Sampling | Funzionalità deprecata che chiede un completamento al modello del client |
| MRTR | Pattern di retry stateless per l'input del client richiesto durante una richiesta |
| `InputRequiredResult` | Risultato con `resultType: "input_required"` |
| `inputRequests` | Mappa, assegnata dal server, di richieste incorporate di elicitation, sampling o roots |
| `inputResponses` | Risultati del client per il round corrente, con le stesse chiavi di `inputRequests` |
| `requestState` | Stato opaco del server, rimandato identico dal client e verificato dal server |
| `resultType` | Discriminatore obbligatorio dei risultati MCP moderni |
| Direct model integration | Sostituto consigliato per i nuovi server che richiedono inferenza del modello |
| Capability gate | Regola che impedisce di inviare una richiesta incorporata che il client non ha dichiarato |
| Loop budget | Massimo di round, token, byte, tempo e spesa consentiti per l'operazione |

## Compatibilità legacy

Un client fissato a 2025-11-25 può ancora usare il vecchio flusso `sampling/createMessage` avviato dal server su una connessione live. Tieni quel comportamento solo in un adapter specifico per versione. Non fare del percorso con sessione l'architettura di un server 2026-07-28.

Gli SDK ufficiali possono tradurre gli handler `input_required` moderni per i peer più vecchi. Quello shim è un confine di compatibilità, non un permesso di aggiungere nuova logica che dipende dalla sessione.

## Letture consigliate

- [MCP 2026-07-28 Multi Round-Trip Requests](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr)
- [MCP 2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- [MCP Sampling deprecation](https://modelcontextprotocol.io/seps/2577-deprecate-roots-sampling-and-logging)
- [MCP 2026-07-28 server discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)
