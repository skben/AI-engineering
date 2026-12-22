# Trasporti MCP: stdio e Streamable HTTP stateless

> Il trasporto porta i messaggi MCP. Non fornisce lo stato di protocollo mancante. In `2026-07-28`, sia stdio in locale sia Streamable HTTP in remoto trasportano richieste autodescrittive.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13, Lessons 07 and 08
**Time:** ~65 minutes

## Obiettivi di apprendimento

- Scegliere stdio per i processi figli locali e Streamable HTTP per i servizi di rete.
- Implementare il contratto moderno di Streamable HTTP: un solo endpoint, solo POST.
- Replicare negli header e validare rispetto al corpo JSON-RPC la versione MCP, il metodo e il nome.
- Consegnare correttamente gli stream SSE legati a una richiesta e gli stream di lunga durata di `subscriptions/listen`.
- Migrare i deployment basati su sessione e quelli legacy HTTP+SSE senza presentare il comportamento legacy come moderno.

## Il problema

Le revisioni precedenti di Streamable HTTP mescolavano la negoziazione del protocollo con il comportamento della connessione e della sessione. Un server poteva generare `Mcp-Session-Id`, esporre uno stream GET autonomo, accettare DELETE per chiudere la sessione e riprendere l'SSE con `Last-Event-ID`.

MCP `2026-07-28` elimina questi meccanismi dal protocollo moderno. Ogni richiesta può arrivare a qualsiasi worker sano, perché la sua versione di protocollo e le capability del client viaggiano nel corpo della richiesta. Gli header HTTP replicano alcuni campi per il routing e le policy, ma il server li valida rispetto al corpo prima di eseguire.

Il risultato è più facile da scalare e più facile da capire. Significa anche che un server che insegna il trasporto del 2025 come attuale insegna il modello di errore e di sicurezza sbagliato.

## Il concetto

### stdio

Il binding stdio serve per un sottoprocesso avviato dal client:

- Il client scrive su stdin un messaggio JSON-RPC UTF-8 per riga.
- Il server scrive su stdout un messaggio JSON-RPC UTF-8 per riga.
- Il server scrive la diagnostica su stderr.
- Il server termina subito quando riceve EOF su stdin.
- Ogni richiesta moderna porta la versione e le capability del client in `params._meta`.

Il processo può restare attivo per molte chiamate, ma non è una sessione di protocollo moderna. Se termina in modo inatteso, le richieste in corso vanno perse. Riavvia il processo, ripeti la discovery, rielenca, riapri le sottoscrizioni e ritenta le operazioni sicure con nuovi id di richiesta.

### Streamable HTTP in 2026-07-28

Un server moderno espone un solo endpoint MCP, per esempio `/mcp`, che accetta POST.

Ogni richiesta o notifica JSON-RPC è una nuova POST HTTP. Il corpo contiene un solo messaggio JSON-RPC. I client non inviano risposte JSON-RPC al server.

Per una richiesta, il server restituisce:

- `Content-Type: application/json` con una sola risposta JSON-RPC; oppure
- `Content-Type: text/event-stream` con le notifiche relative a quella richiesta, seguite dalla risposta JSON-RPC finale.

Per una notifica accettata, il server restituisce `202 Accepted` senza corpo.

I client dichiarano entrambi i tipi di risposta:

```http
Accept: application/json, text/event-stream
```

### Solo POST significa solo POST

Lo Streamable HTTP moderno non ha uno stream GET autonomo né un endpoint DELETE per la sessione.

- `GET /mcp` restituisce `405 Method Not Allowed`.
- `DELETE /mcp` restituisce `405 Method Not Allowed`.
- `Mcp-Session-Id` viene ignorato e non viene mai generato né restituito.
- `Last-Event-ID` viene ignorato perché gli stream moderni non si possono riprendere.

Se uno stream legato a una richiesta si interrompe prima della risposta finale, il client ha perso quella richiesta in corso. Può inviare una nuova richiesta con un nuovo id JSON-RPC quando ritentare è sicuro. Non deve tentare di riprendere lo stream.

### Validazione dell'Origin

I server validano `Origin` sulle connessioni in ingresso per prevenire il DNS rebinding. Se l'header è presente e non è esplicitamente consentito, restituisci `403 Forbidden`. Un client non browser può omettere `Origin`, e le regole ufficiali del trasporto lo permettono.

I server locali dovrebbero fare il bind su `127.0.0.1`, non su tutte le interfacce. I servizi di rete hanno comunque bisogno di autenticazione e autorizzazione su ogni richiesta. La validazione dell'Origin non è autenticazione.

Usa il confronto esatto dell'origin dopo aver normalizzato la configurazione. I controlli sul prefisso come `origin.startswith("https://trusted.example")` non sono sicuri, perché possono accettare suffissi controllati da un attaccante.

### Header HTTP di metadati obbligatori

Ogni richiesta POST moderna include:

```http
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tools/call
Mcp-Name: notes_search
```

Regole sugli header:

- `MCP-Protocol-Version` è obbligatorio e deve essere uguale a `params._meta.io.modelcontextprotocol/protocolVersion`.
- `Mcp-Method` è obbligatorio e deve essere uguale al `method` JSON-RPC.
- `Mcp-Name` è obbligatorio per `tools/call`, `resources/read` e `prompts/get`.
- `Mcp-Name` è uguale a `params.name`, oppure a `params.uri` per `resources/read`.
- I valori degli header distinguono maiuscole e minuscole, anche se i nomi degli header non lo fanno.

I valori di `Mcp-Name` non sicuri o non ASCII usano esattamente questo sentinel Base64 UTF-8:

```text
=?base64?{Base64EncodedValue}?=
```

Il server decodifica quel valore prima di confrontarlo con il corpo.

Gli header replicati mancanti, malformati o non coerenti restituiscono HTTP `400` con codice JSON-RPC `-32020`. Se header e corpo concordano su una versione che il server non supporta, restituisci HTTP `400` con `-32022` e dati di errore esatti come `{"supported":["2026-07-28"],"requested":"2027-01-01"}`.

Un metodo moderno sconosciuto restituisce HTTP `404` con JSON-RPC `-32601`. Il corpo JSON-RPC conta, perché un client che supporta entrambe le ere lo usa per distinguere un errore moderno da un endpoint legacy inesistente.

### SSE legato a una richiesta

Un server può scegliere SSE per una singola richiesta di lunga durata:

```text
POST tools/call id=41
  <- notifications/progress related to id=41
  <- notifications/progress related to id=41
  <- JSON-RPC response id=41
stream closes
```

Il server non deve inviare richieste JSON-RPC indipendenti su questo stream. Le interazioni di sampling, elicitation e roots usano risultati Multi Round-Trip Request. Chiudere lo stream di risposta annulla quella richiesta.

Non aggiungere id di evento SSE per il replay. La ripresa con `Last-Event-ID` non fa parte della revisione moderna.

### Le modifiche di lunga durata usano subscriptions/listen

Le notifiche di modifica usano una richiesta aperta dal client, non un GET autonomo:

```json
{
  "jsonrpc": "2.0",
  "id": "listen-1",
  "method": "subscriptions/listen",
  "params": {
    "notifications": {
      "toolsListChanged": true,
      "resourceSubscriptions": ["notes://note-1"]
    },
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {},
      "io.modelcontextprotocol/clientInfo": {
        "name": "course-client",
        "version": "1.0.0"
      }
    }
  }
}
```

La risposta alla POST è uno stream SSE di lunga durata. Il suo primo messaggio di protocollo è `notifications/subscriptions/acknowledged`. La conferma, ogni notifica di modifica e il risultato finale portano in `_meta` il campo `io.modelcontextprotocol/subscriptionId`, uguale all'id della richiesta di listen. Il server può emettere commenti SSE come keepalive. Quando lo stream cade, il client invia di nuovo `subscriptions/listen` con un nuovo id di richiesta e ricarica i dati interessati.

`resources/subscribe` e `resources/unsubscribe` appartengono all'era legacy. Non usarli su una connessione moderna.

### Stato applicativo esplicito

Eliminare le sessioni di protocollo non vieta i workflow con stato. Il server può generare un handle di stato opaco e restituirlo come normale risultato di un tool. Il client passa quell'handle come argomento esplicito nelle chiamate successive.

Lega gli handle al principal autenticato, rendili impossibili da indovinare, falli scadere e autorizza ogni utilizzo. Così lo stato è visibile al livello applicativo invece di restare nascosto nell'affinità del trasporto.

L'errore causato dallo stato nascosto nelle repliche è meccanico:

1. La richiesta A arriva alla replica 1 e crea una bozza nella memoria di quel processo.
2. La risposta non restituisce un handle della bozza, perché l'implementazione presume che la connessione identifichi la bozza.
3. La richiesta B è una POST nuova e arriva alla replica 2.
4. La replica 2 ha metadati di protocollo validi ma nessun modo di nominare o caricare la bozza, quindi il workflow fallisce o legge l'oggetto locale sbagliato.
5. Il routing sticky sembra risolvere il sintomo finché un riavvio, un rollout, una ripianificazione o un failover non sposta la richiesta successiva.

Il confine corretto ha due parti. Il contesto di protocollo resta in ogni richiesta. Lo stato applicativo durevole vive in uno store condiviso, sotto un handle generato dal server e restituito al client. La chiamata successiva fornisce quell'handle, qualsiasi replica carica lo stesso record e l'autorizzazione lega il record al principal e al tenant autenticati. La memoria della replica può fare da cache per un record, ma non può essere l'unica copia necessaria per la correttezza.

Scegli il meccanismo di stato in base alla durata. Le variabili locali alla richiesta bastano per una chiamata. Una breve continuazione MRTR può usare `requestState` con protezione dell'integrità. Una bozza o un task durevole richiede un handle esplicito più persistenza condivisa, scadenza, controllo della concorrenza e idempotenza. Nessuno di questi oggetti è una sessione di protocollo MCP.

### Compatibilità HTTP tra le due ere

Un client che supporta server moderni e legacy tenta prima una POST moderna. Se riceve HTTP `400`, `404` o `405`, esamina il corpo:

- Un errore JSON-RPC moderno riconosciuto dimostra che il server è moderno. Correggi la richiesta o ritenta con una versione dichiarata. Non fare downgrade.
- Un corpo vuoto o una risposta non riconosciuta possono indicare un server legacy HTTP+SSE. Solo allora prova il vecchio endpoint GET e aspettati il suo evento legacy `endpoint`.

Durante la migrazione un server può supportare entrambe le ere: instrada i metadati moderni verso l'implementazione moderna solo POST e mantiene endpoint legacy separati per i vecchi client. Non descrivere mai il GET, il DELETE, l'id di sessione o il replay legacy come parte di `2026-07-28`.

```figure
tp-transport-handshake
```

## Usalo

`code/main.py` implementa un server Streamable HTTP moderno e finito con la libreria standard di Python. Valida l'Origin e gli header replicati, ignora gli header di sessione rimossi, restituisce JSON per le chiamate normali e mostra uno stream SSE finito di `subscriptions/listen`.

```bash
cd code
python3 main.py --probe
npx tsx main.ts --probe
python3 -m unittest discover tests -v
```

La sonda verifica che:

- un Origin non valido viene rifiutato;
- la discovery riesce senza id di sessione;
- `Mcp-Session-Id` e `Last-Event-ID` vengono ignorati;
- un header non coerente restituisce `-32020`;
- una versione non supportata restituisce `-32022` con dati `supported` e `requested` esatti;
- una notifica accettata senza id restituisce HTTP `202` senza corpo;
- GET e DELETE restituiscono `405`;
- `subscriptions/listen` è uno stream di risposta a una POST la cui conferma, le cui notifiche e il cui risultato finale portano il suo id di sottoscrizione.

## Mettilo in produzione

Questa lezione produce `outputs/skill-mcp-transport-migrator.md`. Rimuove le sessioni di protocollo moderne, aggiunge la validazione header-corpo, sostituisce il GET autonomo con `subscriptions/listen` e tiene ogni bridge legacy visibilmente separato.

## Esercizi

1. Togli `Mcp-Method` da una POST. Verifica di ricevere HTTP `400` e l'errore `-32020`.
2. Invia la versione `2027-01-01` coerente tra header e corpo. Verifica HTTP `400`, l'errore `-32022` e i dati esatti `{"supported":["2026-07-28"],"requested":"2027-01-01"}`.
3. Invia un `Mcp-Name` con sentinel Base64 per un URI di risorsa non ASCII. Verifica che il valore decodificato venga confrontato con `params.uri`.
4. Interrompi lo stream finito di listen prima della sua risposta finale. Invialo di nuovo con un nuovo id JSON-RPC e ricarica i tool.
5. Aggiungi un handle di workflow esplicito al tool ping. Legalo a un soggetto di autorizzazione senza usare l'affinità di connessione.

## Termini chiave

| Termine | Significato |
|------|---------|
| stdio | JSON-RPC delimitato da newline su un sottoprocesso avviato dal client |
| Streamable HTTP | Endpoint unico in cui ogni messaggio moderno è una nuova POST |
| SSE legato a una richiesta | Stream di risposta a una POST con le notifiche correlate e la risposta finale |
| `subscriptions/listen` | Richiesta POST di lunga durata per le notifiche di modifica richieste esplicitamente |
| Header non coerente | HTTP `400` e JSON-RPC `-32020` quando gli header replicati non concordano con il corpo |
| Validazione dell'Origin | Difesa dal DNS rebinding per le connessioni in ingresso, non autenticazione |
| Handle di stato esplicito | Token applicativo passato come argomento ordinario invece di uno stato di sessione nascosto |
| Bridge legacy | Comportamento separato dell'era precedente, mantenuto solo per compatibilità |

## Letture consigliate

- [Panoramica dei trasporti MCP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports)
- [Trasporto stdio di MCP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio)
- [Streamable HTTP di MCP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)
- [Sottoscrizioni MCP](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions)
- [Changelog di MCP 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
