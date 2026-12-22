# JSON-RPC 2.0 su stdio delimitato da newline

> Il trasporto tra un client del modello e un server di strumenti è JSON-RPC su stdio. Scriverlo a mano una volta ti insegna cosa paga ogni livello di framing.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 lessons 01-07, Phase 14 lesson 01
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Parlare JSON-RPC 2.0 con framing JSON delimitato da newline su stdin e stdout.
- Mappare i cinque codici di errore standard (-32700, -32600, -32601, -32602, -32603) ed esporli con la semantica giusta.
- Distinguere richieste, risposte, notifiche e batch senza inventare nuove chiavi di envelope.
- Gestire un errore di parsing per riga senza avvelenare il resto dello stream.
- Costruire una demo che termina da sola con io.BytesIO, così la lezione gira senza avviare un processo figlio.

```figure
cf-jsonrpc-frames
```

## Perché JSON-RPC resta la lingua franca

Un agent di coding nel 2026 parla con forse dodici server di strumenti in una singola sessione. Ogni server è un processo separato o un endpoint remoto. Il formato sul cavo è lo stesso dal 2013. JSON-RPC 2.0 è una specifica di due pagine. Sopravvive perché le alternative (gRPC, HTTP per ogni chiamata, binario personalizzato) impongono tutte un compromesso che JSON-RPC non impone: scelgono tra streaming, batching o accoppiamento al trasporto. JSON-RPC è simmetrico su stdio, socket, websocket e HTTP, e un client può pilotare un server che non ha mai visto se entrambi rispettano la specifica.

Questa lezione costruisce la variante stdio. JSON delimitato da newline. Ogni richiesta è una riga. Ogni risposta è una riga. Il confine del trasporto è `\n`.

## La forma sul cavo

Esistono quattro forme di envelope. Due le parla il client. Due le parla il server.

```mermaid
sequenceDiagram
    participant Client
    participant Server
    Client->>Server: request {jsonrpc:"2.0", id:7, method:"foo", params:{...}}
    Server-->>Client: success {jsonrpc:"2.0", id:7, result:{...}}
    Client->>Server: notification {jsonrpc:"2.0", method:"bar", params:{...}} (no id)
    Note over Server: no response for notifications
    Client->>Server: request that fails
    Server-->>Client: error {jsonrpc:"2.0", id:7 or null, error:{code, message, data?}}
```

Una notifica non ha `id`. Il server non deve rispondere. Se un server restituisce una risposta a una notifica, il client non ha modo di agganciarla a un punto di chiamata. Questa singola regola mantiene semplice l'aritmetica del framing.

Un batch è un array JSON di richieste o notifiche. Il server risponde con un array di risposte, in qualsiasi ordine, una per ogni voce che non sia una notifica. Se ogni voce del batch è una notifica, il server non rimanda nulla.

## I cinque codici di errore

```text
-32700  Parse error      JSON could not be parsed
-32600  Invalid Request  Envelope shape is wrong
-32601  Method not found
-32602  Invalid params
-32603  Internal error
```

I codici tra -32000 e -32099 sono riservati agli errori definiti dal server. Tutto il resto è definito dall'applicazione. La lezione si attiene ai cinque. Se il tuo handler solleva un'eccezione, il trasporto la avvolge come -32603 con il nome della classe dell'eccezione in `data.exception`.

Un errore di parsing ha una regola speciale. L'`id` nella risposta è `null`, perché la richiesta non è stata analizzata abbastanza da estrarne un id.

## Framing a newline e la demo con BytesIO

Il trasporto legge una riga alla volta. Una riga sono i byte fino a `\n` compreso. Se una riga non può essere analizzata, il trasporto scrive una risposta -32700 con `id: null` e prosegue. Lo stream non è avvelenato. La riga successiva viene analizzata da capo.

Per la lezione avvolgiamo una coppia di `io.BytesIO` come stdin e stdout. Il server legge le richieste fino a EOF, scrive le risposte per ciascuna e ritorna. Il client rilegge le risposte. Nessun avvio di processi. Nessun timeout. Il comportamento del trasporto è identico a quello di una vera pipe di sottoprocesso, perché l'interfaccia `io` di Python presenta lo stesso contratto `.readline()` e `.write()`.

## Dispatch dei metodi

Il trasporto non sa quali metodi esistano. Passa la mano a un callable `handler(method, params)` fornito dall'harness. L'handler restituisce un risultato o solleva un'eccezione. Tre classi di eccezione fanno emergere codici specifici.

```text
MethodNotFound -> -32601
InvalidParams  -> -32602
Anything else  -> -32603 with exception name in data
```

Il trasporto non vede mai un registro degli strumenti. Il registro sta dietro l'handler. È la stratificazione che vogliamo. Il trasporto parla JSON-RPC. Il registro parla le forme degli strumenti. Il dispatcher (lezione ventitré) li cuce insieme.

## Comportamento dello stream sugli errori

```text
client writes              server reads             server writes
---------------            -----------              -------------
{...valid request...}      parses ok                {...response, id matches...}
{...broken json...         parse fails              {id:null, error: -32700}
{...valid request...}      parses ok                {...response, id matches...}
{...missing method...}     invalid envelope         {id:X, error: -32600}
```

Una riga JSON rotta non ferma il loop. Un campo `method` mancante non ferma il loop. Un'eccezione dell'handler non ferma il loop. Il trasporto continua a leggere fino a EOF.

## Notifiche e flussi asimmetrici

Una notifica è fire-and-forget. L'harness usa le notifiche per eventi di avanzamento, segnali di cancellazione e righe di log. Le notifiche sono il modo in cui uno strumento di lunga durata può trasmettere aggiornamenti di stato senza un round trip per ciascuno.

La lezione implementa un helper per notifiche in uscita, `write_notification`. Il server lo usa per emettere l'avanzamento mentre una richiesta è in corso. La demo mostra lo schema: arriva una richiesta, l'handler emette due notifiche di avanzamento, poi scrive la risposta finale.

## Come leggere il codice

`code/main.py` definisce `StdioTransport`, l'helper di parsing (`parse_request`), i tre helper di scrittura (`write_response`, `write_error`, `write_notification`) e il loop di dispatch `serve`. Le costanti dei codici di errore stanno a livello di modulo.

`code/tests/test_transport.py` copre i cinque codici di errore, le notifiche (nessuna risposta scritta), i batch (array in ingresso, array in uscita, notifiche saltate), il JSON rotto (errore di parsing e poi si prosegue) e il flusso asimmetrico in cui un handler scrive una notifica a metà chiamata.

## Per andare oltre

Questo trasporto basta per le lezioni che seguono. I trasporti di produzione aggiungono tre cose. Un campo id di correlazione che sopravvive all'inoltro (il tuo `id` lo è già, ma in una mesh serve anche un trace id esterno). Un canale di cancellazione (una notifica come `$/cancelRequest` con l'id della chiamata in corso). E un handshake di negoziazione del content-type, così lo stesso socket può parlare JSON-RPC e Streamable HTTP. Nessuna di queste cambia il formato sul cavo. Aggiungono metadati.
