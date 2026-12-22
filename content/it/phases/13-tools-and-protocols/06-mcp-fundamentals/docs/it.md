# Fondamenti di MCP: richieste stateless e JSON-RPC

> L'MCP moderno non ha handshake né sessione di protocollo. Ogni richiesta deve portare con sé metadati sufficienti per essere compresa, autorizzata, instradata e ritentata in modo autonomo.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13, Lessons 01 through 05
**Time:** ~55 minutes

## Obiettivi di apprendimento

- Distinguere le primitive lato server di MCP dalle funzionalità lato client.
- Costruire richieste e risposte JSON-RPC 2.0 valide per MCP `2026-07-28`.
- Allegare a ogni richiesta versione del protocollo, capacità del client e identità del client.
- Usare `server/discover` e gestire `UnsupportedProtocolVersionError` senza handshake.
- Seguire una richiesta indipendente dalla validazione fino a un risultato completo.

## Il problema

Un server MCP può ricevere due richieste consecutive da client diversi, con capacità diverse, sullo stesso processo o worker HTTP. Se il server ricorda ciò che la richiesta precedente aveva dichiarato, può applicare i permessi sbagliati o restituire la forma sbagliata sul canale.

MCP `2026-07-28` elimina questa ambiguità. Il nucleo del protocollo è stateless. Un server deve decidere come gestire la richiesta corrente a partire dalla richiesta corrente, non dalla cronologia della connessione.

Questo cambia il modello mentale. La vecchia sequenza era: prima la connessione, poi l'handshake, poi le operazioni. La sequenza moderna è più semplice:

1. Il client invia una richiesta autodescrittiva.
2. Il server valida versione e capacità di quella richiesta.
3. Il server gestisce il metodo.
4. Il server restituisce un risultato tipizzato o un errore JSON-RPC.

La richiesta successiva ripete lo stesso processo da zero.

## Il concetto

### Primitive del server

I server MCP espongono tre primitive principali:

1. I **Tool** sono azioni controllate dal modello, scoperte con `tools/list` e invocate con `tools/call`.
2. Le **Resource** sono dati indirizzati tramite URI, scoperti con `resources/list` e recuperati con `resources/read`.
3. I **Prompt** sono template riutilizzabili, scoperti con `prompts/list` e resi con `prompts/get`.

Roots, sampling e logging restano nello schema `2026-07-28` per compatibilità, ma sono deprecati. Le nuove implementazioni dovrebbero usare input espliciti di tool o resource per i roots, API dirette dei provider di modelli per il sampling, e stderr o OpenTelemetry per il logging. L'elicitation resta disponibile tramite le Multi Round-Trip Request, in cui un server restituisce una richiesta di input e il client ritenta l'operazione originale. Un server moderno non avvia mai una richiesta JSON-RPC indipendente.

### Envelope JSON-RPC

MCP usa JSON-RPC 2.0:

- Richiesta: `{jsonrpc, id, method, params}`
- Risposta: `{jsonrpc, id, result}` oppure `{jsonrpc, id, error}`
- Notifica: `{jsonrpc, method, params}` senza `id`

L'`id` della richiesta correla una risposta. Non crea una sessione di protocollo.

### Metadati obbligatori della richiesta

Ogni richiesta moderna porta un oggetto `_meta` dentro `params`:

```json
{
  "jsonrpc": "2.0",
  "id": 7,
  "method": "tools/list",
  "params": {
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

La versione del protocollo e le capacità del client sono obbligatorie. L'identità del client è raccomandata. È un dato di visualizzazione e debug dichiarato dal client stesso, non una credenziale di sicurezza.

Il server non deve dedurre nessuno di questi valori da una richiesta precedente, da un processo stdio, da una connessione HTTP o dal solo header di trasporto.

### Risultati completi e identità del server

Ogni risultato moderno di successo include `resultType`. Un normale risultato finale usa `"complete"`. I server dovrebbero anche identificarsi nei metadati del risultato:

```json
{
  "jsonrpc": "2.0",
  "id": 7,
  "result": {
    "resultType": "complete",
    "tools": [],
    "ttlMs": 30000,
    "cacheScope": "public",
    "_meta": {
      "io.modelcontextprotocol/serverInfo": {
        "name": "notes-server",
        "version": "1.0.0"
      }
    }
  }
}
```

`tools/list`, `resources/list`, `prompts/list`, `resources/templates/list`, `resources/read` e `server/discover` sono risultati cacheable. Includono `ttlMs` e `cacheScope`. Un default sicuro è `ttlMs: 0` e `cacheScope: "private"`. Gli elementi delle liste dovrebbero avere un ordinamento deterministico, così risposte equivalenti producono chiavi di cache stabili e un contesto del modello stabile.

### Discovery senza handshake

Ogni server moderno deve implementare `server/discover`. Il client può chiamarlo prima di un altro metodo per ottenere:

- `supportedVersions`
- `capabilities` del server
- `instructions` d'uso facoltative
- identità del server nel `_meta` del risultato
- suggerimenti di cache

La discovery è utile, ma non è un passaggio obbligato. Un client può inviare `tools/list` per primo, perché quella richiesta porta già versione del protocollo e capacità.

Se la versione richiesta non è supportata, il server restituisce il codice JSON-RPC `-32022` con:

```json
{
  "requested": "2027-01-01",
  "supported": ["2026-07-28"]
}
```

Il client sceglie una versione moderna supportata da entrambi e ritenta con un nuovo id di richiesta JSON-RPC.

### Il ciclo di vita di una richiesta

Segui una richiesta moderna in quest'ordine:

1. Analizza un envelope JSON-RPC.
2. Conferma che `jsonrpc` sia `"2.0"`, che esista un `id`, che `method` sia una stringa e che `params` sia un oggetto.
3. Richiedi la stringa di versione e l'oggetto delle capacità in `params._meta`; metadati malformati o mancanti danno `-32602`.
4. Al confine HTTP, confronta versione, metodo e header di nome applicabili con il body. Una discrepanza dà `-32020` anche quando uno dei due valori di versione non è supportato.
5. Una volta stabilita l'uguaglianza, rifiuta con `-32022` una versione coincidente ma non supportata.
6. Controlla le capacità richieste, poi instrada per `method` e valida gli argomenti specifici del metodo.
7. Autentica e autorizza l'operazione concreta prima che il suo handler venga eseguito.
8. Restituisci un risultato completo con l'identità del server.
9. Dimentica i metadati di protocollo legati alla richiesta.

Quest'ordine impedisce che due componenti interpretino chiamate diverse. Un gateway non deve autorizzare `Mcp-Name: notes.read` mentre l'origine esegue `params.name: notes.delete`. Inoltre mantiene distinti, come evidenze separate, input malformato, confusione sugli header, negoziazione della versione, fallimento delle capacità, autorizzazione e fallimento dell'handler.

Chiudere stdin o una risposta HTTP termina l'attività di trasporto. Non termina una sessione di protocollo, perché l'MCP moderno non ha sessione di protocollo.

### Compatibilità legacy esplicita

Le versioni fino a `2025-11-25` usano `initialize`, `notifications/initialized`, capacità legate alla connessione e, nelle prime versioni di Streamable HTTP, sessioni di protocollo facoltative. Quel comportamento è ancora rilevante quando un client dual-era parla con un vecchio server.

Tieni separate le ere. Una richiesta moderna si riconosce dai metadati per richiesta obbligatori. Una connessione legacy si seleziona solo tramite il percorso di fallback documentato. Non inviare `initialize` come comportamento predefinito a un server `2026-07-28`.

"Stateless" ha quindi un significato specifico per ciascuna era. In `2026-07-28` è un invariante del protocollo: ogni richiesta ordinaria è interpretabile in modo indipendente e non esiste alcuna sessione MCP. Nelle versioni fino a `2025-11-25`, l'inizializzazione e le capacità negoziate appartengono a una connessione, quindi un adattatore di compatibilità può mantenere quello stato di connessione legacy. Un'implementazione dual-era non è un'unica macchina a stati permissiva. È un nucleo moderno stateless accanto a un adattatore legacy isolato, con una decisione di selezione esplicita prima che giri uno qualsiasi dei due parser.

Nessuno dei due significati vieta lo stato applicativo durevole. Un workflow, un task o una bozza possono vivere dietro un handle opaco in uno store condiviso. Il client invia quell'handle come normale input, e ogni replica autentica e autorizza il suo uso. Il contesto di protocollo non deve filtrare in quello store come sostituto della sessione rimossa.

```figure
mcp-tool-call
```

## Usalo

`code/main.py` costruisce, valida, traccia e instrada messaggi MCP moderni senza framework. Esegui:

```bash
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

Nell'output osserva tre invarianti:

- Ogni richiesta ripete i propri campi `_meta`.
- Ogni risultato di successo è `resultType: "complete"` e include l'identità del server.
- Il risultato della lista ha un ordinamento deterministico e suggerimenti di cache espliciti.

## Mettilo in produzione

Questa lezione include `outputs/skill-mcp-handshake-tracer.md`. Il nome del file storico resta stabile, ma l'artefatto è ora un tracciatore di richieste stateless. Verifica ogni messaggio in modo indipendente ed etichetta il traffico di handshake legacy solo quando è davvero presente.

## Esercizi

1. Cambia la versione del protocollo di una richiesta in `2027-01-01`. Conferma che il codice di errore sia `-32022` e che i dati indichino la versione supportata.
2. Rimuovi `io.modelcontextprotocol/clientCapabilities` dalla seconda richiesta. Conferma che il server non riutilizzi le capacità della prima richiesta.
3. Inverti il registro dei tool in memoria. Conferma che `tools/list` restituisca comunque lo stesso ordine deterministico.
4. Cambia `cacheScope` da `public` a `private`. Spiega quali contesti di autorizzazione possono riutilizzare la risposta in ciascun caso.
5. Aggiungi un test sull'omissione facoltativa di `clientInfo`. La richiesta deve restare valida perché l'identità del client è raccomandata, non obbligatoria.

## Termini chiave

| Termine | Significato |
|------|---------|
| Protocollo stateless | Ogni richiesta fornisce i metadati necessari per interpretarla |
| Metadati della richiesta | Versione, capacità del client e identità del client raccomandata in `params._meta` |
| `server/discover` | Metodo server obbligatorio per versioni, capacità, istruzioni e identità |
| `resultType` | Discriminatore presente in ogni risultato moderno di successo |
| Risultato cacheable | Risultato che include i suggerimenti obbligatori `ttlMs` e `cacheScope` |
| Era del protocollo | Metadati moderni per richiesta oppure inizializzazione legacy legata alla connessione |
| Durata del trasporto | Durata del processo, della connessione o dello stream di risposta, non stato di sessione di protocollo |
| `-32022` | Errore di versione del protocollo non supportata con versioni richiesta e supportate |

## Letture consigliate

- [MCP Architecture](https://modelcontextprotocol.io/specification/2026-07-28/architecture)
- [MCP Base Protocol](https://modelcontextprotocol.io/specification/2026-07-28/basic)
- [MCP Server Discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)
- [MCP 2026-07-28 Changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
