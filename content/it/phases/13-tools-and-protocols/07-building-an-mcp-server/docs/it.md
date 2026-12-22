# Costruire un server MCP: Python e TypeScript stateless

> Un server MCP moderno non ricorda un handshake. Valida i metadati a ogni richiesta, esegue un handler e restituisce un risultato tipizzato.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13, Lesson 06
**Time:** ~85 minutes

## Obiettivi di apprendimento

- Implementare il metodo obbligatorio `server/discover` per MCP `2026-07-28`.
- Validare versione del protocollo e capacità del client a ogni richiesta.
- Esporre tool, resource e prompt con un ordinamento deterministico delle liste.
- Restituire `resultType`, identità del server e suggerimenti di cache sui risultati corretti.
- Servire lo stesso contratto stateless su stdio delimitato da newline in Python e TypeScript.

## Il problema

Un server che memorizza le capacità del client dopo il primo messaggio è facile da costruire e difficile da gestire. Lo stesso processo può servire client in sequenza. Una richiesta remota può finire su un worker diverso. Una dichiarazione di capacità obsoleta può far trapelare comportamenti oltre i confini di autorizzazione.

MCP `2026-07-28` risolve la parte di protocollo di questo problema rendendo ogni richiesta autodescrittiva. La tua applicazione può ancora conservare note durevoli, job o handle di stato espliciti. Ciò che non può conservare è uno stato di protocollo nascosto che cambia il modo in cui viene decodificata una richiesta successiva.

Questa lezione costruisce due volte un server di note. Le versioni Python e TypeScript usano solo le proprie librerie standard per il nucleo del protocollo. Entrambe espongono gli stessi metodi e fanno rispettare lo stesso contratto sul canale.

## Il concetto

### Il ciclo di dispatch moderno

```text
read one JSON-RPC line
parse the envelope
if it is a notification, do not respond
validate params._meta for this request
route by method
wrap success with resultType and serverInfo
write one JSON-RPC response line
forget request-scoped metadata
```

Tre regole di stdio contano ancora:

- Scrivi su stdout solo messaggi JSON-RPC. Invia la diagnostica a stderr.
- Delimita i messaggi con un newline e fai il flush di ogni risposta.
- Esci subito quando stdin raggiunge EOF.

La durata del processo è una durata di trasporto. Non è una sessione MCP moderna.

### Validazione della richiesta

Ogni richiesta deve avere:

```json
{
  "params": {
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {},
      "io.modelcontextprotocol/clientInfo": {
        "name": "notes-client",
        "version": "1.0.0"
      }
    }
  }
}
```

I primi due campi sono obbligatori. `clientInfo` è raccomandato. Valida la forma di un'identità presente, ma non trattarla come autenticazione.

Se la versione non è supportata, restituisci il codice `-32022` con `requested` e `supported`. Metadati di richiesta mancanti sono parametri non validi, codice `-32602`. Non riempire mai i campi mancanti da una chiamata precedente.

### Discovery obbligatoria

I server moderni devono implementare `server/discover`. Un risultato di discovery completo include le versioni moderne supportate, le capacità, istruzioni facoltative, suggerimenti di cache e l'identità del server nel `_meta` del risultato:

```json
{
  "resultType": "complete",
  "supportedVersions": ["2026-07-28"],
  "capabilities": {
    "tools": {"listChanged": false},
    "resources": {"listChanged": false, "subscribe": false},
    "prompts": {"listChanged": false}
  },
  "ttlMs": 3600000,
  "cacheScope": "public",
  "_meta": {
    "io.modelcontextprotocol/serverInfo": {
      "name": "notes-server",
      "version": "2.0.0"
    }
  }
}
```

La discovery non sblocca il server. Un client può chiamare `tools/list` senza chiamare la discovery, perché `tools/list` porta già gli stessi metadati di richiesta.

### Tool

`tools/list` restituisce una lista deterministica di descrittori di tool. Un ordinamento stabile migliora la cache delle risposte e mantiene stabile il contesto del modello. Il risultato richiede inoltre `ttlMs` e `cacheScope`.

`tools/call` restituisce blocchi di contenuto e `isError`. Usa un errore JSON-RPC quando l'envelope del protocollo o i parametri del metodo non sono validi. Usa `isError: true` quando un'invocazione valida del tool viene eseguita ma è il tool stesso a fallire.

Le annotazioni dei tool restano suggerimenti, non meccanismi di applicazione:

- `readOnlyHint`
- `destructiveHint`
- `idempotentHint`
- `openWorldHint`

L'host dovrebbe usarle per la conferma e la presentazione. Il server deve comunque applicare un'autorizzazione reale.

### Resource

`resources/list` restituisce descrittori di URI stabili. `resources/read` restituisce contenuti tipizzati. Entrambi sono cacheable in `2026-07-28`, quindi entrambi includono `ttlMs` e `cacheScope`.

Usa `cacheScope: "private"` per i dati delle note specifici dell'utente. Una cache condivisa non deve riutilizzare una risposta privata tra contesti di autorizzazione diversi.

La consegna moderna delle modifiche non usa `resources/subscribe`. Un client apre `subscriptions/listen` e richiede `resourceSubscriptions` o categorie di modifica delle liste. La Lezione 10 costruisce quel flusso.

### Prompt

`prompts/list` è cacheable e deterministico. `prompts/get` rende un prompt con nome e argomenti. Il risultato del prompt reso è completo, ma non è uno dei risultati di lista o di lettura cacheable che richiedono suggerimenti di cache.

### Ogni risultato di successo è tipizzato

Gli esempi usano un unico wrapper per ogni successo:

```python
def complete(payload):
    return {
        "resultType": "complete",
        **payload,
        "_meta": {SERVER_INFO_KEY: SERVER_INFO},
    }
```

Gli handler di lista, lettura e discovery aggiungono `ttlMs` più `cacheScope`. Centralizzare questo wrapper impedisce che un handler ometta in silenzio i campi del risultato moderno.

### Nessuna richiesta avviata dal server

Un server moderno può inviare notifiche legate a una richiesta del client, o notifiche su uno stream `subscriptions/listen` aperto dal client. Non deve inviare una propria richiesta JSON-RPC.

Quando un handler ha bisogno di input da sampling, elicitation o roots, restituisce un risultato `input_required`. Il client soddisfa le richieste di input incorporate e ritenta il metodo originale con un nuovo id di richiesta. La Lezione 11 tratta quel pattern di Multi Round-Trip Request.

### Compatibilità legacy esplicita

Un server dual-era può anche implementare l'handshake `2025-11-25` su un ramo legacy chiaramente separato. Sceglie il comportamento moderno quando sono presenti i campi `_meta` moderni richiesti e quello legacy quando riceve `initialize`.

Non far passare una richiesta `2026-07-28` per il percorso dell'handshake legacy. Non apporre i campi `resultType` moderni ai risultati di inizializzazione legacy. Il codice di questa lezione è volutamente solo moderno, così i suoi invarianti restano visibili.

```figure
t3-dispatch-loop
```

## Usalo

Esegui la demo finita e i test del server Python:

```bash
cd code
python3 main.py --demo
python3 -m unittest discover tests -v
```

Esegui il port TypeScript con un runner TypeScript:

```bash
npx tsx main.ts --demo
```

La demo invia `server/discover`, elenca ogni primitiva, invoca i tool e mostra un errore di versione non supportata. Ogni richiesta moderna ripete i metadati. Ogni successo include l'identità del server.

## Mettilo in produzione

Questa lezione include `outputs/skill-mcp-server-scaffolder.md`. Produce un piano per un server moderno con un contratto di discovery, validazione per richiesta, liste cacheable deterministiche e un adattatore legacy isolato facoltativo.

## Esercizi

1. Rimuovi le capacità da una richiesta e dimostra che il server non riutilizza la dichiarazione della richiesta precedente.
2. Inverti l'ordine di `TOOLS`, `PROMPTS` e di inserimento delle note. Conferma che tutti i risultati delle liste restino stabili.
3. Aggiungi un tool distruttivo `notes_delete` e richiedi un controllo di autorizzazione dentro l'executor. Mantieni `destructiveHint` solo come suggerimento per la UX.
4. Aggiungi `resources/templates/list` con `ttlMs`, `cacheScope` e ordinamento deterministico.
5. Costruisci un adattatore legacy separato per `2025-11-25`. Aggiungi test che dimostrino che una richiesta moderna non vi entri mai.

## Termini chiave

| Termine | Significato |
|------|---------|
| Server stateless | Gestisce ogni richiesta dai propri metadati, senza memoria di sessione di protocollo |
| `server/discover` | Metodo moderno obbligatorio che pubblicizza versioni e capacità |
| Risultato completo | Risultato moderno di successo con `resultType: "complete"` |
| Risultato cacheable | Risultato di discovery, lista o lettura di resource con `ttlMs` e `cacheScope` |
| Lista deterministica | Lo stesso registro logico produce lo stesso ordine degli elementi |
| Identità del server | `io.modelcontextprotocol/serverInfo` raccomandato nel `_meta` del risultato |
| Errore del tool | Chiamata valida a un tool che restituisce contenuto con `isError: true` |
| Errore di protocollo | Richiesta JSON-RPC o MCP non valida restituita tramite `error` |

## Letture consigliate

- [MCP Specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/)
- [MCP Server Discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)
- [MCP Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
- [MCP Resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)
- [MCP Prompts](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts)
- [MCP stdio Transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio)
