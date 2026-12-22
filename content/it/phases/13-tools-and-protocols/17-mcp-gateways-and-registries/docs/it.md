# Gateway MCP stateless e ammissione al registry

> Un gateway dovrebbe rendere esplicita ogni rotta. Il protocollo 2026-07-28 gli offre confini di metodo, nome, versione, capability, identità, cache e trace senza una sessione di trasporto.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 · 15 (security), Phase 13 · 16 (authorization)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Aggregare più server MCP dietro un unico endpoint 2026-07-28 senza session affinity.
- Validare metadati per richiesta e header di instradamento prima della policy o dell'inoltro.
- Unire i tool con namespace stabili, ordine deterministico, pin dei descrittori, RBAC e cache privata.
- Trattare i record del registry come prove di discovery che richiedono comunque una policy di ammissione.
- Instradare correttamente SSE limitato alla richiesta, `subscriptions/listen`, retry MRTR e chiamate dell'estensione Tasks.
- Isolare il supporto legacy a handshake e sessioni dal percorso moderno.

## Il problema

Collegare un client direttamente a un server è semplice. Un deployment più grande richiede una risposta coerente a domande più difficili:

- Quali server sono consentiti?
- Quale principal può vedere e chiamare ciascun tool?
- Cosa succede quando due backend espongono lo stesso nome?
- Come vengono riviste le modifiche ai descrittori?
- Dove si applicano i limiti di frequenza e gli eventi di audit?
- Qualsiasi istanza può gestire la richiesta successiva?

Un gateway sta tra i client e i server MCP di backend. Presenta un unico endpoint MCP, applica policy trasversali e inoltra le richieste approvate.

I vecchi progetti di gateway spesso moltiplicavano la sessione di un client in più sessioni di backend e riscrivevano `Mcp-Session-Id`. È un progetto di compatibilità legacy. Il core 2026-07-28 non ha sessioni di protocollo.

## Il concetto

### Il percorso del gateway moderno

Per ogni richiesta:

1. Autentica il principal dall'autorizzazione di trasporto.
2. Valida `MCP-Protocol-Version`, `Mcp-Method`, `Mcp-Name` e `params._meta`.
3. Autorizza principal, risorsa, metodo, tool e argomenti.
4. Applica le policy su descrittori, registry, frequenza e dati.
5. Crea una nuova richiesta autonoma per il backend scelto.
6. Valida il risultato del backend e restituisci un risultato del gateway.
7. Registra un evento di audit senza scrivere segreti nei log.

Nessun passo ha bisogno di una sessione di protocollo nascosta. Lo stato applicativo può comunque esistere in database, handle espliciti, Tasks o stato MRTR protetto da integrità.

### La policy a runtime è la decisione principale del gateway

L'ammissione decide quale versione di backend può entrare nel gateway. Non autorizza una chiamata dal vivo. Per ogni richiesta, il gateway ricalcola la policy a partire da principal autenticato, issuer e risorsa, tenant, metodo e nome corrispondenti, argomenti normalizzati, pin del descrittore ammesso, salute corrente del backend, intersezione delle capability, classificazione dei dati, stato dei limiti di frequenza ed eventuale approvazione legata all'azione.

Questo ordine conta. Un record del Registry può restare attivo mentre il ruolo di un utente viene revocato. Un descrittore può restare fissato mentre un argomento di destinazione attraversa il confine di un tenant. Un backend può restare approvato mentre la policy di incidente mette in quarantena le chiamate che modificano lo stato. La policy a runtime è quindi la decisione principale di consenso o rifiuto, con le prove di Registry e descrittore come input.

Non mettere in cache una decisione di consenso sotto l'identificatore di una connessione o di una sessione rimossa. Se la policy non è disponibile, segui una policy di fallimento dichiarata per classe di operazione. Un valore predefinito sicuro è fallire in chiusura per le modifiche di stato e le letture sensibili, mentre i percorsi di lettura pubblici approvati esplicitamente possono usare una policy nota a breve termine solo quando il loro modello di rischio lo permette. Registra quale versione della policy e quale percorso di fallimento hanno prodotto la decisione, poi valida il risultato del backend prima di restituirlo.

### Un solo endpoint POST

Lo Streamable HTTP moderno invia ogni messaggio JSON-RPC tramite POST:

```text
POST /mcp
Authorization: Bearer <gateway-token>
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tools/call
Mcp-Name: notes.search
Accept: application/json, text/event-stream
```

Il gateway può restituire JSON o SSE limitato alla richiesta per quella POST. GET e DELETE restituiscono 405 per le richieste moderne. `Mcp-Session-Id` e `Last-Event-ID` non creano autorità, affinity né comportamento di replay.

I valori di header e corpo devono concordare. Rifiuta la discrepanza con `-32020` prima di cercare un backend. Così load balancer, gateway e rate limiter possono instradare senza analizzare l'intero corpo, preservando l'integrità end-to-end.

Valida in un ordine preciso: tipi di JSON-RPC e metadati, uguaglianza tra header e corpo, poi supporto per la versione corrispondente. Una discrepanza restituisce HTTP 400 con `-32020`. Se header e corpo concordano su una versione non supportata, restituisci HTTP 400 con `-32022` e `data` esattamente `{"supported":["2026-07-28"],"requested":"<actual>"}`. Un metodo sconosciuto restituisce HTTP 404 con `-32601`.

`ProtocolError` porta `data` opzionale, e il gateway lo serializza nell'oggetto di errore JSON-RPC. Una notifica non ha `id`, quindi non riceve mai un successo o un errore JSON-RPC. Una notifica HTTP accettata restituisce 202 con un corpo vuoto.

### Implementare la discovery a ogni livello

Il gateway implementa `server/discover` per i client. Fa anche la discovery di ogni backend, così conosce versioni di protocollo, capability ed estensioni.

Esempio di risultato del gateway:

```json
{
  "resultType": "complete",
  "supportedVersions": ["2026-07-28"],
  "capabilities": {
    "tools": {"listChanged": true}
  },
  "ttlMs": 30000,
  "cacheScope": "private",
  "_meta": {
    "io.modelcontextprotocol/serverInfo": {
      "name": "enterprise-gateway",
      "version": "2.0.0"
    }
  }
}
```

Dichiara solo l'intersezione delle capability che il gateway può onorare end-to-end. Una funzionalità di un backend non è automaticamente sicura da esporre. Una funzionalità del gateway senza percorso verso un backend non è utile da dichiarare.

`serverInfo` è un dato di visualizzazione e diagnostica autodichiarato. Non usarlo come prova del registry o dell'editore.

### Capability del client per richiesta

Ogni richiesta inoltrata ha bisogno di un envelope `_meta` aggiornato:

```json
{
  "io.modelcontextprotocol/protocolVersion": "2026-07-28",
  "io.modelcontextprotocol/clientCapabilities": {},
  "io.modelcontextprotocol/clientInfo": {
    "name": "enterprise-gateway",
    "version": "1.0.0"
  }
}
```

Non copiare alla cieca verso un backend le capability del client esterno. Il gateway è il client del backend. Dichiara solo le funzionalità che il gateway mediererà correttamente.

### Namespacing deterministico

Unisci i tool dei backend sotto nomi pubblici stabili:

```text
notes.search
notes.create
issues.list
issues.open
```

Mantieni una mappatura dal nome pubblico al backend e al nome originale del tool. Non scegliere mai la prima o l'ultima collisione. Un nome pubblico fa parte del contratto di approvazione e audit, quindi cambiarlo è una migrazione.

`tools/list` deve essere deterministico. Quando la visibilità differisce per principal, restituisci `cacheScope: private`. Un `ttlMs` limitato riduce il carico di discovery sul backend senza lasciare che un elenco specifico per utente trapeli tra contesti di autorizzazione.

Ogni descrittore di tool esposto include un nome stabile, una descrizione e un `inputSchema` con radice di tipo object. Il namespacing non può rimuovere i campi obbligatori del descrittore. Il risultato completo dell'elenco include anche `resultType`, i metadati di identità del server e i suggerimenti di cache.

### Fissare i descrittori approvati

Al momento dell'ammissione, canonicalizza il descrittore completo e salva il suo digest sotto il nome pubblico qualificato. Al momento dell'elenco e della chiamata, confronta il descrittore dal vivo con il digest approvato.

Se cambia:

- Rimuovilo da `tools/list`.
- Rifiuta le chiamate dirette.
- Emetti un evento di audit.
- Richiedi una nuova approvazione di policy o umana prima di aggiornare il pin.

Un gateway è un utile punto centrale di applicazione delle regole, ma non trasforma in sicuro un descrittore visto per la prima volta. La revisione iniziale resta necessaria.

### I registry aiutano a scoprire, non a decidere

Il `server.json` di un Registry fornisce metadati di pubblicazione. Un record basato su pacchetto può avere questo aspetto:

```json
{
  "$schema": "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json",
  "name": "com.example/notes",
  "description": "Example notes MCP server.",
  "version": "1.0.0",
  "packages": [
    {
      "registryType": "npm",
      "identifier": "@example/notes-mcp",
      "version": "1.0.0",
      "transport": {"type": "stdio"}
    }
  ]
}
```

I metadati di pubblicazione non portano la decisione di sicurezza del gateway. Tieni le prove di editore verificato e provenienza in uno stato di ammissione separato:

```json
{
  "registryName": "com.example/notes",
  "registryVersion": "1.0.0",
  "publisher": {"namespace": "com.example", "status": "verified"},
  "provenance": {
    "source": "registry.modelcontextprotocol.io",
    "recordId": "com.example/notes@1.0.0"
  },
  "admission": {"status": "approved", "reviewedBy": "gateway-policy"}
}
```

Il gateway controlla la forma del `server.json` e lo unisce a quello stato esterno. Il gateway ha comunque bisogno di una policy di ammissione.

Per ogni backend ammesso, registra:

- L'identificatore esatto di registry e record.
- La prova verificata del namespace o del dominio dell'editore.
- Il trasporto e l'endpoint consentiti.
- La versione fissata o la policy di aggiornamento approvata.
- Il digest dell'artefatto o del descrittore.
- L'issuer e la risorsa di autorizzazione.
- Il revisore, il momento dell'approvazione e la scadenza.

Non accettare un server solo perché il suo nome visualizzato somiglia a un prodotto noto. Non trattare la presenza nel registry come una revisione di sicurezza operativa. I server privati possono essere ammessi con lo stesso schema di prove anche se non compaiono mai in un registry pubblico.

Questa lezione implementa il punto di giunzione del gateway: unire le prove di pubblicazione all'ammissione locale prima che un backend diventi instradabile. [Lezione 30: MCP Registry Supply Chain, Admission, Drift, and Rollback](../../30-mcp-registry-supply-chain-and-drift/docs/en.md) costruisce il control plane completo per prova esatta del namespace, provenienza degli artefatti, pin immutabili, drift dei descrittori dal vivo, riconciliazione dello stato del Registry, un registro di ammissione a prova di manomissione e rollback basato sulle prove. Tieni quello stato di supply chain separato dalla decisione di runtime per richiesta descritta sopra.

### Mediazione delle credenziali

Il gateway autentica i propri chiamanti e si autentica separatamente verso i backend. Le credenziali dei backend non vanno mai al client.

Tieni espliciti questi legami:

```text
outer principal -> gateway role and policy
backend issuer + resource -> backend registration and token
```

Non passare mai a un backend il token del gateway esterno. Non riusare mai un token di backend presso un issuer o una risorsa diversi. Se un tool agisce per conto di un utente finale, preserva quella delega con uno scambio progettato o un modello di claim, invece di impersonare l'utente con una credenziale di servizio condivisa.

### Limiti di frequenza senza sessioni

Usa come chiave dei limiti principal autenticato, issuer, risorsa, tool pubblico, classe di costo e finestra temporale. Un id di sessione è assente e sarebbe facile da ruotare anche se esistesse.

Applica una validazione economica prima di consumare lavoro costoso. Decidi se le chiamate rifiutate contano contro i limiti anti-abuso, le quote di business o entrambi.

### Fare audit della catena di decisione

Registra abbastanza da poter ricostruire una chiamata:

- Identificatori di richiesta e di trace.
- Principal autenticato e issuer.
- Tool pubblico e rotta verso il backend.
- Versione del pin del descrittore.
- Decisione di policy e motivo.
- Latenza e classe del risultato.
- Round MRTR o identificatore del task, quando applicabile.

Oscura bearer token, codici di autorizzazione, refresh token, segreti grezzi e argomenti sensibili non necessari.

### SSE limitato alla richiesta

Una normale POST può restituire SSE limitato alla richiesta quando il lavoro viene trasmesso in streaming durante quella singola richiesta. Chiudere lo stream di risposta annulla quella richiesta HTTP moderna in corso.

Non creare uno stream GET separato e non promettere il replay tramite Last-Event-ID. Sono presupposti di trasporto più vecchi.

### Notifiche di cambiamento di lunga durata

Per le notifiche di cambiamento di elenchi e risorse, un client attuale invia `subscriptions/listen` tramite POST e riceve una risposta SSE. I filtri delle notifiche usano esattamente i campi piatti `toolsListChanged`, `promptsListChanged`, `resourcesListChanged` e `resourceSubscriptions`:

```json
{
  "jsonrpc": "2.0",
  "id": "listen-tools",
  "method": "subscriptions/listen",
  "params": {
    "notifications": {
      "toolsListChanged": true
    },
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {}
    }
  }
}
```

Il primo evento conferma il sottoinsieme supportato. Il suo identificatore di sottoscrizione è l'id JSON-RPC della richiesta che ha aperto lo stream:

```json
{
  "jsonrpc": "2.0",
  "method": "notifications/subscriptions/acknowledged",
  "params": {
    "_meta": {
      "io.modelcontextprotocol/subscriptionId": "listen-tools"
    },
    "notifications": {
      "toolsListChanged": true
    }
  }
}
```

Il gateway inoltra poi solo i tipi di cambiamento confermati. Ogni notifica su quello stream porta lo stesso `io.modelcontextprotocol/subscriptionId` in `params._meta`. Non esistono replay automatico né re-listen automatico. Alla riconnessione, il client riapre la sottoscrizione e aggiorna gli elenchi da cui dipende. Una chiusura graduale avviata dal server restituisce un risultato finale completo etichettato con lo stesso id di sottoscrizione.

Il percorso moderno sostituisce `resources/subscribe`, `resources/unsubscribe` e lo streaming GET autonomo non richiesto. Tienili solo in un percorso più vecchio condizionato alla versione.

### MRTR attraverso un gateway

Quando un backend restituisce `resultType: input_required`, il gateway può inoltrare quel risultato solo se il client esterno supporta la richiesta di input necessaria. Preserva `requestState` byte per byte, a meno che il gateway non termini e riemetta deliberatamente l'interazione.

Il client ripete il tool pubblico originale con un nuovo id JSON-RPC e `inputResponses`. Il gateway riautorizza il retry, controlla la stessa rotta pubblica, poi inoltra una nuova richiesta al backend. Non deve presumere che un round precedente abbia concesso un'approvazione illimitata.

### Instradamento dell'estensione Tasks

I Tasks sono un'estensione ufficiale identificata da `io.modelcontextprotocol/tasks`. Non sono un sostituto della sessione del core.

Il client dichiara l'estensione dentro le capability del client per richiesta, e il gateway la dichiara nella discovery solo quando può preservare il ciclo di vita end-to-end. Per una `tools/call` supportata, solo il backend decide se restituire il risultato ordinario o `resultType: task`. Un risultato di task porta direttamente nel risultato `taskId`, `status`, timestamp, `ttlMs` e un `pollIntervalMs` opzionale. Il task deve essere già leggibile in modo durevole prima che quel risultato venga inviato.

Il gateway registra il principal autenticato e la rotta verso il backend per l'identificatore opaco del task. Le chiamate successive a `tasks/get`, `tasks/update` e `tasks/cancel` usano `params.taskId` come `Mcp-Name`, che dà agli intermediari una chiave di instradamento. `tasks/get` restituisce `resultType: complete` con lo stato corrente del task e, in uno stato terminale, incorpora il risultato finale o l'errore di protocollo. `tasks/update` invia `inputResponses` con chiave per l'input del task in sospeso e restituisce un riscontro completo vuoto. `tasks/cancel` è un'intenzione cooperativa con un riscontro completo vuoto, non una garanzia che il lavoro si fermi.

Non implementare nuovi metodi `tasks/list` o `tasks/result`. Appartengono al vecchio modello sperimentale. Un task che richiede input espone richieste incorporate complete tramite `tasks/get`; il client risponde tramite `tasks/update`, non ripetendo la chiamata originale al tool. Il client continua a fare polling all'intervallo suggerito; la creazione del task resta decisa dal server.

Lo stato durevole della rotta dei task è un dato applicativo con chiave l'handle del task, non una sessione di protocollo.

### Confine di compatibilità

Se il gateway deve servire un client o un backend più vecchio:

- Rileva esplicitamente l'epoca.
- Tieni inizializzazione, sessioni di trasporto, stream GET, sottoscrizioni alle risorse e il vecchio vocabolario dei task dentro un adattatore legacy.
- Non far mai trapelare un id di sessione legacy nell'instradamento o nell'autorizzazione moderni.
- Preferisci una sonda di discovery limitata e una policy di ripiego esplicita a un downgrade silenzioso.

```figure
t3-gateway-funnel
```

## Costruiscilo

`code/main.py` implementa un gateway di protocollo in-process e due server di backend. Ogni backend riceve una nuova richiesta del protocollo attuale. Il gateway fornisce discovery, `tools/list` deterministico filtrato per utente, instradamento con namespace, `server.json` del Registry più stato di ammissione esterno, pin dei descrittori, RBAC, limiti di frequenza con chiave il principal, decisioni di audit e un riscontro SSE modellato per `subscriptions/listen`.

Il modello riceve corpi di richiesta già analizzati, header di instradamento e un'identità bearer autenticata. Non è un adattatore HTTP completo e non analizza `Content-Type` né l'intero contratto `Accept`. Collegalo all'adattatore Streamable HTTP della lezione 09, che richiede `Content-Type: application/json` e un valore `Accept` contenente sia `application/json` sia `text/event-stream`.

Eseguilo:

```bash
cd phases/13-tools-and-protocols/17-mcp-gateways-and-registries
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

La demo stampa l'id della richiesta esterna e il nuovo id della richiesta al backend, così il salto stateless è visibile.

## Usalo

Sostituisci gli oggetti backend in-process con veri client del protocollo attuale. Mantieni gli stessi punti di giunzione:

- Record di ammissione prima della connessione.
- Discovery del backend prima di esporre le capability.
- Nome pubblico qualificato prima dell'autorizzazione.
- Pin del descrittore prima dell'elenco o della chiamata.
- Nuovi metadati per richiesta prima dell'inoltro.
- Validazione del risultato prima di restituirlo.

## Mettilo in produzione

Questa lezione fornisce `outputs/skill-gateway-bootstrap.md`. Produce un progetto di gateway moderno che copre ingresso, discovery, ammissione, namespace, autorizzazione, caching, streaming, sottoscrizioni, MRTR, Tasks, osservabilità e isolamento del legacy.

## Esercizi

1. Aggiungi il contesto di trace ai metadati della richiesta esterna e di quella inoltrata e registra la correlazione nell'evento di audit.
2. Aggiungi un backend con supporto ai Tasks e instrada `tasks/get` in base al task id in `Mcp-Name`.
3. Cambia il descrittore di un backend e dimostra che sia la discovery sia la chiamata diretta sono bloccate.
4. Aggiungi una capability del server specifica per principal e spiega perché la discovery deve restare in cache privata.
5. Scrivi un'interfaccia di adattatore legacy senza aggiungere alcuno stato legacy alla classe `Gateway` moderna.

## Termini chiave

| Termine | Significato |
|------|---------|
| Gateway MCP | Server di policy e instradamento tra i client e i server MCP di backend |
| Record di ammissione | Prove e decisione di policy che fanno entrare un backend nel gateway |
| Nome di tool qualificato | Rotta pubblica stabile come `notes.search` |
| Pin del descrittore | Digest approvato controllato durante discovery e dispatch |
| Scope di cache privato | Risultato in cache limitato a un solo contesto di autorizzazione |
| SSE limitato alla richiesta | Risposta in streaming legata a una singola richiesta POST |
| `subscriptions/listen` | Stream SSE aperto dal client per notifiche di cambiamento selezionate di lunga durata |
| Rotta del task | Mappatura applicativa da un task id opaco al suo backend |
| Adattatore legacy | Confine esplicito, condizionato alla versione, per il vecchio comportamento di handshake e sessione |

## Letture consigliate

- [Streamable HTTP transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)
- [Server discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)
- [Official Registry server.json requirements](https://github.com/modelcontextprotocol/registry/blob/main/docs/reference/server-json/official-registry-requirements.md)
- [MCP Tasks extension](https://tasks.extensions.modelcontextprotocol.io/specification/draft/tasks)
