# Resource e prompt MCP: contesto indirizzabile per server stateless

> I tool eseguono operazioni. Le resource espongono contenuto indirizzabile. I prompt confezionano template di messaggi scelti dall'utente. Un buon server MCP mantiene questi contratti separati e prevedibili.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13, Lesson 07 (Building an MCP Server), Phase 13, Lesson 09 (MCP Transports)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Scegliere tra tool, resource e prompt a partire dall'intento del consumatore.
- Pubblicizzare la superficie di resource e prompt tramite il metodo obbligatorio `server/discover`.
- Costruire risultati deterministici di `resources/list` e `prompts/list`.
- Applicare `ttlMs` e `cacheScope` senza far trapelare dati specifici dell'utente.
- Restituire l'errore JSON-RPC `-32602` per un URI di resource non valido o sconosciuto.
- Aprire uno stream di risposta POST `subscriptions/listen` e correlare ogni evento tramite l'ID di sottoscrizione.
- Trattare il contenuto delle resource e i template dei prompt come output non attendibile del server.

## Parti dal consumatore

Il modo più facile di usare male MCP è cominciare dal codice di implementazione. Una query al database diventa un tool perché le funzioni sono familiari. Un workflow riutilizzabile diventa una resource perché è salvato in un file. Un prompt diventa una policy nascosta perché l'host può iniettarlo.

Comincia da chi sceglie e da cosa si aspetta.

| Primitiva | Intento principale | Chi seleziona | Risultato tipico |
|---|---|---|---|
| Tool | Eseguire un'operazione | Modello o applicazione | Risultato strutturato di un'azione |
| Resource | Leggere contenuto a un URI | Host, applicazione o utente | Contenuto testuale o binario |
| Prompt | Avviare un workflow di messaggi riutilizzabile | Utente tramite la UI dell'host | Uno o più messaggi di prompt |

Una nota a `notes://note-1` è una resource perché è contenuto indirizzabile. `delete_note` è un tool perché cambia lo stato. `review_note` è un prompt perché un utente sceglie un workflow di revisione preparato.

Non esporre una stessa operazione in tutti e tre i modi solo per sembrare completo. Ogni superficie in più richiede discovery, autorizzazione, caching, gestione degli errori, test e documentazione.

## L'envelope stateless 2026-07-28

Questa lezione ha come obiettivo la revisione di protocollo MCP `2026-07-28`. In questo profilo non esistono handshake di inizializzazione né sessione di protocollo. Ogni richiesta porta versione del protocollo e capacità del client in chiavi `_meta` riservate.

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "resources/list",
  "params": {
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientInfo": {
        "name": "course-client",
        "version": "1.0.0"
      },
      "io.modelcontextprotocol/clientCapabilities": {}
    }
  }
}
```

Un server deve implementare `server/discover`. Il suo risultato pubblicizza le
versioni supportate, le capacità di resource e prompt, l'identità
dell'implementazione e i suggerimenti di cache. Un client può chiamare
direttamente un altro metodo, ma la discovery gli dà un'istantanea stabile
prima di costruire una UI.

```json
{
  "resultType": "complete",
  "supportedVersions": ["2026-07-28"],
  "capabilities": {
    "resources": {"listChanged": true, "subscribe": true},
    "prompts": {"listChanged": true}
  },
  "ttlMs": 3600000,
  "cacheScope": "public"
}
```

Un risultato normale dichiara `"resultType": "complete"`. Il `_meta` della risposta identifica l'implementazione che serve con `io.modelcontextprotocol/serverInfo`. Questa informazione è utile per la diagnostica. Non è un'identità di autenticazione. Una richiesta con una revisione non supportata restituisce `-32022` con sia la revisione richiesta sia quelle supportate dal server.

Il contratto stateless cambia i tuoi istinti di progettazione. Una lista non può dipendere da una chiamata precedente su una connessione. L'autorizzazione può cambiare l'insieme visibile perché le credenziali sono input della richiesta, ma la cronologia della connessione no.

## Le resource sono contratti di URI stabili

Una resource è contenuto identificato da un URI. Progetta l'URI prima dell'handler.

Buone proprietà di un URI:

- Abbastanza stabile da essere salvato nei segnalibri o passato tra richieste.
- Con un namespace legato al dominio del server.
- Indipendente da un ID di processo o da una connessione.
- Validato prima dell'accesso allo storage.
- Autorizzato a ogni lettura.

`notes://note-1` è meglio di `note-1` perché il suo namespace è esplicito. Un file server può usare URI `file://`, ma deve comunque controllare i confini delle directory configurate dopo aver risolto symlink e segmenti relativi.

`resources/list` restituisce le resource attualmente visibili al chiamante. Ordina per una chiave stabile come l'URI. Un ordine deterministico evita cache miss rumorosi, istantanee che cambiano e UI dell'host che saltano tra un refresh e l'altro.

```json
{
  "resultType": "complete",
  "resources": [
    {
      "uri": "notes://note-1",
      "name": "Architecture decision",
      "description": "Why the service uses a stateless boundary",
      "mimeType": "text/markdown"
    }
  ],
  "ttlMs": 300000,
  "cacheScope": "public",
  "_meta": {
    "io.modelcontextprotocol/serverInfo": {
      "name": "notes-server",
      "version": "2.0.0"
    }
  }
}
```

`resources/read` restituisce uno o più elementi di contenuto. Un URI sconosciuto non è una lettura vuota riuscita. L'attuale specifica delle Resource assegna gli URI di resource non validi o sconosciuti ai parametri non validi di JSON-RPC, codice `-32602`.

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "error": {
    "code": -32602,
    "message": "Unknown or invalid resource URI",
    "data": {
      "uri": "notes://missing"
    }
  }
}
```

Questa distinzione permette a un client di separare l'assenza da un documento vuoto valido. Evita inoltre un fallback accidentale a una ricerca più ampia.

### Template di resource

Un template di resource descrive una famiglia di URI parametrizzati. Usalo quando elencare ogni elemento concreto sarebbe costoso o illimitato. Per esempio, `notes://projects/{project}/decisions/{decision}` dice a un client come formare un indirizzo valido senza restituire ogni decisione.

Un template non indebolisce la validazione. Analizza le variabili, applica l'autorizzazione, imponi limiti di lunghezza e di caratteri e costruisci le query di storage con parametri tipizzati. Non concatenare mai una coda arbitraria di URI in un percorso del filesystem o in un'istruzione di database.

### Il contenuto non è un'istruzione attendibile

Il testo di una resource può contenere prompt injection, segreti, comandi fuorvianti o markup malformato. L'host dovrebbe preservare la provenienza e trattare il contenuto delle resource come dati. Il server dovrebbe limitare la dimensione del contenuto, restituire un tipo MIME accurato, oscurare i campi a cui il chiamante non può accedere ed evitare di restituire record non correlati.

## I prompt sono template controllati dall'utente

I prompt MCP sono pensati per la selezione esplicita da parte dell'utente. Un host può renderli come slash command, voci di menu o pulsanti di workflow. Il protocollo non richiede una UI particolare.

`prompts/list` dovrebbe essere deterministico a parità di autorizzazione della richiesta. Ogni prompt ha bisogno di un nome stabile, di una descrizione utile e di dichiarazioni di argomenti che permettano all'host di raccogliere input prima di `prompts/get`.

```json
{
  "resultType": "complete",
  "prompts": [
    {
      "name": "review_note",
      "title": "Review a note",
      "description": "Review one note for a named concern",
      "arguments": [
        {
          "name": "uri",
          "description": "The note resource URI",
          "required": true
        }
      ]
    }
  ],
  "ttlMs": 600000,
  "cacheScope": "public"
}
```

`prompts/get` risolve gli argomenti in messaggi. Non sostituisce le istruzioni di sistema dell'host. L'host decide come i messaggi restituiti entrano nel contesto del modello e mantiene la propria policy attendibile a priorità più alta.

Valida gli argomenti del prompt al confine del server. L'URI di un prompt deve superare lo stesso controllo di autorizzazione di una lettura diretta della resource. Non fare di un prompt un canale laterale che aggira l'accesso alle resource.

## I suggerimenti di cache fanno parte della correttezza

`ttlMs` dice a un client per quanto tempo un risultato può essere riutilizzato. `cacheScope` descrive chi può condividere quel valore in cache.

| Scope | Significato | Uso tipico |
|---|---|---|
| `public` | Può essere riutilizzato tra utenti quando l'autorizzazione lo permette | Catalogo pubblico di prompt |
| `private` | Legato al contesto dell'utente o delle credenziali che ha fatto la richiesta | Contenuto di note di proprietà dell'utente |

Scegli un TTL in base alla velocità di cambiamento dei dati e al danno di un dato obsoleto. Cinque minuti possono andare bene per un catalogo pubblico di prompt. La lettura di una nota privata può usare un minuto.

MCP definisce solo `public` e `private` come valori di `cacheScope`. Per un risultato che contiene segreti o che cambia rapidamente, restituisci `cacheScope: "private"` con `ttlMs: 0`, poi applica qualsiasi regola no-store più severa nella policy di cache dell'host. `no-store` in sé non è un valore di `cacheScope` MCP.

I suggerimenti di cache non sostituiscono mai l'autorizzazione. Una chiave di cache deve includere ogni dimensione della richiesta che cambia la visibilità, inclusi tenant, utente, scope, locale e cursore di paginazione. Se una cache condivisa non può esprimere queste dimensioni in sicurezza, usa `private` con TTL zero e una policy no-store a livello di host.

## Le sottoscrizioni usano uno stream di risposta aperto dal client

Il pattern moderno di sottoscrizione sostituisce la vecchia RPC `resources/subscribe` e il vecchio endpoint HTTP GET per gli eventi.

Il client invia `subscriptions/listen` come normale richiesta JSON-RPC. Su Streamable HTTP è una POST la cui risposta resta aperta come stream SSE. L'oggetto `notifications` è una allowlist. Un server non deve consegnare tipi di notifica che non sono stati richiesti.

```json
{
  "jsonrpc": "2.0",
  "id": 17,
  "method": "subscriptions/listen",
  "params": {
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {},
      "io.modelcontextprotocol/clientInfo": {
        "name": "course-client",
        "version": "1.0.0"
      }
    },
    "notifications": {
      "resourcesListChanged": true,
      "promptsListChanged": true,
      "resourceSubscriptions": [
        "notes://note-1"
      ]
    }
  }
}
```

L'ID della richiesta è l'ID di sottoscrizione. Prima di qualsiasi evento richiesto, il server invia `notifications/subscriptions/acknowledged`. Il suo filtro contiene solo il sottoinsieme che il server ha accettato.

```json
{
  "jsonrpc": "2.0",
  "method": "notifications/subscriptions/acknowledged",
  "params": {
    "_meta": {
      "io.modelcontextprotocol/subscriptionId": 17
    },
    "notifications": {
      "resourcesListChanged": true,
      "resourceSubscriptions": [
        "notes://note-1"
      ]
    }
  }
}
```

Ogni evento successivo su quello stream porta gli stessi metadati.

```json
{
  "jsonrpc": "2.0",
  "method": "notifications/resources/updated",
  "params": {
    "_meta": {
      "io.modelcontextprotocol/subscriptionId": 17
    },
    "uri": "notes://note-1"
  }
}
```

La notifica dice che la resource è cambiata. Il client la rilegge tramite `resources/read`, soggetto all'autorizzazione corrente. Non presume che l'evento contenga il nuovo documento.

Più sottoscrizioni possono condividere un solo canale stdio. L'ID di sottoscrizione permette al client di demultiplexarle. Su HTTP, chiudere lo stream di risposta annulla la sottoscrizione. Un server che chiude lo stream in modo ordinato restituisce una risposta finale `resultType: "complete"` correlata alla richiesta originale.

Non usare uno stream di sottoscrizione come sessione di protocollo. Una lettura successiva è ancora una richiesta completa che può raggiungere qualsiasi istanza di server sana.

```figure
t3-primitive-sort
```

## Laboratorio interattivo

Usa la figura per classificare cinque capacità di un project tracker: dettagli di una issue, creazione di una issue, template di revisione dello sprint, policy di progetto e chiusura di una issue. Poi decidi quali liste possono essere messe in cache pubblicamente, quali letture devono restare private e quali resource meritano notifiche di aggiornamento.

Per ogni classificazione, nomina chi sceglie. Se è il modello a eseguire un'azione, usa un tool. Se è un host a leggere contenuto indirizzato da URI, usa una resource. Se è l'utente ad avviare un workflow di messaggi preparato, usa un prompt.

## Laboratorio pratico

Esegui il simulatore dalla radice del repository:

```bash
cd phases/13-tools-and-protocols/10-mcp-resources-and-prompts/code
python3 main.py
npx tsx main.ts
python3 -m unittest discover tests -v
```

Ispeziona la trascrizione in quest'ordine:

1. Conferma che `server/discover` pubblicizzi la revisione corrente e entrambe le capacità.
2. Conferma che entrambi i risultati delle liste siano ordinati e usino `resultType: "complete"`.
3. Conferma che i risultati di lista e di lettura portino suggerimenti di cache intenzionali.
4. Cambia l'URI di lettura in `notes://missing` e osserva `-32602`.
5. Conferma che l'acknowledgment della sottoscrizione preceda l'evento della resource.
6. Conferma che l'evento e la chiusura ordinata portino entrambi l'ID di sottoscrizione `5`.

Il modello Python non apre una vera connessione HTTP. Rappresenta i messaggi che un SDK deve collocare sullo stream di risposta legato alla richiesta. In produzione usa un SDK ufficiale per framing e trasporto.

## Artefatto prodotto

`outputs/skill-primitive-splitter.md` è una design review riutilizzabile per la scelta delle primitive MCP. Ora controlla discovery deterministica, cache scope, comportamento con URI non valido e filtri di sottoscrizione moderni.

La lezione include anche `assets/primitive-split.svg`, una versione statica del confine tra primitive e sottoscrizioni per lo studio offline.

## Verificalo

```bash
cd phases/13-tools-and-protocols/10-mcp-resources-and-prompts/code
python3 main.py
npx tsx main.ts
python3 -m unittest discover tests -v
```

Risultato atteso: il programma principale stampa una trascrizione JSON e il comando di test riporta almeno dodici test superati.

## Collegamento al progetto finale

Usa questo contratto quando il server del tuo progetto finale espone conoscenza indirizzabile accanto alle azioni. Includi un'istantanea deterministica del catalogo, una lettura di resource autorizzata, una risoluzione di prompt, un caso di URI non valido e una trascrizione di sottoscrizione.

Le tue evidenze dovrebbero mostrare che nessuna lista dipende dalla cronologia della connessione e che un evento di sottoscrizione non concede mai accesso alla resource sottostante.

## Esercizi

1. Aggiungi un template di resource `notes://projects/{project}/notes/{id}` e valida entrambe le variabili.
2. Aggiungi la paginazione a `resources/list` preservando l'ordine deterministico.
3. Cambia una resource in `cacheScope: "private"` con `ttlMs: 0`, aggiungi una policy no-store a livello di host e spiega la minaccia che giustifica entrambi i controlli.
4. Aggiungi una sottoscrizione alle modifiche della lista dei prompt e dimostra che non viene inviato alcun evento quando il filtro omette `promptsListChanged`.
5. Crea due sottoscrizioni simultanee e dimostra che ogni evento porta l'ID di richiesta corretto.
6. Aggiungi un soggetto di autorizzazione all'handler di lettura e dimostra che una voce di cache non può attraversare soggetti diversi.

## Termini chiave

- **Resource:** contenuto indirizzato da URI esposto da un server MCP.
- **Prompt:** un template di messaggio controllato dall'utente, esposto da un server MCP.
- **Lista deterministica:** un risultato di discovery con appartenenza e ordinamento stabili a parità di input della richiesta.
- **`ttlMs`:** durata di freschezza della cache in millisecondi.
- **`cacheScope`:** il confine di condivisione di un risultato in cache.
- **`subscriptions/listen`:** una richiesta di lunga durata il cui stream di risposta consegna notifiche filtrate in modo esplicito.
- **ID di sottoscrizione:** l'ID della richiesta listen originale, ripetuto nei metadati della notifica.
- **Parametri non validi:** errore JSON-RPC `-32602`, usato per un URI di resource non valido o sconosciuto.
- **Versione di protocollo non supportata:** errore JSON-RPC `-32022`, che include le revisioni `supported` e `requested`.
- **`server/discover`:** metodo server obbligatorio che restituisce revisioni supportate, capacità, identità e suggerimenti di cache facoltativi.

## Letture consigliate

- [MCP 2026-07-28 Resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)
- [MCP 2026-07-28 Prompts](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts)
- [MCP 2026-07-28 Subscriptions](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions)
- [MCP 2026-07-28 Caching](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/caching)
