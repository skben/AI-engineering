# MCP Apps sul protocollo stateless

> Un risultato interattivo è comunque uno scambio MCP di tool e risorse. Il core 2026-07-28 rende autonomo questo scambio, mentre l'estensione Apps aggiunge la superficie browser in sandbox.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 · 07 (MCP server), Phase 13 · 10 (resources)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Dichiarare MCP Apps tramite `server/discover` e le capability di estensione per richiesta.
- Dichiarare una risorsa `ui://` su un tool prima che il tool venga chiamato.
- Restituire risultati completi di tool e risorse sul wire stateless 2026-07-28.
- Separare il messaggio `ui/initialize` del bridge Apps dall'handshake del core MCP rimosso.
- Applicare validazione dell'origine, sandboxing, CSP e permessi con privilegio minimo.

## Il problema

Un risultato testuale può descrivere una timeline. Non può dare all'utente una timeline che possa filtrare, ispezionare o su cui possa agire.

MCP Apps risolve il problema della presentazione con un'estensione opzionale. La definizione di un tool punta a una risorsa `ui://`. L'host può recuperare e rivedere quella risorsa prima che il tool venga eseguito, renderizzarla in un iframe in sandbox e mediare tutte le azioni dell'app attraverso un bridge JSON-RPC.

Il protocollo core è cambiato nella versione 2026-07-28. Non avvolgere un'App nel vecchio ciclo di vita della connessione:

- Non esistono né la richiesta core `initialize` né la notifica `notifications/initialized`.
- Non esiste l'header `Mcp-Session-Id`.
- Ogni richiesta porta versione del protocollo e capability del client in `params._meta`.
- Un server implementa `server/discover`, così i client possono ispezionare versioni, capability del core ed estensioni.
- Ogni risultato di successo ha un discriminatore `resultType`.
- Streamable HTTP usa una POST per richiesta. Gli entrypoint moderni GET e DELETE restituiscono 405.

Il bridge Apps ha ancora un metodo chiamato `ui/initialize`. Appartiene al dialetto postMessage dell'iframe. Non ricrea una sessione MCP core.

## Il concetto

### Due protocolli, una funzionalità

Tieni espliciti i livelli:

1. Il core MCP trasporta `server/discover`, `tools/list`, `tools/call`, `resources/list` e `resources/read`.
2. L'estensione MCP Apps dichiara la UI e definisce il bridge da iframe a host.
3. Le regole della sandbox del browser limitano ciò che la UI può raggiungere.

L'identificatore dell'estensione è `io.modelcontextprotocol/ui`. Entrambi i peer la adottano. Un client invia il supporto all'estensione dentro l'oggetto delle capability a ogni richiesta:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "server/discover",
  "params": {
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {
        "extensions": {
          "io.modelcontextprotocol/ui": {}
        }
      },
      "io.modelcontextprotocol/clientInfo": {
        "name": "timeline-host",
        "version": "1.0.0"
      }
    }
  }
}
```

`clientInfo` è consigliato per la diagnostica. È un dato autodichiarato, non un'identità di autorizzazione.

### Scoprire prima di renderizzare

Il risultato di discovery del server dichiara l'estensione:

```json
{
  "resultType": "complete",
  "supportedVersions": ["2026-07-28"],
  "capabilities": {
    "tools": {},
    "resources": {},
    "extensions": {
      "io.modelcontextprotocol/ui": {}
    }
  },
  "ttlMs": 300000,
  "cacheScope": "public",
  "_meta": {
    "io.modelcontextprotocol/serverInfo": {
      "name": "timeline-app-server",
      "version": "2.0.0"
    }
  }
}
```

Il server deve supportare la discovery. Un client non è obbligato a chiamarla prima di ogni azione, perché ogni azione porta le proprie capability.

### Dichiarare la UI nella definizione del tool

Il contratto Apps moderno lega una UI al tool in `tools/list`:

```json
{
  "name": "notes_timeline",
  "description": "Render a timeline of notes.",
  "inputSchema": {
    "type": "object",
    "properties": {}
  },
  "_meta": {
    "ui": {
      "resourceUri": "ui://notes/timeline.html"
    }
  }
}
```

Sono metadati volutamente precedenti alla chiamata. L'host può precaricare, mettere in cache e sottoporre a revisione di sicurezza l'HTML prima che un risultato chieda di mostrarlo. Il codice di compatibilità può accettare le vecchie chiavi di metadati piatte, ma i nuovi server dovrebbero emettere la forma annidata `_meta.ui.resourceUri`.

`tools/list` è cacheable nel core attuale. Includi un ordinamento deterministico, `ttlMs` e `cacheScope`. Usa `private` quando i tool visibili variano per utente o token.

### Restituire i dati, poi lasciare che l'host leghi la vista

La chiamata al tool restituisce contenuto ordinario più dati strutturati:

```json
{
  "resultType": "complete",
  "content": [
    {"type": "text", "text": "Timeline ready."}
  ],
  "structuredContent": {
    "notes": [
      {"id": "note-1", "title": "Discover", "created": "2026-07-28"}
    ]
  },
  "isError": false
}
```

L'host sa già quale vista appartiene al tool. Evita di inventare un nuovo blocco di contenuto solo per ripetere l'URI.

### Servire l'app come risorsa

Il server dichiara `resources` nella discovery, quindi implementa anche l'operazione obbligatoria `resources/list`. La sua voce di elenco deterministica include l'URI canonico, un nome stabile, la descrizione e il tipo MIME. Il risultato dell'elenco include `resultType`, i metadati di identità del server, `ttlMs` e `cacheScope`, proprio come l'elenco deterministico dei tool.

L'host invia `resources/read`. Su Streamable HTTP, la richiesta ha:

```text
POST /mcp
MCP-Protocol-Version: 2026-07-28
Mcp-Method: resources/read
Mcp-Name: ui://notes/timeline.html
```

I valori degli header e il corpo JSON-RPC devono coincidere. Una discrepanza è l'errore di protocollo `-32020`.

Il risultato contiene la risorsa HTML e i suggerimenti di cache:

```json
{
  "resultType": "complete",
  "contents": [
    {
      "uri": "ui://notes/timeline.html",
      "mimeType": "text/html;profile=mcp-app",
      "text": "<!doctype html>...",
      "_meta": {
        "ui": {
          "csp": {
            "connectDomains": [],
            "resourceDomains": [],
            "frameDomains": [],
            "baseUriDomains": []
          },
          "permissions": {}
        }
      }
    }
  ],
  "ttlMs": 60000,
  "cacheScope": "public"
}
```

### Mettere in cache le risorse UI come contenuto eseguibile

Una risorsa App non è intercambiabile con la prosa ordinaria. La sua voce di cache può eseguire codice del bridge, renderizzare dati del tool e richiedere azioni mediate dall'host. Usa come chiave l'URI `ui://` canonico, l'identità e la versione del server ammesso, il digest del contenuto della risorsa e il contesto di autorizzazione quando `cacheScope` è private. Non riutilizzare mai una risorsa App privata tra principal diversi, perché l'HTML o i suoi metadati di policy possono differire anche a parità di URI.

Invalida la voce quando scade il suo `ttlMs`, cambia il binding `_meta.ui.resourceUri` del tool, cambia la versione del server o il pin del descrittore ammesso, oppure una sottoscrizione confermata ai cambiamenti della risorsa nomina quell'URI. Recupera di nuovo e riapplica la revisione di CSP e permessi prima di rimontare. Un iframe obsoleto non deve mantenere permessi più ampi solo perché una nuova versione della risorsa non è ancora stata caricata.

### Rifiutare l'ambiguità del wire prima della policy delle funzionalità

La validazione ha un ordine deliberato. Prima valida la forma JSON-RPC e richiedi metadati di protocollo di tipo stringa più una mappa di capability del client di tipo object. Poi confronta gli header di instradamento con il corpo. Solo allora decidi se la versione di protocollo corrispondente è supportata. Questo ordine impedisce che un proxy e un server interpretino richieste diverse.

| Condizione | HTTP | Errore JSON-RPC |
|-----------|------|----------------|
| Header e corpo non concordano su versione, metodo o nome | 400 | `-32020` |
| Header e corpo concordano su una versione non supportata | 400 | `-32022`, con `data` esattamente `{"supported":["2026-07-28"],"requested":"<actual>"}` |
| `resources/read` non ha la capability di estensione Apps | 400 | `-32021`, con `data.requiredCapabilities.extensions.io.modelcontextprotocol/ui` |
| Il metodo è sconosciuto | 404 | `-32601` |

Una notifica JSON-RPC non ha `id`, quindi il server non emette mai una risposta JSON-RPC per essa. Una notifica HTTP accettata restituisce 202 con un corpo vuoto. Un errore può cambiare lo stato HTTP, ma non può comunque creare un corpo di errore JSON-RPC per una notifica.

### La sandbox è un confine, non un verdetto di fiducia

Un host controlla l'iframe. L'App non può leggere direttamente i cookie dell'host, il local storage o il DOM della pagina. Tutto il lavoro privilegiato deve attraversare il bridge.

Usa questi valori predefiniti:

- Lascia vuote tutte le liste di domini CSP, poi aggiungi solo le origini di cui l'App ha bisogno. Usa `connectDomains` per fetch, XHR e WebSocket; usa `resourceDomains` per script, stili, immagini e font.
- Includi codice e dati nel bundle quando è pratico.
- Non richiedere permessi di fotocamera, microfono o posizione, a meno che una funzionalità visibile non ne abbia bisogno.
- Fissa `postMessage` all'origine esatta del peer e rifiuta gli eventi di ogni altra origine.
- Tratta argomenti del tool, risultati del tool, testo delle risorse e messaggi del bridge come input non attendibile.
- Tieni il consenso dell'utente nell'host. L'iframe non può approvare da solo una propria azione rilevante.

Non copiare in ogni host un attributo `sandbox` fisso preso da un tutorial. L'host deve scegliere i flag in base al modello di origine dell'App e al proprio progetto di isolamento.

Un dominio consentito è comunque un percorso di esfiltrazione. `connectDomains: ["https://api.example.com"]` significa che qualsiasi script eseguito dentro l'App può inviare lì i dati permessi. La corrispondenza esatta dell'origine evita confusione sulla destinazione, ma non decide se il payload sia appropriato. Tieni vuoto per impostazione predefinita l'accesso di connessione, evita di mettere bearer token nell'iframe, fai passare dall'host operazioni ristrette quando è pratico, limita le dimensioni di risposte e richieste e verifica quale azione dell'utente ha causato ogni richiesta in uscita. Tratta `resourceDomains` separatamente da `connectDomains`: il permesso di caricare un font o uno script non dovrebbe concedere un upload arbitrario di dati.

### Il bridge Apps ha un proprio ciclo di vita

Il bridge Apps è un dialetto JSON-RPC su `postMessage`. Può scambiare `ui/initialize` e notifiche `ui/*` e può fare da proxy a metodi dall'aspetto core come `tools/call`.

La View invia `ui/initialize` con `appInfo` e un oggetto `appCapabilities`. L'host restituisce le proprie capability e il contesto dell'host. Solo dopo quella risposta la View invia `ui/notifications/initialized`. L'host deve attendere questa notifica Apps prima di inviare messaggi alla View.

Quell'handshake locale crea un bridge tra un iframe e un frame host. Non negozia la versione del protocollo MCP, non crea stato sul server e non conia una sessione di trasporto. Nota il prefisso esatto: la `notifications/initialized` del core è stata rimossa, mentre la `ui/notifications/initialized` di Apps resta. Una richiesta core generata da una chiamata di tool passata attraverso il bridge è una nuova richiesta autonoma, con un nuovo id JSON-RPC e metadati di richiesta completi.

### Contesto dell'host, azioni e revoca

L'host resta l'autorità dopo l'inizializzazione del bridge. Una View può richiedere un'azione di tool, una navigazione, l'uso degli appunti o un altro effetto privilegiato solo tramite una capability che l'host ha dichiarato. L'host valida la richiesta tipizzata, l'utente corrente, il bersaglio e gli argomenti, applica la policy di approvazione e può rifiutarla. Il clic su un pulsante e un messaggio valido del bridge esprimono un'intenzione; nessuno dei due concede autorità.

Tratta tema, dimensione e accessibilità come contesto dell'host che cambia, non come input di rendering una tantum:

- Applica i token di colore e tipografia forniti dall'host, poi reagisci quando cambia il tema o la preferenza di contrasto.
- Lascia che la View indichi le dimensioni desiderate, ma lascia che sia l'host a limitarle e ad applicarle all'iframe, in modo che il contenuto non possa uscire dal proprio layout né creare overlay ingannevoli.
- Mantieni dentro l'iframe ordine della tastiera, focus visibile, nomi accessibili, stato per screen reader, contrasto sufficiente, zoom e comportamento a movimento ridotto.
- Ripeti i test del trasferimento del focus tra i controlli dell'host e quelli della View dopo ridimensionamento e nuovo rendering.

Le capability possono essere revocate mentre l'App è aperta, perché l'utente cambia account, la policy cambia, un server viene messo in quarantena o l'host restringe il consenso. Verifica capability e autorizzazione al momento dell'azione, non solo durante `ui/initialize`. In caso di revoca, rifiuta le chiamate privilegiate in sospeso, interrompi l'attività di rete che non rientra più nella policy, cancella lo stato renderizzato sensibile e rimonta la UI o ripiega sul testo quando la risorsa UI stessa non è più ammessa. Una View deve gestire il rifiuto come un risultato normale, non riprovare finché l'host non cede.

### Il fallback fa parte del contratto

Un server consapevole di Apps può comunque servire host che non dichiarano l'estensione UI:

- Restituire lo stesso tool senza `_meta.ui` in `tools/list`.
- Mantenere un risultato testuale utile per `tools/call`.
- Rifiutare `resources/read` per la UI con un errore di capability mancante.
- Non presumere mai che esista un iframe per decidere se il tool è terminato.

```figure
t3-ui-sandbox
```

## Costruiscilo

`code/main.py` costruisce un piccolo modello di protocollo in-process senza SDK. Valida l'envelope di richiesta attuale e i valori di instradamento di Streamable HTTP, dichiara Apps tramite `server/discover`, elenca tool e risorse, esegue il tool e serve una risorsa HTML autonoma.

Il modello riceve corpi già analizzati e header di instradamento. Non è un adattatore HTTP completo e non analizza `Content-Type` né `Accept`. Usa la lezione 09 per l'adattatore Streamable HTTP completo, che richiede `Content-Type: application/json` e un valore `Accept` contenente sia `application/json` sia `text/event-stream`.

Eseguilo:

```bash
cd phases/13-tools-and-protocols/14-mcp-apps
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

Controlla cinque cose nell'output:

1. Ogni chiamata è indipendente.
2. Ogni richiesta ha le capability in `_meta`.
3. `resources/list` restituisce un descrittore stabile prima di qualsiasi lettura di risorsa.
4. Ogni risultato ha `resultType` e i metadati di identità del server.
5. Non compare alcun identificatore di sessione core.

## Usalo

Parti da `server/discover`. Conferma che `io.modelcontextprotocol/ui` compaia nella mappa delle estensioni del server. Poi chiama `tools/list` due volte, una con la capability Apps e una senza. La prima risposta dichiara la risorsa. La seconda resta un tool solo testuale ma utilizzabile.

Leggi `ui://notes/timeline.html`. Cerca nell'HTML `hostOrigin` e la guardia su `event.origin`. Queste due righe sono la prova visibile minima che il bridge non usa un target wildcard.

## Mettilo in produzione

Questa lezione fornisce `outputs/skill-mcp-apps-spec.md`. Usalo per rivedere un contratto App prima di scrivere codice di framework. Obbliga l'autore a dichiarare l'envelope core attuale, la negoziazione dell'estensione, il fallback, la risorsa UI, la policy di cache, CSP, permessi, metodi del bridge e confine del consenso.

## Esercizi

1. Cambia la capability del client in una mappa di estensioni vuota. Conferma che `tools/list` mantiene il tool ma rimuove il binding della UI.
2. Invia `Mcp-Name: ui://notes/other.html` con un corpo che legge la timeline. Conferma l'errore `-32020`.
3. Cambia la risorsa in `cacheScope: private`. Descrivi la condizione specifica dell'utente che la giustifica.
4. Sposta lo script su `https://static.example.com/app.js`. Aggiungi quell'origine a `resourceDomains` e spiega il nuovo rischio di supply chain.
5. Aggiungi un tool `notes_open` e fai passare dall'host il clic sul pulsante. Tieni l'approvazione dell'utente nell'host.

## Termini chiave

| Termine | Significato |
|------|---------|
| MCP Apps | Estensione opzionale per HTML interattivo renderizzato da un host MCP |
| `io.modelcontextprotocol/ui` | Identificatore dell'estensione dichiarato da entrambi i peer |
| `ui://` | Schema di risorsa per il template UI di un'App |
| `text/html;profile=mcp-app` | Tipo MIME dell'HTML di un'App MCP |
| `server/discover` | RPC attuale per la discovery di protocollo e capability |
| `resources/list` | Metodo obbligatorio di elenco delle risorse quando il server dichiara resources |
| `resultType` | Discriminatore obbligatorio per i risultati di successo moderni |
| `ui/initialize` | Prima richiesta del bridge Apps, distinta dall'inizializzazione core rimossa |
| `ui/notifications/initialized` | Notifica di prontezza della View Apps, inviata dopo la risposta dell'host |
| CSP | Policy del browser che limita script, stili, immagini e origini di rete |
| Fallback testuale | Comportamento del tool mantenuto per un host senza supporto Apps |

## Letture consigliate

- [MCP 2026-07-28 base protocol](https://modelcontextprotocol.io/specification/2026-07-28/basic)
- [MCP Apps overview](https://modelcontextprotocol.io/extensions/apps/overview)
- [MCP Apps build guide](https://modelcontextprotocol.io/extensions/apps/build)
- [Official extension support matrix](https://modelcontextprotocol.io/extensions/client-matrix)
