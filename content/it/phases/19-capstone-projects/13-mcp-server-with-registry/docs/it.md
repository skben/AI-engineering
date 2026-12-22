# Capstone 13: server MCP stateless con registry e governance

> L'MCP in produzione non è un singolo processo server. È una catena di contratti: metadati pubblicabili, discovery dal vivo, una busta di richiesta stateless, autorizzazione, policy, audit ed evidenze di deployment.

**Type:** Capstone
**Languages:** Python and TypeScript reference models; any production language
**Prerequisites:** Phase 11, Phase 13, Phase 14, Phase 17, and Phase 18
**Approfondimenti MCP richiesti:** [Lezione 28: Contratti degli strumenti](../../../13-tools-and-protocols/28-mcp-tool-contracts-and-content/docs/en.md), [Lezione 29: Affidabilità](../../../13-tools-and-protocols/29-mcp-reliability-cancellation-and-flow-control/docs/en.md), [Lezione 30: Supply chain del registry](../../../13-tools-and-protocols/30-mcp-registry-supply-chain-and-drift/docs/en.md) e [Lezione 31: Operazioni di conformance](../../../13-tools-and-protocols/31-mcp-conformance-versioning-and-operations/docs/en.md)
**Versione del protocollo:** MCP `2026-07-28`
**Time:** ~25 hours

## Obiettivi di apprendimento

- Implementare la busta stateless di richiesta e di risultato di MCP.
- Tenere separati i metadati del Registry dalla discovery live del protocollo.
- Costruire una discovery degli strumenti deterministica e consapevole della cache.
- Imporre issuer, audience, scope e policy di approvazione a ogni chiamata a uno strumento.
- Distribuire Streamable HTTP senza session affinity.
- Dimostrare il comportamento ai confini di wire, autorizzazione, policy, registry e audit.

## Percorso MCP preliminare richiesto

Completa in ordine le quattro lezioni collegate della Phase 13 prima di considerare questo capstone pronto per la produzione:

1. La [Lezione 28](../../../13-tools-and-protocols/28-mcp-tool-contracts-and-content/docs/en.md) definisce i contratti di strumento, schema, contenuto, paginazione, completamento, routing ed errore che questo server deve esporre.
2. La [Lezione 29](../../../13-tools-and-protocols/29-mcp-reliability-cancellation-and-flow-control/docs/en.md) definisce race di cancellazione, deadline, idempotenza, backpressure, retry e comportamento di riconnessione.
3. La [Lezione 30](../../../13-tools-and-protocols/30-mcp-registry-supply-chain-and-drift/docs/en.md) definisce namespace, provenienza, admission pin, stato del Registry, drift, ledger ed evidenze di rollback.
4. La [Lezione 31](../../../13-tools-and-protocols/31-mcp-conformance-versioning-and-operations/docs/en.md) definisce trascrizioni golden e negative, ere di versione rigorose, controlli differenziali tra SDK, prova del proxy, redazione, health e gating del rilascio.

Il capstone integra questi artefatti. Non li sostituisce con un unico test SDK sul percorso felice.

## Il problema

Una piattaforma interna ha bisogno di strumenti di dati in sola lettura e di un piccolo insieme di strumenti che cambiano lo stato. Gli sviluppatori devono poter scoprire il server, capire come connettersi, ispezionarne le capacità live e chiamare solo le operazioni che sono autorizzati a usare.

La parte difficile non è registrare una funzione. La parte difficile è tenere allineate sei verità diverse:

1. `server.json` dice dove il server può essere installato o raggiunto.
2. `server/discover` dice che cosa il processo live supporta adesso.
3. Ogni richiesta dice quale revisione del protocollo e quali capacità del client usa.
4. L'autorizzazione lega un chiamante all'issuer, alla risorsa e agli scope corretti.
5. La policy decide se questa specifica azione può essere eseguita.
6. L'evidenza di audit registra che cosa ha attraversato il confine senza far trapelare segreti o payload sensibili.

Se una sola di queste deriva, la piattaforma può elencare un server che non si può raggiungere, instradare un client incompatibile, accettare un token emesso per un'altra risorsa o esporre un'azione distruttiva senza la revisione prevista.

## I due livelli di discovery

Il Registry e il server MCP live rispondono a domande diverse.

| Livello | Contratto | Domanda a cui risponde |
|---|---|---|
| Pubblicazione | `server.json` e API del Registry | Che cos'è questo server, dove si trova il suo pacchetto o endpoint remoto e come si configura? |
| Runtime | `server/discover` | Quali versioni del protocollo, capacità, estensioni e identità del server supporta questo processo? |

Il Registry ufficiale usa uno schema `server.json` versionato. Una voce remota può indicare un URL Streamable HTTP:

```json
{
  "$schema": "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json",
  "name": "com.example/internal-readonly",
  "title": "Internal Read-Only Tools",
  "description": "Read-only incident and data lookup tools.",
  "version": "1.0.0",
  "remotes": [
    {
      "type": "streamable-http",
      "url": "https://mcp.internal.example.com/readonly"
    }
  ]
}
```

La versione dello schema del Registry e la revisione del protocollo MCP sono indipendenti. Non riscrivere una data per farla coincidere con l'altra. Valida ogni documento rispetto al suo contratto.

La validità dello schema non dimostra la proprietà del namespace. Un publisher verificato per `example.com` usa il namespace in DNS inverso `com.example/*` o uno dei suoi namespace figli. Il flusso di autenticazione del Registry dimostra quella proprietà. Mantenere le etichette del dominio nel loro ordine ordinario indica un namespace diverso.

La funzione `validate_registry_document` del modello stdlib è volutamente un validatore parziale del profilo remoto. Controlla i campi richiesti ufficiali `name`, `description` e `version`; il campo facoltativo `title`; i vincoli pubblicati su nome e lunghezza; la forma della versione concreta; e la forma dell'URL HTTP(S) di ogni remote `streamable-http` o `sse`. In più richiede una lista `remotes` non vuota, perché questo capstone sonda sempre un remote dal vivo. `validate_publisher_namespace` controlla separatamente il nome rispetto al dominio del publisher verificato, mentre `validate_runtime_alignment` confronta nome e versione della pubblicazione con il `serverInfo` live. Lo schema ufficiale supporta anche record con solo pacchetti e altri campi remote. Prima della pubblicazione, valida l'intero documento con il JSON Schema ufficiale fissato o con `mcp-publisher`; non presentare questo sottoinsieme senza dipendenze come validazione completa dello schema.

Il server deve implementare `server/discover`; un client può chiamarlo prima degli altri metodi. Questo client del capstone lo fa dopo aver risolto l'endpoint e riceve la revisione corrente del protocollo e le capacità live:

```json
{
  "resultType": "complete",
  "supportedVersions": ["2026-07-28"],
  "capabilities": {
    "tools": {
      "listChanged": false
    }
  },
  "_meta": {
    "io.modelcontextprotocol/serverInfo": {
      "name": "com.example/internal-readonly",
      "version": "1.0.0"
    }
  },
  "ttlMs": 3600000,
  "cacheScope": "public"
}
```

Un catalogo privato può indicizzare dati aggiuntivi su proprietà, revisione o ciclo di vita, ma non deve inventarli come campi del wire MCP o campi radice di `server.json`. Conserva la policy organizzativa accanto al record pubblicato. Quando servono metadati personalizzati pubblici, usa l'estensione `_meta.io.modelcontextprotocol.registry/publisher-provided` del Registry e resta entro il suo limite di 4 KB.

## Il core MCP stateless

La revisione MCP `2026-07-28` elimina le sessioni di protocollo e l'handshake `initialize` / `notifications/initialized`. Elimina anche `Mcp-Session-Id`.

Ogni richiesta porta il contesto del protocollo in `params._meta`:

```json
{
  "io.modelcontextprotocol/protocolVersion": "2026-07-28",
  "io.modelcontextprotocol/clientCapabilities": {},
  "io.modelcontextprotocol/clientInfo": {
    "name": "internal-platform-client",
    "version": "1.0.0"
  }
}
```

La versione e le capacità sono fatti della richiesta, non della connessione. Un load balancer può inviare richieste consecutive a repliche sane diverse, perché ciascuna replica può validare la richiesta dal messaggio stesso.

I risultati ordinari includono `resultType: "complete"`. I server dovrebbero inserire la propria identità in `_meta.io.modelcontextprotocol/serverInfo` in ogni risultato. Una versione di protocollo mancante o non stringa è un parametro non valido `-32602`. L'errore `-32022` vale solo per una stringa fornita ma non supportata, con esattamente `{"supported": ["2026-07-28"], "requested": "..."}` come dati.

### Discovery con cache

`tools/list` deve essere deterministico per lo stesso insieme effettivo di strumenti. Il risultato include:

- `ttlMs`, un suggerimento di freschezza per il client;
- `cacheScope`, che vale `public` oppure `private`;
- un ordine stabile degli strumenti, così elenchi identici possono riusare le prompt cache;
- `resultType: "complete"` e i metadati di identità del server.

L'autorizzazione per utente dovrebbe di norma produrre `cacheScope: "private"`. Non mettere la visibilità degli strumenti specifica per utente dietro una cache pubblica condivisa.

## Streamable HTTP

Un server di rete espone un unico endpoint MCP che accetta POST. Ogni richiesta o notifica JSON-RPC ha il proprio POST.

Per una richiesta, il server restituisce un singolo oggetto JSON oppure uno stream SSE limitato a quella richiesta. Una richiesta `subscriptions/listen` di lunga durata trasporta le notifiche di cambiamento a cui ci si è iscritti. Nel trasporto attuale non esistono stream GET autonomi, DELETE di sessione, header di sessione né ripresa con `Last-Event-ID`.

Ogni richiesta include:

- `MCP-Protocol-Version`, che corrisponde ai metadati del body;
- `Mcp-Method`, che corrisponde al metodo JSON-RPC;
- `Mcp-Name` per `tools/call`, `resources/read` e `prompts/get`;
- `Accept: application/json, text/event-stream`.

Rifiuta gli header speculari non corrispondenti con l'errore `-32020` previsto. Valida `Origin`, associa i server di sviluppo locale al loopback, autentica i client remoti e tratta una risposta SSE limitata alla richiesta e chiusa come una cancellazione.

```mermaid
flowchart LR
  R[Registry API] --> J[server.json]
  J --> C[MCP client]
  C --> D[server/discover]
  C --> L[tools/list]
  C --> G[Authorization and policy gateway]
  G --> RO[Read-only MCP replicas]
  G --> RW[State-changing MCP replicas]
  RO --> A[Audit sink]
  RW --> H[Approval record]
  RW --> A
```

```figure
cf-mcp-gate
```

## Autorizzazione e policy

I metadati di trasporto non sono autorizzazione. Valida l'autorizzazione a ogni chiamata.

Per i server remoti:

1. Scopri i metadati della risorsa protetta.
2. Seleziona l'authorization server per quella risorsa.
3. Preferisci i Client ID Metadata Document per la registrazione del client. Tratta la Dynamic Client Registration come supporto di compatibilità.
4. Invia il resource indicator durante l'autorizzazione.
5. Valida il valore `iss` restituito rispetto all'authorization server registrato per il flusso.
6. Indicizza le credenziali del client per issuer. Non riusare mai i dati di registrazione tra issuer diversi.
7. Valida issuer, audience o risorsa, scadenza e scope del token sul server MCP.
8. Applica una seconda decisione di policy sullo strumento concreto e sui suoi argomenti.

Le annotazioni degli strumenti come `readOnlyHint` e `destructiveHint` aiutano i client a presentare il rischio. Non sono controlli di autorizzazione affidabili.

### L'approvazione è un record, non uno scope magico

Una chiamata che cambia lo stato richiede un record di approvazione legato ad attore, strumento, argomenti normalizzati o digest, ambiente di destinazione, scadenza e policy di uso singolo o ripetuto. Un messaggio in chat da solo non è una prova di approvazione.

Il modello Python calcola l'hash del JSON canonico con chiavi ordinate, poi lega quel digest al subject del token, al nome dello strumento, all'URL del server e alla scadenza. Riproporre il record dopo aver cambiato anche un solo argomento fallisce prima che parta l'handler. L'approvazione è un'evidenza separata, non uno scope aggiunto al token di accesso.

Tieni gli strumenti ad alto rischio su una superficie revisionabile separatamente quando questo riduce in modo concreto il raggio d'azione dei danni. La separazione serve solo se sono separati anche credenziali, policy, identità di deployment e controlli di audit.

## Costruiscilo

### 1. Modella i metadati di pubblicazione

Crea e valida con lo schema `server.json`. Includi un nome stabile dentro il namespace autenticato per il publisher, più versione, descrizione, metadati ufficiali `repository` o `packages` quando applicabili, e un trasporto remote o stdio. Tieni i segreti come input dichiarati di variabili d'ambiente, mai come valori letterali.

### 2. Implementa la discovery live

Implementa `server/discover` prima di qualsiasi RPC di funzionalità. Annuncia le versioni del protocollo supportate, le capacità, le estensioni e l'identità del server. Aggiungi un caso di rifiuto della versione con `-32022`.

### 3. Implementa la busta stateless

Richiedi versione del protocollo e capacità del client in ogni richiesta. Restituisci `resultType` e l'identità del server in ogni risultato. Rimuovi lo stato di inizializzazione, le cache di capacità legate alla connessione e gli identificatori di sessione.

### 4. Costruisci la superficie degli strumenti

Parti con due strumenti in sola lettura e uno che cambia lo stato. Dai a ciascuno un JSON Schema limitato, una descrizione precisa, una forma di risultato deterministica e annotazioni oneste. Aggiungi gli output schema quando i client si affidano a risultati strutturati.

### 5. Aggiungi l'elenco consapevole della cache

Restituisci gli strumenti in ordine stabile con `ttlMs` e `cacheScope`. Esercita separatamente la scadenza della cache e il comportamento della notifica di cambiamento dell'elenco.

### 6. Aggiungi autorizzazione e policy

Valida issuer, audience, scadenza e scope. Esegui una decisione di policy per ogni chiamata a uno strumento. Lega le approvazioni a esatte azioni ad alto rischio. Nega le approvazioni mancanti o scadute prima di eseguire un handler.

### 7. Separa la validazione del registry da quella del runtime

Valida il record statico `server.json`, poi sonda l'endpoint remoto con `server/discover`. Segnala il drift quando il remote pubblicato, l'identità, la versione o le capacità richieste non concordano con il processo live.

### 8. Aggiungi le evidenze di audit

Registra attore, issuer, risorsa, strumento, decisione di policy, identificatore della richiesta, contesto di trace, latenza ed esito. Redigi o riduci a digest gli argomenti e i risultati sensibili prima della persistenza. Tieni l'audit sink fuori dal contesto visibile al modello.

### 9. Esercita la scalabilità orizzontale

Metti due repliche stateless dietro un load balancer. Invia almeno 100 richieste concorrenti. Dimostra che la correttezza non dipende dall'affinity. Se uno strumento ha bisogno di stato tra chiamate, emetti un handle opaco esplicito e conservalo in un sistema durevole condiviso.

### 10. Attraversa il wire reale

Esegui i controlli di conformance sul binario reale del server. Cattura gli header delle richieste e i body JSON, non solo gli oggetti SDK. Esercita versione errata, header non corrispondente, scope mancante, audience errata, argomenti malformati, errore dell'handler, cancellazione e scadenza della cache.

## Pacchetto di evidenze richiesto

Una consegna è incompleta finché non contiene tutte e cinque le classi di evidenza:

| Evidenza | Prova minima | Lezione di origine |
|---|---|---|
| Wire | Header grezzi e body JSON-RPC redatti per i casi golden e negative, inclusi errore di tipo dei metadati, header non corrispondente, versione non supportata, `resultType` mancante o sconosciuto, nessuna risposta a una notifica e corrispondenza dell'ID della risposta | [Lezione 31](../../../13-tools-and-protocols/31-mcp-conformance-versioning-and-operations/docs/en.md) |
| Proxy | Lo stesso caso stabile eseguito direttamente e attraverso l'intermediario distribuito, con stato e digest del body di ingress, origin ed egress; dimostra che gli errori di protocollo non vengono ridotti a generiche risposte 500 e che lo streaming non viene messo in buffer | [Lezioni 29](../../../13-tools-and-protocols/29-mcp-reliability-cancellation-and-flow-control/docs/en.md) e [31](../../../13-tools-and-protocols/31-mcp-conformance-versioning-and-operations/docs/en.md) |
| Admission | Namespace del publisher verificato, digest immutabile del record del Registry, provenienza dell'artefatto o del remote, osservazione live di identità e capacità da `server/discover`, descriptor pin, stato corrente nel Registry ed evento nel ledger di admission | [Lezione 30](../../../13-tools-and-protocols/30-mcp-registry-supply-chain-and-drift/docs/en.md) |
| Retry | Una race tra cancellazione e completamento, timeout esplicito, retry sicuro di una lettura, chiave di idempotenza della mutazione, nuovo recupero dopo la riconnessione e la prova che la cancellazione della richiesta non possa trasformarsi in silenzio in cancellazione durevole del task | [Lezione 29](../../../13-tools-and-protocols/29-mcp-reliability-cancellation-and-flow-control/docs/en.md) |
| Rollback | Versione precedente esatta, digest di admission e di artefatto, descriptor pin, stato attivo nel Registry, finestra di health corrente, esito del ripristino della route ed evidenza decisionale redatta | [Lezioni 30](../../../13-tools-and-protocols/30-mcp-registry-supply-chain-and-drift/docs/en.md) e [31](../../../13-tools-and-protocols/31-mcp-conformance-versioning-and-operations/docs/en.md) |

Conserva con il rilascio un digest del pacchetto redatto. Se manca una classe, blocca il rilascio. Non dedurre il comportamento del proxy da un dispatcher in-process, l'admission dalla presenza nel Registry, la sicurezza del retry da un nuovo id JSON-RPC, né la prontezza al rollback dal «deployment precedente».

## Modelli di riferimento locali

Il modello Python mostra metadati del registry, validazione del namespace del publisher in DNS inverso, controlli di identità tra pubblicazione e runtime, discovery live, elenco deterministico degli strumenti, metadati per richiesta, controlli di trusted issuer, audience, scadenza e scope, approvazioni legate all'azione, un validatore Registry parziale documentato, policy e audit senza aprire un socket di rete:

```bash
cd phases/19-capstone-projects/13-mcp-server-with-registry
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

Il progetto TypeScript espone la forma JSON-RPC stateless su stdio senza SDK MCP. Il suo percorso `tools/call` impone gli stessi input schema limitati annunciati da `tools/list`; gli argomenti non validi per uno strumento noto restituiscono un risultato completo con `isError: true` senza invocare l'executor:

```bash
cd phases/19-capstone-projects/13-mcp-server-with-registry/code/ts
npm install
npm run typecheck
npm test
npm run demo
```

Questi modelli dimostrano la logica locale dei contratti. Non dimostrano header HTTP, scambio OAuth, pubblicazione nel Registry, integrazione OPA, load balancing né ricezione da parte del collector.

## Esempio sul wire

```http
POST /mcp HTTP/1.1
Host: mcp.internal.example.com
Content-Type: application/json
Accept: application/json, text/event-stream
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tools/call
Mcp-Name: postgres.readonly
Authorization: Bearer REDACTED

{
  "jsonrpc": "2.0",
  "id": 42,
  "method": "tools/call",
  "params": {
    "name": "postgres.readonly",
    "arguments": {"sql": "SELECT 1"},
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {},
      "io.modelcontextprotocol/clientInfo": {
        "name": "internal-platform-client",
        "version": "1.0.0"
      }
    }
  }
}
```

## Mettilo in produzione

Consegna un repository che contenga:

- un `server.json` valido rispetto allo schema;
- superfici server in sola lettura e che cambiano lo stato;
- `server/discover`, `tools/list` deterministico e `tools/call` vincolato dalla policy;
- un deployment Streamable HTTP con due repliche intercambiabili;
- integrazione di autorizzazione e approvazione;
- un publisher del Registry o un adattatore per un'API di Registry privato;
- definizioni di policy e record di approvazione legati all'azione;
- output di audit redatto e propagazione delle trace;
- evidenze di fallimento di wire e proxy;
- evidenze di admission, retry, health e rollback con un digest del pacchetto redatto.

| Peso | Criterio | Evidenza |
|---:|---|---|
| 25 | Correttezza del protocollo | Metadati di richiesta stateless, discovery, risultati, header e casi negativi |
| 20 | Autorizzazione | Casi su issuer, audience, scadenza, scope e approvazione legata all'azione |
| 15 | Integrità del registry | `server.json` valido, record di pubblicazione, sonda di discovery live e report di drift |
| 15 | Policy e sicurezza | Casi di consenso, rifiuto, malformati, approvazione scaduta e dati sensibili |
| 15 | Scala e affidabilità | Due repliche, nessuna dipendenza dall'affinity, cancellazione, timeout e recupero |
| 10 | Verificabilità | Evidenze di audit e di trace redatte lato ricevente |

## Esercizi

1. Cambia l'URL del remote pubblicato lasciando invariato il server live. Fai in modo che la validazione del registry riporti l'esatto drift.
2. Invia `tools/list` due volte con input identici e dimostra che l'ordine degli strumenti è identico byte per byte. Poi fai scadere `ttlMs` e aggiorna.
3. Invia un body valido con un header `MCP-Protocol-Version` diverso. Restituisci `-32020` e non invocare né la policy né lo strumento.
4. Emetti un token per il server in sola lettura e presentalo al server che cambia lo stato. Dimostra che la validazione dell'audience fallisce prima che parta l'handler.
5. Lega un'approvazione a un solo digest di argomenti normalizzati. Cambia un campo e dimostra che l'approvazione non può essere riproposta.
6. Instrada chiamate consecutive verso repliche alternate. Sostituisci la memoria nascosta del processo con un handle condiviso esplicito ovunque il workflow richieda persistenza.
7. Interrompi una connessione SSE limitata alla richiesta e riprova con un nuovo ID di richiesta JSON-RPC. Verifica che non venga usato alcun percorso di recupero con `Last-Event-ID`.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| MCP stateless | «Nessuno stato da nessuna parte» | Nessuna sessione di protocollo; lo stato tra chiamate è esplicito e gestito dal server |
| `server.json` | «Il manifesto degli strumenti» | Metadati del Registry per nomi, packaging, configurazione e trasporti |
| `server/discover` | «L'handshake» | Una normale RPC obbligatoria per versioni e capacità live, non un inizializzatore di sessione |
| Cache scope | «Posso metterlo in cache?» | Se un risultato in cache è sicuro per un riuso condiviso o privato |
| Decisione di policy | «Il token lo consente» | Una decisione separata su attore, strumento, destinazione, argomenti e contesto |
| Record di approvazione | «Un umano ha cliccato sì» | Evidenza legata a un solo attore e a un'azione rilevante, con una policy di scadenza |
| Handle esplicito | «Un ID di sessione» | Dato applicativo ordinario per uno stato con nome gestito dal server, non stato di connessione del protocollo |

## Letture consigliate

- [MCP 2026-07-28 key changes](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- [Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)
- [Server discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)
- [MCP authorization](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization)
- [Official Registry server.json requirements](https://github.com/modelcontextprotocol/registry/blob/main/docs/reference/server-json/official-registry-requirements.md)
- [Official Registry OpenAPI contract](https://registry.modelcontextprotocol.io/openapi.yaml)
