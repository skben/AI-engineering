# Autenticazione MCP in produzione: registrazione e token legati all'issuer

> La lezione 16 ha costruito la macchina a stati di OAuth 2.1. Questa lezione ne irrobustisce i confini di produzione per MCP 2026-07-28: prima i Client ID Metadata Document, la registrazione dinamica deprecata solo per compatibilità, la validazione dell'issuer nella risposta di autorizzazione, le credenziali client indicizzate per issuer, il refresh del JWKS e token vincolati all'audience su ogni richiesta stateless.
>
> **Nota sulla specifica (2026-07-28):** la Dynamic Client Registration è deprecata a favore dei Client ID Metadata Document. La DCR resta un meccanismo di compatibilità. Quando la usi, il client dichiara il corretto `application_type`. Un client valida il valore `iss` di RFC 9207 quando è presente e non riusa mai le credenziali tra issuer di authorization server diversi.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 13 · 16 (OAuth 2.1 state machine), Phase 13 · 17 (gateways)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Scoprire un authorization server tramite i metadati RFC 8414 e verificarne il contratto.
- Registrarsi tramite un Client ID Metadata Document e isolare la DCR deprecata come ripiego.
- Validare l'`iss` di RFC 9207, indicizzare le registrazioni per issuer dell'authorization server e indicizzare i token legati a una risorsa per issuer più risorsa.
- Mettere in cache le chiavi JWKS e aggiornarle a intervalli regolari, così che la verifica delle firme sopravviva alla rotazione delle chiavi.
- Vincolare i token a una singola risorsa MCP con i resource indicator di RFC 8707 e rifiutare il riuso da confused deputy.
- Scegliere tra validazione JWT e token introspection, definire la freschezza della revoca e fallire in modo sicuro quando le dipendenze di identità non sono disponibili.
- Separare authorization server, resource server e client, in modo che ciascuno applichi solo i propri controlli.
- Verificare un authorization server con una checklist di deploy e rifiutare registrazioni o riusi di token non sicuri.

## Il problema

Il simulatore della lezione 16 esegue OAuth 2.1 in memoria. La produzione ha tre lacune operative che un simulatore solo in memoria non vede.

La prima lacuna riguarda la registrazione e l'isolamento delle credenziali. Un'organizzazione reale può gestire centinaia di server MCP e migliaia di client MCP. La revisione 2026-07-28 preferisce un **Client ID Metadata Document**: il client usa come identificatore un URL HTTPS con un percorso che controlla lui stesso, e l'authorization server scarica i metadati. La registrazione dinamica di RFC 7591 resta solo come percorso di compatibilità deprecato. Quando la DCR è inevitabile, la richiesta dichiara il corretto `application_type`. Il client conserva le registrazioni sotto l'issuer dell'authorization server e gli access token sotto la coppia `(issuer, resource)`. Un issuer cambiato significa una nuova registrazione, e una risorsa diversa significa un token vincolato a un'audience separata.

La seconda lacuna è la rotazione delle chiavi. La validazione JWT dipende dalle chiavi di firma dell'authorization server, pubblicate come JSON Web Key Set (JWKS). L'authorization server le ruota a intervalli regolari (spesso ogni ora, a volte più spesso durante la gestione di un incidente). Un server MCP che scarica il JWKS una volta all'avvio valida senza problemi fino alla finestra di rotazione: poi ogni richiesta fallisce fino al riavvio. In produzione il JWKS è un valore in cache con un job di refresh che sovrascrive la cache prima che le chiavi precedenti scadano, più un download di ripiego in caso di cache miss, per quando arriva un token firmato con una chiave più recente della cache.

La terza lacuna è il vincolo di audience. La lezione 16 ha introdotto i resource indicator di RFC 8707. In produzione quell'indicatore diventa un controllo rigido sul claim a ogni richiesta. Il server MCP confronta `token.aud` con il proprio URL di risorsa canonico e rifiuta le discrepanze con HTTP 401. È l'unica difesa contro un server MCP a monte (o un client malevolo che possiede un token destinato a un server) che riproduce quel token contro un altro server della stessa rete di fiducia.

Questa lezione associa ciascuna lacuna a un pezzo concreto della superficie. Il documento di metadati è un endpoint HTTP. Il refresh della cache JWKS è un job pianificato più una cache chiave-valore. La validazione JWT è una routine che il resource server esegue prima di invocare qualunque tool. Tieni separati i tre ruoli e ognuno applicherà solo i controlli di sua competenza: l'authorization server emette e ruota le chiavi, il resource server le mette in cache e valida, il client scopre e si registra.

## Ambito: l'applicazione in produzione dopo la lezione 16

[Lezione 16: sicurezza MCP con OAuth 2.1](../../16-mcp-security-oauth-2-1/docs/en.md) si occupa della macchina a stati dell'authorization code, di PKCE, della scoperta della risorsa protetta, dei resource indicator e delle decisioni sugli scope. Questa lezione non definisce un secondo flusso OAuth. Parte quando quei contratti esistono già e si chiede come un resource server in produzione continui ad applicarli durante la rotazione delle chiavi, la validazione dei token opachi, la revoca, i guasti delle dipendenze, il rollout e la risposta agli incidenti.

Il confine di produzione è più stretto e più operativo:

- Un percorso JWT verifica a ogni richiesta un issuer fissato, l'algoritmo, la chiave di firma, l'audience, i claim temporali e gli scope, aggiornando il JWKS in modo sicuro.
- Un percorso per token opachi chiama l'endpoint di introspection autenticato dell'issuer e valida lo stato attivo restituito, l'audience o la risorsa, la scadenza, il subject e gli scope.
- La politica di revoca stabilisce con quale rapidità una credenziale deve smettere di funzionare e quale cache può ritardare questo fatto.
- La politica sui guasti decide cosa succede quando l'infrastruttura di discovery, JWKS, introspection o revoca non è disponibile.
- Le evidenze registrano quali metadati dell'issuer, quale key set o risposta di introspection, quali claim del token, quale versione della policy e quale motivo di rifiuto hanno determinato il risultato, senza memorizzare il token.

Questa distinzione mantiene le lezioni componibili. La lezione 16 dimostra il flusso. La lezione 18 dimostra che un token resta affidabile, o viene rifiutato, dopo aver raggiunto il percorso di una vera richiesta MCP.

## Il concetto

### RFC 8414 — OAuth Authorization Server Metadata

Un documento in `/.well-known/oauth-authorization-server` descrive tutto ciò che serve a un client:

```json
{
  "issuer": "https://auth.example.com",
  "authorization_endpoint": "https://auth.example.com/authorize",
  "token_endpoint": "https://auth.example.com/token",
  "jwks_uri": "https://auth.example.com/.well-known/jwks.json",
  "client_id_metadata_document_supported": true,
  "registration_endpoint": "https://auth.example.com/register",
  "authorization_response_iss_parameter_supported": true,
  "response_types_supported": ["code"],
  "grant_types_supported": ["authorization_code", "refresh_token"],
  "code_challenge_methods_supported": ["S256"],
  "scopes_supported": ["mcp:tools.read", "mcp:tools.invoke"],
  "token_endpoint_auth_methods_supported": ["none", "private_key_jwt"]
}
```

Un client che riceve l'URL di una risorsa MCP concatena la discovery: `oauth-protected-resource` di RFC 9728 (il documento del resource server) indica l'issuer, poi `oauth-authorization-server` (questa RFC) indica ogni endpoint. Il client non scrive mai a mano un URL di autorizzazione.

Per un identificatore di risorsa con un percorso, inserisci il segmento well-known prima di quel percorso. Per esempio, `https://mcp.example.com/team/server` risolve i metadati della risorsa protetta in `https://mcp.example.com/.well-known/oauth-protected-resource/team/server`. Aggiungere `/.well-known/...` dopo il percorso della risorsa è sbagliato.

Il contratto da verificare prima di fidarti di un IdP per MCP:

- `code_challenge_methods_supported` include `S256` (PKCE secondo RFC 7636). La specifica è esplicita: se questo campo è **assente**, l'authorization server non supporta PKCE e il client **DEVE** rifiutarsi di procedere.
- `grant_types_supported` include `authorization_code` e rifiuta `password` e `implicit`.
- È disponibile almeno un percorso di registrazione: `client_id_metadata_document_supported: true` (CIMD, preferito), un client pre-registrato oppure `registration_endpoint` (compatibilità RFC 7591 deprecata).
- Se `authorization_response_iss_parameter_supported` è true, il client esige l'`iss` di RFC 9207 restituito e lo confronta esattamente con l'issuer registrato prima del redirect.
- `response_types_supported` è esattamente `["code"]` per OAuth 2.1.

Se manca `S256`, il server MCP si rifiuta di andare in produzione con questo IdP: per PKCE non esiste una modalità degradata. Se non è pubblicizzato *nessuno* dei due percorsi di registrazione e non hai un `client_id` pre-registrato, non puoi nemmeno registrarti: è sbagliato il manifest di deploy, non il codice.

### RFC 9728 (riepilogo) — Protected Resource Metadata

La lezione 16 ha trattato RFC 9728. La differenza in produzione: questo documento è l'unico posto in cui un client cerca gli authorization server di cui si fida *questo* server MCP. Un singolo server MCP può accettare token da più IdP (uno per il personale, uno per i partner). RFC 9728 dichiara quell'insieme; RFC 8414 documenta cosa supporta ciascun IdP.

```json
{
  "resource": "https://notes.example.com",
  "authorization_servers": ["https://auth.example.com", "https://partners.example.com"],
  "scopes_supported": ["mcp:tools.invoke"],
  "bearer_methods_supported": ["header"],
  "resource_documentation": "https://notes.example.com/docs"
}
```

### Client ID Metadata Document (la scelta predefinita raccomandata)

CIMD inverte la registrazione da *push* a *pull*. Invece di chiedere all'authorization server di coniare un `client_id`, il client usa **come** proprio `client_id` un URL HTTPS che controlla. L'URL restituisce un documento di metadati JSON; l'authorization server lo scarica su richiesta durante il flusso OAuth. La fiducia ha radice nel DNS: se l'operatore del server si fida di `app.example.com`, si fida del client servito da `https://app.example.com/client.json`. Nessun round-trip di registrazione, nessuno spazio di `client_id` da esaurire, nessuno stato per server da mantenere sincronizzato.

Il documento di metadati ospitato dal client:

```json
{
  "client_id": "https://app.example.com/oauth/client.json",
  "client_name": "Example MCP Client",
  "client_uri": "https://app.example.com",
  "application_type": "native",
  "redirect_uris": ["http://127.0.0.1:7333/callback", "http://localhost:7333/callback"],
  "grant_types": ["authorization_code", "refresh_token"],
  "response_types": ["code"],
  "token_endpoint_auth_method": "none"
}
```

Il valore `client_id` nel documento **DEVE** coincidere con l'URL da cui è servito (l'authorization server lo verifica; le discrepanze vengono rifiutate). L'authorization server dichiara il supporto con `client_id_metadata_document_supported: true` nei suoi metadati RFC 8414.

Nel contratto CIMD attuale sono obbligatori `client_id`, `client_name` e un array `redirect_uris` non vuoto. L'identificatore del client è un URL HTTPS assoluto con un percorso. `application_type` può essere incluso, ma non è un campo CIMD obbligatorio. Non copiare il requisito DCR su `application_type` nel percorso CIMD preferito.

Due fatti di sicurezza su cui la specifica è netta:

- **SSRF.** L'authorization server scarica un URL fornito da un potenziale attaccante. Deve difendersi dalla server-side request forgery (nessun download verso endpoint interni o di amministrazione).
- **Impersonazione via localhost.** CIMD da solo non può impedire a un attaccante locale di rivendicare l'URL dei metadati di un client legittimo e collegare qualsiasi redirect `localhost`. L'authorization server **DEVE** mostrare chiaramente l'hostname dell'URI di redirect durante il consenso e **DOVREBBE** avvisare in caso di redirect solo `localhost`.

Poiché CIMD non richiede stato lato server, non c'è un registrar da mettere in piedi come richiede la DCR. Il lato client è in sola lettura: servi il tuo documento di metadati da un endpoint HTTPS statico e lascia che l'authorization server lo scarichi.

Se l'operatore dell'authorization server ha già fornito un identificatore client, usa quella registrazione legata all'issuer prima di tentare la registrazione automatica. Altrimenti preferisci CIMD. Usa la DCR deprecata solo quando l'issuer non può usare né la pre-registrazione né CIMD.

### RFC 7591: registrazione di compatibilità deprecata

La DCR è deprecata nella revisione 2026-07-28. Tienila solo per gli authorization server che non sanno consumare CIMD e dove la pre-registrazione non è praticabile. Un client di compatibilità invia:

```json
POST /register
Content-Type: application/json

{
  "application_type": "native",
  "redirect_uris": ["http://127.0.0.1:7333/callback"],
  "grant_types": ["authorization_code", "refresh_token"],
  "response_types": ["code"],
  "token_endpoint_auth_method": "none",
  "scope": "mcp:tools.invoke",
  "client_name": "Cursor",
  "software_id": "com.cursor.cursor",
  "software_version": "0.42.0"
}
```

Il server risponde con `client_id` e un `registration_access_token` per gli aggiornamenti successivi:

```json
{
  "client_id": "c_3e7f1a",
  "client_id_issued_at": 1769472000,
  "redirect_uris": ["http://127.0.0.1:7333/callback"],
  "grant_types": ["authorization_code", "refresh_token"],
  "registration_access_token": "regt_b2...",
  "registration_client_uri": "https://auth.example.com/register/c_3e7f1a"
}
```

`application_type` non è decorativo. Un client desktop su loopback dichiara `native`; un client ospitato su server dichiara `web` e usa URI di redirect HTTPS. `token_endpoint_auth_method: none` è il default giusto per un client nativo pubblico. Riceve solo un `client_id`, e PKCE fornisce la prova di possesso.

Tre insidie di produzione:

- L'endpoint di registrazione deve applicare un rate limit per IP di origine. Senza, un attore ostile automatizza milioni di registrazioni false ed esaurisce lo spazio dei `client_id`. Esegui un controllo di rate limit prima che il registrar gestisca la richiesta.
- `software_statement` (un JWT firmato che garantisce per il client) è richiesto da alcuni IdP enterprise. Il mock della lezione lo salta; in produzione si aggiunge un passo di verifica che rifiuta le registrazioni non firmate da qualunque cosa che non abbia URI di redirect localhost.
- Il `registration_access_token` va memorizzato come hash, non in chiaro. Il furto di questo token significa che l'attaccante può riscrivere gli URI di redirect del client.

### RFC 8707 (riepilogo) — Resource Indicators

La lezione 16 ha stabilito la forma. La regola di produzione: ogni richiesta di token include `resource=<canonical-mcp-url>`, e il server MCP verifica a ogni chiamata che `token.aud` corrisponda al proprio URL di risorsa. L'URI canonico è l'identificatore *più specifico* del server: usa schema e host in minuscolo, nessun frammento e, per convenzione, nessuno slash finale. Il componente del percorso **non** viene eliminato per regola: la specifica lo mantiene quando serve a identificare un singolo server MCP. `https://mcp.example.com`, `https://mcp.example.com/mcp`, `https://mcp.example.com:8443` e `https://mcp.example.com/server/mcp` sono tutti URI canonici validi. Scegline uno per server e fissa `aud` esattamente su quello. (Il mock di questa lezione usa per brevità audience con il solo host, come `https://notes.example.com`; un deploy che ospita più server MCP sotto un'unica origine li distingue per percorso.)

### RFC 7636 (riepilogo) — PKCE

PKCE è obbligatorio in OAuth 2.1. Il flusso authorization-code della lezione porta sempre `code_challenge` e `code_verifier`. Il server rifiuta qualunque richiesta di token senza verifier o con un verifier il cui hash non corrisponde alla challenge memorizzata.

### Profilo di autorizzazione MCP 2026-07-28

L'attuale revisione MCP mantiene il confine del resource server OAuth e rende stateless il trasporto MCP. Non esiste una sessione di protocollo su cui mettere in cache una decisione di identità. Il layer di autorizzazione valida quindi ogni richiesta in modo indipendente:

- Implementa i metadati della risorsa protetta di RFC 9728 e fornisci la loro posizione tramite l'header `WWW-Authenticate: Bearer resource_metadata="..."` su una 401 **oppure** tramite l'URI well-known `/.well-known/oauth-protected-resource` (SEP-985 ha reso l'header opzionale, con un ripiego well-known). Il campo `authorization_servers` dei metadati **DEVE** indicare almeno un server.
- Accetta token solo tramite `Authorization: Bearer ...` su **ogni** richiesta: mai in una query string, mai validati solo all'inizio della sessione.
- Valida `aud`, `iss`, `exp` e gli scope richiesti per ogni richiesta. Il server **DEVE** verificare che il token sia stato emesso specificamente per lui (audience); un `aud` mancante o non corrispondente viene rifiutato, mai trattato come jolly.
- Su 401/403 restituisci `WWW-Authenticate: Bearer` con `error=...`, il parametro `resource_metadata="<PRM-URL>"` (l'URL del documento di metadati, *non* la risorsa nuda) e `scope="..."` in caso di `insufficient_scope` (403). Nota: il parametro è `resource_metadata`, un puntatore per la discovery; nella challenge non esiste un parametro `resource`.
- La discovery dell'authorization server accetta **o** i metadati OAuth di RFC 8414 **o** OpenID Connect Discovery 1.0; i client devono provare entrambi i suffissi well-known in ordine di priorità.
- È il client (non il server) a difendersi dai **mix-up attack**: registra l'`issuer` atteso prima del redirect e valida il valore `iss` restituito nella risposta di autorizzazione vera e propria (RFC 9207) prima di riscattare il code. PKCE da solo non ferma il mix-up, perché il client consegna il proprio `code_verifier` a qualunque token endpoint verso cui sia stato dirottato.
- Una credenziale client appartiene a un solo issuer di authorization server. Se la discovery porta a un issuer diverso, il client si registra di nuovo invece di presentare il vecchio `client_id`, il registration token o l'access token.
- CIMD è il meccanismo di registrazione preferito. La DCR è deprecata; una richiesta DCR di compatibilità dichiara comunque il corretto `application_type`.

La bozza di OAuth 2.1 è il substrato; RFC 8414/7591/8707/9728/9207 + RFC 7636 + CIMD sono la superficie; la specifica MCP è il profilo.

### Checklist delle capacità per il deploy

Le tabelle delle funzionalità dei vendor invecchiano in fretta. Ispeziona invece i metadati restituiti dall'authorization server che userai davvero. Il controllo è meccanico:

| Controllo | Decisione richiesta |
|---|---|
| Issuer scoperto | Esattamente l'issuer HTTPS atteso dalla policy |
| PKCE | `S256` dichiarato; altrimenti fermati |
| Registrazione | CIMD preferito, pre-registrazione accettata, DCR solo come compatibilità deprecata |
| Risposta di autorizzazione | Valida l'`iss` di RFC 9207 quando è presente o dichiarato |
| Vincolo di risorsa | La richiesta di token porta `resource`; il resource server esige l'`aud` corrispondente |
| Memorizzazione delle credenziali | Indicizza client ID e credenziali di registrazione per issuer; indicizza gli access token per issuer più risorsa |
| Compatibilità DCR | Dichiara `native` o `web`; rifiuta gli URI di redirect che non si adattano al tipo di applicazione dichiarato |

Non dedurre il supporto dal nome di un prodotto o da un piano tariffario. Cattura il documento scoperto nelle evidenze del deploy e fallisci in modo chiuso quando manca un campo obbligatorio.

### Pattern di refresh del JWKS (rotate sull'AS, refresh sul resource server)

Tieni separati due verbi, perché confonderli è un vero bug di produzione:

- **Rotate** è ciò che fa l'*authorization server*: conia una nuova chiave di firma, la pubblica nel JWKS e più tardi ritira quella vecchia. Il resource server non ha alcun ruolo in questo e non può farlo: non possiede le chiavi private dell'IdP.
- **Refresh** è ciò che fa il *resource server*: riesegue il `GET` del JWKS pubblicato nella propria cache. È l'unica azione sul JWKS che un resource server compie mai.

Il guasto tipico in produzione è una cache obsoleta. Lo risolvi con un job di refresh pianificato più una cache chiave-valore. Il resource server esegue un job (cron, timer, quello che offre il tuo runtime) che, a intervallo fisso, scarica `<issuer>/.well-known/jwks.json` e sovrascrive `cache[issuer] = {keys, fetched_at}`. Il validatore legge da quella cache. Un token il cui `kid` manca dalla cache innesca **un** refresh sincrono come ripiego, poi ricontrolla. Questo gestisce due casi in un colpo: il refresh pianificato e le finestre di sovrapposizione delle chiavi, in cui un token firmato con una chiave nuovissima arriva prima del refresh pianificato successivo.

Il ripiego **deve essere un nuovo download, mai una rotazione**. Se colleghi il percorso di cache miss a una rotazione con creazione di chiave, si rompono due cose: (1) coniare una chiave nuova produce un `kid` che *continua* a non corrispondere al token, quindi la ricerca fallisce comunque; e (2) un attaccante che bombarda di token con valori `kid` casuali forza una serie illimitata di creazioni di chiavi: un DoS autoinflitto. Un nuovo download è idempotente, quindi un `kid` fasullo costa al massimo un download sprecato.

La forma della cache:

```json
{
  "https://auth.example.com": {
    "keys": [
      {"kid": "k_2026_03", "kty": "RSA", "n": "...", "e": "AQAB", "alg": "RS256", "use": "sig"},
      {"kid": "k_2026_04", "kty": "RSA", "n": "...", "e": "AQAB", "alg": "RS256", "use": "sig"}
    ],
    "fetched_at": 1772668800
  }
}
```

Due chiavi contemporaneamente sono lo stato normale. Gli authorization server ruotano introducendo la chiave successiva (`k_2026_04`) prima di ritirare la precedente (`k_2026_03`), così i token emessi con la vecchia chiave restano validi fino alla scadenza. La cache contiene l'unione; il validatore sceglie in base al `kid`.

### La routine di validazione

Il server MCP esegue la validazione prima di invocare qualunque tool. La forma usata da `code/main.py`:

```python
result = server.validate(bearer_token, required_scope="mcp:tools.invoke")
if not result["valid"]:
    return {"status": result["status"], "WWW-Authenticate": result["www_authenticate"]}
```

`validate` decodifica il JWT, risolve la chiave di firma dalla cache JWKS (con un refresh in caso di miss), verifica la firma, poi controlla `iss` rispetto alla allow-list, `aud` rispetto alla risorsa canonica di questo server, `exp` e lo scope richiesto, restituendo una challenge `WWW-Authenticate` al primo errore. Tenerla come unica routine sul resource server significa che ogni punto d'ingresso (ogni chiamata a un tool, ogni trasporto) passa per gli stessi controlli: non esiste un percorso che raggiunge un tool senza prima validare.

### I token opachi usano l'introspection, non le congetture

Non tutti gli access token sono JWT. Se l'issuer documenta un token opaco, il resource server non può decodificarlo in claim affidabili. Invia il token all'endpoint di introspection RFC 7662 dell'issuer su un canale di backend autenticato ed esige `active: true`, il contesto di issuer atteso, l'audience o la risorsa MCP esatta, claim temporali non scaduti e gli scope richiesti dal tool concreto.

Metti in cache l'introspection per issuer, digest unidirezionale del token e risorsa MCP. Non usare mai il token in chiaro come etichetta di log o di cache. Limita una voce positiva della cache al minimo tra la scadenza del token, le indicazioni di caching dell'issuer e l'obiettivo di freschezza della revoca del deploy. Tieni il caching negativo abbastanza breve da non lasciare un token appena emesso falsamente inattivo. Un risultato per una risorsa non può autorizzare un'altra risorsa, anche quando la stringa del token opaco è identica.

Non scegliere la modalità di validazione in base al contenuto del token, che l'attaccante controlla. Fissa il comportamento JWT o introspection in base ai metadati validati dell'issuer e alla configurazione del deploy. Sul percorso JWT fissa gli algoritmi accettati e il `jwks_uri` fidato; non seguire mai un URL di chiave o un algoritmo scelto solo dall'header del token.

### La revoca è un contratto di freschezza

RFC 7009 permette a un client di chiedere a un authorization server di revocare un token. Quella richiesta non cancella le copie già in cache in ogni resource server. Definisci il ritardo di revoca massimo accettabile e fai in modo che ogni cache lo rispetti.

I deploy con token opachi possono ottenere una revoca più stretta facendo introspection a ogni chiamata ad alto rischio o usando una cache positiva breve. I deploy con JWT autocontenuti di solito combinano access token di breve durata con la revoca dei refresh token, il ritiro delle chiavi per incidenti a livello di issuer e una denylist opzionale per subject, sessione o token id per i rifiuti locali di emergenza. Un JWT firmato resta crittograficamente valido fino alla scadenza, a meno che il resource server non abbia un'evidenza esterna e aggiornata di revoca.

Logout, disattivazione dell'account, ritiro del consenso e risposta agli incidenti sono trigger diversi, ma devono convergere su un'unica affermazione misurabile: dopo al massimo la finestra di revoca dichiarata, ogni replica rifiuta la credenziale. Verifica questa affermazione passando dal load balancer, non solo contro un processo già caldo.

### I guasti delle dipendenze richiedono una decisione dichiarata

Non improvvisare mai una politica di disponibilità dentro un exception handler.

| Guasto | Comportamento sicuro in produzione |
|---|---|
| Il refresh pianificato del JWKS fallisce, il `kid` noto resta in una cache limitata ancora valida | Continua solo entro la finestra stale-on-error dichiarata ed emetti evidenze di salute degradata |
| Il token ha un `kid` sconosciuto e l'unico refresh consentito fallisce | Rifiuta; non accettare mai una firma non verificabile |
| L'introspection non è disponibile | Fallisci in modo chiuso per le chiamate protette; non trasformare un errore di rete in `active: true` |
| I metadati della risorsa protetta o dell'issuer cambiano inaspettatamente | Blocca nuove registrazioni e acquisizioni di token; mantieni solo configurazioni fissate esplicitamente e non scadute, sotto una policy di incidente limitata |
| L'endpoint di revoca non è disponibile | Segnala logout o revoca come incompleti, conserva localmente la credenziale come inutilizzabile quando possibile e non dichiarare riuscita la revoca globale |
| La sorgente dell'orologio o il tipo di claim non è valido | Rifiuta invece di allargare la tolleranza di skew finché il token passa |

Classifica i guasti separatamente dalle credenziali non valide. Un'interruzione di una dipendenza è un errore operativo con una sua politica di salute e di retry. Una firma, un issuer, un'audience, una scadenza o uno scope errati sono un rifiuto di autorizzazione. Nessuno dei due raggiunge l'handler del tool, e nessuno dei due deve far trapelare il contenuto del token nelle evidenze di audit.

### Esempio di audience replay (restrizione dei privilegi dell'access token)

Il server A (`notes.example.com`) e il server B (`tasks.example.com`) si registrano entrambi presso lo stesso authorization server. Il server A viene compromesso. L'attaccante prende il token per le note di un utente e lo riproduce contro il server B.

Il validatore del server B:

1. Decodifica il JWT, recupera il JWKS per `kid`, verifica la firma.
2. Controlla `iss` rispetto agli `authorization_servers` dei suoi metadati di risorsa protetta. (Passa: stesso IdP.)
3. Controlla `aud == "https://tasks.example.com"`. (Fallisce: l'`aud` del token è `https://notes.example.com`.)
4. Restituisce 401 con `WWW-Authenticate: Bearer error="invalid_token", error_description="audience mismatch", resource_metadata="https://tasks.example.com/.well-known/oauth-protected-resource"`.

Il claim di audience è l'unica difesa contro questo attacco a livello di protocollo. Saltarlo per motivi di prestazioni è l'errore di produzione più comune; il validatore deve girare su ogni richiesta, non solo all'inizio della sessione. La specifica la chiama **restrizione dei privilegi dell'access token** (access-token privilege restriction): un server MCP `MUST` rifiutare qualunque token che non lo indichi nell'audience.

> **Nota sui nomi.** La specifica riserva il termine *confused deputy* a un problema collegato ma distinto: un server MCP che fa da **proxy** OAuth verso un'API di terze parti, con un client ID statico, e inoltra un token senza ottenere il consenso dell'utente per ciascun client. Il vincolo di audience risolve il replay descritto sopra; la soluzione al confused deputy è il consenso per client **più** il divieto di passare il token in ingresso alle API a monte (il server MCP `MUST` ottenere un proprio token separato per il servizio a monte).

### Mix-up attack (una difesa lato client che il server non può fornire)

Nel corso della sua vita un client parla con molti authorization server. Un AS malevolo può cercare di far riscattare al client il code di autorizzazione di un AS onesto presso il token endpoint dell'attaccante. Il vincolo di audience qui non aiuta: l'attacco avviene prima che esista qualunque token. La difesa sta nel client (RFC 9207):

1. Prima del redirect, il client registra l'`issuer` atteso dai metadati validati dell'AS.
2. Alla risposta di autorizzazione, il client confronta il parametro `iss` restituito con quell'issuer registrato (semplice confronto di stringhe, nessuna normalizzazione) prima di inviare il code da qualunque parte.
3. In caso di discrepanza (o di `iss` assente quando l'AS ha dichiarato `authorization_response_iss_parameter_supported`) → rifiuta, e non mostrare nemmeno i campi `error`.

PKCE da solo non ferma il mix-up, perché il client consegna il proprio `code_verifier` a qualunque token endpoint verso cui sia stato dirottato. Per questo la specifica registra l'issuer per ogni richiesta, insieme al verifier PKCE e allo `state`.

### Modi di guasto

- **JWKS obsoleto.** Il validatore rifiuta token validi dopo che l'AS ha ruotato una chiave. La soluzione è il pattern cron-refresh + nuovo download su cache miss descritto sopra. Non mettere mai in cache il JWKS senza un job di refresh.
- **Rotazione come ripiego.** Collegare il percorso di cache miss a una rotazione con creazione di chiave invece che a un nuovo download è un bug reale: non produce mai il `kid` mancante e trasforma i valori `kid` controllati dall'attaccante in un DoS di creazione chiavi. Il ripiego deve essere l'idempotente `refresh-jwks`.
- **Claim `aud` mancante.** Alcuni IdP per default omettono `aud` se nella richiesta di token non è presente `resource`. Il validatore deve rifiutare i token senza `aud`, non trattarne l'assenza come jolly.
- **Mix-up per mancato controllo di `iss`.** Un client che non valida il parametro `iss` di RFC 9207 nella risposta di autorizzazione rispetto all'issuer registrato prima del redirect può essere dirottato a riscattare il code di un AS onesto presso il token endpoint di un attaccante. È un guasto lato client; il resource server non può compensarlo.
- **Race nell'upgrade degli scope.** Due flussi di step-up concorrenti per lo stesso utente possono riuscire entrambi e produrre due access token con scope diversi. Il validatore deve usare il token presentato nella richiesta, non cercare "lo scope attuale dell'utente": questo crea una finestra TOCTOU.
- **Furto del registration token.** Un `registration_access_token` trapelato permette all'attaccante di riscrivere gli URI di redirect. Memorizzali come hash; esigi che il client presenti il valore in chiaro a ogni aggiornamento; ruotali al minimo sospetto.
- **`iss` non fissato.** Un validatore che accetta qualunque `iss` permette a un attaccante di mettere in piedi il proprio authorization server, registrare un client per l'audience bersaglio ed emettere token. La lista `authorization_servers` dei metadati della risorsa protetta è la allow-list: applicala.
- **Collisione nella cache di credenziali o token.** Un client che indicizza le registrazioni solo per risorsa può presentare l'identità di un authorization server a un altro. Un client che indicizza gli access token solo per issuer può riprodurre un token presso l'audience sbagliata. Indicizza le registrazioni per issuer validato, gli access token per `(issuer, resource)`, e registrati di nuovo ogni volta che l'issuer cambia.

```figure
t3-jwks-rotate
```

## Usalo

`code/main.py` percorre l'intero flusso di produzione con Python stdlib e tre ruoli: `AuthorizationServer`, `ResourceServer` e `Client`. Il flusso:

Dalla radice del repository, esegui:

```bash
cd phases/13-tools-and-protocols/18-mcp-auth-production
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

Il primo comando stampa la trascrizione della registrazione legata all'issuer e della validazione dei token. Il secondo riporta diciotto controlli superati. Nessuno dei due comandi apre un listener di rete o scrive credenziali.

1. L'authorization server pubblica i metadati RFC 8414 in `/.well-known/oauth-authorization-server`.
2. Il client MCP chiama l'endpoint dei metadati e controlla le opzioni di registrazione (`client_id_metadata_document_supported` per CIMD, `registration_endpoint` per DCR) e il supporto PKCE `S256`.
3. Il client cerca una pre-registrazione legata all'issuer, altrimenti si registra con il proprio Client ID Metadata Document HTTPS. La DCR deprecata resta un metodo di compatibilità testabile separatamente.
4. Il client registra l'issuer validato, crea una challenge S256, riceve un code di autorizzazione monouso più `iss`, valida l'issuer restituito e riscatta il code con il verifier originale e il resource indicator `resource` di RFC 8707.
5. Il client MCP chiama un tool sul server MCP con `Authorization: Bearer ...`.
6. Il server MCP esegue `validate`, risolvendo la chiave di firma dalla cache JWKS.
7. L'IdP ruota una chiave; il refresh pianificato riscarica il JWKS nella cache.
8. La chiamata successiva viene validata con le chiavi aggiornate senza riavvio, e il token precedente resta valido durante la finestra di sovrapposizione.
9. Un tentativo di audience replay contro una diversa risorsa MCP riceve 401 con `audience mismatch` e un puntatore `resource_metadata`.

Qui il JWT usa HS256 con un segreto condiviso (così la lezione gira solo con la stdlib). In produzione si usa RS256 o EdDSA con il pattern JWKS descritto sopra; per il resto la logica di validazione è identica. Poiché IdP e resource server vivono nello stesso processo, `refresh_jwks` legge direttamente la lista di chiavi dell'authorization server; in rete è un `GET` HTTP verso `jwks_uri`.

## Mettilo in produzione

Questa lezione produce `outputs/skill-mcp-auth.md`. Data la configurazione di un server MCP e l'insieme di capacità di un IdP, la skill restituisce la superficie di autenticazione da mettere in piedi: i metadati della risorsa protetta, il percorso di registrazione da usare (CIMD, pre-registrazione o ripiego DCR), la pianificazione del refresh JWKS, la mappatura degli scope e le regole di rifiuto da applicare quando l'IdP non supporta l'intero profilo RFC.

## Esercizi

1. Esegui `code/main.py`. Segui il flusso. Nota come l'IdP ruota una chiave al passo 6 dell'output dello script (passo 7 del flusso sopra), il `refresh_jwks` pianificato riscarica l'insieme pubblicato, e sia il vecchio token (finestra di sovrapposizione) sia un token nuovo vengono validati senza riavvio.

2. Aggiungi un nuovo IdP alla lista `authorization_servers` dei metadati della risorsa protetta. Emetti un token firmato dal nuovo IdP e conferma che il validatore lo accetta. Emetti un token firmato da un IdP non in lista e conferma che il validatore lo rifiuta con `WWW-Authenticate: Bearer error="invalid_token", error_description="iss not allowed"`.

3. Aggiungi a `register_client` un controllo di rate limit che giri prima che il registrar accetti una richiesta. Usa un token bucket per IP di origine, tenuto in un piccolo dict indicizzato per IP.

4. Leggi RFC 7591 e individua due campi che l'handler `/register` della lezione non valida. Aggiungi la validazione. (Suggerimento: `software_statement` e lo schema URI di `redirect_uris`.)

5. Aggiungi un secondo authorization server. Conferma che il client memorizza una registrazione separata indicizzata per issuer e si rifiuta di riusare il token o il `client_id` del primo issuer.

6. Dimostra la correzione del DoS. Invia al validatore un token con un `kid` casuale e conferma che `refresh_jwks` gira al massimo una volta e che il numero di chiavi dell'authorization server non cresce. Poi ricollega di proposito il ripiego a una rotazione con creazione di chiave e guarda il numero di chiavi salire a ogni token fasullo; ripristina poi il nuovo download.

7. Metti alla prova la DCR deprecata con client `native` e `web`. Conferma che vengono rifiutati un client web con URI di redirect HTTP e un client nativo senza un redirect loopback esatto.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| ASM | "Documento di metadati OAuth" | Il JSON `/.well-known/oauth-authorization-server` di RFC 8414 |
| CIMD | "URL dei metadati del client" | Client ID Metadata Document: un URL HTTPS usato come `client_id`; l'AS scarica il JSON. Registrazione preferita in MCP 2026-07-28 |
| DCR | "Registrazione self-service del client" | `POST /register` di RFC 7591; deprecata nell'MCP attuale e mantenuta solo per compatibilità |
| JWKS | "Chiavi pubbliche per validare i JWT" | JSON Web Key Set, scaricato da `jwks_uri`, indicizzato per `kid` |
| Rotate vs refresh | "Aggiornare le chiavi" | *Rotate* = l'AS conia/ritira le chiavi di firma; *refresh* = il resource server riscarica l'insieme pubblicato. I resource server fanno solo refresh |
| Resource indicator | "Parametro di audience" | Il parametro `resource` di RFC 8707 che vincola il token a un solo server |
| Claim `aud` | "Audience" | Claim JWT che il validatore confronta con l'URL di risorsa canonico |
| Audience replay | "Replay del token" | Token emesso per il server A presentato al server B; ci si difende con la validazione dell'audience (nella specifica: access-token privilege restriction) |
| Confused deputy | "Uso improprio del token da parte di un proxy" | Un proxy MCP con client ID statico che inoltra un token senza consenso per client; distinto dall'audience replay |
| Mix-up attack | "Token endpoint sbagliato" | Client dirottato a riscattare il code di un AS onesto presso l'endpoint di un attaccante; ci si difende lato client con l'`iss` di RFC 9207 |
| Allow-list di `iss` | "Authorization server fidati" | L'insieme indicato in `authorization_servers` nei metadati della risorsa protetta |
| `resource_metadata` | "Dove trovare il documento PRM" | Parametro di `WWW-Authenticate` che indica l'URL dei metadati RFC 9728 su una 401/403 |
| Client pubblico | "Client nativo o browser" | Client OAuth senza `client_secret`; PKCE compensa |
| `WWW-Authenticate` | "Header della risposta 401/403" | Porta le direttive `Bearer error=...` che guidano il recupero del client |

## Letture consigliate

- [Specifica di autorizzazione MCP (2026-07-28)](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) - l'attuale profilo di autorizzazione MCP
- [Changelog di MCP 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/changelog) - CIMD, validazione dell'issuer, deprecazione della DCR e credenziali indicizzate per issuer
- [OAuth Client ID Metadata Document (draft-ietf-oauth-client-id-metadata-document-00)](https://datatracker.ietf.org/doc/html/draft-ietf-oauth-client-id-metadata-document-00) — CIMD
- [RFC 8414 — OAuth 2.0 Authorization Server Metadata](https://datatracker.ietf.org/doc/html/rfc8414) — contratto di discovery
- [RFC 7591 — OAuth 2.0 Dynamic Client Registration Protocol](https://datatracker.ietf.org/doc/html/rfc7591) — DCR (percorso di ripiego)
- [RFC 7636 — Proof Key for Code Exchange (PKCE)](https://datatracker.ietf.org/doc/html/rfc7636) — prova di possesso per client pubblici
- [RFC 8707 — Resource Indicators for OAuth 2.0](https://datatracker.ietf.org/doc/html/rfc8707) — vincolo di audience
- [RFC 9728 — OAuth 2.0 Protected Resource Metadata](https://datatracker.ietf.org/doc/html/rfc9728) — discovery del resource server
- [RFC 9207 — OAuth 2.0 Authorization Server Issuer Identification](https://datatracker.ietf.org/doc/html/rfc9207) — il parametro `iss` che difende dai mix-up attack
- [RFC 7662: OAuth 2.0 Token Introspection](https://datatracker.ietf.org/doc/html/rfc7662)
- [RFC 7009: OAuth 2.0 Token Revocation](https://datatracker.ietf.org/doc/html/rfc7009)
