# Autorizzazione MCP: CIMD, binding dell'issuer, PKCE e step-up

> Una richiesta MCP remota è stateless, ma la sua autorizzazione non è anonima. Lega ogni credenziale all'issuer che l'ha creata e ogni token alla risorsa che lo riceve.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 · 09 (transports), Phase 13 · 15 (security)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Scoprire gli authorization server tramite i metadati della risorsa protetta.
- Preferire i Client ID Metadata Document alla Dynamic Client Registration deprecata.
- Dichiarare l'`application_type` corretto quando un percorso di compatibilità DCR è inevitabile.
- Validare l'`iss` della risposta di autorizzazione e isolare le credenziali per issuer.
- Usare PKCE, resource indicator, validazione dell'audience e scope incrementali.
- Inviare richieste MCP 2026-07-28 autorizzate senza sessioni di protocollo.

## Il problema

Un server MCP remoto può leggere record privati, scrivere su sistemi esterni o avviare lavoro costoso. L'autenticazione gli dice chi ha presentato una credenziale. L'autorizzazione deve rispondere anche a queste domande:

- Quale authorization server ha emesso la credenziale?
- Per quale risorsa MCP è il token?
- Quale client e quale redirect URI hanno completato il flusso?
- Quali operazioni ha approvato l'utente?
- Questa richiesta esatta rientra ancora in quell'approvazione?

Il profilo di autorizzazione 2026-07-28 rafforza l'enrollment dei client e la gestione degli issuer. Preferisce i Client ID Metadata Document, depreca la Dynamic Client Registration, richiede l'`application_type` giusto nella DCR, valida le risposte con issuer RFC 9207 e vieta il riuso delle credenziali tra issuer diversi.

Queste regole completano il core stateless. Non ripristinano un handshake core né `Mcp-Session-Id`.

## Il concetto

### Conoscere i tre ruoli

- **Client MCP:** invia richieste per conto di un resource owner.
- **Resource server MCP:** accetta il token di accesso e serve l'endpoint MCP.
- **Authorization server:** autentica il resource owner, raccoglie il consenso ed emette i token.

Resource server e authorization server possono essere gestiti insieme, ma tieni separati i loro identificatori e le loro responsabilità di validazione.

### L'autorizzazione vale per HTTP

La specifica di autorizzazione MCP si applica ai trasporti basati su HTTP. Un server stdio locale gira sotto il confine di fiducia del processo e del sistema operativo. Non aggiungere a stdio un finto flusso OAuth nel browser solo per simmetria.

Per Streamable HTTP remoto, invia il bearer token nell'header `Authorization` a ogni richiesta. Non metterlo mai nell'URL.

### Partire dai metadati della risorsa protetta

Il resource server pubblica i metadati RFC 9728:

```json
{
  "resource": "https://notes.example.com/mcp",
  "authorization_servers": ["https://auth.example.com"],
  "scopes_supported": ["notes:delete", "notes:read", "notes:write"]
}
```

Il client parte dall'URL della risorsa MCP, recupera questo documento, sceglie un authorization server tra quelli dichiarati e poi recupera i metadati OAuth o OpenID Connect di quel server.

Conserva il percorso della risorsa quando costruisci l'URL well-known RFC 9728. Per la risorsa `https://notes.example.com/mcp`, questa lezione usa `https://notes.example.com/.well-known/oauth-protected-resource/mcp`. Eliminare il suffisso `/mcp` può selezionare i metadati di un'altra risorsa protetta sulla stessa origine.

Non indovinare l'authorization server da un hostname. Non seguire un issuer scoperto dal corpo di un errore non validato. Mantieni una policy su quali issuer il client è disposto a considerare attendibili.

### Verificare i metadati dell'authorization server

I metadati dovrebbero esporre endpoint e controlli supportati:

```json
{
  "issuer": "https://auth.example.com",
  "authorization_endpoint": "https://auth.example.com/authorize",
  "token_endpoint": "https://auth.example.com/token",
  "code_challenge_methods_supported": ["S256"],
  "authorization_response_iss_parameter_supported": true,
  "client_id_metadata_document_supported": true
}
```

Richiedi S256 per PKCE. Registra la stringa esatta dell'issuer. Quel valore esatto diventa la chiave per registrazione e storage dei token.

### Seguire la priorità di registrazione

Usa le informazioni di un client preregistrato quando il client ha già un rapporto esplicito con l'issuer scelto. Altrimenti preferisci i Client ID Metadata Document quando l'authorization server dichiara di supportarli. Usa la DCR solo come ripiego di compatibilità deprecato, poi chiedi le informazioni sul client se nessuno di questi meccanismi è disponibile.

### Preferire i Client ID Metadata Document

Un Client ID Metadata Document dà all'authorization server un URL HTTPS che è sia l'identificatore del client sia la posizione dei suoi metadati:

```json
{
  "client_id": "https://client.example.com/oauth/metadata.json",
  "client_name": "Notes desktop client",
  "application_type": "native",
  "redirect_uris": ["http://127.0.0.1:8765/callback"],
  "grant_types": ["authorization_code"],
  "response_types": ["code"]
}
```

L'authorization server recupera e valida il documento. Il `client_id` deve essere un URL HTTPS con un percorso, e il valore dentro il documento deve coincidere esattamente con quell'URL. I campi obbligatori del documento sono `client_id`, `client_name` e `redirect_uris`. `application_type` compare in questo esempio ma non è un requisito di CIMD. Il suo nuovo uso obbligatorio riguarda specificamente il percorso DCR.

Tratta il recupero del documento come un'operazione sensibile a SSRF. Risolvi e valida la destinazione, rifiuta indirizzi loopback, privati, link-local e comunque non consentiti, ricontrolla dopo redirect e cambi DNS, limita redirect, byte e tempo, richiedi JSON e usa la cache solo secondo controlli di cache HTTP validati. Tratta `client_name` e altri campi di visualizzazione come testo non attendibile.

CIMD elimina la necessità di coniare un nuovo identificatore dinamico a ogni primo contatto. Non elimina la validazione del redirect URI, la policy sugli issuer né il consenso dell'utente.

### La DCR è un percorso di compatibilità

La Dynamic Client Registration resta disponibile per i vecchi authorization server, ma è deprecata per le nuove implementazioni MCP.

Quando usi la DCR, dichiara `application_type`:

```json
{
  "client_name": "Notes desktop client",
  "application_type": "native",
  "redirect_uris": ["http://127.0.0.1:8765/callback"],
  "grant_types": ["authorization_code"],
  "response_types": ["code"]
}
```

- I client desktop, mobile, da riga di comando e loopback usano `native`.
- Le applicazioni browser ospitate in remoto usano `web` e redirect HTTPS remoti.

Omettere il campo può portare al valore predefinito `web` in un'implementazione di registrazione OpenID Connect e far fallire un redirect loopback legittimo.

Tieni il codice DCR dietro una decisione esplicita di ripiego. Non ripiegare in silenzio dopo un fallimento arbitrario della validazione CIMD. Potrebbe trasformare un fallimento di sicurezza in un percorso di enrollment più debole.

### Legare le credenziali all'issuer

Salva il materiale di enrollment emesso dall'issuer sotto l'issuer esatto:

```text
issuer_credentials[issuer] = pre_registered_or_dcr_client
tokens[(issuer, resource)] = access_token
```

Se la discovery della risorsa protetta passa da `https://auth-one.example` a `https://auth-two.example`, rivaluta la fiducia. Non inviare mai al secondo issuer il client secret, il client id DCR, il registration access token, il refresh token o il token di accesso del primo. I client preregistrati e DCR devono usare credenziali emesse per il nuovo issuer.

Un client id CIMD è diverso perché è un URL HTTPS ospitato dal client stesso, non una credenziale coniata da un authorization server. Lo stesso URL CIMD è portabile: un nuovo issuer attendibile recupera e valida il documento senza una nuova registrazione DCR. Risposte di autorizzazione e token vengono comunque validati e salvati sotto il nuovo issuer.

### Authorization code con PKCE

Il flusso interattivo è:

1. Genera un `code_verifier` ad alta entropia.
2. Ricava il `code_challenge` S256.
3. Invia la richiesta di autorizzazione con `client_id`, `redirect_uri`, `scope`, `code_challenge` e `resource` esatti.
4. Ricevi una risposta di autorizzazione contenente `code` e, quando fornito, `iss`.
5. Valida `iss` rispetto all'issuer registrato esatto prima di usare qualsiasi campo della risposta.
6. Scambia il codice con `code_verifier`, lo stesso redirect URI e lo stesso `resource`.
7. Salva il token risultante sotto `(issuer, resource)`.

Il parametro `resource` di RFC 8707 compare sia nelle richieste di autorizzazione sia in quelle del token. Identifica l'URI canonico del server MCP.

### Validare `iss` in modo esatto

RFC 9207 impedisce che una risposta di autorizzazione di un issuer venga confusa con quella di un altro.

Quando `iss` è presente, confrontalo con l'issuer registrato senza normalizzare maiuscole e minuscole, barre finali, porte predefinite o percent-encoding. In caso di discrepanza, non agire sul codice e non mostrare nemmeno i dettagli di errore controllati dall'attaccante provenienti da quella risposta.

Un authorization server che include `iss` dichiara `authorization_response_iss_parameter_supported: true`. I client attuali validano comunque un `iss` presente anche quando quella dichiarazione manca.

### Validare l'audience sul server MCP

Il resource server accetta solo token emessi per sé:

```text
token.issuer == configured_authorization_server
token.audience == canonical_mcp_resource
```

Token non validi, scaduti, con issuer sbagliato o audience sbagliata ricevono 401. Il server MCP non deve accettare né far transitare un token destinato a un altro servizio.

### Richiedere lo scope corrente più piccolo

Parti dallo scope che serve ora. Se un tool successivo ne richiede di più, il server restituisce 403 con una sfida di scope autorevole:

```text
WWW-Authenticate: Bearer error="insufficient_scope",
  scope="notes:delete",
  resource_metadata="https://notes.example.com/.well-known/oauth-protected-resource/mcp"
```

Il client spiega il nuovo permesso, ottiene il consenso, esegue un nuovo flusso di autorizzazione con l'insieme combinato di scope e ripete la richiesta MCP con un nuovo id JSON-RPC.

Non dare per scontato che lo scope richiesto sia un sottoinsieme di `scopes_supported`. La sfida è autorevole per l'operazione corrente.

### Autorizzazione e wire MCP stateless

Una chiamata a un tool autorizzata porta comunque l'intero envelope di richiesta attuale:

```text
POST /mcp
Authorization: Bearer <access-token>
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tools/call
Mcp-Name: notes.delete
```

```json
{
  "jsonrpc": "2.0",
  "id": 12,
  "method": "tools/call",
  "params": {
    "name": "notes.delete",
    "arguments": {"id": "note-7"},
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {},
      "io.modelcontextprotocol/clientInfo": {
        "name": "oauth-lesson-client",
        "version": "1.0.0"
      }
    }
  }
}
```

Il token autorizza il principal. I metadati della richiesta negoziano il comportamento del protocollo. Nessuno dei due sostituisce l'altro.

Valida il wire in un ordine fisso: tipi di JSON-RPC e metadati, uguaglianza tra header e corpo, poi supporto del protocollo. Una discrepanza tra header di instradamento o di versione restituisce HTTP 400 con `-32020`. Se header e corpo concordano su una versione non supportata, restituisci HTTP 400 con `-32022` e `data` esattamente `{"supported":["2026-07-28"],"requested":"<actual>"}`. Un metodo sconosciuto restituisce HTTP 404 con `-32601`.

Ogni errore di richiesta, compresi 401 per token non valido e 403 per scope insufficiente, è un envelope di errore JSON-RPC con l'`id` della richiesta originale. Le informazioni di recupero strutturate vanno nel campo opzionale `data` dell'errore; `WWW-Authenticate` resta un header di risposta HTTP. Una notifica non ha `id`, quindi non riceve alcun corpo JSON-RPC. Una notifica HTTP accettata restituisce 202 con un corpo vuoto.

Il server implementa `server/discover` e dichiara tool, quindi implementa anche il metodo obbligatorio `tools/list`. I suoi descrittori di tool hanno nomi stabili, descrizioni e valori `inputSchema` con radice di tipo object. L'elenco è deterministico e restituisce `resultType`, i metadati di identità del server, un `ttlMs` limitato e `cacheScope`. La discovery e un elenco di tool indipendente dall'utente possono essere disponibili prima dell'autorizzazione. Applica la policy normale e la cache privata se uno dei due varia per principal.

### Nessun token passthrough

Un server MCP non deve inoltrare il token di accesso MCP del client a un'API a valle. Ottieni un token a valle separato con l'audience giusta oppure usa un progetto esplicito di token exchange. La validazione dell'audience funziona solo quando i servizi rifiutano i token coniati per qualcun altro.

### Refresh token

I refresh token sono opzionali. Quando vengono emessi, salvali in modo riservato e usa come chiave issuer e risorsa. Non dare per scontato che esistano. Ruotali quando l'authorization server supporta la rotazione e rileva il riuso dei valori invalidati.

```figure
t3-scope-stepup
```

## Costruiscilo

`code/main.py` è un simulatore in-process di protocollo e autorizzazione. Implementa discovery della risorsa protetta, metadati dell'authorization server, enrollment CIMD, ripiego DCR condizionato alla versione, controlli sull'application type, PKCE, validazione dell'issuer, token legati alla risorsa, step-up degli scope, `server/discover`, `tools/list` e una richiesta di tool stateless.

Il modello riceve corpi di richiesta già analizzati e header di instradamento. Non è un adattatore HTTP completo e non analizza `Content-Type` né `Accept`. Collegalo all'adattatore Streamable HTTP della lezione 09, che richiede `Content-Type: application/json` e un valore `Accept` contenente sia `application/json` sia `text/event-stream`.

Eseguilo:

```bash
cd phases/13-tools-and-protocols/16-mcp-security-oauth-2-1
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

L'output mostra prima la discovery, poi l'enrollment CIMD, una lettura ordinaria, due step-up di scope separati e lo storage delle credenziali con chiave per issuer.

## Usalo

Associa gli oggetti del simulatore ai componenti di produzione:

- `ResourceServer.protected_resource_metadata` diventa l'endpoint RFC 9728.
- `AuthorizationServer.metadata` diventa la discovery RFC 8414 o OpenID Connect.
- `Client.enroll` diventa la risoluzione CIMD più un ramo di compatibilità DCR esplicito.
- Le credenziali client emesse dall'issuer e `tokens_by_issuer_resource` diventano record cifrati. Un URL CIMD può restare portabile mentre i suoi risultati di autorizzazione restano legati all'issuer.
- `ResourceServer.handle` diventa un middleware che valida gli header MCP attuali, il token e lo scope del tool prima del dispatch, mantenendo ogni errore di richiesta in un envelope JSON-RPC corrispondente.

## Mettilo in produzione

Questa lezione fornisce `outputs/skill-oauth-scope-planner.md`. Ora progetta priorità di enrollment, storage delle credenziali legato all'issuer, application type, PKCE, resource indicator, sfide di scope e il confine attuale della richiesta stateless.

## Esercizi

1. Aggiungi la rotazione dei refresh token e rifiuta il riuso del refresh token precedente.
2. Aggiungi una allowlist di issuer. Al cambio di issuer, riusa solo un URL CIMD portabile; rifiuta tutte le credenziali e i token emessi in precedenza dall'issuer.
3. Aggiungi una scadenza ai codici di autorizzazione e conferma che uno scambio tardivo fallisce.
4. Costruisci una variante di client web con un redirect HTTPS remoto e confronta i suoi metadati DCR con quelli del client native.
5. Aggiungi una seconda risorsa sotto lo stesso issuer. Conferma che il suo token di accesso non può essere usato sulla prima risorsa.

## Termini chiave

| Termine | Significato |
|------|---------|
| Metadati della risorsa protetta | Documento RFC 9728 che identifica la risorsa e gli authorization server |
| CIMD | Documento di metadati HTTPS il cui URL è l'identificatore del client OAuth |
| DCR | Enrollment dinamico dei client deprecato, mantenuto per compatibilità |
| `application_type` | `native` o `web`, usato per validare le regole sui redirect URI |
| PKCE | Verifier e challenge S256 che proteggono un codice di autorizzazione intercettato |
| `iss` | Identificatore dell'issuer nella risposta di autorizzazione RFC 9207 |
| Resource indicator | Parametro RFC 8707 che lega una richiesta di token a una risorsa MCP |
| Audience | Risorsa per la quale un token è valido |
| Step-up | Nuovo consenso ed emissione di un token per uno scope aggiuntivo dell'operazione corrente |
| Credenziali legate all'issuer | Record di registrazione e token isolati per l'esatto issuer dell'authorization server |

## Letture consigliate

- [MCP 2026-07-28 authorization specification](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization)
- [RFC 9728: OAuth 2.0 Protected Resource Metadata](https://www.rfc-editor.org/rfc/rfc9728)
- [RFC 8707: Resource Indicators for OAuth 2.0](https://www.rfc-editor.org/rfc/rfc8707)
- [RFC 9207: OAuth 2.0 Authorization Server Issuer Identification](https://www.rfc-editor.org/rfc/rfc9207)
- [OAuth Client ID Metadata Document draft](https://datatracker.ietf.org/doc/draft-ietf-oauth-client-id-metadata-document/)
