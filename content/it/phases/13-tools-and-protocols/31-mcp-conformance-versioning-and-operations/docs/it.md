# Conformance engineering per MCP: versioni, evidenze e operazioni

> Un server non è conforme solo perché il percorso felice ha funzionato con un SDK. La conformance vive sul wire, ai confini tra versioni, attraverso gli intermediari e durante il rollback.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 · 09 (transports), Phase 13 · 17 (gateways), Phase 13 · 30 (registry admission)
**Time:** ~100 minutes

## Obiettivi di apprendimento

- Trasformare le regole normative di MCP in transcript di riferimento (golden) e negativi sul wire.
- Tenere separato il comportamento rigoroso di `2026-07-28` dal fallback legacy limitato.
- Distinguere i campi sconosciuti additivi da un `resultType` sconosciuto e non valido.
- Confrontare l'evidenza JSON-RPC grezza con la vista normalizzata dall'SDK.
- Dimostrare l'integrità di header e body attraverso un vero confine proxy.
- Controllare le release con evidenze oscurate di transcript, health e rollback.

## Il problema

Il tuo client chiama `tools/list` tramite un SDK e ottiene dei tool. Il test di integrazione passa.

Quel risultato lascia senza risposta domande importanti:

- La richiesta portava i metadati di protocollo moderni per singola richiesta?
- `MCP-Protocol-Version`, `Mcp-Method` e `Mcp-Name` corrispondevano al body JSON-RPC?
- La risposta conteneva un `resultType` valido sul wire, o l'ha sintetizzato l'SDK?
- Il client conserverebbe un futuro campo additivo?
- Un errore moderno riconosciuto potrebbe innescare per sbaglio un handshake legacy?
- Un proxy ha preservato lo status dell'origin e l'errore JSON-RPC?
- Il serializzatore delle notifiche ha emesso una risposta vietata?
- Le operazioni possono dimostrare perché una release è stata promossa o annullata senza conservare segreti?

La conformance è un insieme di invarianti osservabili. Costruisci un harness che catturi quegli invarianti prima che sia il traffico di produzione a scoprirli.

```figure
mcp-conformance-operations
```

## Parti dalle ere di versione

MCP `2026-07-28` usa metadati per singola richiesta autonomi. Una richiesta moderna porta `params._meta.io.modelcontextprotocol/protocolVersion` e `params._meta.io.modelcontextprotocol/clientCapabilities`. Le chiavi esatte con namespace contano: gli alias semplici `protocolVersion` o `clientCapabilities` sono malformati. Quando al confine HTTP sono presenti header di routing speculari, i loro valori devono concordare con il body JSON-RPC. I risultati moderni riusciti portano `resultType`.

Le versioni fino a `2025-11-25` usano la precedente era di inizializzazione. Un risultato legacy senza `resultType` viene interpretato come completo solo dopo che il client ha scelto quella era precedente.

Non creare un unico validatore permissivo che accetti entrambe le forme. Usa due rami:

| Ramo | Evidenza di ingresso | `resultType` mancante | Inizializzazione |
|---|---|---|---|
| Modern | `server/discover` riuscito o risposta moderna riconosciuta | Non valido | Non è il percorso predefinito |
| Legacy | Allowlist configurata più un risultato `initialize` legacy valido dopo una probe moderna non conclusiva | Interpretato come completo | Richiesta da quell'era |

La separazione impedisce che un peer moderno malformato venga premiato con una validazione più debole.

### Modalità strict

La modalità strict richiede la prova di un comportamento moderno. Un `server/discover` riuscito dimostra il ramo moderno. Lo dimostra anche un errore JSON-RPC moderno riconosciuto. Correggi la richiesta oppure fermati. Non fare mai downgrade perché il server ha restituito `-32020`, `-32021` o `-32022`.

### Modalità fallback

La modalità fallback esegue una sola probe moderna limitata. Un timeout, una risposta vuota, una connessione chiusa o una risposta non riconosciuta sono non conclusivi. Non dimostrano che il peer sia legacy. Solo un endpoint configurato esplicitamente o in allowlist per la compatibilità può ricevere una probe legacy limitata, e il client sceglie il ramo legacy solo dopo aver convalidato il risultato `initialize` di quella probe e la revisione legacy negoziata.

Il fallback non significa «prova il legacy dopo qualsiasi errore». Un errore moderno riconosciuto contiene informazioni utili per correggere. Fare downgrade dopo di esso può nascondere un header non coerente, una dichiarazione di capability mancante o una versione non supportata.

Così un attaccante, un'interruzione o un proxy di filtraggio non possono forzare il downgrade scartando la risposta moderna. Registra insieme la policy dell'endpoint, l'osservazione moderna non conclusiva, l'evidenza legacy positiva esatta e l'era scelta.

Registra l'era scelta accanto a ogni transcript. Senza questo dato, un campo mancante può sembrare accettabile in un'esecuzione di test e non valido in un'altra.

## Costruisci un corpus di transcript

Una fixture di transcript registra ciò che ha attraversato il confine, non solo la chiamata all'SDK:

```json
{
  "name": "golden-modern-list",
  "era": "modern",
  "headers": {
    "MCP-Protocol-Version": "2026-07-28",
    "Mcp-Method": "tools/list"
  },
  "request": {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/list",
    "params": {
      "_meta": {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {}
      }
    }
  },
  "responseStatus": 200,
  "responseBody": {
    "jsonrpc": "2.0",
    "id": 1,
    "result": {
      "resultType": "complete",
      "tools": []
    }
  }
}
```

Tieni due classi di fixture.

### Transcript golden

I transcript golden dimostrano il comportamento accettato:

- discovery moderna o richiesta di metodo con metadati e header coerenti
- risultato complete con i campi richiesti
- risultato `input_required` quando il metodo può richiedere altro input
- risultato di estensione solo dopo che la capability corrispondente è stata annunciata
- risultato legacy senza `resultType`, ma solo nell'era legacy scelta
- elaborazione di una notifica senza risposta JSON-RPC

Un transcript golden è preciso, non grande. Mantieni deterministici gli ID e i timestamp volatili, oppure normalizzali prima del confronto.

### Transcript negativi

I transcript negativi dimostrano il comportamento di rifiuto:

- mancata corrispondenza tra header e body
- capability per singola richiesta mancanti
- versione di protocollo corrispondente ma non supportata
- `resultType` moderno mancante
- `resultType` sconosciuto o non annunciato
- `jsonrpc` della risposta diverso da `2.0`, oppure un ID che differisce per valore o per tipo JSON
- una risposta che contiene sia `result` sia `error`, o nessuno dei due
- un errore senza `code` intero e `message` stringa
- un errore di protocollo noto associato allo status HTTP sbagliato
- risposta emessa per una notifica
- envelope JSON-RPC malformato
- collasso di un errore di protocollo da parte di un proxy

Per ogni caso negativo, verifica con un'asserzione il confine di rifiuto e il codice di errore stabile. «La chiamata è fallita» è troppo debole. Un 500 generato dal proxy e un `-32020` dell'origin possono sembrare entrambi un fallimento, ma raccontano agli operatori storie completamente diverse.

La fixture di header mismatch deve includere la vera risposta JSON-RPC HTTP 400 del server, con lo stesso ID della richiesta e il codice di errore `-32020`. Imponi questo controllo in automatico ogni volta che il validatore locale osserva `HeaderMismatch`; non rendere la verifica della risposta un flag opzionale della fixture. Un caso con HTTP 500 e senza body fallisce anche se il codice di rifiuto locale era corretto. Un harness che si ferma quando il proprio validatore di richieste lancia un'eccezione ha testato solo se stesso, non il comportamento del server sul wire.

Il progetto ufficiale di conformance di MCP è utile come suite esterna e riferimento versionato. Tieni comunque anche i tuoi transcript locali. Catturano il tuo proxy, il tuo SDK, l'autenticazione, le estensioni e il percorso di release, cose che una suite generica non può conoscere.

## I valori degli header devono corrispondere al body RPC

In Streamable HTTP moderno, gli intermediari possono instradare o applicare policy usando header speculari. Il body JSON-RPC resta la fonte di verità del protocollo. Una mancata corrispondenza è un errore di integrità, non un suggerimento per scegliere uno dei due valori.

Valida in quest'ordine:

1. Analizza e valida l'envelope JSON-RPC e i tipi dei metadati.
2. Confronta `MCP-Protocol-Version` con `params._meta.io.modelcontextprotocol/protocolVersion`.
3. Confronta `Mcp-Method` con `method`.
4. Quando il metodo ha un nome di routing, confronta `Mcp-Name` con il corrispondente valore del body.
5. Una volta stabilita l'uguaglianza, decidi se la versione corrispondente e l'insieme di capability sono supportati.

Quest'ordine distingue il mismatch `-32020` dalla versione non supportata `-32022`. Impedisce anche che un gateway autorizzi il nome nell'header mentre l'origin esegue un nome diverso nel body.

I nomi dei campi HTTP non distinguono maiuscole e minuscole, mentre i loro valori sì. Normalizza i nomi degli header prima della ricerca e rifiuta i duplicati in conflitto. Per un `Mcp-Name` non sicuro, non ASCII, o con spazi iniziali o finali, decodifica l'esatto sentinel UTF-8 `=?base64?{Base64EncodedValue}?=` prima di confrontarlo con il body. Rifiuta con `-32020` un sentinel incompleto, un Base64 non valido, un UTF-8 non valido o un valore grezzo non sicuro. Gli spazi circostanti grezzi non sono validi anche quando il body contiene gli stessi caratteri, perché quel valore richiedeva la codifica con sentinel prima del trasporto.

Un intermediario può rifiutare HTTP malformato prima che una richiesta raggiunga il server MCP, quindi il suo fallimento può essere un errore HTTP senza JSON-RPC. Registra se un rifiuto è venuto dall'intermediario o dall'origin. Il server MCP origin dovrebbe usare il contratto di errore del protocollo quando ha gestito una richiesta JSON-RPC valida.

## I campi sconosciuti non sono risultati sconosciuti

La compatibilità in avanti richiede due regole diverse.

### Campi sconosciuti additivi

Gli oggetti risultato e le mappe `_meta` possono acquisire campi. Un validatore dovrebbe preservare o ignorare un campo additivo in base al suo ruolo, a meno che il campo violi un contratto riservato. L'esempio conserva nelle evidenze il risultato grezzo completo e accetta `futureHint` accanto a un risultato noto.

Se sei un proxy trasparente, preservare un campo sconosciuto è di solito più sicuro che rimuoverlo. Se sei un client applicativo, ignorarlo può essere valido. Il tuo test differenziale dovrebbe comunque rivelare che l'SDK lo ha omesso, così che il comportamento sia deliberato.

### `resultType` sconosciuto

`resultType` è un discriminatore. I risultati moderni del core usano `complete` o `input_required`. Un'estensione può aggiungere un altro valore solo quando la sua capability è stata annunciata. L'estensione Tasks, per esempio, può aggiungere `task` in quel contesto di capability negoziata.

Un discriminatore sconosciuto o non annunciato non può essere trattato in sicurezza come complete. Il client non conosce il ciclo di vita che scarterebbe. Rifiutalo.

Quindi la stessa risposta grezza può contenere un campo sconosciuto accettabile e un tipo di risultato sconosciuto inaccettabile. Testa entrambi i casi.

Il discriminatore è solo il primo livello. Dopo di esso valida il payload specifico del metodo. Un risultato `tools/list` complete richiede un array `tools` i cui descrittori abbiano nomi univoci e non vuoti, descrizioni utili e valori `inputSchema` con radice di tipo object. Un risultato `task` è valido solo per un `tools/call` idoneo con la capability Tasks e richiede `taskId`, uno stato noto, timestamp di creazione e aggiornamento e `ttlMs`, più un intervallo di polling opzionale valido. Un risultato `completion/complete` complete richiede un oggetto `completion` con non più di 100 valori stringa, un `total` opzionale intero non negativo e non minore dei valori restituiti, e un `hasMore` opzionale booleano. Un `resultType` scritto correttamente non rende conforme un payload malformato.

## L'invariante delle notifiche

Una notifica JSON-RPC non ha `id`. Il ricevente non deve inviare una risposta JSON-RPC di successo o di errore.

Per una forma di notifica HTTP accettata, l'harness si aspetta un HTTP `202` con body vuoto. MCP `2026-07-28` non definisce notifiche core da client a server su Streamable HTTP. L'esempio usa una notifica di estensione del corso con namespace solo per testare l'invariante del serializzatore unidirezionale. Non presentarla come un nuovo metodo core.

Testa il serializzatore, non solo l'handler. Un handler può restituire `None` mentre un middleware lo avvolge in un oggetto di successo JSON. Cattura i byte finali in uscita (egress).

## Aggiungi un differenziale con l'SDK

Gli SDK spesso trasformano gli oggetti del wire in comodi tipi del linguaggio. È utile, ma un oggetto normalizzato non può dimostrare ciò che è stato ricevuto.

Per ogni fixture ad alto rischio, cattura:

1. Status, header e body grezzi della risposta, prima della decodifica dell'SDK.
2. Il valore restituito o l'eccezione normalizzati dall'SDK.
3. La proiezione semantica attesa per l'era scelta.
4. I campi sollevati, sintetizzati, rimossi o cambiati dall'SDK.

L'esempio consente la rimozione, solo lato SDK, della contabilità nota del wire come `resultType`, `_meta`, `ttlMs` e `cacheScope` mentre confronta il payload applicativo. Segnala come perso `futureHint` perché quel campo semantico sconosciuto è sparito.

Non assumere che ogni differenza sia un bug dell'SDK. Lo scopo è rendere visibile la trasformazione. Decidi se il tuo componente è un endpoint applicativo, che può ignorare un campo additivo, o un intermediario trasparente, che dovrebbe preservarlo.

Esegui il differenziale su ogni SDK e versione che distribuisci. Se due SDK normalizzano lo stesso transcript in modo diverso, la policy di release dovrebbe dire quale comportamento è accettabile, invece di scegliere a posteriori l'output più comodo.

## Cattura le evidenze del proxy

La maggior parte dei guasti MCP in produzione avviene attraverso più di un processo. Registra tre viste:

| Vista | Evidenza minima |
|---|---|
| Ingress | header della richiesta, body JSON-RPC, content type, route autenticata, ora di ricezione |
| Origin | header inoltrati e digest del body, status dell'origin, header e body della risposta |
| Egress | status, header e body visibili al client, ora di invio |

L'esempio rileva due trasformazioni comuni:

- un errore JSON-RPC HTTP 400 o 404 dell'origin diventa un generico 500 del proxy
- il body JSON-RPC in egress differisce dal body dell'origin

Aggiungi asserzioni specifiche del deployment per content type, `Accept`, compressione, SSE limitato alla richiesta, header di cache e correlazione delle trace. Cattura entrambi i lati della terminazione TLS quando la policy lo permette. Non registrare mai credenziali solo per dimostrare il percorso.

## Oscura prima che le evidenze lascino la memoria

L'oscuramento (redaction) fa parte delle operazioni di conformance, non è una pulizia da fare dopo. Applicalo prima della serializzazione, dell'hashing, dei log, degli artefatti di test o dei caricamenti dei fallimenti.

L'esempio converte i nomi delle chiavi in minuscolo e ne rimuove i separatori prima del confronto, poi sostituisce ricorsivamente i valori sotto chiavi come `Authorization`, `Cookie`, `Set-Cookie`, `X-Api-Key`, `accessToken`, `clientSecret`, `registrationAccessToken`, `token`, `password`, `secret` e `api_key`. La canonicalizzazione e la denylist devono usare la stessa forma, così le varianti camelCase, con trattini, con underscore e con punti non possono eludere la policy l'una dell'altra. Un collector di produzione dovrebbe aggiungere una policy sugli argomenti specifica per metodo, perché una chiave innocua come `query` può comunque contenere dati personali o regolamentati.

Calcola l'hash del bundle di evidenze oscurato. Conserva le acquisizioni grezze solo in un sistema approvato a breve durata, quando un'indagine specifica lo richiede. Un digest dimostra quale bundle oscurato ha guidato la decisione; non rivela il valore rimosso.

## Rendi health e rollback parte del gate

La conformance del protocollo è necessaria ma non sufficiente per una release. Un candidato conforme può comunque andare in timeout, perdere memoria o sovraccaricare una dipendenza.

Definisci una finestra di health prima del rollout:

- numero minimo di campioni
- tasso massimo di errori
- percentile massimo di latenza
- limiti di saturazione o di risorse
- durata dell'osservazione
- confronto con la baseline ammessa

Definisci anche prima del rollout le evidenze di rollback:

- l'esatta versione precedente
- il digest dell'evidenza di ammissione
- i pin SHA-256 dell'artefatto e del descrittore
- lo stato attuale nel Registry
- il risultato attuale di health
- la procedura di ripristino della route
- un'attestazione su quei campi esatti da parte di un'identità attendibile del release controller

Richiedi che il target di rollback sia verificato e sano prima della promozione, non solo dopo il fallimento del candidato. Una release riuscita senza un percorso di recupero utilizzabile non è pronta per la produzione.

Se un candidato fallisce e il target di rollback non ha quelle evidenze, blocca il traffico invece di tirare a indovinare. «Torna a quello che c'era» non è un controllo operativo.

Non ridurre la prontezza a controlli di truthiness come una versione non vuota, `healthy: "yes"` o una stringa di evidenza arbitraria. L'esempio richiede tipi esatti, uno stato active, tre digest SHA-256, un firmatario attendibile e un'attestazione HMAC-SHA-256 valida sull'intero payload di rollback. La sua chiave di demo deterministica è una fixture non segreta. In produzione, inietta al confine di release una chiave protetta, il risultato di una verifica KMS o un verificatore di attestazioni a chiave pubblica.

Il gate di release rifiuta anche evidenze vuote di transcript, differenziale SDK o proxy. Ogni fonte deve portare digest di evidenza validi. Una finestra di health verde non può riempire un confine che non è mai stato osservato.

## Costruiscilo

Esegui l'harness con la sola libreria standard:

```bash
cd phases/13-tools-and-protocols/31-mcp-conformance-versioning-and-operations
python3 code/main.py
npx tsx code/main.ts
```

La demo esegue esattamente quindici transcript golden e negativi, compresi risultati di completion validi e malformati, confronta un risultato grezzo con una vista SDK, ispeziona un proxy che ha collassato un errore dell'origin, valuta l'health, autentica le evidenze di rollback e seleziona quel target.

Forma attesa:

```json
{
  "transcriptsPassed": 15,
  "transcriptsTotal": 15,
  "sdkDroppedFields": ["futureHint"],
  "proxyIssues": [
    "proxy collapsed a protocol error into HTTP 500",
    "proxy changed the origin JSON-RPC body"
  ],
  "releaseAction": "rollback",
  "evidenceDigest": "..."
}
```

Leggi `code/main.py` in quest'ordine:

1. `validate_request()` applica le regole di richiesta e header specifiche per era.
2. `validate_result()` separa i discriminatori legacy mancanti, i valori moderni validi, le estensioni e i valori sconosciuti.
3. `select_era()` implementa la policy strict e il fallback limitato.
4. `run_transcript()` valuta le fixture golden e negative.
5. `compare_sdk_view()` espone le differenze di normalizzazione.
6. `inspect_proxy()` confronta le evidenze di ingress, origin ed egress.
7. `redact()` rimuove i segreti evidenti prima dell'hashing delle evidenze.
8. `rollback_evidence_ready()` valida i campi esatti dei pin e l'attestazione di release attendibile.
9. `ReleaseGate.evaluate()` unisce evidenze non vuote di conformance, SDK, proxy, health e rollback.

## Usalo

Esegui l'harness in quattro punti:

1. A ogni modifica dell'implementazione, con un adapter di test in-process.
2. Sui binari client e server compilati, sul transport reale.
3. Attraverso il proxy o gateway deployato, in un ambiente di staging.
4. Durante il rollout canary, con evidenze live di health e rollback.

Mantieni gli stessi nomi di caso stabili tra i livelli. `negative-header-body-mismatch` dovrebbe significare lo stesso invariante nei report di unit, end-to-end, proxy e canary. Il digest dell'evidenza sarà diverso perché il confine è cambiato; il requisito no.

Conserva gli schemi delle fixture nel controllo di versione. Conserva le evidenze oscurate delle esecuzioni nel tuo sistema di release. Conserva le acquisizioni grezze a breve durata solo sotto i controlli di accesso degli incidenti.

## Laboratorio interattivo

### Lab A: dimostra il confine tra ere

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/31-mcp-conformance-versioning-and-operations/code
python3 -q
```

Esegui:

```python
from main import *
validate_result({"tools": []}, "legacy")
validate_result({"tools": []}, "modern")
```

La chiamata legacy deduce `complete`. La chiamata modern solleva `ProtocolViolation`. Ora testa il fallback:

```python
select_era({"kind": "timeout"}, "fallback")
select_era(
    {"kind": "timeout"},
    "fallback",
    legacy_allowed=True,
    legacy_evidence={"kind": "initialize_success", "protocolVersion": LEGACY_VERSION},
)
select_era({"kind": "jsonrpc_error", "code": -32021}, "fallback")
```

Il primo timeout fallisce in modo chiuso (fail closed) perché il silenzio non è evidenza di legacy. La seconda chiamata sceglie legacy solo perché la configurazione lo consente ed è stato osservato un risultato di inizializzazione legacy valido. L'errore riconosciuto di capability mancante dimostra il ramo moderno.

### Lab B: campo additivo contro discriminatore

```python
validate_result({"resultType": "complete", "tools": [], "futureHint": True}, "modern")
validate_result({"resultType": "future_mode", "tools": []}, "modern")
```

Il primo risultato preserva `futureHint`. Il secondo viene rifiutato perché il discriminatore del ciclo di vita è sconosciuto.

### Lab C: ispeziona una trasformazione dell'SDK

```python
compare_sdk_view(
    {"resultType": "complete", "tools": [], "futureHint": {"mode": "new"}},
    {"tools": []},
)
```

Decidi se il tuo componente può ignorare `futureHint` o deve inoltrarlo. Scrivi quella scelta nella policy di release. Non cancellare in silenzio il differenziale.

### Lab D: ripara il proxy

Modifica lo scambio della demo in modo che l'egress preservi lo status e il body dell'origin. Esegui di nuovo `python3 main.py`. I problemi del proxy dovrebbero sparire, ma il differenziale SDK blocca ancora la promozione. Poi includi `futureHint` nella vista SDK e osserva l'azione cambiare in `promote` quando ogni fonte di evidenza passa.

## Laboratorio pratico

Aggiungi all'harness i transcript SSE limitati alla richiesta.

Requisiti:

- Cattura lo status della risposta, il content type, gli eventi SSE ordinati e la terminazione dello stream.
- Dimostra che ogni evento JSON-RPC ha un risultato o un errore valido e specifico per l'era.
- Aggiungi un caso negativo per un proxy che mette in buffer l'intero stream prima di inoltrarlo.
- Aggiungi un caso negativo per un evento SSE il cui id JSON-RPC differisce da quello della richiesta.
- Oscura i dati degli eventi prima di scrivere le evidenze.
- Includi nella finestra di health la durata dello stream, la latenza del primo evento e il numero di eventi.
- Fai in modo che il gate di release scelga solo un target di rollback con evidenze quando lo stream fallisce.

Successo significa che lo stesso caso viene eseguito direttamente e attraverso il proxy, con un report che identifica il confine esatto che ha cambiato il comportamento.

## Artefatto fornito

Questa lezione include `outputs/skill-mcp-conformance-release-gate.md`. Usalo per trasformare una modifica a server, client, gateway o SDK in una matrice di conformance versionata e in una decisione di release. L'artefatto richiede evidenza grezza del wire, casi negativi, scelta esplicita dell'era, differenziali SDK, prova del proxy, oscuramento, soglie di health ed evidenze di rollback.

## Verificalo

Esegui la demo e la suite deterministica:

```bash
cd phases/13-tools-and-protocols/31-mcp-conformance-versioning-and-operations
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

La verifica deve dimostrare che:

- ogni transcript golden e negativo incluso raggiunge l'esito atteso
- le richieste moderne richiedono le chiavi di metadati esatte con namespace
- i nomi degli header HTTP sono confrontati senza distinguere maiuscole e minuscole e i valori `Mcp-Name` codificati sono decodificati in modo esatto
- la mancata corrispondenza tra header e body restituisce il codice di mismatch moderno
- versione della risposta, ID, esclusività tra result ed error, forma dell'errore e mappatura HTTP sono validati
- i requisiti di payload specifici del metodo per tool-list, task e completion sono applicati
- ogni `HeaderMismatch` osservato richiede una vera risposta JSON-RPC HTTP 400 con `-32020`
- gli spazi grezzi in `Mcp-Name` sono rifiutati mentre gli spazi codificati esattamente con sentinel fanno round-trip
- un `resultType` mancante è valido solo nell'era legacy scelta
- i campi additivi sopravvivono alla validazione grezza mentre i tipi di risultato sconosciuti falliscono
- i tipi di risultato delle estensioni richiedono la capability annunciata
- gli errori moderni riconosciuti non causano mai il fallback legacy
- le notifiche non producono alcuna risposta JSON-RPC
- la rimozione della contabilità dell'SDK e la perdita di campi semantici sono distinte
- il collasso degli errori del proxy viene rilevato e le credenziali sono oscurate ricorsivamente tra varianti camelCase e con separatori
- la promozione richiede evidenze non vuote di transcript, SDK, proxy e operative sane
- sia la promozione sia il rollback richiedono un target di rollback autenticato, fissato, active e sano

## Modalità di guasto in produzione

| Guasto | Che cosa riporta il test debole | Che cosa deve dimostrare l'harness |
|---|---|---|
| L'SDK sintetizza un discriminatore mancante | «tools/list è passato» | Il risultato moderno grezzo non aveva `resultType` ed è non valido |
| Il client fa downgrade dopo `-32021` | «il retry legacy ha funzionato» | Un errore moderno riconosciuto vieta il fallback |
| Un tipo di risultato sconosciuto è trattato come complete | «la risposta è stata analizzata» | Il discriminatore di ciclo di vita non annunciato viene rifiutato |
| Il proxy autorizza un tool e l'origin ne esegue un altro | «la richiesta ha raggiunto il server» | `Mcp-Name` è uguale al nome di routing nel body a ogni hop |
| L'harness lancia un'eccezione prima di leggere la risposta del server | «il test di header mismatch è passato» | La risposta HTTP 400 e JSON-RPC `-32020` è catturata e validata |
| Il proxy trasforma un 400 dell'origin in un generico 500 | «errore upstream» | Gli status e i body JSON-RPC di origin ed egress sono preservati |
| Il middleware delle notifiche emette `{result: null}` | «l'handler ha restituito none» | Il body finale in egress è vuoto e non esiste alcuna risposta JSON-RPC |
| L'SDK rimuove un campo additivo | «gli oggetti tipizzati coincidono» | Le viste grezza e normalizzata mostrano il campo esatto perso |
| Un artefatto di fallimento rivela un bearer token | «bundle di debug caricato» | L'oscuramento è avvenuto prima di hashing, logging o caricamento |
| Lo stile di una chiave di credenziale elude l'oscuramento | «la denylist contiene api_key» | Le varianti camelCase e con separatori condividono un'unica forma canonica della denylist |
| Il canary non ha campioni ma sembra sano | «zero errori» | Il numero minimo di campioni è imposto |
| Il rollback sceglie una build sconosciuta | «deployment precedente ripristinato» | Versione target, digest di ammissione, pin, stato e health sono presenti |

## Regola operativa

Testa i byte che invii, i byte che ogni intermediario inoltra, la semantica che ogni SDK espone e le evidenze che le operazioni useranno sotto pressione. La compatibilità è un ramo esplicito. Il rollback è un'azione di release basata sulle evidenze. Nessuno dei due dovrebbe essere un effetto collaterale accidentale di un parser permissivo.

## Letture consigliate

- [MCP 2026-07-28 base protocol](https://modelcontextprotocol.io/specification/2026-07-28/basic)
- [MCP version negotiation](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning)
- [MCP Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)
- [Official MCP conformance project](https://github.com/modelcontextprotocol/conformance)
