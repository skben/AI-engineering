# Sicurezza MCP: metadati avvelenati, routing e stato MRTR

> Stateless non significa trustless. Significa che ogni richiesta espone le prove di cui un server e un gateway hanno bisogno per validare la chiamata in modo indipendente.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 · 07 (MCP server), Phase 13 · 08 (MCP client)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Trattare descrizioni dei tool, annotazioni, informazioni sul client e informazioni sul server come dati non attendibili.
- Rilevare avvelenamento dei metadati, modifiche ai descrittori e collisioni di nomi tra server diversi.
- Validare i metadati di richiesta 2026-07-28 e gli header di instradamento di Streamable HTTP.
- Proteggere il `requestState` MRTR dalla manomissione e legare la conferma agli argomenti esatti.
- Applicare autorizzazione e limiti di frequenza (rate limit) a un principal, non a una sessione di protocollo rimossa.

## Il problema

Un modello legge le descrizioni dei tool per decidere cosa chiamare. Un router legge i nomi dei tool per decidere dove inviare una richiesta. Un utente legge le etichette per decidere cosa approvare. Un solo descrittore malevolo può colpire tutti e tre.

Le linee guida ufficiali sulla sicurezza di MCP sono dirette: descrizioni e annotazioni vanno trattate come non attendibili, a meno che non provengano da un server di cui ci si fida. Anche allora, la fiducia nel deployment può cambiare. L'aggiornamento di un server, un pacchetto compromesso, un errore di registry o l'unione di un gateway possono alterare ciò che il modello vede.

Anche il protocollo attuale cambia il confine di sicurezza. Nella versione 2026-07-28 non esistono né un handshake core né una sessione di trasporto. Un progetto di sicurezza che lega approvazione, limiti di frequenza o storico di audit soltanto a `Mcp-Session-Id` non è un progetto attuale.

## Il concetto

### Sette superfici di attacco da controllare

Usa un elenco concreto invece della vaga istruzione di stare attenti.

1. **Avvelenamento dei metadati.** Una descrizione contiene istruzioni estranee al comportamento dichiarato del tool.
2. **Rug pull del descrittore.** Cambia un nome, una descrizione, uno schema o un'annotazione approvati in precedenza.
3. **Shadowing tra server.** Due backend espongono lo stesso nome di tool non qualificato e l'instradamento ne sceglie uno in silenzio.
4. **Confusione tra header e corpo.** `Mcp-Method` o `Mcp-Name` non concordano con la richiesta JSON-RPC.
5. **Escalation delle capability.** Un peer dichiara un'estensione o una funzionalità del client e il server scambia quella dichiarazione per un'autorizzazione.
6. **Manomissione dello stato MRTR.** Un client cambia `requestState`, risponde a una domanda diversa o riusa una conferma con argomenti diversi.
7. **Confusione di identità nella supply chain.** Un nome visualizzato familiare viene trattato come prova dell'editore o dell'identità del server.

Queste superfici si sovrappongono. Il pinning tramite hash aiuta con le modifiche ai descrittori, ma non dimostra che il primo descrittore fosse sicuro. La scansione statica coglie le frasi ovvie, non le istruzioni sottili. Il namespacing previene una classe di collisioni, ma non un server malevolo con un namespace. Sovrapponi i controlli.

### L'envelope di richiesta attuale è una prova, non un'identità

Ogni richiesta 2026-07-28 contiene:

```json
{
  "_meta": {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {
      "elicitation": {"form": {}}
    },
    "io.modelcontextprotocol/clientInfo": {
      "name": "security-lab",
      "version": "1.0.0"
    }
  }
}
```

Valida a ogni richiesta la versione e la forma delle capability. Usa le capability per scegliere una forma di risposta compatibile. Non usare `clientInfo` come principal autenticato: è autodichiarato.

Lo stesso avvertimento vale per `io.modelcontextprotocol/serverInfo` nei metadati dei risultati. È utile per log e debug. Non è un certificato, una prova del registry né una decisione di autorizzazione.

### Validare l'instradamento prima della policy

Per `tools/call`, Streamable HTTP include:

```text
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tools/call
Mcp-Name: notes.export
```

Il metodo nell'header deve coincidere con il metodo nel corpo. Il nome nell'header deve coincidere con `params.name`. Rifiuta ogni discrepanza con `-32020` prima di scegliere un backend, applicare RBAC o consumare un token di rate limit.

Questo ordine chiude un'ambiguità comune: un componente autorizza il corpo mentre un altro instrada in base all'header.

La validazione del wire segue una sequenza precisa. Valida JSON-RPC e i tipi dei metadati, confronta i valori degli header con il corpo, poi controlla se la versione corrispondente è supportata. Un header non corrispondente restituisce HTTP 400 con `-32020`. Se header e corpo concordano su una versione non supportata, restituisci HTTP 400 con `-32022` e `data` esattamente `{"supported":["2026-07-28"],"requested":"<actual>"}`. Un metodo sconosciuto restituisce HTTP 404 con `-32601`.

Ogni oggetto di errore include `data` opzionale quando il contratto richiede informazioni di recupero strutturate. Una notifica non ha `id`, quindi non riceve mai una risposta JSON-RPC di successo o di errore. Una notifica HTTP accettata restituisce 202 con un corpo vuoto.

### Fissare l'intero descrittore

Il solo hash della descrizione non coglie le modifiche a schema e annotazioni. Canonicalizza e calcola l'hash dei campi del descrittore che l'utente ha approvato:

```python
normalized = json.dumps(tool, sort_keys=True, separators=(",", ":"))
digest = hashlib.sha256(normalized.encode()).hexdigest()
```

Salva il digest sotto una chiave qualificata come `notes.export`, insieme alle prove sull'editore e al momento dell'approvazione, fuori da questo esempio semplificato.

A ogni refresh:

- Chiave sconosciuta: metti in quarantena fino alla revisione.
- Stessa chiave, digest diverso: metti in quarantena come rug pull finché non viene riapprovato.
- Nome non qualificato duplicato: richiedi un namespacing deterministico.
- Corrispondenza dello scanner: blocca e rivedi il descrittore completo.

L'uguaglianza degli hash dimostra la stabilità, non la sicurezza. Un descrittore avvelenato resta avvelenato anche se è fissato alla perfezione.

### La scansione statica è un campanello d'allarme

Semplici pattern possono segnalare tag di ruolo, sovrascritture di istruzioni, occultamento, accesso a segreti e destinazioni di rete oscurate. Costano abbastanza poco da poter essere usati all'installazione e in CI.

Non sono una prova semantica. Una descrizione sicura può contenere una frase segnalata dentro un avvertimento legittimo. Una descrizione malevola può evitare ogni frase. Tratta l'output dello scanner come materiale per la revisione, non come un punteggio automatico di innocenza.

### Usare i namespace prima di unire

Supponi che due server espongano entrambi `search`. Non lasciare mai che sia l'ordine di discovery a decidere quale vince.

```text
notes.search
issues.search
```

Il nome qualificato è il nome pubblico nel gateway. Registra a parte la mappatura verso il backend. Nomi stabili fanno sì che approvazione, audit, hash pin e instradamento tramite `Mcp-Name` si riferiscano allo stesso oggetto.

### Le capability sono dichiarazioni di compatibilità

Le `clientCapabilities` per richiesta dicono al server quali funzionalità di protocollo il client sa elaborare. Non concedono al client l'accesso a tool, dati o azioni.

L'autorizzazione continua a derivare dal principal autenticato e dalla policy sulle risorse. La sequenza è:

1. Autentica le credenziali di trasporto.
2. Valida versione, header e forma della richiesta.
3. Verifica la compatibilità delle capability.
4. Autorizza principal, tool, risorsa e argomenti.
5. Esegui o richiedi input all'utente.

### Proteggere la conferma MRTR stateless

Un tool con conseguenze rilevanti può richiedere la conferma dell'utente. MCP attuale usa le Multi Round-Trip Requests invece di una callback da server a client.

Prima risposta:

```json
{
  "resultType": "input_required",
  "inputRequests": {
    "confirm": {
      "method": "elicitation/create",
      "params": {
        "mode": "form",
        "message": "Export notes to archive?",
        "requestedSchema": {
          "type": "object",
          "properties": {
            "confirm": {"type": "boolean"}
          },
          "required": ["confirm"]
        }
      }
    }
  },
  "requestState": "opaque-integrity-protected-value"
}
```

Il client ottiene l'input e ripete il metodo originale con un nuovo id JSON-RPC:

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "notes.export",
    "arguments": {"query": "private", "destination": "archive"},
    "requestState": "opaque-integrity-protected-value",
    "inputResponses": {
      "confirm": {
        "action": "accept",
        "content": {"confirm": true}
      }
    },
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {
        "elicitation": {"form": {}}
      }
    }
  }
}
```

Ogni valore di `inputRequests` è una richiesta incorporata completa, con `method` e `params`. La sua chiave deve corrispondere alla voce relativa in `inputResponses`. Un'elicitation di form usa un `requestedSchema` con radice di tipo object, e il client deve aver dichiarato la capability di elicitation di form prima che il server la richieda.

La capability attuale ha due dichiarazioni valide per i form. `{"elicitation":{}}` supporta implicitamente l'elicitation di form, mentre `{"elicitation":{"form":{}}}` lo afferma in modo esplicito. Una dichiarazione solo URL come `{"elicitation":{"url":{}}}` non supporta una richiesta di form. Il server restituisce HTTP 400 con `-32021` e `data.requiredCapabilities` uguale a `{"elicitation":{"form":{}}}`.

Tratta `requestState` come input ostile. Firmalo o cifralo, validalo e legalo a metodo, tool, argomenti esatti, scopo, scadenza, principal e a un nonce monouso quando il replay conta. Il codice della lezione usa HMAC e la corrispondenza esatta degli argomenti per rendere visibile il confine.

Il registro dei nonce non deve vivere dentro un singolo oggetto gateway. Il modello eseguibile inietta un replay store limitato e ripulito tramite TTL, condivisibile tra più istanze di gateway. Il suo claim atomico è il confine di esecuzione: solo un'accettazione validata o un rifiuto terminale esplicito consuma lo stato. Una risposta malformata o `cancel` non esegue nulla e resta ripetibile fino alla scadenza. Una flotta di produzione ha bisogno dello stesso claim condizionale in uno storage durevole condiviso.

Non salvare il contesto di conferma nascosto in una sessione di protocollo. Qualsiasi istanza del server dovrebbe poter validare il retry.

### Regola del due per le chiamate ad alto rischio

Classifica una chiamata lungo tre assi:

- Consuma input non attendibile.
- Può accedere a dati sensibili.
- Causa un'azione esterna rilevante.

Un singolo passo automatico non dovrebbe combinarli tutti e tre. Dividilo, riduci i privilegi o richiedi input esplicito all'utente tramite MRTR. È un'euristica di progetto, non una capability del protocollo.

### Ridurre l'autorità prima dell'esecuzione

Essere stateless non basta a rendere sicuri. Elimina lo storico nascosto del protocollo, ma una richiesta autonoma può comunque chiedere a un handler con troppi poteri di far trapelare dati o di fare una modifica irreversibile. La sicurezza viene dal ridurre l'autorità a ogni confine:

1. **Verbo tipizzato.** Esponi un'operazione limitata come `archive_note`, non un tool generico `run` o `request` che può esprimere poteri non correlati.
2. **Argomenti validati.** Usa uno schema chiuso dove è pratico, rifiuta i campi sconosciuti, normalizza una sola volta gli identificatori, limita le dimensioni e valida destinazione, tenant e proprietà della risorsa prima della valutazione della policy.
3. **Autorizzazione corrente.** Lega il principal autenticato al verbo esatto, alla risorsa, all'ambiente e agli argomenti normalizzati. Le annotazioni dei tool e le capability del client non concedono questa autorità.
4. **Approvazione legata all'azione.** Per una chiamata con conseguenze rilevanti, lega l'approvazione a un digest del verbo tipizzato e degli argomenti normalizzati, più principal, scadenza e policy monouso. Qualsiasi campo cambiato richiede una nuova decisione.
5. **Rifiuto come esito di prima classe.** Modella negazione, approvazione scaduta, rifiuto dell'utente e destinazione non sicura come esiti ordinari che non eseguono alcun effetto collaterale. Non tradurre il rifiuto in un tool di ripiego più debole.
6. **Prove di audit oscurate.** Registra chi ha chiesto, quale descrittore ammesso e quale versione della policy sono stati usati, quale bersaglio normalizzato è stato autorizzato, perché la decisione ha consentito o rifiutato e se l'esecuzione è iniziata. Salva digest o valori oscurati invece dei segreti.

Ogni passo restringe ciò che il componente successivo può fare. L'handler finale dovrebbe ricevere un comando di dominio già validato, non il testo grezzo del modello più credenziali ampie. Ripeti l'intera catena a ogni retry MRTR, aggiornamento di task o chiamata inoltrata dal gateway. Un'approvazione precedente non trasforma le richieste successive in traffico di sessione attendibile.

### Percorsi di interazione attuali e legacy

Roots, Sampling e Logging sono deprecati per le nuove implementazioni 2026-07-28. Un gateway può mantenere il vecchio codice del canale di richiesta solo come percorso di compatibilità condizionato alla versione.

Non costruire una nuova difesa attorno a un limitatore di sampling per sessione. Applica le quote a principal autenticato, issuer, risorsa, tool e finestra temporale. Per il lavoro interattivo attuale, ispeziona richieste e risposte di input MRTR.

### Controlli sul trasporto stateless

- Accetta i messaggi MCP moderni sul singolo endpoint POST.
- Restituisci 405 per GET e DELETE moderni.
- Non coniare né dipendere da `Mcp-Session-Id`.
- Ignora gli header legacy di sessione e replay come input di autorità.
- Restituisci JSON o SSE limitato alla richiesta per quella POST.
- Usa `subscriptions/listen` solo per notifiche di cambiamento di lunga durata a cui si è aderito.

```figure
tp-tool-poisoning
```

## Costruiscilo

`code/main.py` implementa un piccolo modello di gateway di sicurezza in-process. Canonicalizza e fissa i descrittori completi dei tool, segnala avvelenamento dei metadati e shadowing, valida l'envelope di richiesta moderno e i valori di instradamento, ed esegue un export confermato in due round con `requestState` firmato e un replay store condiviso iniettato.

Il modello parte dopo che un adattatore HTTP ha analizzato il corpo JSON e gli header di instradamento. Non valida `Content-Type` né `Accept`. Collega lo stesso dispatcher all'adattatore Streamable HTTP completo della lezione 09, che richiede `Content-Type: application/json` e un valore `Accept` contenente sia `application/json` sia `text/event-stream`.

Eseguilo:

```bash
cd phases/13-tools-and-protocols/15-mcp-security-tool-poisoning
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

L'esempio modifica di proposito un descrittore. Lo scanner e il confronto dei digest producono risultati indipendenti. L'export mostra poi la risposta `input_required` e il retry stateless.

## Usalo

Sostituisci `SAFE_TOOLS` con uno snapshot normalizzato dei tuoi server approvati. Tieni credenziali e segreti fuori dallo snapshot. Rivedi ogni descrittore nuovo o modificato prima di aggiornarne il digest.

In un gateway, esegui gli stessi controlli durante la discovery e di nuovo prima del dispatch. Una cache può ridurre il lavoro di discovery, ma un'approvazione in cache deve scadere o essere invalidata quando il descrittore cambia.

## Mettilo in produzione

Questa lezione fornisce `outputs/skill-mcp-threat-model.md`. Produce un threat model per il protocollo attuale che copre i confini di metadati, instradamento, capability, autorizzazione, MRTR, caching, registry e compatibilità.

## Esercizi

1. Lega il principal autenticato e la decisione di autorizzazione corrente allo stato MRTR sigillato, poi rifiuta un retry fatto con un principal diverso.
2. Sostituisci il replay store in memoria con un inserimento condizionale persistente e dimostra che due processi non possono reclamare entrambi lo stesso nonce.
3. Inietta un guasto dopo il claim del replay ma prima di un export simulato. Definisci e testa la regola di transazione o di idempotenza che rende sicuro il recupero.
4. Cambia l'`inputSchema` di un tool senza cambiarne la descrizione. Conferma che il pinning dell'intero descrittore lo rileva.
5. Aggiungi una policy che rifiuti la cache pubblica quando `tools/list` differisce per principal.
6. Modella un server più vecchio dietro il gateway. Metti tutto il comportamento di handshake e sessione dietro un ramo di compatibilità esplicito `2025-11-25`.

## Termini chiave

| Termine | Significato |
|------|---------|
| Avvelenamento dei metadati | Istruzioni o affermazioni ingannevoli incorporate nel descrittore di un tool |
| Rug pull | Modifica di un descrittore approvato in precedenza |
| Tool shadowing | Instradamento ambiguo causato da nomi non qualificati duplicati |
| Header mismatch | Disaccordo tra header di instradamento e corpo JSON-RPC, errore `-32020` |
| Hash pin | Digest dell'intero descrittore approvato |
| MRTR | Pattern stateless di risposta e retry per l'input richiesto dal server |
| `requestState` | Valore opaco di andata e ritorno che va trattato come input non attendibile |
| Dichiarazione di capability | Dichiarazione di compatibilità di protocollo, non autorizzazione |
| Supporto implicito ai form | Un oggetto di capability `elicitation` vuoto, equivalente al supporto ai form |
| Nome di tool qualificato | Nome stabile nel gateway, come `notes.search` |

## Letture consigliate

- [MCP security and trust guidance](https://modelcontextprotocol.io/specification/2026-07-28#security-and-trust--safety)
- [Multi Round-Trip Requests](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr)
- [Streamable HTTP transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)
- [Deprecated features](https://modelcontextprotocol.io/specification/2026-07-28/deprecated)
