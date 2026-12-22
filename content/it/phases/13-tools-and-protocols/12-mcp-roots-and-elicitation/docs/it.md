# Scope esplicito ed elicitation stateless

> I Roots sono deprecati in MCP 2026-07-28 e non sono mai stati una sandbox di sicurezza. Metti lo scope in argomenti dei tool o in URI di risorse visibili, autorizzalo sul server e usa MRTR quando un tool ha davvero bisogno di input dall'utente. L'utente vede la decisione, il modello vede l'handle e qualsiasi istanza del server può elaborare il retry.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 · 07 (MCP server), Phase 13 · 11 (stateless MRTR)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Sostituire i Roots deprecati con parametri di workspace espliciti, URI di risorse o configurazione del server.
- Separare gli hint di scope da autorizzazione, path containment e sandboxing a livello di sistema operativo.
- Consegnare `elicitation/create` in modalità form tramite un risultato MRTR `input_required`.
- Dichiarare il supporto all'elicitation nelle capability del client per singola richiesta e rifiutare le modalità non supportate.
- Validare `accept`, `decline` e `cancel` come esiti distinti.
- Legare la conferma di un'operazione distruttiva a un principal autenticato, agli argomenti originali, all'insieme di candidati e a una scadenza.

## Due problemi che sembrano simili

Un tool per le note riceve questa richiesta: "Delete the old TPS report."

Il server deve rispondere a due domande diverse.

1. Quale workspace può toccare questa operazione?
2. Quale delle tre note corrispondenti intendeva l'utente?

La prima riguarda scope e autorizzazione. La seconda è una disambiguazione interattiva. Mescolarle porta a design pericolosi, come trattare una cartella fornita dal client come prova che il chiamante può cancellare tutto ciò che contiene.

## I Roots sono una superficie di migrazione

Le revisioni precedenti di MCP permettevano a un client di dichiarare i Roots e di notificare al server quando l'elenco cambiava. I Roots erano indicazioni informative. Non limitavano ciò che il processo del server poteva leggere, non autorizzavano il chiamante e non creavano una sandbox a livello di sistema operativo.

MCP 2026-07-28 depreca `roots/list` e `notifications/roots/list_changed` per i nuovi design. Preferisci una di queste sostituzioni esplicite:

- Un argomento di tool `workspaceUri` o `directory` quando lo scope varia da chiamata a chiamata.
- Un URI di risorsa quando l'operazione ha già come bersaglio una risorsa.
- La configurazione del server quando un deployment possiede un solo workspace fisso.
- Una sandbox di processo o un filesystem jailed quando il codice deve essere tecnicamente incapace di uscire.

Se un'integrazione 2026-07-28 esistente ha ancora bisogno di `roots/list` durante la finestra di deprecazione, il server lo incorpora nell'`inputRequests` di MRTR. Non deve inviare una richiesta inversa live. È un adapter di migrazione: i nuovi handler dovrebbero accettare uno scope esplicito.

Il modello può vedere e ripetere un handle esplicito. Uno scope nascosto nella sessione di trasporto è più difficile da ispezionare, riprodurre, verificare e instradare.

### La regola dei tre livelli

Un URI esplicito non si autorizza da solo. Applica tutti e tre i livelli:

1. **Autorizzazione:** questo principal autenticato può usare questo workspace?
2. **Containment:** l'URI di destinazione normalizzato resta dentro il confine del workspace autorizzato?
3. **Sandbox:** il sistema operativo può comunque impedire a un server compromesso di uscire?

Il server eseguibile mantiene una allowlist di URI di workspace autorizzati, normalizza i percorsi con percent-encoding, controlla un vero confine tra componenti del percorso e ricontrolla il containment subito prima della cancellazione.

I controlli ingenui sul prefisso di stringa sono sbagliati:

```text
allowed:   file:///work/notes
attacker:  file:///work/notes-evil/secret.md
traversal: file:///work/notes/%2e%2e/private.md
```

Entrambi i percorsi ostili iniziano con una stringa fuorviante. Normalizza prima, poi confronta i componenti del percorso. Un server filesystem di produzione deve anche difendersi dalle race sui link simbolici e dalla semantica dei percorsi specifica della piattaforma.

## L'elicitation esiste ancora, ma la consegna è cambiata

L'elicitation è la feature attuale del client per raccogliere input dall'utente durante `tools/call`, `prompts/get` o `resources/read`. Il nome del metodo resta `elicitation/create`. Quello che è cambiato è la direzione del flusso sul wire.

Un server 2026-07-28 non invia una richiesta JSON-RPC inversa. Restituisce un `InputRequiredResult`:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "resultType": "input_required",
    "inputRequests": {
      "delete_choice": {
        "method": "elicitation/create",
        "params": {
          "mode": "form",
          "message": "Choose one matching note and confirm deletion.",
          "requestedSchema": {
            "type": "object",
            "properties": {
              "note_id": {
                "type": "string",
                "enum": ["note-3", "note-7", "note-14"]
              },
              "confirm": {"type": "boolean"}
            },
            "required": ["note_id", "confirm"]
          }
        }
      }
    },
    "requestState": "integrity-protected-delete-state"
  }
}
```

L'host mostra il form. L'utente può accettare, rifiutare esplicitamente o chiuderlo. Il client poi ripete il `tools/call` originale con un nuovo id:

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "notes_delete",
    "arguments": {
      "workspaceUri": "file:///Users/alice/Documents/Notes",
      "title": "TPS report"
    },
    "inputResponses": {
      "delete_choice": {
        "action": "accept",
        "content": {"note_id": "note-14", "confirm": true}
      }
    },
    "requestState": "integrity-protected-delete-state",
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {
        "elicitation": {"form": {}}
      }
    }
  }
}
```

Tra le due chiamate non c'è nessuna sessione di protocollo. Il server verifica lo stato restituito, valida la risposta rispetto allo schema atteso, controlla che la nota selezionata fosse nell'insieme di candidati firmato, ri-autorizza il workspace, ricontrolla il containment e solo allora cancella.

## La negoziazione delle capability avviene per richiesta

Un client che supporta l'elicitation in modalità form dichiara:

```json
{
  "io.modelcontextprotocol/clientCapabilities": {
    "elicitation": {"form": {}}
  }
}
```

Una capability di elicitation vuota, `"elicitation": {}`, resta equivalente al solo supporto form per compatibilità. Anche `"elicitation": {"form": {}}` esplicito supporta la modalità form. Una dichiarazione solo URL, `"elicitation": {"url": {}}`, no. Il server non deve incorporare una modalità assente dalle capability della richiesta corrente, anche se una richiesta precedente l'aveva dichiarata.

Ogni richiesta porta anche `io.modelcontextprotocol/protocolVersion`. Una versione mancante o non stringa restituisce `-32602`. Una stringa non supportata restituisce `-32022` con i dati esatti `supported` e `requested`. Un supporto all'elicitation mancante o solo URL restituisce `-32021` con `data.requiredCapabilities` impostato a `{"elicitation":{"form":{}}}`.

Un envelope senza `id` JSON-RPC è una notifica. Elaboralo senza emettere una risposta JSON-RPC di successo o di errore. Su Streamable HTTP, una notifica accettata riceve `202 Accepted` senza corpo.

`clientInfo` dovrebbe essere incluso per la diagnostica, ma è auto-dichiarato e non può identificare l'utente ai fini dell'autorizzazione.

Il server implementa `server/discover` e restituisce `supportedVersions`, le capability, `ttlMs` e `cacheScope` con `resultType: "complete"`. Per questo design moderno non dichiara i Roots. Dato che dichiara i tool, implementa anche il `tools/list` obbligatorio. Quel risultato restituisce il descrittore deterministico di `notes_delete`, un `inputSchema` di tipo object valido, i metadati di identità del server e hint di cache pubblici.

## Modalità form

La modalità form usa un JSON Schema ristretto, pensato per dialoghi usabili. La radice è un oggetto e le sue proprietà sono campi primitivi piatti o array enum supportati. Oggetti profondamente annidati e schemi di documento generici non appartengono a un dialogo di conferma.

Usa la modalità form per:

- scegliere uno tra più candidati;
- confermare un'operazione distruttiva;
- raccogliere preferenze non sensibili;
- raccogliere un piccolo numero di valori che deve decidere l'utente, non il modello.

Non usare la modalità form per password, API key, access token o credenziali di pagamento. Quei segreti passerebbero attraverso il client MCP e potrebbero finire nei log o nel contesto del modello.

Il server valida di nuovo il contenuto restituito. La validazione del form lato client migliora la UX ma non crea fiducia.

## Modalità URL

La modalità URL invia un URL web sicuro per un'interazione fuori banda:

```json
{
  "method": "elicitation/create",
  "params": {
    "mode": "url",
    "message": "Connect the report service to continue.",
    "url": "https://mcp.example.com/connect/report-service"
  }
}
```

Usala quando le informazioni sensibili devono andare direttamente a un flusso web controllato dal server, come l'autorizzazione di terze parti. Il client mostra la destinazione completa e ottiene il consenso prima di aprirla. Non deve fare il prefetch dell'URL.

Una risposta `accept` significa che l'utente ha accettato di aprire l'URL. Non dimostra che il flusso esterno sia stato completato. Al retry, il server controlla il proprio stato e o completa o restituisce un altro risultato `input_required`.

L'elicitation via URL non sostituisce l'autorizzazione tra client MCP e server MCP. Serve per un'interazione esterna che il server MCP deve eseguire per conto dell'utente. Il server deve legare l'utente del browser allo stesso principal autenticato che ha avviato l'operazione MCP.

## Rami di risposta

Tratta le azioni come decisioni di prodotto, non come alias:

| Azione | Significato | Comportamento sicuro del server |
|--------|-------------|---------------------------------|
| `accept` | L'utente ha inviato l'interazione | Valida il contenuto e prosegui |
| `decline` | L'utente ha rifiutato esplicitamente | Restituisci un esito di rifiuto completo, non di errore |
| `cancel` | L'utente ha chiuso o non ha potuto finire | Fermati in sicurezza e consenti un retry successivo |

Non interpretare mai un contenuto mancante come consenso. Non trasformare mai un decline in un ciclo di prompt ripetuti.

## Proteggere lo stato MRTR distruttivo

L'elenco dei candidati non può vivere solo in un prompt o in un valore Base64 non firmato. Un client controlla tutto ciò che rimanda indietro.

La lezione firma un payload di stato che contiene:

- il principal autenticato;
- il metodo di origine;
- il digest di `workspaceUri` e `title`;
- gli id delle note consentite mostrati nel form;
- la fase dell'operazione;
- una scadenza breve.

Prima della mutazione, il server controlla anche il record live della nota. Questo intercetta le race di cancellazione e un bersaglio spostato fuori dal workspace dopo la visualizzazione del form.

Per un'azione finanziaria monouso o irreversibile, il solo HMAC non impedisce che uno stato valido venga riprodotto entro la sua scadenza. Memorizza e consuma un nonce esattamente una volta in un replay store condiviso da ogni istanza dell'handler. La lezione inietta uno store limitato e ripulito per TTL e mantiene il suo claim atomico mentre esegue la cancellazione in memoria. Un database di produzione dovrebbe accoppiare il claim del nonce e la mutazione in una sola transazione o in un confine equivalente di scrittura condizionale.

Valida l'interazione prima di fare il claim del nonce. Una risposta malformata o un `cancel` non eseguono nessuna mutazione e lasciano lo stato ripetibile fino alla scadenza. Un `decline` esplicito è terminale, quindi la lezione consuma il nonce senza cancellare nulla.

```figure
t3-roots-boundary
```

## Costruiscilo

`code/main.py` dimostra un tool `notes_delete` moderno:

- `tools/list` restituisce un descrittore deterministico e cacheable con lo schema richiesto per workspace e titolo.
- Lo scope è un argomento `workspaceUri` esplicito.
- La configurazione del server autorizza quel workspace per il principal della lezione.
- La normalizzazione degli URI rifiuta la confusione sul prefisso e il traversal codificato.
- Ogni cancellazione distruttiva richiede l'elicitation in modalità form.
- L'elicitation viaggia dentro `resultType: "input_required"`.
- Il `requestState` firmato lega l'esatto elenco di candidati e gli argomenti originali.
- Un replay store iniettato rifiuta lo stesso stato accettato o declinato tra istanze di server diverse.
- Il retry usa un nuovo id di richiesta e restituisce `resultType: "complete"`.

Il data store è in memoria, così il comportamento del protocollo è facile da ispezionare. Le regole di sicurezza restano le stesse con un database.

## Usalo

Dalla radice del repository:

```bash
cd phases/13-tools-and-protocols/12-mcp-roots-and-elicitation/code
python3 main.py
npx tsx main.ts
python3 -m unittest discover tests -v
```

Checkpoint attesi:

- La discovery dichiara i tool senza Roots.
- La discovery dei tool restituisce `notes_delete` con `resultType`, identità del server e hint di cache.
- La richiesta con id `1` restituisce il form in `inputRequests.delete_choice`.
- La richiesta con id `2` restituisce lo stato firmato e completa la cancellazione.
- Un percorso con prefisso ingannevole e un percorso con traversal codificato falliscono entrambi il containment.
- Un titolo modificato non può riutilizzare lo stato di conferma originale.
- Un decline lascia la nota invariata.
- Due oggetti server che condividono note e stato di replay non possono eseguire entrambi la stessa conferma.
- Le dichiarazioni form vuota ed esplicita funzionano, mentre il supporto solo URL restituisce gli esatti requisiti form `-32021`.
- I fallimenti per versione non supportata usano l'esatta forma dei dati `-32022`.
- Una notifica senza id non produce nessuna risposta JSON-RPC.

## Mettilo in produzione

`outputs/skill-elicitation-form-designer.md` progetta lo scope esplicito, i controlli di autorizzazione, il form MRTR, i rami di risposta e il binding dello stato. Si rifiuta di trattare i Roots deprecati come una sandbox o di raccogliere segreti tramite la modalità form.

## Esercizi

1. Sostituisci il replay store in memoria con SQLite. Usa una transazione per fare il claim del nonce e cancellare la nota, poi dimostra che due processi non possono fare entrambi il commit.
2. Aggiungi la negoziazione della capability `url` e un flusso di setup fuori banda. Tieni le credenziali di terze parti fuori da `inputResponses`.
3. Sostituisci la mappa di note in memoria con un database SQLite temporaneo. Ricontrolla autorizzazione e containment dentro la transazione di mutazione.
4. Aggiungi una policy sui link simbolici per un'implementazione filesystem reale. Spiega perché il solo containment lessicale degli URI non può fermare un'evasione tramite symlink.
5. Progetta un adapter 2025-11-25 che mappi l'output dell'handler MRTR moderno sull'elicitation legacy avviata dal server. Tienilo isolato dall'handler attuale.

## Termini chiave

| Termine | Significato in 2026-07-28 |
|---------|---------------------------|
| Roots | Hint informativi deprecati sul workspace, non autorizzazione né sandboxing |
| Scope esplicito | Handle di workspace, directory o risorsa visibile negli argomenti della richiesta |
| Containment | Controllo normalizzato sui componenti del percorso che tiene un bersaglio dentro un confine |
| Elicitation | Feature del client per ottenere input dall'utente durante un'operazione MCP |
| Modalità form | Input utente strutturato in banda che usa uno schema piatto ristretto |
| Modalità URL | Interazione fuori banda per flussi sensibili o esterni |
| MRTR | Risultato stateless input-required seguito da un nuovo retry |
| `requestState` | Stato opaco restituito identico e verificato nell'integrità dal server |
| Decline | Rifiuto esplicito dell'utente |
| Cancel | Chiusura o interazione incompleta senza approvazione |

## Compatibilità legacy

Per un peer fissato a 2025-11-25, `roots/list`, `notifications/roots/list_changed` e l'`elicitation/create` live avviato dal server possono ancora esistere. Etichetta quell'adapter come legacy. Non permettere a un elenco di Roots legacy di aggirare l'autorizzazione del server e non portare assunzioni sulla sessione di protocollo dentro l'handler moderno.

## Letture consigliate

- [MCP 2026-07-28 Elicitation](https://modelcontextprotocol.io/specification/2026-07-28/client/elicitation)
- [MCP 2026-07-28 Multi Round-Trip Requests](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr)
- [MCP 2026-07-28 Roots deprecation](https://modelcontextprotocol.io/specification/2026-07-28/client/roots)
- [MCP 2026-07-28 server discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)
