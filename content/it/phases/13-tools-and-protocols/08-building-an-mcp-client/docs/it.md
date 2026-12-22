# Costruire un client MCP: discovery, routing e fallback dual-era

> Un client MCP moderno ripete il proprio contratto a ogni richiesta. La decisione di compatibilità più difficile è sapere quando un server vecchio è davvero vecchio e quando un server moderno sta segnalando un errore correggibile.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13, Lesson 07
**Time:** ~85 minutes

## Obiettivi di apprendimento

- Costruire ogni richiesta MCP `2026-07-28` con metadati aggiornati.
- Sondare i server stdio con `server/discover` e scegliere una versione supportata da entrambi.
- Autorizzare una sonda legacy limitata solo per peer esplicitamente in allowlist.
- Accettare un'era legacy solo dopo aver validato un risultato `initialize` positivo per una revisione supportata.
- Unire liste di tool deterministiche senza sovrascrivere in silenzio le collisioni.
- Instradare le chiamate al peer che possiede ciascun tool senza inventare sessioni di protocollo.

## Il problema

Un host di agent di solito parla con più di un server MCP. Deve scoprire ogni server, unire i cataloghi dei tool, risolvere i nomi duplicati, instradare le chiamate e riprendersi dai guasti di trasporto.

La revisione `2026-07-28` semplifica il regime stazionario perché ogni richiesta è autonoma. La compatibilità rende più sottile l'avvio. Un client può incontrare:

- un server moderno che supporta la versione preferita;
- un server moderno che restituisce un errore di versione o di header riconosciuto;
- un server legacy che non ha mai sentito parlare di `server/discover`;
- un server legacy che resta in silenzio finché non riceve `initialize`.

Trattare ogni errore della sonda come legacy è pericoloso. Una richiesta moderna malformata, un server sovraccarico, un processo morto e un server vecchio possono produrre tutti lo stesso timeout o la stessa chiusura della connessione. Questi segnali sono ambigui. Il client deve combinare l'intenzione esplicita dell'operatore con evidenza positiva di protocollo prima di scegliere l'era legacy.

## Il concetto

### Un peer, non una sessione di protocollo

Tieni un record di peer di trasporto per ogni processo o endpoint server:

- handle di trasporto o funzione di invio;
- era e versione del protocollo selezionate;
- ultime capacità del server scoperte;
- ultima lista deterministica di tool;
- id di richiesta pendenti per la correlazione;
- stato di salute del trasporto.

È contabilità del client. Non è stato di sessione di protocollo. Sull'MCP moderno il server riceve comunque versione e capacità correnti a ogni richiesta.

### Costruisci ogni richiesta moderna da zero

```python
def modern_request(request_id, method, params, version, capabilities):
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
        "params": {
            **params,
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": version,
                "io.modelcontextprotocol/clientCapabilities": capabilities,
                "io.modelcontextprotocol/clientInfo": CLIENT_INFO,
            },
        },
    }
```

Non attaccare i metadati una volta sola a un oggetto connessione dando per scontato che siano arrivati sul canale. Apponi e ispeziona la richiesta serializzata finale.

### Discovery moderna

`server/discover` restituisce versioni supportate, capacità del server, istruzioni, suggerimenti di cache e l'identità raccomandata del server. Un client sceglie la versione moderna più alta supportata da entrambi.

La discovery è facoltativa per un client solo moderno, ma su stdio è raccomandata. Alcuni server legacy accettano un'operazione prima dell'inizializzazione, quindi inviare per primo `tools/list` può produrre un successo ambiguo. `server/discover` crea un confine netto tra le ere.

### La sonda di compatibilità stdio

Un client stdio dual-era invia `server/discover` con i propri metadati moderni preferiti prima di qualsiasi altra richiesta. Ci sono tre classi di esito:

1. **DiscoverResult.** Il server è moderno. Scegli una versione supportata da entrambi e prosegui con i metadati per richiesta.
2. **Errore moderno riconosciuto.** Il server è moderno. Per `-32022`, scegli da `data.supported` e ritenta con un nuovo id di richiesta. Per errori di header o di capacità, correggi la richiesta. Non inviare `initialize`.
3. **Segnale ambiguo.** Un errore JSON-RPC non riconosciuto, un timeout, una chiusura della connessione o una risposta vuota non identificano un'era. Fallisci in modo chiuso a meno che quel peer esatto sia configurato per la compatibilità legacy.

Gli errori di protocollo moderni riconosciuti includono:

- `-32020` HeaderMismatch
- `-32021` MissingRequiredClientCapability
- `-32022` UnsupportedProtocolVersion

Gli errori moderni riconosciuti restano moderni anche quando il peer è nell'allowlist legacy. Una volta che un server dimostra di capire il vocabolario di errori moderno, inviare `initialize` sarebbe un downgrade.

Non trattare `-32601` come evidenza legacy positiva. Rende soltanto un peer esplicitamente in allowlist idoneo a una sonda legacy. La stessa regola vale per un timeout, una chiusura della connessione o una risposta vuota.

### L'allowlist è intenzione dell'operatore, non evidenza

La compatibilità legacy deve essere una proprietà esplicita della configurazione di un singolo peer fissato:

```python
client.add_server("archive", archive_transport, allow_legacy=True)
```

Lega quella scelta al comando o all'endpoint configurato. Non usare un carattere jolly che permetta a un server arbitrario di auto-assegnarsi una semantica più debole. Un peer senza `allow_legacy=True` fallisce dopo un esito ambiguo della discovery e non riceve mai `initialize`.

L'allowlist concede il permesso di sondare. Non seleziona l'era. Il client invia un solo `initialize` con una scadenza imposta dal trasporto, poi richiede tutto quanto segue:

- una risposta JSON-RPC `2.0` con l'id di richiesta corrispondente;
- esattamente un `result` e nessun `error`;
- un `protocolVersion` nell'insieme di revisioni legacy configurato dal client;
- un campo `capabilities` di tipo oggetto;
- un oggetto `serverInfo` con campi stringa `name` e `version` non vuoti.

Un timeout, una chiusura della connessione, una risposta di errore, un risultato malformato, un id non corrispondente o una revisione non supportata fanno fallire in modo chiuso. Solo un risultato positivo strutturalmente valido seleziona l'era legacy. Il codice passa `legacy_probe_timeout_ms` all'adattatore di trasporto; un vero adattatore stdio o HTTP deve far rispettare quella scadenza, non limitarsi a registrarla.

Metti in cache l'era selezionata per il peer di trasporto. Non sondare di nuovo prima di ogni chiamata.

### Il legacy è un ramo di compatibilità

Una volta che la sonda limitata restituisce evidenza legacy positiva e valida, il client usa la versione legacy selezionata esattamente come definita da quella revisione:

1. Verifica l'envelope della risposta e l'id di correlazione.
2. Verifica che la revisione negoziata sia nell'insieme legacy configurato.
3. Registra capacità e identità del server validate.
4. Invia `notifications/initialized` solo dopo che tutti i controlli sono superati.
5. Usa le forme di richiesta legacy per la durata di quel trasporto.

Questo ramo esiste per l'interoperabilità con peer noti. Non è il design predefinito per nuovi server o nuove richieste. Se il trasporto si riavvia o il suo endpoint cambia, scarta la cache dell'era del peer e negozia di nuovo.

### Scoprire e mettere in cache i tool

Per ogni peer attivo, chiama `tools/list`. Un risultato moderno include `resultType`, `ttlMs` e `cacheScope`. Rispetta il suggerimento di freschezza nel giusto contesto di autorizzazione. Recupera di nuovo dopo la scadenza o dopo un evento di modifica della lista a cui sei sottoscritto.

I client devono trattare l'assenza di `resultType` da un server legacy come `"complete"`. Non richiedere campi di cache moderni in una risposta di un'era negoziata precedente.

Il server dovrebbe restituire un ordinamento deterministico. Anche il client dovrebbe ordinare prima di unire, così l'ordine del registro locale non dipende dai tempi di avvio dei processi.

### Unione dei namespace a prova di collisione

Due server possono esporre entrambi `search`. Scegli una policy dichiarata:

1. **Prefisso in caso di collisione.** Tieni il primo nome canonico ed esponi le collisioni successive come `<server>/<tool>`.
2. **Rifiuto in caso di collisione.** Non caricare il duplicato e mostra un chiaro errore di configurazione.
3. **Sovrascrittura silenziosa.** Non usarla mai. Nasconde quale server riceve un'azione scelta dal modello.

Memorizza sia il nome canonico sia quello locale. Il modello vede il nome canonico. Il `tools/call` in uscita usa il nome locale dichiarato dal server proprietario.

### Instradare una chiamata

L'instradamento è una ricerca pura:

```text
canonical tool name
  -> peer name + local tool name
  -> new JSON-RPC request id
  -> modern request metadata or explicit legacy shape
  -> matching response id
```

Non inviare una chiamata quando il trasporto proprietario non è disponibile. Riconnetti o riavvia il trasporto, poi riesegui la discovery e `tools/list`. Le richieste moderne in volo perse su un trasporto interrotto si possono ritentare con un nuovo id JSON-RPC quando la policy di sicurezza dell'operazione lo consente.

### Notifiche e sottoscrizioni

Le modifiche moderne a liste e resource arrivano solo su uno stream `subscriptions/listen` aperto dal client. Il client invia il filtro delle notifiche, attende `notifications/subscriptions/acknowledged` e correla gli eventi con l'id della richiesta listen nei metadati della notifica.

In caso di disconnessione, apri una nuova richiesta listen e recupera di nuovo le liste o le resource rilevanti. Gli stream moderni non riprendono con `Last-Event-ID`.

### Nessuna richiesta avviata dal server

I server moderni non chiamano il client con richieste JSON-RPC indipendenti per sampling, elicitation o roots. Restituiscono `input_required`, e il client ritenta la richiesta originale dopo aver soddisfatto le richieste di input incorporate.

Non bloccare il lettore delle risposte del peer mentre soddisfi l'input. Conserva la correlazione e crea un nuovo id JSON-RPC per il nuovo tentativo.

```figure
tp-client-merge
```

## Usalo

`code/main.py` usa funzioni peer in-process così le decisioni di protocollo restano visibili. Si connette a due peer moderni e a un peer legacy intenzionalmente in allowlist, poi unisce e instrada i loro tool. Il callable di trasporto riceve un budget di timeout, così il ramo di compatibilità non può nascondere una sonda senza limiti.

```bash
cd code
python3 main.py
npx tsx main.ts
python3 -m unittest discover tests -v
```

I test dimostrano confini che le normali demo non colgono:

- le richieste moderne ripetono i metadati;
- `-32022` ritenta la discovery moderna senza inizializzazione;
- gli errori moderni riconosciuti non causano mai un downgrade, nemmeno per un peer in allowlist;
- timeout, chiusure della connessione, risposte vuote ed errori non riconosciuti non innescano `initialize` senza un'allowlist;
- un peer in allowlist diventa legacy solo dopo un risultato `initialize` valido e supportato;
- risultati legacy malformati e non supportati lasciano il peer non disponibile;
- un'era selezionata con successo viene messa in cache per la durata del trasporto.

## Mettilo in produzione

Questa lezione include `outputs/skill-mcp-client-harness.md`. Fornisce lo scheletro per l'apposizione dei metadati nelle richieste moderne, la negoziazione dell'era su stdio, l'unione deterministica dei namespace, l'instradamento e un ramo di compatibilità legacy che fallisce in modo chiuso.

## Esercizi

1. Fai restituire a un server finto `-32022` senza alcuna versione supportata da entrambi. Conferma che il client fallisca invece di inviare `initialize`.
2. Metti in allowlist un server legacy finto, fai andare in timeout la sua sonda `initialize` limitata e dimostra che il peer resta `unknown` e non disponibile.
3. Aggiungi liste di tool con `cacheScope: "private"` per due contesti di autorizzazione. Conferma che il client non condivida mai il risultato in cache di un contesto con l'altro.
4. Cambia la policy di collisione in rifiuto e fai fallire l'avvio con entrambi i nomi dei peer nell'errore.
5. Aggiungi un simulatore finito di `subscriptions/listen`. Alla perdita dello stream, riesegui listen con un nuovo id di richiesta e recupera di nuovo i tool.

## Termini chiave

| Termine | Significato |
|------|---------|
| Peer | Record lato client per un trasporto server e i dati che ha scoperto |
| Era del protocollo | Metadati moderni per richiesta oppure semantica di inizializzazione legacy |
| Sonda di discovery | `server/discover` iniziale usato per identificare l'era su stdio |
| Errore moderno riconosciuto | Errore che dimostra un comportamento moderno e vieta il fallback legacy |
| Allowlist legacy | Configurazione dell'operatore che consente una sonda di compatibilità limitata per un peer fissato |
| Evidenza legacy positiva | Risultato `initialize` valido e correlato per una revisione legacy esplicitamente supportata |
| Namespace unito | Nomi canonici dei tool tra tutti i peer attivi |
| Policy di collisione | Regola di prefisso o rifiuto per i nomi di tool duplicati |
| Cache dell'era | Comportamento moderno o legacy selezionato e memorizzato per un peer di trasporto |
| Recupero del trasporto | Riavviare o riconnettere, riscoprire, rielencare e ritentare in sicurezza con un nuovo id |

## Letture consigliate

- [MCP Specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/)
- [MCP Server Discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)
- [MCP stdio Transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio)
- [MCP Versioning](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning)
- [MCP Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
