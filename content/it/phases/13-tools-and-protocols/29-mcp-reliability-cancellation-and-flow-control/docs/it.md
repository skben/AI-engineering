# Affidabilità, cancellazione e controllo del flusso in MCP

> Un request ID correla un messaggio. Non rende sicuro un effetto collaterale, non ferma un worker e non protegge uno stream da un consumatore lento.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13, Lessons 09 and 13
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Implementa il segnale di cancellazione corretto per stdio e per Streamable HTTP.
- Risolvi le race tra completamento e cancellazione senza inviare messaggi dopo la cancellazione.
- Separa la cancellazione di una richiesta dalla semantica durevole di `tasks/cancel`.
- Costruisci le decisioni di retry a partire dagli effetti collaterali e da chiavi di idempotenza esplicite.
- Limita le code di progress preservando le risposte finali.
- Recupera gli stream tramite riconnessione, refetch e backoff con jitter.

## Il problema

Il percorso felice nasconde i bug più costosi dei sistemi distribuiti.

Un client chiama uno strumento. Il server avvia il lavoro. Arriva il progress. Un proxy mette in buffer lo stream. Il client raggiunge il timeout e si disconnette. Il server finisce un millisecondo dopo. Il client riprova con un nuovo id JSON-RPC. La mutazione viene eseguita due volte.

Ogni componente si è comportato correttamente in locale. Il sistema ha fallito a livello globale.

MCP definisce il comportamento dei messaggi e del trasporto, ma la tua applicazione resta responsabile di:

- budget di tempo;
- idempotenza di business;
- code limitate;
- classificazione dei retry;
- stato durevole dei task;
- policy di riconnessione e refetch.

Questa lezione costruisce queste decisioni dentro un simulatore deterministico. Non ci sono sleep, socket o errori casuali. Controlli direttamente l'ordine degli eventi di cancellazione. Un test con thread sincronizzati costringe due client del ledger a contendersi la stessa chiave di idempotenza.

## La cancellazione di una richiesta dipende dal trasporto

L'intento è lo stesso su ogni trasporto: il client non ha più bisogno di un risultato in corso. Il segnale sul filo è diverso.

### stdio

stdio usa un unico canale bidirezionale condiviso. Un client invia una notifica:

```json
{
  "jsonrpc": "2.0",
  "method": "notifications/cancelled",
  "params": {
    "requestId": 41,
    "reason": "User closed the operation"
  }
}
```

La notifica è fire-and-forget. Il server non emette alcuna risposta JSON-RPC a essa.

Il server dovrebbe interrompere il lavoro, liberare le risorse ed evitare di inviare una risposta per la richiesta cancellata. Può ignorare la cancellazione quando la richiesta è sconosciuta, già terminata o non può essere fermata in sicurezza.

Le notifiche di cancellazione malformate, sconosciute o relative a richieste già completate vengono ignorate. Trasformare queste race in nuovi errori creerebbe altre race.

### Streamable HTTP

Lo Streamable HTTP moderno dà a ogni richiesta la sua risposta HTTP o il suo stream di risposta SSE. Il client cancella chiudendo lo stream di risposta di quella richiesta.

Non fare POST di `notifications/cancelled` per una normale richiesta HTTP. La chiusura dello stream è il segnale di cancellazione.

Quando il server osserva la disconnessione, dovrebbe interrompere il lavoro e non deve inviare altri messaggi per quella richiesta.

### La cancellazione inviata dal server è limitata

Un server non usa `notifications/cancelled` per cancellare chiamate arbitrarie del client. Su stdio, la cancellazione inviata dal server è riservata alla terminazione di una richiesta `subscriptions/listen`. Tieni questo percorso separato dalla cancellazione ordinaria delle richieste del client.

## La cancellazione è una race

Due ordini di eventi sono entrambi validi.

### Vince la cancellazione

```text
request starts
client sends cancellation signal
server marks request cancelled
worker reaches completion
server suppresses the response
```

### Vince il completamento

```text
request starts
worker commits the result
server sends the response
cancellation arrives late
server ignores the late notification
```

Il client deve anche ignorare una risposta tardiva per una richiesta che ha già abbandonato. A causa della latenza di rete, nessuna delle due parti può dimostrare quale evento l'altra abbia osservato per primo.

```figure
mcp-reliability-race
```

Il `RequestCoordinator` della lezione memorizza un solo stato terminale. `complete()` non restituisce alcuna risposta dopo la cancellazione. Una cancellazione tardiva non può cambiare un record già completato.

## I timeout richiedono due orologi

Un solo timer di inattività non basta.

Usa due limiti:

1. **Idle timeout.** Per quanto tempo la richiesta può non produrre alcuna attività utile.
2. **Maximum timeout.** Il budget assoluto di tempo reale dall'inizio della richiesta.

Il progress può azzerare l'orologio di inattività. Non deve mai eliminare la scadenza massima.

```text
start: 0 ms
progress: 400 ms
progress: 800 ms
progress: 1200 ms
idle timeout: 500 ms
maximum timeout: 2000 ms
```

A 1500 ms la richiesta è ancora attiva, perché l'ultimo progress risale a soli 300 ms prima. A 2000 ms la scadenza massima la cancella, anche se un altro evento di progress è arrivato a 1999 ms.

Il progress è facoltativo. Un server può accettare un progress token e non emettere alcun aggiornamento. Non trasformare mai la presenza di un token in un timeout infinito.

I valori di progress MCP devono crescere. Le notifiche si interrompono dopo il completamento o la cancellazione. Applica un limite di frequenza al progress, così un worker veloce non può inondare il trasporto.

## La cancellazione di una richiesta non è `tasks/cancel`

Questi meccanismi risolvono cicli di vita diversi.

| Meccanismo | Bersaglio | Segnale | Cosa significa il successo |
|-----------|--------|--------|--------------------|
| Cancellazione di richiesta su stdio | Una RPC in corso | `notifications/cancelled` | Il client ha abbandonato la richiesta; il server dovrebbe fermarsi, se praticabile |
| Cancellazione di richiesta su HTTP | Uno stream di risposta in corso | Chiudere lo stream | Il client ha abbandonato la richiesta; il server dovrebbe fermarsi, se praticabile |
| `tasks/cancel` | Un Task durevole | Normale richiesta MCP | Il server ha preso atto dell'intento di cancellazione |

Un risultato positivo di `tasks/cancel` non dimostra che il worker si sia fermato. Il task può restare `working` finché un checkpoint del worker non osserva il flag. Il lavoro può completarsi prima di quel checkpoint.

Non cancellare lo stato durevole del task quando la connessione HTTP si chiude. Il motivo per creare un Task è che il suo ciclo di vita sopravvive a una singola richiesta e a una singola connessione.

## Un nuovo id JSON-RPC non è idempotenza

Gli id JSON-RPC correlano richieste e risposte. Non identificano un'operazione di business.

Supponi che un client invii un addebito con id `41`, perda la risposta e riprovi con id `42`. Il server vede due messaggi diversi. Senza una chiave applicativa, non può sapere che rappresentano un solo checkout.

Una chiave di idempotenza identifica l'intento di business:

```json
{
  "name": "charge_account",
  "arguments": {
    "account": "acct-7",
    "cents": 1200,
    "idempotencyKey": "checkout-7"
  }
}
```

Il server memorizza:

- la chiave;
- un fingerprint degli argomenti dell'operazione;
- il risultato committato.

La stessa chiave con gli stessi argomenti restituisce il risultato memorizzato. La stessa chiave con argomenti diversi viene rifiutata. Questo impedisce che un riuso accidentale della chiave modifichi un'operazione di business diversa.

### Il confine del ledger deve essere atomico e durevole

Questa sequenza non è sicura:

```text
check key
run mutation
store result
```

Due worker possono entrambi osservare una chiave mancante ed eseguire entrambi la mutazione. Un crash dopo l'effetto ma prima della memorizzazione crea la stessa ambiguità al retry.

La lezione usa un ledger SQLite su file. `BEGIN IMMEDIATE` serializza il controllo della chiave, l'effetto di business simulato, il contatore di esecuzioni e il risultato memorizzato in un'unica transazione. Due connessioni indipendenti al ledger che si contendono la stessa chiave osservano quindi un solo risultato committato e una sola esecuzione. Chiudere e riaprire il ledger conserva quel record.

Ogni valore restituito è ricostruito dal JSON memorizzato. Il chiamante non riceve mai l'oggetto mutabile tenuto dal ledger, quindi modificare un dizionario restituito non può corrompere i risultati dei replay successivi.

L'effetto di business del simulatore è la ricevuta e il contatore di esecuzioni dentro la stessa transazione SQLite. Un vero pagamento, deploy o chiamata a un'API esterna non diventa atomico solo perché si scrive una tabella locale. In produzione servono una transazione su un database condiviso e durevole, un transactional outbox oppure un provider upstream che applichi la stessa chiave di idempotenza. Un lock di processo da solo non protegge più repliche né sopravvive a un riavvio.

### Matrice dei retry

Classifica i retry prima di implementarli.

| Classe | Esempio | Regola di retry |
|------|---------|------------|
| Sicuro | Lettura deterministica senza effetti collaterali | Riprova con un nuovo id JSON-RPC dopo aver capito il confine del guasto |
| Condizionale | Mutazione con una chiave di idempotenza durevole | Riprova con la stessa chiave e argomenti identici |
| Non sicuro | Mutazione senza deduplicazione di business | Non riprovare automaticamente; riconcilia prima |

Le annotazioni degli strumenti come `readOnlyHint` e `idempotentHint` restano suggerimenti non fidati. Il contratto applicativo e l'implementazione del server decidono la sicurezza dei retry.

## La backpressure fa parte della correttezza

Un producer SSE può generare progress più in fretta di quanto un client, un proxy o la rete riescano a consumarlo. Una coda illimitata trasforma la lentezza in esaurimento della memoria.

Usa una coda limitata e definisci che cosa si può perdere.

Il progress è sostituibile. Un valore di progress successivo rimpiazza uno precedente per lo stesso token. Una risposta JSON-RPC finale non è sostituibile.

Il buffer della lezione applica questa policy:

1. Fondi il progress adiacente per lo stesso token.
2. Scarta il progress più vecchio quando si raggiunge la capacità.
3. Segna lo stream come bisognoso di un refetch autorevole.
4. Preserva la risposta finale.
5. Rifiuta uno stato in cui preservare la risposta finale richiederebbe di scartare un'altra risposta finale.

È una perdita limitata con recupero esplicito. La perdita silenziosa non è una strategia.

### Buffering del proxy

Un server può inviare lo stream correttamente mentre un reverse proxy trattiene gli eventi in un buffer.

Per una risposta SSE, invia:

```http
Content-Type: text/event-stream
Cache-Control: no-cache
X-Accel-Buffering: no
```

La specifica Streamable HTTP 2026 raccomanda `X-Accel-Buffering: no`, così i proxy compatibili consegnano subito gli eventi.

Per gli stream silenziosi e di lunga durata, emetti periodicamente un commento SSE:

```text
:
```

Il client ignora le righe di commento. Gli intermediari vedono traffico e sono meno propensi a chiudere una connessione inattiva.

Il keepalive non è progress. Non azzerare il timeout di inattività semantico di un'operazione solo perché è arrivato un commento del trasporto.

## Riconnettere significa rifare il fetch

Lo Streamable HTTP moderno non supporta SSE ripristinabile tramite `Last-Event-ID`.

Dopo la caduta di uno stream `subscriptions/listen`:

1. Apri una nuova richiesta listen con un nuovo id JSON-RPC.
2. Ripristina il filtro di sottoscrizione desiderato.
3. Rifai il fetch di strumenti, risorse, prompt o Task interessati tramite metodi autorevoli.
4. Deduplica lo stato applicativo tramite identificatori stabili.
5. Non rieseguire una mutazione non sicura solo perché la sua risposta è andata persa.

Il piano di recupero di esempio imposta esplicitamente `sendLastEventId` a false ed elenca le risorse di cui rifare il fetch.

### Evita il reconnect herd

Se 10,000 client si riconnettono esattamente dopo un secondo, il server in recupero fallisce di nuovo.

Usa un backoff esponenziale con jitter e un tetto. La lezione calcola un jitter deterministico a partire dall'id del client e dal numero del tentativo, così i test restano riproducibili:

```text
attempt 0: up to 250 ms
attempt 1: up to 500 ms
attempt 2: up to 1000 ms
...
cap: 8000 ms
```

In produzione puoi usare una casualità crittograficamente sicura o quella del runtime. L'invariante è la distribuzione, non una formula specifica.

## Costruiscilo

`code/main.py` costruisce cinque piccoli componenti di affidabilità.

### `RequestCoordinator`

- avvia una richiesta in corso con scadenze di inattività e massima;
- emette notifiche di progress monotòne;
- produce il segnale di cancellazione corretto per stdio o HTTP;
- ignora le notifiche di cancellazione non valide;
- rende esplicite le race terminali tra cancellazione e completamento;
- riserva la cancellazione inviata dal server alle sottoscrizioni stdio.

### `MutationLedger`

- dimostra che due id JSON-RPC eseguono due volte senza una chiave di business;
- usa una transazione SQLite su file per il controllo della chiave, l'effetto simulato, il contatore di esecuzioni e il commit del risultato;
- deduplica argomenti coincidenti sotto una stessa chiave di idempotenza tra connessioni indipendenti al ledger;
- rifiuta una chiave riusata con argomenti diversi;
- restituisce copie difensive e conserva i record committati dopo la riapertura.

### `DurableTaskService`

- prende atto di una richiesta di cancellazione;
- mantiene il task in `working` fino a un checkpoint del worker;
- mostra perché la presa d'atto non è lo stato finale.

### `BoundedSseBuffer`

- fonde o scarta il progress sotto pressione;
- registra che serve un refetch autorevole;
- non scarta mai la risposta finale.

### Helper di recupero

- restituiscono header SSE sicuri per i proxy e commenti di keepalive;
- creano un piano di riconnessione e refetch;
- distribuiscono i retry con backoff esponenziale deterministico e jitter.

## Usalo

Dalla radice del repository:

```bash
cd phases/13-tools-and-protocols/29-mcp-reliability-cancellation-and-flow-control/code
python3 main.py
npx tsx main.ts
python3 -m unittest discover tests -v
```

La demo percorre entrambi i lati della race centrale, esegue una mutazione deduplicata in modo transazionale in un ledger temporaneo su file, sovraccarica un buffer di progress limitato e mostra un Task durevole che passa dalla cancellazione presa in carico alla cancellazione osservata dal worker.

## Laboratorio interattivo

Esegui quattro ordinamenti di eventi senza aggiungere sleep.

1. Avvia la richiesta `A`, cancellala, poi chiama `complete()`.
2. Avvia la richiesta `B`, completala, poi consegna la cancellazione.
3. Avvia la richiesta `C`, emetti progress prima di ogni scadenza di inattività, poi supera la scadenza massima.
4. Avvia la richiesta `D` su Streamable HTTP e chiudi il suo stream di risposta.

Per ogni scenario registra:

- lo stato terminale della richiesta;
- se esiste una risposta finale;
- il segnale di cancellazione messo sul filo;
- quale evento il client dovrebbe ignorare.

Poi cambia `D` in stdio. L'operazione è identica, ma il segnale di cancellazione deve cambiare.

## Laboratorio pratico

Aggiungi a `MutationLedger` una mutazione `reserve_inventory`.

Requisiti:

1. La chiave lega SKU, quantità, tenant e nome dell'operazione.
2. Un retry con la stessa chiave e gli stessi argomenti restituisce la prima prenotazione.
3. Un retry con quantità cambiata fallisce senza un'altra prenotazione.
4. Un'esecuzione che ha fatto commit ma ha perso la risposta può essere riconciliata tramite la chiave.
5. Il risultato non registra segreti né dati di pagamento.
6. Il retry automatico è disabilitato quando il client non ha fornito una chiave.
7. Aggiungi una caduta simulata della sottoscrizione e rifai il fetch del record di inventario prima di decidere cosa fare dopo.
8. Avvia due connessioni al ledger a una barriera e invia la stessa chiave in modo concorrente. Verifica che sia stata committata una sola prenotazione.
9. Modifica il primo oggetto prenotazione restituito. Rigioca la chiave e dimostra che il risultato memorizzato non è cambiato.
10. Chiudi e riapri il file del ledger, poi riconcilia la prenotazione tramite la chiave.

Mantieni onesto il laboratorio: se l'inventario vive in un altro servizio, spiega se quel servizio accetta la stessa chiave di idempotenza o se un transactional outbox collega il commit locale all'effetto remoto.

## Artefatto distribuito

`outputs/skill-mcp-reliability-reviewer.md` è una skill piatta di revisione dell'affidabilità. Dalle in input un'operazione MCP, il trasporto, la policy dei timeout, il comportamento dei retry, la policy delle code e il piano di recupero. Restituisce una tabella delle race, la classificazione dei retry, il confine di idempotenza, i controlli sul controllo del flusso e le fixture di guasto.

## Verificalo

La lezione è completa quando queste affermazioni sono vere:

- la cancellazione su stdio invia `notifications/cancelled` e non riceve risposta.
- la cancellazione su Streamable HTTP chiude lo stream della richiesta e non invia alcun POST di cancellazione.
- Cancellazione prima del completamento sopprime la risposta finale.
- Completamento prima della cancellazione preserva la risposta e ignora la cancellazione tardiva.
- Il progress può azzerare l'idle timeout ma mai il maximum timeout.
- Un nuovo id JSON-RPC da solo esegue di nuovo la mutazione.
- Una chiave di idempotenza e argomenti identici eseguono una sola volta in una race concorrente a due connessioni.
- Un record committato sopravvive alla riapertura e il replay restituisce una copia difensiva.
- Modificare un risultato restituito non può alterare il risultato memorizzato.
- Il buffer limitato resta entro la capacità e preserva la risposta finale.
- La riconnessione usa una nuova richiesta, non invia `Last-Event-ID` e rifà il fetch dello stato interessato.
- La presa d'atto di `tasks/cancel` lascia il task non terminale finché il worker non la osserva.

## Modalità di guasto in produzione

| Guasto | Sintomo osservabile | Risposta corretta |
|---------|--------------------|-------------------|
| Il client HTTP fa POST di una notifica di cancellazione | Server e client non concordano sulla durata della richiesta | Chiudi lo stream di risposta SSE della richiesta |
| Il server risponde dopo aver accettato la cancellazione | Il client riceve un risultato tardivo inutilizzabile | Interrompi il lavoro e sopprimi altri messaggi quando vince la cancellazione |
| Il progress azzera ogni scadenza | Il lavoro bloccato sopravvive per sempre | Mantieni un maximum timeout assoluto separato |
| Un nuovo RPC id trattato come deduplicazione | Addebito, deploy o cancellazione eseguiti due volte | Aggiungi una chiave di idempotenza applicativa durevole |
| Controllo della chiave ed effetto separati | Worker concorrenti osservano entrambi una chiave mancante | Fai il commit atomico di claim della chiave, record dell'effetto e risultato |
| Ledger in memoria usato tra più repliche | Un riavvio o un altro worker dimentica i commit precedenti | Usa storage condiviso e durevole o idempotenza upstream |
| Risultato mutabile memorizzato restituito direttamente | La modifica del chiamante corrompe i replay successivi | Serializza i risultati committati e restituisci copie difensive |
| Chiave riusata con argomenti cambiati | Una chiave rappresenta due intenti di business | Memorizza e confronta un fingerprint degli argomenti |
| Coda di progress illimitata | La memoria cresce con un consumatore lento | Fondi e scarta il progress sostituibile entro un limite |
| Risposta finale scartata sotto pressione | Il client non può conoscere l'esito della richiesta | Riserva capacità o espelli il progress, mai la risposta finale |
| Il proxy mette in buffer SSE | Il progress arriva a raffiche o dopo il timeout | Disabilita il buffering e configura timeout compatibili sul proxy |
| Si assume `Last-Event-ID` | Il client riprende da uno stato che il server non supporta | Riconnetti con una nuova richiesta e rifai il fetch |
| Ogni client si riconnette subito | Il recupero crea un altro outage | Usa un backoff esponenziale con tetto e jitter |
| Ack del Task trattato come cancellazione finale | Il worker continua a girare dopo che la UI dice fermo | Fai polling del Task finché non raggiunge uno stato terminale |

## Collegamento al progetto finale

Il progetto finale dell'ecosistema di strumenti dovrebbe trattare l'affidabilità come prova eseguibile, non come un paragrafo in un diagramma di architettura.

Richiedi questi artefatti:

- una trascrizione della race di cancellazione per ogni trasporto;
- una tabella dei retry per ogni mutazione esposta;
- un record della chiave di idempotenza e una fixture di mancata corrispondenza;
- una trascrizione concorrente con la stessa chiave, un controllo di riapertura e un controllo di aliasing delle mutazioni;
- un risultato di sovraccarico del buffer limitato;
- gli header SSE del reverse proxy e la policy di inattività;
- un piano di riconnessione che nomina i metodi autorevoli per il refetch;
- una traccia di cancellazione di un Task durevole quando il progetto finale usa i Task.

Una richiesta andata a buon fine in un processo locale dimostra solo il percorso felice. Il progetto finale è pronto per la produzione quando risposte perse, cancellazioni tardive, consumatori lenti e reconnect herd hanno esiti deterministici.

## Termini chiave

| Termine | Significato |
|------|---------|
| Cancellazione di richiesta | Abbandono di una singola richiesta MCP in corso |
| Race di cancellazione | Competizione tra gli eventi terminali di completamento e cancellazione |
| Idle timeout | Limite dall'ultima attività utile della richiesta |
| Maximum timeout | Limite assoluto dall'inizio della richiesta, non influenzato dal progress |
| Chiave di idempotenza | Identificatore applicativo che deduplica un singolo intento di business |
| Ledger atomico | Confine durevole che fa il commit di claim della chiave, record dell'effetto e risultato come un'unica unità |
| Backpressure | Controllo applicato quando i producer superano i consumatori |
| Coalescenza del progress | Sostituzione del progress più vecchio con un valore autorevole più recente |
| Refetch | Rilettura dello stato corrente dopo un'interruzione dello stream |
| Jitter | Variazione deliberata che distribuisce i retry nel tempo |

## Letture consigliate

- [MCP Cancellation](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/cancellation)
- [MCP Progress](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/progress)
- [MCP Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)
- [MCP Tasks Extension](https://tasks.extensions.modelcontextprotocol.io/specification/draft/tasks)
