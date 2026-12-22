# Contratti degli strumenti MCP e contenuti

> Uno strumento è sicuro da automatizzare solo quando discovery, argomenti, risultati, paginazione e metadati di transport concordano su un unico contratto.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13, Lessons 07, 09, and 10
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Definire input e output degli strumenti con JSON Schema 2020-12.
- Validare i risultati strutturati senza dare per scontato che siano oggetti JSON.
- Scegliere tra testo, immagine, audio, resource link e risorse incorporate.
- Rifiutare le definizioni `x-mcp-header` non sicure prima che uno strumento raggiunga il modello.
- Codificare i valori degli header dei parametri e verificare la parità esatta tra header e body.
- Attraversare la paginazione a cursore senza interpretare i valori dei cursori.
- Limitare e autorizzare i suggerimenti di `completion/complete`.

## Il problema

Chiamare una funzione Python è facile. Chiamare una capacità remota attraverso un host di IA è un problema di contratto.

Il server pubblica un descrittore. Il client trasforma quel descrittore in contesto per il modello e in interfaccia utente. Il modello crea gli argomenti. Un gateway può instradare la richiesta a partire dagli header replicati. Il server esegue lo strumento. Il client decide poi se il risultato è abbastanza sicuro e valido da essere restituito al modello.

Un solo confine debole corrompe l'intera catena.

Considera cinque fallimenti:

- Il descrittore dice che il risultato è un oggetto, ma il server restituisce un array.
- Il client interrompe la paginazione quando `nextCursor` è una stringa vuota.
- Un parametro token viene replicato in un header HTTP e diventa visibile agli intermediari.
- Un valore di routing Unicode viene inviato come header grezzo, poi gateway e origin interpretano byte diversi.
- Un endpoint di completamento suggerisce un ambiente di produzione a un chiamante che non può accedervi.

Nessuno di questi fallimenti si risolve con un prompt migliore. Servono contratti espliciti di protocollo e di applicazione.

## La pipeline del contratto

Tratta ogni chiamata a uno strumento come cinque gate:

1. **Scoperta (Discover).** Leggi una lista di strumenti deterministica e paginata.
2. **Ammissione (Admit).** Valida ogni descrittore e applica la policy di sicurezza locale.
3. **Invocazione (Invoke).** Valida gli argomenti e costruisci i metadati di transport.
4. **Esecuzione (Execute).** Esegui l'handler e classifica correttamente i fallimenti.
5. **Consumo (Consume).** Valida i blocchi di contenuto e l'output strutturato prima dell'uso da parte del modello.

```figure
mcp-contract-pipeline
```

L'host possiede i gate di ammissione e di consumo. Un server non può obbligare un client a fidarsi delle proprie annotazioni, dei propri schemi o dei propri output.

## JSON Schema è un confine di runtime

In MCP `2026-07-28`, `inputSchema` e `outputSchema` usano JSON Schema. Quando `$schema` è assente, il dialetto predefinito è 2020-12.

Lo schema di input deve essere un oggetto schema. Uno strumento senza argomenti dovrebbe comunque dire esattamente che cosa accetta:

```json
{
  "type": "object",
  "additionalProperties": false
}
```

È più rigoroso di `{ "type": "object" }`, che accetta proprietà arbitrarie.

Uno schema di output è facoltativo. Una volta che un server ne pubblica uno, ogni risultato completo dello strumento si impegna a restituire `structuredContent` conforme, compresi i risultati con `isError: true`. Il flag di errore classifica l'esito dell'esecuzione; non esonera dal contratto di output pubblicato. I client dovrebbero validare il risultato invece di fidarsi del descrittore.

### Il contenuto strutturato è qualsiasi valore JSON

Non fissare `structuredContent` come dizionario nel codice. Può essere:

- un oggetto;
- un array;
- una stringa;
- un numero;
- un booleano;
- `null`.

Questo strumento restituisce un array:

```json
{
  "name": "tag_catalog",
  "inputSchema": {
    "type": "object",
    "additionalProperties": false
  },
  "outputSchema": {
    "type": "array",
    "items": {"type": "string"}
  }
}
```

Il suo risultato di successo è valido:

```json
{
  "resultType": "complete",
  "content": [
    {
      "type": "text",
      "text": "[\"contracts\", \"mcp\", \"stateless\"]"
    }
  ],
  "structuredContent": ["contracts", "mcp", "stateless"],
  "isError": false
}
```

Per compatibilità, i risultati strutturati dovrebbero includere anche il JSON serializzato in un blocco di testo. Il testo non è la fonte della validazione. Lo è `structuredContent`.

### Un piccolo validatore insegna comunque il confine

La lezione usa un sottoinsieme deliberato di JSON Schema perché resta dentro la libreria standard di Python. Controlla i meccanismi usati dagli strumenti di esempio:

- tipi object, array, string, integer, number, boolean e null;
- proprietà richieste;
- `additionalProperties: false`;
- elementi dell'array;
- valori enum;
- lunghezza minima delle stringhe.

Non sostituisce un validatore di produzione completo. La lezione riutilizzabile riguarda dove avviene la validazione: dopo la discovery per i descrittori, prima dell'esecuzione per gli argomenti e prima del consumo per i risultati strutturati.

## I blocchi di contenuto hanno costi diversi

L'array `content` può combinare diversi tipi di contenuto.

| Tipo | Usalo per | Confine principale |
|------|-----------|--------------------|
| `text` | Riassunti leggibili da persone e modelli | Tratta il testo come output non fidato |
| `image` | Evidenza visiva codificata in base64 | Valida tipo di media e dimensione |
| `audio` | Output parlato o registrato codificato in base64 | Valida tipo di media e limiti di durata |
| `resource_link` | Un URI che il client può recuperare più tardi | Riautorizza la successiva lettura della risorsa |
| `resource` | Dati incorporati direttamente nel risultato | Applica subito i limiti di payload e di contenuto |

Un resource link non è la prova che la risorsa compaia in `resources/list`. È un riferimento restituito da questa chiamata allo strumento. Il client applica comunque la propria policy sulle risorse quando segue l'URI.

Una risorsa incorporata evita un altro round trip ma aumenta la dimensione della risposta corrente. Usa i link per artefatti grandi o che cambiano in modo indipendente. Usa le risorse incorporate per piccole evidenze che devono viaggiare in modo atomico con il risultato.

Il risultato `evidence_bundle` della lezione include tutti e cinque i tipi. Il client valida ogni blocco prima di accettare il risultato.

## `x-mcp-header` è un metadato di routing

Una proprietà dentro `inputSchema` può dichiarare `x-mcp-header`. Su Streamable HTTP, il client replica quell'argomento in `Mcp-Param-{name}`.

```json
{
  "region": {
    "type": "string",
    "x-mcp-header": "Region"
  }
}
```

Con `region: "eu-west"`, il transport può emettere:

```http
Mcp-Param-Region: eu-west
```

L'annotazione esiste perché un load balancer, un gateway o un motore di policy possa instradare senza analizzare il body JSON. Non è un posto dove mettere credenziali.

Il protocollo vincola l'annotazione:

- il nome dell'header non è vuoto e segue la sintassi token dei nomi di campo HTTP;
- i nomi degli header sono univoci senza distinguere maiuscole e minuscole;
- il tipo della proprietà è string, integer o boolean;
- `number` non è consentito;
- l'annotazione compare solo su un membro diretto di `inputSchema.properties`;
- i valori interi restano tra `-9007199254740991` e `9007199254740991`.

La regola sulla posizione è sintattica e fail-closed. Percorri l'intero albero dello schema, non solo le proprietà che il tuo validatore comprende. Rifiuta un'annotazione sotto le `properties` di un oggetto annidato, un ramo `oneOf`, `items`, una definizione raggiunta tramite `$ref` o qualsiasi schema di output. Risolvere un riferimento non trasforma il nodo referenziato in una proprietà diretta di primo livello.

Questa lezione aggiunge una policy di deploy: rifiuta i descrittori che replicano nomi come `password`, `secret`, `token`, `api_key` o `authorization`. La specifica ufficiale consiglia agli autori dei server di non replicare i parametri sensibili. Un client può trasformare quel consiglio in una regola di ammissione rigida.

Fai l'audit del nome dell'header, non del suo valore. Il codice di esempio registra `Mcp-Param-Region` tenendo `eu-west` fuori dall'evento di audit.

### Codifica i valori prima di costruire gli header HTTP

Il valore di un parametro può viaggiare come testo semplice solo se è una stringa non vuota di caratteri ASCII visibili da `!` a `~` e non somiglia al sentinel di codifica. Tutto il resto usa questa forma esatta:

```text
=?base64?{Base64UTF8}?=
```

`Base64UTF8` è base64 standard sui byte UTF-8 esatti. Non eliminare spazi, normalizzare né sostituire prima il valore. Codifica Unicode, stringhe vuote, spazi, tabulazioni, caratteri di controllo, CR o LF, spazi iniziali o finali e qualsiasi valore che inizi con `=?base64?`. Codificare di nuovo un valore che somiglia al sentinel è ciò che permette al ricevente di recuperare il testo originale letterale invece di decodificarlo come sintassi di transport.

I booleani vengono resi come `true` o `false` minuscoli. Gli interi vengono resi in base 10 e devono restare dentro l'intervallo degli interi sicuri di JavaScript. I valori fuori da quell'intervallo vengono rifiutati invece di essere arrotondati da un intermediario.

### Il server controlla la copia replicata

La generazione dell'header è solo la metà client. Al confine Streamable HTTP, il server deve:

1. trovare i nomi `Mcp-Param-*` riconosciuti senza distinguere maiuscole e minuscole nel nome dell'header;
2. decodificare la forma sentinel base64 esatta quando presente;
3. confrontare esattamente il testo decodificato con il corrispondente argomento del body JSON;
4. rifiutare prima del dispatch un header riconosciuto mancante, duplicato, inatteso, malformato o non corrispondente.

Il rifiuto è HTTP `400` con codice di errore JSON-RPC `-32020`. Né il valore del body né la sua forma codificata nell'header devono comparire nel record di audit. Registra solo il nome dell'header riconosciuto e la categoria del rifiuto.

`code/main.py` modella direttamente questo confine. La [Lesson 09](../../09-mcp-transports/) tratta l'ordine più ampio della validazione Streamable HTTP, compresa la parità di metodo e di versione del protocollo.

## I cursori di paginazione sono opachi

Le operazioni di lista MCP usano la paginazione a cursore. Il server sceglie la dimensione della pagina e il formato del cursore. Il client ha una sola decisione:

```python
if result.get("nextCursor") is None:
    break
cursor = result["nextCursor"]
```

Non scrivere questo:

```python
if not result.get("nextCursor"):
    break
```

Una stringa vuota è un cursore valido. Il controllo di truthiness si fermerebbe troppo presto.

I client non devono decodificare un cursore, incrementarlo, confrontarlo con un cursore precedente per stabilire un ordine né dedurne un numero di pagina. Un server può firmare un cursore, legarlo a una versione del catalogo o associarlo a uno stato privato. Sono dettagli di implementazione del server.

Il server di esempio restituisce volutamente `""` dopo la prima pagina. Il client deve inviare quel valore esatto nella seconda richiesta. La sua trace è:

```text
<first request with no cursor>
<second request with cursor "">
```

I cursori non validi producono un errore JSON-RPC di parametri non validi, codice `-32602`.

## Il completamento è una superficie di autorizzazione

`completion/complete` fornisce suggerimenti per gli argomenti dei prompt e dei template di risorse. È utile per i form interattivi, ma può far trapelare nomi che i normali metodi di lista proteggono.

Una richiesta di completamento nomina un riferimento e l'argomento da completare:

```json
{
  "method": "completion/complete",
  "params": {
    "ref": {
      "type": "ref/prompt",
      "name": "deployment_review"
    },
    "argument": {
      "name": "environment",
      "value": "st"
    }
  }
}
```

Il risultato restituisce al massimo 100 valori e può riportare `total` più `hasMore`.

Applica lo stesso confine di autorizzazione usato dal prompt o dalla risorsa referenziati. Nell'esempio, un analista riceve `development` e `staging`. Solo un operatore può ricevere `production`.

Il completamento in produzione richiede anche:

- validazione dell'input;
- filtraggio consapevole del chiamante;
- debouncing delle richieste nel client;
- limitazione di frequenza (rate limiting) nel server;
- numero di risultati limitato;
- log che non espongano valori di suggerimento sensibili.

Il completamento è un aiuto, non una scorciatoia per aggirare la discovery.

## Due livelli di errore

Tieni separati gli errori di protocollo dagli errori di esecuzione dello strumento.

Usa un errore JSON-RPC quando la richiesta MCP non può essere inoltrata correttamente:

- nome di strumento sconosciuto;
- forma della richiesta malformata;
- metadati della richiesta mancanti;
- cursore non valido.

Usa un risultato completo dello strumento con `isError: true` quando l'invocazione ha raggiunto lo strumento e questo segnala un fallimento su cui si può agire:

- una sorgente di report non è disponibile;
- una data è fuori dall'intervallo supportato;
- una regola di business rifiuta l'operazione richiesta.

I modelli spesso possono riparare un errore di esecuzione dello strumento. Non possono riparare un server che ha violato il proprio schema di output.

Se lo strumento dichiara uno schema di output, modella dentro quello schema un fallimento su cui si può agire. Il fallimento di esempio di `route_report` restituisce la regione richiesta con `accepted: false`, insieme a un testo di errore leggibile e a `isError: true`.

## Costruiscilo

`code/main.py` costruisce entrambi i lati del confine con la libreria standard di Python.

Il server implementa:

- validazione dei metadati MCP per richiesta;
- `server/discover` con le capability di strumenti e completamenti;
- paginazione deterministica di `tools/list`;
- quattro descrittori di strumento, incluso uno che deve essere rifiutato;
- output strutturato di tipo array;
- ogni tipo attuale di blocco di contenuto degli strumenti;
- un gate di parità Streamable HTTP che decodifica gli header dei parametri riconosciuti e restituisce HTTP `400` più JSON-RPC `-32020` in caso di non corrispondenza;
- completamento autorizzato e con rate limit.

Il client implementa:

- ammissione dei descrittori;
- validazione del posizionamento di `x-mcp-header` sull'intero albero e policy sui campi sensibili;
- codifica esatta dei valori in ASCII visibile semplice o base64 UTF-8;
- un ciclo di cursore opaco che segue una stringa vuota;
- validazione di argomenti e risultati;
- validazione dei blocchi di contenuto;
- eventi di audit degli header che contengono i nomi ma non i valori.

Il descrittore volutamente non sicuro è un dato didattico. Dimostra che uno strumento rifiutato non impedisce il caricamento degli strumenti validi.

## Usalo

Dalla root del repository:

```bash
cd phases/13-tools-and-protocols/28-mcp-tool-contracts-and-content/code
python3 main.py
npx tsx main.ts
python3 -m unittest discover tests -v
```

La demo stampa gli strumenti ammessi, il descrittore rifiutato, entrambe le richieste di paginazione, il contenuto strutturato di tipo array, i tipi dei blocchi di contenuto, i nomi degli header replicati, se il valore richiedeva codifica, lo stato di parità HTTP e i valori di completamento filtrati per chiamante.

## Laboratorio interattivo

Apri `code/main.py` e individua `TOOLS`.

1. Cambia `tag_catalog.outputSchema.type` da `array` a `object`.
2. Esegui la demo. Il client dovrebbe rifiutare l'array restituito.
3. Ripristina lo schema.
4. Lascia il `nextCursor` della prima pagina come `""`, poi fai restituire all'ultima pagina `nextCursor: None` invece di omettere il campo.
5. Esegui i test e confronta la trace dei cursori.
6. Aggiungi `x-mcp-header: "Authorization"` a una proprietà stringa.
7. Conferma che l'ammissione del descrittore lo rifiuta prima dell'invocazione.
8. Prova valori di `region` che contengono Unicode, un a capo, spazi intorno e il testo letterale `=?base64?SGVsbG8=?=`. Decodifica ogni header emesso e dimostra che il valore originale sopravvive esattamente.
9. Sposta l'annotazione sotto `oneOf`, `items` o una definizione `$ref`. Conferma che ogni descrittore viene rifiutato anche se la demo non usa mai quel ramo.
10. Rimuovi l'header riconosciuto o cambia il suo valore decodificato. Conferma che il confine HTTP restituisce stato `400` e codice JSON-RPC `-32020`.

Lo scopo non è memorizzare una forma JSON. È vedere ogni gate fallire al confine che gli appartiene.

## Laboratorio pratico

Estendi il laboratorio del contratto con uno strumento `search_evidence`.

Requisiti:

1. Il suo schema di input accetta `query`, `limit` e un campo di routing `region` sicuro.
2. Il suo schema di output è un array di oggetti con `uri`, `title` e `score`.
3. Il risultato include il testo di compatibilità e un resource link per ogni elemento.
4. Gli argomenti rifiutano le proprietà sconosciute.
5. `limit` è limitato dalla validazione dell'applicazione.
6. Un chiamante senza accesso a un URI non vede mai quell'URI né nel completamento né nell'output dello strumento.
7. I test includono uno score non conforme, un'annotazione di header non valida e una lista di due pagine.
8. I test sui valori degli header coprono ASCII visibile, Unicode, caratteri di controllo, spazi, testo che somiglia al sentinel ed entrambi i limiti degli interi sicuri di JavaScript.
9. La fixture HTTP accetta nomi di header senza distinzione tra maiuscole e minuscole ma rifiuta valori riconosciuti mancanti o non corrispondenti con stato `400` e codice `-32020`.

## Artefatto distribuito

`outputs/skill-mcp-contract-reviewer.md` è una skill di revisione piatta e riutilizzabile. Dandole un descrittore di strumento, risultati di esempio, il comportamento della paginazione e la policy di completamento, restituisce una decisione di ammissione, un piano di validazione dei risultati, una policy sugli header e test concreti dei fallimenti.

## Verificalo

La lezione è completa quando queste affermazioni sono vere:

- `tools/list` restituisce lo stesso ordine logico a chiamate ripetute.
- Il client esegue una seconda richiesta quando `nextCursor` è `""`.
- Il descrittore non sicuro con header sensibile viene escluso mentre gli altri strumenti restano disponibili.
- Un array supera il proprio schema di output array.
- Un oggetto fallisce quello stesso schema array.
- I risultati di errore non possono omettere né violare uno schema di output pubblicato.
- I blocchi text, image, audio, resource link e resource incorporata validano.
- Gli eventi di audit degli header contengono i nomi e nessun valore.
- L'ASCII visibile semplice resta semplice; i valori Unicode, di controllo, con spazi, vuoti e che somigliano al sentinel fanno round-trip tramite codifica esatta base64 UTF-8.
- Gli interi replicati fuori dall'intervallo sicuro di JavaScript vengono rifiutati.
- Le annotazioni sotto `oneOf`, `items`, oggetti annidati, definizioni `$ref` o schemi di output vengono rifiutate durante l'ammissione.
- I nomi di header riconosciuti, senza distinzione tra maiuscole e minuscole, passano solo quando il valore decodificato corrisponde esattamente al body; copie mancanti o non corrispondenti producono HTTP `400` e JSON-RPC `-32020`.
- Il completamento per l'analista non restituisce mai `production`.
- Un fallimento dello strumento usa `isError: true`; una chiamata di protocollo malformata usa `error` di JSON-RPC.

## Modi di fallimento in produzione

| Fallimento | Cosa vede chi impara | Risposta corretta |
|------------|----------------------|-------------------|
| Il client presume un output a oggetto | Array validi falliscono o vengono incapsulati in silenzio | Valida rispetto allo schema pubblicato senza tipi riservati agli oggetti |
| Cursore vuoto trattato come falso | Le pagine finali scompaiono | Continua ogni volta che `nextCursor` è presente e non nullo |
| Valore sensibile replicato | Il segreto compare in proxy, WAF o dati di trace | Rifiuta il descrittore e tieni i segreti nei dati di richiesta protetti |
| Unicode o spazi grezzi replicati | Gateway e origin non concordano o il valore viene normalizzato | Usa la codifica sentinel esatta base64 UTF-8 e confronta dopo la decodifica |
| Annotazione nascosta in un ramo dello schema | Un client perde i metadati di routing durante l'ammissione | Percorri l'intero albero dello schema e ammetti solo proprietà dirette di primo livello |
| Intero grande replicato | Un intermediario JavaScript arrotonda il valore di routing | Rifiuta i valori fuori dall'intervallo degli interi sicuri di JavaScript |
| Header e body in disaccordo | Il gateway instrada verso una destinazione mentre l'origin ne esegue un'altra | Rifiuta prima del dispatch con HTTP `400` e JSON-RPC `-32020` |
| Schema di output ignorato | Il codice a valle consuma una struttura corrotta | Valida prima dell'uso da parte del modello o dell'applicazione |
| Resource link considerato fidato in automatico | Il chiamante segue un URI non autorizzato | Riautorizza ogni lettura di risorsa |
| Il completamento condivide suggerimenti globali | Trapelano nomi di tenant nascosti | Filtra per chiamante, riferimento e autorizzazione |
| Annotazioni degli strumenti trattate come policy | Un'operazione distruttiva aggira la conferma | Applica autorizzazione e approvazione al di fuori delle annotazioni |
| Uno strumento malformato rompe la discovery | L'intero server diventa non disponibile | Rifiuta il descrittore errato e ammetti gli strumenti validi in modo indipendente |

## Collegamento al progetto finale

Il capstone della Phase 13 ha bisogno di un gateway che possa unire gli strumenti di diversi server. Questa lezione ne fornisce il nucleo di ammissione.

Usa l'artefatto per valutare quattro pezzi di evidenza del capstone:

- discovery paginata deterministica e completa;
- validazione dei descrittori prima dell'esposizione al modello;
- output strutturato validato più blocchi di contenuto limitati;
- metadati di completamento e di routing che preservano i confini di autorizzazione.

Non dichiarare la compatibilità con il gateway sulla base di un solo `tools/call` riuscito. Cattura il descrittore, la trace delle pagine, l'insieme degli strumenti ammessi, l'insieme degli strumenti rifiutati e un risultato validato.

## Termini chiave

| Termine | Significato |
|---------|-------------|
| `inputSchema` | Oggetto JSON Schema che definisce gli argomenti accettati dallo strumento |
| `outputSchema` | JSON Schema facoltativo che definisce `structuredContent` |
| `structuredContent` | Qualsiasi valore JSON prodotto dal risultato di uno strumento |
| Blocco di contenuto | Testo, immagine, audio, resource link o risorsa incorporata tipizzati |
| `x-mcp-header` | Annotazione dello schema che replica un argomento primitivo nei metadati di Streamable HTTP |
| Cursore opaco | Token di paginazione emesso dal server il cui valore il client non interpreta |
| Riferimento di completamento | Nome del prompt o URI/template della risorsa di cui si completa un argomento |
| Ammissione | Decisione del client di esporre o rifiutare un descrittore scoperto |

## Letture consigliate

- [MCP Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
- [MCP Completion](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/completion)
- [MCP Pagination](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/pagination)
- [MCP Streamable HTTP Parameter Headers](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http#custom-headers-from-tool-parameters)
