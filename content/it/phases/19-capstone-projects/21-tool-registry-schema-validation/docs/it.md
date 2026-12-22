# Registro degli strumenti con validazione dello schema

> Uno strumento che l'agent non può validare è uno strumento che l'agent non può chiamare. Costruisci il registro e il controllo dello schema prima di costruire gli strumenti.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 lessons 01-07, Phase 14 lesson 01
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Tenere un registro tipizzato di nome dello strumento → schema → handler, che il dispatcher può interrogare una volta e di cui poi può fidarsi.
- Implementare un sottoinsieme di JSON Schema 2020-12 che copre le keyword usate dal novanta per cento delle chiamate agli strumenti.
- Restituire percorsi di errore precisi, nella forma json-pointer, così il modello può autocorreggersi in un solo round trip.
- Rifiutare la ri-registrazione senza override esplicito, perché le sovrascritture silenziose sono il modo in cui i cataloghi di strumenti in produzione vanno alla deriva.
- Mantenere il validatore puro (nessun I/O, nessun tempo, nessuna variabile globale) in modo che possa essere rieseguito su un log di replay.

```figure
cf-registry-validate
```

## Perché il registro viene prima dello strumento

Un agent di coding nel 2026 ha più strumenti registrati di quanti il modello ne possa far stare in una singola finestra di contesto. Un harness non banale registrerà duecento strumenti e ne esporrà da dieci a quaranta a ogni turno. Il registro è la fonte di verità per "quali strumenti esistono", "che forma hanno i loro argomenti" e "quale handler devo chiamare". Una volta fissate queste tre risposte, il resto dell'harness può smettere di tirare a indovinare.

L'errore che stiamo evitando è distribuire handler senza schemi, o schemi senza validazione. Entrambi sono comuni. Entrambi trasformano il livello successivo (il dispatcher della lezione ventitré) in un gioco di congetture in cui l'unico modo di fallire è uno stack trace dell'handler.

## Com'è fatto il record di uno strumento

```text
ToolRecord
  name        : str          (unique, lowercase alphanumeric and underscore segments separated by dots, e.g., snake_case.segment.case)
  description : str          (one line, shown to the model)
  schema      : dict         (JSON Schema 2020-12 subset)
  handler     : Callable     (async or sync, returns Any)
  idempotent  : bool         (dispatcher uses this for retry decisions)
  timeout_ms  : int          (override per-tool dispatcher default)
```

Lo schema è l'unico campo che il validatore tocca. L'handler per lui è opaco. Li separiamo di proposito. Lo schema è dato. L'handler è codice. Mescolarli ti tenta a mettere la logica di validazione dentro l'handler, che è proprio il bug che vogliamo fermare.

## Il sottoinsieme di JSON Schema 2020-12

La specifica completa 2020-12 è un trattato. A noi servono otto keyword.

```text
type           string / number / integer / boolean / object / array / null
properties     map of property name -> schema
required       list of property names
enum           list of allowed primitive values
minLength      integer, applies to strings
maxLength      integer, applies to strings
pattern        ECMA-262-compatible regex, applies to strings
items          schema applied to every array element
```

È abbastanza per coprire ciò di cui l'API di uno strumento ha davvero bisogno. Le keyword che non aggiungiamo (oneOf, anyOf, allOf, $ref, condizionali) sono valide negli schemi di produzione, ma trasformano il validatore in un visitatore di alberi con cicli. Stiamo costruendo un registro, non un motore JSON Schema.

## Percorsi di errore json pointer

Quando la validazione fallisce, il validatore restituisce una lista di errori. Ogni errore porta un percorso json-pointer dentro l'input. Un pointer è una sequenza, prefissata da slash, di nomi di proprietà e indici di array.

```text
{"a": {"b": [1, 2, "x"]}}
                    ^
                    /a/b/2
```

Il modello legge i percorsi di errore meglio delle frasi. Se uno schema richiede `args.user.email` e il modello ha passato un intero, l'errore dovrebbe essere `/user/email` con `expected_type: string`. Il modello lo corregge alla chiamata successiva senza un giro di linguaggio naturale.

## Registrazione e override

`register(name, schema, handler, **opts)` rifiuta per impostazione predefinita la ri-registrazione. Il chiamante deve passare `override=True` per sostituire. È igiene operativa. Due parti del codebase che registrano in silenzio lo stesso nome di strumento sono il tipo di bug che richiede una settimana per essere trovato in produzione.

Il registro espone tre metodi di lettura. `get(name)` restituisce il record o solleva un'eccezione. `validate(name, args)` restituisce un `Ok` o una lista di errori. `names()` restituisce i nomi degli strumenti in ordine di registrazione.

## Cos'è e cosa non è il validatore

È un singolo passaggio ricorsivo sull'albero dello schema. È puro. Non chiama gli handler. Non forza i tipi (la stringa `"42"` non passa uno schema number). Non tronca in silenzio.

Non è un confine di sicurezza. Un handler malevolo può ancora comportarsi male dopo che la validazione è passata. Il dispatcher della lezione ventitré aggiunge livelli di timeout e sandbox. Il registro aggiunge la forma.

## Forma

```mermaid
flowchart TD
    code[your code]
    reg[ToolRegistry<br/>name<br/>schema<br/>handler<br/>timeout]
    out[Ok or list of errors]
    code -->|register name, schema, handler| reg
    reg -->|validate args| out
```

## Come leggere il codice

`code/main.py` definisce `ToolRegistry`, `ToolRecord`, `ValidationError` e le otto funzioni del validatore. Il validatore fa dispatch su `schema["type"]` (oppure tratta uno schema con `enum` come un controllo enum senza tipo). Ogni validatore di tipo restituisce una lista vuota o una lista di `ValidationError`. Il walker di livello superiore concatena gli errori e antepone i segmenti di percorso mentre scende.

`code/tests/test_registry.py` copre registrazione, override, validazione riuscita, validazione fallita con percorsi e ogni keyword del sottoinsieme.

## Per andare oltre

Le due estensioni che vorrai una volta chiusa questa lezione sono la risoluzione di `$ref` rispetto a un blocco di definizioni locale e `additionalProperties: false` per una forma rigida. Entrambe sono piccole. Entrambe si aggiungono di solito quando il catalogo degli strumenti supera la cinquantina. Le abbiamo lasciate fuori dalla lezione per tenere il file leggibile in una sola lettura.

La prossima lezione (ventidue) costruisce il trasporto JSON-RPC su stdio che espone questo registro a un client del modello. La lezione successiva (ventitré) avvolge entrambi dietro un dispatcher con timeout e retry.
