# Output strutturato: JSON Schema, Pydantic, Zod, constrained decoding

> "Chiedi gentilmente al modello di restituire JSON" fallisce nel 5-15 percento dei casi, anche sui modelli di frontiera. Gli output strutturati colmano questo divario con il constrained decoding: al modello è letteralmente impedito di emettere un token che violerebbe lo schema. Lo strict mode di OpenAI, l'uso degli strumenti tipizzato con schema di Anthropic, il `responseSchema` di Gemini, l'`output_type` di Pydantic AI e il `.parse` di Zod sono cinque forme di superficie della stessa idea. Questa lezione costruisce il validatore di schema e il contratto dello strict mode che userai in ogni pipeline di estrazione in produzione.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, JSON Schema 2020-12 subset)
**Prerequisites:** Phase 13 · 02 (function calling deep dive)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Scrivere un JSON Schema 2020-12 per un target di estrazione usando i vincoli giusti (enum, min/max, required, pattern).
- Spiegare perché lo strict mode e il constrained decoding danno garanzie diverse dal "validare dopo la generazione".
- Distinguere le tre modalità di fallimento: errore di parsing, violazione dello schema, rifiuto del modello.
- Mettere in produzione una pipeline di estrazione con riparazione tipizzata e gestione tipizzata dei rifiuti.

## Il problema

Un agent che legge un'email di ordine d'acquisto deve trasformare testo libero in `{customer, line_items, total_usd}`. Tre approcci.

**Approccio uno: chiedere JSON nel prompt.** "Reply in JSON with fields customer, line_items, total_usd." Funziona nell'85-95 percento dei casi sui modelli di frontiera. Fallisce in sei modi: parentesi graffa mancante, virgola finale, tipi sbagliati, campi allucinati, troncamento al limite di token, prosa che trapela come "Here is your JSON:".

**Approccio due: validare dopo la generazione.** Genera liberamente, fai il parsing, valida rispetto allo schema, riprova in caso di fallimento. Affidabile ma costoso: paghi ogni retry, e i bug di troncamento costano un turno in più a ogni occorrenza.

**Approccio tre: constrained decoding.** Il provider impone lo schema al momento della decodifica. I token non validi vengono mascherati dalla distribuzione di campionamento. L'output è garantito analizzabile e garantito valido. Il fallimento si riduce a una sola modalità: il rifiuto (il modello decide che l'input non si adatta allo schema).

Ogni provider di frontiera del 2026 offre una forma dell'approccio tre.

- **OpenAI.** `response_format: {type: "json_schema", strict: true}` più `refusal` nella risposta se il modello rifiuta.
- **Anthropic.** Imposizione dello schema sugli input di `tool_use`; `stop_reason: "refusal"` non esiste, ma il segnale è `end_turn` senza tool call.
- **Gemini.** `responseSchema` a livello di richiesta; nel 2026 Gemini offre vincoli di grammatica a livello di token per alcuni tipi.
- **Pydantic AI.** `output_type=InvoiceModel` emette un `RunResult` strutturato tipizzato come `InvoiceModel`.
- **Zod (TypeScript).** Parser a runtime che valida l'output del provider rispetto a uno schema Zod; si abbina a `beta.chat.completions.parse` di OpenAI.

Il filo comune: dichiara lo schema una volta, imponilo end to end.

## Il concetto

### JSON Schema 2020-12: la lingua franca

Ogni provider accetta JSON Schema 2020-12. I costrutti che usi di più:

- `type`: uno tra `object`, `array`, `string`, `number`, `integer`, `boolean`, `null`.
- `properties`: mappa dal nome del campo al sottoschema.
- `required`: lista dei nomi di campo che devono comparire.
- `enum`: insieme chiuso di valori ammessi.
- `minimum` / `maximum` (numeri), `minLength` / `maxLength` / `pattern` (stringhe).
- `items`: sottoschema applicato a ogni elemento dell'array.
- `additionalProperties`: `false` vieta campi extra (il default varia con la modalità).

Lo strict mode di OpenAI aggiunge tre requisiti: ogni proprietà deve essere elencata in `required`, `additionalProperties: false` ovunque e nessun `$ref` irrisolto. Se li violi, l'API restituisce 400 al momento della richiesta.

### Pydantic, il binding Python

Pydantic v2 genera JSON Schema da modelli in forma di dataclass tramite `model_json_schema()`. Pydantic AI lo avvolge, così scrivi:

```python
class Invoice(BaseModel):
    customer: str
    line_items: list[LineItem]
    total_usd: Decimal
```

e il framework dell'agent traduce lo schema in strict mode di OpenAI, `input_schema` di Anthropic o `responseSchema` di Gemini ai bordi. L'output del modello torna come istanza tipizzata di `Invoice`. Gli errori di validazione sollevano `ValidationError` con percorsi di errore tipizzati.

### Zod, il binding TypeScript

Zod (`z.object({customer: z.string(), ...})`) è l'equivalente TS. L'SDK Node di OpenAI espone `zodResponseFormat(Invoice)` che si traduce nel payload JSON Schema dell'API.

### Rifiuti

Lo strict mode non può costringere il modello a rispondere. Se l'input non si adatta allo schema ("l'email era una poesia, non una fattura"), il modello emette un campo `refusal` che contiene il motivo. Il tuo codice deve gestirlo come un esito di prima classe, non come un fallimento. Il rifiuto è utile anche come segnale di sicurezza: a un modello a cui si chiede di estrarre un numero di carta di credito da un'email con contenuto protetto, restituisce un rifiuto con il motivo di sicurezza allegato.

### Constrained decoding in ambito open

Le implementazioni open-weights usano tre tecniche.

1. **Decodifica basata su grammatica** (`outlines`, `guidance`, `lm-format-enforcer`): costruisci un automa a stati finiti deterministico dallo schema; a ogni passo maschera i logit dei token che violerebbero l'FSM.
2. **Mascheramento dei logit con un parser JSON**: esegui un parser JSON in streaming in lockstep con il modello; a ogni passo calcola l'insieme dei token successivi validi.
3. **Speculative decoding con un verificatore**: un modello draft economico propone token, il verificatore impone lo schema.

I provider commerciali ne scelgono una dietro le quinte. Lo stato dell'arte del 2026 è più veloce della generazione semplice per output strutturati brevi e circa alla stessa velocità per quelli lunghi.

### Le tre modalità di fallimento

1. **Errore di parsing.** L'output non è JSON valido. Non può succedere in strict mode. Può ancora succedere sui provider non strict.
2. **Violazione dello schema.** L'output viene analizzato ma viola lo schema. Non può succedere in strict mode. Comune al di fuori.
3. **Rifiuto.** Il modello rifiuta. Va gestito come esito tipizzato.

### Strategia di retry

Quando sei fuori dallo strict mode (uso degli strumenti di Anthropic, OpenAI non strict, Gemini più vecchi), il pattern di recupero è:

```
generate -> parse -> validate -> if fail, inject error and retry, max 3x
```

Un retry di solito basta. Tre retry catturano le instabilità dei modelli deboli. Oltre tre è segno di uno schema sbagliato: il modello non riesce a soddisfarlo per alcuni input, e va sistemato il prompt o lo schema.

### Supporto ai modelli piccoli

Il constrained decoding funziona sui modelli piccoli. Un modello open da 3B parametri con imposizione della grammatica supera un modello da 70B parametri con prompting grezzo sui compiti strutturati. Questa è la ragione principale per cui gli output strutturati contano in produzione: disaccoppiano l'affidabilità dalla dimensione del modello.

```figure
constrained-decoding
```

## Usalo

`code/main.py` include un validatore minimo di JSON Schema 2020-12 in stdlib (tipi, required, enum, min/max, pattern, items, additionalProperties). Avvolge uno schema `Invoice` e fa passare un output LLM finto attraverso il validatore, dimostrando i percorsi di errore di parsing, violazione dello schema e rifiuto. In produzione, sostituisci l'output finto con la risposta reale di un qualsiasi provider.

Cosa guardare:

- Il validatore restituisce una lista tipizzata `[ValidationError]` con percorso e messaggio. È la forma che vuoi mostrare al prompt di retry.
- Il ramo del rifiuto NON fa retry. Registra nel log e restituisce un rifiuto tipizzato. La Fase 14 · 09 usa i rifiuti come segnale di sicurezza.
- Il controllo `additionalProperties: false` scatta sull'input avversario di test, mostrando perché lo strict mode chiude la porta ai campi allucinati.

## Mettilo in produzione

Questa lezione produce `outputs/skill-structured-output-designer.md`. Dato un target di estrazione da testo libero (fatture, ticket di supporto, curriculum, ecc.), la skill produce un JSON Schema 2020-12 compatibile con lo strict mode e un modello Pydantic che lo rispecchia, con gestione tipizzata di rifiuti e retry abbozzata.

## Esercizi

1. Esegui `code/main.py`. Aggiungi un quarto caso di test il cui `total_usd` è un numero negativo. Conferma che il validatore lo rifiuta con il percorso del vincolo `minimum`.

2. Estendi il validatore per supportare `oneOf` con un discriminatore. Il caso comune: `line_item` è un prodotto o un servizio, etichettato da `kind`. Lo strict mode ha regole sottili qui; controlla la guida agli structured outputs di OpenAI.

3. Scrivi lo stesso schema Invoice come BaseModel di Pydantic e confronta l'output di `model_json_schema()` con il tuo schema scritto a mano. Individua l'unico campo che Pydantic imposta per default e che la versione a mano omette.

4. Misura i tassi di rifiuto. Costruisci dieci input che non dovrebbero essere estraibili (il testo di una canzone, una dimostrazione matematica, un'email vuota) e fanne passare i risultati attraverso un provider reale con lo strict mode. Conta i rifiuti contro gli output allucinati. È la tua verità di riferimento per i retry consapevoli dei rifiuti.

5. Leggi la guida agli structured outputs di OpenAI dall'inizio alla fine. Individua l'unico costrutto che vieta esplicitamente in strict mode e che il semplice JSON Schema consente. Poi progetta uno schema che usi il costrutto vietato in modo non essenziale e rifattorizzalo per renderlo compatibile con lo strict.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| JSON Schema 2020-12 | "La spec dello schema" | Dialetto di schema in draft IETF che ogni provider moderno parla |
| Strict mode | "Schema garantito" | Flag di OpenAI che impone lo schema tramite constrained decoding |
| Constrained decoding | "Logit masking" | Imposizione al momento della decodifica che maschera i token successivi non validi |
| Rifiuto (refusal) | "Il modello rifiuta" | Esito tipizzato quando l'input non si adatta allo schema |
| Errore di parsing | "JSON non valido" | L'output non è stato analizzato come JSON; impossibile in strict |
| Violazione dello schema | "Forma sbagliata" | Analizzato ma viola tipi / required / enum / intervallo |
| `additionalProperties: false` | "Nessun extra ammesso" | Vieta i campi sconosciuti; richiesto nello strict di OpenAI |
| Pydantic BaseModel | "Output tipizzato" | Classe Python che emette e valida JSON Schema |
| Schema Zod | "Tipo di output TypeScript" | Schema TS a runtime per validare l'output del provider |
| Imposizione della grammatica | "Constrained decode open-weights" | Logit masking basato su FSM, come in outlines / guidance |

## Letture consigliate

- [OpenAI — Structured outputs](https://platform.openai.com/docs/guides/structured-outputs) — strict mode, rifiuti e requisiti dello schema
- [OpenAI — Introducing structured outputs](https://openai.com/index/introducing-structured-outputs-in-the-api/) — post di lancio di agosto 2024 che spiega la garanzia di decodifica
- [Pydantic AI — Output](https://ai.pydantic.dev/output/) — binding `output_type` tipizzati che si serializzano per ciascun provider
- [JSON Schema — 2020-12 release notes](https://json-schema.org/draft/2020-12/release-notes) — la specifica canonica
- [Microsoft — Structured outputs in Azure OpenAI](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/structured-outputs) — note di deploy enterprise e avvertenze sullo strict mode
