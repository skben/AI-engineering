# Function calling a fondo: OpenAI, Anthropic, Gemini

> I tre provider di frontiera nel 2024 sono convergenti sullo stesso ciclo di tool call e poi divergenti su tutto il resto. OpenAI usa `tools` e `tool_calls`. Anthropic usa i blocchi `tool_use` e `tool_result`. Gemini usa `functionDeclarations` e la correlazione tramite id univoco. Questa lezione mette a confronto i tre fianco a fianco, così il codice che funziona su un provider non si rompe quando lo porti su un altro.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, schema translators)
**Prerequisites:** Phase 13 · 01 (the tool interface)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Indicare le tre differenze di forma tra i payload di function calling di OpenAI, Anthropic e Gemini (dichiarazione, chiamata, risultato).
- Tradurre una dichiarazione di strumento nei tre formati dei provider e prevedere dove i vincoli dello strict mode differiranno.
- Usare `tool_choice` in ciascun provider per forzare, vietare o lasciare scegliere automaticamente le tool call.
- Conoscere i limiti rigidi di ciascun provider (numero di strumenti, profondità dello schema, lunghezza degli argomenti) e le firme di errore che ognuno emette quando i limiti vengono violati.

## Il problema

La forma di una richiesta di function calling cambia da provider a provider. Tre esempi concreti da stack di produzione del 2026:

**OpenAI Chat Completions / Responses API.** Passi `tools: [{type: "function", function: {name, description, parameters, strict}}]`. La risposta del modello contiene `choices[0].message.tool_calls: [{id, type: "function", function: {name, arguments}}]` dove `arguments` è una stringa JSON che devi analizzare. Lo strict mode (`strict: true`) impone la conformità allo schema tramite constrained decoding.

**Anthropic Messages API.** Passi `tools: [{name, description, input_schema}]`. La risposta torna come `content: [{type: "text"}, {type: "tool_use", id, name, input}]`. `input` è già analizzato (un oggetto, non una stringa). Rispondi con un nuovo messaggio `user` che contiene un blocco `{type: "tool_result", tool_use_id, content}`.

**Google Gemini API.** Passi `tools: [{functionDeclarations: [{name, description, parameters}]}]` (annidato sotto `functionDeclarations`). La risposta arriva come `candidates[0].content.parts: [{functionCall: {name, args, id}}]` dove `id` è univoco da Gemini 3 in poi per la correlazione delle chiamate parallele. Rispondi con `{functionResponse: {name, id, response}}`.

Stesso ciclo. Nomi di campo diversi, annidamento diverso, convenzioni stringa-contro-oggetto diverse, meccanismi di correlazione diversi. Un team che scrive un agent meteo su OpenAI paga due giorni di porting verso Anthropic e un altro giorno verso Gemini solo per l'impianto.

Questa lezione costruisce un traduttore che unifica i tre formati in un'unica dichiarazione canonica di strumento e instrada ai bordi. La Fase 13 · 17 generalizza lo stesso pattern in un gateway LLM.

## Il concetto

### La struttura comune

Ogni provider ha bisogno di cinque cose:

1. **Lista degli strumenti.** Per ogni strumento: nome, descrizione e schema di input.
2. **Tool choice.** Forzare uno strumento specifico, vietare gli strumenti o lasciar decidere al modello.
3. **Emissione della chiamata.** Output strutturato che nomina lo strumento e gli argomenti.
4. **Id della chiamata.** Correlare la risposta alla chiamata giusta (conta per il parallelo).
5. **Iniezione del risultato.** Un messaggio o blocco che lega il risultato alla chiamata.

### Differenze di forma, campo per campo

| Aspetto | OpenAI | Anthropic | Gemini |
|--------|--------|-----------|--------|
| Involucro della dichiarazione | `{type: "function", function: {...}}` | `{name, description, input_schema}` | `{functionDeclarations: [{...}]}` |
| Campo dello schema | `parameters` | `input_schema` | `parameters` |
| Contenitore della risposta | `tool_calls[]` nel messaggio dell'assistente | `content[]` di tipo `tool_use` | `parts[]` di tipo `functionCall` |
| Tipo degli argomenti | JSON come stringa | oggetto analizzato | oggetto analizzato |
| Formato dell'id | `call_...` (generato da OpenAI) | `toolu_...` (Anthropic) | UUID (Gemini 3+) |
| Blocco del risultato | ruolo `tool`, `tool_call_id` | `user` con `tool_result`, `tool_use_id` | `functionResponse` con `id` corrispondente |
| Forzare uno strumento | `tool_choice: {type: "function", function: {name}}` | `tool_choice: {type: "tool", name}` | `tool_config: {function_calling_config: {mode: "ANY"}}` |
| Vietare gli strumenti | `tool_choice: "none"` | `tool_choice: {type: "none"}` | `mode: "NONE"` |
| Schema strict | `strict: true` | `strict: true` per strumento (opt-in) | `responseSchema` a livello di richiesta |

### I limiti che incontrerai davvero

- **OpenAI.** 128 strumenti per richiesta. Profondità dello schema 5. Stringa degli argomenti <= 8192 byte. Lo strict mode richiede nessun `$ref`, nessun `oneOf`/`anyOf`/`allOf` con sovrapposizione, ogni proprietà elencata in `required`.
- **Anthropic.** 64 strumenti per richiesta. Profondità dello schema in pratica illimitata ma limite pratico 10. L'uso strict degli strumenti è opt-in con `strict: true` sulla definizione dello strumento. Senza, lo schema è un contratto che il modello tende a seguire, non una garanzia.
- **Gemini.** 64 funzioni per richiesta. I tipi dello schema sono un sottoinsieme di OpenAPI 3.0 (leggera divergenza da JSON Schema 2020-12). Chiamate parallele con id univoco da Gemini 3.

### Comportamento di `tool_choice`

Tre modalità che tutti supportano, con nomi diversi.

- **Auto.** Il modello sceglie strumento o testo. Default.
- **Required / Any.** Il modello deve chiamare almeno uno strumento.
- **None.** Il modello non deve chiamare strumenti.

Più una modalità unica per ciascun provider:

- **OpenAI.** Forzare uno strumento specifico per nome.
- **Anthropic.** Forzare uno strumento specifico per nome; il flag `disable_parallel_tool_use` separa singolo da multiplo.
- **Gemini.** `mode: "VALIDATED"` fa passare ogni risposta attraverso un validatore di schema indipendentemente dall'intenzione del modello.

### Chiamate parallele

`parallel_tool_calls: true` di OpenAI (default) emette più chiamate in un solo messaggio dell'assistente. Le esegui tutte e rispondi con un messaggio con ruolo tool in batch che contiene una voce per ogni `tool_call_id`. Anthropic storicamente faceva una sola chiamata; `disable_parallel_tool_use: false` (default da Claude 3.5) abilita il multiplo. Gemini 2 permetteva chiamate parallele ma non dava id stabili; Gemini 3 aggiunge UUID così le risposte fuori ordine si correlano in modo pulito.

### Streaming

Tutti e tre supportano le tool call in streaming. Il formato sul filo differisce:

- **OpenAI.** I chunk delta di `tool_calls[i].function.arguments` arrivano in modo incrementale. Accumuli fino a `finish_reason: "tool_calls"`.
- **Anthropic.** Eventi block-start / block-delta / block-stop. I chunk `input_json_delta` portano argomenti parziali.
- **Gemini.** `streamFunctionCallArguments` (nuovo in Gemini 3) emette chunk con un `functionCallId` così più chiamate parallele possono intrecciarsi.

La Fase 13 · 03 approfondisce il parallelo + la ricomposizione dello streaming. Questa lezione si concentra sulle forme della dichiarazione e della chiamata singola.

### Errori e riparazione

Anche gli errori di argomento non valido hanno un aspetto diverso.

- **OpenAI (non strict).** Il modello restituisce `arguments: "{bad json}"`, il tuo parse JSON fallisce, inietti un messaggio di errore e richiami.
- **OpenAI (strict).** La validazione avviene durante la decodifica; il JSON non valido è impossibile ma può comparire un `refusal`.
- **Anthropic (non strict).** `input` può contenere campi inattesi; lo schema è indicativo. Valida lato server. Con `strict: true`, il campionamento è vincolato allo schema.
- **Gemini.** Stranezza di OpenAPI 3.0: `enum` sui campi oggetto viene ignorato in silenzio; valida tu.

### Il pattern del traduttore

Una dichiarazione canonica di strumento nel tuo codice ha questo aspetto (la forma la scegli tu):

```python
Tool(
    name="get_weather",
    description="Use when ...",
    input_schema={"type": "object", "properties": {...}, "required": [...]},
    strict=True,
)
```

Tre piccole funzioni la traducono nelle tre forme dei provider. L'harness in `code/main.py` fa esattamente questo, poi fa fare un round trip a una tool call finta attraverso la forma di risposta di ciascun provider. Nessuna rete necessaria: questa lezione insegna le forme, non l'HTTP.

I team di produzione avvolgono questo traduttore in `AbstractToolset` (Pydantic AI), `UniversalToolNode` (LangGraph) o `BaseTool` (LlamaIndex). La Fase 13 · 17 fornisce un gateway che espone un'API in forma OpenAI davanti a uno qualsiasi dei tre.

```figure
function-call-args
```

## Usalo

`code/main.py` definisce un'unica dataclass `Tool` canonica e tre traduttori che emettono il JSON di dichiarazione per OpenAI, Anthropic e Gemini. Poi analizza una risposta di provider scritta a mano per ciascuna forma nello stesso oggetto di chiamata canonico, dimostrando che la semantica è identica sotto la pelle. Eseguilo e confronta le tre dichiarazioni fianco a fianco.

Cosa guardare:

- I tre blocchi di dichiarazione differiscono solo per involucro e nomi dei campi.
- I tre blocchi di risposta differiscono per dove vive la chiamata (`tool_calls` di primo livello, blocco di `content[]`, voce di `parts[]`).
- Una sola funzione `canonical_call()` estrae `{id, name, args}` da tutte e tre le forme di risposta.

## Mettilo in produzione

Questa lezione produce `outputs/skill-provider-portability-audit.md`. Data un'integrazione di function calling contro un provider, la skill produce un audit di portabilità: su quali limiti del provider si appoggia, quali campi vanno rinominati e cosa si rompe portandola su ciascuno degli altri provider.

## Esercizi

1. Esegui `code/main.py` e verifica che i tre JSON di dichiarazione dei provider serializzino tutti lo stesso oggetto `Tool` sottostante. Modifica lo strumento canonico aggiungendo un parametro enum e conferma che solo il traduttore Gemini deve gestire la stranezza di OpenAPI.

2. Aggiungi un parser `ListToolsResponse` per ciascun provider che estragga la lista di strumenti che un modello restituisce dopo una chiamata `list_tools` o di discovery. OpenAI non ne ha uno nativamente; annota questa asimmetria.

3. Implementa la conversione di `tool_choice`: mappa un `ToolChoice(mode="force", tool_name="x")` canonico nelle tre forme dei provider. Poi mappa `mode="any"` e `mode="none"`. Controlla la tabella delle differenze della lezione.

4. Scegli uno dei tre provider e leggi la sua guida al function calling dall'inizio alla fine. Trova un campo nella sua specifica di schema che gli altri due non supportano. Candidati: `strict` di OpenAI, `disable_parallel_tool_use` di Anthropic, `function_calling_config.allowed_function_names` di Gemini.

5. Scrivi un vettore di test: una tool call i cui argomenti violano lo schema dichiarato. Passala attraverso il validatore di ciascun provider (quello stdlib della Lezione 01 va bene come proxy) e annota quali errori scattano. Documenta quale provider useresti in produzione per la rigorosità.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Function calling | "Tool use" | API a livello di provider per l'emissione strutturata di tool call |
| Dichiarazione di strumento | "Spec dello strumento" | Nome + descrizione + payload di input in JSON Schema |
| `tool_choice` | "Forza / vieta" | Modalità auto / required / none / nome specifico |
| Strict mode | "Imposizione dello schema" | Flag di OpenAI che vincola la decodifica a rispettare lo schema |
| Blocco `tool_use` | "La forma di chiamata di Anthropic" | Blocco di contenuto inline con id, name, input |
| Part `functionCall` | "La forma di chiamata di Gemini" | Una voce di `parts[]` che contiene name, args e id |
| Argomenti come stringa | "JSON come stringa" | OpenAI restituisce gli argomenti come stringa JSON, non come oggetto |
| Tool call parallele | "Fan-out in un turno" | Più tool call in un solo messaggio dell'assistente |
| Refusal | "Il modello rifiuta" | Blocco di rifiuto, solo in strict mode, al posto di una chiamata |
| Sottoinsieme di OpenAPI 3.0 | "Stranezza dello schema Gemini" | Gemini usa un dialetto simile a JSON Schema con differenze minori |

## Letture consigliate

- [OpenAI — Function calling guide](https://platform.openai.com/docs/guides/function-calling) — riferimento canonico, inclusi strict mode e chiamate parallele
- [Anthropic — Tool use overview](https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/overview) — semantica dei blocchi `tool_use` e `tool_result`
- [Google — Gemini function calling](https://ai.google.dev/gemini-api/docs/function-calling) — chiamate parallele, id univoci e sottoinsieme OpenAPI
- [Vertex AI — Function calling reference](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/function-calling) — la superficie enterprise di Gemini
- [OpenAI — Structured outputs](https://platform.openai.com/docs/guides/structured-outputs) — dettagli sull'imposizione dello schema in strict mode
