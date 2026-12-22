# Structured Output: JSON, validazione dello schema, constrained decoding

> Il tuo LLM restituisce una stringa. La tua applicazione ha bisogno di JSON. Questo divario ha mandato in crash più sistemi in produzione di qualsiasi allucinazione del modello. Lo structured output è il ponte tra il linguaggio naturale e i dati tipizzati. Se lo fai bene, il tuo LLM diventa un'API affidabile. Se lo fai male, alle 3 di notte stai analizzando testo libero con le regex.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 10, Lessons 01-05 (LLMs from Scratch)
**Time:** ~90 minutes
**Related:** Phase 5 · 20 (Structured Outputs & Constrained Decoding) tratta la teoria a livello di decoder (logit processor FSM/CFG, Outlines, XGrammar). Questa lezione si concentra sulla superficie SDK usata in produzione (`response_format` di OpenAI, tool use di Anthropic, Instructor): leggi prima Phase 5 · 20 se vuoi capire cosa succede sotto l'API.

## Obiettivi di apprendimento

- Implementare output in modalità JSON e vincolati da uno schema usando i parametri delle API di OpenAI e Anthropic
- Costruire un livello di validazione con Pydantic che rifiuta gli output malformati dell'LLM e riprova con un feedback sull'errore
- Spiegare come il constrained decoding forza un JSON valido a livello di token, senza post-elaborazione
- Progettare prompt di estrazione robusti che convertano in modo affidabile testo non strutturato in strutture dati tipizzate

## Il problema

Chiedi a un LLM: "Estrai il nome del prodotto, il prezzo e la disponibilità da questo testo." Risponde:

```
The product is the Sony WH-1000XM5 headphones, which cost $348.00 and are currently in stock.
```

È una risposta perfettamente corretta. Ed è anche del tutto inutile per la tua applicazione. Il tuo sistema di magazzino ha bisogno di `{"product": "Sony WH-1000XM5", "price": 348.00, "in_stock": true}`. Ti serve un oggetto JSON con chiavi precise, tipi precisi e vincoli precisi sui valori. Non ti serve una frase.

La soluzione ingenua: aggiungere "Rispondi in JSON" al prompt. Funziona il 90% delle volte. Nell'altro 10% il modello racchiude il JSON in recinzioni di codice markdown, oppure aggiunge un preambolo come "Ecco il JSON:", oppure produce JSON sintatticamente non valido perché ha chiuso una parentesi troppo presto. Il tuo parser JSON va in crash. La tua pipeline si rompe. Aggiungi un try/except e un ciclo di retry. Il retry a volte produce dati diversi. Ora hai un problema di coerenza oltre al problema di parsing.

Questo non è un problema di prompt engineering. È un problema di decoding. Il modello genera token da sinistra a destra. A ogni posizione sceglie il token successivo più probabile da un vocabolario di oltre 100K opzioni. La maggior parte di quelle opzioni produrrebbe JSON non valido in quella posizione. Se il modello ha appena emesso `{"price":`, il token successivo deve essere una cifra, un apice doppio (per una stringa), `null`, `true`, `false` o un segno meno. Qualsiasi altra cosa produce JSON non valido. Senza vincoli, il modello potrebbe scegliere una parola inglese del tutto sensata ma catastrofica dal punto di vista sintattico.

## Il concetto

### Lo spettro dello structured output

Ci sono quattro livelli di controllo dello structured output, ciascuno più affidabile del precedente.

```mermaid
graph LR
    subgraph Spectrum["Structured Output Spectrum"]
        direction LR
        A["Prompt-based\n'Return JSON'\n~90% valid"] --> B["JSON Mode\nGuaranteed valid JSON\nNo schema guarantee"]
        B --> C["Schema Mode\nJSON + matches schema\nGuaranteed compliance"]
        C --> D["Constrained Decoding\nToken-level enforcement\n100% compliance"]
    end

    style A fill:#1a1a2e,stroke:#ff6b6b,color:#fff
    style B fill:#1a1a2e,stroke:#ffa500,color:#fff
    style C fill:#1a1a2e,stroke:#51cf66,color:#fff
    style D fill:#1a1a2e,stroke:#0f3460,color:#fff
```

**Basato sul prompt** ("Rispondi in JSON valido"): nessuna imposizione. Il modello di solito obbedisce, ma a volte no. Affidabilità: ~90%. Modalità di errore: recinzioni markdown, testo di preambolo, output troncato, struttura sbagliata.

**Modalità JSON**: l'API garantisce che l'output sia JSON valido. `response_format: { type: "json_object" }` di OpenAI la abilita. L'output verrà analizzato senza errori. Ma potrebbe non corrispondere allo schema che ti aspetti: chiavi in più, tipi sbagliati, campi mancanti.

**Modalità schema**: l'API riceve un JSON Schema e garantisce che l'output lo rispetti. Nel 2026 ogni provider importante lo supporta in modo nativo: `response_format: { type: "json_schema", json_schema: {...} }` di OpenAI (anche come `tool_choice="required"`), il tool use di Anthropic con `input_schema` e `response_schema` + `response_mime_type: "application/json"` di Gemini. L'output ha esattamente le chiavi, i tipi e i vincoli che hai specificato.

**Constrained decoding**: a ogni posizione di token durante la generazione, il decoder maschera tutti i token che produrrebbero un output non valido. Se lo schema richiede un numero e il modello sta per emettere una lettera, quel token riceve probabilità zero. Il modello può produrre solo token che portano a un output valido. È ciò che la modalità structured output di OpenAI e librerie come Outlines e Guidance implementano sotto il cofano.

### JSON Schema: il linguaggio del contratto

JSON Schema è il modo in cui dici al modello (o al livello di validazione) quale forma deve avere l'output. Ogni sistema importante di structured output lo usa.

```json
{
  "type": "object",
  "properties": {
    "product": { "type": "string" },
    "price": { "type": "number", "minimum": 0 },
    "in_stock": { "type": "boolean" },
    "categories": {
      "type": "array",
      "items": { "type": "string" }
    }
  },
  "required": ["product", "price", "in_stock"]
}
```

Questo schema dice: l'output deve essere un oggetto con un `product` di tipo stringa, un `price` numerico non negativo, un `in_stock` booleano e un array facoltativo di stringhe `categories`. Qualsiasi output che non corrisponde viene rifiutato.

Gli schemi gestiscono i casi difficili: oggetti annidati, array con elementi tipizzati, enum (vincolano una stringa a valori specifici), pattern matching (regex sulle stringhe) e combinatori (oneOf, anyOf, allOf per output polimorfi).

### Il pattern Pydantic

In Python non scrivi JSON Schema a mano. Definisci un modello Pydantic e lui genera lo schema per te.

```python
from pydantic import BaseModel

class Product(BaseModel):
    product: str
    price: float
    in_stock: bool
    categories: list[str] = []
```

Questo produce lo stesso JSON Schema di prima. La libreria Instructor (e l'SDK di OpenAI) accettano direttamente i modelli Pydantic: passi la classe del modello e ottieni un'istanza validata. Se l'output dell'LLM non corrisponde, Instructor riprova automaticamente.

### Function calling / tool use

Un'interfaccia alternativa per lo stesso problema. Invece di chiedere al modello di produrre direttamente JSON, definisci degli "strumenti" (funzioni) con parametri tipizzati. Il modello emette una chiamata di funzione con argomenti strutturati. OpenAI la chiama "function calling". Anthropic la chiama "tool use". Il risultato è lo stesso: dati strutturati.

```mermaid
graph TD
    subgraph ToolUse["Tool Use Flow"]
        U["User: Extract product info\nfrom this review text"] --> M["Model processes input"]
        M --> TC["Tool Call:\nextract_product(\n  product='Sony WH-1000XM5',\n  price=348.00,\n  in_stock=true\n)"]
        TC --> V["Validate against\nfunction schema"]
        V --> R["Structured Result:\n{product, price, in_stock}"]
    end

    style U fill:#1a1a2e,stroke:#0f3460,color:#fff
    style TC fill:#1a1a2e,stroke:#e94560,color:#fff
    style V fill:#1a1a2e,stroke:#ffa500,color:#fff
    style R fill:#1a1a2e,stroke:#51cf66,color:#fff
```

Il tool use è preferibile quando il modello deve scegliere quale funzione chiamare, non solo riempire i parametri. Se hai 10 schemi di estrazione diversi e il modello deve scegliere quello giusto in base all'input, il tool use ti dà sia la selezione dello schema sia lo structured output.

### Modalità di errore comuni

Anche con l'imposizione dello schema, gli structured output possono fallire in modi sottili.

**Valori allucinati**: l'output corrisponde allo schema ma contiene dati inventati. Il modello produce `{"price": 299.99}` quando il testo dice $348. La validazione dello schema non può accorgersene: il tipo è corretto, il valore è sbagliato.

**Confusione sugli enum**: vincoli un campo a `["in_stock", "out_of_stock", "preorder"]`. Il modello produce `"available"`: semanticamente corretto, ma non presente nell'insieme ammesso. Un buon constrained decoding lo impedisce. Gli approcci basati sul prompt no.

**Profondità degli oggetti annidati**: gli schemi molto annidati (4+ livelli) producono più errori. Ogni livello di annidamento è un altro punto in cui il modello può perdere il filo della struttura.

**Lunghezza degli array**: il modello può produrre troppi o troppo pochi elementi in un array. Gli schemi supportano `minItems` e `maxItems`, ma non tutti i provider li impongono a livello di decoding.

**Omissione dei campi facoltativi**: il modello omette campi tecnicamente facoltativi ma semanticamente importanti per il tuo caso d'uso. Impostali come obbligatori nello schema anche se i dati a volte mancano: costringi il modello a produrre `null` in modo esplicito.

```figure
mx-schema-funnel
```

## Costruiscilo

### Passo 1: validatore di JSON Schema

Costruisci da zero un validatore che controlla se un oggetto Python corrisponde a un JSON Schema. È ciò che gira lato output per verificare la conformità.

```python
import json

def validate_schema(data, schema):
    errors = []
    _validate(data, schema, "", errors)
    return errors

def _validate(data, schema, path, errors):
    schema_type = schema.get("type")

    if schema_type == "object":
        if not isinstance(data, dict):
            errors.append(f"{path}: expected object, got {type(data).__name__}")
            return
        for key in schema.get("required", []):
            if key not in data:
                errors.append(f"{path}.{key}: required field missing")
        properties = schema.get("properties", {})
        for key, value in data.items():
            if key in properties:
                _validate(value, properties[key], f"{path}.{key}", errors)

    elif schema_type == "array":
        if not isinstance(data, list):
            errors.append(f"{path}: expected array, got {type(data).__name__}")
            return
        min_items = schema.get("minItems", 0)
        max_items = schema.get("maxItems", float("inf"))
        if len(data) < min_items:
            errors.append(f"{path}: array has {len(data)} items, minimum is {min_items}")
        if len(data) > max_items:
            errors.append(f"{path}: array has {len(data)} items, maximum is {max_items}")
        items_schema = schema.get("items", {})
        for i, item in enumerate(data):
            _validate(item, items_schema, f"{path}[{i}]", errors)

    elif schema_type == "string":
        if not isinstance(data, str):
            errors.append(f"{path}: expected string, got {type(data).__name__}")
            return
        enum_values = schema.get("enum")
        if enum_values and data not in enum_values:
            errors.append(f"{path}: '{data}' not in allowed values {enum_values}")

    elif schema_type == "number":
        if not isinstance(data, (int, float)):
            errors.append(f"{path}: expected number, got {type(data).__name__}")
            return
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if minimum is not None and data < minimum:
            errors.append(f"{path}: {data} is less than minimum {minimum}")
        if maximum is not None and data > maximum:
            errors.append(f"{path}: {data} is greater than maximum {maximum}")

    elif schema_type == "boolean":
        if not isinstance(data, bool):
            errors.append(f"{path}: expected boolean, got {type(data).__name__}")

    elif schema_type == "integer":
        if not isinstance(data, int) or isinstance(data, bool):
            errors.append(f"{path}: expected integer, got {type(data).__name__}")
```

### Passo 2: dal modello in stile Pydantic allo schema

Costruisci un convertitore minimo da classe a schema. Definisci una classe Python e genera automaticamente il suo JSON Schema.

```python
class SchemaField:
    def __init__(self, field_type, required=True, default=None, enum=None, minimum=None, maximum=None):
        self.field_type = field_type
        self.required = required
        self.default = default
        self.enum = enum
        self.minimum = minimum
        self.maximum = maximum

def python_type_to_schema(field):
    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
    }

    schema = {}

    if field.field_type in type_map:
        schema["type"] = type_map[field.field_type]
    elif field.field_type == list:
        schema["type"] = "array"
        schema["items"] = {"type": "string"}
    elif isinstance(field.field_type, dict):
        schema = field.field_type

    if field.enum:
        schema["enum"] = field.enum
    if field.minimum is not None:
        schema["minimum"] = field.minimum
    if field.maximum is not None:
        schema["maximum"] = field.maximum

    return schema

def model_to_schema(name, fields):
    properties = {}
    required = []

    for field_name, field in fields.items():
        properties[field_name] = python_type_to_schema(field)
        if field.required:
            required.append(field_name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }
```

### Passo 3: filtro di token vincolato

Simula il constrained decoding. Data una stringa JSON parziale e uno schema, determina quali categorie di token sono valide nella posizione corrente.

```python
def next_valid_tokens(partial_json, schema):
    stripped = partial_json.strip()

    if not stripped:
        return ["{"]

    try:
        json.loads(stripped)
        return ["<EOS>"]
    except json.JSONDecodeError:
        pass

    last_char = stripped[-1] if stripped else ""

    if last_char == "{":
        return ['"', "}"]
    elif last_char == '"':
        if stripped.endswith('":'):
            return ['"', "0-9", "true", "false", "null", "[", "{"]
        return ["a-z", '"']
    elif last_char == ":":
        return [" ", '"', "0-9", "true", "false", "null", "[", "{"]
    elif last_char == ",":
        return [" ", '"', "{", "["]
    elif last_char in "0123456789":
        return ["0-9", ".", ",", "}", "]"]
    elif last_char == "}":
        return [",", "}", "]", "<EOS>"]
    elif last_char == "]":
        return [",", "}", "<EOS>"]
    elif last_char == "[":
        return ['"', "0-9", "true", "false", "null", "{", "[", "]"]
    else:
        return ["any"]

def demonstrate_constrained_decoding():
    partial_states = [
        '',
        '{',
        '{"product"',
        '{"product":',
        '{"product": "Sony"',
        '{"product": "Sony",',
        '{"product": "Sony", "price":',
        '{"product": "Sony", "price": 348',
        '{"product": "Sony", "price": 348}',
    ]

    print(f"{'Partial JSON':<45} {'Valid Next Tokens'}")
    print("-" * 80)
    for state in partial_states:
        valid = next_valid_tokens(state, {})
        display = state if state else "(empty)"
        print(f"{display:<45} {valid}")
```

### Passo 4: pipeline di estrazione

Combina tutto in una pipeline di estrazione: definisci uno schema, simula un LLM che produce structured output, valida l'output e gestisci i retry.

```python
def simulate_llm_extraction(text, schema, attempt=0):
    if "headphones" in text.lower() or "sony" in text.lower():
        if attempt == 0:
            return '{"product": "Sony WH-1000XM5", "price": 348.00, "in_stock": true, "categories": ["audio", "headphones"]}'
        return '{"product": "Sony WH-1000XM5", "price": 348.00, "in_stock": true}'

    if "laptop" in text.lower():
        return '{"product": "MacBook Pro 16", "price": 2499.00, "in_stock": false, "categories": ["computers"]}'

    return '{"product": "Unknown", "price": 0, "in_stock": false}'

def extract_with_retry(text, schema, max_retries=3):
    for attempt in range(max_retries):
        raw = simulate_llm_extraction(text, schema, attempt)

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            print(f"  Attempt {attempt + 1}: JSON parse error -- {e}")
            continue

        errors = validate_schema(data, schema)
        if not errors:
            return data

        print(f"  Attempt {attempt + 1}: Schema validation errors -- {errors}")

    return None

product_schema = {
    "type": "object",
    "properties": {
        "product": {"type": "string"},
        "price": {"type": "number", "minimum": 0},
        "in_stock": {"type": "boolean"},
        "categories": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["product", "price", "in_stock"],
}
```

### Passo 5: esegui la pipeline completa

```python
def run_demo():
    print("=" * 60)
    print("  Structured Output Pipeline Demo")
    print("=" * 60)

    print("\n--- Schema Definition ---")
    product_fields = {
        "product": SchemaField(str),
        "price": SchemaField(float, minimum=0),
        "in_stock": SchemaField(bool),
        "categories": SchemaField(list, required=False),
    }
    generated_schema = model_to_schema("Product", product_fields)
    print(json.dumps(generated_schema, indent=2))

    print("\n--- Schema Validation ---")
    test_cases = [
        ({"product": "Test", "price": 10.0, "in_stock": True}, "Valid object"),
        ({"product": "Test", "price": -5.0, "in_stock": True}, "Negative price"),
        ({"product": "Test", "in_stock": True}, "Missing price"),
        ({"product": "Test", "price": "ten", "in_stock": True}, "String as price"),
        ("not an object", "String instead of object"),
    ]

    for data, label in test_cases:
        errors = validate_schema(data, product_schema)
        status = "PASS" if not errors else f"FAIL: {errors}"
        print(f"  {label}: {status}")

    print("\n--- Constrained Decoding Simulation ---")
    demonstrate_constrained_decoding()

    print("\n--- Extraction Pipeline ---")
    texts = [
        "The Sony WH-1000XM5 headphones are priced at $348 and currently available.",
        "The new MacBook Pro 16-inch laptop costs $2499 but is sold out.",
        "This is a random sentence with no product info.",
    ]

    for text in texts:
        print(f"\n  Input: {text[:60]}...")
        result = extract_with_retry(text, product_schema)
        if result:
            print(f"  Output: {json.dumps(result)}")
        else:
            print(f"  Output: FAILED after retries")
```

## Usalo

### Structured Outputs di OpenAI

```python
# from openai import OpenAI
# from pydantic import BaseModel
#
# client = OpenAI()
#
# class Product(BaseModel):
#     product: str
#     price: float
#     in_stock: bool
#
# response = client.beta.chat.completions.parse(
#     model="gpt-5-mini",
#     messages=[
#         {"role": "system", "content": "Extract product information."},
#         {"role": "user", "content": "Sony WH-1000XM5, $348, in stock"},
#     ],
#     response_format=Product,
# )
#
# product = response.choices[0].message.parsed
# print(product.product, product.price, product.in_stock)
```

La modalità structured output di OpenAI usa internamente il constrained decoding. Ogni token generato dal modello è garantito per produrre un output che corrisponde allo schema Pydantic. Nessun retry necessario. Nessuna validazione necessaria. Il vincolo è incorporato nel processo di decoding.

### Tool use di Anthropic

```python
# import anthropic
#
# client = anthropic.Anthropic()
#
# response = client.messages.create(
#     model="claude-opus-4-7",
#     max_tokens=1024,
#     tools=[{
#         "name": "extract_product",
#         "description": "Extract product information from text",
#         "input_schema": {
#             "type": "object",
#             "properties": {
#                 "product": {"type": "string"},
#                 "price": {"type": "number"},
#                 "in_stock": {"type": "boolean"},
#             },
#             "required": ["product", "price", "in_stock"],
#         },
#     }],
#     messages=[{"role": "user", "content": "Extract: Sony WH-1000XM5, $348, in stock"}],
# )
```

Anthropic ottiene lo structured output tramite il tool use. Il modello emette una chiamata di strumento con argomenti strutturati che corrispondono all'input_schema. Stesso risultato, superficie API diversa.

### Libreria Instructor

```python
# pip install instructor
# import instructor
# from openai import OpenAI
# from pydantic import BaseModel
#
# client = instructor.from_openai(OpenAI())
#
# class Product(BaseModel):
#     product: str
#     price: float
#     in_stock: bool
#
# product = client.chat.completions.create(
#     model="gpt-5-mini",
#     response_model=Product,
#     messages=[{"role": "user", "content": "Sony WH-1000XM5, $348, in stock"}],
# )
```

Instructor incapsula qualsiasi client LLM e aggiunge retry automatici con validazione. Se il primo tentativo fallisce la validazione, rimanda gli errori al modello come contesto e gli chiede di correggere l'output. Funziona con qualsiasi provider, non solo con OpenAI.

## Mettilo in produzione

Questa lezione produce `outputs/prompt-structured-extractor.md`: un template di prompt riutilizzabile che estrae dati strutturati da qualsiasi testo a partire da una definizione di schema. Gli dai un JSON Schema e del testo non strutturato, e restituisce JSON validato.

Produce anche `outputs/skill-structured-outputs.md`: un framework decisionale per scegliere la giusta strategia di structured output in base al provider, ai requisiti di affidabilità e alla complessità dello schema.

## Esercizi

1. Estendi il validatore di schemi per supportare `oneOf` (i dati devono corrispondere esattamente a uno tra più schemi). Gestisce gli output polimorfi, per esempio un campo che può essere un oggetto `Product` o un oggetto `Service` con forme diverse.

2. Costruisci uno strumento di "schema diff" che confronta due schemi e individua le modifiche che rompono la compatibilità (campi obbligatori rimossi, tipi cambiati) rispetto a quelle che non la rompono (campi facoltativi aggiunti, vincoli allentati). È essenziale per versionare in produzione i tuoi schemi di estrazione.

3. Implementa un simulatore di constrained decoding più realistico. Dati un JSON Schema e un vocabolario di 100 token (lettere, cifre, punteggiatura, parole chiave), percorri la generazione passo per passo, mascherando i token non validi a ogni posizione. Misura quale percentuale del vocabolario è valida a ogni passo.

4. Costruisci una suite di eval per l'estrazione. Crea 50 descrizioni di prodotti con output JSON etichettati a mano. Esegui la tua pipeline di estrazione su tutte e 50 e misura corrispondenza esatta, accuratezza a livello di campo e conformità dei tipi. Individua quali campi sono più difficili da estrarre correttamente.

5. Aggiungi dei "punteggi di confidenza" alla tua pipeline di estrazione. Per ogni campo estratto, stima quanto è sicuro il modello (in base alle probabilità dei token, oppure eseguendo l'estrazione 3 volte e misurando la coerenza). Segnala i campi con bassa confidenza per la revisione umana.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Modalità JSON | "Restituisce JSON" | Flag dell'API che garantisce un output JSON sintatticamente valido, ma non impone alcuno schema particolare |
| Structured output | "JSON tipizzato" | Output che corrisponde a uno specifico JSON Schema, con chiavi, tipi e vincoli corretti |
| Constrained decoding | "Generazione guidata" | A ogni posizione di token, maschera i token che produrrebbero un output non valido: garantisce una conformità allo schema del 100% |
| JSON Schema | "Un template JSON" | Un linguaggio dichiarativo per descrivere struttura, tipi e vincoli dei dati JSON (usato da OpenAPI, JSON Forms, ecc.) |
| Pydantic | "Dataclass potenziate" | Libreria Python che definisce modelli di dati con validazione dei tipi, usata da FastAPI e Instructor per generare JSON Schema |
| Function calling | "Tool use" | L'LLM emette un'invocazione di funzione strutturata (nome + argomenti tipizzati) invece di testo libero: OpenAI e Anthropic lo supportano entrambi |
| Instructor | "Pydantic per gli LLM" | Libreria Python che incapsula i client LLM per restituire istanze Pydantic validate, con retry automatico in caso di validazione fallita |
| Token masking | "Filtrare il vocabolario" | Impostare a zero le probabilità di specifici token durante la generazione, così il modello non può produrli |
| Conformità allo schema | "Rispetta la forma" | L'output ha tutti i campi obbligatori, i tipi corretti, valori entro i vincoli e nessun campo extra non ammesso |
| Ciclo di retry | "Riprova finché funziona" | Rimandare gli errori di validazione al modello e chiedergli di correggere l'output: Instructor lo fa automaticamente, fino a un massimo configurabile |

## Letture consigliate

- [OpenAI Structured Outputs Guide](https://platform.openai.com/docs/guides/structured-outputs) -- documentazione ufficiale sul constrained decoding basato su JSON Schema nell'API di OpenAI
- [Willard & Louf, 2023 -- "Efficient Guided Generation for Large Language Models"](https://arxiv.org/abs/2307.09702) -- il paper di Outlines, che descrive come compilare i JSON Schema in automi a stati finiti per vincoli a livello di token
- [Instructor documentation](https://python.useinstructor.com/) -- la libreria di riferimento per ottenere structured output da qualsiasi LLM con validazione Pydantic e retry
- [Anthropic Tool Use Guide](https://docs.anthropic.com/en/docs/tool-use) -- come Claude implementa lo structured output tramite tool use con l'input_schema in JSON Schema
- [JSON Schema specification](https://json-schema.org/) -- la specifica completa del linguaggio di schema usato da ogni sistema importante di structured output
- [Outlines library](https://github.com/outlines-dev/outlines) -- generazione vincolata open source con regex e JSON Schema compilati in automi a stati finiti
- [Dong et al., "XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models" (MLSys 2025)](https://arxiv.org/abs/2411.15100) -- l'attuale motore di grammatiche allo stato dell'arte; compilazione ad automa a pila che maschera i token a ~100 ns / token.
- [Beurer-Kellner et al., "Prompting Is Programming: A Query Language for Large Language Models" (LMQL)](https://arxiv.org/abs/2212.06094) -- il paper LMQL che inquadra il constrained decoding come un linguaggio di query con vincoli di tipo e di valore.
- [Microsoft Guidance (framework docs)](https://github.com/guidance-ai/guidance) -- generazione vincolata guidata da template; complemento indipendente dal vendor a Outlines e XGrammar.
