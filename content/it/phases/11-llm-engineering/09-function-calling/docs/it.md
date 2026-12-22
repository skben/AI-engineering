# Function calling e uso degli strumenti

> Gli LLM non sanno fare nulla. Generano testo. Questa è l'intera capacità. Non possono controllare il meteo, interrogare un database, inviare un'email, eseguire codice o leggere un file. Ogni "agent AI" che hai visto è un LLM che genera JSON per dire quale funzione chiamare, e poi è il tuo codice a chiamarla davvero. Il modello è il cervello. Gli strumenti sono le mani. Il function calling è il sistema nervoso che li collega.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 11 Lesson 03 (Structured Outputs)
**Time:** ~75 minutes
**Related:** Phase 11 · 14 (Model Context Protocol) — quando uno strumento è condiviso tra più host, passa dal function calling inline a un server MCP. Questa lezione tratta il caso inline; MCP tratta il caso del protocollo.

## Obiettivi di apprendimento

- Implementare un ciclo di function calling: definire gli schemi degli strumenti, fare il parsing del JSON di tool call del modello, eseguire le funzioni e restituire i risultati
- Progettare schemi di strumenti con descrizioni chiare e parametri tipizzati che il modello possa invocare in modo affidabile
- Costruire un ciclo di agent multi-turno che concatena più chiamate di funzione per rispondere a query complesse
- Gestire i casi limite del function calling: chiamate parallele, propagazione degli errori e prevenzione dei cicli infiniti di strumenti

## Il problema

Costruisci un chatbot. Un utente chiede: "What's the weather in Tokyo right now?"

Il modello risponde: "I don't have access to real-time weather data, but based on the season, Tokyo is likely around 15 degrees Celsius..."

È un'allucinazione travestita da avvertenza. Il modello non conosce il meteo. Non lo conoscerà mai. Il meteo cambia ogni ora. I dati di addestramento del modello risalgono a mesi fa.

La risposta corretta richiede di chiamare l'API di OpenWeatherMap, ottenere la temperatura attuale e restituire il numero reale. Il modello non può chiamare le API. Il tuo codice sì. Il pezzo mancante: un protocollo strutturato che permetta al modello di dire "devo chiamare l'API del meteo con questi argomenti" e permetta al tuo codice di eseguire la chiamata e restituire il risultato.

Questo è il function calling. Il modello produce JSON strutturato che descrive quale funzione invocare e con quali argomenti. La tua applicazione esegue la funzione. Il risultato torna nella conversazione. Il modello usa il risultato per produrre la risposta finale.

Senza function calling gli LLM sono enciclopedie. Con il function calling diventano agent.

## Il concetto

### Il ciclo del function calling

Ogni interazione di uso degli strumenti segue lo stesso ciclo in 5 passi.

```mermaid
sequenceDiagram
    participant U as User
    participant A as Application
    participant M as Model
    participant T as Tool

    U->>A: "What's the weather in Tokyo?"
    A->>M: messages + tool definitions
    M->>A: tool_call: get_weather(city="Tokyo")
    A->>T: Execute get_weather("Tokyo")
    T->>A: {"temp": 18, "condition": "cloudy"}
    A->>M: tool_result + conversation
    M->>A: "It's 18C and cloudy in Tokyo."
    A->>U: Final response
```

Passo 1: l'utente invia un messaggio. Passo 2: il modello riceve il messaggio insieme alle definizioni degli strumenti (JSON Schema che descrive le funzioni disponibili). Passo 3: invece di rispondere con del testo, il modello produce una tool call, cioè un oggetto JSON strutturato con il nome della funzione e gli argomenti. Passo 4: il tuo codice esegue la funzione e cattura il risultato. Passo 5: il risultato torna al modello, che ora ha dati reali per produrre la risposta finale.

Il modello non esegue mai nulla. Decide soltanto cosa chiamare e con quali argomenti. L'esecutore è il tuo codice.

### Definizioni degli strumenti: il contratto JSON Schema

Ogni strumento è definito da un JSON Schema che dice al modello cosa fa la funzione, quali argomenti accetta e di che tipo devono essere.

```json
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "Get current weather for a city. Returns temperature in Celsius and conditions.",
    "parameters": {
      "type": "object",
      "properties": {
        "city": {
          "type": "string",
          "description": "City name, e.g. 'Tokyo' or 'San Francisco'"
        },
        "units": {
          "type": "string",
          "enum": ["celsius", "fahrenheit"],
          "description": "Temperature units"
        }
      },
      "required": ["city"]
    }
  }
}
```

I campi `description` sono fondamentali. Il modello li legge per decidere quando e come usare lo strumento. Una descrizione vaga come "gets weather" produce una scelta dello strumento peggiore di "Get current weather for a city. Returns temperature in Celsius and conditions." La descrizione è un prompt per la scelta dello strumento.

### Confronto tra provider

Ogni provider importante supporta il function calling, ma la superficie dell'API cambia.

| Provider | Parametro API | Formato della tool call | Chiamate parallele | Chiamata forzata |
|----------|--------------|-----------------|---------------|----------------|
| OpenAI (GPT-5, o4) | `tools` | `tool_calls[].function` | Sì (più di una per turno) | `tool_choice="required"` |
| Anthropic (Claude 4.6/4.7) | `tools` | `content[].type="tool_use"` | Sì (più blocchi) | `tool_choice={"type":"any"}` |
| Google (Gemini 3) | `function_declarations` | `functionCall` | Sì | `function_calling_config` |
| Open-weight (Llama 4, Qwen3, DeepSeek-V3) | `tools` nativo su Llama 4; Hermes o ChatML sugli altri | Misto | Dipende dal modello | Basata su prompt oppure `tool_choice` se supportato |

Nel 2026 i tre provider closed sono convergiti su formati quasi identici basati su JSON Schema. Llama 4 arriva con un campo `tools` nativo che ha la stessa forma di quello di OpenAI. I fine-tuning open-weight variano ancora: il formato Hermes (NousResearch) è il più diffuso per i fine-tuning di terze parti. Per strumenti condivisi tra più host, preferisci MCP (Phase 11 · 14) al function calling inline: il server è lo stesso per tutti.

### Tool choice: auto, required, specifico

Sei tu a controllare quando il modello usa gli strumenti.

**Auto** (default): il modello decide se chiamare uno strumento o rispondere direttamente. "What's 2+2?" -- risponde direttamente. "What's the weather?" -- chiama lo strumento.

**Required**: il modello deve chiamare almeno uno strumento. Usalo quando sai che l'intento dell'utente richiede uno strumento. Evita che il modello tiri a indovinare invece di cercare dati reali.

**Funzione specifica**: obbliga il modello a chiamare una funzione precisa. `tool_choice={"type":"function", "function": {"name": "get_weather"}}` garantisce che lo strumento del meteo venga chiamato, qualunque sia la query. Usalo per il routing, quando la logica a monte ha già stabilito quale strumento serve.

### Function calling parallelo

GPT-4o e Claude possono chiamare più funzioni in un singolo turno. Un utente chiede: "What's the weather in Tokyo and New York?" Il modello produce due tool call contemporaneamente:

```json
[
  {"name": "get_weather", "arguments": {"city": "Tokyo"}},
  {"name": "get_weather", "arguments": {"city": "New York"}}
]
```

Il tuo codice esegue entrambe (idealmente in modo concorrente), restituisce entrambi i risultati e il modello sintetizza un'unica risposta. Questo riduce i round trip da 2 a 1. Per gli agent con 5-10 tool call per query, la chiamata parallela riduce la latenza del 60-80%.

### Structured outputs e function calling

La Lezione 03 ha trattato gli structured outputs. Il function calling usa lo stesso meccanismo di JSON Schema, ma per uno scopo diverso.

**Structured outputs**: costringono il modello a produrre dati in una forma specifica. L'output è il prodotto finale. Esempio: estrarre le informazioni di un prodotto da un testo come `{name, price, in_stock}`.

**Function calling**: il modello dichiara l'intenzione di eseguire un'azione. L'output è un passo intermedio. Esempio: `get_weather(city="Tokyo")` -- il modello sta richiedendo un'azione, non producendo la risposta finale.

Usa gli structured outputs quando vuoi estrarre dati. Usa il function calling quando vuoi che il modello interagisca con sistemi esterni.

### Sicurezza: le regole non negoziabili

Il function calling è la capacità più pericolosa che puoi dare a un LLM. Il modello sceglie cosa eseguire. Se il tuo insieme di strumenti include query a database, è il modello a costruire le query. Se include comandi di shell, è il modello a scriverli.

**Regola 1: non passare mai SQL generato dal modello direttamente a un database.** Il modello può generare, e genererà, DROP TABLE, injection con UNION o query che restituiscono ogni riga. Parametrizza sempre. Valida sempre. Usa sempre una allowlist di operazioni.

**Regola 2: metti le funzioni in allowlist.** Il modello può chiamare solo le funzioni che definisci esplicitamente. Non costruire mai uno strumento generico "esegui qualsiasi funzione per nome". Se hai 50 funzioni interne, esponi solo le 5 che servono all'utente.

**Regola 3: valida gli argomenti.** Il modello potrebbe passare come nome di città `"; DROP TABLE users; --"`. Valida ogni argomento rispetto a tipi, intervalli e formati attesi prima dell'esecuzione.

**Regola 4: sanifica i risultati degli strumenti.** Se uno strumento restituisce dati sensibili (chiavi API, PII, errori interni), filtrali prima di rimandarli al modello. Il modello riporterà i risultati degli strumenti nella sua risposta alla lettera.

**Regola 5: limita la frequenza delle tool call.** Un modello in un ciclo può chiamare gli strumenti centinaia di volte. Imposta un massimo (10-20 chiamate per conversazione è ragionevole). Interrompi i cicli infiniti.

### Gestione degli errori

Gli strumenti falliscono. Le API vanno in timeout. I database vanno giù. I file non esistono. Il modello deve sapere quando uno strumento fallisce e perché.

Restituisci gli errori come risultati strutturati dello strumento, non come eccezioni:

```json
{
  "error": true,
  "message": "City 'Toky' not found. Did you mean 'Tokyo'?",
  "code": "CITY_NOT_FOUND"
}
```

Il modello lo legge, corregge gli argomenti e riprova. I modelli sono bravi ad autocorreggersi partendo da messaggi di errore strutturati. Sono scarsi nel riprendersi da risposte vuote o da errori generici del tipo "something went wrong".

### MCP: Model Context Protocol

MCP è lo standard aperto di Anthropic per l'interoperabilità degli strumenti. Invece di far definire a ogni applicazione i propri strumenti, MCP offre un protocollo universale: gli strumenti sono serviti da server MCP e consumati da client MCP (come Claude Code, Cursor o la tua applicazione).

Un solo server MCP può esporre strumenti a qualsiasi client compatibile. Un server MCP per Postgres dà accesso al database a qualsiasi agent compatibile con MCP. Un server MCP per GitHub dà accesso ai repository a qualsiasi agent. Gli strumenti si definiscono una volta e si usano ovunque.

MCP sta al function calling come HTTP sta alle reti. Standardizza il livello di trasporto, così gli strumenti diventano portabili.

```figure
mx-tool-call-loop
```

## Costruiscilo

### Passo 1: definire il registro degli strumenti

Costruisci un registro che memorizza le definizioni degli strumenti e le loro implementazioni. Ogni strumento ha una definizione JSON Schema (ciò che vede il modello) e una funzione Python (ciò che esegue il tuo codice).

```python
import ast
import json
import math
import time
import hashlib


TOOL_REGISTRY = {}


def register_tool(name, description, parameters, function):
    TOOL_REGISTRY[name] = {
        "definition": {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        },
        "function": function,
    }
```

### Passo 2: implementare 5 strumenti

Costruisci una calcolatrice, una ricerca meteo, un simulatore di ricerca web, un lettore di file e un esecutore di codice.

```python
def calculator(expression, precision=2):
    allowed = set("0123456789+-*/.() ")
    if not all(c in allowed for c in expression):
        return {"error": True, "message": f"Invalid characters in expression: {expression}"}
    try:
        result = eval(expression, {"__builtins__": {}}, {"math": math})
        return {"result": round(float(result), precision), "expression": expression}
    except Exception as e:
        return {"error": True, "message": str(e)}


WEATHER_DB = {
    "tokyo": {"temp_c": 18, "condition": "cloudy", "humidity": 72, "wind_kph": 14},
    "new york": {"temp_c": 22, "condition": "sunny", "humidity": 45, "wind_kph": 8},
    "london": {"temp_c": 12, "condition": "rainy", "humidity": 88, "wind_kph": 22},
    "san francisco": {"temp_c": 16, "condition": "foggy", "humidity": 80, "wind_kph": 18},
    "sydney": {"temp_c": 25, "condition": "sunny", "humidity": 55, "wind_kph": 10},
}


def get_weather(city, units="celsius"):
    key = city.lower().strip()
    if key not in WEATHER_DB:
        suggestions = [c for c in WEATHER_DB if c.startswith(key[:3])]
        return {
            "error": True,
            "message": f"City '{city}' not found.",
            "suggestions": suggestions,
            "code": "CITY_NOT_FOUND",
        }
    data = WEATHER_DB[key].copy()
    if units == "fahrenheit":
        data["temp_f"] = round(data["temp_c"] * 9 / 5 + 32, 1)
        del data["temp_c"]
    data["city"] = city
    return data


SEARCH_DB = {
    "python function calling": [
        {"title": "OpenAI Function Calling Guide", "url": "https://platform.openai.com/docs/guides/function-calling", "snippet": "Learn how to connect LLMs to external tools."},
        {"title": "Anthropic Tool Use", "url": "https://docs.anthropic.com/en/docs/tool-use", "snippet": "Claude can interact with external tools and APIs."},
    ],
    "MCP protocol": [
        {"title": "Model Context Protocol", "url": "https://modelcontextprotocol.io", "snippet": "An open standard for connecting AI models to data sources."},
    ],
    "weather API": [
        {"title": "OpenWeatherMap API", "url": "https://openweathermap.org/api", "snippet": "Free weather API with current, forecast, and historical data."},
    ],
}


def web_search(query, max_results=3):
    key = query.lower().strip()
    for db_key, results in SEARCH_DB.items():
        if db_key in key or key in db_key:
            return {"query": query, "results": results[:max_results], "total": len(results)}
    return {"query": query, "results": [], "total": 0}


FILE_SYSTEM = {
    "data/config.json": '{"model": "gpt-4o", "temperature": 0.7, "max_tokens": 4096}',
    "data/users.csv": "name,email,role\nAlice,alice@example.com,admin\nBob,bob@example.com,user",
    "README.md": "# My Project\nA tool-use agent built from scratch.",
}


def read_file(path):
    if ".." in path or path.startswith("/"):
        return {"error": True, "message": "Path traversal not allowed.", "code": "FORBIDDEN"}
    if path not in FILE_SYSTEM:
        available = list(FILE_SYSTEM.keys())
        return {"error": True, "message": f"File '{path}' not found.", "available_files": available, "code": "NOT_FOUND"}
    content = FILE_SYSTEM[path]
    return {"path": path, "content": content, "size_bytes": len(content), "lines": content.count("\n") + 1}


def run_code(code, language="python"):
    if language != "python":
        return {"error": True, "message": f"Language '{language}' not supported. Only 'python' is available."}
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {"error": True, "message": f"SyntaxError: {e}", "code": "SYNTAX_ERROR"}
    unsafe_names = {"exec", "eval", "compile", "__import__", "open", "globals", "locals", "vars", "getattr", "setattr", "delattr"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return {"error": True, "message": "Forbidden operation: import is not allowed", "code": "SECURITY_VIOLATION"}
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            return {"error": True, "message": "Forbidden operation: dunder attribute access is not allowed", "code": "SECURITY_VIOLATION"}
        if isinstance(node, ast.Name) and node.id in unsafe_names:
            return {"error": True, "message": f"Forbidden operation: {node.id} is not allowed", "code": "SECURITY_VIOLATION"}
    try:
        local_vars = {}
        exec(code, {"__builtins__": {"print": print, "range": range, "len": len, "str": str, "int": int, "float": float, "list": list, "dict": dict, "sum": sum, "min": min, "max": max, "abs": abs, "round": round, "sorted": sorted, "enumerate": enumerate, "zip": zip, "map": map, "filter": filter, "math": math}}, local_vars)
        result = local_vars.get("result", None)
        return {"success": True, "result": result, "variables": {k: str(v) for k, v in local_vars.items() if not k.startswith("_")}}
    except Exception as e:
        return {"error": True, "message": f"{type(e).__name__}: {e}"}
```

Una blocklist basata su sottostringhe legge il codice come testo, quindi si lascia sfuggire tutto ciò che il confronto tra stringhe non trova scritto alla lettera. Se invece fai il parsing del codice in un albero sintattico e lo attraversi, la protezione può rifiutare le istruzioni `import`, l'accesso agli attributi dunder (le catene `__class__` e `__globals__` che risalgono all'interprete vero) e i nomi di builtin pericolosi in base alla struttura e non alla grafia. Anche così, considerala un filtro didattico, non un vero confine. Qualsiasi protezione nello stesso processo condivide l'interprete con il codice che esegue, e un malintenzionato determinato può comunque trovare oggetti raggiungibili. I sistemi di produzione eseguono il codice non fidato in un processo o in un container separato (un sottoprocesso con privilegi ridotti, gVisor, Firecracker o un esecutore di codice hosted), dove una fuga porta l'attaccante in una scatola usa e getta invece che nel tuo servizio.

### Passo 3: registrare tutti gli strumenti

```python
def register_all_tools():
    register_tool(
        "calculator", "Evaluate a mathematical expression. Supports +, -, *, /, parentheses, and decimals. Returns the numeric result.",
        {"type": "object", "properties": {"expression": {"type": "string", "description": "Math expression, e.g. '(10 + 5) * 3'"}, "precision": {"type": "integer", "description": "Decimal places in result", "default": 2}}, "required": ["expression"]},
        calculator,
    )
    register_tool(
        "get_weather", "Get current weather for a city. Returns temperature, condition, humidity, and wind speed.",
        {"type": "object", "properties": {"city": {"type": "string", "description": "City name, e.g. 'Tokyo' or 'San Francisco'"}, "units": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature units, defaults to celsius"}}, "required": ["city"]},
        get_weather,
    )
    register_tool(
        "web_search", "Search the web for information. Returns a list of results with title, URL, and snippet.",
        {"type": "object", "properties": {"query": {"type": "string", "description": "Search query"}, "max_results": {"type": "integer", "description": "Maximum results to return", "default": 3}}, "required": ["query"]},
        web_search,
    )
    register_tool(
        "read_file", "Read the contents of a file. Returns the file content, size, and line count.",
        {"type": "object", "properties": {"path": {"type": "string", "description": "Relative file path, e.g. 'data/config.json'"}}, "required": ["path"]},
        read_file,
    )
    register_tool(
        "run_code", "Run a small Python snippet behind a static-analysis guard and a restricted interpreter. This is a teaching filter, not real isolation. Set a 'result' variable to return output.",
        {"type": "object", "properties": {"code": {"type": "string", "description": "Python code to execute"}, "language": {"type": "string", "enum": ["python"], "description": "Programming language"}}, "required": ["code"]},
        run_code,
    )
```

### Passo 4: costruire il ciclo di function calling

Questo è il motore centrale. Simula il modello che decide quale strumento chiamare, esegue lo strumento e rimanda indietro i risultati.

```python
def simulate_model_decision(user_message, tools, conversation_history):
    msg = user_message.lower()

    if any(word in msg for word in ["weather", "temperature", "forecast"]):
        cities = []
        for city in WEATHER_DB:
            if city in msg:
                cities.append(city)
        if not cities:
            for word in msg.split():
                if word.capitalize() in [c.title() for c in WEATHER_DB]:
                    cities.append(word)
        if not cities:
            cities = ["tokyo"]
        calls = []
        for city in cities:
            calls.append({"name": "get_weather", "arguments": {"city": city.title()}})
        return calls

    if any(word in msg for word in ["calculate", "compute", "math", "what is", "how much"]):
        for token in msg.split():
            if any(c in token for c in "+-*/"):
                return [{"name": "calculator", "arguments": {"expression": token}}]
        if "+" in msg or "-" in msg or "*" in msg or "/" in msg:
            expr = "".join(c for c in msg if c in "0123456789+-*/.() ")
            if expr.strip():
                return [{"name": "calculator", "arguments": {"expression": expr.strip()}}]
        return [{"name": "calculator", "arguments": {"expression": "0"}}]

    if any(word in msg for word in ["search", "find", "look up", "google"]):
        query = msg.replace("search for", "").replace("look up", "").replace("find", "").strip()
        return [{"name": "web_search", "arguments": {"query": query}}]

    if any(word in msg for word in ["read", "file", "open", "cat", "show"]):
        for path in FILE_SYSTEM:
            if path.split("/")[-1].split(".")[0] in msg:
                return [{"name": "read_file", "arguments": {"path": path}}]
        return [{"name": "read_file", "arguments": {"path": "README.md"}}]

    if any(word in msg for word in ["run", "execute", "code", "python"]):
        return [{"name": "run_code", "arguments": {"code": "result = 'Hello from the sandbox!'", "language": "python"}}]

    return []


def execute_tool_call(tool_call):
    name = tool_call["name"]
    args = tool_call["arguments"]

    if name not in TOOL_REGISTRY:
        return {"error": True, "message": f"Unknown tool: {name}", "code": "UNKNOWN_TOOL"}

    tool = TOOL_REGISTRY[name]
    func = tool["function"]
    start = time.time()

    try:
        result = func(**args)
    except TypeError as e:
        result = {"error": True, "message": f"Invalid arguments: {e}"}

    elapsed_ms = round((time.time() - start) * 1000, 2)
    return {"tool": name, "result": result, "execution_time_ms": elapsed_ms}


def run_function_calling_loop(user_message, max_iterations=5):
    conversation = [{"role": "user", "content": user_message}]
    tool_definitions = [t["definition"] for t in TOOL_REGISTRY.values()]
    all_tool_results = []

    for iteration in range(max_iterations):
        tool_calls = simulate_model_decision(user_message, tool_definitions, conversation)

        if not tool_calls:
            break

        results = []
        for call in tool_calls:
            result = execute_tool_call(call)
            results.append(result)

        conversation.append({"role": "assistant", "content": None, "tool_calls": tool_calls})

        for result in results:
            conversation.append({"role": "tool", "content": json.dumps(result["result"]), "tool_name": result["tool"]})

        all_tool_results.extend(results)
        break

    return {"conversation": conversation, "tool_results": all_tool_results, "iterations": iteration + 1 if tool_calls else 0}
```

### Passo 5: validazione degli argomenti

Costruisci un validatore che controlla gli argomenti della tool call rispetto al JSON Schema prima dell'esecuzione.

```python
def validate_tool_arguments(tool_name, arguments):
    if tool_name not in TOOL_REGISTRY:
        return [f"Unknown tool: {tool_name}"]

    schema = TOOL_REGISTRY[tool_name]["definition"]["function"]["parameters"]
    errors = []

    if not isinstance(arguments, dict):
        return [f"Arguments must be an object, got {type(arguments).__name__}"]

    for required_field in schema.get("required", []):
        if required_field not in arguments:
            errors.append(f"Missing required argument: {required_field}")

    properties = schema.get("properties", {})
    for arg_name, arg_value in arguments.items():
        if arg_name not in properties:
            errors.append(f"Unknown argument: {arg_name}")
            continue

        prop_schema = properties[arg_name]
        expected_type = prop_schema.get("type")

        type_checks = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}
        if expected_type in type_checks:
            if not isinstance(arg_value, type_checks[expected_type]):
                errors.append(f"Argument '{arg_name}': expected {expected_type}, got {type(arg_value).__name__}")

        if "enum" in prop_schema and arg_value not in prop_schema["enum"]:
            errors.append(f"Argument '{arg_name}': '{arg_value}' not in {prop_schema['enum']}")

    return errors
```

### Passo 6: eseguire la demo

```python
def run_demo():
    register_all_tools()

    print("=" * 60)
    print("  Function Calling & Tool Use Demo")
    print("=" * 60)

    print("\n--- Registered Tools ---")
    for name, tool in TOOL_REGISTRY.items():
        desc = tool["definition"]["function"]["description"][:60]
        params = list(tool["definition"]["function"]["parameters"].get("properties", {}).keys())
        print(f"  {name}: {desc}...")
        print(f"    params: {params}")

    print(f"\n--- Argument Validation ---")
    validation_tests = [
        ("get_weather", {"city": "Tokyo"}, "Valid call"),
        ("get_weather", {}, "Missing required arg"),
        ("get_weather", {"city": "Tokyo", "units": "kelvin"}, "Invalid enum value"),
        ("calculator", {"expression": 123}, "Wrong type (int for string)"),
        ("unknown_tool", {"x": 1}, "Unknown tool"),
    ]
    for tool_name, args, label in validation_tests:
        errors = validate_tool_arguments(tool_name, args)
        status = "VALID" if not errors else f"ERRORS: {errors}"
        print(f"  {label}: {status}")

    print(f"\n--- Tool Execution ---")
    direct_tests = [
        {"name": "calculator", "arguments": {"expression": "(10 + 5) * 3 / 2"}},
        {"name": "get_weather", "arguments": {"city": "Tokyo"}},
        {"name": "get_weather", "arguments": {"city": "Mars"}},
        {"name": "web_search", "arguments": {"query": "python function calling"}},
        {"name": "read_file", "arguments": {"path": "data/config.json"}},
        {"name": "read_file", "arguments": {"path": "../etc/passwd"}},
        {"name": "run_code", "arguments": {"code": "result = sum(range(1, 101))"}},
        {"name": "run_code", "arguments": {"code": "import os; os.system('rm -rf /')"}},
    ]
    for call in direct_tests:
        result = execute_tool_call(call)
        print(f"\n  {call['name']}({json.dumps(call['arguments'])})")
        print(f"    -> {json.dumps(result['result'], indent=None)[:100]}")
        print(f"    time: {result['execution_time_ms']}ms")

    print(f"\n--- Full Function Calling Loop ---")
    test_queries = [
        "What's the weather in Tokyo?",
        "Calculate (100 + 250) * 0.15",
        "Search for MCP protocol",
        "Read the config file",
        "Run some Python code",
        "Tell me a joke",
    ]
    for query in test_queries:
        print(f"\n  User: {query}")
        result = run_function_calling_loop(query)
        if result["tool_results"]:
            for tr in result["tool_results"]:
                print(f"    Tool: {tr['tool']} ({tr['execution_time_ms']}ms)")
                print(f"    Result: {json.dumps(tr['result'], indent=None)[:90]}")
        else:
            print(f"    [No tool called -- direct response]")
        print(f"    Iterations: {result['iterations']}")

    print(f"\n--- Parallel Tool Calls ---")
    multi_city_query = "What's the weather in tokyo and london?"
    print(f"  User: {multi_city_query}")
    result = run_function_calling_loop(multi_city_query)
    print(f"  Tool calls made: {len(result['tool_results'])}")
    for tr in result["tool_results"]:
        city = tr["result"].get("city", "unknown")
        temp = tr["result"].get("temp_c", "N/A")
        print(f"    {city}: {temp}C, {tr['result'].get('condition', 'N/A')}")

    print(f"\n--- Security Checks ---")
    security_tests = [
        ("read_file", {"path": "../../etc/passwd"}),
        ("run_code", {"code": "import subprocess; subprocess.run(['ls'])"}),
        ("calculator", {"expression": "__import__('os').system('ls')"}),
    ]
    for tool_name, args in security_tests:
        result = execute_tool_call({"name": tool_name, "arguments": args})
        blocked = result["result"].get("error", False)
        print(f"  {tool_name}({list(args.values())[0][:40]}): {'BLOCKED' if blocked else 'ALLOWED'}")
```

## Usalo

### Function calling di OpenAI

```python
# from openai import OpenAI
#
# client = OpenAI()
#
# tools = [{
#     "type": "function",
#     "function": {
#         "name": "get_weather",
#         "description": "Get current weather for a city",
#         "parameters": {
#             "type": "object",
#             "properties": {
#                 "city": {"type": "string"},
#                 "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}
#             },
#             "required": ["city"]
#         }
#     }
# }]
#
# response = client.chat.completions.create(
#     model="gpt-4o",
#     messages=[{"role": "user", "content": "Weather in Tokyo?"}],
#     tools=tools,
#     tool_choice="auto",
# )
#
# tool_call = response.choices[0].message.tool_calls[0]
# args = json.loads(tool_call.function.arguments)
# result = get_weather(**args)
#
# final = client.chat.completions.create(
#     model="gpt-4o",
#     messages=[
#         {"role": "user", "content": "Weather in Tokyo?"},
#         response.choices[0].message,
#         {"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(result)},
#     ],
# )
# print(final.choices[0].message.content)
```

OpenAI restituisce le tool call in `response.choices[0].message.tool_calls`. Ogni chiamata ha un `id` che devi includere quando restituisci il risultato. Il modello usa questo ID per associare i risultati alle chiamate. GPT-4o può restituire più tool call in una singola risposta: itera ed eseguile tutte.

### Uso degli strumenti con Anthropic

```python
# import anthropic
#
# client = anthropic.Anthropic()
#
# response = client.messages.create(
#     model="claude-sonnet-5",
#     max_tokens=1024,
#     tools=[{
#         "name": "get_weather",
#         "description": "Get current weather for a city",
#         "input_schema": {
#             "type": "object",
#             "properties": {
#                 "city": {"type": "string"},
#                 "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}
#             },
#             "required": ["city"]
#         }
#     }],
#     messages=[{"role": "user", "content": "Weather in Tokyo?"}],
# )
#
# tool_block = next(b for b in response.content if b.type == "tool_use")
# result = get_weather(**tool_block.input)
#
# final = client.messages.create(
#     model="claude-sonnet-5",
#     max_tokens=1024,
#     tools=[...],
#     messages=[
#         {"role": "user", "content": "Weather in Tokyo?"},
#         {"role": "assistant", "content": response.content},
#         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_block.id, "content": json.dumps(result)}]},
#     ],
# )
```

Anthropic restituisce le tool call come blocchi di contenuto con `type: "tool_use"`. Il risultato dello strumento va in un messaggio utente con `type: "tool_result"`. Nota la differenza chiave: Anthropic usa `input_schema` per le definizioni dei parametri dello strumento, mentre OpenAI usa `parameters`.

### Integrazione con MCP

```python
# MCP servers expose tools over a standardized protocol.
# Any MCP-compatible client can discover and call these tools.
#
# Example: connecting to a Postgres MCP server
#
# from mcp import ClientSession, StdioServerParameters
# from mcp.client.stdio import stdio_client
#
# server_params = StdioServerParameters(
#     command="npx",
#     args=["-y", "@modelcontextprotocol/server-postgres", "postgresql://localhost/mydb"],
# )
#
# async with stdio_client(server_params) as (read, write):
#     async with ClientSession(read, write) as session:
#         await session.initialize()
#         tools = await session.list_tools()
#         result = await session.call_tool("query", {"sql": "SELECT count(*) FROM users"})
```

MCP separa l'implementazione degli strumenti dal loro consumo. Il server Postgres conosce SQL. Il server GitHub conosce l'API. Il tuo agent si limita a scoprire e chiamare gli strumenti, senza bisogno di codice specifico del provider per ogni integrazione.

## Mettilo in produzione

Questa lezione produce `outputs/prompt-tool-designer.md`, un template di prompt riutilizzabile per progettare definizioni di strumenti. Dagli la descrizione di ciò che vuoi che faccia uno strumento e produce la definizione JSON Schema completa, con descrizioni, tipi e vincoli.

Produce anche `outputs/skill-function-calling-patterns.md`, un framework decisionale per implementare il function calling in produzione, che copre progettazione degli strumenti, gestione degli errori, sicurezza e pattern specifici dei provider.

## Esercizi

1. **Aggiungi un sesto strumento: query al database.** Implementa uno strumento SQL simulato con una tabella in memoria. Lo strumento accetta il nome di una tabella e condizioni di filtro (non SQL grezzo). Verifica che il nome della tabella sia in una allowlist e che gli operatori di filtro siano limitati a `=`, `>`, `<`, `>=`, `<=`. Restituisci le righe corrispondenti come JSON.

2. **Implementa il retry con feedback sull'errore.** Quando una tool call fallisce (per esempio città non trovata), rimanda il messaggio di errore alla funzione di decisione del modello e lascia che corregga gli argomenti. Tieni traccia di quanti retry richiede ogni chiamata. Imposta un massimo di 3 retry per tool call.

3. **Costruisci un agent multi-step.** Alcune query richiedono di concatenare le tool call: "Read the config file and tell me what model is configured, then search the web for that model's pricing." Implementa un ciclo che gira finché il modello decide che non servono altri strumenti, passando i risultati accumulati a ogni passo decisionale. Limita a 10 iterazioni per prevenire i cicli infiniti.

4. **Misura l'accuratezza nella scelta dello strumento.** Crea 30 query di test con i nomi degli strumenti attesi. Esegui la tua funzione di decisione su tutte e 30 e misura la percentuale di volte in cui sceglie lo strumento corretto. Individua quali query causano più confusione tra gli strumenti.

5. **Implementa la cache delle tool call.** Se lo stesso strumento viene chiamato con argomenti identici entro 60 secondi, restituisci il risultato in cache invece di rieseguirlo. Usa un dizionario con chiave `(tool_name, frozenset(args.items()))`. Misura i cache hit rate in una conversazione di 20 query.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Function calling | "Uso degli strumenti" | Il modello produce JSON strutturato che descrive una funzione da invocare con argomenti specifici: la esegue il tuo codice, non il modello |
| Tool definition | "Schema della funzione" | Un oggetto JSON Schema che descrive nome, scopo, parametri e tipi di uno strumento: il modello lo legge per decidere quando e come usarlo |
| Tool choice | "Modalità di chiamata" | Controlla se il modello deve chiamare uno strumento (required), può chiamarlo (auto) o deve chiamarne uno preciso (named) |
| Parallel calling | "Multi-strumento" | Il modello produce più tool call in un singolo turno, riducendo i round trip: sia GPT-4o sia Claude lo supportano |
| Tool result | "Output della funzione" | Il valore restituito dall'esecuzione di uno strumento, rimandato al modello come messaggio così da usare dati reali nella risposta |
| Argument validation | "Controllo dell'input" | Verificare che gli argomenti generati dal modello rispettino tipi, intervalli e vincoli attesi prima di eseguire lo strumento |
| MCP | "Protocollo degli strumenti" | Model Context Protocol: lo standard aperto di Anthropic per esporre strumenti tramite server che qualsiasi client compatibile può scoprire e chiamare |
| Agent loop | "Ciclo ReAct" | Il ciclo iterativo in cui il modello decide lo strumento, il codice lo esegue e il risultato torna indietro, finché il modello ha abbastanza informazioni per rispondere |
| Tool poisoning | "Prompt injection tramite strumenti" | Un attacco in cui i risultati degli strumenti contengono istruzioni che manipolano il comportamento del modello: sanifica tutti gli output degli strumenti |
| Rate limiting | "Budget di chiamate" | Impostare un numero massimo di tool call per conversazione per prevenire cicli infiniti e costi API fuori controllo |

## Letture consigliate

- [OpenAI Function Calling Guide](https://platform.openai.com/docs/guides/function-calling) -- il riferimento definitivo sull'uso degli strumenti con GPT-4o, comprese chiamate parallele, chiamata forzata e argomenti strutturati
- [Anthropic Tool Use Guide](https://docs.anthropic.com/en/docs/tool-use) -- l'implementazione dell'uso degli strumenti di Claude con input_schema, risposte multi-strumento e configurazione di tool_choice
- [Model Context Protocol Specification](https://modelcontextprotocol.io) -- lo standard aperto per l'interoperabilità degli strumenti tra applicazioni AI, con architettura server/client
- [Schick et al., 2023 -- "Toolformer: Language Models Can Teach Themselves to Use Tools"](https://arxiv.org/abs/2302.04761) -- il paper fondamentale sull'addestrare gli LLM a decidere quando e come chiamare strumenti esterni
- [Patil et al., 2023 -- "Gorilla: Large Language Model Connected with Massive APIs"](https://arxiv.org/abs/2305.15334) -- fine-tuning di LLM per chiamate API accurate su 1,645 API con riduzione delle allucinazioni
- [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) -- benchmark in tempo reale che confronta l'accuratezza del function calling tra GPT-4o, Claude, Gemini e modelli open
- [Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (ICLR 2023)](https://arxiv.org/abs/2210.03629) -- il ciclo Thought-Action-Observation che fa da ciclo esterno dell'agent attorno a ogni tool call; dove finisce questa lezione, riprende la Phase 14.
- [Anthropic — Building effective agents (Dec 2024)](https://www.anthropic.com/research/building-effective-agents) -- cinque pattern componibili (prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer) costruiti a partire dalla singola primitiva di tool use.
