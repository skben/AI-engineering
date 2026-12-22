# API e chiavi

> Ogni API di AI funziona allo stesso modo: invii una richiesta, ricevi una risposta. I dettagli cambiano, lo schema no.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 0, Lesson 01
**Time:** ~30 minutes

## Obiettivi di apprendimento

- Conservare le chiavi API in modo sicuro usando variabili d'ambiente e file `.env`
- Fare una chiamata a un'API LLM sia con l'SDK Python di Anthropic sia con HTTP diretto
- Confrontare i formati di richiesta/risposta dell'SDK e dell'HTTP diretto per il debug
- Riconoscere e gestire gli errori API più comuni, compresi quelli di autenticazione e di limite di frequenza (rate limit)

## Il problema

Dalla fase 11 in poi chiamerai API di LLM (Anthropic, OpenAI, Google). Nelle fasi 13-16 costruirai agent che usano queste API in cicli. Devi sapere come funzionano le chiavi API, come conservarle in modo sicuro e come fare la tua prima chiamata API.

## Il concetto

```mermaid
sequenceDiagram
    participant C as Your Code
    participant S as API Server
    C->>S: HTTP Request (with API key)
    S->>C: HTTP Response (JSON)
```

Ogni chiamata API ha:
1. Un endpoint (URL)
2. Una chiave API (autenticazione)
3. Un corpo della richiesta (cosa vuoi)
4. Un corpo della risposta (cosa ricevi)

```figure
s0-secret-inject
```

## Costruiscilo

### Passo 1: conserva le chiavi API in modo sicuro

Non mettere mai le chiavi API nel codice. Usa le variabili d'ambiente.

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."
```

Oppure usa un file `.env` (aggiungilo a `.gitignore`):

```
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
```

### Passo 2: prima chiamata API (Python)

```python
import os

import anthropic

client = anthropic.Anthropic()

MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-5")

response = client.messages.create(
    model=MODEL,
    max_tokens=256,
    messages=[{"role": "user", "content": "What is a neural network in one sentence?"}]
)

print(response.content[0].text)
```

`LLM_MODEL` seleziona l'id del modello Anthropic, e il valore predefinito è l'alias di Sonnet senza data. Gli altri provider (OpenAI, Google e altri) seguono lo stesso schema, cioè una chiave più un id di modello, ma ognuno ha il proprio SDK, il proprio endpoint e il proprio schema di richiesta/risposta.

### Passo 3: prima chiamata API (TypeScript)

```typescript
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic();

const MODEL = process.env.LLM_MODEL ?? "claude-sonnet-5";

const response = await client.messages.create({
  model: MODEL,
  max_tokens: 256,
  messages: [{ role: "user", content: "What is a neural network in one sentence?" }],
});

console.log(response.content[0].text);
```

### Passo 4: HTTP diretto (senza SDK)

```python
import os
import urllib.request
import json

url = "https://api.anthropic.com/v1/messages"
headers = {
    "Content-Type": "application/json",
    "x-api-key": os.environ["ANTHROPIC_API_KEY"],
    "anthropic-version": "2023-06-01",
}
body = json.dumps({
    "model": os.environ.get("LLM_MODEL", "claude-sonnet-5"),
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is a neural network in one sentence?"}],
}).encode()

req = urllib.request.Request(url, data=body, headers=headers, method="POST")
with urllib.request.urlopen(req) as resp:
    result = json.loads(resp.read())
    print(result["content"][0]["text"])
```

È quello che fanno gli SDK dietro le quinte. Capire la chiamata HTTP diretta aiuta quando fai debug.

## Usalo

Per questo corso:

| API | Quando ti serve | Piano gratuito |
|-----|-----------------|-----------|
| Anthropic (Claude) | Fasi 11-16 (agent, strumenti) | $5 di credito all'iscrizione |
| OpenAI | Fase 11 (confronto) | $5 di credito all'iscrizione |
| Hugging Face | Fasi 4-10 (modelli, dataset) | Gratuito |

Non ti servono tutte subito. Configurale quando la lezione lo richiede.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-api-troubleshooter.md` - diagnostica gli errori API più comuni

## Esercizi

1. Ottieni una chiave API di Anthropic e fai la tua prima chiamata API
2. Prova la versione con HTTP diretto e confronta il formato della risposta con quello della versione SDK
3. Usa di proposito una chiave API sbagliata e leggi il messaggio di errore

### Suggerimenti

**Esercizio 1.** Crea una chiave nella Console di Anthropic, mettila in `ANTHROPIC_API_KEY` come mostrato nella lezione ed esegui `code/first_api_call.py`. La chiamata funziona quando lo script stampa la risposta del modello e nessun errore.

**Esercizio 2.** Entrambe le funzioni in `code/first_api_call.py` stampano solo il testo e il conteggio dei token. Aggiungi `print(response)` in `call_with_sdk()` e `print(result)` in `call_raw_http()`, poi esegui lo script per vedere entrambe le risposte complete. Confronta i nomi dei campi: il JSON grezzo ha gli stessi campi `content`, `usage` e `stop_reason` che l'SDK trasforma in attributi dell'oggetto.

**Esercizio 3.** Imposta `ANTHROPIC_API_KEY` a un valore finto in un solo terminale, poi esegui di nuovo lo script. Trova nell'output il codice di stato HTTP e il tipo di errore: un fallimento di autenticazione restituisce lo stato 401.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Chiave API | "La password dell'API" | Una stringa univoca che identifica il tuo account e autorizza le richieste |
| Rate limit | "Mi stanno rallentando" | Il numero massimo di richieste al minuto/all'ora, per prevenire abusi e garantire un uso equo |
| Token | "Una parola" (nel contesto delle API) | Un'unità di fatturazione: i token di input e di output vengono contati e addebitati separatamente |
| Streaming | "Risposte in tempo reale" | Ricevere la risposta parola per parola invece di aspettare la risposta completa |
