# Output strutturati e decodifica vincolata

> Chiedi un JSON a un LLM. Ottieni un JSON quasi sempre. In produzione, "quasi" è il problema. La decodifica vincolata trasforma "quasi" in "sempre" modificando i logit prima del campionamento.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 17 (Chatbots), Phase 5 · 19 (Subword Tokenization)
**Time:** ~60 minutes

## Il problema

Un classificatore dà un prompt a un LLM: "Return one of {positive, negative, neutral}." Il modello risponde "The sentiment is positive — this review is overwhelmingly favorable because the customer explicitly states that they ...". Il tuo parser va in crash. L'F1 del tuo classificatore è 0.0.

La generazione libera non è un contratto. È un suggerimento. Un sistema di produzione ha bisogno di un contratto.

Nel 2026 esistono tre livelli.

1. **Prompting.** Chiedi con gentilezza. "Return only the JSON object." Funziona nell'~80% dei casi sui modelli di frontiera, meno su quelli più piccoli.
2. **API native per output strutturati.** `response_format` di OpenAI, tool use di Anthropic, JSON mode di Gemini. Affidabili sugli schemi supportati. Legate al fornitore.
3. **Decodifica vincolata.** Modifica i logit a ogni passo di generazione così che il modello *non possa* emettere token non validi. Valido al 100% per costruzione. Funziona su qualsiasi modello locale.

Questa lezione costruisce l'intuizione per tutti e tre e indica quando scegliere quale.

## Il concetto

![La decodifica vincolata maschera i token non validi a ogni passo](../assets/constrained-decoding.svg)

**Come funziona la decodifica vincolata.** A ogni passo di generazione, l'LLM produce un vettore di logit sull'intero vocabolario (~100k token). Un *logit processor* si colloca tra il modello e il campionatore. Calcola quali token sono validi data la posizione corrente nella grammatica di destinazione — JSON Schema, regex, grammatica context-free — e imposta a meno infinito i logit di tutti i token non validi. La softmax sui logit rimanenti mette massa di probabilità solo sulle continuazioni valide.

Implementazioni nel 2026:

- **Outlines.** Compila JSON Schema o regex in una macchina a stati finiti. Ogni token ottiene una ricerca del token successivo valido in $O(1)$. Basato su FSM, quindi gli schemi ricorsivi vanno appiattiti.
- **XGrammar / llguidance.** Motori per grammatiche context-free. Gestiscono JSON Schema ricorsivi. Overhead di decodifica quasi nullo. OpenAI ha citato llguidance nella sua implementazione degli output strutturati del 2025.
- **Decodifica guidata di vLLM.** `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar` integrati, tramite i backend Outlines, XGrammar o lm-format-enforcer.
- **Instructor.** Wrapper basato su Pydantic sopra qualsiasi LLM. Riprova in caso di fallimento della validazione. Funziona con più fornitori, ma non modifica i logit: si affida a retry + prompt consapevoli dello schema.

### Il risultato controintuitivo

La decodifica vincolata è spesso *più veloce* della generazione non vincolata. Due ragioni. Primo, restringe lo spazio di ricerca del token successivo. Secondo, implementazioni intelligenti saltano del tutto la generazione dei token per i token forzati (impalcature come `{"name": "` — ogni byte è determinato).

### La trappola che ti costa

L'ordine dei campi conta. Metti `answer` prima di `reasoning` e il modello si impegna su una risposta prima di ragionare. Il JSON è valido. La risposta è sbagliata. Nessuna validazione se ne accorge.

```json
// BAD
{"answer": "yes", "reasoning": "because ..."}

// GOOD
{"reasoning": "... therefore ...", "answer": "yes"}
```

L'ordine dei campi dello schema è logica, non formattazione.

```figure
constrained-decoder
```

## Costruiscilo

### Passo 1: generazione vincolata da regex, da zero

Vedi `code/main.py` per un'implementazione FSM autonoma. L'idea di fondo in 30 righe:

```python
def mask_logits(logits, valid_token_ids):
    mask = [float("-inf")] * len(logits)
    for tid in valid_token_ids:
        mask[tid] = logits[tid]
    return mask


def generate_constrained(model, tokenizer, prompt, fsm):
    ids = tokenizer.encode(prompt)
    state = fsm.initial_state
    while not fsm.is_accept(state):
        logits = model.next_token_logits(ids)
        valid = fsm.valid_tokens(state, tokenizer)
        logits = mask_logits(logits, valid)
        tok = sample(logits)
        ids.append(tok)
        state = fsm.transition(state, tok)
    return tokenizer.decode(ids)
```

L'FSM tiene traccia di quali parti della grammatica abbiamo soddisfatto finora. `valid_tokens(state, tokenizer)` calcola quali token del vocabolario possono far avanzare l'FSM senza uscire da un percorso accettante.

### Passo 2: Outlines per JSON Schema

```python
from pydantic import BaseModel
from typing import Literal
import outlines


class Review(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float
    evidence_span: str


model = outlines.models.transformers("meta-llama/Llama-3.2-3B-Instruct")
generator = outlines.generate.json(model, Review)

result = generator("Classify: 'The wait staff was attentive and the food arrived hot.'")
print(result)
# Review(sentiment='positive', confidence=0.93, evidence_span='attentive ... hot')
```

Zero errori di validazione. Mai. L'FSM rende irraggiungibile l'output non valido.

### Passo 3: Instructor per Pydantic indipendente dal fornitore

```python
import instructor
from anthropic import Anthropic
from pydantic import BaseModel, Field


class Invoice(BaseModel):
    vendor: str
    total_usd: float = Field(ge=0)
    line_items: list[str]


client = instructor.from_anthropic(Anthropic())
invoice = client.messages.create(
    model="claude-opus-4-7",
    max_tokens=1024,
    response_model=Invoice,
    messages=[{"role": "user", "content": "Extract from: 'Acme Corp $420. Widget, Gizmo.'"}],
)
```

Meccanismo diverso. Instructor non tocca i logit. Formatta lo schema nel prompt, analizza l'output e riprova in caso di fallimento della validazione (3 volte per default). Funziona con qualsiasi fornitore. I retry aggiungono latenza e costo. La portabilità tra fornitori è il suo punto di forza.

### Passo 4: API native dei fornitori

```python
from openai import OpenAI

client = OpenAI()
response = client.responses.create(
    model="gpt-5",
    input=[{"role": "user", "content": "Classify: 'The food was cold.'"}],
    text={"format": {"type": "json_schema", "name": "sentiment",
          "schema": {"type": "object", "required": ["sentiment"],
                     "properties": {"sentiment": {"type": "string",
                                                  "enum": ["positive", "negative", "neutral"]}}}}},
)
print(response.output_parsed)
```

Decodifica vincolata lato server. Affidabilità pari a Outlines per gli schemi supportati. Nessuna gestione di modelli locali. Ti lega al fornitore.

## Insidie

- **Schemi ricorsivi.** Outlines appiattisce la ricorsione a una profondità fissa. Gli output ad albero (commenti annidati, AST) richiedono XGrammar o llguidance (basati su CFG).
- **Enum enormi.** Un enum da 10.000 opzioni si compila lentamente o va in timeout. Passa a un retriever: prevedi prima i top-k candidati, poi vincola a quelli.
- **Grammatica troppo rigida.** Forza una regex `date: "YYYY-MM-DD"` e il modello non può restituire `"unknown"` per le date mancanti. Il modello compensa inventando una data. Consenti `null` o un valore sentinella.
- **Impegno prematuro.** Vedi la trappola dell'ordine dei campi sopra. Metti sempre il ragionamento per primo.
- **JSON mode del fornitore senza schema.** Il puro JSON mode garantisce solo un JSON valido, non valido *per il tuo caso d'uso*. Fornisci sempre uno schema completo.

## Usalo

Lo stack del 2026:

| Situazione | Scelta |
|-----------|------|
| Modello OpenAI/Anthropic/Google, schema semplice | Output strutturato nativo del fornitore |
| Qualsiasi fornitore, workflow Pydantic, i retry sono tollerabili | Instructor |
| Modello locale, serve validità al 100%, schema piatto | Outlines (FSM) |
| Modello locale, schema ricorsivo | XGrammar o llguidance |
| Server di inferenza self-hosted | Decodifica guidata di vLLM |
| Elaborazione batch dove i retry sono accettabili | Instructor + modello più economico |

## Mettilo in produzione

Salva come `outputs/skill-structured-output-picker.md`:

```markdown
---
name: structured-output-picker
description: Choose a structured output approach, schema design, and validation plan.
version: 1.0.0
phase: 5
lesson: 20
tags: [nlp, llm, structured-output]
---

Given a use case (provider, latency budget, schema complexity, failure tolerance), output:

1. Mechanism. Native vendor structured output, Instructor retries, Outlines FSM, or XGrammar CFG. One-sentence reason.
2. Schema design. Field order (reasoning first, answer last), nullable fields for "unknown", enum vs regex, required fields.
3. Failure strategy. Max retries, fallback model, graceful `null` handling, out-of-distribution refusal.
4. Validation plan. Schema compliance rate (target 100%), semantic validity (LLM-judge), field-coverage rate, latency p50/p99.

Refuse any design that puts `answer` or `decision` before reasoning fields. Refuse to use bare JSON mode without a schema. Flag recursive schemas behind an FSM-only library.
```

## Esercizi

1. **Facile.** Dai un prompt a un piccolo modello open-weights (es. Llama-3.2-3B) senza decodifica vincolata per `Review(sentiment, confidence, evidence_span)`. Misura la frazione che risulta JSON valido su 100 recensioni.
2. **Medio.** Stesso corpus con la modalità JSON di Outlines. Confronta tasso di conformità, latenza e accuratezza semantica.
3. **Difficile.** Implementa da zero un decoder vincolato da regex per numeri di telefono (`\d{3}-\d{3}-\d{4}`). Verifica 0 output non validi su 1000 campioni.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Decodifica vincolata | Forzare un output valido | Maschera i logit dei token non validi a ogni passo di generazione. |
| Logit processor | Ciò che vincola | Funzione: `(logits, state) -> masked_logits`. |
| FSM | Macchina a stati finiti | Rappresentazione compilata della grammatica; ricerca del token successivo valido in $O(1)$. |
| CFG | Grammatica context-free | Grammatica che gestisce la ricorsione; più lenta ma più espressiva di un FSM. |
| Ordine dei campi dello schema | Importa? | Sì — il primo campo impegna il modello; metti sempre il ragionamento prima della risposta. |
| Guided decoding | Il nome di vLLM | Lo stesso concetto, integrato nel server di inferenza. |
| JSON mode | La versione iniziale di OpenAI | Garantisce la sintassi JSON; NON garantisce la corrispondenza allo schema. |

## Letture consigliate

- [Willard, Louf (2023). Efficient Guided Generation for LLMs](https://arxiv.org/abs/2307.09702) — il paper di Outlines.
- [XGrammar paper (2024)](https://arxiv.org/abs/2411.15100) — decodifica vincolata veloce basata su CFG.
- [vLLM — Structured Outputs](https://docs.vllm.ai/en/latest/features/structured_outputs.html) — integrazione nel server di inferenza.
- [OpenAI — Structured Outputs guide](https://platform.openai.com/docs/guides/structured-outputs) — riferimento API + insidie.
- [Instructor library](https://python.useinstructor.com/) — Pydantic + retry tra fornitori.
- [JSONSchemaBench (2025)](https://arxiv.org/abs/2501.10868) — benchmark di 6 framework di decodifica vincolata.
