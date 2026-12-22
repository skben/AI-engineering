# Prompt caching e context caching

> Il tuo system prompt è di 4,000 token. Il tuo contesto RAG è di 20,000 token. Invii entrambi a ogni richiesta. E paghi per entrambi, ogni volta. Il prompt caching permette al provider di tenere "caldo" quel prefisso dalla sua parte e di fatturarti il 10% della tariffa normale al riutilizzo. Usato bene, taglia il costo di inferenza del 50–90% e la latenza del primo token del 40–85%.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 11 · 01 (Prompt Engineering), Phase 11 · 05 (Context Engineering), Phase 11 · 11 (Caching and Cost)
**Time:** ~60 minutes

## Il problema

Un agent di programmazione invia a Claude lo stesso system prompt da 15,000 token a ogni turno di una conversazione. Venti turni a $3/M di token in input fanno $0.90 di solo costo di input, prima ancora dei messaggi veri dell'utente. Moltiplica per 10,000 conversazioni al giorno e la bolletta arriva a $9,000 al giorno per un testo che non cambia mai.

Non puoi accorciare il prompt senza peggiorare la qualità. Non puoi evitare di inviarlo: il modello ne ha bisogno a ogni turno. L'unica mossa è smettere di pagare il prezzo pieno per un prefisso che il provider ha già visto.

Quella mossa è il prompt caching. Anthropic l'ha rilasciato ad agosto 2024 (con una variante a TTL esteso di 1 ora nel 2025), OpenAI l'ha automatizzato più tardi nello stesso anno, Google ha rilasciato il context caching esplicito insieme a Gemini 1.5, e oggi tutti e tre lo offrono come funzionalità di prima classe sui loro modelli di punta.

## Il concetto

![Prompt caching: scrivi una volta, leggi a basso costo](../assets/prompt-caching.svg)

**Il meccanismo.** Quando il prefisso di una richiesta coincide con quello di una richiesta recente, il provider serve la KV cache dell'esecuzione precedente invece di ricodificare i token. Paghi un piccolo sovrapprezzo di scrittura la prima volta e un grande sconto di lettura ogni volta successiva.

**Tre varianti di provider nel 2026.**

| Provider | Stile API | Sconto sul hit | Sovrapprezzo di scrittura | TTL predefinito | Minimo cacheable |
|---------|-----------|--------------|---------------|-------------|---------------|
| Anthropic | Marcatori `cache_control` espliciti sui blocchi di contenuto | 90% di sconto sull'input | 25% di sovrapprezzo | 5 min (estendibile a 1 ora) | 1,024 token (Sonnet/Opus), 2,048 (Haiku) |
| OpenAI | Rilevamento automatico del prefisso | 50% di sconto sull'input | nessuno | Fino a 1 ora (best-effort) | 1,024 token |
| Google (Gemini) | API esplicita `CachedContent` | Fatturato per lo storage; lettura a ~25% del normale | Costo di storage per token·ora | Impostato dall'utente (default 1 ora) | 4,096 token (Flash), 32,768 (Pro) |

**L'invariante.** Tutti e tre mettono in cache solo prefissi. Se un solo token differisce tra due richieste, tutto ciò che segue il primo token diverso è un miss. Metti le parti *stabili* in alto e quelle *variabili* in basso.

### Il layout favorevole alla cache

```
[system prompt]          <-- cache this
[tool definitions]       <-- cache this
[few-shot examples]      <-- cache this
[retrieved documents]    <-- cache if reused, else don't
[conversation history]   <-- cache up to last turn
[current user message]   <-- never cache (different every time)
```

Se violi l'ordine -- metti il messaggio dell'utente sopra il system prompt, intercali recuperi dinamici tra i few-shot -- la cache non va mai a segno.

### Il calcolo del punto di pareggio

Il sovrapprezzo di scrittura del 25% di Anthropic (TTL di 5 minuti) si ripaga alla prima lettura, perché una lettura dalla cache costa 0.1x. 1 scrittura + 1 lettura costano in media 0.675x per richiesta (risparmio del 32%); 1 scrittura + 10 letture costano in media 0.205x (risparmio dell'80%). Il TTL di 1 ora fa pagare 2x la scrittura, quindi quel blocco richiede due letture per andare in attivo. Regola pratica: metti in cache tutto ciò che prevedi di riutilizzare almeno 3 volte entro il TTL; così superi il punto di pareggio con entrambi i TTL.

```figure
prompt-cache-hit
```

## Costruiscilo

### Passo 1: prompt caching di Anthropic con marcatori espliciti

```python
import anthropic

client = anthropic.Anthropic()

SYSTEM = [
    {
        "type": "text",
        "text": "You are a senior Python reviewer. Follow the rubric exactly.\n\n" + RUBRIC_15K_TOKENS,
        "cache_control": {"type": "ephemeral"},
    }
]

def review(code: str):
    return client.messages.create(
        model="claude-opus-4-7",
        max_tokens=1024,
        system=SYSTEM,
        messages=[{"role": "user", "content": code}],
    )
```

Il marcatore `cache_control` dice ad Anthropic di conservare il blocco per 5 minuti. Un riutilizzo entro quella finestra va a segno; un riutilizzo dopo la scadenza scrive di nuovo.

**Campi di utilizzo nella risposta:**

```python
response = review(code_a)
response.usage
# InputTokensUsage(
#     input_tokens=120,
#     cache_creation_input_tokens=15023,   # paid at 1.25x
#     cache_read_input_tokens=0,
#     output_tokens=340,
# )

response_b = review(code_b)
response_b.usage
# cache_creation_input_tokens=0
# cache_read_input_tokens=15023           # paid at 0.1x
```

Controlla entrambi i campi in CI: se `cache_read_input_tokens` resta a zero tra una richiesta e l'altra, le tue chiavi di cache stanno andando alla deriva.

### Passo 2: TTL esteso a un'ora

Per i job batch di lunga durata, il default di 5 minuti scade tra un job e l'altro. Imposta `ttl`:

```python
{"type": "text", "text": RUBRIC, "cache_control": {"type": "ephemeral", "ttl": "1h"}}
```

Il TTL di 1 ora costa il doppio come sovrapprezzo di scrittura (50% sopra la base invece del 25%), ma si ripaga in fretta in qualsiasi batch che riutilizzi il prefisso più di 5 volte.

### Passo 3: caching automatico di OpenAI

OpenAI non ti chiede di configurare nulla. Qualsiasi prefisso oltre 1,024 token che coincide con una richiesta recente ottiene automaticamente il 50% di sconto.

```python
from openai import OpenAI
client = OpenAI()

resp = client.chat.completions.create(
    model="gpt-5",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},   # long and stable
        {"role": "user", "content": user_msg},
    ],
)
resp.usage.prompt_tokens_details.cached_tokens  # the discounted portion
```

Vale la stessa regola del layout favorevole alla cache. Due cose uccidono la cache di OpenAI senza uccidere quella di Anthropic: cambiare il campo `user` (usato come componente della chiave di cache) e riordinare gli strumenti.

### Passo 4: context caching esplicito di Gemini

Gemini tratta la cache come un oggetto di prima classe che crei e a cui dai un nome:

```python
from google import genai
from google.genai import types

client = genai.Client()

cache = client.caches.create(
    model="gemini-3.8-flash",
    config=types.CreateCachedContentConfig(
        display_name="rubric-v3",
        system_instruction=RUBRIC,
        contents=[FEW_SHOT_EXAMPLES],
        ttl="3600s",
    ),
)

resp = client.models.generate_content(
    model="gemini-3.8-flash",
    contents=["Review this code:\n" + code],
    config=types.GenerateContentConfig(cached_content=cache.name),
)
```

Gemini fattura lo storage per token·ora finché la cache vive, e le letture a ~25% della tariffa normale di input. È la forma giusta quando riutilizzi lo stesso prompt gigante in molte sessioni nell'arco di giorni.

### Passo 5: misurare l'hit rate in produzione

Vedi `code/main.py` per un contabile simulato a tre provider che tiene traccia dei conteggi di scritture, letture e miss e calcola il costo misto per 1K richieste. Condiziona i deploy a un hit rate obiettivo: la maggior parte delle configurazioni Anthropic in produzione dovrebbe vedere una frazione di letture >80% dopo il riscaldamento.

## Trappole che ancora arrivano in produzione nel 2026

- **Timestamp dinamici in cima.** `"Current time: 2026-04-22 15:30:02"` all'inizio del system prompt. Ogni richiesta è un miss. Sposta i timestamp sotto il breakpoint della cache.
- **Riordino degli strumenti.** Serializza gli strumenti in un ordine stabile: un rimescolamento di un dict tra un deploy e l'altro rompe ogni hit.
- **Quasi-duplicati in testo libero.** "You are helpful." contro "You are a helpful assistant.": un byte di differenza = miss totale.
- **Blocchi troppo piccoli.** Anthropic impone una soglia minima di 1,024 token (2,048 per Haiku). I blocchi più piccoli non vengono messi in cache, senza alcun avviso.
- **Dashboard dei costi cieche.** Dividi i "token in input" in cached e non cached. Altrimenti un calo del traffico sembra una vittoria della cache.

## Usalo

Lo stack di caching del 2026:

| Situazione | Scelta |
|-----------|------|
| Agent con system prompt stabile da 10k+ token, molti turni | Anthropic `cache_control` con TTL di 5 min |
| Job batch che riutilizza un prefisso per 30+ minuti | Anthropic con `ttl: "1h"` |
| Endpoint serverless su GPT-5, nessuna infrastruttura custom | OpenAI automatico (basta rendere il prefisso stabile e lungo) |
| Riutilizzo per più giorni di un enorme corpus di codice/documenti | Gemini `CachedContent` esplicito |
| Fallback tra provider | Mantieni identico tra i provider il layout del prefisso cacheable, così qualunque hit funziona |

Combinalo con la semantic caching (Phase 11 · 11) per il livello del messaggio dell'utente: il prompt caching gestisce il riutilizzo *identico a livello di token*, la semantic caching gestisce il riutilizzo *identico a livello di significato*.

## Mettilo in produzione

Salva `outputs/skill-prompt-caching-planner.md`:

```markdown
---
name: prompt-caching-planner
description: Design a cache-friendly prompt layout and pick the right provider caching mode.
version: 1.0.0
phase: 11
lesson: 15
tags: [llm-engineering, caching, cost]
---

Given a prompt (system + tools + few-shot + retrieval + history + user) and a usage profile (requests per hour, TTL needed, provider), output:

1. Layout. Reordered sections with a single cache breakpoint marked; explain which sections are stable, which are volatile.
2. Provider mode. Anthropic cache_control, OpenAI automatic, or Gemini CachedContent. Justify from TTL and reuse pattern.
3. Break-even. Expected reads per write within TTL; net cost vs no-cache with math.
4. Verification plan. CI assertion that cache_read_input_tokens > 0 on the second identical request; dashboard split by cached vs uncached tokens.
5. Failure modes. List the three most likely reasons the cache will miss in this setup (dynamic timestamp, tool reorder, near-duplicate text) and how you will prevent each.

Refuse to ship a cache plan that places a dynamic field above the breakpoint. Refuse to enable 1h TTL without a reuse count that makes the 2x write premium pay back.
```

## Esercizi

1. **Facile.** Prendi una conversazione di 10 turni con un system prompt da 5,000 token contro Claude. Eseguila senza `cache_control` e poi con. Riporta il costo dei token in input per ciascuna.
2. **Medio.** Scrivi un harness di test che, dati un template di prompt e un log delle richieste, calcoli l'hit rate atteso e il risparmio in dollari per provider (Anthropic 5m, Anthropic 1h, OpenAI automatico, Gemini esplicito).
3. **Difficile.** Costruisci un ottimizzatore di layout: dati un prompt e un elenco di campi marcati `stable=True/False`, riscrivi il prompt in modo da porre un unico breakpoint di cache nella posizione massima favorevole alla cache senza perdere informazioni. Verificalo su un endpoint Anthropic reale.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Prompt caching | "Rende economici i prompt lunghi" | Riutilizzo lato provider della KV cache per prefissi coincidenti; sconto del 50-90% sui token in input ripetuti. |
| `cache_control` | "Il marcatore di Anthropic" | Attributo del blocco di contenuto che dichiara "tutto fino a qui è cacheable"; `{"type": "ephemeral"}`. |
| Cache write | "Pagare il sovrapprezzo" | La prima richiesta che popola la cache; fatturata a ~1.25x la tariffa di input su Anthropic, gratuita su OpenAI. |
| Cache read | "Lo sconto" | Le richieste successive che coincidono con il prefisso; fatturate al 10% (Anthropic), 50% (OpenAI), ~25% (Gemini). |
| TTL | "Quanto vive" | Secondi per cui la cache resta calda; Anthropic 5m di default (estendibile a 1h), OpenAI best-effort fino a 1h, Gemini impostato dall'utente. |
| Extended TTL | "La cache Anthropic da 1 ora" | `{"type": "ephemeral", "ttl": "1h"}`; sovrapprezzo di scrittura doppio, ma ne vale la pena per il riutilizzo in batch. |
| Prefix match | "Perché la mia cache ha mancato" | La cache va a segno solo quando ogni token dall'inizio fino al breakpoint è identico byte per byte. |
| Context caching (Gemini) | "Quella esplicita" | L'oggetto cache con nome e fatturato per lo storage di Google; ideale per il riutilizzo per più giorni di grandi corpus. |

## Letture consigliate

- [Anthropic — Prompt caching](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching) — `cache_control`, TTL di 1h, tabelle del punto di pareggio.
- [OpenAI — Prompt caching](https://platform.openai.com/docs/guides/prompt-caching) — corrispondenza automatica del prefisso.
- [Google — Context caching](https://ai.google.dev/gemini-api/docs/caching) — API `CachedContent` e prezzi dello storage.
- [Anthropic engineering — Prompt caching for long-context workloads](https://www.anthropic.com/news/prompt-caching) — post di lancio originale con i numeri sulla latenza.
- Phase 11 · 05 (Context Engineering) — dove tagliare il prompt perché la cache possa atterrare.
- Phase 11 · 11 (Caching and Cost) — abbina il prompt caching a una semantic cache sui messaggi dell'utente.
- [Pope et al., "Efficiently Scaling Transformer Inference" (2022)](https://arxiv.org/abs/2211.05102) — il modello di memoria della KV cache che il prompt caching espone agli utenti; spiega perché rileggere un prefisso in cache costa ~10× meno che ricalcolarlo.
- [Agrawal et al., "SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills" (2023)](https://arxiv.org/abs/2308.16369) — il prefill è la fase che il prompt caching scavalca; questo paper spiega perché il TTFT crolla su un cache hit mentre il TPOT non cambia.
- [Leviathan et al., "Fast Inference from Transformers via Speculative Decoding" (2023)](https://arxiv.org/abs/2211.17192) — il prompt caching sta accanto a speculative decoding, Flash Attention e MQA/GQA tra le leve che piegano la curva dei costi di inferenza; leggi questo per le altre tre.
