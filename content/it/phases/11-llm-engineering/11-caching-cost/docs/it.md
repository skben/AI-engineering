# Caching, rate limiting e ottimizzazione dei costi

> La maggior parte delle startup AI non muore per colpa di modelli scadenti. Muore per una cattiva economia unitaria. Una singola chiamata a GPT-4o costa frazioni di centesimo. Diecimila utenti che fanno dieci chiamate al giorno costano 250 $ solo in token di input, prima ancora di incassare un dollaro. Sopravvivono le aziende che trattano ogni chiamata API come una transazione finanziaria, non come una chiamata di funzione.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 11 Lesson 09 (Function Calling)
**Time:** ~45 minutes
**Related:** Phase 11 · 15 (Prompt Caching) — questa lezione tratta la cache a livello applicativo (cache semantica, cache con hash esatto, model routing). La lezione 15 tratta il prompt caching a livello di provider (Anthropic cache_control, OpenAI automatico, Gemini CachedContent). Combinali per ridurre i costi del 50-95%.

## Obiettivi di apprendimento

- Implementare una cache semantica che serve dalla cache le query ripetute o simili, invece di fare una nuova chiamata API
- Calcolare il costo per richiesta tra i vari provider e implementare un rate limiting basato sui token, con avvisi di budget
- Costruire un livello di ottimizzazione dei costi con compressione del prompt, model routing (modello costoso o economico) e caching delle risposte
- Progettare una strategia di caching a livelli che usi corrispondenza esatta, similarità semantica e prefix caching per diversi tipi di query

## Il problema

Costruisci un chatbot RAG. Funziona benissimo. Gli utenti lo adorano.

Poi arriva la fattura.

GPT-5 costa 1.25 $ per milione di token di input e 10 $ per milione di output. Claude Opus 4.7 costa 5 $ di input / 25 $ di output. Gemini 3.1 Pro costa 2 $ di input / 12 $ di output (prompt fino a 200K token). GPT-5-mini costa 0.25 $/2 $. GPT-4o, il modello usato nei calcoli qui sotto, costa 2.50 $/10 $. I prezzi sono indicativi; controlla sempre la pagina dei prezzi aggiornata del provider.

Ecco il calcolo che uccide le startup:

- 10,000 utenti attivi al giorno
- 10 query per utente al giorno
- 1,000 token di input per query (system prompt + contesto + messaggio dell'utente)
- 500 token di output per risposta

**Costo giornaliero di input:** 10,000 x 10 x 1,000 / 1,000,000 x $2.50 = **$250/day**
**Costo giornaliero di output:** 10,000 x 10 x 500 / 1,000,000 x $10.00 = **$500/day**
**Totale mensile:** **$22,500/month**

E questo è solo l'LLM. Aggiungi embedding, hosting del database vettoriale, infrastruttura. Arrivi a 30,000 $ al mese per un chatbot.

La parte brutale: il 40-60% di quelle query sono quasi duplicati. Gli utenti pongono le stesse domande con parole leggermente diverse. Il tuo system prompt, identico in ogni richiesta, viene fatturato ogni singola volta. I documenti di contesto recuperati dal RAG si ripetono tra utenti che chiedono dello stesso argomento.

Stai pagando a prezzo pieno un calcolo ridondante.

## Il concetto

### L'anatomia del costo di una chiamata LLM

Ogni chiamata API ha cinque componenti di costo.

```mermaid
graph LR
    A[User Query] --> B[System Prompt<br/>500-2000 tokens]
    A --> C[Retrieved Context<br/>500-4000 tokens]
    A --> D[User Message<br/>50-500 tokens]
    B --> E[Input Cost<br/>$2.50/1M tokens]
    C --> E
    D --> E
    E --> F[Model Processing]
    F --> G[Output Cost<br/>$10.00/1M tokens]
```

I system prompt sono il killer silenzioso. Un system prompt da 1,500 token inviato con ogni richiesta costa 3.75 $ per milione di richieste solo per quel prefisso. A 100K richieste al giorno sono 375 $/giorno, cioè 11,250 $/mese, per un testo che non cambia mai.

### Caching del provider: sconti integrati

Nel 2026 tutti e tre i principali provider offrono il prompt caching lato provider, ma i meccanismi differiscono. Per l'approfondimento vedi Phase 11 · 15.

| Provider | Meccanismo | Sconto | Minimo | Durata della cache |
|----------|-----------|----------|---------|----------------|
| Anthropic | Marcatori cache_control espliciti | 90% sugli hit di cache (25% in più in scrittura) | 1,024 token (Sonnet/Opus), 2,048 (Haiku) | 5 min di default; 1h estesa (2x di sovrapprezzo in scrittura) |
| OpenAI | Corrispondenza automatica del prefisso | 50% sugli hit di cache | 1,024 token | Best effort fino a 1 ora |
| Google Gemini | API CachedContent esplicita | ~75% di riduzione (più lo storage) | 4,096 (Flash) / 32,768 (Pro) | TTL configurabile dall'utente |

**L'approccio di Anthropic** è esplicito. Marchi le sezioni del prompt con `cache_control: {"type": "ephemeral"}`. La prima richiesta paga un sovrapprezzo del 25% in scrittura. Le richieste successive con lo stesso prefisso ottengono uno sconto del 90%. Un system prompt da 2,000 token che normalmente costa 0.005 $ costa 0.000625 $ sugli hit di cache. Su 100K richieste, il risparmio è di 437.50 $/giorno.

**L'approccio di OpenAI** è automatico. Qualsiasi prefisso del prompt che coincide con una richiesta precedente ottiene uno sconto del 50%. Non servono marcatori. Il compromesso: meno sconto, meno controllo, ma zero sforzo di implementazione.

### Cache semantica: il tuo livello personalizzato

Il caching del provider funziona solo per prefissi identici. La cache semantica gestisce il caso più difficile: query diverse con lo stesso significato.

"What is the return policy?" e "How do I return an item?" sono stringhe diverse ma hanno lo stesso intento. Una cache semantica calcola l'embedding di entrambe le query, ne calcola la similarità del coseno e restituisce la risposta in cache se la similarità supera una soglia (tipicamente 0.92-0.95).

```mermaid
flowchart TD
    A[User Query] --> B[Embed Query]
    B --> C{Similar query<br/>in cache?}
    C -->|sim > 0.95| D[Return Cached Response]
    C -->|sim < 0.95| E[Call LLM API]
    E --> F[Cache Response<br/>with Embedding]
    F --> G[Return Response]
    D --> G
```

Il costo degli embedding è trascurabile. text-embedding-3-small di OpenAI costa 0.02 $ per milione di token. Controllare la cache costa quasi nulla rispetto a una chiamata LLM completa.

### Cache esatta: hash e corrispondenza

Per le chiamate deterministiche (temperature=0, stesso modello, stesso prompt), la cache esatta è più semplice e veloce. Calcoli l'hash del prompt completo, controlli la cache e, se lo trovi, restituisci il risultato.

Funziona perfettamente per:
- System prompt + contesto fisso + query dell'utente identiche
- Function calling con definizioni di strumenti identiche
- Elaborazione batch in cui lo stesso documento viene elaborato più volte

### Rate limiting: proteggere il budget

Il rate limiting non serve solo all'equità. Serve alla sopravvivenza.

**Algoritmo token bucket:** ogni utente ha un secchio di N token che si riempie a una velocità di R al secondo. Una richiesta consuma token dal secchio. Se il secchio è vuoto, la richiesta viene rifiutata. Questo consente raffiche (usare l'intero secchio in una volta) e al tempo stesso impone una frequenza media.

**Quote per utente:** imposta limiti giornalieri/mensili di token per ogni livello di utente.

| Livello | Limite giornaliero di token | Richieste max/min | Accesso ai modelli |
|------|------------------|------------------|-------------|
| Free | 50,000 | 10 | Solo GPT-4o-mini |
| Pro | 500,000 | 60 | GPT-4o, Claude Sonnet |
| Enterprise | 5,000,000 | 300 | Tutti i modelli |

### Model routing: il modello giusto per il lavoro giusto

Non ogni query richiede GPT-4o.

"What time does the store close?" non richiede un modello da 10 $ per milione di token di output. GPT-4o-mini a 0.60 $/M di output se la cava benissimo. Anche Claude Haiku a 1.25 $/M di output ci riesce. Un semplice classificatore instrada le query economiche verso modelli economici e quelle complesse verso modelli costosi.

```mermaid
flowchart TD
    A[User Query] --> B[Complexity Classifier]
    B -->|Simple: lookup, FAQ| C[GPT-4o-mini<br/>$0.15/$0.60 per 1M]
    B -->|Medium: analysis, summary| D[Claude Sonnet<br/>$3.00/$15.00 per 1M]
    B -->|Complex: reasoning, code| E[GPT-4o / Claude Opus<br/>$2.50/$10.00+]
```

Un router ben calibrato fa risparmiare il 40-70% solo sui costi dei modelli.

### Tracciamento dei costi: sapere dove vanno i soldi

Non puoi ottimizzare ciò che non misuri. Registra ogni chiamata API con:

- Timestamp
- Nome del modello
- Token di input
- Token di output
- Latenza (ms)
- Costo calcolato ($)
- ID utente
- Cache hit/miss
- Categoria della richiesta

Questi dati rivelano quali funzionalità sono costose, quali utenti consumano di più e dove il caching ha l'impatto maggiore.

### Batching: sconti sui volumi

La Batch API di OpenAI elabora le richieste in modo asincrono con uno sconto del 50%. Invii un batch di fino a 50,000 richieste e i risultati tornano entro 24 ore.

Usa il batching per:
- Elaborazione notturna di documenti
- Classificazione in blocco
- Esecuzioni di valutazione
- Pipeline di arricchimento dei dati

Non per: query in tempo reale rivolte all'utente (la latenza conta).

### Avvisi di budget e circuit breaker

Un circuit breaker ferma la spesa quando raggiungi un limite. Senza, un bug o un abuso può bruciare il budget mensile in poche ore.

Imposta tre soglie:
1. **Avviso** (70% del budget): invia un alert
2. **Throttle** (85% del budget): passa solo a modelli più economici
3. **Stop** (95% del budget): rifiuta le nuove richieste, restituisci solo risposte in cache

### Lo stack di ottimizzazione

Applica queste tecniche in ordine. Ogni livello si somma ai precedenti.

| Livello | Tecnica | Risparmio tipico | Sforzo di implementazione |
|-------|-----------|----------------|----------------------|
| 1 | Prompt caching del provider | 30-50% | Basso (aggiungi i marcatori di cache) |
| 2 | Cache esatta | 10-20% | Basso (hash + dict) |
| 3 | Cache semantica | 15-30% | Medio (embedding + similarità) |
| 4 | Model routing | 40-70% | Medio (classificatore) |
| 5 | Rate limiting | Protezione del budget | Basso (token bucket) |
| 6 | Compressione del prompt | 10-30% | Medio (riscrivere i prompt) |
| 7 | Batching | 50% sul traffico idoneo | Basso (batch API) |

Un'app RAG che applica i livelli 1-5 di solito riduce i costi da 22,500 $/mese a 4,000-6,000 $/mese. È la differenza tra bruciare la runway e costruire un'attività.

### Risparmi reali: prima e dopo

Ecco un'analisi reale per un chatbot RAG con 10,000 DAU.

| Metrica | Prima dell'ottimizzazione | Dopo l'ottimizzazione | Risparmio |
|--------|--------------------|--------------------|---------|
| Costo LLM mensile | $22,500 | $5,200 | 77% |
| Costo medio per query | $0.0075 | $0.0017 | 77% |
| Cache hit rate | 0% | 52% | -- |
| Query instradate al modello mini | 0% | 65% | -- |
| Latenza P95 | 2,800ms | 900ms (cache hit: 50ms) | 68% |
| Costo mensile degli embedding | $0 | $180 | (nuovo costo) |
| Costo mensile totale | $22,500 | $5,380 | 76% |

Il costo degli embedding per la cache semantica (180 $/mese) si ripaga entro la prima ora di cache hit.

```figure
semantic-cache
```

## Costruiscilo

### Passo 1: Calcolatore dei costi

Costruisci un calcolatore del costo dei token che conosca i prezzi attuali dei principali modelli.

```python
import hashlib
import time
import json
import math
from dataclasses import dataclass, field


MODEL_PRICING = {
    "gpt-4o": {"input": 2.50, "output": 10.00, "cached_input": 1.25},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60, "cached_input": 0.075},
    "gpt-4.1": {"input": 2.00, "output": 8.00, "cached_input": 0.50},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60, "cached_input": 0.10},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40, "cached_input": 0.025},
    "o3": {"input": 2.00, "output": 8.00, "cached_input": 0.50},
    "o3-mini": {"input": 1.10, "output": 4.40, "cached_input": 0.55},
    "o4-mini": {"input": 1.10, "output": 4.40, "cached_input": 0.275},
    "claude-opus-4": {"input": 15.00, "output": 75.00, "cached_input": 1.50},
    "claude-sonnet-4": {"input": 3.00, "output": 15.00, "cached_input": 0.30},
    "claude-haiku-3.5": {"input": 0.80, "output": 4.00, "cached_input": 0.08},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00, "cached_input": 0.3125},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60, "cached_input": 0.0375},
}


def calculate_cost(model, input_tokens, output_tokens, cached_input_tokens=0):
    if model not in MODEL_PRICING:
        return {"error": f"Unknown model: {model}"}
    pricing = MODEL_PRICING[model]
    non_cached = input_tokens - cached_input_tokens
    input_cost = (non_cached / 1_000_000) * pricing["input"]
    cached_cost = (cached_input_tokens / 1_000_000) * pricing["cached_input"]
    output_cost = (output_tokens / 1_000_000) * pricing["output"]
    total = input_cost + cached_cost + output_cost
    return {
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": cached_input_tokens,
        "input_cost": round(input_cost, 6),
        "cached_input_cost": round(cached_cost, 6),
        "output_cost": round(output_cost, 6),
        "total_cost": round(total, 6),
    }
```

### Passo 2: Cache esatta

Calcola l'hash del prompt completo e restituisci le risposte in cache per richieste identiche.

```python
class ExactCache:
    def __init__(self, max_size=1000, ttl_seconds=3600):
        self.cache = {}
        self.max_size = max_size
        self.ttl = ttl_seconds
        self.hits = 0
        self.misses = 0

    def _hash(self, model, messages, temperature):
        key_data = json.dumps({"model": model, "messages": messages, "temperature": temperature}, sort_keys=True)
        return hashlib.sha256(key_data.encode()).hexdigest()

    def get(self, model, messages, temperature=0.0):
        if temperature > 0:
            self.misses += 1
            return None
        key = self._hash(model, messages, temperature)
        if key in self.cache:
            entry = self.cache[key]
            if time.time() - entry["timestamp"] < self.ttl:
                self.hits += 1
                entry["access_count"] += 1
                return entry["response"]
            del self.cache[key]
        self.misses += 1
        return None

    def put(self, model, messages, temperature, response):
        if temperature > 0:
            return
        if len(self.cache) >= self.max_size:
            oldest_key = min(self.cache, key=lambda k: self.cache[k]["timestamp"])
            del self.cache[oldest_key]
        key = self._hash(model, messages, temperature)
        self.cache[key] = {
            "response": response,
            "timestamp": time.time(),
            "access_count": 1,
        }

    def stats(self):
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0,
            "cache_size": len(self.cache),
        }
```

### Passo 3: Cache semantica

Calcola gli embedding delle query e restituisci le risposte in cache quando la similarità supera una soglia.

```python
def simple_embed(text):
    words = text.lower().split()
    vocab = {}
    for w in words:
        vocab[w] = vocab.get(w, 0) + 1
    norm = math.sqrt(sum(v * v for v in vocab.values()))
    if norm == 0:
        return {}
    return {k: v / norm for k, v in vocab.items()}


def cosine_similarity(a, b):
    if not a or not b:
        return 0.0
    all_keys = set(a) | set(b)
    dot = sum(a.get(k, 0) * b.get(k, 0) for k in all_keys)
    return dot


class SemanticCache:
    def __init__(self, similarity_threshold=0.85, max_size=500, ttl_seconds=3600):
        self.entries = []
        self.threshold = similarity_threshold
        self.max_size = max_size
        self.ttl = ttl_seconds
        self.hits = 0
        self.misses = 0

    def get(self, query):
        query_embedding = simple_embed(query)
        now = time.time()
        best_match = None
        best_sim = 0.0
        for entry in self.entries:
            if now - entry["timestamp"] > self.ttl:
                continue
            sim = cosine_similarity(query_embedding, entry["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_match = entry
        if best_match and best_sim >= self.threshold:
            self.hits += 1
            best_match["access_count"] += 1
            return {"response": best_match["response"], "similarity": round(best_sim, 4), "original_query": best_match["query"]}
        self.misses += 1
        return None

    def put(self, query, response):
        if len(self.entries) >= self.max_size:
            self.entries.sort(key=lambda e: e["timestamp"])
            self.entries.pop(0)
        self.entries.append({
            "query": query,
            "embedding": simple_embed(query),
            "response": response,
            "timestamp": time.time(),
            "access_count": 1,
        })

    def stats(self):
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0,
            "cache_size": len(self.entries),
        }
```

### Passo 4: Rate limiter

Rate limiter a token bucket con quote per utente.

```python
class TokenBucketRateLimiter:
    def __init__(self):
        self.buckets = {}
        self.tiers = {
            "free": {"capacity": 50_000, "refill_rate": 500, "max_requests_per_min": 10},
            "pro": {"capacity": 500_000, "refill_rate": 5_000, "max_requests_per_min": 60},
            "enterprise": {"capacity": 5_000_000, "refill_rate": 50_000, "max_requests_per_min": 300},
        }

    def _get_bucket(self, user_id, tier="free"):
        if user_id not in self.buckets:
            tier_config = self.tiers.get(tier, self.tiers["free"])
            self.buckets[user_id] = {
                "tokens": tier_config["capacity"],
                "capacity": tier_config["capacity"],
                "refill_rate": tier_config["refill_rate"],
                "last_refill": time.time(),
                "request_timestamps": [],
                "max_rpm": tier_config["max_requests_per_min"],
                "tier": tier,
                "total_tokens_used": 0,
            }
        return self.buckets[user_id]

    def _refill(self, bucket):
        now = time.time()
        elapsed = now - bucket["last_refill"]
        refill = int(elapsed * bucket["refill_rate"])
        if refill > 0:
            bucket["tokens"] = min(bucket["capacity"], bucket["tokens"] + refill)
            bucket["last_refill"] = now

    def check(self, user_id, tokens_needed, tier="free"):
        bucket = self._get_bucket(user_id, tier)
        self._refill(bucket)
        now = time.time()
        bucket["request_timestamps"] = [t for t in bucket["request_timestamps"] if now - t < 60]
        if len(bucket["request_timestamps"]) >= bucket["max_rpm"]:
            return {"allowed": False, "reason": "rate_limit", "retry_after_seconds": 60 - (now - bucket["request_timestamps"][0])}
        if bucket["tokens"] < tokens_needed:
            deficit = tokens_needed - bucket["tokens"]
            wait = deficit / bucket["refill_rate"]
            return {"allowed": False, "reason": "token_limit", "tokens_available": bucket["tokens"], "retry_after_seconds": round(wait, 1)}
        return {"allowed": True, "tokens_available": bucket["tokens"]}

    def consume(self, user_id, tokens_used, tier="free"):
        bucket = self._get_bucket(user_id, tier)
        bucket["tokens"] -= tokens_used
        bucket["request_timestamps"].append(time.time())
        bucket["total_tokens_used"] += tokens_used

    def get_usage(self, user_id):
        if user_id not in self.buckets:
            return {"error": "User not found"}
        b = self.buckets[user_id]
        return {
            "user_id": user_id,
            "tier": b["tier"],
            "tokens_remaining": b["tokens"],
            "capacity": b["capacity"],
            "total_tokens_used": b["total_tokens_used"],
            "utilization": round(b["total_tokens_used"] / b["capacity"], 4) if b["capacity"] else 0,
        }
```

### Passo 5: Tracker dei costi

Registra ogni chiamata e calcola i totali correnti.

```python
class CostTracker:
    def __init__(self, monthly_budget=1000.0):
        self.logs = []
        self.monthly_budget = monthly_budget
        self.alerts = []

    def log_call(self, model, input_tokens, output_tokens, cached_input_tokens=0, latency_ms=0, user_id="anonymous", cache_status="miss"):
        cost = calculate_cost(model, input_tokens, output_tokens, cached_input_tokens)
        entry = {
            "timestamp": time.time(),
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_input_tokens": cached_input_tokens,
            "latency_ms": latency_ms,
            "cost": cost["total_cost"],
            "user_id": user_id,
            "cache_status": cache_status,
        }
        self.logs.append(entry)
        self._check_budget()
        return entry

    def _check_budget(self):
        total = self.total_cost()
        pct = total / self.monthly_budget if self.monthly_budget > 0 else 0
        if pct >= 0.95 and not any(a["level"] == "stop" for a in self.alerts):
            self.alerts.append({"level": "stop", "message": f"Budget 95% consumed: ${total:.2f}/${self.monthly_budget:.2f}", "timestamp": time.time()})
        elif pct >= 0.85 and not any(a["level"] == "throttle" for a in self.alerts):
            self.alerts.append({"level": "throttle", "message": f"Budget 85% consumed: ${total:.2f}/${self.monthly_budget:.2f}", "timestamp": time.time()})
        elif pct >= 0.70 and not any(a["level"] == "warning" for a in self.alerts):
            self.alerts.append({"level": "warning", "message": f"Budget 70% consumed: ${total:.2f}/${self.monthly_budget:.2f}", "timestamp": time.time()})

    def total_cost(self):
        return round(sum(e["cost"] for e in self.logs), 6)

    def cost_by_model(self):
        by_model = {}
        for e in self.logs:
            m = e["model"]
            if m not in by_model:
                by_model[m] = {"calls": 0, "cost": 0, "input_tokens": 0, "output_tokens": 0}
            by_model[m]["calls"] += 1
            by_model[m]["cost"] = round(by_model[m]["cost"] + e["cost"], 6)
            by_model[m]["input_tokens"] += e["input_tokens"]
            by_model[m]["output_tokens"] += e["output_tokens"]
        return by_model

    def cache_savings(self):
        cache_hits = [e for e in self.logs if e["cache_status"] == "hit"]
        if not cache_hits:
            return {"saved": 0, "cache_hits": 0}
        saved = 0
        for e in cache_hits:
            full_cost = calculate_cost(e["model"], e["input_tokens"], e["output_tokens"])
            saved += full_cost["total_cost"]
        return {"saved": round(saved, 4), "cache_hits": len(cache_hits)}

    def summary(self):
        if not self.logs:
            return {"total_calls": 0, "total_cost": 0}
        total_latency = sum(e["latency_ms"] for e in self.logs)
        cache_hits = sum(1 for e in self.logs if e["cache_status"] == "hit")
        return {
            "total_calls": len(self.logs),
            "total_cost": self.total_cost(),
            "avg_cost_per_call": round(self.total_cost() / len(self.logs), 6),
            "avg_latency_ms": round(total_latency / len(self.logs), 1),
            "cache_hit_rate": round(cache_hits / len(self.logs), 4),
            "cost_by_model": self.cost_by_model(),
            "cache_savings": self.cache_savings(),
            "budget_remaining": round(self.monthly_budget - self.total_cost(), 2),
            "budget_utilization": round(self.total_cost() / self.monthly_budget, 4) if self.monthly_budget > 0 else 0,
            "alerts": self.alerts,
        }
```

### Passo 6: Model router

Instrada le query verso il modello più economico in grado di gestirle.

```python
SIMPLE_KEYWORDS = ["what time", "hours", "address", "phone", "price", "return policy", "hello", "hi", "thanks", "yes", "no"]
COMPLEX_KEYWORDS = ["analyze", "compare", "explain why", "write code", "debug", "architect", "design", "trade-off", "evaluate"]


def classify_complexity(query):
    q = query.lower()
    if len(q.split()) <= 5 or any(kw in q for kw in SIMPLE_KEYWORDS):
        return "simple"
    if any(kw in q for kw in COMPLEX_KEYWORDS):
        return "complex"
    return "medium"


def route_model(query, tier="pro"):
    complexity = classify_complexity(query)
    routing_table = {
        "simple": {"free": "gpt-4.1-nano", "pro": "gpt-4o-mini", "enterprise": "gpt-4o-mini"},
        "medium": {"free": "gpt-4o-mini", "pro": "claude-sonnet-4", "enterprise": "claude-sonnet-4"},
        "complex": {"free": "gpt-4o-mini", "pro": "gpt-4o", "enterprise": "claude-opus-4"},
    }
    model = routing_table[complexity].get(tier, "gpt-4o-mini")
    return {"query": query, "complexity": complexity, "model": model, "tier": tier}
```

### Passo 7: Esegui la demo

```python
def simulate_llm_call(model, query):
    input_tokens = len(query.split()) * 4 + 500
    output_tokens = 150 + (len(query.split()) * 2)
    latency = 200 + (output_tokens * 2)
    return {
        "model": model,
        "response": f"[Simulated {model} response to: {query[:50]}...]",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": latency,
    }


def run_demo():
    print("=" * 60)
    print("  Caching, Rate Limiting & Cost Optimization Demo")
    print("=" * 60)

    print("\n--- Model Pricing ---")
    for model, pricing in list(MODEL_PRICING.items())[:6]:
        cost_1k = calculate_cost(model, 1000, 500)
        print(f"  {model}: ${cost_1k['total_cost']:.6f} per 1K in + 500 out")

    print("\n--- Cost Comparison: 100K Requests ---")
    for model in ["gpt-4o", "gpt-4o-mini", "claude-sonnet-4", "claude-haiku-3.5"]:
        cost = calculate_cost(model, 1000 * 100_000, 500 * 100_000)
        print(f"  {model}: ${cost['total_cost']:.2f}")

    print("\n--- Anthropic Cache Savings ---")
    no_cache = calculate_cost("claude-sonnet-4", 2000, 500, 0)
    with_cache = calculate_cost("claude-sonnet-4", 2000, 500, 1500)
    saving = no_cache["total_cost"] - with_cache["total_cost"]
    print(f"  Without cache: ${no_cache['total_cost']:.6f}")
    print(f"  With 1500 cached tokens: ${with_cache['total_cost']:.6f}")
    print(f"  Savings per call: ${saving:.6f} ({saving/no_cache['total_cost']*100:.1f}%)")

    exact_cache = ExactCache(max_size=100, ttl_seconds=300)
    semantic_cache = SemanticCache(similarity_threshold=0.75, max_size=100)
    rate_limiter = TokenBucketRateLimiter()
    tracker = CostTracker(monthly_budget=100.0)

    print("\n--- Exact Cache ---")
    messages_1 = [{"role": "user", "content": "What is the return policy?"}]
    result = exact_cache.get("gpt-4o-mini", messages_1, 0.0)
    print(f"  First lookup: {'HIT' if result else 'MISS'}")
    exact_cache.put("gpt-4o-mini", messages_1, 0.0, "You can return items within 30 days.")
    result = exact_cache.get("gpt-4o-mini", messages_1, 0.0)
    print(f"  Second lookup: {'HIT' if result else 'MISS'} -> {result}")
    result = exact_cache.get("gpt-4o-mini", messages_1, 0.7)
    print(f"  With temp=0.7: {'HIT' if result else 'MISS (non-deterministic, skip cache)'}")
    print(f"  Stats: {exact_cache.stats()}")

    print("\n--- Semantic Cache ---")
    test_queries = [
        ("What is the return policy?", "Items can be returned within 30 days with receipt."),
        ("How do I return an item?", None),
        ("What are your store hours?", "We are open 9am-9pm Monday through Saturday."),
        ("When does the store open?", None),
        ("Tell me about quantum computing", "Quantum computers use qubits..."),
        ("Explain quantum mechanics", None),
    ]
    for query, response in test_queries:
        cached = semantic_cache.get(query)
        if cached:
            print(f"  '{query[:40]}' -> CACHE HIT (sim={cached['similarity']}, original='{cached['original_query'][:40]}')")
        elif response:
            semantic_cache.put(query, response)
            print(f"  '{query[:40]}' -> MISS (stored)")
        else:
            print(f"  '{query[:40]}' -> MISS (no match)")
    print(f"  Stats: {semantic_cache.stats()}")

    print("\n--- Rate Limiting ---")
    for i in range(12):
        check = rate_limiter.check("user_1", 1000, "free")
        if check["allowed"]:
            rate_limiter.consume("user_1", 1000, "free")
        status = "OK" if check["allowed"] else f"BLOCKED ({check['reason']})"
        if i < 5 or not check["allowed"]:
            print(f"  Request {i+1}: {status}")
    print(f"  Usage: {rate_limiter.get_usage('user_1')}")

    print("\n--- Model Routing ---")
    routing_queries = [
        "What time do you close?",
        "Summarize this quarterly earnings report",
        "Analyze the trade-offs between microservices and monoliths",
        "Hello",
        "Write code for a binary search tree with deletion",
    ]
    for q in routing_queries:
        route = route_model(q, "pro")
        print(f"  '{q[:50]}' -> {route['model']} ({route['complexity']})")

    print("\n--- Full Pipeline: Before vs After Optimization ---")
    queries = [
        "What is the return policy?",
        "How do I return something?",
        "What are your hours?",
        "When do you open?",
        "Explain the difference between TCP and UDP",
        "Compare TCP vs UDP protocols",
        "Hello",
        "What is your phone number?",
        "Write a Python function to sort a list",
        "Analyze the pros and cons of serverless architecture",
    ]

    print("\n  [Before: no caching, single model (gpt-4o)]")
    tracker_before = CostTracker(monthly_budget=1000.0)
    for q in queries:
        result = simulate_llm_call("gpt-4o", q)
        tracker_before.log_call("gpt-4o", result["input_tokens"], result["output_tokens"], latency_ms=result["latency_ms"], cache_status="miss")
    before = tracker_before.summary()
    print(f"  Total cost: ${before['total_cost']:.6f}")
    print(f"  Avg cost/call: ${before['avg_cost_per_call']:.6f}")
    print(f"  Avg latency: {before['avg_latency_ms']}ms")

    print("\n  [After: caching + routing + rate limiting]")
    exact_c = ExactCache()
    semantic_c = SemanticCache(similarity_threshold=0.75)
    tracker_after = CostTracker(monthly_budget=1000.0)

    for q in queries:
        messages = [{"role": "user", "content": q}]
        cached = exact_c.get("gpt-4o", messages, 0.0)
        if cached:
            tracker_after.log_call("gpt-4o-mini", 0, 0, latency_ms=5, cache_status="hit")
            continue
        sem_cached = semantic_c.get(q)
        if sem_cached:
            tracker_after.log_call("gpt-4o-mini", 0, 0, latency_ms=15, cache_status="hit")
            continue
        route = route_model(q)
        result = simulate_llm_call(route["model"], q)
        tracker_after.log_call(route["model"], result["input_tokens"], result["output_tokens"], latency_ms=result["latency_ms"], cache_status="miss")
        exact_c.put(route["model"], messages, 0.0, result["response"])
        semantic_c.put(q, result["response"])

    after = tracker_after.summary()
    print(f"  Total cost: ${after['total_cost']:.6f}")
    print(f"  Avg cost/call: ${after['avg_cost_per_call']:.6f}")
    print(f"  Avg latency: {after['avg_latency_ms']}ms")
    print(f"  Cache hit rate: {after['cache_hit_rate']:.0%}")

    if before["total_cost"] > 0:
        savings_pct = (1 - after["total_cost"] / before["total_cost"]) * 100
        print(f"\n  SAVINGS: {savings_pct:.1f}% cost reduction")
        print(f"  Latency improvement: {(1 - after['avg_latency_ms'] / before['avg_latency_ms']) * 100:.1f}% faster")

    print("\n--- Budget Alerts Demo ---")
    alert_tracker = CostTracker(monthly_budget=0.01)
    for i in range(5):
        alert_tracker.log_call("gpt-4o", 5000, 2000, latency_ms=500)
    print(f"  Total spent: ${alert_tracker.total_cost():.6f} / ${alert_tracker.monthly_budget}")
    for alert in alert_tracker.alerts:
        print(f"  ALERT [{alert['level'].upper()}]: {alert['message']}")

    print("\n--- Cost Breakdown by Model ---")
    multi_tracker = CostTracker(monthly_budget=500.0)
    for _ in range(50):
        multi_tracker.log_call("gpt-4o-mini", 800, 200, latency_ms=150)
    for _ in range(30):
        multi_tracker.log_call("claude-sonnet-4", 1500, 500, latency_ms=400)
    for _ in range(10):
        multi_tracker.log_call("gpt-4o", 2000, 800, latency_ms=600)
    for _ in range(10):
        multi_tracker.log_call("claude-opus-4", 3000, 1000, latency_ms=1200)
    breakdown = multi_tracker.cost_by_model()
    for model, data in sorted(breakdown.items(), key=lambda x: x[1]["cost"], reverse=True):
        print(f"  {model}: {data['calls']} calls, ${data['cost']:.6f}, {data['input_tokens']:,} in / {data['output_tokens']:,} out")
    print(f"  Total: ${multi_tracker.total_cost():.6f}")

    print("\n" + "=" * 60)
    print("  Demo complete.")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
```

## Usalo

### Prompt caching di Anthropic

```python
# import anthropic
#
# client = anthropic.Anthropic()
#
# response = client.messages.create(
#     model="claude-sonnet-5",
#     max_tokens=1024,
#     system=[
#         {
#             "type": "text",
#             "text": "You are a helpful customer support agent for Acme Corp...",
#             "cache_control": {"type": "ephemeral"},
#         }
#     ],
#     messages=[{"role": "user", "content": "What is the return policy?"}],
# )
#
# print(f"Input tokens: {response.usage.input_tokens}")
# print(f"Cache creation tokens: {response.usage.cache_creation_input_tokens}")
# print(f"Cache read tokens: {response.usage.cache_read_input_tokens}")
```

La prima chiamata scrive nella cache (sovrapprezzo del 25%). Ogni chiamata successiva con lo stesso prefisso di system prompt legge dalla cache (sconto del 90%). La cache dura 5 minuti e azzera il timer a ogni hit.

### Caching automatico di OpenAI

```python
# from openai import OpenAI
#
# client = OpenAI()
#
# response = client.chat.completions.create(
#     model="gpt-4o",
#     messages=[
#         {"role": "system", "content": "You are a helpful customer support agent..."},
#         {"role": "user", "content": "What is the return policy?"},
#     ],
# )
#
# print(f"Prompt tokens: {response.usage.prompt_tokens}")
# print(f"Cached tokens: {response.usage.prompt_tokens_details.cached_tokens}")
# print(f"Completion tokens: {response.usage.completion_tokens}")
```

OpenAI usa la cache in modo automatico. Qualsiasi prefisso del prompt di 1,024+ token che coincide con una richiesta recente ottiene uno sconto del 50%. Non servono modifiche al codice: controlla solo `prompt_tokens_details.cached_tokens` nella risposta per verificare che funzioni.

### Batch API di OpenAI

```python
# import json
# from openai import OpenAI
#
# client = OpenAI()
#
# requests = []
# for i, query in enumerate(queries):
#     requests.append({
#         "custom_id": f"request-{i}",
#         "method": "POST",
#         "url": "/v1/chat/completions",
#         "body": {
#             "model": "gpt-4o-mini",
#             "messages": [{"role": "user", "content": query}],
#         },
#     })
#
# with open("batch_input.jsonl", "w") as f:
#     for r in requests:
#         f.write(json.dumps(r) + "\n")
#
# batch_file = client.files.create(file=open("batch_input.jsonl", "rb"), purpose="batch")
# batch = client.batches.create(input_file_id=batch_file.id, endpoint="/v1/chat/completions", completion_window="24h")
# print(f"Batch ID: {batch.id}, Status: {batch.status}")
```

La Batch API offre uno sconto fisso del 50% su tutti i token. I risultati arrivano entro 24 ore. Perfetta per i carichi di lavoro non in tempo reale: valutazioni, etichettatura dei dati, riassunti in blocco.

### Cache semantica di produzione con Redis

```python
# import redis
# import numpy as np
# from openai import OpenAI
#
# r = redis.Redis()
# client = OpenAI()
#
# def get_embedding(text):
#     response = client.embeddings.create(model="text-embedding-3-small", input=text)
#     return response.data[0].embedding
#
# def semantic_cache_lookup(query, threshold=0.95):
#     query_emb = np.array(get_embedding(query))
#     keys = r.keys("cache:emb:*")
#     best_sim, best_key = 0, None
#     for key in keys:
#         stored_emb = np.frombuffer(r.get(key), dtype=np.float32)
#         sim = np.dot(query_emb, stored_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(stored_emb))
#         if sim > best_sim:
#             best_sim, best_key = sim, key
#     if best_sim >= threshold and best_key:
#         response_key = best_key.decode().replace("cache:emb:", "cache:resp:")
#         return r.get(response_key).decode()
#     return None
```

In produzione, sostituisci la scansione lineare con un indice vettoriale (Redis Vector Search, Pinecone o pgvector). La scansione lineare funziona per <1,000 voci. Oltre, usa l'ANN (approximate nearest neighbor, ricerca approssimata del vicino più prossimo) per una ricerca in $O(\log n)$.

## Mettilo in produzione

Questa lezione produce `outputs/prompt-cost-optimizer.md`: un prompt riutilizzabile che analizza la tua applicazione LLM e raccomanda ottimizzazioni di costo specifiche con i risparmi previsti.

Produce anche `outputs/skill-cost-patterns.md`: un framework decisionale per scegliere la giusta strategia di caching, la configurazione di rate limiting e le regole di model routing per il tuo caso d'uso.

## Esercizi

1. **Implementa l'eviction LRU per la cache semantica.** Sostituisci l'eviction della voce più vecchia con quella della voce usata meno di recente (least-recently-used). Traccia l'ultimo orario di accesso di ogni voce ed elimina quella con l'accesso più vecchio quando la cache è piena. Confronta i hit rate delle due strategie su 100 query.

2. **Costruisci uno strumento di proiezione dei costi.** Dato un log di chiamate API (i log del CostTracker), proietta il costo mensile in base alla media degli ultimi 7 giorni. Tieni conto degli andamenti giorni feriali/weekend. Genera un alert se il costo mensile proiettato supera il budget di oltre il 20%.

3. **Implementa una cache semantica a livelli.** Usa due soglie di similarità: 0.98 per gli hit ad alta confidenza (restituisci subito) e 0.90 per gli hit a media confidenza (restituisci con un avviso: "Based on a similar previous question..."). Traccia da quale livello proviene ogni hit e misura le differenze di soddisfazione degli utenti.

4. **Costruisci un classificatore per il model routing.** Sostituisci il classificatore basato su parole chiave con uno basato su embedding. Calcola gli embedding di 50 query etichettate (simple/medium/complex), poi classifica le nuove query trovando l'esempio etichettato più vicino. Misura l'accuratezza della classificazione su un test set di 20 query.

5. **Implementa un circuit breaker con livelli di degradazione.** Al 70% del budget, registra un avviso. All'85%, passa automaticamente tutto il routing al modello più economico (gpt-4o-mini). Al 95%, servi solo risposte in cache e rifiuta le nuove query. Verifica simulando 1,000 richieste su un budget di 1.00 $ e controlla che ogni soglia scatti correttamente.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Prompt caching | "Metti in cache il system prompt" | Caching a livello di provider in cui i prefissi del prompt ripetuti ottengono uno sconto (90% Anthropic, 50% OpenAI): nessuna modifica al codice per OpenAI, marcatori espliciti per Anthropic |
| Cache semantica | "Caching intelligente" | Calcolare l'embedding della query, calcolarne la similarità con le query passate e restituire la risposta in cache se la similarità supera una soglia: cattura le parafrasi che la corrispondenza esatta non vede |
| Cache esatta | "Caching con hash" | Calcolare l'hash del prompt completo (modello + messaggi + temperature) e restituire la risposta in cache per input identici: funziona solo per chiamate deterministiche con temperature=0 |
| Token bucket | "Rate limiter" | Un algoritmo in cui ogni utente ha un secchio di N token che si riempie a una velocità di R al secondo: consente raffiche fino a N imponendo una frequenza media di R |
| Model routing | "Instradamento al risparmio" | Usare un classificatore per inviare le query semplici a modelli economici (GPT-4o-mini, Haiku) e quelle complesse a modelli costosi (GPT-4o, Opus): fa risparmiare il 40-70% sui costi dei modelli |
| Tracciamento dei costi | "Misurazione" | Registrare ogni chiamata API con modello, token, latenza, costo e ID utente, per sapere esattamente dove vanno i soldi e quali funzionalità sono costose |
| Circuit breaker | "Interruttore di emergenza" | Degradare automaticamente il servizio (modelli più economici, solo cache) o fermare del tutto le richieste quando la spesa si avvicina al limite di budget |
| Batch API | "Sconto sul volume" | Elaborazione asincrona di OpenAI con sconto del 50%: invii fino a 50,000 richieste e ottieni i risultati entro 24 ore |
| Compressione del prompt | "Dieta dei token" | Riscrivere system prompt e contesto per usare meno token mantenendo il significato: prompt più corti costano meno e spesso funzionano meglio |
| Cache hit rate | "Efficienza della cache" | La percentuale di richieste servite dalla cache invece che chiamando l'LLM: 40-60% è tipico per i chatbot di produzione e fa risparmiare in proporzione sui costi |

## Letture consigliate

- [Anthropic Prompt Caching Guide](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching) -- la documentazione ufficiale sui marcatori cache_control espliciti di Anthropic, sui prezzi e sul comportamento della durata della cache
- [OpenAI Prompt Caching](https://platform.openai.com/docs/guides/prompt-caching) -- il caching automatico di OpenAI, come verificare i cache hit tramite i campi usage e le lunghezze minime del prefisso
- [OpenAI Batch API](https://platform.openai.com/docs/guides/batch) -- sconto del 50% per l'elaborazione asincrona, formato JSONL, finestra di completamento di 24 ore e limite di 50K richieste
- [GPTCache](https://github.com/zilliztech/GPTCache) -- libreria open source di caching semantico che supporta più backend di embedding, vector store e politiche di eviction
- [Martian Model Router](https://docs.withmartian.com) -- model routing di produzione che seleziona automaticamente il modello più economico in grado di gestire ogni query
- [Not Diamond](https://www.notdiamond.ai) -- router di modelli basato su ML che impara dai tuoi pattern di traffico per ottimizzare i compromessi costo/qualità tra provider
- [Helicone](https://www.helicone.ai) -- piattaforma di osservabilità per LLM con tracciamento dei costi, caching, rate limiting e avvisi di budget come livello proxy
- [Dean & Barroso, "The Tail at Scale" (CACM 2013)](https://research.google/pubs/the-tail-at-scale/) -- latenza, throughput, percentili TTFT/TPOT e richieste hedged; il modello di costo dietro "scegli il modello più economico che rispetti ancora il P95."
- [Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023)](https://arxiv.org/abs/2309.06180) -- il paper di vLLM; perché la KV cache paginata e il continuous batching battono i server ingenui di 24× in throughput, lo strato infrastrutturale sotto "caching e costi."
- [Dao et al., "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning" (ICLR 2024)](https://arxiv.org/abs/2307.08691) -- riduzione dei costi a livello di kernel, ortogonale al prompt caching; leggilo insieme a speculative decoding e GQA per avere il quadro completo della curva dei costi.
