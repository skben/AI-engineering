# Context Engineering: Windows, Budgets, Memory, and Retrieval

> Il prompt engineering è un sottoinsieme. Il context engineering è tutta la partita. Un prompt è una stringa che scrivi. Il contesto è tutto ciò che entra nella finestra del modello: istruzioni di sistema, documenti recuperati, definizioni degli strumenti, cronologia della conversazione, esempi few-shot e il prompt stesso. I migliori AI engineer del 2026 sono context engineer. Decidono cosa entra, cosa resta fuori e in quale ordine.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 10 (LLMs from Scratch), Phase 11 Lesson 01-02
**Time:** ~90 minutes
**Related:** Phase 11 · 15 (Prompt Caching) — the cache-friendly layout is an extension of context engineering. Phase 5 · 28 (Long-Context Evaluation) for how to measure lost-in-the-middle with NIAH/RULER.

## Obiettivi di apprendimento

- Calcolare i budget di token per tutti i componenti della finestra di contesto (system prompt, strumenti, cronologia, documenti recuperati, margine per la generazione)
- Implementare strategie di gestione della finestra di contesto: troncamento, riassunto e finestra scorrevole per la cronologia della conversazione
- Dare priorità e ordinare i componenti del contesto per massimizzare l'attenzione del modello sulle informazioni più rilevanti
- Costruire un assemblatore di contesto che alloca dinamicamente i token in base al tipo di query e allo spazio disponibile nella finestra

## Il problema

Claude Opus 4.7 ha una finestra da 200K token (1M in beta). GPT-5 ha 400K. Gemini 3 Pro ha 2M. Llama 4 dichiara 10M. Questi numeri sembrano enormi finché non li riempi.

Ecco una ripartizione reale per un assistente di programmazione. System prompt: 500 token. Definizioni di 50 strumenti: 8.000 token. Documentazione recuperata: 4.000 token. Cronologia della conversazione (10 turni): 6.000 token. Query corrente dell'utente: 200 token. Budget di generazione (output massimo): 4.000 token. Totale: 22.700 token. È solo il 18% di una finestra da 128K.

Ma l'attenzione non scala in modo lineare con la lunghezza del contesto. Un modello con 128K token di contesto paga un costo di attenzione quadratico ($O(n^2)$ nei transformer classici, anche se la maggior parte dei modelli in produzione usa varianti efficienti di attenzione). Ancora più importante, l'accuratezza del retrieval degrada. Il test "Needle in a Haystack" mostra che i modelli faticano a trovare le informazioni collocate in mezzo a contesti lunghi. La ricerca di Liu et al. (2023) ha mostrato che gli LLM recuperano le informazioni all'inizio e alla fine di contesti lunghi con accuratezza quasi perfetta, ma l'accuratezza cala del 10-20% per le informazioni collocate nel mezzo (posizioni tra il 40% e il 70% del contesto). Questo effetto "lost-in-the-middle" varia da modello a modello, ma riguarda tutte le architetture attuali.

La lezione pratica: avere 200K token a disposizione non significa che usarli tutti sia efficace. Un contesto da 10K token curato con attenzione spesso supera un contesto da 100K token gettato alla rinfusa. Il context engineering è la disciplina che massimizza il rapporto segnale/rumore dentro la finestra di contesto.

Ogni token che metti nella finestra ne sposta uno che potrebbe portare informazioni più rilevanti. Ogni definizione di strumento irrilevante, ogni turno di conversazione ormai superato, ogni chunk di testo recuperato che non risponde alla domanda -- ciascuno rende il modello un po' peggiore nel task.

## Il concetto

### La finestra di contesto è una risorsa scarsa

Pensa alla finestra di contesto come alla RAM, non al disco. È veloce e direttamente accessibile, ma limitata. Non puoi farci stare tutto. Devi scegliere.

```mermaid
graph TD
    subgraph Window["Context Window (128K tokens)"]
        direction TB
        S["System Prompt\n~500 tokens"] --> T["Tool Definitions\n~2K-8K tokens"]
        T --> R["Retrieved Context\n~2K-10K tokens"]
        R --> H["Conversation History\n~2K-20K tokens"]
        H --> F["Few-shot Examples\n~1K-3K tokens"]
        F --> Q["User Query\n~100-500 tokens"]
        Q --> G["Generation Budget\n~2K-8K tokens"]
    end

    style S fill:#1a1a2e,stroke:#e94560,color:#fff
    style T fill:#1a1a2e,stroke:#0f3460,color:#fff
    style R fill:#1a1a2e,stroke:#ffa500,color:#fff
    style H fill:#1a1a2e,stroke:#51cf66,color:#fff
    style F fill:#1a1a2e,stroke:#9b59b6,color:#fff
    style Q fill:#1a1a2e,stroke:#e94560,color:#fff
    style G fill:#1a1a2e,stroke:#0f3460,color:#fff
```

Ogni componente compete per lo spazio. Aggiungere più definizioni di strumenti significa meno spazio per la cronologia. Aggiungere più contesto recuperato significa meno spazio per gli esempi few-shot. Il context engineering è l'arte di allocare questo budget per massimizzare le prestazioni sul task.

### Lost-in-the-Middle

Il risultato empirico più importante del context engineering. I modelli prestano più attenzione alle informazioni all'inizio e alla fine del contesto. Le informazioni nel mezzo ricevono punteggi di attenzione più bassi e hanno più probabilità di essere ignorate.

Liu et al. (2023) lo hanno testato in modo sistematico. Hanno collocato un documento rilevante tra 20 documenti irrilevanti in varie posizioni e hanno misurato l'accuratezza delle risposte. Quando il documento rilevante era il primo o l'ultimo, l'accuratezza era dell'85-90%. Quando era nel mezzo (posizione 10 su 20), l'accuratezza scendeva al 60-70%.

Questo ha implicazioni ingegneristiche dirette:

- Metti per prime le informazioni più importanti (system prompt, istruzioni critiche)
- Metti per ultimi la query corrente e il contesto più rilevante (il bias di recenza aiuta)
- Tratta il centro del contesto come la zona a priorità più bassa
- Se devi includere informazioni nel mezzo, duplica il punto chiave alla fine

```mermaid
graph LR
    subgraph Attention["Attention Distribution Across Context"]
        direction LR
        P1["Position 0-20%\nHIGH attention\n(system prompt)"]
        P2["Position 20-40%\nMODERATE"]
        P3["Position 40-70%\nLOW attention\n(lost in middle)"]
        P4["Position 70-90%\nMODERATE"]
        P5["Position 90-100%\nHIGH attention\n(current query)"]
    end

    style P1 fill:#51cf66,color:#000
    style P2 fill:#ffa500,color:#000
    style P3 fill:#ff6b6b,color:#fff
    style P4 fill:#ffa500,color:#000
    style P5 fill:#51cf66,color:#000
```

### Componenti del contesto

**System prompt**: stabilisce la persona, i vincoli e le regole di comportamento. Va per primo e resta costante tra i turni. Claude Code usa circa 6.000 token per il system prompt, comprese le definizioni degli strumenti e le istruzioni di comportamento. Mantienilo essenziale. Ogni parola del system prompt viene ripetuta a ogni chiamata API.

**Definizioni degli strumenti**: ogni strumento aggiunge 50-200 token (nome, descrizione, schema dei parametri). 50 strumenti da 150 token ciascuno fanno 7.500 token prima ancora che inizi la conversazione. La selezione dinamica degli strumenti -- includere solo quelli rilevanti per la query corrente -- può ridurre questo costo del 60-80%.

**Contesto recuperato**: documenti da un database vettoriale, risultati di ricerca, contenuti di file. La qualità del retrieval determina direttamente la qualità della risposta. Un retrieval cattivo è peggio di nessun retrieval -- riempie la finestra di rumore e fuorvia attivamente il modello.

**Cronologia della conversazione**: ogni messaggio precedente dell'utente e ogni risposta dell'assistente. Cresce linearmente con la lunghezza della conversazione. Una conversazione di 50 turni a 200 token per turno vale 10.000 token di cronologia. La maggior parte è irrilevante per la query corrente.

**Esempi few-shot**: coppie input/output che dimostrano il comportamento desiderato. Due o tre esempi scelti bene spesso migliorano la qualità dell'output più di migliaia di token di istruzioni. Ma costano spazio.

**Budget di generazione**: i token riservati alla risposta del modello. Se riempi la finestra fino al limite, il modello non ha spazio per rispondere. Riserva almeno 2.000-4.000 token per la generazione.

### Strategie di compressione del contesto

**Riassunto della cronologia**: invece di conservare tutti i turni precedenti alla lettera, riassumi periodicamente la conversazione. "Abbiamo discusso X, deciso Y, e l'utente vuole Z" in 100 token sostituisce 10 turni che ne occupavano 2.000. Esegui il riassunto quando la cronologia supera una soglia (ad esempio 5.000 token).

**Filtraggio per rilevanza**: assegna un punteggio a ogni documento recuperato rispetto alla query corrente e scarta i documenti sotto una soglia. Se hai recuperato 10 chunk ma solo 3 sono rilevanti, scarta gli altri 7. Meglio 3 chunk molto rilevanti che 10 mediocri.

**Potatura degli strumenti**: classifica l'intento della query dell'utente e includi solo gli strumenti rilevanti per quell'intento. Una domanda sul codice non ha bisogno degli strumenti del calendario. Una domanda sulla pianificazione non ha bisogno degli strumenti del file system. Si possono ridurre le definizioni degli strumenti da 8.000 token a 1.000.

**Riassunto ricorsivo**: per documenti molto lunghi, riassumi per stadi. Prima riassumi ogni sezione, poi riassumi i riassunti. Un documento di 50 pagine diventa una sintesi di 500 token che cattura i punti chiave.

### Sistemi di memoria

Il context engineering copre tre orizzonti temporali.

**Memoria a breve termine**: la conversazione corrente. Memorizzata direttamente nella finestra di contesto. Cresce a ogni turno. Gestita con riassunto e troncamento.

**Memoria a lungo termine**: fatti e preferenze che persistono tra le conversazioni. "L'utente preferisce TypeScript." "Il progetto usa PostgreSQL." Memorizzati in un database, recuperati all'avvio della sessione. Claude Code li conserva nei file CLAUDE.md. ChatGPT li conserva nella sua funzione di memoria.

**Memoria episodica**: interazioni passate specifiche che potrebbero essere rilevanti. "Martedì scorso abbiamo fatto il debug di un problema simile nel modulo di autenticazione." Memorizzata come embedding, recuperata quando la conversazione corrente corrisponde a un episodio passato.

```mermaid
graph TD
    subgraph Memory["Memory Architecture"]
        direction TB
        STM["Short-term Memory\n(current conversation)\nDirect in context window"]
        LTM["Long-term Memory\n(facts, preferences)\nDB -> retrieved on session start"]
        EM["Episodic Memory\n(past interactions)\nEmbeddings -> retrieved on similarity"]
    end

    Q["Current Query"] --> STM
    Q --> LTM
    Q --> EM

    STM --> CW["Context Window"]
    LTM --> CW
    EM --> CW

    style STM fill:#1a1a2e,stroke:#51cf66,color:#fff
    style LTM fill:#1a1a2e,stroke:#0f3460,color:#fff
    style EM fill:#1a1a2e,stroke:#e94560,color:#fff
    style CW fill:#1a1a2e,stroke:#ffa500,color:#fff
```

### Assemblaggio dinamico del contesto

L'intuizione chiave: query diverse richiedono contesti diversi. Un system prompt statico + strumenti statici + cronologia statica è uno spreco. I sistemi migliori assemblano il contesto dinamicamente per ogni query.

1. Classifica l'intento della query
2. Seleziona gli strumenti rilevanti (non tutti)
3. Recupera i documenti rilevanti (non un insieme fisso)
4. Includi i turni di cronologia rilevanti (non tutta la cronologia)
5. Aggiungi esempi few-shot che corrispondono al tipo di task
6. Ordina tutto per importanza: il critico per primo, l'importante per ultimo, l'opzionale nel mezzo

È ciò che separa una buona applicazione AI da una grande. Il modello è lo stesso. Il contesto fa la differenza.

```figure
lost-in-the-middle
```

## Costruiscilo

### Passo 1: contatore di token

Non puoi fare il budget di ciò che non puoi misurare. Costruisci un semplice contatore di token (approssimazione basata sulla divisione per spazi, dato che il conteggio esatto dipende dal tokenizer).

```python
import json
import numpy as np
from collections import OrderedDict

def count_tokens(text):
    if not text:
        return 0
    return int(len(text.split()) * 1.3)

def count_tokens_json(obj):
    return count_tokens(json.dumps(obj))
```

### Passo 2: gestore del budget di contesto

L'astrazione centrale. Un gestore del budget tiene traccia di quanti token usa ogni componente e fa rispettare i limiti.

```python
class ContextBudget:
    def __init__(self, max_tokens=128000, generation_reserve=4000):
        self.max_tokens = max_tokens
        self.generation_reserve = generation_reserve
        self.available = max_tokens - generation_reserve
        self.allocations = OrderedDict()

    def allocate(self, component, content, max_tokens=None):
        tokens = count_tokens(content)
        if max_tokens and tokens > max_tokens:
            words = content.split()
            target_words = int(max_tokens / 1.3)
            content = " ".join(words[:target_words])
            tokens = count_tokens(content)

        used = sum(self.allocations.values())
        if used + tokens > self.available:
            allowed = self.available - used
            if allowed <= 0:
                return None, 0
            words = content.split()
            target_words = int(allowed / 1.3)
            content = " ".join(words[:target_words])
            tokens = count_tokens(content)

        self.allocations[component] = tokens
        return content, tokens

    def remaining(self):
        used = sum(self.allocations.values())
        return self.available - used

    def utilization(self):
        used = sum(self.allocations.values())
        return used / self.max_tokens

    def report(self):
        total_used = sum(self.allocations.values())
        lines = []
        lines.append(f"Context Budget Report ({self.max_tokens:,} token window)")
        lines.append("-" * 50)
        for component, tokens in self.allocations.items():
            pct = tokens / self.max_tokens * 100
            bar = "#" * int(pct / 2)
            lines.append(f"  {component:<25} {tokens:>6} tokens ({pct:>5.1f}%) {bar}")
        lines.append("-" * 50)
        lines.append(f"  {'Used':<25} {total_used:>6} tokens ({total_used/self.max_tokens*100:.1f}%)")
        lines.append(f"  {'Generation reserve':<25} {self.generation_reserve:>6} tokens")
        lines.append(f"  {'Remaining':<25} {self.remaining():>6} tokens")
        return "\n".join(lines)
```

### Passo 3: riordino lost-in-the-middle

Implementa la strategia di riordino: gli elementi più importanti vanno all'inizio e alla fine, i meno importanti nel mezzo.

```python
def reorder_lost_in_middle(items, scores):
    paired = sorted(zip(scores, items), reverse=True)
    sorted_items = [item for _, item in paired]

    if len(sorted_items) <= 2:
        return sorted_items

    first_half = sorted_items[::2]
    second_half = sorted_items[1::2]
    second_half.reverse()

    return first_half + second_half

def score_relevance(query, documents):
    query_words = set(query.lower().split())
    scores = []
    for doc in documents:
        doc_words = set(doc.lower().split())
        if not query_words:
            scores.append(0.0)
            continue
        overlap = len(query_words & doc_words) / len(query_words)
        scores.append(round(overlap, 3))
    return scores
```

### Passo 4: compressore della cronologia della conversazione

Riassumi i vecchi turni della conversazione per recuperare budget di token.

```python
class ConversationManager:
    def __init__(self, max_history_tokens=5000):
        self.turns = []
        self.summaries = []
        self.max_history_tokens = max_history_tokens

    def add_turn(self, role, content):
        self.turns.append({"role": role, "content": content})
        self._compress_if_needed()

    def _compress_if_needed(self):
        total = sum(count_tokens(t["content"]) for t in self.turns)
        if total <= self.max_history_tokens:
            return

        while total > self.max_history_tokens and len(self.turns) > 4:
            old_turns = self.turns[:2]
            summary = self._summarize_turns(old_turns)
            self.summaries.append(summary)
            self.turns = self.turns[2:]
            total = sum(count_tokens(t["content"]) for t in self.turns)

    def _summarize_turns(self, turns):
        parts = []
        for t in turns:
            content = t["content"]
            if len(content) > 100:
                content = content[:100] + "..."
            parts.append(f"{t['role']}: {content}")
        return "Previous: " + " | ".join(parts)

    def get_context(self):
        parts = []
        if self.summaries:
            parts.append("[Conversation Summary]")
            for s in self.summaries:
                parts.append(s)
        parts.append("[Recent Conversation]")
        for t in self.turns:
            parts.append(f"{t['role']}: {t['content']}")
        return "\n".join(parts)

    def token_count(self):
        return count_tokens(self.get_context())
```

### Passo 5: selettore dinamico degli strumenti

Includi solo gli strumenti rilevanti per la query corrente. Classifica l'intento, poi filtra.

```python
TOOL_REGISTRY = {
    "read_file": {
        "description": "Read contents of a file",
        "tokens": 120,
        "categories": ["code", "files"],
    },
    "write_file": {
        "description": "Write content to a file",
        "tokens": 150,
        "categories": ["code", "files"],
    },
    "search_code": {
        "description": "Search for patterns in codebase",
        "tokens": 130,
        "categories": ["code"],
    },
    "run_command": {
        "description": "Execute a shell command",
        "tokens": 140,
        "categories": ["code", "system"],
    },
    "create_calendar_event": {
        "description": "Create a new calendar event",
        "tokens": 180,
        "categories": ["calendar"],
    },
    "list_emails": {
        "description": "List recent emails",
        "tokens": 160,
        "categories": ["email"],
    },
    "send_email": {
        "description": "Send an email message",
        "tokens": 200,
        "categories": ["email"],
    },
    "web_search": {
        "description": "Search the web for information",
        "tokens": 140,
        "categories": ["research"],
    },
    "query_database": {
        "description": "Run a SQL query on the database",
        "tokens": 170,
        "categories": ["code", "data"],
    },
    "generate_chart": {
        "description": "Generate a chart from data",
        "tokens": 190,
        "categories": ["data", "visualization"],
    },
}

def classify_intent(query):
    query_lower = query.lower()

    intent_keywords = {
        "code": ["code", "function", "bug", "error", "file", "implement", "refactor", "debug", "test"],
        "calendar": ["meeting", "schedule", "calendar", "appointment", "event"],
        "email": ["email", "mail", "send", "inbox", "message"],
        "research": ["search", "find", "what is", "how does", "explain", "look up"],
        "data": ["data", "query", "database", "chart", "graph", "analytics", "sql"],
    }

    scores = {}
    for intent, keywords in intent_keywords.items():
        score = sum(1 for kw in keywords if kw in query_lower)
        if score > 0:
            scores[intent] = score

    if not scores:
        return ["code"]

    max_score = max(scores.values())
    return [intent for intent, score in scores.items() if score >= max_score * 0.5]

def select_tools(query, token_budget=2000):
    intents = classify_intent(query)
    relevant = {}
    total_tokens = 0

    for name, tool in TOOL_REGISTRY.items():
        if any(cat in intents for cat in tool["categories"]):
            if total_tokens + tool["tokens"] <= token_budget:
                relevant[name] = tool
                total_tokens += tool["tokens"]

    return relevant, total_tokens
```

### Passo 6: pipeline completa di assemblaggio del contesto

Collega tutto insieme. Data una query, assembla dinamicamente il contesto ottimale.

```python
class ContextEngine:
    def __init__(self, max_tokens=128000, generation_reserve=4000):
        self.budget = ContextBudget(max_tokens, generation_reserve)
        self.conversation = ConversationManager(max_history_tokens=5000)
        self.system_prompt = (
            "You are a helpful AI assistant. You have access to tools for "
            "code editing, file management, web search, and data analysis. "
            "Use the appropriate tools for each task. Be concise and accurate."
        )
        self.knowledge_base = [
            "Python 3.12 introduced type parameter syntax for generic classes using bracket notation.",
            "The project uses PostgreSQL 16 with pgvector for embedding storage.",
            "Authentication is handled by Supabase Auth with JWT tokens.",
            "The frontend is built with Next.js 15 using the App Router.",
            "API rate limits are set to 100 requests per minute per user.",
            "The deployment pipeline uses GitHub Actions with Docker multi-stage builds.",
            "Test coverage must be above 80% for all new modules.",
            "The codebase follows the repository pattern for data access.",
        ]

    def assemble(self, query):
        self.budget = ContextBudget(self.budget.max_tokens, self.budget.generation_reserve)

        system_content, _ = self.budget.allocate("system_prompt", self.system_prompt, max_tokens=1000)

        tools, tool_tokens = select_tools(query, token_budget=2000)
        tool_text = json.dumps(list(tools.keys()))
        tool_content, _ = self.budget.allocate("tools", tool_text, max_tokens=2000)

        relevance = score_relevance(query, self.knowledge_base)
        threshold = 0.1
        relevant_docs = [
            doc for doc, score in zip(self.knowledge_base, relevance)
            if score >= threshold
        ]

        if relevant_docs:
            doc_scores = [s for s in relevance if s >= threshold]
            reordered = reorder_lost_in_middle(relevant_docs, doc_scores)
            doc_text = "\n".join(reordered)
            doc_content, _ = self.budget.allocate("retrieved_context", doc_text, max_tokens=3000)

        history_text = self.conversation.get_context()
        if history_text.strip():
            history_content, _ = self.budget.allocate("conversation_history", history_text, max_tokens=5000)

        query_content, _ = self.budget.allocate("user_query", query, max_tokens=500)

        return self.budget

    def chat(self, query):
        self.conversation.add_turn("user", query)
        budget = self.assemble(query)
        response = f"[Response to: {query[:50]}...]"
        self.conversation.add_turn("assistant", response)
        return budget


def run_demo():
    print("=" * 60)
    print("  Context Engineering Pipeline Demo")
    print("=" * 60)

    engine = ContextEngine(max_tokens=128000, generation_reserve=4000)

    print("\n--- Query 1: Code task ---")
    budget = engine.chat("Fix the bug in the authentication module where JWT tokens expire too early")
    print(budget.report())

    print("\n--- Query 2: Research task ---")
    budget = engine.chat("What is the best approach for implementing vector search in PostgreSQL?")
    print(budget.report())

    print("\n--- Query 3: After conversation history builds up ---")
    for i in range(8):
        engine.conversation.add_turn("user", f"Follow-up question number {i+1} about the implementation details of the system")
        engine.conversation.add_turn("assistant", f"Here is the response to follow-up {i+1} with technical details about the architecture")

    budget = engine.chat("Now implement the changes we discussed")
    print(budget.report())

    print("\n--- Tool Selection Examples ---")
    test_queries = [
        "Fix the bug in auth.py",
        "Schedule a meeting with the team for Tuesday",
        "Show me the database query performance stats",
        "Search for best practices on error handling",
    ]

    for q in test_queries:
        tools, tokens = select_tools(q)
        intents = classify_intent(q)
        print(f"\n  Query: {q}")
        print(f"  Intents: {intents}")
        print(f"  Tools: {list(tools.keys())} ({tokens} tokens)")

    print("\n--- Lost-in-the-Middle Reordering ---")
    docs = ["Doc A (most relevant)", "Doc B (somewhat relevant)", "Doc C (least relevant)",
            "Doc D (relevant)", "Doc E (moderately relevant)"]
    scores = [0.95, 0.60, 0.20, 0.80, 0.50]
    reordered = reorder_lost_in_middle(docs, scores)
    print(f"  Original order: {docs}")
    print(f"  Scores:         {scores}")
    print(f"  Reordered:      {reordered}")
    print(f"  (Most relevant at start and end, least relevant in middle)")
```

## Usalo

### Contesto gestito dall'harness

Claude Code gestisce il contesto con un approccio a strati. Il system prompt include le regole di comportamento e le definizioni degli strumenti (~6K token). Quando apri un file, il suo contenuto viene iniettato come contesto. Quando cerchi, i risultati vengono aggiunti. I vecchi turni della conversazione vengono riassunti. CLAUDE.md fornisce una memoria a lungo termine che persiste tra le sessioni.

La decisione ingegneristica chiave: Claude Code non scarica l'intera codebase nel contesto. Recupera i file rilevanti su richiesta. Questo è context engineering nella pratica.

### Caricamento dinamico del contesto

Cursor indicizza l'intera codebase in embedding. Quando scrivi una query, recupera i file e i blocchi di codice più rilevanti tramite similarità vettoriale. Solo quei pezzi entrano nella finestra di contesto. Una codebase da 500K righe viene compressa nei 5-10 blocchi di codice più rilevanti.

Questo è il pattern: fai l'embedding di tutto, recupera su richiesta, includi solo ciò che conta.

### Memoria a lungo termine dell'assistente

ChatGPT conserva preferenze e fatti dell'utente come memoria a lungo termine. All'inizio di ogni conversazione, le memorie rilevanti vengono recuperate e incluse nel system prompt. "L'utente preferisce Python" costa 5 token ma fa risparmiare centinaia di token di istruzioni ripetute tra le conversazioni.

### RAG come context engineering

La Retrieval-Augmented Generation è il context engineering formalizzato. Invece di infilare la conoscenza nei pesi del modello (addestramento) o nel system prompt (contesto statico), recuperi i documenti rilevanti al momento della query e li inietti nella finestra di contesto. L'intera pipeline RAG -- chunking, embedding, retrieval, reranking -- esiste per risolvere un solo problema: mettere le informazioni giuste nella finestra di contesto.

## Mettilo in produzione

Questa lezione produce `outputs/prompt-context-optimizer.md` -- un prompt riutilizzabile che verifica una strategia di assemblaggio del contesto e raccomanda ottimizzazioni. Dagli il tuo system prompt, il numero di strumenti, la lunghezza media della cronologia e la strategia di retrieval, e individuerà lo spreco di token e suggerirà miglioramenti.

Produce anche `outputs/skill-context-engineering.md` -- un framework decisionale per progettare pipeline di assemblaggio del contesto in base al tipo di task, alla dimensione della finestra di contesto e al budget di latenza.

## Esercizi

1. Aggiungi un "rilevatore di spreco di token" alla classe ContextBudget. Deve segnalare i componenti che usano più del 30% del budget e suggerire strategie di compressione specifiche per ogni tipo di componente (riassumere la cronologia, potare gli strumenti, riordinare i documenti).

2. Implementa la deduplicazione semantica per il contesto recuperato. Se due documenti recuperati sono simili per più dell'80% (per sovrapposizione di parole o similarità coseno dei loro embedding), mantieni solo quello con il punteggio più alto. Misura quanto budget di token recupera.

3. Costruisci uno strumento di "context replay". Data la trascrizione di una conversazione, riproducila attraverso il ContextEngine e visualizza come cambia l'allocazione del budget turno per turno. Traccia l'uso dei token per componente nel tempo. Individua il turno in cui il contesto inizia a essere compresso.

4. Implementa un selettore di strumenti basato su priorità. Invece di includere/escludere in modo binario, assegna a ogni strumento un punteggio di rilevanza rispetto alla query corrente. Includi gli strumenti in ordine decrescente di rilevanza finché il budget degli strumenti non è esaurito. Confronta le prestazioni sul task con 5, 10, 20 e 50 strumenti inclusi.

5. Costruisci un compressore di contesto multi-strategia. Implementa tre strategie di compressione (troncamento, riassunto, estrazione delle frasi chiave) e fanne il benchmark su un insieme di 20 documenti. Misura il compromesso tra rapporto di compressione e conservazione dell'informazione (la versione compressa contiene ancora la risposta alla query?).

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Context window | "How much the model can read" | Il numero massimo di token (input + output) che il modello elabora in un singolo forward pass -- 400K per GPT-5, 200K (1M in beta) per Claude Opus 4.7, 2M per Gemini 3 Pro |
| Context engineering | "Advanced prompt engineering" | La disciplina di decidere cosa entra nella finestra di contesto, in quale ordine e con quale priorità -- comprende retrieval, compressione, selezione degli strumenti e gestione della memoria |
| Lost-in-the-middle | "Models forget stuff in the middle" | Risultato empirico per cui gli LLM prestano più attenzione all'inizio e alla fine del contesto, con un calo di accuratezza del 10-20% per le informazioni collocate nel mezzo |
| Token budget | "How many tokens you have left" | Un'allocazione esplicita della capacità della finestra di contesto tra i componenti (system prompt, strumenti, cronologia, retrieval, generazione) con limiti per ciascun componente |
| Dynamic context | "Loading stuff on the fly" | Assemblare la finestra di contesto in modo diverso per ogni query in base alla classificazione dell'intento, alla selezione degli strumenti rilevanti e ai risultati del retrieval |
| History summarization | "Compressing the conversation" | Sostituire i vecchi turni di conversazione alla lettera con un riassunto conciso, riducendo il costo in token e preservando le informazioni chiave |
| Tool pruning | "Only including relevant tools" | Classificare l'intento della query e includere solo le definizioni degli strumenti corrispondenti, riducendo il costo in token degli strumenti del 60-80% |
| Long-term memory | "Remembering across sessions" | Fatti e preferenze memorizzati in un database e recuperati all'avvio della sessione -- CLAUDE.md, ChatGPT Memory e sistemi simili |
| Episodic memory | "Remembering specific past events" | Interazioni passate memorizzate come embedding e recuperate quando la query corrente è simile a una conversazione passata |
| Generation budget | "Room for the answer" | Token riservati all'output del modello -- se il contesto riempie del tutto la finestra, il modello non ha spazio per rispondere |

## Letture consigliate

- [Liu et al., 2023 -- "Lost in the Middle: How Language Models Use Long Contexts"](https://arxiv.org/abs/2307.03172) -- lo studio definitivo sull'attenzione dipendente dalla posizione, che mostra come i modelli facciano fatica con le informazioni nel mezzo di contesti lunghi
- [Anthropic's Contextual Retrieval blog post](https://www.anthropic.com/news/contextual-retrieval) -- come Anthropic affronta il retrieval di chunk consapevole del contesto, riducendo i fallimenti di retrieval del 49%
- [Simon Willison's "Context Engineering"](https://simonwillison.net/2025/Jun/27/context-engineering/) -- il post che ha dato un nome alla disciplina e l'ha distinta dal prompt engineering
- [LangChain documentation on RAG](https://python.langchain.com/docs/tutorials/rag/) -- implementazione pratica della retrieval-augmented generation come pattern di context engineering
- [Greg Kamradt's Needle in a Haystack test](https://github.com/gkamradt/LLMTest_NeedleInAHaystack) -- il benchmark che ha rivelato i fallimenti di retrieval dipendenti dalla posizione in tutti i principali modelli
- [Pope et al., "Efficiently Scaling Transformer Inference" (2022)](https://arxiv.org/abs/2211.05102) -- perché la lunghezza del contesto determina memoria e latenza, e come KV cache, MQA e GQA cambiano il calcolo del budget.
- [Agrawal et al., "SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills" (2023)](https://arxiv.org/abs/2308.16369) -- le due fasi dell'inferenza che rendono i prompt lunghi costosi in TTFT ma economici in TPOT; la base concreta dei compromessi nel context packing.
- [Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (EMNLP 2023)](https://arxiv.org/abs/2305.13245) -- il paper sulla grouped-query attention che ha ridotto di 8× la memoria KV nei decoder in produzione senza perdita di qualità.
