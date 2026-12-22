# RAG avanzato (chunking, reranking, ricerca ibrida)

> Il RAG di base recupera i top-k chunk più simili. Per le domande semplici basta. Si sfalda sul ragionamento multi-hop, sulle query ambigue e sui corpus grandi. Il RAG avanzato è la differenza tra una demo che funziona su 10 documenti e un sistema che funziona su 10 milioni.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 11, Lesson 06 (RAG)
**Time:** ~90 minutes
**Related:** Phase 5 · 23 (Chunking Strategies for RAG) copre tutti e sei gli algoritmi di chunking (recursive, semantic, sentence, parent-document, late chunking, contextual retrieval) con i benchmark di Vectara e Anthropic. Questa lezione ci costruisce sopra: ricerca ibrida, reranking, trasformazione della query.

## Obiettivi di apprendimento

- Implementare strategie di chunking avanzate (semantic, recursive, parent-child) che preservano la struttura e il contesto del documento
- Costruire una pipeline di ricerca ibrida che combina il matching per parole chiave BM25 con la ricerca vettoriale semantica e un reranker cross-encoder
- Applicare tecniche di trasformazione della query (HyDE, multi-query, step-back) per migliorare il recupero su domande ambigue o complesse
- Diagnosticare e correggere i fallimenti più comuni del RAG: chunk sbagliato recuperato, risposta assente dal contesto, ragionamento multi-hop che si rompe

## Il problema

Nella Lezione 06 hai costruito una pipeline RAG di base. Funziona per domande semplici su un corpus piccolo. Ora prova questi casi:

**Query ambigua**: "What was revenue last quarter?" La ricerca semantica restituisce chunk sulla strategia dei ricavi, sulle proiezioni dei ricavi e sulle opinioni del CFO sulla crescita dei ricavi. Tutti semanticamente simili alla parola "revenue". Nessuno contiene il numero vero. Il chunk giusto dice "$47.2M in Q3 2025" ma usa la parola "earnings" invece di "revenue". Il modello di embedding ritiene che "revenue strategy" sia più vicino alla query di "Q3 earnings were $47.2M".

**Domanda multi-hop**: "Which team had the highest customer satisfaction score improvement?" Servono i punteggi di soddisfazione di ogni team, un confronto e l'individuazione del massimo. Nessun singolo chunk contiene la risposta. L'informazione è sparsa tra i report dei team.

**Problema del corpus grande**: hai 2 milioni di chunk. La risposta giusta è nel chunk #1,847,293. Il tuo recupero top-5 restituisce i chunk #14, #89,201, #1,200,000, #44 e #901,333. Vicini nello spazio degli embedding, ma nessuno contiene la risposta. A questa scala la ricerca approssimata dei vicini più prossimi introduce abbastanza errore da spingere fuori dai top-k i risultati rilevanti.

Il RAG di base fallisce perché la similarità vettoriale non coincide con la rilevanza. Un chunk può essere semanticamente simile a una query senza essere utile per rispondere. Il RAG avanzato affronta il problema con quattro tecniche: ricerca ibrida (aggiungere il matching per parole chiave), reranking (valutare i candidati con più cura), trasformazione della query (correggere la query prima di cercare) e chunking migliore (recuperare alla granularità giusta).

## Il concetto

### Ricerca ibrida: semantica + parole chiave

La ricerca semantica (similarità vettoriale) è brava a capire il significato. "How do I cancel my subscription?" corrisponde a "Steps to terminate your plan" anche se non condividono parole. Ma perde le corrispondenze esatte. "Error code E-4021" potrebbe non corrispondere a un chunk che contiene "E-4021" se il modello di embedding lo tratta come rumore.

La ricerca per parole chiave (BM25) è l'opposto. Eccelle nelle corrispondenze esatte. "E-4021" corrisponde perfettamente. Ma "cancel my subscription" non restituisce nulla se il documento dice "terminate your plan".

La ricerca ibrida esegue entrambe e poi unisce i risultati.

**BM25** (Best Matching 25) è l'algoritmo standard di ricerca per parole chiave. È la base dei motori di ricerca dagli anni '90. La formula:

```
BM25(q, d) = sum over terms t in q:
    IDF(t) * (tf(t,d) * (k1 + 1)) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
```

Dove tf(t,d) è la frequenza del termine t nel documento d, IDF(t) è l'inverse document frequency, |d| è la lunghezza del documento, avgdl è la lunghezza media dei documenti, k1 controlla la saturazione della frequenza dei termini (default 1.2) e b controlla la normalizzazione della lunghezza (default 0.75).

In parole semplici: BM25 assegna un punteggio più alto ai documenti che contengono i termini della query (soprattutto quelli rari), ma con rendimenti decrescenti per i termini ripetuti. Un documento con la parola "revenue" 50 volte non è 50 volte più rilevante di uno che la contiene una volta sola.

### Reciprocal Rank Fusion (RRF)

Hai due liste ordinate: una dalla ricerca vettoriale, una da BM25. Come le combini? La Reciprocal Rank Fusion è l'approccio standard.

```
RRF_score(d) = sum over rankings R:
    1 / (k + rank_R(d))
```

Dove k è una costante (tipicamente 60) che impedisce al risultato in cima di dominare.

Un documento al #1 nella ricerca vettoriale e al #5 in BM25 ottiene: 1/(60+1) + 1/(60+5) = 0.0164 + 0.0154 = 0.0318

Un documento al #3 nella ricerca vettoriale e al #2 in BM25 ottiene: 1/(60+3) + 1/(60+2) = 0.0159 + 0.0161 = 0.0320

La RRF bilancia in modo naturale i due segnali. Un documento che si posiziona in alto in entrambe le liste ottiene il punteggio migliore. Un documento al #1 in una lista ma assente dall'altra ottiene un punteggio moderato. È un metodo robusto perché usa i rank e non i punteggi grezzi, quindi le differenze nelle distribuzioni dei punteggi tra i due sistemi non contano.

### Reranking

Il recupero (vettoriale, per parole chiave o ibrido) è veloce ma impreciso. Usa bi-encoder: la query e ogni documento vengono trasformati in embedding in modo indipendente, poi confrontati. Gli embedding si calcolano una volta sola e si tengono in cache. Questo scala fino a milioni di documenti.

Il reranking usa cross-encoder: la query e un documento candidato vengono dati insieme a un modello che restituisce un punteggio di rilevanza. Il modello vede entrambi i testi contemporaneamente e può cogliere interazioni fini tra i due. Un cross-encoder capisce che "What were Q3 earnings?" è molto rilevante per un chunk che contiene "$47.2M in Q3" anche quando un bi-encoder non ha colto il legame.

Il compromesso: i cross-encoder sono 100-1000 volte più lenti dei bi-encoder perché elaborano la coppia query-documento congiuntamente. Non puoi precalcolare i punteggi del cross-encoder per un milione di documenti. La soluzione: recuperare un insieme di candidati più ampio (top-50 dalla ricerca ibrida), poi fare il rerank con un cross-encoder per ottenere i top-5 finali.

```mermaid
graph LR
    Q["Query"] --> H["Hybrid Search"]
    H --> C50["Top 50 candidates"]
    C50 --> RR["Cross-Encoder Reranker"]
    RR --> C5["Top 5 final results"]
    C5 --> P["Build prompt"]
    P --> LLM["Generate answer"]
```

Modelli di reranking comuni (panorama 2026):
- Cohere Rerank 3.5: API gestita, multilingue, il miglior guadagno di recall su corpus misti
- Voyage rerank-2.5: API gestita, la latenza più bassa tra le opzioni hosted
- Jina-Reranker-v2 Multilingual: open-weight, più di 100 lingue
- bge-reranker-v2-m3: open-weight, solida baseline
- cross-encoder/ms-marco-MiniLM-L-6-v2: open-weight, gira su CPU per i prototipi
- ColBERTv2 / Jina-ColBERT-v2: reranker multi-vettore a late interaction, $O(\text{tokens})$ e non $O(\text{docs})$ al momento dello scoring

### Trasformazione della query

A volte il problema non è il recupero ma la query stessa. "What was that thing about the new policy change?" è una pessima query di ricerca. Non contiene termini specifici. L'embedding è vago. Nessun sistema di recupero può trovare i documenti giusti partendo da questa.

**Riscrittura della query**: riformula la query dell'utente in una query di ricerca migliore. Lo può fare un LLM:

```
User: "What was that thing about the new policy change?"
Rewritten: "Recent policy changes and updates"
```

**HyDE (Hypothetical Document Embeddings)**: invece di cercare con la query, genera una risposta ipotetica, ne calcoli l'embedding e cerchi documenti reali simili.

```
Query: "What is the refund policy for enterprise?"
Hypothetical answer: "Enterprise customers are eligible for a full refund
within 60 days of purchase. Refunds are pro-rated based on the remaining
subscription period and processed within 5-7 business days."
```

Calcola l'embedding della risposta ipotetica e cerca documenti reali simili. L'intuizione: la risposta ipotetica sta più vicina alla risposta reale, nello spazio degli embedding, di quanto lo sia la domanda originale. Domande e risposte hanno strutture linguistiche diverse. Generando una risposta ipotetica colmi il divario tra "spazio delle domande" e "spazio delle risposte" nell'embedding.

HyDE aggiunge una chiamata LLM prima del recupero. Questo aumenta la latenza di 500-2000 ms. Ne vale la pena quando la qualità del recupero sulle query grezze è scarsa.

### Chunking parent-child

Il chunking standard impone un compromesso: chunk piccoli per un recupero preciso, chunk grandi per avere contesto sufficiente. Il chunking parent-child elimina questo compromesso.

Indicizzi chunk piccoli (128 token) per il recupero. Quando un chunk piccolo viene recuperato, restituisci il suo parent (512 token) per il prompt. Il chunk piccolo corrisponde alla query con precisione. Il chunk parent fornisce contesto sufficiente all'LLM per generare una buona risposta.

```mermaid
graph TD
    P["Parent chunk (512 tokens)<br/>Full section about refund policy"]
    C1["Child chunk (128 tokens)<br/>Standard plan: 30-day refund"]
    C2["Child chunk (128 tokens)<br/>Enterprise: 60-day pro-rated"]
    C3["Child chunk (128 tokens)<br/>Processing time: 5-7 days"]
    C4["Child chunk (128 tokens)<br/>How to submit a request"]

    P --> C1
    P --> C2
    P --> C3
    P --> C4

    Q["Query: enterprise refund?"] -.->|"matches child"| C2
    C2 -.->|"return parent"| P
```

La query "enterprise refund?" corrisponde con precisione al chunk child C2. Ma il prompt riceve l'intero chunk parent P, che include il contesto circostante sui tempi di elaborazione e sulla procedura di richiesta.

### Filtraggio per metadati

Prima di eseguire la ricerca vettoriale, filtra il corpus per metadati: data, fonte, categoria, autore, lingua. Questo riduce lo spazio di ricerca ed evita risultati irrilevanti.

"What changed in the security policy last month?" dovrebbe cercare solo nei documenti degli ultimi 30 giorni della categoria sicurezza. Senza filtraggio per metadati cerchi nell'intero corpus e potresti recuperare un documento di sicurezza vecchio di due anni che per caso è semanticamente simile.

I sistemi RAG di produzione memorizzano i metadati insieme a ogni chunk: documento di origine, data di creazione, categoria, autore, versione. I database vettoriali supportano il pre-filtraggio per metadati prima della ricerca per similarità, cosa fondamentale per le prestazioni su larga scala.

### Valutazione

Hai costruito un sistema RAG. Come fai a sapere se funziona? Tre metriche:

**Rilevanza del recupero (Recall@k)**: per un insieme di domande di test con documenti rilevanti noti, quale percentuale dei documenti rilevanti compare nei primi k risultati? Se la risposta a una domanda è nel chunk #47, il chunk #47 compare nei top-5?

**Faithfulness**: la risposta generata è ancorata ai documenti recuperati? Se i chunk recuperati dicono "60-day refund window" e il modello dice "90-day refund window", è un fallimento di faithfulness. Il modello ha avuto un'allucinazione pur avendo il contesto corretto.

**Correttezza della risposta**: la risposta generata corrisponde a quella attesa? È la metrica end-to-end. Combina la qualità del recupero e quella della generazione.

Un semplice controllo di faithfulness: prendi ogni affermazione della risposta generata e verifica che compaia (nella sostanza) nei chunk recuperati. Se la risposta contiene un fatto che non è in nessun chunk recuperato, con ogni probabilità è un'allucinazione.

```mermaid
graph TD
    subgraph "Evaluation Framework"
        Q["Test questions<br/>+ expected answers<br/>+ relevant doc IDs"]
        Q --> Ret["Retrieval evaluation<br/>Recall@k: are right<br/>docs retrieved?"]
        Q --> Faith["Faithfulness evaluation<br/>Is answer grounded<br/>in retrieved docs?"]
        Q --> Correct["Correctness evaluation<br/>Does answer match<br/>expected answer?"]
    end
```

```figure
agentic-rag-loop
```

## Costruiscilo

### Passo 1: implementazione di BM25

```python
import math
from collections import Counter

class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = []
        self.doc_lengths = []
        self.avg_dl = 0
        self.doc_freqs = {}
        self.n_docs = 0

    def index(self, documents):
        self.docs = documents
        self.n_docs = len(documents)
        self.doc_lengths = []
        self.doc_freqs = {}

        for doc in documents:
            words = doc.lower().split()
            self.doc_lengths.append(len(words))
            unique_words = set(words)
            for word in unique_words:
                self.doc_freqs[word] = self.doc_freqs.get(word, 0) + 1

        self.avg_dl = sum(self.doc_lengths) / self.n_docs if self.n_docs else 1

    def score(self, query, doc_idx):
        query_words = query.lower().split()
        doc_words = self.docs[doc_idx].lower().split()
        doc_len = self.doc_lengths[doc_idx]
        word_counts = Counter(doc_words)
        score = 0.0

        for term in query_words:
            if term not in word_counts:
                continue
            tf = word_counts[term]
            df = self.doc_freqs.get(term, 0)
            idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_dl)
            score += idf * numerator / denominator

        return score

    def search(self, query, top_k=10):
        scores = [(i, self.score(query, i)) for i in range(self.n_docs)]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
```

### Passo 2: Reciprocal Rank Fusion

```python
def reciprocal_rank_fusion(ranked_lists, k=60):
    scores = {}
    for ranked_list in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked_list):
            if doc_id not in scores:
                scores[doc_id] = 0.0
            scores[doc_id] += 1.0 / (k + rank + 1)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused
```

### Passo 3: pipeline di ricerca ibrida

```python
def hybrid_search(query, chunks, vector_embeddings, vocab, idf, bm25_index, top_k=5, fusion_k=60):
    query_emb = tfidf_embed(query, vocab, idf)
    vector_results = search(query_emb, vector_embeddings, top_k=top_k * 3)
    bm25_results = bm25_index.search(query, top_k=top_k * 3)
    fused = reciprocal_rank_fusion([vector_results, bm25_results], k=fusion_k)
    return fused[:top_k]
```

### Passo 4: reranker semplice

In produzione useresti un modello cross-encoder. Qui costruiamo un reranker che valuta la rilevanza query-documento usando la sovrapposizione di parole, l'importanza dei termini e il matching di frasi.

```python
def rerank(query, candidates, chunks):
    query_words = set(query.lower().split())
    stop_words = {"the", "a", "an", "is", "are", "was", "were", "what", "how",
                  "why", "when", "where", "do", "does", "for", "of", "in", "to",
                  "and", "or", "on", "at", "by", "it", "its", "this", "that",
                  "with", "from", "be", "has", "have", "had", "not", "but"}
    query_terms = query_words - stop_words

    scored = []
    for doc_id, initial_score in candidates:
        chunk = chunks[doc_id].lower()
        chunk_words = set(chunk.split())

        term_overlap = len(query_terms & chunk_words)

        query_bigrams = set()
        q_list = [w for w in query.lower().split() if w not in stop_words]
        for i in range(len(q_list) - 1):
            query_bigrams.add(q_list[i] + " " + q_list[i + 1])
        bigram_matches = sum(1 for bg in query_bigrams if bg in chunk)

        position_boost = 0
        for term in query_terms:
            pos = chunk.find(term)
            if pos != -1 and pos < len(chunk) // 3:
                position_boost += 0.5

        rerank_score = (
            term_overlap * 1.0
            + bigram_matches * 2.0
            + position_boost
            + initial_score * 5.0
        )
        scored.append((doc_id, rerank_score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored
```

### Passo 5: HyDE (Hypothetical Document Embeddings)

```python
def hyde_generate_hypothesis(query):
    templates = {
        "what": "The answer to '{query}' is as follows: Based on our documentation, {topic} involves specific policies and procedures that define how the process works.",
        "how": "To address '{query}': The process involves several steps. First, you need to initiate the request. Then, the system processes it according to the defined rules.",
        "default": "Regarding '{query}': Our records indicate specific details and policies related to this topic that provide a comprehensive answer."
    }
    query_lower = query.lower()
    if query_lower.startswith("what"):
        template = templates["what"]
    elif query_lower.startswith("how"):
        template = templates["how"]
    else:
        template = templates["default"]

    topic_words = [w for w in query.lower().split()
                   if w not in {"what", "is", "the", "how", "do", "does", "a", "an",
                                "for", "of", "to", "in", "on", "at", "by", "and", "or"}]
    topic = " ".join(topic_words) if topic_words else "this topic"

    return template.format(query=query, topic=topic)


def hyde_search(query, chunks, vector_embeddings, vocab, idf, top_k=5):
    hypothesis = hyde_generate_hypothesis(query)
    hypothesis_emb = tfidf_embed(hypothesis, vocab, idf)
    results = search(hypothesis_emb, vector_embeddings, top_k)
    return results, hypothesis
```

### Passo 6: chunking parent-child

```python
def create_parent_child_chunks(text, parent_size=200, child_size=50):
    words = text.split()
    parents = []
    children = []
    child_to_parent = {}

    parent_idx = 0
    start = 0
    while start < len(words):
        parent_end = min(start + parent_size, len(words))
        parent_text = " ".join(words[start:parent_end])
        parents.append(parent_text)

        child_start = start
        while child_start < parent_end:
            child_end = min(child_start + child_size, parent_end)
            child_text = " ".join(words[child_start:child_end])
            child_idx = len(children)
            children.append(child_text)
            child_to_parent[child_idx] = parent_idx
            child_start += child_size

        parent_idx += 1
        start += parent_size

    return parents, children, child_to_parent
```

### Passo 7: valutazione della faithfulness

```python
def evaluate_faithfulness(answer, retrieved_chunks):
    answer_sentences = [s.strip() for s in answer.split(".") if len(s.strip()) > 10]
    if not answer_sentences:
        return 1.0, []

    grounded = 0
    ungrounded = []
    context = " ".join(retrieved_chunks).lower()

    for sentence in answer_sentences:
        words = set(sentence.lower().split())
        stop_words = {"the", "a", "an", "is", "are", "was", "were", "and", "or",
                      "to", "of", "in", "for", "on", "at", "by", "it", "this", "that"}
        content_words = words - stop_words
        if not content_words:
            grounded += 1
            continue

        matched = sum(1 for w in content_words if w in context)
        ratio = matched / len(content_words) if content_words else 0

        if ratio >= 0.5:
            grounded += 1
        else:
            ungrounded.append(sentence)

    score = grounded / len(answer_sentences) if answer_sentences else 1.0
    return score, ungrounded


def evaluate_retrieval_recall(queries_with_relevant, retrieval_fn, k=5):
    total_recall = 0.0
    results = []

    for query, relevant_indices in queries_with_relevant:
        retrieved = retrieval_fn(query, k)
        retrieved_indices = set(idx for idx, _ in retrieved)
        relevant_set = set(relevant_indices)
        hits = len(retrieved_indices & relevant_set)
        recall = hits / len(relevant_set) if relevant_set else 1.0
        total_recall += recall
        results.append({
            "query": query,
            "recall": recall,
            "hits": hits,
            "total_relevant": len(relevant_set)
        })

    avg_recall = total_recall / len(queries_with_relevant) if queries_with_relevant else 0
    return avg_recall, results
```

## Usalo

Con un vero cross-encoder per il reranking:

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank_with_cross_encoder(query, candidates, chunks, top_k=5):
    pairs = [(query, chunks[doc_id]) for doc_id, _ in candidates]
    scores = reranker.predict(pairs)
    scored = list(zip([doc_id for doc_id, _ in candidates], scores))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]
```

Con il reranker gestito di Cohere:

```python
import cohere

co = cohere.Client()

def rerank_with_cohere(query, candidates, chunks, top_k=5):
    docs = [chunks[doc_id] for doc_id, _ in candidates]
    response = co.rerank(
        model="rerank-english-v3.0",
        query=query,
        documents=docs,
        top_n=top_k
    )
    return [(candidates[r.index][0], r.relevance_score) for r in response.results]
```

Per HyDE con un vero LLM:

```python
import anthropic

client = anthropic.Anthropic()

def hyde_with_llm(query):
    response = client.messages.create(
        model="claude-sonnet-5",
        max_tokens=256,
        messages=[{
            "role": "user",
            "content": f"Write a short paragraph that would be a good answer to this question. Do not say you don't know. Just write what the answer would look like.\n\nQuestion: {query}"
        }]
    )
    return response.content[0].text
```

Per la ricerca ibrida in produzione con Weaviate:

```python
import weaviate

client = weaviate.connect_to_local()

collection = client.collections.get("Documents")
response = collection.query.hybrid(
    query="enterprise refund policy",
    alpha=0.5,
    limit=10
)
```

Il parametro alpha controlla il bilanciamento: 0.0 = solo parole chiave (BM25), 1.0 = solo vettoriale, 0.5 = pesi uguali. La maggior parte dei sistemi di produzione usa un alpha tra 0.3 e 0.7.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-advanced-rag-debugger.md` -- un prompt per diagnosticare e correggere i problemi di qualità del RAG
- `outputs/skill-advanced-rag.md` -- una skill per costruire RAG di livello produzione con ricerca ibrida e reranking

## Esercizi

1. Confronta BM25, ricerca vettoriale e ricerca ibrida sui documenti di esempio. Per ognuna delle 5 query di test, annota quale approccio restituisce il chunk più rilevante in prima posizione. La ricerca ibrida dovrebbe vincere in almeno 3 casi su 5.

2. Implementa un filtro per metadati. Aggiungi un campo "category" a ogni documento (security, billing, api, product). Prima di eseguire la ricerca vettoriale, filtra i chunk lasciando solo la categoria pertinente. Prova con "What encryption is used?" e verifica che cerchi solo nei chunk della categoria security.

3. Costruisci una pipeline HyDE completa usando la semplice funzione generate della Lezione 06. Confronta la qualità del recupero (rilevanza dei top-3) tra la ricerca con la query diretta e quella con HyDE su tutte e 5 le query di test. HyDE dovrebbe migliorare i risultati per le query vaghe.

4. Implementa la strategia di chunking parent-child sui documenti di esempio. Usa child_size=30 e parent_size=100. Cerca con i chunk child ma restituisci i chunk parent nel prompt. Confronta le risposte generate con il chunking standard con chunk_size=50.

5. Crea un dataset di valutazione: 10 domande con chunk di risposta noti. Misura Recall@3, Recall@5 e Recall@10 per (a) sola ricerca vettoriale, (b) solo BM25, (c) ricerca ibrida, (d) ibrida + reranking. Rappresenta i risultati in un grafico e individua dove il reranking aiuta di più.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| BM25 | "Ricerca per parole chiave" | Un algoritmo di ranking probabilistico che assegna ai documenti un punteggio in base alla frequenza dei termini, all'inverse document frequency e alla normalizzazione per lunghezza del documento |
| Hybrid search | "Il meglio dei due mondi" | Eseguire in parallelo la ricerca semantica (vettoriale) e quella per parole chiave (BM25), poi unire i risultati con la rank fusion |
| Reciprocal Rank Fusion | "Unire liste ordinate" | Combinare più liste ordinate sommando 1/(k + rank) per ogni documento su tutte le liste |
| Reranking | "Valutazione in seconda passata" | Usare un modello cross-encoder più costoso per rivalutare un insieme di candidati ottenuto dal recupero iniziale |
| Cross-encoder | "Modello congiunto query-documento" | Un modello che riceve query e documento come un unico input e produce un punteggio di rilevanza; più accurato dei bi-encoder ma troppo lento per cercare nell'intero corpus |
| Bi-encoder | "Modello di embedding indipendente" | Un modello che calcola gli embedding di query e documenti in modo indipendente; veloce perché gli embedding sono precalcolati, ma meno accurato dei cross-encoder |
| HyDE | "Cercare con una risposta finta" | Generare una risposta ipotetica alla query, calcolarne l'embedding e cercare documenti reali simili |
| Parent-child chunking | "Ricerca piccola, contesto grande" | Indicizzare chunk piccoli per un recupero preciso ma restituire il chunk parent più grande per fornire contesto sufficiente |
| Metadata filtering | "Restringi prima di cercare" | Filtrare i documenti per attributi (data, fonte, categoria) prima della ricerca vettoriale per ridurre lo spazio di ricerca |
| Faithfulness | "È rimasto ancorato?" | Se la risposta generata è supportata dai documenti recuperati, invece di essere un'allucinazione basata sui dati di addestramento del modello |

## Letture consigliate

- Robertson & Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond" (2009) -- il riferimento definitivo su BM25, che spiega le basi probabilistiche dietro la formula
- Cormack et al., "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods" (2009) -- il paper originale sulla RRF, che mostra come batta metodi di fusione più complessi
- Gao et al., "Precise Zero-Shot Dense Retrieval without Relevance Labels" (2022) -- il paper su HyDE, che dimostra come gli embedding di documenti ipotetici migliorino il recupero senza alcun dato di addestramento
- Nogueira & Cho, "Passage Re-ranking with BERT" (2019) -- mostrò che il reranking con cross-encoder sopra BM25 migliora in modo significativo la qualità del recupero
- [Khattab et al., "DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines" (2023)](https://arxiv.org/abs/2310.03714) -- tratta la costruzione dei prompt e la scelta dei pesi come un problema di ottimizzazione sulle pipeline di recupero; leggilo per "programmare gli LLM" invece di "fare prompt agli LLM".
- [Edge et al., "From Local to Global: A Graph RAG Approach to Query-Focused Summarization" (Microsoft Research 2024)](https://arxiv.org/abs/2404.16130) -- il paper su GraphRAG: estrazione di entità e relazioni + rilevamento di community con Leiden per il riassunto guidato dalla query; la distinzione tra recupero globale e locale.
- [Asai et al., "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection" (ICLR 2024)](https://arxiv.org/abs/2310.11511) -- RAG che si autovaluta con reflection token; la frontiera agentica oltre il recupera-poi-genera statico.
- [LangChain Query Construction blog](https://blog.langchain.dev/query-construction/) -- come tradurre query in linguaggio naturale in query strutturate su database (Text-to-SQL, Cypher) come passo di pre-recupero.
