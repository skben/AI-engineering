# Embeddings & Vector Representations

> Il testo è discreto. La matematica è continua. Ogni volta che chiedi a un LLM di trovare documenti "simili", di confrontare significati o di cercare oltre le parole chiave, ti affidi a un ponte tra questi due mondi. Quel ponte è un embedding. Se non capisci gli embedding, non capisci l'AI moderna. La usi e basta.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 11, Lesson 01 (Prompt Engineering)
**Time:** ~75 minutes
**Related:** Phase 5 · 22 (Embedding Models Deep Dive) covers dense vs sparse vs multi-vector, Matryoshka truncation, and per-axis model selection. This lesson focuses on the production pipeline (vector DBs, HNSW, similarity math). Read Phase 5 · 22 before picking a model.

## Obiettivi di apprendimento

- Generare embedding di testo con provider API e modelli open-source e calcolare la similarità coseno tra di essi
- Spiegare perché gli embedding risolvono il problema del vocabulary mismatch, che la ricerca per parole chiave non sa gestire
- Costruire un indice di ricerca semantica che recupera i documenti per significato e non per corrispondenza esatta delle parole chiave
- Valutare la qualità degli embedding con benchmark di retrieval (precision@k, recall) e scegliere il modello di embedding giusto per il tuo task

## Il problema

Hai 10.000 ticket di supporto. Un cliente scrive "my payment didn't go through." Devi trovare ticket passati simili. La ricerca per parole chiave trova i ticket che contengono "payment" e "didn't go through." Non trova "transaction failed," "charge was declined" e "billing error." Questi ticket descrivono esattamente lo stesso problema con parole completamente diverse.

Questo è il problema del vocabulary mismatch. Il linguaggio umano ha decine di modi per dire la stessa cosa. La ricerca per parole chiave tratta ogni parola come un simbolo indipendente, privo di significato. Non può sapere che "declined" e "didn't go through" si riferiscono allo stesso concetto.

Ti serve una rappresentazione del testo in cui a determinare la somiglianza sia il significato, non l'ortografia. Ti serve un modo per mettere "my payment didn't go through" e "transaction was declined" vicini in uno spazio matematico, e per allontanare "my payment arrived on time" anche se condivide la parola "payment."

Quella rappresentazione è un embedding.

## Il concetto

### Cos'è un embedding?

Un embedding è un vettore denso di numeri in virgola mobile che rappresenta il significato del testo. La parola "denso" conta -- ogni dimensione porta informazione, a differenza delle rappresentazioni sparse (bag-of-words, TF-IDF) in cui la maggior parte delle dimensioni è zero.

"The cat sat on the mat" diventa qualcosa come `[0.023, -0.041, 0.087, ..., 0.012]` -- una lista di 768-3072 numeri, a seconda del modello. Questi numeri codificano il significato. Non li ispezioni mai direttamente. Li confronti.

### La svolta di Word2Vec

Nel 2013, Tomas Mikolov e colleghi di Google pubblicarono Word2Vec. L'intuizione di fondo: addestra una rete neurale a predire una parola dai suoi vicini (o i vicini da una parola), e i pesi dello strato nascosto diventano rappresentazioni vettoriali significative.

Il risultato famoso:

```
king - man + woman = queen
```

L'aritmetica vettoriale sugli embedding di parole cattura le relazioni semantiche. La direzione da "man" a "woman" è più o meno la stessa da "king" a "queen." Fu il momento in cui il campo capì che la geometria poteva codificare il significato.

Word2Vec produceva vettori a 300 dimensioni. Ogni parola riceveva un solo vettore, indipendentemente dal contesto. "Bank" in "river bank" e in "bank account" aveva lo stesso embedding. Questo limite ha guidato il decennio successivo di ricerca.

### Dalle parole alle frasi

Gli embedding di parole rappresentano singoli token. I sistemi in produzione devono fare l'embedding di frasi, paragrafi o interi documenti. Sono emersi quattro approcci:

**Media**: calcola la media di tutti i vettori delle parole della frase. Economico, con perdita di informazione, ma sorprendentemente decente per testi brevi. Perde del tutto l'ordine delle parole -- "dog bites man" e "man bites dog" ottengono embedding identici.

**Token CLS**: i modelli transformer (BERT, 2018) producono l'embedding di uno speciale token [CLS] che rappresenta l'intero input. Meglio della media, ma il token [CLS] era stato addestrato per la predizione della frase successiva, non per la similarità.

**Contrastive learning**: addestra il modello esplicitamente ad avvicinare le coppie simili e ad allontanare quelle dissimili. Sentence-BERT (Reimers & Gurevych, 2019) ha usato questo approccio ed è diventato la base dei moderni modelli di embedding. Date "How do I reset my password?" e "I need to change my password," il modello impara che devono avere vettori quasi identici.

**Embedding instruction-tuned**: l'approccio più recente. Modelli come E5 e GTE accettano un prefisso di task ("search_query:", "search_document:") che dice al modello che tipo di embedding produrre. Così un solo modello può servire più task.

```mermaid
graph LR
    subgraph "2013: Word2Vec"
        W1["king"] --> V1["[0.2, -0.1, ...]"]
        W2["queen"] --> V2["[0.3, -0.2, ...]"]
    end

    subgraph "2019: Sentence-BERT"
        S1["How do I reset my password?"] --> E1["[0.04, 0.12, ...]"]
        S2["I need to change my password"] --> E2["[0.05, 0.11, ...]"]
    end

    subgraph "2024: Instruction-Tuned"
        I1["search_query: password reset"] --> T1["[0.08, 0.09, ...]"]
        I2["search_document: To reset your password, click..."] --> T2["[0.07, 0.10, ...]"]
    end
```

### Modelli di embedding moderni

Il mercato si è assestato su una manciata di opzioni di livello produttivo (punteggi MTEB a inizio 2026, MTEB v2):

| Model | Provider | Dimensions | MTEB | Context | Cost / 1M tokens |
|-------|----------|-----------|------|---------|------------------|
| Gemini Embedding 2 | Google | 3072 (Matryoshka) | 67.7 (retrieval) | 8192 | $0.15 |
| embed-v4 | Cohere | 1024 (Matryoshka) | 65.2 | 128K | $0.12 |
| voyage-4 | Voyage AI | 1024/2048 (Matryoshka) | 66.8 | 32K | $0.12 |
| text-embedding-3-large | OpenAI | 3072 (Matryoshka) | 64.6 | 8192 | $0.13 |
| text-embedding-3-small | OpenAI | 1536 (Matryoshka) | 62.3 | 8192 | $0.02 |
| BGE-M3 | BAAI | 1024 (dense+sparse+ColBERT) | 63.0 multilingual | 8192 | Open-weight |
| Qwen3-Embedding | Alibaba | 4096 (Matryoshka) | 66.9 | 32K | Open-weight |
| Nomic-embed-v2 | Nomic | 768 (Matryoshka) | 63.1 | 8192 | Open-weight |

MTEB (Massive Text Embedding Benchmark) v2 copre oltre 100 task tra retrieval, classificazione, clustering, reranking e summarization. Più alto è meglio. Nel 2026 i modelli open-weight (Qwen3-Embedding, BGE-M3) eguagliano o battono i modelli chiusi ospitati sulla maggior parte degli assi. Gemini Embedding 2 guida nel retrieval puro; Voyage e Cohere guidano in domini specifici (finanza, diritto, codice). Fai sempre un benchmark sulle tue query prima di impegnarti.

### Metriche di similarità

Dati due vettori di embedding, ci sono tre modi per misurare quanto siano simili:

**Similarità coseno**: il coseno dell'angolo tra due vettori. Va da -1 (opposti) a 1 (stessa direzione). Ignora la magnitudine -- una frase di 10 parole e un documento di 500 parole possono ottenere 1.0 se puntano nella stessa direzione. È il default per il 90% dei casi d'uso.

```math
\mathop{\mathrm{cosine\_sim}}(a, b) = \frac{\mathop{\mathrm{dot}}(a, b)}{\lVert a \rVert \cdot \lVert b \rVert}
```

**Prodotto scalare**: il prodotto interno grezzo di due vettori. Identico alla similarità coseno quando i vettori sono normalizzati (lunghezza unitaria). Più veloce da calcolare. Gli embedding di OpenAI sono normalizzati, quindi prodotto scalare e coseno danno lo stesso ranking.

```math
\mathop{\mathrm{dot}}(a, b) = \sum_i a_i b_i
```

**Distanza euclidea (L2)**: distanza in linea retta nello spazio vettoriale. Più piccola = più simile. Sensibile alle differenze di magnitudine. Usala quando conta la posizione assoluta nello spazio, non solo la direzione.

```math
\mathop{\mathrm{L2}}(a, b) = \sqrt{\sum_i (a_i - b_i)^2}
```

Quando usare quale:

| Metric | Use when | Avoid when |
|--------|----------|------------|
| Cosine similarity | Confronto di testi di lunghezza diversa; la maggior parte dei task di retrieval | La magnitudine porta informazione |
| Dot product | Gli embedding sono già normalizzati; massima velocità | I vettori hanno magnitudini variabili |
| Euclidean distance | Clustering; problemi spaziali di nearest-neighbor | Confronto di documenti di lunghezza molto diversa |

### Database vettoriali e HNSW

Una ricerca di similarità brute-force confronta la query con ogni vettore memorizzato. Con 1 milione di vettori da 1536 dimensioni sono 1.5 miliardi di operazioni di moltiplicazione-somma per query. Troppo lento.

I database vettoriali risolvono il problema con algoritmi di Approximate Nearest Neighbor (ANN). L'algoritmo dominante è HNSW (Hierarchical Navigable Small World):

1. Costruisci un grafo multilivello di vettori
2. I livelli alti sono radi -- connessioni a lungo raggio tra cluster distanti
3. I livelli bassi sono densi -- connessioni fini tra vettori vicini
4. La ricerca parte dal livello più alto e scende in modo greedy per affinare
5. Restituisce i top-k approssimati in tempo $O(\log n)$ invece di $O(n)$

HNSW scambia una piccola perdita di accuratezza (tipicamente 95-99% di recall) con enormi guadagni di velocità. A 10 milioni di vettori il brute force richiede secondi. HNSW richiede millisecondi.

```mermaid
graph TD
    subgraph "HNSW Layers"
        L2["Layer 2 (sparse)"] -->|"long jumps"| L1["Layer 1 (medium)"]
        L1 -->|"shorter jumps"| L0["Layer 0 (dense, all vectors)"]
    end

    Q["Query vector"] -->|"enter at top"| L2
    L0 -->|"nearest neighbors"| R["Top-k results"]
```

Opzioni in produzione:

| Database | Type | Best for | Max scale |
|----------|------|----------|-----------|
| Pinecone | SaaS gestito | Produzione senza operations | Miliardi |
| Weaviate | Open source | Self-hosted, ricerca ibrida | 100M+ |
| Qdrant | Open source | Alte prestazioni, filtraggio | 100M+ |
| ChromaDB | Embedded | Prototipazione, sviluppo locale | 1M |
| pgvector | Estensione Postgres | Se usi già Postgres | 10M |
| FAISS | Libreria | In-process, ricerca | 1B+ |

### Strategie di chunking

I documenti sono troppo lunghi per essere trasformati in un singolo vettore. Un PDF di 50 pagine copre decine di argomenti -- il suo embedding diventa una media di tutto, simile a nulla di specifico. Dividi i documenti in chunk e fai l'embedding di ciascuno.

**Chunking a dimensione fissa**: dividi ogni N token con M token di sovrapposizione. Semplice e prevedibile. Funziona bene quando i documenti non hanno una struttura chiara. Un chunk da 512 token con 50 token di sovrapposizione: il chunk 1 è formato dai token 0-511, il chunk 2 dai token 462-973.

**Chunking per frasi**: dividi ai confini delle frasi, raggruppando frasi fino al limite di token. Ogni chunk è almeno una frase completa. Meglio della dimensione fissa perché non tagli mai un pensiero a metà.

**Chunking ricorsivo**: prova prima a dividere al confine più grande (intestazioni di sezione). Se è ancora troppo grande, prova i confini dei paragrafi. Poi i confini delle frasi. Poi i limiti di caratteri. È il `RecursiveCharacterTextSplitter` di LangChain e funziona bene per corpus di formato misto.

**Chunking semantico**: fai l'embedding di ogni frase, poi raggruppa le frasi consecutive i cui embedding sono simili. Quando la similarità tra embedding scende sotto una soglia, inizia un nuovo chunk. Costoso (richiede l'embedding di ogni frase singolarmente), ma produce i chunk più coerenti.

| Strategy | Complexity | Quality | Best for |
|----------|-----------|---------|----------|
| Fixed-size | Bassa | Decente | Testo non strutturato, log |
| Sentence-based | Bassa | Buona | Articoli, email |
| Recursive | Media | Buona | Markdown, HTML, documenti misti |
| Semantic | Alta | Migliore | Qualità di retrieval critica |

Il punto ideale per la maggior parte dei sistemi: chunk da 256-512 token con 50 token di sovrapposizione.

### Bi-encoder contro cross-encoder

Un bi-encoder fa l'embedding di query e documenti in modo indipendente, poi confronta i vettori. Veloce -- fai l'embedding della query una sola volta e la confronti con gli embedding dei documenti già calcolati. È ciò che usi per il retrieval.

Un cross-encoder prende query e documento come un unico input e produce un punteggio di rilevanza. Lento -- elabora ogni coppia query-documento attraverso l'intero modello. Ma molto più accurato, perché può applicare l'attenzione simultaneamente sui token di query e documento.

Il pattern in produzione: il bi-encoder recupera i primi 100 candidati, il cross-encoder li riordina fino ai primi 10. È la pipeline retrieve-then-rerank.

```mermaid
graph LR
    Q["Query"] --> BE["Bi-Encoder: embed query"]
    BE --> VS["Vector search: top 100"]
    VS --> CE["Cross-Encoder: rerank"]
    CE --> R["Top 10 results"]
```

Modelli di reranking: Cohere Rerank 3.5 ($2 per 1000 query), BGE-reranker-v2 (gratuito, open source), Jina Reranker v2 (gratuito, open source).

### Embedding Matryoshka

Gli embedding tradizionali sono tutto o niente. Un vettore da 1536 dimensioni usa 1536 float. Non puoi troncarlo a 256 dimensioni senza riaddestrare.

Matryoshka Representation Learning (Kusupati et al., 2022) risolve il problema. Il modello è addestrato in modo che le prime N dimensioni catturino le informazioni più importanti, come una matrioska russa. Troncare un embedding Matryoshka da 1536 dimensioni a 256 perde un po' di accuratezza ma resta funzionale.

text-embedding-3-small e text-embedding-3-large di OpenAI supportano il troncamento Matryoshka tramite il parametro `dimensions`. Richiedere 256 dimensioni invece di 1536 riduce lo storage di 6 volte con una perdita di accuratezza di circa il 3-5% sui benchmark MTEB.

### Quantizzazione binaria

Un embedding da 1536 dimensioni memorizzato come float32 usa 6.144 byte. Moltiplica per 10 milioni di documenti: 61 GB solo per i vettori.

La quantizzazione binaria converte ogni float in un singolo bit: i valori positivi diventano 1, quelli negativi 0. Lo storage scende da 6.144 byte a 192 byte -- una riduzione di 32 volte. La similarità si calcola con la distanza di Hamming (conta i bit diversi), che le CPU eseguono in una singola istruzione.

Il costo in accuratezza è circa il 5-10% di recall nel retrieval. Il pattern comune: quantizzazione binaria per la ricerca di primo passaggio su milioni di vettori, poi nuovo scoring dei primi 1000 con vettori a precisione piena. Si ottiene il 95%+ dell'accuratezza a precisione piena con 32 volte meno memoria.

```figure
cosine-similarity
```

## Costruiscilo

Costruiamo da zero un motore di ricerca semantica. Nessun database vettoriale. Nessuna API di embedding esterna. Python puro, con numpy per la matematica.

### Passo 1: chunking del testo

```python
def chunk_text(text, chunk_size=200, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def chunk_by_sentences(text, max_chunk_tokens=200):
    sentences = text.replace("\n", " ").split(".")
    sentences = [s.strip() + "." for s in sentences if s.strip()]
    chunks = []
    current_chunk = []
    current_length = 0
    for sentence in sentences:
        sentence_length = len(sentence.split())
        if current_length + sentence_length > max_chunk_tokens and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_length = 0
        current_chunk.append(sentence)
        current_length += sentence_length
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks
```

### Passo 2: costruire gli embedding da zero

Implementiamo un semplice embedding denso con TF-IDF e normalizzazione L2. Non è un embedding neurale, ma rispetta lo stesso contratto: testo in ingresso, vettore di dimensione fissa in uscita, testi simili producono vettori simili.

```python
import math
import numpy as np
from collections import Counter

class SimpleEmbedder:
    def __init__(self):
        self.vocab = []
        self.idf = []
        self.word_to_idx = {}

    def fit(self, documents):
        vocab_set = set()
        for doc in documents:
            vocab_set.update(doc.lower().split())
        self.vocab = sorted(vocab_set)
        self.word_to_idx = {w: i for i, w in enumerate(self.vocab)}
        n = len(documents)
        self.idf = np.zeros(len(self.vocab))
        for i, word in enumerate(self.vocab):
            doc_count = sum(1 for doc in documents if word in doc.lower().split())
            self.idf[i] = math.log((n + 1) / (doc_count + 1)) + 1

    def embed(self, text):
        words = text.lower().split()
        count = Counter(words)
        total = len(words) if words else 1
        vec = np.zeros(len(self.vocab))
        for word, freq in count.items():
            if word in self.word_to_idx:
                tf = freq / total
                vec[self.word_to_idx[word]] = tf * self.idf[self.word_to_idx[word]]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec
```

### Passo 3: funzioni di similarità

```python
def cosine_similarity(a, b):
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def dot_product(a, b):
    return float(np.dot(a, b))


def euclidean_distance(a, b):
    return float(np.linalg.norm(a - b))
```

### Passo 4: indice vettoriale con ricerca brute-force

```python
class VectorIndex:
    def __init__(self):
        self.vectors = []
        self.texts = []
        self.metadata = []

    def add(self, vector, text, meta=None):
        self.vectors.append(vector)
        self.texts.append(text)
        self.metadata.append(meta or {})

    def search(self, query_vector, top_k=5, metric="cosine"):
        scores = []
        for i, vec in enumerate(self.vectors):
            if metric == "cosine":
                score = cosine_similarity(query_vector, vec)
            elif metric == "dot":
                score = dot_product(query_vector, vec)
            elif metric == "euclidean":
                score = -euclidean_distance(query_vector, vec)
            else:
                raise ValueError(f"Unknown metric: {metric}")
            scores.append((i, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in scores[:top_k]:
            results.append({
                "text": self.texts[idx],
                "score": score,
                "metadata": self.metadata[idx],
                "index": idx
            })
        return results

    def size(self):
        return len(self.vectors)
```

### Passo 5: il motore di ricerca semantica

```python
class SemanticSearchEngine:
    def __init__(self, chunk_size=200, overlap=50):
        self.embedder = SimpleEmbedder()
        self.index = VectorIndex()
        self.chunk_size = chunk_size
        self.overlap = overlap

    def index_documents(self, documents, source_names=None):
        all_chunks = []
        all_sources = []
        for i, doc in enumerate(documents):
            chunks = chunk_text(doc, self.chunk_size, self.overlap)
            all_chunks.extend(chunks)
            name = source_names[i] if source_names else f"doc_{i}"
            all_sources.extend([name] * len(chunks))
        self.embedder.fit(all_chunks)
        for chunk, source in zip(all_chunks, all_sources):
            vec = self.embedder.embed(chunk)
            self.index.add(vec, chunk, {"source": source})
        return len(all_chunks)

    def search(self, query, top_k=5, metric="cosine"):
        query_vec = self.embedder.embed(query)
        return self.index.search(query_vec, top_k, metric)

    def search_with_scores(self, query, top_k=5):
        results = self.search(query, top_k)
        return [
            {
                "text": r["text"][:200],
                "source": r["metadata"].get("source", "unknown"),
                "score": round(r["score"], 4)
            }
            for r in results
        ]
```

### Passo 6: confrontare le metriche di similarità

```python
def compare_metrics(engine, query, top_k=3):
    results = {}
    for metric in ["cosine", "dot", "euclidean"]:
        hits = engine.search(query, top_k=top_k, metric=metric)
        results[metric] = [
            {"score": round(h["score"], 4), "preview": h["text"][:80]}
            for h in hits
        ]
    return results
```

## Usalo

Con un'API di embedding di livello produttivo l'architettura resta identica. Cambia solo l'embedder:

```python
from openai import OpenAI

client = OpenAI()

def openai_embed(texts, model="text-embedding-3-small", dimensions=None):
    kwargs = {"model": model, "input": texts}
    if dimensions:
        kwargs["dimensions"] = dimensions
    response = client.embeddings.create(**kwargs)
    return [item.embedding for item in response.data]
```

Troncamento Matryoshka con OpenAI -- stesso modello, meno dimensioni, meno storage:

```python
full = openai_embed(["semantic search query"], dimensions=1536)
compact = openai_embed(["semantic search query"], dimensions=256)
```

Il vettore da 256 dimensioni usa 6 volte meno storage. Per 10 milioni di documenti sono 10 GB contro 61 GB. La perdita di accuratezza è di circa il 3-5% sui benchmark standard.

Per il reranking con Cohere:

```python
import cohere

co = cohere.ClientV2()

results = co.rerank(
    model="rerank-v3.5",
    query="What is the refund policy?",
    documents=["Full refund within 30 days...", "No refunds after 90 days..."],
    top_n=3
)
```

Per embedding locali senza dipendenze da API:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
embeddings = model.encode(["semantic search query", "another document"])
```

La classe VectorIndex che abbiamo costruito funziona con tutti questi. Cambia la funzione di embedding, mantieni la logica di ricerca.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-embedding-advisor.md` -- un prompt per scegliere modelli e strategie di embedding per casi d'uso specifici
- `outputs/skill-embedding-patterns.md` -- una skill che insegna agli agent a usare gli embedding in modo efficace in produzione

## Esercizi

1. **Confronto tra metriche**: esegui le stesse 5 query sui documenti di esempio usando similarità coseno, prodotto scalare e distanza euclidea. Registra i primi 3 risultati per ciascuna. Per quali query le metriche non concordano? Perché?

2. **Esperimento sulla dimensione dei chunk**: indicizza i documenti di esempio con chunk di 50, 100, 200 e 500 parole. Per ciascuno, esegui 5 query e registra il punteggio di similarità del primo risultato. Traccia la relazione tra dimensione dei chunk e qualità del retrieval. Trova il punto in cui i chunk più grandi iniziano a peggiorare le cose.

3. **Simulazione Matryoshka**: costruisci un SimpleEmbedder che produca vettori a 500 dimensioni. Troncali a 50, 100, 200 e 500 dimensioni. Misura come degrada la recall del retrieval a ogni troncamento. Simula il comportamento Matryoshka senza bisogno del vero trucco di addestramento.

4. **Quantizzazione binaria**: prendi gli embedding del motore di ricerca, convertili in binari (1 se positivo, 0 se negativo) e implementa una ricerca con distanza di Hamming. Confronta i primi 10 risultati con la similarità coseno a precisione piena. Misura la percentuale di sovrapposizione.

5. **Chunking per frasi**: sostituisci il chunking a dimensione fissa con `chunk_by_sentences`. Esegui le stesse query e confronta i punteggi di retrieval. Rispettare i confini delle frasi migliora i risultati?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Embedding | "Text to numbers" | Un vettore denso in cui la vicinanza geometrica codifica la similarità semantica |
| Word2Vec | "The OG embedding" | Modello del 2013 che imparava vettori di parole predicendo le parole di contesto; ha dimostrato che l'aritmetica vettoriale codifica il significato |
| Cosine similarity | "How similar are two vectors" | Coseno dell'angolo tra i vettori; 1 = stessa direzione, 0 = ortogonali, -1 = opposti |
| HNSW | "Fast vector search" | Hierarchical Navigable Small World graph -- struttura multilivello che permette ricerca approssimata dei vicini più prossimi in $O(\log n)$ |
| Bi-encoder | "Embed separately, compare fast" | Codifica query e documento in modo indipendente in vettori; permette il precalcolo e un retrieval veloce |
| Cross-encoder | "Slow but accurate reranker" | Elabora la coppia query-documento congiuntamente attraverso l'intero modello; maggiore accuratezza, nessun precalcolo |
| Matryoshka embeddings | "Truncatable vectors" | Embedding addestrati in modo che le prime N dimensioni catturino le informazioni più importanti, permettendo uno storage di dimensione variabile |
| Binary quantization | "1-bit embeddings" | Conversione di vettori float in binari (solo il bit di segno) per una riduzione dello storage di 32 volte con ricerca a distanza di Hamming |
| Chunking | "Split docs for embedding" | Suddividere i documenti in segmenti di 256-512 token, in modo che ciascuno possa essere incorporato e recuperato indipendentemente |
| Vector database | "Search engine for embeddings" | Archivio dati ottimizzato per memorizzare vettori ed eseguire ricerche approssimate dei vicini più prossimi su larga scala |
| Contrastive learning | "Train by comparison" | Approccio di addestramento che avvicina gli embedding delle coppie simili e allontana quelli delle coppie dissimili |
| MTEB | "The embedding benchmark" | Massive Text Embedding Benchmark -- 56 dataset su 8 task; lo standard per confrontare i modelli di embedding |

## Letture consigliate

- Mikolov et al., "Efficient Estimation of Word Representations in Vector Space" (2013) -- il paper su Word2Vec che ha dato il via alla rivoluzione degli embedding con l'analogia king-queen
- Reimers & Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks" (2019) -- come addestrare bi-encoder per la similarità a livello di frase, base dei moderni modelli di embedding
- Kusupati et al., "Matryoshka Representation Learning" (2022) -- la tecnica alla base degli embedding a dimensione variabile che OpenAI ha adottato per text-embedding-3
- Malkov & Yashunin, "Efficient and Robust Approximate Nearest Neighbor using Hierarchical Navigable Small World Graphs" (2018) -- il paper su HNSW, l'algoritmo alla base della maggior parte della ricerca vettoriale in produzione
- OpenAI Embeddings Guide (platform.openai.com/docs/guides/embeddings) -- riferimento pratico per i modelli text-embedding-3, compresa la riduzione di dimensioni Matryoshka
- MTEB Leaderboard (huggingface.co/spaces/mteb/leaderboard) -- benchmark live che confronta tutti i modelli di embedding su task e lingue
- [Muennighoff et al., "MTEB: Massive Text Embedding Benchmark" (EACL 2023)](https://arxiv.org/abs/2210.07316) -- il benchmark che definisce 8 categorie di task (classificazione, clustering, classificazione di coppie, reranking, retrieval, STS, summarization, bitext mining) riportate dalla leaderboard; da leggere prima di fidarsi di un singolo punteggio MTEB.
- [Sentence Transformers documentation](https://www.sbert.net/) -- riferimento canonico su bi-encoder contro cross-encoder, strategie di pooling e la pipeline RAG ingest-split-embed-store che questa lezione implementa.
