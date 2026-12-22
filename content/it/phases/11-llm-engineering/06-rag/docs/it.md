# RAG (Retrieval-Augmented Generation)

> Il tuo LLM sa tutto fino alla data di cutoff del suo addestramento. Non sa nulla dei documenti della tua azienda, della tua codebase o degli appunti della riunione della settimana scorsa. Il RAG risolve il problema recuperando i documenti rilevanti e inserendoli nel prompt. È il pattern più diffuso nell'AI in produzione. Se costruisci una sola cosa di questo corso, costruisci una pipeline RAG.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 10 (LLMs from Scratch), Phase 11 Lessons 01-05
**Time:** ~90 minutes
**Related:** Phase 5 · 23 (Chunking Strategies for RAG) for the six chunking algorithms and when each wins. Phase 5 · 22 (Embedding Models Deep Dive) for picking the embedder. Phase 11 · 07 (Advanced RAG) for hybrid search, reranking, and query transformation.

## Obiettivi di apprendimento

- Costruire una pipeline RAG completa: caricamento dei documenti, chunking, embedding, archiviazione vettoriale, retrieval e generazione
- Implementare la ricerca semantica con un database vettoriale (ChromaDB, FAISS o Pinecone) con un'indicizzazione corretta
- Spiegare perché il RAG è preferito al fine-tuning per le applicazioni basate sulla conoscenza (costo, freschezza, attribuzione)
- Valutare la qualità del RAG con metriche di retrieval (precision, recall) e metriche di generazione (faithfulness, relevance)

## Il problema

Costruisci un chatbot per la tua azienda. Un cliente chiede "What's the refund policy for enterprise plans?" L'LLM risponde con una risposta generica sulle tipiche politiche di rimborso dei SaaS. La politica vera, sepolta in una wiki interna di 200 pagine, dice che i clienti enterprise hanno una finestra di 60 giorni con rimborsi in proporzione. L'LLM non ha mai visto questo documento. Non può sapere ciò su cui non è stato addestrato.

Il fine-tuning è una soluzione. Prendi l'LLM, lo addestri sui tuoi documenti interni e fai il deploy del modello aggiornato. Funziona, ma ha problemi seri. Il fine-tuning costa migliaia di dollari di calcolo. Il modello diventa obsoleto nel momento in cui un documento cambia. Non hai modo di sapere da quale fonte abbia attinto il modello. E se il mese prossimo l'azienda acquisisce un'altra linea di prodotto, devi rifare il fine-tuning.

Il RAG è l'altra soluzione. Lasci il modello intatto. Quando arriva una domanda, cerchi nel tuo archivio di documenti i passaggi rilevanti, li incolli nel prompt prima della domanda e lasci che il modello risponda usando quei passaggi come contesto. L'archivio di documenti si aggiorna in pochi minuti. Puoi vedere esattamente quali documenti sono stati recuperati. Il modello stesso non cambia mai. Per questo il RAG è il pattern dominante in produzione: costa meno, è più fresco, è più verificabile e funziona con qualsiasi LLM.

## Il concetto

### Il pattern RAG

L'intero pattern sta in quattro passaggi:

```mermaid
graph LR
    Q["User Query"] --> R["Retrieve"]
    R --> A["Augment Prompt"]
    A --> G["Generate"]
    G --> Ans["Answer"]

    subgraph "Retrieve"
        R --> Embed["Embed query"]
        Embed --> Search["Search vector store"]
        Search --> TopK["Return top-k chunks"]
    end

    subgraph "Augment"
        TopK --> Format["Format chunks into prompt"]
        Format --> Combine["Combine with user question"]
    end

    subgraph "Generate"
        Combine --> LLM["LLM generates answer"]
        LLM --> Cite["Answer grounded in retrieved docs"]
    end
```

Query -> Retrieve -> Augment prompt -> Generate. Ogni sistema RAG segue questo pattern. Le differenze tra i sistemi RAG in produzione stanno nei dettagli di ogni passaggio: come fai il chunking, come fai l'embedding, come cerchi e come costruisci il prompt.

### Perché il RAG batte il fine-tuning

| Concern | Fine-tuning | RAG |
|---------|------------|-----|
| Costo | $1,000-$100,000+ per ogni esecuzione di addestramento | $0.01-$0.10 per query (embedding + LLM) |
| Freschezza | Obsoleto finché non viene riaddestrato | Aggiornato in pochi minuti reindicizzando i documenti |
| Verificabilità | Impossibile risalire dalla risposta alla fonte | Può mostrare i passaggi esatti recuperati |
| Allucinazione | Allucina comunque liberamente | Ancorato ai documenti recuperati |
| Privacy dei dati | I dati di addestramento sono incorporati nei pesi | I documenti restano nel tuo archivio vettoriale |

Il fine-tuning cambia i pesi del modello in modo permanente. Il RAG cambia temporaneamente il contesto del modello. Per la maggior parte delle applicazioni, un contesto temporaneo è ciò che vuoi.

L'unico caso in cui il fine-tuning vince: quando vuoi che il modello adotti uno stile, un tono o uno schema di ragionamento specifico che non si ottiene con il solo prompting. Per il recupero di conoscenza fattuale, il RAG vince sempre.

### Modelli di embedding

Un modello di embedding converte il testo in un vettore denso. Testi simili producono vettori vicini in questo spazio ad alta dimensionalità. "How do I reset my password?" e "I need to change my password" producono vettori quasi identici pur condividendo poche parole. "The cat sat on the mat" produce un vettore molto diverso.

Modelli di embedding comuni (panorama 2026 — vedi Phase 5 · 22 per l'analisi completa):

| Model | Dimensions | Provider | Notes |
|-------|-----------|----------|-------|
| text-embedding-3-small | 1536 (Matryoshka) | OpenAI | Miglior rapporto prezzo/prestazioni per la maggior parte dei casi d'uso |
| text-embedding-3-large | 3072 (Matryoshka) | OpenAI | Accuratezza maggiore, troncabile a 256/512/1024 |
| Gemini Embedding 2 | 3072 (Matryoshka) | Google | Il migliore nel retrieval MTEB; contesto da 8K |
| voyage-4 | 1024/2048 (Matryoshka) | Voyage AI | Varianti di dominio (codice, finanza, diritto) |
| Cohere embed-v4 | 1024 (Matryoshka) | Cohere | Multilingue solido, contesto da 128K |
| BGE-M3 | 1024 (dense + sparse + ColBERT) | BAAI (open-weight) | Tre viste da un solo modello |
| Qwen3-Embedding | 4096 (Matryoshka) | Alibaba (open-weight) | Miglior punteggio di retrieval tra gli open-weight |
| all-MiniLM-L6-v2 | 384 | Open-weight (Sentence Transformers) | Baseline per i prototipi |

Per questa lezione costruiamo un nostro semplice embedding con TF-IDF. Non perché i sistemi in produzione usino TF-IDF, ma perché rende il concetto concreto: entra il testo, esce un vettore, testi simili producono vettori simili.

### Similarità vettoriale

Dati due vettori, come misuri la similarità? Tre opzioni:

**Similarità coseno**: il coseno dell'angolo tra due vettori. Va da -1 (opposti) a 1 (identici). Ignora la magnitudine, conta solo la direzione. È il default per il RAG.

```math
\mathop{\mathrm{cosine\_sim}}(a, b) = \frac{\mathop{\mathrm{dot}}(a, b)}{\lVert a \rVert \cdot \lVert b \rVert}
```

**Prodotto scalare**: il prodotto interno grezzo. I vettori più grandi ottengono punteggi più alti. Utile quando la magnitudine porta informazione (i documenti più lunghi potrebbero essere più rilevanti).

```math
\mathop{\mathrm{dot}}(a, b) = \sum_i a_i b_i
```

**Distanza L2 (euclidea)**: distanza in linea retta nello spazio vettoriale. Distanza minore = più simile. Sensibile alle differenze di magnitudine.

```math
\mathop{\mathrm{L2}}(a, b) = \sqrt{\sum_i (a_i - b_i)^2}
```

La similarità coseno è lo standard. Gestisce bene documenti di lunghezza diversa perché normalizza per la magnitudine. Quando qualcuno dice "vector search," quasi sempre intende la similarità coseno.

### Strategie di chunking

I documenti sono troppo lunghi per essere trasformati in un singolo vettore. Un PDF di 50 pagine può produrre un embedding pessimo perché contiene decine di argomenti. Invece, dividi i documenti in chunk e fai l'embedding di ogni chunk separatamente.

**Chunking a dimensione fissa**: dividi ogni N token. Semplice e prevedibile. Un chunk da 512 token con 50 token di sovrapposizione significa che il chunk 1 è formato dai token 0-511, il chunk 2 dai token 462-973, e così via. La sovrapposizione evita di spezzare una frase in un punto sfortunato.

**Chunking semantico**: dividi ai confini naturali. Paragrafi, sezioni o intestazioni markdown. Ogni chunk è un'unità coerente di significato. Più complesso da implementare, ma produce un retrieval migliore.

**Chunking ricorsivo**: prova a dividere prima al confine più grande (intestazioni di sezione). Se una sezione è ancora troppo grande, dividi ai confini dei paragrafi. Se un paragrafo è ancora troppo grande, dividi ai confini delle frasi. È l'approccio del RecursiveCharacterTextSplitter di LangChain e funziona bene nella pratica.

La dimensione dei chunk conta più di quanto si pensi:

- Troppo piccoli (64-128 token): ogni chunk non ha contesto. "It increased 15% last quarter" non significa nulla se non sai a cosa si riferisce "it".
- Troppo grandi (2048+ token): ogni chunk copre più argomenti, diluendo la rilevanza. Quando cerchi dati sui ricavi, ottieni un chunk che parla al 10% di ricavi e al 90% di organico.
- Punto ideale (256-512 token): abbastanza contesto da essere autosufficiente, abbastanza mirato da essere rilevante.

La maggior parte dei sistemi RAG in produzione usa chunk da 256-512 token con 50 token di sovrapposizione. Le linee guida RAG di Anthropic raccomandano questo intervallo.

### Database vettoriali

Una volta ottenuti gli embedding, ti serve un posto dove memorizzarli e cercarli. Opzioni:

| Database | Type | Best for |
|----------|------|----------|
| FAISS | Libreria (in-process) | Prototipi, dataset da piccoli a medi |
| Chroma | DB leggero | Sviluppo locale, piccoli deploy |
| Pinecone | Servizio gestito | Produzione senza onere operativo |
| Weaviate | DB open source | Produzione self-hosted |
| pgvector | Estensione Postgres | Se usi già Postgres |
| Qdrant | DB open source | Self-hosted ad alte prestazioni |

Per questa lezione costruiamo un semplice archivio vettoriale in memoria. Memorizza i vettori in una lista ed esegue una ricerca brute-force per similarità coseno. Equivale a FAISS con un indice flat. Scala fino a forse 100.000 vettori prima di diventare lento. I sistemi in produzione usano algoritmi approximate nearest neighbor (ANN) come HNSW per cercare tra milioni di vettori in millisecondi.

### La pipeline completa

```mermaid
graph TD
    subgraph "Indexing (offline)"
        D["Documents"] --> C["Chunk"]
        C --> E["Embed each chunk"]
        E --> S["Store vectors + text"]
    end

    subgraph "Querying (online)"
        Q["User query"] --> QE["Embed query"]
        QE --> VS["Vector search (top-k)"]
        VS --> P["Build prompt with chunks"]
        P --> LLM["LLM generates answer"]
    end

    S -.->|"same vector space"| VS
```

La fase di indicizzazione viene eseguita una volta per documento (o quando i documenti vengono aggiornati). La fase di interrogazione viene eseguita a ogni richiesta dell'utente. In produzione, l'indicizzazione può elaborare milioni di documenti nell'arco di ore. L'interrogazione deve rispondere in meno di un secondo.

### Numeri reali

La maggior parte dei sistemi RAG in produzione usa questi parametri:

- **k = da 5 a 10** chunk recuperati per query
- **Dimensione dei chunk = da 256 a 512 token** con 50 token di sovrapposizione
- **Budget di contesto**: 2.500-5.000 token di contenuto recuperato per query
- **Prompt totale**: ~8.000-16.000 token (system prompt + chunk recuperati + cronologia della conversazione + query dell'utente)
- **Dimensione dell'embedding**: 384-3072 a seconda del modello
- **Throughput di indicizzazione**: 100-1.000 documenti al secondo con embedding via API
- **Latenza della query**: 50-200ms per il retrieval, 500-3000ms per la generazione

```figure
rag-chunking
```

## Costruiscilo

### Passo 1: chunking dei documenti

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
```

### Passo 2: embedding TF-IDF

Costruiamo una semplice funzione di embedding. TF-IDF (Term Frequency-Inverse Document Frequency) non è un embedding neurale, ma converte il testo in vettori in modo da catturare l'importanza delle parole. Le parole frequenti in un documento ottengono un TF più alto. Le parole rare nel corpus ottengono un IDF più alto. Il prodotto dà un vettore in cui le parole importanti e distintive hanno valori alti.

```python
import math
from collections import Counter

def build_vocabulary(documents):
    vocab = set()
    for doc in documents:
        vocab.update(doc.lower().split())
    return sorted(vocab)

def compute_tf(text, vocab):
    words = text.lower().split()
    count = Counter(words)
    total = len(words)
    return [count.get(word, 0) / total for word in vocab]

def compute_idf(documents, vocab):
    n = len(documents)
    idf = []
    for word in vocab:
        doc_count = sum(1 for doc in documents if word in doc.lower().split())
        idf.append(math.log((n + 1) / (doc_count + 1)) + 1)
    return idf

def tfidf_embed(text, vocab, idf):
    tf = compute_tf(text, vocab)
    return [t * i for t, i in zip(tf, idf)]
```

### Passo 3: ricerca per similarità coseno

```python
def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def search(query_embedding, stored_embeddings, top_k=5):
    scores = []
    for i, emb in enumerate(stored_embeddings):
        sim = cosine_similarity(query_embedding, emb)
        scores.append((i, sim))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]
```

### Passo 4: costruzione del prompt

Qui avviene la parte "augmented" del RAG. Prendi i chunk recuperati, li formatti in un prompt e chiedi all'LLM di rispondere in base al contesto fornito.

```python
def build_rag_prompt(query, retrieved_chunks):
    context = "\n\n---\n\n".join(
        f"[Source {i+1}]\n{chunk}"
        for i, chunk in enumerate(retrieved_chunks)
    )
    return f"""Answer the question based ONLY on the following context.
If the context doesn't contain enough information, say "I don't have enough information to answer that."

Context:
{context}

Question: {query}

Answer:"""
```

### Passo 5: la pipeline RAG completa

```python
class RAGPipeline:
    def __init__(self):
        self.chunks = []
        self.embeddings = []
        self.vocab = []
        self.idf = []

    def index(self, documents):
        all_chunks = []
        for doc in documents:
            all_chunks.extend(chunk_text(doc))
        self.chunks = all_chunks
        self.vocab = build_vocabulary(all_chunks)
        self.idf = compute_idf(all_chunks, self.vocab)
        self.embeddings = [
            tfidf_embed(chunk, self.vocab, self.idf)
            for chunk in all_chunks
        ]

    def query(self, question, top_k=5):
        query_emb = tfidf_embed(question, self.vocab, self.idf)
        results = search(query_emb, self.embeddings, top_k)
        retrieved = [(self.chunks[i], score) for i, score in results]
        prompt = build_rag_prompt(
            question, [chunk for chunk, _ in retrieved]
        )
        return prompt, retrieved
```

### Passo 6: generazione (simulata)

In produzione, qui chiami l'API dell'LLM. Per questa lezione simuliamo la generazione estraendo la frase più rilevante dal contesto recuperato.

```python
def simple_generate(prompt, retrieved_chunks):
    query_words = set(prompt.lower().split("question:")[-1].split())
    best_sentence = ""
    best_score = 0
    for chunk in retrieved_chunks:
        for sentence in chunk.split("."):
            sentence = sentence.strip()
            if not sentence:
                continue
            words = set(sentence.lower().split())
            overlap = len(query_words & words)
            if overlap > best_score:
                best_score = overlap
                best_sentence = sentence
    return best_sentence if best_sentence else "I don't have enough information."
```

## Usalo

Con un vero modello di embedding e un vero LLM, il codice cambia pochissimo:

```python
from openai import OpenAI

client = OpenAI()

def embed(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

def generate(prompt):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response.choices[0].message.content
```

Oppure con Anthropic:

```python
import anthropic

client = anthropic.Anthropic()

def generate(prompt):
    response = client.messages.create(
        model="claude-sonnet-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text
```

La pipeline è la stessa. Cambi la funzione di embedding. Cambi la funzione di generazione. La logica di retrieval, il chunking, la costruzione del prompt -- tutto identico, qualunque modello usi.

Per l'archiviazione vettoriale su larga scala, sostituisci la ricerca brute-force con un vero database vettoriale:

```python
import chromadb

client = chromadb.Client()
collection = client.create_collection("my_docs")

collection.add(
    documents=chunks,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

results = collection.query(
    query_texts=["What is the refund policy?"],
    n_results=5
)
```

Chroma gestisce internamente l'embedding (per default usa all-MiniLM-L6-v2) e memorizza i vettori in un database locale. Stesso pattern, impianto diverso.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-rag-architect.md` -- un prompt per progettare sistemi RAG per casi d'uso specifici
- `outputs/skill-rag-pipeline.md` -- una skill che insegna agli agent a costruire e fare il debug di pipeline RAG

## Esercizi

1. Sostituisci gli embedding TF-IDF con un semplice approccio bag-of-words (binario: 1 se la parola è presente, 0 altrimenti). Confronta la qualità del retrieval sui documenti di esempio. Il TF-IDF dovrebbe fare meglio perché dà più peso alle parole rare.

2. Sperimenta con la dimensione dei chunk: prova 50, 100, 200 e 500 parole sullo stesso insieme di documenti. Per ogni dimensione, esegui le stesse 5 query e conta quante restituiscono un chunk rilevante nei primi 3. Trova il punto ideale in cui la qualità del retrieval raggiunge il massimo.

3. Aggiungi metadati a ogni chunk (nome del documento sorgente, posizione del chunk). Modifica il template del prompt per includere l'attribuzione della fonte, in modo che l'LLM citi le proprie fonti.

4. Implementa una semplice valutazione: date 10 coppie domanda-risposta, passa ogni domanda nella pipeline RAG e misura quale percentuale dei chunk recuperati contiene la risposta. È la recall del retrieval a k.

5. Costruisci una pipeline RAG consapevole della conversazione: mantieni la cronologia degli ultimi 3 scambi e includila nel prompt insieme ai chunk recuperati. Testa con domande di follow-up come "What about enterprise?" dopo aver chiesto dei prezzi.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| RAG | "AI that reads your docs" | Recuperare i documenti rilevanti, incollarli nel prompt e generare una risposta ancorata a quei documenti |
| Embedding | "Convert text to numbers" | Una rappresentazione vettoriale densa del testo in cui significati simili producono vettori simili |
| Vector database | "Search engine for AI" | Un archivio dati ottimizzato per memorizzare vettori e trovare i vicini più prossimi per similarità |
| Chunking | "Split docs into pieces" | Suddividere i documenti in segmenti più piccoli (tipicamente 256-512 token) in modo che ciascuno possa essere incorporato e recuperato indipendentemente |
| Cosine similarity | "How similar are two vectors" | Il coseno dell'angolo tra due vettori; 1 = stessa direzione, 0 = ortogonali, -1 = opposti |
| Top-k retrieval | "Get the k best matches" | Restituire dall'archivio vettoriale i k chunk più simili alla query |
| Context window | "How much text the LLM can see" | Il numero massimo di token che l'LLM può elaborare in una singola richiesta; i chunk recuperati devono starci dentro |
| Augmented generation | "Answer using given context" | Generare una risposta usando i documenti recuperati come contesto, anziché affidarsi solo alla conoscenza appresa in addestramento |
| TF-IDF | "Word importance scoring" | Term Frequency per Inverse Document Frequency; pesa le parole in base a quanto sono distintive all'interno di un corpus |
| Indexing | "Preparing docs for search" | Il processo offline di chunking, embedding e archiviazione dei documenti per poterli cercare al momento della query |

## Letture consigliate

- Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (2020) -- il paper originale sul RAG di Facebook AI Research che ha formalizzato il pattern retrieve-then-generate
- Anthropic's RAG documentation (docs.anthropic.com) -- linee guida pratiche su dimensione dei chunk, costruzione del prompt e valutazione
- Pinecone Learning Center, "What is RAG?" -- spiegazioni visive chiare della pipeline RAG con considerazioni sulla produzione
- Sentence-BERT: Reimers & Gurevych (2019) -- il paper alla base dei modelli di embedding all-MiniLM, che mostra come addestrare bi-encoder per la similarità semantica
- [Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering" (EMNLP 2020)](https://arxiv.org/abs/2004.04906) -- il paper su DPR che ha dimostrato che il retrieval denso con bi-encoder batte BM25 nel QA open-domain e ha fissato il modello per i moderni retriever RAG.
- [LlamaIndex High-Level Concepts](https://docs.llamaindex.ai/en/stable/getting_started/concepts.html) -- i concetti principali da conoscere per costruire pipeline RAG: data loader, node parser, indici, retriever, response synthesizer.
- [LangChain RAG tutorial](https://python.langchain.com/docs/tutorials/rag/) -- l'orchestratore di impostazione opposta; la vista a catena di runnable dello stesso pattern retrieve-then-generate.
