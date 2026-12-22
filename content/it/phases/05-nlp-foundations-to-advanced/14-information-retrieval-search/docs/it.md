# Information retrieval e ricerca

> BM25 è preciso ma fragile. Il recupero denso getta una rete ampia ma perde le parole chiave. L'ibrido è la scelta predefinita nel 2026. Tutto il resto è messa a punto.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 02 (BoW + TF-IDF), Phase 5 · 04 (GloVe, FastText, Subword)
**Time:** ~75 minutes

## Il problema

L'utente scrive "what happens if someone lies to get money" e si aspetta di trovare la norma che copre davvero quel caso: "Section 420 IPC". Una ricerca per parole chiave la manca del tutto (nessun vocabolario in comune). Una ricerca semantica la manca se gli embedding non sono stati addestrati su testi giuridici. Una ricerca reale deve gestire entrambi i casi.

L'IR (information retrieval) è la pipeline sotto ogni sistema RAG, ogni barra di ricerca, ogni ricerca approssimata nei siti di documentazione. L'architettura che nel 2026 funziona in produzione non è un metodo unico. È una catena di metodi complementari, ciascuno dei quali cattura i fallimenti del precedente.

Questa lezione costruisce ogni pezzo e dice quali fallimenti cattura ciascuno.

## Il concetto

![Recupero ibrido: BM25 + denso + RRF + rerank con cross-encoder](../assets/retrieval.svg)

Quattro livelli. Scegli quelli che ti servono.

1. **Recupero sparso (BM25).** Veloce, preciso sulle corrispondenze esatte, pessimo sulla semantica. Gira su un indice invertito. Meno di 10ms per query su milioni di documenti. Ti fa trovare correttamente riferimenti normativi, codici prodotto, messaggi di errore, entità nominate.
2. **Recupero denso.** Codifichi query e documenti in vettori. Ricerca dei vicini più prossimi. Coglie parafrasi e similarità semantica. Manca le corrispondenze esatte di parole chiave che differiscono anche di un solo carattere. 50-200ms per query con FAISS o un database vettoriale.
3. **Fusione.** Unisci le liste ordinate del recupero sparso e di quello denso. La Reciprocal Rank Fusion (RRF) è la scelta predefinita più semplice, perché ignora gli score grezzi (che stanno su scale diverse) e usa solo le posizioni in classifica. La fusione pesata è un'opzione quando sai che nel tuo dominio un segnale domina.
4. **Rerank con cross-encoder.** Prendi i primi 30 risultati della fusione. Esegui un cross-encoder (query e documento insieme, con uno score per ogni coppia). Tieni i primi 5. I cross-encoder sono più lenti per coppia rispetto ai bi-encoder, ma molto più accurati. Ammortizzi il costo eseguendoli solo sui primi 30.

Il recupero a tre vie (BM25 + denso + sparso appreso come SPLADE) supera quello a due vie nei benchmark del 2026, ma richiede infrastruttura per gli indici sparsi appresi. Per la maggior parte dei team, il recupero a due vie più il rerank con cross-encoder è il punto di equilibrio ideale.

```figure
gx-hybrid-retrieval
```

## Costruiscilo

### Passo 1: BM25 da zero

```python
import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        if not corpus:
            raise ValueError("corpus must not be empty")
        self.corpus = [tokenize(d) for d in corpus]
        self.k1 = k1
        self.b = b
        self.n_docs = len(self.corpus)
        self.avg_dl = sum(len(d) for d in self.corpus) / self.n_docs
        self.df = Counter()
        for doc in self.corpus:
            for term in set(doc):
                self.df[term] += 1

    def idf(self, term):
        n = self.df.get(term, 0)
        return math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5))

    def score(self, query, doc_idx):
        q_tokens = tokenize(query)
        doc = self.corpus[doc_idx]
        dl = len(doc)
        freq = Counter(doc)
        score = 0.0
        for term in q_tokens:
            f = freq.get(term, 0)
            if f == 0:
                continue
            numerator = f * (self.k1 + 1)
            denominator = f + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
            score += self.idf(term) * numerator / denominator
        return score

    def rank(self, query, top_k=10):
        scored = [(self.score(query, i), i) for i in range(self.n_docs)]
        scored.sort(reverse=True)
        return scored[:top_k]
```

Due parametri da conoscere. `k1=1.5` controlla la saturazione della frequenza dei termini: un valore più alto dà più peso alla ripetizione dei termini. `b=0.75` controlla la normalizzazione per lunghezza: 0 ignora la lunghezza del documento, 1 normalizza completamente. I valori predefiniti sono le raccomandazioni di Robertson nel paper originale e raramente vanno ritoccati.

### Passo 2: recupero denso con un bi-encoder

```python
from sentence_transformers import SentenceTransformer
import numpy as np


def build_dense_index(corpus, model_id="sentence-transformers/all-MiniLM-L6-v2"):
    encoder = SentenceTransformer(model_id)
    embeddings = encoder.encode(corpus, normalize_embeddings=True)
    return encoder, embeddings


def dense_search(encoder, embeddings, query, top_k=10):
    q_emb = encoder.encode([query], normalize_embeddings=True)
    sims = (embeddings @ q_emb.T).flatten()
    order = np.argsort(-sims)[:top_k]
    return [(float(sims[i]), int(i)) for i in order]
```

Normalizza gli embedding con la norma L2, così il prodotto scalare coincide con il coseno. `all-MiniLM-L6-v2` ha 384 dimensioni, è veloce e abbastanza forte per la maggior parte del recupero in inglese. Per lavori multilingue usa `paraphrase-multilingual-MiniLM-L12-v2`. Per la massima accuratezza, `bge-large-en-v1.5` o `e5-large-v2`.

### Passo 3: Reciprocal Rank Fusion

```python
def reciprocal_rank_fusion(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, (_, doc_idx) in enumerate(ranking):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(score, doc_idx) for doc_idx, score in fused]
```

La costante `k=60` viene dal paper originale di RRF. Un `k` più alto appiattisce il contributo delle differenze di posizione; un `k` più basso fa dominare le prime posizioni. 60 è il valore predefinito pubblicato e raramente va ritoccato.

### Passo 4: ricerca ibrida + rerank

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def hybrid_search(query, bm25, encoder, dense_embeddings, corpus, top_k=5, pool_size=30, reranker=reranker):
    sparse_ranking = bm25.rank(query, top_k=pool_size)
    dense_ranking = dense_search(encoder, dense_embeddings, query, top_k=pool_size)
    fused = reciprocal_rank_fusion([sparse_ranking, dense_ranking])[:pool_size]

    pairs = [(query, corpus[doc_idx]) for _, doc_idx in fused]
    scores = reranker.predict(pairs)
    reranked = sorted(zip(scores, [doc_idx for _, doc_idx in fused]), reverse=True)
    return reranked[:top_k]
```

Tre fasi composte. BM25 trova le corrispondenze lessicali. Il recupero denso trova quelle semantiche. RRF unisce le due classifiche senza bisogno di calibrare gli score. Il cross-encoder ricalcola lo score dei primi 30 usando insieme le coppie query-documento, e così coglie una rilevanza fine che il bi-encoder aveva perso. Tieni i primi 5.

### Passo 5: valutazione

| Metrica | Significato |
|--------|---------|
| Recall@k | Tra le query per cui il documento corretto esiste, quanto spesso compare tra i primi k? |
| MRR (Mean Reciprocal Rank) | Media di 1/posizione del primo documento rilevante. |
| nDCG@k | Tiene conto di gradi diversi di rilevanza, non solo di rilevante/non rilevante. |

Per RAG in particolare, la **Recall@k** del retriever è il numero più importante. Il tuo reader non può rispondere se il passaggio giusto non è nell'insieme recuperato.

Consiglio per il debug: per le query che falliscono, confronta le classifiche sparsa e densa. Se una trova il documento giusto e l'altra no, hai un disallineamento di vocabolario (soluzione: aggiungi la metà mancante) o un'ambiguità semantica (soluzione: embedding migliori o un reranker).

## Usalo

Lo stack del 2026:

| Scala | Stack |
|-------|-------|
| 1k-100k documenti | BM25 in memoria + embedding `all-MiniLM-L6-v2` + RRF. Nessun database separato. |
| 100k-10M documenti | FAISS o pgvector per il denso + Elasticsearch / OpenSearch per BM25. In parallelo. |
| 10M+ documenti | Qdrant / Weaviate / Vespa / Milvus con supporto ibrido. Rerank con cross-encoder sui primi 30. |
| Frontiera della massima qualità | Tre vie (BM25 + denso + SPLADE) + reranking late-interaction con ColBERT |

Qualunque cosa tu scelga, metti a budget la valutazione. Misura la recall del recupero prima di misurare l'accuratezza end-to-end del RAG. Un reader non può rimediare a ciò che il retriever ha perso.

### Le lezioni imparate a caro prezzo dal RAG in produzione nel 2026

- **L'80% dei fallimenti di RAG dipende da ingestione e chunking, non dal modello.** I team passano settimane a cambiare LLM e a ritoccare i prompt, mentre il recupero restituisce silenziosamente il contesto sbagliato una query su tre. Sistema prima il chunking.
- **La strategia di chunking conta più della dimensione dei chunk.** Le suddivisioni a dimensione fissa spezzano tabelle, codice e intestazioni annidate. La suddivisione consapevole delle frasi è la scelta predefinita; il chunking semantico o basato su LLM ripaga per la documentazione tecnica e i manuali di prodotto.
- **Schema parent-doc.** Recuperi piccoli chunk "figli" per la precisione. Quando compaiono più figli della stessa sezione genitore, sostituiscili con il blocco genitore per preservare il contesto. Questo migliora in modo costante la qualità delle risposte, senza riaddestrare nulla.
- **k_rerank=3 di solito è ottimale.** Ogni chunk in più oltre quel valore aggiunge costo in token e latenza di generazione senza migliorare la qualità delle risposte. Se per te k=8 è ancora meglio di k=3, il reranker sta rendendo meno del dovuto.
- **HyDE / espansione della query.** Generi una risposta ipotetica a partire dalla query, ne calcoli l'embedding e recuperi con quello. Colma il divario di formulazione tra domande brevi e documenti lunghi. Un guadagno di precisione gratuito, senza addestramento.
- **Budget di contesto sotto gli 8K token.** Se arrivi spesso a quel limite, la soglia del reranker è troppo permissiva.
- **Versiona tutto.** Prompt, regole di chunking, modello di embedding, reranker. Qualsiasi deriva rompe silenziosamente la qualità delle risposte. Dei controlli in CI su faithfulness, context precision e tasso di domande senza risposta bloccano le regressioni prima che le vedano gli utenti.
- **Il recupero a tre vie (BM25 + denso + sparso appreso come SPLADE) supera quello a due vie** nei benchmark del 2026, specialmente per query che mescolano nomi propri e semantica. Adottalo quando l'infrastruttura supporta gli indici SPLADE.

Secondo le misurazioni dell'industria nel 2026, una buona progettazione del recupero riduce le allucinazioni del 70-90%. La maggior parte dei guadagni di prestazioni del RAG viene da un recupero migliore, non dal fine-tuning del modello.

## Mettilo in produzione

Salva come `outputs/skill-retrieval-picker.md`:

```markdown
---
name: retrieval-picker
description: Pick a retrieval stack for a given corpus and query pattern.
version: 1.0.0
phase: 5
lesson: 14
tags: [nlp, retrieval, rag, search]
---

Given requirements (corpus size, query pattern, latency budget, quality bar, infra constraints), output:

1. Stack. BM25 only, dense only, hybrid (BM25 + dense + RRF), hybrid + cross-encoder rerank, or three-way (BM25 + dense + learned-sparse).
2. Dense encoder. Name the specific model. Match to language(s), domain, and context length.
3. Reranker. Name the specific cross-encoder model if used. Flag that rerank adds 30-100ms latency on top-30.
4. Evaluation plan. Recall@10 is the primary retriever metric. MRR for multi-answer. Baseline first, incremental improvements measured against it.

Refuse to recommend dense-only for corpora with named entities, error codes, or product SKUs unless the user has evidence dense handles exact matches. Refuse to skip reranking for high-stakes retrieval (legal, medical) where the final top-5 decides the user's answer.
```

## Esercizi

1. **Facile.** Implementa la `hybrid_search` vista sopra su un corpus di 500 documenti. Prova 20 query. Confronta la recall a 5 tra solo BM25, solo denso e ibrido.
2. **Medio.** Aggiungi il calcolo dell'MRR. Per ogni query di test con un documento corretto noto, trova la posizione del documento corretto nelle classifiche BM25, densa e ibrida. Riporta l'MRR di ciascuna.
3. **Difficile.** Fai il fine-tuning di un encoder denso sul tuo dominio usando MultipleNegativesRankingLoss (Sentence Transformers). Costruisci un insieme di addestramento con 500 coppie query-documento. Confronta la recall prima e dopo il fine-tuning.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| BM25 | Ricerca per parole chiave | Okapi BM25. Assegna uno score ai documenti in base a frequenza dei termini, IDF e lunghezza. |
| Recupero denso | Ricerca vettoriale | Codificare query e documento in vettori e trovare i vicini più prossimi. |
| Bi-encoder | Modello di embedding | Codifica query e documento in modo indipendente. Veloce al momento della query. |
| Cross-encoder | Modello di reranking | Codifica query e documento insieme. Lento ma accurato. |
| RRF | Fusione delle classifiche | Combina due classifiche sommando `1/(k + rank)`. |
| Recall@k | Metrica di recupero | Frazione di query per cui un documento rilevante è tra i primi k. |

## Letture consigliate

- [Robertson and Zaragoza (2009). The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) — la trattazione di riferimento su BM25.
- [Karpukhin et al. (2020). Dense Passage Retrieval for Open-Domain QA](https://arxiv.org/abs/2004.04906) — DPR, il bi-encoder canonico.
- [Formal et al. (2021). SPLADE: Sparse Lexical and Expansion Model](https://arxiv.org/abs/2107.05720) — il retriever sparso appreso che colma il divario con il denso.
- [Cormack, Clarke, Büttcher (2009). Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) — il paper di RRF.
- [Khattab and Zaharia (2020). ColBERT: Efficient and Effective Passage Search](https://arxiv.org/abs/2004.12832) — il recupero late-interaction.
