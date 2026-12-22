# Modelli di embedding — Approfondimento 2026

> Word2Vec ti dava un vettore per parola. I modelli di embedding moderni ti danno un vettore per passaggio, cross-lingua, con viste sparse, dense e multi-vettore, dimensionate per stare nel tuo indice. Scegli male e il tuo RAG recupera la cosa sbagliata.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 03 (Word2Vec), Phase 5 · 14 (Information Retrieval)
**Time:** ~60 minutes

## Il problema

Il tuo sistema RAG recupera il passaggio sbagliato il 40% delle volte. Il colpevole raramente è il database vettoriale o il prompt. È il modello di embedding.

Scegliere un embedding nel 2026 significa scegliere su cinque assi:

1. **Denso, sparso o multi-vettore.** Un vettore per passaggio, o uno per token, o un sacchetto di parole sparso e pesato.
2. **Copertura linguistica.** I modelli monolingue inglesi vincono ancora nei compiti solo inglesi. I modelli multilingue vincono quando i corpus sono misti.
3. **Lunghezza del contesto.** 512 token contro 8,192 contro 32,768 — e la capacità effettiva reale è spesso il 60-70% del massimo dichiarato.
4. **Budget di dimensione.** 3,072 float a piena precisione = 12 KB per vettore. Con 100M di vettori, lo storage costa $1,300/mese. Il troncamento Matryoshka lo riduce di 4×.
5. **Open o hosted.** Open-weight significa che controlli stack e dati. Hosted significa cedere controllo in cambio dell'ultima versione sempre disponibile.

Questa lezione nomina i compromessi, così puoi scegliere sulla base di evidenze e non di ciò che andava di moda lo scorso trimestre.

## Il concetto

![Embedding densi, sparsi e multi-vettore](../assets/embedding-modes.svg)

**Embedding densi.** Un vettore per passaggio (di solito 384-3,072 dimensioni). La similarità coseno ordina i passaggi per vicinanza semantica. OpenAI `text-embedding-3-large`, BGE-M3 in modalità densa, Voyage-3. Scelta predefinita.

**Embedding sparsi.** Stile SPLADE. Un transformer prevede un peso per ogni token del vocabolario, poi azzera la maggior parte. Il risultato è un vettore sparso di dimensione |vocab|. Cattura la corrispondenza lessicale (come BM25) ma con pesi dei termini appresi. Forte sulle query ricche di parole chiave.

**Multi-vettore (late interaction).** ColBERTv2, Jina-ColBERT. Un vettore per token. Punteggio con MaxSim: per ogni token della query, trova il token del documento più simile e somma i punteggi. Più costoso da memorizzare e valutare, ma vince sulle query lunghe e sui corpus specifici di dominio.

**BGE-M3: tutti e tre insieme.** Un solo modello produce contemporaneamente rappresentazioni dense, sparse e multi-vettore. Ognuna può essere interrogata in modo indipendente; i punteggi si fondono con una somma pesata. Il default del 2026 quando vuoi flessibilità da un solo checkpoint.

**Matryoshka Representation Learning.** Addestrato in modo che le prime N dimensioni del vettore formino un embedding utile di per sé. Tronca un vettore da 1,536 dimensioni a 256 e paghi ~1% di accuratezza per un risparmio di storage di 6×. Supportato da OpenAI text-3, Cohere v4, Voyage-4, Jina v5, Gemini Embedding 2, Nomic v1.5+.

### La classifica MTEB racconta solo una parte della storia

Massive Text Embedding Benchmark — 56 compiti in 8 tipi di compito al lancio (2022), esteso a oltre 100 compiti in MTEB v2. All'inizio del 2026, Gemini Embedding 2 guida il retrieval (67.71 MTEB-R). Cohere embed-v4 guida la categoria generale (65.2 MTEB). BGE-M3 guida i multilingue open-weight (63.0). La classifica è necessaria ma non sufficiente: fai sempre il benchmark sul tuo dominio.

### Il pattern a tre livelli

| Caso d'uso | Pattern |
|----------|---------|
| Primo passaggio veloce | Bi-encoder denso (BGE-M3, text-3-small) |
| Aumento del recall | Sparso (SPLADE, BGE-M3 sparse) + fusione RRF |
| Precisione sui top-50 | Multi-vettore (ColBERTv2) o reranker cross-encoder |

La maggior parte degli stack di produzione usa tutti e tre.

```figure
gx-matryoshka
```

## Costruiscilo

### Passo 1: baseline — embedding densi con Sentence-BERT

```python
from sentence_transformers import SentenceTransformer
import numpy as np

encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")
corpus = [
    "The first iPhone launched in 2007.",
    "Apple released the iPod in 2001.",
    "Android is an operating system from Google.",
]
emb = encoder.encode(corpus, normalize_embeddings=True)

query = "When was the iPhone released?"
q_emb = encoder.encode([query], normalize_embeddings=True)[0]
scores = emb @ q_emb
print(sorted(enumerate(scores), key=lambda x: -x[1]))
```

`normalize_embeddings=True` rende il prodotto scalare uguale alla similarità coseno. Impostalo sempre.

### Passo 2: troncamento Matryoshka

```python
def truncate(vectors, dim):
    out = vectors[:, :dim]
    return out / np.linalg.norm(out, axis=1, keepdims=True)

emb_256 = truncate(emb, 256)
emb_128 = truncate(emb, 128)
```

Rinormalizza dopo il troncamento. Nomic v1.5, OpenAI text-3 e Voyage-4 sono addestrati in modo che questo sia senza perdita per i primi livelli. I modelli non Matryoshka (il Sentence-BERT originale) peggiorano bruscamente quando vengono troncati.

### Passo 3: multifunzionalità di BGE-M3

```python
from FlagEmbedding import BGEM3FlagModel

model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

output = model.encode(
    corpus,
    return_dense=True,
    return_sparse=True,
    return_colbert_vecs=True,
)
# output["dense_vecs"]:    (n_docs, 1024)
# output["lexical_weights"]: list of dict {token_id: weight}
# output["colbert_vecs"]:  list of (n_tokens, 1024) arrays
```

Tre indici, una sola chiamata di inferenza. Fusione dei punteggi:

```python
dense_score = ... # cosine over dense_vecs
sparse_score = model.compute_lexical_matching_score(q_lex, d_lex)
colbert_score = model.colbert_score(q_col, d_col)
final = 0.4 * dense_score + 0.2 * sparse_score + 0.4 * colbert_score
```

Regola i pesi sul tuo dominio.

### Passo 4: valutazione MTEB su un compito personalizzato

```python
from mteb import MTEB

tasks = ["ArguAna", "SciFact", "NFCorpus"]
evaluation = MTEB(tasks=tasks)
results = evaluation.run(encoder, output_folder="./mteb-results")
```

Esegui i modelli candidati su un sottoinsieme *rappresentativo*. Non fidarti solo della posizione in classifica: il tuo dominio conta.

### Passo 5: coseno scritto a mano da zero

Vedi `code/main.py`. Embedding con Averaged Hashing Trick (solo libreria standard). Non competitivi con gli embedding dei transformer, ma mostrano la forma: tokenizza → vettore → normalizza → prodotto scalare.

## Insidie

- **Stesso modello per query e documento.** Alcuni modelli (Voyage, Jina-ColBERT) usano una codifica asimmetrica: query e documento passano per percorsi diversi. Controlla sempre la model card.
- **Prefisso mancante.** I modelli `bge-*` richiedono che `"Represent this sentence for searching relevant passages: "` sia anteposto alle query. Se te ne dimentichi, il recall cala di 3-5 punti.
- **Troncare troppo con Matryoshka.** Da 1,536 a 256 di solito è sicuro. Da 1,536 a 64 no. Valida sul tuo set di valutazione.
- **Troncamento del contesto.** La maggior parte dei modelli tronca in silenzio gli input oltre la loro lunghezza massima. I documenti lunghi richiedono chunking (vedi lezione 23).
- **Ignorare la coda della latenza.** I punteggi MTEB nascondono la latenza p99. Un modello da 600M può battere uno da 335M di 2 punti ma costare 3× di più per query.

## Usalo

Lo stack del 2026:

| Situazione | Scelta |
|-----------|------|
| Solo inglese, veloce, API | `text-embedding-3-large` o `voyage-3-large` |
| Open-weight, inglese | `BAAI/bge-large-en-v1.5` |
| Open-weight, multilingue | `BAAI/bge-m3` o `Qwen3-Embedding-8B` |
| Contesto lungo (32k+) | Voyage-3-large, Cohere embed-v4, Qwen3-Embedding-8B |
| Deploy solo CPU | Nomic Embed v2 (137M parametri, MoE) |
| Storage limitato | Matryoshka troncato + quantizzazione int8 |
| Query ricche di parole chiave | Aggiungi SPLADE sparso, fusione RRF con il denso |

Pattern del 2026: parti da BGE-M3 o text-3-large, valuta sul tuo dominio con MTEB, cambia se un modello specifico di dominio vince di oltre 3 punti.

## Mettilo in produzione

Salva come `outputs/skill-embedding-picker.md`:

```markdown
---
name: embedding-picker
description: Pick embedding model, dimension, and retrieval mode for a given corpus and deployment.
version: 1.0.0
phase: 5
lesson: 22
tags: [nlp, embeddings, retrieval]
---

Given a corpus (size, languages, domain, avg length), deployment target (cloud / edge / on-prem), latency budget, and storage budget, output:

1. Model. Named checkpoint or API. One-sentence reason.
2. Dimension. Full / Matryoshka-truncated / int8-quantized. Reason tied to storage budget.
3. Mode. Dense / sparse / multi-vector / hybrid. Reason.
4. Query prefix / template if required by the model card.
5. Evaluation plan. MTEB tasks relevant to domain + held-out domain eval with nDCG@10.

Refuse recommendations that truncate Matryoshka to <64 dims without domain validation. Refuse ColBERTv2 for corpora under 10k passages (overhead not justified). Flag long-document corpora (>8k tokens) routed to models with 512-token windows.
```

## Esercizi

1. **Facile.** Codifica 100 frasi con `bge-small-en-v1.5` a dimensione piena (384), poi con Matryoshka a 128. Misura il calo di MRR su 10 query.
2. **Medio.** Confronta BGE-M3 denso, sparso e colbert su 500 passaggi del tuo dominio. Quale vince su recall@10? La fusione RRF batte il miglior modo singolo?
3. **Difficile.** Esegui MTEB su tre modelli candidati sui tuoi due compiti di dominio principali. Riporta il punteggio MTEB, la latenza p99 su un batch di 100 query e il $/1M di query. Scegli quello Pareto-ottimale.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Embedding denso | Il vettore | Un vettore di dimensione fissa per testo. Similarità coseno per l'ordinamento. |
| Embedding sparso | BM25 appreso | Un peso per token del vocabolario; per lo più zeri; addestrato end-to-end. |
| Multi-vettore | Stile ColBERT | Un vettore per token; punteggio MaxSim; indice più grande, recall migliore. |
| Matryoshka | Il trucco della bambola russa | Le prime N dimensioni sono già di per sé un embedding più piccolo valido. |
| MTEB | Il benchmark | Massive Text Embedding Benchmark — 56 compiti al lancio, oltre 100 nella v2. |
| BEIR | Il benchmark di retrieval | 18 compiti di retrieval zero-shot; spesso citato per la robustezza cross-dominio. |
| Codifica asimmetrica | Percorso query ≠ documento | Il modello usa proiezioni diverse per query e documenti. |

## Letture consigliate

- [Reimers, Gurevych (2019). Sentence-BERT](https://arxiv.org/abs/1908.10084) — il paper sul bi-encoder.
- [Muennighoff et al. (2022). MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316) — il paper della classifica.
- [Chen et al. (2024). BGE-M3: Multi-lingual, Multi-functionality, Multi-granularity](https://arxiv.org/abs/2402.03216) — il modello unificato a tre modalità.
- [Kusupati et al. (2022). Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) — l'obiettivo di addestramento a scala di dimensioni.
- [Santhanam et al. (2022). ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction](https://arxiv.org/abs/2112.01488) — la late interaction in produzione.
- [MTEB leaderboard on Hugging Face](https://huggingface.co/spaces/mteb/leaderboard) — classifiche in tempo reale.
