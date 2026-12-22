# Strategie di chunking per RAG

> La configurazione del chunking influenza la qualità del retrieval quanto la scelta del modello di embedding (Vectara NAACL 2025). Sbaglia il chunking e nessun reranking ti salverà.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 5 · 14 (Information Retrieval), Phase 5 · 22 (Embedding Models)
**Time:** ~60 minutes

## Il problema

Metti un contratto di 50 pagine in un sistema RAG. L'utente chiede: "What is the termination clause?" Il retriever restituisce la copertina. Perché? Perché il modello è stato addestrato su chunk da 512 token e la clausola di risoluzione si trova 20 pagine più avanti, spezzata da un'interruzione di pagina, senza parole chiave locali che la leghino alla query.

La soluzione non è "compra un modello di embedding migliore." La soluzione è il chunking. Quanto grande? Overlap? Dove tagliare? Con quale contesto circostante?

I benchmark di febbraio 2026 mostrano risultati sorprendenti:

- Studio Vectara 2026: il chunking ricorsivo a 512 token ha battuto il chunking semantico 69% → 54% di accuratezza.
- SPLADE + Mistral-8B su Natural Questions: l'overlap non ha dato alcun beneficio misurabile.
- Context cliff: la qualità della risposta cala bruscamente intorno ai 2,500 token di contesto.

La risposta "ovvia" (chunking semantico, 20% di overlap, 1000 token) è spesso sbagliata. Questa lezione costruisce l'intuizione per sei strategie e ti dice quando scegliere quale.

## Il concetto

![Sei strategie di chunking visualizzate su uno stesso passaggio](../assets/chunking.svg)

**Chunking fisso.** Taglia ogni N caratteri o token. La baseline più semplice. Spezza a metà frase. Buona compressione, coerenza scarsa.

**Ricorsivo.** `RecursiveCharacterTextSplitter` di LangChain. Prova prima a tagliare su `\n\n`, poi su `\n`, poi su `.`, poi sullo spazio. Ripiega in modo pulito. Il default del 2026.

**Semantico.** Calcola l'embedding di ogni frase. Calcola la similarità coseno tra frasi adiacenti. Taglia dove la similarità scende sotto una soglia. Preserva la coerenza tematica. Più lento; a volte produce frammenti minuscoli da 40 token che danneggiano il retrieval.

**A frasi.** Taglia sui confini di frase. Una frase per chunk o una finestra di N frasi. Eguaglia il chunking semantico fino a ~5k token a una frazione del costo.

**Parent-document.** Memorizza piccoli chunk figli per il retrieval *e* il chunk padre più grande per il contesto. Recupera tramite il figlio; restituisci il padre. Degrada con grazia: chunk figli scadenti restituiscono comunque padri ragionevoli.

**Late chunking (2024).** Calcola prima l'embedding dell'intero documento a livello di token, poi aggrega gli embedding dei token in embedding di chunk. Preserva il contesto tra chunk. Funziona con embedder a contesto lungo (BGE-M3, Jina v3). Calcolo più oneroso.

**Contextual retrieval (Anthropic, 2024).** Anteponi a ogni chunk un riassunto, generato da un LLM, della sua posizione nel documento ("This chunk is section 3.2 of the termination clauses..."). Miglioramento del retrieval del 35-50% nel benchmark di Anthropic. Costoso da indicizzare.

### La regola che batte ogni default

Adatta la dimensione del chunk al tipo di query:

| Tipo di query | Dimensione del chunk |
|------------|-----------|
| Factoid ("what is the CEO's name?") | 256-512 token |
| Analitica / multi-hop | 512-1024 token |
| Comprensione di un'intera sezione | 1024-2048 token |

Benchmark NVIDIA 2026. Il chunk deve essere abbastanza grande da contenere la risposta più il contesto locale, e abbastanza piccolo da far sì che i top-K del retriever si concentrino sulla risposta e non sul rumore di contesto.

```figure
n5-chunk-cuts
```

## Costruiscilo

### Passo 1: chunking fisso e ricorsivo

```python
def chunk_fixed(text, size=512, overlap=0):
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step)]


def chunk_recursive(text, size=512, seps=("\n\n", "\n", ". ", " ")):
    if len(text) <= size:
        return [text]
    for sep in seps:
        if sep not in text:
            continue
        parts = text.split(sep)
        chunks = []
        buf = ""
        for p in parts:
            if len(p) > size:
                if buf:
                    chunks.append(buf)
                    buf = ""
                chunks.extend(chunk_recursive(p, size=size, seps=seps[1:] or (" ",)))
                continue
            candidate = buf + sep + p if buf else p
            if len(candidate) <= size:
                buf = candidate
            else:
                if buf:
                    chunks.append(buf)
                buf = p
        if buf:
            chunks.append(buf)
        return [c for c in chunks if c.strip()]
    return chunk_fixed(text, size)
```

### Passo 2: chunking semantico

```python
def chunk_semantic(text, encoder, threshold=0.6, min_chars=200, max_chars=2048):
    sentences = split_sentences(text)
    if not sentences:
        return []
    embs = encoder.encode(sentences, normalize_embeddings=True)
    chunks = [[sentences[0]]]
    for i in range(1, len(sentences)):
        sim = float(embs[i] @ embs[i - 1])
        current_len = sum(len(s) for s in chunks[-1])
        if sim < threshold and current_len >= min_chars:
            chunks.append([sentences[i]])
        else:
            chunks[-1].append(sentences[i])

    result = []
    for group in chunks:
        text_group = " ".join(group)
        if len(text_group) > max_chars:
            result.extend(chunk_recursive(text_group, size=max_chars))
        else:
            result.append(text_group)
    return result
```

Regola `threshold` sul tuo dominio. Troppo alta → frammenti. Troppo bassa → un unico chunk gigante.

### Passo 3: parent-document

```python
def chunk_parent_child(text, parent_size=2048, child_size=256):
    parents = chunk_recursive(text, size=parent_size)
    mapping = []
    for p_idx, parent in enumerate(parents):
        children = chunk_recursive(parent, size=child_size)
        for child in children:
            mapping.append({"child": child, "parent_idx": p_idx, "parent": parent})
    return mapping


def retrieve_parent(child_query, mapping, encoder, top_k=3):
    child_embs = encoder.encode([m["child"] for m in mapping], normalize_embeddings=True)
    q_emb = encoder.encode([child_query], normalize_embeddings=True)[0]
    scores = child_embs @ q_emb
    top = np.argsort(-scores)[:top_k]
    seen, parents = set(), []
    for i in top:
        if mapping[i]["parent_idx"] not in seen:
            parents.append(mapping[i]["parent"])
            seen.add(mapping[i]["parent_idx"])
    return parents
```

Intuizione chiave: deduplica i padri. Più figli possono corrispondere allo stesso padre; restituirli tutti sprecherebbe contesto.

### Passo 4: contextual retrieval (pattern di Anthropic)

```python
def contextualize_chunks(document, chunks, llm):
    context_prompts = [
        f"""<document>{document}</document>
Here is the chunk to situate: <chunk>{c}</chunk>
Write 50-100 words placing this chunk in the document's context."""
        for c in chunks
    ]
    contexts = llm.batch(context_prompts)
    return [f"{ctx}\n\n{c}" for ctx, c in zip(contexts, chunks)]
```

Indicizza i chunk contestualizzati. In fase di query, il retrieval beneficia del segnale circostante aggiuntivo.

### Passo 5: valutare

```python
def recall_at_k(queries, corpus_chunks, encoder, k=5):
    chunk_embs = encoder.encode(corpus_chunks, normalize_embeddings=True)
    hits = 0
    for q_text, gold_idxs in queries:
        q_emb = encoder.encode([q_text], normalize_embeddings=True)[0]
        top = np.argsort(-(chunk_embs @ q_emb))[:k]
        if any(i in gold_idxs for i in top):
            hits += 1
    return hits / len(queries)
```

Fai sempre il benchmark. La strategia "migliore" per il tuo corpus potrebbe non corrispondere a nessun post di blog.

## Insidie

- **Chunking valutato solo su query factoid.** Le query multi-hop rivelano vincitori molto diversi. Usa un set di valutazione stratificato per tipo di query.
- **Chunking semantico senza dimensione minima.** Produce frammenti da 40 token che danneggiano il retrieval. Imponi sempre `min_tokens`.
- **Overlap come culto del cargo.** Gli studi del 2026 trovano che l'overlap spesso non dà alcun beneficio e raddoppia il costo dell'indice. Misura, non dare per scontato.
- **Nessun limite minimo/massimo.** Chunk da 5 token o da 5000 token rompono entrambi il retrieval. Imponi dei limiti.
- **Chunking tra documenti.** Non lasciare mai che un chunk copra due documenti. Fai sempre il chunking per documento, poi unisci.

## Usalo

Lo stack del 2026:

| Situazione | Strategia |
|-----------|----------|
| Prima versione, corpus sconosciuto | Ricorsivo, 512 token, nessun overlap |
| QA factoid | Ricorsivo, 256-512 token |
| Analitica / multi-hop | Ricorsivo, 512-1024 token + parent-document |
| Molti riferimenti incrociati (contratti, paper) | Late chunking o contextual retrieval |
| Corpus conversazionale / di dialoghi | Chunk a livello di turno + metadati dell'interlocutore |
| Enunciati brevi (tweet, recensioni) | Un documento = un chunk |

Parti dal ricorsivo a 512. Misura recall@5 su un set di valutazione di 50 query. Regola da lì.

## Mettilo in produzione

Salva come `outputs/skill-chunker.md`:

```markdown
---
name: chunker
description: Pick a chunking strategy, size, and overlap for a given corpus and query distribution.
version: 1.0.0
phase: 5
lesson: 23
tags: [nlp, rag, chunking]
---

Given a corpus (document types, avg length, domain) and query distribution (factoid / analytical / multi-hop), output:

1. Strategy. Recursive / sentence / semantic / parent-document / late / contextual. Reason.
2. Chunk size. Token count. Reason tied to query type.
3. Overlap. Default 0; justify if >0.
4. Min/max enforcement. `min_tokens`, `max_tokens` guards.
5. Evaluation plan. Recall@5 on 50-query stratified eval set (factoid, analytical, multi-hop).

Refuse any chunking strategy without min/max chunk size enforcement. Refuse overlap above 20% without an ablation showing it helps. Flag semantic chunking recommendations without a min-token floor.
```

## Esercizi

1. **Facile.** Fai il chunking di un documento di 20 pagine con fixed(512, 0), recursive(512, 0) e recursive(512, 100). Confronta il numero di chunk e la qualità dei confini.
2. **Medio.** Costruisci un set di valutazione di 30 query su 5 documenti. Misura recall@5 per ricorsivo, semantico e parent-document. Quale vince? Corrisponde ai post di blog?
3. **Difficile.** Implementa il contextual retrieval. Misura il miglioramento di MRR rispetto alla baseline ricorsiva. Riporta il costo di indicizzazione (chiamate LLM) rispetto al guadagno di accuratezza.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Chunk | Un pezzo di documento | Unità sotto-documento di cui si calcola l'embedding, che viene indicizzata e recuperata. |
| Overlap | Margine di sicurezza | N token condivisi tra chunk adiacenti; spesso inutile nei benchmark del 2026. |
| Chunking semantico | Chunking intelligente | Taglia dove cala la similarità degli embedding tra frasi adiacenti. |
| Parent-document | Retrieval a due livelli | Recupera piccoli figli, restituisci padri più grandi. |
| Late chunking | Chunk dopo l'embedding | Calcola l'embedding del documento intero a livello di token, poi aggrega in vettori di chunk. |
| Contextual retrieval | Il trucco di Anthropic | Riassunto generato da un LLM anteposto a ogni chunk prima dell'indicizzazione. |
| Context cliff | Il muro dei 2500 token | Calo di qualità osservato intorno ai 2.5k token di contesto in RAG (gen 2026). |

## Letture consigliate

- [Yepes et al. / LangChain — Recursive Character Splitting docs](https://python.langchain.com/docs/how_to/recursive_text_splitter/) — il default in produzione.
- [Vectara (2024, NAACL 2025). Chunking configurations analysis](https://arxiv.org/abs/2410.13070) — il chunking conta quanto la scelta dell'embedding.
- [Jina AI — Late Chunking in Long-Context Embedding Models (2024)](https://jina.ai/news/late-chunking-in-long-context-embedding-models/) — il paper sul late chunking.
- [Anthropic — Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) — miglioramento del retrieval del 35-50% con prefissi di contesto generati da un LLM.
- [NVIDIA 2026 chunk-size benchmark — Premai summary](https://blog.premai.io/rag-chunking-strategies-the-2026-benchmark-guide/) — dimensione del chunk per tipo di query.
