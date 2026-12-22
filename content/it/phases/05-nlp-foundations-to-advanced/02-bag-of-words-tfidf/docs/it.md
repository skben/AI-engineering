# Bag of Words, TF-IDF e rappresentazione del testo

> Prima conta, poi pensa. Nel 2026 TF-IDF batte ancora gli embedding sui task ben definiti.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 01 (Text Processing), Phase 2 · 02 (Linear Regression from Scratch)
**Time:** ~75 minutes

## Il problema

Il modello ha bisogno di numeri. Tu hai stringhe.

Ogni pipeline NLP deve rispondere alla stessa domanda. Come trasformiamo un flusso di token di lunghezza variabile in un vettore di dimensione fissa che un classificatore possa consumare. La prima risposta trovata dal settore è stata la più stupida che funziona. Conta le parole. Costruisci un vettore.

Quel vettore ha sostenuto più NLP in produzione di qualsiasi modello di embedding. Filtri antispam, classificatori di argomenti, rilevamento di anomalie nei log, ranking per la ricerca (prima di BM25), la prima ondata di sentiment analysis, il primo decennio di benchmark accademici di NLP. Nel 2026 chi lavora sul campo lo usa ancora per primo sui task di classificazione circoscritti. È veloce, interpretabile e spesso indistinguibile da un modello di embedding da 400M di parametri sui task in cui conta la presenza delle parole.

Questa lezione costruisce da zero il bag of words, poi TF-IDF. Poi mostra scikit-learn che fa lo stesso in tre righe. Poi dà un nome alla modalità di fallimento che ti spinge verso gli embedding.

## Il concetto

Il **Bag of Words (BoW)** butta via l'ordine. Per ogni documento, conta quante volte compare ogni parola del vocabolario. La lunghezza del vettore è la dimensione del vocabolario. La posizione `i` è il conteggio della parola `i`.

**TF-IDF** ripesa il BoW. Una parola che compare in ogni documento non è informativa, quindi va ridimensionata. Una parola rara nel corpus ma frequente in un singolo documento è segnale, quindi va amplificata.

```math
\begin{aligned}
\text{TF-IDF}(w, d) &= \text{TF}(w, d) \cdot \text{IDF}(w) \\
&= \frac{\mathop{\mathrm{count}}(w \text{ in } d)}{|d|} \cdot \log\frac{N}{\mathop{\mathrm{df}}(w)}
\end{aligned}
```

Dove `TF` è la frequenza del termine nel documento, `df` è la frequenza nei documenti (quanti documenti contengono la parola) e `N` è il numero totale di documenti. Il `log` mantiene limitato il peso per le parole onnipresenti.

Proprietà chiave: entrambi producono vettori sparsi con assi interpretabili. Puoi guardare i pesi di un classificatore addestrato e leggere quali parole spingono un documento verso ciascuna classe. Con un embedding BERT a 768 dimensioni non puoi farlo.

```figure
bow-tfidf
```

## Costruiscilo

### Passo 1: costruisci il vocabolario

```python
def build_vocab(docs):
    vocab = {}
    for doc in docs:
        for token in doc:
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab
```

Input: lista di documenti tokenizzati (va bene qualsiasi tokenizer a livello di parola; il `code/main.py` di questa lezione usa una variante semplificata in minuscolo). Output: un dizionario `{word: index}`. L'ordine di inserimento stabile significa che l'indice 0 è la prima parola vista nel primo documento. Le convenzioni variano; scikit-learn ordina alfabeticamente.

### Passo 2: bag of words

```python
def bag_of_words(docs, vocab):
    matrix = [[0] * len(vocab) for _ in docs]
    for i, doc in enumerate(docs):
        for token in doc:
            if token in vocab:
                matrix[i][vocab[token]] += 1
    return matrix
```

```python
>>> docs = [["cat", "sat", "on", "mat"], ["cat", "cat", "ran"]]
>>> vocab = build_vocab(docs)
>>> bag_of_words(docs, vocab)
[[1, 1, 1, 1, 0], [2, 0, 0, 0, 1]]
```

Le righe sono documenti. Le colonne sono indici del vocabolario. L'elemento `[i][j]` è "quante volte la parola `j` compare nel documento `i`". Il documento 1 ha `cat` due volte perché lo contiene due volte. Il documento 0 ha `ran` zero volte perché non lo contiene.

### Passo 3: frequenza del termine e frequenza nei documenti

```python
import math


def term_frequency(doc_bow, doc_length):
    return [c / doc_length if doc_length else 0 for c in doc_bow]


def document_frequency(bow_matrix):
    df = [0] * len(bow_matrix[0])
    for row in bow_matrix:
        for j, count in enumerate(row):
            if count > 0:
                df[j] += 1
    return df


def inverse_document_frequency(df, n_docs):
    return [math.log((n_docs + 1) / (d + 1)) + 1 for d in df]
```

Due trucchi di smoothing che vale la pena nominare. Il `(n+1)/(d+1)` evita `log(x/0)`. Il `+1` finale garantisce che una parola presente in ogni documento abbia comunque IDF 1 (non 0), in linea con il default di scikit-learn. Altre implementazioni usano il `log(N/df)` grezzo. Funzionano entrambi; la versione con smoothing è più gentile.

### Passo 4: TF-IDF

```python
def tfidf(bow_matrix):
    n_docs = len(bow_matrix)
    df = document_frequency(bow_matrix)
    idf = inverse_document_frequency(df, n_docs)
    out = []
    for row in bow_matrix:
        length = sum(row)
        tf = term_frequency(row, length)
        out.append([tf_j * idf_j for tf_j, idf_j in zip(tf, idf)])
    return out
```

```python
>>> docs = [
...     ["the", "cat", "sat"],
...     ["the", "dog", "sat"],
...     ["the", "cat", "ran"],
... ]
>>> vocab = build_vocab(docs)
>>> bow = bag_of_words(docs, vocab)
>>> tfidf(bow)
```

Tre documenti, cinque parole nel vocabolario (`the`, `cat`, `sat`, `dog`, `ran`). `the` compare in tutti e tre, quindi il suo IDF è basso. `dog` compare in uno solo, quindi il suo IDF è alto. Con un vocabolario reale di migliaia di parole, questi vettori sono sparsi (la maggior parte degli elementi è zero). Anche in questo esempio giocattolo, le parole discriminanti saltano all'occhio.

### Passo 5: normalizza le righe con L2

```python
def l2_normalize(matrix):
    out = []
    for row in matrix:
        norm = math.sqrt(sum(x * x for x in row))
        out.append([x / norm if norm else 0 for x in row])
    return out
```

Senza normalizzazione, un documento più lungo ottiene un vettore più grande e domina gli score di similarità. La normalizzazione L2 mette ogni documento sull'ipersfera unitaria. La similarità del coseno tra le righe diventa un semplice prodotto scalare.

## Usalo

scikit-learn fornisce la versione da produzione.

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

docs = ["the cat sat on the mat", "the dog sat on the mat", "the cat ran"]

bow_vectorizer = CountVectorizer()
bow = bow_vectorizer.fit_transform(docs)
print(bow_vectorizer.get_feature_names_out())
print(bow.toarray())

tfidf_vectorizer = TfidfVectorizer()
tfidf = tfidf_vectorizer.fit_transform(docs)
print(tfidf.toarray().round(3))
```

`CountVectorizer` fa tokenizzazione, vocabolario e BoW in una sola chiamata. `TfidfVectorizer` aggiunge la pesatura IDF e la normalizzazione L2. Entrambi restituiscono matrici sparse. Con 100k documenti la versione densa non sta in memoria; resta sparso finché il classificatore non richiede una matrice densa.

Parametri che cambiano tutto:

| Argomento | Effetto |
|-----|--------|
| `ngram_range=(1, 2)` | Include i bigrammi. Di solito migliora la classificazione. |
| `min_df=2` | Scarta le parole presenti in meno di 2 documenti. Sfoltisce il vocabolario su dati rumorosi. |
| `max_df=0.95` | Scarta le parole presenti in più del 95% dei documenti. Approssima la rimozione delle stopword senza una lista fissa. |
| `stop_words="english"` | La lista di stopword integrata in scikit-learn. Dipende dal task: la sentiment analysis *non* deve scartare le negazioni. |
| `sublinear_tf=True` | Usa `1 + log(tf)` al posto del `tf` grezzo. Aiuta quando un termine si ripete molte volte in un documento. |

### Quando TF-IDF vince ancora (nel 2026)

- Rilevamento dello spam, etichettatura degli argomenti, segnalazione di anomalie nei log. Conta la presenza delle parole, non le sfumature semantiche.
- Regimi con pochi dati (centinaia di esempi etichettati). TF-IDF più regressione logistica non ha costi di preaddestramento.
- Ovunque conti la latenza. TF-IDF più un modello lineare risponde in microsecondi. Calcolare l'embedding di un documento con un transformer richiede 10-100ms.
- Sistemi che devono spiegare le proprie predizioni. Ispeziona i coefficienti del classificatore. Le parole con i pesi positivi più alti sono la spiegazione.

### Quando TF-IDF fallisce

Il fallimento da cecità semantica. Considera questi due documenti:

- "The movie was not good at all."
- "The movie was excellent."

Una è una recensione negativa. L'altra è positiva. La loro sovrapposizione TF-IDF è esattamente `{the, movie, was}`. Un classificatore bag-of-words deve memorizzare che la parola `not` vicino a `good` ribalta l'etichetta. Può impararlo con abbastanza dati, ma mai con l'eleganza di un modello che capisce la sintassi.

L'altro fallimento: parole fuori dal vocabolario in inferenza. Un modello BoW addestrato sulle recensioni di IMDb non ha idea di cosa fare con `Zoomer-approved` se quel token non è mai comparso nell'addestramento. Gli embedding a subword (lezione 04) gestiscono questo caso. TF-IDF no.

### Ibrido: embedding pesati con TF-IDF

Il default pragmatico del 2026 per la classificazione con una quantità media di dati: usa i pesi TF-IDF come attenzione sugli embedding delle parole.

```python
def tfidf_weighted_embedding(doc, tfidf_scores, embedding_table, dim):
    vec = [0.0] * dim
    total_weight = 0.0
    for token in doc:
        if token not in embedding_table or token not in tfidf_scores:
            continue
        weight = tfidf_scores[token]
        emb = embedding_table[token]
        for i in range(dim):
            vec[i] += weight * emb[i]
        total_weight += weight
    if total_weight == 0:
        return vec
    return [v / total_weight for v in vec]
```

Ottieni capacità semantica dagli embedding ed enfasi sulle parole rare da TF-IDF. Il classificatore si addestra sul vettore aggregato. Sotto circa 50k esempi etichettati, questo approccio supera entrambi presi singolarmente nella classificazione di sentiment, argomento e intento.

## Mettilo in produzione

Salvalo come `outputs/prompt-vectorization-picker.md`:

```markdown
---
name: vectorization-picker
description: Given a text-classification task, recommend BoW, TF-IDF, embeddings, or a hybrid.
phase: 5
lesson: 02
---

You recommend a text-vectorization strategy. Given a task description, output:

1. Representation (BoW, TF-IDF, transformer embeddings, or a hybrid). Explain why in one sentence.
2. Specific vectorizer configuration. Name the library. Quote the arguments (`ngram_range`, `min_df`, `max_df`, `sublinear_tf`, `stop_words`).
3. One failure mode to test before shipping.

Refuse to recommend embeddings when the user has under 500 labeled examples unless they show evidence of semantic failure in a TF-IDF baseline. Refuse to remove stopwords for sentiment analysis (negations carry signal). Flag class imbalance as needing more than a vectorizer change.

Example input: "Classifying 30k customer support tickets into 12 categories. Most tickets are 2-3 sentences. English only. Need explainability for audit logs."

Example output:

- Representation: TF-IDF. 30k examples is not small; explainability requirement rules out dense embeddings.
- Config: `TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.95, sublinear_tf=True, stop_words=None)`. Keep stopwords because category keywords sometimes are stopwords ("not working" vs "working").
- Failure to test: verify `min_df=3` does not drop rare category keywords. Run `get_feature_names_out` filtered by class and eyeball.
```

## Esercizi

1. **Facile.** Implementa `cosine_similarity(doc_vec_a, doc_vec_b)` sull'output TF-IDF normalizzato L2. Verifica che documenti identici ottengano 1.0 e documenti con vocabolari disgiunti ottengano 0.0.
2. **Medio.** Aggiungi il supporto agli `n-gram` in `bag_of_words`. Il parametro `n` produce conteggi sugli `n`-grammi. Verifica che `n=2` su `["the", "cat", "sat"]` produca i conteggi dei bigrammi per `["the cat", "cat sat"]`.
3. **Difficile.** Costruisci l'ibrido con embedding pesati TF-IDF descritto sopra usando i vettori GloVe a 100d (scaricali una volta e mettili in cache). Confronta l'accuratezza di classificazione con TF-IDF puro e con embedding aggregati per media sul dataset 20 Newsgroups. Riporta chi vince e dove.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| BoW | Vettore di frequenze delle parole | Conteggi delle parole del vocabolario in un documento. Butta via l'ordine. |
| TF | Frequenza del termine | Conteggio di una parola in un documento, eventualmente normalizzato per la lunghezza del documento. |
| DF | Frequenza nei documenti | Numero di documenti che contengono la parola almeno una volta. |
| IDF | Frequenza inversa nei documenti | `log(N / df)` con smoothing. Riduce il peso delle parole che compaiono ovunque. |
| Vettore sparso | Quasi tutti zeri | Il vocabolario ha in genere 10k-100k parole; la maggior parte è assente da un dato documento. |
| Similarità del coseno | Angolo tra vettori | Prodotto scalare di vettori normalizzati L2. 1 significa identici, 0 ortogonali. |

## Letture consigliate

- [scikit-learn: feature extraction from text](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction): il riferimento canonico dell'API, con note su ogni parametro.
- [Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval](https://www.sciencedirect.com/science/article/pii/0306457388900210): il paper che ha reso TF-IDF il default per un decennio.
- ["Why TF-IDF Still Beats Embeddings", Ashfaque Thonikkadavan (Medium)](https://medium.com/@cmtwskb/why-tf-idf-still-beats-embeddings-ad85c123e1b2): una lettura del 2026 su quando il vecchio metodo vince e perché.
