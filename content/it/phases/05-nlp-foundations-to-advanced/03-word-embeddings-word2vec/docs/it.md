# Word Embedding — Word2Vec da zero

> Una parola è la compagnia che frequenta. Addestra una rete poco profonda su questa idea e la geometria viene da sé.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 5 · 02 (BoW + TF-IDF), Phase 3 · 03 (Backpropagation from Scratch)
**Time:** ~75 minutes

## Il problema

TF-IDF sa che `dog` e `puppy` sono parole diverse. Non sa che significano quasi la stessa cosa. Un classificatore addestrato su `dog` non riesce a generalizzare a una recensione che parla di `puppy`. Puoi rattoppare il problema elencando i sinonimi, ma non funziona con i termini rari, il gergo di dominio e tutte le lingue che non avevi previsto.

Vuoi una rappresentazione in cui `dog` e `puppy` finiscano vicini nello spazio. In cui `king - man + woman` cada vicino a `queen`. In cui un modello addestrato su `dog` trasferisca gratis un po' di segnale a `puppy`.

Word2Vec ci ha dato quello spazio. Una rete neurale a due layer, addestramenti su trilioni di token, pubblicata nel 2013. L'architettura è quasi imbarazzante per quanto è semplice. I risultati hanno rimodellato l'NLP per un decennio.

## Il concetto

**Ipotesi distribuzionale** (Firth, 1957): "Conoscerai una parola dalla compagnia che frequenta." Se due parole compaiono in contesti simili, probabilmente significano cose simili.

Word2Vec esiste in due varianti, entrambe basate su quell'idea.

- **Skip-gram.** Data una parola centrale, predice le parole circostanti. `cat -> (the, sat, on)` con finestra di ampiezza 2.
- **CBOW (continuous bag of words).** Date le parole circostanti, predice quella centrale. `(the, sat, on) -> cat`.

Skip-gram è più lento da addestrare ma gestisce meglio le parole rare. È diventato il default.

La rete ha un solo layer nascosto, senza non linearità. L'input è un vettore one-hot sul vocabolario. L'output è una softmax sul vocabolario. Dopo l'addestramento si butta via il layer di output. I pesi del layer nascosto sono gli embedding.

```
one-hot(center) ── W ──▶ hidden (d-dim) ── W' ──▶ softmax(vocab)
                          ^
                          this is the embedding
```

Il trucco: una softmax su 100k parole è proibitivamente costosa. Word2Vec usa il **negative sampling** per trasformarla in un compito di classificazione binaria. Si predice "questa parola di contesto è comparsa vicino a questa parola centrale, sì o no". Per ogni coppia di addestramento si campionano poche parole negative (che non co-occorrono) invece di calcolare la softmax sull'intero vocabolario.

```figure
word-vector-arithmetic
```

## Costruiscilo

### Passo 1: coppie di addestramento da un corpus

```python
def skipgram_pairs(docs, window=2):
    pairs = []
    for doc in docs:
        for i, center in enumerate(doc):
            for j in range(max(0, i - window), min(len(doc), i + window + 1)):
                if i == j:
                    continue
                pairs.append((center, doc[j]))
    return pairs
```

```python
>>> skipgram_pairs([["the", "cat", "sat", "on", "mat"]], window=2)
[('the', 'cat'), ('the', 'sat'),
 ('cat', 'the'), ('cat', 'sat'), ('cat', 'on'),
 ('sat', 'the'), ('sat', 'cat'), ('sat', 'on'), ('sat', 'mat'),
 ...]
```

Ogni coppia (centro, contesto) all'interno di una finestra è un esempio di addestramento positivo.

### Passo 2: tabelle di embedding

Due matrici. `W` è la tabella di embedding delle parole centrali (quella che tieni). `W'` è la tabella delle parole di contesto (spesso scartata, a volte mediata con `W`).

```python
import numpy as np


def init_embeddings(vocab_size, dim, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.1, size=(vocab_size, dim))
    W_prime = rng.normal(0, 0.1, size=(vocab_size, dim))
    return W, W_prime
```

Piccola inizializzazione casuale. Un vocabolario di 10k parole con dim 100 è realistico; per la didattica bastano 50 parole x 16 dim per vedere la geometria.

### Passo 3: obiettivo del negative sampling

Per ogni coppia positiva `(center, context)`, campiona `k` parole casuali dal vocabolario come negativi. Addestra il modello in modo che il prodotto scalare `W[center] · W'[context]` sia alto per i positivi e basso per i negativi.

```python
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def train_pair(W, W_prime, center_idx, context_idx, negative_indices, lr):
    v_c = W[center_idx]
    u_pos = W_prime[context_idx]
    u_negs = W_prime[negative_indices]

    pos_score = sigmoid(v_c @ u_pos)
    neg_scores = sigmoid(u_negs @ v_c)

    grad_center = (pos_score - 1) * u_pos
    for i, u in enumerate(u_negs):
        grad_center += neg_scores[i] * u

    W[context_idx] = W[context_idx]
    W_prime[context_idx] -= lr * (pos_score - 1) * v_c
    for i, neg_idx in enumerate(negative_indices):
        W_prime[neg_idx] -= lr * neg_scores[i] * v_c
    W[center_idx] -= lr * grad_center
```

La formula magica: loss logistica sulla coppia positiva (vuoi una sigmoide vicina a 1) più loss logistica sulle coppie negative (vuoi una sigmoide vicina a 0). I gradienti fluiscono in entrambe le tabelle. La derivazione completa è nel paper originale; percorrila una volta con carta e penna se vuoi che ti resti in testa.

### Passo 4: addestra su un corpus giocattolo

```python
def train(docs, dim=16, window=2, k_neg=5, epochs=100, lr=0.05, seed=0):
    vocab = build_vocab(docs)
    vocab_size = len(vocab)
    rng = np.random.default_rng(seed)
    W, W_prime = init_embeddings(vocab_size, dim, seed=seed)
    pairs = skipgram_pairs(docs, window=window)

    for epoch in range(epochs):
        rng.shuffle(pairs)
        for center, context in pairs:
            c_idx = vocab[center]
            ctx_idx = vocab[context]
            negs = rng.integers(0, vocab_size, size=k_neg)
            negs = [n for n in negs if n != ctx_idx and n != c_idx]
            train_pair(W, W_prime, c_idx, ctx_idx, negs, lr)
    return vocab, W
```

Dopo abbastanza epoch su un corpus ampio, le parole che condividono i contesti hanno embedding centrali simili. Su un corpus giocattolo l'effetto si vede appena. Su miliardi di token si vede in modo spettacolare.

### Passo 5: il trucco dell'analogia

```python
def nearest(vocab, W, target_vec, topk=5, exclude=None):
    exclude = exclude or set()
    inv_vocab = {i: w for w, i in vocab.items()}
    norms = np.linalg.norm(W, axis=1, keepdims=True) + 1e-9
    W_norm = W / norms
    target = target_vec / (np.linalg.norm(target_vec) + 1e-9)
    sims = W_norm @ target
    order = np.argsort(-sims)
    out = []
    for i in order:
        if i in exclude:
            continue
        out.append((inv_vocab[i], float(sims[i])))
        if len(out) == topk:
            break
    return out


def analogy(vocab, W, a, b, c, topk=5):
    v = W[vocab[b]] - W[vocab[a]] + W[vocab[c]]
    return nearest(vocab, W, v, topk=topk, exclude={vocab[a], vocab[b], vocab[c]})
```

Su vettori Google News pre-addestrati a 300d:

```python
>>> analogy(vocab, W, "man", "king", "woman")
[('queen', 0.71), ('monarch', 0.62), ('princess', 0.59), ...]
```

`king - man + woman = queen`. Non perché il modello sappia cosa sia la regalità. Ma perché il vettore `(king - man)` cattura qualcosa come "regale", e sommandolo a `woman` si arriva vicino alla regione regale-femminile.

## Usalo

Scrivere Word2Vec da zero serve a imparare. L'NLP di produzione usa `gensim`.

```python
from gensim.models import Word2Vec

sentences = [
    ["the", "cat", "sat", "on", "the", "mat"],
    ["the", "dog", "ran", "across", "the", "room"],
]

model = Word2Vec(
    sentences,
    vector_size=100,
    window=5,
    min_count=1,
    sg=1,
    negative=5,
    workers=4,
    epochs=30,
)

print(model.wv["cat"])
print(model.wv.most_similar("cat", topn=3))
```

Nel lavoro vero non addestri quasi mai Word2Vec da te. Scarichi vettori pre-addestrati.

- **GloVe** — l'approccio di Stanford basato sulla fattorizzazione della matrice di co-occorrenza. Checkpoint a 50d, 100d, 200d, 300d. Buona copertura generale. La lezione 04 tratta GloVe nello specifico.
- **fastText** — l'estensione di Word2Vec di Facebook che fa l'embedding degli n-grammi di caratteri. Gestisce le parole fuori vocabolario componendo le sotto-parole. Lezione 04.
- **Word2Vec pre-addestrato su Google News** — 300d, vocabolario di 3M parole, pubblicato nel 2013. Ancora scaricato ogni giorno.

### Quando Word2Vec vince ancora nel 2026

- Retrieval leggero e specifico di dominio. Addestri su abstract medici in un'ora su un portatile e ottieni vettori specializzati che nessun modello generale cattura.
- Feature engineering in stile analogia. `gender_vector = mean(man - woman pairs)`. Sottrailo da altre parole per ottenere un asse neutro rispetto al genere. Ancora usato nella ricerca sull'equità (fairness).
- Interpretabilità. 100d è abbastanza piccolo da essere tracciato con PCA o t-SNE e vedere davvero formarsi i cluster.
- Ovunque l'inferenza debba girare on-device senza GPU. Il lookup di Word2Vec è il recupero di una singola riga.

### Dove Word2Vec fallisce

Il muro della polisemia. `bank` ha un solo vettore. `river bank` e `financial bank` lo condividono. Lo condivide anche `table` (foglio di calcolo vs. mobile). Un classificatore a valle non riesce a distinguere i sensi dal vettore.

Gli embedding contestuali (ELMo, BERT, ogni transformer da allora) hanno risolto il problema producendo un vettore diverso per ogni occorrenza della parola in base al contesto circostante. È questo il salto da Word2Vec a BERT: da statico a contestuale. La Phase 7 copre la metà sui transformer.

Il problema delle parole fuori vocabolario è l'altro fallimento. Word2Vec non ha mai visto `Zoomer-approved` se non era nei dati di addestramento. Nessun ripiego. fastText lo risolve con la composizione di sotto-parole (lezione 04).

## Mettilo in produzione

Salva come `outputs/skill-embedding-probe.md`:

```markdown
---
name: embedding-probe
description: Inspect a word2vec model. Run analogies, find neighbors, diagnose quality.
version: 1.0.0
phase: 5
lesson: 03
tags: [nlp, embeddings, debugging]
---

You probe trained word embeddings to verify they are working. Given a `gensim.models.KeyedVectors` object and a vocabulary, you run:

1. Three canonical analogy tests. `king : man :: queen : woman`. `paris : france :: tokyo : japan`. `walking : walked :: swimming : ?`. Report the top-1 result and its cosine.
2. Five nearest-neighbor tests on domain-specific words the user supplies. Print top-5 neighbors with cosines.
3. One symmetry check. `similarity(a, b) == similarity(b, a)` to within float precision.
4. One degenerate check. If any embedding has a norm below 0.01 or above 100, the model has a training bug. Flag it.

Refuse to declare a model good on analogy accuracy alone. Analogy benchmarks are gameable and do not transfer to downstream tasks. Recommend intrinsic + downstream evaluation together.
```

## Esercizi

1. **Facile.** Esegui il ciclo di addestramento su un corpus minuscolo (20 frasi su gatti e cani). Dopo 200 epoch, verifica che `nearest(vocab, W, W[vocab["cat"]])` restituisca `dog` tra i primi 3. Se non succede, aumenta le epoch o il vocabolario.
2. **Medio.** Aggiungi il subsampling delle parole frequenti. Le parole con frequenza superiore a `10^-5` vengono scartate dalle coppie di addestramento con probabilità proporzionale alla loro frequenza. Misura l'effetto sulla similarità delle parole rare.
3. **Difficile.** Addestra un modello sul corpus 20 Newsgroups. Calcola due assi di bias: `he - she` e `doctor - nurse`. Proietta le parole di professione su entrambi gli assi. Riporta quali professioni hanno il divario di bias maggiore. È il tipo di sonda che usano i ricercatori di fairness.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Word embedding | La parola come vettore | Una rappresentazione densa e a bassa dimensione (di solito 100-300) appresa dal contesto. |
| Skip-gram | Il trucco di Word2Vec | Predice le parole di contesto dalla parola centrale. Più lento di CBOW, migliore per le parole rare. |
| Negative sampling | Scorciatoia di addestramento | Sostituisce la softmax sull'intero vocabolario con una classificazione binaria contro `k` parole casuali. |
| Static embedding | Un vettore per parola | Stesso vettore indipendentemente dal contesto. Fallisce sulla polisemia. |
| Contextual embedding | Vettore sensibile al contesto | Un vettore diverso per ogni occorrenza in base alle parole circostanti. Quello che producono i transformer. |
| OOV | Out of vocabulary | Parola non vista durante l'addestramento. Word2Vec non può produrre un vettore per queste. |

## Letture consigliate

- [Mikolov et al. (2013). Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546) — il paper sul negative sampling. Breve e leggibile.
- [Rong, X. (2014). word2vec Parameter Learning Explained](https://arxiv.org/abs/1411.2738) — la derivazione più chiara dei gradienti, se la matematica del paper originale ti sembra densa.
- [gensim Word2Vec tutorial](https://radimrehurek.com/gensim/models/word2vec.html) — impostazioni di addestramento per la produzione che funzionano davvero.
