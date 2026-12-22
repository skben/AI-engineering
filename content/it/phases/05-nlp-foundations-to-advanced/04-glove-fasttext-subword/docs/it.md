# GloVe, FastText e subword embedding

> Word2Vec addestrava un embedding per parola. GloVe ha fattorizzato la matrice di co-occorrenza. FastText ha fatto l'embedding dei pezzi. BPE ha fatto da ponte verso i transformer.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 03 (Word2Vec from Scratch)
**Time:** ~45 minutes

## Il problema

Word2Vec ha lasciato aperte due domande.

Primo, esisteva una linea di ricerca parallela che fattorizzava direttamente la matrice di co-occorrenza (LSA, HAL) invece di fare aggiornamenti skip-gram online. L'approccio iterativo di Word2Vec era fondamentalmente migliore, oppure la differenza era un artefatto del modo in cui i due metodi gestivano i conteggi? **GloVe** ha risposto: la fattorizzazione di matrice con una loss scelta con cura eguaglia o batte Word2Vec e costa meno da addestrare.

Secondo, nessuno dei due metodi sapeva cosa fare con le parole mai viste. `Zoomer-approved`, `dogecoin`, qualsiasi nome proprio coniato la settimana scorsa, ogni forma flessa di una radice rara. **FastText** ha risolto facendo l'embedding degli n-grammi di caratteri: una parola è la somma delle sue parti, morfemi compresi, quindi anche le parole fuori vocabolario ottengono un vettore sensato.

Terzo, con l'arrivo dei transformer la domanda è cambiata di nuovo. I vocabolari a livello di parola si fermano intorno al milione di voci; il linguaggio reale è più aperto di così. Il **byte-pair encoding (BPE)** e i suoi parenti hanno risolto il problema imparando un vocabolario di unità di sotto-parola frequenti che copre tutto. Ogni tokenizer moderno di ogni LLM moderno è un tokenizer a sotto-parole.

Questa lezione percorre tutti e tre, poi spiega quale scegliere e quando.

## Il concetto

**GloVe (Global Vectors).** Costruisci la matrice di co-occorrenza parola-parola `X`, dove `X[i][j]` indica quanto spesso la parola `j` compare nel contesto della parola `i`. Addestra i vettori in modo che `v_i · v_j + b_i + b_j ≈ log(X[i][j])`. Pesa la loss in modo che le coppie frequenti non dominino. Fatto.

**FastText.** Una parola è la somma dei suoi n-grammi di caratteri più la parola stessa. `where` diventa `<wh, whe, her, ere, re>, <where>`. Il vettore della parola è la somma dei vettori dei componenti. L'addestramento è come per Word2Vec. Vantaggio: le parole mai viste (`whereupon`) si compongono da n-grammi noti.

**BPE (Byte-Pair Encoding).** Parti da un vocabolario di singoli byte (o caratteri). Conta ogni coppia adiacente nel corpus. Fondi la coppia più frequente in un nuovo token. Ripeti per `k` iterazioni. Risultato: un vocabolario dei simboli di base più `k` fusioni (`k + 256` token se parti dai byte), in cui le sequenze frequenti (`ing`, `tion`, `the`) sono token singoli e le parole rare vengono spezzate in pezzi familiari. Ogni frase si tokenizza in qualcosa.

```figure
n5-subword-merge
```

## Costruiscilo

### GloVe: fattorizzare la matrice di co-occorrenza

```python
import numpy as np
from collections import Counter


def build_cooccurrence(docs, window=5):
    pair_counts = Counter()
    vocab = {}
    for doc in docs:
        for token in doc:
            if token not in vocab:
                vocab[token] = len(vocab)
    for doc in docs:
        indexed = [vocab[t] for t in doc]
        for i, center in enumerate(indexed):
            for j in range(max(0, i - window), min(len(indexed), i + window + 1)):
                if i != j:
                    distance = abs(i - j)
                    pair_counts[(center, indexed[j])] += 1.0 / distance
    return vocab, pair_counts


def glove_train(vocab, pair_counts, dim=16, epochs=100, lr=0.05, x_max=100, alpha=0.75, seed=0):
    n = len(vocab)
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.1, size=(n, dim))
    W_tilde = rng.normal(0, 0.1, size=(n, dim))
    b = np.zeros(n)
    b_tilde = np.zeros(n)

    for epoch in range(epochs):
        for (i, j), x_ij in pair_counts.items():
            weight = (x_ij / x_max) ** alpha if x_ij < x_max else 1.0
            diff = W[i] @ W_tilde[j] + b[i] + b_tilde[j] - np.log(x_ij)
            coef = weight * diff

            grad_W_i = coef * W_tilde[j]
            grad_W_tilde_j = coef * W[i]
            W[i] -= lr * grad_W_i
            W_tilde[j] -= lr * grad_W_tilde_j
            b[i] -= lr * coef
            b_tilde[j] -= lr * coef

    return W + W_tilde
```

Due elementi in movimento da nominare. La funzione di pesatura `f(x) = (x/x_max)^alpha` riduce il peso delle coppie molto frequenti (come `(the, and)`) in modo che non dominino la loss. L'embedding finale è la somma delle tabelle `W` (centro) e `W_tilde` (contesto). Sommarle entrambe è un trucco pubblicato che tende a rendere meglio dell'usarne una sola.

### FastText: embedding che conoscono le sotto-parole

```python
def char_ngrams(word, n_min=3, n_max=6):
    wrapped = f"<{word}>"
    grams = {wrapped}
    for n in range(n_min, n_max + 1):
        for i in range(len(wrapped) - n + 1):
            grams.add(wrapped[i:i + n])
    return grams
```

```python
>>> char_ngrams("where")
{'<where>', '<wh', 'whe', 'her', 'ere', 're>', '<whe', 'wher', 'here', 'ere>', '<wher', 'where', 'here>'}
```

Ogni parola è rappresentata dal suo insieme di n-grammi (di solito da 3 a 6 caratteri). L'embedding della parola è la somma degli embedding dei suoi n-grammi. Per l'addestramento skip-gram, lo si inserisce al posto del vettore singolo usato da Word2Vec.

```python
def fasttext_vector(word, ngram_table):
    grams = char_ngrams(word)
    vecs = [ngram_table[g] for g in grams if g in ngram_table]
    if not vecs:
        return None
    return np.sum(vecs, axis=0)
```

Per una parola mai vista ottieni comunque un vettore, purché alcuni dei suoi n-grammi siano noti. `whereupon` condivide `<wh`, `her`, `ere` e `<where` con `where`, quindi le due finiscono vicine.

### BPE: vocabolario di sotto-parole appreso

```python
def learn_bpe(corpus, k_merges):
    vocab = Counter()
    for word, freq in corpus.items():
        tokens = tuple(word) + ("</w>",)
        vocab[tokens] = freq

    merges = []
    for _ in range(k_merges):
        pair_freq = Counter()
        for tokens, freq in vocab.items():
            for a, b in zip(tokens, tokens[1:]):
                pair_freq[(a, b)] += freq
        if not pair_freq:
            break
        best = pair_freq.most_common(1)[0][0]
        merges.append(best)

        new_vocab = Counter()
        for tokens, freq in vocab.items():
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == best:
                    new_tokens.append(tokens[i] + tokens[i + 1])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            new_vocab[tuple(new_tokens)] = freq
        vocab = new_vocab
    return merges


def apply_bpe(word, merges):
    tokens = list(word) + ["</w>"]
    for a, b in merges:
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i + 1 < len(tokens) and tokens[i] == a and tokens[i + 1] == b:
                new_tokens.append(a + b)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens
    return tokens
```

```python
>>> corpus = Counter({"low": 5, "lower": 2, "newest": 6, "widest": 3})
>>> merges = learn_bpe(corpus, k_merges=10)
>>> apply_bpe("lowest", merges)
['low', 'est</w>']
```

La prima iterazione fonde la coppia adiacente più comune. Dopo abbastanza iterazioni, le sottostringhe frequenti (`low`, `est`, `tion`) diventano token singoli e le parole rare si spezzano in modo pulito.

I veri tokenizer di GPT / BERT / T5 imparano da 30k a 100k fusioni. Risultato: qualsiasi testo si tokenizza in una sequenza di ID noti di lunghezza limitata, senza mai parole OOV.

## Usalo

In pratica non addestri quasi mai nessuno di questi da te. Carichi checkpoint pre-addestrati.

```python
import fasttext.util
fasttext.util.download_model("en", if_exists="ignore")
ft = fasttext.load_model("cc.en.300.bin")
print(ft.get_word_vector("whereupon").shape)
print(ft.get_word_vector("zoomerapproved").shape)
```

Per la tokenizzazione a sotto-parole in stile BPE nell'era dei transformer:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
print(tok.tokenize("unbelievably tokenized"))
```

```
['un', 'bel', 'iev', 'ably', 'Ġtoken', 'ized']
```

Il prefisso `Ġ` segna i confini di parola (una convenzione di GPT-2). Ogni tokenizer moderno è una variante di BPE, WordPiece (BERT) o SentencePiece (T5, LLaMA).

### Quale scegliere e quando

| Situation | Pick |
|-----------|------|
| Vettori di parola generici pre-addestrati, nessuna tolleranza OOV necessaria | GloVe 300d |
| Vettori di parola generici pre-addestrati, devono gestire errori di battitura / neologismi / lingue morfologicamente ricche | FastText |
| Qualsiasi cosa vada in un transformer (addestramento o inferenza) | Il tokenizer fornito con il modello. Non scambiarlo mai. |
| Addestrare da zero il tuo modello linguistico | Addestra prima un tokenizer BPE o SentencePiece sul tuo corpus |
| Classificazione di testo in produzione con un modello lineare | Sempre TF-IDF. Lezione 02. |

## Mettilo in produzione

Salva come `outputs/skill-embeddings-picker.md`:

```markdown
---
name: tokenizer-picker
description: Pick a tokenization approach for a new language model or text pipeline.
version: 1.0.0
phase: 5
lesson: 04
tags: [nlp, tokenization, embeddings]
---

Given a task and dataset description, you output:

1. Tokenization strategy (word-level, BPE, WordPiece, SentencePiece, byte-level). One-sentence reason.
2. Vocabulary size target (e.g., 32k for an English-only LM, 64k-100k for multilingual).
3. Library call with the exact training command. Name the library. Quote the arguments.
4. One reproducibility pitfall. Tokenizer-model mismatch is the single most common silent production bug; call out which pair must be used together.

Refuse to recommend training a custom tokenizer when the user is fine-tuning a pretrained LLM. Refuse to recommend word-level tokenization for any model targeting production inference. Flag non-English / multi-script corpora as needing SentencePiece with byte fallback.
```

## Esercizi

1. **Facile.** Esegui `char_ngrams("playing")` e `char_ngrams("played")`. Calcola la sovrapposizione di Jaccard dei due insiemi di n-grammi. Dovresti vedere molti pezzi condivisi (`pla`, `lay`, `play`), ed è per questo che FastText trasferisce bene tra le varianti morfologiche.
2. **Medio.** Estendi `learn_bpe` per tracciare la crescita del vocabolario. Disegna il grafico dei token per carattere di corpus in funzione del numero di fusioni. Dovresti vedere una compressione rapida all'inizio, che poi tende asintoticamente a circa 2-3 caratteri per token.
3. **Difficile.** Addestra un BPE da 1k fusioni sulle opere complete di Shakespeare. Confronta la tokenizzazione di parole comuni con quella di nomi propri rari. Misura la media di token per parola prima e dopo. Scrivi cosa ti ha sorpreso.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Co-occurrence matrix | Tabella di frequenza parola-parola | `X[i][j]` = quanto spesso la parola `j` compare in una finestra attorno alla parola `i`. |
| Subword | Pezzo di parola | Un n-gramma di caratteri (FastText) o un token appreso (BPE/WordPiece/SentencePiece). |
| BPE | Byte-pair encoding | Fusione iterativa delle coppie adiacenti più frequenti finché il vocabolario raggiunge la dimensione target. |
| OOV | Out of vocabulary | Parola che il modello non ha mai visto. Word2Vec/GloVe falliscono. FastText e BPE la gestiscono. |
| Byte-level BPE | BPE sui byte grezzi | Lo schema di GPT-2. Il vocabolario parte da 256 byte, quindi nulla è mai OOV. |

## Letture consigliate

- [Pennington, Socher, Manning (2014). GloVe: Global Vectors for Word Representation](https://nlp.stanford.edu/pubs/glove.pdf) — il paper di GloVe, sette pagine, ancora la migliore derivazione della loss.
- [Bojanowski et al. (2017). Enriching Word Vectors with Subword Information](https://arxiv.org/abs/1607.04606) — FastText.
- [Sennrich, Haddow, Birch (2016). Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — il paper che ha introdotto il BPE nell'NLP moderno.
- [Hugging Face tokenizer summary](https://huggingface.co/docs/transformers/tokenizer_summary) — come BPE, WordPiece e SentencePiece differiscono davvero nella pratica.
