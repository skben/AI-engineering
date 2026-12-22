# Generazione di testo prima dei transformer — Modelli linguistici n-gram

> Se una parola è sorprendente, il modello è scadente. La perplexity trasforma la sorpresa in un numero. Lo smoothing la mantiene finita.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 01 (Text Processing), Phase 2 · 14 (Naive Bayes)
**Time:** ~45 minutes

## Il problema

Prima dei transformer, prima delle RNN, prima dei word embedding, un modello linguistico prevedeva la parola successiva contando quante volte seguiva le `n-1` parole precedenti. Conta "the cat" → "sat" 47 volte, "the cat" → "jumped" 12 volte, "the cat" → "refrigerator" 0 volte. Normalizza e ottieni una distribuzione di probabilità.

Questo è un modello linguistico n-gram. Ha fatto funzionare ogni sistema di riconoscimento vocale, ogni correttore ortografico e ogni sistema di traduzione automatica basato su frasi dal 1980 al 2015. Funziona ancora quando serve un modello linguistico economico on-device.

Il problema interessante è cosa fare con gli n-gram mai visti. Un modello basato sui soli conteggi assegna probabilità zero a tutto ciò che non ha mai visto. È catastrofico, perché le frasi sono lunghe e quasi ogni frase lunga contiene almeno una sequenza mai vista. Cinquant'anni di ricerca sullo smoothing hanno risolto la questione. Il risultato è lo smoothing di Kneser-Ney, e il deep learning moderno ne ha ereditato la tradizione empirica.

## Il concetto

![Modello n-gram: conta, leviga, genera](../assets/ngram.svg)

### Il gioco della predizione

Prima che esistesse tutto questo apparato, un esperimento definiva che cosa sia un modello linguistico. Copri la lettera successiva di una frase inglese. Chiedi a qualcuno di indovinarla, un tentativo alla volta, finché non ci riesce. Annota il numero di tentativi. Ripeti per qualche centinaio di lettere.

I numeri di tentativi non sono una curiosità. Sono una ricodifica senza perdita del testo: se passi la sequenza dei conteggi a un secondo indovino identico, questo può ricostruire ogni lettera, perché in ogni posizione sa esattamente quali tentativi vengono per primi. Un messaggio che puoi ricodificare con meno simboli porta meno informazione per simbolo, quindi le statistiche dei tentativi pongono un limite superiore all'entropia dell'inglese.

Shannon condusse questo esperimento nel 1951 e ottenne un numero che governa ancora il campo. Un alfabeto di 27 simboli (26 lettere più lo spazio) potrebbe trasportare `log2(27) ≈ 4.75` bit per lettera. Persone che indovinavano con 100 lettere di contesto si fermarono tra 0.6 e 1.3 bit per lettera. L'inglese è per circa tre quarti fatto di mosse obbligate. La struttura che un modello deve imparare è stata misurata prima che qualunque modello potesse impararla.

Ogni modello linguistico da allora è un giocatore meccanico di questo gioco, e ogni numero di valutazione in questa lezione è il punteggio di quel gioco:

- La **cross-entropy loss** è il numero medio di bit di cui il modello ha bisogno per simbolo. Addestrare un LM significa letteralmente minimizzare il suo punteggio al gioco dell'indovinare.
- La **perplexity** è `2^bits` (o `e^nats`): il fattore di ramificazione che il modello ha ancora davanti dopo aver fatto le sue ipotesi. Indovinare in modo uniforme su 27 simboli dà perplexity 27; un giocatore da 1 bit per lettera ha perplexity 2.
- **La lunghezza del contesto è la memoria del giocatore.** Un modello trigramma gioca con due token di memoria. Un transformer gioca lo stesso gioco con 100K token. Le regole non sono mai cambiate; è migliorato il giocatore.

Un cambio di unità da tenere presente: il gioco assegna il punteggio per lettera in bit (`log2`), mentre le formule n-gram qui sotto lo assegnano per token-parola in nat (logaritmo naturale). Poiché la perplexity `e^H` in nat è uguale a `2^H` in bit, le due viste sono la stessa misura in unità diverse.

```figure
prediction-game
```

**Probabilità n-gram:** `P(w_i | w_{i-n+1}, ..., w_{i-1})`. Fissa `n` (di solito 3 per i trigrammi, 4 per i 4-grammi). Calcolala dai conteggi:

```math
P(w \mid \text{context}) = \frac{\mathop{\mathrm{count}}(\text{context}, w)}{\mathop{\mathrm{count}}(\text{context})}
```

**Il problema del conteggio zero.** Qualsiasi n-gram non visto in addestramento ottiene probabilità zero. Uno studio del 2007 sul Brown corpus ha rilevato che perfino per un modello 4-gram il 30% dei 4-grammi di test (held-out) non compariva nell'addestramento. Senza smoothing non puoi valutare nessun testo reale.

**Approcci di smoothing, in ordine di sofisticazione:**

1. **Laplace (add-one).** Somma 1 a ogni conteggio. Semplice, pessimo sugli eventi rari.
2. **Good-Turing.** Ridistribuisce massa di probabilità dagli eventi più frequenti a quelli non visti, in base alle frequenze delle frequenze.
3. **Interpolazione.** Combina le stime di n-gram, (n-1)-gram e così via con pesi regolabili.
4. **Backoff.** Se l'n-gram ha conteggio zero, ripiega sull'(n-1)-gram. Il backoff di Katz normalizza il tutto.
5. **Absolute discounting.** Sottrae uno sconto fisso `D` da tutti i conteggi e lo ridistribuisce agli eventi non visti.
6. **Kneser-Ney.** Absolute discounting più una scelta intelligente per il modello di ordine inferiore: usa la *probabilità di continuazione* (in quanti contesti compare una parola) invece della frequenza grezza.

L'intuizione di Kneser-Ney è profonda. "San Francisco" è un bigramma comune. L'unigramma "Francisco" compare quasi sempre dopo "San". L'absolute discounting ingenuo assegna a "Francisco" un'alta probabilità unigramma (perché il conteggio è alto). Kneser-Ney nota che "Francisco" compare in un solo contesto e abbassa di conseguenza la sua probabilità di continuazione. Risultato: un bigramma nuovo che termina con "Francisco" riceve la probabilità bassa che gli spetta.

**Valutazione: perplexity.** L'esponente della log-verosimiglianza negativa media per parola su un test set held-out. Più basso è, meglio è. Una perplexity di 100 significa che il modello è confuso quanto lo sarebbe scegliendo in modo uniforme tra 100 parole.

```math
\text{perplexity} = \exp\left(-\frac{1}{N} \sum_i \log P(w_i \mid \text{context}_i)\right)
```

```figure
ngram-backoff
```

## Costruiscilo

### Passo 1: conteggi dei trigrammi

```python
from collections import Counter, defaultdict


def train_ngram(corpus_tokens, n=3):
    ngrams = Counter()
    contexts = Counter()
    for sentence in corpus_tokens:
        padded = ["<s>"] * (n - 1) + sentence + ["</s>"]
        for i in range(len(padded) - n + 1):
            ctx = tuple(padded[i:i + n - 1])
            word = padded[i + n - 1]
            ngrams[ctx + (word,)] += 1
            contexts[ctx] += 1
    return ngrams, contexts


def raw_probability(ngrams, contexts, context, word):
    ctx = tuple(context)
    if contexts.get(ctx, 0) == 0:
        return 0.0
    return ngrams.get(ctx + (word,), 0) / contexts[ctx]
```

L'input è una lista di frasi tokenizzate. L'output sono i conteggi degli n-gram e dei contesti. `<s>` e `</s>` sono i confini di frase.

### Passo 2: smoothing di Laplace

```python
def laplace_probability(ngrams, contexts, vocab_size, context, word):
    ctx = tuple(context)
    numerator = ngrams.get(ctx + (word,), 0) + 1
    denominator = contexts.get(ctx, 0) + vocab_size
    return numerator / denominator
```

Somma 1 a ogni conteggio. Leviga, ma assegna troppa massa agli eventi non visti, penalizzando anche gli eventi rari ma noti.

### Passo 3: Kneser-Ney (bigramma, interpolato)

```python
def kneser_ney_bigram_model(corpus_tokens, discount=0.75):
    unigrams = Counter()
    bigrams = Counter()
    unigram_contexts = defaultdict(set)

    for sentence in corpus_tokens:
        padded = ["<s>"] + sentence + ["</s>"]
        for i, w in enumerate(padded):
            unigrams[w] += 1
            if i > 0:
                prev = padded[i - 1]
                bigrams[(prev, w)] += 1
                unigram_contexts[w].add(prev)

    total_unique_bigrams = sum(len(ctx_set) for ctx_set in unigram_contexts.values())
    continuation_prob = {
        w: len(ctx_set) / total_unique_bigrams for w, ctx_set in unigram_contexts.items()
    }

    context_totals = Counter()
    for (prev, w), count in bigrams.items():
        context_totals[prev] += count

    unique_follow = defaultdict(set)
    for (prev, w) in bigrams:
        unique_follow[prev].add(w)

    def prob(prev, w):
        count = bigrams.get((prev, w), 0)
        denom = context_totals.get(prev, 0)
        if denom == 0:
            return continuation_prob.get(w, 1e-9)
        first_term = max(count - discount, 0) / denom
        lambda_prev = discount * len(unique_follow[prev]) / denom
        return first_term + lambda_prev * continuation_prob.get(w, 1e-9)

    return prob
```

Tre parti in movimento. `continuation_prob` cattura "in quanti contesti diversi compare questa parola?" (l'innovazione di Kneser-Ney). `lambda_prev` è la massa liberata dallo sconto, usata per pesare il backoff. La probabilità finale è il termine principale scontato più il termine di continuazione pesato.

### Passo 4: generare testo con il campionamento

```python
import random


def generate(prob_fn, vocab, prefix, max_len=30, seed=0):
    rng = random.Random(seed)
    tokens = list(prefix)
    for _ in range(max_len):
        candidates = [(w, prob_fn(tokens[-1], w)) for w in vocab]
        total = sum(p for _, p in candidates)
        r = rng.random() * total
        acc = 0.0
        for w, p in candidates:
            acc += p
            if r <= acc:
                tokens.append(w)
                break
        if tokens[-1] == "</s>":
            break
    return tokens
```

Campionamento proporzionale alla probabilità. Produce sempre un output diverso per ogni seed. Per un output simile alla beam search, scegli l'argmax a ogni passo (greedy) e aggiungi una piccola manopola di casualità (temperature).

### Passo 5: perplexity

```python
import math


def perplexity(prob_fn, sentences):
    total_log_prob = 0.0
    total_tokens = 0
    for sentence in sentences:
        padded = ["<s>"] + sentence + ["</s>"]
        for i in range(1, len(padded)):
            p = prob_fn(padded[i - 1], padded[i])
            total_log_prob += math.log(max(p, 1e-12))
            total_tokens += 1
    return math.exp(-total_log_prob / total_tokens)
```

Più basso è, meglio è. Sul Brown corpus, un modello KN 4-gram ben calibrato raggiunge una perplexity intorno a 140. Un LM transformer arriva a 15-30 sullo stesso test set. Il divario è di circa 10 volte. Quel divario è il motivo per cui il campo è andato avanti.

## Usalo

- **Insegnamento dell'NLP classico.** La migliore introduzione possibile a smoothing, MLE e perplexity.
- **KenLM.** Libreria n-gram per la produzione. Usata come rescorer in sistemi di riconoscimento vocale e traduzione automatica dove la bassa latenza conta.
- **Autocompletamento on-device.** Modelli trigramma nelle tastiere. Ancora oggi.
- **Baseline.** Calcola sempre la perplexity di un LM n-gram prima di dichiarare buono il tuo LM neurale. Se il tuo transformer non batte KN con ampio margine, qualcosa non va.

## Mettilo in produzione

Salva come `outputs/prompt-lm-baseline.md`:

```markdown
---
name: lm-baseline
description: Build a reproducible n-gram language model baseline before training a neural LM.
phase: 5
lesson: 16
---

Given a corpus and target use (next-word prediction, rescoring, perplexity baseline), output:

1. N-gram order. Trigram for general English, 4-gram if corpus is large, 5-gram for speech rescoring.
2. Smoothing. Modified Kneser-Ney is the default; Laplace only for teaching.
3. Library. `kenlm` for production, `nltk.lm` for teaching, roll your own only to learn.
4. Evaluation. Held-out perplexity with consistent tokenization between train and test sets.

Refuse to report perplexity computed with different tokenization between systems being compared — perplexity numbers are comparable only under identical tokenization. Flag OOV rate in test set; KN handles OOV poorly unless you reserve a special <UNK> token during training.
```

## Esercizi

1. **Facile.** Addestra un LM trigramma su un corpus shakespeariano di 1.000 frasi. Genera 20 frasi. Saranno plausibili a livello locale ma incoerenti a livello globale. È la dimostrazione canonica.
2. **Medio.** Implementa la perplexity per il tuo modello KN su una porzione held-out di Shakespeare. Confrontala con Laplace. Dovresti vedere una perplexity inferiore del 30-50% per KN.
3. **Difficile.** Costruisci un correttore ortografico trigramma: data una parola scritta male e il suo contesto, genera le correzioni e ordinale per probabilità di contesto secondo l'LM. Valuta sul corpus ortografico Birkbeck (pubblico).

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| N-gram | Sequenza di parole | Sequenza di `n` token consecutivi. |
| Smoothing | Evitare gli zeri | Ridistribuire la massa di probabilità in modo che gli eventi non visti abbiano probabilità non nulla. |
| Perplexity | Metrica di qualità di un LM | `exp(-average log-prob)` su dati held-out. Più basso è, meglio è. |
| Backoff | Ripiego su un contesto più corto | Se il conteggio del trigramma è zero, usa il bigramma. Il backoff di Katz lo formalizza. |
| Kneser-Ney | Il miglior smoothing per n-gram | Absolute discounting + probabilità di continuazione per il modello di ordine inferiore. |
| Probabilità di continuazione | Specifica di KN | `P(w)` pesata sul numero di contesti in cui compare `w`, non sul conteggio grezzo. |
| Entropia del testo | Informazione per simbolo | Numero medio di bit necessari per codificare il simbolo successivo dato il contesto. Stima di Shannon del 1951 per l'inglese stampato con fino a 100 lettere di contesto: 0.6-1.3 bit/lettera, misurata prima che esistesse qualunque modello. |

## Letture consigliate

- [Shannon (1951). Prediction and Entropy of Printed English](https://www.princeton.edu/~wbialek/rome/refs/shannon_51.pdf) — l'esperimento del gioco dell'indovinare che ha definito il bersaglio che ogni modello linguistico ottimizza ancora.
- [Jurafsky and Martin — Speech and Language Processing, Chapter 3 (2026 draft)](https://web.stanford.edu/~jurafsky/slp3/3.pdf) — la trattazione canonica degli LM n-gram e dello smoothing.
- [Chen and Goodman (1998). An Empirical Study of Smoothing Techniques for Language Modeling](https://dash.harvard.edu/handle/1/25104739) — il paper che ha stabilito Kneser-Ney come il miglior smoother per n-gram.
- [Kneser and Ney (1995). Improved Backing-off for M-gram Language Modeling](https://ieeexplore.ieee.org/document/479394) — il paper originale su KN.
- [KenLM](https://kheafield.com/code/kenlm/) — LM n-gram veloce per la produzione, ancora usato nel 2026 per applicazioni sensibili alla latenza.
