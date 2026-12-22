# Sentiment Analysis

> Il compito canonico dell'NLP. Quasi tutto ciò che devi sapere sulla classificazione di testo classica compare qui.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 02 (BoW + TF-IDF), Phase 2 · 14 (Naive Bayes)
**Time:** ~75 minutes

## Il problema

"The food was not great." Positivo o negativo?

Il sentiment sembra semplice. Un recensore ha detto che una cosa gli è piaciuta o non gli è piaciuta. Etichetta la frase. È diventato il compito canonico dell'NLP perché ogni caso che sembra facile ne nasconde uno difficile. La negazione ribalta il significato. Il sarcasmo lo inverte. "Not bad at all" è positivo nonostante due parole con connotazione negativa. Le emoji portano più segnale del testo che le circonda. Il vocabolario di dominio conta (`tight` in una recensione musicale contro `tight` in una recensione di moda).

Il sentiment è un laboratorio di lavoro per l'NLP classico. Se capisci perché ogni baseline ingenua ha una specifica modalità di fallimento, capisci perché è stato inventato ogni modello più ricco. Questa lezione costruisce da zero una baseline Naive Bayes, aggiunge la regressione logistica e nomina le trappole che rendono il sentiment in produzione un problema di livello compliance.

## Il concetto

Il sentiment classico è una ricetta in due passi.

1. **Rappresenta.** Trasforma il testo in un vettore di feature. BoW, TF-IDF o n-grammi.
2. **Classifica.** Addestra un modello lineare (Naive Bayes, regressione logistica, SVM) su esempi etichettati.

Naive Bayes è il modello più stupido che funzioni. Assume che ogni feature sia indipendente data l'etichetta. Stima `P(word | positive)` e `P(word | negative)` dai conteggi. In inferenza, moltiplica le probabilità. L'assunzione "naive" di indipendenza è ridicolmente sbagliata, eppure i risultati sono sorprendentemente forti. Il motivo: con feature testuali sparse e dati moderati, al classificatore importa più da che parte pende ogni parola che di quanto pende.

La regressione logistica corregge l'assunzione di indipendenza. Impara un peso per ogni feature, compresi i pesi negativi. `not good` come feature bigramma riceve un peso negativo. Naive Bayes non può farlo per bigrammi che non ha mai visto etichettati.

```figure
sentiment-logits
```

## Costruiscilo

### Passo 1: un vero mini-dataset

```python
POSITIVE = [
    "absolutely loved this movie",
    "beautiful cinematography and a great story",
    "one of the best films of the year",
    "brilliant acting from the lead",
    "heartwarming and funny",
]

NEGATIVE = [
    "boring and far too long",
    "not worth your time",
    "the plot made no sense",
    "terrible acting, awful script",
    "i want my two hours back",
]
```

Piccolo di proposito. Il lavoro vero usa decine di migliaia di esempi (IMDb, SST-2, Yelp polarity). La matematica è identica.

### Passo 2: Naive Bayes multinomiale da zero

```python
import math
from collections import Counter


def train_nb(docs_by_class, vocab, alpha=1.0):
    class_priors = {}
    class_word_probs = {}
    total_docs = sum(len(d) for d in docs_by_class.values())

    for cls, docs in docs_by_class.items():
        class_priors[cls] = len(docs) / total_docs
        counts = Counter()
        for doc in docs:
            for token in doc:
                counts[token] += 1
        total = sum(counts.values()) + alpha * len(vocab)
        class_word_probs[cls] = {
            w: (counts[w] + alpha) / total for w in vocab
        }
    return class_priors, class_word_probs


def predict_nb(doc, class_priors, class_word_probs):
    scores = {}
    for cls in class_priors:
        s = math.log(class_priors[cls])
        for token in doc:
            if token in class_word_probs[cls]:
                s += math.log(class_word_probs[cls][token])
        scores[cls] = s
    return max(scores, key=scores.get)
```

Lo smoothing additivo (alpha=1.0) è lo smoothing di Laplace. Senza, una parola mai vista in una classe ha probabilità zero e il logaritmo esplode. `alpha=0.01` è comune in pratica. `alpha=1.0` è il default didattico.

### Passo 3: regressione logistica da zero

```python
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def train_lr(X, y, epochs=500, lr=0.05, l2=0.01):
    n_features = X.shape[1]
    w = np.zeros(n_features)
    b = 0.0
    for _ in range(epochs):
        logits = X @ w + b
        preds = sigmoid(logits)
        err = preds - y
        grad_w = X.T @ err / len(y) + l2 * w
        grad_b = err.mean()
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def predict_lr(X, w, b):
    return (sigmoid(X @ w + b) >= 0.5).astype(int)
```

Qui la regolarizzazione L2 conta. Le feature testuali sono sparse; senza L2 il modello memorizza gli esempi di addestramento. Parti da `0.01` e regola.

### Passo 4: gestire la negazione (la modalità di fallimento)

Considera "not good" e "not bad". Un classificatore BoW vede `{not, good}` e `{not, bad}` e impara da quello che è comparso di più nell'addestramento. Un classificatore a bigrammi vede `not_good` e `not_bad` e li impara come feature distinte. Di solito basta.

Una soluzione più grezza che funziona quando non hai i bigrammi: lo **scoping della negazione**. Prefissa con `NOT_` i token che seguono una parola di negazione fino alla punteggiatura successiva.

```python
NEGATION_WORDS = {"not", "no", "never", "nor", "none", "nothing", "neither"}
NEGATION_TERMINATORS = {".", "!", "?", ",", ";"}


def apply_negation(tokens):
    out = []
    negate = False
    for token in tokens:
        if token in NEGATION_TERMINATORS:
            negate = False
            out.append(token)
            continue
        if token in NEGATION_WORDS:
            negate = True
            out.append(token)
            continue
        out.append(f"NOT_{token}" if negate else token)
    return out
```

```python
>>> apply_negation(["not", "good", "at", "all", ".", "but", "funny"])
['not', 'NOT_good', 'NOT_at', 'NOT_all', '.', 'but', 'funny']
```

Ora `good` e `NOT_good` sono feature diverse. Il classificatore può dare loro pesi opposti. Tre righe di preprocessing, un salto di accuratezza misurabile sui benchmark di sentiment.

### Passo 5: le metriche di valutazione che contano

L'accuratezza da sola è fuorviante se le classi sono sbilanciate. I corpus di sentiment reali sono di solito al 70-80% positivi o al 70-80% negativi; un classificatore che predice sempre la maggioranza ottiene l'80% di accuratezza ed è inutile. Riporta tutte le seguenti:

- **Precision e recall per classe.** Una coppia per classe. Falle la media macro per ottenere un solo numero che rispetti il bilanciamento delle classi.
- **Macro-F1 (metrica primaria per dati sbilanciati).** Media degli F1 per classe, pesati in modo uguale. Usala al posto dell'accuratezza quando le classi sono sbilanciate.
- **Weighted-F1 (alternativa).** Come la macro, ma pesata per la frequenza delle classi. Riportala insieme alla macro-F1 quando lo sbilanciamento stesso ha un significato di business.
- **Matrice di confusione.** Conteggi grezzi. Ispezionala sempre prima di fidarti di qualsiasi metrica scalare; rivela quale coppia di classi il modello confonde.
- **Campioni di errore per classe.** Prendi 5 predizioni sbagliate per classe. Leggile. Niente sostituisce la lettura degli errori veri.

Per dati fortemente sbilanciati (rapporto > 95-5), riporta **AUROC** e **AUPRC** invece dell'accuratezza. AUPRC è più sensibile alla classe di minoranza, che di solito è quella che ti interessa (spam, frodi, sentiment raro).

**Bug comune da evitare.** Riportare la micro-F1 invece della macro-F1 su dati sbilanciati dà un numero che sembra alto perché è dominato dalla classe di maggioranza. La macro-F1 ti costringe a vedere le prestazioni sulla classe di minoranza.

```python
def evaluate(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
```

## Usalo

scikit-learn lo fa in sei righe, correttamente.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words=None)),
    ("clf", LogisticRegression(C=1.0, max_iter=1000)),
])
pipe.fit(X_train, y_train)
print(pipe.score(X_test, y_test))
```

Tre cose da notare. `stop_words=None` conserva le negazioni. `ngram_range=(1, 2)` aggiunge i bigrammi, così `not good` diventa una feature (scikit-learn unisce le due parole con uno spazio). `sublinear_tf=True` smorza le parole ripetute. Questi tre flag sono la differenza tra una baseline accurata al 75% e una accurata all'85% su SST-2.

### Quando passare a un transformer

- Rilevamento del sarcasmo. I modelli classici qui falliscono. Punto.
- Recensioni lunghe in cui il sentiment cambia a metà documento.
- Sentiment basato sugli aspetti. "Camera was great but battery was terrible." Devi attribuire il sentiment agli aspetti. Solo transformer o modelli con output strutturato.
- Lingue diverse dall'inglese e a basse risorse. Multilingual BERT ti dà gratis una baseline zero-shot.

Se ti serve una qualsiasi di queste cose, salta avanti alla fase 7 (approfondimento sui transformer). Altrimenti, Naive Bayes o regressione logistica su TF-IDF più bigrammi più gestione della negazione è la tua baseline di produzione per il 2026.

### La trappola della riproducibilità (di nuovo)

Riaddestrare i modelli di sentiment è routine. Rivalutarli no. I numeri di accuratezza riportati nei paper usano split specifici, preprocessing specifico, tokenizer specifici. Se confronti il tuo nuovo modello con una baseline senza usare la pipeline identica, otterrai delta fuorvianti. Rigenera sempre la baseline sulla tua pipeline, non usare il numero del paper.

## Mettilo in produzione

Salva come `outputs/prompt-sentiment-baseline.md`:

```markdown
---
name: sentiment-baseline
description: Design a sentiment analysis baseline for a new dataset.
phase: 5
lesson: 05
---

Given a dataset description (domain, language, size, label granularity, latency budget), you output:

1. Feature extraction recipe. Specify tokenizer, n-gram range, stopword policy (usually keep), negation handling (scoped prefix or bigrams).
2. Classifier. Naive Bayes for baseline, logistic regression for production, transformer only if the domain needs sarcasm / aspects / cross-lingual.
3. Evaluation plan. Report precision, recall, F1, confusion matrix, and per-class error samples (not just scalars).
4. One failure mode to monitor post-deployment. Domain drift and sarcasm are the top two.

Refuse to recommend dropping stopwords for sentiment tasks. Refuse to report accuracy as the sole metric when classes are imbalanced (e.g., 90% positive). Flag subword-rich languages as needing FastText or transformer embeddings over word-level TF-IDF.
```

## Esercizi

1. **Facile.** Aggiungi `apply_negation` come passo di preprocessing nella pipeline di scikit-learn e misura la variazione di F1 su un piccolo dataset di sentiment.
2. **Medio.** Implementa la regressione logistica pesata per classe (passa `class_weight="balanced"` a scikit-learn, oppure ricava tu il gradiente). Misura l'effetto su uno sbilanciamento sintetico di classi 90-10.
3. **Difficile.** Costruisci un rilevatore di sarcasmo addestrando un secondo classificatore sui residui del modello di sentiment. Documenta il tuo setup sperimentale. Avvisa il lettore quando la tua accuratezza è sotto il caso (il livello del caso nel sarcasmo a 2 classi è ~50%, e la maggior parte dei primi tentativi finisce lì).

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Polarity | Positivo o negativo | Etichetta binaria; a volte estesa a neutro o a grana fine (5 stelle). |
| Aspect-based sentiment | Polarità per aspetto | Attribuisce il sentiment a specifiche entità o attributi citati nel testo. |
| Negation scoping | Invertire i token vicini | Prefissa con `NOT_` i token dopo "not" fino alla punteggiatura. |
| Laplace smoothing | Aggiungere 1 ai conteggi | Evita feature a probabilità zero in Naive Bayes. |
| L2 regularization | Ridurre i pesi | Aggiunge `lambda * sum(w^2)` alla loss. Essenziale per le feature testuali sparse. |

## Letture consigliate

- [Pang and Lee (2008). Opinion Mining and Sentiment Analysis](https://www.cs.cornell.edu/home/llee/opinion-mining-sentiment-analysis-survey.html) — la rassegna fondamentale. Lunga, ma le prime quattro sezioni coprono tutto il classico.
- [Wang and Manning (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification](https://aclanthology.org/P12-2018/) — il paper che ha mostrato che bigrammi + Naive Bayes è difficile da battere sui testi brevi.
- [scikit-learn text feature extraction docs](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction) — riferimento per `CountVectorizer`, `TfidfVectorizer` e ogni parametro che dovrai regolare.
