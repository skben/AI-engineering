# Feature Engineering & Selection

> Una buona feature vale mille punti dati.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1 (Statistics for ML, Linear Algebra), Phase 2 Lessons 1-7
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare trasformazioni numeriche (standardizzazione, scalatura min-max, trasformazione logaritmica, binning) e spiegare quando ciascuna è appropriata
- Costruire one-hot, label e target encoding per le feature categoriche e individuare il rischio di data leakage nel target encoding
- Costruire da zero un vettorizzatore TF-IDF e spiegare perché supera i semplici conteggi di parole nella classificazione di testo
- Applicare la selezione di feature basata su filtri (soglia di varianza, correlazione, informazione mutua) per ridurre la dimensionalità

## Il problema

Hai un dataset. Scegli un algoritmo. Lo addestri. I risultati sono mediocri. Provi un algoritmo più sofisticato. Ancora mediocri. Passi una settimana a ottimizzare gli iperparametri. Miglioramento marginale.

Poi qualcuno trasforma i dati grezzi in feature migliori e una semplice regressione logistica batte il tuo ensemble di gradient boosting ottimizzato.

Succede di continuo. Nel ML classico la rappresentazione dei dati conta più della scelta dell'algoritmo. Un modello di prezzi delle case con "metri quadri" e "numero di camere" batte un modello con "indirizzo come stringa grezza", per quanto sofisticato sia l'algoritmo di apprendimento. L'algoritmo può lavorare solo con ciò che gli dai.

Il feature engineering è il processo di trasformare i dati grezzi in rappresentazioni che rendono i pattern più facili da trovare per i modelli. La selezione delle feature è il processo di scartare le feature che aggiungono rumore senza aggiungere segnale. Insieme sono l'attività a più alta leva nel ML classico.

## Il concetto

### La pipeline delle feature

```mermaid
flowchart LR
    A[Raw Data] --> B[Handle Missing Values]
    B --> C[Numerical Transforms]
    B --> D[Categorical Encoding]
    B --> E[Text Features]
    C --> F[Feature Interactions]
    D --> F
    E --> F
    F --> G[Feature Selection]
    G --> H[Model-Ready Data]
```

### Feature numeriche

I numeri grezzi raramente sono pronti per il modello. Trasformazioni comuni:

**Scalatura:** porta le feature sullo stesso intervallo, così gli algoritmi basati sulla distanza (K-Means, KNN, SVM) trattano tutte le feature allo stesso modo. La scalatura min-max mappa su [0, 1]. La standardizzazione (z-score) mappa su media=0, deviazione standard=1.

**Trasformazione logaritmica:** comprime le distribuzioni asimmetriche a destra (reddito, popolazione, conteggi di parole). Trasforma le relazioni moltiplicative in additive.

**Binning:** converte valori continui in categorie. Utile quando la relazione tra feature e target è non lineare ma a gradini (per esempio le fasce d'età).

**Feature polinomiali:** crea i termini $x^2$, $x^3$, $x_1 x_2$. Permette ai modelli lineari di catturare relazioni non lineari al costo di più feature.

### Feature categoriche

I modelli hanno bisogno di numeri. Le categorie vanno codificate.

**One-hot encoding:** crea una colonna binaria per ogni categoria. "color = red/blue/green" diventa tre colonne: is_red, is_blue, is_green. Funziona bene per feature a bassa cardinalità, ma esplode con molte categorie.

**Label encoding:** mappa ogni categoria a un intero: red=0, blue=1, green=2. Introduce un falso ordinamento (il modello potrebbe pensare che green > blue > red). È appropriato solo per i modelli ad albero, che dividono su singoli valori.

**Target encoding:** sostituisce ogni categoria con la media della variabile target per quella categoria. Potente ma pericoloso: alto rischio di data leakage. Va calcolato solo sui dati di addestramento e poi applicato ai dati di test.

### Feature di testo

**Count vectorizer:** conta quante volte ogni parola compare in un documento. "the cat sat on the mat" diventa {the: 2, cat: 1, sat: 1, on: 1, mat: 1}.

**TF-IDF:** Term Frequency-Inverse Document Frequency. Pesa le parole in base a quanto sono uniche tra i documenti. Le parole comuni come "the" ricevono un peso basso. Le parole rare e distintive ricevono un peso alto.

```math
\begin{aligned}
\text{TF}(\text{word}, \text{doc}) &= \frac{\text{count(word in doc)}}{\text{total words in doc}} \\
\text{IDF}(\text{word}) &= \log \frac{\text{total docs}}{\text{docs containing word}} \\
\text{TF-IDF} &= \text{TF} \cdot \text{IDF}
\end{aligned}
```

### Valori mancanti

I dati reali hanno buchi. Strategie:

- **Eliminare le righe:** solo quando i dati mancanti sono rari e casuali
- **Imputazione con media/mediana:** semplice, mantiene il centro della feature (la mediana è più robusta agli outlier), ma ne riduce la varianza e accumula tutti i valori riempiti su un unico picco, quindi la forma della distribuzione cambia
- **Imputazione con la moda:** per le feature categoriche
- **Colonna indicatrice:** aggiungi una colonna binaria "was_this_missing" prima di imputare. Il fatto stesso che il dato manchi può essere informativo
- **Forward/backward fill:** per i dati di serie temporali

### Interazione tra feature

A volte la relazione sta nella combinazione. "Altezza" e "peso" da soli sono meno predittivi di $\text{BMI} = \text{weight} / \text{height}^2$. Le interazioni tra feature moltiplicano lo spazio delle feature, quindi usa la conoscenza del dominio per scegliere quelle giuste.

### Selezione delle feature

Più feature non è sempre meglio. Le feature irrilevanti aggiungono rumore, aumentano il tempo di addestramento e possono causare overfitting.

**Metodi a filtro (prima del modello):**
- Correlazione: rimuovi le feature altamente correlate tra loro (ridondanti)
- Informazione mutua: misura quanto conoscere una feature riduca l'incertezza sul target
- Soglia di varianza: rimuovi le feature che variano appena

**Metodi wrapper (basati sul modello):**
- Regolarizzazione L1 (Lasso): porta a esattamente zero i pesi delle feature irrilevanti
- Eliminazione ricorsiva delle feature: addestra, rimuovi la feature meno importante, ripeti

**Perché la selezione conta:** un modello con 10 buone feature di solito batte un modello con quelle stesse 10 buone feature più 90 rumorose. Le feature rumorose danno al modello occasioni di andare in overfitting su pattern dei dati di addestramento che non generalizzano.

```figure
feature-scaling
```

## Costruiscilo

### Passo 1: trasformazioni numeriche da zero

```python
import math


def min_max_scale(values):
    min_val = min(values)
    max_val = max(values)
    if max_val == min_val:
        return [0.0] * len(values)
    return [(v - min_val) / (max_val - min_val) for v in values]


def standardize(values):
    n = len(values)
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / n
    std = math.sqrt(variance) if variance > 0 else 1.0
    return [(v - mean) / std for v in values]


def log_transform(values):
    return [math.log(v + 1) for v in values]


def bin_values(values, n_bins=5):
    min_val = min(values)
    max_val = max(values)
    bin_width = (max_val - min_val) / n_bins
    if bin_width == 0:
        return [0] * len(values)
    result = []
    for v in values:
        bin_idx = int((v - min_val) / bin_width)
        bin_idx = min(bin_idx, n_bins - 1)
        result.append(bin_idx)
    return result


def polynomial_features(row, degree=2):
    n = len(row)
    result = list(row)
    if degree >= 2:
        for i in range(n):
            result.append(row[i] ** 2)
        for i in range(n):
            for j in range(i + 1, n):
                result.append(row[i] * row[j])
    return result
```

### Passo 2: codifica categorica da zero

```python
def one_hot_encode(values):
    categories = sorted(set(values))
    cat_to_idx = {cat: i for i, cat in enumerate(categories)}
    n_cats = len(categories)

    encoded = []
    for v in values:
        row = [0] * n_cats
        row[cat_to_idx[v]] = 1
        encoded.append(row)

    return encoded, categories


def label_encode(values):
    categories = sorted(set(values))
    cat_to_int = {cat: i for i, cat in enumerate(categories)}
    return [cat_to_int[v] for v in values], cat_to_int


def target_encode(feature_values, target_values, smoothing=10):
    global_mean = sum(target_values) / len(target_values)

    category_stats = {}
    for feat, target in zip(feature_values, target_values):
        if feat not in category_stats:
            category_stats[feat] = {"sum": 0.0, "count": 0}
        category_stats[feat]["sum"] += target
        category_stats[feat]["count"] += 1

    encoding = {}
    for cat, stats in category_stats.items():
        cat_mean = stats["sum"] / stats["count"]
        weight = stats["count"] / (stats["count"] + smoothing)
        encoding[cat] = weight * cat_mean + (1 - weight) * global_mean

    return [encoding[v] for v in feature_values], encoding
```

### Passo 3: feature di testo da zero

```python
def count_vectorize(documents):
    vocab = {}
    idx = 0
    for doc in documents:
        for word in doc.lower().split():
            if word not in vocab:
                vocab[word] = idx
                idx += 1

    vectors = []
    for doc in documents:
        vec = [0] * len(vocab)
        for word in doc.lower().split():
            vec[vocab[word]] += 1
        vectors.append(vec)

    return vectors, vocab


def tfidf(documents):
    n_docs = len(documents)

    vocab = {}
    idx = 0
    for doc in documents:
        for word in doc.lower().split():
            if word not in vocab:
                vocab[word] = idx
                idx += 1

    doc_freq = {}
    for doc in documents:
        seen = set()
        for word in doc.lower().split():
            if word not in seen:
                doc_freq[word] = doc_freq.get(word, 0) + 1
                seen.add(word)

    vectors = []
    for doc in documents:
        words = doc.lower().split()
        word_count = len(words)
        tf_map = {}
        for word in words:
            tf_map[word] = tf_map.get(word, 0) + 1

        vec = [0.0] * len(vocab)
        for word, count in tf_map.items():
            tf = count / word_count
            idf = math.log(n_docs / doc_freq[word])
            vec[vocab[word]] = tf * idf
        vectors.append(vec)

    return vectors, vocab
```

### Passo 4: imputazione dei valori mancanti da zero

```python
def impute_mean(values):
    present = [v for v in values if v is not None]
    if not present:
        return [0.0] * len(values), 0.0
    mean = sum(present) / len(present)
    return [v if v is not None else mean for v in values], mean


def impute_median(values):
    present = sorted(v for v in values if v is not None)
    if not present:
        return [0.0] * len(values), 0.0
    n = len(present)
    if n % 2 == 0:
        median = (present[n // 2 - 1] + present[n // 2]) / 2
    else:
        median = present[n // 2]
    return [v if v is not None else median for v in values], median


def impute_mode(values):
    present = [v for v in values if v is not None]
    if not present:
        return values, None
    counts = {}
    for v in present:
        counts[v] = counts.get(v, 0) + 1
    mode = max(counts, key=counts.get)
    return [v if v is not None else mode for v in values], mode


def add_missing_indicator(values):
    return [0 if v is not None else 1 for v in values]
```

### Passo 5: selezione delle feature da zero

```python
def correlation(x, y):
    n = len(x)
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y)) / n
    std_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x) / n)
    std_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y) / n)
    if std_x == 0 or std_y == 0:
        return 0.0
    return cov / (std_x * std_y)


def mutual_information(feature, target, n_bins=10):
    feat_min = min(feature)
    feat_max = max(feature)
    bin_width = (feat_max - feat_min) / n_bins if feat_max != feat_min else 1.0
    feat_binned = [
        min(int((f - feat_min) / bin_width), n_bins - 1) for f in feature
    ]

    n = len(feature)
    target_classes = sorted(set(target))

    feat_bins = sorted(set(feat_binned))
    p_feat = {}
    for b in feat_bins:
        p_feat[b] = feat_binned.count(b) / n

    p_target = {}
    for t in target_classes:
        p_target[t] = target.count(t) / n

    mi = 0.0
    for b in feat_bins:
        for t in target_classes:
            joint_count = sum(
                1 for fb, tv in zip(feat_binned, target) if fb == b and tv == t
            )
            p_joint = joint_count / n
            if p_joint > 0:
                mi += p_joint * math.log(p_joint / (p_feat[b] * p_target[t]))

    return mi


def variance_threshold(features, threshold=0.01):
    n_features = len(features[0])
    n_samples = len(features)
    selected = []

    for j in range(n_features):
        col = [features[i][j] for i in range(n_samples)]
        mean = sum(col) / n_samples
        var = sum((v - mean) ** 2 for v in col) / n_samples
        if var >= threshold:
            selected.append(j)

    return selected


def remove_correlated(features, threshold=0.9):
    n_features = len(features[0])
    n_samples = len(features)

    to_remove = set()
    for i in range(n_features):
        if i in to_remove:
            continue
        col_i = [features[r][i] for r in range(n_samples)]
        for j in range(i + 1, n_features):
            if j in to_remove:
                continue
            col_j = [features[r][j] for r in range(n_samples)]
            corr = abs(correlation(col_i, col_j))
            if corr >= threshold:
                to_remove.add(j)

    return [i for i in range(n_features) if i not in to_remove]
```

### Passo 6: pipeline completa e demo

```python
import random


def make_housing_data(n=200, seed=42):
    random.seed(seed)
    data = []
    for _ in range(n):
        sqft = random.uniform(500, 5000)
        bedrooms = random.choice([1, 2, 3, 4, 5])
        age = random.uniform(0, 50)
        neighborhood = random.choice(["downtown", "suburbs", "rural"])
        has_pool = random.choice([True, False])

        sqft_with_missing = sqft if random.random() > 0.05 else None
        age_with_missing = age if random.random() > 0.08 else None

        price = (
            50 * sqft
            + 20000 * bedrooms
            - 1000 * age
            + (50000 if neighborhood == "downtown" else 10000 if neighborhood == "suburbs" else 0)
            + (15000 if has_pool else 0)
            + random.gauss(0, 20000)
        )

        data.append({
            "sqft": sqft_with_missing,
            "bedrooms": bedrooms,
            "age": age_with_missing,
            "neighborhood": neighborhood,
            "has_pool": has_pool,
            "price": price,
        })
    return data


if __name__ == "__main__":
    data = make_housing_data(200)

    print("=== Raw Data Sample ===")
    for row in data[:3]:
        print(f"  {row}")

    sqft_raw = [d["sqft"] for d in data]
    age_raw = [d["age"] for d in data]
    prices = [d["price"] for d in data]

    print("\n=== Missing Value Handling ===")
    sqft_missing = sum(1 for v in sqft_raw if v is None)
    age_missing = sum(1 for v in age_raw if v is None)
    print(f"  sqft missing: {sqft_missing}/{len(sqft_raw)}")
    print(f"  age missing: {age_missing}/{len(age_raw)}")

    sqft_indicator = add_missing_indicator(sqft_raw)
    age_indicator = add_missing_indicator(age_raw)
    sqft_imputed, sqft_fill = impute_median(sqft_raw)
    age_imputed, age_fill = impute_mean(age_raw)
    print(f"  sqft filled with median: {sqft_fill:.0f}")
    print(f"  age filled with mean: {age_fill:.1f}")

    print("\n=== Numerical Transforms ===")
    sqft_scaled = standardize(sqft_imputed)
    age_scaled = min_max_scale(age_imputed)
    sqft_log = log_transform(sqft_imputed)
    age_binned = bin_values(age_imputed, n_bins=5)
    print(f"  sqft standardized: mean={sum(sqft_scaled)/len(sqft_scaled):.4f}, std={math.sqrt(sum(v**2 for v in sqft_scaled)/len(sqft_scaled)):.4f}")
    print(f"  age min-max: [{min(age_scaled):.2f}, {max(age_scaled):.2f}]")
    print(f"  age bins: {sorted(set(age_binned))}")

    print("\n=== Categorical Encoding ===")
    neighborhoods = [d["neighborhood"] for d in data]

    ohe, ohe_cats = one_hot_encode(neighborhoods)
    print(f"  One-hot categories: {ohe_cats}")
    print(f"  Sample encoding: {neighborhoods[0]} -> {ohe[0]}")

    le, le_map = label_encode(neighborhoods)
    print(f"  Label encoding map: {le_map}")

    te, te_map = target_encode(neighborhoods, prices, smoothing=10)
    print(f"  Target encoding: {({k: round(v) for k, v in te_map.items()})}")

    print("\n=== Text Features ===")
    descriptions = [
        "large modern house with pool",
        "small cozy cottage near downtown",
        "spacious family home with large yard",
        "modern apartment downtown with view",
        "rustic cabin in rural area",
    ]
    cv, cv_vocab = count_vectorize(descriptions)
    print(f"  Vocabulary size: {len(cv_vocab)}")
    print(f"  Doc 0 non-zero features: {sum(1 for v in cv[0] if v > 0)}")

    tf, tf_vocab = tfidf(descriptions)
    print(f"  TF-IDF vocabulary size: {len(tf_vocab)}")
    top_words = sorted(tf_vocab.keys(), key=lambda w: tf[0][tf_vocab[w]], reverse=True)[:3]
    print(f"  Doc 0 top TF-IDF words: {top_words}")

    print("\n=== Polynomial Features ===")
    sample_row = [sqft_scaled[0], age_scaled[0]]
    poly = polynomial_features(sample_row, degree=2)
    print(f"  Input: {[round(v, 4) for v in sample_row]}")
    print(f"  Polynomial: {[round(v, 4) for v in poly]}")
    print(f"  Features: [x1, x2, x1^2, x2^2, x1*x2]")

    print("\n=== Feature Selection ===")
    feature_matrix = [
        [sqft_scaled[i], age_scaled[i], float(sqft_indicator[i]), float(age_indicator[i])]
        + ohe[i]
        for i in range(len(data))
    ]

    print(f"  Total features: {len(feature_matrix[0])}")

    surviving_var = variance_threshold(feature_matrix, threshold=0.01)
    print(f"  After variance threshold (0.01): {len(surviving_var)} features kept")

    surviving_corr = remove_correlated(feature_matrix, threshold=0.9)
    print(f"  After correlation filter (0.9): {len(surviving_corr)} features kept")

    binary_prices = [1 if p > sum(prices) / len(prices) else 0 for p in prices]
    print("\n  Mutual information with target:")
    feature_names = ["sqft", "age", "sqft_missing", "age_missing"] + [f"neigh_{c}" for c in ohe_cats]
    for j in range(len(feature_matrix[0])):
        col = [feature_matrix[i][j] for i in range(len(feature_matrix))]
        mi = mutual_information(col, binary_prices, n_bins=10)
        print(f"    {feature_names[j]}: MI={mi:.4f}")

    print("\n  Correlation with price:")
    for j in range(len(feature_matrix[0])):
        col = [feature_matrix[i][j] for i in range(len(feature_matrix))]
        corr = correlation(col, prices)
        print(f"    {feature_names[j]}: r={corr:.4f}")
```

## Usalo

Con scikit-learn queste trasformazioni sono pipeline componibili:

```python
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif, VarianceThreshold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("encoder", OneHotEncoder(sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, ["sqft", "age"]),
    ("cat", categorical_pipe, ["neighborhood"]),
])
```

Le versioni da zero mostrano esattamente che cosa succede dentro ogni trasformazione. Le versioni delle librerie aggiungono la gestione dei casi limite, il supporto alle matrici sparse e la composizione di pipeline, ma la matematica è la stessa.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-feature-engineer.md` - un prompt per progettare in modo sistematico le feature a partire dai dati grezzi

## Esercizi

1. Aggiungi alle trasformazioni numeriche la scalatura robusta (con mediana e scarto interquartile al posto di media e deviazione standard). Confrontala con la scalatura standard su dati con outlier estremi.
2. Implementa il target encoding leave-one-out: per ogni riga calcola la media del target escludendo il valore target della riga stessa. Mostra come questo riduca l'overfitting rispetto al target encoding naive.
3. Costruisci una pipeline automatica di selezione delle feature che combini soglia di varianza, filtro per correlazione e ranking per informazione mutua. Applicala al dataset delle case e confronta le prestazioni del modello (usa una semplice regressione lineare) con tutte le feature rispetto a quelle selezionate.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Feature engineering | "Creare nuove colonne" | Trasformare i dati grezzi in rappresentazioni che rendono visibili i pattern al modello |
| Standardization | "Renderlo normale" | Sottrarre la media e dividere per la deviazione standard, in modo che la feature abbia media=0 e std=1 |
| One-hot encoding | "Creare variabili dummy" | Creare una colonna binaria per categoria, in cui per ogni riga esattamente una colonna vale 1 |
| Target encoding | "Usare la risposta per codificare" | Sostituire ogni categoria con il valore medio del target per quella categoria, con smoothing per evitare l'overfitting |
| TF-IDF | "Conteggi di parole sofisticati" | Term Frequency per Inverse Document Frequency: parole pesate in base a quanto sono distintive nel corpus |
| Imputation | "Riempire i vuoti" | Sostituire i valori mancanti con valori stimati (media, mediana, moda o predetti da un modello) |
| Feature selection | "Buttare via le colonne cattive" | Rimuovere le feature che aggiungono rumore o ridondanza, tenendo solo quelle con segnale sul target |
| Mutual information | "Quanto una cosa dice di un'altra" | Una misura della riduzione di incertezza sulla variabile Y ottenuta osservando la variabile X |
| Data leakage | "Barare senza volerlo" | Usare in addestramento informazioni che non sarebbero disponibili al momento della predizione, ottenendo risultati falsamente ottimistici |

## Letture consigliate

- [Feature Engineering and Selection (Max Kuhn & Kjell Johnson)](http://www.feat.engineering/) - libro online gratuito che copre l'intero panorama del feature engineering
- [scikit-learn Preprocessing Guide](https://scikit-learn.org/stable/modules/preprocessing.html) - riferimento pratico per tutte le trasformazioni standard
- [Target Encoding Done Right (Micci-Barreca, 2001)](https://dl.acm.org/doi/10.1145/507533.507538) - il paper originale sul target encoding con smoothing
