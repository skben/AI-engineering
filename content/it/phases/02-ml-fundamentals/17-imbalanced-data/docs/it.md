# Gestire i dati sbilanciati

> Quando il 99% dei tuoi dati è "normale", l'accuratezza è una bugia.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 2, Lessons 01-09 (especially evaluation metrics)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare SMOTE da zero e spiegare in che cosa l'oversampling sintetico differisce dalla duplicazione casuale
- Valutare i classificatori su dati sbilanciati con F1, AUPRC e coefficiente di correlazione di Matthews invece che con l'accuratezza
- Confrontare pesi di classe, ottimizzazione della soglia e strategie di ricampionamento, e scegliere l'approccio giusto per un dato rapporto di sbilanciamento
- Costruire una pipeline completa per dati sbilanciati che combini SMOTE, pesi di classe e ottimizzazione della soglia

## Il problema

Costruisci un modello per il rilevamento delle frodi. Ottiene il 99.9% di accuratezza. Festeggi. Poi ti accorgi che predice "non frode" per ogni singola transazione.

Non è un bug. È la cosa razionale da fare quando solo lo 0.1% delle transazioni è fraudolento. Il modello impara che indovinare sempre la classe maggioritaria minimizza l'errore complessivo. È tecnicamente corretto e completamente inutile.

Succede ovunque la classificazione conti davvero. Diagnosi di malattie: 1% di positivi. Intrusioni di rete: 0.01% di attacchi. Difetti di produzione: 0.5% di pezzi difettosi. Filtro antispam: 20% di spam. Previsione del churn: 5% di clienti che se ne vanno. Più la classe minoritaria è importante, più tende a essere rara.

L'accuratezza fallisce perché tratta tutte le previsioni corrette allo stesso modo. Etichettare correttamente una transazione legittima e individuare correttamente una frode valgono entrambe un punto di accuratezza. Ma individuare le frodi è l'unica ragione per cui il modello esiste. Servono metriche, tecniche e strategie di addestramento che costringano il modello a prestare attenzione alla classe rara ma importante.

## Il concetto

### Perché l'accuratezza fallisce

Considera un dataset di 1000 campioni: 990 negativi, 10 positivi. Un modello che predice sempre negativo:

|  | Predetto positivo | Predetto negativo |
|--|---|---|
| In realtà positivo | 0 (TP) | 10 (FN) |
| In realtà negativo | 0 (FP) | 990 (TN) |

```math
\text{Accuracy} = (0 + 990) / 1000 = 99.0\%
```

Il modello non individua nessuna frode. Nessuna malattia. Nessun difetto. Ma l'accuratezza dice 99%. Per questo l'accuratezza è pericolosa nei problemi sbilanciati.

### Metriche migliori

**Precision** = $\text{TP} / (\text{TP} + \text{FP})$. Di tutto ciò che è stato segnalato come positivo, quanto lo è davvero? Una precision alta significa pochi falsi allarmi.

**Recall** = $\text{TP} / (\text{TP} + \text{FN})$. Di tutto ciò che è davvero positivo, quanto ne abbiamo individuato? Una recall alta significa pochi positivi mancati.

**F1 Score** = $2 \cdot \text{precision} \cdot \text{recall} / (\text{precision} + \text{recall})$. La media armonica. Penalizza lo squilibrio estremo tra precision e recall più di quanto farebbe la media aritmetica.

**F-beta Score** = $(1 + \beta^2) \cdot \text{precision} \cdot \text{recall} / (\beta^2 \cdot \text{precision} + \text{recall})$. Quando $\beta > 1$ conta di più la recall. Quando $\beta < 1$ conta di più la precision. F2 è comune nel rilevamento delle frodi (perdere una frode è peggio di un falso allarme).

**AUPRC** (Area Under Precision-Recall Curve). Come l'AUC-ROC, ma più informativa con dati sbilanciati. Un classificatore casuale ha un AUPRC pari alla frequenza della classe positiva (non 0.5 come per la ROC). Così i miglioramenti si vedono meglio.

**Matthews Correlation Coefficient** = $(\text{TP} \cdot \text{TN} - \text{FP} \cdot \text{FN}) / \sqrt{(\text{TP}+\text{FP})(\text{TP}+\text{FN})(\text{TN}+\text{FP})(\text{TN}+\text{FN})}$. Varia da -1 a +1. Dà un punteggio alto solo quando il modello va bene su entrambe le classi. Resta bilanciato anche quando le classi hanno dimensioni molto diverse.

Per il modello "predici sempre negativo" visto sopra: $\text{precision} = 0/0$ (indefinita, spesso impostata a 0), $\text{recall} = 0/10 = 0$, $\text{F1} = 0$, $\text{MCC} = 0$. Queste metriche identificano correttamente il modello come inutile.

### La pipeline per dati sbilanciati

```mermaid
flowchart TD
    A[Imbalanced Dataset] --> B{Imbalance Ratio?}
    B -->|Mild: 80/20| C[Class Weights]
    B -->|Moderate: 95/5| D[SMOTE + Threshold Tuning]
    B -->|Severe: 99/1| E[SMOTE + Class Weights + Threshold]
    C --> F[Train Model]
    D --> F
    E --> F
    F --> G[Evaluate with F1 / AUPRC / MCC]
    G --> H{Good Enough?}
    H -->|No| I[Try Different Strategy]
    H -->|Yes| J[Deploy with Monitoring]
    I --> B
```

### SMOTE: Synthetic Minority Oversampling Technique

L'oversampling casuale duplica i campioni minoritari esistenti. Funziona, ma rischia l'overfitting perché il modello vede ripetutamente punti identici.

SMOTE crea nuovi campioni minoritari sintetici che sono plausibili ma non sono copie. L'algoritmo:

1. Per ogni campione minoritario $x$, trova i suoi $k$ vicini più prossimi tra gli altri campioni minoritari
2. Scegli un vicino a caso
3. Crea un nuovo campione sul segmento che congiunge $x$ e quel vicino

La formula: `new_sample = x + random(0, 1) * (neighbor - x)`

Interpola tra punti minoritari reali, creando campioni nella stessa regione dello spazio delle feature senza limitarsi a copiare i dati esistenti.

```mermaid
flowchart LR
    subgraph Original["Original Minority Points"]
        P1["x1 (1.0, 2.0)"]
        P2["x2 (1.5, 2.5)"]
        P3["x3 (2.0, 1.5)"]
    end
    subgraph SMOTE["SMOTE Generation"]
        direction TB
        S1["Pick x1, neighbor x2"]
        S2["random t = 0.4"]
        S3["new = x1 + 0.4*(x2-x1)"]
        S4["new = (1.2, 2.2)"]
        S1 --> S2 --> S3 --> S4
    end
    Original --> SMOTE
    subgraph Result["Augmented Set"]
        R1["x1 (1.0, 2.0)"]
        R2["x2 (1.5, 2.5)"]
        R3["x3 (2.0, 1.5)"]
        R4["synthetic (1.2, 2.2)"]
    end
    SMOTE --> Result
```

### Confronto tra strategie di campionamento

**Oversampling casuale**: duplica i campioni minoritari fino a eguagliare il numero della classe maggioritaria.
- Pro: semplice, nessuna perdita di informazione
- Contro: i duplicati esatti causano overfitting e allungano i tempi di addestramento

**Undersampling casuale**: rimuove campioni maggioritari fino a eguagliare il numero della classe minoritaria.
- Pro: addestramento veloce, semplice
- Contro: scarta dati maggioritari potenzialmente utili, varianza più alta

**SMOTE**: crea campioni minoritari sintetici tramite interpolazione.
- Pro: genera nuovi punti dati, riduce l'overfitting rispetto all'oversampling casuale
- Contro: può creare campioni rumorosi vicino al confine decisionale e non tiene conto della distribuzione della classe maggioritaria

| Strategia | Dati modificati | Rischio | Quando usarla |
|----------|-------------|------|-------------|
| Oversample | Minoranza duplicata | Overfitting | Dataset piccoli, sbilanciamento moderato |
| Undersample | Maggioranza rimossa | Perdita di informazione | Dataset grandi, addestramento veloce desiderato |
| SMOTE | Minoranza sintetica aggiunta | Rumore al confine | Sbilanciamento moderato, abbastanza campioni minoritari per il k-NN |

### Pesi di classe

Invece di cambiare i dati, cambia il modo in cui il modello tratta gli errori. Assegna un peso maggiore alla classificazione errata della classe minoritaria.

Per un problema binario con 950 campioni negativi e 50 positivi:
- Peso della classe negativa = $n_{\text{samples}} / (2 \cdot n_{\text{negative}}) = 1000 / (2 \cdot 950) = 0.526$
- Peso della classe positiva = $n_{\text{samples}} / (2 \cdot n_{\text{positive}}) = 1000 / (2 \cdot 50) = 10.0$

La classe positiva ha un peso 19 volte maggiore. Sbagliare un campione positivo costa quanto sbagliarne 19 negativi. Il modello è costretto a prestare attenzione alla classe minoritaria.

Nella regressione logistica questo modifica la funzione di loss:

```math
\text{weighted\_loss} = -\sum \bigl( w_i \cdot [y_i \log(p_i) + (1-y_i) \log(1-p_i)] \bigr)
```

dove $w_i$ dipende dalla classe del campione $i$.

In valore atteso, i pesi di classe sono matematicamente equivalenti all'oversampling, ma senza creare nuovi punti dati. Sono quindi più veloci ed evitano il rischio di overfitting dei campioni duplicati.

### Ottimizzazione della soglia

La maggior parte dei classificatori restituisce una probabilità. La soglia predefinita è 0.5: se $P(\text{positive}) \ge 0.5$, predici positivo. Ma 0.5 è arbitrario. Quando le classi sono sbilanciate, la soglia ottimale è di solito molto più bassa.

Il processo:
1. Addestra un modello
2. Ottieni le probabilità previste sul validation set
3. Fai variare le soglie da 0.0 a 1.0
4. Calcola F1 (o la metrica che hai scelto) a ogni soglia
5. Scegli la soglia che massimizza la tua metrica

```mermaid
flowchart LR
    A[Model] --> B[Predict Probabilities]
    B --> C[Sweep Thresholds 0.0 to 1.0]
    C --> D[Compute F1 at Each]
    D --> E[Pick Best Threshold]
    E --> F[Use in Production]
```

Un modello potrebbe restituire $P(\text{fraud}) = 0.15$ per una transazione fraudolenta. Con soglia 0.5 viene classificata come non frode. Con soglia 0.10 viene individuata correttamente. La calibrazione delle probabilità conta meno del ranking: finché le frodi ricevono probabilità più alte delle non frodi, esiste una soglia che le separa.

### Apprendimento sensibile al costo

Generalizzazione dei pesi di classe. Invece di costi uniformi, si assegnano costi specifici di classificazione errata:

| | Predetto positivo | Predetto negativo |
|--|---|---|
| In realtà positivo | 0 (corretto) | $C_{\text{FN}} = 100$ |
| In realtà negativo | $C_{\text{FP}} = 1$ | 0 (corretto) |

Perdere una transazione fraudolenta (FN) costa 100 volte più di un falso allarme (FP). Il modello ottimizza il costo totale, non il numero totale di errori.

È l'approccio più rigoroso quando puoi stimare i costi reali. Una diagnosi di cancro mancata ha un costo molto diverso da un falso allarme che porta a una biopsia in più. Rendere espliciti questi costi impone i compromessi giusti.

### Diagramma decisionale

```mermaid
flowchart TD
    A[Start: Imbalanced Dataset] --> B{How imbalanced?}
    B -->|"< 70/30"| C["Mild: try class weights first"]
    B -->|"70/30 to 95/5"| D["Moderate: SMOTE + class weights"]
    B -->|"> 95/5"| E["Severe: combine multiple strategies"]
    C --> F{Enough data?}
    D --> F
    E --> F
    F -->|"< 1000 samples"| G["Oversample or SMOTE, avoid undersampling"]
    F -->|"1000-10000"| H["SMOTE + threshold tuning"]
    F -->|"> 10000"| I["Undersampling OK, or class weights"]
    G --> J[Train + Evaluate with F1/AUPRC]
    H --> J
    I --> J
    J --> K{Recall high enough?}
    K -->|No| L[Lower threshold]
    K -->|Yes| M{Precision acceptable?}
    M -->|No| N[Raise threshold or add features]
    M -->|Yes| O[Ship it]
```

```figure
class-imbalance
```

## Costruiscilo

### Passo 1: genera un dataset sbilanciato

```python
import numpy as np


def make_imbalanced_data(n_majority=950, n_minority=50, seed=42):
    rng = np.random.RandomState(seed)

    X_maj = rng.randn(n_majority, 2) * 1.0 + np.array([0.0, 0.0])
    X_min = rng.randn(n_minority, 2) * 0.8 + np.array([2.5, 2.5])

    X = np.vstack([X_maj, X_min])
    y = np.concatenate([np.zeros(n_majority), np.ones(n_minority)])

    shuffle_idx = rng.permutation(len(y))
    return X[shuffle_idx], y[shuffle_idx]
```

### Passo 2: SMOTE da zero

```python
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def find_k_neighbors(X, idx, k):
    distances = []
    for i in range(len(X)):
        if i == idx:
            continue
        d = euclidean_distance(X[idx], X[i])
        distances.append((i, d))
    distances.sort(key=lambda x: x[1])
    return [d[0] for d in distances[:k]]


def smote(X_minority, k=5, n_synthetic=100, seed=42):
    rng = np.random.RandomState(seed)
    n_samples = len(X_minority)
    k = min(k, n_samples - 1)
    synthetic = []

    for _ in range(n_synthetic):
        idx = rng.randint(0, n_samples)
        neighbors = find_k_neighbors(X_minority, idx, k)
        neighbor_idx = neighbors[rng.randint(0, len(neighbors))]
        t = rng.random()
        new_point = X_minority[idx] + t * (X_minority[neighbor_idx] - X_minority[idx])
        synthetic.append(new_point)

    return np.array(synthetic)
```

### Passo 3: oversampling e undersampling casuali

```python
def random_oversample(X, y, seed=42):
    rng = np.random.RandomState(seed)
    classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()

    X_resampled = list(X)
    y_resampled = list(y)

    for cls, count in zip(classes, counts):
        if count < max_count:
            cls_indices = np.where(y == cls)[0]
            n_needed = max_count - count
            chosen = rng.choice(cls_indices, size=n_needed, replace=True)
            X_resampled.extend(X[chosen])
            y_resampled.extend(y[chosen])

    X_out = np.array(X_resampled)
    y_out = np.array(y_resampled)
    shuffle = rng.permutation(len(y_out))
    return X_out[shuffle], y_out[shuffle]


def random_undersample(X, y, seed=42):
    rng = np.random.RandomState(seed)
    classes, counts = np.unique(y, return_counts=True)
    min_count = counts.min()

    X_resampled = []
    y_resampled = []

    for cls in classes:
        cls_indices = np.where(y == cls)[0]
        chosen = rng.choice(cls_indices, size=min_count, replace=False)
        X_resampled.extend(X[chosen])
        y_resampled.extend(y[chosen])

    X_out = np.array(X_resampled)
    y_out = np.array(y_resampled)
    shuffle = rng.permutation(len(y_out))
    return X_out[shuffle], y_out[shuffle]
```

### Passo 4: regressione logistica con pesi di classe

```python
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def logistic_regression_weighted(X, y, weights, lr=0.01, epochs=200):
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0

    for _ in range(epochs):
        z = X @ w + b
        pred = sigmoid(z)
        error = pred - y
        weighted_error = error * weights

        gradient_w = (X.T @ weighted_error) / n_samples
        gradient_b = np.mean(weighted_error)

        w -= lr * gradient_w
        b -= lr * gradient_b

    return w, b


def compute_class_weights(y):
    classes, counts = np.unique(y, return_counts=True)
    n_samples = len(y)
    n_classes = len(classes)
    weight_map = {}
    for cls, count in zip(classes, counts):
        weight_map[cls] = n_samples / (n_classes * count)
    return np.array([weight_map[yi] for yi in y])
```

### Passo 5: ottimizzazione della soglia

```python
def find_optimal_threshold(y_true, y_probs, metric="f1"):
    best_threshold = 0.5
    best_score = -1.0

    for threshold in np.arange(0.05, 0.96, 0.01):
        y_pred = (y_probs >= threshold).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))

        if metric == "f1":
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        elif metric == "recall":
            score = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        elif metric == "precision":
            score = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return best_threshold, best_score
```

### Passo 6: funzioni di valutazione

```python
def confusion_matrix_values(y_true, y_pred):
    tp = np.sum((y_pred == 1) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    return tp, tn, fp, fn


def compute_metrics(y_true, y_pred):
    tp, tn, fp, fn = confusion_matrix_values(y_true, y_pred)
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc,
    }
```

### Passo 7: confronta tutti gli approcci

```python
X, y = make_imbalanced_data(950, 50, seed=42)
split = int(0.8 * len(y))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Baseline: no treatment
w_base, b_base = logistic_regression_weighted(
    X_train, y_train, np.ones(len(y_train)), lr=0.1, epochs=300
)
probs_base = sigmoid(X_test @ w_base + b_base)
preds_base = (probs_base >= 0.5).astype(int)

# Oversampled
X_over, y_over = random_oversample(X_train, y_train)
w_over, b_over = logistic_regression_weighted(
    X_over, y_over, np.ones(len(y_over)), lr=0.1, epochs=300
)
preds_over = (sigmoid(X_test @ w_over + b_over) >= 0.5).astype(int)

# SMOTE
minority_mask = y_train == 1
X_minority = X_train[minority_mask]
synthetic = smote(X_minority, k=5, n_synthetic=len(y_train) - 2 * int(minority_mask.sum()))
X_smote = np.vstack([X_train, synthetic])
y_smote = np.concatenate([y_train, np.ones(len(synthetic))])
w_sm, b_sm = logistic_regression_weighted(
    X_smote, y_smote, np.ones(len(y_smote)), lr=0.1, epochs=300
)
preds_smote = (sigmoid(X_test @ w_sm + b_sm) >= 0.5).astype(int)

# Class weights
sample_weights = compute_class_weights(y_train)
w_cw, b_cw = logistic_regression_weighted(
    X_train, y_train, sample_weights, lr=0.1, epochs=300
)
probs_cw = sigmoid(X_test @ w_cw + b_cw)
preds_cw = (probs_cw >= 0.5).astype(int)

# Threshold tuning (tune on a validation slice of the training set, not the test set)
val_split = int(0.75 * len(y_train))
X_tr, X_val = X_train[:val_split], X_train[val_split:]
y_tr, y_val = y_train[:val_split], y_train[val_split:]
w_val, b_val = logistic_regression_weighted(
    X_tr, y_tr, compute_class_weights(y_tr), lr=0.1, epochs=300
)
probs_val = sigmoid(X_val @ w_val + b_val)
best_thresh, best_f1 = find_optimal_threshold(y_val, probs_val, metric="f1")
preds_thresh = (probs_cw >= best_thresh).astype(int)
```

Il file di codice esegue tutto questo in un unico script e stampa i risultati.

## Usalo

Con scikit-learn e imbalanced-learn queste tecniche si usano in una riga:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y)

model_weighted = LogisticRegression(class_weight="balanced")
model_weighted.fit(X_train, y_train)
print(classification_report(y_test, model_weighted.predict(X_test)))

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
model_smote = LogisticRegression()
model_smote.fit(X_resampled, y_resampled)
print(classification_report(y_test, model_smote.predict(X_test)))

pipeline = Pipeline([
    ("smote", SMOTE()),
    ("model", LogisticRegression(class_weight="balanced")),
])
pipeline.fit(X_train, y_train)
print(classification_report(y_test, pipeline.predict(X_test)))
```

Le implementazioni da zero mostrano esattamente che cosa fa ciascuna tecnica. SMOTE è solo interpolazione k-NN sulla classe minoritaria. I pesi di classe moltiplicano la loss. L'ottimizzazione della soglia è un ciclo for sui valori di cutoff. Nessuna magia.

## Mettilo in produzione

Questa lezione produce:
- `outputs/skill-imbalanced-data.md`: una checklist decisionale per gestire i problemi di classificazione sbilanciata

## Esercizi

1. **Borderline-SMOTE**: modifica l'implementazione di SMOTE in modo che generi campioni sintetici solo per i punti minoritari vicini al confine decisionale (quelli i cui k vicini più prossimi includono campioni della classe maggioritaria). Confronta i risultati con SMOTE standard su un dataset in cui le classi si sovrappongono.

2. **Ottimizzazione con matrice dei costi**: implementa un apprendimento sensibile al costo in cui la matrice dei costi sia un parametro. Crea una funzione che prenda una matrice dei costi e restituisca le previsioni ottimali che minimizzano il costo atteso. Prova con diversi rapporti di costo (1:10, 1:100, 1:1000) e traccia come cambia il compromesso precision-recall.

3. **Calibrazione della soglia**: implementa il Platt scaling (addestra una regressione logistica sugli output grezzi del modello per produrre probabilità calibrate). Confronta la curva precision-recall prima e dopo la calibrazione. Mostra che la calibrazione non cambia il ranking (l'AUC resta invariata) ma rende le probabilità più significative.

4. **Ensemble con balanced bagging**: addestra più modelli, ciascuno su un campione bootstrap bilanciato (tutta la minoranza + un sottoinsieme casuale della maggioranza). Fai la media delle loro previsioni. Confronta questo approccio con un singolo modello con SMOTE. Misura sia le prestazioni sia la varianza tra le esecuzioni.

5. **Esperimento sul rapporto di sbilanciamento**: prendi un dataset bilanciato e aumenta progressivamente il rapporto di sbilanciamento (50/50, 70/30, 90/10, 95/5, 99/1). Per ogni rapporto, addestra con e senza SMOTE. Traccia F1 in funzione del rapporto di sbilanciamento per entrambi gli approcci. A quale rapporto SMOTE inizia a fare una differenza significativa?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Class imbalance (sbilanciamento delle classi) | "Una classe ha molti più campioni" | La distribuzione delle classi nel dataset è fortemente sbilanciata, e questo porta i modelli a favorire la classe maggioritaria |
| SMOTE | "Oversampling sintetico" | Crea nuovi campioni minoritari interpolando tra campioni minoritari esistenti e i loro k vicini minoritari più prossimi |
| Pesi di classe | "Rendere più costosi gli errori sulle classi rare" | Moltiplicare la funzione di loss per pesi specifici di classe, così che il modello penalizzi di più gli errori sulla minoranza |
| Ottimizzazione della soglia | "Spostare il confine decisionale" | Cambiare la soglia di probabilità per la classificazione dal valore predefinito 0.5 a un valore che ottimizza la metrica desiderata |
| Compromesso precision-recall | "Non puoi avere entrambe" | Abbassare la soglia individua più positivi (recall più alta) ma segnala anche più falsi positivi (precision più bassa), e viceversa |
| AUPRC | "Area sotto la curva PR" | Riassume la curva precision-recall in un solo numero; più informativa dell'AUC-ROC quando le classi sono molto sbilanciate |
| Matthews Correlation Coefficient | "La metrica bilanciata" | Una correlazione tra etichette previste e reali che dà un punteggio alto solo quando il modello va bene su entrambe le classi |
| Apprendimento sensibile al costo | "Errori diversi costano cifre diverse" | Incorporare nell'obiettivo di addestramento i costi reali di classificazione errata, così che il modello ottimizzi il costo totale, non il numero di errori |
| Oversampling casuale | "Duplicare la minoranza" | Ripetere campioni della classe minoritaria per bilanciare i conteggi; semplice ma rischia l'overfitting sui punti duplicati |

## Letture consigliate

- [SMOTE: Synthetic Minority Over-sampling Technique (Chawla et al., 2002)](https://arxiv.org/abs/1106.1813): il paper originale su SMOTE, ancora il lavoro più citato sull'apprendimento con dati sbilanciati
- [Learning from Imbalanced Data (He & Garcia, 2009)](https://ieeexplore.ieee.org/document/5128907): ampia rassegna di approcci basati su campionamento, sensibili al costo e algoritmici
- [imbalanced-learn documentation](https://imbalanced-learn.org/stable/): libreria Python con varianti di SMOTE, strategie di undersampling e integrazione nelle pipeline
- [The Precision-Recall Plot Is More Informative than the ROC Plot (Saito & Rehmsmeier, 2015)](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432): quando e perché preferire le curve PR alle curve ROC nei problemi sbilanciati
