# Regressione logistica

> La regressione logistica piega una retta in una curva a S per rispondere con delle probabilità a domande sì/no.

**Type:** Build
**Languages:** Python, Julia, Rust
**Prerequisites:** Phase 2 Lesson 1-2 (What Is ML, Linear Regression)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare la regressione logistica da zero usando la funzione sigmoide e la loss di entropia incrociata binaria
- Calcolare e interpretare precision, recall, F1 score e matrice di confusione per la classificazione binaria
- Spiegare perché l'MSE fallisce nella classificazione e perché l'entropia incrociata binaria produce una superficie di costo convessa
- Costruire un modello di regressione softmax per la classificazione multiclasse e valutare i compromessi della scelta della soglia

## Il problema

Vuoi prevedere se un tumore è maligno o benigno a partire dalla sua dimensione. Provi la regressione lineare. Restituisce numeri come 0.3, 1.7 o -0.5. Che cosa significano? 1.7 vuol dire "molto maligno"? -0.5 vuol dire "molto benigno"? La regressione lineare produce numeri non limitati. La classificazione ha bisogno di probabilità comprese tra 0 e 1 e di una decisione netta: sì o no.

La regressione logistica risolve il problema. Prende la stessa combinazione lineare ($wx + b$) e la fa passare attraverso la funzione sigmoide, che schiaccia qualsiasi numero nell'intervallo (0, 1). L'output è una probabilità. Fissi una soglia (di solito 0.5) e prendi una decisione.

È uno degli algoritmi più usati nella pratica. Nonostante il nome, la regressione logistica è un algoritmo di classificazione, non di regressione. Il nome deriva dalla funzione logistica (sigmoide) che usa.

## Il concetto

### Perché la regressione lineare fallisce nella classificazione

Immagina di prevedere promosso/bocciato (1/0) in base alle ore di studio. La regressione lineare adatta una retta ai dati:

```
hours:  1   2   3   4   5   6   7   8   9   10
actual: 0   0   0   0   1   1   1   1   1   1
```

Un adattamento lineare potrebbe produrre previsioni come -0.2 all'ora 1 e 1.3 all'ora 10. Questi valori non sono probabilità: scendono sotto 0 e salgono sopra 1. Peggio ancora, un singolo outlier (qualcuno che ha studiato 50 ore) trascinerebbe l'intera retta e cambierebbe le previsioni per tutti.

La classificazione ha bisogno di una funzione che:
- Restituisca valori tra 0 e 1 (probabilità)
- Crei una transizione netta (un confine di decisione)
- Non venga distorta da outlier lontani dal confine

### La funzione sigmoide

La funzione sigmoide fa esattamente questo:

```math
\sigma(z) = \frac{1}{1 + e^{-z}}
```

Proprietà:
- Quando $z$ è grande e positivo, $\sigma(z)$ tende a 1
- Quando $z$ è grande e negativo, $\sigma(z)$ tende a 0
- Quando $z = 0$, $\sigma(z) = 0.5$
- L'output è sempre compreso tra 0 e 1
- La funzione è liscia e differenziabile ovunque

La derivata ha una forma comoda: $\sigma'(z) = \sigma(z) (1 - \sigma(z))$. Questo rende efficiente il calcolo del gradiente.

### Regressione logistica = modello lineare + sigmoide

Il modello calcola $z = wx + b$ (come nella regressione lineare), poi applica la sigmoide:

```mermaid
flowchart LR
    X[Input features x] --> L["Linear: z = wx + b"]
    L --> S["Sigmoid: p = 1/(1+e^-z)"]
    S --> D{"p >= 0.5?"}
    D -->|Yes| P[Predict 1]
    D -->|No| N[Predict 0]
```

L'output $p$ si interpreta come $P(y=1 \mid x)$, la probabilità che l'input appartenga alla classe 1. Il confine di decisione è dove $wx + b = 0$, il che rende l'output della sigmoide esattamente 0.5.

### Loss di entropia incrociata binaria

Non puoi usare l'MSE per la regressione logistica. L'MSE combinato con la sigmoide crea una superficie di costo non convessa con molti minimi locali. Usa invece l'entropia incrociata binaria (binary cross-entropy, o log loss):

```math
\text{Loss} = -\frac{1}{n} \sum \left( y \log(p) + (1-y) \log(1-p) \right)
```

Perché funziona:
- Quando $y=1$ e $p$ è vicino a 1: $\log(1) = 0$, quindi la loss è vicina a 0 (corretto, costo basso)
- Quando $y=1$ e $p$ è vicino a 0: $\log(0)$ tende a meno infinito, quindi la loss è enorme (sbagliato, costo alto)
- Quando $y=0$ e $p$ è vicino a 0: $\log(1) = 0$, quindi la loss è vicina a 0 (corretto, costo basso)
- Quando $y=0$ e $p$ è vicino a 1: $\log(0)$ tende a meno infinito, quindi la loss è enorme (sbagliato, costo alto)

Per la regressione logistica questa funzione di loss è convessa: ogni minimo locale è un minimo globale e la discesa del gradiente non può restare bloccata in uno cattivo. Su dati perfettamente separabili la loss continua a scendere man mano che i pesi crescono, quindi non esiste un minimo finito; la regolarizzazione L2 risolve il problema e rende il minimo unico.

### Discesa del gradiente per la regressione logistica

I gradienti dell'entropia incrociata binaria con la sigmoide hanno una forma pulita:

```math
\begin{aligned}
\frac{\partial L}{\partial w} &= \frac{1}{n} \sum (p - y) \, x \\
\frac{\partial L}{\partial b} &= \frac{1}{n} \sum (p - y)
\end{aligned}
```

Sembrano identici ai gradienti della regressione lineare. La differenza è che $p = \sigma(wx + b)$ invece di $p = wx + b$. La sigmoide introduce la non linearità, ma la regola di aggiornamento del gradiente resta la stessa.

```mermaid
flowchart TD
    A[Initialize w=0, b=0] --> B[Forward pass: z = wx+b, p = sigmoid z]
    B --> C[Compute loss: binary cross-entropy]
    C --> D["Compute gradients: dw = (1/n) * sum((p-y)*x)"]
    D --> E[Update: w = w - lr*dw, b = b - lr*db]
    E --> F{Converged?}
    F -->|No| B
    F -->|Yes| G[Model trained]
```

### Il confine di decisione

Con un input 2D (due feature), il confine di decisione è la retta in cui:

```math
w_1 x_1 + w_2 x_2 + b = 0
```

I punti da un lato vengono classificati come 1, quelli dall'altro lato come 0. La regressione logistica produce sempre un confine di decisione lineare. Se ti serve un confine curvo, aggiungi feature polinomiali oppure usi un modello non lineare.

### Classificazione multiclasse con softmax

La regressione logistica binaria gestisce due classi. Per $k$ classi usa la funzione softmax:

```math
\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
```

Ogni classe ha il proprio vettore di pesi. Il modello calcola uno score $z_i$ per ciascuna classe, poi la softmax converte gli score in probabilità che sommano a 1. La classe prevista è quella con la probabilità più alta.

La funzione di loss diventa l'entropia incrociata categoriale:

```math
\text{Loss} = -\frac{1}{n} \sum \sum_k y_k \log(p_k)
```

dove $y_k$ vale 1 per la classe vera e 0 per tutte le altre (codifica one-hot).

### Metriche di valutazione

L'accuratezza da sola non basta. Su un dataset con il 95% di negativi e il 5% di positivi, un modello che prevede sempre negativo ottiene il 95% di accuratezza ma è inutile.

**Matrice di confusione**:

| | Previsto positivo | Previsto negativo |
|---|---|---|
| Realmente positivo | Vero positivo (TP) | Falso negativo (FN) |
| Realmente negativo | Falso positivo (FP) | Vero negativo (TN) |

**Precision**: tra tutti i casi previsti positivi, quanti sono davvero positivi?
```math
\text{Precision} = \frac{TP}{TP + FP}
```

**Recall** (sensibilità): tra tutti i positivi reali, quanti ne abbiamo individuati?
```math
\text{Recall} = \frac{TP}{TP + FN}
```

**F1 Score**: media armonica di precision e recall. Bilancia le due metriche.
```math
F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
```

Cosa privilegiare:
- **Precision**: quando i falsi positivi sono costosi (filtro antispam: non vuoi bloccare email legittime)
- **Recall**: quando i falsi negativi sono costosi (screening oncologico: non vuoi farti sfuggire un tumore)
- **F1**: quando ti serve un'unica metrica bilanciata

```figure
logistic-sigmoid
```

## Costruiscilo

### Passo 1: funzione sigmoide e generazione dei dati

```python
import random
import math

def sigmoid(z):
    z = max(-500, min(500, z))
    return 1.0 / (1.0 + math.exp(-z))


random.seed(42)
N = 200
X = []
y = []

for _ in range(N // 2):
    X.append([random.gauss(2, 1), random.gauss(2, 1)])
    y.append(0)

for _ in range(N // 2):
    X.append([random.gauss(5, 1), random.gauss(5, 1)])
    y.append(1)

combined = list(zip(X, y))
random.shuffle(combined)
X, y = zip(*combined)
X = list(X)
y = list(y)

print(f"Generated {N} samples (2 classes, 2 features)")
print(f"Class 0 center: (2, 2), Class 1 center: (5, 5)")
print(f"First 5 samples:")
for i in range(5):
    print(f"  Features: [{X[i][0]:.2f}, {X[i][1]:.2f}], Label: {y[i]}")
```

### Passo 2: regressione logistica da zero

```python
class LogisticRegression:
    def __init__(self, n_features, learning_rate=0.01):
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.lr = learning_rate
        self.loss_history = []

    def predict_proba(self, x):
        z = sum(w * xi for w, xi in zip(self.weights, x)) + self.bias
        return sigmoid(z)

    def predict(self, x, threshold=0.5):
        return 1 if self.predict_proba(x) >= threshold else 0

    def compute_loss(self, X, y):
        n = len(y)
        total = 0.0
        for i in range(n):
            p = self.predict_proba(X[i])
            p = max(1e-15, min(1 - 1e-15, p))
            total += y[i] * math.log(p) + (1 - y[i]) * math.log(1 - p)
        return -total / n

    def fit(self, X, y, epochs=1000, print_every=200):
        n = len(y)
        n_features = len(X[0])
        for epoch in range(epochs):
            dw = [0.0] * n_features
            db = 0.0
            for i in range(n):
                p = self.predict_proba(X[i])
                error = p - y[i]
                for j in range(n_features):
                    dw[j] += error * X[i][j]
                db += error
            for j in range(n_features):
                self.weights[j] -= self.lr * (dw[j] / n)
            self.bias -= self.lr * (db / n)
            loss = self.compute_loss(X, y)
            self.loss_history.append(loss)
            if epoch % print_every == 0:
                print(f"  Epoch {epoch:4d} | Loss: {loss:.4f} | w: [{self.weights[0]:.3f}, {self.weights[1]:.3f}] | b: {self.bias:.3f}")
        return self

    def accuracy(self, X, y):
        correct = sum(1 for i in range(len(y)) if self.predict(X[i]) == y[i])
        return correct / len(y)


split = int(0.8 * N)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print("\n=== Training Logistic Regression ===")
model = LogisticRegression(n_features=2, learning_rate=0.1)
model.fit(X_train, y_train, epochs=1000, print_every=200)

print(f"\nTrain accuracy: {model.accuracy(X_train, y_train):.4f}")
print(f"Test accuracy:  {model.accuracy(X_test, y_test):.4f}")
print(f"Weights: [{model.weights[0]:.4f}, {model.weights[1]:.4f}]")
print(f"Bias: {model.bias:.4f}")
```

### Passo 3: matrice di confusione e metriche da zero

```python
class ClassificationMetrics:
    def __init__(self, y_true, y_pred):
        self.tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
        self.tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
        self.fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
        self.fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    def accuracy(self):
        total = self.tp + self.tn + self.fp + self.fn
        return (self.tp + self.tn) / total if total > 0 else 0

    def precision(self):
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 0

    def recall(self):
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 0

    def f1(self):
        p = self.precision()
        r = self.recall()
        return 2 * p * r / (p + r) if (p + r) > 0 else 0

    def print_confusion_matrix(self):
        print(f"\n  Confusion Matrix:")
        print(f"                  Predicted")
        print(f"                  Pos   Neg")
        print(f"  Actual Pos     {self.tp:4d}  {self.fn:4d}")
        print(f"  Actual Neg     {self.fp:4d}  {self.tn:4d}")

    def print_report(self):
        self.print_confusion_matrix()
        print(f"\n  Accuracy:  {self.accuracy():.4f}")
        print(f"  Precision: {self.precision():.4f}")
        print(f"  Recall:    {self.recall():.4f}")
        print(f"  F1 Score:  {self.f1():.4f}")


y_pred_test = [model.predict(x) for x in X_test]
print("\n=== Classification Report (Test Set) ===")
metrics = ClassificationMetrics(y_test, y_pred_test)
metrics.print_report()
```

### Passo 4: analisi del confine di decisione

```python
print("\n=== Decision Boundary ===")
w1, w2 = model.weights
b = model.bias
print(f"Decision boundary: {w1:.4f}*x1 + {w2:.4f}*x2 + {b:.4f} = 0")
if abs(w2) > 1e-10:
    print(f"Solved for x2:     x2 = {-w1/w2:.4f}*x1 + {-b/w2:.4f}")

print("\nSample predictions near the boundary:")
test_points = [
    [3.0, 3.0],
    [3.5, 3.5],
    [4.0, 4.0],
    [2.5, 2.5],
    [5.0, 5.0],
]
for point in test_points:
    prob = model.predict_proba(point)
    pred = model.predict(point)
    print(f"  [{point[0]}, {point[1]}] -> prob={prob:.4f}, class={pred}")
```

### Passo 5: multiclasse con softmax

```python
class SoftmaxRegression:
    def __init__(self, n_features, n_classes, learning_rate=0.01):
        self.n_features = n_features
        self.n_classes = n_classes
        self.lr = learning_rate
        self.weights = [[0.0] * n_features for _ in range(n_classes)]
        self.biases = [0.0] * n_classes

    def softmax(self, scores):
        max_score = max(scores)
        exp_scores = [math.exp(s - max_score) for s in scores]
        total = sum(exp_scores)
        return [e / total for e in exp_scores]

    def predict_proba(self, x):
        scores = [
            sum(self.weights[k][j] * x[j] for j in range(self.n_features)) + self.biases[k]
            for k in range(self.n_classes)
        ]
        return self.softmax(scores)

    def predict(self, x):
        probs = self.predict_proba(x)
        return probs.index(max(probs))

    def fit(self, X, y, epochs=1000, print_every=200):
        n = len(y)
        for epoch in range(epochs):
            grad_w = [[0.0] * self.n_features for _ in range(self.n_classes)]
            grad_b = [0.0] * self.n_classes
            total_loss = 0.0
            for i in range(n):
                probs = self.predict_proba(X[i])
                for k in range(self.n_classes):
                    target = 1.0 if y[i] == k else 0.0
                    error = probs[k] - target
                    for j in range(self.n_features):
                        grad_w[k][j] += error * X[i][j]
                    grad_b[k] += error
                true_prob = max(probs[y[i]], 1e-15)
                total_loss -= math.log(true_prob)
            for k in range(self.n_classes):
                for j in range(self.n_features):
                    self.weights[k][j] -= self.lr * (grad_w[k][j] / n)
                self.biases[k] -= self.lr * (grad_b[k] / n)
            if epoch % print_every == 0:
                print(f"  Epoch {epoch:4d} | Loss: {total_loss / n:.4f}")
        return self

    def accuracy(self, X, y):
        correct = sum(1 for i in range(len(y)) if self.predict(X[i]) == y[i])
        return correct / len(y)


random.seed(42)
X_3class = []
y_3class = []

centers = [(1, 1), (5, 1), (3, 5)]
for label, (cx, cy) in enumerate(centers):
    for _ in range(50):
        X_3class.append([random.gauss(cx, 0.8), random.gauss(cy, 0.8)])
        y_3class.append(label)

combined = list(zip(X_3class, y_3class))
random.shuffle(combined)
X_3class, y_3class = zip(*combined)
X_3class = list(X_3class)
y_3class = list(y_3class)

split_3 = int(0.8 * len(X_3class))
X_train_3 = X_3class[:split_3]
y_train_3 = y_3class[:split_3]
X_test_3 = X_3class[split_3:]
y_test_3 = y_3class[split_3:]

print("\n=== Multi-class Softmax Regression (3 classes) ===")
softmax_model = SoftmaxRegression(n_features=2, n_classes=3, learning_rate=0.1)
softmax_model.fit(X_train_3, y_train_3, epochs=1000, print_every=200)
print(f"\nTrain accuracy: {softmax_model.accuracy(X_train_3, y_train_3):.4f}")
print(f"Test accuracy:  {softmax_model.accuracy(X_test_3, y_test_3):.4f}")

print("\nSample predictions:")
for i in range(5):
    probs = softmax_model.predict_proba(X_test_3[i])
    pred = softmax_model.predict(X_test_3[i])
    print(f"  True: {y_test_3[i]}, Predicted: {pred}, Probs: [{', '.join(f'{p:.3f}' for p in probs)}]")
```

### Passo 6: scelta della soglia

```python
print("\n=== Threshold Tuning ===")
print("Default threshold: 0.5. Adjusting the threshold trades precision for recall.\n")

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
print(f"{'Threshold':>10} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print("-" * 52)

for t in thresholds:
    y_pred_t = [1 if model.predict_proba(x) >= t else 0 for x in X_test]
    m = ClassificationMetrics(y_test, y_pred_t)
    print(f"{t:>10.1f} {m.accuracy():>10.4f} {m.precision():>10.4f} {m.recall():>10.4f} {m.f1():>10.4f}")
```

## Usalo

Ora la stessa cosa con scikit-learn.

```python
from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

np.random.seed(42)
X_0 = np.random.randn(100, 2) + [2, 2]
X_1 = np.random.randn(100, 2) + [5, 5]
X_sk = np.vstack([X_0, X_1])
y_sk = np.array([0] * 100 + [1] * 100)

X_tr, X_te, y_tr, y_te = train_test_split(X_sk, y_sk, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_tr)
X_te_sc = scaler.transform(X_te)

lr = SklearnLR()
lr.fit(X_tr_sc, y_tr)
y_pred = lr.predict(X_te_sc)

print("=== Scikit-learn Logistic Regression ===")
print(f"Accuracy:  {accuracy_score(y_te, y_pred):.4f}")
print(f"Precision: {precision_score(y_te, y_pred):.4f}")
print(f"Recall:    {recall_score(y_te, y_pred):.4f}")
print(f"F1:        {f1_score(y_te, y_pred):.4f}")
print(f"\nConfusion Matrix:\n{confusion_matrix(y_te, y_pred)}")
print(f"\nClassification Report:\n{classification_report(y_te, y_pred)}")
```

La tua implementazione da zero produce lo stesso confine di decisione e le stesse metriche. Scikit-learn aggiunge opzioni di solver (liblinear, lbfgs, saga), regolarizzazione automatica, strategie multiclasse (one-vs-rest, multinomiale) e ottimizzazioni per la stabilità numerica.

## Mettilo in produzione

Questa lezione produce:
- `code/logistic_regression.py` - regressione logistica da zero con le metriche
- `code/main.rs` - lo stesso codice in Rust, solo con la libreria standard. Eseguilo con `rustc --edition 2021 code/main.rs && ./main`.

## Esercizi

1. Genera un dataset che NON sia linearmente separabile (per esempio due cerchi concentrici). Addestra la regressione logistica e osserva il suo fallimento. Poi aggiungi feature polinomiali ($x_1^2, x_2^2, x_1 x_2$) e addestra di nuovo. Mostra che l'accuratezza migliora.
2. Implementa una matrice di confusione multiclasse per il modello softmax a 3 classi. Calcola precision e recall per ogni classe. Quale classe è la più difficile da classificare?
3. Costruisci una curva ROC da zero. Per 100 valori di soglia da 0 a 1, calcola il tasso di veri positivi e il tasso di falsi positivi. Calcola l'AUC (area sotto la curva) con la regola dei trapezi.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Regressione logistica | "Regressione per la classificazione" | Un modello lineare seguito da una funzione sigmoide che restituisce le probabilità delle classi |
| Funzione sigmoide | "La curva a S" | La funzione $1/(1+e^{-z})$ che mappa qualsiasi numero reale nell'intervallo (0, 1) |
| Entropia incrociata binaria | "Log loss" | La funzione di loss $-[y \log(p) + (1-y) \log(1-p)]$ che penalizza duramente le previsioni sbagliate fatte con sicurezza |
| Confine di decisione | "La linea di separazione" | La superficie in cui la probabilità restituita dal modello è 0.5, che separa le classi previste |
| Softmax | "Sigmoide multiclasse" | Una funzione che converte un vettore di score in probabilità che sommano a 1 |
| Precision | "Quanti dei selezionati sono rilevanti" | $TP / (TP + FP)$, la frazione di previsioni positive che sono davvero positive |
| Recall | "Quanti dei rilevanti sono selezionati" | $TP / (TP + FN)$, la frazione di positivi reali che il modello identifica correttamente |
| F1 score | "Accuratezza bilanciata" | La media armonica di precision e recall: $2PR / (P+R)$ |
| Matrice di confusione | "Il dettaglio degli errori" | Una tabella con i conteggi di TP, TN, FP, FN per ogni coppia di classi |
| Soglia | "Il valore di taglio" | Il valore di probabilità oltre il quale il modello prevede la classe 1 (0.5 di default, regolabile) |
| Codifica one-hot | "Colonne binarie per le categorie" | Rappresentare la classe $k$ come un vettore di zeri con un 1 in posizione $k$ |
| Entropia incrociata categoriale | "Log loss multiclasse" | L'estensione dell'entropia incrociata binaria a $k$ classi, usando etichette in codifica one-hot |
