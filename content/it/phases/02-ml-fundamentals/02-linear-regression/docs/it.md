# Regressione lineare

> La regressione lineare traccia la retta che meglio attraversa i tuoi dati. È l'"hello world" del machine learning.

**Type:** Build
**Languages:** Python, Julia, Rust
**Prerequisites:** Phase 1 (Linear Algebra, Calculus, Optimization), Phase 2 Lesson 1
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Ricavare le regole di aggiornamento della discesa del gradiente per l'errore quadratico medio e implementare la regressione lineare da zero
- Confrontare la discesa del gradiente e l'equazione normale in termini di complessità computazionale e capire quando usare l'una o l'altra
- Costruire un modello di regressione lineare multipla con standardizzazione delle feature e interpretare i pesi appresi
- Spiegare come la regressione Ridge (regolarizzazione L2) previene l'overfitting penalizzando i pesi grandi

## Il problema

Hai dei dati: le superfici di alcune case e i loro prezzi di vendita. Vuoi prevedere il prezzo di una casa nuova a partire dalla sua superficie. Potresti andare a occhio su un grafico a dispersione, ma ti serve una formula. Ti serve una retta che si adatti al meglio ai dati, così da poter inserire qualsiasi superficie e ottenere una previsione del prezzo.

La regressione lineare ti dà quella retta. Ancora più importante, introduce l'intero ciclo di addestramento del ML: definisci un modello, definisci una funzione di costo, ottimizza i parametri. Ogni algoritmo di ML segue questo stesso schema. Padroneggialo qui, nel caso più semplice, e lo riconoscerai ovunque.

Non serve solo per problemi semplici. La regressione lineare si usa in sistemi in produzione per la previsione della domanda, l'analisi di test A/B, la modellazione finanziaria e come baseline per ogni task di regressione.

## Il concetto

### Il modello

La regressione lineare assume una relazione lineare tra input ($x$) e output ($y$):

```math
y = wx + b
```

- `w` (peso/pendenza): di quanto cambia $y$ quando $x$ aumenta di 1
- `b` (bias/intercetta): il valore di $y$ quando $x = 0$

Con più input (feature), il modello si estende a:

```math
y = w_1 x_1 + w_2 x_2 + \cdots + w_n x_n + b
```

O in forma vettoriale: $y = w^T x + b$

L'obiettivo: trovare i valori di $w$ e $b$ che rendono la $y$ prevista il più vicina possibile alla $y$ reale su tutti gli esempi di addestramento.

### La funzione di costo (errore quadratico medio)

Come misuri "il più vicina possibile"? Ti serve un singolo numero che catturi quanto sono sbagliate le tue previsioni. La scelta più comune è l'errore quadratico medio (Mean Squared Error, MSE):

```math
\text{MSE} = \frac{1}{n} \sum (y_{\text{predicted}} - y_{\text{actual}})^2
```

Perché al quadrato? Per due motivi. Primo, penalizza gli errori grandi più di quelli piccoli (un errore di 10 è 100 volte peggiore di un errore di 1, non 10 volte). Secondo, la funzione quadratica è liscia e differenziabile ovunque, il che rende l'ottimizzazione semplice.

La funzione di costo crea una superficie. Per un singolo peso $w$ e un bias $b$, la superficie dell'MSE ha la forma di una ciotola (un paraboloide convesso). Il fondo della ciotola è il punto in cui l'MSE è minimo. Addestrare significa trovare quel fondo.

### Discesa del gradiente

La discesa del gradiente trova il fondo della ciotola facendo passi in discesa.

```mermaid
flowchart TD
    A[Initialize w and b randomly] --> B[Compute predictions: y_hat = wx + b]
    B --> C[Compute cost: MSE]
    C --> D[Compute gradients: dMSE/dw, dMSE/db]
    D --> E[Update parameters]
    E --> F{Cost low enough?}
    F -->|No| B
    F -->|Yes| G[Done: optimal w and b found]
```

I gradienti ti dicono due cose: in quale direzione spostare ciascun parametro e di quanto spostarlo.

Per l'MSE con $\hat{y} = wx + b$:

```math
\begin{aligned}
\frac{\partial \text{MSE}}{\partial w} &= \frac{2}{n} \sum (\hat{y} - y) \, x \\
\frac{\partial \text{MSE}}{\partial b} &= \frac{2}{n} \sum (\hat{y} - y)
\end{aligned}
```

La regola di aggiornamento:

```math
\begin{aligned}
w &= w - \text{learning\_rate} \cdot \frac{\partial \text{MSE}}{\partial w} \\
b &= b - \text{learning\_rate} \cdot \frac{\partial \text{MSE}}{\partial b}
\end{aligned}
```

Il learning rate (tasso di apprendimento) controlla l'ampiezza del passo. Troppo grande: superi il minimo e diverge. Troppo piccolo: l'addestramento dura un'eternità. Valori iniziali tipici: 0.01, 0.001 o 0.0001.

### L'equazione normale (soluzione in forma chiusa)

Nel caso specifico della regressione lineare esiste una formula diretta che fornisce i pesi ottimali senza alcuna iterazione:

```math
w = (X^T X)^{-1} X^T y
```

Questa formula inverte una matrice per ricavare $w$ in un solo passo. Funziona perfettamente per dataset piccoli. Per dataset grandi (milioni di righe o migliaia di feature) si preferisce la discesa del gradiente, perché l'inversione di matrice costa $O(n^3)$ nel numero di feature.

### Regressione lineare multipla

Con più feature, il modello diventa:

```math
y = w_1 x_1 + w_2 x_2 + \cdots + w_n x_n + b
```

Tutto funziona allo stesso modo: l'MSE è la funzione di costo e la discesa del gradiente aggiorna tutti i pesi contemporaneamente. L'unica differenza è che stai adattando un iperpiano invece di una retta.

Qui la scala delle feature conta. Se una feature va da 0 a 1 e un'altra da 0 a 1,000,000, la discesa del gradiente fa fatica, perché la superficie di costo diventa allungata. Standardizza le feature (sottrai la media, dividi per la deviazione standard) prima dell'addestramento.

### Regressione polinomiale

E se la relazione non è lineare? Puoi comunque usare la regressione lineare creando feature polinomiali:

```math
y = w_1 x + w_2 x^2 + w_3 x^3 + b
```

Si tratta ancora di regressione "lineare", perché il modello è lineare nei pesi ($w_1, w_2, w_3$). Stai semplicemente usando feature non lineari di $x$.

I polinomi di grado più alto possono adattarsi a curve più complesse, ma rischiano l'overfitting. Un polinomio di grado 10 passerà per tutti i punti di un dataset da 10 punti, ma farà previsioni scadenti su dati nuovi.

### Il punteggio R-quadro

L'MSE ti dice quanto sbagli, ma il numero dipende dalla scala di $y$. L'R-quadro ($R^2$) fornisce una misura indipendente dalla scala:

```math
\begin{aligned}
R^2 &= 1 - \frac{\text{sum of squared residuals}}{\text{sum of squared deviations from mean}} \\
&= 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}}
\end{aligned}
```

- $R^2 = 1.0$: previsioni perfette
- $R^2 = 0.0$: il modello non fa meglio che prevedere ogni volta la media
- $R^2 < 0.0$: il modello fa peggio che prevedere la media

### Anteprima della regolarizzazione (regressione Ridge)

Quando hai molte feature, il modello può andare in overfitting assegnando pesi grandi. La regressione Ridge (regolarizzazione L2) aggiunge una penalità:

```math
\text{Cost} = \text{MSE} + \lambda \sum w_i^2
```

Il termine di penalità scoraggia i pesi grandi. L'iperparametro $\lambda$ controlla il compromesso: un $\lambda$ più alto significa pesi più piccoli e più regolarizzazione. L'argomento è trattato a fondo in una lezione successiva. Per ora ti basta sapere che esiste e perché aiuta.

```figure
linear-regression-fit
```

## Costruiscilo

### Passo 1: genera dati di esempio

```python
import random
import math

random.seed(42)

TRUE_W = 3.0
TRUE_B = 7.0
N_SAMPLES = 100

X = [random.uniform(0, 10) for _ in range(N_SAMPLES)]
y = [TRUE_W * x + TRUE_B + random.gauss(0, 2.0) for x in X]

print(f"Generated {N_SAMPLES} samples")
print(f"True relationship: y = {TRUE_W}x + {TRUE_B} (+ noise)")
print(f"First 5 points: {[(round(X[i], 2), round(y[i], 2)) for i in range(5)]}")
```

### Passo 2: regressione lineare da zero con la discesa del gradiente

```python
class LinearRegression:
    def __init__(self, learning_rate=0.01):
        self.w = 0.0
        self.b = 0.0
        self.lr = learning_rate
        self.cost_history = []

    def predict(self, X):
        return [self.w * x + self.b for x in X]

    def compute_cost(self, X, y):
        predictions = self.predict(X)
        n = len(y)
        cost = sum((pred - actual) ** 2 for pred, actual in zip(predictions, y)) / n
        return cost

    def compute_gradients(self, X, y):
        predictions = self.predict(X)
        n = len(y)
        dw = (2 / n) * sum((pred - actual) * x for pred, actual, x in zip(predictions, y, X))
        db = (2 / n) * sum(pred - actual for pred, actual in zip(predictions, y))
        return dw, db

    def fit(self, X, y, epochs=1000, print_every=200):
        for epoch in range(epochs):
            dw, db = self.compute_gradients(X, y)
            self.w -= self.lr * dw
            self.b -= self.lr * db
            cost = self.compute_cost(X, y)
            self.cost_history.append(cost)
            if epoch % print_every == 0:
                print(f"  Epoch {epoch:4d} | Cost: {cost:.4f} | w: {self.w:.4f} | b: {self.b:.4f}")
        return self

    def r_squared(self, X, y):
        predictions = self.predict(X)
        y_mean = sum(y) / len(y)
        ss_res = sum((actual - pred) ** 2 for actual, pred in zip(y, predictions))
        ss_tot = sum((actual - y_mean) ** 2 for actual in y)
        return 1 - (ss_res / ss_tot)


print("=== Training Linear Regression (Gradient Descent) ===")
model = LinearRegression(learning_rate=0.005)
model.fit(X, y, epochs=1000, print_every=200)
print(f"\nLearned: y = {model.w:.4f}x + {model.b:.4f}")
print(f"True:    y = {TRUE_W}x + {TRUE_B}")
print(f"R-squared: {model.r_squared(X, y):.4f}")
```

### Passo 3: equazione normale (soluzione in forma chiusa)

```python
class LinearRegressionNormal:
    def __init__(self):
        self.w = 0.0
        self.b = 0.0

    def fit(self, X, y):
        n = len(X)
        x_mean = sum(X) / n
        y_mean = sum(y) / n
        numerator = sum((X[i] - x_mean) * (y[i] - y_mean) for i in range(n))
        denominator = sum((X[i] - x_mean) ** 2 for i in range(n))
        self.w = numerator / denominator
        self.b = y_mean - self.w * x_mean
        return self

    def predict(self, X):
        return [self.w * x + self.b for x in X]

    def r_squared(self, X, y):
        predictions = self.predict(X)
        y_mean = sum(y) / len(y)
        ss_res = sum((actual - pred) ** 2 for actual, pred in zip(y, predictions))
        ss_tot = sum((actual - y_mean) ** 2 for actual in y)
        return 1 - (ss_res / ss_tot)


print("\n=== Normal Equation (Closed-Form) ===")
model_normal = LinearRegressionNormal()
model_normal.fit(X, y)
print(f"Learned: y = {model_normal.w:.4f}x + {model_normal.b:.4f}")
print(f"R-squared: {model_normal.r_squared(X, y):.4f}")
```

### Passo 4: regressione lineare multipla

```python
class MultipleLinearRegression:
    def __init__(self, n_features, learning_rate=0.01):
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.lr = learning_rate
        self.cost_history = []

    def predict_single(self, x):
        return sum(w * xi for w, xi in zip(self.weights, x)) + self.bias

    def predict(self, X):
        return [self.predict_single(x) for x in X]

    def compute_cost(self, X, y):
        predictions = self.predict(X)
        n = len(y)
        return sum((pred - actual) ** 2 for pred, actual in zip(predictions, y)) / n

    def fit(self, X, y, epochs=1000, print_every=200):
        n = len(y)
        n_features = len(X[0])
        for epoch in range(epochs):
            predictions = self.predict(X)
            errors = [pred - actual for pred, actual in zip(predictions, y)]
            for j in range(n_features):
                grad = (2 / n) * sum(errors[i] * X[i][j] for i in range(n))
                self.weights[j] -= self.lr * grad
            grad_b = (2 / n) * sum(errors)
            self.bias -= self.lr * grad_b
            cost = self.compute_cost(X, y)
            self.cost_history.append(cost)
            if epoch % print_every == 0:
                print(f"  Epoch {epoch:4d} | Cost: {cost:.4f}")
        return self

    def r_squared(self, X, y):
        predictions = self.predict(X)
        y_mean = sum(y) / len(y)
        ss_res = sum((actual - pred) ** 2 for actual, pred in zip(y, predictions))
        ss_tot = sum((actual - y_mean) ** 2 for actual in y)
        return 1 - (ss_res / ss_tot)


random.seed(42)
N = 100
X_multi = []
y_multi = []
for _ in range(N):
    size = random.uniform(500, 3000)
    bedrooms = random.randint(1, 5)
    age = random.uniform(0, 50)
    price = 50 * size + 10000 * bedrooms - 1000 * age + 50000 + random.gauss(0, 20000)
    X_multi.append([size, bedrooms, age])
    y_multi.append(price)


def standardize(X):
    n_features = len(X[0])
    means = [sum(X[i][j] for i in range(len(X))) / len(X) for j in range(n_features)]
    stds = []
    for j in range(n_features):
        variance = sum((X[i][j] - means[j]) ** 2 for i in range(len(X))) / len(X)
        stds.append(variance ** 0.5)
    X_scaled = []
    for i in range(len(X)):
        row = [(X[i][j] - means[j]) / stds[j] if stds[j] > 0 else 0 for j in range(n_features)]
        X_scaled.append(row)
    return X_scaled, means, stds


y_mean_val = sum(y_multi) / len(y_multi)
y_std_val = (sum((yi - y_mean_val) ** 2 for yi in y_multi) / len(y_multi)) ** 0.5
y_scaled = [(yi - y_mean_val) / y_std_val for yi in y_multi]

X_scaled, x_means, x_stds = standardize(X_multi)

print("\n=== Multiple Linear Regression (3 features) ===")
print("Features: house size, bedrooms, age")
multi_model = MultipleLinearRegression(n_features=3, learning_rate=0.01)
multi_model.fit(X_scaled, y_scaled, epochs=1000, print_every=200)

print(f"\nWeights (standardized): {[round(w, 4) for w in multi_model.weights]}")
print(f"Bias (standardized): {multi_model.bias:.4f}")
print(f"R-squared: {multi_model.r_squared(X_scaled, y_scaled):.4f}")
```

### Passo 5: regressione polinomiale

```python
class PolynomialRegression:
    def __init__(self, degree, learning_rate=0.01):
        self.degree = degree
        self.weights = [0.0] * degree
        self.bias = 0.0
        self.lr = learning_rate

    def make_features(self, X):
        return [[x ** (d + 1) for d in range(self.degree)] for x in X]

    def predict(self, X):
        features = self.make_features(X)
        return [sum(w * f for w, f in zip(self.weights, row)) + self.bias for row in features]

    def fit(self, X, y, epochs=1000, print_every=200):
        features = self.make_features(X)
        n = len(y)
        for epoch in range(epochs):
            predictions = [sum(w * f for w, f in zip(self.weights, row)) + self.bias for row in features]
            errors = [pred - actual for pred, actual in zip(predictions, y)]
            for j in range(self.degree):
                grad = (2 / n) * sum(errors[i] * features[i][j] for i in range(n))
                self.weights[j] -= self.lr * grad
            grad_b = (2 / n) * sum(errors)
            self.bias -= self.lr * grad_b
            if epoch % print_every == 0:
                cost = sum(e ** 2 for e in errors) / n
                print(f"  Epoch {epoch:4d} | Cost: {cost:.6f}")
        return self

    def r_squared(self, X, y):
        predictions = self.predict(X)
        y_mean = sum(y) / len(y)
        ss_res = sum((actual - pred) ** 2 for actual, pred in zip(y, predictions))
        ss_tot = sum((actual - y_mean) ** 2 for actual in y)
        return 1 - (ss_res / ss_tot)


random.seed(42)
X_poly = [x / 10.0 for x in range(0, 50)]
y_poly = [0.5 * x ** 2 - 2 * x + 3 + random.gauss(0, 1.0) for x in X_poly]

x_max = max(abs(x) for x in X_poly)
X_poly_norm = [x / x_max for x in X_poly]
y_poly_mean = sum(y_poly) / len(y_poly)
y_poly_std = (sum((yi - y_poly_mean) ** 2 for yi in y_poly) / len(y_poly)) ** 0.5
y_poly_norm = [(yi - y_poly_mean) / y_poly_std for yi in y_poly]

print("\n=== Polynomial Regression (degree 2 vs degree 5) ===")
print("True relationship: y = 0.5x^2 - 2x + 3")

print("\nDegree 2:")
poly2 = PolynomialRegression(degree=2, learning_rate=0.1)
poly2.fit(X_poly_norm, y_poly_norm, epochs=2000, print_every=500)
print(f"  R-squared: {poly2.r_squared(X_poly_norm, y_poly_norm):.4f}")

print("\nDegree 5:")
poly5 = PolynomialRegression(degree=5, learning_rate=0.1)
poly5.fit(X_poly_norm, y_poly_norm, epochs=2000, print_every=500)
print(f"  R-squared: {poly5.r_squared(X_poly_norm, y_poly_norm):.4f}")

print("\nDegree 2 fits the true curve well. Degree 5 fits training data slightly better")
print("but risks overfitting on new data.")
```

### Passo 6: regressione Ridge (regolarizzazione L2)

```python
class RidgeRegression:
    def __init__(self, n_features, learning_rate=0.01, alpha=1.0):
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.lr = learning_rate
        self.alpha = alpha

    def predict_single(self, x):
        return sum(w * xi for w, xi in zip(self.weights, x)) + self.bias

    def predict(self, X):
        return [self.predict_single(x) for x in X]

    def fit(self, X, y, epochs=1000, print_every=200):
        n = len(y)
        n_features = len(X[0])
        for epoch in range(epochs):
            predictions = self.predict(X)
            errors = [pred - actual for pred, actual in zip(predictions, y)]
            mse = sum(e ** 2 for e in errors) / n
            reg_term = self.alpha * sum(w ** 2 for w in self.weights)
            cost = mse + reg_term
            for j in range(n_features):
                grad = (2 / n) * sum(errors[i] * X[i][j] for i in range(n))
                grad += 2 * self.alpha * self.weights[j]
                self.weights[j] -= self.lr * grad
            grad_b = (2 / n) * sum(errors)
            self.bias -= self.lr * grad_b
            if epoch % print_every == 0:
                print(f"  Epoch {epoch:4d} | Cost: {cost:.4f} | L2 penalty: {reg_term:.4f}")
        return self


print("\n=== Ridge Regression (L2 Regularization) ===")
print("Same data as multiple regression, with alpha=0.1")
ridge = RidgeRegression(n_features=3, learning_rate=0.01, alpha=0.1)
ridge.fit(X_scaled, y_scaled, epochs=1000, print_every=200)
print(f"\nRidge weights: {[round(w, 4) for w in ridge.weights]}")
print(f"Plain weights: {[round(w, 4) for w in multi_model.weights]}")
print("Ridge weights are smaller (shrunk toward zero) due to the L2 penalty.")
```

## Usalo

Ora la stessa cosa con scikit-learn, che è ciò che userai davvero in produzione.

```python
from sklearn.linear_model import LinearRegression as SklearnLR
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

np.random.seed(42)
X_sk = np.random.uniform(0, 10, (100, 1))
y_sk = 3.0 * X_sk.squeeze() + 7.0 + np.random.normal(0, 2.0, 100)

X_train, X_test, y_train, y_test = train_test_split(X_sk, y_sk, test_size=0.2, random_state=42)

lr = SklearnLR()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

print("=== Scikit-learn Linear Regression ===")
print(f"Coefficient (w): {lr.coef_[0]:.4f}")
print(f"Intercept (b): {lr.intercept_:.4f}")
print(f"R-squared (test): {r2_score(y_test, y_pred):.4f}")
print(f"MSE (test): {mean_squared_error(y_test, y_pred):.4f}")

poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly_sk = poly.fit_transform(X_train)
X_poly_test = poly.transform(X_test)

lr_poly = SklearnLR()
lr_poly.fit(X_poly_sk, y_train)
print(f"\nPolynomial degree 2 R-squared: {r2_score(y_test, lr_poly.predict(X_poly_test)):.4f}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
print(f"Ridge R-squared: {r2_score(y_test, ridge.predict(X_test_scaled)):.4f}")
print(f"Ridge coefficient: {ridge.coef_[0]:.4f}")
```

La tua implementazione da zero e scikit-learn producono gli stessi risultati. La differenza: scikit-learn gestisce i casi limite, la stabilità numerica e le ottimizzazioni delle prestazioni. Usa la libreria in produzione. Usa la versione da zero per capire cosa succede.

## Mettilo in produzione

Questa lezione produce:
- `outputs/skill-regression.md` - una skill per scegliere l'approccio di regressione giusto in base al problema

## Esercizi

1. Implementa la discesa del gradiente batch, la discesa del gradiente stocastica (SGD) e la discesa del gradiente mini-batch. Confronta la velocità di convergenza sullo stesso dataset. Quale converge più in fretta? Quale ha la curva di costo più liscia?
2. Genera dati da una funzione cubica ($y = ax^3 + bx^2 + cx + d + \text{noise}$). Adatta polinomi di grado 1, 3 e 10. Confronta l'$R^2$ di addestramento e quello di test. A quale grado l'overfitting diventa evidente?
3. Implementa la regressione Lasso (regolarizzazione L1: $\text{penalty} = \alpha \sum \lvert w_i \rvert$). Addestrala sui dati delle case con più feature. Confronta quali pesi vanno a zero rispetto a Ridge. Perché L1 produce soluzioni sparse mentre L2 no?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Regressione lineare | "Tracciare una retta tra i dati" | Trovare il peso $w$ e il bias $b$ che minimizzano la somma delle differenze al quadrato tra $wx+b$ e i valori reali di $y$ |
| Funzione di costo | "Quanto è scarso il modello" | Una funzione che associa ai parametri del modello un singolo numero che misura l'errore di previsione, e che l'ottimizzazione minimizza |
| Errore quadratico medio | "Media degli errori al quadrato" | $\frac{1}{n} \sum (\text{predicted} - \text{actual})^2$, che penalizza in modo sproporzionato gli errori grandi |
| Discesa del gradiente | "Scendere a valle" | Regolare iterativamente i parametri nella direzione che riduce la funzione di costo, usando le derivate parziali |
| Learning rate | "Ampiezza del passo" | Uno scalare che controlla quanto cambiano i parametri a ogni passo della discesa del gradiente |
| Equazione normale | "Risolvilo direttamente" | La soluzione in forma chiusa $w = (X^T X)^{-1} X^T y$ che fornisce i pesi ottimali senza iterazioni |
| R-quadro | "Quanto è buono l'adattamento" | La frazione della varianza di $y$ spiegata dal modello, con valori da meno infinito a 1.0 |
| Scalatura delle feature | "Rendere confrontabili le feature" | Trasformare le feature in intervalli simili (per esempio media zero e varianza unitaria) così che la discesa del gradiente converga più in fretta |
| Regolarizzazione | "Penalizzare la complessità" | Aggiungere alla funzione di costo un termine che riduce i pesi, prevenendo l'overfitting |
| Regressione Ridge | "Regolarizzazione L2" | Regressione lineare con una penalità $\lambda \sum w_i^2$ aggiunta all'MSE |
| Regressione polinomiale | "Adattare curve con la matematica lineare" | Regressione lineare su feature polinomiali ($x, x^2, x^3, \ldots$), ancora lineare nei pesi |
| Overfitting | "Memorizzare i dati di addestramento" | Usare un modello così complesso da adattarsi al rumore dei dati di addestramento e fallire su dati nuovi |

## Letture consigliate

- [An Introduction to Statistical Learning (ISLR)](https://www.statlearning.com/) -- PDF gratuito; i capitoli 3 e 6 trattano regressione lineare e regolarizzazione con esempi pratici in R
- [The Elements of Statistical Learning (ESL)](https://hastie.su.domains/ElemStatLearn/) -- PDF gratuito, il compagno più matematico di ISLR, con una trattazione più approfondita di ridge e lasso
- [Stanford CS229 Lecture Notes on Linear Regression](https://cs229.stanford.edu/main_notes.pdf) -- le note di Andrew Ng che ricavano l'equazione normale e la discesa del gradiente dai principi primi
- [scikit-learn LinearRegression documentation](https://scikit-learn.org/stable/modules/linear_model.html) -- riferimento pratico per LinearRegression, Ridge, Lasso ed ElasticNet, con esempi di codice
