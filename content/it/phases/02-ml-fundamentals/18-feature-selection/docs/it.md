# Selezione delle feature

> Più feature non significa meglio. Le feature giuste significano meglio.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 2, Lessons 01-09, 08 (feature engineering)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Implementare da zero metodi filter (soglia di varianza, mutual information), un metodo wrapper (RFE) e metodi embedded (L1, importanza degli alberi), poi aggiungere la forward selection negli esercizi
- Spiegare perché la mutual information coglie relazioni non lineari tra feature e target che la correlazione non vede
- Confrontare la regolarizzazione L1 (selezione embedded) con RFE (selezione wrapper) e valutarne i compromessi computazionali
- Costruire una pipeline di selezione delle feature che combini più metodi e dimostrare una migliore generalizzazione su dati tenuti da parte

## Il problema

Hai 500 feature. Il tuo modello si addestra lentamente, va costantemente in overfitting e nessuno sa spiegare che cosa ha imparato. Aggiungi altre feature sperando di migliorare le prestazioni. Peggiora.

È la maledizione della dimensionalità (curse of dimensionality) in azione. Al crescere del numero di feature, il volume dello spazio delle feature esplode. I punti dati diventano sparsi. Le distanze tra i punti convergono. Il modello ha bisogno di una quantità esponenzialmente maggiore di dati per trovare pattern reali. Le feature rumorose soffocano quelle con segnale. L'overfitting diventa la norma.

La selezione delle feature è l'antidoto. Elimina il rumore. Rimuovi la ridondanza. Tieni le feature che portano informazione reale sul target. Il risultato: addestramento più rapido, migliore generalizzazione e modelli che puoi davvero spiegare.

L'obiettivo non è usare tutta l'informazione disponibile. È usare l'informazione giusta.

## Il concetto

### Tre categorie di selezione delle feature

Ogni metodo di selezione delle feature rientra in una di tre categorie:

```mermaid
flowchart TD
    A[Feature Selection Methods] --> B[Filter Methods]
    A --> C[Wrapper Methods]
    A --> D[Embedded Methods]

    B --> B1["Variance Threshold"]
    B --> B2["Mutual Information"]
    B --> B3["Chi-squared Test"]
    B --> B4["Correlation Filtering"]

    C --> C1["Recursive Feature Elimination"]
    C --> C2["Forward Selection"]
    C --> C3["Backward Elimination"]

    D --> D1["L1 / Lasso Regularization"]
    D --> D2["Tree-based Importance"]
    D --> D3["Elastic Net"]
```

**I metodi filter** assegnano un punteggio a ogni feature in modo indipendente usando una misura statistica. Non usano un modello. Sono veloci, ma non vedono le interazioni tra feature.

**I metodi wrapper** addestrano un modello per valutare sottoinsiemi di feature. Usano le prestazioni del modello come punteggio. Danno risultati migliori, ma sono costosi perché riaddestrano il modello molte volte.

**I metodi embedded** selezionano le feature come parte dell'addestramento del modello. La regolarizzazione L1 porta i pesi a zero. Gli alberi decisionali dividono sulle feature più utili. La selezione avviene durante il fitting, non come passo separato.

### Soglia di varianza

Il filtro più semplice. Se una feature varia appena tra i campioni, non porta quasi nessuna informazione.

Considera una feature che vale 0.0 in 999 campioni su 1000. La sua varianza è vicina a zero. Nessun modello può usarla per distinguere le classi. Rimuovila.

```math
\text{variance}(x) = \text{mean}\bigl((x - \text{mean}(x))^2\bigr)
```

Imposta una soglia (per esempio 0.01). Scarta ogni feature con varianza inferiore. Così elimini le feature costanti o quasi costanti senza guardare affatto la variabile target.

Quando usarla: come passo di preprocessing prima degli altri metodi. Individua le feature palesemente inutili a un costo quasi nullo.

Limite: una feature può avere varianza alta ed essere comunque puro rumore. La soglia di varianza è necessaria ma non sufficiente.

### Mutual information

La mutual information misura quanto conoscere il valore della feature $X$ riduca l'incertezza sul target $Y$.

```math
I(X; Y) = \sum_x \sum_y p(x, y) \cdot \log \frac{p(x, y)}{p(x) \cdot p(y)}
```

Se $X$ e $Y$ sono indipendenti, $p(x, y) = p(x) \cdot p(y)$, quindi il termine logaritmico è zero e $I(X; Y) = 0$. Più $X$ ti dice su $Y$, più alta è la mutual information.

Vantaggio chiave rispetto alla correlazione: la mutual information coglie le relazioni non lineari. Una feature può avere correlazione zero con il target ma mutual information alta, perché la relazione è quadratica o periodica.

Per le feature continue, prima si discretizza in bin (stima basata su istogramma). Il numero di bin influisce sulla stima: troppo pochi perdono informazione, troppi aggiungono rumore. Una scelta comune: $\sqrt{n}$ bin oppure la regola di Sturges ($1 + \log_2 n$).

```mermaid
flowchart LR
    A[Feature X] --> B[Discretize into Bins]
    B --> C["Compute Joint Distribution p(x,y)"]
    C --> D["Compute MI = sum p(x,y) * log(p(x,y) / p(x)p(y))"]
    D --> E["Rank Features by MI Score"]
    E --> F[Select Top K]
```

### Recursive Feature Elimination (RFE)

RFE è un metodo wrapper. Usa l'importanza delle feature calcolata dal modello stesso per potare in modo iterativo:

1. Addestra il modello con tutte le feature
2. Ordina le feature per importanza (coefficienti per i modelli lineari, riduzione di impurità per gli alberi)
3. Rimuovi la o le feature meno importanti
4. Ripeti finché resta il numero desiderato di feature

```mermaid
flowchart TD
    A["Start: All N Features"] --> B["Train Model"]
    B --> C["Rank Feature Importances"]
    C --> D["Remove Least Important"]
    D --> E{"Features == Target Count?"}
    E -->|No| B
    E -->|Yes| F["Return Selected Features"]
```

RFE tiene conto delle interazioni tra feature perché il modello vede insieme tutte quelle rimaste. Rimuovere una feature cambia l'importanza delle altre. Questo lo rende più accurato dei metodi filter.

Il costo: addestri il modello $N - \text{target}$ volte. Con 500 feature e un obiettivo di 10, sono 490 addestramenti. Per i modelli costosi è lento. Puoi accelerarlo rimuovendo più feature per passo (per esempio il 10% più basso a ogni giro).

### Regolarizzazione L1 (Lasso)

La regolarizzazione L1 aggiunge alla funzione di loss il valore assoluto dei pesi:

```math
\text{loss} = \text{prediction\_error} + \alpha \cdot \sum \lvert w_i \rvert
```

Il parametro alpha controlla quanto aggressivamente si potano le feature. Un alpha più alto porta più pesi esattamente a zero.

Perché esattamente zero? La penalità L1 crea nello spazio dei pesi una regione di vincolo a forma di diamante. La soluzione ottimale tende a cadere su un vertice del diamante, dove uno o più pesi sono zero. La regolarizzazione L2 (ridge) crea un vincolo circolare in cui i pesi si riducono ma raramente raggiungono zero.

Questa è selezione embedded: durante l'addestramento il modello impara quali feature ignorare. Le feature con peso zero sono di fatto rimosse.

Vantaggi: un solo addestramento, gestisce le feature correlate (ne sceglie una e azzera le altre), è integrata nella maggior parte delle implementazioni di modelli lineari.

Limite: funziona solo per i modelli lineari. Non coglie l'importanza non lineare delle feature.

### Importanza delle feature basata sugli alberi

Gli alberi decisionali e i loro ensemble (random forest, gradient boosting) ordinano le feature in modo naturale. Ogni split riduce l'impurità (Gini o entropia per la classificazione, varianza per la regressione). Le feature che producono riduzioni di impurità maggiori sono più importanti.

Per una random forest con $T$ alberi:

```math
\text{importance}(\text{feature}_j) = \frac{1}{T} \sum_{\text{all trees}} \; \sum_{\text{all nodes splitting on } \text{feature}_j} (\text{n\_samples} \cdot \text{impurity\_decrease})
```

Ne risulta un punteggio di importanza normalizzato per ogni feature. Gestisce automaticamente le relazioni non lineari e le interazioni tra feature.

Attenzione: l'importanza basata sugli alberi è distorta a favore delle feature con molti valori unici (alta cardinalità). Una colonna ID casuale sembrerà importante perché separa perfettamente ogni campione. Usa la permutation importance come controllo di coerenza.

### Permutation importance

Un metodo indipendente dal modello:

1. Addestra il modello e registra le prestazioni di base sui dati di validazione
2. Per ogni feature: mescola a caso i suoi valori e misura il calo di prestazioni
3. Più grande è il calo, più la feature è importante

Se mescolare una feature non danneggia le prestazioni, il modello non dipende da essa. Se le prestazioni crollano, quella feature è critica.

La permutation importance evita il bias di cardinalità dell'importanza basata sugli alberi. Ma è lenta: una valutazione completa per feature, ripetuta più volte per ottenere stabilità.

### Tabella di confronto

| Metodo | Tipo | Velocità | Non lineare | Interazioni tra feature |
|--------|------|-------|-----------|---------------------|
| Soglia di varianza | Filter | Velocissimo | No | No |
| Mutual information | Filter | Veloce | Sì | No |
| Filtro di correlazione | Filter | Veloce | No | No |
| RFE | Wrapper | Lento | Dipende dal modello | Sì |
| L1 / Lasso | Embedded | Veloce | No (lineare) | No |
| Importanza degli alberi | Embedded | Media | Sì | Sì |
| Permutation importance | Indipendente dal modello | Lento | Sì | Sì |

### Diagramma decisionale

```mermaid
flowchart TD
    A[Start: Feature Selection] --> B{How many features?}
    B -->|"< 50"| C["Start with variance threshold + mutual information"]
    B -->|"50-500"| D["Variance threshold, then L1 or tree importance"]
    B -->|"> 500"| E["Variance threshold, then mutual info filter, then RFE on survivors"]

    C --> F{Using linear model?}
    D --> F
    E --> F

    F -->|Yes| G["L1 regularization for final selection"]
    F -->|No - trees| H["Tree importance + permutation importance"]
    F -->|No - other| I["RFE with your model"]

    G --> J[Validate: compare selected vs all features]
    H --> J
    I --> J

    J --> K{Performance improved?}
    K -->|Yes| L["Ship with selected features"]
    K -->|No| M["Try different method or keep all features"]
```

```figure
f3-feature-prune
```

## Costruiscilo

### Passo 1: genera dati sintetici con una struttura di feature nota

```python
import numpy as np


def make_feature_selection_data(n_samples=500, seed=42):
    rng = np.random.RandomState(seed)

    x1 = rng.randn(n_samples)
    x2 = rng.randn(n_samples)
    x3 = rng.randn(n_samples)
    x4 = x1 + 0.1 * rng.randn(n_samples)
    x5 = x2 + 0.1 * rng.randn(n_samples)

    informative = np.column_stack([x1, x2, x3, x4, x5])

    correlated = np.column_stack([
        x1 * 0.9 + 0.1 * rng.randn(n_samples),
        x2 * 0.8 + 0.2 * rng.randn(n_samples),
        x3 * 0.7 + 0.3 * rng.randn(n_samples),
        x1 * 0.5 + x2 * 0.5 + 0.1 * rng.randn(n_samples),
        x2 * 0.6 + x3 * 0.4 + 0.1 * rng.randn(n_samples),
    ])

    noise = rng.randn(n_samples, 10) * 0.5

    X = np.hstack([informative, correlated, noise])
    y = (2 * x1 - 1.5 * x2 + x3 + 0.5 * rng.randn(n_samples) > 0).astype(int)

    feature_names = (
        [f"info_{i}" for i in range(5)]
        + [f"corr_{i}" for i in range(5)]
        + [f"noise_{i}" for i in range(10)]
    )

    return X, y, feature_names
```

Conosciamo la verità di base: le feature 0-4 sono informative (e le feature 3 e 4 sono copie correlate di 0 e 1), le feature 5-9 sono correlate con quelle informative, le feature 10-19 sono puro rumore. Un buon metodo di selezione dovrebbe classificare 0-4 ai primi posti e 10-19 agli ultimi.

### Passo 2: soglia di varianza

```python
def variance_threshold(X, threshold=0.01):
    variances = np.var(X, axis=0)
    mask = variances > threshold
    return mask, variances
```

### Passo 3: mutual information (discreta)

```python
def discretize(x, n_bins=10):
    min_val, max_val = x.min(), x.max()
    if max_val == min_val:
        return np.zeros_like(x, dtype=int)
    bin_edges = np.linspace(min_val, max_val, n_bins + 1)
    binned = np.digitize(x, bin_edges[1:-1])
    return binned


def mutual_information(X, y, n_bins=10):
    n_samples, n_features = X.shape
    mi_scores = np.zeros(n_features)

    y_vals, y_counts = np.unique(y, return_counts=True)
    p_y = y_counts / n_samples

    for f in range(n_features):
        x_binned = discretize(X[:, f], n_bins)
        x_vals, x_counts = np.unique(x_binned, return_counts=True)
        p_x = dict(zip(x_vals, x_counts / n_samples))

        mi = 0.0
        for xv in x_vals:
            for yi, yv in enumerate(y_vals):
                joint_mask = (x_binned == xv) & (y == yv)
                p_xy = np.sum(joint_mask) / n_samples
                if p_xy > 0:
                    mi += p_xy * np.log(p_xy / (p_x[xv] * p_y[yi]))
        mi_scores[f] = mi

    return mi_scores
```

### Passo 4: Recursive Feature Elimination

```python
def simple_logistic_importance(X, y, lr=0.1, epochs=100):
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0

    for _ in range(epochs):
        z = X @ w + b
        pred = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        error = pred - y
        w -= lr * (X.T @ error) / n_samples
        b -= lr * np.mean(error)

    return w, b


def rfe(X, y, n_features_to_select=5, lr=0.1, epochs=100):
    n_total = X.shape[1]
    remaining = list(range(n_total))
    rankings = np.ones(n_total, dtype=int)
    rank = n_total

    while len(remaining) > n_features_to_select:
        X_subset = X[:, remaining]
        w, _ = simple_logistic_importance(X_subset, y, lr, epochs)
        importances = np.abs(w)

        least_idx = np.argmin(importances)
        original_idx = remaining[least_idx]
        rankings[original_idx] = rank
        rank -= 1
        remaining.pop(least_idx)

    for idx in remaining:
        rankings[idx] = 1

    selected_mask = rankings == 1
    return selected_mask, rankings
```

### Passo 5: selezione delle feature con L1

```python
def soft_threshold(w, alpha):
    return np.sign(w) * np.maximum(np.abs(w) - alpha, 0)


def l1_feature_selection(X, y, alpha=0.1, lr=0.01, epochs=500):
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0

    for _ in range(epochs):
        z = X @ w + b
        pred = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        error = pred - y

        gradient_w = (X.T @ error) / n_samples
        gradient_b = np.mean(error)

        w -= lr * gradient_w
        w = soft_threshold(w, lr * alpha)
        b -= lr * gradient_b

    selected_mask = np.abs(w) > 1e-6
    return selected_mask, w
```

### Passo 6: importanza basata sugli alberi (albero decisionale semplice)

```python
def gini_impurity(y):
    if len(y) == 0:
        return 0.0
    classes, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return 1.0 - np.sum(probs ** 2)


def best_split(X, y, feature_idx):
    values = np.unique(X[:, feature_idx])
    if len(values) <= 1:
        return None, -1.0

    best_threshold = None
    best_gain = -1.0
    parent_gini = gini_impurity(y)
    n = len(y)

    for i in range(len(values) - 1):
        threshold = (values[i] + values[i + 1]) / 2.0
        left_mask = X[:, feature_idx] <= threshold
        right_mask = ~left_mask

        n_left = np.sum(left_mask)
        n_right = np.sum(right_mask)

        if n_left == 0 or n_right == 0:
            continue

        gain = parent_gini - (n_left / n) * gini_impurity(y[left_mask]) - (n_right / n) * gini_impurity(y[right_mask])

        if gain > best_gain:
            best_gain = gain
            best_threshold = threshold

    return best_threshold, best_gain


def tree_importance(X, y, n_trees=50, max_depth=5, seed=42):
    rng = np.random.RandomState(seed)
    n_samples, n_features = X.shape
    importances = np.zeros(n_features)

    for _ in range(n_trees):
        sample_idx = rng.choice(n_samples, size=n_samples, replace=True)
        feature_subset = rng.choice(n_features, size=max(1, int(np.sqrt(n_features))), replace=False)

        X_boot = X[sample_idx]
        y_boot = y[sample_idx]

        tree_imp = _build_tree_importance(X_boot, y_boot, feature_subset, max_depth)
        importances += tree_imp

    total = importances.sum()
    if total > 0:
        importances /= total

    return importances


def _build_tree_importance(X, y, feature_subset, max_depth, depth=0):
    n_features = X.shape[1]
    importances = np.zeros(n_features)

    if depth >= max_depth or len(np.unique(y)) <= 1 or len(y) < 4:
        return importances

    best_feature = None
    best_threshold = None
    best_gain = -1.0

    for f in feature_subset:
        threshold, gain = best_split(X, y, f)
        if gain > best_gain:
            best_gain = gain
            best_feature = f
            best_threshold = threshold

    if best_feature is None or best_gain <= 0:
        return importances

    importances[best_feature] += best_gain * len(y)

    left_mask = X[:, best_feature] <= best_threshold
    right_mask = ~left_mask

    importances += _build_tree_importance(X[left_mask], y[left_mask], feature_subset, max_depth, depth + 1)
    importances += _build_tree_importance(X[right_mask], y[right_mask], feature_subset, max_depth, depth + 1)

    return importances
```

### Passo 7: esegui tutti i metodi e confrontali

Il file di codice esegue tutti e cinque i metodi sullo stesso dataset sintetico e stampa una tabella di confronto che mostra quali feature seleziona ciascun metodo.

## Usalo

Con scikit-learn la selezione delle feature è integrata nella pipeline:

```python
from sklearn.feature_selection import (
    VarianceThreshold,
    mutual_info_classif,
    RFE,
    SelectFromModel,
)
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier

vt = VarianceThreshold(threshold=0.01)
X_filtered = vt.fit_transform(X)

mi_scores = mutual_info_classif(X, y)
top_k = np.argsort(mi_scores)[-10:]

rfe_selector = RFE(LogisticRegression(), n_features_to_select=10)
rfe_selector.fit(X, y)
X_rfe = rfe_selector.transform(X)

lasso_selector = SelectFromModel(Lasso(alpha=0.01))
lasso_selector.fit(X, y)
X_lasso = lasso_selector.transform(X)

rf = RandomForestClassifier(n_estimators=100)
rf.fit(X, y)
importances = rf.feature_importances_
```

Le implementazioni da zero mostrano esattamente che cosa accade dentro ciascun metodo. La soglia di varianza è solo il calcolo di `var(X, axis=0)` con l'applicazione di una maschera. La mutual information consiste nel contare le frequenze congiunte e marginali in una tabella di contingenza. RFE è un ciclo che addestra, ordina e pota. L1 è la discesa del gradiente con un passo di soft-thresholding. L'importanza degli alberi accumula le riduzioni di impurità lungo gli split. Nessuna magia: solo statistica e cicli.

Le versioni di sklearn aggiungono robustezza (per esempio mutual_info_classif usa la stima di densità k-NN invece del binning), velocità (implementazioni in C) e integrazione nelle pipeline.

## Mettilo in produzione

Questa lezione produce:
- `outputs/skill-feature-selector.md`: un albero decisionale di riferimento rapido per scegliere il giusto metodo di selezione delle feature

## Esercizi

1. **Forward selection**: implementa l'opposto di RFE. Parti da zero feature. A ogni passo aggiungi la feature che migliora di più le prestazioni del modello. Fermati quando aggiungere feature non aiuta più. Confronta le feature selezionate con i risultati di RFE. Quale è più veloce? Quale dà risultati migliori?

2. **Stability selection**: esegui la selezione con L1 50 volte, ogni volta su un sottocampione casuale dell'80% dei dati, con valori di alpha leggermente diversi. Conta quanto spesso viene selezionata ciascuna feature. Le feature selezionate in più dell'80% delle esecuzioni sono "stabili". Confronta le feature stabili con la selezione L1 a esecuzione singola. Quale è più affidabile?

3. **Rilevamento della multicollinearità**: calcola la matrice di correlazione di tutte le feature. Implementa una funzione che, data una soglia di correlazione (per esempio 0.9), rimuove una feature da ogni coppia fortemente correlata (tenendo quella con mutual information più alta rispetto al target). Provala sul dataset sintetico e verifica che rimuova le feature correlate ridondanti.

4. **Pipeline di selezione delle feature**: concatena soglia di varianza, filtro di mutual information e RFE in un'unica pipeline. Prima rimuovi le feature a varianza quasi nulla, poi tieni il 50% migliore per mutual information, poi esegui RFE sulle sopravvissute. Confronta questa pipeline con l'esecuzione di RFE da sola su tutte le feature. La pipeline è più veloce? È altrettanto accurata?

5. **Permutation importance da zero**: implementa la permutation importance. Per ogni feature, mescola i suoi valori 10 volte e misura il calo medio del punteggio F1. Confronta la classifica con l'importanza basata sugli alberi. Trova i casi in cui non concordano e spiega perché (suggerimento: feature correlate).

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Metodo filter | "Valutare le feature in modo indipendente" | Un approccio di selezione che ordina le feature con una misura statistica senza addestrare un modello, valutando ciascuna feature in isolamento |
| Metodo wrapper | "Usare il modello per scegliere le feature" | Un approccio di selezione che valuta sottoinsiemi di feature addestrando un modello e usandone le prestazioni come criterio di scelta |
| Metodo embedded | "Il modello seleziona le feature durante l'addestramento" | Selezione delle feature che avviene durante il fitting del modello, come la regolarizzazione L1 che porta i pesi a zero |
| Mutual information | "Quanto una variabile dice di un'altra" | Una misura della riduzione di incertezza su $Y$ data la conoscenza di $X$, che coglie sia le dipendenze lineari sia quelle non lineari |
| Recursive Feature Elimination | "Addestra, ordina, pota, ripeti" | Un metodo wrapper iterativo che addestra un modello, rimuove la o le feature meno importanti e ripete finché si raggiunge il numero desiderato |
| Regolarizzazione L1 / Lasso | "Penalità che uccide le feature" | Aggiungere alla funzione di loss la somma dei valori assoluti dei pesi, che porta a zero esatto i pesi delle feature non importanti |
| Soglia di varianza | "Rimuovere le feature costanti" | Scartare le feature la cui varianza tra i campioni è inferiore a una soglia specificata, eliminando feature che non portano informazione |
| Importanza delle feature | "Quali feature contano di più" | Un punteggio che indica quanto ciascuna feature contribuisce alle previsioni del modello, calcolato dai guadagni degli split (alberi) o dall'entità dei coefficienti (modelli lineari) |
| Permutation importance | "Mescola e misura il danno" | Valutare l'importanza di una feature mescolandone a caso i valori e misurando il conseguente calo di prestazioni del modello |
| Maledizione della dimensionalità | "Troppe feature, pochi dati" | Il fenomeno per cui aggiungere feature fa crescere esponenzialmente il volume dello spazio delle feature, rendendo i dati sparsi e le distanze prive di significato |

## Letture consigliate

- [An Introduction to Variable and Feature Selection (Guyon & Elisseeff, 2003)](https://jmlr.org/papers/v3/guyon03a.html): la rassegna fondamentale sui metodi di selezione delle feature, ancora molto citata
- [scikit-learn Feature Selection Guide](https://scikit-learn.org/stable/modules/feature_selection.html): riferimento pratico per i metodi filter, wrapper ed embedded con esempi di codice
- [Stability Selection (Meinshausen & Buhlmann, 2010)](https://arxiv.org/abs/0809.2932): combina il sottocampionamento con la selezione delle feature per risultati robusti e riproducibili
- [Beware Default Random Forest Importances (Strobl et al., 2007)](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-8-25): dimostra il bias di cardinalità nell'importanza basata sugli alberi e propone l'importanza condizionale come alternativa
