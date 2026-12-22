# Ensemble Methods

> Un gruppo di weak learner, combinati nel modo giusto, diventa uno strong learner. Non è una metafora. È un teorema.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 2, Lesson 10 (Bias-Variance Tradeoff)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Implementare da zero AdaBoost e il gradient boosting e spiegare come il boosting riduca il bias in modo sequenziale
- Costruire un ensemble di bagging e mostrare come la media di modelli decorrelati riduca la varianza senza aumentare il bias
- Confrontare bagging, boosting e stacking in base alla componente di errore che ciascun metodo colpisce
- Valutare la diversità di un ensemble e spiegare perché l'accuratezza del voto di maggioranza migliora con più weak learner indipendenti

## Il problema

Un singolo albero decisionale è veloce da addestrare e facile da interpretare, ma va in overfitting. Un singolo modello lineare va in underfitting su confini complessi. Potresti passare giorni a progettare l'architettura perfetta. Oppure puoi combinare un gruppo di modelli imperfetti e ottenere qualcosa di meglio di ciascuno di essi.

Gli ensemble method fanno esattamente questo. Sono la tecnica più affidabile per vincere le competizioni Kaggle sui dati tabulari, fanno funzionare la maggior parte dei sistemi ML in produzione e mostrano il compromesso bias-varianza in azione. Il bagging riduce la varianza. Il boosting riduce il bias. Lo stacking impara di quali modelli fidarsi per quali input.

## Il concetto

### Perché gli ensemble funzionano

Supponi di avere $N$ classificatori indipendenti, ciascuno con accuratezza $p > 0.5$. Il voto di maggioranza ha accuratezza:

```math
P(\text{majority correct}) = \sum_{k > N/2} \binom{N}{k} p^k (1-p)^{N-k}
```

Con 21 classificatori da 60% di accuratezza ciascuno, il voto di maggioranza arriva a circa il 74%. Con 101 classificatori sale all'84%. Gli errori si cancellano quando i modelli sbagliano in modi diversi.

Il requisito chiave è la **diversità**. Se tutti i modelli fanno gli stessi errori, combinarli non serve a nulla. Gli ensemble funzionano perché producono modelli diversi attraverso:

- Sottoinsiemi diversi dei dati di addestramento (bagging)
- Sottoinsiemi diversi di feature (random forest)
- Correzione sequenziale degli errori (boosting)
- Famiglie di modelli diverse (stacking)

### Bagging (Bootstrap Aggregating)

Il bagging crea diversità addestrando ogni modello su un diverso campione bootstrap dei dati di addestramento.

```mermaid
flowchart TD
    D[Training Data] --> B1[Bootstrap Sample 1]
    D --> B2[Bootstrap Sample 2]
    D --> B3[Bootstrap Sample 3]
    D --> BN[Bootstrap Sample N]

    B1 --> M1[Model 1]
    B2 --> M2[Model 2]
    B3 --> M3[Model 3]
    BN --> MN[Model N]

    M1 --> V[Average or Majority Vote]
    M2 --> V
    M3 --> V
    MN --> V

    V --> P[Final Prediction]
```

Un campione bootstrap viene estratto con reinserimento dai dati originali, con la stessa dimensione dell'originale. In ogni bootstrap compare circa il 63.2% dei campioni unici. Il restante 36.8% (campioni out-of-bag) fornisce un validation set gratuito.

Il bagging riduce la varianza senza aumentare molto il bias. Ogni singolo albero va in overfitting sul proprio campione bootstrap, ma l'overfitting è diverso per ogni albero, quindi la media cancella il rumore.

Le **Random Forest** sono bagging con una variante in più: a ogni split viene considerato solo un sottoinsieme casuale di feature. Questo impone ancora più diversità tra gli alberi. Il numero tipico di feature candidate è `sqrt(n_features)` per la classificazione e `n_features / 3` per la regressione.

### Boosting (correzione sequenziale degli errori)

Il boosting addestra i modelli in sequenza. Ogni nuovo modello si concentra sugli esempi che i modelli precedenti hanno sbagliato.

```mermaid
flowchart LR
    D[Data with weights] --> M1[Model 1]
    M1 --> E1[Find errors]
    E1 --> W1[Increase weights on errors]
    W1 --> M2[Model 2]
    M2 --> E2[Find errors]
    E2 --> W2[Increase weights on errors]
    W2 --> M3[Model 3]
    M3 --> F[Weighted sum of all models]
```

Il boosting riduce il bias. Ogni nuovo modello corregge gli errori sistematici dell'ensemble fin lì costruito. La predizione finale è una somma pesata di tutti i modelli, in cui i modelli migliori hanno pesi più alti.

Il compromesso: il boosting può andare in overfitting se esegui troppi round, perché continua ad adattarsi a esempi sempre più difficili, alcuni dei quali possono essere rumore.

### AdaBoost

AdaBoost (Adaptive Boosting) è stato il primo algoritmo di boosting pratico. Funziona con qualsiasi base learner, tipicamente decision stump (alberi di profondità 1).

L'algoritmo:

```
1. Initialize sample weights: w_i = 1/N for all i

2. For t = 1 to T:
   a. Train weak learner h_t on weighted data
   b. Compute weighted error:
      err_t = sum(w_i * I(h_t(x_i) != y_i)) / sum(w_i)
   c. Compute model weight:
      alpha_t = 0.5 * ln((1 - err_t) / err_t)
   d. Update sample weights:
      w_i = w_i * exp(-alpha_t * y_i * h_t(x_i))
   e. Normalize weights to sum to 1

3. Final prediction: H(x) = sign(sum(alpha_t * h_t(x)))
```

I modelli con errore più basso ottengono un alpha più alto. I campioni classificati in modo errato ricevono pesi più alti, così il modello successivo si concentra su di essi.

### Gradient boosting

Il gradient boosting generalizza il boosting a funzioni di loss arbitrarie. Invece di ripesare i campioni, adatta ogni nuovo modello ai residui (il gradiente negativo della loss) dell'ensemble corrente.

```
1. Initialize: F_0(x) = argmin_c sum(L(y_i, c))

2. For t = 1 to T:
   a. Compute pseudo-residuals:
      r_i = -dL(y_i, F_{t-1}(x_i)) / dF_{t-1}(x_i)
   b. Fit a tree h_t to the residuals r_i
   c. Find optimal step size:
      gamma_t = argmin_gamma sum(L(y_i, F_{t-1}(x_i) + gamma * h_t(x_i)))
   d. Update:
      F_t(x) = F_{t-1}(x) + learning_rate * gamma_t * h_t(x)

3. Final prediction: F_T(x)
```

Per la loss a errore quadratico, gli pseudo-residui sono semplicemente i residui veri: $r_i = y_i - F_{t-1}(x_i)$. Ogni albero adatta letteralmente gli errori dell'ensemble precedente.

Il learning rate (shrinkage) controlla quanto contribuisce ogni albero. Learning rate più piccoli richiedono più alberi ma generalizzano meglio. Valori tipici: da 0.01 a 0.3.

### XGBoost: perché domina i dati tabulari

XGBoost (eXtreme Gradient Boosting) è gradient boosting con ottimizzazioni ingegneristiche che lo rendono veloce, accurato e resistente all'overfitting:

- **Obiettivo regolarizzato:** penalità L1 e L2 sui pesi delle foglie evitano che i singoli alberi siano troppo sicuri
- **Approssimazione del secondo ordine:** usa sia le derivate prime sia le seconde della loss, ottenendo decisioni di split migliori
- **Split consapevoli della sparsità:** gestisce nativamente i valori mancanti imparando a ogni split la direzione migliore per i dati mancanti
- **Sottocampionamento delle colonne:** come le random forest, campiona le feature a ogni split per aumentare la diversità
- **Weighted quantile sketch:** trova in modo efficiente i punti di split per le feature continue su dati distribuiti
- **Struttura a blocchi consapevole della cache:** layout di memoria ottimizzato per le cache line della CPU

Sui dati tabulari XGBoost (e il suo successore LightGBM) supera in modo costante le reti neurali. Non cambierà tanto presto. Se i tuoi dati stanno in una tabella con righe e colonne, parti dal gradient boosting.

### Stacking (meta-learning)

Lo stacking usa le predizioni di più modelli di base come feature per un meta-learner.

```mermaid
flowchart TD
    D[Training Data] --> M1[Model 1: Random Forest]
    D --> M2[Model 2: SVM]
    D --> M3[Model 3: Logistic Regression]

    M1 --> P1[Predictions 1]
    M2 --> P2[Predictions 2]
    M3 --> P3[Predictions 3]

    P1 --> META[Meta-Learner]
    P2 --> META
    P3 --> META

    META --> F[Final Prediction]
```

Il meta-learner impara di quale modello di base fidarsi per quali input. Se la random forest è migliore in certe regioni e la SVM in altre, il meta-learner imparerà a instradare di conseguenza.

Per evitare il data leakage, le predizioni dei modelli di base vanno generate tramite cross-validation sul training set. Non addestrare mai i modelli di base e non generare le meta-feature sugli stessi dati.

### Voting

L'ensemble più semplice. Si combinano direttamente le predizioni.

- **Hard voting:** voto di maggioranza sulle etichette di classe.
- **Soft voting:** media delle probabilità predette, si sceglie la classe con la probabilità media più alta. Di solito è migliore perché usa l'informazione sulla confidenza.

```figure
f3-ensemble-average
```

## Costruiscilo

### Passo 1: Decision Stump (base learner)

Il codice in `code/ensembles.py` implementa tutto da zero. Partiamo da un decision stump: un albero con un solo split.

```python
class DecisionStump:
    def __init__(self):
        self.feature_idx = None
        self.threshold = None
        self.polarity = 1
        self.alpha = None

    def fit(self, X, y, weights):
        n_samples, n_features = X.shape
        best_error = float("inf")

        for f in range(n_features):
            thresholds = np.unique(X[:, f])
            for thresh in thresholds:
                for polarity in [1, -1]:
                    pred = np.ones(n_samples)
                    pred[polarity * X[:, f] < polarity * thresh] = -1
                    error = np.sum(weights[pred != y])
                    if error < best_error:
                        best_error = error
                        self.feature_idx = f
                        self.threshold = thresh
                        self.polarity = polarity

    def predict(self, X):
        n = X.shape[0]
        pred = np.ones(n)
        idx = self.polarity * X[:, self.feature_idx] < self.polarity * self.threshold
        pred[idx] = -1
        return pred
```

### Passo 2: AdaBoost da zero

```python
class AdaBoostScratch:
    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators
        self.stumps = []
        self.alphas = []

    def fit(self, X, y):
        n = X.shape[0]
        weights = np.full(n, 1 / n)

        for _ in range(self.n_estimators):
            stump = DecisionStump()
            stump.fit(X, y, weights)
            pred = stump.predict(X)

            err = np.sum(weights[pred != y])
            err = np.clip(err, 1e-10, 1 - 1e-10)

            alpha = 0.5 * np.log((1 - err) / err)
            weights *= np.exp(-alpha * y * pred)
            weights /= weights.sum()

            stump.alpha = alpha
            self.stumps.append(stump)
            self.alphas.append(alpha)

    def predict(self, X):
        total = sum(a * s.predict(X) for a, s in zip(self.alphas, self.stumps))
        return np.sign(total)
```

### Passo 3: gradient boosting da zero

```python
class GradientBoostingScratch:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.lr = learning_rate
        self.max_depth = max_depth
        self.trees = []
        self.initial_pred = None

    def fit(self, X, y):
        self.initial_pred = np.mean(y)
        current_pred = np.full(len(y), self.initial_pred)

        for _ in range(self.n_estimators):
            residuals = y - current_pred
            tree = SimpleRegressionTree(max_depth=self.max_depth)
            tree.fit(X, residuals)
            update = tree.predict(X)
            current_pred += self.lr * update
            self.trees.append(tree)

    def predict(self, X):
        pred = np.full(X.shape[0], self.initial_pred)
        for tree in self.trees:
            pred += self.lr * tree.predict(X)
        return pred
```

### Passo 4: confronto con sklearn

Il codice verifica che le nostre implementazioni da zero producano un'accuratezza simile a `AdaBoostClassifier` e `GradientBoostingClassifier` di sklearn, e confronta tutti i metodi fianco a fianco.

## Usalo

### Quando usare ciascun metodo

| Metodo | Riduce | Ideale per | Attenzione a |
|--------|---------|----------|---------------|
| Bagging / Random Forest | Varianza | Dati rumorosi, molte feature | Non aiuta con il bias |
| AdaBoost | Bias | Dati puliti, base learner semplici | Sensibile a outlier e rumore |
| Gradient Boosting | Bias | Dati tabulari, competizioni | Lento da addestrare, facile andare in overfitting senza tuning |
| XGBoost / LightGBM | Entrambi | ML tabulare in produzione | Molti iperparametri |
| Stacking | Entrambi | Spremere l'ultimo 1-2% di accuratezza | Complesso, rischio di overfitting del meta-learner |
| Voting | Varianza | Combinazione rapida di modelli diversi | Aiuta solo se i modelli sono diversi |

### Lo stack di produzione per i dati tabulari

Per la maggior parte dei problemi di predizione su dati tabulari, questo è l'ordine in cui provare:

1. **LightGBM o XGBoost** con parametri predefiniti
2. Ottimizza n_estimators, learning_rate, max_depth, min_child_weight
3. Se ti serve l'ultimo 0.5%, costruisci un ensemble di stacking con 3-5 modelli diversi
4. Usa la cross-validation in tutto il processo

Le reti neurali sui dati tabulari sono quasi sempre peggiori del gradient boosting, nonostante i continui tentativi della ricerca. TabNet, NODE e architetture simili ogni tanto lo eguagliano, ma battono raramente un XGBoost ben ottimizzato.

## Mettilo in produzione

Questa lezione produce `outputs/prompt-ensemble-selector.md` -- un prompt che ti aiuta a scegliere il metodo di ensemble giusto per un dato dataset. Descrivi i tuoi dati (dimensione, tipi di feature, livello di rumore, bilanciamento delle classi) e il problema che stai risolvendo. Il prompt percorre una checklist decisionale, raccomanda un metodo, suggerisce iperparametri di partenza e avverte sugli errori comuni per quel metodo. Produce anche `outputs/skill-ensemble-builder.md` con la guida completa alla selezione.

## Esercizi

1. Modifica l'implementazione di AdaBoost per tracciare l'accuratezza di addestramento dopo ogni round. Disegna il grafico accuratezza contro numero di estimatori. Quando converge?

2. Implementa da zero una random forest aggiungendo il sottocampionamento casuale delle feature all'albero di regressione. Addestra 100 alberi con `max_features=sqrt(n_features)` e fai la media delle predizioni. Confronta la riduzione di varianza con quella di un singolo albero.

3. Nell'implementazione del gradient boosting aggiungi l'early stopping: traccia la loss di validazione dopo ogni round e fermati quando non è migliorata per 10 round consecutivi. Di quanti alberi ha davvero bisogno?

4. Costruisci un ensemble di stacking con tre modelli di base (regressione logistica, albero decisionale, k-nearest neighbors) e un meta-learner a regressione logistica. Usa la cross-validation a 5 fold per generare le meta-feature. Confrontalo con ciascun modello di base da solo.

5. Esegui XGBoost sullo stesso dataset con parametri predefiniti. Confronta la sua accuratezza con il tuo gradient boosting da zero. Misura il tempo di entrambi. Quanto è grande la differenza di velocità?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Bagging | "Addestrare su sottoinsiemi casuali" | Bootstrap aggregating: addestra modelli su campioni bootstrap e fai la media delle predizioni per ridurre la varianza |
| Boosting | "Concentrarsi sugli esempi difficili" | Addestra modelli in sequenza, ciascuno correggendo gli errori dell'ensemble fin lì costruito, per ridurre il bias |
| AdaBoost | "Ripesare i dati" | Boosting tramite aggiornamento dei pesi dei campioni; i punti classificati in modo errato ricevono più peso per il learner successivo |
| Gradient boosting | "Adattare i residui" | Boosting che adatta ogni nuovo modello al gradiente negativo della funzione di loss |
| XGBoost | "L'arma di Kaggle" | Gradient boosting con regolarizzazione, ottimizzazione del secondo ordine e trucchi di velocità a livello di sistema |
| Stacking | "Modelli sopra i modelli" | Usa le predizioni dei modelli di base come feature di input per un meta-learner |
| Random forest | "Tanti alberi randomizzati" | Bagging con alberi decisionali, con sottocampionamento casuale delle feature a ogni split per aumentare la diversità |
| Ensemble diversity | "Sbagliare in modi diversi" | I modelli devono avere errori non correlati perché l'ensemble migliori rispetto ai singoli |
| Out-of-bag error | "Validazione gratis" | I campioni non estratti in un bootstrap (~36.8%) fanno da validation set senza bisogno di un holdout |

## Letture consigliate

- [Schapire & Freund: Boosting: Foundations and Algorithms](https://mitpress.mit.edu/9780262526036/) -- il libro dei creatori di AdaBoost
- [Friedman: Greedy Function Approximation: A Gradient Boosting Machine (2001)](https://doi.org/10.1214/aos/1013203451) -- il paper originale sul gradient boosting
- [Chen & Guestrin: XGBoost (2016)](https://arxiv.org/abs/1603.02754) -- il paper su XGBoost
- [Wolpert: Stacked Generalization (1992)](https://www.sciencedirect.com/science/article/abs/pii/S0893608005800231) -- il paper originale sullo stacking
- [scikit-learn Ensemble Methods](https://scikit-learn.org/stable/modules/ensemble.html) -- riferimento pratico
