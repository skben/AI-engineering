# Hyperparameter Tuning

> Gli iperparametri sono le manopole che giri prima che inizi l'addestramento. Girarle bene fa la differenza tra un modello mediocre e uno ottimo.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 2, Lesson 11 (Ensemble Methods)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare da zero grid search, random search e ottimizzazione bayesiana e confrontarne l'efficienza di campionamento
- Spiegare perché la random search batte la grid search quando la maggior parte degli iperparametri ha bassa dimensionalità effettiva
- Costruire un ciclo di ottimizzazione bayesiana con un modello surrogato e una funzione di acquisizione per guidare la ricerca
- Progettare una strategia di tuning degli iperparametri che eviti l'overfitting sul validation set tramite una corretta cross-validation

## Il problema

Il tuo modello di gradient boosting ha un learning rate, un numero di alberi, una profondità massima, un numero minimo di campioni per foglia, un rapporto di subsample e un rapporto di campionamento delle colonne. Sono sei iperparametri. Se ognuno ha 5 valori ragionevoli, la griglia ha $5^6 = 15{,}625$ combinazioni. Addestrarne una richiede 10 secondi. Sono 43 ore di calcolo per provarle tutte.

La grid search è l'approccio ovvio e il peggiore su larga scala. La random search fa meglio con meno calcolo. L'ottimizzazione bayesiana fa ancora meglio, perché impara dalle valutazioni passate. Sapere quale strategia usare, e quali iperparametri contano davvero, fa risparmiare giorni di tempo GPU sprecato.

## Il concetto

### Parametri contro iperparametri

I parametri si apprendono durante l'addestramento (pesi, bias, soglie di split). Gli iperparametri si fissano prima dell'inizio dell'addestramento e controllano come avviene l'apprendimento.

| Iperparametro | Che cosa controlla | Intervallo tipico |
|---------------|-----------------|---------------|
| Learning rate | Ampiezza del passo a ogni aggiornamento | da 0.001 a 1.0 |
| Numero di alberi/epoch | Quanto a lungo addestrare | da 10 a 10,000 |
| Max depth | Complessità del modello | da 1 a 30 |
| Regolarizzazione ($\lambda$) | Prevenzione dell'overfitting | da 0.0001 a 100 |
| Batch size | Rumore nella stima del gradiente | da 16 a 512 |
| Dropout rate | Frazione di neuroni scartati | da 0.0 a 0.5 |

### Grid search

La grid search valuta ogni combinazione dei valori specificati. È esaustiva e facile da capire, ma cresce in modo esponenziale con il numero di iperparametri.

```
Grid for 2 hyperparameters:

  learning_rate: [0.01, 0.1, 1.0]
  max_depth:     [3, 5, 7]

  Evaluations: 3 x 3 = 9 combinations

  (0.01, 3)  (0.01, 5)  (0.01, 7)
  (0.1,  3)  (0.1,  5)  (0.1,  7)
  (1.0,  3)  (1.0,  5)  (1.0,  7)
```

La grid search ha un difetto di fondo: se un iperparametro conta e l'altro no, la maggior parte delle valutazioni è sprecata. Con 9 valutazioni ottieni solo 3 valori distinti del parametro importante.

### Random search

La random search campiona gli iperparametri da distribuzioni invece che da una griglia. Con lo stesso budget di 9 valutazioni ottieni 9 valori distinti per ogni iperparametro.

```mermaid
flowchart LR
    subgraph Grid Search
        G1[3 unique learning rates]
        G2[3 unique max depths]
        G3[9 total evaluations]
    end

    subgraph Random Search
        R1[9 unique learning rates]
        R2[9 unique max depths]
        R3[9 total evaluations]
    end
```

Perché il random batte la griglia (Bergstra & Bengio, 2012):

- La maggior parte degli iperparametri ha bassa dimensionalità effettiva. Di solito solo 1-2 iperparametri su 6 contano per un dato problema.
- La grid search spreca valutazioni sulle dimensioni poco importanti.
- A parità di budget, la random search copre più densamente le dimensioni importanti.
- Con 60 prove casuali hai il 95% di probabilità di trovare un punto entro il 5% dall'ottimo (se nello spazio di ricerca ne esiste uno).

### Ottimizzazione bayesiana

La random search ignora i risultati. Non impara che learning rate alti causano divergenza o che la profondità 3 batte in modo costante la profondità 10. L'ottimizzazione bayesiana usa le valutazioni passate per decidere dove cercare dopo.

```mermaid
flowchart TD
    A[Define search space] --> B[Evaluate initial random points]
    B --> C[Fit surrogate model to results]
    C --> D[Use acquisition function to pick next point]
    D --> E[Evaluate the model at that point]
    E --> F{Budget exhausted?}
    F -->|No| C
    F -->|Yes| G[Return best hyperparameters found]
```

I due componenti chiave:

**Modello surrogato:** un modello economico da valutare (di solito un processo gaussiano) che approssima la costosa funzione obiettivo. Fornisce sia una predizione sia una stima dell'incertezza in qualsiasi punto dello spazio di ricerca.

**Funzione di acquisizione:** decide dove valutare dopo bilanciando sfruttamento (cercare vicino ai punti buoni noti) ed esplorazione (cercare dove l'incertezza è alta). Scelte comuni:

- **Expected Improvement (EI):** quanto miglioramento rispetto al migliore attuale ci aspettiamo in questo punto?
- **Upper Confidence Bound (UCB):** predizione più un multiplo dell'incertezza. Un UCB alto significa promettente oppure inesplorato.
- **Probability of Improvement (PI):** qual è la probabilità che questo punto superi il migliore attuale?

L'ottimizzazione bayesiana di solito trova iperparametri migliori della random search con 2-5 volte meno valutazioni. Il costo aggiuntivo di adattare il modello surrogato è trascurabile rispetto all'addestramento del modello vero.

### Early stopping

Non ogni addestramento deve arrivare in fondo. Se una configurazione è chiaramente cattiva dopo 10 epoch, fermala e passa oltre. Questo è l'early stopping nel contesto della ricerca di iperparametri.

Strategie:
- **Basata sulla pazienza:** fermati se la loss di validazione non migliora per N epoch consecutive
- **Median pruning:** fermati se il risultato intermedio della prova è peggiore della mediana delle prove completate allo stesso step
- **Hyperband:** assegna piccoli budget a molte configurazioni, poi aumenta progressivamente il budget per le migliori

Hyperband è particolarmente efficace. Parte con 81 configurazioni da 1 epoch ciascuna, tiene il terzo migliore, dà loro 3 epoch, tiene il terzo migliore, e così via. Trova buone configurazioni 10-50 volte più in fretta che valutando tutte le configurazioni con il budget completo.

### Scheduler del learning rate

Il learning rate è quasi sempre l'iperparametro più importante. Invece di tenerlo fisso, gli scheduler lo regolano durante l'addestramento.

| Scheduler | Formula | Quando usarlo |
|-----------|---------|-------------|
| Step decay | Moltiplica per 0.1 ogni N epoch | Addestramento classico delle CNN |
| Cosine annealing | $\text{lr} \cdot 0.5 \cdot (1 + \cos(\pi t / T))$ | Predefinito moderno |
| Warmup + decay | Aumento lineare poi decadimento a coseno | Transformer |
| One-cycle | Aumenta poi diminuisce in un solo ciclo | Convergenza rapida |
| Reduce on plateau | Riduce di un fattore quando la metrica ristagna | Predefinito sicuro |

### Importanza degli iperparametri

Non tutti gli iperparametri contano allo stesso modo. La ricerca sulle random forest (Probst et al., 2019) e sul gradient boosting mostra schemi coerenti:

**Importanza alta:**
- Learning rate (ottimizzalo sempre per primo)
- Numero di estimatori / epoch (usa l'early stopping invece di ottimizzarlo)
- Forza della regolarizzazione

**Importanza media:**
- Max depth / numero di layer
- Min samples per foglia / weight decay
- Rapporto di subsample

**Importanza bassa:**
- Max features (per le random forest)
- La scelta specifica della funzione di attivazione
- Batch size (entro un intervallo ragionevole)

Ottimizza prima quelli importanti, lascia gli altri ai valori predefiniti.

### Strategia pratica

```mermaid
flowchart TD
    A[Start with defaults] --> B[Coarse random search: 20-50 trials]
    B --> C[Identify important hyperparameters]
    C --> D[Fine random or Bayesian search: 50-100 trials in narrowed space]
    D --> E[Final model with best hyperparameters]
    E --> F[Retrain on full training data]
```

Il flusso di lavoro concreto:

1. **Parti dai valori predefiniti della libreria.** Li hanno scelti professionisti esperti e spesso portano all'80% del risultato.
2. **Random search grossolana.** Intervalli ampi, 20-50 prove. Usa l'early stopping per fermare in fretta le prove cattive.
3. **Analizza i risultati.** Quali iperparametri correlano con le prestazioni? Restringi lo spazio di ricerca.
4. **Ricerca fine.** Ottimizzazione bayesiana o random search mirata nello spazio ristretto. 50-100 prove.
5. **Riaddestra su tutti i dati di addestramento** con i migliori iperparametri trovati.

### Integrazione con la cross-validation

Ottimizzare gli iperparametri su un singolo split di validazione è rischioso. I migliori iperparametri potrebbero andare in overfitting su quel fold di validazione specifico. La nested cross-validation risolve il problema usando due cicli:

- **Ciclo esterno** (valutazione): divide i dati in train+val e test. Riporta una prestazione non distorta.
- **Ciclo interno** (tuning): divide train+val in train e val. Trova i migliori iperparametri.

```mermaid
flowchart TD
    D[Full Dataset] --> O1[Outer Fold 1: Test]
    D --> O2[Outer Fold 2: Test]
    D --> O3[Outer Fold 3: Test]
    D --> O4[Outer Fold 4: Test]
    D --> O5[Outer Fold 5: Test]

    O1 --> I1[Inner 5-fold CV on remaining data]
    I1 --> T1[Best hyperparams for fold 1]
    T1 --> E1[Evaluate on outer test fold 1]

    O2 --> I2[Inner 5-fold CV on remaining data]
    I2 --> T2[Best hyperparams for fold 2]
    T2 --> E2[Evaluate on outer test fold 2]
```

Ogni fold esterno trova in modo indipendente i propri migliori iperparametri. I punteggi esterni sono una stima non distorta della prestazione di generalizzazione.

Con sklearn:

```python
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor

inner_cv = GridSearchCV(
    GradientBoostingRegressor(),
    param_grid={
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [2, 3, 5],
        "n_estimators": [50, 100, 200],
    },
    cv=5,
    scoring="neg_mean_squared_error",
)

outer_scores = cross_val_score(
    inner_cv, X, y, cv=5, scoring="neg_mean_squared_error"
)

print(f"Nested CV MSE: {-outer_scores.mean():.4f} +/- {outer_scores.std():.4f}")
```

È costoso (5 fold esterni x 5 fold interni x 27 punti della griglia = 675 addestramenti), ma ti dà una stima affidabile della prestazione. Usala quando riporti i risultati finali in un paper o quando la posta in gioco della decisione è alta.

### Consigli pratici

**Parti dal learning rate.** È sempre l'iperparametro più importante per i metodi basati sul gradiente. Un cattivo learning rate rende irrilevante tutto il resto. Fissa gli altri iperparametri ai valori predefiniti ed esplora prima il learning rate.

**Usa distribuzioni log-uniformi per learning rate e regolarizzazione.** La differenza tra 0.001 e 0.01 conta quanto la differenza tra 0.1 e 1.0. Cercare in modo lineare spreca budget all'estremo alto.

**Usa l'early stopping invece di ottimizzare n_estimators.** Per boosting e reti neurali, imposta n_estimators o epoch a un valore alto e lascia che sia l'early stopping a decidere quando fermarsi. Così togli un iperparametro dalla ricerca.

**Allocazione del budget.** Dedica il 60% del budget di tuning ai 2 iperparametri più importanti. Dedica il restante 40% a tutto il resto. I primi 2 spiegano la maggior parte della variazione di prestazioni.

**La scala conta.** Non cercare mai il batch size su scala logaritmica (16, 32, 64 vanno bene). Cerca sempre il learning rate su scala logaritmica. Adatta la distribuzione di ricerca al modo in cui l'iperparametro influenza il modello.

| Tipo di modello | Iperparametri principali | Ricerca consigliata | Budget |
|-----------|--------------------|--------------------|--------|
| Random Forest | n_estimators, max_depth, min_samples_leaf | Random search, 50 prove | Basso (addestramento veloce) |
| Gradient Boosting | learning_rate, n_estimators, max_depth | Bayesiana, 100 prove + early stopping | Medio |
| Rete neurale | learning_rate, weight_decay, batch_size | Bayesiana o random, 100+ prove | Alto (addestramento lento) |
| SVM | C, gamma (kernel RBF) | Griglia su scala log, 25-50 prove | Basso (2 parametri) |
| Lasso/Ridge | alpha | Ricerca 1D su scala log, 20 prove | Bassissimo |
| XGBoost | learning_rate, max_depth, subsample, colsample | Bayesiana, 100-200 prove + early stopping | Medio |

**Nel dubbio:** random search con un numero di prove pari al doppio del numero di iperparametri (per esempio 6 iperparametri = 12+ prove come minimo). Ti sorprenderà quante volte una random search da 50 prove batte una grid search progettata con cura.

```figure
k-fold-cv
```

## Costruiscilo

### Passo 1: grid search da zero

Il codice in `code/tuning.py` implementa da zero grid search, random search e un semplice ottimizzatore bayesiano.

```python
def grid_search(model_fn, param_grid, X_train, y_train, X_val, y_val):
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    best_score = -float("inf")
    best_params = None
    n_evals = 0

    for combo in itertools.product(*values):
        params = dict(zip(keys, combo))
        model = model_fn(**params)
        model.fit(X_train, y_train)
        score = evaluate(model, X_val, y_val)
        n_evals += 1

        if score > best_score:
            best_score = score
            best_params = params

    return best_params, best_score, n_evals
```

### Passo 2: random search da zero

```python
def random_search(model_fn, param_distributions, X_train, y_train,
                  X_val, y_val, n_iter=50, seed=42):
    rng = np.random.RandomState(seed)
    best_score = -float("inf")
    best_params = None

    for _ in range(n_iter):
        params = {k: sample(v, rng) for k, v in param_distributions.items()}
        model = model_fn(**params)
        model.fit(X_train, y_train)
        score = evaluate(model, X_val, y_val)

        if score > best_score:
            best_score = score
            best_params = params

    return best_params, best_score, n_iter
```

### Passo 3: ottimizzazione bayesiana (semplificata)

L'idea di fondo: adatta un processo gaussiano alle coppie osservate (iperparametro, punteggio), poi usa una funzione di acquisizione per decidere dove guardare dopo.

```python
class SimpleBayesianOptimizer:
    def __init__(self, search_space, n_initial=5):
        self.search_space = search_space
        self.n_initial = n_initial
        self.X_observed = []
        self.y_observed = []

    def _kernel(self, x1, x2, length_scale=1.0):
        dists = np.sum((x1[:, None, :] - x2[None, :, :]) ** 2, axis=2)
        return np.exp(-0.5 * dists / length_scale ** 2)

    def _fit_gp(self, X_new):
        X_obs = np.array(self.X_observed)
        y_obs = np.array(self.y_observed)
        y_mean = y_obs.mean()
        y_centered = y_obs - y_mean

        K = self._kernel(X_obs, X_obs) + 1e-4 * np.eye(len(X_obs))
        K_star = self._kernel(X_new, X_obs)

        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_centered))
        mu = K_star @ alpha + y_mean

        v = np.linalg.solve(L, K_star.T)
        var = 1.0 - np.sum(v ** 2, axis=0)
        var = np.maximum(var, 1e-6)

        return mu, var

    def _expected_improvement(self, mu, var, best_y):
        sigma = np.sqrt(var)
        z = (mu - best_y) / (sigma + 1e-10)
        ei = sigma * (z * norm_cdf(z) + norm_pdf(z))
        return ei

    def suggest(self):
        if len(self.X_observed) < self.n_initial:
            return sample_random(self.search_space)

        candidates = [sample_random(self.search_space) for _ in range(500)]
        X_cand = np.array([to_vector(c) for c in candidates])
        mu, var = self._fit_gp(X_cand)
        ei = self._expected_improvement(mu, var, max(self.y_observed))
        return candidates[np.argmax(ei)]

    def observe(self, params, score):
        self.X_observed.append(to_vector(params))
        self.y_observed.append(score)
```

Il surrogato GP fornisce due cose in ogni punto candidato: un punteggio predetto (mu) e un'incertezza (var). L'Expected Improvement le bilancia: favorisce i punti in cui il modello predice punteggi alti OPPURE l'incertezza è alta. All'inizio la maggior parte dei punti ha incertezza alta, quindi l'ottimizzatore esplora. Più avanti si concentra sulla regione più promettente.

### Passo 4: confronta tutti i metodi

Esegui i tre metodi sullo stesso obiettivo sintetico e confrontali. Questo confronto usa un wrapper semplificato che chiama ogni ottimizzatore con una funzione obiettivo diretta (senza addestrare modelli), quindi l'API differisce dalle implementazioni basate su modelli viste sopra:

```python
def synthetic_objective(params):
    lr = params["learning_rate"]
    depth = params["max_depth"]
    return -(np.log10(lr) + 2) ** 2 - (depth - 4) ** 2 + 10

param_grid = {
    "learning_rate": [0.001, 0.01, 0.1, 1.0],
    "max_depth": [2, 3, 4, 5, 6, 7, 8],
}

grid_best = None
grid_score = -float("inf")
grid_history = []
for combo in itertools.product(*param_grid.values()):
    params = dict(zip(param_grid.keys(), combo))
    score = synthetic_objective(params)
    grid_history.append((params, score))
    if score > grid_score:
        grid_score = score
        grid_best = params

param_dist = {
    "learning_rate": ("log_float", 0.001, 1.0),
    "max_depth": ("int", 2, 8),
}

rand_best = None
rand_score = -float("inf")
rand_history = []
rng = np.random.RandomState(42)
for _ in range(28):
    params = {k: sample(v, rng) for k, v in param_dist.items()}
    score = synthetic_objective(params)
    rand_history.append((params, score))
    if score > rand_score:
        rand_score = score
        rand_best = params

optimizer = SimpleBayesianOptimizer(param_dist, n_initial=5)
bayes_history = []
for _ in range(28):
    params = optimizer.suggest()
    score = synthetic_objective(params)
    optimizer.observe(params, score)
    bayes_history.append((params, score))
bayes_score = max(s for _, s in bayes_history)

print(f"{'Method':<20} {'Best Score':>12} {'Evaluations':>12}")
print("-" * 50)
print(f"{'Grid Search':<20} {grid_score:>12.4f} {len(grid_history):>12}")
print(f"{'Random Search':<20} {rand_score:>12.4f} {len(rand_history):>12}")
print(f"{'Bayesian Opt':<20} {bayes_score:>12.4f} {len(bayes_history):>12}")
```

A parità di budget, l'ottimizzazione bayesiana di solito trova il punteggio migliore più in fretta perché non spreca valutazioni in regioni chiaramente cattive. La random search copre più terreno della grid search. La grid search vince solo quando hai pochissimi iperparametri e puoi permetterti di essere esaustivo.

## Usalo

### Optuna in pratica

Optuna è la libreria consigliata per un tuning degli iperparametri serio. Supporta pruning, ricerca distribuita e visualizzazione già pronti.

```python
import optuna

def objective(trial):
    lr = trial.suggest_float("learning_rate", 1e-4, 1e-1, log=True)
    n_est = trial.suggest_int("n_estimators", 50, 500)
    max_depth = trial.suggest_int("max_depth", 2, 10)

    model = GradientBoostingRegressor(
        learning_rate=lr,
        n_estimators=n_est,
        max_depth=max_depth,
    )
    model.fit(X_train, y_train)
    return mean_squared_error(y_val, model.predict(X_val))

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100)

print(f"Best params: {study.best_params}")
print(f"Best MSE: {study.best_value:.4f}")
```

Funzionalità chiave di Optuna:
- `suggest_float(..., log=True)` per i parametri da cercare su scala logaritmica (learning rate, regolarizzazione)
- `suggest_int` per i parametri interi
- `suggest_categorical` per le scelte discrete
- MedianPruner integrato per l'early stopping delle prove cattive
- `study.trials_dataframe()` per l'analisi

### Optuna con il pruning

Il pruning ferma in anticipo le prove poco promettenti, risparmiando moltissimo calcolo. Ecco lo schema:

```python
import optuna
from sklearn.model_selection import cross_val_score

def objective(trial):
    params = {
        "learning_rate": trial.suggest_float("lr", 1e-4, 0.5, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
    }

    model = GradientBoostingRegressor(**params)
    scores = cross_val_score(model, X_train, y_train, cv=3,
                             scoring="neg_mean_squared_error")
    mean_score = -scores.mean()

    trial.report(mean_score, step=0)
    if trial.should_prune():
        raise optuna.TrialPruned()

    return mean_score

pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5)
study = optuna.create_study(direction="minimize", pruner=pruner)
study.optimize(objective, n_trials=200)
```

Il `MedianPruner` ferma una prova se il suo valore intermedio è peggiore della mediana di tutte le prove completate allo stesso step. Il pruning richiede di chiamare `trial.report()` per riportare le metriche intermedie e `trial.should_prune()` per controllare se la prova va fermata. `n_startup_trials=10` garantisce che almeno 10 prove si completino per intero prima che il pruning entri in azione. Di solito questo risparmia il 40-60% del calcolo totale.

### I tuner integrati di sklearn

Per esperimenti rapidi, sklearn offre `GridSearchCV`, `RandomizedSearchCV` e `HalvingRandomSearchCV`:

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import loguniform, randint

param_dist = {
    "learning_rate": loguniform(1e-4, 0.5),
    "max_depth": randint(2, 10),
    "n_estimators": randint(50, 500),
}

search = RandomizedSearchCV(
    GradientBoostingRegressor(),
    param_dist,
    n_iter=100,
    cv=5,
    scoring="neg_mean_squared_error",
    random_state=42,
    n_jobs=-1,
)
search.fit(X_train, y_train)
print(f"Best params: {search.best_params_}")
print(f"Best CV MSE: {-search.best_score_:.4f}")
```

Usa `loguniform` di scipy per learning rate e regolarizzazione. Usa `randint` per gli iperparametri interi. Il flag `n_jobs=-1` parallelizza su tutti i core della CPU.

### Errori comuni nel tuning degli iperparametri

**Data leakage tramite il preprocessing.** Se adatti uno scaler sull'intero dataset prima della cross-validation, l'informazione del fold di validazione finisce nell'addestramento. Metti sempre il preprocessing dentro una `Pipeline`, così viene adattato solo sul fold di addestramento.

**Overfitting sul validation set.** Eseguire migliaia di prove equivale in pratica ad addestrare sul validation set. Usa la nested cross-validation per le stime finali di prestazione, oppure tieni da parte un test set separato che non tocchi mai durante il tuning.

**Cercare in un intervallo troppo stretto.** Se il tuo valore migliore sta al bordo dello spazio di ricerca, non hai cercato abbastanza in largo. Il valore ottimo potrebbe stare fuori dal tuo intervallo. Controlla sempre se i parametri migliori sono ai bordi.

**Ignorare gli effetti di interazione.** Learning rate e numero di estimatori interagiscono molto nel boosting. Un learning rate basso richiede più estimatori. Ottimizzarli separatamente dà risultati peggiori che ottimizzarli insieme.

**Non usare l'early stopping per i modelli iterativi.** Per il gradient boosting e le reti neurali, imposta n_estimators o epoch a un valore alto e usa l'early stopping. È strettamente meglio che ottimizzare il numero di iterazioni come iperparametro.

## Esercizi

1. Esegui grid search e random search con lo stesso budget totale (per esempio 50 valutazioni). Confronta i migliori punteggi trovati. Ripeti l'esperimento 10 volte con seed diversi. Quanto spesso vince la random search?

2. Implementa Hyperband da zero. Parti con 81 configurazioni, ciascuna addestrata per 1 epoch. A ogni round tieni il terzo migliore e triplica il loro budget. Confronta il calcolo totale (somma di tutte le epoch di tutte le configurazioni) con l'esecuzione di 81 configurazioni per l'intero budget.

3. Aggiungi uno scheduler del learning rate (cosine annealing) all'implementazione del gradient boosting della Lesson 11. Aiuta rispetto a un learning rate fisso?

4. Usa Optuna per ottimizzare un RandomForestClassifier su un dataset reale (per esempio il dataset breast cancer di sklearn). Usa `optuna.visualization.plot_param_importances(study)` per vedere quali iperparametri contano di più. Corrisponde alla classifica di importanza di questa lezione?

5. Implementa una semplice funzione di acquisizione (Expected Improvement) e mostra il compromesso tra esplorazione e sfruttamento. Disegna la media e l'incertezza del modello surrogato e mostra dove EI sceglie di valutare dopo.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Hyperparameter | "Un'impostazione che scegli" | Un valore fissato prima dell'addestramento che controlla il processo di apprendimento, non appreso dai dati |
| Grid search | "Provare ogni combinazione" | Ricerca esaustiva su una griglia di parametri specificata. Costo esponenziale. |
| Random search | "Basta campionare a caso" | Campiona gli iperparametri da distribuzioni. Copre le dimensioni importanti meglio della grid search. |
| Bayesian optimization | "Ricerca intelligente" | Usa un modello surrogato dell'obiettivo per decidere dove valutare dopo, bilanciando esplorazione e sfruttamento |
| Surrogate model | "Un'approssimazione economica" | Un modello (di solito un processo gaussiano) che approssima la costosa funzione obiettivo a partire dalle valutazioni osservate |
| Acquisition function | "Dove guardare dopo" | Assegna un punteggio ai punti candidati bilanciando il miglioramento atteso con l'incertezza. EI e UCB sono scelte comuni. |
| Early stopping | "Smettere di sprecare tempo" | Terminare in anticipo l'addestramento quando le prestazioni di validazione smettono di migliorare |
| Hyperband | "Tabellone a eliminazione per le configurazioni" | Allocazione adattiva delle risorse: parti con molte configurazioni a basso budget, tieni le migliori e aumenta il loro budget |
| Learning rate scheduler | "Cambiare il learning rate durante l'addestramento" | Una funzione che regola il learning rate nel corso dell'addestramento per una convergenza migliore |

## Letture consigliate

- [Bergstra & Bengio: Random Search for Hyper-Parameter Optimization (2012)](https://jmlr.org/papers/v13/bergstra12a.html) -- il paper che ha mostrato che il random batte la griglia
- [Snoek et al., Practical Bayesian Optimization of Machine Learning Algorithms (2012)](https://arxiv.org/abs/1206.2944) -- ottimizzazione bayesiana per il ML
- [Li et al., Hyperband: A Novel Bandit-Based Approach (2018)](https://jmlr.org/papers/v18/16-558.html) -- il paper su Hyperband
- [Optuna: A Next-generation Hyperparameter Optimization Framework](https://arxiv.org/abs/1907.10902) -- il paper su Optuna
- [Probst et al., Tunability: Importance of Hyperparameters (2019)](https://jmlr.org/papers/v20/18-444.html) -- quali iperparametri contano
