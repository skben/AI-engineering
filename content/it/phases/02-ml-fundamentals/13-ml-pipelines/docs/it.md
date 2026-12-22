# ML Pipelines

> Un modello non è un prodotto. Una pipeline sì. La pipeline è tutto ciò che va dai dati grezzi alla predizione in produzione, e ogni passaggio deve essere riproducibile.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 2, Lesson 12 (Hyperparameter Tuning)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Costruire da zero una pipeline di ML che concateni imputazione, scalatura, codifica e addestramento del modello in un unico oggetto riproducibile
- Individuare gli scenari di data leakage e spiegare come le pipeline li prevengano adattando i trasformatori solo sui dati di addestramento
- Costruire un ColumnTransformer che applichi preprocessing diversi alle feature numeriche e categoriche
- Implementare la serializzazione della pipeline e mostrare che la stessa pipeline addestrata produce risultati identici in addestramento e in produzione

## Il problema

Hai un notebook che carica i dati, riempie i valori mancanti con la mediana, scala le feature, addestra un modello e stampa l'accuratezza. Funziona. Lo metti in produzione.

Un mese dopo qualcuno riaddestra il modello e ottiene risultati diversi. La mediana era stata calcolata sull'intero dataset, compresi i dati di test (data leakage). I parametri di scalatura non erano stati salvati, quindi l'inferenza usa statistiche diverse. Il codice di feature engineering era stato copiato e incollato tra addestramento e serving, e le copie sono divergite. Una colonna categorica ha acquisito in produzione un nuovo valore che l'encoder non ha mai visto.

Non sono casi ipotetici. Sono i motivi più comuni per cui i sistemi di ML falliscono in produzione. Le pipeline li risolvono tutti racchiudendo ogni passaggio di trasformazione in un unico oggetto ordinato e riproducibile.

## Il concetto

### Che cos'è una pipeline

Una pipeline è una sequenza ordinata di trasformazioni dei dati seguita da un modello. Ogni passaggio prende in input l'output del precedente. L'intera pipeline viene adattata una sola volta sui dati di addestramento. In fase di inferenza, la stessa pipeline già addestrata trasforma i nuovi dati e produce le predizioni.

```mermaid
flowchart LR
    A[Raw Data] --> B[Impute Missing Values]
    B --> C[Scale Numeric Features]
    C --> D[Encode Categoricals]
    D --> E[Train Model]
    E --> F[Prediction]
```

La pipeline garantisce che:
- Le trasformazioni siano adattate solo sui dati di addestramento (nessun leakage)
- Le stesse trasformazioni siano applicate in fase di inferenza
- L'intero oggetto possa essere serializzato e distribuito come un unico artefatto
- La cross-validation applichi la pipeline fold per fold, evitando leakage sottili

### Data leakage: il killer silenzioso

Il data leakage avviene quando informazioni del test set o di dati futuri contaminano l'addestramento. Le pipeline prevengono le forme più comuni.

**Con leakage (sbagliato):**
```python
X = df.drop("target", axis=1)
y = df["target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test = X_scaled[:800], X_scaled[800:]
y_train, y_test = y[:800], y[800:]
```

Lo scaler ha visto i dati di test. La media e la deviazione standard includono i campioni di test. Questo gonfia le stime di accuratezza.

**Corretto:**
```python
X_train, X_test = X[:800], X[800:]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

Con una pipeline non devi preoccupartene. La pipeline lo gestisce in automatico.

### Pipeline di sklearn

La `Pipeline` di sklearn concatena trasformatori e uno stimatore. Espone `.fit()`, `.predict()` e `.score()` che applicano tutti i passaggi in ordine.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression()),
])

pipe.fit(X_train, y_train)
predictions = pipe.predict(X_test)
```

Quando chiami `pipe.fit(X_train, y_train)`:
1. Lo scaler chiama `fit_transform` su X_train
2. Il modello chiama `fit` su X_train scalato

Quando chiami `pipe.predict(X_test)`:
1. Lo scaler chiama `transform` (non fit_transform) su X_test
2. Il modello chiama `predict` su X_test scalato

Lo scaler non vede mai i dati di test durante l'adattamento. È proprio questo il punto.

### ColumnTransformer: pipeline diverse per colonne diverse

I dataset reali hanno colonne numeriche e categoriche che richiedono preprocessing diversi. `ColumnTransformer` se ne occupa.

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

numeric_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, ["age", "income", "score"]),
    ("cat", categorical_pipe, ["city", "gender", "plan"]),
])

full_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", GradientBoostingClassifier()),
])
```

`handle_unknown="ignore"` in OneHotEncoder è fondamentale in produzione. Quando compare una nuova categoria (una città che il modello non ha mai visto), produce un vettore di zeri invece di andare in crash.

### Tracciamento degli esperimenti

Una pipeline rende l'addestramento riproducibile, ma devi anche tenere traccia di che cosa è successo tra gli esperimenti: quali iperparametri sono stati usati, quale versione del dataset, quali erano le metriche, quale codice era in esecuzione.

**MLflow** è la soluzione open source più diffusa:

```python
import mlflow

with mlflow.start_run():
    mlflow.log_param("max_depth", 5)
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("learning_rate", 0.1)

    pipe.fit(X_train, y_train)
    accuracy = pipe.score(X_test, y_test)

    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(pipe, "model")
```

Ogni run viene registrata con parametri, metriche, artefatti e il modello completo. Puoi confrontare le run, riprodurre qualsiasi esperimento e distribuire qualsiasi versione del modello.

**Weights & Biases (wandb)** offre le stesse funzionalità con una dashboard ospitata:

```python
import wandb

wandb.init(project="my-pipeline")
wandb.config.update({"max_depth": 5, "n_estimators": 100})

pipe.fit(X_train, y_train)
accuracy = pipe.score(X_test, y_test)

wandb.log({"accuracy": accuracy})
```

### Versionamento dei modelli

Dopo il tracciamento degli esperimenti, devi gestire le versioni dei modelli. Quale modello è in produzione? Quale è in staging? Quale era quello della settimana scorsa?

Il Model Registry di MLflow offre:
- **Tracciamento delle versioni:** ogni modello salvato riceve un numero di versione
- **Transizioni di stato:** "Staging", "Production", "Archived"
- **Flusso di approvazione:** i modelli devono essere promossi esplicitamente a produzione
- **Rollback:** torna subito a una versione precedente

### Versionamento dei dati con DVC

Il codice si versiona con git. Anche i dati andrebbero versionati, ma git non gestisce i file grandi. DVC (Data Version Control) risolve il problema.

```
dvc init
dvc add data/training.csv
git add data/training.csv.dvc data/.gitignore
git commit -m "Track training data"
dvc push
```

DVC conserva i dati veri in uno storage remoto (S3, GCS, Azure) e tiene in git un piccolo file `.dvc` che registra l'hash. Quando fai il checkout di un commit git, `dvc checkout` ripristina esattamente i dati che erano stati usati.

Questo significa che ogni commit git fissa insieme codice e dati. Riproducibilità completa.

### Esperimenti riproducibili

Un esperimento riproducibile richiede quattro cose:

1. **Seed casuali fissi:** imposta i seed per numpy, random e il framework (torch, sklearn)
2. **Dipendenze bloccate:** requirements.txt o poetry.lock con le versioni esatte
3. **Dati versionati:** DVC o simili
4. **File di configurazione:** tutti gli iperparametri in una configurazione, non scritti nel codice

```python
import numpy as np
import random

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass
```

### Dal notebook alla pipeline di produzione

```mermaid
flowchart TD
    A[Jupyter Notebook] --> B[Extract functions]
    B --> C[Build Pipeline object]
    C --> D[Add config file for hyperparameters]
    D --> E[Add experiment tracking]
    E --> F[Add data validation]
    F --> G[Add tests]
    G --> H[Package for deployment]

    style A fill:#fdd,stroke:#333
    style H fill:#dfd,stroke:#333
```

Il percorso tipico:

1. **Esplorazione nel notebook:** esperimenti rapidi, visualizzazioni, idee per le feature
2. **Estrai le funzioni:** sposta preprocessing, feature engineering e valutazione in moduli
3. **Costruisci la Pipeline:** concatena le trasformazioni in una Pipeline di sklearn o in una classe personalizzata
4. **Gestione della configurazione:** sposta tutti gli iperparametri in una configurazione YAML/JSON
5. **Tracciamento degli esperimenti:** aggiungi il logging con MLflow o wandb
6. **Validazione dei dati:** controlla schema, distribuzioni e pattern di valori mancanti prima dell'addestramento
7. **Test:** unit test per i trasformatori, test di integrazione per l'intera pipeline
8. **Deploy:** serializza la pipeline, racchiudila in un'API (FastAPI, Flask), containerizzala

### Errori comuni nelle pipeline

| Errore | Perché è dannoso | Correzione |
|---------|-------------|-----|
| Adattare sui dati completi prima di dividere | Data leakage | Usa Pipeline con cross_val_score |
| Feature engineering fuori dalla pipeline | Trasformazioni diverse in addestramento e in serving | Metti tutte le trasformazioni nella Pipeline |
| Non gestire le categorie sconosciute | Crash in produzione sui nuovi valori | OneHotEncoder(handle_unknown="ignore") |
| Nomi di colonna scritti nel codice | Si rompe quando cambia lo schema | Usa liste di nomi di colonna dalla configurazione |
| Nessuna validazione dei dati | Predizioni sbagliate in silenzio su dati errati | Aggiungi controlli di schema prima della predizione |
| Training/serving skew | Il modello vede feature diverse in produzione | Un solo oggetto Pipeline per entrambi |

```figure
f3-pipeline-flow
```

## Costruiscilo

Il codice in `code/pipeline.py` costruisce da zero una pipeline di ML completa:

### Passo 1: trasformatore personalizzato

```python
class CustomTransformer:
    def __init__(self):
        self.means = None
        self.stds = None

    def fit(self, X):
        self.means = np.mean(X, axis=0)
        self.stds = np.std(X, axis=0)
        self.stds[self.stds == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.means) / self.stds

    def fit_transform(self, X):
        return self.fit(X).transform(X)
```

### Passo 2: pipeline da zero

```python
class PipelineFromScratch:
    def __init__(self, steps):
        self.steps = steps

    def fit(self, X, y=None):
        X_current = X.copy()
        for name, step in self.steps[:-1]:
            X_current = step.fit_transform(X_current)
        name, model = self.steps[-1]
        model.fit(X_current, y)
        return self

    def predict(self, X):
        X_current = X.copy()
        for name, step in self.steps[:-1]:
            X_current = step.transform(X_current)
        name, model = self.steps[-1]
        return model.predict(X_current)
```

### Passo 3: cross-validation con la pipeline

Il codice mostra come la cross-validation con una pipeline eviti il data leakage: lo scaler viene adattato separatamente sui dati di addestramento di ciascun fold.

### Passo 4: pipeline di produzione completa con sklearn

Una pipeline completa con `ColumnTransformer`, più percorsi di preprocessing e un modello, addestrata con una corretta cross-validation e con il logging degli esperimenti.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-ml-pipeline.md` -- una skill per costruire e fare il debug di pipeline di ML
- `code/pipeline.py` -- una pipeline completa, da zero fino a sklearn

## Esercizi

1. Costruisci una pipeline che gestisca un dataset con 3 colonne numeriche e 2 categoriche. Usa `ColumnTransformer` per applicare imputazione con la mediana + scalatura alle numeriche e imputazione con il valore più frequente + one-hot encoding alle categoriche. Addestra con cross-validation a 5 fold.

2. Introduci di proposito un data leakage: adatta lo scaler sull'intero dataset prima di dividere. Confronta il punteggio di cross-validation (con leakage) con quello della pipeline (pulito). Quanto è grande la differenza?

3. Serializza la tua pipeline con `joblib.dump`. Caricala in uno script separato ed esegui le predizioni. Verifica che le predizioni siano identiche.

4. Aggiungi alla pipeline un trasformatore personalizzato che crei feature polinomiali (grado 2) per le due colonne numeriche più importanti. In quale punto della pipeline va messo?

5. Configura il tracciamento con MLflow per la pipeline. Esegui 5 esperimenti con iperparametri diversi. Usa la UI di MLflow (`mlflow ui`) per confrontare le run e scegliere il modello migliore.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Pipeline | "Catena di trasformazioni + modello" | Una sequenza ordinata di trasformatori addestrati e un modello, applicati come un'unica unità per evitare il leakage |
| Data leakage | "Informazioni del test finite nell'addestramento" | Usare informazioni esterne al training set per costruire il modello, gonfiando le stime di prestazione |
| ColumnTransformer | "Preprocessing diverso per colonna" | Applica pipeline diverse a sottoinsiemi diversi di colonne, combinando i risultati |
| Experiment tracking | "Registrare le tue run" | Registrare parametri, metriche, artefatti e versioni del codice per ogni run di addestramento |
| MLflow | "Traccia e distribuisci i modelli" | Piattaforma open source per il tracciamento degli esperimenti, il model registry e il deploy |
| DVC | "Git per i dati" | Sistema di controllo di versione per file di dati grandi: salva gli hash in git e i dati in uno storage remoto |
| Model registry | "Catalogo delle versioni dei modelli" | Un sistema che tiene traccia delle versioni dei modelli con etichette di stato (staging, production, archived) |
| Training/serving skew | "Nel notebook funzionava" | Differenze tra come i dati sono elaborati in addestramento e in inferenza, che causano errori silenziosi |
| Reproducibility | "Stesso codice, stesso risultato" | La capacità di ottenere risultati identici dallo stesso codice, dagli stessi dati e dalla stessa configurazione |

## Letture consigliate

- [scikit-learn Pipeline docs](https://scikit-learn.org/stable/modules/compose.html) -- il riferimento ufficiale sulle pipeline
- [MLflow documentation](https://mlflow.org/docs/latest/index.html) -- tracciamento degli esperimenti e model registry
- [DVC documentation](https://dvc.org/doc) -- versionamento dei dati
- [Sculley et al., Hidden Technical Debt in Machine Learning Systems (2015)](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) -- il paper fondamentale sulla complessità dei sistemi di ML
- [Google ML Best Practices: Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) -- consigli pratici per il ML in produzione
