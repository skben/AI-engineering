# Il compromesso bias-varianza

> Ogni errore di un modello viene da una di tre fonti: bias, varianza o rumore. Puoi controllare solo le prime due.

**Type:** Learn
**Language:** Python
**Prerequisites:** Phase 2, Lessons 01-09 (ML basics, regression, classification, evaluation)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Ricavare la decomposizione bias-varianza dell'errore di predizione atteso e spiegare il ruolo del rumore irriducibile
- Capire se un modello soffre di bias alto o di varianza alta osservando l'andamento dell'errore di training e di test
- Spiegare come le tecniche di regolarizzazione (L1, L2, dropout, early stopping) scambiano bias con varianza
- Implementare esperimenti che visualizzano il compromesso bias-varianza su modelli di complessità crescente

## Il problema

Hai addestrato un modello. Sui dati di test ha un certo errore. Da dove viene quell'errore?

Se il modello è troppo semplice (una regressione lineare su un dataset curvo), mancherà sistematicamente il pattern reale. Questo è il bias. Se il modello è troppo complesso (un polinomio di grado 20 su 15 punti), si adatterà perfettamente ai dati di training ma darà predizioni molto diverse su dati nuovi. Questa è la varianza.

A parità di capacità del modello, non puoi minimizzare entrambi nello stesso momento. Abbassi il bias e la varianza sale. Abbassi la varianza e il bias sale. Capire questo compromesso è la singola capacità diagnostica più utile nel machine learning. Ti dice se rendere il modello più o meno complesso, se procurarti più dati o costruire feature migliori, se regolarizzare di più o di meno.

## Il concetto

### Bias: errore sistematico

Il bias misura quanto la predizione media del tuo modello si discosta dal valore vero. Se addestrassi lo stesso modello su molti training set diversi, estratti dalla stessa distribuzione, e facessi la media delle predizioni, il bias sarebbe la distanza tra quella media e la verità.

Bias alto significa che il modello è troppo rigido per catturare il pattern reale. Una retta adattata a una parabola mancherà sempre la curva, per quanti dati tu le dia. Questo è l'underfitting.

```
High bias (underfitting):
  Model always predicts roughly the same wrong thing.
  Training error: HIGH
  Test error: HIGH
  Gap between them: SMALL
```

### Varianza: sensibilità ai dati di training

La varianza misura quanto cambiano le tue predizioni quando addestri su sottoinsiemi diversi dei dati. Se piccole variazioni nel training set causano grandi variazioni nel modello, la varianza è alta.

Varianza alta significa che il modello si sta adattando al rumore nei dati di training, non al segnale sottostante. Un polinomio di grado 20 passerà per ogni punto di training ma oscillerà in modo selvaggio tra un punto e l'altro. Questo è l'overfitting.

```
High variance (overfitting):
  Model fits training data perfectly but fails on new data.
  Training error: LOW
  Test error: HIGH
  Gap between them: LARGE
```

### La decomposizione

Per ogni punto $x$, l'errore di predizione atteso con loss quadratica si decompone esattamente così:

```math
\begin{aligned}
& \text{Expected Error} = \text{Bias}^2 + \text{Variance} + \text{Irreducible Noise} \\[6pt]
& \text{where:} \\
& \quad \text{Bias}^2 = (\mathbb{E}[\hat{f}(x)] - f(x))^2 \\
& \quad \text{Variance} = \mathbb{E}[(\hat{f}(x) - \mathbb{E}[\hat{f}(x)])^2] \\
& \quad \text{Noise} = \mathbb{E}[(y - f(x))^2] \quad (\sigma^2)
\end{aligned}
```

- $f(x)$ è la funzione vera
- $\hat{f}(x)$ è la predizione del tuo modello
- $\mathbb{E}[\ldots]$ è il valore atteso rispetto a training set diversi
- $y$ è l'etichetta osservata (funzione vera più rumore)

Il termine di rumore è irriducibile. Nessun modello può fare meglio di $\sigma^2$ su dati rumorosi. Il tuo compito è trovare il giusto equilibrio tra $\text{bias}^2$ e varianza.

### Complessità del modello ed errore

```mermaid
graph LR
    A[Simple Model] -->|increase complexity| B[Sweet Spot]
    B -->|increase complexity| C[Complex Model]

    style A fill:#f9f,stroke:#333
    style B fill:#9f9,stroke:#333
    style C fill:#f99,stroke:#333
```

La classica curva a U:

| Complessità | Bias | Varianza | Errore totale |
|-----------|------|----------|-------------|
| Troppo bassa | ALTO | BASSA | ALTO (underfitting) |
| Giusta | MODERATO | MODERATA | IL PIÙ BASSO |
| Troppo alta | BASSO | ALTA | ALTO (overfitting) |

### La regolarizzazione come controllo di bias e varianza

La regolarizzazione aumenta di proposito il bias per ridurre la varianza. Vincola il modello in modo che non possa inseguire il rumore.

- **L2 (Ridge):** spinge tutti i pesi verso zero. Mantiene tutte le feature ma ne riduce l'influenza.
- **L1 (Lasso):** porta alcuni pesi esattamente a zero. Fa selezione delle feature.
- **Dropout:** disattiva neuroni a caso durante l'addestramento. Costringe a rappresentazioni ridondanti.
- **Early stopping:** interrompe l'addestramento prima che il modello si adatti completamente ai dati di training.

L'intensità della regolarizzazione (lambda, tasso di dropout, numero di epoch) controlla direttamente dove ti trovi sulla curva bias-varianza. Più regolarizzazione significa più bias e meno varianza.

### Double descent: la prospettiva moderna

La teoria classica dice: oltre il punto ottimale, più complessità fa sempre male. Ma la ricerca dal 2019 ha mostrato qualcosa di inatteso. Se continui ad aumentare la capacità del modello ben oltre la soglia di interpolazione (il punto in cui il modello ha abbastanza parametri per adattarsi perfettamente ai dati di training), l'errore di test può tornare a scendere.

```mermaid
graph LR
    A[Underfit Zone] --> B[Classical Sweet Spot]
    B --> C[Interpolation Threshold]
    C --> D[Double Descent - Error Drops Again]

    style A fill:#fdd,stroke:#333
    style B fill:#dfd,stroke:#333
    style C fill:#fdd,stroke:#333
    style D fill:#dfd,stroke:#333
```

Questo fenomeno di "double descent" spiega perché reti neurali enormemente sovraparametrizzate (con molti più parametri che esempi di training) generalizzano comunque bene. Il compromesso bias-varianza classico non è sbagliato, ma è incompleto nel regime moderno.

Osservazioni chiave sul double descent:
- Succede nei modelli lineari, negli alberi decisionali e nelle reti neurali
- Nella regione di interpolazione, più dati possono addirittura peggiorare le cose (double descent rispetto ai campioni)
- Può causarlo anche un numero maggiore di epoch di addestramento (double descent rispetto alle epoch)
- La regolarizzazione smussa il picco ma non lo elimina

Perché succede? Alla soglia di interpolazione il modello ha appena la capacità necessaria per adattarsi a tutti i punti di training. È costretto in una soluzione molto specifica che passa per ogni punto, e piccole perturbazioni nei dati causano grandi variazioni nell'adattamento. È qui che la varianza raggiunge il picco. Oltre la soglia, il modello ha molte soluzioni possibili che si adattano perfettamente ai dati. L'algoritmo di apprendimento (per esempio la discesa del gradiente, con la sua regolarizzazione implicita) tende a scegliere la più semplice tra queste. Questa tendenza implicita verso soluzioni semplici è il motivo per cui i modelli sovraparametrizzati generalizzano.

| Regime | Parametri vs campioni | Comportamento |
|--------|----------------------|----------|
| Sottoparametrizzato | $p \ll n$ | Vale il compromesso classico |
| Soglia di interpolazione | $p \sim n$ | La varianza raggiunge il picco, l'errore di test schizza in alto |
| Sovraparametrizzato | $p \gg n$ | Entra in gioco la regolarizzazione implicita, l'errore di test cala |

In pratica: se usi reti neurali o grandi ensemble di alberi, non fermarti alla soglia di interpolazione. Resta ben al di sotto (con regolarizzazione esplicita) oppure vai ben oltre. Il posto peggiore in cui trovarsi è proprio sulla soglia.

### Diagnosticare il tuo modello

```mermaid
flowchart TD
    A[Compare train error vs test error] --> B{Large gap?}
    B -->|Yes| C[High variance - overfitting]
    B -->|No| D{Both errors high?}
    D -->|Yes| E[High bias - underfitting]
    D -->|No| F[Good fit]

    C --> G[More data / Regularize / Simpler model]
    E --> H[More features / Complex model / Less regularization]
    F --> I[Deploy]
```

| Sintomo | Diagnosi | Rimedio |
|---------|-----------|-----|
| Errore di training alto, errore di test alto | Bias | Più feature, modello più complesso, meno regolarizzazione |
| Errore di training basso, errore di test alto | Varianza | Più dati, regolarizzazione, modello più semplice, dropout |
| Errore di training basso, errore di test basso | Buon adattamento | Mettilo in produzione |
| Errore di training in calo, errore di test in aumento | Overfitting in corso | Early stopping |

### Strategie pratiche

**Quando il problema è il bias:**
- Aggiungi feature polinomiali o di interazione
- Usa un modello più flessibile (un ensemble di alberi invece di un modello lineare)
- Riduci l'intensità della regolarizzazione
- Addestra più a lungo (se non è ancora arrivato a convergenza)

**Quando il problema è la varianza:**
- Procurati più dati di training
- Usa il bagging (random forest)
- Aumenta la regolarizzazione (lambda più alto, più dropout)
- Seleziona le feature (togli quelle rumorose)
- Usa la cross-validation per accorgertene presto

### Metodi ensemble e riduzione della varianza

I metodi ensemble sono lo strumento più pratico per combattere la varianza.

**Il bagging (Bootstrap Aggregating)** addestra più modelli su diversi campioni bootstrap dei dati di training, poi fa la media delle loro predizioni. Ogni singolo modello ha varianza alta, ma la media ha una varianza molto più bassa. Le random forest sono bagging applicato agli alberi decisionali.

Perché funziona, in termini matematici: se fai la media di $N$ predizioni indipendenti, ciascuna con varianza $\sigma^2$, la varianza della media è $\sigma^2 / N$. I modelli non sono davvero indipendenti (vedono tutti dati simili), quindi la riduzione è inferiore a $1/N$, ma resta notevole.

**Il boosting** riduce il bias costruendo i modelli in sequenza: ogni nuovo modello si concentra sugli errori dell'ensemble fino a quel momento. Gradient boosting e AdaBoost sono gli esempi principali. Il boosting può andare in overfitting se aggiungi troppi modelli, quindi ti servono early stopping o regolarizzazione.

| Metodo | Effetto principale | Variazione del bias | Variazione della varianza |
|--------|---------------|-------------|-----------------|
| Bagging | Riduce la varianza | Nessuna | Diminuisce |
| Boosting | Riduce il bias | Diminuisce | Può aumentare |
| Stacking | Riduce entrambi | Dipende dal meta-learner | Dipende dai modelli base |
| Dropout | Bagging implicito | Leggero aumento | Diminuisce |

**Regola pratica:** se il tuo modello base ha varianza alta (alberi profondi, polinomi di grado alto), usa il bagging. Se il tuo modello base ha bias alto (stump poco profondi, modelli lineari semplici), usa il boosting.

### Learning curve

Le learning curve tracciano l'errore di training e di validazione in funzione della dimensione del training set. Sono lo strumento diagnostico più pratico che hai. A differenza di un singolo confronto train/test, le learning curve ti mostrano la traiettoria del modello e ti dicono se più dati aiuteranno.

```mermaid
flowchart TD
    subgraph HB["High Bias Learning Curve"]
        direction LR
        HB1["Small N: both errors high"]
        HB2["Large N: both errors converge to HIGH error"]
        HB1 --> HB2
    end

    subgraph HV["High Variance Learning Curve"]
        direction LR
        HV1["Small N: train low, test high (big gap)"]
        HV2["Large N: gap shrinks but slowly"]
        HV1 --> HV2
    end

    subgraph GF["Good Fit Learning Curve"]
        direction LR
        GF1["Small N: some gap"]
        GF2["Large N: both converge to LOW error"]
        GF1 --> GF2
    end
```

Come leggerle:

| Scenario | Errore di training | Errore di validazione | Divario | Cosa significa | Cosa fare |
|----------|---------------|-----------------|-----|---------------|------------|
| Bias alto | Alto | Alto | Piccolo | Il modello non riesce a catturare il pattern | Più feature, modello più complesso, meno regolarizzazione |
| Varianza alta | Basso | Alto | Grande | Il modello memorizza i dati di training | Più dati, regolarizzazione, modello più semplice |
| Buon adattamento | Moderato | Moderato | Piccolo | Il modello generalizza bene | Mettilo in produzione |
| Varianza alta, in miglioramento | Basso | In calo con più dati | In riduzione | Problema di varianza che i dati possono risolvere | Raccogli più dati |
| Bias alto, piatto | Alto | Alto e piatto | Piccolo e piatto | Più dati NON aiuteranno | Cambia l'architettura del modello |

L'intuizione cruciale: se entrambe le curve si sono stabilizzate e il divario è piccolo ma entrambi gli errori sono alti, più dati non servono. Ti serve un modello migliore. Se il divario è grande e si sta ancora riducendo, più dati aiuteranno.

### Come generare le learning curve

Ci sono due approcci:

**Approccio 1: dimensione del training set variabile, modello fisso.** Tieni costanti il modello e gli iperparametri. Addestra su sottoinsiemi sempre più grandi dei dati di training. Misura l'errore di training e di validazione per ogni dimensione. Questa è la learning curve standard.

**Approccio 2: complessità del modello variabile, dati fissi.** Tieni costanti i dati. Fai variare un parametro di complessità (grado del polinomio, profondità dell'albero, numero di layer). Misura l'errore di training e di validazione per ogni livello di complessità. Questa è una validation curve e mostra direttamente il compromesso bias-varianza.

I due approcci si completano a vicenda. Il primo ti dice se più dati aiuteranno. Il secondo ti dice se un modello diverso aiuterà. Eseguili entrambi prima di decidere il passo successivo.

```mermaid
flowchart TD
    A[Model underperforming] --> B[Generate learning curve]
    B --> C{Gap between train and val?}
    C -->|Large gap, val still decreasing| D[More data will help]
    C -->|Small gap, both high| E[More data will NOT help]
    C -->|Large gap, val flat| F[Regularize or simplify]
    E --> G[Generate validation curve]
    G --> H[Try more complex model]
```

```figure
bias-variance
```

## Costruiscilo

Il codice in `code/bias_variance.py` esegue l'esperimento completo di decomposizione bias-varianza. Ecco l'approccio, passo per passo.

### Passo 1: generare dati sintetici da una funzione nota

Usiamo `f(x) = sin(1.5x) + 0.5x` con rumore gaussiano. Conoscere la funzione vera ci permette di calcolare esattamente bias e varianza.

```python
def true_function(x):
    return np.sin(1.5 * x) + 0.5 * x

def generate_data(n_samples=30, noise_std=0.5, x_range=(-3, 3), seed=None):
    rng = np.random.RandomState(seed)
    x = rng.uniform(x_range[0], x_range[1], n_samples)
    y = true_function(x) + rng.normal(0, noise_std, n_samples)
    return x, y
```

### Passo 2: campionamento bootstrap e adattamento polinomiale

Per ogni grado del polinomio estraiamo molti training set bootstrap, adattiamo il polinomio e registriamo le predizioni su una griglia di test fissa. Così otteniamo una distribuzione di predizioni per ogni punto di test.

```python
def fit_polynomial(x_train, y_train, degree, lam=0.0):
    X = np.column_stack([x_train ** d for d in range(degree + 1)])
    if lam > 0:
        penalty = lam * np.eye(X.shape[1])
        penalty[0, 0] = 0
        w = np.linalg.solve(X.T @ X + penalty, X.T @ y_train)
    else:
        w = np.linalg.lstsq(X, y_train, rcond=None)[0]
    return w
```

Facciamo l'adattamento su 200 campioni bootstrap diversi. Ogni campione bootstrap è estratto dalla stessa distribuzione sottostante ma contiene punti diversi.

### Passo 3: calcolare la decomposizione in bias^2 e varianza

Con 200 insiemi di predizioni per ogni punto di test, possiamo calcolare la decomposizione direttamente dalla definizione:

```python
mean_pred = predictions.mean(axis=0)
bias_sq = np.mean((mean_pred - y_true) ** 2)
variance = np.mean(predictions.var(axis=0))
total_error = np.mean(np.mean((predictions - y_true) ** 2, axis=1))
```

- `mean_pred` è $\mathbb{E}[\hat{f}(x)]$ stimato dai campioni bootstrap
- `bias_sq` è la distanza al quadrato tra la predizione media e la verità
- `variance` è la dispersione media delle predizioni tra i campioni bootstrap
- `total_error` dovrebbe essere all'incirca uguale a $\text{bias}^2 + \text{variance} + \text{noise}$

### Passo 4: learning curve

Le learning curve fanno variare la dimensione del training set tenendo fissa la complessità del modello. Mostrano se il tuo modello è limitato dai dati o dalla capacità.

```python
def demo_learning_curves():
    sizes = [10, 15, 20, 30, 50, 75, 100, 150, 200, 300]
    degree = 5

    for n in sizes:
        train_errors = []
        test_errors = []
        for seed in range(50):
            x_train, y_train = generate_data(n_samples=n, seed=seed * 100)
            w = fit_polynomial(x_train, y_train, degree)
            train_pred = predict_polynomial(x_train, w)
            train_mse = np.mean((train_pred - y_train) ** 2)
            test_pred = predict_polynomial(x_test, w)
            test_mse = np.mean((test_pred - y_test) ** 2)
            train_errors.append(train_mse)
            test_errors.append(test_mse)
        # Average over runs gives the learning curve point
```

Per un modello ad alta varianza (grado 5 con pochi dati) vedi che:
- L'errore di training parte basso e cresce, perché con più dati memorizzare diventa più difficile
- L'errore di test parte alto e scende, perché il modello riceve più segnale
- Il divario si riduce con più dati

Per un modello ad alto bias (grado 1), entrambi gli errori convergono in fretta allo stesso valore alto e più dati non aiutano.

### Passo 5: variare la regolarizzazione

Il codice include anche `demo_regularization_sweep()`, che fissa un polinomio di grado alto (grado 15) e fa variare l'intensità della regolarizzazione Ridge da 0.001 a 100. Questo mostra il compromesso bias-varianza da un'altra angolazione: invece di far variare la complessità del modello, facciamo variare l'intensità del vincolo.

```python
def demo_regularization_sweep():
    alphas = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
    for alpha in alphas:
        results = bias_variance_decomposition([15], lam=alpha)
        r = results[15]
        print(f"alpha={alpha:.3f}  bias={r['bias_sq']:.4f}  var={r['variance']:.4f}")
```

Con alpha basso, il polinomio di grado 15 è quasi libero da vincoli. Domina la varianza, perché il modello insegue il rumore in ogni campione bootstrap. Con alpha alto, la penalità è così forte che il modello diventa in pratica una funzione quasi costante. Domina il bias. L'alpha ottimale sta tra questi due estremi.

È la stessa curva a U che si ottiene variando il grado del polinomio, ma controllata da una manopola continua invece che discreta. In pratica, la regolarizzazione è il modo preferito per controllare il compromesso, perché permette un controllo fine senza cambiare l'insieme delle feature.

## Usalo

sklearn fornisce `learning_curve` e `validation_curve` per automatizzare queste diagnosi senza scrivere cicli di bootstrap.

### Validation curve: far variare la complessità del modello

```python
from sklearn.model_selection import validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge

degrees = list(range(1, 16))
train_scores_all = []
val_scores_all = []

for d in degrees:
    pipe = make_pipeline(PolynomialFeatures(d), Ridge(alpha=0.01))
    train_scores, val_scores = validation_curve(
        pipe, X, y, param_name="polynomialfeatures__degree",
        param_range=[d], cv=5, scoring="neg_mean_squared_error"
    )
    train_scores_all.append(-train_scores.mean())
    val_scores_all.append(-val_scores.mean())
```

Questo ti dà direttamente la curva del compromesso bias-varianza. Dove lo score di validazione è peggiore rispetto a quello di training, domina la varianza. Dove sono scarsi entrambi, domina il bias.

### Learning curve: far variare la dimensione del training set

```python
from sklearn.model_selection import learning_curve

pipe = make_pipeline(PolynomialFeatures(5), Ridge(alpha=0.01))
train_sizes, train_scores, val_scores = learning_curve(
    pipe, X, y, train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5, scoring="neg_mean_squared_error"
)
train_mse = -train_scores.mean(axis=1)
val_mse = -val_scores.mean(axis=1)
```

Traccia `train_mse` e `val_mse` in funzione di `train_sizes`. La forma ti dice tutto sul tuo modello.

### Cross-validation con variazione della regolarizzazione

```python
from sklearn.model_selection import cross_val_score

alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
for alpha in alphas:
    pipe = make_pipeline(PolynomialFeatures(10), Ridge(alpha=alpha))
    scores = cross_val_score(pipe, X, y, cv=5, scoring="neg_mean_squared_error")
    print(f"alpha={alpha:>7.3f}  MSE={-scores.mean():.4f} +/- {scores.std():.4f}")
```

Qui fai variare l'intensità della regolarizzazione a complessità del modello fissa. Vedrai lo stesso compromesso bias-varianza: alpha basso significa varianza alta, alpha alto significa bias alto.

### Mettere tutto insieme: un flusso diagnostico completo

In pratica, esegui queste diagnosi in sequenza:

1. Addestra il modello. Calcola l'errore di training e di test.
2. Se sono alti entrambi: hai un problema di bias. Salta al punto 4.
3. Se il training è basso ma il test è alto: hai un problema di varianza. Genera una learning curve per vedere se più dati aiuteranno. Se no, regolarizza.
4. Genera una validation curve facendo variare il tuo parametro di complessità principale. Trova il punto ottimale.
5. Nel punto ottimale, genera una learning curve. Se il divario è ancora grande, ti servono più dati o più regolarizzazione.
6. Prova Ridge/Lasso con diversi valori di alpha usando `cross_val_score`. Scegli l'alpha con l'errore di cross-validation più basso.

Per la maggior parte dei dataset tabellari servono 10-15 minuti di calcolo, e risparmi ore di tentativi alla cieca.

## Mettilo in produzione

Questa lezione produce: `outputs/prompt-model-diagnostics.md`

## Esercizi

1. Esegui la decomposizione con `noise_std=0` (nessun rumore). Cosa succede al termine di errore irriducibile? La complessità ottimale cambia?

2. Aumenta la dimensione del training set da 30 a 300. Come influisce sulla componente di varianza? Il grado ottimale del polinomio si sposta?

3. Aggiungi all'esperimento la regolarizzazione L2 (regressione Ridge). Per un polinomio di grado alto fisso (grado 15), fai variare lambda da 0 a 100. Traccia $\text{bias}^2$ e varianza in funzione di lambda.

4. Cambia la funzione vera da un polinomio a `sin(x)`. Come cambia la decomposizione bias-varianza? C'è ancora un grado ottimale chiaro?

5. Implementa un semplice wrapper di bootstrap aggregating (bagging): addestra 10 modelli su campioni bootstrap e fai la media delle predizioni. Mostra che così si riduce la varianza senza aumentare molto il bias.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Bias | "Il modello è troppo semplice" | Errore sistematico dovuto ad assunzioni sbagliate. La distanza tra la predizione media del modello e la verità. |
| Varianza | "Il modello è in overfitting" | Errore dovuto alla sensibilità ai dati di training. Quanto cambiano le predizioni tra training set diversi. |
| Errore irriducibile | "Rumore nei dati" | Errore dovuto alla casualità del vero processo che genera i dati. Nessun modello può eliminarlo. |
| Underfitting | "Non impara abbastanza" | Il modello ha bias alto. Manca il pattern reale anche sui dati di training. |
| Overfitting | "Memorizza i dati" | Il modello ha varianza alta. Si adatta al rumore dei dati di training, che non si generalizza. |
| Regolarizzazione | "Vincolare il modello" | Aggiungere una penalità per ridurre la complessità del modello, scambiando bias con una varianza più bassa. |
| Double descent | "Più parametri possono aiutare" | L'errore di test torna a scendere quando la capacità del modello supera di molto la soglia di interpolazione. |
| Complessità del modello | "Quanto è flessibile il modello" | La capacità di un modello di adattarsi a pattern arbitrari. Si controlla con l'architettura, le feature o la regolarizzazione. |

## Letture consigliate

- [Hastie, Tibshirani, Friedman: Elements of Statistical Learning, Ch. 7](https://hastie.su.domains/ElemStatLearn/) -- la trattazione di riferimento della decomposizione bias-varianza
- [Belkin et al., Reconciling modern machine learning practice and the bias-variance trade-off (2019)](https://arxiv.org/abs/1812.11118) -- il paper sul double descent
- [Nakkiran et al., Deep Double Descent (2019)](https://arxiv.org/abs/1912.02292) -- double descent rispetto alle epoch e ai campioni
- [Scott Fortmann-Roe: Understanding the Bias-Variance Tradeoff](http://scott.fortmann-roe.com/docs/BiasVariance.html) -- spiegazione visiva chiara
