# Fondamenti di serie temporali

> I risultati passati predicono quelli futuri, a patto di verificare prima la stazionarietà.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 2, Lessons 01-09
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Scomporre una serie temporale in trend, stagionalità e componente residua, e verificarne la stazionarietà
- Implementare feature di lag e statistiche mobili per trasformare una serie temporale in un problema di apprendimento supervisionato
- Costruire un framework di validazione walk-forward che impedisca ai dati futuri di finire nell'addestramento
- Spiegare perché gli split casuali train/test non sono validi per le serie temporali e mostrare il divario di prestazioni rispetto a split temporali corretti

## Il problema

Hai dati ordinati nel tempo. Vendite giornaliere, temperatura oraria, uso della CPU minuto per minuto, prezzi settimanali delle azioni. Vuoi prevedere il valore successivo, la settimana successiva, il trimestre successivo.

Prendi il tuo solito kit di ML: split casuale train/test, cross-validation, matrice di feature in ingresso, previsione in uscita. Ogni passaggio è sbagliato.

Le serie temporali violano le ipotesi su cui si basa il ML standard. I campioni non sono indipendenti: la temperatura di oggi dipende da quella di ieri. Gli split casuali fanno trapelare informazioni dal futuro nel passato. Feature che sembrano ottime nel backtest falliscono in produzione, perché si basano su pattern che cambiano nel tempo.

Un modello che ottiene il 95% di accuratezza con una cross-validation casuale potrebbe ottenere il 55% con una valutazione corretta basata sul tempo. La differenza non è un dettaglio tecnico. È la differenza tra un modello che funziona sulla carta e uno che funziona in produzione.

Questa lezione copre i fondamenti: cosa rende diversi i dati temporali, come valutare i modelli in modo onesto e come trasformare una serie temporale in feature che i modelli di ML standard possono usare.

## Il concetto

### Cosa rende diverse le serie temporali

Il ML standard assume dati i.i.d., cioè indipendenti e identicamente distribuiti. Ogni campione viene estratto dalla stessa distribuzione, indipendentemente dagli altri. Le serie temporali violano entrambe le condizioni:

- **Non indipendenti.** Il prezzo di un'azione oggi dipende da quello di ieri. Le vendite di questa settimana sono correlate a quelle della settimana scorsa.
- **Non identicamente distribuiti.** La distribuzione cambia nel tempo. Le vendite di dicembre sono diverse da quelle di marzo.

Queste violazioni non sono marginali. Cambiano il modo in cui costruisci le feature, il modo in cui valuti i modelli e quali algoritmi funzionano.

```mermaid
flowchart LR
    subgraph IID["Standard ML (i.i.d.)"]
        direction TB
        S1[Sample 1] ~~~ S2[Sample 2]
        S2 ~~~ S3[Sample 3]
    end
    subgraph TS["Time Series (not i.i.d.)"]
        direction LR
        T1[t=1] --> T2[t=2]
        T2 --> T3[t=3]
        T3 --> T4[t=4]
    end

    style S1 fill:#dfd
    style S2 fill:#dfd
    style S3 fill:#dfd
    style T1 fill:#ffd
    style T2 fill:#ffd
    style T3 fill:#ffd
    style T4 fill:#ffd
```

Nel ML standard i campioni sono intercambiabili. Mescolarli non cambia nulla. Nelle serie temporali l'ordine è tutto. Mescolarli distrugge il segnale.

### Componenti di una serie temporale

Ogni serie temporale è una combinazione di:

```mermaid
flowchart TD
    A[Observed Time Series] --> B[Trend]
    A --> C[Seasonality]
    A --> D[Residual/Noise]

    B --> E[Long-term direction: up, down, flat]
    C --> F[Repeating patterns: daily, weekly, yearly]
    D --> G[Random variation after removing trend and seasonality]
```

- **Trend**: la direzione di lungo periodo. Un fatturato che cresce del 10% all'anno. La temperatura globale che sale.
- **Stagionalità**: pattern che si ripetono a intervalli fissi. Le vendite al dettaglio hanno un picco a dicembre. L'uso dei condizionatori raggiunge il massimo a luglio.
- **Residuo**: ciò che resta dopo aver rimosso trend e stagionalità. Se il residuo assomiglia a rumore bianco, la scomposizione ha catturato il segnale.

### Stazionarietà

Una serie temporale è stazionaria se le sue proprietà statistiche (media, varianza, autocorrelazione) non cambiano nel tempo. La maggior parte dei metodi di previsione assume la stazionarietà.

**Perché conta:** una serie non stazionaria ha una media che deriva. Un modello addestrato sui dati di gennaio ha imparato una media diversa da quella che mostrerà febbraio. Sbaglierà in modo sistematico.

**Come verificarla:** calcola media mobile e deviazione standard mobile su finestre. Se derivano, la serie non è stazionaria.

**Come correggerla:** differenziazione (differencing). Invece di modellare i valori grezzi, modella la variazione tra valori consecutivi:

```math
\text{diff}[t] = \text{value}[t] - \text{value}[t-1]
```

Se un passaggio di differenziazione non rende la serie stazionaria, applicalo di nuovo (differenziazione del secondo ordine). La maggior parte delle serie reali richiede al massimo due passaggi.

**Esempio:**

Serie originale: [100, 102, 106, 112, 120]
Differenza prima:  [2, 4, 6, 8] (ancora in crescita)
Differenza seconda:  [2, 2, 2] (costante: stazionaria)

La serie originale aveva un trend quadratico. La differenziazione prima l'ha trasformato in un trend lineare. La differenziazione seconda l'ha reso piatto. In pratica raramente servono più di due passaggi.

**Test formale:** il test Augmented Dickey-Fuller (ADF) è il test statistico standard per la stazionarietà. L'ipotesi nulla è "la serie non è stazionaria". Un p-value sotto 0.05 significa che puoi rifiutare l'ipotesi nulla e concludere che la serie è stazionaria. Non implementiamo ADF da zero (richiede tabelle di distribuzioni asintotiche), ma l'approccio con le statistiche mobili nel nostro codice fornisce una verifica visiva pratica.

### Autocorrelazione

L'autocorrelazione misura quanto un valore al tempo $t$ è correlato con il valore al tempo $t-k$ ($k$ passi nel passato). La funzione di autocorrelazione (ACF) rappresenta questa correlazione per ogni lag $k$.

**L'ACF ti dice:**
- Quanto indietro "ricorda" la serie. Se l'ACF scende a zero dopo il lag 5, i valori più vecchi di 5 passi sono irrilevanti.
- Se esiste stagionalità. Se l'ACF ha un picco al lag 12 (dati mensili), c'è stagionalità annuale.
- Quante feature di lag creare. Usa i lag fino al punto in cui l'ACF diventa trascurabile.

**La PACF (Partial Autocorrelation Function)** rimuove le correlazioni indirette. Se oggi è correlato con tre giorni fa solo perché entrambi sono correlati con ieri, la PACF al lag 3 sarà zero, mentre l'ACF al lag 3 non lo sarà.

### Feature di lag: trasformare le serie temporali in apprendimento supervisionato

I modelli di ML standard hanno bisogno di una matrice di feature X e di un target y. Una serie temporale ti dà una sola colonna di valori. Il ponte sono le feature di lag.

Prendi la serie [10, 12, 14, 13, 15] e crea le feature lag-1 e lag-2:

| lag_2 | lag_1 | target |
|-------|-------|--------|
| 10    | 12    | 14     |
| 12    | 14    | 13     |
| 14    | 13    | 15     |

Ora hai un normale problema di regressione. Qualsiasi modello di ML (regressione lineare, random forest, gradient boosting) può prevedere il target a partire dai lag.

Altre feature che puoi costruire:
- **Statistiche mobili:** media, deviazione standard, minimo, massimo sugli ultimi k valori
- **Feature di calendario:** giorno della settimana, mese, is_holiday, is_weekend
- **Valori differenziati:** variazione rispetto al passo precedente
- **Statistiche espandenti:** media cumulativa, somma cumulativa
- **Feature di rapporto:** valore corrente / media mobile (quanto si discosta dalla media recente)
- **Feature di interazione:** lag_1 * day_of_week (effetto del giorno della settimana sul momentum)

**Quanti lag?** Usa la funzione di autocorrelazione. Se l'ACF è significativa fino al lag 10, usa almeno 10 lag. Se c'è stagionalità settimanale, includi il lag 7 (ed eventualmente il 14). Più lag danno al modello più storia, ma anche più feature da stimare, e quindi aumentano il rischio di overfitting.

**La trappola dell'allineamento del target.** Quando crei le feature di lag, il target deve essere il valore al tempo $t$, e tutte le feature devono usare valori al tempo $t-1$ o precedenti. Se includi per errore il valore al tempo $t$ come feature, hai un predittore perfetto e un modello del tutto inutile. È il bug più comune nel feature engineering per serie temporali.

### Validazione walk-forward

Questo è il concetto più importante della lezione. La normale cross-validation k-fold assegna in modo casuale i campioni a train e test. Con le serie temporali, questo fa trapelare informazioni dal futuro.

```mermaid
flowchart TD
    subgraph WRONG["Random Split (WRONG)"]
        direction LR
        W1[Jan] --> W2[Mar]
        W2 --> W3[Feb]
        W3 --> W4[May]
        W4 --> W5[Apr]
        style W1 fill:#fdd
        style W3 fill:#fdd
        style W5 fill:#fdd
        style W2 fill:#dfd
        style W4 fill:#dfd
    end

    subgraph RIGHT["Walk-Forward (CORRECT)"]
        direction LR
        R1["Train: Jan-Mar"] --> R2["Test: Apr"]
        R3["Train: Jan-Apr"] --> R4["Test: May"]
        R5["Train: Jan-May"] --> R6["Test: Jun"]
        style R1 fill:#dfd
        style R2 fill:#fdd
        style R3 fill:#dfd
        style R4 fill:#fdd
        style R5 fill:#dfd
        style R6 fill:#fdd
    end
```

Validazione walk-forward:
1. Addestra sui dati fino al tempo $t$
2. Prevedi al tempo $t+1$ (oppure da $t+1$ a $t+k$ per previsioni multi-step)
3. Fai scorrere la finestra in avanti
4. Ripeti

Ogni fold di test contiene solo dati successivi a tutti i dati di addestramento. Nessuna fuga dal futuro. Questo ti dà una stima onesta di come si comporterà il modello una volta in produzione.

La **finestra espandente** (expanding window) usa tutti i dati storici per l'addestramento (la finestra cresce). La **finestra scorrevole** (sliding window) usa una finestra di addestramento di dimensione fissa (la finestra scorre). Usa quella espandente quando ritieni che i dati più vecchi siano ancora rilevanti. Usa quella scorrevole quando il mondo cambia e i dati vecchi fanno danni.

### L'intuizione dietro ARIMA

ARIMA è il modello classico per le serie temporali. Ha tre componenti:

- **AR (Autoregressive):** prevede a partire dai valori passati. AR(p) usa gli ultimi $p$ valori.
- **I (Integrated):** differenziazione per ottenere la stazionarietà. I(d) applica $d$ passaggi di differenziazione.
- **MA (Moving Average):** prevede a partire dagli errori di previsione passati. MA(q) usa gli ultimi $q$ errori.

ARIMA(p, d, q) combina tutti e tre. Scegli $p$, $d$, $q$ in base all'analisi di ACF/PACF o con una ricerca automatica (auto-ARIMA).

Non implementeremo ARIMA da zero: richiede un'ottimizzazione numerica che va oltre lo scopo di questa lezione. Il punto chiave è capire cosa fa ogni componente, così puoi interpretare i risultati di ARIMA e sapere quando usarlo.

### Quando usare cosa

| Approccio | Ideale per | Gestisce la stagionalità | Gestisce feature esterne |
|----------|---------|-------------------|------------------------|
| Feature di lag + ML | Dati tabellari con molte feature esterne | Con feature di calendario | Sì |
| ARIMA | Singola serie univariata, breve termine | Variante SARIMA | No (ARIMAX in modo limitato) |
| Exponential smoothing | Trend semplice + stagionalità | Sì (Holt-Winters) | No |
| Prophet | Previsioni di business, festività | Sì (termini di Fourier) | In modo limitato |
| Reti neurali (LSTM, Transformer) | Sequenze lunghe, molte serie | Appresa | Sì |

Per la maggior parte dei problemi pratici, feature di lag + gradient boosting è il punto di partenza più solido. Gestisce in modo naturale le feature esterne, non richiede stazionarietà ed è facile da debuggare.

### Orizzonti e strategie di previsione

La previsione single-step prevede un passo temporale in avanti. La previsione multi-step prevede più passi. Ci sono tre strategie:

**Ricorsiva (iterata):** prevedi un passo avanti e usa la previsione come input per il passo successivo. È semplice ma gli errori si accumulano: ogni previsione usa quella precedente, quindi gli sbagli si sommano.

**Diretta:** addestra un modello separato per ogni orizzonte. Model-1 prevede $t+1$, Model-5 prevede $t+5$. Nessun accumulo di errori, ma ogni modello ha meno campioni di addestramento e i modelli non condividono informazioni.

**Multi-output:** addestra un unico modello che produce tutti gli orizzonti insieme. Condivide informazioni tra gli orizzonti, ma richiede un modello che supporti output multipli (o una funzione di loss personalizzata).

Per la maggior parte dei problemi pratici, parti con la strategia ricorsiva per orizzonti brevi (1-5 passi) e con quella diretta per orizzonti più lunghi.

### Errori comuni con le serie temporali

| Errore | Perché succede | Come correggerlo |
|---------|---------------|-----------|
| Split casuale train/test | Abitudine dal ML standard | Usa uno split walk-forward o temporale |
| Uso di feature dal futuro | Feature al tempo $t$ inclusa per errore | Verifica l'allineamento temporale di ogni feature |
| Overfitting sulla stagionalità | Il modello memorizza i pattern di calendario | Tieni un ciclo stagionale completo nel test set |
| Ignorare i cambi di scala | Il fatturato raddoppia ma i pattern restano | Modella la variazione percentuale invece di quella assoluta |
| Troppe feature di lag | "Più storia è meglio" | Usa l'ACF per stabilire i lag rilevanti |
| Non differenziare | "Il modello se la caverà" | I modelli ad albero gestiscono i trend; i modelli lineari richiedono stazionarietà |

```figure
f3-series-decompose
```

## Costruiscilo

Il codice in `code/time_series.py` implementa da zero i blocchi fondamentali.

### Generatore di feature di lag

```python
def make_lag_features(series, n_lags):
    n = len(series)
    X = np.full((n, n_lags), np.nan)
    for lag in range(1, n_lags + 1):
        X[lag:, lag - 1] = series[:-lag]
    valid = ~np.isnan(X).any(axis=1)
    return X[valid], series[valid]
```

Questa funzione converte una serie 1D in una matrice di feature in cui ogni riga ha come feature gli ultimi `n_lags` valori e come target il valore corrente.

### Cross-validation walk-forward

```python
def walk_forward_split(n_samples, n_splits=5, min_train=50):
    assert min_train < n_samples, "min_train must be less than n_samples"
    step = max(1, (n_samples - min_train) // n_splits)
    for i in range(n_splits):
        train_end = min_train + i * step
        test_end = min(train_end + step, n_samples)
        if train_end >= n_samples:
            break
        yield slice(0, train_end), slice(train_end, test_end)
```

Ogni split garantisce che i dati di addestramento vengano strettamente prima dei dati di test. La finestra di addestramento si espande a ogni fold.

### Un semplice modello autoregressivo

Un modello AR puro è semplicemente una regressione lineare sulle feature di lag:

```python
class SimpleAR:
    def __init__(self, n_lags=5):
        self.n_lags = n_lags
        self.weights = None
        self.bias = None

    def fit(self, series):
        X, y = make_lag_features(series, self.n_lags)
        # Solve via normal equations
        X_b = np.column_stack([np.ones(len(X)), X])
        theta = np.linalg.lstsq(X_b, y, rcond=None)[0]
        self.bias = theta[0]
        self.weights = theta[1:]
        return self
```

Concettualmente è identico alla regressione lineare della Lezione 02, ma applicato a versioni ritardate nel tempo della stessa variabile.

### Verifica della stazionarietà

Il codice calcola statistiche mobili per valutare la stazionarietà sia visivamente sia numericamente:

```python
def check_stationarity(series, window=50):
    rolling_mean = np.array([
        series[max(0, i - window):i].mean()
        for i in range(1, len(series) + 1)
    ])
    rolling_std = np.array([
        series[max(0, i - window):i].std()
        for i in range(1, len(series) + 1)
    ])
    return rolling_mean, rolling_std
```

Se la media mobile deriva o la deviazione standard mobile cambia, la serie non è stazionaria. Applica la differenziazione e verifica di nuovo.

Il codice verifica la stazionarietà anche confrontando la prima e la seconda metà della serie. Se le medie differiscono di più di mezza deviazione standard o il rapporto tra le varianze supera 2x, la serie viene segnalata come non stazionaria.

### Autocorrelazione

```python
def autocorrelation(series, max_lag=20):
    n = len(series)
    mean = series.mean()
    var = series.var()
    acf = np.zeros(max_lag + 1)
    for k in range(max_lag + 1):
        cov = np.mean((series[:n-k] - mean) * (series[k:] - mean))
        acf[k] = cov / var if var > 0 else 0
    return acf
```

## Usalo

Con sklearn usi le feature di lag direttamente con qualsiasi regressore:

```python
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor

X, y = make_lag_features(series, n_lags=10)

for train_idx, test_idx in walk_forward_split(len(X)):
    model = Ridge(alpha=1.0)
    model.fit(X[train_idx], y[train_idx])
    predictions = model.predict(X[test_idx])
```

Per ARIMA, usa statsmodels:

```python
from statsmodels.tsa.arima.model import ARIMA

model = ARIMA(train_series, order=(5, 1, 2))
fitted = model.fit()
forecast = fitted.forecast(steps=30)
```

Il codice in `time_series.py` mostra entrambi gli approcci e li confronta con la validazione walk-forward.

### TimeSeriesSplit di sklearn

sklearn fornisce `TimeSeriesSplit`, che implementa la validazione walk-forward:

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)
for train_index, test_index in tscv.split(X):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
```

È equivalente al nostro `walk_forward_split` scritto da zero, ma integrato nel framework di cross-validation di sklearn. Puoi usarlo con `cross_val_score`:

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=TimeSeriesSplit(n_splits=5))
print(f"Mean score: {scores.mean():.4f} +/- {scores.std():.4f}")
```

### Metriche di valutazione

La previsione di serie temporali usa metriche di regressione, ma con un contesto che tiene conto del tempo:

- **MAE (Mean Absolute Error):** media di $\lvert y_{\text{true}} - y_{\text{pred}} \rvert$. Facile da interpretare nelle unità originali. "In media, le previsioni sbagliano di 3.2 gradi."
- **RMSE (Root Mean Squared Error):** radice quadrata dell'errore quadratico medio. Penalizza gli errori grandi più del MAE. Usalo quando pochi errori grandi sono peggio di tanti errori piccoli.
- **MAPE (Mean Absolute Percentage Error):** media di |errore / valore_reale| * 100. Non dipende dalla scala, quindi è utile per confrontare serie diverse. Però non è definito quando i valori reali sono zero.
- **Confronto con una baseline naive:** confronta sempre con baseline semplici. La baseline seasonal naive prevede il valore di un periodo fa (ieri, la settimana scorsa). Se il tuo modello non batte la baseline naive, qualcosa non va.

### Feature mobili

Il codice mostra come aggiungere alle feature di lag delle statistiche mobili (media, deviazione standard, minimo, massimo su finestre di 7 e 14 giorni). Queste danno al modello informazioni su trend recenti e volatilità che le sole feature di lag non catturano.

Per esempio, se la media mobile sale, suggerisce un trend al rialzo. Se la deviazione standard mobile aumenta, suggerisce una volatilità crescente. Sono proprio i pattern da cui i modelli ad albero possono imparare e i modelli lineari no.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-time-series-advisor.md`: un prompt per inquadrare i problemi di serie temporali
- `code/time_series.py`: feature di lag, validazione walk-forward, modello AR, verifiche di stazionarietà

### Le baseline da battere

Prima di costruire qualsiasi modello, stabilisci delle baseline:

1. **Ultimo valore (persistenza).** Prevedi che domani sarà uguale a oggi. Per molte serie è sorprendentemente difficile da battere.
2. **Seasonal naive.** Prevedi che oggi sarà uguale allo stesso giorno della settimana scorsa (o dell'anno scorso). Se il tuo modello non la batte, non ha imparato nessun pattern utile oltre alla stagionalità.
3. **Media mobile.** Prevedi la media degli ultimi k valori. Attenua il rumore ma non coglie i cambiamenti improvvisi.

Se il tuo sofisticato modello di ML perde contro la baseline seasonal naive, hai un bug. Le cause più comuni: fughe dal futuro nelle feature, metodo di valutazione sbagliato, oppure la serie è davvero casuale e imprevedibile.

### Consigli pratici

1. **Parti dal grafico.** Prima di qualsiasi modellazione, traccia la serie grezza. Cerca trend, stagionalità, outlier, rotture strutturali (cambi improvvisi di comportamento). Un'ispezione visiva di 30 secondi spesso ti dice più di un'ora di analisi automatica.

2. **Prima differenzia, poi modella.** Se la serie ha un trend evidente, differenziala prima di creare le feature di lag. I modelli ad albero possono gestire i trend, ma i modelli lineari senza un termine di trend esplicito no. Fermati quando la serie è stazionaria: ogni passaggio in più di differenziazione aggiunge rumore e butta via informazione sul livello.

3. **Tieni da parte almeno un ciclo stagionale completo.** Se hai stagionalità settimanale, il test set deve contenere almeno una settimana intera. Se è mensile, almeno un mese intero. Altrimenti non puoi valutare se il modello ha catturato il pattern stagionale.

4. **Monitora in produzione.** I modelli per serie temporali peggiorano nel tempo, man mano che il mondo cambia. Tieni traccia degli errori di previsione su base mobile. Quando gli errori cominciano a crescere, riaddestra il modello sui dati recenti.

5. **Attenzione ai cambi di regime.** Un modello addestrato su dati pre-pandemia non prevedrà il comportamento post-pandemia. Includi come feature degli indicatori dei cambi di regime noti, oppure usa una finestra scorrevole che dimentica i dati vecchi.

6. **Applica il logaritmo alle serie asimmetriche.** Fatturato, prezzi e conteggi hanno spesso un'asimmetria a destra. Il logaritmo stabilizza la varianza e rende additivi i pattern moltiplicativi, che i modelli lineari sanno gestire. Fai la previsione nello spazio logaritmico, poi applica l'esponenziale per tornare alle unità originali.

## Esercizi

1. **Esperimento sulla stazionarietà.** Genera una serie con un trend lineare. Verifica la stazionarietà con le statistiche mobili. Applica la differenziazione prima. Verifica di nuovo. Quanti passaggi di differenziazione servono per un trend quadratico?

2. **Selezione dei lag.** Calcola l'ACF su una serie stagionale (period=7). Quali lag hanno l'autocorrelazione più alta? Crea feature di lag usando solo quei lag (non lag consecutivi). L'accuratezza migliora rispetto all'uso dei lag da 1 a 7?

3. **Walk-forward contro split casuale.** Addestra una regressione Ridge sulle feature di lag. Valutala con uno split casuale 80/20 e con la validazione walk-forward. Di quanto lo split casuale sovrastima le prestazioni?

4. **Feature engineering.** Aggiungi alle feature di lag media mobile (window=7), deviazione standard mobile (window=7) e feature sul giorno della settimana. Confronta l'accuratezza con e senza queste aggiunte usando la validazione walk-forward.

5. **Previsione multi-step.** Modifica il modello AR in modo che preveda 5 passi avanti invece di 1. Confronta due strategie: (a) prevedi un passo e usa la previsione come input per il passo successivo (ricorsiva), e (b) addestra modelli separati per ogni orizzonte (diretta). Quale è più accurata?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Stazionarietà | "Le statistiche non cambiano nel tempo" | Una serie la cui media, varianza e struttura di autocorrelazione sono costanti nel tempo |
| Differenziazione | "Sottrarre valori consecutivi" | Calcolare $y[t] - y[t-1]$ per rimuovere i trend e ottenere la stazionarietà |
| Autocorrelazione (ACF) | "Quanto una serie è correlata con se stessa" | La correlazione tra una serie temporale e una sua copia ritardata, in funzione del lag |
| Autocorrelazione parziale (PACF) | "Solo correlazione diretta" | L'autocorrelazione al lag $k$ dopo aver rimosso l'effetto di tutti i lag più brevi |
| Feature di lag | "Valori passati come input" | Usare $y[t-1], y[t-2], \ldots, y[t-k]$ come feature per prevedere $y[t]$ |
| Validazione walk-forward | "Cross-validation che rispetta il tempo" | Valutazione in cui i dati di addestramento precedono sempre cronologicamente i dati di test |
| ARIMA | "Il modello classico per serie temporali" | AutoRegressive Integrated Moving Average: combina valori passati (AR), differenziazione (I) ed errori passati (MA) |
| Stagionalità | "Pattern di calendario ricorrenti" | Cicli regolari e prevedibili in una serie temporale, legati a periodi di calendario (giornalieri, settimanali, annuali) |
| Trend | "La direzione di lungo periodo" | Un aumento o una diminuzione persistente del livello della serie nel tempo |
| Finestra espandente | "Usa tutta la storia" | Validazione walk-forward in cui il training set cresce a ogni fold |
| Finestra scorrevole | "Storia di dimensione fissa" | Validazione walk-forward in cui il training set è una finestra di lunghezza fissa che scorre in avanti |

## Letture consigliate

- [Hyndman and Athanasopoulos, Forecasting: Principles and Practice (3rd ed.)](https://otexts.com/fpp3/): il miglior libro di testo gratuito sulla previsione di serie temporali
- [scikit-learn Time Series Split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html): lo splitter walk-forward di sklearn
- [statsmodels ARIMA docs](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html): implementazione di ARIMA con strumenti diagnostici
- [Makridakis et al., The M5 Competition (2022)](https://www.sciencedirect.com/science/article/pii/S0169207021001874): una competizione di previsione su larga scala che confronta metodi di ML e metodi statistici
