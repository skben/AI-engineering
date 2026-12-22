# Monitorare i modelli in produzione: data drift e concept drift

> Un modello in produzione fallisce senza alcun messaggio di errore. Continua a restituire punteggi mentre il mondo si allontana dai suoi dati di addestramento, e solo il monitoraggio mostra la distanza.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 2, Lessons 09 (Model Evaluation), 16 (Anomaly Detection), and 19 (ML System Design)
**Time:** ~110 minutes

## Obiettivi di apprendimento

- Scegliere i segnali di monitoraggio su quattro livelli: salute del sistema, input, previsioni ed esiti
- Distinguere covariate drift, prior drift e concept drift in base alla parte della distribuzione congiunta che cambia
- Implementare da zero il Population Stability Index, la statistica di Kolmogorov-Smirnov a due campioni e il test del chi quadro
- Confrontare una finestra di riferimento fissa con finestre correnti scorrevoli e spiegare come la dimensione della finestra cambia rumore e ritardo
- Progettare una politica di alert che limiti i falsi allarmi con dimensioni dell'effetto, una correzione per test multipli e una regola di persistenza
- Decidere quale tipo di drift richiede il riaddestramento, quale richiede nuove etichette e quale non richiede alcuna azione

## Il problema

Un modello di rischio sui pagamenti va in produzione con il 95 percento di accuratezza. Due mesi dopo, una campagna di marketing porta utenti dell'app con carrelli più grandi. Quattro mesi dopo, i truffatori cambiano tattica, e i pagamenti che prima erano sicuri iniziano a trasformarsi in chargeback.

Per tutto questo tempo il servizio del modello restituisce HTTP 200 a ogni richiesta. La latenza è normale e i log non mostrano errori. Il primo segnale di problemi è un report della finanza sui chargeback, settimane dopo il danno.

Il monitoraggio del software controlla se un servizio risponde. Il monitoraggio dei modelli controlla se le risposte sono ancora giuste e se i dati assomigliano ancora a quelli che hanno addestrato il modello. Questa lezione costruisce le statistiche, le finestre e la politica di alert per questo secondo compito. Le esegui su un flusso sintetico con due cambiamenti iniettati e osservi quale monitor reagisce a quale cambiamento.

## Il concetto

### Che cosa monitorare

Monitora quattro livelli. I primi tre danno avvisi precoci. Solo il quarto misura la correttezza, e arriva tardi.

| Livello | Segnali | Disponibile | Domanda a cui risponde |
|---|---|---|---|
| Salute del sistema | Latenza p50 e p99, tasso di errore, throughput, memoria | Subito | Il servizio risponde? |
| Input | Distribuzione di ogni feature, tasso di valori mancanti, schema, nuove categorie | Subito | I dati reali assomigliano ai dati di addestramento? |
| Previsioni | Distribuzione dei punteggi, tasso di positivi, quota di risposte di default | Subito | Il modello si comporta come prima? | 
| Esiti | Accuratezza, precision, calibrazione, metrica di business | Dopo il ritardo delle etichette | Il modello è ancora nel giusto? |

Il monitoraggio degli input è l'argomento principale di questa lezione, perché funziona prima che arrivino le etichette. Ha un limite che la demo mostra: alcuni cambiamenti lasciano gli input intatti.

### Tre tipi di drift

Scrivi la distribuzione congiunta di input `x` ed etichette `y` in due modi:

```math
P(x, y) = P(x) \cdot P(y \mid x) = P(y) \cdot P(x \mid y)
```

Ogni tipo di drift cambia un fattore diverso:

| Drift | Che cosa cambia | Che cosa resta | Esempio sui pagamenti | Quale monitor lo vede |
|---|---|---|---|---|
| Covariate drift | `P(x)` | `P(y \| x)` | Più utenti dell'app con carrelli più grandi | Monitor degli input |
| Prior drift | `P(y)` | `P(x \| y)` | Il tasso di frode raddoppia durante un attacco, e le frodi hanno lo stesso aspetto | Monitor di previsioni ed esiti |
| Concept drift | `P(y \| x)` | Può restare | Lo stesso carrello ora ha un rischio di frode diverso | Solo i monitor degli esiti |

Gama et al. chiamano real concept drift un cambiamento di `P(y | x)`. Chiamano virtual drift un cambiamento di `P(x)` che lascia intatto `P(y | x)`. La loro rassegna classifica il drift anche in base a come avviene nel tempo: improvviso, incrementale, graduale o come un concetto che ritorna.

Il covariate drift non fa sempre danni. Se il modello ha imparato bene `P(y | x)`, resta corretto per ogni input. Può comunque perdere accuratezza quando il traffico si sposta in regioni con pochi dati di addestramento o vicine al confine decisionale.

### Etichette in ritardo

L'esito arriva dopo la previsione. Il ritardo dipende dal problema:

| Problema | Quando arriva l'etichetta |
|---|---|
| Clic su un annuncio | Secondi |
| Churn nei prossimi 30 giorni | 30 giorni |
| Frode con carta | Quando arriva il chargeback, spesso settimane dopo |
| Insolvenza su un prestito | Mesi o anni |

Durante il ritardo hai input e previsioni ma nessun esito. Monitora input e previsioni, unisci le etichette quando arrivano e calcola le metriche sugli esiti solo sulla parte etichettata. La demo usa un ritardo delle etichette di 500 eventi, quindi il monitor degli esiti guarda sempre 500 eventi nel passato.

### Finestre di riferimento e correnti

Ogni test di drift confronta due campioni:

- **Finestra di riferimento.** I dati di addestramento, oppure un periodo di produzione che hai controllato a mano. Resta fissa finché non riaddestri.
- **Finestra corrente.** Gli eventi più recenti, cioè gli ultimi `N` eventi oppure le ultime `T` ore.

Una finestra scorrevole (sliding window) avanza di un passo più piccolo della sua dimensione, quindi le finestre consecutive si sovrappongono. Una finestra a salti (tumbling window) avanza della sua dimensione intera. La dimensione della finestra è un compromesso. Una finestra piccola reagisce in fretta ma scambia il rumore per drift. Una finestra grande è stabile ma segnala il cambiamento in ritardo.

La stagionalità manda in crisi le finestre ingenue. In molti prodotti il traffico del lunedì è diverso da quello del sabato. Fai in modo che il riferimento copra un ciclo intero, oppure confronta ogni finestra con lo stesso periodo di un ciclo precedente.

### Population Stability Index

Il PSI viene dal credit scoring. Dividi i valori di riferimento in bin, di solito dieci bin sui decili del riferimento, in modo che ogni bin contenga il 10 percento del riferimento. Conta la quota di valori correnti in ogni bin. Poi somma un termine per bin:

```math
\text{PSI} = \sum_{\text{bins}} (\text{current\_share} - \text{reference\_share}) \cdot \ln\left(\frac{\text{current\_share}}{\text{reference\_share}}\right)
```

Un bin con quota zero rende il logaritmo infinito, quindi limita ogni quota a un piccolo valore come 0.0001. Il PSI è simmetrico. È uguale alla divergenza KL da corrente a riferimento più la divergenza KL da riferimento a corrente.

I professionisti leggono il PSI con fasce fisse: sotto 0.1 è stabile, da 0.1 a 0.25 è uno spostamento moderato, sopra 0.25 è uno spostamento significativo. Considera queste fasce una convenzione, non un test. Il PSI cresce con il numero di bin e diminuisce con la dimensione del campione. Nella demo, le finestre di 500 eventi senza drift ottengono tra 0.01 e 0.04.

### Statistica di Kolmogorov-Smirnov

La statistica KS a due campioni `D` è il massimo scarto verticale tra le due funzioni di distribuzione cumulativa empiriche:

```math
D = \max_x \left\lvert F_{\text{reference}}(x) - F_{\text{current}}(x) \right\rvert
```

`D` vale 0 per campioni identici e 1 per campioni che non si sovrappongono. Non richiede bin. Il p-value viene dalla distribuzione di Kolmogorov con la dimensione campionaria effettiva `n * m / (n + m)`.

Con campioni grandi, il p-value va a zero anche per uno scarto che a nessuno interessa. Uno spostamento di 0.02 deviazioni standard è "significativo" con un milione di eventi per finestra. Usa `D` stesso come dimensione dell'effetto e lancia l'alert solo quando sia `D` sia il p-value superano le rispettive soglie.

### Test del chi quadro per le feature categoriche

Per una feature categorica, come il canale di pagamento, costruisci una tabella con due righe (riferimento, corrente) e una colonna per categoria. Il conteggio atteso in ogni cella deriva dai totali di riga e di colonna:

```math
\begin{aligned}
\text{expected}[r][c] &= \text{row\_total}[r] \cdot \text{column\_total}[c] / \text{grand\_total} \\
\text{chi2} &= \sum_{\text{cells}} (\text{observed} - \text{expected})^2 / \text{expected}
\end{aligned}
```

Il test ha `k - 1` gradi di libertà per `k` categorie. Una categoria che compare solo nella finestra corrente aggiunge un termine grande, quindi il test reagisce ai valori nuovi. Il V di Cramér è la dimensione dell'effetto. Per una tabella con due righe è uguale alla radice quadrata di `chi2 / grand_total`.

### Soglie di alert e falsi allarmi

Ogni test ha un tasso di falso allarme `alpha` quando nulla è cambiato. Il monitoraggio esegue molti test. Con 50 feature controllate ogni ora a `alpha = 0.05`, ti aspetti circa 60 falsi allarmi al giorno quando nulla è cambiato. Le persone smettono di leggere gli alert ben prima di arrivare a questo punto.

Quattro regole mantengono utile il tasso di alert:

1. **Correggi per i test multipli.** La correzione di Bonferroni divide `alpha` per il numero di test. La demo usa un `alpha` di famiglia di 0.01 su due test, quindi ogni test usa 0.005.
2. **Richiedi una dimensione dell'effetto.** Lancia l'alert solo quando anche PSI, `D` o il V di Cramér superano una soglia.
3. **Richiedi persistenza.** Lancia l'alert solo dopo `k` finestre consecutive di drift. La demo usa `k = 2`.
4. **Separa gli avvisi (warning) dagli alert.** Un avviso va a una dashboard. Un alert va a una persona.

La demo mostra la regola 2 in azione. Una finestra pulita ha un p-value del chi quadro di 0.0009, sotto l'`alpha` del singolo test. Il suo V di Cramér è sotto 0.1, quindi la politica registra un avviso, non un alert.

### Trigger di riaddestramento

Ci sono tre trigger comuni per il riaddestramento:

- **Pianificazione.** Riaddestra ogni settimana o mese. È semplice, ma riaddestra quando nulla è cambiato e aspetta quando qualcosa è cambiato.
- **Drift.** Riaddestra quando il drift degli input sulle feature importanti resta sopra la soglia.
- **Prestazioni.** Riaddestra quando una metrica sugli esiti scende sotto il valore di riferimento meno una tolleranza.

Il tipo di drift decide che cosa può fare il riaddestramento:

| Drift | Azione utile |
|---|---|
| Covariate drift, accuratezza stabile | Spesso nessuna. Continua a osservare la metrica sugli esiti. |
| Covariate drift in regioni con pochi dati | Riaddestra su dati recenti che includano quelle regioni |
| Prior drift | Ricalibra i punteggi o sposta la soglia decisionale |
| Concept drift | Raccogli prima nuove etichette. Riaddestrare su vecchie etichette insegna di nuovo il vecchio concetto. |

Dopo il riaddestramento, testa il nuovo modello sui dati etichettati più recenti. Distribuiscilo con le fasi shadow e canary della lezione sul system design. Poi reimposta la finestra di riferimento sui nuovi dati di addestramento.

```figure
mlprod-drift-psi
```

## Costruiscilo

Il codice in `code/main.py` usa solo la libreria standard.

### Passo 1: bin per quantili e PSI

Gli estremi dei bin sono i decili del riferimento. `bisect_right` trova il bin di ogni valore.

```python
def quantile_edges(reference: list[float], bins: int = 10) -> list[float]:
    ordered = sorted(reference)
    n = len(ordered)
    edges = [ordered[min(n - 1, (n * i) // bins)] for i in range(1, bins)]
    return sorted(set(edges))


def psi_from_fractions(expected: list[float], actual: list[float], eps: float = 1e-4) -> float:
    total = 0.0
    for e, a in zip(expected, actual):
        e, a = max(e, eps), max(a, eps)
        total += (a - e) * math.log(a / e)
    return total
```

### Passo 2: la statistica KS e il suo p-value

Percorri insieme entrambi i campioni ordinati. A ogni valore distinto, supera ogni copia di quel valore in entrambi i campioni, poi confronta le due quote cumulative. Così i valori uguali (ties) sono gestiti correttamente.

```python
def ks_statistic(sample_a: list[float], sample_b: list[float]) -> float:
    a, b = sorted(sample_a), sorted(sample_b)
    n, m = len(a), len(b)
    i = j = 0
    d = 0.0
    while i < n and j < m:
        x = min(a[i], b[j])
        while i < n and a[i] <= x:
            i += 1
        while j < m and b[j] <= x:
            j += 1
        d = max(d, abs(i / n - j / m))
    return d
```

Il p-value usa la serie della distribuzione di Kolmogorov, `2 * sum((-1)^(k-1) * exp(-2 k^2 lambda^2))`, con `lambda = sqrt(n * m / (n + m)) * D`.

### Passo 3: il test del chi quadro

`chi2_sf` calcola la funzione di sopravvivenza del chi quadro tramite la funzione gamma incompleta superiore regolarizzata. Usa una serie per argomenti piccoli e una frazione continua per quelli grandi. `chi_square_test` costruisce la tabella a due righe, calcola la statistica e restituisce il p-value e il V di Cramér.

```python
def chi_square_test(reference_counts: dict[str, int], current_counts: dict[str, int]) -> ChiSquareResult:
    categories = [c for c in sorted(set(reference_counts) | set(current_counts))
                  if reference_counts.get(c, 0) + current_counts.get(c, 0) > 0]
    rows = [[reference_counts.get(c, 0) for c in categories], [current_counts.get(c, 0) for c in categories]]
    row_totals = [sum(r) for r in rows]
    grand = sum(row_totals)
    if len(categories) < 2 or 0 in row_totals:
        return ChiSquareResult(0.0, 0, 1.0, 0.0)
    statistic = 0.0
    for col, _ in enumerate(categories):
        col_total = rows[0][col] + rows[1][col]
        for r in range(2):
            expected = row_totals[r] * col_total / grand
            statistic += (rows[r][col] - expected) ** 2 / expected
    dof = len(categories) - 1
    return ChiSquareResult(statistic, dof, chi2_sf(statistic, dof), math.sqrt(statistic / grand))
```

### Passo 4: finestre e monitor del drift

`SlidingWindow` mantiene in un `deque` gli ultimi `size` eventi. `DriftMonitor` calcola una sola volta i bin e i conteggi del riferimento. Il suo metodo `check` restituisce PSI, `D` e il p-value KS per ogni feature numerica, e il risultato del chi quadro per ogni feature categorica.

### Passo 5: la politica di alert

La politica trasforma ogni insieme di metriche in un livello e conta le finestre di drift consecutive per segnale:

```python
def level(self, metrics: dict[str, float]) -> str:
    if "psi" in metrics:
        if metrics["psi"] >= self.psi_drift or (metrics["ks"] >= self.ks_drift and metrics["ks_p"] < self.alpha):
            return "drift"
        return "warn" if metrics["psi"] >= self.psi_warn else "ok"
    if metrics["p"] < self.alpha and metrics["v"] >= self.min_cramers_v:
        return "drift"
    return "warn" if metrics["p"] < self.alpha else "ok"
```

`update` restituisce `ALERT` sulla finestra che completa la serie e `resolved` sulla prima finestra pulita dopo un alert.

### Passo 6: un flusso con drift iniettato

Il flusso ha 9000 eventi di pagamento con un `amount`, un `channel` e un'etichetta di frode `label`. Lo definiscono quattro segmenti:

| Eventi | Importo | Mix di canali (app, store, web) | Confine dell'etichetta | Cambiamento |
|---|---|---|---|---|
| da 0 a 2999 | media 100, sd 20 | 35, 15, 50 percent | 120 | Periodo di riferimento |
| da 3000 a 4999 | media 118, sd 24 | 60, 10, 30 percent | 120 | Covariate drift |
| da 5000 a 6499 | media 100, sd 20 | 35, 15, 50 percent | 120 | Ritorno alla normalità |
| da 6500 a 8999 | media 100, sd 20 | 35, 15, 50 percent | 105 | Concept drift |

Il modello è una soglia su `amount`, calibrata sui primi 2000 eventi. Le finestre contengono 500 eventi e avanzano di 250. Le etichette arrivano con 500 eventi di ritardo.

```bash
python3 code/main.py
npx tsx code/main.ts
```

```console
  end    PSI   KS D   chi2 p    acc  levels (amount/channel/accuracy)  events
 3000  0.010  0.041  3.0e-01  0.932  ok/ok/ok
 3250  0.152  0.163  7.6e-06  0.924  drift/warn/ok
 3500  0.463  0.298  2.8e-26  0.936  drift/drift/ok                     ALERT amount
 3750  0.609  0.343  3.5e-35  0.942  drift/drift/ok                     ALERT channel
 ...
 5500  0.026  0.044  2.6e-01  0.898  ok/ok/ok                           resolved amount, resolved channel
 ...
 7250  0.040  0.048  7.1e-01  0.848  ok/ok/drift
 7500  0.022  0.039  6.1e-01  0.778  ok/ok/drift                        ALERT accuracy
```

Leggi il risultato in tre parti:

- **Covariate drift.** Il drift inizia all'evento 3000, e l'alert su `amount` segue a 3500. L'accuratezza resta tra 0.89 e 0.95, perché la regola dell'etichetta non è cambiata.
- **Recupero.** Gli input tornano normali a 5000, ed entrambi gli alert si risolvono a 5500.
- **Concept drift.** Il drift inizia a 6500, e i monitor degli input restano silenziosi perché gli input non sono cambiati. L'accuratezza scende da 0.946 a un valore tra 0.76 e 0.79. L'alert sull'accuratezza arriva a 7500, 1000 eventi dopo il cambiamento, e il ritardo delle etichette ne spiega 500.

## Usalo

**scipy.** `scipy.stats` implementa entrambi i test. Le statistiche coincidono con il codice da zero. scipy non serve per eseguire questa lezione.

```python
from scipy import stats

result = stats.ks_2samp(reference_amounts, current_amounts)
print(result.statistic, result.pvalue)

table = [[1000, 700, 300], [140, 290, 70]]
chi2 = stats.chi2_contingency(table)
print(chi2.statistic, chi2.pvalue, chi2.dof)
```

Abbiamo verificato `ks_statistic` e `chi_square_test` rispetto a scipy 1.18.1 su campioni casuali. La statistica KS, la statistica del chi quadro e il p-value del chi quadro coincidevano fino alla precisione della virgola mobile. Su 200 coppie casuali di campioni, i p-value KS differivano da quelli di scipy fino al 18 percento del valore di scipy. Gli scarti maggiori si avevano con p-value molto piccoli.

Lo scarto deriva dal metodo. Il nostro codice usa la distribuzione limite di Kolmogorov. Per impostazione predefinita, `ks_2samp` usa un metodo esatto quando entrambi i campioni hanno al massimo 10.000 valori. La sua modalità asintotica usa una distribuzione per campioni finiti con la dimensione campionaria effettiva arrotondata. Con due categorie, `chi2_contingency` applica per impostazione predefinita la correzione di continuità di Yates, quindi lì le statistiche differiscono.

**Librerie di monitoraggio.** Diverse librerie open source impacchettano questi test con report e dashboard:

- **Evidently** sceglie un test di drift per ogni colonna. Per un riferimento di 1000 righe o meno, usa il test KS per le colonne numeriche e il test del chi quadro per quelle categoriche. Per dati più grandi usa la distanza di Wasserstein e la divergenza di Jensen-Shannon con soglia 0.1. Il PSI è uno degli altri metodi selezionabili.
- **NannyML** stima le prestazioni del modello prima che arrivino le etichette. La sua Confidence-based Performance Estimation (CBPE) usa le probabilità previste dal modello, che devono essere ben calibrate. La documentazione di NannyML afferma che CBPE gestisce il covariate shift ma non il concept drift. Il flusso della demo ne mostra il motivo: solo le etichette hanno rivelato il concept drift.
- **TensorFlow Data Validation** confronta intervalli (span) consecutivi di dati. Usa la distanza L-infinito per le feature categoriche e una divergenza di Jensen-Shannon approssimata per quelle numeriche. Confronta anche i dati di addestramento con quelli di serving, argomento trattato dalla lezione sul feature store.

Il codice da zero mostra che cosa calcola ciascuno di questi strumenti. Gli strumenti aggiungono archiviazione, pianificazione, dashboard e molti altri test.

Per le applicazioni LLM, la [lezione sull'osservabilità degli LLM](../../../17-infrastructure-and-production/13-llm-observability/docs/en.md) nella fase sull'infrastruttura tratta gli strumenti di tracing e valutazione. Le idee di questa lezione si applicano comunque agli input e agli output di quei sistemi.

## Mettilo in produzione

Questa lezione produce `outputs/skill-drift-monitoring.md`. La skill pianifica i monitor per un nuovo modello e fa il triage di un alert di drift. Chiede quale livello ha scattato, quale tipo di drift si adatta alle evidenze e se l'azione giusta sia aspettare, ricalibrare, raccogliere etichette o riaddestrare.

## Esercizi

1. Esegui il flusso con finestre di 200 e 2000 eventi. Registra i falsi avvisi prima dell'evento 3000 e il ritardo dell'alert.
2. Imposta `n_tests=1`, `patience=1` e `min_cramers_v=0`. Conta gli alert nel periodo pulito da 5000 a 6500.
3. Aggiungi una feature la cui media cresce di 0.01 ogni 100 eventi. Trova quale segnale, PSI o KS, reagisce per primo.
4. Implementa la distanza di Jensen-Shannon sugli stessi bin per decili. Confrontala con il PSI su ogni finestra.
5. Aggiungi un monitor per il tasso di previsioni positive del modello. Spiega perché resta silenzioso durante il concept drift.

## Termini chiave

| Termine | Cosa si dice | Cosa significa |
|------|----------------|----------------------|
| Data drift | "I dati sono cambiati" | Un cambiamento nella distribuzione di input, previsioni o etichette rispetto a una finestra di riferimento |
| Covariate drift | "Nuovi tipi di utenti" | `P(x)` cambia mentre `P(y \| x)` resta uguale |
| Prior drift | "Più positivi di prima" | `P(y)` cambia mentre `P(x \| y)` resta uguale, detto anche label shift |
| Concept drift | "Le regole del gioco sono cambiate" | `P(y \| x)` cambia, quindi lo stesso input ora ha una risposta corretta diversa |
| Finestra di riferimento | "I dati di base" | Un campione fisso, spesso i dati di addestramento, con cui si confronta ogni finestra corrente |
| PSI | "Il punteggio di stabilità" | Una somma simmetrica sui bin di (quota corrente meno quota di riferimento) per il logaritmo del loro rapporto |
| Statistica KS | "Il test KS" | Il massimo scarto tra due funzioni di distribuzione cumulativa empiriche |
| V di Cramér | "Dimensione dell'effetto per le categorie" | La statistica del chi quadro scalata nell'intervallo da 0 a 1 |
| Ritardo delle etichette | "La ground truth arriva dopo" | Il tempo tra una previsione e l'arrivo del suo esito reale |
| Alert fatigue | "Troppe notifiche" | Le persone ignorano gli alert perché la maggior parte erano falsi allarmi |

## Letture consigliate

- [Gama et al., A Survey on Concept Drift Adaptation (ACM Computing Surveys, 2014)](https://research.tue.nl/en/publications/a-survey-on-concept-drift-adaptation): real e virtual drift, pattern di drift e metodi di adattamento
- [Rabanser, Günnemann, and Lipton, Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift (NeurIPS 2019)](https://arxiv.org/abs/1810.11953): test a due campioni per rilevare lo shift
- [Lu et al., Learning under Concept Drift: A Review (2020)](https://arxiv.org/abs/2004.05785): metodi di rilevamento, comprensione e adattamento del drift
- [Yurdakul, Statistical Properties of Population Stability Index (Western Michigan University, 2018)](https://scholarworks.wmich.edu/dissertations/3208/): come si comporta il PSI al variare della dimensione del campione e del numero di bin
- [scipy.stats.ks_2samp documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html): metodi esatto e asintotico per il p-value del test KS a due campioni
- [Evidently, How data drift detection works](https://docs.evidentlyai.com/metrics/explainer_drift): selezione del test predefinito in base al tipo di colonna e alla dimensione dei dati
- [NannyML, Performance estimation](https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html): CBPE e le sue assunzioni
