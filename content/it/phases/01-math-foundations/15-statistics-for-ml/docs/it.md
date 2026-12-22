# Statistica per il machine learning

> La statistica è il modo per sapere se il tuo modello funziona davvero o è stato solo fortunato.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lessons 06 (Probability and Distributions), 07 (Bayes' Theorem)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Calcolare da zero statistiche descrittive, correlazione di Pearson/Spearman e matrici di covarianza
- Eseguire test di ipotesi (t-test, chi-quadro) e interpretare correttamente p-value e intervalli di confidenza
- Usare il ricampionamento bootstrap per costruire intervalli di confidenza per qualsiasi metrica senza assunzioni sulla distribuzione
- Distinguere la significatività statistica da quella pratica usando misure di effect size

## Il problema

Hai addestrato due modelli. Il modello A ottiene 0.87 sul tuo test set. Il modello B ottiene 0.89. Metti in produzione il modello B. Tre settimane dopo, le metriche di produzione sono peggiori di prima. Cos'è successo?

Il modello B non ha davvero superato il modello A. La differenza di 0.02 era rumore. Il tuo test set era troppo piccolo, o la varianza troppo alta, o entrambe le cose. Hai messo in produzione casualità travestita da miglioramento.

Succede continuamente. Rivolgimenti nelle classifiche di Kaggle. Paper che non si riescono a riprodurre. A/B test che proclamano vincitori sulla base di poche centinaia di campioni. La causa è sempre la stessa: qualcuno ha saltato la statistica.

La statistica ti dà gli strumenti per distinguere il segnale dal rumore. Ti dice quando una differenza è reale, quanto puoi essere sicuro e di quanti dati hai bisogno prima di poterti fidare di un risultato. Ogni pipeline di ML, ogni confronto tra modelli, ogni esperimento ha bisogno della statistica. Senza, stai tirando a indovinare.

## Il concetto

### Statistiche descrittive: riassumere i dati

Prima di modellare qualsiasi cosa, devi sapere che aspetto hanno i tuoi dati. Le statistiche descrittive comprimono un dataset in pochi numeri che ne catturano la forma.

**Le misure di tendenza centrale** rispondono a "dov'è il centro?"

```
Mean:   sum of all values / count
        mu = (1/n) * sum(x_i)

Median: middle value when sorted
        Robust to outliers. If you have [1, 2, 3, 4, 1000], the mean is 202
        but the median is 3.

Mode:   most frequent value
        Useful for categorical data. For continuous data, rarely informative.
```

La media è il punto di equilibrio. La mediana è il punto a metà strada. Quando divergono, la distribuzione è asimmetrica. Le distribuzioni dei redditi hanno $\text{mean} \gg \text{median}$ (asimmetria a destra a causa dei miliardari). Le distribuzioni della loss durante l'addestramento hanno spesso $\text{mean} \ll \text{median}$ (asimmetria a sinistra a causa dei campioni facili).

**Le misure di dispersione** rispondono a "quanto sono dispersi i dati?"

```
Variance:   average squared deviation from the mean
            sigma^2 = (1/n) * sum((x_i - mu)^2)

Standard deviation:  square root of variance
                     sigma = sqrt(sigma^2)
                     Same units as the data, so more interpretable.

Range:      max - min
            Sensitive to outliers. Almost never useful alone.

IQR:        Q3 - Q1 (interquartile range)
            The range of the middle 50% of the data.
            Robust to outliers. Used for box plots and outlier detection.
```

I **percentili** dividono i dati ordinati in 100 parti uguali. Il 25° percentile (Q1) significa che il 25% dei valori cade sotto quel punto. Il 50° percentile è la mediana. Il 75° percentile è Q3.

```
For latency monitoring:
  P50 = median latency        (typical user experience)
  P95 = 95th percentile       (bad but not worst case)
  P99 = 99th percentile       (tail latency, often 10x the median)
```

Nel ML i percentili ti interessano per la latenza di inferenza, per le distribuzioni della confidenza delle previsioni e per capire le distribuzioni dell'errore. Un modello con errore medio basso ma un errore P99 pessimo può essere inutilizzabile per applicazioni critiche per la sicurezza.

**Statistiche campionarie e di popolazione.** Quando calcoli la varianza da un campione, dividi per $(n-1)$ invece che per $n$. È la correzione di Bessel. Compensa il fatto che la media campionaria non è la vera media della popolazione. Con $n$ al denominatore sottostimi sistematicamente la vera varianza. Con $(n-1)$ la stima è non distorta.

```math
\begin{aligned}
\text{Population variance:} \quad \sigma^2 &= \frac{1}{N} \sum (x_i - \mu)^2 \\
\text{Sample variance:} \quad s^2 &= \frac{1}{n-1} \sum (x_i - \bar{x})^2
\end{aligned}
```

In pratica: se $n$ è grande (migliaia di campioni), la differenza è trascurabile. Se $n$ è piccolo (qualche decina di campioni), conta.

### Correlazione: come si muovono insieme le variabili

La correlazione misura l'intensità e la direzione di una relazione lineare tra due variabili.

Il **coefficiente di correlazione di Pearson** misura l'associazione lineare:

```
r = sum((x_i - x_bar)(y_i - y_bar)) / (n * s_x * s_y)

r = +1:  perfect positive linear relationship
r = -1:  perfect negative linear relationship
r =  0:  no linear relationship (but there might be a nonlinear one!)

Range: [-1, 1]
```

Pearson assume che la relazione sia lineare e che entrambe le variabili siano più o meno normali. È sensibile agli outlier. Un singolo punto estremo può trascinare $r$ da 0.1 a 0.9.

La **correlazione di rango di Spearman** misura l'associazione monotòna:

```
1. Replace each value with its rank (1, 2, 3, ...)
2. Compute Pearson correlation on the ranks

Spearman catches any monotonic relationship, not just linear.
If y = x^3, Pearson gives r < 1 but Spearman gives rho = 1.
```

**Quando usare l'una o l'altra:**

```
Pearson:    Both variables are continuous and roughly normal.
            You care about the linear relationship specifically.
            No extreme outliers.

Spearman:   Ordinal data (rankings, ratings).
            Data is not normally distributed.
            You suspect a monotonic but not linear relationship.
            Outliers are present.
```

**La regola d'oro:** correlazione non implica causalità. Le vendite di gelati e i decessi per annegamento sono correlati perché entrambi aumentano in estate. L'accuratezza del tuo modello e il numero di parametri sono correlati, ma aggiungere parametri non migliora automaticamente l'accuratezza (vedi: overfitting).

### Matrice di covarianza

La covarianza tra due variabili misura come variano insieme:

```
Cov(X, Y) = (1/n) * sum((x_i - x_bar)(y_i - y_bar))

Cov(X, Y) > 0:  X and Y tend to increase together
Cov(X, Y) < 0:  when X increases, Y tends to decrease
Cov(X, Y) = 0:  no linear co-movement
```

Per $d$ feature, la matrice di covarianza $C$ è una matrice $d \times d$ in cui $C[i][j] = \mathop{\mathrm{Cov}}(\text{feature}_i, \text{feature}_j)$. Gli elementi diagonali $C[i][i]$ sono le varianze di ciascuna feature.

```
C = | Var(x1)      Cov(x1,x2)  Cov(x1,x3) |
    | Cov(x2,x1)  Var(x2)      Cov(x2,x3) |
    | Cov(x3,x1)  Cov(x3,x2)  Var(x3)     |

Properties:
  - Symmetric: C[i][j] = C[j][i]
  - Positive semi-definite: all eigenvalues >= 0
  - Diagonal = variances
  - Off-diagonal = covariances
```

**Il legame con la PCA.** La PCA scompone in autovalori la matrice di covarianza. Gli autovettori sono le componenti principali (direzioni di massima varianza). Gli autovalori ti dicono quanta varianza cattura ciascuna componente. È esattamente ciò che ha trattato la Lezione 10, ma ora vedi perché la matrice di covarianza è la cosa giusta da scomporre: codifica tutte le relazioni lineari a coppie nei tuoi dati.

**Il legame con la correlazione.** La matrice di correlazione è la matrice di covarianza delle variabili standardizzate (ciascuna divisa per la propria deviazione standard). La correlazione normalizza la covarianza in modo che tutti i valori cadano in $[-1, 1]$.

### Test di ipotesi

Il test di ipotesi è un quadro di riferimento per prendere decisioni in condizioni di incertezza. Parti da un'affermazione, raccogli dati e stabilisci se i dati sono coerenti con essa.

**L'impostazione:**

```
Null hypothesis (H0):        the default assumption, usually "no effect"
Alternative hypothesis (H1): what you are trying to show

Example:
  H0: Model A and Model B have the same accuracy
  H1: Model B has higher accuracy than Model A
```

Il **p-value** è la probabilità di vedere dati estremi quanto quelli osservati, assumendo che H0 sia vera. NON è la probabilità che H0 sia vera. È l'equivoco più comune in statistica.

```
p-value = P(data this extreme | H0 is true)

If p-value < alpha (typically 0.05):
    Reject H0. The result is "statistically significant."
If p-value >= alpha:
    Fail to reject H0. You do not have enough evidence.
    This does NOT mean H0 is true.
```

Gli **intervalli di confidenza** danno un intervallo di valori plausibili per un parametro:

```
95% confidence interval for the mean:
    x_bar +/- z * (s / sqrt(n))

where z = 1.96 for 95% confidence

Interpretation: if you repeated this experiment many times, 95% of the
computed intervals would contain the true mean. It does NOT mean there
is a 95% probability the true mean is in this specific interval.
```

L'ampiezza dell'intervallo di confidenza ti informa sulla precisione. Intervalli ampi significano alta incertezza. Intervalli stretti significano che la stima è precisa (ma non necessariamente accurata, se i dati sono distorti).

### Il t-test

Il t-test confronta le medie. Ne esistono diverse varianti.

**t-test a un campione:** la media della popolazione è diversa da un valore ipotizzato?

```math
\begin{aligned}
t &= \frac{\bar{x} - \mu_0}{s / \sqrt{n}} \\[4pt]
\text{degrees of freedom} &= n - 1
\end{aligned}
```

**t-test a due campioni (indipendenti):** le medie di due gruppi sono diverse?

```
t = (x_bar_1 - x_bar_2) / sqrt(s1^2/n1 + s2^2/n2)

This is Welch's t-test, which does not assume equal variances.
Always use Welch's unless you have a specific reason for equal variances.
```

**t-test per dati appaiati:** quando le misurazioni vengono in coppie (lo stesso modello valutato sugli stessi split dei dati):

```
Compute d_i = x_i - y_i for each pair
Then run a one-sample t-test on the d_i values against mu_0 = 0
```

Nel ML il t-test per dati appaiati è comune: esegui entrambi i modelli sugli stessi 10 fold di cross-validation e confronti i loro punteggi a coppie.

### Test del chi-quadro

Il test del chi-quadro verifica se le frequenze osservate coincidono con quelle attese. Utile per i dati categorici.

```
chi^2 = sum((observed - expected)^2 / expected)

Example: does a language model's output distribution match the
training distribution across categories?

Category    Observed   Expected
Positive       120        100
Negative        80        100
chi^2 = (120-100)^2/100 + (80-100)^2/100 = 4 + 4 = 8

With 1 degree of freedom, chi^2 = 8 gives p < 0.005.
The difference is significant.
```

### A/B test per i modelli di ML

L'A/B testing nel ML non è la stessa cosa dell'A/B testing sul web. Il confronto tra modelli ha sfide specifiche:

```
1. Same test set:    Both models must be evaluated on identical data.
                     Different test sets make comparison meaningless.

2. Multiple metrics: Accuracy alone is not enough. You need precision,
                     recall, F1, latency, and fairness metrics.

3. Variance:         Use cross-validation or bootstrap to estimate
                     the variance of each metric, not just point estimates.

4. Data leakage:     If the test set was used during model selection,
                     your comparison is biased. Hold out a final test set.
```

**La procedura:**

```
1. Define your metric and significance level (alpha = 0.05)
2. Run both models on the same k-fold cross-validation splits
3. Collect paired scores: [(a1, b1), (a2, b2), ..., (ak, bk)]
4. Compute differences: d_i = b_i - a_i
5. Run a paired t-test on the differences
6. Check: is the mean difference significantly different from 0?
7. Compute a confidence interval for the mean difference
8. Compute effect size (Cohen's d) to judge practical significance
```

### Significatività statistica contro significatività pratica

Un risultato può essere statisticamente significativo ma praticamente privo di senso. Con abbastanza dati, anche una differenza banale diventa statisticamente significativa.

```
Example:
  Model A accuracy: 0.9234
  Model B accuracy: 0.9237
  n = 1,000,000 test samples
  p-value = 0.001

Statistically significant? Yes.
Practically significant? A 0.03% improvement is not worth the
engineering cost of deploying a new model.
```

L'**effect size** quantifica quanto è grande la differenza, indipendentemente dalla dimensione del campione:

```math
\begin{aligned}
\text{Cohen's } d &= \frac{\text{mean}_1 - \text{mean}_2}{\text{pooled\_std}} \\[4pt]
d &= 0.2: \quad \text{small effect} \\
d &= 0.5: \quad \text{medium effect} \\
d &= 0.8: \quad \text{large effect}
\end{aligned}
```

Riporta sempre sia il p-value sia l'effect size. Il p-value ti dice se la differenza è reale. L'effect size ti dice se conta.

### Il problema dei confronti multipli

Quando testi molte ipotesi, alcune risulteranno "significative" per caso. Se testi 20 cose con $\alpha = 0.05$, ti aspetti 1 falso positivo anche quando non c'è niente di reale.

```
P(at least one false positive) = 1 - (1 - alpha)^m

m = 20 tests, alpha = 0.05:
P(false positive) = 1 - 0.95^20 = 0.64

You have a 64% chance of at least one false positive.
```

**Correzione di Bonferroni:** dividi $\alpha$ per il numero di test.

```
Adjusted alpha = alpha / m = 0.05 / 20 = 0.0025

Only reject H0 if p-value < 0.0025.
Conservative but simple. Works when tests are independent.
```

Nel ML questo conta quando confronti un modello su più metriche, testi molte configurazioni di iperparametri o valuti su più dataset.

### Metodi bootstrap

Il bootstrap stima la distribuzione campionaria di una statistica ricampionando i dati con reinserimento. Non richiede assunzioni sulla distribuzione sottostante.

**L'algoritmo:**

```
1. You have n data points
2. Draw n samples WITH replacement (some points appear multiple times,
   some not at all)
3. Compute your statistic on this bootstrap sample
4. Repeat B times (typically B = 1000 to 10000)
5. The distribution of bootstrap statistics approximates the
   sampling distribution
```

**Intervallo di confidenza bootstrap (metodo dei percentili):**

```
Sort the B bootstrap statistics
95% CI = [2.5th percentile, 97.5th percentile]
```

**Perché il bootstrap conta per il ML:**

```
- Test set accuracy is a point estimate. Bootstrap gives you
  confidence intervals.
- You cannot assume metric distributions are normal (especially
  for AUC, F1, precision at k).
- Bootstrap works for ANY statistic: median, ratio of two means,
  difference in AUC between two models.
- No closed-form formula needed.
```

**Bootstrap per il confronto tra modelli:**

```
1. You have predictions from Model A and Model B on the same test set
2. For each bootstrap iteration:
   a. Resample test indices with replacement
   b. Compute metric_A and metric_B on the resampled set
   c. Store diff = metric_B - metric_A
3. 95% CI for the difference:
   [2.5th percentile of diffs, 97.5th percentile of diffs]
4. If the CI does not contain 0, the difference is significant
```

È più robusto del t-test per dati appaiati perché non fa assunzioni sulla distribuzione.

### Test parametrici e non parametrici

I **test parametrici** assumono una distribuzione specifica (di solito normale):

```
t-test:         assumes normally distributed data (or large n by CLT)
ANOVA:          assumes normality and equal variances
Pearson r:      assumes bivariate normality
```

I **test non parametrici** non fanno assunzioni sulla distribuzione:

```
Mann-Whitney U:     compares two groups (replaces independent t-test)
Wilcoxon signed-rank: compares paired data (replaces paired t-test)
Spearman rho:       correlation on ranks (replaces Pearson)
Kruskal-Wallis:     compares multiple groups (replaces ANOVA)
```

**Quando usare i non parametrici:**

```
- Small sample size (n < 30) and data is clearly non-normal
- Ordinal data (ratings, rankings)
- Heavy outliers you cannot remove
- Skewed distributions
```

**Quando usare i parametrici:**

```
- Large sample size (CLT makes the test statistic approximately normal)
- Data is roughly symmetric without extreme outliers
- More statistical power (better at detecting real differences)
```

Negli esperimenti di ML di solito hai un $n$ piccolo (5 o 10 fold di cross-validation), quindi test non parametrici come il Wilcoxon signed-rank sono spesso più appropriati dei t-test.

### Teorema del limite centrale: implicazioni pratiche

Il teorema del limite centrale (CLT) dice che la distribuzione delle medie campionarie si avvicina a una distribuzione normale al crescere di $n$, indipendentemente dalla distribuzione della popolazione sottostante.

```
If X_1, X_2, ..., X_n are iid with mean mu and variance sigma^2:

    X_bar ~ Normal(mu, sigma^2 / n)    as n -> infinity

Works for n >= 30 in most cases.
For highly skewed distributions, you might need n >= 100.
```

**Perché conta per il ML:**

```
1. Justifies confidence intervals and t-tests on aggregated metrics
2. Explains why averaging over cross-validation folds gives stable
   estimates even when individual folds vary wildly
3. Mini-batch gradient descent works because the average gradient
   over a batch approximates the true gradient (CLT in action)
4. Ensemble methods: averaging predictions from many models gives
   more stable output than any single model
```

**Cosa il CLT NON fa:**

```
- Does NOT make your data normal. It makes the MEAN of samples normal.
- Does NOT work for heavy-tailed distributions with infinite variance
  (Cauchy distribution).
- Does NOT apply to dependent data (time series without correction).
```

### Errori statistici comuni nei paper di ML

1. **Testare sul training set.** Garantisce l'overfitting. Tieni sempre da parte dati che il modello non vede mai durante l'addestramento.

2. **Nessun intervallo di confidenza.** Riportare un solo numero di accuratezza senza incertezza rende i risultati irriproducibili e non verificabili.

3. **Ignorare i confronti multipli.** Testare 50 configurazioni e riportare la migliore senza correzione gonfia i tassi di falsi positivi.

4. **Confondere significatività statistica e pratica.** Un p-value di 0.001 su un miglioramento dell'accuratezza dello 0.01% non ha significato.

5. **Usare l'accuratezza su dati sbilanciati.** Il 99% di accuratezza su un dataset con il 99% di classe negativa significa che il modello non ha imparato nulla. Usa precision, recall, F1 o AUC.

6. **Scegliere le metriche a proprio comodo.** Riportare solo la metrica in cui vince il tuo modello. Una valutazione onesta riporta tutte le metriche rilevanti.

7. **Far trapelare informazioni tra gli split di train e test.** Normalizzare prima di dividere, o usare dati futuri per prevedere il passato.

8. **Test set piccoli senza stime della varianza.** Valutare su 100 campioni e dichiarare un miglioramento del 2% è rumore, non segnale.

9. **Assumere indipendenza quando i dati non sono indipendenti.** Immagini mediche dello stesso paziente, più frasi dello stesso documento. Le osservazioni all'interno di un gruppo sono correlate.

10. **P-hacking.** Provare test, sottoinsiemi o criteri di esclusione diversi finché non ottieni $p < 0.05$. Il risultato è un artefatto della ricerca.

## Costruirlo

Implementerai:

1. **Statistiche descrittive da zero** (media, mediana, moda, deviazione standard, percentili, IQR)
2. **Funzioni di correlazione** (Pearson e Spearman, con la matrice di covarianza)
3. **Test di ipotesi** (t-test a un campione, t-test a due campioni, test del chi-quadro)
4. **Intervalli di confidenza bootstrap** (per qualsiasi statistica, senza assunzioni)
5. **Simulatore di A/B test** (genera dati, testa, controlla gli errori di tipo I e di tipo II)
6. **Demo di significatività statistica contro pratica** (mostra che un $n$ grande rende tutto "significativo")

Tutto da zero, usando solo `math` e `random`. Niente numpy, niente scipy.

```figure
f3-bootstrap-resample
```

## Termini chiave

| Termine | Definizione |
|---|---|
| Media | Somma dei valori divisa per il numero. Sensibile agli outlier. |
| Mediana | Valore centrale dei dati ordinati. Robusta agli outlier. |
| Deviazione standard | Radice quadrata della varianza. Misura la dispersione nelle unità originali. |
| Percentile | Valore sotto il quale cade una data percentuale dei dati. |
| IQR | Intervallo interquartile. Q3 meno Q1. L'ampiezza del 50% centrale. |
| Correlazione di Pearson | Misura l'associazione lineare tra due variabili. Intervallo $[-1, 1]$. |
| Correlazione di Spearman | Misura l'associazione monotòna usando i ranghi. |
| Matrice di covarianza | Matrice delle covarianze a coppie tra tutte le feature. |
| Ipotesi nulla | Assunzione di default di assenza di effetto o di differenza. |
| p-value | Probabilità di osservare dati estremi quanto questi, data l'ipotesi nulla vera. |
| Intervallo di confidenza | Intervallo di valori plausibili per un parametro a un dato livello di confidenza. |
| t-test | Verifica se le medie differiscono in modo significativo. Usa la distribuzione t. |
| Test del chi-quadro | Verifica se le frequenze osservate differiscono da quelle attese. |
| Effect size | Entità di una differenza, indipendente dalla dimensione del campione. Il d di Cohen è comune. |
| Correzione di Bonferroni | Divide la soglia di significatività per il numero di test per controllare i falsi positivi. |
| Bootstrap | Ricampionamento con reinserimento per stimare le distribuzioni campionarie. |
| Errore di tipo I | Falso positivo. Rifiutare H0 quando è vera. |
| Errore di tipo II | Falso negativo. Non rifiutare H0 quando è falsa. |
| Potenza statistica | Probabilità di rifiutare correttamente una H0 falsa. Potenza = 1 meno il tasso di errore di tipo II. |
| Teorema del limite centrale | Le medie campionarie convergono a una distribuzione normale al crescere della dimensione del campione. |
| Test parametrico | Assume una distribuzione specifica per i dati (di solito normale). |
| Test non parametrico | Non fa assunzioni sulla distribuzione. Lavora su ranghi o segni. |
