# Perplexity e calibrazione

> Se il tuo modello dice di essere sicuro al 90 percento su mille risposte e ne azzecca seicento, non è ben calibrato. La calibrazione è metà di una valutazione affidabile. L'altra metà è la perplexity, che ti dice se il modello ritiene plausibile il testo di held-out.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 Track B foundations, lessons 70 and 71
**Time:** ~90 min

## Obiettivi di apprendimento

- Calcolare la perplexity a livello di token su un corpus di held-out a partire dalle log-probabilità negative dei token fornite dall'adapter del modello.
- Calcolare l'errore di calibrazione atteso (ECE) di un classificatore o di una valutazione a scelta multipla a partire dalle probabilità predette suddivise in bin.
- Calcolare il Brier score (errore quadratico medio rispetto all'indicatore di correttezza) e spiegare quando fa ciò che l'ECE non fa.
- Costruire i dati del reliability diagram necessari per tracciare una curva confidenza-contro-accuratezza.
- Collegare tutti e tre all'harness di valutazione, così che il runner possa allegare i numeri `perplexity`, `ece` e `brier` al report di un modello.

```figure
cd-reliability-diagram
```

## Cosa ti dice la perplexity

La perplexity è l'esponenziale della log-verosimiglianza negativa media per token. Più bassa è, meglio è. Una perplexity di uno significa che il modello assegna probabilità uno a ogni token reale. Una perplexity pari alla dimensione del vocabolario significa che il modello è uniforme e non ha imparato nulla. I numeri reali stanno nel mezzo: un solido modello base del 2026 su WikiText-103 si colloca intorno a otto-dodici. Uno scadente sullo stesso testo sta a cinquanta e oltre.

L'harness non calcola da solo le log-probabilità. Arrivano dall'adapter del modello. L'harness aggrega: prende una lista di log-probabilità per token, una lista di conteggi di token per sequenza e restituisce la perplexity del corpus.

```python
def perplexity(neg_log_probs, token_counts):
    total_nll = sum(neg_log_probs)
    total_tokens = sum(token_counts)
    return math.exp(total_nll / total_tokens)
```

L'implementazione gestisce i casi limite a zero token e verifica che le log-probabilità negative siano non negative. Un errore comune è dimenticare la negazione: un adapter che restituisce `log p` invece di `-log p` produce una perplexity inferiore a uno, cosa impossibile. La funzione lo intercetta come violazione del contratto.

## Cosa misura l'ECE

L'errore di calibrazione atteso raggruppa le predizioni per confidenza in un numero fisso di bin, poi misura lo scarto medio tra confidenza e accuratezza nei vari bin, pesato per la dimensione del bin.

```mermaid
flowchart TD
    A[N predictions with confidence p and correctness y] --> B[bin by p into M bins]
    B --> C[for each bin compute avg confidence and avg accuracy]
    C --> D[gap = abs avg conf - avg acc]
    D --> E[weighted by bin size / N]
    E --> F[ECE = sum of weighted gaps]
```

La formulazione standard usa dieci bin di uguale ampiezza su `[0, 1]`. L'implementazione supporta qualsiasi intero positivo. Esponiamo un parametro `bins` così che il runner possa scegliere tra la convenzione di pubblicazione (10) e la convenzione di confronto (15).

L'ECE è distorto dal numero di bin e dalla dimensione del campione. Con dieci bin e cento predizioni non puoi distinguere un ECE di 0.02 dal rumore casuale. L'implementazione restituisce il numero di bin popolati insieme all'ECE, così che il runner possa rifiutarsi di riportare un singolo numero su campioni troppo pochi.

## Cosa fa il Brier score che l'ECE non fa

L'ECE si occupa solo dello scarto medio in ogni bin. Prende lo scarto assoluto per bin, quindi gli scarti di bin diversi non si compensano. All'interno di un bin invece possono compensarsi: se alcune predizioni di un bin sono troppo sicure e altre troppo caute, le medie del bin possono coincidere e il bin non aggiunge quasi nulla all'ECE, mentre ogni predizione è calibrata male. Il Brier score misura l'errore quadratico rispetto all'esito vero per ogni predizione, quindi penalizza direttamente la dispersione.

Per esiti binari, il Brier è `mean((p_i - y_i)^2)`. Si scompone in affidabilità, risoluzione e incertezza. Calcoliamo il punteggio e la scomposizione. Il runner riporta lo scalare ma registra la scomposizione per la dashboard.

```python
def brier(p, y):
    return float(np.mean((p - y) ** 2))
```

## Dati del reliability diagram

Un reliability diagram traccia la confidenza predetta contro l'accuratezza empirica in ogni bin. La diagonale è la calibrazione perfetta. La funzione restituisce tre array: confidenza media per bin, accuratezza media per bin e conteggio per bin. Il codice di plotting sta a valle; questa lezione si ferma alla forma dei dati.

```mermaid
flowchart LR
    A[predictions, confidences] --> B[bin edges 0 to 1]
    B --> C[per-bin mean confidence]
    B --> D[per-bin mean accuracy]
    B --> E[per-bin count]
    C --> R[reliability data triple]
    D --> R
    E --> R
```

La tupla restituita è ciò che serve a un livello chiamante per disegnare il grafico o calcolare una variante personalizzata dell'ECE (ECE adattivo, sweep ECE, ecc.). Restituiamo array numpy così il codice a valle non deve convertirli.

## Fonti di confidenza

L'harness non presuppone che la confidenza venga dalla softmax. Accetta qualsiasi numero in `[0, 1]` per predizione. Per i task a scelta multipla la confidenza naturale è `softmax over option log-likelihoods`. Per il testo libero la confidenza naturale è la probabilità auto-dichiarata del modello oppure l'esponenziale della log-verosimiglianza media. La valutazione si limita a consumare il numero. Da dove arrivi è compito dell'adapter.

## Casi limite

- Tutte le predizioni sbagliate: l'ECE è la confidenza media, il Brier è alto, la perplexity è quella che il modello pensa del testo.
- Tutte le predizioni corrette con confidenza alta: ECE vicino a zero, Brier vicino a zero.
- Predittore perfettamente incerto a p=0.5: ogni predizione cade in un solo bin, quindi l'ECE è `|0.5 - accuracy|`. Il Brier è esattamente 0.25, perché `(0.5 - y)^2 = 0.25` sia che `y` valga 0 sia che valga 1.
- Input vuoto: ECE, Brier e reliability restituiscono `0.0` (o array riempiti di zeri). La perplexity restituisce `NaN` nel caso a zero token. Nessuno di questi percorsi emette un warning; il runner ispeziona i valori e decide se riportare o saltare.

Questi casi sono incorporati nei test. Un modello reale su un benchmark reale non li incontrerà, ma un adapter con bug o un campione minuscolo sì, e il runner non deve andare in crash.

## Dispatch

La calibrazione non è una metrica per singolo task come l'F1. È un report per modello. Il runner accumula coppie `(confidence, correct)` su tutta la valutazione e calcola ECE, Brier e dati di reliability una sola volta. La perplexity si calcola su un corpus di testo di held-out, separato dal punteggio task per task.

L'interfaccia è:

```python
report = CalibrationReport.from_predictions(confidences, correct)
report.ece          # float
report.brier        # float
report.reliability  # tuple of three numpy arrays
report.populated_bins  # int
```

`PerplexityResult.from_token_nll(neg_log_probs, token_counts)` restituisce la perplexity e la log-verosimiglianza negativa media per token.

## Cosa non fa questa lezione

Non chiama un modello. Non implementa la softmax. Non stima la confidenza dai token di output; è compito dell'adapter. Non fa temperature scaling né Platt scaling; sono correzioni a posteriori che stanno in un'altra lezione. Lo scopo di questa lezione è rendere affidabili e riproducibili i tre numeri (perplexity, ECE, Brier).

## Come leggere il codice

`main.py` definisce `perplexity`, `expected_calibration_error`, `brier_score`, `reliability_diagram` e le dataclass `CalibrationReport` / `PerplexityResult`. La demo gira su predizioni sintetiche di cui si conosce la verità: un modello ben calibrato, uno troppo sicuro e uno troppo cauto. I test in `code/tests/test_calibration.py` fissano ogni caso limite più i valori di riferimento per i predittori sintetici.

Leggi `main.py` dall'alto in basso. L'ordine delle funzioni va dallo scalare al vettore al report. Ogni funzione ha una breve docstring con la matematica e il contratto.

## Per andare oltre

La calibrazione è l'asse più ignorato nelle valutazioni pubblicate. La maggior parte delle leaderboard riporta un solo numero di accuratezza e finisce lì. Un modello che vince in accuratezza e perde sul Brier è un deploy in produzione peggiore di un modello che ottiene qualche punto in meno di accuratezza ma riporta in modo affidabile la propria incertezza. Una volta che hai l'impianto di calibrazione, aggiungi il temperature scaling su una porzione di validazione di held-out, ricalcola l'ECE e guarda lo scarto ridursi. È una lezione a parte, ma le fondamenta stanno qui.
