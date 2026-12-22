# Valutatore dei risultati

> Il runner ha prodotto dei numeri. Il valutatore decide se quei numeri sono un miglioramento, una regressione o rumore. Costruisci il percorso del verdetto che trasforma le metriche in una conclusione di una riga.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 Track A lessons 20-29
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Confrontare una run candidata con una baseline usando un miglioramento sensibile alla direzione e una soglia fissa.
- Eseguire da zero un t test appaiato sulle metriche per seed e leggere il p value risultante.
- Normalizzare le metriche a scala logaritmica, così un report a valle può combinarle con metriche lineari.
- Emettere un verdetto per ipotesi che l'orchestratore possa allegare alla coda della lezione cinquanta.
- Mantenere puro ogni passo, così gli stessi input producono sempre lo stesso verdetto.

## Perché un test appaiato

Un singolo numero del runner non dice se la modifica è reale. La stessa configurazione con un seed diverso dà una perplexity diversa. La modifica potrebbe essere rumore. Il confronto giusto è appaiato: gli stessi seed con gli stessi dati, eseguiti una volta con il candidato e una volta con la baseline. Ogni seed contribuisce con una differenza. La media di quelle differenze è l'effetto. L'errore standard di quelle differenze è la soglia del rumore.

La lezione implementa il test da zero. Non c'è `scipy.stats`. La matematica è abbastanza piccola da leggerla in una schermata.

```text
diffs    = [a_i - b_i for i in seeds]
mean     = sum(diffs) / n
variance = sum((d - mean) ** 2 for d in diffs) / (n - 1)
t_stat   = mean / sqrt(variance / n)
df       = n - 1
p_value  = two_sided_p(t_stat, df)
```

Il p value a due code usa una funzione beta incompleta regolarizzata. La lezione include una piccola implementazione che usa la frazione continua di Lentz. Il tutto sono sessanta righe di matematica stdlib.

## Miglioramento sensibile alla direzione

Alcune metriche migliorano quando salgono (accuratezza, throughput). Altre migliorano quando scendono (loss, perplexity, tempo reale). Il valutatore porta un campo `direction` su ogni metrica.

```text
if direction == "higher_is_better":
    improvement = (candidate - baseline) / abs(baseline)
elif direction == "lower_is_better":
    improvement = (baseline - candidate) / abs(baseline)
```

Il miglioramento ha segno. Un miglioramento negativo su una metrica higher is better significa che il candidato è peggiore. Il percorso del verdetto legge segno e grandezza insieme.

Una soglia fissa (`improvement_threshold=0.02`, due percento) decide se la variazione è abbastanza grande da essere dichiarata. Sotto di essa il verdetto è "noise" a prescindere dal p value; al ciclo non interessano le variazioni che l'utente non potrebbe misurare.

```figure
cg-paired-verdict
```

## Architettura

```mermaid
flowchart TD
    A[ExperimentResult candidate] --> N[normalise metrics]
    B[ExperimentResult baseline] --> N
    N --> I[direction aware improvement]
    N --> T[paired t test]
    I --> V[verdict path]
    T --> V
    V --> O[Verdict record]
    O --> Q[attach to hypothesis queue]
```

Il valutatore esegue tre calcoli indipendenti e li unisce nel percorso del verdetto. Ogni calcolo è una funzione pura senza stato condiviso.

## Normalizzazione logaritmica

La perplexity è esponenziale nella loss. Un calo di 0.1 nella loss è un calo molto più grande nella perplexity. Confrontare direttamente la perplexity tra due configurazioni va bene, ma combinarla con metriche lineari in un singolo report richiede normalizzazione.

La lezione normalizza ogni metrica il cui campo `scale` è `"log"` prendendo il logaritmo naturale prima di calcolare il miglioramento. La soglia viene poi applicata nello spazio logaritmico. Un calo di perplexity da 32 a 28 diventa `log(32) = 3.466` contro `log(28) = 3.332`. Il miglioramento relativo su una metrica lower is better è `(3.466 - 3.332) / 3.466 = 0.039`, che supera la soglia del due percento.

```text
if scale == "log":
    a = log(candidate)
    b = log(baseline)
else:
    a = candidate
    b = baseline
```

Le metriche con `scale="linear"` (il default) saltano la trasformazione. Lo stesso percorso di codice gestisce entrambe.

## Test appaiato per seed

Il runner della lezione cinquantadue emette un blob finale di metriche per run. Per il test appaiato il valutatore ha bisogno di un blob per seed per il candidato e di uno per seed per la baseline. L'orchestratore esegue lo stesso esperimento con entrambe le configurazioni su una lista di seed e consegna al valutatore due liste di record `ExperimentResult`.

Il valutatore le appaia per seed (il seed vive in `result.metrics["seed"]`) e percorre la metrica richiesta. Se i seed non corrispondono tra le due liste, il valutatore solleva un `PairingError`. L'orchestratore dovrebbe rieseguire.

## La forma di Verdict

```text
Verdict
  hypothesis_id          : int
  metric                 : str
  direction              : "higher_is_better" | "lower_is_better"
  scale                  : "linear" | "log"
  candidate_mean         : float
  baseline_mean          : float
  improvement            : float       (signed, fraction; see direction rules)
  p_value                : float | None  (None if n < 2)
  significance_threshold : float
  improvement_threshold  : float
  verdict                : "improved" | "regressed" | "noise" | "failed"
  rationale              : str
```

Il percorso del verdetto è una piccola tabella decisionale:

```text
1. If any candidate result has terminal != "ok": verdict = "failed"
2. else if |improvement| < improvement_threshold:  verdict = "noise"
3. else if p_value is None or p_value > significance: verdict = "noise"
4. else if improvement > 0:                          verdict = "improved"
5. else:                                             verdict = "regressed"
```

La rationale è una frase di una riga leggibile da una persona che l'orchestratore può registrare contro l'id dell'ipotesi.

## Come leggere il codice

`code/main.py` definisce `MetricSpec`, `Verdict`, `Evaluator`, gli helper per la statistica t e la beta incompleta e una demo deterministica. Il t test è implementato in pura matematica stdlib; numpy serve solo per leggere la lista delle metriche e calcolare medie e varianze.

`code/tests/test_evaluator.py` copre il percorso improved, il percorso regressed, il percorso noise (piccolo miglioramento), il percorso noise (n basso), il percorso failed per terminal, il percorso con normalizzazione logaritmica, il t test rispetto a un valore di riferimento noto e l'errore di appaiamento.

## Dove si colloca

La lezione cinquanta ha prodotto la coda delle ipotesi. La lezione cinquantuno ha scartato tutto ciò che la letteratura aveva già risolto. La lezione cinquantadue ha eseguito l'esperimento con le configurazioni candidata e baseline su più seed. La lezione cinquantatré legge quelle run e scrive il verdetto. L'orchestratore cuce insieme i quattro pezzi:

```text
for hypothesis in queue:
    literature = retrieval.search(hypothesis.text)
    if literature_settles(hypothesis, literature):
        attach(hypothesis, verdict="settled")
        continue
    candidates = runner.run_all(specs_for(hypothesis))
    baselines  = runner.run_all(baseline_specs_for(hypothesis))
    metric_spec = MetricSpec("perplexity", direction=LOWER, scale=LOG)
    verdict = evaluator.evaluate(hypothesis.id, metric_spec, candidates, baselines)
    attach(hypothesis, verdict)
```

Quell'orchestratore non è in questa lezione; le quattro lezioni si compongono in esso senza altra colla oltre ai dataclass che ognuna definisce.
