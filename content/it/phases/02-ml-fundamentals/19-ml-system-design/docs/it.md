# ML System Design: dal problema al modello in produzione

> Un modello è una parte di un sistema. Il design decide che cosa predice il modello, chi agisce sulla previsione, quanto costa e che cosa succede quando fallisce.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 2, Lessons 09 (Model Evaluation) and 13 (ML Pipelines)
**Time:** ~110 minutes

## Obiettivi di apprendimento

- Inquadrare un problema di business come task di ML, con una previsione, una decisione che la usa e un motivo per cui le regole non bastano
- Separare le metriche offline, online, di business e di guardrail, e confrontare ogni modello con baseline banali ed euristiche
- Stimare dai numeri di traffico il costo giornaliero, la latenza e l'obsolescenza (staleness) dell'inferenza batch e online
- Scegliere un pattern di rollout (shadow, canary, A/B test) e un default sicuro per ogni modalità di guasto
- Individuare i feedback loop in cui il modello cambia i dati che addestrano la sua versione successiva
- Scrivere un documento di design ML e valutarlo con una checklist fissa

## Il problema

Un'azienda di abbonamenti chiede "un modello di churn". Una data scientist addestra un classificatore gradient boosting e riporta un AUC di 0.91. Tre mesi dopo, nessuno lo usa.

I motivi non hanno nulla a che fare con l'algoritmo. Nessuno aveva deciso quale azione fa partire un punteggio. I punteggi arrivano una volta a settimana, ma il team di retention chiama i clienti ogni giorno. L'etichetta veniva da una tabella di cancellazioni che memorizzava anche il motivo della cancellazione, quindi una feature conteneva la risposta. Nessuno aveva confrontato il modello con la regola che il team di supporto già usava: chiamare chiunque sia inattivo da due settimane.

Ognuno di questi errori è avvenuto prima che iniziasse l'addestramento. Sono errori di design, e un documento di design di una pagina pone una domanda su ciascuno. Questa lezione insegna le decisioni di quel documento. Costruisci un toolkit che calcola il costo del serving batch e online, confronta un modello con le sue baseline e valuta un documento di design con una checklist.

## Il concetto

### Da un obiettivo di business a un task di ML

Un obiettivo di business non è un task di ML. Lo trasformi in uno con quattro domande:

1. Che cosa predice esattamente il modello, e per quale entità (utente, pagamento, negozio, articolo)?
2. Quale decisione usa la previsione, e chi o che cosa prende quella decisione?
3. Quando serve la previsione, e quali dati esistono in quel momento?
4. Come saprai che la decisione è migliorata?

| Obiettivo di business | Previsione | Decisione che la usa | Task di ML |
|---|---|---|---|
| Ridurre il churn | Probabilità che un utente cancelli nei prossimi 30 giorni | Inviare un'offerta di retention al 5 percento più a rischio ogni notte | Classificazione binaria |
| Ridurre le perdite da frode | Probabilità che un pagamento sia una frode | Approvare, rivedere o bloccare entro 100 ms | Classificazione binaria |
| Tenere gli scaffali riforniti | Unità vendute per negozio al giorno la prossima settimana | Quantità d'ordine per ogni negozio | Forecasting |
| Mostrare articoli rilevanti | Punteggio di rilevanza per una coppia (utente, articolo) | Ordine degli articoli nel feed | Ranking |

La seconda colonna richiede la massima attenzione. "Prevedi il churn" lascia aperti orizzonte, entità e azione. "Prevedi se questo utente cancella nei prossimi 30 giorni, così che il job di stanotte possa scegliere chi riceve un'offerta" fissa tutti e tre.

### Quando non usare il ML

La regola n. 1 delle Rules of Machine Learning di Google dice di non avere paura di lanciare un prodotto senza machine learning. Il machine learning ha bisogno di dati, e un'euristica semplice spesso ti porta già a metà strada. Non usare il ML in questi casi:

- Una regola breve raggiunge l'obiettivo e resta corretta. Una regola costa meno da eseguire, testare e spiegare.
- Non hai etichette e non hai un modo pratico per raccoglierle.
- Nessuno agisce sulla previsione, quindi una previsione migliore non cambia nulla.
- I dati che esistono al momento della previsione non contengono il segnale.
- Un solo errore è inaccettabile e nessuna persona può controllare l'output.
- Costruire e far girare il sistema costa più di quanto valgano le decisioni migliori.

Quando una regola diventa lunga e fragile, il ML inizia a ripagare. La regola n. 3 della stessa guida preferisce il ML a un'euristica complessa, perché un modello appreso è più facile da aggiornare e mantenere.

### Tre livelli di metriche

Misuri un sistema di ML su tre livelli, più un insieme di limiti:

| Livello | Quando puoi misurarlo | Esempio di churn |
|---|---|---|
| Metrica offline | Prima del lancio, su dati passati tenuti da parte | F1 alla soglia dell'offerta, precision nel 5 percento più alto |
| Metrica online | Durante il lancio, sul traffico reale | Tasso di accettazione dell'offerta, quota di utenti valutati, distribuzione dei punteggi |
| Metrica di business | Settimane dopo il lancio, con un esperimento | Tasso di churn a 30 giorni nel gruppo trattato rispetto a un gruppo di controllo |
| Metrica di guardrail | Sempre | Costo dell'offerta per utente trattenuto, tasso di disiscrizione, latenza p99 |

```mermaid
flowchart LR
    A[Offline metric<br/>held-out data] --> B[Online metric<br/>live traffic]
    B --> C[Business metric<br/>experiment result]
    G[Guardrails<br/>must not get worse] -.-> B
    G -.-> C
```

I livelli spesso non concordano. Una metrica offline valuta dati passati, e il passato non conteneva il tuo modello. Una metrica online dipende da come le persone reagiscono alla decisione. Una metrica di business si muove lentamente e porta il rumore di tutto il resto dell'azienda.

Scegli la metrica offline che corrisponde alla decisione. Se il job contatta il 5 percento più alto degli utenti, misura la precision nel 5 percento più alto. L'AUC fa la media su ogni soglia, comprese quelle che non userai mai. La regola n. 2 della stessa guida dice di progettare e implementare le metriche per prime, prima di decidere che cosa farà il sistema di ML.

### Baseline

Il valore di una metrica da solo non significa nulla. Un F1 di 0.56 è buono se la migliore alternativa arriva a 0.30 ed è scarso se una regola arriva a 0.60. Confronta ogni modello con tre tipi di baseline:

- **Baseline banale.** Predici sempre la classe maggioritaria, oppure predici sempre la media del training. Abbiamo usato questo controllo nella lezione sulla valutazione dei modelli.
- **Baseline euristica.** Una regola dalla conoscenza del dominio, oppure una soglia su una sola feature calibrata sui dati di addestramento.
- **Sistema attuale.** Qualunque cosa prenda la decisione oggi, anche se è una persona con un foglio di calcolo.

Il lift è il punteggio del modello meno il punteggio della baseline più forte. Fissa un lift minimo prima di guardare i risultati, e rendilo abbastanza grande da giustificare il sistema aggiuntivo. La baseline banale di solito è debole. Quella euristica è difficile da battere.

### Requisiti di dati ed etichette

Rispondi a queste domande prima di addestrare:

- **Origine dell'etichetta.** Quale tabella o evento definisce l'etichetta, e chi ne è responsabile?
- **Ritardo dell'etichetta.** Quanto tempo dopo la previsione arriva l'esito reale? I chargeback per frode possono arrivare settimane dopo il pagamento. Le etichette di churn arrivano alla fine dell'orizzonte di 30 giorni.
- **Qualità dell'etichetta.** Chi assegna l'etichetta, e quanto spesso sbaglia?
- **Disponibilità al momento della previsione.** Ogni feature esiste nel momento della previsione? Una feature che il sistema scrive dopo l'esito fa trapelare l'etichetta nell'addestramento (leakage).
- **Volume per classe.** Quanti esempi positivi esistono? Duecento positivi ti limitano a modelli semplici.
- **Split temporale.** Tieni da parte il periodo più recente. Nella lezione sulle serie temporali abbiamo diviso i dati per tempo per lo stesso motivo.

### Budget di latenza, throughput e costo

Tre numeri delimitano ogni design di serving:

- **Budget di latenza.** La latenza p99 è il tempo entro cui rientrano 99 richieste su 100. Un controllo di pagamento può richiedere 50 ms. Un report notturno può richiedere ore.
- **Throughput di picco.** Dimensiona il sistema per il minuto più trafficato, non per la media giornaliera. Il QPS di picco è spesso diverse volte la media.
- **Budget di costo.** Esprimilo in dollari al giorno o in dollari per 1000 previsioni, così da poter confrontare i design.

La legge di Little collega i primi due. Il numero di richieste in corso è uguale al throughput per la latenza. A 400 richieste al secondo e 50 ms ciascuna, in ogni momento sono in corso 20 richieste.

### Inferenza batch contro inferenza online

Ci sono due modi fondamentali per servire le previsioni:

- **Inferenza batch.** Un job pianificato valuta ogni entità e scrive i punteggi in una tabella o in un key-value store. L'applicazione legge il punteggio memorizzato al momento della richiesta.
- **Inferenza online.** L'applicazione invia le feature a un servizio del modello al momento della richiesta e aspetta il punteggio.

| Proprietà | Batch | Online |
|---|---|---|
| Freschezza | Vecchia quanto l'ultima esecuzione, più il tempo di esecuzione | Usa i dati della richiesta |
| Latenza della richiesta | Una lettura key-value, pochi ms | Recupero delle feature più tempo del modello |
| Fattore di costo | Numero di entità per esecuzioni al giorno | Repliche dimensionate sul QPS di picco |
| Nuove entità | Nessun punteggio fino alla prossima esecuzione | Valutate alla prima richiesta |
| Quando si rompe | I vecchi punteggi restano leggibili | Le richieste falliscono o vanno in timeout |

Il toolkit di questa lezione calcola il costo di entrambi. Il costo batch cresce con il numero di entità e con il numero di esecuzioni al giorno. Un limite di staleness più breve significa più esecuzioni. Il costo online cresce con il traffico di picco, perché paghi le repliche inattive tra un picco e l'altro. Un job batch che dura un'ora non può rispettare un limite di staleness inferiore a un'ora a nessun prezzo.

Un design ibrido è comune. Un job batch notturno valuta gli utenti noti, e un percorso online valuta i nuovi utenti e le richieste che richiedono dati freschi.

### Pattern di deployment

Un nuovo modello raggiunge gli utenti per fasi:

1. **Shadow.** Il nuovo modello riceve una copia del traffico reale. Il sistema registra le sue previsioni e non le usa mai. Confronti latenza, tasso di errore e distribuzione delle previsioni con il modello attuale.
2. **Canary.** Il nuovo modello prende decisioni reali per una piccola quota di traffico, spesso dall'1 al 5 percento. Allarghi la quota a gradini e fai rollback quando un guardrail si rompe.
3. **A/B test.** Una suddivisione casuale degli utenti vede ciascun modello. Misuri la metrica di business con un test statistico, e servono abbastanza traffico e abbastanza tempo per vedere la differenza.

Ogni fase richiede un rollback che richieda pochi minuti. Tieni distribuita la vecchia versione del modello e sposta il traffico con la configurazione. La fase sul serving degli LLM tratta gli stessi tre pattern per i modelli linguistici nella [lezione su shadow e canary](../../../17-infrastructure-and-production/20-shadow-canary-progressive/docs/en.md) e nella [lezione sull'A/B testing](../../../17-infrastructure-and-production/21-ab-testing-llm-features/docs/en.md).

### Feedback loop

Esiste un feedback loop quando le decisioni del modello cambiano i dati che addestrano la sua versione successiva. Sculley et al. elencano i feedback loop diretti e nascosti tra le principali fonti di debito tecnico nei sistemi di ML. Tre casi comuni:

- **Gli interventi nascondono l'etichetta.** Un modello di churn invia offerte, e le offerte trattengono alcuni utenti. Il mese dopo, gli utenti ad alto rischio sembrano fedeli, e il modello riaddestrato impara che le loro feature non predicono il churn.
- **Le azioni bloccate non hanno esito.** Un modello antifrode blocca un pagamento, quindi quel pagamento non riceve mai un'etichetta di chargeback. I modelli riaddestrati vedono meno esempi di frode dalla regione bloccata.
- **L'esposizione limita il feedback.** Un modello di ranking mostra i suoi articoli migliori, quindi solo quegli articoli raccolgono clic.

Le soluzioni condividono un'idea: conserva alcuni dati che il modello non ha influenzato. Tieni da parte un piccolo gruppo casuale che non riceve mai l'intervento. Dai a una piccola quota di traffico una decisione casuale. Registra il punteggio e la decisione con ogni esempio, così che l'addestramento successivo possa distinguere i dati influenzati da quelli puliti.

### Modalità di guasto e default sicuri

Ogni parte del sistema prima o poi si guasta. Decidi l'azione di default per ogni guasto nel design, non durante l'incidente:

| Guasto | Risultato senza un piano | Default sicuro |
|---|---|---|
| Il servizio del modello va in timeout | La richiesta fallisce | Usa la baseline euristica |
| Il job batch notturno fallisce | I punteggi mancano o invecchiano | Servi gli ultimi punteggi validi per un tempo fisso, poi la regola |
| Una feature manca o è fuori intervallo | Il modello valuta un input errato | Usa il valore di default documentato e registra l'evento |
| Nuova entità senza storico | Non esiste alcun punteggio | Usa la regola o la media della popolazione |
| La distribuzione dei punteggi si sposta all'improvviso | Decisioni sbagliate su larga scala | Metti in pausa le azioni automatiche e avvisa una persona |

La baseline euristica della tua sezione sulle metriche è anche il default per la maggior parte dei guasti, quindi costruiscila per prima.

### Il documento di design

Il documento di design registra in un unico posto tutte le decisioni sopra, prima che inizi l'addestramento. Il checker di questa lezione valuta una sua versione JSON. Sei voci bloccano una revisione, perché ciascuna rende il sistema non sicuro o inutile:

| Sezione | Domanda a cui risponde | Bloccante |
|---|---|---|
| Problema | Che cosa si predice, quale decisione la usa e perché le regole non bastano? | La decisione |
| Metriche | Quali metriche offline, online, di business e di guardrail si applicano? | La metrica di business |
| Baseline | Quali baseline banali, euristiche e del sistema attuale si applicano? | Una baseline euristica o attuale |
| Dati | Da dove vengono le etichette, con quale ritardo, e ogni feature esiste al momento della previsione? | Nessun leakage |
| Budget e serving | Quali limiti di latenza, QPS di picco, costo e staleness si applicano, e quale modalità di serving li rispetta? | No |
| Rollout | Quali fasi shadow, canary e A/B si applicano, e come si fa il rollback? | Shadow o canary, più rollback |
| Feedback loop | Come può il modello cambiare i propri dati futuri, e che cosa conserva i dati puliti? | No |
| Modalità di guasto | Qual è l'azione di default per ogni guasto? | Un default per ogni guasto |
| Monitoraggio | Che cosa osservi dopo il lancio? | No |

```figure
mlprod-serving-cost
```

## Costruiscilo

Il codice in `code/main.py` usa solo la libreria standard. Ha tre strumenti: un modello dei costi di serving, un comparatore di baseline e un checker del documento di design.

### Passo 1: descrivi il carico di lavoro e i prezzi

Un carico di lavoro (workload) contiene i numeri di traffico e i budget. Un modello dei costi contiene i prezzi. I prezzi sono numeri tondi per l'esercizio, non preventivi di fornitori.

```python
@dataclass(frozen=True)
class Workload:
    name: str
    entities: int
    requests_per_day: int
    peak_qps: float
    max_staleness_hours: float
    latency_budget_ms: float


@dataclass(frozen=True)
class CostModel:
    batch_dollars_per_million: float = 0.40
    batch_job_hours: float = 1.0
    lookup_dollars_per_million: float = 0.25
    lookup_latency_ms: float = 4.0
    replica_dollars_per_hour: float = 0.50
    replica_qps: float = 200.0
    min_replicas: int = 2
    online_latency_ms: float = 35.0
```

### Passo 2: calcola il costo del serving batch e online

Un job batch deve finire entro il limite di staleness. Il tempo tra un'esecuzione e l'altra è il limite meno il tempo del job. Ogni esecuzione valuta ogni entità, che qualcuno ne chieda il punteggio o no.

```python
def batch_plan(workload: Workload, costs: CostModel) -> ServingPlan:
    refresh_hours = workload.max_staleness_hours - costs.batch_job_hours
    if refresh_hours <= 0:
        return ServingPlan(
            "batch", False, math.inf, costs.lookup_latency_ms, math.inf, 0.0,
            "staleness limit is shorter than one batch job",
        )
    runs_per_day = 24.0 / refresh_hours
    predictions = workload.entities * runs_per_day
    dollars = (
        predictions / 1e6 * costs.batch_dollars_per_million
        + workload.requests_per_day / 1e6 * costs.lookup_dollars_per_million
    )
    ...
```

Il serving online paga abbastanza repliche per gestire il picco, con un minimo di due per la disponibilità:

```python
def online_plan(workload: Workload, costs: CostModel) -> ServingPlan:
    replicas = max(costs.min_replicas, math.ceil(workload.peak_qps / costs.replica_qps))
    dollars = replicas * costs.replica_dollars_per_hour * 24.0
    feasible = costs.online_latency_ms <= workload.latency_budget_ms
    ...
```

`choose_serving` mantiene i piani che rispettano i limiti di latenza e staleness e restituisce il più economico. Restituisce `None` quando nessun piano è adatto, e questo ti dice di cambiare i budget.

### Passo 3: confronta un modello con le sue baseline

Il comparatore valuta il modello e ogni baseline con la stessa metrica. Misura il lift rispetto alla baseline più forte, non alla più debole.

```python
def compare_to_baselines(
    y_true: list,
    model_pred: list,
    baselines: dict[str, list],
    metric,
    metric_name: str,
    higher_is_better: bool = True,
    min_lift: float = 0.02,
) -> BaselineReport:
    if not baselines:
        raise ValueError("a model needs at least one baseline")
    scores = {name: metric(y_true, pred) for name, pred in baselines.items()}
    pick = max if higher_is_better else min
    best_name = pick(scores, key=scores.get)
    model_score = metric(y_true, model_pred)
    lift = model_score - scores[best_name] if higher_is_better else scores[best_name] - model_score
    return BaselineReport(metric_name, {"model": model_score, **scores}, best_name, lift, min_lift)
```

La baseline euristica è una regola su una sola feature. `fit_rule` prova ogni valore della feature come soglia sui dati di addestramento e tiene la soglia con il miglior F1. La demo addestra una piccola regressione logistica su dati di churn sintetici e la confronta con tre baseline.

### Passo 4: valuta un documento di design

Ogni voce della checklist ha una chiave, un peso, un flag di bloccante, un messaggio e una funzione di controllo. Una voce bloccante ha peso 2.

```python
CheckItem("decision", 2, True, "name the action that uses each prediction", lambda d: _text(d, "problem.decision")),
CheckItem("baselines", 2, True, "add a heuristic or current-system baseline", check_baselines),
CheckItem("no_leakage", 2, True, "confirm every feature exists at prediction time",
          lambda d: get_path(d, "data.features_available_at_prediction_time") is True),
CheckItem("serving_fit", 1, False, "pick a serving mode that meets the staleness, latency, and cost budgets",
          check_serving_fit),
```

`check_serving_fit` riusa il modello dei costi. Legge dal documento i numeri del carico di lavoro e calcola il prezzo della modalità scelta. Il controllo fallisce quando quella modalità non rispetta il limite di staleness, il budget di latenza o il budget di costo giornaliero. Un documento che dice "batch" con un limite di staleness di tre minuti fallisce questo controllo. Il modello dei costi non ha un piano ibrido, quindi un documento che dice "hybrid" fallisce questo controllo finché non aggiungi quel piano nell'Esercizio 1.

`review_design_doc` somma i pesi delle voci superate e divide per il totale. Il verdetto è "ready for review" solo quando il punteggio raggiunge 0.85 e nessuna voce bloccante fallisce.

### Passo 5: eseguilo

```bash
python3 code/main.py
npx tsx code/main.ts
```

```console
nightly churn scores
  ok batch        $0.91/day      4 ms  1.0 runs per day over 2,000,000 entities
  ok online      $24.00/day     35 ms  2 replicas sized for 40 peak QPS
  choose: batch

feed ranking, 2-hour freshness
  ok batch       $48.50/day      4 ms  24.0 runs per day over 5,000,000 entities
  ok online      $24.00/day     35 ms  2 replicas sized for 120 peak QPS
  choose: online

=== Model versus baselines (churn, metric F1) ===
  model                    0.564
  days_idle > 12.8688      0.500
  random at base rate      0.232
  majority class           0.000
  model beats the strongest baseline (days_idle > 12.8688) by +0.064
```

La baseline maggioritaria ottiene 0 di F1, perché non predice mai il churn. La regola calibrata è il vero concorrente. Il modello la batte di 0.064, quindi si guadagna il suo posto. Con feature più deboli la regola può vincere, e allora la regola è il sistema giusto da mettere in produzione.

La revisione del documento di design stampa il documento debole con sei voci bloccanti e il documento completo con un punteggio di 1.00. Passa un percorso per rivedere il tuo documento:

```bash
python3 code/main.py my_design_doc.json
npx tsx code/main.ts my_design_doc.json
```

## Usalo

Ogni parte del toolkit corrisponde a strumenti che i team usano in produzione.

**Baseline.** scikit-learn offre le baseline banali come estimatori, così si inseriscono nella stessa pipeline del modello:

```python
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import f1_score

majority = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
base_rate = DummyClassifier(strategy="stratified", random_state=0).fit(X_train, y_train)
mean_value = DummyRegressor(strategy="mean").fit(X_train, y_reg_train)

print(f1_score(y_test, majority.predict(X_test)))
```

`most_frequent` corrisponde a `majority_baseline`, e `stratified` corrisponde a `base_rate_baseline`. scikit-learn non ha una baseline euristica, perché l'euristica viene dal tuo dominio.

**Serving batch.** Uno scheduler di workflow come Apache Airflow o Dagster esegue il job di scoring. Il job scrive i punteggi in una tabella del data warehouse o in un key-value store come Redis o DynamoDB.

**Serving online.** Server di modelli come KServe, BentoML, NVIDIA Triton e TorchServe espongono un modello dietro un endpoint HTTP o gRPC. Per i modelli piccoli funziona anche un semplice servizio web con un modello caricato.

**Rollout.** Strumenti Kubernetes come Argo Rollouts dividono il traffico per le release canary. Piattaforme di esperimenti come GrowthBook e Statsig assegnano gli utenti ai gruppi A/B e calcolano le statistiche.

**Revisione del design.** Breck et al. hanno pubblicato il ML Test Score, una rubrica di 28 test ed esigenze di monitoraggio per i sistemi di ML in produzione. Il nostro checker è più piccolo. Pone le domande di design che vengono prima di quei test.

## Mettilo in produzione

Questa lezione produce `outputs/skill-ml-design-review.md`. La skill rivede un documento di design ML sezione per sezione e indica per prime le lacune bloccanti. Verifica anche la scelta del serving con l'aritmetica dei costi batch e online di questa lezione.

## Esercizi

1. Aggiungi un piano ibrido a `choose_serving`. Valuta gli utenti noti in batch e i nuovi utenti online. Confronta il suo costo giornaliero.
2. Cambia i dati di churn finché il modello non batte più la regola. Riporta la più piccola variazione di coefficiente che elimina il lift.
3. Aggiungi alla checklist una voce `budgets.max_dollars_per_1k_predictions`. Scrivi un test che fallisce senza di essa.
4. Scrivi un documento di design JSON per un controllo antifrode sui pagamenti. Esegui il checker e correggi ogni voce bloccante.
5. Simula il feedback loop del churn. Rimuovi le etichette degli utenti che hanno ricevuto un'offerta, riaddestra e misura la variazione dell'F1.

## Termini chiave

| Termine | Cosa si dice | Cosa significa |
|------|----------------|----------------------|
| Task di ML | "Costruire un modello di churn" | Un target di previsione, un'entità, un orizzonte e la decisione che usa la previsione |
| Metrica offline | "Il punteggio del modello" | Una metrica calcolata su dati passati tenuti da parte prima del lancio |
| Metrica online | "I numeri dal vivo" | Una metrica misurata sul traffico reale mentre il modello gira |
| Metrica di business | "L'obiettivo" | Il risultato aziendale che la decisione deve cambiare, misurato con un esperimento |
| Metrica di guardrail | "Non fare danni" | Una metrica che non deve peggiorare quando il nuovo modello viene lanciato |
| Baseline | "Il modello stupido" | Un predittore banale, euristico o del sistema attuale che il modello deve battere di un margine stabilito |
| Inferenza batch | "Punteggi precalcolati" | Un job pianificato valuta ogni entità e memorizza i risultati per la consultazione |
| Inferenza online | "Modello in tempo reale" | Il modello valuta ogni richiesta quando arriva |
| Deployment shadow | "Dark launch" | Il nuovo modello valuta il traffico reale, e nessuno usa il suo output |
| Release canary | "Rollout lento" | Il nuovo modello decide per una quota piccola e crescente di traffico, con un rollback pronto |
| Feedback loop | "Il modello si addestra da solo" | Le decisioni del modello cambiano i dati che addestrano la sua versione successiva |

## Letture consigliate

- [Sculley et al., Hidden Technical Debt in Machine Learning Systems (NeurIPS 2015)](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html): feedback loop, entanglement e i costi di sistema attorno a un modello
- [Google, Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml): regole pratiche per il primo modello, le metriche e la coerenza tra training e serving
- [Breck et al., The ML Test Score (IEEE Big Data 2017)](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/): 28 test che misurano la prontezza per la produzione
- [Kohavi, Tang, and Xu, Trustworthy Online Controlled Experiments (Cambridge University Press, 2020)](https://experimentguide.com/): come eseguire A/B test che danno risposte corrette
- [Sato, Wider, and Windheuser, Continuous Delivery for Machine Learning (2019)](https://martinfowler.com/articles/cd4ml.html): dati, modelli e pipeline di deployment versionati
- [Google Cloud, MLOps: Continuous delivery and automation pipelines in machine learning](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning): tre livelli di maturità per l'automazione di addestramento e serving
