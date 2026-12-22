# Feature store e training-serving skew

> Una feature ha una sola definizione e due lettori. L'addestramento legge la sua storia così com'era al momento di ogni etichetta, il serving legge il valore più recente. Quando i due lettori non concordano, il modello riceve input su cui non è mai stato addestrato.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 2, Lessons 08 (Feature Engineering), 13 (ML Pipelines), 15 (Time Series), and 19 (ML System Design)
**Time:** ~100 minutes

## Obiettivi di apprendimento

- Descrivere l'offline store, l'online store, le entità, gli event timestamp e i TTL, e il compito di ciascuno
- Implementare un join point-in-time corretto e mostrare come un join ingenuo copi valori futuri nei dati di addestramento
- Nominare quattro cause di training-serving skew: due percorsi di codice, feature obsolete, default diversi e viaggi nel tempo
- Costruire un registro di feature in cui una sola definizione alimenta sia il percorso di addestramento sia quello di serving
- Eseguire il backfill di una nuova feature su date passate senza leggere dati successivi a ciascuna data
- Rilevare lo skew confrontando le feature di serving registrate nei log con il percorso di addestramento per la stessa entità e lo stesso istante

## Il problema

Un team costruisce un modello di churn. Ogni etichetta indica se un utente non ha fatto alcun acquisto nei 30 giorni successivi a un giorno di etichetta. Il team unisce le etichette alla tabella delle feature utente su `user_id` e addestra una regola su `days_since_last_purchase`. L'accuratezza offline è 0.948.

Sul traffico reale, il modello va peggio di una versione più vecchia e più semplice. La tabella delle feature conteneva il valore più recente per ogni utente, di settimane successivo ai giorni di etichetta. Un utente il cui ultimo acquisto era al giorno 115 mostrava 60 giorni di inattività nello snapshot del giorno 175, quindi la feature conteneva la risposta. Nel frattempo, un altro team aveva riscritto le feature di serving in un servizio diverso. La loro finestra di 30 giorni includeva un giorno in più, e il loro default per un nuovo utente era -1 invece di 365.

Entrambi i difetti hanno la stessa causa. Addestramento e serving calcolavano "la stessa feature" in due modi diversi. Questa lezione costruisce da zero i pezzi di un feature store. Scrivi un registro, un backfill, un join point-in-time, un online store con un TTL e un controllo dello skew. La demo riproduce entrambi i difetti con i numeri.

## Il concetto

### Due lettori della stessa feature

Addestramento e serving chiedono le feature in forme diverse:

| Proprietà | Addestramento (offline) | Serving (online) |
|---|---|---|
| Domanda | "Qual era il valore per ciascuna di 10 milioni di coppie (entità, istante)?" | "Qual è il valore per questa singola entità adesso?" |
| Tempo | Molti punti nel passato | Il presente |
| Volume | Milioni di righe per job | Una riga per richiesta |
| Latenza | Minuti vanno bene | Pochi millisecondi |
| Storage | Offline store: storia completa con timestamp, in file colonnari o in un data warehouse | Online store: il valore più recente per entità, in un database chiave-valore |

Un feature store mantiene popolati entrambi gli store a partire da un unico insieme di definizioni di feature. La materializzazione è il job che copia i valori più recenti dall'offline store all'online store.

```mermaid
flowchart LR
    R[Raw events] --> D[Feature definitions<br/>in the registry]
    D --> O[Offline store<br/>history with timestamps]
    O --> J[Point-in-time join<br/>with labels]
    J --> T[Training set]
    O --> M[Materialize]
    M --> N[Online store<br/>latest value per entity]
    N --> S[Serving request]
    S --> L[Logged features]
    L --> K[Skew check]
    J --> K
```

### Entità, timestamp e TTL

Quattro termini descrivono ogni riga di feature:

- **Entità.** La chiave che una feature descrive, come `user_id` o `card_id`.
- **Event timestamp.** L'istante in cui il valore è diventato vero. Un conteggio di acquisti "al giorno 14" ha come event timestamp il giorno 14.
- **Created timestamp.** L'istante in cui il sistema ha scritto la riga. Un backfill eseguito oggi scrive righe con event timestamp vecchi e un created timestamp nuovo.
- **TTL (time to live).** L'età massima di un valore. Un valore più vecchio del TTL conta come mancante, quindi il lettore usa il default.

Un gruppo di feature con la stessa entità, la stessa sorgente e lo stesso TTL viene spesso chiamato feature view.

### Join point-in-time corretti

Una riga di addestramento abbina un'etichetta ai valori delle feature che esistevano al momento dell'etichetta. Il join point-in-time fa questo per ogni etichetta:

1. Trova le righe di feature della stessa entità.
2. Tieni le righe il cui event timestamp è uguale o precedente al timestamp dell'etichetta.
3. Prendi la più recente di quelle righe.
4. Scartala se il timestamp dell'etichetta meno il suo event timestamp supera il TTL.

Ecco un utente, un'etichetta al giorno 16 e righe di feature settimanali:

| Giorno della riga di feature | `purchases_30d` | Join point-in-time | Join ingenuo su `user_id` |
|---|---|---|---|
| 7 | 4 | | |
| 14 | 3 | Selezionata | |
| 21 | 1 | Futura | |
| 28 | 0 | Futura | Selezionata |

L'etichetta chiede se l'utente compra qualcosa nei giorni da 17 a 46. La riga del giorno 28 conta già i giorni di inattività successivi al giorno dell'etichetta. Mostra 0 acquisti perché l'utente ha smesso di comprare, che è proprio l'evento che l'etichetta misura. Il join ingenuo copia la risposta nell'input.

Nella lezione sulle serie temporali abbiamo diviso i dati per tempo per lo stesso motivo. Un join point-in-time applica quella regola a ogni riga invece che a un unico punto di divisione.

### Cause del training-serving skew

Le Rules of Machine Learning di Google definiscono il training-serving skew come una differenza tra le prestazioni durante l'addestramento e quelle durante il serving. Ne indicano tre cause: una gestione diversa dei dati nelle due pipeline, un cambiamento nei dati tra addestramento e serving, e un ciclo di feedback. Nelle pipeline di feature ricorrono continuamente quattro cause concrete:

| Causa | Cosa succede | Esempio dalla demo |
|---|---|---|
| Due percorsi di codice | Addestramento e serving calcolano la feature con codice diverso | La finestra di serving include il giorno `now - 30`, quella di addestramento no |
| Feature obsolete | Il valore che legge il serving ha un'età diversa da quello usato in addestramento | L'addestramento legge snapshot settimanali, un nuovo servizio calcola valori freschi |
| Default diversi | I due percorsi riempiono un valore mancante in modo diverso | L'addestramento usa 365 per "nessun acquisto finora", il serving usa -1 |
| Viaggio nel tempo | L'addestramento legge un valore successivo al momento dell'etichetta | Il join ingenuo legge lo snapshot più recente per ogni etichetta |

La regola #32 della stessa guida dice di riusare il codice tra la pipeline di addestramento e quella di serving ogni volta che è possibile. Un feature store segue questa regola con una sola definizione che entrambi i percorsi chiamano.

### Un registro di feature

Il registro è il catalogo delle definizioni delle feature. Ogni voce contiene un nome, un'entità, una sorgente, una trasformazione, una finestra, un valore di default, un TTL, un proprietario, una versione e una descrizione.

Due regole lo rendono sicuro:

- Entrambi i percorsi leggono la definizione dal registro. Nessun servizio tiene una copia privata della trasformazione.
- Una modifica a una definizione crea una nuova versione. La vecchia versione resta, così i vecchi modelli conservano la feature su cui sono stati addestrati.

### Backfill

Una nuova feature non ha storia, ma l'addestramento ha bisogno del suo valore a ogni vecchio istante di etichetta. Un backfill esegue la definizione a ogni data passata e scrive una riga per entità e data. Ogni esecuzione legge solo gli eventi con timestamp uguale o precedente alla sua data.

I backfill costano una quantità di calcolo che cresce con il numero di entità moltiplicato per il numero di date. Introducono anche una perdita di informazione sottile. Un backfill eseguito oggi scrive righe con event timestamp vecchi, ma può leggere dati arrivati in ritardo o corretti in seguito. Un join point-in-time rigoroso controlla anche che il created timestamp sia uguale o precedente al momento dell'etichetta.

### Rilevare lo skew

La regola #29 della stessa guida dice di registrare nei log le feature al momento del serving e di usarle in addestramento. Anche un piccolo campione registrato ti permette di verificare la coerenza. Confronta ogni valore registrato con il valore che il percorso di addestramento produce per la stessa entità e lo stesso istante. Per ogni feature, riporta la quota di discrepanze e la differenza assoluta media.

Per trovare la causa, confronta tre coppie:

1. Lettura dall'online store contro join di addestramento. Questo testa l'intero sistema e dovrebbe mostrare skew zero.
2. Calcolo fresco contro join di addestramento. Questo isola l'obsolescenza.
3. Secondo percorso di codice contro calcolo fresco. Questo isola le differenze di codice, come finestre e default.

```figure
mlprod-pit-join
```

## Costruiscilo

Il codice in `code/main.py` usa solo la libreria standard. Il tempo è un numero intero di giorni. Un job batch settimanale scrive snapshot delle feature nei giorni 7, 14 e così via fino a 175.

### Passo 1: Definizioni delle feature e registro

Una `FeatureDefinition` contiene la trasformazione come dati: un'aggregazione, una finestra e un default. Il suo metodo `compute` non legge mai eventi successivi a `as_of`.

```python
@dataclass(frozen=True)
class FeatureDefinition:
    name: str
    entity: str
    aggregate: str
    window_days: int | None
    default: float
    version: int = 1
    owner: str = "growth-team"
    description: str = ""

    def compute(self, events: list[Event], as_of: int) -> float:
        visible = [e for e in events if e.day <= as_of]
        if self.window_days is not None:
            visible = [e for e in visible if e.day > as_of - self.window_days]
        if self.aggregate == "count":
            return float(len(visible))
        if self.aggregate == "sum":
            return round(sum(e.amount for e in visible), 2)
        if self.aggregate == "days_since_last":
            return float(as_of - max(e.day for e in visible)) if visible else self.default
        raise ValueError(f"unknown aggregate {self.aggregate!r}")
```

`FeatureRegistry.register` accetta due volte la stessa definizione, ma rifiuta una definizione diversa con lo stesso nome e la stessa versione. `fill_defaults` dà a entrambi i percorsi lo stesso default per un valore mancante.

Un modello fissa una definizione con un riferimento come `spend_30d@1`. `compute` e `fill_defaults` risolvono il riferimento, e un nome senza `@` legge l'ultima versione. Un riferimento con `@` e senza numero di versione solleva `ValueError`, così un errore di battitura non può leggere l'ultima versione senza un avviso. Il riferimento è anche la chiave in ogni riga memorizzata, quindi il backfill, l'online store e la lettura di serving usano tutti la definizione fissata.

### Passo 2: Backfill dell'offline store

```python
def backfill(registry: FeatureRegistry, names: list[str], events: list[Event], days: list[int]) -> list[FeatureRow]:
    rows = []
    for entity, entity_events in sorted(group_events(events).items()):
        for day in days:
            rows.append(FeatureRow(entity, day, registry.compute(names, entity_events, day)))
    return rows
```

La demo esegue il backfill di tre feature per 299 utenti su 25 giorni di snapshot, il che dà 7475 righe.

### Passo 3: Il join point-in-time

Ordina una volta le righe di ogni entità per giorno. Per ogni etichetta, `bisect_right` trova l'ultima riga uguale o precedente al giorno dell'etichetta. Il controllo del TTL scarta una riga troppo vecchia.

```python
def point_in_time_join(labels: list[LabelRow], rows: list[FeatureRow], ttl_days: int | None = None) -> list[JoinedRow]:
    by_entity: dict[str, list[FeatureRow]] = defaultdict(list)
    for row in rows:
        by_entity[row.entity].append(row)
    days_index = {}
    for entity, entity_rows in by_entity.items():
        entity_rows.sort(key=lambda r: r.day)
        days_index[entity] = [r.day for r in entity_rows]
    joined = []
    for label in labels:
        days = days_index.get(label.entity, [])
        pos = bisect.bisect_right(days, label.day) - 1
        match = by_entity[label.entity][pos] if pos >= 0 else None
        if match is not None and ttl_days is not None and label.day - match.day > ttl_days:
            match = None
        joined.append(JoinedRow(
            label.entity, label.day, label.label,
            match.day if match else None, match.values if match else None,
        ))
    return joined
```

### Passo 4: Misura la perdita di informazione di un join ingenuo

`naive_latest_join` fa il join solo sull'entità, quindi restituisce la riga più recente per ogni etichetta. La demo costruisce etichette nei giorni 100, 120 e 140 e adatta una regola a una sola feature su ciascun training set. Poi testa entrambe le regole su etichette del giorno 145, con feature point-in-time:

```console
  naive join used a snapshot from after the label day for 100% of rows
  offline accuracy, naive join: 0.948 (rule: idle > 53 days)
  offline accuracy, PIT join:   0.893 (rule: idle > 19 days)
  accuracy on day 145, trained with naive join: 0.763
  accuracy on day 145, trained with PIT join:   0.876
```

Il join ingenuo sembra migliore offline, 0.948 contro 0.893. Sui dati nuovi è peggiore, 0.763 contro 0.876. La feature contaminata ha spostato la soglia appresa da 19 a 53 giorni di inattività.

### Passo 5: L'online store e la materializzazione

L'online store tiene una riga per entità e rifiuta le righe più vecchie del TTL. `materialize` scrive solo le righe il cui giorno è uguale o precedente all'istante del job.

```python
class OnlineStore:
    def __init__(self, ttl_days: int):
        self.ttl_days = ttl_days
        self._latest: dict[str, FeatureRow] = {}

    def write(self, row: FeatureRow) -> None:
        current = self._latest.get(row.entity)
        if current is None or row.day >= current.day:
            self._latest[row.entity] = row

    def read(self, entity: str, now: int) -> dict[str, float] | None:
        row = self._latest.get(entity)
        if row is None or row.day > now or now - row.day > self.ttl_days:
            return None
        return dict(row.values)
```

Con un TTL di 10 giorni, una lettura al giorno 145 restituisce la riga del giorno 140. Una lettura al giorno 160, senza una nuova materializzazione, restituisce i default, perché la riga ha 20 giorni.

### Passo 6: Il controllo dello skew

`detect_skew` confronta due viste indicizzate da `(entity, day)`. Riporta il tasso di discrepanza e la differenza assoluta media per feature e segnala una feature quando più dell'1 percento dei valori differisce. Solleva `ValueError` quando le due viste hanno chiavi diverse o nessuna chiave. Una richiesta mancante può nascondere lo skew, e un controllo senza richieste non mostra nulla.

```python
def detect_skew(
    training: dict[tuple[str, int], dict[str, float]],
    serving: dict[tuple[str, int], dict[str, float]],
    features: list[str],
    tolerance: float = 1e-6,
    max_mismatch_rate: float = 0.01,
) -> list[SkewReport]:
    if set(training) != set(serving):
        raise ValueError(f"{len(set(training) ^ set(serving))} keys are in only one view: log and compare the same requests")
    if not training:
        raise ValueError("no requests to compare")
    keys = sorted(training)
    reports = []
    for feature in features:
        diffs = [abs(training[k][feature] - serving[k][feature]) for k in keys]
        mismatches = sum(1 for d in diffs if d > tolerance)
        rate = mismatches / len(keys)
        mean_diff = sum(diffs) / len(keys)
        reports.append(SkewReport(feature, len(keys), rate, mean_diff, rate > max_mismatch_rate))
    return reports
```

La demo registra le richieste dei giorni da 141 a 150 ed esegue i tre confronti della sezione sul concetto. Il pool di richieste include 20 nuovi utenti senza storia.

```bash
python3 code/main.py
npx tsx code/main.ts
```

```console
=== Skew checks on 383 logged requests, days 141 to 150 ===
  online store read  vs  training join (one definition, same snapshots)
    ok   days_since_last_purchase   mismatch   0.0%  mean |diff|    0.00
    ok   purchases_30d              mismatch   0.0%  mean |diff|    0.00
    ok   spend_30d                  mismatch   0.0%  mean |diff|    0.00
  fresh compute      vs  training join (staleness only)
    SKEW days_since_last_purchase   mismatch  83.0%  mean |diff|    2.77
    SKEW purchases_30d              mismatch  30.5%  mean |diff|    0.38
    SKEW spend_30d                  mismatch  37.1%  mean |diff|   16.77
  second code path   vs  fresh compute (code differences only)
    SKEW days_since_last_purchase   mismatch   5.5%  mean |diff|   20.07
    SKEW purchases_30d              mismatch  12.5%  mean |diff|    0.13
    SKEW spend_30d                  mismatch  12.5%  mean |diff|    5.09
```

Leggi i tre blocchi in ordine:

- **Una definizione, stessi snapshot.** L'online store e il join di addestramento leggono le stesse righe materializzate, quindi lo skew è zero.
- **Obsolescenza.** Un valore fresco differisce dallo snapshot settimanale nella maggior parte delle richieste. Qui dati più freschi non sono automaticamente migliori, perché il modello ha imparato da valori vecchi fino a sei giorni.
- **Differenze di codice.** Il secondo percorso di codice differisce sul 12.5 percento dei conteggi in finestra, perché la sua finestra include un giorno in più. Differisce su `days_since_last_purchase` solo per i nuovi utenti, ma di molto: -1 contro 365.

## Usalo

Feast è un feature store open source. Ogni pezzo del codice scritto da zero ha una controparte in Feast:

| Da zero | Feast |
|---|---|
| `FeatureDefinition`, `FeatureRegistry` | `Entity`, `FeatureView` e `Field` in un feature repository, registrati con `feast apply` |
| Storia di `FeatureRow` | Un offline store, per esempio una `FileSource` su file Parquet o una tabella di un data warehouse |
| `point_in_time_join` con un TTL | `store.get_historical_features(entity_df=..., features=[...])` |
| `materialize` | `feast materialize-incremental <end time>` |
| `OnlineStore.read` | `store.get_online_features(features=[...], entity_rows=[...])` |
| Controllo del created timestamp | `created_timestamp_column` sulla sorgente e `filter_by_created_timestamp=True` |

Le definizioni hanno questo aspetto. Il codice segue il quickstart di Feast e non serve per eseguire questa lezione.

```python
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64

user = Entity(name="user", join_keys=["user_id"])

user_activity_source = FileSource(
    name="user_activity_source",
    path="data/user_activity.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created",
)

user_activity = FeatureView(
    name="user_activity",
    entities=[user],
    ttl=timedelta(days=10),
    schema=[
        Field(name="purchases_30d", dtype=Int64),
        Field(name="spend_30d", dtype=Float32),
        Field(name="days_since_last_purchase", dtype=Int64),
    ],
    source=user_activity_source,
)
```

Addestramento e serving leggono poi la stessa feature view:

```python
from feast import FeatureStore

store = FeatureStore(repo_path=".")

training_df = store.get_historical_features(
    entity_df=labels_df,
    features=["user_activity:purchases_30d", "user_activity:days_since_last_purchase"],
    filter_by_created_timestamp=True,
).to_df()

online = store.get_online_features(
    features=["user_activity:purchases_30d", "user_activity:days_since_last_purchase"],
    entity_rows=[{"user_id": 42}],
).to_dict()
```

`labels_df` contiene una riga per etichetta con `user_id`, `event_timestamp` e l'etichetta. La documentazione di Feast afferma che il TTL è relativo a ciascun timestamp nell'entity dataframe, non all'istante della query. Questo corrisponde al controllo del TTL in `point_in_time_join`. La stessa pagina descrive `filter_by_created_timestamp=True`, che impedisce ai valori ottenuti con il backfill di contaminare i dati di addestramento. Non tutti gli offline store supportano questa opzione. Uno store che non la supporta solleva un errore invece di ignorarla.

Tecton, Hopsworks e i feature store delle grandi piattaforme ML cloud usano la stessa separazione tra offline store e online store. Per il controllo dello skew, TensorFlow Data Validation può confrontare i dati di addestramento con quelli di serving per rilevare lo skew. Breck et al. descrivono il sistema di validazione dei dati in TFX, la piattaforma ML end-to-end di Google, incluso il training-serving skew.

## Mettilo in produzione

Questa lezione produce `outputs/skill-feature-skew-audit.md`. La skill verifica una pipeline di feature alla ricerca di viaggi nel tempo e training-serving skew. Esamina il join, le definizioni, i default, la freschezza di ciascun percorso e il logging di cui ha bisogno un controllo dello skew.

## Esercizi

1. Cambia l'intervallo degli snapshot da 7 giorni a 1 giorno. Riesegui il confronto sull'obsolescenza e spiega il risultato.
2. Imposta il TTL a 3 giorni. Conta le righe di addestramento che perdono le loro feature e ricevono i default.
3. Aggiungi un giorno di creazione a `FeatureRow`. Fai in modo che il join ignori le righe scritte dopo il giorno dell'etichetta.
4. Registra `spend_7d` come versione 2 di `spend_30d`. Esegui il backfill e stampa entrambe le versioni dal registro.
5. Correggi `legacy_serving_features` finché il terzo controllo dello skew non passa. Elenca ogni modifica.

## Termini chiave

| Termine | Cosa si dice | Cosa significa |
|------|----------------|----------------------|
| Feature store | "Un database per le feature" | Un sistema che calcola le feature da un unico insieme di definizioni e le fornisce all'addestramento e al serving |
| Offline store | "I dati di addestramento" | Storia completa delle feature con event timestamp, letta dai job di addestramento e dai backfill |
| Online store | "La cache delle feature" | Il valore più recente per entità, letto dal percorso di serving in millisecondi |
| Entità | "L'ID" | La chiave che una feature descrive, come un utente o una carta |
| Event timestamp | "Quando è successo" | L'istante in cui il valore di una feature è diventato vero |
| Join point-in-time | "Un join as-of" | Un join che abbina ogni etichetta alla riga di feature più recente uguale o precedente al momento dell'etichetta |
| TTL | "Scadenza" | L'età massima del valore di una feature prima che un lettore lo tratti come mancante |
| Materializzazione | "Sincronizzare verso l'online" | Il job che copia i valori più recenti delle feature dall'offline store all'online store |
| Backfill | "Calcolare la storia" | Eseguire la definizione di una feature su date passate per crearne la storia |
| Training-serving skew | "Offline funzionava" | Una differenza tra le feature o il comportamento in addestramento e in serving |

## Letture consigliate

- [Feast, Point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins): semantica del TTL e filtro sul created timestamp
- [Documentazione di Feast](https://docs.feast.dev/): feature view, offline store, online store e materializzazione
- [Google, Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml): le regole sul training-serving skew, dalla regola #29 alla regola #37
- [Breck et al., Data Validation for Machine Learning (SysML 2019)](https://research.google/pubs/data-validation-for-machine-learning/): la validazione dei dati in Google, incluso il training-serving skew
- [Guida a TensorFlow Data Validation](https://www.tensorflow.org/tfx/guide/tfdv): controlli di schema, rilevamento dello skew e rilevamento del drift
- [Sculley et al., Hidden Technical Debt in Machine Learning Systems (NeurIPS 2015)](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html): dipendenze dai dati e debito tecnico delle pipeline attorno a un modello
