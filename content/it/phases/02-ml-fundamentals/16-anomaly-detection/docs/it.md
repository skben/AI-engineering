# Rilevamento di anomalie

> Il normale è facile da definire. L'anomalo è tutto ciò che non ci rientra.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 2, Lessons 01-09
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Implementare da zero i metodi di rilevamento di anomalie Z-score, IQR e Isolation Forest
- Distinguere tra anomalie puntuali, contestuali e collettive e scegliere il metodo di rilevamento adatto a ciascuna
- Spiegare perché il rilevamento di anomalie si imposta come modellazione dei dati normali e non come classificazione delle anomalie
- Confrontare il rilevamento di anomalie non supervisionato con la classificazione supervisionata e valutare il compromesso tra copertura delle anomalie nuove e precisione

## Il problema

Una carta di credito viene usata a New York alle 14:00, poi a Tokyo alle 14:05. Un sensore in fabbrica segna 150 gradi quando l'intervallo normale è 80-120. Un server invia 50,000 richieste al secondo quando la media giornaliera è 200.

Queste sono anomalie. Trovarle è importante. Le frodi costano miliardi. I guasti delle macchine costano fermi di produzione. Le intrusioni di rete costano dati.

La difficoltà: raramente hai esempi etichettati di anomalie. Le frodi sono lo 0.1% delle transazioni. I guasti delle macchine capitano poche volte all'anno. Non puoi addestrare un normale classificatore, perché nella classe "anomalia" non c'è quasi nulla da cui imparare. Anche se hai qualche etichetta, le anomalie che hai visto non sono gli unici tipi che incontrerai. Lo schema di frode di domani sarà diverso da quello di oggi.

Il rilevamento di anomalie ribalta il problema. Invece di imparare cosa è anomalo, impara cosa è normale. Tutto ciò che si discosta dal normale è sospetto. Funziona senza etichette, si adatta a nuovi tipi di anomalie e scala su dataset enormi.

## Il concetto

### Tipi di anomalie

Non tutte le anomalie sono uguali:

- **Anomalie puntuali.** Un singolo dato insolito indipendentemente dal contesto. Una lettura di temperatura di 500 gradi. Una transazione da $50,000 su un conto che di solito spende $50.
- **Anomalie contestuali.** Un dato insolito dato il suo contesto. Una temperatura di 90 gradi è normale d'estate e anomala d'inverno. Stesso valore, contesto diverso.
- **Anomalie collettive.** Una sequenza di dati insolita come gruppo, anche se ogni singolo punto potrebbe essere normale. Cinque login falliti sono normali. Cinquanta di fila sono un attacco brute-force.

La maggior parte dei metodi rileva anomalie puntuali. Le anomalie contestuali richiedono feature di tempo o di luogo. Le anomalie collettive richiedono metodi che tengano conto della sequenza.

```mermaid
flowchart TD
    A[Anomaly Types] --> B[Point Anomaly]
    A --> C[Contextual Anomaly]
    A --> D[Collective Anomaly]

    B --> B1["Single unusual value<br/>Temperature: 500F"]
    C --> C1["Unusual in context<br/>90F in January"]
    D --> D1["Unusual sequence<br/>50 failed logins"]

    style B fill:#fdd,stroke:#333
    style C fill:#ffd,stroke:#333
    style D fill:#fdf,stroke:#333
```

### L'impostazione non supervisionata

Nella classificazione standard hai etichette per entrambe le classi. Nel rilevamento di anomalie, di solito ti trovi in una di tre situazioni:

1. **Completamente non supervisionata.** Nessuna etichetta. Addestri il detector su tutti i dati e speri che le anomalie siano abbastanza rare da non corrompere il modello del "normale".
2. **Semi-supervisionata.** Hai un dataset pulito che contiene solo dati normali. Addestri su questo insieme pulito e assegni uno score a tutto il resto. Quando è possibile, è l'impostazione più solida.
3. **Debolmente supervisionata.** Hai poche anomalie etichettate. Usale per la valutazione, non per l'addestramento. Addestra in modo non supervisionato, poi misura precision/recall sul sottoinsieme etichettato.

Il punto chiave: il rilevamento di anomalie è fondamentalmente diverso dalla classificazione. Stai modellando la distribuzione dei dati normali, non il confine di decisione tra due classi.

### Supervisionato o non supervisionato: il compromesso

Se hai anomalie etichettate, conviene usarle per l'addestramento (classificazione supervisionata) o solo per la valutazione (rilevamento non supervisionato)?

**Supervisionato (trattato come classificazione):**
- Intercetta esattamente i tipi di anomalia che hai già visto
- Precisione più alta sui tipi di anomalia noti
- Non vede affatto i tipi di anomalia nuovi
- Richiede un nuovo addestramento quando emergono nuovi tipi di anomalia
- Servono abbastanza esempi di anomalie (spesso sono troppo pochi)

**Non supervisionato (modella il normale, segnala le deviazioni):**
- Intercetta qualsiasi deviazione dal normale, compresi i tipi nuovi
- Non richiede anomalie etichettate
- Tasso di falsi positivi più alto (non tutto ciò che è insolito è dannoso)
- Più robusto ai cambiamenti di distribuzione

In pratica, i sistemi migliori combinano entrambi: rilevamento non supervisionato per un'ampia copertura, modelli supervisionati per i tipi di anomalia noti e ad alta priorità, e revisione umana per i casi ambigui.

### Il metodo Z-score

L'approccio più semplice. Calcola media e deviazione standard di ogni feature. Segnala ogni punto che dista più di $k$ deviazioni standard dalla media.

```text
z_score = (x - mean) / std
anomaly if |z_score| > threshold
```

La soglia predefinita è 3.0 (per una distribuzione gaussiana, il 99.7% dei dati normali cade entro 3 deviazioni standard).

**Punti di forza:** semplice. Veloce. Interpretabile ("questo valore dista 4.5 deviazioni standard dal normale").

**Punti deboli:** assume che i dati abbiano distribuzione normale. È sensibile agli outlier nei dati di addestramento (gli outlier spostano la media e gonfiano la deviazione standard, e così diventano più difficili da rilevare). Fallisce con le distribuzioni multimodali.

**Quando funziona bene:** monitoraggio di una singola feature con dati più o meno a campana. Tempi di risposta dei server, tolleranze di produzione, letture di sensori con una baseline stabile.

**Quando fallisce:** dati con più cluster (due sedi con temperature di base diverse), dati asimmetrici (importi delle transazioni dove $1000 è raro ma non anomalo), dati con outlier nel training set.

### Il metodo IQR

Più robusto dello Z-score. Usa lo scarto interquartile invece di media e deviazione standard.

```
Q1 = 25th percentile
Q3 = 75th percentile
IQR = Q3 - Q1
lower_bound = Q1 - factor * IQR
upper_bound = Q3 + factor * IQR
anomaly if x < lower_bound or x > upper_bound
```

Il fattore predefinito è 1.5.

**Punti di forza:** robusto agli outlier (i percentili non sono influenzati dai valori estremi). Funziona con distribuzioni asimmetriche. Nessuna ipotesi di normalità.

**Punti deboli:** solo univariato (si applica a ogni feature in modo indipendente). Non rileva anomalie che risultano insolite solo considerando le feature insieme (un punto potrebbe essere normale in ogni singola feature ma anomalo nello spazio congiunto).

**Nota pratica:** il fattore 1.5 dell'IQR corrisponde ai baffi di un box plot. I punti fuori dai baffi sono potenziali outlier. Usare 3.0 invece di 1.5 rende il detector più conservativo (meno segnalazioni, meno falsi positivi). Il fattore giusto dipende da quanti falsi allarmi sei disposto a tollerare.

### Isolation Forest

L'intuizione chiave: le anomalie sono poche e diverse. In un partizionamento casuale dei dati, le anomalie sono più facili da isolare: servono meno split casuali per separarle dal resto.

```mermaid
flowchart TD
    A[All Data Points] --> B{Random Feature + Random Split}
    B --> C[Left Partition]
    B --> D[Right Partition]
    C --> E{Random Feature + Random Split}
    E --> F[Normal Point - deep in tree]
    E --> G[More splits needed...]
    D --> H["Anomaly - isolated quickly (short path)"]

    style H fill:#fdd,stroke:#333
    style F fill:#dfd,stroke:#333
```

**Come funziona:**
1. Costruisci molti alberi casuali (una isolation forest)
2. In ogni nodo, scegli una feature a caso e un valore di split a caso tra il minimo e il massimo di quella feature
3. Continua a dividere finché ogni punto è isolato (in una foglia tutta sua)
4. Le anomalie hanno una lunghezza media del percorso più corta su tutti gli alberi

**Perché funziona:** i punti normali vivono in regioni dense. Servono molti split casuali per isolarne uno dai suoi vicini. Le anomalie vivono in regioni sparse. Uno o due split casuali bastano per isolarle.

Lo score di anomalia si basa sulla lunghezza media del percorso su tutti gli alberi, normalizzata per la lunghezza attesa del percorso in un albero binario di ricerca casuale:

```math
\text{score}(x) = 2^{-\text{average\_path\_length}(x) / c(n)}
```

Dove `c(n)` è la lunghezza attesa del percorso per $n$ campioni. Uno score vicino a 1 indica un'anomalia. Uno score vicino a 0.5 indica un punto normale. Uno score vicino a 0 indica un punto molto normale (in profondità in cluster densi).

**Punti di forza:** nessuna ipotesi sulla distribuzione. Funziona in alta dimensionalità. Scala bene (sublineare nella dimensione del campione, perché ogni albero usa un sottocampione). Gestisce tipi di feature misti.

**Punti deboli:** ha difficoltà con le anomalie nelle regioni dense (effetto di mascheramento). Gli split casuali sono meno efficaci quando molte feature sono irrilevanti.

**Iperparametri chiave:**
- `n_estimators`: numero di alberi. 100 di solito bastano. Più alberi danno score più stabili ma un calcolo più lento.
- `max_samples`: numero di campioni per albero. 256 è il valore predefinito nel paper originale. Valori più piccoli rendono i singoli alberi meno accurati ma aumentano la diversità. È il sottocampionamento a rendere veloce Isolation Forest: ogni albero vede una piccola frazione dei dati.
- `contamination`: frazione attesa di anomalie. Serve solo a fissare la soglia. Non influisce sugli score.

### Local Outlier Factor (LOF)

LOF confronta la densità locale attorno a un punto con la densità attorno ai suoi vicini. Un punto in una regione sparsa circondata da regioni dense è anomalo.

**Come funziona:**
1. Per ogni punto, trova i suoi $k$ vicini più prossimi
2. Calcola la densità di raggiungibilità locale (quanto è denso il vicinato)
3. Confronta la densità di ogni punto con quella dei suoi vicini
4. Se un punto ha una densità molto più bassa dei suoi vicini, è un outlier

**Score LOF:**
- LOF vicino a 1.0 indica una densità simile a quella dei vicini (normale)
- LOF maggiore di 1.0 indica una densità più bassa dei vicini (potenzialmente anomalo)
- LOF molto maggiore di 1.0 (per esempio 2.0+) indica una densità significativamente più bassa (probabile anomalia)

La parte "locale" è cruciale. Considera un dataset con due cluster: uno denso di 1000 punti e uno sparso di 50 punti. Un punto al bordo del cluster sparso non è insolito a livello globale: ha 50 vicini. Ma è insolito a livello locale se i suoi vicini immediati sono più densi di lui. LOF coglie questa sfumatura che i metodi globali non vedono.

**Punti di forza:** rileva anomalie locali (punti insoliti nel loro vicinato, anche se non sono insoliti a livello globale). Funziona con cluster di densità diverse.

**Punti deboli:** lento su dataset grandi ($O(n^2)$ con un'implementazione ingenua). Sensibile alla scelta di $k$. Non funziona bene in dimensionalità molto alta (la maledizione della dimensionalità influisce sul calcolo delle distanze).

### Confronto

| Metodo | Ipotesi | Velocità | Gestisce alta dimensionalità | Rileva anomalie locali |
|--------|------------|-------|-------------------|------------------------|
| Z-score | Distribuzione normale | Molto veloce | Sì (per feature) | No |
| IQR | Nessuna (per feature) | Molto veloce | Sì (per feature) | No |
| Isolation Forest | Nessuna | Veloce | Sì | In parte |
| LOF | La distanza è significativa | Lento | Male | Sì |

### Le difficoltà della valutazione

Valutare i detector di anomalie è più difficile che valutare i classificatori:

- **Squilibrio estremo tra le classi.** Con lo 0.1% di anomalie, prevedere "normale" per tutto dà un'accuratezza del 99.9%. L'accuratezza è inutile.
- **L'AUROC è fuorviante.** Con uno squilibrio forte, l'AUROC può sembrare buono anche quando il modello manca la maggior parte delle anomalie alle soglie usate in pratica.
- **Metriche migliori:** Precision@k (dei primi $k$ elementi segnalati, quanti sono anomalie reali), AUPRC (area sotto la curva precision-recall) e recall a un tasso di falsi positivi fissato.

```mermaid
flowchart LR
    A[Raw Data] --> B[Train on Normal Data Only]
    B --> C[Score All Test Data]
    C --> D[Rank by Anomaly Score]
    D --> E[Evaluate Top-K Flagged Items]
    E --> F[Precision at K / AUPRC]

    style A fill:#f9f,stroke:#333
    style F fill:#9f9,stroke:#333
```

### La pipeline di rilevamento di anomalie

In pratica, il rilevamento di anomalie segue questo flusso:

1. **Raccogli dati di baseline.** Idealmente, un periodo in cui sai che non ci sono anomalie (o ce ne sono pochissime).
2. **Feature engineering.** Feature grezze più feature derivate (statistiche mobili, feature temporali, rapporti).
3. **Addestra il detector.** Addestralo sui dati di baseline. Il modello impara che aspetto ha il "normale".
4. **Assegna uno score ai nuovi dati.** Ogni nuova osservazione riceve uno score di anomalia.
5. **Scelta della soglia.** Scegli il valore di taglio dello score. È una decisione di business: una soglia più alta significa meno falsi allarmi ma più anomalie mancate.
6. **Allerta e indagine.** I punti segnalati vanno a revisione umana o a una risposta automatica.
7. **Raccolta del feedback.** Registra se gli elementi segnalati erano anomalie vere o falsi allarmi. Usa questi dati per valutare il detector e regolare la soglia nel tempo.

La pipeline non è mai "finita". Le distribuzioni dei dati cambiano, emergono nuovi tipi di anomalia e le soglie vanno aggiustate. Tratta il rilevamento di anomalie come un sistema vivo, non come un modello da costruire una volta sola.

```figure
f3-anomaly-fence
```

## Costruiscilo

Il codice in `code/anomaly_detection.py` implementa da zero Z-score, IQR e Isolation Forest.

### Detector Z-score

```python
def zscore_detect(X, threshold=3.0):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    z = np.abs((X - mean) / std)
    return z.max(axis=1) > threshold
```

Semplice e vettorizzato. Segnala un punto se una qualsiasi feature supera la soglia.

### Detector IQR

```python
def iqr_detect(X, factor=1.5):
    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)
    iqr = q3 - q1
    iqr[iqr == 0] = 1.0
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    outside = (X < lower) | (X > upper)
    return outside.any(axis=1)
```

### Isolation Forest da zero

L'implementazione da zero costruisce alberi di isolamento che partizionano a caso lo spazio delle feature:

```python
def _c_factor(n):
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1) + 0.5772156649) - 2.0 * (n - 1.0) / n


class IsolationTree:
    def __init__(self, max_depth):
        self.max_depth = max_depth

    def fit(self, X, depth=0):
        n, p = X.shape
        if depth >= self.max_depth or n <= 1:
            self.is_leaf = True
            self.size = n
            return self
        self.is_leaf = False
        self.feature = np.random.randint(p)
        x_min = X[:, self.feature].min()
        x_max = X[:, self.feature].max()
        if x_min == x_max:
            self.is_leaf = True
            self.size = n
            return self
        self.threshold = np.random.uniform(x_min, x_max)
        left_mask = X[:, self.feature] < self.threshold
        self.left = IsolationTree(self.max_depth).fit(X[left_mask], depth + 1)
        self.right = IsolationTree(self.max_depth).fit(X[~left_mask], depth + 1)
        return self

    def path_length(self, x, depth=0):
        if self.is_leaf:
            return depth + _c_factor(self.size)
        if x[self.feature] < self.threshold:
            return self.left.path_length(x, depth + 1)
        return self.right.path_length(x, depth + 1)
```

La lunghezza del percorso necessario per isolare un punto determina il suo score di anomalia. Percorsi più corti significano punti più anomali.

La classe `IsolationForest` racchiude più alberi:

```python
class IsolationForest:
    def __init__(self, n_estimators=100, max_samples=256, seed=42):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.seed = seed
        self.trees = []
        self.n_train = 0

    def fit(self, X):
        self.n_train = X.shape[0]
        rng = np.random.RandomState(self.seed)
        self.trees = []
        sample_size = min(self.max_samples, X.shape[0])
        max_depth = int(np.ceil(np.log2(sample_size)))
        for _ in range(self.n_estimators):
            idx = rng.choice(X.shape[0], size=sample_size, replace=False)
            tree = IsolationTree(max_depth=max_depth)
            tree.fit(X[idx])
            self.trees.append(tree)
        return self

    def anomaly_score(self, X):
        avg_path = np.zeros(X.shape[0])
        for tree in self.trees:
            for i in range(X.shape[0]):
                avg_path[i] += tree.path_length(X[i])
        avg_path /= self.n_estimators
        c = _c_factor(min(self.max_samples, self.n_train))
        return 2.0 ** (-avg_path / c) if c > 0 else np.zeros(X.shape[0])
```

Il fattore di normalizzazione `c(n)` (`_c_factor` nel codice) è la lunghezza attesa di una ricerca senza successo in un albero binario di ricerca con $n$ elementi. Vale `2 * H(n-1) - 2*(n-1)/n`, dove `H` è il numero armonico. Il codice usa l'approssimazione standard `H(i) ≈ ln(i) + 0.5772` (la costante di Eulero), come fa il paper originale di Isolation Forest. Questa normalizzazione rende gli score confrontabili tra dataset di dimensioni diverse.

### Scenari dimostrativi

Il codice genera diversi scenari di test:

1. **Un singolo cluster con outlier.** Un cluster gaussiano 2D con anomalie iniettate lontano dal centro. Qui tutti i metodi dovrebbero funzionare.
2. **Dati multimodali.** Tre cluster di dimensioni e densità diverse. I punti tra i cluster sono anomali. Lo Z-score fa fatica perché gli intervalli per feature sono ampi.
3. **Dati ad alta dimensionalità.** 50 feature, ma le anomalie differiscono solo in 5 di esse. Verifica se i metodi riescono a trovare anomalie in un sottoinsieme di feature.

Ogni demo confronta tutti i metodi usando precision, recall, F1 e Precision@k.

## Usalo

Con sklearn (usando le implementazioni della libreria, non quelle da zero):

```python
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
iso.fit(X_train)
predictions = iso.predict(X_test)

lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05, novelty=True)
lof.fit(X_train)
predictions = lof.predict(X_test)
```

Nota che `contamination` imposta la frazione attesa di anomalie. Impostarla correttamente conta: troppo bassa e perdi anomalie, troppo alta e generi falsi allarmi.

Il codice in `anomaly_detection.py` confronta le implementazioni da zero con sklearn sugli stessi dati.

### Il parametro contamination di sklearn

Il parametro `contamination` di sklearn determina la soglia con cui gli score di anomalia continui vengono convertiti in previsioni binarie. Non cambia gli score sottostanti.

```python
iso_5 = IsolationForest(contamination=0.05)
iso_10 = IsolationForest(contamination=0.10)
```

Entrambi producono gli stessi score di anomalia. Ma `iso_5` segnala il 5% più alto, mentre `iso_10` segnala il 10% più alto. Se non conosci il vero tasso di anomalie (di solito non lo conosci), imposta contamination ad "auto" e lavora direttamente con gli score grezzi. Fissa la tua soglia in base al compromesso di costo tra falsi positivi e falsi negativi.

### One-Class SVM

Un altro detector di anomalie non supervisionato che vale la pena conoscere. La One-Class SVM traccia un confine attorno ai dati normali in uno spazio delle feature ad alta dimensionalità (usando il kernel trick).

```python
from sklearn.svm import OneClassSVM

oc_svm = OneClassSVM(kernel="rbf", gamma="auto", nu=0.05)
oc_svm.fit(X_train)
predictions = oc_svm.predict(X_test)
```

Il parametro `nu` approssima la frazione di anomalie. La One-Class SVM funziona bene su dataset piccoli e medi, ma non scala su dati molto grandi (la matrice kernel cresce in modo quadratico).

### L'approccio con autoencoder (anteprima)

Gli autoencoder sono reti neurali che imparano a comprimere e ricostruire i dati. Li addestri sui dati normali. Al momento del test, le anomalie hanno un errore di ricostruzione alto, perché la rete ha imparato a ricostruire solo i pattern normali.

Questo argomento è trattato nella Fase 3 (Deep Learning), ma il principio è lo stesso: modella ciò che è normale, segnala ciò che si discosta.

### Rilevamento di anomalie con ensemble

Così come i metodi ensemble migliorano la classificazione (Lezione 11), combinare più detector di anomalie migliora il rilevamento. L'approccio più semplice:

1. Esegui più detector (Z-score, IQR, Isolation Forest, LOF)
2. Normalizza gli score di ogni detector in [0, 1]
3. Fai la media degli score normalizzati
4. Segnala i punti la cui media supera la soglia

Questo riduce i falsi positivi, perché metodi diversi sbagliano in modi diversi. Un punto segnalato da tutti e quattro i metodi è quasi certamente anomalo. Un punto segnalato da uno solo potrebbe essere una stranezza di quel metodo.

Ensemble più sofisticati pesano ogni detector in base alla sua affidabilità stimata (misurata su un validation set con anomalie note, se disponibile).

### Considerazioni per la produzione

1. **Deriva della soglia.** Man mano che la distribuzione dei dati cambia, una soglia fissa diventa obsoleta. Monitora la distribuzione degli score di anomalia e aggiustala periodicamente.
2. **Affaticamento da allerta.** Con troppi falsi allarmi, gli operatori smettono di prestare attenzione. Parti con una soglia alta (meno allerte, più affidabili) e abbassala man mano che cresce la fiducia.
3. **Approccio ensemble.** In produzione, combina più detector. Segnala un punto solo se più metodi concordano che è anomalo. Questo riduce in modo significativo i falsi positivi.
4. **Feature engineering.** Le feature grezze raramente bastano. Aggiungi statistiche mobili, rapporti, tempo trascorso dall'ultimo evento e feature specifiche del dominio. Un buon insieme di feature conta più della scelta del detector.
5. **Ciclo di feedback.** Quando gli operatori esaminano gli elementi segnalati e li confermano o li scartano, reimmetti queste informazioni nel sistema. Accumula dati etichettati nel tempo per valutare e migliorare il detector.

## Mettilo in produzione

Questa lezione produce:
- `outputs/skill-anomaly-detector.md`: una skill decisionale per scegliere il detector giusto
- `code/anomaly_detection.py`: Z-score, IQR e Isolation Forest da zero, con confronto con sklearn

### Scegliere una soglia

Lo score di anomalia è continuo. Ti serve una soglia per prendere decisioni binarie. È una decisione di business, non tecnica.

Considera due scenari:
- **Rilevamento di frodi.** Non intercettare una frode costa caro (chargeback, fiducia dei clienti). Un falso allarme costa 5 minuti di indagine a un analista. Imposta una soglia bassa per intercettare più frodi e accetta più falsi allarmi.
- **Manutenzione delle macchine.** Un falso allarme significa un fermo inutile che costa $50,000. Un guasto non rilevato significa una riparazione da $500,000. Imposta la soglia per bilanciare questi costi.

In entrambi i casi, la soglia ottimale dipende dal rapporto di costo tra falsi positivi e falsi negativi. Traccia precision e recall a soglie diverse, sovrapponi la funzione di costo e scegli il punto di costo minimo.

### Scalare in produzione

Per il rilevamento di anomalie in tempo reale in produzione:

1. **Addestramento batch, scoring online.** Addestra il modello periodicamente (ogni giorno, ogni settimana) sui dati normali recenti. Assegna uno score a ogni nuova osservazione appena arriva.
2. **Il calcolo delle feature deve coincidere.** Se hai addestrato con statistiche mobili su 30 giorni, ti servono 30 giorni di storia per calcolare le feature di una nuova osservazione. Tieni in buffer la storia necessaria.
3. **Monitoraggio della distribuzione degli score.** Tieni traccia della distribuzione degli score di anomalia nel tempo. Se lo score mediano deriva verso l'alto, o i dati stanno cambiando o il modello è superato.
4. **Spiegabilità.** Quando segnali un'anomalia, spiega perché. Z-score: "La feature X è 4.2 deviazioni standard sopra il normale". Isolation Forest: "Questo punto è stato isolato in media in 3.1 split (i punti normali ne richiedono 8.5)".

## Esercizi

1. **Regolazione della soglia.** Esegui il detector Z-score con soglie da 1.0 a 5.0 a passi di 0.5. Traccia precision e recall per ogni soglia. Dove si trova il punto ottimale per i tuoi dati?

2. **Anomalie multivariate.** Crea dati 2D in cui ogni feature, presa da sola, sembra normale, ma la combinazione è anomala (per esempio punti lontani dalla diagonale del cluster principale). Mostra che lo Z-score per feature non le vede, mentre Isolation Forest le intercetta.

3. **LOF da zero.** Implementa il Local Outlier Factor usando i k vicini più prossimi. Confrontalo con LocalOutlierFactor di sklearn sugli stessi dati. Usa $k=10$ e $k=50$: come influisce la scelta di $k$ sui risultati?

4. **Rilevamento di anomalie in streaming.** Modifica il detector Z-score perché funzioni in streaming: aggiorna media e varianza correnti man mano che arrivano nuovi punti (algoritmo online di Welford). Confrontalo con lo Z-score batch sugli stessi dati.

5. **Valutazione su dati reali.** Prendi un dataset con anomalie note (per esempio le frodi con carta di credito di Kaggle). Valuta tutti e quattro i metodi usando precision@100, precision@500 e AUPRC. Quale metodo funziona meglio? Perché?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Anomalia | "Outlier, punto insolito" | Un dato che si discosta in modo significativo dal pattern atteso dei dati normali |
| Anomalia puntuale | "Un singolo valore strano" | Una singola osservazione insolita indipendentemente dal contesto |
| Anomalia contestuale | "Valore normale, contesto sbagliato" | Un'osservazione insolita dato il suo contesto (tempo, luogo, ecc.) ma che potrebbe essere normale in un altro contesto |
| Isolation Forest | "Split casuali per trovare gli outlier" | Un ensemble di alberi casuali che isola le anomalie con meno split rispetto ai punti normali |
| Local Outlier Factor | "Confronta la densità con i vicini" | Un metodo che segnala i punti la cui densità locale è molto più bassa di quella dei loro vicini |
| Z-score | "Deviazioni standard dalla media" | $(x - \text{mean}) / \text{std}$, misura quanto un punto dista dal centro in unità di deviazione standard |
| IQR | "Scarto interquartile" | $Q3 - Q1$, misura la dispersione del 50% centrale dei dati, usato per un rilevamento robusto degli outlier |
| Contamination | "Frazione attesa di anomalie" | Un iperparametro che dice al detector quale proporzione dei dati deve segnalare come anomala |
| Precision@k | "Delle prime k segnalazioni, quante sono vere" | Precision calcolata solo sui $k$ punti più sospetti, utile nel rilevamento di anomalie con classi sbilanciate |
| AUPRC | "Area sotto la curva precision-recall" | Una metrica che riassume le prestazioni precision-recall su tutte le soglie, migliore dell'AUROC con dati sbilanciati |

## Letture consigliate

- [Liu et al., Isolation Forest (2008)](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf): il paper originale di Isolation Forest
- [Breunig et al., LOF: Identifying Density-Based Local Outliers (2000)](https://dl.acm.org/doi/10.1145/342009.335388): il paper originale di LOF
- [scikit-learn Outlier Detection docs](https://scikit-learn.org/stable/modules/outlier_detection.html): panoramica di tutti i detector di anomalie di sklearn
- [Chandola et al., Anomaly Detection: A Survey (2009)](https://dl.acm.org/doi/10.1145/1541880.1541882): una rassegna completa dei metodi di rilevamento di anomalie
- [Goldstein and Uchida, A Comparative Evaluation of Unsupervised Anomaly Detection Algorithms (2016)](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0152173): confronto empirico di 10 metodi su dataset reali
