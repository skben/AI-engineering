# Che cos'è il machine learning

> Il machine learning consiste nell'insegnare ai computer a trovare schemi nei dati invece di scrivere le regole a mano.

**Type:** Learn
**Languages:** Python
**Prerequisites:** Phase 1 (Math Foundations)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Spiegare la differenza tra apprendimento supervisionato, non supervisionato e per rinforzo e individuare quale tipo si applica a un dato problema
- Implementare da zero un classificatore a centroide più vicino e valutarlo rispetto a una baseline casuale
- Distinguere i compiti di classificazione da quelli di regressione e scegliere la funzione di loss adatta a ciascuno
- Valutare se un dato problema di business è adatto al ML o se è meglio risolverlo con regole deterministiche

## Il problema

Vuoi costruire un filtro antispam. L'approccio tradizionale: ti siedi e scrivi centinaia di regole. "Se l'email contiene 'FREE MONEY', segnala come spam. Se ha più di 3 punti esclamativi, segnala come spam." Passi settimane a scrivere regole. Poi gli spammer cambiano formulazione. Le tue regole si rompono. Ne scrivi altre. Il ciclo non finisce mai.

Il machine learning rovescia questo approccio. Invece di scrivere regole, dai al computer migliaia di email etichettate ("spam" o "non spam") e lasci che ricavi le regole da solo. Il computer trova schemi a cui tu non avresti mai pensato. Quando gli spammer cambiano tattica, riaddestri su nuovi dati invece di riscrivere il codice.

Questo passaggio dal "programmare regole" all'"imparare dai dati" è il cuore del machine learning. Ogni sistema di raccomandazione, assistente vocale, auto a guida autonoma e modello linguistico funziona così.

## Il concetto

### Imparare dai dati, non dalle regole

La programmazione tradizionale e il machine learning risolvono i problemi in direzioni opposte.

```mermaid
flowchart LR
    subgraph Traditional["Traditional Programming"]
        direction LR
        R[Rules] --> P1[Program]
        D1[Data] --> P1
        P1 --> O1[Output]
    end

    subgraph ML["Machine Learning"]
        direction LR
        D2[Data] --> P2[Learning Algorithm]
        O2[Expected Output] --> P2
        P2 --> M[Model / Rules]
    end
```

Programmazione tradizionale: scrivi tu le regole. Il programma le applica ai dati per produrre l'output.

Machine learning: fornisci i dati e gli output attesi. L'algoritmo scopre le regole.

Il "modello" che esce dall'addestramento È le regole, codificate come numeri (pesi, parametri). Generalizza dagli esempi che ha visto per fare previsioni su dati che non ha mai visto.

### I tre tipi di machine learning

```mermaid
flowchart TD
    ML[Machine Learning] --> SL[Supervised Learning]
    ML --> UL[Unsupervised Learning]
    ML --> RL[Reinforcement Learning]

    SL --> C[Classification]
    SL --> R[Regression]

    UL --> CL[Clustering]
    UL --> DR[Dimensionality Reduction]

    RL --> PO[Policy Optimization]
    RL --> VL[Value Learning]
```

**Apprendimento supervisionato**: hai coppie input-output. Il modello impara a mappare gli input sugli output.
- "Ecco 10.000 foto etichettate gatto o cane. Impara a distinguerli."
- "Ecco le caratteristiche delle case e i loro prezzi. Impara a prevedere il prezzo."

**Apprendimento non supervisionato**: hai solo input. Nessuna etichetta. Il modello trova la struttura da solo.
- "Ecco lo storico acquisti di 10.000 clienti. Trova i raggruppamenti naturali."
- "Ecco 1.000 punti dati a più dimensioni. Riducili a 2 dimensioni mantenendo la struttura."

**Apprendimento per rinforzo**: un agent compie azioni in un ambiente e riceve ricompense o penalità. Impara una strategia (policy) per massimizzare la ricompensa totale.
- "Gioca a questo gioco. +1 se vinci, -1 se perdi. Trova una strategia."
- "Controlla questo braccio robotico. +1 se afferra l'oggetto, -0.01 per ogni secondo sprecato."

Gran parte di ciò che costruirai nella pratica usa l'apprendimento supervisionato. L'apprendimento non supervisionato è comune per il preprocessing e l'esplorazione. L'apprendimento per rinforzo alimenta l'AI dei giochi, la robotica e l'RLHF per i modelli linguistici.

### Oltre i tre grandi tipi

Le tre categorie qui sopra sono nette, ma nel ML reale i confini spesso sfumano.

L'**apprendimento semi-supervisionato** usa un piccolo insieme di dati etichettati e un grande insieme di dati non etichettati. Potresti avere 100 immagini mediche etichettate e 100.000 non etichettate. Le tecniche includono:

- **Label propagation:** costruisci un grafo che collega punti dati simili. Le etichette si diffondono dai nodi etichettati ai vicini non etichettati attraverso il grafo.
- **Pseudo-labeling:** addestri un modello sui dati etichettati, lo usi per prevedere le etichette dei dati non etichettati, poi riaddestri su tutto. Il modello costruisce da solo il proprio training set.
- **Consistency regularization:** il modello dovrebbe dare la stessa previsione per un input e per una sua versione leggermente perturbata. Funziona anche senza etichette.

L'**apprendimento auto-supervisionato** crea la supervisione dai dati stessi. Non servono affatto etichette umane. Il modello crea il proprio compito di previsione a partire dalla struttura dei dati.

- **Masked language modeling (BERT):** nascondi il 15% delle parole di una frase e addestri il modello a prevedere quelle mancanti. Le "etichette" vengono dal testo originale.
- **Contrastive learning (SimCLR):** prendi un'immagine e crei due versioni aumentate. Addestri il modello a riconoscere che provengono dalla stessa immagine, distinguendole dalle versioni aumentate di altre immagini.
- **Previsione del token successivo (GPT):** prevedi la parola successiva date tutte le precedenti. Ogni documento di testo diventa un esempio di addestramento.

Non sono categorie separate dai tre tipi principali. Sono strategie che combinano idee supervisionate e non supervisionate. L'apprendimento auto-supervisionato è tecnicamente supervisionato (il modello prevede qualcosa), ma le etichette sono generate automaticamente, non da esseri umani.

### Classificazione e regressione

Sono i due compiti principali dell'apprendimento supervisionato.

| Aspetto | Classificazione | Regressione |
|--------|---------------|------------|
| Output | Categorie discrete | Numeri continui |
| Esempio | "Questa email è spam?" | "Quale sarà il prezzo della casa?" |
| Spazio di output | {gatto, cane, uccello} | Qualsiasi numero reale |
| Funzione di loss | Cross-entropy, accuratezza | Errore quadratico medio, MAE |
| Decisione | Confini tra le classi | Una curva che si adatta ai dati |

La classificazione risponde a "quale categoria?". La regressione risponde a "quanto?".

Alcuni problemi si possono impostare in entrambi i modi. Prevedere se un titolo salirà o scenderà è classificazione. Prevedere il prezzo esatto è regressione.

### Il flusso di lavoro del ML

Ogni progetto di machine learning segue la stessa pipeline, a prescindere dall'algoritmo.

```mermaid
flowchart LR
    A[Collect Data] --> B[Clean & Explore]
    B --> C[Feature Engineering]
    C --> D[Split Data]
    D --> E[Train Model]
    E --> F[Evaluate]
    F -->|Not good enough| C
    F -->|Good enough| G[Deploy]
    G --> H[Monitor]
    H -->|Performance drops| A
```

**Raccolta dei dati**: raccogli i dati grezzi. Più dati sono quasi sempre meglio, ma la qualità conta più della quantità.

**Pulizia ed esplorazione**: gestisci i valori mancanti, rimuovi i duplicati, visualizza le distribuzioni, individua le anomalie. Questo passaggio spesso occupa il 60-80% del tempo totale del progetto.

**Feature engineering**: trasforma i dati grezzi in feature che il modello può usare. Trasforma le date in giorno della settimana. Normalizza le colonne numeriche. Codifica le variabili categoriche. Buone feature contano più di algoritmi sofisticati.

**Divisione dei dati**: dividi in insiemi di addestramento, validazione e test. Il modello si addestra sui dati di addestramento, tu regoli gli iperparametri sui dati di validazione e riporti le prestazioni finali sui dati di test.

**Addestramento del modello**: dai in pasto i dati di addestramento a un algoritmo. L'algoritmo regola i parametri interni per minimizzare una funzione di loss.

**Valutazione**: misura le prestazioni sui dati di validazione/test. Se le prestazioni non sono accettabili, torna indietro e prova feature, algoritmi o iperparametri diversi.

**Deploy**: metti il modello in produzione, dove fa previsioni su nuovi dati.

**Monitoraggio**: tieni traccia delle prestazioni nel tempo. Le distribuzioni dei dati cambiano (data drift) e i modelli peggiorano. Quando le prestazioni calano, riaddestra.

### Divisioni in addestramento, validazione e test

È il concetto più importante che i principianti sbagliano. Devi valutare il modello su dati che non ha mai visto durante l'addestramento. Altrimenti misuri la memorizzazione, non l'apprendimento.

```mermaid
flowchart LR
    subgraph Dataset["Full Dataset (100%)"]
        direction LR
        TR["Training Set (70%)"]
        VA["Validation Set (15%)"]
        TE["Test Set (15%)"]
    end

    TR -->|Train model| M[Model]
    M -->|Tune hyperparameters| VA
    VA -->|Final evaluation| TE
```

| Insieme | Scopo | Quando si usa | Dimensione tipica |
|-------|---------|-----------|-------------|
| Addestramento | Il modello impara da questi dati | Durante l'addestramento | 60-80% |
| Validazione | Regolare gli iperparametri, confrontare i modelli | Dopo ogni esecuzione di addestramento | 10-20% |
| Test | Stima finale e non distorta delle prestazioni | Una volta sola, alla fine | 10-20% |

L'insieme di test è sacro. Lo guardi esattamente una volta. Se continui a modificare il modello in base alle prestazioni sul test, di fatto stai addestrando sul test e i numeri che riporti non hanno alcun valore.

Per i dataset piccoli, usa la cross-validation a k fold: dividi i dati in $k$ parti, addestra su $k-1$ parti, valida sulla parte rimanente, ruota e fai la media dei risultati.

### Overfitting e underfitting

```mermaid
flowchart LR
    subgraph UF["Underfitting"]
        U1["Model too simple"]
        U2["High bias"]
        U3["Misses patterns"]
    end

    subgraph GF["Good Fit"]
        G1["Right complexity"]
        G2["Balanced"]
        G3["Generalizes well"]
    end

    subgraph OF["Overfitting"]
        O1["Model too complex"]
        O2["High variance"]
        O3["Memorizes noise"]
    end

    UF -->|Increase complexity| GF
    GF -->|Too much complexity| OF
```

**Underfitting**: il modello è troppo semplice per cogliere gli schemi nei dati. Una retta che cerca di adattarsi a una relazione curva. L'errore di addestramento è alto. L'errore sul test è alto.

**Overfitting**: il modello è troppo complesso e memorizza i dati di addestramento, rumore compreso. Una curva ondulata che passa per ogni punto di addestramento ma fallisce sui nuovi dati. L'errore di addestramento è basso. L'errore sul test è alto.

**Buon adattamento**: il modello coglie gli schemi reali senza memorizzare il rumore. L'errore di addestramento e quello sul test sono entrambi ragionevolmente bassi.

Segnali di overfitting:
- L'accuratezza sull'addestramento è molto più alta di quella sulla validazione
- Il modello va bene sui dati di addestramento ma male sui nuovi dati
- Aggiungere più dati di addestramento migliora le prestazioni (il modello memorizzava, non imparava)

Rimedi per l'overfitting:
- Ottenere più dati di addestramento
- Ridurre la complessità del modello (meno parametri, architettura più semplice)
- Regolarizzazione (aggiungere una penalità per i pesi grandi)
- Dropout (azzerare casualmente dei neuroni durante l'addestramento)
- Early stopping (fermare l'addestramento quando l'errore di validazione inizia ad aumentare)

Rimedi per l'underfitting:
- Usare un modello più complesso
- Aggiungere più feature
- Ridurre la regolarizzazione
- Addestrare più a lungo

### Il compromesso bias-varianza

È il quadro matematico che sta dietro overfitting e underfitting.

**Bias**: errore dovuto a ipotesi sbagliate nel modello. Un modello lineare ha un bias alto quando la vera relazione non è lineare. Un bias alto porta all'underfitting.

**Varianza**: errore dovuto alla sensibilità alle piccole fluttuazioni nei dati di addestramento. Un modello con varianza alta dà previsioni molto diverse quando viene addestrato su sottoinsiemi diversi dei dati. Una varianza alta porta all'overfitting.

| Complessità del modello | Bias | Varianza | Risultato |
|-----------------|------|----------|--------|
| Troppo bassa (modello lineare su dati curvi) | Alto | Bassa | Underfitting |
| Giusta | Medio | Media | Buona generalizzazione |
| Troppo alta (polinomio di grado 20 per 10 punti) | Basso | Alta | Overfitting |

$\text{Total error} = \text{Bias}^2 + \text{Variance} + \text{Irreducible noise}$

Il rumore irriducibile non si può ridurre (è casualità nei dati stessi). Vuoi trovare il punto ottimale in cui $\text{bias}^2 + \text{variance}$ è minimo.

### Teorema del No Free Lunch

Non esiste un singolo algoritmo che funzioni al meglio per ogni problema. Un algoritmo che va bene su una classe di problemi andrà male su un'altra. Per questo i data scientist provano più algoritmi e ne confrontano i risultati.

In pratica, la scelta dipende da:
- Quanti dati hai
- Quante feature ci sono
- Se la relazione è lineare o non lineare
- Se ti serve interpretabilità
- Quanta potenza di calcolo puoi permetterti

### Quando NON usare il machine learning

Il ML è potente ma non sempre è lo strumento giusto. Prima di cercare un modello, chiediti se ne hai davvero bisogno.

**Non usare il ML quando:**

- **Le regole sono semplici e ben definite.** Calcolo delle tasse, algoritmi di ordinamento, conversioni di unità. Se puoi scrivere la logica in pochi if, un modello aggiunge complessità senza alcun beneficio.
- **Non hai dati o ne hai pochissimi.** Il ML ha bisogno di esempi da cui imparare. Con 10 punti dati non puoi addestrare nulla di significativo. Raccogli prima i dati.
- **Il costo di un errore è catastrofico e ti serve una correttezza garantita.** Calcolo dei dosaggi dei farmaci, controllo di un reattore nucleare, verifica crittografica. I modelli di ML sono probabilistici. A volte sbagliano. Se "a volte sbaglia" è inaccettabile, usa metodi deterministici.
- **Una tabella di ricerca o un'euristica risolve il problema.** Se una semplice soglia o una tabella copre il 99% dei casi, aggiungere il ML aumenta il costo di manutenzione senza un miglioramento significativo.
- **Non puoi spiegare la decisione e la spiegabilità è richiesta.** I settori regolamentati (credito, assicurazioni, giustizia penale) a volte richiedono che ogni decisione sia pienamente spiegabile. Alcuni modelli di ML sono interpretabili (regressione lineare, piccoli alberi decisionali). La maggior parte no.
- **Il problema cambia più in fretta di quanto riesci a riaddestrare.** Se le regole cambiano ogni giorno e il riaddestramento richiede una settimana, il modello è sempre obsoleto.

Usa questo diagramma di flusso decisionale:

```mermaid
flowchart TD
    A["Do you have data?"] -->|No| B["Collect data first or use rules"]
    A -->|Yes| C["Can you write the rules explicitly?"]
    C -->|"Yes, and they are simple"| D["Use rules. Skip ML."]
    C -->|"No, or they are too complex"| E["Is the cost of errors acceptable?"]
    E -->|"No, need guaranteed correctness"| F["Use deterministic methods"]
    E -->|Yes| G["Do you need explainability?"]
    G -->|"Yes, strictly"| H["Use interpretable models only"]
    G -->|"No, or partially"| I["Use ML"]
    I --> J["Do you have enough labeled data?"]
    J -->|Yes| K["Supervised learning"]
    J -->|"Some labels"| L["Semi-supervised learning"]
    J -->|"No labels"| M["Unsupervised or self-supervised"]
```

```figure
f3-learning-boundary
```

## Costruiscilo

Il codice in `code/ml_intro.py` implementa da zero un classificatore a centroide più vicino, il più semplice algoritmo di ML possibile. Mostra l'idea di fondo: imparare dai dati, poi prevedere su dati nuovi.

### Passo 1: classificatore a centroide più vicino da zero

Il classificatore a centroide più vicino calcola il centro (la media) di ogni classe nei dati di addestramento. Per prevedere, assegna ogni nuovo punto alla classe il cui centro è più vicino.

```python
class NearestCentroid:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.centroids = np.array([
            X[y == c].mean(axis=0) for c in self.classes
        ])

    def predict(self, X):
        distances = np.array([
            np.sqrt(((X - c) ** 2).sum(axis=1))
            for c in self.centroids
        ])
        return self.classes[distances.argmin(axis=0)]
```

Questo è l'intero algoritmo. `fit` calcola due medie. `predict` calcola distanze. Niente discesa del gradiente, niente iterazioni, niente iperparametri.

### Passo 2: addestramento su dati sintetici

Generiamo un dataset di classificazione 2D con due classi che si sovrappongono leggermente. Il classificatore a centroide traccia un confine decisionale lineare tra i centri delle classi.

```python
rng = np.random.RandomState(42)
X_class0 = rng.randn(100, 2) + np.array([1.0, 1.0])
X_class1 = rng.randn(100, 2) + np.array([-1.0, -1.0])
X = np.vstack([X_class0, X_class1])
y = np.array([0] * 100 + [1] * 100)
```

### Passo 3: confronto con una baseline

Ogni modello di ML va confrontato con una baseline banale. Qui la baseline prevede una classe a caso. Se il tuo modello di ML non batte l'indovinare a caso, c'è qualcosa che non va.

```python
baseline_preds = rng.choice([0, 1], size=len(y_test))
baseline_acc = np.mean(baseline_preds == y_test)
```

Il classificatore a centroide dovrebbe ottenere oltre il 90% di accuratezza su questo dataset pulito. La baseline casuale ottiene circa il 50%.

### Perché è importante

Il classificatore a centroide più vicino è banalmente semplice. Non ha iperparametri, iterazioni né discesa del gradiente. Eppure cattura lo schema fondamentale del ML:

1. **Impara** una rappresentazione dai dati di addestramento (i centroidi)
2. **Prevedi** su dati nuovi usando quella rappresentazione (distanza minima)
3. **Valuta** rispetto a una baseline (indovinare a caso)

Ogni algoritmo di ML, dalla regressione logistica ai transformer, segue questo stesso schema in tre passi. La rappresentazione diventa più complessa, ma il flusso di lavoro resta lo stesso.

### Passo 4: cosa non sa fare il classificatore a centroide

Il classificatore a centroide più vicino presuppone che ogni classe formi un'unica nuvola. Traccia confini decisionali lineari. Fallisce quando:

- Le classi hanno più cluster (per esempio, la cifra "1" si può scrivere in diversi modi)
- Il confine decisionale è non lineare (per esempio, una classe avvolge un'altra)
- Le feature hanno scale molto diverse (la distanza è dominata dalla feature con la scala più grande)

Questi limiti motivano ogni altro algoritmo che imparerai. I k-nearest neighbors gestiscono più cluster. Gli alberi decisionali gestiscono i confini non lineari. Il ridimensionamento delle feature risolve il problema della scala. Ogni lezione si appoggia sui limiti della precedente.

## Usalo

sklearn fornisce `NearestCentroid` e generatori di dati sintetici:

```python
from sklearn.neighbors import NearestCentroid
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(
    n_samples=500, n_features=2, n_redundant=0,
    n_clusters_per_class=1, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

clf = NearestCentroid()
clf.fit(X_train, y_train)
print(f"Accuracy: {clf.score(X_test, y_test):.3f}")
```

## Mettilo in produzione

Questa lezione produce `outputs/prompt-ml-problem-framer.md`, un prompt che trasforma problemi di business vaghi in compiti di ML concreti. Dagli la descrizione di un problema ("vogliamo ridurre il churn" o "prevedere la domanda del prossimo trimestre") e lui individua il tipo di apprendimento, definisce il target della previsione, elenca le feature candidate, sceglie una metrica di successo, stabilisce una baseline e segnala insidie come il data leakage o lo squilibrio tra classi. Usalo all'inizio di qualsiasi progetto di ML per evitare di costruire la cosa sbagliata.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Modello | "L'AI" | Una funzione matematica con parametri apprendibili che mappa input su output |
| Addestramento | "Insegnare all'AI" | Eseguire un algoritmo di ottimizzazione per regolare i parametri del modello in modo che le previsioni corrispondano agli output noti |
| Feature | "Una colonna di input" | Una proprietà misurabile dei dati che il modello usa per fare previsioni |
| Etichetta | "La risposta" | L'output noto di un esempio di addestramento, usato per calcolare il segnale di errore |
| Iperparametro | "Un'impostazione che ritocchi" | Un parametro fissato prima dell'addestramento che controlla il processo di apprendimento (learning rate, numero di layer) |
| Funzione di loss | "Quanto sbaglia il modello" | Una funzione che misura lo scarto tra output previsti ed effettivi, che l'addestramento cerca di minimizzare |
| Overfitting | "Ha memorizzato il test" | Il modello ha imparato rumore specifico dell'addestramento invece di schemi generali, quindi fallisce sui nuovi dati |
| Underfitting | "Non ha imparato nulla" | Il modello è troppo semplice per cogliere gli schemi reali nei dati |
| Generalizzazione | "Funziona sui dati nuovi" | La capacità del modello di fare previsioni accurate su dati su cui non è stato addestrato |
| Cross-validation | "Testare su pezzi diversi" | Dividere ripetutamente i dati in fold di addestramento/test e fare la media dei risultati, ottenendo una stima delle prestazioni più robusta |
| Regolarizzazione | "Tenere piccoli i pesi" | Aggiungere alla funzione di loss un termine di penalità che scoraggia i modelli troppo complessi |
| Data drift | "Il mondo è cambiato" | La distribuzione statistica dei dati in ingresso cambia nel tempo, peggiorando le prestazioni del modello |

## Esercizi

1. Prendi un dataset qualsiasi (per esempio Iris, Titanic). Dividilo 70/15/15 in addestramento/validazione/test. Spiega perché non dovresti regolare gli iperparametri sull'insieme di test.
2. Elenca tre problemi del mondo reale. Per ciascuno, individua se è classificazione, regressione o clustering, e se è supervisionato o non supervisionato.
3. Un modello ottiene il 99% di accuratezza sui dati di addestramento ma il 60% sul test. Diagnostica il problema ed elenca tre cose che proveresti per risolverlo.

## Letture consigliate

- [An Introduction to Statistical Learning](https://www.statlearning.com/) - libro di testo gratuito che copre tutti i metodi classici di ML con esempi pratici
- [Google's Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) - introduzione visiva e concisa ai concetti di ML
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html) - il riferimento pratico per implementare il ML in Python
