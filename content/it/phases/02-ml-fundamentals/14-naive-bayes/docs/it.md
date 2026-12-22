# Naive Bayes

> L'assunzione "naive" è sbagliata, eppure funziona. Ed è questo il bello.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 2, Lessons 01-07 (classification, Bayes' theorem)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Implementare da zero il Multinomial Naive Bayes con smoothing di Laplace per la classificazione di testi
- Spiegare perché l'assunzione naive di indipendenza è matematicamente sbagliata ma produce comunque classifiche corrette delle classi
- Confrontare le varianti Multinomial, Bernoulli e Gaussian del Naive Bayes e scegliere quella giusta per un dato tipo di feature
- Valutare il Naive Bayes rispetto alla regressione logistica su dati sparsi ad alta dimensionalità e spiegare il compromesso bias-varianza in gioco

## Il problema

Devi classificare del testo. Email in spam o non-spam. Recensioni dei clienti in positive o negative. Ticket di supporto in categorie. Hai migliaia di feature (una per parola) e pochi dati di addestramento.

La maggior parte dei classificatori qui va in crisi. La regressione logistica ha bisogno di abbastanza campioni per stimare in modo affidabile migliaia di pesi. Gli alberi decisionali dividono una parola alla volta e vanno in overfitting selvaggio. KNN in 10.000 dimensioni non ha senso, perché ogni punto è equidistante da ogni altro.

Il Naive Bayes se la cava. Fa un'assunzione matematicamente sbagliata (che ogni feature sia indipendente da tutte le altre data la classe) e nonostante questo batte modelli più "intelligenti" nella classificazione di testi, soprattutto con training set piccoli. Si addestra in un solo passaggio sui dati. Scala a milioni di feature. Produce stime di probabilità (anche se spesso mal calibrate a causa dell'assunzione di indipendenza).

Capire perché un'assunzione sbagliata porta a buone previsioni ti insegna qualcosa di fondamentale sul machine learning: il modello migliore non è il più corretto, ma quello con il miglior compromesso bias-varianza per i tuoi dati.

## Il concetto

### Il teorema di Bayes (breve ripasso)

Il teorema di Bayes inverte le probabilità condizionate:

```math
P(\text{class} \mid \text{features}) = \frac{P(\text{features} \mid \text{class}) \cdot P(\text{class})}{P(\text{features})}
```

Vogliamo `P(class | features)`, cioè la probabilità che un documento appartenga a una classe date le parole che contiene. Possiamo calcolarla da:
- `P(features | class)`: la verosimiglianza (likelihood) di vedere queste parole in documenti di questa classe
- `P(class)`: la probabilità a priori della classe (quanto è comune lo spam in generale?)
- `P(features)`: l'evidenza, uguale per tutte le classi, quindi possiamo ignorarla nei confronti

Vince la classe con il `P(class | features)` più alto.

### L'assunzione naive di indipendenza

Calcolare `P(features | class)` in modo esatto richiede di stimare la probabilità congiunta di tutte le feature insieme. Con un vocabolario di 10.000 parole dovresti stimare una distribuzione su $2^{10{,}000}$ combinazioni possibili. Impossibile.

L'assunzione naive: ogni feature è condizionalmente indipendente dalle altre data la classe.

```math
P(w_1, w_2, \ldots, w_n \mid \text{class}) = P(w_1 \mid \text{class}) \cdot P(w_2 \mid \text{class}) \cdots P(w_n \mid \text{class})
```

Invece di un'unica distribuzione congiunta impossibile, stimi $n$ semplici distribuzioni per singola feature. Ognuna richiede solo un conteggio.

Questa assunzione è palesemente sbagliata. Le parole "machine" e "learning" non sono indipendenti in nessun documento. Ma il classificatore non ha bisogno di stime di probabilità corrette. Ha bisogno di classifiche corrette: quale classe ha la probabilità più alta. L'assunzione di indipendenza introduce errori sistematici, ma questi errori colpiscono in modo simile tutte le classi, quindi la classifica resta corretta.

### Perché funziona lo stesso

Tre motivi:

1. **Classifica prima della calibrazione.** La classificazione richiede solo che la classe in cima sia quella giusta. Anche se $P(\text{spam}) = 0.99999$ quando la probabilità vera è 0.7, il classificatore sceglie comunque spam correttamente. Non servono probabilità corrette. Serve il vincitore corretto.

2. **Bias alto, varianza bassa.** L'assunzione di indipendenza è un prior forte. Vincola molto il modello, e questo previene l'overfitting. Con pochi dati di addestramento, un modello leggermente sbagliato ma stabile batte un modello teoricamente giusto ma molto instabile. È il compromesso bias-varianza in azione.

3. **La ridondanza delle feature si annulla.** Feature correlate forniscono evidenza ridondante. Il classificatore conta due volte questa evidenza, ma la conta due volte anche per la classe giusta. Se "machine" e "learning" compaiono sempre insieme, entrambe sono evidenza per la classe "tech". NB le conta due volte, ma le conta due volte per la classe corretta.

Un quarto motivo, pratico: il Naive Bayes è estremamente veloce. L'addestramento è un solo passaggio sui dati per contare le frequenze. La previsione è una moltiplicazione di matrici. Puoi addestrarlo su un milione di documenti in pochi secondi. Questa velocità ti permette di iterare più in fretta, provare più insiemi di feature ed eseguire più esperimenti che con modelli più lenti.

### La matematica passo per passo

Seguiamo un esempio concreto. Supponiamo di avere due classi: spam e non-spam. Il nostro vocabolario ha tre parole: "free", "money", "meeting".

Dati di addestramento:
- Le email spam contengono "free" 80 volte, "money" 60 volte, "meeting" 10 volte (150 parole in totale)
- Le email non-spam contengono "free" 5 volte, "money" 10 volte, "meeting" 100 volte (115 parole in totale)
- Il 40% delle email è spam, il 60% è non-spam

Con lo smoothing di Laplace ($\alpha=1$):

```math
\begin{aligned}
P(\text{free} \mid \text{spam}) &= (80 + 1) / (150 + 3) = 81/153 = 0.529 \\
P(\text{money} \mid \text{spam}) &= (60 + 1) / (150 + 3) = 61/153 = 0.399 \\
P(\text{meeting} \mid \text{spam}) &= (10 + 1) / (150 + 3) = 11/153 = 0.072 \\[6pt]
P(\text{free} \mid \text{not-spam}) &= (5 + 1) / (115 + 3) = 6/118 = 0.051 \\
P(\text{money} \mid \text{not-spam}) &= (10 + 1) / (115 + 3) = 11/118 = 0.093 \\
P(\text{meeting} \mid \text{not-spam}) &= (100 + 1) / (115 + 3) = 101/118 = 0.856
\end{aligned}
```

Una nuova email contiene: "free" (2 volte), "money" (1 volta), "meeting" (0 volte).

```math
\begin{aligned}
\log P(\text{spam} \mid \text{email}) &= \log(0.4) + 2 \log(0.529) + 1 \log(0.399) + 0 \log(0.072) \\
&= -0.916 + 2(-0.637) + (-0.919) + 0 \\
&= -3.109 \\[6pt]
\log P(\text{not-spam} \mid \text{email}) &= \log(0.6) + 2 \log(0.051) + 1 \log(0.093) + 0 \log(0.856) \\
&= -0.511 + 2(-2.976) + (-2.375) + 0 \\
&= -8.838
\end{aligned}
```

Spam vince con un ampio margine. La parola "free" che compare due volte è una forte evidenza di spam. Nota che "meeting", non comparendo, contribuisce zero a entrambe le somme di logaritmi ($0 \cdot \log P$): nel Multinomial NB le parole assenti non hanno alcun effetto. È il Bernoulli NB a modellare esplicitamente l'assenza di una parola.

### Tre varianti

Il Naive Bayes esiste in tre versioni. Ognuna modella `P(feature | class)` in modo diverso.

#### Multinomial Naive Bayes

Modella ogni feature come un conteggio. Ideale per dati testuali in cui le feature sono frequenze di parole o valori TF-IDF.

```math
P(\text{word}_i \mid \text{class}) = \frac{\text{count of } \text{word}_i \text{ in class} + \alpha}{\text{total words in class} + \alpha \cdot \text{vocab\_size}}
```

`alpha` è lo smoothing di Laplace (spiegato più avanti). Questa variante è il cavallo di battaglia della classificazione di testi.

#### Gaussian Naive Bayes

Modella ogni feature come una distribuzione normale. Ideale per feature continue.

```math
P(x_i \mid \text{class}) = \frac{1}{\sqrt{2 \pi \cdot \text{var}}} \cdot \exp\left(-\frac{(x_i - \text{mean})^2}{2 \cdot \text{var}}\right)
```

Ogni classe ha la propria media e la propria varianza per ogni feature. Funziona bene quando le feature seguono davvero una curva a campana all'interno di ciascuna classe.

#### Bernoulli Naive Bayes

Modella ogni feature come binaria (presente o assente). Ideale per testi brevi o vettori di feature binarie.

```math
P(\text{word}_i \mid \text{class}) = \frac{\text{docs in class containing } \text{word}_i + \alpha}{\text{total docs in class} + 2 \alpha}
```

A differenza del Multinomial, il Bernoulli penalizza esplicitamente l'assenza di una parola. Se "free" compare di solito nello spam ma è assente da questa email, Bernoulli lo conta come evidenza contro lo spam.

### Quando usare ciascuna variante

| Variante | Tipo di feature | Ideale per | Esempio |
|---------|-------------|----------|---------|
| Multinomial | Conteggi o frequenze | Classificazione di testi, bag-of-words | Spam via email, classificazione per argomento |
| Gaussian | Valori continui | Dati tabulari con feature quasi normali | Classificazione Iris, dati di sensori |
| Bernoulli | Binarie (0/1) | Testi brevi, vettori di feature binarie | SMS spam, feature di presenza/assenza |

### Smoothing di Laplace

Cosa succede quando una parola compare nei dati di test ma non è mai comparsa nei dati di addestramento di una certa classe?

Senza smoothing: `P(word | class) = 0/N = 0`. Un solo zero moltiplicato in tutto il prodotto rende `P(class | features) = 0`, a prescindere da tutte le altre evidenze. Una singola parola mai vista distrugge l'intera previsione, per quanta altra evidenza la sostenga.

Lo smoothing di Laplace aggiunge un piccolo conteggio `alpha` (di solito 1) a ogni conteggio di feature:

```math
P(\text{word}_i \mid \text{class}) = \frac{\text{count}(\text{word}_i, \text{class}) + \alpha}{\text{total\_words\_in\_class} + \alpha \cdot \text{vocab\_size}}
```

Con $\alpha=1$ ogni parola riceve almeno una piccola probabilità. La parola "discombobulate" in una email di test non uccide più la probabilità di spam. Lo smoothing ha un'interpretazione bayesiana: equivale a porre un prior di Dirichlet uniforme sulle distribuzioni delle parole.

Un alpha più alto significa uno smoothing più forte (distribuzioni più uniformi). Un alpha più basso significa che il modello si fida di più dei dati. Alpha è un iperparametro da ottimizzare.

L'effetto di alpha:

| Alpha | Effetto | Quando usarlo |
|-------|--------|-------------|
| 0.001 | Quasi nessuno smoothing, ci si fida dei dati | Training set molto grande, nessuna feature inattesa |
| 0.1 | Smoothing leggero | Training set grande |
| 1.0 | Smoothing di Laplace standard | Punto di partenza predefinito |
| 10.0 | Smoothing pesante, appiattisce le distribuzioni | Training set molto piccolo, molte feature mai viste attese |

### Calcolo nello spazio logaritmico

Moltiplicare centinaia di probabilità (ciascuna minore di 1) causa underflow in virgola mobile. Il prodotto diventa zero anche se il valore vero è un numero positivo molto piccolo.

La soluzione: lavorare nello spazio logaritmico. Invece di moltiplicare le probabilità, si sommano i loro logaritmi:

```math
\log P(\text{class} \mid x_1, x_2, \ldots, x_n) = \log P(\text{class}) + \sum_i \log P(x_i \mid \text{class})
```

Questo trasforma la previsione in un prodotto scalare:

```
log_scores = X @ log_feature_probs.T + log_class_priors
prediction = argmax(log_scores)
```

Una moltiplicazione di matrici. Ecco perché la previsione del Naive Bayes è così veloce: è la stessa operazione di un modello lineare a un solo layer.

### Naive Bayes contro regressione logistica

Entrambi sono classificatori lineari per il testo. La differenza sta in ciò che modellano.

| Aspetto | Naive Bayes | Regressione logistica |
|--------|------------|-------------------|
| Tipo | Generativo (modella $P(X \mid Y){}$) | Discriminativo (modella $P(Y \mid X){}$) |
| Addestramento | Conta le frequenze | Ottimizza una funzione di loss |
| Pochi dati | Meglio (il prior forte aiuta) | Peggio (non basta per stimare i pesi) |
| Molti dati | Peggio (l'assunzione sbagliata penalizza) | Meglio (confine flessibile) |
| Feature | Assume indipendenza | Gestisce le correlazioni |
| Velocità | Un solo passaggio, velocissimo | Ottimizzazione iterativa |
| Calibrazione | Probabilità scadenti | Probabilità migliori |

Regola pratica: parti dal Naive Bayes. Se hai abbastanza dati e NB raggiunge un plateau, passa alla regressione logistica.

### Pipeline di classificazione

```mermaid
flowchart LR
    A[Raw Text] --> B[Tokenize]
    B --> C[Build Vocabulary]
    C --> D[Count Word Frequencies]
    D --> E[Apply Smoothing]
    E --> F[Compute Log Probabilities]
    F --> G[Predict: argmax P class given words]

    style A fill:#f9f,stroke:#333
    style G fill:#9f9,stroke:#333
```

In pratica lavoriamo nello spazio logaritmico per evitare l'underflow in virgola mobile. Invece di moltiplicare molte piccole probabilità, ne sommiamo i logaritmi:

```math
\log P(\text{class} \mid \text{features}) = \log P(\text{class}) + \sum_i \log P(\text{feature}_i \mid \text{class})
```

```figure
naive-bayes
```

## Costruiscilo

Il codice in `code/naive_bayes.py` implementa da zero sia MultinomialNB sia GaussianNB.

### MultinomialNB

L'implementazione da zero:

1. **fit(X, y)**: per ogni classe, conta la frequenza di ciascuna feature. Aggiunge lo smoothing di Laplace. Calcola le log-probabilità. Memorizza i prior di classe (il logaritmo delle frequenze di classe).

2. **predict_log_proba(X)**: per ogni campione, calcola $\log P(\text{class})$ + somma di $\log P(\text{feature}_i \mid \text{class})$ per tutte le classi. È una moltiplicazione di matrici: X @ log_probs.T + log_priors.

3. **predict(X)**: restituisce la classe con la log-probabilità più alta.

```python
class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        classes = np.unique(y)
        n_classes = len(classes)
        n_features = X.shape[1]

        self.classes_ = classes
        self.class_log_prior_ = np.zeros(n_classes)
        self.feature_log_prob_ = np.zeros((n_classes, n_features))

        for i, c in enumerate(classes):
            X_c = X[y == c]
            self.class_log_prior_[i] = np.log(X_c.shape[0] / X.shape[0])
            counts = X_c.sum(axis=0) + self.alpha
            self.feature_log_prob_[i] = np.log(counts / counts.sum())

        return self
```

L'idea chiave: dopo il fit, la previsione è solo una moltiplicazione di matrici più un bias. Ecco perché il Naive Bayes è così veloce.

### GaussianNB

Per le feature continue stimiamo media e varianza per classe e per feature:

```python
class GaussianNB:
    def __init__(self):
        pass

    def fit(self, X, y):
        classes = np.unique(y)
        self.classes_ = classes
        self.means_ = np.zeros((len(classes), X.shape[1]))
        self.vars_ = np.zeros((len(classes), X.shape[1]))
        self.priors_ = np.zeros(len(classes))

        for i, c in enumerate(classes):
            X_c = X[y == c]
            self.means_[i] = X_c.mean(axis=0)
            self.vars_[i] = X_c.var(axis=0) + 1e-9
            self.priors_[i] = X_c.shape[0] / X.shape[0]

        return self
```

La previsione usa la PDF gaussiana per ogni feature, moltiplicata tra le feature (sommata nello spazio logaritmico).

### Demo: classificazione di testi

Il codice genera dati bag-of-words sintetici che simulano due classi (articoli di tecnologia contro articoli di sport). Ogni classe ha una diversa distribuzione di frequenza delle parole. MultinomialNB le classifica usando i conteggi delle parole.

I dati sintetici funzionano così: creiamo 200 "parole" (colonne di feature). Le parole 0-39 hanno alta frequenza negli articoli di tecnologia e bassa in quelli di sport. Le parole 80-119 hanno alta frequenza negli articoli di sport e bassa in quelli di tecnologia. Le parole 40-79 hanno frequenza media in entrambi. Si crea così uno scenario realistico in cui alcune parole sono forti indicatori di classe e altre sono rumore.

### Demo: feature continue

Il codice genera dati simili a Iris (3 classi, 4 feature, cluster gaussiani). GaussianNB classifica usando media e varianza per classe. Ogni classe ha un centro diverso (vettore delle medie) e una dispersione diversa (varianza), imitando i dati reali in cui le misure differiscono sistematicamente tra le categorie.

Il codice mostra anche:
- **Confronto dello smoothing:** addestramento di MultinomialNB con diversi valori di alpha per mostrare l'effetto della forza dello smoothing sull'accuratezza.
- **Esperimento sulla dimensione del training set:** come migliora l'accuratezza di NB al crescere dei dati di addestramento da 20 a 1600 campioni. NB raggiunge un'accuratezza decente anche con pochissimi campioni: è il suo vantaggio principale.
- **Matrice di confusione:** precision, recall e F1 per classe, per mostrare dove NB sbaglia.

### Velocità di previsione

La previsione del Naive Bayes è una moltiplicazione di matrici. Per $n$ campioni con $d$ feature e $k$ classi:
- MultinomialNB: una moltiplicazione di matrici $(n \times d) \mathbin{@} (d \times k) = O(n \cdot d \cdot k)$
- GaussianNB: $n \cdot k$ valutazioni della PDF gaussiana, ciascuna su $d$ feature = $O(n \cdot d \cdot k)$

Entrambi sono lineari in ogni dimensione. Confrontali con KNN (che richiede il calcolo della distanza da tutti i punti di addestramento) o con SVM con kernel RBF (che richiede la valutazione del kernel su tutti i vettori di supporto). In fase di previsione NB è più veloce di ordini di grandezza.

## Usalo

Con sklearn, entrambe le varianti si usano in una riga:

```python
from sklearn.naive_bayes import GaussianNB, MultinomialNB

gnb = GaussianNB()
gnb.fit(X_train, y_train)
print(f"GaussianNB accuracy: {gnb.score(X_test, y_test):.3f}")

mnb = MultinomialNB(alpha=1.0)
mnb.fit(X_train_counts, y_train)
print(f"MultinomialNB accuracy: {mnb.score(X_test_counts, y_test):.3f}")
```

Per la classificazione di testi con sklearn:

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

text_clf = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB(alpha=1.0)),
])

text_clf.fit(train_texts, train_labels)
accuracy = text_clf.score(test_texts, test_labels)
```

Il codice in `naive_bayes.py` confronta le implementazioni da zero con sklearn sugli stessi dati per verificarne la correttezza.

### TF-IDF con Naive Bayes

I conteggi grezzi danno a ogni parola lo stesso peso per occorrenza. Ma parole comuni come "the" e "is" compaiono spesso in ogni classe e non portano informazione. TF-IDF (Term Frequency - Inverse Document Frequency) riduce il peso delle parole comuni e aumenta quello delle parole rare e discriminanti.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

text_clf = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB(alpha=0.1)),
])
```

I valori TF-IDF sono non negativi, quindi funzionano con MultinomialNB. La combinazione TF-IDF + MultinomialNB è una delle baseline più solide per la classificazione di testi. Spesso batte modelli più complessi su dataset con meno di 10.000 campioni di addestramento.

### BernoulliNB per testi brevi

Per testi brevi (tweet, SMS, messaggi di chat) BernoulliNB può superare MultinomialNB. I testi brevi hanno pochi conteggi di parole, quindi l'informazione di frequenza su cui si basa MultinomialNB è rumorosa. BernoulliNB considera solo presenza o assenza, che è più affidabile con testi brevi.

```python
from sklearn.naive_bayes import BernoulliNB
from sklearn.feature_extraction.text import CountVectorizer

text_clf = Pipeline([
    ("vectorizer", CountVectorizer(binary=True)),
    ("classifier", BernoulliNB(alpha=1.0)),
])
```

Il flag `binary=True` in CountVectorizer converte tutti i conteggi in 0/1. Senza, BernoulliNB funziona comunque ma riceve conteggi per cui non è stato progettato.

### Calibrare le probabilità di NB

Le probabilità di NB sono mal calibrate. Quando NB dice $P(\text{spam}) = 0.95$, la probabilità vera potrebbe essere 0.7. Se ti servono stime di probabilità affidabili (per esempio per impostare una soglia o per combinarle con altri modelli), usa CalibratedClassifierCV di sklearn:

```python
from sklearn.calibration import CalibratedClassifierCV

calibrated_nb = CalibratedClassifierCV(MultinomialNB(), cv=5, method="sigmoid")
calibrated_nb.fit(X_train, y_train)
proba = calibrated_nb.predict_proba(X_test)
```

Questo addestra una regressione logistica sopra gli score grezzi di NB usando la cross-validation. Le probabilità risultanti sono molto più vicine alle frequenze reali delle classi.

### Insidie comuni

1. **Valori di feature negativi.** MultinomialNB richiede feature non negative. Se hai valori negativi (come TF-IDF con certe impostazioni o feature standardizzate), usa GaussianNB, oppure trasla le feature in modo che siano positive.

2. **Feature a varianza zero.** GaussianNB divide per la varianza. Se una feature ha varianza zero per una classe (tutti i valori identici), il calcolo della probabilità si rompe. Il codice aggiunge un piccolo termine di smoothing (1e-9) a tutte le varianze per evitarlo.

3. **Sbilanciamento delle classi.** Se il 99% delle email è non-spam, il prior $P(\text{not-spam}) = 0.99$ è così forte da sovrastare l'evidenza della verosimiglianza. Puoi impostare i prior di classe a mano o usare il parametro class_prior di sklearn.

4. **Scaling delle feature.** MultinomialNB non richiede scaling (lavora sui conteggi). Nemmeno GaussianNB lo richiede (stima statistiche per singola feature). È un vantaggio rispetto a regressione logistica e SVM, che sono sensibili alla scala delle feature.

## Mettilo in produzione

Questa lezione produce:
- `outputs/skill-naive-bayes-chooser.md`: una skill decisionale per scegliere la variante NB giusta
- `code/naive_bayes.py`: MultinomialNB e GaussianNB da zero, con confronto con sklearn

### Quando il Naive Bayes fallisce

NB fallisce quando l'assunzione di indipendenza causa classifiche errate (non solo probabilità errate). Succede quando:

1. **Forti interazioni tra feature.** Se la classe dipende dalla combinazione di due feature ma da nessuna delle due da sola (pattern di tipo XOR), NB non lo coglie affatto. Ogni feature da sola non fornisce evidenza, e NB non può combinarle in modo non lineare.

2. **Feature fortemente correlate con evidenze opposte.** Se la feature A dice "spam" e la feature B dice "non-spam", ma A e B sono perfettamente correlate (nella realtà concordano sempre), NB vedrà evidenze in conflitto dove non ce ne sono.

3. **Training set molto grandi.** Con abbastanza dati, i modelli discriminativi come la regressione logistica imparano il vero confine decisionale e superano NB. L'assunzione di indipendenza che aiutava con pochi dati ora frena il modello.

In pratica, questi casi di fallimento sono rari nella classificazione di testi. Le feature testuali sono numerose, singolarmente deboli, e gli errori dell'assunzione di indipendenza tendono ad annullarsi. Per dati tabulari con poche feature fortemente correlate, considera prima la regressione logistica o i modelli basati su alberi.

## Esercizi

1. **Esperimento sullo smoothing.** Addestra MultinomialNB su dati testuali con alpha pari a 0.01, 0.1, 1.0, 10.0 e 100.0. Traccia l'accuratezza in funzione di alpha. Dove raggiunge il picco la prestazione? Perché un alpha molto alto peggiora i risultati?

2. **Test di indipendenza delle feature.** Prendi un vero dataset di testi. Scegli due parole ovviamente correlate ("machine" e "learning"). Calcola $P(\text{word}_1 \mid \text{class}) \cdot P(\text{word}_2 \mid \text{class})$ e confrontalo con $P(\text{word}_1 \text{ AND } \text{word}_2 \mid \text{class})$. Quanto è sbagliata l'assunzione di indipendenza? Influisce sull'accuratezza della classificazione?

3. **Implementazione di Bernoulli.** Estendi il codice con una classe BernoulliNB. Converti la bag-of-words in binario (presente/assente) e confronta l'accuratezza con MultinomialNB su dati testuali. Quando vince Bernoulli?

4. **NB contro regressione logistica.** Addestra entrambi su dati testuali. Parti da 100 campioni di addestramento e arriva a 10.000. Traccia l'accuratezza in funzione della dimensione del training set per entrambi. A che punto la regressione logistica supera il Naive Bayes?

5. **Filtro antispam.** Costruisci un classificatore antispam completo: tokenizza il testo grezzo delle email, costruisci il vocabolario, crea le feature bag-of-words, addestra MultinomialNB, valuta con precision e recall (non solo con l'accuratezza: perché?).

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Naive Bayes | "Semplice classificatore probabilistico" | Un classificatore che applica il teorema di Bayes con l'assunzione che le feature siano condizionalmente indipendenti data la classe |
| Indipendenza condizionale | "Le feature non si influenzano a vicenda" | $P(A, B \mid C) = P(A \mid C) \cdot P(B \mid C)$: sapere $B$ non ti dice nulla di nuovo su $A$ una volta che conosci $C$ |
| Smoothing di Laplace | "Add-one smoothing" | Aggiungere un piccolo conteggio a ogni feature per evitare che probabilità nulle dominino la previsione |
| Prior | "Ciò che credevi prima di vedere i dati" | $P(\text{class})$: la probabilità di ciascuna classe prima di osservare qualsiasi feature |
| Likelihood (verosimiglianza) | "Quanto bene si adattano i dati" | $P(\text{features} \mid \text{class})$: la probabilità di osservare queste feature se la classe è nota |
| Posterior | "Ciò che credi dopo aver visto i dati" | $P(\text{class} \mid \text{features})$: la probabilità aggiornata della classe dopo aver osservato le feature |
| Modello generativo | "Modella come vengono generati i dati" | Un modello che apprende $P(X \mid Y)$ e $P(Y)$, poi usa il teorema di Bayes per ottenere $P(Y \mid X)$ |
| Modello discriminativo | "Modella il confine decisionale" | Un modello che apprende direttamente $P(Y \mid X)$ senza modellare come viene generato $X$ |
| Log-probabilità | "Evitare l'underflow" | Lavorare con $\log P$ invece di $P$ per evitare che il prodotto di molti numeri piccoli diventi zero in virgola mobile |

## Letture consigliate

- [scikit-learn Naive Bayes docs](https://scikit-learn.org/stable/modules/naive_bayes.html): tutte e tre le varianti con i dettagli matematici
- [McCallum and Nigam, A Comparison of Event Models for Naive Bayes Text Classification (1998)](https://www.cs.cmu.edu/~knigam/papers/multinomial-aaaiws98.pdf): il confronto classico tra Multinomial e Bernoulli per il testo
- [Rennie et al., Tackling the Poor Assumptions of Naive Bayes Text Classifiers (2003)](https://people.csail.mit.edu/jrennie/papers/icml03-nb.pdf): miglioramenti di NB per il testo
- [Ng and Jordan, On Discriminative vs. Generative Classifiers (2001)](https://ai.stanford.edu/~ang/papers/nips01-discriminativegenerative.pdf): dimostra che NB converge più in fretta di LR con meno dati
