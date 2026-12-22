# Il teorema di Bayes

> La probabilità riguarda ciò che ti aspetti. Il teorema di Bayes riguarda ciò che impari.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lesson 06 (Probability Fundamentals)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Applicare il teorema di Bayes per calcolare probabilità a posteriori a partire da prior, verosimiglianze ed evidenza
- Costruire da zero un classificatore di testo Naive Bayes con lo smoothing di Laplace e il calcolo nello spazio logaritmico
- Confrontare le stime MLE e MAP e spiegare perché la MAP corrisponde alla regolarizzazione L2
- Implementare l'aggiornamento bayesiano sequenziale con prior coniugati Beta-Binomiale per l'A/B testing

## Il problema

Un test medico è accurato al 99%. Risulti positivo. Qual è la probabilità che tu abbia davvero la malattia?

La maggior parte delle persone risponde 99%. La risposta vera dipende da quanto è rara la malattia. Se ce l'ha 1 persona su 10.000, un risultato positivo ti dà solo circa l'1% di probabilità di essere malato. L'altro 99% dei positivi sono falsi allarmi di persone sane.

Non è una domanda a trabocchetto. È il teorema di Bayes. Ogni filtro antispam, ogni diagnosi medica, ogni modello di machine learning che quantifica l'incertezza usa esattamente questo ragionamento. Parti da una convinzione. Osservi un'evidenza. Aggiorni.

Se costruisci sistemi di ML senza capirlo, interpreterai male gli output dei modelli, sceglierai soglie sbagliate e metterai in produzione previsioni troppo sicure di sé.

## Il concetto

### Dalla probabilità congiunta a Bayes

Dalla lezione 06 sai già che la probabilità condizionata è:

```math
P(A \mid B) = \frac{P(A \text{ and } B)}{P(B)}
```

E, in modo simmetrico:

```math
P(B \mid A) = \frac{P(A \text{ and } B)}{P(A)}
```

Le due espressioni hanno lo stesso numeratore: $P(A \text{ and } B)$. Uguagliale e riordina:

```math
\begin{aligned}
P(A \text{ and } B) &= P(A \mid B) \cdot P(B) = P(B \mid A) \cdot P(A) \\[4pt]
&\text{Therefore:} \\[4pt]
P(A \mid B) &= \frac{P(B \mid A) \cdot P(A)}{P(B)}
\end{aligned}
```

Questo è il teorema di Bayes. Quattro quantità, un'equazione.

### Le quattro parti

| Parte | Nome | Cosa significa |
|------|------|---------------|
| $P(A \mid B)$ | Posteriori (posterior) | La tua convinzione aggiornata su $A$ dopo aver visto l'evidenza $B$ |
| $P(B \mid A)$ | Verosimiglianza (likelihood) | Quanto è probabile l'evidenza $B$ se $A$ è vero |
| $P(A)$ | Priori (prior) | La tua convinzione su $A$ prima di vedere qualsiasi evidenza |
| $P(B)$ | Evidenza | La probabilità totale di osservare $B$ considerando tutte le possibilità |

Il termine di evidenza $P(B)$ fa da normalizzatore. Puoi espanderlo con la legge della probabilità totale:

```math
P(B) = P(B \mid A) \cdot P(A) + P(B \mid \text{not } A) \cdot P(\text{not } A)
```

### Esempio: il test medico

Una malattia colpisce 1 persona su 10.000. Il test è accurato al 99% (individua il 99% dei malati e dà falsi positivi nell'1% dei casi).

```math
\begin{aligned}
P(\text{sick}) &= 0.0001 \quad \text{(prior: disease is rare)} \\
P(\text{positive} \mid \text{sick}) &= 0.99 \quad \text{(likelihood: test catches it)} \\
P(\text{positive} \mid \text{healthy}) &= 0.01 \quad \text{(false positive rate)} \\[6pt]
P(\text{positive}) &= P(\text{positive} \mid \text{sick}) \cdot P(\text{sick}) + P(\text{positive} \mid \text{healthy}) \cdot P(\text{healthy}) \\
&= 0.99 \cdot 0.0001 + 0.01 \cdot 0.9999 \\
&= 0.000099 + 0.009999 \\
&= 0.010098 \\[6pt]
P(\text{sick} \mid \text{positive}) &= P(\text{positive} \mid \text{sick}) \cdot P(\text{sick}) / P(\text{positive}) \\
&= 0.99 \cdot 0.0001 / 0.010098 \\
&= 0.0098 \\
&= 0.98\%
\end{aligned}
```

Meno dell'1%. Domina il prior. Quando una condizione è rara, anche i test accurati producono soprattutto falsi positivi. Per questo i medici prescrivono test di conferma.

### Esempio: il filtro antispam

Ricevi un'email che contiene la parola "lottery". È spam?

```math
\begin{aligned}
P(\text{spam}) &= 0.3 \quad \text{(30\% of email is spam)} \\
P(\text{"lottery"} \mid \text{spam}) &= 0.05 \quad \text{(5\% of spam emails contain "lottery")} \\
P(\text{"lottery"} \mid \text{not spam}) &= 0.001 \quad \text{(0.1\% of legitimate emails contain "lottery")} \\[6pt]
P(\text{"lottery"}) &= 0.05 \cdot 0.3 + 0.001 \cdot 0.7 \\
&= 0.015 + 0.0007 \\
&= 0.0157 \\[6pt]
P(\text{spam} \mid \text{"lottery"}) &= 0.05 \cdot 0.3 / 0.0157 \\
&= 0.955 \\
&= 95.5\%
\end{aligned}
```

Una sola parola sposta la probabilità dal 30% al 95.5%. Un vero filtro antispam applica Bayes a centinaia di parole contemporaneamente.

### Naive Bayes: l'ipotesi di indipendenza

Naive Bayes estende questo ragionamento a più feature assumendo che tutte le feature siano condizionatamente indipendenti data la classe:

```math
P(\text{class} \mid \text{feature}_1, \text{feature}_2, \ldots, \text{feature}_n) = \frac{P(\text{class}) \cdot P(\text{feature}_1 \mid \text{class}) \cdot P(\text{feature}_2 \mid \text{class}) \cdots P(\text{feature}_n \mid \text{class})}{P(\text{feature}_1, \text{feature}_2, \ldots, \text{feature}_n)}
```

La parte "naive" (ingenua) è l'ipotesi di indipendenza. Nel testo le occorrenze delle parole non sono indipendenti ("New" e "York" sono correlate). Eppure l'ipotesi funziona sorprendentemente bene in pratica, perché il classificatore deve solo ordinare le classi, non produrre probabilità calibrate.

Dato che il denominatore è lo stesso per tutte le classi, puoi ignorarlo e confrontare solo i numeratori:

```math
\text{score}(\text{class}) = P(\text{class}) \cdot \prod_i P(\text{feature}_i \mid \text{class})
```

Scegli la classe con lo score più alto.

### Stima di massima verosimiglianza (MLE)

Come ottieni $P(\text{feature} \mid \text{class})$ dai dati di addestramento? Contando.

```math
P(\text{"free"} \mid \text{spam}) = \frac{\text{number of spam emails containing "free"}}{\text{total spam emails}}
```

Questa è la MLE (maximum likelihood estimation): scegli i valori dei parametri che rendono più probabili i dati osservati. Stai massimizzando la funzione di verosimiglianza, che per conteggi discreti si riduce alla frequenza relativa.

Problema: se una parola non compare mai nello spam durante l'addestramento, la MLE le assegna probabilità zero. Una sola parola mai vista azzera l'intero prodotto. Lo risolvi con lo smoothing di Laplace:

```math
P(\text{word} \mid \text{class}) = \frac{\text{count}(\text{word}, \text{class}) + 1}{\text{total\_words\_in\_class} + \text{vocabulary\_size}}
```

Aggiungere 1 a ogni conteggio garantisce che nessuna probabilità sia mai zero.

Una parola che non è mai comparsa in nessun messaggio di addestramento non fa parte del vocabolario. `predict` la ignora, perché non fornisce evidenza per nessuna delle due classi.

### Massimo a posteriori (MAP)

La MLE chiede: quali parametri massimizzano $P(\text{data} \mid \text{parameters})$?

La MAP chiede: quali parametri massimizzano $P(\text{parameters} \mid \text{data})$?

Per il teorema di Bayes:

```math
P(\text{parameters} \mid \text{data}) \propto P(\text{data} \mid \text{parameters}) \cdot P(\text{parameters})
```

La MAP aggiunge un prior sui parametri stessi. Se credi che i parametri debbano essere piccoli, lo codifichi come un prior che penalizza i valori grandi. È esattamente la regolarizzazione L2 del ML. La penalità "ridge" della ridge regression è letteralmente un prior gaussiano sui pesi.

| Stima | Ottimizza | Equivalente nel ML |
|------------|-----------|---------------|
| MLE | $P(\text{data} \mid \text{params})$ | Addestramento senza regolarizzazione |
| MAP | $P(\text{data} \mid \text{params}) \cdot P(\text{params})$ | Regolarizzazione L2 / L1 |

### Bayesiani e frequentisti: la differenza pratica

I frequentisti trattano i parametri come incognite fisse. Si chiedono: "Se ripetessi questo esperimento molte volte, cosa succederebbe?"

I bayesiani trattano i parametri come distribuzioni. Si chiedono: "Dato quello che ho osservato, cosa credo dei parametri?"

Per chi costruisce sistemi di ML, la differenza pratica è questa:

| Aspetto | Frequentista | Bayesiano |
|--------|-------------|----------|
| Output | Stima puntuale | Distribuzione sui valori |
| Incertezza | Intervalli di confidenza (sulla procedura) | Intervalli di credibilità (sul parametro) |
| Pochi dati | Può andare in overfitting | Il prior fa da regolarizzazione |
| Calcolo | Di solito più veloce | Spesso richiede campionamento (MCMC) |

La maggior parte del ML in produzione è frequentista (SGD, stime puntuali). I metodi bayesiani brillano quando ti serve un'incertezza calibrata (decisioni mediche, sistemi critici per la sicurezza) o quando i dati scarseggiano (few-shot learning, cold start).

### Perché il pensiero bayesiano conta per il ML

Il legame è più profondo di un'analogia:

**I prior sono regolarizzazione.** Un prior gaussiano sui pesi è la regolarizzazione L2. Un prior di Laplace è la L1. Ogni volta che aggiungi un termine di regolarizzazione stai facendo un'affermazione bayesiana sui valori dei parametri che ti aspetti.

**I posterior sono incertezza.** Una singola probabilità prevista non ti dice nulla su quanto il modello sia sicuro di quella stima. I metodi bayesiani ti danno una distribuzione: "Penso che $P(\text{spam})$ sia tra 0.8 e 0.95."

**Gli aggiornamenti bayesiani sono apprendimento online.** Il posterior di oggi diventa il prior di domani. Quando il modello vede dati nuovi, aggiorna le sue convinzioni in modo incrementale invece di riaddestrarsi da zero.

**Il confronto tra modelli è bayesiano.** Il criterio di informazione bayesiano (BIC), la verosimiglianza marginale e i fattori di Bayes usano tutti il ragionamento bayesiano per scegliere tra modelli senza cadere nell'overfitting.

```figure
bayes-update
```

## Costruiscilo

### Passo 1: la funzione del teorema di Bayes

```python
def bayes(prior, likelihood, false_positive_rate):
    evidence = likelihood * prior + false_positive_rate * (1 - prior)
    posterior = likelihood * prior / evidence
    return posterior

result = bayes(prior=0.0001, likelihood=0.99, false_positive_rate=0.01)
print(f"P(sick|positive) = {result:.4f}")
```

### Passo 2: il classificatore Naive Bayes

```python
import math
from collections import defaultdict

class NaiveBayes:
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing
        self.class_counts = defaultdict(int)
        self.word_counts = defaultdict(lambda: defaultdict(int))
        self.class_word_totals = defaultdict(int)
        self.vocab = set()

    def train(self, documents, labels):
        for doc, label in zip(documents, labels):
            self.class_counts[label] += 1
            words = doc.lower().split()
            for word in words:
                self.word_counts[label][word] += 1
                self.class_word_totals[label] += 1
                self.vocab.add(word)

    def predict(self, document):
        words = [word for word in document.lower().split() if word in self.vocab]
        total_docs = sum(self.class_counts.values())
        vocab_size = len(self.vocab)
        best_class = None
        best_score = float("-inf")
        for cls in self.class_counts:
            score = math.log(self.class_counts[cls] / total_docs)
            for word in words:
                count = self.word_counts[cls].get(word, 0)
                total = self.class_word_totals[cls]
                score += math.log((count + self.smoothing) / (total + self.smoothing * vocab_size))
            if score > best_score:
                best_score = score
                best_class = cls
        return best_class
```

Le log-probabilità evitano l'underflow. Moltiplicare tante probabilità piccole produce numeri troppo minuscoli per la virgola mobile. Sommare le log-probabilità è numericamente stabile e matematicamente equivalente.

### Passo 3: addestramento su dati di spam

```python
train_docs = [
    "win free money now",
    "free lottery ticket winner",
    "claim your prize today free",
    "urgent offer free cash",
    "congratulations you won free",
    "meeting tomorrow at noon",
    "project update attached",
    "can we schedule a call",
    "quarterly report review",
    "lunch on thursday sounds good",
    "team standup notes attached",
    "please review the pull request",
]

train_labels = [
    "spam", "spam", "spam", "spam", "spam",
    "ham", "ham", "ham", "ham", "ham", "ham", "ham",
]

classifier = NaiveBayes()
classifier.train(train_docs, train_labels)

test_messages = [
    "free money waiting for you",
    "meeting rescheduled to friday",
    "you won a free prize",
    "please review the attached report",
]

for msg in test_messages:
    print(f"  '{msg}' -> {classifier.predict(msg)}")
```

### Passo 4: ispeziona le probabilità apprese

```python
def show_top_words(classifier, cls, n=5):
    vocab_size = len(classifier.vocab)
    total = classifier.class_word_totals[cls]
    probs = {}
    for word in classifier.vocab:
        count = classifier.word_counts[cls].get(word, 0)
        probs[word] = (count + classifier.smoothing) / (total + classifier.smoothing * vocab_size)
    sorted_words = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    for word, prob in sorted_words[:n]:
        print(f"    {word}: {prob:.4f}")

print("\nTop spam words:")
show_top_words(classifier, "spam")
print("\nTop ham words:")
show_top_words(classifier, "ham")
```

## Usalo

Scikit-learn offre implementazioni di naive Bayes pronte per la produzione:

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(train_docs)
clf = MultinomialNB()
clf.fit(X_train, train_labels)

X_test = vectorizer.transform(test_messages)
predictions = clf.predict(X_test)
for msg, pred in zip(test_messages, predictions):
    print(f"  '{msg}' -> {pred}")
```

Stesso algoritmo. CountVectorizer gestisce la tokenizzazione e la costruzione del vocabolario. MultinomialNB gestisce internamente lo smoothing e le log-probabilità. La tua versione da zero fa la stessa cosa in 40 righe.

## Mettilo in produzione

La classe NaiveBayes costruita qui mostra l'intera pipeline: tokenizzazione, stima delle probabilità con lo smoothing di Laplace, previsione nello spazio logaritmico. Il codice in `code/bayes.py` gira dall'inizio alla fine senza dipendenze oltre alla libreria standard di Python. Il port TypeScript in `code/bayes.ts` usa solo la libreria standard di Node.

### Prior coniugati

Quando prior e posterior appartengono alla stessa famiglia di distribuzioni, il prior si dice "coniugato". Questo rende l'aggiornamento bayesiano algebricamente pulito: ottieni un posterior in forma chiusa senza integrazione numerica.

| Verosimiglianza | Prior coniugato | Posterior | Esempio |
|-----------|----------------|-----------|---------|
| Bernoulli | $\text{Beta}(a, b)$ | $\text{Beta}(a + \text{successes}, b + \text{failures})$ | Stima della distorsione di una moneta |
| Normale (varianza nota) | $\text{Normal}(\mu_0, \sigma_0)$ | Normale (media pesata, varianza minore) | Calibrazione di sensori |
| Poisson | $\text{Gamma}(a, b)$ | $\text{Gamma}(a + \text{sum of counts}, b + n)$ | Modellare tassi di arrivo |
| Multinomiale | $\text{Dirichlet}(\alpha)$ | $\text{Dirichlet}(\alpha + \text{counts})$ | Topic modeling, modelli linguistici |

Perché conta: senza prior coniugati ti servono il campionamento Monte Carlo o l'inferenza variazionale per approssimare il posterior. Con i prior coniugati aggiorni solo due numeri.

La distribuzione Beta è il prior coniugato più comune nella pratica. $\text{Beta}(a, b)$ rappresenta la tua convinzione su un parametro che è una probabilità. La media è $a/(a+b)$. Più $a+b$ è grande, più la distribuzione è concentrata (sicura).

Casi particolari del prior Beta:
- $\text{Beta}(1, 1)$ = uniforme. Non hai alcuna opinione sul parametro.
- $\text{Beta}(10, 10)$ = piccata in 0.5. Credi fermamente che il parametro sia vicino a 0.5.
- $\text{Beta}(1, 10)$ = spostata verso 0. Credi che il parametro sia piccolo.

La regola di aggiornamento è semplicissima:

```math
\begin{aligned}
\text{Prior:} \quad & \text{Beta}(a, b) \\
\text{Data:} \quad & s \text{ successes}, f \text{ failures} \\
\text{Posterior:} \quad & \text{Beta}(a + s, b + f)
\end{aligned}
```

Niente integrali. Niente campionamento. Solo addizioni.

### Aggiornamento bayesiano sequenziale

L'inferenza bayesiana è sequenziale per natura. Il posterior di oggi diventa il prior di domani. È così che i sistemi reali imparano in modo incrementale senza rielaborare tutti i dati storici.

Esempio concreto: stimare se una moneta è equa.

**Giorno 1: ancora nessun dato.**
Parti da $\text{Beta}(1, 1)$, un prior uniforme. Non hai alcuna opinione.
- Media del prior: 0.5
- Il prior è piatto su [0, 1]

**Giorno 2: osservi 7 teste e 3 croci.**
$\text{Posterior} = \text{Beta}(1 + 7, 1 + 3) = \text{Beta}(8, 4)$
- Media del posterior: $8/12 = 0.667$
- L'evidenza suggerisce che la moneta sia sbilanciata verso testa

**Giorno 3: osservi altre 5 teste e altre 5 croci.**
Usa il posterior di ieri come prior di oggi.
$\text{Posterior} = \text{Beta}(8 + 5, 4 + 5) = \text{Beta}(13, 9)$
- Media del posterior: $13/22 = 0.591$
- I nuovi dati, bilanciati, hanno riportato la stima verso 0.5

```mermaid
graph LR
    A["Prior<br/>Beta(1,1)<br/>mean = 0.50"] -->|"7H, 3T"| B["Posterior 1<br/>Beta(8,4)<br/>mean = 0.67"]
    B -->|"becomes prior"| C["Prior 2<br/>Beta(8,4)"]
    C -->|"5H, 5T"| D["Posterior 2<br/>Beta(13,9)<br/>mean = 0.59"]
```

L'ordine delle osservazioni non conta. $\text{Beta}(1,1)$ aggiornato in una volta con tutte le 12 teste e le 8 croci dà $\text{Beta}(13, 9)$: lo stesso risultato. L'aggiornamento sequenziale e quello in batch sono matematicamente equivalenti. Ma l'aggiornamento sequenziale ti permette di prendere decisioni a ogni passo senza conservare i dati grezzi.

È la base dell'apprendimento online nei sistemi di ML in produzione. Il Thompson sampling per i bandit, i sistemi di raccomandazione incrementali e i rilevatori di anomalie in streaming usano tutti questo schema.

### Il legame con l'A/B testing

L'A/B testing è inferenza bayesiana sotto mentite spoglie.

Scenario: stai provando due colori per un pulsante. Variante A (blu) e variante B (verde). Vuoi sapere quale riceve più clic.

L'A/B test bayesiano:

1. **Prior.** Parti da $\text{Beta}(1, 1)$ per entrambe le varianti. Nessuna preferenza a priori.
2. **Dati.** Variante A: 50 clic su 1000 visualizzazioni. Variante B: 65 clic su 1000 visualizzazioni.
3. **Posterior.**
   - A: $\text{Beta}(1 + 50, 1 + 950) = \text{Beta}(51, 951)$. Media = 0.051
   - B: $\text{Beta}(1 + 65, 1 + 935) = \text{Beta}(66, 936)$. Media = 0.066
4. **Decisione.** Calcola $P(B > A)$, la probabilità che il vero tasso di conversione di B sia più alto di quello di A.

Calcolare $P(B > A)$ analiticamente è difficile. Ma con Monte Carlo diventa banale:

```
1. Draw 100,000 samples from Beta(51, 951)  -> samples_A
2. Draw 100,000 samples from Beta(66, 936)  -> samples_B
3. P(B > A) = fraction of samples where B > A
```

Se $P(B > A) > 0.95$, metti in produzione la variante B. Se è tra 0.05 e 0.95, continui a raccogliere dati. Se $P(B > A) < 0.05$, metti in produzione la variante A.

Vantaggi rispetto all'A/B testing frequentista:
- Ottieni un'affermazione diretta in termini di probabilità: "c'è il 97% di probabilità che B sia migliore"
- Nessuna confusione sui p-value. Nessuna formula prudente del tipo "non si rifiuta l'ipotesi nulla".
- Puoi controllare i risultati in qualsiasi momento senza gonfiare il tasso di falsi positivi (niente "peeking problem")
- Puoi incorporare conoscenza pregressa (per esempio, test precedenti indicano che i tassi di conversione sono di solito tra il 3 e l'8%)

| Aspetto | A/B frequentista | A/B bayesiano |
|--------|----------------|--------------|
| Output | p-value | $P(B > A)$ |
| Interpretazione | "Quanto sono sorprendenti questi dati se A=B?" | "Quanto è probabile che B sia migliore di A?" |
| Arresto anticipato | Gonfia i falsi positivi | Sicuro in qualsiasi momento (con un prior ben scelto e un modello specificato correttamente) |
| Conoscenza pregressa | Non usata | Codificata come prior Beta |
| Regola di decisione | $p < 0.05$ | $P(B > A) > \text{threshold}$ |

## Esercizi

1. **Test multipli.** Un paziente risulta positivo due volte a test indipendenti (entrambi accurati al 99%, prevalenza della malattia 1 su 10.000). Quanto vale $P(\text{sick})$ dopo entrambi i test? Usa il posterior del primo test come prior per il secondo.

2. **Effetto dello smoothing.** Esegui il classificatore antispam con valori di smoothing 0.01, 0.1, 1.0 e 10.0. Come cambiano le probabilità delle parole più frequenti? Cosa succede con smoothing=0 e una parola che compare solo nell'ham?

3. **Aggiungi feature.** Estendi la classe NaiveBayes in modo che usi anche la lunghezza del messaggio (corto/lungo) come feature, oltre ai conteggi delle parole. Stima $P(\text{short} \mid \text{spam})$ e $P(\text{short} \mid \text{ham})$ dai dati di addestramento e incorporale nello score di previsione.

4. **MAP a mano.** Dati i dati osservati (7 teste su 10 lanci), calcola la stima MAP della distorsione usando un prior $\text{Beta}(2,2)$. Confrontala con la stima MLE ($7/10$).

### Suggerimenti

**Esercizio 1.** Chiama `bayes` una volta per ottenere il posterior dopo il test 1, poi chiamala di nuovo usando quel posterior come prior. `sequential_bayes(prior, likelihood, false_positive_rate, 2)` deve dare lo stesso valore, vicino a 0.5.

**Esercizio 2.** Crea un `NaiveBayes(smoothing=s)` per ogni valore, addestralo sugli stessi dati e stampa `top_words` per ciascuno. Con smoothing 0, una parola che non compare mai nello spam ottiene probabilità 0, quindi il suo logaritmo non è definito.

**Esercizio 3.** Conta quanti messaggi di spam e di ham sono corti, dividi per il numero di messaggi di ciascuna classe e aggiungi il logaritmo di quel rapporto allo score in `predict`. Verifica che le due probabilità di ciascuna classe sommino a 1.

**Esercizio 4.** Con un prior $\text{Beta}(\alpha, \beta)$, la stima MAP è $\frac{h + \alpha - 1}{n + \alpha + \beta - 2}$. Inserisci $h = 7$, $n = 10$; il risultato deve stare tra la MLE (0.7) e la moda del prior (0.5).

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Prior | "La mia ipotesi iniziale" | $P(\text{hypothesis})$ prima di osservare l'evidenza. Nel ML: il termine di regolarizzazione. |
| Verosimiglianza (likelihood) | "Quanto bene si adattano i dati" | $P(\text{evidence} \mid \text{hypothesis})$. Quanto sono probabili i dati osservati sotto un'ipotesi specifica. |
| Posterior | "La mia convinzione aggiornata" | $P(\text{hypothesis} \mid \text{evidence})$. Il prior moltiplicato per la verosimiglianza, poi normalizzato. |
| Evidenza | "La costante di normalizzazione" | $P(\text{data})$ su tutte le ipotesi. Garantisce che il posterior sommi a 1. |
| Naive Bayes | "Quel classificatore di testo semplice" | Un classificatore che assume le feature indipendenti data la classe. Funziona bene nonostante l'ipotesi sia falsa. |
| Smoothing di Laplace | "Add-one smoothing" | Aggiungere un piccolo conteggio a ogni feature per evitare probabilità nulle sui dati mai visti. |
| MLE | "Usa e basta le frequenze" | Scegliere i parametri che massimizzano $P(\text{data} \mid \text{parameters})$. Nessun prior. Con pochi dati può andare in overfitting. |
| MAP | "MLE con un prior" | Scegliere i parametri che massimizzano $P(\text{data} \mid \text{parameters}) \cdot P(\text{parameters})$. Equivale alla MLE regolarizzata. |
| Log-probabilità | "Lavorare nello spazio logaritmico" | Usare $\log(P)$ invece di $P$ per evitare l'underflow in virgola mobile quando moltiplichi tanti numeri piccoli. |
| Falso positivo | "Un falso allarme" | Il test dice positivo, ma lo stato vero è negativo. È all'origine della fallacia della frequenza di base. |

## Letture consigliate

- [3Blue1Brown: Bayes' theorem](https://www.youtube.com/watch?v=HZGCoVF3YvM) - spiegazione visiva con l'esempio del test medico
- [Stanford CS229: Generative Learning Algorithms](https://cs229.stanford.edu/main_notes.pdf) - naive Bayes e il suo legame con i modelli discriminativi
- [Think Bayes](https://greenteapress.com/wp/think-bayes/) - libro gratuito, statistica bayesiana con codice Python
- [scikit-learn Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html) - implementazioni per la produzione e quando usare ciascuna variante
