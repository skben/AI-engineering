# Alberi decisionali e random forest

> Un albero decisionale è solo un diagramma di flusso. Ma una foresta di alberi è uno degli strumenti più potenti del ML.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1 (Lessons 09 Information Theory, 06 Probability)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare il calcolo dell'impurità di Gini, dell'entropia e dell'information gain per trovare gli split ottimali di un albero decisionale
- Costruire da zero un classificatore ad albero decisionale con controlli di pre-pruning (profondità massima, numero minimo di campioni)
- Costruire una random forest con il campionamento bootstrap e la randomizzazione delle feature, e spiegare perché riduce la varianza
- Confrontare l'importanza delle feature MDI con la permutation importance e riconoscere quando la MDI è distorta

## Il problema

Hai dei dati tabellari. Le righe sono campioni, le colonne sono feature e c'è una colonna target che vuoi prevedere. Potresti buttarci sopra una rete neurale. Ma sui dati tabellari i modelli basati su alberi (alberi decisionali, random forest, gradient boosted tree) superano con costanza il deep learning. Le competizioni Kaggle su dati strutturati sono dominate da XGBoost e LightGBM, non dai transformer.

Perché? Gli alberi gestiscono tipi di feature misti (numerici e categoriali) senza preprocessing. Gestiscono relazioni non lineari senza feature engineering. Sono interpretabili: puoi guardare l'albero e vedere esattamente perché è stata fatta una previsione. E le random forest, che fanno la media di molti alberi, resistono molto bene all'overfitting su dataset di dimensioni moderate.

Questa lezione costruisce da zero gli alberi decisionali con lo split ricorsivo, poi ci costruisce sopra una random forest. Implementerai la matematica dei criteri di split (impurità di Gini, entropia, information gain) e capirai perché un ensemble di weak learner diventa un modello forte.

## Il concetto

### Che cosa fa un albero decisionale

Un albero decisionale suddivide lo spazio delle feature in regioni rettangolari ponendo una sequenza di domande sì/no.

```mermaid
graph TD
    A["Age < 30?"] -->|Yes| B["Income > 50k?"]
    A -->|No| C["Credit Score > 700?"]
    B -->|Yes| D["Approve"]
    B -->|No| E["Deny"]
    C -->|Yes| F["Approve"]
    C -->|No| G["Deny"]
```

Ogni nodo interno confronta una feature con una soglia. Ogni foglia fa una previsione. Per classificare un nuovo punto parti dalla radice e segui i rami fino a raggiungere una foglia.

L'albero si costruisce dall'alto verso il basso scegliendo, in ogni nodo, la feature e la soglia che separano meglio i dati. Il "meglio" è definito da un criterio di split.

### Criteri di split: misurare l'impurità

In ogni nodo abbiamo un insieme di campioni. Vogliamo dividerli in modo che i nodi figli risultanti siano il più "puri" possibile, cioè che ciascun figlio contenga soprattutto una sola classe.

L'**impurità di Gini** misura la probabilità che un campione scelto a caso venga classificato male se lo si etichetta secondo la distribuzione delle classi in quel nodo.

```math
\text{Gini}(S) = 1 - \sum_k p_k^2 \quad \text{where } p_k \text{ is the proportion of class } k \text{ in set } S.
```

Per un nodo puro (tutto di una classe), Gini = 0. Per uno split binario con classi al 50/50, Gini = 0.5. Più basso è meglio.

```
Example: 6 cats, 4 dogs

Gini = 1 - (0.6^2 + 0.4^2) = 1 - (0.36 + 0.16) = 0.48
```

L'**entropia** misura il contenuto informativo (il disordine) di un nodo. È trattata nella Lezione 09 della Fase 1.

```math
\text{Entropy}(S) = -\sum_k p_k \log_2(p_k)
```

Per un nodo puro, entropia = 0. Per uno split binario 50/50, entropia = 1.0. Più basso è meglio.

```
Example: 6 cats, 4 dogs

Entropy = -(0.6 * log2(0.6) + 0.4 * log2(0.4))
        = -(0.6 * -0.737 + 0.4 * -1.322)
        = 0.442 + 0.529
        = 0.971 bits
```

L'**information gain** (guadagno di informazione) è la riduzione dell'impurità (entropia o Gini) dopo uno split.

```math
\begin{aligned}
& IG(S, \text{feature}, \text{threshold}) = \text{Impurity}(S) - \text{weighted\_avg}(\text{Impurity}(S_{\text{left}}), \text{Impurity}(S_{\text{right}})) \\[4pt]
& \text{where the weights are the proportions of samples in each child.}
\end{aligned}
```

L'algoritmo greedy in ogni nodo: prova ogni feature e ogni soglia possibile. Scegli la coppia (feature, soglia) che massimizza l'information gain.

### Come funziona lo split

Per un dataset con $n$ feature e $m$ campioni nel nodo corrente:

1. Per ogni feature $j$ (da $j = 1$ a $n$):
   - Ordina i campioni secondo la feature $j$
   - Prova come soglia ogni punto medio tra valori distinti consecutivi
   - Calcola l'information gain per ogni soglia
2. Seleziona la feature e la soglia con l'information gain più alto
3. Dividi i dati in sinistra (feature <= soglia) e destra (feature > soglia)
4. Ripeti ricorsivamente su ciascun figlio

Questo approccio greedy non garantisce l'albero ottimo a livello globale. Trovare l'albero ottimo è NP-difficile. Ma nella pratica lo split greedy funziona bene.

### Condizioni di arresto

Senza condizioni di arresto, l'albero cresce finché ogni foglia è pura o nessuno split riesce più a separarne i campioni, spesso fino ad avere un solo campione per foglia. Così memorizza perfettamente i dati di addestramento e generalizza malissimo.

Il **pre-pruning** ferma l'albero prima che cresca del tutto:
- Profondità massima: smetti di dividere quando l'albero raggiunge una profondità prefissata
- Numero minimo di campioni per foglia: fermati se un nodo ha meno di $k$ campioni
- Information gain minimo: fermati se lo split migliore riduce l'impurità meno di una soglia
- Numero massimo di foglie: limita il numero totale di foglie

Il **post-pruning** fa crescere l'albero completo e poi lo pota:
- Cost-complexity pruning (usato da scikit-learn): aggiunge una penalità proporzionale al numero di foglie. Aumenta la penalità per ottenere alberi più piccoli
- Reduced error pruning: rimuovi un sottoalbero se l'errore di validazione non aumenta

Il pre-pruning è più semplice e veloce. Il post-pruning produce spesso alberi migliori, perché non interrompe prematuramente split che potrebbero portare ad altri split utili.

### Alberi decisionali per la regressione

Nella regressione, la previsione di una foglia è la media dei valori target in quella foglia. Cambia anche il criterio di split:

La **riduzione della varianza** sostituisce l'information gain:

```math
VR(S, \text{feature}, \text{threshold}) = \text{Var}(S) - \text{weighted\_avg}(\text{Var}(S_{\text{left}}), \text{Var}(S_{\text{right}}))
```

Scegli lo split che riduce di più la varianza. L'albero suddivide lo spazio degli input in regioni e in ciascuna regione prevede una costante (la media).

### Random forest: la forza degli ensemble

Un singolo albero decisionale ha alta varianza. Piccole modifiche ai dati possono produrre alberi completamente diversi. Le random forest risolvono il problema facendo la media di molti alberi.

```mermaid
graph TD
    D["Training Data"] --> B1["Bootstrap Sample 1"]
    D --> B2["Bootstrap Sample 2"]
    D --> B3["Bootstrap Sample 3"]
    D --> BN["Bootstrap Sample N"]
    B1 --> T1["Tree 1<br>(random feature subset)"]
    B2 --> T2["Tree 2<br>(random feature subset)"]
    B3 --> T3["Tree 3<br>(random feature subset)"]
    BN --> TN["Tree N<br>(random feature subset)"]
    T1 --> V["Aggregate Predictions<br>(majority vote or average)"]
    T2 --> V
    T3 --> V
    TN --> V
```

Due fonti di casualità rendono gli alberi diversi tra loro:

**Bagging (bootstrap aggregating):** ogni albero viene addestrato su un campione bootstrap, cioè un campione casuale con reinserimento estratto dai dati di addestramento. Circa il 63% dei campioni originali compare in ogni bootstrap (il resto sono campioni out-of-bag, utilizzabili per la validazione).

**Randomizzazione delle feature:** a ogni split viene considerato solo un sottoinsieme casuale di feature. Per la classificazione il default è $\sqrt{n_{\text{features}}}$. Per la regressione, $n_{\text{features}}/3$. Questo impedisce che tutti gli alberi facciano lo split sulla stessa feature dominante.

L'idea chiave: fare la media di molti alberi decorrelati riduce la varianza senza aumentare il bias. Ogni singolo albero può essere mediocre. L'ensemble è forte.

### Importanza delle feature

Le random forest forniscono in modo naturale dei punteggi di importanza delle feature. Il metodo più comune:

**Mean Decrease in Impurity (MDI):** per ogni feature, somma la riduzione totale di impurità su tutti gli alberi e su tutti i nodi in cui quella feature viene usata. Le feature che producono riduzioni di impurità maggiori negli split più alti sono più importanti.

```math
\text{importance}(\text{feature}_j) = \sum_{\text{nodes where feature}_j \text{ is used}} \frac{n_{\text{samples at node}}}{n_{\text{total samples}}} \cdot \text{impurity\_decrease}
```

È veloce (si calcola durante l'addestramento) ma è distorta a favore delle feature ad alta cardinalità e di quelle con molti possibili punti di split.

La **permutation importance** è l'alternativa: mescola i valori di una feature e misura quanto cala l'accuratezza del modello. È più affidabile ma più lenta.

### Quando gli alberi battono le reti neurali

Sui dati tabellari alberi e foreste dominano le reti neurali. I motivi sono diversi:

| Fattore | Alberi | Reti neurali |
|--------|-------|----------------|
| Tipi misti (numerici + categoriali) | Supporto nativo | Serve una codifica |
| Dataset piccoli (< 10k righe) | Funzionano bene | Vanno in overfitting |
| Interazioni tra feature | Trovate dagli split | Richiedono progettazione dell'architettura |
| Interpretabilità | Trasparenza totale | Scatola nera |
| Tempo di addestramento | Minuti | Ore |
| Sensibilità agli iperparametri | Bassa | Alta |

Le reti neurali vincono quando i dati hanno una struttura spaziale o sequenziale (immagini, testo, audio). Per tabelle piatte di feature, gli alberi sono la scelta predefinita.

```figure
decision-tree-depth
```

## Costruiscilo

### Passo 1: impurità di Gini ed entropia

Costruisci da zero entrambi i criteri di split e verifica che concordino su quali split sono buoni.

```python
import math

def gini_impurity(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return 1.0 - sum((c / n) ** 2 for c in counts.values())

def entropy(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return -sum(
        (c / n) * math.log2(c / n) for c in counts.values() if c > 0
    )
```

### Passo 2: trova lo split migliore

Prova ogni feature e ogni soglia. Restituisci quella con l'information gain più alto.

```python
def information_gain(parent_labels, left_labels, right_labels, criterion="gini"):
    measure = gini_impurity if criterion == "gini" else entropy
    n = len(parent_labels)
    n_left = len(left_labels)
    n_right = len(right_labels)
    if n_left == 0 or n_right == 0:
        return 0.0
    parent_impurity = measure(parent_labels)
    child_impurity = (
        (n_left / n) * measure(left_labels) +
        (n_right / n) * measure(right_labels)
    )
    return parent_impurity - child_impurity
```

### Passo 3: costruisci la classe DecisionTree

Split ricorsivo, previsione e tracciamento dell'importanza delle feature. `_build` è il cuore dell'albero: si ferma quando un nodo è puro o raggiunge un limite di pre-pruning, altrimenti prende lo split migliore e scende ricorsivamente in entrambi i figli.

```python
import random

class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, criterion="gini",
                 max_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.max_features = max_features
        self.tree = None
        self.feature_importances_ = None

    def fit(self, X, y):
        self.n_features = len(X[0])
        self.feature_importances_ = [0.0] * self.n_features
        self.n_samples = len(X)
        self.tree = self._build(X, y, depth=0)
        total = sum(self.feature_importances_)
        if total > 0:
            self.feature_importances_ = [
                fi / total for fi in self.feature_importances_
            ]

    def predict(self, X):
        return [self._predict_one(x, self.tree) for x in X]

    def _build(self, X, y, depth):
        if len(set(y)) == 1:
            return {"leaf": True, "value": y[0]}

        if self.max_depth is not None and depth >= self.max_depth:
            return self._make_leaf(y)

        if len(y) < self.min_samples_split:
            return self._make_leaf(y)

        best_feature, best_threshold, best_gain = self._best_split(X, y)

        if best_feature is None or best_gain <= 0:
            return self._make_leaf(y)

        left_X, left_y, right_X, right_y = self._split_data(
            X, y, best_feature, best_threshold
        )

        if len(left_y) < self.min_samples_leaf or len(right_y) < self.min_samples_leaf:
            return self._make_leaf(y)

        weight = len(y) / self.n_samples
        self.feature_importances_[best_feature] += weight * best_gain

        return {
            "leaf": False,
            "feature": best_feature,
            "threshold": best_threshold,
            "left": self._build(left_X, left_y, depth + 1),
            "right": self._build(right_X, right_y, depth + 1),
        }

    def _make_leaf(self, y):
        counts = {}
        for label in y:
            counts[label] = counts.get(label, 0) + 1
        return {"leaf": True, "value": max(counts, key=counts.get)}

    def _best_split(self, X, y):
        best_feature = None
        best_threshold = None
        best_gain = -1.0

        if self.max_features == "sqrt":
            k = max(1, int(math.sqrt(self.n_features)))
            feature_indices = random.sample(range(self.n_features), k)
        elif isinstance(self.max_features, int):
            if self.max_features < 1:
                raise ValueError("max_features must be at least 1 when given as an integer")
            k = min(self.max_features, self.n_features)
            feature_indices = random.sample(range(self.n_features), k)
        else:
            feature_indices = list(range(self.n_features))

        for feature_idx in feature_indices:
            values = sorted(set(X[i][feature_idx] for i in range(len(X))))
            if len(values) <= 1:
                continue

            for i in range(len(values) - 1):
                threshold = (values[i] + values[i + 1]) / 2.0
                left_y = [y[j] for j in range(len(X)) if X[j][feature_idx] <= threshold]
                right_y = [y[j] for j in range(len(X)) if X[j][feature_idx] > threshold]

                if len(left_y) < self.min_samples_leaf or len(right_y) < self.min_samples_leaf:
                    continue

                gain = information_gain(y, left_y, right_y, self.criterion)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    def _split_data(self, X, y, feature, threshold):
        left_X, left_y, right_X, right_y = [], [], [], []
        for i in range(len(X)):
            if X[i][feature] <= threshold:
                left_X.append(X[i])
                left_y.append(y[i])
            else:
                right_X.append(X[i])
                right_y.append(y[i])
        return left_X, left_y, right_X, right_y

    def _predict_one(self, x, node):
        if node["leaf"]:
            return node["value"]
        if x[node["feature"]] <= node["threshold"]:
            return self._predict_one(x, node["left"])
        return self._predict_one(x, node["right"])
```

### Passo 4: costruisci la classe RandomForest

Campionamento bootstrap, randomizzazione delle feature e voto a maggioranza.

```python
class RandomForest:
    def __init__(self, n_trees=100, max_depth=None,
                 min_samples_split=2, max_features="sqrt",
                 criterion="gini"):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.criterion = criterion
        self.trees = []

    def fit(self, X, y):
        n = len(X)
        for _ in range(self.n_trees):
            indices = [random.randint(0, n - 1) for _ in range(n)]
            X_boot = [X[i] for i in indices]
            y_boot = [y[i] for i in indices]
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                criterion=self.criterion,
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

    def predict(self, X):
        all_preds = [tree.predict(X) for tree in self.trees]
        predictions = []
        for i in range(len(X)):
            votes = {}
            for preds in all_preds:
                v = preds[i]
                votes[v] = votes.get(v, 0) + 1
            predictions.append(max(votes, key=votes.get))
        return predictions
```

Vedi `code/trees.py` per l'implementazione completa con tutti i metodi di supporto. `code/trees.ts` è un port in TypeScript con le stesse funzioni e le stesse demo. Eseguilo con `npx tsx code/trees.ts`.

## Usalo

Con scikit-learn, addestrare una random forest richiede tre righe:

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
print(f"Accuracy: {rf.score(X_test, y_test):.4f}")
print(f"Feature importances: {rf.feature_importances_}")
```

Nella pratica, i gradient boosted tree (XGBoost, LightGBM, CatBoost) sono spesso più forti delle random forest, perché costruiscono gli alberi in sequenza e ogni albero corregge gli errori dei precedenti. Ma le random forest sono più difficili da configurare male e non richiedono quasi nessuna regolazione degli iperparametri.

## Mettilo in produzione

Questa lezione produce `outputs/prompt-tree-interpreter.md` -- un prompt che interpreta gli split di un albero decisionale per gli stakeholder di business. Gli passi la struttura di un albero addestrato (profondità, feature, soglie di split, accuratezza) e lui traduce il modello in regole in linguaggio semplice, ordina le feature per importanza, segnala overfitting o leakage e consiglia i passi successivi. Usalo ogni volta che devi spiegare un modello basato su alberi a qualcuno che non legge codice.

## Esercizi

1. Addestra un singolo albero decisionale su un dataset 2D con 3 classi. Ripercorri a mano gli split e disegna i confini di decisione rettangolari. Confronta i confini con max_depth=2 e con max_depth=10.

2. Implementa lo split a riduzione della varianza per gli alberi di regressione. Genera $y = \sin(x) + \text{noise}$ per 200 punti e adatta il tuo albero di regressione. Traccia le previsioni costanti a tratti dell'albero rispetto alla curva vera.

3. Costruisci una random forest con 1, 5, 10, 50 e 200 alberi. Traccia l'accuratezza di addestramento e di test in funzione del numero di alberi. Osserva che l'accuratezza di test raggiunge un plateau ma non diminuisce (le foreste resistono all'overfitting).

4. Confronta impurità di Gini ed entropia come criteri di split su 5 dataset diversi. Misura accuratezza e profondità dell'albero. Nella maggior parte dei casi producono risultati quasi identici. Spiega perché.

5. Implementa la permutation importance. Confrontala con l'importanza MDI su un dataset in cui una feature è rumore casuale ma ha alta cardinalità. La MDI darà un rango alto alla feature di rumore. La permutation importance no.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Albero decisionale | "Un diagramma di flusso per le previsioni" | Un modello che suddivide lo spazio delle feature in regioni rettangolari imparando una sequenza di split if/else |
| Impurità di Gini | "Quanto è mescolato il nodo" | La probabilità di classificare male un campione casuale in un nodo. 0 = puro, 0.5 = impurità massima nel caso binario |
| Entropia | "Il disordine in un nodo" | Il contenuto informativo di un nodo. 0 = puro, 1.0 = incertezza massima nel caso binario. Viene dalla teoria dell'informazione |
| Information gain | "Quanto è buono uno split" | La riduzione di impurità dopo uno split. Il criterio greedy per scegliere gli split |
| Pre-pruning | "Fermare l'albero presto" | Interrompere presto la crescita dell'albero fissando soglie di profondità massima, campioni minimi o gain minimo |
| Post-pruning | "Potare l'albero dopo" | Far crescere l'albero completo, poi rimuovere i sottoalberi che non migliorano le prestazioni di validazione |
| Bagging | "Addestrare su sottoinsiemi casuali" | Bootstrap aggregating. Addestrare ogni modello su un diverso campione casuale con reinserimento |
| Random forest | "Un mucchio di alberi" | Ensemble di alberi decisionali, ciascuno addestrato su un campione bootstrap con sottoinsiemi casuali di feature a ogni split |
| Importanza delle feature (MDI) | "Quali feature contano" | La riduzione totale di impurità dovuta a ciascuna feature, sommata su tutti gli alberi e i nodi |
| Permutation importance | "Mescola e controlla" | Il calo di accuratezza quando i valori di una feature vengono mescolati a caso. Più affidabile della MDI per le feature rumorose |
| Riduzione della varianza | "La versione per la regressione dell'info gain" | L'analogo dell'information gain per gli alberi di regressione. Sceglie lo split che riduce di più la varianza del target |
| Campione bootstrap | "Campione casuale con ripetizioni" | Un campione casuale estratto con reinserimento dal dataset originale. Stessa dimensione, ma con duplicati |

## Letture consigliate

- [Breiman: Random Forests (2001)](https://link.springer.com/article/10.1023/A:1010933404324) - il paper originale sulle random forest
- [Grinsztajn et al.: Why do tree-based models still outperform deep learning on tabular data? (2022)](https://arxiv.org/abs/2207.08815) - un confronto rigoroso tra alberi e reti neurali su task tabellari
- [scikit-learn Decision Trees documentation](https://scikit-learn.org/stable/modules/tree.html) - guida pratica con strumenti di visualizzazione
- [XGBoost: A Scalable Tree Boosting System (Chen & Guestrin, 2016)](https://arxiv.org/abs/1603.02754) - il paper sul gradient boosting che domina Kaggle
