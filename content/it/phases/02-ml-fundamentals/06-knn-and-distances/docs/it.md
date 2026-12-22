# K-Nearest Neighbors and Distances

> Memorizza tutto. Predici guardando i vicini. L'algoritmo più semplice che funziona davvero.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1 (Lesson 14 Norms and Distances)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare da zero la classificazione e la regressione KNN con K configurabile e voto pesato per distanza
- Confrontare le metriche di distanza L1, L2, coseno e Minkowski e scegliere quella adatta a un dato tipo di dati
- Spiegare la maledizione della dimensionalità e mostrare perché il KNN peggiora negli spazi ad alta dimensionalità
- Costruire un KD-tree per la ricerca efficiente dei vicini più prossimi e analizzare quando supera la ricerca a forza bruta

## Il problema

Hai un dataset. Arriva un nuovo punto dati. Devi classificarlo o predirne il valore. Invece di apprendere parametri dai dati (come nella regressione lineare o nelle SVM), trovi semplicemente i K punti di addestramento più vicini al nuovo punto e li lasci votare.

Questo è il K-nearest neighbors. Non c'è una fase di addestramento. Non ci sono parametri da apprendere. Non c'è nessuna funzione di loss da minimizzare. Memorizzi l'intero training set e calcoli le distanze al momento della predizione.

Sembra troppo semplice per funzionare. Ma il KNN è sorprendentemente competitivo in molti problemi, soprattutto con dataset di dimensione piccola o media, e capirlo a fondo rivela concetti fondamentali: la scelta della metrica di distanza (che si collega alla Phase 1 Lesson 14), la maledizione della dimensionalità e la differenza tra apprendimento lazy ed eager.

Il KNN compare ovunque nell'AI moderna, sotto altri nomi. I database vettoriali fanno ricerca KNN sugli embedding. La retrieval-augmented generation (RAG) trova i K chunk di documento più vicini. I sistemi di raccomandazione trovano utenti o elementi simili. L'algoritmo è lo stesso. Cambiano la scala e le strutture dati.

## Il concetto

### Come funziona il KNN

Dato un dataset di punti etichettati e un nuovo punto di query:

1. Calcola la distanza dalla query a ogni punto del dataset
2. Ordina per distanza
3. Prendi i K punti più vicini
4. Per la classificazione: voto di maggioranza tra i K vicini
5. Per la regressione: media (o media pesata) dei valori dei K vicini

```mermaid
graph TD
    Q["Query point ?"] --> D["Compute distances<br>to all training points"]
    D --> S["Sort by distance"]
    S --> K["Select K nearest"]
    K --> C{"Classification<br>or Regression?"}
    C -->|Classification| V["Majority vote"]
    C -->|Regression| A["Average values"]
    V --> P["Prediction"]
    A --> P
```

Questo è l'intero algoritmo. Niente fitting. Niente discesa del gradiente. Niente epoch.

### Scegliere K

K è l'unico iperparametro. Controlla il compromesso bias-varianza:

| K | Comportamento |
|---|----------|
| $K = 1$ | Il confine di decisione segue ogni punto. Errore di addestramento zero. Varianza alta. Overfitting |
| K piccolo (3-5) | Sensibile alla struttura locale. Può catturare confini complessi |
| K grande | Confini più lisci. Più robusto al rumore. Può andare in underfitting |
| $K = N$ | Predice la classe di maggioranza per ogni punto. Bias massimo |

Un punto di partenza comune è $K = \sqrt{N}$ per un dataset di $N$ punti. Usa un K dispari nella classificazione binaria per evitare i pareggi.

```mermaid
graph LR
    subgraph "K=1 (overfitting)"
        A["Jagged boundary<br>follows every point"]
    end
    subgraph "K=15 (good)"
        B["Smooth boundary<br>captures true pattern"]
    end
    subgraph "K=N (underfitting)"
        C["Flat boundary<br>predicts majority class"]
    end
    A -->|"increase K"| B -->|"increase K"| C
```

### Metriche di distanza

La funzione di distanza definisce che cosa significa "vicino". Metriche diverse producono vicini diversi e quindi predizioni diverse.

**L2 (euclidea)** è quella predefinita. Distanza in linea retta.

```math
d(a, b) = \sqrt{\sum_i (a_i - b_i)^2}
```

È sensibile alla scala delle feature. Standardizza sempre le feature prima di usare L2 con il KNN.

**L1 (Manhattan)** somma le differenze assolute. È più robusta agli outlier rispetto a L2, perché non eleva al quadrato le differenze.

```math
d(a, b) = \sum_i \lvert a_i - b_i \rvert
```

**La distanza coseno** misura l'angolo tra i vettori, ignorandone la lunghezza. È essenziale per testo ed embedding.

```math
d(a, b) = 1 - \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}
```

**Minkowski** generalizza L1 e L2 con il parametro $p$.

```math
\begin{aligned}
& d(a, b) = \left( \sum_i \lvert a_i - b_i \rvert^p \right)^{1/p} \\[6pt]
& p=1\text{: Manhattan} \\
& p=2\text{: Euclidean} \\
& p \to \infty\text{: Chebyshev (max absolute difference)}
\end{aligned}
```

La metrica da usare dipende dai dati:

| Tipo di dati | Metrica migliore | Perché |
|-----------|------------|-----|
| Feature numeriche, scala simile | L2 (euclidea) | Predefinita, funziona per dati spaziali |
| Feature numeriche, con outlier | L1 (Manhattan) | Robusta, non amplifica le differenze grandi |
| Embedding di testo | Coseno | La lunghezza è rumore, la direzione è significato |
| Dati sparsi ad alta dimensionalità | Coseno o L1 | L2 soffre della maledizione della dimensionalità |
| Tipi misti | Distanza personalizzata | Combina metriche diverse per tipo di feature |

### KNN pesato

Il KNN standard dà lo stesso peso a tutti i K vicini. Ma un vicino a distanza 0.1 dovrebbe contare più di uno a distanza 5.0.

Il **KNN pesato per distanza** pesa ogni vicino in modo inversamente proporzionale alla distanza:

```math
\begin{aligned}
& \text{weight}_i = \frac{1}{\text{distance}_i + \epsilon} \\[6pt]
& \text{For classification: weighted vote} \\
& \text{For regression: weighted average} = \frac{\sum_i w_i y_i}{\sum_i w_i}
\end{aligned}
```

$\epsilon$ evita la divisione per zero quando un punto di query coincide esattamente con un punto di addestramento.

Il KNN pesato è meno sensibile alla scelta di K, perché i vicini lontani contribuiscono comunque pochissimo.

### La maledizione della dimensionalità

Le prestazioni del KNN peggiorano in alta dimensione. Non è una preoccupazione vaga. È un fatto matematico.

**Problema 1: le distanze convergono.** Al crescere della dimensionalità, il rapporto tra distanza massima e distanza minima tende a 1. Tutti i punti diventano ugualmente "lontani" dalla query.

```
In d dimensions, for random uniform points:

d=2:    max_dist / min_dist = varies widely
d=100:  max_dist / min_dist ~ 1.01
d=1000: max_dist / min_dist ~ 1.001

When all distances are nearly equal, "nearest" is meaningless.
```

**Problema 2: il volume esplode.** Per catturare K vicini entro una frazione fissa dei dati, devi estendere il raggio di ricerca fino a coprire una frazione molto più grande dello spazio delle feature. Il "vicinato" in alta dimensione abbraccia la maggior parte dello spazio.

**Problema 3: dominano gli angoli.** In un ipercubo unitario in d dimensioni, la maggior parte del volume si concentra vicino agli angoli, non al centro. Una sfera inscritta nel cubo contiene una frazione del volume che svanisce al crescere di d.

Conseguenza pratica: il KNN funziona bene fino a circa 20-50 feature. Oltre, serve una riduzione della dimensionalità (PCA, UMAP, t-SNE) prima di applicare il KNN, oppure strutture di ricerca ad albero che sfruttino la dimensionalità intrinseca più bassa dei dati.

### KD-tree: ricerca veloce dei vicini più prossimi

Il KNN a forza bruta calcola la distanza dalla query a ogni punto di addestramento. Costa $O(n \cdot d)$ per query. Per dataset grandi è troppo lento.

Un KD-tree partiziona ricorsivamente lo spazio lungo gli assi delle feature. A ogni livello divide lungo una dimensione sul valore mediano.

```mermaid
graph TD
    R["Split on x1 at 5.0"] -->|"x1 <= 5.0"| L["Split on x2 at 3.0"]
    R -->|"x1 > 5.0"| RR["Split on x2 at 7.0"]
    L -->|"x2 <= 3.0"| LL["Leaf: 3 points"]
    L -->|"x2 > 3.0"| LR["Leaf: 4 points"]
    RR -->|"x2 <= 7.0"| RL["Leaf: 2 points"]
    RR -->|"x2 > 7.0"| RRR["Leaf: 5 points"]
```

Per trovare il vicino più prossimo, si scende nell'albero fino alla foglia che contiene la query, poi si torna indietro (backtracking) e si controllano le partizioni vicine solo se potrebbero contenere punti più vicini.

Tempo medio di query: $O(\log n)$ in bassa dimensione. Ma i KD-tree degradano a $O(n)$ in alta dimensione ($d > 20$), perché il backtracking elimina sempre meno rami.

### Ball tree: meglio per dimensioni moderate

I ball tree partizionano i dati in ipersfere annidate invece che in riquadri allineati agli assi. Ogni nodo definisce una sfera (centro + raggio) che contiene tutti i punti di quel sottoalbero.

Vantaggi rispetto ai KD-tree:
- Funzionano meglio in dimensioni moderate (fino a ~50)
- Gestiscono strutture non allineate agli assi
- Volumi di contenimento più stretti significano più rami scartati durante la ricerca

Sia i KD-tree sia i ball tree sono algoritmi esatti. Per la ricerca davvero su larga scala (milioni di punti, centinaia di dimensioni) si usano invece i metodi di ricerca approssimata dei vicini (HNSW, IVF, product quantization). Sono trattati nella Phase 1 Lesson 14.

### Apprendimento lazy contro apprendimento eager

Il KNN è un lazy learner: non fa nulla in fase di addestramento e tutto il lavoro in fase di predizione. La maggior parte degli altri algoritmi (regressione lineare, SVM, reti neurali) sono eager learner: fanno molto calcolo in addestramento per costruire un modello compatto, e poi le predizioni sono veloci.

| Aspetto | Lazy (KNN) | Eager (SVM, rete neurale) |
|--------|------------|------------------------|
| Tempo di addestramento | $O(1)$ si memorizzano solo i dati | $O(n \cdot \text{epochs})$ |
| Tempo di predizione | $O(n \cdot d)$ per query | $O(d)$ o $O(\text{parameters})$ |
| Memoria in predizione | Si conserva l'intero training set | Si conservano solo i parametri del modello |
| Adattamento a nuovi dati | Aggiungi punti all'istante | Riaddestri il modello |
| Confine di decisione | Implicito, calcolato al volo | Esplicito, fisso dopo l'addestramento |

L'apprendimento lazy è ideale quando:
- Il dataset cambia spesso (aggiungi o rimuovi punti senza riaddestrare)
- Servono predizioni per pochissime query
- Vuoi un tempo di addestramento nullo
- Il dataset è abbastanza piccolo da rendere veloce la ricerca a forza bruta

### KNN per la regressione

Invece del voto di maggioranza, il KNN per la regressione fa la media dei valori target dei K vicini.

```math
\begin{aligned}
& \text{prediction} = \frac{1}{K} \sum_{i \in K \text{ nearest neighbors}} y_i \\[6pt]
& \text{Or with distance weighting:} \\
& \text{prediction} = \frac{\sum_i w_i y_i}{\sum_i w_i} \quad \text{where } w_i = \frac{1}{\text{distance}_i + \epsilon}
\end{aligned}
```

La regressione KNN produce predizioni costanti a tratti (o lisce a tratti con la pesatura). Non può estrapolare oltre l'intervallo dei dati di addestramento. Se i target di addestramento stanno tutti tra 0 e 100, il KNN non predirà mai 200.

```figure
knn-smoothness
```

## Costruiscilo

### Passo 1: funzioni di distanza

Implementa le distanze L1, L2, coseno e Minkowski. Si collegano direttamente alla Phase 1 Lesson 14.

```python
import math

def l2_distance(a, b):
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))

def l1_distance(a, b):
    return sum(abs(ai - bi) for ai, bi in zip(a, b))

def cosine_distance(a, b):
    dot_val = sum(ai * bi for ai, bi in zip(a, b))
    norm_a = math.sqrt(sum(ai ** 2 for ai in a))
    norm_b = math.sqrt(sum(bi ** 2 for bi in b))
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return 1.0 - dot_val / (norm_a * norm_b)

def minkowski_distance(a, b, p=2):
    if p == float('inf'):
        return max(abs(ai - bi) for ai, bi in zip(a, b))
    return sum(abs(ai - bi) ** p for ai, bi in zip(a, b)) ** (1 / p)
```

### Passo 2: classificatore e regressore KNN

Costruisci il KNN completo con K configurabile, metrica di distanza e pesatura per distanza opzionale.

```python
class KNN:
    def __init__(self, k=5, distance_fn=l2_distance, weighted=False,
                 task="classification"):
        self.k = k
        self.distance_fn = distance_fn
        self.weighted = weighted
        self.task = task
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        return [self._predict_one(x) for x in X]
```

### Passo 3: KD-tree per la ricerca efficiente

Costruisci da zero un KD-tree che divide ricorsivamente sulla mediana di ogni dimensione.

```python
class KDTree:
    def __init__(self, X, indices=None, depth=0):
        # Recursively partition the data
        self.axis = depth % len(X[0])
        # Split on median of the current axis
        ...

    def query(self, point, k=1):
        # Traverse to leaf, then backtrack
        ...
```

Trovi l'implementazione completa con tutti i metodi di supporto e le demo in `code/knn.py`. `code/knn.ts` è un port in TypeScript con le stesse funzioni e le stesse demo. Eseguilo con `npx tsx code/knn.ts`.

### Passo 4: scalatura delle feature

Il KNN richiede la scalatura delle feature perché le distanze sono sensibili alla grandezza delle feature. Una feature che va da 0 a 1000 domina una feature che va da 0 a 1.

```python
def standardize(X):
    n = len(X)
    d = len(X[0])
    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    stds = [
        max(1e-10, (sum((X[i][j] - means[j]) ** 2 for i in range(n)) / n) ** 0.5)
        for j in range(d)
    ]
    return [[((X[i][j] - means[j]) / stds[j]) for j in range(d)] for i in range(n)], means, stds
```

## Usalo

Con scikit-learn:

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5, metric="euclidean")),
])
clf.fit(X_train, y_train)
print(f"Accuracy: {clf.score(X_test, y_test):.4f}")
```

Scikit-learn usa automaticamente KD-tree o ball tree quando il dataset è abbastanza grande e la dimensionalità abbastanza bassa. Per i dati ad alta dimensionalità ricade sulla forza bruta. Puoi controllarlo con il parametro `algorithm`.

Per la ricerca dei vicini più prossimi su larga scala (milioni di vettori) usa FAISS, Annoy o un database vettoriale:

```python
import faiss

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
distances, indices = index.search(query_vectors, k=5)
```

## Esercizi

1. Implementa la classificazione KNN su un dataset 2D con 3 classi. Disegna il confine di decisione per $K=1$, $K=5$, $K=15$ e $K=N$. Osserva la transizione dall'overfitting all'underfitting.

2. Genera 1000 punti casuali in 2, 5, 10, 50, 100 e 500 dimensioni. Per ogni dimensionalità calcola il rapporto tra la massima e la minima distanza a coppie. Disegna il grafico rapporto contro dimensionalità per visualizzare la maledizione della dimensionalità.

3. Confronta le distanze L1, L2 e coseno per il KNN su un problema di classificazione di testo (usa vettori TF-IDF). Quale metrica dà l'accuratezza migliore? Perché il coseno tende a vincere sul testo?

4. Implementa un KD-tree e misura il tempo di query contro la forza bruta per dataset da 1k, 10k e 100k punti in 2D, 10D e 50D. A quale dimensionalità il KD-tree smette di essere più veloce della forza bruta?

5. Costruisci un regressore KNN pesato per $y = \sin(x) + \text{noise}$. Confrontalo con il KNN non pesato per $K=3, 10, 30$. Mostra che la pesatura produce predizioni più lisce, soprattutto per K grande.

## Termini chiave

| Termine | Cosa significa davvero |
|------|----------------------|
| K-nearest neighbors | Algoritmo non parametrico che predice trovando i K punti di addestramento più vicini a una query |
| Lazy learning | Nessun calcolo in fase di addestramento. Tutto il lavoro avviene in predizione. Il KNN è l'esempio canonico |
| Eager learning | Molto calcolo in addestramento per costruire un modello compatto. La maggior parte degli algoritmi di ML è eager |
| Curse of dimensionality | In alta dimensione le distanze convergono e i vicinati si espandono fino a coprire quasi tutto lo spazio, rendendo inefficace il KNN |
| KD-tree | Albero binario che partiziona ricorsivamente lo spazio lungo gli assi delle feature. Query in $O(\log n)$ in bassa dimensione |
| Ball tree | Albero di ipersfere annidate. Funziona meglio dei KD-tree in dimensioni moderate (fino a ~50) |
| Weighted KNN | Vicini pesati in modo inversamente proporzionale alla distanza. I vicini più prossimi influenzano di più la predizione |
| Feature scaling | Normalizzare le feature in intervalli comparabili. Necessario per i metodi basati sulla distanza come il KNN |
| Majority vote | Classificazione che conta quale classe è più frequente tra i K vicini |
| Brute force search | Calcolare la distanza da ogni punto di addestramento. $O(n \cdot d)$ per query. Esatta ma lenta per $n$ grande |
| Approximate nearest neighbor | Algoritmi (HNSW, LSH, IVF) che trovano punti approssimativamente più vicini molto più in fretta della ricerca esatta |
| Voronoi diagram | La partizione dello spazio in cui ogni regione contiene tutti i punti più vicini a un punto di addestramento che a qualsiasi altro. Il KNN con $K=1$ produce confini di Voronoi |

## Letture consigliate

- [Cover & Hart: Nearest Neighbor Pattern Classification (1967)](https://ieeexplore.ieee.org/document/1053964) - il paper fondamentale sul KNN, che dimostra che il suo tasso di errore è al massimo il doppio di quello ottimo di Bayes
- [Friedman, Bentley, Finkel: An Algorithm for Finding Best Matches in Logarithmic Expected Time (1977)](https://dl.acm.org/doi/10.1145/355744.355745) - il paper originale sul KD-tree
- [Beyer et al.: When Is "Nearest Neighbor" Meaningful? (1999)](https://link.springer.com/chapter/10.1007/3-540-49257-7_15) - analisi formale della maledizione della dimensionalità per il vicino più prossimo
- [scikit-learn Nearest Neighbors documentation](https://scikit-learn.org/stable/modules/neighbors.html) - guida pratica con la scelta dell'algoritmo
- [FAISS: A Library for Efficient Similarity Search](https://github.com/facebookresearch/faiss) - la libreria di Meta per la ricerca approssimata dei vicini su scala di miliardi
