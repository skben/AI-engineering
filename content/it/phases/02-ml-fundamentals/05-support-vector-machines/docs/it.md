# Support Vector Machines

> Trova la strada più larga tra due classi. Questa è l'intera idea.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1 (Lessons 08 Optimization, 14 Norms and Distances, 18 Convex Optimization)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare da zero una SVM lineare usando la hinge loss e la discesa del gradiente sulla formulazione primale
- Spiegare il principio del margine massimo e individuare i support vector in un modello addestrato
- Confrontare i kernel lineare, polinomiale e RBF e spiegare come il kernel trick evita una mappatura esplicita in alta dimensione
- Valutare il compromesso, controllato dal parametro C, tra ampiezza del margine ed errori di classificazione

## Il problema

Hai due classi di punti dati e devi tracciare una retta (o un iperpiano) che le separi. Esistono infinite rette che funzionano. Quale scegliere?

Quella con il margine più grande. Il margine è la distanza tra il confine di decisione e i punti dati più vicini su ciascun lato. Un margine più ampio significa che il classificatore è più sicuro e generalizza meglio sui dati mai visti.

Da questa intuizione nascono le Support Vector Machines, uno degli algoritmi più eleganti dal punto di vista matematico nel ML. Le SVM sono state il metodo di classificazione dominante prima del deep learning e restano la scelta migliore per dataset piccoli, dati ad alta dimensionalità e problemi in cui serve un modello solido, ben compreso e con garanzie teoriche.

Le SVM si collegano direttamente alla Phase 1: l'ottimizzazione è convessa (Lesson 18), il margine si misura con le norme (Lesson 14) e il kernel trick sfrutta i prodotti scalari per gestire confini non lineari senza mai calcolare nello spazio ad alta dimensione.

## Il concetto

### Il classificatore a margine massimo

Dati linearmente separabili con etichette $y_i \in \lbrace -1, +1 \rbrace$ e vettori di feature $x_i$, vogliamo un iperpiano $w^T x + b = 0$ che separi le classi.

La distanza da un punto $x_i$ all'iperpiano è:

```math
\text{distance} = \frac{\lvert w^T x_i + b \rvert}{\lVert w \rVert}
```

Per un punto classificato correttamente: $y_i (w^T x_i + b) > 0$. Il margine è il doppio della distanza tra l'iperpiano e il punto più vicino su uno dei due lati.

```mermaid
graph LR
    subgraph Margin
        direction TB
        A["w^T x + b = +1"] ~~~ B["w^T x + b = 0"] ~~~ C["w^T x + b = -1"]
    end
    D["+ class points"] --> A
    E["- class points"] --> C
    B --- F["Decision boundary"]
```

Il problema di ottimizzazione:

```math
\begin{aligned}
\text{maximize} \quad & \frac{2}{\lVert w \rVert} \quad \text{(the margin width)} \\
\text{subject to} \quad & y_i (w^T x_i + b) \ge 1 \quad \text{for all } i
\end{aligned}
```

In modo equivalente (minimizzare $\lVert w \rVert^2$ è più facile da ottimizzare):

```math
\begin{aligned}
\text{minimize} \quad & \frac{1}{2} \lVert w \rVert^2 \\
\text{subject to} \quad & y_i (w^T x_i + b) \ge 1 \quad \text{for all } i
\end{aligned}
```

Questo è un programma quadratico convesso. Ha un'unica soluzione globale. I punti dati che stanno esattamente sui bordi del margine (dove $y_i (w^T x_i + b) = 1$) sono i support vector. Sono gli unici punti che determinano il confine di decisione. Sposta o rimuovi un qualsiasi punto che non sia un support vector e il confine non cambia.

### Support vector: i pochi punti critici

```mermaid
graph TD
    subgraph Classification
        SV1["Support Vector (+ class)<br>y(w'x+b) = 1"] --- DB["Decision Boundary<br>w'x+b = 0"]
        DB --- SV2["Support Vector (- class)<br>y(w'x+b) = 1"]
    end
    O1["Other + points<br>(do not affect boundary)"] -.-> SV1
    O2["Other - points<br>(do not affect boundary)"] -.-> SV2
```

La maggior parte dei punti di addestramento è irrilevante. Contano solo i support vector. Per questo le SVM sono efficienti in memoria in fase di predizione: ti basta conservare i support vector, non l'intero training set.

Il numero di support vector fornisce anche un limite superiore all'errore di generalizzazione. Meno support vector rispetto alla dimensione del dataset significa una generalizzazione migliore.

### Soft margin: gestire il rumore con il parametro C

I dati reali sono raramente perfettamente separabili. Alcuni punti possono trovarsi dalla parte sbagliata del confine, oppure dentro il margine. La formulazione a soft margin ammette queste violazioni introducendo le variabili di slack.

```math
\begin{aligned}
\text{minimize} \quad & \frac{1}{2} \lVert w \rVert^2 + C \sum_i \xi_i \\
\text{subject to} \quad & y_i (w^T x_i + b) \ge 1 - \xi_i \\
& \xi_i \ge 0 \quad \text{for all } i
\end{aligned}
```

La variabile di slack $\xi_i$ misura quanto il punto $i$ viola il margine. $C$ controlla il compromesso:

| Valore di $C$ | Comportamento |
|---------|----------|
| $C$ grande | Penalizza pesantemente le violazioni. Margine stretto, meno classificazioni errate. Overfitting |
| $C$ piccolo | Ammette più violazioni. Margine largo, più classificazioni errate. Underfitting |

$C$ è la forza di regolarizzazione, invertita. $C$ grande = meno regolarizzazione. $C$ piccolo = più regolarizzazione.

### Hinge loss: la funzione di loss delle SVM

La SVM a soft margin si può riscrivere come ottimizzazione senza vincoli:

```math
\text{minimize} \quad \frac{1}{2} \lVert w \rVert^2 + C \sum_i \max(0, 1 - y_i (w^T x_i + b))
```

Il termine $\max(0, 1 - y_i f(x_i))$ è la hinge loss. È zero quando il punto è classificato correttamente e oltre il margine. È lineare quando il punto è dentro il margine o è classificato in modo errato.

```
Hinge loss for a single point:

loss
  |
  | \
  |  \
  |   \
  |    \
  |     \_______________
  |
  +-----|-----|-------->  y * f(x)
       0     1

Zero loss when y*f(x) >= 1 (correctly classified, outside margin).
Linear penalty when y*f(x) < 1.
```

Confrontala con la logistic loss (regressione logistica):

```math
\begin{aligned}
\text{Hinge:} \quad & \max(0, 1 - y f(x)) && \text{Hard cutoff at margin} \\
\text{Logistic:} \quad & \log(1 + \exp(-y f(x))) && \text{Smooth, never exactly zero}
\end{aligned}
```

La hinge loss produce soluzioni sparse (solo i support vector danno un contributo diverso da zero). La logistic loss usa tutti i punti dati. Questo rende le SVM più efficienti in memoria in fase di predizione.

### Addestrare una SVM lineare con la discesa del gradiente

Puoi addestrare una SVM lineare con la discesa del gradiente sulla hinge loss più la regolarizzazione L2, senza risolvere il QP vincolato:

```math
\begin{aligned}
& L(w, b) = \frac{\lambda}{2} \lVert w \rVert^2 + \frac{1}{n} \sum_i \max(0, 1 - y_i (w^T x_i + b)) \\[6pt]
& \text{Gradient with respect to } w\text{:} \\
& \quad \text{If } y_i (w^T x_i + b) \ge 1\text{:} \quad \frac{\partial L}{\partial w} = \lambda w \\
& \quad \text{If } y_i (w^T x_i + b) < 1\text{:} \quad \frac{\partial L}{\partial w} = \lambda w - y_i x_i \\[6pt]
& \text{Gradient with respect to } b\text{:} \\
& \quad \text{If } y_i (w^T x_i + b) \ge 1\text{:} \quad \frac{\partial L}{\partial b} = 0 \\
& \quad \text{If } y_i (w^T x_i + b) < 1\text{:} \quad \frac{\partial L}{\partial b} = -y_i
\end{aligned}
```

Questa si chiama formulazione primale. Costa $O(n \cdot d)$ per epoch, dove $n$ è il numero di campioni e $d$ il numero di feature. Per dati grandi, sparsi e ad alta dimensionalità (classificazione di testo) è veloce.

### La formulazione duale e il kernel trick

Il duale lagrangiano del problema SVM (dalla Phase 1 Lesson 18, condizioni KKT) è:

```math
\begin{aligned}
\text{maximize} \quad & \sum_i \alpha_i - \frac{1}{2} \sum_{i,j} \alpha_i \alpha_j y_i y_j (x_i \cdot x_j) \\
\text{subject to} \quad & 0 \le \alpha_i \le C \\
& \sum_i \alpha_i y_i = 0
\end{aligned}
```

Il duale coinvolge solo i prodotti scalari $x_i \cdot x_j$ tra i punti dati. Questa è l'intuizione chiave. Sostituisci ogni prodotto scalare con una funzione kernel $K(x_i, x_j)$ e la SVM può apprendere confini non lineari senza mai calcolare esplicitamente la trasformazione.

```math
\begin{aligned}
\text{Linear kernel:} \quad & K(x, z) = x \cdot z \\
\text{Polynomial kernel:} \quad & K(x, z) = (x \cdot z + c)^d \\
\text{RBF (Gaussian):} \quad & K(x, z) = \exp(-\gamma \lVert x - z \rVert^2)
\end{aligned}
```

Il kernel RBF mappa i dati in uno spazio a dimensione infinita. I punti vicini nello spazio di input hanno un valore del kernel vicino a 1. I punti lontani hanno un valore vicino a 0. Può apprendere qualsiasi confine di decisione liscio.

```mermaid
graph LR
    subgraph "Input Space (not separable)"
        A["Data points in 2D<br>circular boundary"]
    end
    subgraph "Feature Space (separable)"
        B["Data points in higher dim<br>linear boundary"]
    end
    A -->|"Kernel trick<br>K(x,z) = phi(x).phi(z)"| B
```

Il kernel trick calcola il prodotto scalare nello spazio ad alta dimensione senza mai andarci. Per il kernel polinomiale di grado $d$ in $D$ dimensioni, lo spazio delle feature esplicito ha $O(D^d)$ dimensioni. Ma $K(x, z)$ si calcola in tempo $O(D)$.

### SVM per la regressione (SVR)

La Support Vector Regression adatta ai dati un tubo di ampiezza $\epsilon$. I punti dentro il tubo hanno loss zero. I punti fuori dal tubo sono penalizzati in modo lineare.

```math
\begin{aligned}
\text{minimize} \quad & \frac{1}{2} \lVert w \rVert^2 + C \sum_i (\xi_i + \xi_i^*) \\
\text{subject to} \quad & y_i - (w^T x_i + b) \le \epsilon + \xi_i \\
& (w^T x_i + b) - y_i \le \epsilon + \xi_i^* \\
& \xi_i, \xi_i^* \ge 0
\end{aligned}
```

Il parametro $\epsilon$ controlla l'ampiezza del tubo. Tubo più largo = meno support vector = adattamento più liscio. Tubo più stretto = più support vector = adattamento più aderente.

### Perché le SVM hanno perso contro il deep learning (e quando vincono ancora)

Le SVM hanno dominato il ML dalla fine degli anni '90 ai primi anni 2010. Il deep learning le ha superate per diversi motivi:

| Fattore | SVM | Deep learning |
|--------|------|---------------|
| Feature engineering | Lo richiedono | Apprende le feature |
| Scalabilità | $O(n^2)$ a $O(n^3)$ per il kernel | $O(n)$ per epoch con SGD |
| Immagini/testo/audio | Servono feature costruite a mano | Apprende dai dati grezzi |
| Dataset grandi (>100k) | Lente | Scalano bene |
| Accelerazione GPU | Beneficio limitato | Enorme velocizzazione |

Le SVM vincono ancora in queste situazioni:
- Dataset piccoli (da centinaia a poche migliaia di campioni)
- Dati sparsi ad alta dimensionalità (testo con feature TF-IDF)
- Quando servono garanzie matematiche (limiti sul margine)
- Quando il tempo di addestramento deve essere minimo (la SVM lineare è velocissima)
- Classificazione binaria con una chiara struttura di margine
- Rilevamento di anomalie (one-class SVM)

```figure
svm-margin
```

## Costruiscilo

### Passo 1: hinge loss e gradiente

Le fondamenta. Calcola la hinge loss per un batch e il suo gradiente.

```python
def hinge_loss(X, y, w, b):
    n = len(X)
    total_loss = 0.0
    for i in range(n):
        margin = y[i] * (dot(w, X[i]) + b)
        total_loss += max(0.0, 1.0 - margin)
    return total_loss / n
```

### Passo 2: SVM lineare con la discesa del gradiente

Si addestra minimizzando la hinge loss regolarizzata. Non serve alcun solver QP.

```python
class LinearSVM:
    def __init__(self, lr=0.001, lambda_param=0.01, n_epochs=1000):
        self.lr = lr
        self.lambda_param = lambda_param
        self.n_epochs = n_epochs
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        n_features = len(X[0])
        self.w = [0.0] * n_features
        self.b = 0.0

        for epoch in range(self.n_epochs):
            for i in range(len(X)):
                margin = y[i] * (dot(self.w, X[i]) + self.b)
                if margin >= 1:
                    self.w = [wj - self.lr * self.lambda_param * wj
                              for wj in self.w]
                else:
                    self.w = [wj - self.lr * (self.lambda_param * wj - y[i] * X[i][j])
                              for j, wj in enumerate(self.w)]
                    self.b -= self.lr * (-y[i])

    def predict(self, X):
        return [1 if dot(self.w, x) + self.b >= 0 else -1 for x in X]
```

### Passo 3: funzioni kernel

Implementa i kernel lineare, polinomiale e RBF.

```python
def linear_kernel(x, z):
    return dot(x, z)

def polynomial_kernel(x, z, degree=3, c=1.0):
    return (dot(x, z) + c) ** degree

def rbf_kernel(x, z, gamma=0.5):
    diff = [xi - zi for xi, zi in zip(x, z)]
    return math.exp(-gamma * dot(diff, diff))
```

### Passo 4: margine e identificazione dei support vector

Dopo l'addestramento, individua quali punti sono support vector e calcola l'ampiezza del margine.

```python
def find_support_vectors(X, y, w, b, tol=1e-3):
    support_vectors = []
    for i in range(len(X)):
        margin = y[i] * (dot(w, X[i]) + b)
        if abs(margin - 1.0) < tol:
            support_vectors.append(i)
    return support_vectors
```

Trovi l'implementazione completa con tutte le demo in `code/svm.py`.

## Usalo

Con scikit-learn:

```python
from sklearn.svm import SVC, LinearSVC, SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=1.0, gamma="scale")),
])
clf.fit(X_train, y_train)
print(f"Accuracy: {clf.score(X_test, y_test):.4f}")
print(f"Support vectors: {clf['svm'].n_support_}")
```

Importante: scala sempre le feature prima di addestrare una SVM. Le SVM sono sensibili alla scala delle feature perché il margine dipende da $\lVert w \rVert$, e feature non scalate distorcono la geometria.

Per dataset grandi usa `LinearSVC` (formulazione primale, $O(n \cdot d)$ per epoch, lineare in $n$) al posto di `SVC` (formulazione duale, $O(n^2)$ a $O(n^3){}$):

```python
from sklearn.svm import LinearSVC

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", LinearSVC(C=1.0, max_iter=10000)),
])
```

## Esercizi

1. Genera un dataset 2D linearmente separabile. Addestra la tua LinearSVM e individua i support vector. Verifica che i support vector siano i punti più vicini al confine di decisione.

2. Fai variare $C$ da 0.001 a 1000 su un dataset rumoroso. Disegna il confine di decisione per ogni valore di $C$. Osserva la transizione da margine largo (underfitting) a margine stretto (overfitting).

3. Crea un dataset in cui i confini tra le classi sono circolari (non lineari). Mostra che una SVM lineare fallisce. Calcola la matrice del kernel RBF e mostra che le classi diventano separabili nello spazio delle feature indotto dal kernel.

4. Confronta hinge loss e logistic loss sullo stesso dataset. Addestra una SVM lineare e una regressione logistica. Conta quanti punti di addestramento contribuiscono al confine di decisione di ciascun modello (support vector contro tutti i punti).

5. Implementa la SVR (loss epsilon-insensibile). Adattala a $y = \sin(x) + \text{noise}$. Disegna il tubo epsilon attorno alle predizioni ed evidenzia i support vector (i punti fuori dal tubo).

## Termini chiave

| Termine | Cosa significa davvero |
|------|----------------------|
| Support vectors | I punti di addestramento più vicini al confine di decisione. Gli unici punti che determinano l'iperpiano |
| Margin | La distanza tra il confine di decisione e i support vector più vicini. Le SVM la massimizzano |
| Hinge loss | $\max(0, 1 - y f(x))$. Zero quando il punto è classificato correttamente e fuori dal margine. Altrimenti penalità lineare |
| C parameter | Compromesso tra ampiezza del margine ed errori di classificazione. $C$ grande = margine stretto, $C$ piccolo = margine largo |
| Soft margin | Formulazione della SVM che ammette violazioni del margine tramite variabili di slack. Gestisce dati non separabili |
| Kernel trick | Calcolare i prodotti scalari in uno spazio di feature ad alta dimensione senza mappare esplicitamente in quello spazio |
| Linear kernel | $K(x, z) = x \cdot z$. Equivale al normale prodotto scalare. Per dati linearmente separabili |
| RBF kernel | $K(x, z) = \exp(-\gamma \Vert x-z \Vert^2)$. Mappa in dimensione infinita. Apprende qualsiasi confine liscio |
| Polynomial kernel | $K(x, z) = (x \cdot z + c)^d$. Mappa in uno spazio di feature di combinazioni polinomiali |
| Dual formulation | Riformulazione del problema SVM che dipende solo dai prodotti scalari tra i punti dati. Abilita i kernel |
| SVR | Support Vector Regression. Adatta ai dati un tubo epsilon. I punti dentro il tubo hanno loss zero |
| Slack variables | $\xi_i$: misura quanto un punto viola il margine. Zero per i punti classificati correttamente fuori dal margine |
| Maximum margin | Il principio di scegliere l'iperpiano che massimizza la distanza dai punti più vicini di ciascuna classe |

## Letture consigliate

- [Vapnik: The Nature of Statistical Learning Theory (1995)](https://link.springer.com/book/10.1007/978-1-4757-3264-1) - il testo fondamentale sulle SVM e sulla teoria statistica dell'apprendimento
- [Cortes & Vapnik: Support-vector networks (1995)](https://link.springer.com/article/10.1007/BF00994018) - il paper originale sulle SVM
- [Platt: Sequential Minimal Optimization (1998)](https://www.microsoft.com/en-us/research/publication/sequential-minimal-optimization-a-fast-algorithm-for-training-support-vector-machines/) - l'algoritmo SMO che ha reso pratico l'addestramento delle SVM
- [scikit-learn SVM documentation](https://scikit-learn.org/stable/modules/svm.html) - guida pratica con dettagli di implementazione
- [LIBSVM: A Library for Support Vector Machines](https://www.csie.ntu.edu.tw/~cjlin/libsvm/) - la libreria C++ alla base della maggior parte delle implementazioni di SVM
