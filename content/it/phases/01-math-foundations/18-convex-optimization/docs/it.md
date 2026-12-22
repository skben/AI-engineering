# Ottimizzazione convessa

> I problemi convessi hanno una sola valle. Le reti neurali ne hanno milioni. Conoscere la differenza conta.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lessons 04 (Calculus for ML), 08 (Optimization)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Verificare se una funzione è convessa usando la definizione, la derivata seconda e il criterio dell'Hessiana
- Implementare il metodo di Newton e confrontare la sua convergenza quadratica con la discesa del gradiente
- Risolvere problemi di ottimizzazione vincolata con i moltiplicatori di Lagrange e interpretare le condizioni KKT
- Spiegare perché i paesaggi di loss delle reti neurali non sono convessi e SGD trova comunque buone soluzioni

## Il problema

La lezione 08 ti ha insegnato la discesa del gradiente, il momentum e Adam. Questi ottimizzatori scendono in discesa su qualsiasi superficie. Però non offrono garanzie. La discesa del gradiente su un paesaggio non convesso può finire in un cattivo minimo locale, bloccarsi su un punto di sella oppure oscillare all'infinito. L'hai usata comunque, perché le reti neurali non sono convesse e non esiste un'alternativa.

Molti problemi del machine learning, però, sono convessi. Regressione lineare, regressione logistica, SVM, LASSO, ridge regression. Per questi esiste qualcosa di più forte: un'ottimizzazione con garanzie matematiche. Un problema convesso non ha valli ingannevoli: ogni minimo locale è un minimo globale. Per una funzione convessa liscia che ha un minimo, la discesa del gradiente con un passo adatto converge a quel minimo. Niente riavvii. Niente schedule del learning rate. Niente preghiere.

Capire la convessità ti dà tre cose. Primo, ti dice quando il tuo problema è facile (convesso) e quando è difficile (non convesso). Secondo, ti dà strumenti più veloci, come il metodo di Newton per i problemi convessi. Terzo, spiega concetti che ricorrono in tutto il ML: la regolarizzazione come vincolo, la dualità nelle SVM e il motivo per cui il deep learning funziona pur violando tutte le belle proprietà che la convessità garantisce.

## Il concetto

### Insiemi convessi

Un insieme $S$ è convesso se, presi due punti qualsiasi in $S$, il segmento che li unisce sta interamente in $S$.

| Insiemi convessi | Non convessi |
|---|---|
| **Rettangolo**: due punti interni qualsiasi si possono collegare con un segmento che resta all'interno | **Stella/mezzaluna**: un segmento tra due punti interni può uscire dall'insieme |
| **Triangolo**: la stessa proprietà vale per tutti i punti interni | **Ciambella/anello**: il buco fa sì che alcuni segmenti escano dall'insieme |
| Il segmento tra due punti qualsiasi resta dentro l'insieme | Il segmento tra alcune coppie di punti esce dall'insieme |

Test formale: per qualsiasi coppia di punti $x, y$ in $S$ e qualsiasi $t \in [0, 1]$, anche il punto $tx + (1-t)y$ sta in $S$.

Esempi di insiemi convessi:
- Una retta, un piano, tutto $\mathbb{R}^n$
- Una palla (cerchio, sfera, ipersfera)
- Un semispazio: $\lbrace x : a^T x \le b \rbrace$
- L'intersezione di un numero qualsiasi di insiemi convessi

Esempi di insiemi non convessi:
- Una ciambella (anello)
- L'unione di due cerchi disgiunti
- Qualsiasi insieme con una "rientranza" o un "buco"

### Funzioni convesse

Una funzione $f$ è convessa se il suo dominio è un insieme convesso e, per due punti qualsiasi $x, y$ del dominio e qualsiasi $t \in [0, 1]$:

```math
f(tx + (1-t)y) \le t f(x) + (1-t) f(y)
```

Geometricamente: il segmento tra due punti qualsiasi del grafico sta sopra il grafico o su di esso.

| Proprietà | Funzione convessa | Funzione non convessa |
|---|---|---|
| **Test del segmento** | Il segmento tra due punti qualsiasi del grafico sta **sopra o sulla** curva | Il segmento tra alcuni punti del grafico scende **sotto** la curva |
| **Forma** | Un'unica conca/valle curvata verso l'alto | Più picchi e valli con curvatura mista |
| **Minimi locali** | Ogni minimo locale è il minimo globale | Possono esistere più minimi locali a quote diverse |

Funzioni convesse comuni:
- $f(x) = x^2$ (parabola)
- $f(x) = \lvert x \rvert$ (valore assoluto)
- $f(x) = e^x$ (esponenziale)
- $f(x) = \max(0, x)$ (ReLU, pur essendo lineare a tratti)
- $f(x) = -\log(x)$ per $x > 0$ (logaritmo negativo)
- Qualsiasi funzione lineare $f(x) = a^T x + b$ (sia convessa sia concava)

### Verificare la convessità

Tre test pratici, dal più semplice al più rigoroso.

**Test 1: test della derivata seconda (1D).** Se $f''(x) \ge 0$ per ogni $x$, allora $f$ è convessa.

- $f(x) = x^2$: $f''(x) = 2 \ge 0$. Convessa.
- $f(x) = x^3$: $f''(x) = 6x$. Negativa per $x < 0$. Non convessa.
- $f(x) = e^x$: $f''(x) = e^x > 0$. Convessa.

**Test 2: test dell'Hessiana (più variabili).** Se la matrice Hessiana $H(x)$ è semidefinita positiva per ogni $x$, allora $f$ è convessa. L'Hessiana è la matrice delle derivate parziali seconde.

**Test 3: test della definizione.** Verifica direttamente la disuguaglianza $f(tx + (1-t)y) \le t f(x) + (1-t) f(y)$. È utile per le funzioni le cui derivate sono difficili da calcolare.

### Perché la convessità conta

Il teorema centrale dell'ottimizzazione convessa:

**Per una funzione convessa, ogni minimo locale è un minimo globale.**

Questo significa che la discesa del gradiente non può restare intrappolata in un cattivo minimo locale. Ogni minimo che può raggiungere ha la stessa loss. Per una funzione convessa liscia che ha un minimo, la discesa del gradiente con un passo adatto converge sicuramente al valore ottimo.

```mermaid
graph LR
    subgraph "Convex: ONE answer"
        direction TB
        C1["Loss surface has no false valleys"] --> C2["Gradient descent with a suitable step converges to the global minimum"]
    end
    subgraph "Non-convex: MANY traps"
        direction TB
        N1["Loss surface has multiple valleys and peaks"] --> N2["Gradient descent may get stuck in a local minimum"]
        N2 --> N3["Global minimum might be missed"]
    end
```

Conseguenze:
- Non servono riavvii casuali
- Non servono schedule sofisticati del learning rate
- Si possono dimostrare risultati di convergenza (la velocità dipende dalle proprietà della funzione)
- La soluzione è unica (a meno di regioni piatte)

### Convesso e non convesso nel ML

| Problema | Convesso? | Perché |
|---------|---------|-----|
| Regressione lineare (MSE) | Sì | La loss è quadratica nei pesi |
| Regressione logistica | Sì | La log-loss è convessa nei pesi |
| SVM (hinge loss) | Sì | Massimo di funzioni lineari |
| LASSO (regressione L1) | Sì | La somma di funzioni convesse è convessa |
| Ridge regression (L2) | Sì | Quadratica + quadratica = convessa |
| Rete neurale (qualsiasi loss) | No | Le attivazioni non lineari creano un paesaggio non convesso |
| Clustering k-means | No | Passo di assegnazione discreto |
| Fattorizzazione di matrici | No | Prodotto di incognite |

I modelli lineari con loss convesse sono convessi. Nel momento in cui aggiungi layer nascosti con attivazioni non lineari, la convessità si rompe.

### La matrice Hessiana

L'Hessiana $H$ di una funzione $f: \mathbb{R}^n \to \mathbb{R}$ è la matrice $n \times n$ delle derivate parziali seconde.

```math
H_{ij} = \frac{\partial^2 f}{\partial x_i \, \partial x_j}
```

Per $f(x, y) = x^2 + 3xy + y^2$:

```math
\begin{gathered}
\begin{aligned}
\frac{\partial f}{\partial x} &= 2x + 3y & \frac{\partial^2 f}{\partial x^2} &= 2 & \frac{\partial^2 f}{\partial x \, \partial y} &= 3 \\
\frac{\partial f}{\partial y} &= 3x + 2y & \frac{\partial^2 f}{\partial y \, \partial x} &= 3 & \frac{\partial^2 f}{\partial y^2} &= 2
\end{aligned} \\[8pt]
H = \begin{bmatrix} 2 & 3 \\ 3 & 2 \end{bmatrix}
\end{gathered}
```

L'Hessiana ti dice com'è la curvatura:
- Autovalori tutti positivi: la funzione curva verso l'alto in ogni direzione (convessa in quel punto)
- Autovalori tutti negativi: curva verso il basso in ogni direzione (concava, un massimo locale)
- Segni misti: punto di sella (curva verso l'alto in alcune direzioni e verso il basso in altre)
- Autovalore nullo: piatta in quella direzione (degenere)

Per la convessità, l'Hessiana deve essere semidefinita positiva (tutti gli autovalori $\ge 0$) ovunque, non solo in un punto.

### Il metodo di Newton

La discesa del gradiente usa informazione del primo ordine (il gradiente). Il metodo di Newton usa informazione del secondo ordine (l'Hessiana). Costruisce un'approssimazione quadratica nel punto corrente e salta direttamente al minimo di quella quadratica.

```math
\begin{aligned}
\text{Update rule:} \quad & x_{\text{new}} = x - H^{-1} \cdot \text{gradient} \\
\text{Compare to gradient descent:} \quad & x_{\text{new}} = x - \text{lr} \cdot \text{gradient}
\end{aligned}
```

Il metodo di Newton sostituisce il learning rate scalare con l'inversa dell'Hessiana. In questo modo adatta automaticamente ampiezza e direzione del passo alla curvatura locale.

```mermaid
graph TD
    subgraph "Gradient Descent"
        GD1["Start"] --> GD2["Step 1"]
        GD2 --> GD3["Step 2"]
        GD3 --> GD4["..."]
        GD4 --> GD5["Step ~500: Converged"]
        GD_note["Follows gradient blindly — many small steps"]
    end
    subgraph "Newton's Method"
        NM1["Start"] --> NM2["Step 1"]
        NM2 --> NM3["..."]
        NM3 --> NM4["Step ~5: Converged"]
        NM_note["Uses curvature for optimal steps"]
    end
```

Vantaggi:
- Convergenza quadratica vicino al minimo (l'errore si eleva al quadrato a ogni passo)
- Nessun learning rate da regolare
- Invarianza di scala (funziona indipendentemente da come parametrizzi il problema)

Svantaggi:
- Calcolare l'Hessiana costa $O(n^2)$ in memoria e $O(n^3)$ per invertirla
- Per una rete neurale con 1 milione di pesi, sono $10^{12}$ elementi e $10^{18}$ operazioni
- Non è praticabile per il deep learning

### Ottimizzazione vincolata

Ottimizzazione non vincolata: minimizzare $f(x)$ su tutti gli $x$.
Ottimizzazione vincolata: minimizzare $f(x)$ rispettando dei vincoli.

I problemi reali hanno vincoli. Vuoi minimizzare il costo, ma il budget è limitato. Vuoi minimizzare l'errore, ma la complessità del modello è limitata.

```mermaid
graph LR
    subgraph "Unconstrained"
        U1["Loss function"] --> U2["Free minimum: lowest point of the loss surface"]
    end
    subgraph "Constrained"
        C1["Loss function"] --> C2["Constrained minimum: lowest point within the feasible region"]
        C3["Constraint boundary limits the search space"]
    end
```

### Moltiplicatori di Lagrange

Il metodo dei moltiplicatori di Lagrange trasforma un problema vincolato in uno non vincolato.

Problema: minimizzare $f(x)$ con il vincolo $g(x) = 0$.

Soluzione: introduci una nuova variabile (il moltiplicatore di Lagrange $\lambda$) e risolvi il problema non vincolato:

```math
L(x, \lambda) = f(x) + \lambda g(x)
```

Nella soluzione il gradiente di $L$ è zero:

```math
\begin{aligned}
\frac{\partial L}{\partial x} &= \frac{\partial f}{\partial x} + \lambda \frac{\partial g}{\partial x} = 0 \\
\frac{\partial L}{\partial \lambda} &= g(x) = 0
\end{aligned}
```

Intuizione geometrica: nel minimo vincolato, il gradiente di $f$ deve essere parallelo al gradiente del vincolo $g$. Se non fossero paralleli, potresti muoverti lungo la superficie del vincolo e ridurre ancora $f$.

```mermaid
graph LR
    A["Contours of f(x,y): concentric ellipses"] --- S["Solution point"]
    B["Constraint curve g(x,y) = 0"] --- S
    S --- C["At the solution, gradient of f is parallel to gradient of g"]
```

Esempio: minimizzare $f(x,y) = x^2 + y^2$ con il vincolo $x + y = 1$.

```math
\begin{aligned}
L &= x^2 + y^2 + \lambda(x + y - 1) \\[4pt]
\frac{\partial L}{\partial x} &= 2x + \lambda = 0 \implies x = -\lambda/2 \\
\frac{\partial L}{\partial y} &= 2y + \lambda = 0 \implies y = -\lambda/2 \\
\frac{\partial L}{\partial \lambda} &= x + y - 1 = 0 \\[4pt]
&\text{From first two: } x = y \\
&\text{Substituting: } 2x = 1, \text{ so } x = y = 0.5, \ \lambda = -1
\end{aligned}
```

Il punto della retta $x + y = 1$ più vicino all'origine è $(0.5, 0.5)$.

### Condizioni KKT

Le condizioni di Karush-Kuhn-Tucker estendono i moltiplicatori di Lagrange ai vincoli di disuguaglianza.

Problema: minimizzare $f(x)$ con i vincoli $g_i(x) \le 0$ per $i = 1, \ldots, m$.

Le condizioni KKT (necessarie per l'ottimalità):

```math
\begin{aligned}
&\text{1. Stationarity:} && \frac{\partial f}{\partial x} + \sum_i \lambda_i \frac{\partial g_i}{\partial x} = 0 \\
&\text{2. Primal feasibility:} && g_i(x) \le 0 \quad \text{for all } i \\
&\text{3. Dual feasibility:} && \lambda_i \ge 0 \quad \text{for all } i \\
&\text{4. Complementary slackness:} && \lambda_i \, g_i(x) = 0 \quad \text{for all } i
\end{aligned}
```

La complementarità (complementary slackness) è l'intuizione chiave: o il vincolo è attivo ($g_i = 0$, la soluzione sta sul bordo) oppure il moltiplicatore è zero (il vincolo non conta). Un vincolo che non influisce sulla soluzione ha $\lambda = 0$.

Le condizioni KKT sono centrali per le SVM. I support vector sono i punti dei dati in cui il vincolo è attivo ($\lambda > 0$). Tutti gli altri punti hanno $\lambda = 0$ e non influiscono sul confine di decisione.

### La regolarizzazione come ottimizzazione vincolata

La regolarizzazione L1 e L2 non sono trucchi arbitrari. Sono problemi di ottimizzazione vincolata travestiti.

**Regolarizzazione L2 (Ridge):**

```math
\begin{aligned}
&\text{minimize } \text{Loss}(w) \text{ subject to } \lVert w \rVert^2 \le t \\[4pt]
&\text{Equivalent unconstrained form:} \\
&\text{minimize } \text{Loss}(w) + \lambda \lVert w \rVert^2
\end{aligned}
```

Il vincolo $\lVert w \rVert^2 \le t$ definisce una palla (un cerchio in 2D, una sfera in 3D). La soluzione è il punto in cui le curve di livello della loss toccano per la prima volta questa palla.

**Regolarizzazione L1 (LASSO):**

```math
\begin{aligned}
&\text{minimize } \text{Loss}(w) \text{ subject to } \lVert w \rVert_1 \le t \\[4pt]
&\text{Equivalent unconstrained form:} \\
&\text{minimize } \text{Loss}(w) + \lambda \lVert w \rVert_1
\end{aligned}
```

Il vincolo $\lVert w \rVert_1 \le t$ definisce un rombo (un quadrato ruotato in 2D).

| Proprietà | Vincolo L2 (cerchio) | Vincolo L1 (rombo) |
|---|---|---|
| **Forma del vincolo** | Cerchio (sfera in più dimensioni) | Rombo (quadrato ruotato in 2D) |
| **Dove tocca la curva di livello della loss** | Bordo liscio: un punto qualsiasi del cerchio | Vertice: allineato con un asse |
| **Comportamento della soluzione** | Pesi piccoli ma non nulli | Alcuni pesi esattamente zero (sparsi) |
| **Risultato** | Restringimento dei pesi | Selezione delle feature |

Questo spiega perché L1 produce modelli sparsi (selezione delle feature), mentre L2 si limita a ridurre i pesi. Il rombo ha vertici allineati con gli assi. È più probabile che le curve di livello della loss tocchino un vertice, portando uno o più pesi esattamente a zero.

### Dualità

Ogni problema di ottimizzazione vincolata (il primale) ha un problema compagno (il duale). Per i problemi convessi, primale e duale hanno lo stesso valore ottimo. Questa è la dualità forte.

La funzione duale lagrangiana:

```math
\begin{aligned}
&\text{Primal:} && \text{minimize } f(x) \text{ subject to } g(x) \le 0 \\
&\text{Lagrangian:} && L(x, \lambda) = f(x) + \lambda g(x) \\
&\text{Dual function:} && d(\lambda) = \min_x L(x, \lambda) \\
&\text{Dual problem:} && \text{maximize } d(\lambda) \text{ subject to } \lambda \ge 0
\end{aligned}
```

Perché la dualità conta:
- A volte il problema duale è più facile da risolvere del primale
- Le SVM si risolvono nella forma duale, dove il problema dipende dai prodotti scalari tra punti dei dati (e questo rende possibile il kernel trick)
- Il duale fornisce un limite inferiore all'ottimo del primale, utile per verificare la qualità di una soluzione

Nel caso specifico delle SVM:

```
Primal: find w, b that maximize the margin 2/||w|| subject to
        y_i(w^T x_i + b) >= 1 for all i

Dual:   maximize sum(alpha_i) - 0.5 * sum_ij(alpha_i * alpha_j * y_i * y_j * x_i^T x_j)
        subject to alpha_i >= 0 and sum(alpha_i * y_i) = 0

The dual only involves dot products x_i^T x_j.
Replace x_i^T x_j with K(x_i, x_j) to get the kernel trick.
```

### Perché il deep learning funziona nonostante la non convessità

Le funzioni di loss delle reti neurali sono fortemente non convesse. Secondo ogni criterio classico, ottimizzarle dovrebbe fallire. Eppure la discesa del gradiente stocastica trova buone soluzioni in modo affidabile. Diversi fattori lo spiegano.

**La maggior parte dei minimi locali è abbastanza buona.** Negli spazi ad alta dimensione, i punti critici casuali (dove il gradiente è zero) sono in stragrande maggioranza punti di sella, non minimi locali. I pochi minimi locali esistenti tendono ad avere valori di loss vicini al minimo globale. Restare intrappolati in un pessimo minimo locale è estremamente improbabile quando lo spazio dei parametri ha milioni di dimensioni.

**Il vero ostacolo sono i punti di sella, non i minimi locali.** In una funzione con $n$ parametri, un punto di sella ha un misto di direzioni a curvatura positiva e negativa. Per un punto critico casuale in alta dimensione, la probabilità che tutti gli $n$ autovalori siano positivi (minimo locale) è circa $2^{-n}$. Quasi tutti i punti critici sono punti di sella. Il rumore di SGD aiuta a uscirne.

**La sovraparametrizzazione rende il paesaggio più liscio.** Le reti con più parametri che esempi di addestramento hanno superfici di loss più lisce e più connesse. Le reti più larghe hanno meno minimi locali cattivi. È controintuitivo, ma empiricamente coerente.

**Struttura del paesaggio della loss:**

| Proprietà | Spazio a bassa dimensione | Spazio ad alta dimensione |
|---|---|---|
| **Paesaggio** | Molti picchi e valli isolati | Valli connesse in modo continuo |
| **Minimi** | Molti minimi locali isolati | Pochi minimi locali cattivi; la maggior parte è quasi ottima |
| **Navigazione** | Difficile trovare il minimo globale | Molti percorsi portano a buone soluzioni |
| **Punti critici** | Misto di minimi locali e punti di sella | In stragrande maggioranza punti di sella, non minimi locali |

**Il rumore stocastico agisce come regolarizzazione implicita.** La SGD a mini-batch aggiunge rumore che impedisce di fermarsi nei minimi stretti. I minimi stretti vanno in overfitting; quelli piatti generalizzano. Il rumore spinge l'ottimizzazione verso le regioni piatte del paesaggio della loss.

### Metodi del secondo ordine nella pratica

Il metodo di Newton puro non è praticabile per modelli grandi. Diverse approssimazioni rendono utilizzabile l'informazione del secondo ordine.

**L-BFGS (Limited-memory BFGS):** approssima l'inversa dell'Hessiana usando le ultime $m$ differenze di gradiente. Richiede $O(mn)$ di memoria invece di $O(n^2)$. Funziona bene per problemi fino a ~10,000 parametri. Si usa nel ML classico (regressione logistica, CRF), ma non nel deep learning.

**Gradiente naturale:** usa la matrice di informazione di Fisher (l'Hessiana attesa della log-verosimiglianza) al posto dell'Hessiana standard. Così tiene conto della geometria delle distribuzioni di probabilità. K-FAC (Kronecker-Factored Approximate Curvature) approssima la matrice di Fisher come prodotto di Kronecker, il che la rende praticabile per le reti neurali.

**Ottimizzazione Hessian-free:** usa il gradiente coniugato per risolvere $Hx = g$ senza mai costruire $H$. Richiede solo prodotti Hessiana-vettore, che si calcolano in tempo $O(n)$ con la differenziazione automatica.

**Approssimazioni diagonali:** il momento secondo di Adam è un'approssimazione diagonale della diagonale dell'Hessiana. AdaHessian estende l'idea usando i veri elementi diagonali dell'Hessiana tramite lo stimatore di Hutchinson.

| Metodo | Memoria | Costo per passo | Quando usarlo |
|--------|--------|--------------|-------------|
| Discesa del gradiente | $O(n)$ | $O(n)$ | Riferimento di base, modelli grandi |
| Metodo di Newton | $O(n^2)$ | $O(n^3)$ | Piccoli problemi convessi |
| L-BFGS | $O(mn)$ | $O(mn)$ | Problemi convessi medi |
| Adam | $O(n)$ | $O(n)$ | Scelta predefinita nel deep learning |
| K-FAC | $O(n)$ | $O(n)$ per layer | Ricerca, addestramento con batch grandi |

```figure
convex-vs-nonconvex
```

## Costruiscilo

### Passo 1: verificatore di convessità

Costruisci una funzione che verifica la convessità in modo empirico, campionando punti e controllando la definizione.

```python
import random
import math

def check_convexity(f, dim, bounds=(-5, 5), samples=1000):
    violations = 0
    for _ in range(samples):
        x = [random.uniform(*bounds) for _ in range(dim)]
        y = [random.uniform(*bounds) for _ in range(dim)]
        t = random.uniform(0, 1)
        mid = [t * xi + (1 - t) * yi for xi, yi in zip(x, y)]
        lhs = f(mid)
        rhs = t * f(x) + (1 - t) * f(y)
        if lhs > rhs + 1e-10:
            violations += 1
    return violations == 0, violations
```

### Passo 2: metodo di Newton in 2D

Implementa il metodo di Newton con un'Hessiana esplicita. Confronta la velocità di convergenza con quella della discesa del gradiente.

```python
def newtons_method(f, grad_f, hessian_f, x0, steps=50, tol=1e-12):
    x = list(x0)
    history = [x[:]]
    for _ in range(steps):
        g = grad_f(x)
        H = hessian_f(x)
        det = H[0][0] * H[1][1] - H[0][1] * H[1][0]
        if abs(det) < 1e-15:
            break
        H_inv = [
            [H[1][1] / det, -H[0][1] / det],
            [-H[1][0] / det, H[0][0] / det],
        ]
        dx = [
            H_inv[0][0] * g[0] + H_inv[0][1] * g[1],
            H_inv[1][0] * g[0] + H_inv[1][1] * g[1],
        ]
        x = [x[0] - dx[0], x[1] - dx[1]]
        history.append(x[:])
        if sum(gi ** 2 for gi in g) < tol:
            break
    return history
```

### Passo 3: risolutore con moltiplicatori di Lagrange

Risolvi un problema di ottimizzazione vincolata con la discesa del gradiente sulla lagrangiana.

```python
def lagrange_solve(f_grad, g_val, g_grad, x0, lr=0.01,
                   lr_lambda=0.01, steps=5000):
    x = list(x0)
    lam = 0.0
    history = []
    for _ in range(steps):
        fg = f_grad(x)
        gv = g_val(x)
        gg = g_grad(x)
        x = [
            xi - lr * (fgi + lam * ggi)
            for xi, fgi, ggi in zip(x, fg, gg)
        ]
        lam = lam + lr_lambda * gv
        history.append((x[:], lam, gv))
    return history
```

### Passo 4: confronto tra primo e secondo ordine

Esegui la discesa del gradiente e il metodo di Newton sulla stessa funzione quadratica. Conta i passi necessari a convergere.

```python
def quadratic(x):
    return 5 * x[0] ** 2 + x[1] ** 2

def quadratic_grad(x):
    return [10 * x[0], 2 * x[1]]

def quadratic_hessian(x):
    return [[10, 0], [0, 2]]
```

Il metodo di Newton converge in 1 passo (è esatto per le quadratiche). La discesa del gradiente impiega centinaia di passi, perché gli autovalori dell'Hessiana differiscono di un fattore 5 e creano una valle allungata.

## Usalo

L'analisi della convessità si applica direttamente quando scegli modelli e risolutori di ML.

Per i problemi convessi (regressione logistica, SVM, LASSO):
- Usa risolutori dedicati (liblinear, CVXPY, scipy.optimize.minimize con method='L-BFGS-B')
- Aspettati un'unica soluzione globale
- I metodi del secondo ordine sono praticabili e veloci

Per i problemi non convessi (reti neurali):
- Usa metodi del primo ordine (SGD, Adam)
- Accetta che la soluzione dipenda dall'inizializzazione e dalla casualità
- Usa sovraparametrizzazione, rumore e schedule del learning rate come regolarizzazione implicita
- Non perdere tempo a cercare il minimo globale. Un buon minimo locale basta.

```python
from scipy.optimize import minimize

result = minimize(
    fun=lambda w: sum((y - X @ w) ** 2) + 0.1 * sum(w ** 2),
    x0=np.zeros(d),
    method='L-BFGS-B',
    jac=lambda w: -2 * X.T @ (y - X @ w) + 0.2 * w,
)
```

Per le SVM, la formulazione duale ti permette di usare il kernel trick:

```python
from sklearn.svm import SVC

svm = SVC(kernel='rbf', C=1.0)
svm.fit(X_train, y_train)
print(f"Support vectors: {svm.n_support_}")
```

## Esercizi

1. **Galleria della convessità.** Verifica la convessità di queste funzioni con il verificatore: $f(x) = x^4$, $f(x) = \sin(x)$, $f(x,y) = x^2 + y^2$, $f(x,y) = xy$, $f(x) = \max(x, 0)$. Spiega perché ogni risultato ha senso.

2. **Gara tra Newton e discesa del gradiente.** Esegui entrambi i metodi su $f(x,y) = 50x^2 + y^2$ partendo dal punto $(10, 10)$. Quanti passi servono a ciascuno per arrivare a una loss < 1e-10? Che cosa succede alla discesa del gradiente quando aumenta il numero di condizionamento (il rapporto tra il più grande e il più piccolo autovalore dell'Hessiana)?

3. **Geometria dei moltiplicatori di Lagrange.** Minimizza $f(x,y) = (x-3)^2 + (y-3)^2$ con il vincolo $x + 2y = 4$. Verifica la soluzione controllando che, nel punto trovato, il gradiente di $f$ sia parallelo al gradiente di $g$.

4. **Vincolo di regolarizzazione.** Implementa un'ottimizzazione con vincolo L1: minimizza $(x-3)^2 + (y-2)^2$ con il vincolo $\lvert x \rvert + \lvert y \rvert \le 1$. Mostra che la soluzione ha una coordinata uguale a zero (sparsità dovuta al vincolo a rombo).

5. **Analisi degli autovalori dell'Hessiana.** Calcola l'Hessiana della funzione di Rosenbrock in (1,1) e in (-1,1). Calcola gli autovalori in entrambi i punti. Che cosa ti dicono gli autovalori sulla curvatura nel minimo rispetto a un punto lontano?

### Suggerimenti

**Esercizio 1.** Prevedi ogni risultato prima di eseguire `check_convexity`: in una dimensione guarda il segno di $f''(x)$; in due dimensioni guarda gli autovalori dell'Hessiana. Per $f(x,y) = xy$ l'Hessiana ha autovalori 1 e -1, quindi il verificatore deve dire che non è convessa.

**Esercizio 2.** Chiama `optimize_gd` e `newtons_method` con il gradiente e l'Hessiana di $f$. Il metodo di Newton risolve una quadratica in un passo. Per la discesa del gradiente, il learning rate deve essere minore di $2/100$ a causa del termine $50x^2$, quindi la direzione $y$ avanza lentamente. Ripeti con $100x^2$ e conta di nuovo i passi.

**Esercizio 3.** Usa `lagrange_solve` con $g(x,y) = x + 2y - 4$. Nella soluzione, verifica che $x + 2y = 4$ e che $\nabla f = (2(x-3), 2(y-3))$ sia un multiplo di $\nabla g = (1, 2)$.

**Esercizio 4.** Il minimo non vincolato (3, 2) sta fuori dal rombo, quindi la soluzione sta sul suo bordo. Usa la discesa del gradiente proiettata: fai un passo di gradiente, poi proietta di nuovo su $\lvert x \rvert + \lvert y \rvert \le 1$. Verifica che il risultato soddisfi il vincolo con l'uguaglianza e confrontalo con `demo_regularization_geometry`.

**Esercizio 5.** Chiama `rosenbrock_hessian` in ciascun punto e passa il risultato a `hessian_eigenvalues_2d`. In (1, 1) entrambi gli autovalori sono positivi e il loro rapporto è molto grande, quindi la valle è stretta in una direzione e piatta nell'altra. Confronta questo rapporto con quello in (-1, 1).

## Termini chiave

| Termine | Cosa significa |
|------|---------------|
| Insieme convesso | Un insieme in cui il segmento tra due punti qualsiasi dell'insieme resta dentro l'insieme |
| Funzione convessa | Una funzione in cui il segmento tra due punti qualsiasi del grafico sta sopra il grafico o su di esso. In modo equivalente, l'Hessiana è semidefinita positiva ovunque |
| Minimo locale | Un punto più basso di tutti i punti vicini. Per le funzioni convesse, ogni minimo locale è il minimo globale |
| Minimo globale | Il punto più basso di una funzione su tutto il suo dominio |
| Matrice Hessiana | La matrice di tutte le derivate parziali seconde. Codifica l'informazione sulla curvatura |
| Semidefinita positiva | Una matrice i cui autovalori sono tutti non negativi. L'analogo multidimensionale di "derivata seconda >= 0" |
| Numero di condizionamento | Rapporto tra il più grande e il più piccolo autovalore dell'Hessiana. Un numero di condizionamento alto significa valli allungate e discesa del gradiente lenta |
| Metodo di Newton | Ottimizzatore del secondo ordine che usa l'inversa dell'Hessiana per stabilire direzione e ampiezza del passo. Convergenza quadratica vicino al minimo |
| Moltiplicatore di Lagrange | Una variabile introdotta per trasformare un problema di ottimizzazione vincolata in uno non vincolato |
| Condizioni KKT | Condizioni necessarie di ottimalità con vincoli di disuguaglianza. Generalizzano i moltiplicatori di Lagrange |
| Complementarità (complementary slackness) | Nella soluzione, o un vincolo è attivo o il suo moltiplicatore è zero. Mai entrambi diversi da zero |
| Dualità | Ogni problema vincolato ha un problema duale compagno. Per i problemi convessi, entrambi hanno lo stesso valore ottimo |
| Dualità forte | I valori ottimi del primale e del duale coincidono. Vale per i problemi convessi che soddisfano la condizione di Slater |
| L-BFGS | Metodo approssimato del secondo ordine che memorizza le ultime $m$ differenze di gradiente invece dell'Hessiana completa |
| Punto di sella | Un punto in cui il gradiente è zero, ma che è un minimo in alcune direzioni e un massimo in altre |
| Sovraparametrizzazione | Usare più parametri che esempi di addestramento. Rende più liscio il paesaggio della loss e riduce i minimi locali cattivi |

## Letture consigliate

- [Boyd & Vandenberghe: Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/) - il manuale di riferimento, disponibile gratuitamente online
- [Bottou, Curtis, Nocedal: Optimization Methods for Large-Scale Machine Learning (2018)](https://arxiv.org/abs/1606.04838) - collega la teoria dell'ottimizzazione convessa alla pratica del deep learning
- [Choromanska et al.: The Loss Surfaces of Multilayer Networks (2015)](https://arxiv.org/abs/1412.0233) - perché i paesaggi non convessi delle reti neurali non sono così brutti come sembrano
- [Nocedal & Wright: Numerical Optimization](https://link.springer.com/book/10.1007/978-0-387-40065-5) - riferimento completo per il metodo di Newton, L-BFGS e l'ottimizzazione vincolata
