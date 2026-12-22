# Sistemi lineari

> Risolvere $Ax = b$ è il più antico problema della matematica che fa ancora girare la tua rete neurale.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors & Matrices), 03 (Matrix Transformations)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Risolvere $Ax = b$ con l'eliminazione di Gauss con pivoting parziale e la sostituzione all'indietro
- Fattorizzare le matrici con le decomposizioni LU, QR e Cholesky e spiegare quando è appropriata ciascuna
- Ricavare le equazioni normali dei minimi quadrati e collegarle alla regressione lineare e alla ridge regression
- Diagnosticare i sistemi mal condizionati con il numero di condizione e applicare la regolarizzazione per stabilizzarli

## Il problema

Ogni volta che addestri una regressione lineare, risolvi un sistema lineare. Ogni volta che calcoli un fit ai minimi quadrati, risolvi un sistema lineare. Ogni volta che un layer di una rete neurale calcola `y = Wx + b`, sta valutando un lato di un sistema lineare. Quando aggiungi la regolarizzazione, modifichi il sistema. Quando usi i processi gaussiani, fattorizzi una matrice. Quando inverti una matrice di covarianza per la distanza di Mahalanobis, risolvi un sistema lineare.

L'equazione $Ax = b$ compare ovunque. $A$ è una matrice di coefficienti noti. $b$ è un vettore di output noti. $x$ è il vettore delle incognite che vuoi trovare. Nella regressione lineare, $A$ è la tua matrice dei dati, $b$ è il vettore dei target e $x$ è il vettore dei pesi. L'intero modello si riduce a: trova $x$ tale che $Ax$ sia il più vicino possibile a $b$.

Questa lezione costruisce da zero tutti i principali metodi per risolvere quell'equazione. Capirai perché alcuni metodi sono veloci e altri stabili, perché alcuni funzionano solo per sistemi quadrati e altri gestiscono quelli sovradeterminati, e perché il numero di condizione della tua matrice decide se la tua risposta ha un qualche significato.

## Il concetto

### Cosa significa Ax = b in senso geometrico

Un sistema di equazioni lineari ha un'interpretazione geometrica. Ogni equazione definisce un iperpiano. La soluzione è il punto (o l'insieme di punti) in cui tutti gli iperpiani si intersecano.

```
2x + y = 5          Two lines in 2D.
x - y  = 1          They intersect at x=2, y=1.
```

```mermaid
graph LR
    A["2x + y = 5"] --- S["Solution: (2, 1)"]
    B["x - y = 1"] --- S
```

Possono succedere tre cose:

```mermaid
graph TD
    subgraph "One Solution"
        A1["Lines intersect at a single point"]
    end
    subgraph "No Solution"
        A2["Lines are parallel — no intersection"]
    end
    subgraph "Infinite Solutions"
        A3["Lines are identical — every point is a solution"]
    end
```

In forma matriciale, "una soluzione" significa che $A$ è invertibile. "Nessuna soluzione" significa che il sistema è incoerente. "Infinite soluzioni" significa che $A$ ha uno spazio nullo. La maggior parte dei problemi di ML ricade nella categoria "nessuna soluzione esatta", perché hai più equazioni (punti dati) che incognite (parametri). È qui che entrano in gioco i minimi quadrati.

### Visione per colonne e visione per righe

Ci sono due modi di leggere $Ax = b$.

**Visione per righe.** Ogni riga di $A$ definisce un'equazione. Ogni equazione è un iperpiano. La soluzione è dove si intersecano tutti.

**Visione per colonne.** Ogni colonna di $A$ è un vettore. La domanda diventa: quale combinazione lineare delle colonne di $A$ produce $b$?

```
A = | 2  1 |    b = | 5 |
    | 1 -1 |        | 1 |

Row picture: solve 2x + y = 5 and x - y = 1 simultaneously.

Column picture: find x1, x2 such that:
  x1 * [2, 1] + x2 * [1, -1] = [5, 1]
  2 * [2, 1] + 1 * [1, -1] = [4+1, 2-1] = [5, 1]   check.
```

La visione per colonne è più fondamentale. Se $b$ sta nello spazio delle colonne di $A$, il sistema ha una soluzione. Se non ci sta, trovi il punto più vicino nello spazio delle colonne. Quel punto più vicino è la soluzione ai minimi quadrati.

### Eliminazione di Gauss

L'eliminazione di Gauss trasforma $Ax = b$ in un sistema triangolare superiore $Ux = c$, che si risolve con la sostituzione all'indietro. È il metodo più diretto.

L'algoritmo:

```
1. For each column k (the pivot column):
   a. Find the largest entry in column k at or below row k (partial pivoting).
   b. Swap that row with row k.
   c. For each row i below k:
      - Compute multiplier m = A[i][k] / A[k][k]
      - Subtract m times row k from row i.
2. Back substitute: solve from the last equation upward.
```

Esempio:

```
Original:
| 2  1  1 | 8 |       R2 = R2 - (2)R1     | 2  1   1 |  8 |
| 4  3  3 |20 |  -->  R3 = R3 - (1)R1 --> | 0  1   1 |  4 |
| 2  3  1 |12 |                            | 0  2   0 |  4 |

                       R3 = R3 - (2)R2     | 2  1   1 |  8 |
                                       --> | 0  1   1 |  4 |
                                           | 0  0  -2 | -4 |

Back substitute:
  -2 * x3 = -4    -->  x3 = 2
  x2 + 2  = 4     -->  x2 = 2
  2*x1 + 2 + 2 = 8 --> x1 = 2
```

L'eliminazione di Gauss costa $O(n^3)$ operazioni. Per un sistema $1000 \times 1000$ sono circa un miliardo di operazioni in virgola mobile. È veloce, ma puoi fare di meglio se devi risolvere più sistemi con la stessa $A$.

### Pivoting parziale: perché conta

Senza pivoting, l'eliminazione di Gauss può fallire o produrre risultati senza senso. Se un elemento pivot è zero, dividi per zero. Se è piccolo, amplifichi gli errori di arrotondamento.

```
Bad pivot:                       With partial pivoting:
| 0.001  1 | 1.001 |            Swap rows first:
| 1      1 | 2     |            | 1      1 | 2     |
                                 | 0.001  1 | 1.001 |
m = 1/0.001 = 1000              m = 0.001/1 = 0.001
R2 = R2 - 1000*R1               R2 = R2 - 0.001*R1
| 0.001  1     | 1.001   |      | 1      1     | 2     |
| 0     -999   | -999.0  |      | 0      0.999 | 0.999 |

x2 = 1.000 (correct)            x2 = 1.000 (correct)
x1 = (1.001 - 1)/0.001          x1 = (2 - 1)/1 = 1.000 (correct)
   = 0.001/0.001 = 1.000        Stable because the multiplier is small.
```

In aritmetica in virgola mobile a precisione limitata, la versione senza pivoting può perdere cifre significative. Il pivoting parziale sceglie sempre il pivot disponibile più grande, per minimizzare l'amplificazione dell'errore.

### Decomposizione LU

La decomposizione LU fattorizza $A$ in una matrice triangolare inferiore $L$ e una matrice triangolare superiore $U$: $A = LU$. La matrice $L$ conserva i moltiplicatori dell'eliminazione di Gauss. La matrice $U$ è il risultato dell'eliminazione.

```
A = L @ U

| 2  1  1 |   | 1  0  0 |   | 2  1   1 |
| 4  3  3 | = | 2  1  0 | @ | 0  1   1 |
| 2  3  1 |   | 1  2  1 |   | 0  0  -2 |
```

Perché fattorizzare invece di limitarsi a eliminare? Perché, una volta ottenute $L$ e $U$, risolvere $Ax = b$ per qualsiasi nuovo $b$ costa solo $O(n^2)$:

```math
\begin{aligned}
Ax &= b \\
LUx &= b \\
&\text{Let } y = Ux\text{:} \\
Ly &= b \quad \text{(forward substitution, } O(n^2)\text{)} \\
Ux &= y \quad \text{(back substitution, } O(n^2)\text{)}
\end{aligned}
```

Il costo $O(n^3)$ si paga una sola volta, durante la fattorizzazione. Ogni risoluzione successiva costa $O(n^2)$. Se devi risolvere 1000 sistemi con la stessa $A$ ma vettori $b$ diversi, LU fa risparmiare un fattore 1000/3 sul lavoro totale.

Con il pivoting parziale ottieni $PA = LU$, dove $P$ è una matrice di permutazione che registra gli scambi di righe.

### Decomposizione QR

La decomposizione QR fattorizza $A$ in una matrice ortogonale $Q$ e una matrice triangolare superiore $R$: $A = QR$.

Una matrice ortogonale ha la proprietà $Q^T Q = I$. Le sue colonne sono vettori ortonormali. Moltiplicare per $Q$ conserva lunghezze e angoli.

```
A = Q @ R

Q has orthonormal columns: Q^T Q = I
R is upper triangular

To solve Ax = b:
  QRx = b
  Rx = Q^T b    (just multiply by Q^T, no inversion needed)
  Back substitute to get x.
```

QR è numericamente più stabile di LU per risolvere i problemi ai minimi quadrati. Il processo di Gram-Schmidt costruisce $Q$ una colonna alla volta:

```
Given columns a1, a2, ... of A:

q1 = a1 / ||a1||

q2 = a2 - (a2 . q1) * q1        (subtract projection onto q1)
q2 = q2 / ||q2||                (normalize)

q3 = a3 - (a3 . q1) * q1 - (a3 . q2) * q2
q3 = q3 / ||q3||

R[i][j] = qi . aj    for i <= j
```

Ogni passo rimuove la componente lungo tutti i vettori $q$ precedenti, lasciando solo la nuova direzione ortogonale.

### Decomposizione di Cholesky

Quando $A$ è simmetrica ($A = A^T$) e definita positiva (tutti gli autovalori positivi), puoi fattorizzarla come $A = L L^T$, dove $L$ è triangolare inferiore. Questa è la decomposizione di Cholesky.

```
A = L @ L^T

| 4  2 |   | 2  0 |   | 2  1 |
| 2  5 | = | 1  2 | @ | 0  2 |

L[i][i] = sqrt(A[i][i] - sum(L[i][k]^2 for k < i))
L[i][j] = (A[i][j] - sum(L[i][k]*L[j][k] for k < j)) / L[j][j]    for i > j
```

Cholesky è due volte più veloce di LU e richiede metà della memoria. Funziona solo per matrici simmetriche definite positive, ma queste compaiono di continuo:

- Le matrici di covarianza sono simmetriche semidefinite positive (definite positive con la regolarizzazione).
- La matrice del kernel nei processi gaussiani è simmetrica definita positiva.
- L'Hessiana di una funzione convessa in un minimo è simmetrica definita positiva.
- $A^T A$ è sempre simmetrica semidefinita positiva.

Nei processi gaussiani, fattorizzi la matrice del kernel $K$ con Cholesky, poi risolvi $K \alpha = y$ per ottenere la media predittiva. Il fattore di Cholesky ti dà anche il log-determinante per la verosimiglianza marginale: $\log \det(K) = 2 \sum \log(\mathop{\mathrm{diag}}(L))$.

### Minimi quadrati: quando Ax = b non ha una soluzione esatta

Se $A$ è $m \times n$ con $m > n$ (più equazioni che incognite), il sistema è sovradeterminato. Non esiste una soluzione esatta. Si minimizza invece l'errore quadratico:

```
minimize ||Ax - b||^2

This is the sum of squared residuals:
  sum((A[i,:] @ x - b[i])^2 for i in range(m))
```

Il minimizzatore soddisfa le equazioni normali:

```math
A^T A x = A^T b
```

Derivazione: sviluppa $\lVert Ax - b \rVert^2 = (Ax - b)^T (Ax - b) = x^T A^T A x - 2 x^T A^T b + b^T b$. Calcola il gradiente rispetto a $x$ e poni a zero: $2 A^T A x - 2 A^T b = 0$.

```
Original system (overdetermined, 4 equations, 2 unknowns):
| 1  1 |         | 3 |
| 1  2 | x     = | 5 |       No exact x satisfies all 4 equations.
| 1  3 |         | 6 |
| 1  4 |         | 8 |

Normal equations:
A^T A = | 4  10 |    A^T b = | 22 |
        | 10 30 |            | 63 |

Solve: x = [1.5, 1.7]

This is linear regression. x[0] is the intercept, x[1] is the slope.
```

### Equazioni normali = regressione lineare

Il legame è esatto. Nella regressione lineare, la tua matrice dei dati $X$ ha una riga per campione e una colonna per feature. Il vettore dei target $y$ ha una voce per campione. Il vettore dei pesi $w$ soddisfa:

```math
\begin{aligned}
X^T X w &= X^T y \\
w &= (X^T X)^{-1} X^T y
\end{aligned}
```

Questa è la soluzione in forma chiusa della regressione lineare. Ogni chiamata a `sklearn.linear_model.LinearRegression.fit()` calcola questo (o un equivalente tramite QR o SVD).

Aggiungi alla matrice un termine di regolarizzazione $\lambda I$ e ottieni la ridge regression:

```math
\begin{aligned}
(X^T X + \lambda I) w &= X^T y \\
w &= (X^T X + \lambda I)^{-1} X^T y
\end{aligned}
```

La regolarizzazione rende la matrice meglio condizionata (più facile da invertire con precisione) e previene l'overfitting riducendo i pesi verso zero. La matrice $X^T X + \lambda I$ è sempre simmetrica definita positiva quando $\lambda > 0$, quindi puoi usare Cholesky per risolverla.

### Pseudoinversa (Moore-Penrose)

La pseudoinversa $A^+$ generalizza l'inversione di matrice alle matrici non quadrate e singolari. Per qualsiasi matrice $A$:

```math
\begin{aligned}
x &= A^+ b \\[4pt]
\text{where } A^+ &= V \Sigma^+ U^T \quad \text{(computed via SVD)}
\end{aligned}
```

$\Sigma^+$ si ottiene prendendo il reciproco di ogni valore singolare non nullo e trasponendo il risultato. Se $A = U \Sigma V^T$, allora $A^+ = V \Sigma^+ U^T$.

```
A = U Sigma V^T        (SVD)

Sigma = | 5  0 |       Sigma+ = | 1/5  0  0 |
        | 0  2 |                | 0  1/2  0 |
        | 0  0 |

A+ = V Sigma+ U^T
```

La pseudoinversa dà la soluzione ai minimi quadrati di norma minima. Se il sistema ha:
- Una soluzione: $A^+ b$ la fornisce.
- Nessuna soluzione: $A^+ b$ fornisce la soluzione ai minimi quadrati.
- Infinite soluzioni: $A^+ b$ fornisce quella con $\lVert x \rVert$ più piccola.

`np.linalg.lstsq` e `np.linalg.pinv` di NumPy usano entrambe internamente la SVD.

### Numero di condizione

Il numero di condizione misura quanto la soluzione è sensibile a piccole variazioni dell'input. Per una matrice $A$, il numero di condizione è:

```math
\kappa(A) = \lVert A \rVert \cdot \lVert A^{-1} \rVert = \frac{\sigma_{\max}}{\sigma_{\min}}
```

dove $\sigma_{\max}$ e $\sigma_{\min}$ sono il valore singolare più grande e il più piccolo.

```
Well-conditioned (kappa ~ 1):        Ill-conditioned (kappa ~ 10^15):
Small change in b -->                Small change in b -->
small change in x                    huge change in x

| 2  0 |   kappa = 2/1 = 2          | 1   1          |   kappa ~ 10^15
| 0  1 |   safe to solve            | 1   1+10^(-15) |   solution is garbage
```

Regole pratiche:
- $\kappa < 100$: sicuro, la soluzione è accurata.
- $\kappa \approx 10^k$: perdi circa $k$ cifre di precisione dell'aritmetica in virgola mobile.
- $\kappa \approx 10^{16}$ (per float64): la soluzione non ha significato. La matrice è di fatto singolare.

Nel ML, il cattivo condizionamento compare quando le feature sono quasi collineari. La regolarizzazione (aggiungere $\lambda I$) porta il numero di condizione da $\sigma_{\max} / \sigma_{\min}$ a $(\sigma_{\max} + \lambda) / (\sigma_{\min} + \lambda)$.

### Metodi iterativi: gradiente coniugato

Per sistemi sparsi molto grandi (milioni di incognite), i metodi diretti come LU o Cholesky sono troppo costosi. I metodi iterativi approssimano la soluzione migliorando una stima nel corso di molte iterazioni.

Il gradiente coniugato (CG) risolve $Ax = b$ quando $A$ è simmetrica definita positiva. Trova la soluzione esatta in al massimo $n$ iterazioni (in aritmetica esatta), ma di solito converge molto più in fretta se gli autovalori di $A$ sono raggruppati.

```
Algorithm sketch:
  x0 = initial guess (often zero)
  r0 = b - A x0           (residual)
  p0 = r0                 (search direction)

  For k = 0, 1, 2, ...:
    alpha = (rk . rk) / (pk . A pk)
    x_{k+1} = xk + alpha * pk
    r_{k+1} = rk - alpha * A pk
    beta = (r_{k+1} . r_{k+1}) / (rk . rk)
    p_{k+1} = r_{k+1} + beta * pk
    if ||r_{k+1}|| < tolerance: stop
```

Il CG si usa in:
- Ottimizzazione su larga scala (metodo Newton-CG)
- Risoluzione di discretizzazioni di PDE
- Metodi kernel in cui la matrice del kernel è troppo grande per essere fattorizzata
- Precondizionamento di altri solver iterativi

La velocità di convergenza dipende dal numero di condizione. I sistemi meglio condizionati convergono più in fretta, ed è un altro motivo per cui la regolarizzazione aiuta.

### Il quadro completo: quale metodo e quando

| Metodo | Requisiti | Costo | Caso d'uso |
|--------|-------------|------|----------|
| Eliminazione di Gauss | $A$ quadrata, non singolare | $O(n^3)$ | Risoluzione una tantum di un sistema quadrato |
| Decomposizione LU | $A$ quadrata, non singolare | $O(n^3)$ fattorizzazione + $O(n^2)$ risoluzione | Più risoluzioni con la stessa $A$ |
| Decomposizione QR | Qualsiasi $A$ ($m \ge n$) | $O(mn^2)$ | Minimi quadrati, numericamente stabile |
| Cholesky | $A$ simmetrica definita positiva | $O(n^3/3)$ | Matrici di covarianza, processi gaussiani, ridge regression |
| Equazioni normali | Sovradeterminato ($m > n$) | $O(mn^2 + n^3)$ | Regressione lineare ($n$ piccolo) |
| SVD / pseudoinversa | Qualsiasi $A$ | $O(mn^2)$ | Sistemi a rango deficiente, soluzioni di norma minima |
| Gradiente coniugato | $A$ simmetrica definita positiva, sparsa | $O(n \cdot k \cdot \text{nnz})$ | Grandi sistemi sparsi, $k$ = iterazioni |

### Collegamento con il ML

Ogni metodo di questa lezione compare nel ML in produzione:

**Regressione lineare.** La soluzione in forma chiusa risolve le equazioni normali $X^T X w = X^T y$. Si fa con Cholesky (se $n$ è piccolo), con QR (se conta la stabilità numerica) o con la SVD (se la matrice potrebbe avere rango deficiente).

**Ridge regression.** Aggiunge $\lambda I$ a $X^T X$. Il sistema regolarizzato $(X^T X + \lambda I) w = X^T y$ è sempre risolvibile con Cholesky, perché $X^T X + \lambda I$ è simmetrica definita positiva per $\lambda > 0$.

**Processi gaussiani.** La media predittiva richiede di risolvere $K \alpha = y$, dove $K$ è la matrice del kernel. La fattorizzazione di Cholesky di $K$ è l'approccio standard. La log-verosimiglianza marginale usa $\log \det(K) = 2 \sum \log(\mathop{\mathrm{diag}}(L))$.

**Inizializzazione delle reti neurali.** L'inizializzazione ortogonale usa la decomposizione QR per creare matrici di pesi con colonne ortonormali. Questo evita il collasso del segnale nelle reti profonde.

**Precondizionamento.** Gli ottimizzatori su larga scala usano Cholesky incompleta o LU incompleta come precondizionatori per i solver a gradiente coniugato.

**Feature engineering.** Il numero di condizione di $X^T X$ ti dice se le tue feature sono collineari. Se $\kappa$ è grande, elimina feature o aggiungi regolarizzazione.

```figure
linear-system-conditioning
```

## Costruiscilo

### Passo 1: eliminazione di Gauss con pivoting parziale

```python
import numpy as np

def gaussian_elimination(A, b):
    n = len(b)
    Ab = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])

    for k in range(n):
        max_row = k + np.argmax(np.abs(Ab[k:, k]))
        Ab[[k, max_row]] = Ab[[max_row, k]]

        if abs(Ab[k, k]) < 1e-12:
            raise ValueError(f"Matrix is singular or nearly singular at pivot {k}")

        for i in range(k + 1, n):
            m = Ab[i, k] / Ab[k, k]
            Ab[i, k:] -= m * Ab[k, k:]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Ab[i, -1] - Ab[i, i+1:n] @ x[i+1:n]) / Ab[i, i]

    return x
```

### Passo 2: decomposizione LU

```python
def lu_decompose(A):
    n = A.shape[0]
    L = np.eye(n)
    U = A.astype(float).copy()
    P = np.eye(n)

    for k in range(n):
        max_row = k + np.argmax(np.abs(U[k:, k]))
        if max_row != k:
            U[[k, max_row]] = U[[max_row, k]]
            P[[k, max_row]] = P[[max_row, k]]
            if k > 0:
                L[[k, max_row], :k] = L[[max_row, k], :k]

        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]

    return P, L, U

def lu_solve(P, L, U, b):
    n = len(b)
    Pb = P @ b.astype(float)

    y = np.zeros(n)
    for i in range(n):
        y[i] = Pb[i] - L[i, :i] @ y[:i]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i+1:] @ x[i+1:]) / U[i, i]

    return x
```

### Passo 3: decomposizione di Cholesky

```python
def cholesky(A):
    n = A.shape[0]
    L = np.zeros_like(A, dtype=float)

    for i in range(n):
        for j in range(i + 1):
            s = A[i, j] - L[i, :j] @ L[j, :j]
            if i == j:
                if s <= 0:
                    raise ValueError("Matrix is not positive definite")
                L[i, j] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]

    return L
```

### Passo 4: minimi quadrati con le equazioni normali

```python
def least_squares_normal(A, b):
    AtA = A.T @ A
    Atb = A.T @ b
    return gaussian_elimination(AtA, Atb)

def ridge_regression(A, b, lam):
    n = A.shape[1]
    AtA = A.T @ A + lam * np.eye(n)
    Atb = A.T @ b
    L = cholesky(AtA)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (Atb[i] - L[i, :i] @ y[:i]) / L[i, i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - L.T[i, i+1:] @ x[i+1:]) / L.T[i, i]
    return x
```

### Passo 5: numero di condizione

```python
def condition_number(A):
    U, S, Vt = np.linalg.svd(A)
    return S[0] / S[-1]
```

## Usalo

Mettiamo insieme i pezzi per la regressione lineare e la ridge regression su dati reali:

```python
np.random.seed(42)
X_raw = np.random.randn(100, 3)
w_true = np.array([2.0, -1.0, 0.5])
y = X_raw @ w_true + np.random.randn(100) * 0.1

X = np.column_stack([np.ones(100), X_raw])

w_ols = least_squares_normal(X, y)
print(f"OLS weights (ours):    {w_ols}")

w_np = np.linalg.lstsq(X, y, rcond=None)[0]
print(f"OLS weights (numpy):   {w_np}")
print(f"Max difference: {np.max(np.abs(w_ols - w_np)):.2e}")

w_ridge = ridge_regression(X, y, lam=1.0)
print(f"Ridge weights (ours):  {w_ridge}")

from sklearn.linear_model import Ridge
ridge_sk = Ridge(alpha=1.0, fit_intercept=False)
ridge_sk.fit(X, y)
print(f"Ridge weights (sklearn): {ridge_sk.coef_}")
```

## Mettilo in produzione

Questa lezione produce:
- `code/linear_systems.py`, con implementazioni da zero di eliminazione di Gauss, decomposizione LU, decomposizione di Cholesky, minimi quadrati e ridge regression
- `code/linear_systems.ts`, un porting in TypeScript dello stesso file. Confronta i risultati con piccoli solver di riferimento scritti da zero, perché TypeScript non ha NumPy.
- Una dimostrazione funzionante che le equazioni normali e `LinearRegression` di sklearn producono gli stessi pesi

## Esercizi

1. Risolvi il sistema `[[1,2,3],[4,5,6],[7,8,10]] x = [6, 15, 27]` con la tua eliminazione di Gauss, con il tuo solver LU e con `np.linalg.solve`. Verifica che tutti e tre diano la stessa risposta entro la tolleranza della virgola mobile.

2. Genera una matrice casuale X di 50x5 e un target y = X @ w_true + rumore. Ricava w con le equazioni normali, con QR (tramite `np.linalg.qr`), con la SVD (tramite `np.linalg.svd`) e con `np.linalg.lstsq`. Confronta le quattro soluzioni. Misura il numero di condizione di $X^T X$ e spiega come influisce sul metodo di cui ti fidi.

3. Crea una matrice quasi singolare rendendo quasi identiche due colonne (per esempio colonna 2 = colonna 1 + 1e-10 * rumore). Calcola il suo numero di condizione. Risolvi $Ax = b$ con e senza regolarizzazione (aggiungi $0.01 I$). Confronta soluzioni e residui. Spiega perché la regolarizzazione aiuta.

4. Implementa l'algoritmo del gradiente coniugato per una matrice casuale simmetrica definita positiva di 100x100. Conta quante iterazioni servono per convergere a una tolleranza di 1e-8. Confronta con il massimo teorico di $n$ iterazioni.

5. Misura i tempi del tuo solver di Cholesky, del tuo solver LU e di `np.linalg.solve` su matrici simmetriche definite positive di dimensione 10, 50, 200, 500. Fai il grafico dei risultati. Verifica che Cholesky sia circa 2 volte più veloce di LU.

### Suggerimenti

**Esercizio 1.** Chiama `gaussian_elimination(A, b)`, poi `lu_decompose(A)` seguita da `lu_solve(P, L, U, b)`, poi `np.linalg.solve(A, b)`. Controlla ogni risposta con `np.allclose(A @ x, b)` e confronta le tre risposte con `np.allclose`.

**Esercizio 2.** Usa `least_squares_normal` per le equazioni normali e le tre funzioni NumPy per gli altri metodi. Tutte e quattro le risposte dovrebbero essere vicine a `w_true`. Confronta `condition_number(X.T @ X)` con `condition_number(X)`: il primo è il quadrato del secondo, quindi le equazioni normali perdono più precisione.

**Esercizio 3.** Aspettati un numero di condizione superiore a $10^{9}$. Risolvi con `np.linalg.solve` e con `ridge_regression(A, b, 0.01)`, poi confronta `np.linalg.norm(x)` e la norma del residuo per ciascuno. Entrambi i residui possono essere piccoli, ma la soluzione senza regolarizzazione di solito ha voci molto grandi.

**Esercizio 4.** Crea una matrice simmetrica definita positiva con `B @ B.T + n * np.eye(n)`, in modo che ogni autovalore sia positivo. Aggiungi un contatore al ciclo nella tua copia di `conjugate_gradient`, poi verifica che la norma finale del residuo sia sotto 1e-8 e che il conteggio sia al massimo 100.

**Esercizio 5.** Usa le stesse matrici `B @ B.T + n * np.eye(n)` per tutti e tre i solver e misura ogni risoluzione con `time.perf_counter`, prendendo il migliore tra più esecuzioni. Cholesky richiede circa metà dell'aritmetica di LU, quindi il rapporto si vede meglio con le dimensioni maggiori.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Sistema lineare | "Risolvi per x" | Un insieme di equazioni lineari $Ax = b$. Trovare $x$ significa trovare l'input che produce l'output $b$ sotto la trasformazione $A$. |
| Eliminazione di Gauss | "Riduci per righe" | Azzerare sistematicamente le voci sotto la diagonale con operazioni sulle righe, ottenendo un sistema triangolare superiore risolvibile con la sostituzione all'indietro. $O(n^3)$. |
| Pivoting parziale | "Scambia le righe per stabilità" | Prima di eliminare nella colonna $k$, scambia con la posizione del pivot la riga che ha il valore assoluto più grande in quella colonna. Evita divisioni per numeri piccoli. |
| Decomposizione LU | "Fattorizza in triangoli" | Scrivi $A = LU$, dove $L$ è triangolare inferiore (conserva i moltiplicatori) e $U$ è triangolare superiore (la matrice eliminata). Ammortizza il costo $O(n^3)$ su più risoluzioni. |
| Decomposizione QR | "Fattorizzazione ortogonale" | Scrivi $A = QR$, dove $Q$ ha colonne ortonormali e $R$ è triangolare superiore. Più stabile di LU per i minimi quadrati. |
| Decomposizione di Cholesky | "Radice quadrata di una matrice" | Per $A$ simmetrica definita positiva, scrivi $A = LL^T$. Metà del costo di LU. Usata per matrici di covarianza, matrici del kernel e ridge regression. |
| Minimi quadrati | "Il miglior fit quando l'esatto è impossibile" | Minimizzare la somma dei residui al quadrato $\lVert Ax - b \rVert^2$ quando il sistema è sovradeterminato (più equazioni che incognite). |
| Equazioni normali | "La scorciatoia dell'analisi" | $A^T A x = A^T b$. Si ottengono ponendo a zero il gradiente di $\lVert Ax - b \rVert^2$. Questa È la soluzione in forma chiusa della regressione lineare. |
| Pseudoinversa | "Inversione per matrici non quadrate" | $A^+ = V \Sigma^+ U^T$ tramite SVD. Dà la soluzione ai minimi quadrati di norma minima per qualsiasi matrice, quadrata o rettangolare, singolare o no. |
| Numero di condizione | "Quanto è affidabile questa risposta" | $\kappa = \sigma_{\max} / \sigma_{\min}$. Misura la sensibilità alle perturbazioni dell'input. Si perdono circa $\log_{10}(\kappa)$ cifre di precisione. |
| Ridge regression | "Minimi quadrati regolarizzati" | Risolvi $(X^T X + \lambda I) w = X^T y$. Aggiungere $\lambda I$ migliora il condizionamento e riduce i pesi verso zero. Previene l'overfitting. |
| Gradiente coniugato | "Ax=b iterativo per matrici grandi" | Un solver iterativo per sistemi simmetrici definiti positivi. Converge in al massimo $n$ passi. Pratico per grandi sistemi sparsi in cui la fattorizzazione costa troppo. |
| Sistema sovradeterminato | "Più dati che parametri" | $m > n$ in un sistema $m\text{-by-}n$. Non esiste una soluzione esatta. I minimi quadrati trovano la migliore approssimazione. È ogni problema di regressione. |
| Sostituzione all'indietro | "Risolvi dal basso verso l'alto" | Dato un sistema triangolare superiore, risolvi prima l'ultima equazione, poi sostituisci all'indietro. $O(n^2)$. |
| Sostituzione in avanti | "Risolvi dall'alto verso il basso" | Dato un sistema triangolare inferiore, risolvi prima la prima equazione, poi sostituisci in avanti. $O(n^2)$. Usata nel passo L delle risoluzioni LU. |

## Letture consigliate

- [MIT 18.06: Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) (Gilbert Strang) -- il corso di riferimento sui sistemi lineari e sulle fattorizzazioni di matrici
- [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html) (Trefethen & Bau) -- il riferimento standard per capire stabilità numerica, condizionamento e perché gli algoritmi falliscono
- [Matrix Computations](https://www.press.jhu.edu/books/title/10678/matrix-computations) (Golub & Van Loan) -- il riferimento enciclopedico per ogni algoritmo sulle matrici
- [3Blue1Brown: Inverse Matrices](https://www.3blue1brown.com/lessons/inverse-matrices) -- intuizione visiva di cosa significhi geometricamente risolvere $Ax = b$
