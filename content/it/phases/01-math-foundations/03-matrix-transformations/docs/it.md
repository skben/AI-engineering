# Trasformazioni matriciali

> Una matrice è una macchina che rimodella lo spazio. Impara cosa fa a ogni punto e capirai l'intera trasformazione.

**Type:** Build
**Languages:** Python, Julia
**Prerequisites:** Phase 1, Lessons 01-02 (Linear Algebra Intuition, Vectors & Matrices Operations)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Costruire matrici di rotazione, scala, shear (taglio) e riflessione e applicarle a punti 2D e 3D
- Comporre più trasformazioni tramite moltiplicazione di matrici e verificare che l'ordine conta
- Calcolare autovalori e autovettori di matrici 2x2 a partire dall'equazione caratteristica
- Spiegare perché gli autovalori determinano le direzioni della PCA, la stabilità delle RNN e il comportamento dello spectral clustering

## Il problema

Leggi della PCA e trovi scritto "trova gli autovettori della matrice di covarianza". Leggi della stabilità dei modelli e trovi "controlla se tutti gli autovalori hanno modulo minore di 1". Leggi della data augmentation e trovi "applica una rotazione casuale". Niente di tutto questo ha senso finché non capisci cosa fanno le matrici allo spazio dal punto di vista geometrico.

Le matrici non sono solo griglie di numeri. Sono macchine spaziali. Una matrice di rotazione fa ruotare i punti. Una matrice di scala li allunga. Una matrice di shear li inclina. Ogni trasformazione che una rete neurale applica ai dati è una di queste operazioni o una loro composizione. Questa lezione rende concrete quelle operazioni.

## Il concetto

### Le trasformazioni come matrici

Ogni trasformazione lineare in 2D si può scrivere come una matrice 2x2. La matrice ti dice esattamente dove finiscono i vettori di base [1, 0] e [0, 1]. Tutto il resto ne discende.

```mermaid
graph LR
    subgraph Before["Standard Basis"]
        e1["e1 = [1, 0] (along x)"]
        e2["e2 = [0, 1] (along y)"]
    end
    subgraph Transform["Matrix M"]
        M["M = columns are new basis vectors"]
    end
    subgraph After["After Transformation M"]
        e1p["e1' = new x-basis"]
        e2p["e2' = new y-basis"]
    end
    e1 --> M --> e1p
    e2 --> M --> e2p
```

### Rotazione

Una rotazione 2D di un angolo $\theta$ conserva distanze e angoli. Sposta ogni punto lungo un arco di circonferenza.

```mermaid
graph LR
    subgraph Before["Before Rotation"]
        A["A(2, 1)"]
        B["B(0, 2)"]
    end
    subgraph Rot["Rotate 45 degrees"]
        R["R(θ) = [[cos θ, -sin θ], [sin θ, cos θ]]"]
    end
    subgraph After["After Rotation"]
        Ap["A'(0.71, 2.12)"]
        Bp["B'(-1.41, 1.41)"]
    end
    A --> R --> Ap
    B --> R --> Bp
```

In 3D si ruota attorno a un asse. Ogni asse ha la sua matrice di rotazione:

```math
\begin{aligned}
R_z(\theta) &= \begin{bmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{bmatrix} \quad \text{Rotate around z-axis (x-y plane spins, z stays)} \\[6pt]
R_x(\theta) &= \begin{bmatrix} 1 & 0 & 0 \\ 0 & \cos\theta & -\sin\theta \\ 0 & \sin\theta & \cos\theta \end{bmatrix} \quad \text{Rotate around x-axis (y-z plane spins, x stays)} \\[6pt]
R_y(\theta) &= \begin{bmatrix} \cos\theta & 0 & \sin\theta \\ 0 & 1 & 0 \\ -\sin\theta & 0 & \cos\theta \end{bmatrix} \quad \text{Rotate around y-axis (x-z plane spins, y stays)}
\end{aligned}
```

### Scala

La scala allunga o comprime lungo ogni asse in modo indipendente.

```mermaid
graph LR
    subgraph Before["Before Scaling"]
        A["A(2, 1)"]
        B["B(0, 2)"]
    end
    subgraph Scale["Scale sx=2, sy=0.5"]
        S["S = [[2, 0], [0, 0.5]]"]
    end
    subgraph After["After Scaling"]
        Ap["A'(4, 0.5)"]
        Bp["B'(0, 1)"]
    end
    A --> S --> Ap
    B --> S --> Bp
```

### Shear (taglio)

Lo shear inclina un asse tenendo fisso l'altro. Trasforma i rettangoli in parallelogrammi.

```mermaid
graph LR
    subgraph Before["Before Shear"]
        A["A(1, 0)"]
        B["B(0, 1)"]
    end
    subgraph Shear["Shear in x, k=1"]
        Sh["Shx = [[1, k], [0, 1]]"]
    end
    subgraph After["After Shear"]
        Ap["A(1, 0) unchanged"]
        Bp["B'(1, 1) shifted"]
    end
    A --> Sh --> Ap
    B --> Sh --> Bp
```

Matrici di shear:
- `Shx = [[1, k], [0, 1]]` sposta $x$ di $k \cdot y$
- `Shy = [[1, 0], [k, 1]]` sposta $y$ di $k \cdot x$

### Riflessione

La riflessione specchia i punti rispetto a un asse o a una retta.

```mermaid
graph LR
    subgraph Before["Before Reflection"]
        A["A(2, 1)"]
    end
    subgraph Reflect["Reflect across y-axis"]
        R["[[-1, 0], [0, 1]]"]
    end
    subgraph After["After Reflection"]
        Ap["A'(-2, 1)"]
    end
    A --> R --> Ap
```

Matrici di riflessione:
- Riflessione rispetto all'asse y: `[[-1, 0], [0, 1]]`
- Riflessione rispetto all'asse x: `[[1, 0], [0, -1]]`

### Composizione: concatenare le trasformazioni

Applicare la trasformazione A e poi B equivale a moltiplicare le loro matrici: `result = B @ A @ point`. L'ordine conta. Ruotare e poi scalare dà risultati diversi dallo scalare e poi ruotare.

```mermaid
graph LR
    subgraph Path1["Rotate 90 then Scale (2, 0.5)"]
        P1["(1, 0)"] -->|"Rotate 90"| P2["(0, 1)"] -->|"Scale"| P3["(0, 0.5)"]
    end
```

Composizione: `S @ R = [[0, -2], [0.5, 0]]`

```mermaid
graph LR
    subgraph Path2["Scale (2, 0.5) then Rotate 90"]
        Q1["(1, 0)"] -->|"Scale"| Q2["(2, 0)"] -->|"Rotate 90"| Q3["(0, 2)"]
    end
```

Composizione: `R @ S = [[0, -0.5], [2, 0]]`

Risultati diversi. La moltiplicazione di matrici non è commutativa.

### Autovalori e autovettori

La maggior parte dei vettori cambia direzione quando una matrice li colpisce. Gli autovettori sono speciali: la matrice li scala soltanto, senza mai ruotarli. Il fattore di scala è l'autovalore.

```
A @ v = lambda * v

v is the eigenvector (direction that survives)
lambda is the eigenvalue (how much it stretches)

Example: A = | 2  1 |
             | 1  2 |

Eigenvector [1, 1] with eigenvalue 3:
  A @ [1,1] = [3, 3] = 3 * [1, 1]     (same direction, scaled by 3)

Eigenvector [1, -1] with eigenvalue 1:
  A @ [1,-1] = [1, -1] = 1 * [1, -1]  (same direction, unchanged)
```

La matrice stira lo spazio di 3 volte lungo [1, 1] e lascia invariato [1, -1]. Ogni altra direzione è una miscela di queste due.

### Autodecomposizione

Se una matrice ha $n$ autovettori linearmente indipendenti, si può decomporre così:

```
A = V @ D @ V^(-1)

V = matrix whose columns are eigenvectors
D = diagonal matrix of eigenvalues
V^(-1) = inverse of V

This says: rotate into eigenvector coordinates, scale along each axis, rotate back.
```

### Perché gli autovalori contano

**PCA.** Gli autovettori della matrice di covarianza sono le componenti principali. Gli autovalori ti dicono quanta varianza cattura ogni componente. Ordina per autovalore, tieni le prime $k$ e hai la riduzione di dimensionalità.

**Stabilità.** Nelle reti ricorrenti e nei sistemi dinamici, gli autovalori con modulo > 1 fanno esplodere gli output. Con modulo < 1 li fanno svanire. È il problema dei gradienti che svaniscono o esplodono detto in una frase.

**Metodi spettrali.** Le graph neural network usano gli autovalori della matrice di adiacenza. Lo spectral clustering usa gli autovalori del Laplaciano. Gli autovettori rivelano la struttura del grafo.

### Il determinante come fattore di scala del volume

Il determinante di una matrice di trasformazione ti dice di quanto scala l'area (2D) o il volume (3D).

```
det = 1:   area preserved (rotation)
det = 2:   area doubled
det = 0:   space crushed to lower dimension (singular)
det = -1:  area preserved but orientation flipped (reflection)

| det(Rotation) | = 1        (always)
| det(Scale sx, sy) | = sx * sy
| det(Shear) | = 1           (area preserved)
| det(Reflection) | = -1     (orientation flipped)
```

```figure
matrix-transform
```

## Costruiscilo

### Passo 1: matrici di trasformazione da zero (Python)

```python
import math

def rotation_2d(theta):
    c, s = math.cos(theta), math.sin(theta)
    return [[c, -s], [s, c]]

def scaling_2d(sx, sy):
    return [[sx, 0], [0, sy]]

def shearing_2d(kx, ky):
    return [[1, kx], [ky, 1]]

def reflection_x():
    return [[1, 0], [0, -1]]

def reflection_y():
    return [[-1, 0], [0, 1]]

def mat_vec_mul(matrix, vector):
    return [
        sum(matrix[i][j] * vector[j] for j in range(len(vector)))
        for i in range(len(matrix))
    ]

def mat_mul(a, b):
    rows_a, cols_b = len(a), len(b[0])
    cols_a = len(a[0])
    return [
        [sum(a[i][k] * b[k][j] for k in range(cols_a)) for j in range(cols_b)]
        for i in range(rows_a)
    ]

point = [1.0, 0.0]
angle = math.pi / 4

rotated = mat_vec_mul(rotation_2d(angle), point)
print(f"Rotate (1,0) by 45 deg: ({rotated[0]:.4f}, {rotated[1]:.4f})")

scaled = mat_vec_mul(scaling_2d(2, 3), [1.0, 1.0])
print(f"Scale (1,1) by (2,3): ({scaled[0]:.1f}, {scaled[1]:.1f})")

sheared = mat_vec_mul(shearing_2d(1, 0), [1.0, 1.0])
print(f"Shear (1,1) kx=1: ({sheared[0]:.1f}, {sheared[1]:.1f})")

reflected = mat_vec_mul(reflection_y(), [2.0, 1.0])
print(f"Reflect (2,1) across y: ({reflected[0]:.1f}, {reflected[1]:.1f})")
```

### Passo 2: composizione di trasformazioni

```python
R = rotation_2d(math.pi / 2)
S = scaling_2d(2, 0.5)

rotate_then_scale = mat_mul(S, R)
scale_then_rotate = mat_mul(R, S)

point = [1.0, 0.0]
result1 = mat_vec_mul(rotate_then_scale, point)
result2 = mat_vec_mul(scale_then_rotate, point)

print(f"Rotate 90 then scale: ({result1[0]:.2f}, {result1[1]:.2f})")
print(f"Scale then rotate 90: ({result2[0]:.2f}, {result2[1]:.2f})")
print(f"Same? {result1 == result2}")
```

### Passo 3: autovalori da zero (2x2)

Per una matrice 2x2 `[[a, b], [c, d]]`, gli autovalori risolvono l'equazione caratteristica: $\lambda^2 - (a+d)\lambda + (ad - bc) = 0$.

```python
def eigenvalues_2x2(matrix):
    a, b = matrix[0]
    c, d = matrix[1]
    trace = a + d
    det = a * d - b * c
    discriminant = trace ** 2 - 4 * det
    if discriminant < 0:
        real = trace / 2
        imag = (-discriminant) ** 0.5 / 2
        return (complex(real, imag), complex(real, -imag))
    sqrt_disc = discriminant ** 0.5
    return ((trace + sqrt_disc) / 2, (trace - sqrt_disc) / 2)

def eigenvector_2x2(matrix, eigenvalue):
    a, b = matrix[0]
    c, d = matrix[1]
    if abs(b) > 1e-10:
        v = [b, eigenvalue - a]
    elif abs(c) > 1e-10:
        v = [eigenvalue - d, c]
    else:
        if abs(a - eigenvalue) < 1e-10:
            v = [1, 0]
        else:
            v = [0, 1]
    mag = (v[0] ** 2 + v[1] ** 2) ** 0.5
    return [v[0] / mag, v[1] / mag]

A = [[2, 1], [1, 2]]
vals = eigenvalues_2x2(A)
print(f"Matrix: {A}")
print(f"Eigenvalues: {vals[0]:.4f}, {vals[1]:.4f}")

for val in vals:
    vec = eigenvector_2x2(A, val)
    result = mat_vec_mul(A, vec)
    scaled = [val * vec[0], val * vec[1]]
    print(f"  lambda={val:.1f}, v={[round(x,4) for x in vec]}")
    print(f"    A@v = {[round(x,4) for x in result]}")
    print(f"    l*v = {[round(x,4) for x in scaled]}")
```

### Passo 4: il determinante come fattore di scala del volume

```python
def det_2x2(matrix):
    return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]

print(f"det(rotation 45) = {det_2x2(rotation_2d(math.pi/4)):.4f}")
print(f"det(scale 2,3)   = {det_2x2(scaling_2d(2, 3)):.1f}")
print(f"det(shear kx=1)  = {det_2x2(shearing_2d(1, 0)):.1f}")
print(f"det(reflect y)   = {det_2x2(reflection_y()):.1f}")

singular = [[1, 2], [2, 4]]
print(f"det(singular)     = {det_2x2(singular):.1f}")
print("Singular: columns are proportional, space collapses to a line.")
```

## Usalo

NumPy gestisce tutto questo con routine ottimizzate.

```python
import numpy as np

theta = np.pi / 4
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])

point = np.array([1.0, 0.0])
print(f"Rotate (1,0) by 45 deg: {R @ point}")

S = np.diag([2.0, 3.0])
composed = S @ R
print(f"Scale(2,3) after Rotate(45): {composed @ point}")

A = np.array([[2, 1], [1, 2]], dtype=float)
eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"\nEigenvalues: {eigenvalues}")
print(f"Eigenvectors (columns):\n{eigenvectors}")

for i in range(len(eigenvalues)):
    v = eigenvectors[:, i]
    lam = eigenvalues[i]
    print(f"  A @ v{i} = {A @ v}, lambda * v{i} = {lam * v}")

print(f"\ndet(R) = {np.linalg.det(R):.4f}")
print(f"det(S) = {np.linalg.det(S):.1f}")

B = np.array([[3, 1], [0, 2]], dtype=float)
vals, vecs = np.linalg.eig(B)
D = np.diag(vals)
V = vecs
reconstructed = V @ D @ np.linalg.inv(V)
print(f"\nEigendecomposition A = V @ D @ V^-1:")
print(f"Original:\n{B}")
print(f"Reconstructed:\n{reconstructed}")
```

### Rotazioni 3D con NumPy

```python
def rotation_3d_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def rotation_3d_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

point_3d = np.array([1.0, 0.0, 0.0])
rotated_z = rotation_3d_z(np.pi / 2) @ point_3d
rotated_x = rotation_3d_x(np.pi / 2) @ point_3d

print(f"\n3D point: {point_3d}")
print(f"Rotate 90 around z: {np.round(rotated_z, 4)}")
print(f"Rotate 90 around x: {np.round(rotated_x, 4)}")
```

## Mettilo in produzione

Questa lezione costruisce le fondamenta geometriche per la PCA (Phase 2) e per l'analisi dei pesi delle reti neurali. Il codice per autovalori e autovettori scritto qui è lo stesso algoritmo che alimenta la riduzione di dimensionalità, lo spectral clustering e l'analisi di stabilità nei sistemi di ML in produzione.

## Esercizi

1. Applica rotazione, scala e shear a un quadrato unitario (vertici in [0,0], [1,0], [1,1], [0,1]). Stampa i vertici trasformati per ciascuna. Verifica che la rotazione conservi le distanze tra i vertici.

2. Trova a mano gli autovalori della matrice [[4, 2], [1, 3]] con l'equazione caratteristica. Poi verificali con la tua funzione scritta da zero e con NumPy.

3. Crea una composizione di tre trasformazioni (ruota di 30 gradi, scala di [1.5, 0.8], shear con kx=0.3) e applicala a 8 punti disposti su una circonferenza. Stampa le coordinate prima e dopo. Calcola il determinante della matrice composta e verifica che sia uguale al prodotto dei singoli determinanti.

### Suggerimenti

**Esercizio 1.** Applica `rotation_2d`, `scaling_2d` e `shearing_2d` a ogni vertice con `mat_vec_mul`. Per la rotazione, calcola le 4 lunghezze dei lati e le 2 diagonali prima e dopo: ognuna deve restare uguale.

**Esercizio 2.** Scrivi l'equazione caratteristica $\lambda^2 - (\text{trace})\lambda + \det = 0$ e risolvila. Verifica che i tuoi due valori sommino alla traccia (7) e si moltiplichino nel determinante (10), poi confrontali con `eigenvalues_2x2` e `np.linalg.eigvals`.

**Esercizio 3.** Costruisci le tre matrici, con `shearing_2d(0.3, 0)` per lo shear, moltiplicale con `mat_mul` nell'ordine di applicazione e applica il risultato a 8 punti $(\cos\theta, \sin\theta)$. La rotazione ha determinante 1 e lo shear ha determinante 1, quindi `det_2x2` della composizione deve essere uguale a $1.5 \times 0.8 = 1.2$.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Matrice di rotazione | "Fa girare le cose" | Una matrice ortogonale che sposta i punti lungo archi di circonferenza conservando distanze e angoli. Il determinante è sempre 1. |
| Matrice di scala | "Ingrandisce le cose" | Una matrice diagonale che allunga o comprime in modo indipendente lungo ogni asse. Il determinante è il prodotto dei fattori di scala. |
| Matrice di shear | "Inclina le cose" | Una matrice che sposta una coordinata in proporzione a un'altra, trasformando i rettangoli in parallelogrammi. Il determinante è 1. |
| Riflessione | "Specchia le cose" | Una matrice che ribalta lo spazio rispetto a un asse o a un piano. Il determinante è -1. |
| Composizione | "Fai due cose" | Moltiplicare matrici di trasformazione per concatenare le operazioni. L'ordine conta: B @ A significa applicare prima A, poi B. |
| Autovettore | "Direzione speciale" | Una direzione che la matrice si limita a scalare, senza mai ruotarla. L'impronta digitale della trasformazione. |
| Autovalore | "Quanto si stira" | Il fattore scalare con cui la matrice scala il suo autovettore. Può essere negativo (ribaltamento) o complesso (rotazione). |
| Autodecomposizione | "Smonta la matrice" | Scrivere una matrice come $V D V^{-1}$, separandola nelle sue direzioni e intensità fondamentali di scala. |
| Determinante | "Un solo numero da una matrice" | Il fattore con cui la trasformazione scala l'area (2D) o il volume (3D). Zero significa che la trasformazione è irreversibile. |
| Equazione caratteristica | "Da dove vengono gli autovalori" | $\det(A - \lambda I) = 0$. Il polinomio le cui radici sono gli autovalori. |

## Letture consigliate

- [3Blue1Brown: Linear Transformations](https://www.3blue1brown.com/lessons/linear-transformations) -- intuizione visiva di come le matrici rimodellano lo spazio
- [3Blue1Brown: Eigenvectors and Eigenvalues](https://www.3blue1brown.com/lessons/eigenvalues) -- la migliore spiegazione visiva del significato geometrico degli autovettori
- [MIT 18.06 Lecture 21: Eigenvalues and Eigenvectors](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) -- il classico trattamento di Gilbert Strang
