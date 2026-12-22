# Intuizione di algebra lineare

> Ogni modello di AI è solo matematica delle matrici con un cappello elegante.

**Type:** Learn
**Languages:** Python, Julia
**Prerequisites:** Phase 0
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Implementare da zero in Python le operazioni su vettori e matrici (somma, prodotto scalare, moltiplicazione di matrici)
- Spiegare geometricamente cosa fanno il prodotto scalare, la proiezione e il processo di Gram-Schmidt
- Determinare l'indipendenza lineare, il rango e la base di un insieme di vettori tramite riduzione per righe
- Collegare i concetti di algebra lineare alle loro applicazioni nell'AI: embedding, score di attenzione e LoRA

## Il problema

Apri un qualsiasi paper di ML. Già nella prima pagina trovi vettori, matrici, prodotti scalari e trasformazioni. Senza l'intuizione dell'algebra lineare sono solo simboli. Con quell'intuizione puoi vedere cosa fa davvero una rete neurale: sposta punti nello spazio.

Non devi essere un matematico. Devi vedere cosa significano queste operazioni dal punto di vista geometrico, e poi scriverle tu stesso in codice.

## Il concetto

### I vettori sono punti (e direzioni)

Un vettore è solo una lista di numeri. Ma quei numeri hanno un significato: sono coordinate nello spazio.

**Vettore 2D [3, 2]:**

| x | y | Punto |
|---|---|-------|
| 3 | 2 | Il vettore va dall'origine (0,0) al punto (3, 2) del piano |

Il vettore ha modulo $\sqrt{3^2 + 2^2} = \sqrt{13}$ e punta verso l'alto e a destra.

Nell'AI i vettori rappresentano tutto:
- Una parola → un vettore di 768 numeri (il suo "significato" nello spazio degli embedding)
- Un'immagine → un vettore di milioni di valori di pixel
- Un utente → un vettore di preferenze

### Le matrici sono trasformazioni

Una matrice trasforma un vettore in un altro. Può ruotare, scalare, stirare o proiettare.

```mermaid
graph LR
    subgraph Before
        A["Point A"]
        B["Point B"]
    end
    subgraph Matrix["Matrix Multiplication"]
        M["M (transformation)"]
    end
    subgraph After
        A2["Point A'"]
        B2["Point B'"]
    end
    A --> M
    B --> M
    M --> A2
    M --> B2
```

Nell'AI le matrici SONO il modello:
- I pesi di una rete neurale → matrici che trasformano l'input in output
- Gli score di attenzione → matrici che decidono su cosa concentrarsi
- Gli embedding → matrici che mappano le parole in vettori

### Il prodotto scalare misura la somiglianza

Il prodotto scalare di due vettori ti dice quanto sono simili.

```math
\begin{aligned}
a \cdot b &= a_1 \times b_1 + a_2 \times b_2 + \cdots + a_n \times b_n \\[4pt]
\text{Same direction:} \quad a \cdot b &> 0 \quad \text{(similar)} \\
\text{Perpendicular:} \quad a \cdot b &= 0 \quad \text{(unrelated)} \\
\text{Opposite direction:} \quad a \cdot b &< 0 \quad \text{(dissimilar)}
\end{aligned}
```

È letteralmente il modo in cui funzionano i motori di ricerca, i sistemi di raccomandazione e il RAG: si cercano i vettori con prodotto scalare alto.

### Indipendenza lineare

I vettori sono linearmente indipendenti se nessun vettore dell'insieme si può scrivere come combinazione degli altri. Se $v_1, v_2, v_3$ sono indipendenti, generano uno spazio 3D. Se uno è combinazione degli altri, generano solo un piano.

Perché conta per l'AI: la tua matrice delle feature dovrebbe avere colonne linearmente indipendenti. Se due feature sono perfettamente correlate (linearmente dipendenti), il modello non riesce a distinguere i loro effetti. Questo causa multicollinearità nella regressione: la matrice dei pesi diventa instabile e piccole variazioni dell'input producono oscillazioni enormi dell'output.

**Esempio concreto:**

```
v1 = [1, 0, 0]
v2 = [0, 1, 0]
v3 = [2, 1, 0]   # v3 = 2*v1 + v2
```

$v_1$ e $v_2$ sono indipendenti: nessuno dei due è un multiplo scalare o una combinazione dell'altro. Ma $v_3 = 2 v_1 + v_2$, quindi $\lbrace v_1, v_2, v_3 \rbrace$ è un insieme dipendente. Questi tre vettori giacciono tutti nel piano xy. Comunque tu li combini, non puoi raggiungere [0, 0, 1]. Hai tre vettori ma solo due dimensioni di libertà.

In un dataset: se feature_3 = 2*feature_1 + feature_2, aggiungere feature_3 non dà al modello alcuna informazione nuova. Peggio ancora, rende singolari le equazioni normali: non esiste una soluzione unica per i pesi.

### Base e rango

Una base è un insieme minimo di vettori linearmente indipendenti che generano l'intero spazio. Il numero di vettori della base è la dimensione dello spazio.

La base standard dello spazio 3D è {[1,0,0], [0,1,0], [0,0,1]}. Ma qualsiasi terna di vettori indipendenti in 3D è una base valida. Scegliere una base significa scegliere un sistema di coordinate.

Rango di una matrice = numero di colonne linearmente indipendenti = numero di righe linearmente indipendenti. Se $\text{rank} < \min(\text{rows}, \text{cols})$, la matrice è a rango deficiente. Questo significa che:
- Il sistema ha infinite soluzioni (oppure nessuna)
- Nella trasformazione si perde informazione
- La matrice non può essere invertita

| Situazione | Rango | Cosa significa per il ML |
|-----------|------|---------------------|
| Rango pieno $(\text{rank} = \min(m, n))$ | Massimo possibile | Con almeno tante righe quante colonne (rango pieno per colonne), la soluzione ai minimi quadrati è unica. Con meno righe che colonne, infinite soluzioni si adattano esattamente. |
| Rango deficiente $(\text{rank} < \min(m, n))$ | Sotto il massimo | Le feature sono ridondanti. Infinite soluzioni per i pesi. Serve la regolarizzazione. |
| Rango 1 | 1 | Ogni colonna è una copia scalata di un solo vettore. Tutti i dati giacciono su una retta. |
| Quasi rango deficiente (valori singolari piccoli) | Numericamente basso | La matrice è mal condizionata. Un piccolo rumore nell'input provoca grandi variazioni dell'output. Usa il troncamento SVD o la ridge regression. |

### Proiezione

Proiettare il vettore **a** sul vettore **b** dà la componente di **a** nella direzione di **b**:

```math
\mathop{\mathrm{proj}}_b(a) = \frac{a \cdot b}{b \cdot b} \, b
```

Il residuo $(a - \mathop{\mathrm{proj}}_b(a))$ è perpendicolare a $b$. Questa decomposizione ortogonale è il fondamento dell'adattamento ai minimi quadrati.

La proiezione è ovunque nel ML:
- La regressione lineare minimizza la distanza dalle osservazioni allo spazio delle colonne: la soluzione È una proiezione
- La PCA proietta i dati sulle direzioni di massima varianza
- L'attenzione nei transformer calcola proiezioni delle query sulle key

```mermaid
graph LR
    subgraph Projection["Projection of a onto b"]
        direction TB
        O["Origin"] --> |"b (direction)"| B["b"]
        O --> |"a (original)"| A["a"]
        O --> |"proj_b(a)"| P["projection"]
        A -.-> |"residual (perpendicular)"| P
    end
```

**Esempio:** $a = [3, 4]$, $b = [1, 0]$

$\mathop{\mathrm{proj}}_b(a) = (3 \cdot 1 + 4 \cdot 0) / (1 \cdot 1 + 0 \cdot 0) \cdot [1, 0] = 3 \cdot [1, 0] = [3, 0]$

La proiezione scarta la componente y. È la riduzione di dimensionalità nella sua forma più semplice: si buttano via le direzioni che non interessano.

### Processo di Gram-Schmidt

Serve a convertire qualsiasi insieme di vettori indipendenti in una base ortonormale. Ortonormale significa che ogni vettore ha lunghezza 1 e ogni coppia è perpendicolare.

L'algoritmo:
1. Prendi il primo vettore e normalizzalo
2. Prendi il secondo vettore, sottrai la sua proiezione sul primo, normalizza
3. Prendi il terzo vettore, sottrai le sue proiezioni su tutti i vettori precedenti, normalizza
4. Ripeti per i vettori rimanenti

```
Input:  v1, v2, v3, ... (linearly independent)

u1 = v1 / |v1|

w2 = v2 - (v2 dot u1) * u1
u2 = w2 / |w2|

w3 = v3 - (v3 dot u1) * u1 - (v3 dot u2) * u2
u3 = w3 / |w3|

Output: u1, u2, u3, ... (orthonormal basis)
```

È così che funziona internamente la decomposizione QR. Q è la base ortonormale, R contiene i coefficienti di proiezione. La decomposizione QR si usa per:
- Risolvere sistemi lineari (più stabile dell'eliminazione di Gauss)
- Calcolare gli autovalori (algoritmo QR)
- La regressione ai minimi quadrati (il metodo numerico standard)

```figure
eigen-directions
```

## Costruiscilo

### Passo 1: vettori da zero (Python)

```python
class Vector:
    def __init__(self, components):
        self.components = list(components)
        self.dim = len(self.components)

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.components, other.components)])

    def __sub__(self, other):
        return Vector([a - b for a, b in zip(self.components, other.components)])

    def dot(self, other):
        return sum(a * b for a, b in zip(self.components, other.components))

    def magnitude(self):
        return sum(x**2 for x in self.components) ** 0.5

    def normalize(self):
        mag = self.magnitude()
        return Vector([x / mag for x in self.components])

    def cosine_similarity(self, other):
        return self.dot(other) / (self.magnitude() * other.magnitude())

    def __repr__(self):
        return f"Vector({self.components})"


a = Vector([1, 2, 3])
b = Vector([4, 5, 6])

print(f"a + b = {a + b}")
print(f"a · b = {a.dot(b)}")
print(f"|a| = {a.magnitude():.4f}")
print(f"cosine similarity = {a.cosine_similarity(b):.4f}")
```

### Passo 2: matrici da zero (Python)

```python
class Matrix:
    def __init__(self, rows):
        self.rows = [list(row) for row in rows]
        self.shape = (len(self.rows), len(self.rows[0]))

    def __matmul__(self, other):
        if isinstance(other, Vector):
            return Vector([
                sum(self.rows[i][j] * other.components[j] for j in range(self.shape[1]))
                for i in range(self.shape[0])
            ])
        rows = []
        for i in range(self.shape[0]):
            row = []
            for j in range(other.shape[1]):
                row.append(sum(
                    self.rows[i][k] * other.rows[k][j]
                    for k in range(self.shape[1])
                ))
            rows.append(row)
        return Matrix(rows)

    def transpose(self):
        return Matrix([
            [self.rows[j][i] for j in range(self.shape[0])]
            for i in range(self.shape[1])
        ])

    def __repr__(self):
        return f"Matrix({self.rows})"


rotation_90 = Matrix([[0, -1], [1, 0]])
point = Vector([3, 1])

rotated = rotation_90 @ point
print(f"Original: {point}")
print(f"Rotated 90°: {rotated}")
```

### Passo 3: perché conta per l'AI

```python
import random

random.seed(42)
weights = Matrix([[random.gauss(0, 0.1) for _ in range(3)] for _ in range(2)])
input_vector = Vector([1.0, 0.5, -0.3])

output = weights @ input_vector
print(f"Input (3D): {input_vector}")
print(f"Output (2D): {output}")
print("This is what a neural network layer does -- matrix multiplication.")
```

### Passo 4: versione Julia

```julia
a = [1.0, 2.0, 3.0]
b = [4.0, 5.0, 6.0]

println("a + b = ", a + b)
println("a · b = ", a ⋅ b)       # Julia supports unicode operators
println("|a| = ", √(a ⋅ a))
println("cosine = ", (a ⋅ b) / (√(a ⋅ a) * √(b ⋅ b)))

# Matrix-vector multiplication
W = [0.1 -0.2 0.3; 0.4 0.5 -0.1]
x = [1.0, 0.5, -0.3]
println("Wx = ", W * x)
println("This is a neural network layer.")
```

### Passo 5: indipendenza lineare e proiezione da zero (Python)

```python
def is_linearly_independent(vectors):
    n = len(vectors)
    dim = len(vectors[0].components)
    mat = Matrix([v.components[:] for v in vectors])
    rows = [row[:] for row in mat.rows]
    rank = 0
    for col in range(dim):
        pivot = None
        for row in range(rank, len(rows)):
            if abs(rows[row][col]) > 1e-10:
                pivot = row
                break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        scale = rows[rank][col]
        rows[rank] = [x / scale for x in rows[rank]]
        for row in range(len(rows)):
            if row != rank and abs(rows[row][col]) > 1e-10:
                factor = rows[row][col]
                rows[row] = [rows[row][j] - factor * rows[rank][j] for j in range(dim)]
        rank += 1
    return rank == n


def project(a, b):
    scalar = a.dot(b) / b.dot(b)
    return Vector([scalar * x for x in b.components])


def gram_schmidt(vectors):
    orthonormal = []
    for v in vectors:
        w = v
        for u in orthonormal:
            proj = project(w, u)
            w = w - proj
        if w.magnitude() < 1e-10:
            continue
        orthonormal.append(w.normalize())
    return orthonormal


v1 = Vector([1, 0, 0])
v2 = Vector([1, 1, 0])
v3 = Vector([1, 1, 1])
basis = gram_schmidt([v1, v2, v3])
for i, u in enumerate(basis):
    print(f"u{i+1} = {u}")
    print(f"  |u{i+1}| = {u.magnitude():.6f}")

print(f"u1 · u2 = {basis[0].dot(basis[1]):.6f}")
print(f"u1 · u3 = {basis[0].dot(basis[2]):.6f}")
print(f"u2 · u3 = {basis[1].dot(basis[2]):.6f}")
```

## Usalo

Ora la stessa cosa con NumPy, cioè ciò che userai davvero nella pratica:

```python
import numpy as np

a = np.array([1, 2, 3], dtype=float)
b = np.array([4, 5, 6], dtype=float)

print(f"a + b = {a + b}")
print(f"a · b = {np.dot(a, b)}")
print(f"|a| = {np.linalg.norm(a):.4f}")
print(f"cosine = {np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)):.4f}")

W = np.random.randn(2, 3) * 0.1
x = np.array([1.0, 0.5, -0.3])
print(f"Wx = {W @ x}")
```

### Rango, proiezione e QR con NumPy

```python
import numpy as np

A = np.array([[1, 2], [2, 4]])
print(f"Rank: {np.linalg.matrix_rank(A)}")

a = np.array([3, 4])
b = np.array([1, 0])
proj = (np.dot(a, b) / np.dot(b, b)) * b
print(f"Projection of {a} onto {b}: {proj}")

Q, R = np.linalg.qr(np.random.randn(3, 3))
print(f"Q is orthogonal: {np.allclose(Q @ Q.T, np.eye(3))}")
print(f"R is upper triangular: {np.allclose(R, np.triu(R))}")
```

### PyTorch: i tensori sono vettori con autodiff

```python
import torch

x = torch.randn(3, requires_grad=True)
y = torch.tensor([1.0, 0.0, 0.0])

similarity = torch.dot(x, y)
similarity.backward()

print(f"x = {x.data}")
print(f"y = {y.data}")
print(f"dot product = {similarity.item():.4f}")
print(f"d(dot)/dx = {x.grad}")
```

Il gradiente del prodotto scalare rispetto a x è semplicemente y. PyTorch lo ha calcolato automaticamente. Ogni operazione di una rete neurale è costruita da operazioni come queste (moltiplicazioni di matrici, prodotti scalari, proiezioni) e l'autodiff traccia i gradienti attraverso tutte.

Hai appena costruito da zero ciò che NumPy fa in una riga. Ora sai cosa succede sotto il cofano.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-linear-algebra-tutor.md` -- un prompt per assistenti AI che insegna l'algebra lineare attraverso l'intuizione geometrica

## Collegamenti

Tutto in questa lezione si collega a parti specifiche dell'AI moderna:

| Concetto | Dove compare |
|---------|------------------|
| Prodotto scalare | Score di attenzione nei transformer, similarità del coseno nel RAG |
| Moltiplicazione di matrici | Ogni layer di rete neurale, ogni trasformazione lineare |
| Indipendenza lineare | Selezione delle feature, come evitare la multicollinearità |
| Rango | Capire se un sistema è risolvibile, LoRA (low-rank adaptation) |
| Proiezione | Regressione lineare (proiezione sullo spazio delle colonne), PCA |
| Gram-Schmidt / QR | Risolutori numerici, calcolo degli autovalori |
| Base ortonormale | Calcolo numerico stabile, trasformazioni di whitening |

LoRA merita una menzione speciale. Fa il fine-tuning dei modelli linguistici di grandi dimensioni scomponendo gli aggiornamenti dei pesi in matrici a basso rango. Invece di aggiornare una matrice di pesi 4096x4096 (16M parametri), LoRA aggiorna due matrici di dimensioni 4096x16 e 16x4096 (131K parametri). Il vincolo di rango 16 significa che LoRA assume che l'aggiornamento dei pesi viva in un sottospazio a 16 dimensioni dell'intero spazio a 4096 dimensioni. Questa è algebra lineare che fa un lavoro vero.

## Esercizi

1. Implementa `Vector.angle_between(other)` che restituisce l'angolo in gradi tra due vettori
2. Crea una matrice di scala 2D che raddoppia la coordinata x e triplica la coordinata y, poi applicala al vettore [1, 1]
3. Dati 5 vettori casuali simili a parole (dimensione 50), trova i due più simili usando la similarità del coseno
4. Verifica che l'output di Gram-Schmidt sia davvero ortonormale: controlla che ogni coppia abbia prodotto scalare 0 e che ogni vettore abbia modulo 1
5. Crea una matrice 3x3 di rango 2. Verificalo con il metodo `rank()`. Poi spiega quale oggetto geometrico generano le colonne.
6. Proietta il vettore [1, 2, 3] su [1, 1, 1]. Cosa rappresenta geometricamente il risultato?

### Suggerimenti

**Esercizio 1.** Parti da `cosine_similarity`, mantieni il valore tra -1 e 1, poi calcola l'arcocoseno e converti i radianti in gradi. Controlla che `Vector([1, 0])` e `Vector([0, 1])` diano 90 e che un vettore con se stesso dia 0.

**Esercizio 2.** Metti i due fattori di scala sulla diagonale di una matrice 2x2 e metti 0 nelle altre due celle. Il risultato per [1, 1] deve essere [2, 3].

**Esercizio 3.** Calcola la similarità del coseno per ogni coppia dei 5 vettori (10 coppie) e tieni il valore più grande. Verifica prima il tuo ciclo con un vettore contro se stesso, che deve dare 1.

**Esercizio 4.** Usa `gram_schmidt` su tre vettori indipendenti, poi calcola `dot` per ogni coppia e `magnitude` per ogni vettore. Confronta con una tolleranza come `1e-9`, perché la virgola mobile non dà zeri esatti.

**Esercizio 5.** Fai in modo che la terza riga o colonna sia la somma delle prime due, così una direzione si ripete. `rank()` deve restituire 2, e le colonne generano quindi un piano passante per l'origine.

**Esercizio 6.** Calcola la scala $\frac{a \cdot b}{b \cdot b}$ e moltiplica $b$ per essa, oppure chiama `project_onto`. Verifica che il resto $a$ meno la proiezione abbia prodotto scalare 0 con [1, 1, 1].

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Vettore | "Una freccia" | Una lista di numeri che rappresenta un punto o una direzione nello spazio n-dimensionale |
| Matrice | "Una tabella di numeri" | Una trasformazione che mappa i vettori da uno spazio a un altro |
| Prodotto scalare | "Moltiplica e somma" | Una misura di quanto due vettori sono allineati: il cuore della ricerca per similarità |
| Embedding | "Una magia dell'AI" | Un vettore che rappresenta il significato di qualcosa (parola, immagine, utente) |
| Indipendenza lineare | "Non si sovrappongono" | Nessun vettore dell'insieme si può scrivere come combinazione degli altri |
| Rango | "Quante dimensioni" | Il numero di colonne (o righe) linearmente indipendenti di una matrice |
| Proiezione | "L'ombra" | La componente di un vettore nella direzione di un altro |
| Base | "Gli assi delle coordinate" | Un insieme minimo di vettori indipendenti che generano lo spazio |
| Ortonormale | "Vettori unitari perpendicolari" | Vettori mutuamente perpendicolari e ciascuno di lunghezza 1 |

## Riepilogo

| Formula | Significato |
|---------|---------|
| $a \cdot b = \sum_i a_i b_i$ | Prodotto scalare. Misura l'allineamento ed è il cuore degli score di attenzione e della similarità del coseno |
| $\cos\theta = \frac{a \cdot b}{\lvert a\rvert \lvert b\rvert}$ | Angolo tra vettori. 1 è la stessa direzione, 0 è ortogonale |
| $\lvert a\rvert = \sqrt{a \cdot a}$ | Modulo (lunghezza) del vettore |
| $y = Ax, y_i = \sum_j A_{ij} x_j$ | Prodotto matrice-vettore. Un layer di rete neurale lo applica a ogni input |
| $\text{proj}_b a = \frac{a \cdot b}{b \cdot b} b$ | Proiezione di $a$ su $b$, la parte di $a$ lungo $b$ |
| $b^\perp = a - \text{proj}_b a$ | Componente di $a$ perpendicolare a $b$, usata in Gram-Schmidt |
| $\text{rank}(A) \leq \min(m,n)$ | Rango, il numero di colonne indipendenti. Decide se $Ax = b$ ha una soluzione |
| $\Delta W = BA$, $B$ is 4096×16, $A$ is 16×4096 | Aggiornamento a basso rango. LoRA sostituisce un aggiornamento 4096×4096 (16M parametri) con due fattori di rango 16 (131K parametri) |
| Orthonormal basis: $\lvert v_i\rvert = 1, v_i \cdot v_j = 0$ | Trasformazioni stabili e reversibili come il whitening e la decomposizione QR |
