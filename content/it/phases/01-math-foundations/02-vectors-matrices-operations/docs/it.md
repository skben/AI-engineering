# Vettori, matrici e operazioni

> Ogni rete neurale è solo moltiplicazione di matrici con qualche passaggio in più.

**Type:** Build
**Languages:** Python, Julia
**Prerequisites:** Phase 1, Lesson 01 (Linear Algebra Intuition)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Costruire una classe Matrix con operazioni elemento per elemento, moltiplicazione di matrici, trasposta, determinante e inversa
- Distinguere la moltiplicazione elemento per elemento dalla moltiplicazione di matrici e spiegare quando si applica ciascuna
- Implementare un singolo layer denso di rete neurale (`relu(W @ x + b)`) usando solo la classe Matrix scritta da zero
- Spiegare le regole del broadcasting e come funziona l'aggiunta del bias nei framework di reti neurali

## Il problema

Vuoi costruire una rete neurale. Leggi il codice e trovi questo:

```
output = activation(weights @ input + bias)
```

Quella `@` è la moltiplicazione di matrici. I `weights` sono una matrice. L'`input` è un vettore. Se non sai cosa fanno quelle operazioni, questa riga è magia. Se lo sai, è l'intero forward pass di un layer in tre operazioni.

Ogni immagine che il tuo modello elabora è una matrice di valori di pixel. Ogni embedding di parola è un vettore. Ogni layer di ogni rete neurale è una trasformazione matriciale. Non puoi costruire sistemi di AI senza essere fluente nelle operazioni tra matrici, così come non puoi scrivere codice senza capire le variabili.

Questa lezione costruisce quella fluenza da zero.

## Il concetto

### Vettori: liste ordinate di numeri

Un vettore è una lista di numeri con una direzione e un modulo. Nell'AI i vettori rappresentano punti dati, feature o parametri.

```
v = [3, 4]        -- a 2D vector
w = [1, 0, -2]    -- a 3D vector
```

Un vettore 2D `[3, 4]` punta alle coordinate (3, 4) di un piano. La sua lunghezza (modulo) è 5 (il triangolo 3-4-5).

### Matrici: griglie di numeri

Una matrice è una griglia 2D. Righe e colonne. Una matrice $m \times n$ ha $m$ righe e $n$ colonne.

```math
A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix} \quad \text{2x3 matrix (2 rows, 3 columns)}
```

Nelle reti neurali, le matrici di pesi trasformano i vettori di input in vettori di output. Un layer con 784 input e 128 output usa una matrice di pesi 128x784.

### Perché le dimensioni contano

La moltiplicazione di matrici ha una regola rigida: `(m x n) @ (n x p) = (m x p)`. Le dimensioni interne devono coincidere.

```
(128 x 784) @ (784 x 1) = (128 x 1)
  weights       input       output

Inner dimensions: 784 = 784  -- valid
```

Se in PyTorch ottieni un errore di shape non corrispondente, il motivo è questo.

### La mappa delle operazioni

| Operazione | Cosa fa | Uso nelle reti neurali |
|-----------|-------------|-------------------|
| Addizione | Combina elemento per elemento | Aggiungere il bias all'output |
| Moltiplicazione per scalare | Scala ogni elemento | Learning rate * gradienti |
| Moltiplicazione di matrici | Trasforma i vettori | Forward pass di un layer |
| Trasposta | Scambia righe e colonne | Backpropagation |
| Determinante | Riassunto in un solo numero | Verificare l'invertibilità |
| Inversa | Annulla una trasformazione | Risolvere sistemi lineari |
| Identità | Matrice che non fa nulla | Inizializzazione, connessioni residuali |

### Elemento per elemento vs moltiplicazione di matrici

Questa distinzione mette continuamente in difficoltà i principianti.

Elemento per elemento: si moltiplicano le posizioni corrispondenti. Le due matrici devono avere la stessa shape.

```math
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} * \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix} = \begin{bmatrix} 5 & 12 \\ 21 & 32 \end{bmatrix}
```

Moltiplicazione di matrici: prodotti scalari tra righe e colonne. Le dimensioni interne devono coincidere.

```math
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} @ \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix} = \begin{bmatrix} 1 \cdot 5 + 2 \cdot 7 & 1 \cdot 6 + 2 \cdot 8 \\ 3 \cdot 5 + 4 \cdot 7 & 3 \cdot 6 + 4 \cdot 8 \end{bmatrix} = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}
```

Operazioni diverse, risultati diversi, regole diverse.

### Broadcasting

Quando aggiungi un vettore di bias a una matrice di output, le shape non coincidono. Il broadcasting allunga l'array più piccolo per adattarlo.

```
| 1  2  3 |   +   [10, 20, 30]
| 4  5  6 |

Broadcasting stretches the vector across rows:

| 1  2  3 |   | 10  20  30 |   | 11  22  33 |
| 4  5  6 | + | 10  20  30 | = | 14  25  36 |
```

Ogni framework moderno lo fa in automatico. Capirlo evita confusione quando le shape sembrano sbagliate ma il codice gira.

```figure
vector-projection
```

## Costruiscilo

### Passo 1: classe Vector

```python
class Vector:
    def __init__(self, data):
        self.data = list(data)
        self.size = len(self.data)

    def __repr__(self):
        return f"Vector({self.data})"

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.data, other.data)])

    def __sub__(self, other):
        return Vector([a - b for a, b in zip(self.data, other.data)])

    def __mul__(self, scalar):
        return Vector([x * scalar for x in self.data])

    def dot(self, other):
        return sum(a * b for a, b in zip(self.data, other.data))

    def magnitude(self):
        return sum(x ** 2 for x in self.data) ** 0.5
```

### Passo 2: classe Matrix con le operazioni di base

```python
class Matrix:
    def __init__(self, data):
        self.data = [list(row) for row in data]
        self.rows = len(self.data)
        self.cols = len(self.data[0])
        self.shape = (self.rows, self.cols)

    def __repr__(self):
        rows_str = "\n  ".join(str(row) for row in self.data)
        return f"Matrix({self.shape}):\n  {rows_str}"

    def __add__(self, other):
        return Matrix([
            [self.data[i][j] + other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def __sub__(self, other):
        return Matrix([
            [self.data[i][j] - other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def scalar_multiply(self, scalar):
        return Matrix([
            [self.data[i][j] * scalar for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def element_wise_multiply(self, other):
        return Matrix([
            [self.data[i][j] * other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def matmul(self, other):
        return Matrix([
            [
                sum(self.data[i][k] * other.data[k][j] for k in range(self.cols))
                for j in range(other.cols)
            ]
            for i in range(self.rows)
        ])

    def transpose(self):
        return Matrix([
            [self.data[j][i] for j in range(self.rows)]
            for i in range(self.cols)
        ])

    def determinant(self):
        if self.shape == (1, 1):
            return self.data[0][0]
        if self.shape == (2, 2):
            return self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0]
        det = 0
        for j in range(self.cols):
            minor = Matrix([
                [self.data[i][k] for k in range(self.cols) if k != j]
                for i in range(1, self.rows)
            ])
            det += ((-1) ** j) * self.data[0][j] * minor.determinant()
        return det

    def inverse_2x2(self):
        det = self.determinant()
        if det == 0:
            raise ValueError("Matrix is singular, no inverse exists")
        return Matrix([
            [self.data[1][1] / det, -self.data[0][1] / det],
            [-self.data[1][0] / det, self.data[0][0] / det]
        ])

    @staticmethod
    def identity(n):
        return Matrix([
            [1 if i == j else 0 for j in range(n)]
            for i in range(n)
        ])
```

### Passo 3: guardalo in azione

```python
A = Matrix([[1, 2], [3, 4]])
B = Matrix([[5, 6], [7, 8]])

print("A + B =", (A + B).data)
print("A @ B =", A.matmul(B).data)
print("A^T =", A.transpose().data)
print("det(A) =", A.determinant())
print("A^-1 =", A.inverse_2x2().data)

I = Matrix.identity(2)
print("A @ A^-1 =", A.matmul(A.inverse_2x2()).data)
```

### Passo 4: collegalo alle reti neurali

```python
import random

inputs = Matrix([[0.5], [0.8], [0.2]])
weights = Matrix([
    [random.uniform(-1, 1) for _ in range(3)]
    for _ in range(2)
])
bias = Matrix([[0.1], [0.1]])

def relu_matrix(m):
    return Matrix([[max(0, val) for val in row] for row in m.data])

pre_activation = weights.matmul(inputs) + bias
output = relu_matrix(pre_activation)

print(f"Input shape: {inputs.shape}")
print(f"Weight shape: {weights.shape}")
print(f"Output shape: {output.shape}")
print(f"Output: {output.data}")
```

Questo è un singolo layer denso: `output = relu(W @ x + b)`. Ogni layer denso di ogni rete neurale fa esattamente questo.

## Usalo

NumPy fa tutto quanto sopra in meno righe e con ordini di grandezza in più di velocità.

```python
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print("A + B =\n", A + B)
print("A * B (element-wise) =\n", A * B)
print("A @ B (matrix multiply) =\n", A @ B)
print("A^T =\n", A.T)
print("det(A) =", np.linalg.det(A))
print("A^-1 =\n", np.linalg.inv(A))
print("I =\n", np.eye(2))

inputs = np.random.randn(3, 1)
weights = np.random.randn(2, 3)
bias = np.array([[0.1], [0.1]])
output = np.maximum(0, weights @ inputs + bias)

print(f"\nNeural network layer: {weights.shape} @ {inputs.shape} = {output.shape}")
print(f"Output:\n{output}")
```

L'operatore `@` in Python chiama `__matmul__`. NumPy lo implementa con routine BLAS ottimizzate scritte in C e Fortran. Stessa matematica, 100 volte più veloce.

Broadcasting in NumPy:

```python
matrix = np.array([[1, 2, 3], [4, 5, 6]])
bias = np.array([10, 20, 30])
print(matrix + bias)
```

NumPy applica automaticamente il broadcasting del bias 1D su entrambe le righe. È così che funziona l'aggiunta del bias in ogni framework di reti neurali.

## Mettilo in produzione

Questa lezione produce un prompt per insegnare le operazioni tra matrici attraverso l'intuizione geometrica. Vedi `outputs/prompt-matrix-operations.md`.

La classe Matrix costruita qui è la base del mini framework di reti neurali che costruiremo nella Phase 3, Lesson 10.

## Esercizi

1. **Verifica l'inversa.** Moltiplica `A @ A.inverse_2x2()` e conferma di ottenere la matrice identità. Provalo con tre matrici 2x2 diverse. Cosa succede quando il determinante è zero?

2. **Implementa l'inversa 3x3.** Estendi la classe Matrix per calcolare le inverse delle matrici 3x3 con il metodo dell'aggiunta (adjugate). Testala contro `np.linalg.inv` di NumPy.

3. **Costruisci una rete a due layer.** Usando solo la tua classe Matrix (senza NumPy), crea una rete neurale a due layer: input (3) -> nascosto (4) -> output (2). Inizializza pesi casuali, esegui un forward pass e verifica che tutte le shape siano corrette.

### Suggerimenti

**Esercizio 1.** Moltiplica `A @ A.inverse_2x2()` per tre matrici e confronta ogni cella con l'identità entro `1e-9`. Per una matrice con determinante 0, come [[1, 2], [2, 4]], `inverse_2x2` solleva un `ValueError`, ed è il risultato atteso.

**Esercizio 2.** Calcola la matrice dei cofattori 3x3, trasponila per ottenere l'aggiunta, poi dividi ogni cella per `determinant()`. Verifica che `A @ A_inv` dia l'identità e che ogni cella coincida con `np.linalg.inv(A)` entro `1e-9`.

**Esercizio 3.** Scrivi la shape di ogni matrice prima di moltiplicare: `W1` è 4x3 e `W2` è 2x4, come in `demo_neural_network_layer`. Un input 3x1 deve dare un vettore nascosto 4x1 e un output 2x1.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Vettore | "Una freccia" | Una lista ordinata di numeri. Nell'AI: un punto in uno spazio ad alta dimensionalità. |
| Matrice | "Una tabella di numeri" | Una trasformazione lineare. Mappa i vettori da uno spazio a un altro. |
| Moltiplicazione di matrici | "Basta moltiplicare i numeri" | Prodotti scalari tra ogni riga della prima matrice e ogni colonna della seconda. L'ordine conta. |
| Trasposta | "Capovolgila" | Scambia righe e colonne. Trasforma una matrice $m \times n$ in una $n \times m$. Fondamentale nella backpropagation. |
| Determinante | "Un numero ricavato dalla matrice" | Misura di quanto la matrice scala l'area (2D) o il volume (3D). Zero significa che la trasformazione schiaccia una dimensione. |
| Inversa | "Annulla la matrice" | La matrice che inverte la trasformazione. Esiste solo quando il determinante non è zero. |
| Matrice identità | "La matrice noiosa" | L'equivalente matriciale del moltiplicare per 1. Usata nelle connessioni residuali (ResNet). |
| Broadcasting | "Correzione magica delle shape" | Allungare un array più piccolo per adattarlo a uno più grande, ripetendolo lungo le dimensioni mancanti. |
| Elemento per elemento | "La moltiplicazione normale" | Moltiplica le posizioni corrispondenti. Entrambi gli array devono avere la stessa shape (o essere compatibili con il broadcasting). |

## Letture consigliate

- [3Blue1Brown: Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra) - intuizione visiva per ogni operazione trattata qui
- [NumPy documentation on broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) - le regole esatte che NumPy segue
- [Stanford CS229 Linear Algebra Review](http://cs229.stanford.edu/section/cs229-linalg.pdf) - riferimento conciso di algebra lineare per il ML
