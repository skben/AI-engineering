# Decomposizione ai valori singolari

> La decomposizione ai valori singolari (SVD, Singular Value Decomposition) fattorizza qualsiasi matrice in tre matrici più semplici: una rotazione o riflessione, un ridimensionamento non negativo lungo ogni asse e una seconda rotazione o riflessione. È il coltellino svizzero dell'algebra lineare e ogni matrice ne ha una. In questa lezione implementi la SVD con la power iteration, poi la usi per la compressione di immagini, la riduzione del rumore e la pseudoinversa.

**Type:** Build
**Languages:** Python, Julia
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors & Matrices Operations), 03 (Matrix Transformations)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Implementare la SVD tramite power iteration e spiegare il significato geometrico di $U$, $\Sigma$ e $V^T$
- Applicare la SVD troncata alla compressione di immagini e misurare il rapporto di compressione rispetto all'errore di ricostruzione
- Calcolare la pseudoinversa di Moore-Penrose tramite SVD per risolvere sistemi sovradeterminati ai minimi quadrati
- Collegare la SVD alla PCA, ai sistemi di raccomandazione (fattori latenti) e alla Latent Semantic Analysis nell'NLP

## Il problema

Hai una matrice 1000x2000. Forse sono valutazioni utente-film. Forse è una tabella di frequenze documento-termine. Forse sono i valori dei pixel di un'immagine. Devi comprimerla, ripulirla dal rumore, trovarci una struttura nascosta o risolverci un sistema ai minimi quadrati. La scomposizione in autovalori funziona solo su matrici quadrate. E anche allora richiede che la matrice abbia un insieme completo di autovettori linearmente indipendenti.

La SVD funziona su qualsiasi matrice. Qualsiasi forma. Qualsiasi rango. Nessuna condizione. Scompone la matrice in tre fattori che rivelano la geometria di ciò che la matrice fa allo spazio. È la fattorizzazione più generale e più utile di tutta l'algebra lineare.

## Il concetto

### Cosa fa la SVD dal punto di vista geometrico

Ogni matrice, qualunque sia la sua forma, esegue tre operazioni in sequenza: ruota, scala, ruota. La SVD rende esplicita questa scomposizione.

```math
\underset{\substack{m \times n \\ \text{(any)}}}{A} = \underset{\substack{m \times m \\ \text{(rotate)}}}{U} \cdot \underset{\substack{m \times n \\ \text{(scale)}}}{\Sigma} \cdot \underset{\substack{n \times n \\ \text{(rotate)}}}{V^T}
```

Data una matrice qualsiasi $A$, la SVD la fattorizza in:
- $V^T$ ruota i vettori nello spazio di input ($n$-dimensionale)
- $\Sigma$ scala lungo ogni asse (allunga o comprime)
- $U$ ruota il risultato nello spazio di output ($m$-dimensionale)

```mermaid
graph LR
    A["Input space (n-dim)\nData cloud\n(arbitrary orientation)"] -->|"V^T\n(rotate)"| B["Scaled space\nAligned with axes\nthen scaled by Sigma"]
    B -->|"U\n(rotate)"| C["Output space (m-dim)\nRotated to output\norientation"]
```

Pensala così. Dai una matrice alla SVD. Lei ti dice: "Questa matrice prende una sfera di input, prima la ruota con $V^T$, poi la allunga in un ellissoide con $\Sigma$, poi ruota l'ellissoide con $U$." I valori singolari sono le lunghezze degli assi dell'ellissoide.

### La scomposizione completa

Per una matrice $A$ di forma $m \times n$:

```math
\begin{aligned}
& A = U \cdot \Sigma \cdot V^T \\[6pt]
& \text{where:} \\
& \quad U \text{ is } m \times m, \text{ orthogonal } (U^T U = I) \\
& \quad \Sigma \text{ is } m \times n, \text{ diagonal (singular values on the diagonal)} \\
& \quad V \text{ is } n \times n, \text{ orthogonal } (V^T V = I) \\[6pt]
& \text{The singular values } \sigma_1 \ge \sigma_2 \ge \cdots \ge \sigma_r > 0 \\
& \text{where } r = \mathop{\mathrm{rank}}(A)
\end{aligned}
```

Le colonne di $U$ si chiamano vettori singolari sinistri. Le colonne di $V$ si chiamano vettori singolari destri. Gli elementi diagonali di $\Sigma$ si chiamano valori singolari. Sono sempre non negativi e per convenzione ordinati in modo decrescente.

### Vettori singolari sinistri, valori singolari, vettori singolari destri

Ogni componente della SVD ha un significato geometrico distinto.

**Vettori singolari destri (colonne di $V$):** formano una base ortonormale dello spazio di input ($\mathbb{R}^n$). Sono le direzioni nello spazio di input che la matrice trasforma in direzioni ortogonali nello spazio di output. Pensali come il sistema di coordinate naturale del dominio.

**Valori singolari (diagonale di $\Sigma$):** sono i fattori di scala. L'i-esimo valore singolare ti dice di quanto la matrice allunga i vettori lungo l'i-esimo vettore singolare destro. Un valore singolare pari a zero significa che la matrice schiaccia del tutto quella direzione.

**Vettori singolari sinistri (colonne di $U$):** formano una base ortonormale dello spazio di output ($\mathbb{R}^m$). L'i-esimo vettore singolare sinistro è la direzione nello spazio di output in cui finisce l'i-esimo vettore singolare destro (dopo il ridimensionamento).

La relazione tra loro:

```
A * v_i = sigma_i * u_i

The matrix A takes the i-th right singular vector v_i,
scales it by sigma_i, and maps it to the i-th left singular vector u_i.
```

Questo ti dà un quadro, coordinata per coordinata, di ciò che fa una qualsiasi matrice.

### Forma con prodotti esterni

La SVD si può scrivere come somma di matrici di rango 1:

```
A = sigma_1 * u_1 * v_1^T + sigma_2 * u_2 * v_2^T + ... + sigma_r * u_r * v_r^T

Each term sigma_i * u_i * v_i^T is a rank-1 matrix (an outer product).
The full matrix is the sum of r such matrices, where r is the rank.
```

Questa forma è la base dell'approssimazione a basso rango. Ogni termine aggiunge uno strato di struttura. Il primo termine cattura l'unico pattern più importante. Il secondo cattura il successivo in ordine di importanza. E così via. Troncare questa somma ti dà la migliore approssimazione possibile a un dato rango.

```math
\begin{aligned}
\text{Rank-1 approx:} \quad & A_1 = \sigma_1 u_1 v_1^T \\
& \text{(captures the dominant pattern)} \\[6pt]
\text{Rank-2 approx:} \quad & A_2 = \sigma_1 u_1 v_1^T + \sigma_2 u_2 v_2^T \\
& \text{(captures the two most important patterns)} \\[6pt]
\text{Rank-}k\text{ approx:} \quad & A_k = \text{sum of top } k \text{ terms} \\
& \text{(optimal by the Eckart-Young theorem)}
\end{aligned}
```

### Relazione con la scomposizione in autovalori

SVD e scomposizione in autovalori sono profondamente collegate. I valori e i vettori singolari di $A$ derivano direttamente dagli autovalori e dagli autovettori di $A^T A$ e $A A^T$.

```
A^T A = V * Sigma^T * U^T * U * Sigma * V^T
      = V * Sigma^T * Sigma * V^T
      = V * D * V^T

where D = Sigma^T * Sigma is a diagonal matrix with sigma_i^2 on the diagonal.

So:
- The right singular vectors (V) are eigenvectors of A^T A
- The singular values squared (sigma_i^2) are eigenvalues of A^T A

Similarly:
A A^T = U * Sigma * V^T * V * Sigma^T * U^T
      = U * Sigma * Sigma^T * U^T

So:
- The left singular vectors (U) are eigenvectors of A A^T
- The eigenvalues of A A^T are also sigma_i^2
```

Questo collegamento ti dice tre cose:
1. I valori singolari sono sempre reali e non negativi (sono radici quadrate di autovalori di una matrice semidefinita positiva).
2. Potresti calcolare la SVD tramite scomposizione in autovalori di $A^T A$, ma così elevi al quadrato il numero di condizionamento e perdi precisione numerica. Gli algoritmi SVD dedicati evitano questo problema.
3. Quando $A$ è quadrata, simmetrica e semidefinita positiva, SVD e scomposizione in autovalori coincidono.

### SVD troncata: approssimazione a basso rango

Il teorema di Eckart-Young-Mirsky afferma che la migliore approssimazione di rango $k$ di $A$ (sia nella norma di Frobenius sia nella norma spettrale) si ottiene tenendo solo i $k$ valori singolari più grandi e i vettori corrispondenti:

```math
\begin{aligned}
& A_k = U_k \cdot \Sigma_k \cdot V_k^T \\[6pt]
& \text{where:} \\
& \quad U_k \text{ is } m \times k \quad \text{(first } k \text{ columns of } U\text{)} \\
& \quad \Sigma_k \text{ is } k \times k \quad \text{(top-left } k \times k \text{ block of } \Sigma\text{)} \\
& \quad V_k \text{ is } n \times k \quad \text{(first } k \text{ columns of } V\text{)} \\[6pt]
& \text{Approximation error} = \sigma_{k+1} \quad \text{(in spectral norm)} \\
& \text{Approximation error} = \sqrt{\sigma_{k+1}^2 + \cdots + \sigma_r^2} \quad \text{(in Frobenius norm)}
\end{aligned}
```

Non è solo "una buona" approssimazione. È dimostrabilmente la migliore approssimazione possibile di rango $k$. Nessun'altra matrice di rango $k$ è più vicina ad $A$.

| Componente | Grandezza relativa | Tenuta nell'approssimazione di rango 3? |
|-----------|-------------------|------------------------|
| $\sigma_1$ | La più grande | Sì |
| $\sigma_2$ | Grande | Sì |
| $\sigma_3$ | Medio-grande | Sì |
| $\sigma_4$ | Media | No (errore) |
| $\sigma_5$ | Medio-piccola | No (errore) |
| $\sigma_6$ | Piccola | No (errore) |
| $\sigma_7$ | Molto piccola | No (errore) |
| $\sigma_8$ | Minuscola | No (errore) |

Tenendo i primi 3: $A_3$ cattura i tre valori singolari più grandi. Errore = valori restanti ($\sigma_4$ fino a $\sigma_8$).

Se i valori singolari decadono in fretta, un $k$ piccolo cattura la maggior parte della matrice. Se decadono lentamente, la matrice non ha una struttura a basso rango.

### Compressione di immagini con la SVD

Un'immagine in scala di grigi è una matrice di intensità dei pixel. Un'immagine 800x600 ha 480,000 valori. La SVD ti permette di approssimarla con molti meno.

```
Original image: 800 x 600 = 480,000 values

SVD with rank k:
  U_k:      800 x k values
  Sigma_k:  k values
  V_k:      600 x k values
  Total:    k * (800 + 600 + 1) = k * 1401 values

  k=10:   14,010 values   (2.9% of original)
  k=50:   70,050 values  (14.6% of original)
  k=100: 140,100 values  (29.2% of original)

  The compression ratio improves as k gets smaller,
  but visual quality degrades.
```

L'intuizione chiave: le immagini naturali hanno valori singolari che decadono rapidamente. I primi valori singolari catturano la struttura ampia (forme, gradienti). Gli ultimi catturano i dettagli fini e il rumore. Troncare al rango 50 produce spesso un'immagine quasi identica all'originale usando l'85% di spazio in meno.

### SVD per i sistemi di raccomandazione

Il Netflix Prize l'ha reso famoso. Hai una matrice di valutazioni utente-film in cui la maggior parte delle voci manca.

```
             Movie1  Movie2  Movie3  Movie4  Movie5
  User1      [  5      ?       3       ?       1  ]
  User2      [  ?      4       ?       2       ?  ]
  User3      [  3      ?       5       ?       ?  ]
  User4      [  ?      ?       ?       4       3  ]

  ? = unknown rating
```

L'idea: questa matrice di valutazioni ha un rango basso. Gli utenti non hanno gusti completamente indipendenti. Esiste una manciata di fattori latenti (azione contro dramma, vecchio contro nuovo, cerebrale contro viscerale) che spiegano la maggior parte delle preferenze.

La SVD sulla matrice di valutazioni (riempita) la scompone in:
- $U$: profili degli utenti nello spazio dei fattori latenti
- $\Sigma$: importanza di ciascun fattore latente
- $V^T$: profili dei film nello spazio dei fattori latenti

La valutazione prevista di un utente per un film è il prodotto scalare tra il profilo dell'utente e il profilo del film (pesato dai valori singolari). L'approssimazione a basso rango riempie le voci mancanti.

Nella pratica si usano varianti come la SVD incrementale di Simon Funk o l'ALS (alternating least squares), che gestiscono direttamente i dati mancanti. Ma l'idea di fondo è la stessa: scomposizione in fattori latenti tramite SVD.

### SVD nell'NLP: Latent Semantic Analysis

La Latent Semantic Analysis (LSA), detta anche Latent Semantic Indexing (LSI), applica la SVD a una matrice termine-documento.

```
             Doc1   Doc2   Doc3   Doc4
  "cat"      [  3      0      1      0  ]
  "dog"      [  2      0      0      1  ]
  "fish"     [  0      4      1      0  ]
  "pet"      [  1      1      1      1  ]
  "ocean"    [  0      3      0      0  ]

After SVD with rank k=2:

  Each document becomes a point in 2D "concept space."
  Each term becomes a point in the same 2D space.
  Documents about similar topics cluster together.
  Terms with similar meanings cluster together.

  "cat" and "dog" end up near each other (land pets).
  "fish" and "ocean" end up near each other (water concepts).
  Doc1 and Doc3 cluster if they share similar topics.
```

La LSA è stato uno dei primi metodi efficaci per catturare la somiglianza semantica dal testo grezzo. Funziona perché i termini sinonimi tendono ad apparire in documenti simili, quindi la SVD li raggruppa nelle stesse dimensioni latenti. Gli embedding di parole moderni (Word2Vec, GloVe) si possono vedere come discendenti di questa idea.

### SVD per la riduzione del rumore

Nei dati rumorosi il segnale è concentrato nei valori singolari più grandi, mentre il rumore è distribuito su tutti i valori singolari. Il troncamento elimina il pavimento di rumore.

**Valori singolari di un segnale pulito:**

| Componente | Grandezza | Tipo |
|-----------|-----------|------|
| $\sigma_1$ | Molto grande | Segnale |
| $\sigma_2$ | Grande | Segnale |
| $\sigma_3$ | Media | Segnale |
| $\sigma_4$ | Vicina a zero | Trascurabile |
| $\sigma_5$ | Vicina a zero | Trascurabile |

**Valori singolari di un segnale rumoroso (il rumore si somma a tutti):**

| Componente | Grandezza | Tipo |
|-----------|-----------|------|
| $\sigma_1$ | Molto grande | Segnale |
| $\sigma_2$ | Grande | Segnale |
| $\sigma_3$ | Media | Segnale |
| $\sigma_4$ | Piccola | Rumore |
| $\sigma_5$ | Piccola | Rumore |
| $\sigma_6$ | Piccola | Rumore |
| $\sigma_7$ | Piccola | Rumore |

```mermaid
graph TD
    A["All singular values"] --> B{"Clear gap?"}
    B -->|"Above gap"| C["Signal: keep these (top k)"]
    B -->|"Below gap"| D["Noise: discard these"]
    C --> E["Reconstruct with A_k to get denoised version"]
```

Si usa nell'elaborazione dei segnali, nelle misure scientifiche e nella pulizia dei dati. Ogni volta che hai una matrice corrotta da rumore additivo, la SVD troncata è un modo rigoroso per separare segnale e rumore.

### Pseudoinversa tramite SVD

La pseudoinversa di Moore-Penrose $A^+$ generalizza l'inversione di matrice alle matrici non quadrate e a quelle singolari. La SVD rende banale calcolarla.

```
If A = U * Sigma * V^T, then:

A+ = V * Sigma+ * U^T

where Sigma+ is formed by:
  1. Transpose Sigma (swap rows and columns)
  2. Replace each non-zero diagonal entry sigma_i with 1/sigma_i
  3. Leave zeros as zeros

For A (m x n):      A+ is (n x m)
For Sigma (m x n):  Sigma+ is (n x m)
```

La pseudoinversa risolve i problemi ai minimi quadrati. Se $Ax = b$ non ha una soluzione esatta (sistema sovradeterminato), allora $x = A^+ b$ è la soluzione ai minimi quadrati (minimizza $\lVert Ax - b \rVert$).

```
Overdetermined system (more equations than unknowns):

  [1  1]         [3]
  [2  1] x   =   [5]       No exact solution exists.
  [3  1]         [6]

  x_ls = A+ b = V * Sigma+ * U^T * b

  This gives the x that minimizes the sum of squared residuals.
  Same result as the normal equations (A^T A)^(-1) A^T b,
  but numerically more stable.
```

### Vantaggi di stabilità numerica

Calcolare la scomposizione in autovalori di $A^T A$ eleva al quadrato i valori singolari (gli autovalori di $A^T A$ sono $\sigma_i^2$). Questo eleva al quadrato il numero di condizionamento e amplifica gli errori numerici.

```
Example:
  A has singular values [1000, 1, 0.001]
  Condition number of A: 1000 / 0.001 = 10^6

  A^T A has eigenvalues [10^6, 1, 10^{-6}]
  Condition number of A^T A: 10^6 / 10^{-6} = 10^{12}

  Computing SVD directly: works with condition number 10^6
  Computing via A^T A:     works with condition number 10^{12}
                           (6 extra digits of precision lost)
```

Gli algoritmi SVD moderni (bidiagonalizzazione di Golub-Kahan) lavorano direttamente su $A$, senza mai formare $A^T A$. Per questo dovresti sempre preferire `np.linalg.svd(A)` a `np.linalg.eig(A.T @ A)`.

### Il legame con la PCA

La PCA È la SVD sui dati centrati. Non è un'analogia. È letteralmente lo stesso calcolo.

```
Given data matrix X (n_samples x n_features), centered (mean subtracted):

Covariance matrix: C = (1/(n-1)) * X^T X

PCA finds eigenvectors of C. But:

  X = U * Sigma * V^T    (SVD of X)

  X^T X = V * Sigma^2 * V^T

  C = (1/(n-1)) * V * Sigma^2 * V^T

So the principal components are exactly the right singular vectors V.
The explained variance for each component is sigma_i^2 / (n-1).

In sklearn, PCA is implemented using SVD, not eigendecomposition.
It is faster and more numerically stable.
```

Questo significa che tutto ciò che hai imparato sulla riduzione della dimensionalità nella Lezione 10 è SVD sotto il cofano. La PCA è l'applicazione più comune della SVD nel machine learning.

```figure
svd-rank-reconstruction
```

## Costruiscilo

### Passo 1: SVD da zero con la power iteration

L'idea: per trovare il valore singolare più grande e i suoi vettori, usa la power iteration su $A^T A$ (oppure $A A^T$). Poi deflaziona la matrice e ripeti per il valore singolare successivo.

```python
import numpy as np

def power_iteration(M, num_iters=100):
    n = M.shape[1]
    v = np.random.randn(n)
    v = v / np.linalg.norm(v)

    for _ in range(num_iters):
        Mv = M @ v
        v = Mv / np.linalg.norm(Mv)

    eigenvalue = v @ M @ v
    return eigenvalue, v

def svd_from_scratch(A, k=None):
    m, n = A.shape
    if k is None:
        k = min(m, n)

    sigmas = []
    us = []
    vs = []

    A_residual = A.copy().astype(float)

    for _ in range(k):
        AtA = A_residual.T @ A_residual
        eigenvalue, v = power_iteration(AtA, num_iters=200)

        if eigenvalue < 1e-10:
            break

        sigma = np.sqrt(eigenvalue)
        u = A_residual @ v / sigma

        sigmas.append(sigma)
        us.append(u)
        vs.append(v)

        A_residual = A_residual - sigma * np.outer(u, v)

    U = np.column_stack(us) if us else np.empty((m, 0))
    S = np.array(sigmas)
    V = np.column_stack(vs) if vs else np.empty((n, 0))

    return U, S, V
```

### Passo 2: Test e confronto con NumPy

```python
np.random.seed(42)
A = np.random.randn(5, 4)

U_ours, S_ours, V_ours = svd_from_scratch(A)
U_np, S_np, Vt_np = np.linalg.svd(A, full_matrices=False)

print("Our singular values:", np.round(S_ours, 4))
print("NumPy singular values:", np.round(S_np, 4))

A_reconstructed = U_ours @ np.diag(S_ours) @ V_ours.T
print(f"Reconstruction error: {np.linalg.norm(A - A_reconstructed):.8f}")
```

### Passo 3: Demo di compressione di immagini

```python
def compress_image_svd(image_matrix, k):
    U, S, Vt = np.linalg.svd(image_matrix, full_matrices=False)
    compressed = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
    return compressed

image = np.random.seed(42)
rows, cols = 200, 300
image = np.random.randn(rows, cols)

for k in [1, 5, 10, 20, 50]:
    compressed = compress_image_svd(image, k)
    error = np.linalg.norm(image - compressed) / np.linalg.norm(image)
    original_size = rows * cols
    compressed_size = k * (rows + cols + 1)
    ratio = compressed_size / original_size
    print(f"k={k:>3d}  error={error:.4f}  storage={ratio:.1%}")
```

### Passo 4: Riduzione del rumore

```python
np.random.seed(42)
clean = np.outer(np.sin(np.linspace(0, 4*np.pi, 100)),
                 np.cos(np.linspace(0, 2*np.pi, 80)))
noise = 0.3 * np.random.randn(100, 80)
noisy = clean + noise

U, S, Vt = np.linalg.svd(noisy, full_matrices=False)
denoised = U[:, :5] @ np.diag(S[:5]) @ Vt[:5, :]

print(f"Noisy error:    {np.linalg.norm(noisy - clean):.4f}")
print(f"Denoised error: {np.linalg.norm(denoised - clean):.4f}")
print(f"Improvement:    {(1 - np.linalg.norm(denoised - clean) / np.linalg.norm(noisy - clean)):.1%}")
```

### Passo 5: Pseudoinversa

```python
A = np.array([[1, 1], [2, 1], [3, 1]], dtype=float)
b = np.array([3, 5, 6], dtype=float)

U, S, Vt = np.linalg.svd(A, full_matrices=False)
S_inv = np.diag(1.0 / S)
A_pinv = Vt.T @ S_inv @ U.T

x_svd = A_pinv @ b
x_lstsq = np.linalg.lstsq(A, b, rcond=None)[0]
x_pinv = np.linalg.pinv(A) @ b

print(f"SVD pseudoinverse solution:  {x_svd}")
print(f"np.linalg.lstsq solution:   {x_lstsq}")
print(f"np.linalg.pinv solution:    {x_pinv}")
```

## Usalo

Le demo complete e funzionanti sono in `code/svd.py`. Eseguilo per vedere la SVD applicata alla compressione di immagini, ai sistemi di raccomandazione, alla latent semantic analysis e alla riduzione del rumore.

```bash
python svd.py
```

La versione in Julia in `code/svd.jl` mostra gli stessi concetti usando la funzione nativa `svd()` di Julia e il pacchetto `LinearAlgebra`.

```bash
julia svd.jl
```

## Mettilo in produzione

Questa lezione produce:
- `outputs/skill-svd.md` - una skill per sapere quando e come applicare la SVD nei progetti reali

## Esercizi

1. Implementa la SVD completa da zero senza usare la power iteration. Calcola invece la scomposizione in autovalori di $A^T A$ per ottenere $V$ e i valori singolari, poi calcola $U = A V \Sigma^{-1}$. Confronta l'accuratezza numerica con la tua versione a power iteration e con NumPy.

2. Carica un'immagine reale in scala di grigi (o convertine una). Comprimila ai ranghi 1, 5, 10, 25, 50, 100. Per ogni rango, calcola il rapporto di compressione e l'errore relativo. Trova il rango a cui l'immagine diventa visivamente accettabile.

3. Costruisci un piccolo sistema di raccomandazione. Crea una matrice di valutazioni utente-film 10x8 con alcune voci note. Riempi le voci mancanti con le medie delle righe. Calcola la SVD e ricostruisci un'approssimazione di rango 3. Usa la matrice ricostruita per prevedere le valutazioni mancanti. Verifica che le previsioni siano ragionevoli.

4. Crea una matrice documento-termine 100x50 con 3 argomenti sintetici. Ogni argomento ha 5 termini associati. Aggiungi rumore. Applica la SVD e verifica che i primi 3 valori singolari siano molto più grandi degli altri. Proietta i documenti nello spazio latente 3D e controlla che i documenti dello stesso argomento si raggruppino.

5. Genera una matrice pulita a basso rango (rango 3, dimensione 50x40) e aggiungi rumore gaussiano a diversi livelli ($\sigma$ = 0.1, 0.5, 1.0, 2.0). Per ogni livello di rumore, trova il rango di troncamento ottimale facendo variare $k$ da 1 a 40 e misurando l'errore di ricostruzione rispetto alla matrice pulita. Traccia come cambia il $k$ ottimale al variare del livello di rumore.

### Suggerimenti

**Esercizio 1.** Calcola $A^T A$, ottieni i suoi autovalori e autovettori con `np.linalg.eigh` e ordinali in modo decrescente. I valori singolari sono le radici quadrate degli autovalori; verifica che $U \Sigma V^T$ ricostruisca $A$ e confronta l'errore con `svd_from_scratch` e `np.linalg.svd`.

**Esercizio 2.** Chiama `truncated_svd` per ogni rango, ricostruisci l'immagine con `reconstruct` e usa `compression_ratio(m, n, k)` per la dimensione. L'errore relativo deve diminuire al crescere del rango, e il primo rango in cui non vedi più blocchi evidenti è la risposta.

**Esercizio 3.** Segna le celle mancanti, riempile con la media della riga, poi ricostruisci un'approssimazione di rango 3 con `truncated_svd` e `reconstruct`. Poi misura il risultato: conta le previsioni fuori dall'intervallo delle valutazioni e stampa la variazione più grande in una cella nota. Un'approssimazione di rango 3 non garantisce nessuna delle due proprietà, quindi limita (clip) le previsioni all'intervallo se ti servono valutazioni valide.

**Esercizio 4.** Dai a ogni argomento un blocco di 5 termini con conteggi alti per i suoi documenti, poi aggiungi un po' di rumore. Stampa i valori singolari: i primi 3 devono essere molto più grandi del 4°. Poi colora le coordinate 3D per argomento e verifica che ogni argomento formi un solo gruppo.

**Esercizio 5.** Crea la matrice pulita come prodotto di una matrice casuale 50x3 e una 3x40, poi aggiungi rumore per ogni $\sigma$. Per ogni $k$, confronta la ricostruzione di rango $k$ con la matrice pulita; aspettati il $k$ migliore vicino a 3 con poco rumore e più piccolo con molto rumore.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| SVD | "Fattorizzare qualsiasi matrice" | Scomporre $A$ in $U \Sigma V^T$ dove $U$ e $V$ sono ortogonali e $\Sigma$ è diagonale con elementi non negativi. Funziona per qualsiasi matrice di qualsiasi forma. |
| Valore singolare | "Quanto è importante questa componente" | L'$i$-esimo elemento diagonale di $\Sigma$. Misura di quanto la matrice allunga lungo la i-esima direzione principale. Sempre non negativo, ordinato in modo decrescente. |
| Vettore singolare sinistro | "Direzione di output" | Una colonna di $U$. La direzione nello spazio di output in cui viene mappato l'$i$-esimo vettore singolare destro (dopo il ridimensionamento per $\sigma_i$). |
| Vettore singolare destro | "Direzione di input" | Una colonna di $V$. La direzione nello spazio di input che la matrice mappa sull'$i$-esimo vettore singolare sinistro (dopo il ridimensionamento per $\sigma_i$). |
| SVD troncata | "Approssimazione a basso rango" | Tenere solo i $k$ valori singolari più grandi e i loro vettori. Produce la migliore approssimazione dimostrabile di rango $k$ della matrice originale (teorema di Eckart-Young). |
| Rango | "La vera dimensionalità" | Il numero di valori singolari diversi da zero. Ti dice quante direzioni indipendenti usa davvero la matrice. |
| Pseudoinversa | "Inversa generalizzata" | $V \Sigma^+ U^T$. Inverte i valori singolari non nulli e lascia gli zeri com'erano. Risolve problemi ai minimi quadrati per matrici non quadrate o singolari. |
| Numero di condizionamento | "Quanto è sensibile agli errori" | $\sigma_{\max} / \sigma_{\min}$. Un numero di condizionamento grande significa che piccole variazioni dell'input causano grandi variazioni dell'output. La SVD lo rivela direttamente. |
| Fattore latente | "Variabile nascosta" | Una dimensione nello spazio a basso rango scoperta dalla SVD. Nelle raccomandazioni un fattore latente può corrispondere alla preferenza per un genere. Nell'NLP può corrispondere a un argomento. |
| Norma di Frobenius | "Dimensione totale della matrice" | Radice quadrata della somma dei quadrati degli elementi. Equivale alla radice quadrata della somma dei quadrati dei valori singolari. Serve a misurare l'errore di approssimazione. |
| Teorema di Eckart-Young | "La SVD dà la migliore compressione" | Per qualsiasi rango obiettivo $k$, la SVD troncata minimizza l'errore di approssimazione tra tutte le possibili matrici di rango $k$. |
| Power iteration | "Trovare l'autovettore più grande" | Moltiplicare ripetutamente un vettore casuale per la matrice e normalizzare. Converge all'autovettore con l'autovalore più grande. Il mattone di base di molti algoritmi SVD. |

## Letture consigliate

- [Gilbert Strang: Linear Algebra and Its Applications, Chapter 7](https://math.mit.edu/~gs/linearalgebra/) - trattazione approfondita della SVD con applicazioni
- [3Blue1Brown: But what is the SVD?](https://www.youtube.com/watch?v=vSczTbgc8Rc) - intuizione geometrica della SVD
- [We Recommend a Singular Value Decomposition](https://www.ams.org/publicoutreach/feature-column/fcarc-svd) - panoramica accessibile dell'American Mathematical Society
- [Netflix Prize and Matrix Factorization](https://sifter.org/~simon/journal/20061211.html) - il post originale di Simon Funk sulla SVD per le raccomandazioni
- [Latent Semantic Analysis](https://en.wikipedia.org/wiki/Latent_semantic_analysis) - l'applicazione originale della SVD all'NLP
- [Numerical Linear Algebra by Trefethen and Bau](https://people.maths.ox.ac.uk/trefethen/text.html) - il riferimento per eccellenza per capire gli algoritmi SVD e le loro proprietà numeriche
