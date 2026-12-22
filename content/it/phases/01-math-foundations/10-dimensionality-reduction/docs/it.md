# Riduzione della dimensionalità

> I dati ad alta dimensionalità hanno una struttura. La trovi guardandoli dall'angolazione giusta.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors, Matrices & Operations), 03 (Eigenvalues & Eigenvectors), 06 (Probability & Distributions)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare la PCA da zero: centrare i dati, calcolare la matrice di covarianza, scomporla in autovalori e autovettori e proiettare
- Usare il rapporto di varianza spiegata e il metodo del gomito per scegliere il numero di componenti principali
- Confrontare PCA, t-SNE e UMAP per visualizzare in 2D le cifre di MNIST e spiegarne i compromessi
- Applicare la kernel PCA con un kernel RBF per separare strutture di dati non lineari che la PCA standard non riesce a gestire

## Il problema

Hai un dataset con 784 feature per campione. Forse sono i valori dei pixel di cifre scritte a mano. Forse sono livelli di espressione genica. Forse sono segnali del comportamento degli utenti. Non puoi visualizzare 784 dimensioni. Non puoi tracciarle in un grafico. Non riesci nemmeno a immaginarle.

Ma la maggior parte di quelle 784 feature è ridondante. L'informazione vera vive su una superficie molto più piccola. Un "7" scritto a mano non ha bisogno di 784 numeri indipendenti per essere descritto. Ne bastano pochi: l'angolo del tratto, la lunghezza della barretta, quanto è inclinato. Il resto è rumore.

La riduzione della dimensionalità trova quella superficie più piccola. Prende i tuoi dati a 784 dimensioni e li comprime a 2, 10 o 50 dimensioni, mantenendo la struttura che conta.

## Il concetto

### La maledizione della dimensionalità

Gli spazi ad alta dimensionalità sono poco intuitivi. Al crescere delle dimensioni si rompono tre cose.

**La distanza perde significato.** In alta dimensionalità la distanza tra due punti casuali qualsiasi converge allo stesso valore. Se ogni punto è più o meno alla stessa distanza da tutti gli altri, la ricerca dei vicini più prossimi smette di funzionare.

```
Dimension    Avg distance ratio (max/min between random points)
2            ~5.0
10           ~1.8
100          ~1.2
1000         ~1.02
```

**Il volume si concentra negli angoli.** Un ipercubo unitario in $d$ dimensioni ha $2^d$ angoli. In 100 dimensioni quasi tutto il volume sta negli angoli, lontano dal centro. I punti si spargono verso i bordi e i tuoi modelli restano a corto di dati nella zona interna.

**Servono esponenzialmente più dati.** Per mantenere la stessa densità di campioni in uno spazio, passare da 2D a 20D richiede $10^{18}$ volte più dati. Non ne hai mai abbastanza. Ridurre le dimensioni riporta la densità dei dati a un livello gestibile.

### PCA: trova le direzioni che contano

L'analisi delle componenti principali (Principal Component Analysis, PCA) trova gli assi lungo i quali i dati variano di più. Ruota il tuo sistema di coordinate in modo che il primo asse catturi la massima varianza, il secondo la successiva, e così via.

L'algoritmo:

```
1. Center the data        (subtract the mean from each feature)
2. Compute covariance     (how features move together)
3. Eigendecomposition     (find the principal directions)
4. Sort by eigenvalue     (biggest variance first)
5. Project               (keep top k eigenvectors, drop the rest)
```

Perché la scomposizione in autovalori? La matrice di covarianza è simmetrica e semidefinita positiva. I suoi autovettori sono direzioni ortogonali nello spazio delle feature. Gli autovalori ti dicono quanta varianza cattura ciascuna direzione. L'autovettore con l'autovalore più grande punta lungo la direzione di massima varianza.

```mermaid
graph LR
    A["Original data (2D)\nData spread in both\nx and y directions"] -->|"PCA rotation"| B["After PCA\nPC1 captures the elongated spread\nPC2 captures the narrow spread\nDrop PC2 and you lose little info"]
```

- **Prima della PCA:** la nuvola di dati è distribuita in diagonale lungo entrambi gli assi x e y
- **Dopo la PCA:** il sistema di coordinate è ruotato in modo che PC1 sia allineata alla direzione di massima varianza (la dispersione allungata) e PC2 alla direzione di minima varianza (la dispersione stretta)
- **Riduzione della dimensionalità:** scartare PC2 proietta i dati su PC1, perdendo pochissima informazione

### Rapporto di varianza spiegata

Ogni componente principale cattura una frazione della varianza totale. Il rapporto di varianza spiegata (explained variance ratio) ti dice quanta.

```
Component    Eigenvalue    Explained ratio    Cumulative
PC1          4.73          0.473              0.473
PC2          2.51          0.251              0.724
PC3          1.12          0.112              0.836
PC4          0.89          0.089              0.925
...
```

Quando la varianza spiegata cumulativa raggiunge 0.95, sai che quel numero di componenti cattura il 95% dell'informazione. Tutto ciò che viene dopo è per lo più rumore.

### Scegliere il numero di componenti

Tre strategie:

1. **Soglia.** Tieni abbastanza componenti da spiegare il 90-95% della varianza.
2. **Metodo del gomito.** Traccia la varianza spiegata per componente. Cerca un calo netto.
3. **Prestazioni a valle.** Usa la PCA come preprocessing. Fai variare $k$ e misura l'accuratezza del tuo modello. Il $k$ migliore è dove l'accuratezza si stabilizza.

### t-SNE: preservare i vicinati

La t-Distributed Stochastic Neighbor Embedding (t-SNE) è pensata per la visualizzazione. Mappa dati ad alta dimensionalità in 2D (o 3D) preservando quali punti sono vicini tra loro.

L'intuizione: nello spazio originale, calcola una distribuzione di probabilità sulle coppie di punti in base alle loro distanze. I punti vicini ricevono probabilità alta. I punti lontani ricevono probabilità bassa. Poi cerca una disposizione 2D in cui valga la stessa distribuzione di probabilità. I punti che erano vicini in 784 dimensioni restano vicini in 2D.

Proprietà chiave di t-SNE:
- Non lineare. Può dispiegare varietà complesse che la PCA non riesce a gestire.
- Stocastica. Esecuzioni diverse producono disposizioni diverse.
- Il parametro perplexity controlla quanti vicini considerare (intervallo tipico: 5-50).
- Le distanze tra cluster nell'output non hanno significato. Contano solo i cluster stessi.
- Lenta su dataset grandi. $O(n^2)$ per impostazione predefinita.

### UMAP: più veloce, struttura globale migliore

La Uniform Manifold Approximation and Projection (UMAP) funziona in modo simile a t-SNE, ma con due vantaggi:
- Più veloce. Usa grafi approssimati dei vicini più prossimi invece di calcolare tutte le distanze a coppie.
- Struttura globale migliore. Le posizioni relative dei cluster nell'output tendono a essere più significative che in t-SNE.

UMAP costruisce un grafo pesato nello spazio ad alta dimensionalità (la "rappresentazione topologica fuzzy") e poi cerca una disposizione a bassa dimensionalità che preservi il più possibile quel grafo.

Parametri chiave:
- `n_neighbors`: quanti vicini definiscono la struttura locale (simile alla perplexity). Valori più alti preservano più struttura globale.
- `min_dist`: quanto strettamente i punti si addensano nell'output. Valori più bassi creano cluster più densi.

### Quando usare quale

| Metodo | Caso d'uso | Preserva | Velocità |
|--------|----------|-----------|-------|
| PCA | Preprocessing prima dell'addestramento | Varianza globale | Veloce (esatta), funziona su milioni di campioni |
| PCA | Visualizzazione esplorativa rapida | Struttura lineare | Veloce |
| t-SNE | Grafici 2D da pubblicazione | Vicinati locali | Lenta (ideale < 10k campioni) |
| UMAP | Visualizzazione 2D su larga scala | Struttura locale + un po' di globale | Media (gestisce milioni) |
| PCA | Riduzione delle feature per i modelli | Feature ordinate per varianza | Veloce |
| t-SNE / UMAP | Capire la struttura dei cluster | Separazione dei cluster | Da media a lenta |

Regola pratica: usa la PCA per il preprocessing e la compressione dei dati. Usa t-SNE o UMAP quando ti serve visualizzare la struttura in 2D.

### Kernel PCA

La PCA standard trova sottospazi lineari. Ruota il tuo sistema di coordinate e scarta degli assi. Ma cosa succede se i dati stanno su una varietà non lineare? Un cerchio in 2D non può essere separato da nessuna retta. La PCA standard non aiuta.

La kernel PCA applica la PCA in uno spazio di feature ad alta dimensionalità indotto da una funzione kernel, senza calcolare esplicitamente le coordinate in quello spazio. È il kernel trick, la stessa idea alla base delle SVM.

L'algoritmo:
1. Calcola la matrice kernel $K$ dove $K_{ij} = k(x_i, x_j)$
2. Centra la matrice kernel nello spazio delle feature
3. Scomponi in autovalori e autovettori la matrice kernel centrata
4. Gli autovettori principali (scalati per $1/\sqrt{\text{eigenvalue}}$) sono le proiezioni

Funzioni kernel comuni:

| Kernel | Formula | Adatto a |
|--------|---------|----------|
| RBF (gaussiano) | $\exp(-\gamma \lVert x - y \rVert^2)$ | La maggior parte dei dati non lineari, varietà lisce |
| Polinomiale | $(x \cdot y + c)^d$ | Relazioni polinomiali |
| Sigmoide | $\tanh(\alpha x \cdot y + c)$ | Mappature simili a quelle delle reti neurali |

Quando usare la kernel PCA rispetto alla PCA standard:

| Criterio | PCA standard | Kernel PCA |
|-----------|-------------|------------|
| Struttura dei dati | Sottospazio lineare | Varietà non lineare |
| Velocità | $O(\min(n^2 d, d^2 n))$ | $O(n^2 d + n^3)$ |
| Interpretabilità | Le componenti sono combinazioni lineari delle feature | Le componenti non hanno un'interpretazione diretta in termini di feature |
| Scalabilità | Funziona su milioni di campioni | La matrice kernel è $n \times n$, limitata dalla memoria |
| Ricostruzione | Trasformazione inversa diretta | Richiede un'approssimazione della pre-immagine |

L'esempio classico: cerchi concentrici in 2D. Due anelli di punti, uno dentro l'altro. La PCA standard proietta entrambi sulla stessa retta, il che è inutile per la classificazione. La kernel PCA con un kernel RBF mappa il cerchio interno e quello esterno in regioni diverse, rendendoli linearmente separabili.

### Errore di ricostruzione

Quanto è buona la tua riduzione della dimensionalità? Hai compresso 784 dimensioni a 50. Cosa hai perso?

Misura l'errore di ricostruzione:
1. Proietta i dati su $k$ dimensioni: $X_{\text{reduced}} = X W_k$
2. Ricostruisci: $\hat{X} = X_{\text{reduced}} W_k^T$
3. Calcola l'MSE: $\text{mean}((X - \hat{X})^2)$

Per la PCA, l'errore di ricostruzione ha una relazione netta con la varianza spiegata:

```math
\begin{aligned}
\text{Reconstruction error} &= \text{sum of eigenvalues NOT included} \\
\text{Total variance} &= \text{sum of ALL eigenvalues} \\
\text{Fraction lost} &= \frac{\text{sum of dropped eigenvalues}}{\text{sum of all eigenvalues}}
\end{aligned}
```

Il rapporto di varianza spiegata per ogni componente è:

```math
\text{explained\_ratio}_k = \frac{\text{eigenvalue}_k}{\sum \text{all eigenvalues}}
```

Tracciando la varianza spiegata cumulativa in funzione del numero di componenti ottieni la curva del "gomito". Il numero giusto di componenti è dove:
- La curva si appiattisce (rendimenti decrescenti)
- La varianza cumulativa supera la tua soglia (di solito 0.90 o 0.95)
- Le prestazioni del task a valle si stabilizzano

L'errore di ricostruzione serve anche oltre la scelta di $k$. Puoi usarlo per l'anomaly detection: i campioni con errore di ricostruzione alto sono outlier che non rientrano nel sottospazio appreso. È la base dell'anomaly detection basata su PCA nei sistemi in produzione.

```figure
pca-axes
```

## Costruiscilo

Il port in TypeScript è in `code/dim_reduction.ts`. Le demo su MNIST richiedono scikit-learn, quindi girano solo in Python.

```bash
python3 code/dim_reduction.py
npx tsx code/dim_reduction.ts
```

### Passo 1: PCA da zero

```python
import numpy as np

class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components = None
        self.mean = None
        self.eigenvalues = None
        self.explained_variance_ratio_ = None

    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        cov_matrix = np.cov(X_centered, rowvar=False)

        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        sorted_idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_idx]
        eigenvectors = eigenvectors[:, sorted_idx]

        self.components = eigenvectors[:, :self.n_components].T
        self.eigenvalues = eigenvalues[:self.n_components]
        total_var = np.sum(eigenvalues)
        self.explained_variance_ratio_ = self.eigenvalues / total_var

        return self

    def transform(self, X):
        X_centered = X - self.mean
        return X_centered @ self.components.T

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
```

### Passo 2: Test su dati sintetici

```python
np.random.seed(42)
n_samples = 500

t = np.random.uniform(0, 2 * np.pi, n_samples)
x1 = 3 * np.cos(t) + np.random.normal(0, 0.2, n_samples)
x2 = 3 * np.sin(t) + np.random.normal(0, 0.2, n_samples)
x3 = 0.5 * x1 + 0.3 * x2 + np.random.normal(0, 0.1, n_samples)

X_synthetic = np.column_stack([x1, x2, x3])

pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X_synthetic)

print(f"Original shape: {X_synthetic.shape}")
print(f"Reduced shape:  {X_reduced.shape}")
print(f"Explained variance ratios: {pca.explained_variance_ratio_}")
print(f"Total variance captured: {sum(pca.explained_variance_ratio_):.4f}")
```

### Passo 3: Le cifre di MNIST in 2D

```python
from sklearn.datasets import fetch_openml

mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
X_mnist = mnist.data[:5000].astype(float)
y_mnist = mnist.target[:5000].astype(int)

pca_mnist = PCA(n_components=50)
X_pca50 = pca_mnist.fit_transform(X_mnist)
print(f"50 components capture {sum(pca_mnist.explained_variance_ratio_):.2%} of variance")

pca_2d = PCA(n_components=2)
X_pca2d = pca_2d.fit_transform(X_mnist)
print(f"2 components capture {sum(pca_2d.explained_variance_ratio_):.2%} of variance")
```

### Passo 4: Confronto con sklearn

```python
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.manifold import TSNE

sklearn_pca = SklearnPCA(n_components=2)
X_sklearn_pca = sklearn_pca.fit_transform(X_mnist)

print(f"\nOur PCA explained variance:     {pca_2d.explained_variance_ratio_}")
print(f"Sklearn PCA explained variance: {sklearn_pca.explained_variance_ratio_}")

diff = np.abs(np.abs(X_pca2d) - np.abs(X_sklearn_pca))
print(f"Max absolute difference: {diff.max():.10f}")

tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_tsne = tsne.fit_transform(X_mnist)
print(f"\nt-SNE output shape: {X_tsne.shape}")
```

### Passo 5: Confronto con UMAP

```python
try:
    from umap import UMAP

    reducer = UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
    X_umap = reducer.fit_transform(X_mnist)
    print(f"UMAP output shape: {X_umap.shape}")
except ImportError:
    print("Install umap-learn: pip install umap-learn")
```

## Usalo

La PCA come preprocessing prima di un classificatore:

```python
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X_train, X_test, y_train, y_test = train_test_split(
    X_mnist, y_mnist, test_size=0.2, random_state=42
)

results = {}
for k in [10, 30, 50, 100, 200]:
    pca_k = SklearnPCA(n_components=k)
    X_tr = pca_k.fit_transform(X_train)
    X_te = pca_k.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr, y_train)
    acc = accuracy_score(y_test, clf.predict(X_te))
    var_captured = sum(pca_k.explained_variance_ratio_)
    results[k] = (acc, var_captured)
    print(f"k={k:>3d}  accuracy={acc:.4f}  variance={var_captured:.4f}")
```

Le prestazioni si stabilizzano ben prima di 784 dimensioni. Quel plateau è il tuo punto di lavoro.

## Mettilo in produzione

Questa lezione produce:
- `outputs/skill-dimensionality-reduction.md` - una skill per scegliere la tecnica di riduzione della dimensionalità giusta per un dato compito

## Esercizi

1. Modifica la classe PCA per supportare `inverse_transform`. Ricostruisci le cifre di MNIST da 10, 50 e 200 componenti. Stampa l'errore di ricostruzione (differenza quadratica media rispetto all'originale) per ciascuno.

2. Esegui t-SNE sullo stesso sottoinsieme di MNIST con valori di perplexity pari a 5, 30 e 100. Descrivi come cambia l'output. Perché la perplexity influisce sulla compattezza dei cluster?

3. Prendi un dataset con 50 feature di cui solo 5 informative (generane uno con `sklearn.datasets.make_classification`). Applica la PCA e verifica se la curva della varianza spiegata identifica correttamente che i dati sono di fatto a 5 dimensioni.

### Suggerimenti

**Esercizio 1.** Leggi `inverse_transform` nella classe `PCA` e addestra un modello per ogni numero di componenti. Calcola `reconstruction_error` per 10, 50 e 200 componenti; l'errore deve diminuire al crescere del numero di componenti.

**Esercizio 2.** Esegui `sklearn.manifold.TSNE` tre volte sullo stesso sottoinsieme, cambiando solo `perplexity` e usando lo stesso `random_state`. Una perplexity bassa guarda pochi vicini, quindi aspettati gruppi piccoli e compatti; una perplexity alta guarda più vicini, quindi aspettati gruppi più grandi e lisci.

**Esercizio 3.** Chiama `make_classification(n_features=50, n_informative=5, n_redundant=45)`, esegui `PCA` e stampa la varianza spiegata cumulativa. Le feature ridondanti sono combinazioni lineari di quelle informative, quindi la curva arriva quasi a 1.0 con 5 componenti. Poi prova `n_redundant=0`: le altre 45 feature sono rumore indipendente e la curva non si appiattisce.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Maledizione della dimensionalità | "Troppe feature" | Distanze, volumi e densità dei dati si comportano in modo controintuitivo al crescere delle dimensioni. I modelli hanno bisogno di esponenzialmente più dati per compensare. |
| PCA | "Ridurre le dimensioni" | Ruotare il sistema di coordinate in modo che gli assi siano allineati alle direzioni di massima varianza, poi scartare gli assi a bassa varianza. |
| Componente principale | "Una direzione importante" | Un autovettore della matrice di covarianza. La direzione nello spazio delle feature lungo cui i dati variano di più. |
| Rapporto di varianza spiegata | "Quanta informazione ha questa componente" | La frazione della varianza totale catturata da una componente principale. Somma i primi $k$ rapporti per vedere quanto preservano $k$ componenti. |
| Matrice di covarianza | "Come si correlano le feature" | Una matrice simmetrica in cui l'elemento $(i,j)$ misura come la feature $i$ e la feature $j$ si muovono insieme. Gli elementi diagonali sono le varianze delle singole feature. |
| t-SNE | "Quel grafico di cluster" | Un metodo non lineare che mappa dati ad alta dimensionalità in 2D preservando le probabilità di vicinato a coppie. Ottimo per la visualizzazione, non per il preprocessing. |
| UMAP | "Un t-SNE più veloce" | Un metodo non lineare basato sull'analisi topologica dei dati. Preserva la struttura locale e un po' di quella globale. Scala meglio di t-SNE. |
| Perplexity | "Una manopola di t-SNE" | Controlla il numero effettivo di vicini che ogni punto considera. Una perplexity bassa si concentra sulla struttura molto locale. Una perplexity alta cattura pattern più ampi. |
| Varietà (manifold) | "La superficie su cui vivono i dati" | Una superficie a dimensionalità inferiore immersa in uno spazio a dimensionalità superiore. Un foglio di carta accartocciato in 3D è una varietà 2D. |

## Letture consigliate

- [A Tutorial on Principal Component Analysis](https://arxiv.org/abs/1404.1100) (Shlens) - derivazione chiara della PCA partendo dalle basi
- [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) (Wattenberg et al.) - guida interattiva alle insidie e alla scelta dei parametri di t-SNE
- [UMAP documentation](https://umap-learn.readthedocs.io/) - teoria e indicazioni pratiche dagli autori di UMAP
