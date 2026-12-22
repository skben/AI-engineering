# Norme e distanze

> La tua funzione di distanza definisce cosa significa "simile". Se sbagli scelta, tutto ciò che viene dopo si rompe.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors, Matrices & Operations)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare da zero le funzioni di distanza L1, L2, coseno, Mahalanobis, Jaccard e di edit
- Scegliere la metrica di distanza adatta a un dato compito di ML e spiegare perché le alternative falliscono
- Collegare le norme L1 e L2 alla regolarizzazione LASSO e Ridge e alle loro regioni di vincolo geometriche
- Mostrare come lo stesso dataset produca vicini più prossimi diversi con metriche diverse

## Il problema

Hai due vettori. Forse sono word embedding. Forse sono profili utente. Forse sono array di pixel. Devi sapere: quanto sono vicini?

La risposta dipende interamente dalla funzione di distanza che scegli. Due punti possono essere vicini più prossimi con una metrica e lontani con un'altra. Il tuo classificatore KNN, il tuo motore di raccomandazione, il tuo database vettoriale, il tuo algoritmo di clustering, la tua funzione di loss: dipendono tutti da questa scelta. Se sbagli, il tuo modello ottimizza la cosa sbagliata.

Non esiste una distanza migliore in assoluto. L2 funziona per i dati spaziali. La similarità del coseno domina l'NLP. Jaccard gestisce gli insiemi. La distanza di edit gestisce le stringhe. Mahalanobis tiene conto delle correlazioni. Wasserstein sposta massa di probabilità. Ognuna codifica un'ipotesi diversa su cosa significhi "simile".

Questa lezione costruisce da zero tutte le principali funzioni di distanza, ti mostra quando ciascuna è lo strumento giusto e dimostra come gli stessi dati producano vicini più prossimi completamente diversi a seconda della metrica che usi.

## Il concetto

### Norme: misurare la grandezza di un vettore

Una norma misura la "dimensione" di un vettore. Ogni funzione di distanza tra due vettori si può scrivere come la norma della loro differenza: $d(a, b) = \lVert a - b \rVert$. Quindi capire le norme significa capire le distanze.

### Norma L1 (distanza di Manhattan)

La norma L1 somma i valori assoluti di tutte le componenti.

```math
\lVert x \rVert_1 = |x_1| + |x_2| + \cdots + |x_n|
```

Si chiama distanza di Manhattan perché misura quanto cammini su una griglia di strade in cui puoi muoverti solo lungo gli assi. Niente diagonali.

```
Point A = (1, 1)
Point B = (4, 5)

L1 distance = |4-1| + |5-1| = 3 + 4 = 7

On a grid, you walk 3 blocks east and 4 blocks north.
```

Quando usare L1:
- Dati sparsi ad alta dimensionalità (feature testuali, codifiche one-hot)
- Quando vuoi robustezza agli outlier (una singola differenza enorme non domina)
- Problemi di selezione delle feature (la regolarizzazione L1 favorisce la sparsità)

Collegamento con la regolarizzazione L1 (Lasso): aggiungere $\lVert w \rVert_1$ alla funzione di loss penalizza la somma dei valori assoluti dei pesi. Questo spinge i pesi piccoli esattamente a zero, facendo una selezione automatica delle feature. La penalità L1 crea regioni di vincolo a forma di rombo nello spazio dei pesi, e i vertici dei rombi stanno sugli assi, dove alcuni pesi sono zero.

Collegamento con le funzioni di loss: il Mean Absolute Error (MAE) è la distanza L1 media tra predizioni e target. Penalizza tutti gli errori in modo lineare, il che lo rende robusto agli outlier rispetto all'MSE.

### Norma L2 (distanza euclidea)

La norma L2 è la distanza in linea retta. Radice quadrata della somma dei quadrati delle componenti.

```math
\lVert x \rVert_2 = \sqrt{x_1^2 + x_2^2 + \cdots + x_n^2}
```

È la distanza che hai imparato a lezione di geometria. Pitagora in $n$ dimensioni.

```
Point A = (1, 1)
Point B = (4, 5)

L2 distance = sqrt((4-1)^2 + (5-1)^2) = sqrt(9 + 16) = sqrt(25) = 5.0

The straight line, cutting diagonally through the grid.
```

Quando usare L2:
- Dati continui a dimensionalità bassa o media
- Quando le scale delle feature sono confrontabili
- Distanze fisiche (dati spaziali, letture di sensori)
- Similarità tra immagini a livello di pixel

Collegamento con la regolarizzazione L2 (Ridge): aggiungere $\lVert w \rVert_2^2$ alla funzione di loss penalizza i pesi grandi. A differenza di L1, non spinge i pesi a zero. Riduce tutti i pesi verso zero in modo proporzionale. La penalità L2 crea regioni di vincolo circolari, quindi non ci sono vertici sugli assi. I pesi diventano piccoli ma raramente esattamente zero.

Collegamento con le funzioni di loss: il Mean Squared Error (MSE) è la media delle distanze L2 al quadrato. Elevare al quadrato penalizza gli errori grandi molto più di quelli piccoli.

```math
\begin{aligned}
\text{MAE (L1 loss):} \quad & |y - \hat{y}| && \text{Linear penalty. Robust to outliers.} \\
\text{MSE (L2 loss):} \quad & (y - \hat{y})^2 && \text{Quadratic penalty. Sensitive to outliers.}
\end{aligned}
```

### Norme Lp: la famiglia generale

L1 e L2 sono casi particolari della norma Lp:

```math
\lVert x \rVert_p = (|x_1|^p + |x_2|^p + \cdots + |x_n|^p)^{1/p}
```

Valori diversi di $p$ producono "palle unitarie" di forma diversa (l'insieme di tutti i punti a distanza al massimo 1 dall'origine; le forme qui sotto sono i loro bordi):

```
p=1:    Diamond shape      (corners on axes)
p=2:    Circle/sphere      (the usual round ball)
p=3:    Superellipse       (rounded square)
p=inf:  Square/hypercube   (flat sides along axes)
```

### Norma L-infinito (distanza di Chebyshev)

Quando $p$ tende all'infinito, la norma Lp converge al massimo valore assoluto tra le componenti.

```math
\lVert x \rVert_\infty = \max(|x_1|, |x_2|, \ldots, |x_n|)
```

La distanza tra due punti è determinata dalla singola dimensione in cui differiscono di più. Tutte le altre dimensioni vengono ignorate.

```math
\begin{aligned}
\text{Point } A &= (1, 1) \\
\text{Point } B &= (4, 5) \\[6pt]
L_\infty \text{ distance} &= \max(|4-1|, |5-1|) = \max(3, 4) = 4
\end{aligned}
```

Quando usare L-infinito:
- Quando conta lo scostamento peggiore in una qualsiasi singola dimensione
- Scacchiere e tavoli da gioco (il re negli scacchi si muove in L-infinito: un passo in qualsiasi direzione costa 1)
- Tolleranze di produzione (ogni dimensione deve restare entro le specifiche)

### Similarità del coseno e distanza del coseno

La similarità del coseno misura l'angolo tra due vettori, ignorandone la grandezza.

```math
\text{cos\_sim}(a, b) = \frac{a \cdot b}{\lVert a \rVert_2 \, \lVert b \rVert_2}
```

Va da -1 (direzioni opposte) a +1 (stessa direzione). Vettori perpendicolari hanno similarità del coseno 0.

La distanza del coseno la trasforma in una distanza: cosine_distance = 1 - cosine_similarity. Va da 0 (stessa direzione) a 2 (direzione opposta).

```math
\begin{aligned}
& a = (1, 0) \qquad b = (1, 1) \\[6pt]
& \text{cos\_sim} = \frac{1 \cdot 1 + 0 \cdot 1}{1 \cdot \sqrt{2}} = \frac{1}{\sqrt{2}} = 0.707 \\
& \text{cos\_dist} = 1 - 0.707 = 0.293
\end{aligned}
```

Perché il coseno domina l'NLP e gli embedding: nel testo, la lunghezza del documento non dovrebbe influire sulla similarità. Un documento sui gatti lungo il doppio di un altro documento sui gatti dovrebbe comunque essere "simile". La similarità del coseno ignora la grandezza (la lunghezza) e guarda solo la direzione. Due documenti con la stessa distribuzione di parole ma lunghezze diverse puntano nella stessa direzione e hanno similarità del coseno 1.0.

Quando usare la similarità del coseno:
- Similarità tra testi (vettori TF-IDF, word embedding, sentence embedding)
- Qualsiasi dominio in cui la grandezza è rumore e la direzione è segnale
- Sistemi di raccomandazione (vettori di preferenza degli utenti)
- Ricerca negli embedding (i database vettoriali usano quasi sempre coseno o prodotto scalare)

### Similarità con prodotto scalare contro similarità del coseno

Il prodotto scalare di due vettori è:

```math
\begin{aligned}
a \cdot b &= a_1 b_1 + a_2 b_2 + \cdots + a_n b_n \\
&= \lVert a \rVert \, \lVert b \rVert \cos(\text{angle})
\end{aligned}
```

La similarità del coseno è il prodotto scalare normalizzato per entrambe le grandezze. Quando entrambi i vettori sono già normalizzati a norma unitaria (grandezza = 1), prodotto scalare e similarità del coseno coincidono.

```math
\text{If } \lVert a \rVert = 1 \text{ and } \lVert b \rVert = 1: \quad a \cdot b = \cos(\text{angle between } a \text{ and } b)
```

Quando differiscono: il prodotto scalare include l'informazione sulla grandezza. Un vettore con grandezza maggiore ottiene uno score di prodotto scalare più alto. Questo conta in alcuni sistemi di retrieval in cui vuoi che gli elementi "popolari" salgano in classifica. La grandezza fa da segnale implicito di qualità o importanza.

```
a = (3, 0)    b = (1, 0)    c = (0, 1)

dot(a, b) = 3     dot(a, c) = 0
cos(a, b) = 1.0   cos(a, c) = 0.0

Both agree on direction, but dot product also reflects magnitude.
```

In pratica:
- Usa la similarità del coseno quando vuoi una similarità puramente direzionale
- Usa il prodotto scalare quando le grandezze portano informazione significativa
- Molti database vettoriali (Pinecone, Weaviate, Qdrant) ti fanno scegliere tra i due
- Se i tuoi embedding sono normalizzati in L2, la scelta non conta

### Distanza di Mahalanobis

La distanza euclidea tratta tutte le dimensioni allo stesso modo. Ma se le tue feature sono correlate o hanno scale diverse, L2 dà risultati fuorvianti.

La distanza di Mahalanobis tiene conto della struttura di covarianza dei dati.

```math
d_M(x, y) = \sqrt{(x - y)^T S^{-1} (x - y)}
```

dove $S$ è la matrice di covarianza dei dati.

Intuitivamente: la distanza di Mahalanobis prima decorrela e normalizza i dati (whitening), poi calcola la distanza L2 in quello spazio trasformato. Se $S$ è la matrice identità (feature non correlate, a varianza unitaria), la distanza di Mahalanobis si riduce alla distanza euclidea.

```
Example: height and weight are correlated.
Someone 6'2" and 180 lbs is not unusual.
Someone 5'0" and 180 lbs is unusual.

Euclidean distance might say they are equally far from the mean.
Mahalanobis distance correctly identifies the second as an outlier
because it accounts for the height-weight correlation.
```

Quando usare la distanza di Mahalanobis:
- Rilevamento di outlier (i punti con grande distanza di Mahalanobis dalla media sono outlier)
- Classificazione quando le feature hanno scale e correlazioni diverse
- Quando hai abbastanza dati per stimare una matrice di covarianza affidabile
- Controllo qualità nella produzione (monitoraggio multivariato dei processi)

### Similarità di Jaccard (per insiemi)

La similarità di Jaccard misura la sovrapposizione tra due insiemi.

```math
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
```

Va da 0 (nessuna sovrapposizione) a 1 (insiemi identici). Distanza di Jaccard = 1 - similarità di Jaccard.

```
A = {cat, dog, fish}
B = {cat, bird, fish, snake}

Intersection = {cat, fish}         size = 2
Union = {cat, dog, fish, bird, snake}  size = 5

Jaccard similarity = 2/5 = 0.4
Jaccard distance = 0.6
```

Quando usare Jaccard:
- Confrontare insiemi di tag, categorie o feature
- Similarità tra documenti basata sulla presenza delle parole (non sulla frequenza)
- Rilevamento di quasi-duplicati (approssimazione di Jaccard con MinHash)
- Confrontare vettori di feature binari (dati di presenza/assenza)
- Valutare modelli di segmentazione (Intersection over Union = Jaccard)

### Distanza di edit (distanza di Levenshtein)

La distanza di edit conta il numero minimo di operazioni su singolo carattere necessarie per trasformare una stringa in un'altra. Le operazioni sono: inserimento, cancellazione o sostituzione.

```
"kitten" -> "sitting"

kitten -> sitten  (substitute k -> s)
sitten -> sittin  (substitute e -> i)
sittin -> sitting (insert g)

Edit distance = 3
```

Si calcola con la programmazione dinamica. Riempi una matrice in cui la cella $(i, j)$ è la distanza di edit tra i primi $i$ caratteri della stringa A e i primi $j$ caratteri della stringa B.

```
        ""  s  i  t  t  i  n  g
    ""   0  1  2  3  4  5  6  7
    k    1  1  2  3  4  5  6  7
    i    2  2  1  2  3  4  5  6
    t    3  3  2  1  2  3  4  5
    t    4  4  3  2  1  2  3  4
    e    5  5  4  3  2  2  3  4
    n    6  6  5  4  3  3  2  3
```

Quando usare la distanza di edit:
- Controllo e correzione ortografica
- Allineamento di sequenze di DNA (con operazioni pesate)
- Confronto approssimato di stringhe (fuzzy matching)
- Deduplicazione di dati testuali disordinati

### Divergenza KL (non è una distanza, ma si usa come tale)

La divergenza KL misura quanto una distribuzione di probabilità differisce da un'altra. È trattata nella Lezione 09, ma rientra in questa discussione perché la gente la usa come "distanza" anche se non lo è.

```math
D_{KL}(P \,\|\, Q) = \sum_x p(x) \log\frac{p(x)}{q(x)}
```

Proprietà cruciale: la divergenza KL NON è simmetrica.

```math
D_{KL}(P \,\|\, Q) \ne D_{KL}(Q \,\|\, P)
```

Questo significa che non soddisfa il requisito di base di una metrica di distanza. Non soddisfa nemmeno la disuguaglianza triangolare. È una divergenza, non una distanza.

La KL in avanti $(D_{KL}(P \Vert Q))$ "cerca la media" (mean-seeking): $Q$ prova a coprire tutte le mode di $P$.
La KL inversa $(D_{KL}(Q \Vert P))$ "cerca la moda" (mode-seeking): $Q$ si concentra su una sola moda di $P$.

Dove incontri la divergenza KL:
- VAE (il termine KL nell'ELBO spinge la distribuzione latente verso una prior)
- Knowledge distillation (lo studente cerca di imitare la distribuzione del maestro)
- RLHF (la penalità KL tiene il modello dopo il fine-tuning vicino al modello base)
- Metodi policy gradient (per vincolare gli aggiornamenti della policy)

### Distanza di Wasserstein (Earth Mover's Distance)

La distanza di Wasserstein misura il "lavoro" minimo necessario per trasformare una distribuzione di probabilità in un'altra. Pensala così: se una distribuzione è un mucchio di terra e l'altra è una buca, quanta terra devi spostare e per quanta strada?

```math
W(P, Q) = \inf_{\gamma} \mathbb{E}[d(x, y)] \quad \text{(over all transport plans } \gamma\text{)}
```

Per distribuzioni 1D si semplifica nell'integrale della differenza assoluta tra le funzioni di distribuzione cumulative:

```math
W_1(P, Q) = \int |\text{CDF}_P(x) - \text{CDF}_Q(x)| \, dx
```

Perché Wasserstein conta:
- È una vera metrica (simmetrica, soddisfa la disuguaglianza triangolare)
- Fornisce gradienti anche quando le distribuzioni non si sovrappongono (la divergenza KL va all'infinito)
- Questa proprietà l'ha resa centrale nei Wasserstein GAN (WGAN), che hanno risolto l'instabilità di addestramento dei GAN originali

```
Distributions with no overlap:

P: [1, 0, 0, 0, 0]    Q: [0, 0, 0, 0, 1]

KL divergence: infinity (log of zero)
Wasserstein: 4 (move all mass 4 bins)

Wasserstein gives a meaningful gradient. KL does not.
```

Quando usare Wasserstein:
- Addestramento di GAN (WGAN, WGAN-GP)
- Confrontare distribuzioni che potrebbero non sovrapporsi
- Problemi di trasporto ottimo
- Recupero di immagini (confronto di istogrammi di colore)

### Perché compiti diversi richiedono distanze diverse

| Compito | Distanza migliore | Perché |
|------|--------------|-----|
| Similarità tra testi | Coseno | La grandezza è rumore, la direzione è significato |
| Confronto di pixel tra immagini | L2 | Le relazioni spaziali contano, le feature hanno scala confrontabile |
| Feature sparse ad alta dimensionalità | L1 | Robusta, non amplifica rare differenze grandi |
| Sovrapposizione di insiemi (tag, categorie) | Jaccard | I dati sono naturalmente insiemi, non vettori |
| Confronto di stringhe | Distanza di edit | Le operazioni corrispondono all'intuizione umana di modifica |
| Rilevamento di outlier | Mahalanobis | Tiene conto di correlazioni e scale delle feature |
| Confronto di distribuzioni | Divergenza KL | Misura l'informazione persa usando $Q$ al posto di $P$ |
| Addestramento di GAN | Wasserstein | Fornisce gradienti anche quando le distribuzioni non si sovrappongono |
| Embedding (DB vettoriale) | Coseno o prodotto scalare | Gli embedding sono addestrati a codificare il significato nella direzione |
| Raccomandazione | Prodotto scalare | La grandezza può codificare popolarità o confidenza |
| Sequenze di DNA | Distanza di edit pesata | I costi di sostituzione variano per coppia di nucleotidi |
| Controllo qualità in produzione | L-infinito | Conta lo scostamento peggiore in qualsiasi dimensione |

### Collegamento con le funzioni di loss

Le funzioni di loss sono funzioni di distanza applicate a predizioni e target.

```
Loss function       Distance it uses       Behavior
MSE                 L2 squared             Penalizes large errors heavily
MAE                 L1                     Penalizes all errors equally
Huber loss          L1 for large errors,   Best of both: robust to outliers,
                    L2 for small errors    smooth gradient near zero
Cross-entropy       KL divergence          Measures distribution mismatch
Hinge loss          max(0, margin - d)     Only penalizes below margin
Triplet loss        L2 (typically)         Pulls positives close, pushes
                                           negatives away
Contrastive loss    L2                     Similar pairs close, dissimilar
                                           pairs beyond margin
```

### Collegamento con la regolarizzazione

La regolarizzazione aggiunge alla funzione di loss una penalità basata sulla norma dei pesi.

```
L1 regularization (Lasso):   loss + lambda * ||w||_1
  -> Sparse weights. Some weights become exactly zero.
  -> Automatic feature selection.
  -> Solution has corners (non-differentiable at zero).

L2 regularization (Ridge):   loss + lambda * ||w||_2^2
  -> Small weights. All weights shrink toward zero.
  -> No feature selection (nothing goes to exactly zero).
  -> Smooth solution everywhere.

Elastic Net:                  loss + lambda_1 * ||w||_1 + lambda_2 * ||w||_2^2
  -> Combines sparsity of L1 with stability of L2.
  -> Groups of correlated features are kept or dropped together.
```

Perché L1 produce sparsità e L2 no: immagina la regione di vincolo nello spazio dei pesi 2D. L1 è un rombo, L2 è un cerchio. Le curve di livello della funzione di loss (ellissi) tendono a toccare il rombo in un vertice, dove uno dei pesi è zero. Toccano il cerchio in un punto liscio, dove entrambi i pesi sono diversi da zero.

### Ricerca del vicino più prossimo

Ogni funzione di distanza implica un problema di ricerca del vicino più prossimo: dato un punto di query, trova i punti più vicini in un dataset.

La ricerca esatta del vicino più prossimo costa $O(n \cdot d)$ per query in un dataset di $n$ punti con $d$ dimensioni. Per dataset grandi è troppo lenta.

Gli algoritmi di Approximate Nearest Neighbor (ANN) sacrificano un po' di accuratezza in cambio di enormi guadagni di velocità:

```
Algorithm         Approach                      Used by
KD-trees          Axis-aligned space partition   scikit-learn (low-dim)
Ball trees        Nested hyperspheres            scikit-learn (medium-dim)
LSH               Random hash projections        Near-duplicate detection
HNSW              Hierarchical navigable         FAISS, Qdrant, Weaviate
                  small-world graph
IVF               Inverted file index with       FAISS (billion-scale)
                  cluster-based search
Product quant.    Compress vectors, search       FAISS (memory-constrained)
                  in compressed space
```

HNSW (Hierarchical Navigable Small World) è l'algoritmo dominante nei database vettoriali moderni. Costruisce un grafo a più livelli in cui ogni nodo è collegato ai suoi vicini più prossimi approssimati. La ricerca parte dal livello più alto (sparso, salti lunghi) e scende fino al livello più basso (denso, salti brevi).

```figure
norm-unit-balls
```

## Costruiscilo

### Passo 1: tutte le funzioni di norma e distanza

Vedi `code/distances.py` per l'implementazione completa. Ogni funzione è costruita da zero usando solo la matematica di base di Python. Il file `code/distances.ts` è un port in TypeScript con le stesse funzioni e le stesse demo.

### Passo 2: stessi dati, distanze diverse, vicini diversi

La demo in `distances.py` crea un dataset, sceglie un punto di query e mostra come il vicino più prossimo cambi a seconda della metrica di distanza. Il punto "più vicino" secondo L1 potrebbe non esserlo secondo L2 o il coseno.

### Passo 3: ricerca per similarità tra embedding

Il codice include una ricerca simulata per similarità tra embedding che trova i "documenti" più simili a una query usando la similarità del coseno e la distanza L2, e mostra che le classifiche possono differire.

## Usalo

L'uso pratico più comune: trovare elementi simili in un database vettoriale.

```python
import numpy as np

def cosine_similarity_matrix(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    X_normalized = X / norms
    return X_normalized @ X_normalized.T

embeddings = np.random.randn(1000, 768)

sim_matrix = cosine_similarity_matrix(embeddings)

query_idx = 0
similarities = sim_matrix[query_idx]
top_k = np.argsort(similarities)[::-1][1:6]
print(f"Top 5 most similar to item 0: {top_k}")
print(f"Similarities: {similarities[top_k]}")
```

Quando chiami `model.encode(text)` e poi cerchi in un database vettoriale, sotto il cofano succede questo. Il modello di embedding mappa il testo in vettori. Il database vettoriale calcola la similarità del coseno (o il prodotto scalare) tra il tuo vettore di query e ogni vettore memorizzato, usando algoritmi ANN per evitare di controllarli tutti.

## Esercizi

1. Calcola le distanze L1, L2 e L-infinito tra (1, 2, 3) e (4, 0, 6). Verifica che $L_\infty \le L_2 \le L_1$ valga sempre per qualsiasi coppia di punti. Dimostra perché questo ordinamento è garantito.

2. Crea due vettori con similarità del coseno alta (> 0.9) ma distanza L2 grande (> 10). Spiega geometricamente cosa sta succedendo. Poi crea due vettori con similarità del coseno bassa (< 0.3) ma distanza L2 piccola (< 0.5).

3. Implementa una funzione che prende un dataset e un punto di query e restituisce il vicino più prossimo secondo la distanza L1, L2, del coseno e di Mahalanobis. Trova un dataset in cui tutte e quattro non sono d'accordo su quale punto sia il più vicino.

4. Calcola a mano la distanza di Wasserstein tra [0.5, 0.5, 0, 0] e [0, 0, 0.5, 0.5] con il metodo delle CDF. Poi calcolala tra [0.25, 0.25, 0.25, 0.25] e [0, 0, 0.5, 0.5]. Quale è più grande e perché?

5. Implementa MinHash per approssimare la similarità di Jaccard. Genera 100 insiemi casuali, calcola il Jaccard esatto per tutte le coppie e confrontalo con l'approssimazione MinHash usando 50, 100 e 200 funzioni hash. Traccia il grafico dell'errore di approssimazione.

### Suggerimenti

**Esercizio 1.** Il vettore differenza è (-3, 2, -3), quindi calcola le tre norme di quel vettore con `l1_norm`, `l2_norm` e `linf_norm`. Per la dimostrazione, confronta il più grande $\lvert d_i \rvert$ con la somma dei quadrati, e confronta la somma dei quadrati con il quadrato della somma dei valori assoluti.

**Esercizio 2.** La similarità del coseno ignora la lunghezza, quindi parti da due vettori che puntano quasi nella stessa direzione e rendi uno dei due molto più lungo. Per il secondo caso, usa due vettori corti vicino all'origine che puntano in direzioni diverse, poi controlla entrambe le condizioni con `cosine_similarity` e `l2_distance`.

**Esercizio 3.** Chiama `find_nearest_neighbor(query, dataset, distance_fn)` una volta per ciascuna tra `l1_distance`, `l2_distance`, `cosine_distance` e `mahalanobis_distance`. `demo_different_neighbors` mostra un dataset in cui le metriche non concordano, quindi leggilo prima e poi modifica i punti finché tutte e quattro le risposte sono diverse.

**Esercizio 4.** Scrivi la somma cumulativa di ogni distribuzione, poi somma le differenze assolute tra le due somme cumulative. Controlla entrambi i risultati fatti a mano con `wasserstein_1d(p, q)`, poi spiega il valore più grande in base a quanto lontano deve spostarsi la massa di probabilità.

**Esercizio 5.** Per ogni funzione hash, la firma MinHash di un insieme è il valore hash minimo tra i suoi elementi, e la frazione di funzioni hash per cui due insiemi ottengono lo stesso minimo stima la loro similarità di Jaccard. Confronta ogni stima con `jaccard_similarity`; l'errore dovrebbe scendere più o meno come $1/\sqrt{k}$ con $k$ funzioni hash.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Norma | "Dimensione di un vettore" | Una funzione che mappa un vettore in uno scalare non negativo, soddisfa la disuguaglianza triangolare e l'omogeneità assoluta, e vale zero solo per il vettore nullo |
| Norma L1 | "Distanza di Manhattan" | Somma dei valori assoluti delle componenti. Produce sparsità nell'ottimizzazione. Robusta agli outlier |
| Norma L2 | "Distanza euclidea" | Radice quadrata della somma dei quadrati delle componenti. La distanza in linea retta nello spazio euclideo |
| Norma Lp | "Norma generalizzata" | La radice $p$-esima della somma delle potenze $p$-esime dei valori assoluti delle componenti. L1 e L2 sono casi particolari |
| Norma L-infinito | "Norma del massimo" o "distanza di Chebyshev" | Il massimo valore assoluto tra le componenti. Il limite di Lp quando $p$ tende all'infinito |
| Similarità del coseno | "Angolo tra vettori" | Prodotto scalare normalizzato per entrambe le grandezze. Va da -1 a +1. Ignora la lunghezza dei vettori |
| Distanza del coseno | "1 meno la similarità del coseno" | Trasforma la similarità del coseno in una distanza. Va da 0 a 2 |
| Prodotto scalare | "Coseno non normalizzato" | Somma dei prodotti componente per componente. È uguale alla similarità del coseno moltiplicata per entrambe le grandezze |
| Distanza di Mahalanobis | "Distanza che tiene conto delle correlazioni" | Distanza L2 in uno spazio sottoposto a whitening (decorrelato e normalizzato) con la matrice di covarianza dei dati |
| Similarità di Jaccard | "Sovrapposizione tra insiemi" | Dimensione dell'intersezione divisa per la dimensione dell'unione. Per insiemi, non per vettori |
| Distanza di edit | "Distanza di Levenshtein" | Numero minimo di inserimenti, cancellazioni e sostituzioni per trasformare una stringa in un'altra |
| Divergenza KL | "Distanza tra distribuzioni" | Non è una vera distanza (non è simmetrica). Misura i bit in più necessari se usi $Q$ per codificare $P$ |
| Distanza di Wasserstein | "Earth mover's distance" | Lavoro minimo per trasportare massa da una distribuzione all'altra. È una vera metrica |
| Approximate nearest neighbor | "Ricerca ANN" | Algoritmi (HNSW, LSH, IVF) che trovano i punti approssimativamente più vicini molto più in fretta della ricerca esatta |
| HNSW | "L'algoritmo dei DB vettoriali" | Hierarchical Navigable Small World graph. Grafo a più livelli per una ricerca approssimata veloce del vicino più prossimo |
| Regolarizzazione L1 | "Lasso" | Aggiungere alla loss la norma L1 dei pesi. Porta i pesi a zero (sparsità) |
| Regolarizzazione L2 | "Ridge" o "weight decay" | Aggiungere alla loss il quadrato della norma L2 dei pesi. Riduce i pesi verso zero senza sparsità |
| Elastic Net | "L1 + L2" | Combina la regolarizzazione L1 e L2. Gestisce gruppi di feature correlate meglio di ciascuna delle due da sola |

## Letture consigliate

- [FAISS: A Library for Efficient Similarity Search](https://github.com/facebookresearch/faiss) - la libreria di Meta per la ricerca ANN su scala di miliardi
- [Wasserstein GAN (Arjovsky et al., 2017)](https://arxiv.org/abs/1701.07875) - il paper che ha introdotto l'Earth Mover's distance nei GAN
- [Locality-Sensitive Hashing (Indyk & Motwani, 1998)](https://dl.acm.org/doi/10.1145/276698.276876) - algoritmo ANN fondamentale
- [Efficient Estimation of Word Representations (Mikolov et al., 2013)](https://arxiv.org/abs/1301.3781) - Word2Vec, con cui la similarità del coseno è diventata lo standard per gli embedding
- [Documentazione di sklearn.neighbors](https://scikit-learn.org/stable/modules/neighbors.html) - guida pratica alle metriche di distanza e agli algoritmi dei vicini in scikit-learn
