# Unsupervised Learning

> Niente etichette, niente insegnante. L'algoritmo trova la struttura da solo.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1 (Norms & Distances, Probability & Distributions), Phase 2 Lessons 1-6
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare da zero K-Means, DBSCAN e i Gaussian Mixture Model e confrontarne il comportamento di clustering
- Valutare la qualità dei cluster con il silhouette score e il metodo del gomito per scegliere il K ottimale
- Spiegare quando DBSCAN supera K-Means e individuare quale algoritmo gestisce cluster non sferici e outlier
- Costruire una pipeline di rilevamento di anomalie con metodi di clustering per segnalare i punti che si discostano dai pattern normali

## Il problema

Ogni lezione di ML finora ha ipotizzato dati etichettati: "ecco un input, ecco l'output corretto". Nel mondo reale le etichette costano. Un ospedale ha milioni di cartelle cliniche, ma nessuno ha etichettato a mano ciascuna con una categoria di malattia. Un sito di e-commerce ha milioni di sessioni utente, ma nessuno ha etichettato a mano i segmenti di clientela. Un team di sicurezza ha i log di rete, ma nessuno ha segnalato ogni anomalia.

L'apprendimento non supervisionato trova pattern senza che gli si dica che cosa cercare. Raggruppa i punti dati simili, scopre strutture nascoste e fa emergere le anomalie. Se l'apprendimento supervisionato è studiare su un libro di testo con le soluzioni, quello non supervisionato è fissare i dati grezzi finché i pattern non si rivelano.

Il problema: senza etichette non puoi misurare direttamente "giusto" o "sbagliato". Servono strumenti diversi per valutare se la struttura trovata dall'algoritmo abbia senso.

## Il concetto

### Clustering: raggruppare le cose simili

Il clustering assegna ogni punto dati a un gruppo (cluster) in modo che i punti dello stesso gruppo siano più simili tra loro che ai punti degli altri gruppi. La domanda è sempre: che cosa significa "simile"?

```mermaid
flowchart LR
    A[Raw Data] --> B{Choose Method}
    B --> C[K-Means]
    B --> D[DBSCAN]
    B --> E[Hierarchical]
    B --> F[GMM]
    C --> G[Flat, spherical clusters]
    D --> H[Arbitrary shapes, noise detection]
    E --> I[Tree of nested clusters]
    F --> J[Soft assignments, elliptical clusters]
```

### K-Means: il cavallo di battaglia

K-Means partiziona i dati in esattamente K cluster. Ogni cluster ha un centroide (il suo centro di massa) e ogni punto appartiene al centroide più vicino.

L'algoritmo di Lloyd:

1. Scegli K punti casuali come centroidi iniziali
2. Assegna ogni punto dati al centroide più vicino
3. Ricalcola ogni centroide come la media dei punti a lui assegnati
4. Ripeti i passi 2-3 finché le assegnazioni smettono di cambiare

La funzione obiettivo (inertia) misura la distanza quadratica totale tra ogni punto e il suo centroide assegnato. K-Means la minimizza, ma trova solo un minimo locale. Inizializzazioni diverse possono dare risultati diversi.

### Scegliere K

Due metodi standard:

**Metodo del gomito (elbow):** esegui K-Means per $K = 1, 2, 3, \ldots, n$. Disegna l'inertia in funzione di K. Cerca il "gomito" oltre il quale aggiungere cluster non riduce più l'inertia in modo significativo.

**Silhouette score:** per ogni punto misura quanto è simile al proprio cluster ($a$) rispetto al cluster più vicino tra gli altri ($b$). Il coefficiente di silhouette è $(b - a) / \max(a, b)$ e va da -1 (cluster sbagliato) a +1 (ben raggruppato). La media su tutti i punti dà un punteggio globale.

### DBSCAN: clustering basato sulla densità

K-Means assume cluster sferici e ti obbliga a fissare K in anticipo. DBSCAN non fa nessuna delle due ipotesi. Trova i cluster come regioni dense separate da regioni rade.

Due parametri:
- **eps**: il raggio di un vicinato
- **min_samples**: il numero minimo di punti necessari per formare una regione densa

Tre tipi di punti:
- **Core point**: ha almeno min_samples punti entro la distanza eps
- **Border point**: si trova entro eps da un core point ma non è a sua volta un core point
- **Noise point**: né core né border. Sono gli outlier.

DBSCAN collega nello stesso cluster i core point che distano al massimo eps tra loro. I border point si uniscono al cluster di un core point vicino. I noise point non appartengono a nessun cluster.

Punti di forza: trova cluster di qualsiasi forma, determina automaticamente il numero di cluster, identifica gli outlier. Punto debole: fatica con cluster di densità diverse.

### Clustering gerarchico

Costruisce un albero (dendrogramma) di cluster annidati.

Agglomerativo (dal basso verso l'alto):
1. Parti con ogni punto come cluster a sé
2. Unisci i due cluster più vicini
3. Ripeti finché resta un solo cluster
4. Taglia il dendrogramma al livello desiderato per ottenere K cluster

La "vicinanza" tra cluster si può misurare come:
- **Single linkage**: distanza minima tra due punti qualsiasi dei due cluster
- **Complete linkage**: distanza massima tra due punti qualsiasi
- **Average linkage**: distanza media tra tutte le coppie
- **Metodo di Ward**: l'unione che causa il minimo aumento della varianza totale intra-cluster

### Gaussian Mixture Model (GMM)

K-Means dà assegnazioni nette (hard): ogni punto appartiene a un solo cluster. GMM dà assegnazioni morbide (soft): ogni punto ha una probabilità di appartenere a ciascun cluster.

GMM assume che i dati siano generati da una miscela di K distribuzioni gaussiane, ciascuna con la propria media e covarianza. L'algoritmo Expectation-Maximization (EM) alterna:

- **E-step**: calcola la probabilità che ogni punto appartenga a ciascuna gaussiana
- **M-step**: aggiorna media, covarianza e peso di mescolamento di ogni gaussiana per massimizzare la verosimiglianza dei dati

GMM può modellare cluster ellittici (non solo sferici come K-Means) e gestisce in modo naturale i cluster sovrapposti.

### Quando usare quale

| Metodo | Ideale per | Da evitare quando |
|--------|----------|------------|
| K-Means | Dataset grandi, cluster sferici, K noto | Forme irregolari, presenza di outlier |
| DBSCAN | K ignoto, forme arbitrarie, rilevamento di outlier | Densità variabili, dimensioni molto alte |
| Gerarchico | Dataset piccoli, serve il dendrogramma, K ignoto | Dataset grandi (memoria $O(n^2)$) |
| GMM | Cluster sovrapposti, servono assegnazioni soft | Dataset molto grandi, troppe dimensioni |

### Rilevamento di anomalie con il clustering

Il clustering supporta in modo naturale il rilevamento di anomalie:
- **K-Means**: i punti lontani da ogni centroide sono anomalie
- **DBSCAN**: i noise point sono anomalie per definizione
- **GMM**: i punti con bassa probabilità sotto tutte le gaussiane sono anomalie

```figure
kmeans-step
```

## Costruiscilo

### Passo 1: K-Means da zero

```python
import math
import random


def euclidean_distance(a, b):
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def kmeans(data, k, max_iterations=100, seed=42):
    random.seed(seed)
    n_features = len(data[0])

    centroids = random.sample(data, k)

    for iteration in range(max_iterations):
        clusters = [[] for _ in range(k)]
        assignments = []

        for point in data:
            distances = [euclidean_distance(point, c) for c in centroids]
            nearest = distances.index(min(distances))
            clusters[nearest].append(point)
            assignments.append(nearest)

        new_centroids = []
        for cluster in clusters:
            if len(cluster) == 0:
                new_centroids.append(random.choice(data))
                continue
            centroid = [
                sum(point[j] for point in cluster) / len(cluster)
                for j in range(n_features)
            ]
            new_centroids.append(centroid)

        if all(
            euclidean_distance(old, new) < 1e-6
            for old, new in zip(centroids, new_centroids)
        ):
            print(f"  Converged at iteration {iteration + 1}")
            break

        centroids = new_centroids

    return assignments, centroids
```

### Passo 2: metodo del gomito e silhouette score

```python
def compute_inertia(data, assignments, centroids):
    total = 0.0
    for point, cluster_id in zip(data, assignments):
        total += euclidean_distance(point, centroids[cluster_id]) ** 2
    return total


def silhouette_score(data, assignments):
    n = len(data)
    if n < 2:
        return 0.0

    clusters = {}
    for i, c in enumerate(assignments):
        clusters.setdefault(c, []).append(i)

    if len(clusters) < 2:
        return 0.0

    scores = []
    for i in range(n):
        own_cluster = assignments[i]
        own_members = [j for j in clusters[own_cluster] if j != i]

        if len(own_members) == 0:
            scores.append(0.0)
            continue

        a = sum(euclidean_distance(data[i], data[j]) for j in own_members) / len(own_members)

        b = float("inf")
        for cluster_id, members in clusters.items():
            if cluster_id == own_cluster:
                continue
            avg_dist = sum(euclidean_distance(data[i], data[j]) for j in members) / len(members)
            b = min(b, avg_dist)

        if max(a, b) == 0:
            scores.append(0.0)
        else:
            scores.append((b - a) / max(a, b))

    return sum(scores) / len(scores)


def find_best_k(data, max_k=10):
    print("Elbow method:")
    inertias = []
    for k in range(1, max_k + 1):
        assignments, centroids = kmeans(data, k)
        inertia = compute_inertia(data, assignments, centroids)
        inertias.append(inertia)
        print(f"  K={k}: inertia={inertia:.2f}")

    print("\nSilhouette scores:")
    for k in range(2, max_k + 1):
        assignments, centroids = kmeans(data, k)
        score = silhouette_score(data, assignments)
        print(f"  K={k}: silhouette={score:.4f}")

    return inertias
```

### Passo 3: DBSCAN da zero

```python
def dbscan(data, eps, min_samples):
    n = len(data)
    labels = [-1] * n
    cluster_id = 0

    def region_query(point_idx):
        neighbors = []
        for i in range(n):
            if euclidean_distance(data[point_idx], data[i]) <= eps:
                neighbors.append(i)
        return neighbors

    visited = [False] * n

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True

        neighbors = region_query(i)

        if len(neighbors) < min_samples:
            labels[i] = -1
            continue

        labels[i] = cluster_id
        seed_set = list(neighbors)
        seed_set.remove(i)

        j = 0
        while j < len(seed_set):
            q = seed_set[j]

            if not visited[q]:
                visited[q] = True
                q_neighbors = region_query(q)
                if len(q_neighbors) >= min_samples:
                    for nb in q_neighbors:
                        if nb not in seed_set:
                            seed_set.append(nb)

            if labels[q] == -1:
                labels[q] = cluster_id

            j += 1

        cluster_id += 1

    return labels
```

### Passo 4: Gaussian Mixture Model (algoritmo EM)

```python
def gmm(data, k, max_iterations=100, seed=42):
    random.seed(seed)
    n = len(data)
    d = len(data[0])

    indices = random.sample(range(n), k)
    means = [list(data[i]) for i in indices]
    variances = [1.0] * k
    weights = [1.0 / k] * k

    def gaussian_pdf(x, mean, variance):
        d = len(x)
        coeff = 1.0 / ((2 * math.pi * variance) ** (d / 2))
        exponent = -sum((xi - mi) ** 2 for xi, mi in zip(x, mean)) / (2 * variance)
        return coeff * math.exp(max(exponent, -500))

    for iteration in range(max_iterations):
        responsibilities = []
        for i in range(n):
            probs = []
            for j in range(k):
                probs.append(weights[j] * gaussian_pdf(data[i], means[j], variances[j]))
            total = sum(probs)
            if total == 0:
                total = 1e-300
            responsibilities.append([p / total for p in probs])

        old_means = [list(m) for m in means]

        for j in range(k):
            r_sum = sum(responsibilities[i][j] for i in range(n))
            if r_sum < 1e-10:
                continue

            weights[j] = r_sum / n

            for dim in range(d):
                means[j][dim] = sum(
                    responsibilities[i][j] * data[i][dim] for i in range(n)
                ) / r_sum

            variances[j] = sum(
                responsibilities[i][j]
                * sum((data[i][dim] - means[j][dim]) ** 2 for dim in range(d))
                for i in range(n)
            ) / (r_sum * d)
            variances[j] = max(variances[j], 1e-6)

        shift = sum(
            euclidean_distance(old_means[j], means[j]) for j in range(k)
        )
        if shift < 1e-6:
            print(f"  GMM converged at iteration {iteration + 1}")
            break

    assignments = []
    for i in range(n):
        assignments.append(responsibilities[i].index(max(responsibilities[i])))

    return assignments, means, weights, responsibilities
```

### Passo 5: genera i dati di test ed esegui tutto

```python
def make_blobs(centers, n_per_cluster=50, spread=0.5, seed=42):
    random.seed(seed)
    data = []
    true_labels = []
    for label, (cx, cy) in enumerate(centers):
        for _ in range(n_per_cluster):
            x = cx + random.gauss(0, spread)
            y = cy + random.gauss(0, spread)
            data.append([x, y])
            true_labels.append(label)
    return data, true_labels


def make_moons(n_samples=200, noise=0.1, seed=42):
    random.seed(seed)
    data = []
    labels = []
    n_half = n_samples // 2
    for i in range(n_half):
        angle = math.pi * i / n_half
        x = math.cos(angle) + random.gauss(0, noise)
        y = math.sin(angle) + random.gauss(0, noise)
        data.append([x, y])
        labels.append(0)
    for i in range(n_half):
        angle = math.pi * i / n_half
        x = 1 - math.cos(angle) + random.gauss(0, noise)
        y = 1 - math.sin(angle) - 0.5 + random.gauss(0, noise)
        data.append([x, y])
        labels.append(1)
    return data, labels


if __name__ == "__main__":
    centers = [[2, 2], [8, 3], [5, 8]]
    data, true_labels = make_blobs(centers, n_per_cluster=50, spread=0.8)

    print("=== K-Means on 3 blobs ===")
    assignments, centroids = kmeans(data, k=3)
    print(f"  Centroids: {[[round(c, 2) for c in cent] for cent in centroids]}")
    sil = silhouette_score(data, assignments)
    print(f"  Silhouette score: {sil:.4f}")

    print("\n=== Elbow Method ===")
    find_best_k(data, max_k=6)

    print("\n=== DBSCAN on 3 blobs ===")
    db_labels = dbscan(data, eps=1.5, min_samples=5)
    n_clusters = len(set(db_labels) - {-1})
    n_noise = db_labels.count(-1)
    print(f"  Found {n_clusters} clusters, {n_noise} noise points")

    print("\n=== GMM on 3 blobs ===")
    gmm_assignments, gmm_means, gmm_weights, _ = gmm(data, k=3)
    print(f"  Means: {[[round(m, 2) for m in mean] for mean in gmm_means]}")
    print(f"  Weights: {[round(w, 3) for w in gmm_weights]}")
    gmm_sil = silhouette_score(data, gmm_assignments)
    print(f"  Silhouette score: {gmm_sil:.4f}")

    print("\n=== DBSCAN on moons (non-spherical clusters) ===")
    moon_data, moon_labels = make_moons(n_samples=200, noise=0.1)
    moon_db = dbscan(moon_data, eps=0.3, min_samples=5)
    n_moon_clusters = len(set(moon_db) - {-1})
    n_moon_noise = moon_db.count(-1)
    print(f"  Found {n_moon_clusters} clusters, {n_moon_noise} noise points")

    print("\n=== K-Means on moons (will fail to separate) ===")
    moon_km, moon_centroids = kmeans(moon_data, k=2)
    moon_sil = silhouette_score(moon_data, moon_km)
    print(f"  Silhouette score: {moon_sil:.4f}")
    print("  K-Means splits moons poorly because they are not spherical")

    print("\n=== Anomaly detection with DBSCAN ===")
    anomaly_data = list(data)
    anomaly_data.append([20.0, 20.0])
    anomaly_data.append([-5.0, -5.0])
    anomaly_data.append([15.0, 0.0])
    anomaly_labels = dbscan(anomaly_data, eps=1.5, min_samples=5)
    anomalies = [
        anomaly_data[i]
        for i in range(len(anomaly_labels))
        if anomaly_labels[i] == -1
    ]
    print(f"  Detected {len(anomalies)} anomalies")
    for a in anomalies[-3:]:
        print(f"    Point {[round(v, 2) for v in a]}")
```

## Usalo

Con scikit-learn gli stessi algoritmi si riducono a una riga:

```python
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score as sklearn_silhouette

km = KMeans(n_clusters=3, random_state=42).fit(data)
db = DBSCAN(eps=1.5, min_samples=5).fit(data)
agg = AgglomerativeClustering(n_clusters=3).fit(data)
gmm_model = GaussianMixture(n_components=3, random_state=42).fit(data)
```

Le versioni da zero ti mostrano esattamente che cosa calcolano queste librerie. K-Means alterna assegnazione e ricalcolo. DBSCAN fa crescere i cluster a partire da semi densi. GMM alterna aspettazione e massimizzazione. Le versioni delle librerie aggiungono stabilità numerica, un'inizializzazione più furba (K-Means++) e accelerazione GPU, ma la logica di fondo è la stessa.

## Mettilo in produzione

Questa lezione produce implementazioni funzionanti di K-Means, DBSCAN e GMM da zero. Il codice di clustering può essere riusato come base per metodi non supervisionati più avanzati.

## Esercizi

1. Implementa l'inizializzazione K-Means++: invece di scegliere centroidi casuali, scegli il primo a caso e ogni centroide successivo con probabilità proporzionale alla sua distanza quadratica dal centroide esistente più vicino. Confronta la velocità di convergenza con l'inizializzazione casuale.
2. Aggiungi al codice il clustering gerarchico agglomerativo. Implementa il linkage di Ward e produci un dendrogramma (come lista annidata di unioni). Taglialo a livelli diversi e confrontalo con i risultati di K-Means.
3. Costruisci una semplice pipeline di rilevamento di anomalie: esegui DBSCAN e GMM sugli stessi dati e segnala i punti che entrambi i metodi considerano outlier (noise in DBSCAN, bassa probabilità in GMM). Misura la sovrapposizione e discuti quando i metodi non concordano.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Clustering | "Raggruppare le cose simili" | Partizionare i dati in sottoinsiemi in cui la somiglianza interna al gruppo supera quella tra gruppi, misurata con una specifica metrica di distanza |
| Centroid | "Il centro di un cluster" | La media di tutti i punti assegnati a un cluster; K-Means la usa come rappresentante del cluster |
| Inertia | "Quanto sono compatti i cluster" | Somma delle distanze quadratiche tra ogni punto e il suo centroide assegnato; più è bassa, più i cluster sono compatti |
| Silhouette score | "Quanto sono ben separati i cluster" | Per ogni punto, $(b - a) / \max(a, b)$ dove $a$ è la distanza media intra-cluster e $b$ è la distanza media dal cluster più vicino |
| Core point | "Un punto in una regione densa" | In DBSCAN, un punto con almeno min_samples vicini entro la distanza eps |
| EM algorithm | "K-Means soft" | Expectation-Maximization: calcola iterativamente le probabilità di appartenenza (E-step) e aggiorna i parametri delle distribuzioni (M-step) |
| Dendrogram | "Un albero di cluster" | Un diagramma ad albero che mostra l'ordine e la distanza a cui i cluster sono stati uniti nel clustering gerarchico |
| Anomaly | "Un outlier" | Un punto dati che non rispetta il pattern atteso, identificato come noise da DBSCAN o come a bassa probabilità da GMM |

## Letture consigliate

- [Stanford CS229 - Unsupervised Learning](https://cs229.stanford.edu/notes2022fall/main_notes.pdf) - gli appunti di lezione di Andrew Ng su clustering ed EM
- [scikit-learn Clustering Guide](https://scikit-learn.org/stable/modules/clustering.html) - confronto pratico di tutti gli algoritmi di clustering con esempi visivi
- [DBSCAN original paper (Ester et al., 1996)](https://www.aaai.org/Papers/KDD/1996/KDD96-037.pdf) - il paper che ha introdotto il clustering basato sulla densità
