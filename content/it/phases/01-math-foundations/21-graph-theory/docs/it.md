# Teoria dei grafi per il machine learning

> I grafi sono la struttura dati delle relazioni. Se i tuoi dati hanno connessioni, ti serve la teoria dei grafi.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lessons 01-03 (linear algebra, matrices)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Costruire una classe per i grafi con rappresentazioni a matrice e a lista di adiacenza e implementare le visite BFS e DFS
- Calcolare il Laplaciano di un grafo e usarne gli autovalori per rilevare le componenti connesse e raggruppare i nodi
- Implementare un round di message passing in stile GNN come moltiplicazione per una matrice di adiacenza normalizzata
- Applicare lo spectral clustering per partizionare un grafo con il vettore di Fiedler

## Il problema

Social network, molecole, basi di conoscenza, reti di citazioni, mappe stradali: sono tutti grafi. Il ML tradizionale tratta i dati come tabelle piatte. Ogni riga è indipendente. Ogni feature è una colonna. Ma quando conta la struttura delle connessioni, le tabelle falliscono.

Pensa a un social network. Vuoi prevedere quale prodotto comprerà un utente. Il suo storico di acquisti conta. Ma lo storico di acquisti dei suoi amici conta di più. Le connessioni portano segnale.

Oppure pensa a una molecola. Vuoi prevedere se si lega a una proteina. Gli atomi contano, ma ciò che conta davvero è come gli atomi sono legati tra loro. La struttura è il dato.

Le Graph Neural Network (GNN) sono l'area del deep learning in più rapida crescita. Sono alla base della scoperta di farmaci, delle raccomandazioni sociali, del rilevamento delle frodi e del ragionamento sui knowledge graph. Ogni GNN poggia sulla stessa base: la teoria dei grafi elementare.

Ti servono quattro cose:
1. Un modo di rappresentare i grafi come matrici (così puoi moltiplicarli)
2. Algoritmi di visita per esplorare la struttura del grafo
3. Il Laplaciano, la matrice più importante della teoria spettrale dei grafi
4. Il message passing, l'operazione che fa funzionare le GNN

## Il concetto

### Grafi: nodi e archi

Un grafo $G = (V, E)$ è composto da vertici (nodi) $V$ e archi $E$. Ogni arco collega due nodi.

**Diretto o non diretto.** In un grafo non diretto, l'arco $(u, v)$ significa che $u$ è collegato a $v$ E $v$ è collegato a $u$. In un grafo diretto (digrafo), l'arco $(u, v)$ significa che $u$ punta a $v$, ma non necessariamente il contrario.

**Pesato o non pesato.** In un grafo non pesato, gli archi esistono oppure no. In un grafo pesato, ogni arco ha un peso numerico: una distanza, un costo, un'intensità.

| Tipo di grafo | Esempio |
|-----------|---------|
| Non diretto, non pesato | Rete di amicizie di Facebook |
| Diretto, non pesato | Rete dei follow di Twitter |
| Non diretto, pesato | Mappa stradale (distanze) |
| Diretto, pesato | Link tra pagine web (punteggi PageRank) |

### La matrice di adiacenza

La matrice di adiacenza $A$ è la rappresentazione centrale. Per un grafo con $n$ nodi:

```math
A[i][j] = \begin{cases} 1 & \text{if there is an edge from node } i \text{ to node } j \\ 0 & \text{otherwise} \end{cases}
```

Per i grafi non diretti, $A$ è simmetrica: $A[i][j] = A[j][i]$. Per i grafi pesati, $A[i][j]$ = peso dell'arco $(i, j)$.

**Esempio: un triangolo.**

```
Nodes: 0, 1, 2
Edges: (0,1), (1,2), (0,2)

A = [[0, 1, 1],
     [1, 0, 1],
     [1, 1, 0]]
```

La matrice di adiacenza è l'input di ogni GNN. Le operazioni matriciali su $A$ corrispondono a operazioni sul grafo.

### Grado

Il grado di un nodo è il numero di archi collegati a esso. Per i grafi diretti si hanno il grado entrante (archi in arrivo) e il grado uscente (archi in partenza).

La matrice dei gradi $D$ è diagonale:

```math
\begin{aligned}
D[i][i] &= \text{degree of node } i \\
D[i][j] &= 0 \quad \text{for } i \ne j
\end{aligned}
```

Per l'esempio del triangolo: $D = \mathop{\mathrm{diag}}(2, 2, 2)$, perché ogni nodo è collegato ad altri due.

Il grado dice quanto è importante un nodo. Grado alto = nodo hub. La distribuzione dei gradi di una rete rivela la sua struttura. I social network seguono leggi di potenza (pochi hub, molti nodi foglia). I grafi casuali hanno gradi con distribuzione di Poisson.

### BFS e DFS

I due algoritmi fondamentali di visita dei grafi. Ti servono entrambi.

**Breadth-First Search (BFS, ricerca in ampiezza):** esplora prima tutti i vicini, poi i vicini dei vicini. Usa una coda (FIFO).

```
BFS from node 0:
  Visit 0
  Queue: [1, 2]        (neighbors of 0)
  Visit 1
  Queue: [2, 3]        (add neighbors of 1)
  Visit 2
  Queue: [3]           (neighbors of 2 already visited)
  Visit 3
  Queue: []            (done)
```

La BFS trova i cammini minimi nei grafi non pesati. La distanza dal nodo di partenza a un qualsiasi nodo è uguale al livello della BFS a cui quel nodo viene scoperto per la prima volta. Per questo la BFS si usa per le distanze in numero di salti nei social network.

**Depth-First Search (DFS, ricerca in profondità):** va il più a fondo possibile prima di tornare indietro. Usa una pila (LIFO) o la ricorsione.

```
DFS from node 0:
  Visit 0
  Stack: [1, 2]        (neighbors of 0)
  Visit 2               (pop from stack)
  Stack: [1, 3]         (add neighbors of 2)
  Visit 3               (pop from stack)
  Stack: [1]
  Visit 1               (pop from stack)
  Stack: []             (done)
```

La DFS è utile per:
- Trovare le componenti connesse (lancia la DFS dai nodi non visitati)
- Rilevare i cicli (archi all'indietro nell'albero DFS)
- L'ordinamento topologico (ordine di fine visita della DFS invertito)

| Algoritmo | Struttura dati | Trova | Caso d'uso |
|-----------|---------------|-------|----------|
| BFS | Coda | Cammini minimi | Distanza nei social network, visita di knowledge graph |
| DFS | Pila | Componenti, cicli | Connettività, ordinamento topologico |

### Il Laplaciano di un grafo

$L = D - A$. La matrice più importante della teoria spettrale dei grafi.

Per il triangolo:

```math
D = \begin{bmatrix} 2 & 0 & 0 \\ 0 & 2 & 0 \\ 0 & 0 & 2 \end{bmatrix} \qquad A = \begin{bmatrix} 0 & 1 & 1 \\ 1 & 0 & 1 \\ 1 & 1 & 0 \end{bmatrix} \qquad L = \begin{bmatrix} 2 & -1 & -1 \\ -1 & 2 & -1 \\ -1 & -1 & 2 \end{bmatrix}
```

Il Laplaciano ha proprietà notevoli:

1. **$L$ è semidefinita positiva.** Tutti gli autovalori sono $\ge 0$.

2. **Il numero di autovalori nulli è uguale al numero di componenti connesse.** Un grafo connesso ha esattamente un autovalore nullo. Un grafo con 3 componenti disconnesse ha tre autovalori nulli.

3. **Il più piccolo autovalore non nullo (valore di Fiedler) misura la connettività.** Un valore di Fiedler grande significa che il grafo è ben connesso. Un valore di Fiedler piccolo significa che il grafo ha un punto debole: un collo di bottiglia.

4. **L'autovettore associato al valore di Fiedler (vettore di Fiedler) rivela la divisione migliore.** I nodi con valori positivi vanno in un gruppo, quelli con valori negativi nell'altro. Questo è lo spectral clustering.

```mermaid
graph TD
    subgraph "Graph to Matrices"
        G["Graph G"] --> A["Adjacency Matrix A"]
        G --> D["Degree Matrix D"]
        A --> L["Laplacian L = D - A"]
        D --> L
    end
    subgraph "Spectral Analysis"
        L --> E["Eigenvalues of L"]
        L --> V["Eigenvectors of L"]
        E --> C["Connected components (zeros)"]
        E --> F["Connectivity (Fiedler value)"]
        V --> S["Spectral clustering"]
    end
```

### Proprietà spettrali

Gli autovalori della matrice di adiacenza e del Laplaciano rivelano proprietà strutturali senza alcuna visita.

Lo **spectral clustering** funziona così:
1. Calcola il Laplaciano $L$
2. Trova i $k$ autovettori più piccoli di $L$ (salta il primo, che è tutto di uno per i grafi connessi)
3. Usa quegli autovettori come nuove coordinate di ciascun nodo
4. Esegui il $k$-means su quelle coordinate

Perché funziona? Gli autovettori di $L$ codificano le funzioni "più lisce" sul grafo. I nodi ben connessi ottengono valori simili negli autovettori. I nodi separati da un collo di bottiglia ottengono valori diversi. Gli autovettori separano i cluster in modo naturale.

**Legame con le passeggiate casuali.** Il Laplaciano normalizzato è legato alle passeggiate casuali (random walk) sul grafo. La distribuzione stazionaria di una passeggiata casuale è proporzionale al grado dei nodi. Il tempo di mescolamento (quanto in fretta la passeggiata converge) dipende dallo spectral gap.

### Message passing

L'operazione centrale delle Graph Neural Network. Ogni nodo raccoglie messaggi dai suoi vicini, li aggrega e aggiorna il proprio stato.

```math
h_v^{(k+1)} = \text{UPDATE}\left(h_v^{(k)}, \text{AGGREGATE}\left(\{h_u^{(k)} : u \in \text{neighbors}(v)\}\right)\right)
```

Nella forma più semplice, AGGREGATE = media e UPDATE = trasformazione lineare + attivazione:

```math
h_v^{(k+1)} = \sigma\left(W \cdot \text{mean}\left(\{h_u^{(k)} : u \in \text{neighbors}(v)\}\right)\right)
```

È una moltiplicazione di matrici sotto mentite spoglie. Se $H$ è la matrice delle feature di tutti i nodi e $A$ è la matrice di adiacenza:

```math
H^{(k+1)} = \sigma\left(A_{\text{norm}} H^{(k)} W\right)
```

dove $A_{\text{norm}}$ è la matrice di adiacenza normalizzata (ogni riga somma a 1).

Un round di message passing permette a ogni nodo di "vedere" i suoi vicini immediati. Due round gli fanno vedere i vicini dei vicini. $K$ round danno a ogni nodo l'informazione del suo vicinato a $K$ salti.

```mermaid
graph LR
    subgraph "Round 0"
        A0["Node A: [1,0]"]
        B0["Node B: [0,1]"]
        C0["Node C: [1,1]"]
    end
    subgraph "Round 1 (aggregate neighbors)"
        A1["Node A: avg(B,C) = [0.5, 1.0]"]
        B1["Node B: avg(A,C) = [1.0, 0.5]"]
        C1["Node C: avg(A,B) = [0.5, 0.5]"]
    end
    A0 --> A1
    B0 --> A1
    C0 --> A1
    A0 --> B1
    C0 --> B1
    A0 --> C1
    B0 --> C1
```

### Concetti e applicazioni al ML

| Concetto | Applicazione al ML |
|---------|---------------|
| Matrice di adiacenza | Rappresentazione di input delle GNN |
| Laplaciano del grafo | Spectral clustering, rilevamento di comunità |
| BFS/DFS | Visita di knowledge graph, ricerca di cammini |
| Distribuzione dei gradi | Importanza dei nodi, feature engineering |
| Message passing | Layer GNN (GCN, GAT, GraphSAGE) |
| Autovalori di L | Rilevamento di comunità, partizionamento di grafi |
| Spectral clustering | Raggruppamento non supervisionato di nodi |
| PageRank | Importanza dei nodi, ricerca sul web |

```figure
graph-degree-distribution
```

## Costruiscilo

### Passo 1: la classe Graph da zero

```python
class Graph:
    def __init__(self, n_nodes, directed=False):
        self.n = n_nodes
        self.directed = directed
        self.adj = {i: {} for i in range(n_nodes)}

    def add_edge(self, u, v, weight=1.0):
        self.adj[u][v] = weight
        if not self.directed:
            self.adj[v][u] = weight

    def neighbors(self, node):
        return list(self.adj[node].keys())

    def degree(self, node):
        return len(self.adj[node])

    def weighted_degree(self, node):
        return sum(self.adj[node].values())

    def adjacency_matrix(self):
        import numpy as np
        A = np.zeros((self.n, self.n))
        for u in range(self.n):
            for v, w in self.adj[u].items():
                A[u][v] = w
        return A

    def degree_matrix(self):
        import numpy as np
        D = np.zeros((self.n, self.n))
        for i in range(self.n):
            D[i][i] = self.weighted_degree(i)
        return D

    def laplacian(self):
        return self.degree_matrix() - self.adjacency_matrix()
```

La lista di adiacenza (`self.adj`) memorizza i vicini in modo efficiente. La conversione in matrice di adiacenza usa numpy, perché tutte le operazioni spettrali ne hanno bisogno.

### Passo 2: BFS e DFS

```python
from collections import deque

def bfs(graph, start):
    visited = set()
    order = []
    distances = {}
    queue = deque([(start, 0)])
    visited.add(start)
    while queue:
        node, dist = queue.popleft()
        order.append(node)
        distances[node] = dist
        for neighbor in graph.neighbors(node):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, dist + 1))
    return order, distances


def dfs(graph, start):
    visited = set()
    order = []
    stack = [start]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        for neighbor in reversed(graph.neighbors(node)):
            if neighbor not in visited:
                stack.append(neighbor)
    return order
```

La BFS usa un deque (coda a doppia estremità) per avere `popleft` in $O(1)$. La DFS usa una lista come pila. Entrambe visitano ogni nodo esattamente una volta: tempo $O(V + E)$.

### Passo 3: componenti connesse e autovalori del Laplaciano

```python
def connected_components(graph):
    visited = set()
    components = []
    for node in range(graph.n):
        if node not in visited:
            order, _ = bfs(graph, node)
            visited.update(order)
            components.append(order)
    return components


def laplacian_eigenvalues(graph):
    import numpy as np
    L = graph.laplacian()
    eigenvalues = np.linalg.eigvalsh(L)
    return eigenvalues
```

`eigvalsh` è pensata per le matrici simmetriche: il Laplaciano è sempre simmetrico per i grafi non diretti. Restituisce gli autovalori in ordine crescente. Conta gli zeri per trovare il numero di componenti connesse.

### Passo 4: spectral clustering

```python
def spectral_clustering(graph, k=2):
    import numpy as np
    L = graph.laplacian()
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    features = eigenvectors[:, 1:k+1]

    labels = np.zeros(graph.n, dtype=int)
    for i in range(graph.n):
        if features[i, 0] >= 0:
            labels[i] = 0
        else:
            labels[i] = 1
    return labels
```

Per $k=2$, il segno del vettore di Fiedler divide il grafo in due cluster. Per $k>2$, eseguiresti il $k$-means sui primi $k$ autovettori (escludendo l'autovettore banale tutto di uno).

### Passo 5: message passing

```python
def message_passing(graph, features, weight_matrix):
    import numpy as np
    A = graph.adjacency_matrix()
    row_sums = A.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    A_norm = A / row_sums
    aggregated = A_norm @ features
    output = aggregated @ weight_matrix
    return output
```

Questo è un round di message passing di una GNN. Le nuove feature di ogni nodo sono la media pesata delle feature dei suoi vicini, trasformata dalla matrice dei pesi. Impila più round per propagare l'informazione più lontano.

## Usalo

Con networkx e numpy, le stesse operazioni diventano una riga:

```python
import networkx as nx
import numpy as np

G = nx.karate_club_graph()

A = nx.adjacency_matrix(G).toarray()
L = nx.laplacian_matrix(G).toarray()

eigenvalues = np.linalg.eigvalsh(L.astype(float))
print(f"Smallest eigenvalues: {eigenvalues[:5]}")
print(f"Connected components: {nx.number_connected_components(G)}")

communities = nx.community.greedy_modularity_communities(G)
print(f"Communities found: {len(communities)}")

pr = nx.pagerank(G)
top_nodes = sorted(pr.items(), key=lambda x: x[1], reverse=True)[:5]
print(f"Top 5 PageRank nodes: {top_nodes}")
```

networkx gestisce grafi di qualsiasi dimensione con backend C ottimizzati. Usalo in produzione. Usa la tua implementazione da zero per capire cosa fa.

### Analisi spettrale con numpy

```python
import numpy as np

A = np.array([
    [0, 1, 1, 0, 0],
    [1, 0, 1, 0, 0],
    [1, 1, 0, 1, 0],
    [0, 0, 1, 0, 1],
    [0, 0, 0, 1, 0]
])

D = np.diag(A.sum(axis=1))
L = D - A

eigenvalues, eigenvectors = np.linalg.eigh(L)
print(f"Eigenvalues: {np.round(eigenvalues, 4)}")
print(f"Fiedler value: {eigenvalues[1]:.4f}")
print(f"Fiedler vector: {np.round(eigenvectors[:, 1], 4)}")

fiedler = eigenvectors[:, 1]
group_a = np.where(fiedler >= 0)[0]
group_b = np.where(fiedler < 0)[0]
print(f"Cluster A: {group_a}")
print(f"Cluster B: {group_b}")
```

Il vettore di Fiedler fa il grosso del lavoro. Le voci positive in un cluster, quelle negative nell'altro. Nessuna ottimizzazione iterativa: basta una sola decomposizione agli autovalori.

## Mettilo in produzione

Questa lezione produce:
- `outputs/skill-graph-analysis.md` -- un riferimento di skill per analizzare dati con struttura a grafo

## Collegamenti

| Concetto | Dove compare |
|---------|------------------|
| Matrice di adiacenza | Input di GCN, GAT, GraphSAGE |
| Laplaciano | Spectral clustering, filtri ChebNet |
| BFS | Visita di knowledge graph, query di cammino minimo |
| Message passing | Ogni layer GNN, neural message passing |
| Spectral gap | Connettività del grafo, tempo di mescolamento delle passeggiate casuali |
| Distribuzione dei gradi | Reti a legge di potenza, feature engineering sui nodi |
| Componenti connesse | Preprocessing, gestione di grafi disconnessi |
| PageRank | Classifica di importanza dei nodi, inizializzazione dell'attenzione |

Le GNN meritano una menzione speciale. L'operazione di convoluzione su grafo nella GCN (Kipf & Welling, 2017) usa la matrice di adiacenza con self-loop aggiunti, $\hat{A} = A + I$:

```math
H^{(l+1)} = \sigma\left(\hat{D}^{-1/2} \hat{A} \hat{D}^{-1/2} H^{(l)} W^{(l)}\right)
```

dove $\hat{A} = A + I$ (adiacenza più self-loop) e $\hat{D}$ è la matrice dei gradi di $\hat{A}$. I self-loop garantiscono che ogni nodo includa le proprie feature durante l'aggregazione. Questo è esattamente message passing con normalizzazione simmetrica. $\hat{D}^{-1/2} \hat{A} \hat{D}^{-1/2}$ è la matrice di adiacenza normalizzata. Il Laplaciano compare perché questa normalizzazione è legata a $L_{\text{sym}} = I - D^{-1/2} A D^{-1/2}$. Capire il Laplaciano significa capire perché le GCN funzionano.

## Esercizi

1. **Implementa PageRank da zero.** Parti da punteggi uniformi. A ogni passo: score(v) = (1-d)/n + d * sum(score(u)/out_degree(u)) per tutti gli u che puntano a v. Usa d=0.85. Itera fino alla convergenza (variazione < 1e-6). Prova su un piccolo grafo del web.

2. **Trova le comunità con lo spectral clustering.** Crea un grafo con due cluster chiaramente separati (per esempio due clique collegate da un solo arco). Esegui lo spectral clustering e verifica che trovi la divisione giusta. Cosa succede quando aggiungi più archi tra i cluster?

3. **Implementa l'algoritmo di Dijkstra** per i cammini minimi nei grafi pesati. Confronta i risultati con la BFS sullo stesso grafo con pesi uniformi.

4. **Costruisci una rete di message passing a 2 layer.** Applica il message passing due volte con matrici di pesi diverse. Mostra che dopo 2 round ogni nodo ha informazioni sul suo vicinato a 2 salti.

5. **Analizza un grafo del mondo reale.** Usa il grafo Karate Club (34 nodi, 78 archi). Calcola la distribuzione dei gradi, gli autovalori del Laplaciano e lo spectral clustering. Confronta il risultato dello spectral clustering con la divisione reale nota.

### Suggerimenti

**Esercizio 1.** Usa la formula dell'esercizio. Un nodo senza archi uscenti deve distribuire il suo punteggio in parti uguali a tutti i nodi, altrimenti il totale scende sotto 1. Controlla che i punteggi sommino a 1 dopo ogni passo e confronta il risultato con `pagerank(graph)`.

**Esercizio 2.** Costruisci due clique con `add_edge`, collegale con un solo arco e chiama `spectral_clustering(graph, k=2)`. Controlla che ogni clique riceva un'etichetta. Mentre aggiungi archi tra i cluster, stampa il secondo autovalore più piccolo di `laplacian()`, che cresce man mano che i due gruppi si uniscono.

**Esercizio 3.** Tieni una coda di priorità con `heapq` ed espandi sempre il nodo con la distanza nota più piccola. Imposta ogni peso a 1 e controlla che ogni distanza di Dijkstra sia uguale al livello BFS di quel nodo ottenuto da `bfs(graph, start)`.

**Esercizio 4.** Usa la matrice identità come `features`, così che ogni colonna marchi un nodo, e applica `message_passing` due volte. Le voci non nulle nella riga del nodo $v$ mostrano quali nodi hanno raggiunto $v$. Confronta quell'insieme con i nodi a distanza al massimo 2 ottenuti da una ricerca in ampiezza.

**Esercizio 5.** `networkx.karate_club_graph()` fornisce l'elenco degli archi e la divisione reale nell'attributo di nodo `club`. Copia gli archi in un `Graph` e controlla che abbia 34 nodi e 78 archi. Confronta le etichette di `spectral_clustering` con i valori di `club`, ammettendo che i due nomi di etichetta possano essere scambiati.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Grafo | "Nodi e archi" | Una struttura matematica $G=(V,E)$ che codifica relazioni a coppie |
| Matrice di adiacenza | "La tabella delle connessioni" | Una matrice $n \times n$ in cui $A[i][j] = 1$ se i nodi $i$ e $j$ sono collegati |
| Grado | "Quanto è connesso un nodo" | Il numero di archi che toccano un nodo |
| Laplaciano | "D meno A" | $L = D - A$, la matrice i cui autovalori rivelano la struttura del grafo |
| Valore di Fiedler | "La connettività algebrica" | Il più piccolo autovalore non nullo di $L$, che misura quanto è ben connesso il grafo |
| BFS | "Ricerca livello per livello" | Visita che esamina tutti i vicini prima di andare più a fondo, trova i cammini minimi |
| DFS | "Prima in profondità" | Visita che segue un cammino fino in fondo prima di tornare indietro |
| Message passing | "I nodi parlano con i vicini" | Ogni nodo aggrega informazioni dai suoi vicini, il cuore delle GNN |
| Spectral clustering | "Cluster tramite autovettori" | Partizionare un grafo usando gli autovettori del suo Laplaciano |
| Componente connessa | "Un pezzo separato" | Un sottografo massimale in cui ogni nodo può raggiungere ogni altro nodo |

## Letture consigliate

- **Kipf & Welling (2017)** -- "Semi-Supervised Classification with Graph Convolutional Networks." Il paper che ha lanciato le GNN moderne. Mostra che le convoluzioni spettrali su grafo si semplificano in message passing.
- **Spielman (2012)** -- "Spectral Graph Theory" lecture notes. L'introduzione di riferimento a Laplaciani, spectral gap e partizionamento di grafi.
- **Hamilton (2020)** -- "Graph Representation Learning." Libro che copre le GNN dai fondamenti alle applicazioni.
- **Bronstein et al. (2021)** -- "Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges." Il paper del framework unificante.
- **Veličković et al. (2018)** -- "Graph Attention Networks." Estende il message passing con meccanismi di attenzione.
