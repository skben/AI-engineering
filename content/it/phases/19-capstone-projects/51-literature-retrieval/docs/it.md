# Recupero della letteratura

> Un'ipotesi costa poco. Sapere se qualcuno l'ha già dimostrata è la parte costosa. Costruisci il livello di retrieval che risponde a quella domanda prima che il runner avvii una sandbox.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 19 Track A lessons 20-29
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Modellare un piccolo record di paper con i campi che il ciclo leggerà a valle.
- Costruire un indice BM25 sugli abstract usando solo strutture dati della stdlib.
- Percorrere un grafo di citazioni per far emergere i paper che la ricerca lessicale ha mancato.
- Deduplicare i risultati tra la passata lessicale e quella sul grafo tramite un id di paper stabile.
- Avvolgere due API esterne finte dietro un unico client, così il punto di chiamata a monte resta lo stesso quando arriveranno gli endpoint reali.

## Perché due passate di retrieval

Una ricerca per parole chiave sugli abstract restituisce i paper che condividono vocabolario con la query. Questo copre la maggior parte della superficie. Ma manca due casi. Il primo è quando il paper fondativo usa un vocabolario diverso; per esempio, una query su "sparse attention" non trova un paper intitolato "block selection in transformer routing." Il secondo è quando il paper rilevante è un seguito che cita un'ancora nota; è più efficiente trovare l'ancora e procedere in avanti che passare per forza bruta l'intero insieme di abstract.

La lezione costruisce entrambe le passate. BM25 sugli abstract cattura i risultati lessicali. Un attraversamento del grafo di citazioni espande un insieme seme in avanti e all'indietro di uno o due salti. L'unione viene deduplicata per id di paper e ordinata con un piccolo punteggio combinato.

## La forma di Paper

```text
Paper
  id          : str           (stable identifier, "p001" for the mock corpus)
  title       : str
  abstract    : str
  year        : int
  authors     : list[str]
  references  : list[str]     (paper ids this paper cites)
  citations   : list[str]     (paper ids that cite this paper)
  source      : str           (which mock api supplied it, "arxiv" or "s2")
```

I campi references e citations formano il grafo di citazioni orientato. Le due API finte restituiscono campi che si sovrappongono ma non coincidono, quindi il loader del corpus li unisce su `id`.

```figure
cg-citation-hops
```

## Architettura

```mermaid
flowchart TD
    Q[query string] --> A[arxiv mock client]
    Q --> S[semantic scholar mock client]
    A --> L[load corpus]
    S --> L
    L --> B[bm25 index]
    L --> G[citation graph]
    Q --> B
    B --> R1[lexical hits]
    R1 --> H[expand hops 1 to 2]
    G --> H
    H --> R2[graph hits]
    R1 --> M[merge and dedup]
    R2 --> M
    M --> O[ranked paper list]
```

Il client di retrieval possiede entrambe le passate e l'unione. Il chiamante gli passa una query e ottiene una lista ordinata in cui ogni voce porta, per ciascun paper, i campi di punteggio (`bm25_score`, `graph_distance`, `recency_score`, `final_score`) che spiegano l'ordinamento.

## BM25 da zero

L'implementazione è l'Okapi BM25 standard con parametri di default `k1=1.5`, `b=0.75`. L'indice è composto da due dizionari: `term -> doc_frequency` e `term -> list of (doc_id, term_count)`. La lunghezza del documento è il numero di token dell'abstract. La lunghezza media dei documenti viene calcolata una sola volta alla costruzione dell'indice. Valutare una query significa sommare, sui termini della query, `idf * tf_norm`, dove `tf_norm` è la frequenza del termine normalizzata per lunghezza secondo BM25 standard.

Il tokenizer fa `lower` e poi divide sui caratteri non alfanumerici. Non c'è stemming. Un sistema di produzione userebbe un piccolo stemmer. L'interfaccia resta la stessa.

```math
\begin{aligned}
\text{idf}(t) &= \log\!\left(\frac{N - \text{df} + 0.5}{\text{df} + 0.5} + 1.0\right) \\
\text{tf\_norm}(t) &= \frac{f \cdot (k_1 + 1)}{f + k_1 \cdot \left(1 - b + b \cdot \text{dl} / \text{avgdl}\right)} \\
\text{score}(d, q) &= \sum_{t \in q} \text{idf}(t) \cdot \text{tf\_norm}(t)
\end{aligned}
```

## Attraversamento del grafo di citazioni

Il grafo viene costruito una sola volta dal corpus. Gli archi in avanti vanno da un paper alle sue references. Gli archi all'indietro vanno da un paper alle sue citations. L'attraversamento è una ricerca in ampiezza che parte dai migliori risultati BM25, limitata a due salti.

Due salti sono un tetto deliberato. Un salto è troppo poco profondo; spesso l'agent vuole l'antenato o il discendente immediato. Tre salti fanno esplodere la dimensione del risultato su un grafo connesso e tendono a uscire dal tema. La lezione espone il limite di salti come manopola di configurazione, così un ciclo a valle può restringerlo.

## Deduplicazione e ranking

Le due passate restituiscono insiemi che si sovrappongono. L'unione usa come chiave l'id del paper. Per ogni paper il punteggio finale è una miscela pesata.

```text
final_score = w_bm25 * bm25_score_norm
            + w_graph * graph_score
            + w_recency * recency_score
```

`bm25_score_norm` è il punteggio BM25 diviso per il massimo punteggio BM25 nell'insieme unito (così il campo vive tra zero e uno). `graph_score` vale uno per i risultati lessicali diretti, poi `0.6` per un salto, `0.3` per due salti, zero altrimenti. `recency_score` è una rampa lineare da zero all'anno minimo del corpus a uno all'anno massimo.

I pesi di default sono `0.5`, `0.3`, `0.2`. I pesi sono configurazione; un argomento ormai stagnante può ridurre la recency, mentre uno che si muove in fretta può aumentarla.

## Corpus finto

Il corpus è composto da cento paper, generati da `build_corpus()`. Ogni paper ha un titolo e un abstract scritti a mano su uno di cinque argomenti: sparsità dell'attenzione, retrieval augmentation, adapter a basso rango, distillazione di dataset e harness di valutazione. References e citations sono collegate in modo che ogni argomento formi un sottografo connesso con pochi archi tra argomenti diversi.

I due client API finti (`ArxivMockClient`, `SemanticScholarMockClient`) leggono dallo stesso corpus ma espongono campi diversi. Arxiv restituisce titolo, abstract, anno, autori. Semantic Scholar aggiunge references e citations. Il client di retrieval unisce su id; la gestione dei disaccordi tra i campi dei due client è rinviata a una lezione successiva.

## Cosa leggono le lezioni 52 e 53

Il runner della lezione cinquantadue legge `paper.id`, `paper.title` e le prime tre frasi dell'abstract come contesto per l'esperimento. Il valutatore della lezione cinquantatré legge `paper.year` e `paper.references` per attribuire una baseline a un paper specifico.

Il client di retrieval restituisce un `RetrievalResult` con sia la lista ordinata sia le metriche per query: numero di risultati, punteggio medio, punteggio massimo, tempo totale. Il runner le registra, così un passaggio di osservabilità a valle può tracciare la qualità nel tempo.

## Come leggere il codice

`code/main.py` definisce `Paper`, `ArxivMockClient`, `SemanticScholarMockClient`, `BM25Index`, `CitationGraph`, `RetrievalClient` e una demo deterministica. I client finti e il corpus stanno nello stesso file, così la lezione resta portabile. L'implementazione di BM25 è una classe di sessanta righe. L'attraversamento del grafo è un metodo.

`code/tests/test_retrieval.py` copre il percorso lessicale, il percorso sul grafo, l'unione, la deduplicazione e la query vuota.

## Dove si colloca

La lezione cinquanta produce un'ipotesi. La lezione cinquantuno cerca nella letteratura per vedere se quell'ipotesi è già stata risolta. La lezione cinquantadue esegue l'esperimento se non lo è. La lezione cinquantatré legge sia il risultato del retrieval sia le metriche dell'esperimento per scrivere il verdetto. Il client di retrieval è la più economica delle quattro fasi e gira per prima nell'orchestratore.
