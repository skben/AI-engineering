# Hybrid Retrieval con BM25 ed embedding densi

> Il retrieval lessicale e quello semantico falliscono su distribuzioni di query opposte. L'hybrid retrieval con reciprocal rank fusion non interpola, vota - e il voto vince su ogni classe di query.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 11 lessons 04 (embeddings), 06 (RAG); Phase 19 Track B foundations (lessons 20-29); Phase 19 lesson 64 (chunking strategies)
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Implementare BM25 da zero a partire dalla formulazione di Robertson e Sparck Jones, con pesi per campo, normalizzazione della lunghezza del documento e k1 e b regolabili.
- Costruire un retriever denso sopra un embedding mock deterministico, così il ciclo gira offline.
- Implementare la reciprocal rank fusion esattamente come l'hanno pubblicata Cormack, Clarke e Buettcher nel 2009, e spiegare perché batte l'interpolazione pesata degli score.
- Regolare la costante k di RRF e i pesi per modalità, e leggere i compromessi su un piccolo corpus di prova.

## Il problema

La ricerca lessicale vince quando la query contiene un identificatore letterale presente nel corpus così com'è. Una query per `AbortMultipartOnFail` restituisce la funzione Go giusta con BM25 in pochi microsecondi. La stessa query, trasformata in embedding, finisce al confine di tre cluster di similarità e un retriever denso mette al primo posto il file sbagliato.

La ricerca densa vince quando la query è una parafrasi lontana dai token letterali del corpus. Chi chiede "how do we handle cancelled uploads" non ha mai scritto la parola abort o multipart. BM25 restituisce il chunk di documentazione su "uploading large files", perché quella pagina contiene la parola uploads. Il retrieval denso trova la funzione abort, il cui riassunto parla di annullamento.

La scelta tra i due non è statica. La variabile è la distribuzione delle query. Un sistema RAG in produzione gestisce entrambe le classi dallo stesso endpoint, quindi il retrieval deve gestirle insieme. Questo è l'hybrid retrieval. Il passaggio di unione è la parte che deve essere giusta.

## Il concetto

```mermaid
flowchart LR
  Query[Query] --> BM25[BM25 Index]
  Query --> Dense[Dense Index]
  BM25 --> RanksA[Ranked List A]
  Dense --> RanksB[Ranked List B]
  RanksA --> RRF[Reciprocal Rank Fusion]
  RanksB --> RRF
  RRF --> Top[Top-k Chunks]
```

### BM25 in un paragrafo

BM25 calcola lo score di una coppia query-documento sommando, sui termini della query, un fattore di inverse document frequency moltiplicato per un fattore di term frequency a saturazione, che include una correzione di normalizzazione della lunghezza. Ci sono due manopole. `k1` controlla la saturazione della term frequency; il valore predefinito 1.5 è la raccomandazione pubblicata e non dovresti spostarlo senza un benchmark. `b` controlla quanto conta la lunghezza del documento; il valore predefinito 0.75 dice che i documenti più lunghi vengono penalizzati, ma non in modo lineare.

La formula dell'IDF usa la definizione smussata di Robertson e Sparck Jones, cioè `log((N - df + 0.5) / (df + 0.5) + 1)`. Il più uno dentro il logaritmo mantiene l'IDF positivo quando un termine compare in più della metà del corpus. Conta per le stopword, che compaiono nella maggior parte dei documenti, e nei corpus piccoli, dove un solo termine comune può superare la soglia della metà.

Il peso per campo ti permette di dire a BM25 che una corrispondenza sul nome del simbolo vale più di una corrispondenza nel corpo. Si implementa come moltiplicatore sui conteggi dei termini durante l'indicizzazione, non al momento del calcolo dello score. Così la matematica resta identica e non serve uno score separato per ogni campo.

### Retrieval denso in un paragrafo

Trasforma ogni chunk in un vettore di dimensione fissa con un modello di embedding. Al momento della query, calcola l'embedding della query, ordina ogni chunk per similarità coseno e restituisci i primi k. La qualità la decide il modello. L'algoritmo di retrieval in sé è fatto di due righe: prodotto scalare e ordinamento.

Questa lezione usa un embedding deterministico basato su hash, così puoi leggere la matematica della fusione senza chiamate di rete. L'hash somma scostamenti legati ai token in un vettore a 96 dimensioni e lo normalizza. I ranking coseno sono deterministici tra un'esecuzione e l'altra, ed è ciò che richiede la suite di test.

### Reciprocal rank fusion, la formula pubblicata

Due liste ordinate. Per ogni candidato che compare in una delle due, somma i suoi contributi di rango reciproco. L'articolo del 2009 usava `1 / (k + rank)` con k uguale a 60 come valore predefinito. Ordina per punteggio totale. Questo è l'intero algoritmo.

La costante pubblicata k = 60 non è arbitraria. Con k = 60 il contributo del rango 1 è 1 / 61 e quello del rango 10 è 1 / 70. Il contributo decade lentamente, quindi anche i candidati più in basso votano. Un k più piccolo fa dominare i primi risultati. Un k più grande appiattisce la curva dei contributi.

Nella nostra implementazione ci sono due manopole. La costante `k`. E una coppia di pesi per modalità, per dare più forza a BM25 o al denso quando hai prove che uno dei due funziona meglio sul tuo corpus. Moltiplicare il contributo di rango per il peso è l'implementazione più semplice e fondata: conserva la forma del decadimento e resta indipendente dalla scala.

### Perché la fusione batte l'interpolazione pesata degli score

Gli score BM25 sono illimitati e dipendono dal corpus. Le similarità coseno sono limitate tra -1 e 1. Una combinazione lineare `alpha * bm25 + (1 - alpha) * cosine` richiede di regolare alpha per ogni corpus e si rompe a ogni reindicizzazione. La fusione basata sul rango no. Due ranghi sono confrontabili tra modalità diverse. Il baseline RRF pubblicato batte l'interpolazione degli score in ogni track TREC pubblico dal 2010.

È lo stesso argomento che senti su RankFusion contro RRF nella documentazione di Vespa e Weaviate. Sono arrivati alla stessa conclusione: resta sui ranghi, a meno di prove molto forti a favore dell'interpolazione degli score.

```figure
rrf-fusion
```

## Costruiscilo

`code/main.py` implementa:

- `tokenize(text)` - un tokenizer veloce basato su regex.
- `BM25Index` - con pesi per campo, con `add` e `search` e k1, b regolabili.
- `mock_embed`, `DenseIndex` - lo stesso embedding deterministico della lezione 64, così i chunk sono confrontabili.
- `rrf(rankings, k, weights)` - la fusione pubblicata, con pesi multi-modalità.
- `HybridRetriever` - combina BM25 e denso.
- Un `main()` dimostrativo che carica un piccolo corpus di prova, esegue tre query che mettono alla prova punti di forza e di debolezza di ciascun retriever, e stampa i ranking prodotti da ogni modalità più la lista fusa.

Eseguilo:

```bash
python3 code/main.py
npx tsx code/main.ts
```

Leggi l'output della demo affiancando i risultati. La query con identificatore letterale arriva al rango 1 di BM25, al rango 4 del denso, al rango 1 di RRF. La query parafrasata arriva al rango 6 di BM25, al rango 1 del denso, al rango 1 di RRF. La query ambigua arriva al rango 3 di BM25, al rango 3 del denso, al rango 1 di RRF. La fusione non è uno spareggio: è il sistema che vince su ogni classe di query.

## Regolare le manopole

| Manopola | Predefinito | Alzala quando | Abbassala quando |
|------|---------|----------------|------------------|
| BM25 k1 | 1.5 | I termini si ripetono nei documenti e vuoi che la frequenza conti di più | I documenti sono brevi e la ripetizione dei termini è rumore |
| BM25 b | 0.75 | I documenti lunghi dicono davvero meno per parola | La lunghezza del documento non è correlata all'argomento |
| RRF k | 60 | I candidati più in basso devono continuare a votare | Il primo posto deve dominare |
| Peso BM25 | 1.0 | Il tuo corpus contiene identificatori letterali e le query li cercano | Le query sono parafrasi degli utenti |
| Peso denso | 1.0 | Le query sono parafrasate | Le query sono letterali |

Regola i valori rieseguendo l'harness di valutazione della lezione 68 sul tuo set di query di controllo, non a intuito.

## Modalità di fallimento che la demo nasconde

**Token fuori vocabolario.** L'IDF di BM25 si calcola dal corpus, quindi i termini presenti solo nella query contribuiscono zero. Gli embedding densi inventano un vettore per lo stesso termine. Sugli identificatori fuori corpus la modalità densa restituisce vicini plausibili ma sbagliati. La fusione assorbe il problema perché BM25 non restituisce nulla e il contributo di rango sparisce, ma solo se deduplichi per documento, non per chunk.

**Dominio dei token vuoti.** BM25 sulla parola "the" produce un ranking uniforme sul corpus. Filtra i token vuoti nell'indicizzatore, oppure accetta che i termini con IDF alto dominino in modo naturale.

**Contenuto identico tra le modalità.** Se il corpus è così piccolo che il primo risultato di BM25 è anche il primo del denso, RRF ti dà lo stesso primo risultato con gli stessi vicini. È il comportamento corretto, non un fallimento, ma rende la fusione invisibile. Aggiungi alla tua valutazione una coppia di query avversarie per verificare che la fusione funzioni davvero.

## Usalo

Pattern di produzione:

- Indicizza BM25 in processo; il collo di bottiglia è il dizionario delle term frequency, non i vettori.
- Indicizza i vettori densi in uno store separato (in questa lezione usiamo una lista piatta; in produzione useresti HNSW).
- Esegui le due query in parallelo; la fusione è un'unione a tempo costante sull'insieme dei candidati.
- Conserva la modalità di ogni risultato recuperato, così un reranker a valle può vedere quale modalità lo ha votato.

## Mettilo in produzione

La lezione 66 prende il top-k fuso di questa lezione e lo riordina con un cross-encoder. La lezione 68 valuta l'intera pipeline con precision, recall, MRR e nDCG. L'hybrid retriever di questa lezione è il primo stadio del sistema end-to-end della lezione 69.

## Esercizi

1. Sostituisci `mock_embed` con un modello reale del tuo provider. Riesegui la demo e descrivi come cambia il ranking solo denso sulla query parafrasata.
2. Aggiungi una terza modalità: riassunti dei chunk indicizzati separatamente e fusi come terza lista ordinata. Misura il guadagno.
3. Fai variare k di RRF tra 10, 30, 60, 100, 200. Traccia la curva recall@k della lezione 68. Indica il valore di k in cui la curva raggiunge il picco sul tuo corpus.
4. Implementa BM25F come si deve (normalizzazione della lunghezza per campo invece del trucco del moltiplicatore) e confronta su un corpus in cui le corrispondenze sui simboli contano di più.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| BM25 | "Ricerca lessicale" | Ranking probabilistico con idf x tf a saturazione x normalizzazione della lunghezza |
| RRF | "Rank fusion" | Somma di 1 / (k + rank) sulle liste ordinate; k = 60 di default |
| k1 | "Saturazione del TF" | Controlla quanto in fretta un termine ripetuto smette di aggiungere score |
| b | "Penalità di lunghezza" | 0 ignora la lunghezza del documento, 1 applica la normalizzazione completa |
| Peso per campo | "Boost dei simboli" | Ripete i token durante l'indicizzazione per dare più peso alle corrispondenze in quel campo |
| Fusione basata sui ranghi o sugli score | "Perché RRF batte la lineare" | I ranghi sono confrontabili tra modalità; gli score no |

## Letture consigliate

- Cormack, Clarke, Buettcher, "Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods", SIGIR 2009
- Robertson, Walker, Beaulieu, Gatford, Payne, "Okapi at TREC-3" (the original BM25 paper)
- [Vespa: Hybrid Retrieval with BM25 and Embeddings](https://docs.vespa.ai/en/tutorials/hybrid-search.html)
- [Weaviate: Hybrid Search](https://weaviate.io/developers/weaviate/search/hybrid)
- Phase 11 lesson 06 - RAG fundamentals
- Phase 19 lesson 64 - chunkers whose output is indexed here
- Phase 19 lesson 66 - cross-encoder reranker that consumes the fused top-k
