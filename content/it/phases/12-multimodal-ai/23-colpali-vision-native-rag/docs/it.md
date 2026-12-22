# ColPali e RAG vision-native su documenti

> Il RAG tradizionale analizza i PDF in testo, lo divide in chunk, calcola gli embedding dei chunk e salva i vettori. Ogni passo perde segnale: l'OCR scarta i dati dei grafici, il chunking spezza le righe delle tabelle, gli embedding di testo ignorano le figure. ColPali (Faysse et al., luglio 2024) ha posto la domanda più semplice: perché estrarre il testo? Calcola l'embedding dell'immagine della pagina direttamente con PaliGemma, usa la late interaction in stile ColBERT per il recupero e conserva tutto il segnale di layout, figure, font e formattazione che il documento porta con sé. Benchmark pubblicati: un'accuratezza end-to-end migliore del 20-40% rispetto al RAG su testo per i documenti ricchi di elementi visivi. ColQwen2, ColSmol e VisRAG hanno esteso il pattern. Questa lezione legge la tesi del RAG vision-native e costruisce un piccolo indexer in stile ColPali.

**Type:** Build
**Languages:** Python (stdlib, multi-vector indexer + MaxSim scorer), TypeScript
**Prerequisites:** Phase 11 (LLM Engineering — RAG basics), Phase 12 · 05 (LLaVA)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Spiegare la differenza tra il recupero con bi-encoder (un vettore per documento) e il recupero con late interaction (molti vettori per documento).
- Descrivere l'operazione MaxSim di ColBERT e come ColPali la generalizza dai token di testo alle patch di immagine.
- Costruire un piccolo indexer in stile ColPali: pagina → embedding delle patch → MaxSim sugli embedding dei termini della query → top-k pagine.
- Confrontare ColPali + generatore Qwen2.5-VL contro text-RAG + GPT-4 in un caso d'uso su fatture / bilanci.

## Il problema

Il text-RAG sui PDF butta via la maggior parte del documento. La crescita dei ricavi del terzo trimestre di un bilancio di solito sta in un grafico; i riscontri di un referto medico stanno in immagini annotate; il blocco firma di un contratto legale è un fatto di layout, non di testo.

La pipeline del text-RAG:

1. PDF → testo tramite OCR / pdftotext.
2. Testo → chunk di 300-500 token.
3. Chunk → embedding con bi-encoder (un vettore).
4. Query dell'utente → embedding → similarità coseno → top-k chunk.
5. Chunk + query → LLM.

Cinque passi con perdita. I grafici non vengono catturati. Le tabelle si spezzano tra i chunk. Il layout a più colonne si appiattisce. Le annotazioni delle figure spariscono.

La soluzione di ColPali: salta l'OCR, calcola l'embedding direttamente dell'immagine della pagina. Usa la late interaction in stile ColBERT per il recupero, così il modello può guardare patch a grana fine al momento della query.

## Il concetto

### ColBERT (2020)

ColBERT (Khattab & Zaharia, arXiv:2004.12832) è un metodo di recupero di testo. Invece di un vettore per documento, produce un vettore per token. Al momento della query:

- I token della query ottengono i propri embedding ($N_q$ vettori).
- I token del documento ottengono embedding ($N_d$ vettori, di solito in cache).
- Score = somma, sui token della query, del massimo, sui token del documento, della similarità coseno: $\sum_i \max_j \cos(q_i, d_j)$.

Questa è l'operazione MaxSim. Ogni token della query "sceglie" il token del documento che gli corrisponde meglio. Lo score finale è la somma.

Pro: recall elevato, gestisce la semantica a livello di termine. Contro: $N_d$ vettori per documento, storage costoso.

### ColPali

ColPali (Faysse et al., arXiv:2407.01449) applica il pattern di ColBERT alle immagini.

- Ogni pagina viene codificata da PaliGemma (ViT + linguaggio) in embedding di patch: $N_p$ vettori per pagina.
- Ogni query dell'utente (testo) viene codificata in embedding di token della query: $N_q$ vettori.
- Score = $\sum_i \max_j \cos(q_i, p_j)$, cioè MaxSim tra i token di testo della query e le patch di immagine della pagina.
- Si recuperano le top-k pagine per score totale.

Al momento dell'ingestione dei documenti: si calcola l'embedding di ogni pagina con PaliGemma e si salvano tutti gli embedding delle patch. Al momento della query: si calcolano gli embedding dei token della query, si calcola MaxSim contro tutti gli embedding di pagina salvati e si restituiscono le top-k pagine.

Pro: end-to-end batte il text-RAG del 20-40% sui documenti ricchi di elementi visivi. Ogni vettore di patch cattura layout e contenuto locali.

Contro: $N_p$ patch × float da 4 byte × vettori a $D$ dimensioni per pagina = lo storage cresce in fretta. Si mitiga con la quantizzazione PQ / OPQ.

### ColQwen2 e ColSmol

ColQwen2 (illuin-tech, 2024-2025) sostituisce PaliGemma con Qwen2-VL. Encoder di base migliore, recupero migliore.

ColSmol è la variante su scala ridotta per uso locale / edge. Un retriever ColSmol da ~1B parametri gira su una GPU consumer.

### VisRAG

VisRAG (Yu et al., arXiv:2410.10594) è una variante diversa: invece di MaxSim sulle patch, aggrega ogni pagina in un singolo vettore con un VLM e poi recupera con un bi-encoder. Indicizzazione più veloce + storage più piccolo, recall più debole.

Il compromesso qualità-costo: ColPali per la qualità, VisRAG per la scala.

### M3DocRAG

M3DocRAG (Cho et al., arXiv:2411.04952) estende il recupero multimodale al ragionamento multi-pagina e multi-documento. Recupera pagine da più documenti e compone un contesto multi-pagina per il VLM.

### ViDoRe: il benchmark

Il benchmark che accompagna ColPali. Visual Document Retrieval Evaluation. I compiti includono bilanci, articoli scientifici, documenti amministrativi, cartelle cliniche, manuali. Metrica: nDCG@5.

ColPali-v1 ottiene ~80% di nDCG@5 su ViDoRe; il text-RAG sugli stessi documenti ottiene ~50-60%.

### La pipeline RAG end-to-end

Per un RAG vision-native:

1. Ingestione: PDF → immagini di pagina → codifica con PaliGemma → salvataggio di tutti gli embedding delle patch.
2. Query: testo dell'utente → embedding dei token della query → MaxSim contro tutte le pagine indicizzate → top-k pagine.
3. Generazione: immagini delle top-k pagine + query → VLM (Qwen2.5-VL o Claude) → risposta.

Nessun OCR da nessuna parte. Figure, grafici, font e layout confluiscono tutti nella risposta.

### Calcolo dello storage

Un bilancio di 50 pagine con 729 patch per pagina ed embedding a 128 dimensioni:

- ColPali: 50 * 729 * 128 * 4 byte = ~18 MB grezzi, ~2.3 MB dopo PQ 8x.
- Text-RAG: 50 chunk * 768 dim * 4 byte = ~150 kB.

ColPali richiede ~120x più storage per documento in forma grezza. Su larga scala, OPQ / PQ 8x lo porta a ~15x, di solito tollerabile.

### Quando il text-RAG vince ancora

- Documenti di solo testo senza segnale di layout (articoli wiki, log di chat). Il text-RAG è più semplice e costa meno storage.
- Archivi da multi-milioni di pagine, dove lo storage domina il costo.
- Requisiti regolamentari stringenti che richiedono testo OCR estraibile insieme al recupero.

Per tutto il resto nel 2026 (bilanci, articoli scientifici, contratti legali, cartelle cliniche, documentazione UX) vince il RAG vision-native.

```figure
mm-maxsim
```

## Usalo

`code/main.py`:

- Patch encoder giocattolo: mappa una "pagina" (piccola griglia di vettori di feature) in un array di embedding di patch.
- Scorer MaxSim: calcola lo score in stile ColBERT tra un insieme di embedding di token della query e un insieme di patch di pagina.
- Indicizza 5 pagine giocattolo, esegue 3 query, restituisce i top-k con gli score.

## Mettilo in produzione

Questa lezione produce `outputs/skill-vision-rag-designer.md`. Dato un progetto di RAG su documenti, sceglie tra ColPali / ColQwen2 / VisRAG / text-RAG e dimensiona lo storage.

## Esercizi

1. Un bilancio annuale di 200 pagine con 729 patch per pagina, embedding a 128 dim, float da 4 byte. Calcola lo storage grezzo e quello compresso con PQ (8x).

2. MaxSim è $\sum_i \max_j \cos(q_i, p_j)$. Cosa cattura questa somma che una semplice media delle similarità non cattura?

3. ColPali indicizza le pagine come insiemi di patch. Cosa cambia se invece indicizziamo a livello di parola (come fa ColBERT)? Quali compromessi?

4. Progetta la pipeline end-to-end per un corpus di 1M di pagine con un budget di latenza di 500ms per query. Scegli ColQwen2 / VisRAG e motiva la scelta.

5. Leggi M3DocRAG (arXiv:2411.04952). Descrivi il pattern di attenzione multi-pagina e in cosa differisce dal recupero ColPali a pagina singola.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Late interaction | "Stile ColBERT" | Recupero con embedding per token o per patch + MaxSim, non un singolo vettore per documento |
| MaxSim | "Max sulle patch" | Per ogni token della query, scegli il token del documento con la similarità più alta; somma sulla query |
| Bi-encoder | "Vettore singolo" | Un vettore per documento; più veloce ma perde granularità |
| Multi-vector | "Molti vettori per documento" | Salva $N_p$ vettori per documento / pagina; il costo di storage cresce ma il recall migliora |
| Embedding di patch | "Feature di pagina" | Un vettore per patch di immagine da un encoder VLM, in cache per pagina |
| ViDoRe | "Benchmark per documenti visivi" | La suite di benchmark di ColPali per il recupero di documenti visivi |
| Quantizzazione PQ | "Product quantization" | Compressione che mantiene la similarità dei vettori riducendo lo storage di ~8x |

## Letture consigliate

- [Faysse et al. — ColPali (arXiv:2407.01449)](https://arxiv.org/abs/2407.01449)
- [Khattab & Zaharia — ColBERT (arXiv:2004.12832)](https://arxiv.org/abs/2004.12832)
- [Yu et al. — VisRAG (arXiv:2410.10594)](https://arxiv.org/abs/2410.10594)
- [Cho et al. — M3DocRAG (arXiv:2411.04952)](https://arxiv.org/abs/2411.04952)
- [illuin-tech/colpali GitHub](https://github.com/illuin-tech/colpali)
