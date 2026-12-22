# Multimodal Evaluation

> L'addestramento è metà del ciclo. L'altra metà è la misurazione. Questa lezione costruisce da primitive tre superfici di valutazione: il retrieval immagine-didascalia riportato come R@1, R@5, R@10; il visual question answering riportato come accuratezza exact match; e il captioning di immagini riportato come BLEU-4. Ogni metrica è una funzione sugli output del modello e su una suite di eval sintetica che gira in pochi secondi.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 58-62 (Track E foundations: encoder, transformer, projection, cross-attention fusion, pretraining)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Calcolare il Recall@K da una matrice di similarità tra embedding di immagini e di didascalie.
- Calcolare l'accuratezza VQA exact-match da un modello che mappa coppie (immagine, domanda) in un vocabolario di risposte fisso.
- Calcolare il BLEU-4 da sequenze di token generate e di riferimento senza alcuna libreria esterna.
- Eseguire tutte e tre le valutazioni su una suite sintetica costruita sopra il modello addestrato della lezione 62.

## Il problema

La tentazione è dichiarare finito un modello multimodale quando la loss di addestramento raggiunge un plateau. La loss di addestramento misura l'adattamento sulla distribuzione di addestramento; non misura se il modello sa ordinare coppie in un batch tenuto da parte, rispondere a una domanda o scrivere una didascalia che un umano accetterebbe. Tre superfici di valutazione sono standard:

- **Retrieval (R@1, R@5, R@10).** Costruisci l'embedding congiunto di una didascalia di query; ordina per coseno ogni immagine del pool di eval; riporta se l'immagine corrispondente finisce nei primi 1, 5, 10. La forma simmetrica (immagine-testo) funziona nello stesso modo.
- **Visual question answering (exact match).** Dati (immagine, domanda), il modello produce un token di risposta. L'exact match vale un bit per campione: la risposta predetta era uguale a quella di riferimento? Si fa la media sull'insieme di eval.
- **Captioning (BLEU-4).** Genera una didascalia. Calcola la media geometrica delle precisioni da 1-gram a 4-gram rispetto alle didascalie di riferimento, con una penalità di brevità. La forma standard è multi-reference (un'immagine, più didascalie di riferimento).

Ogni metrica è una funzione sottile. La lezione le costruisce tutte nel codice, così la matematica è concreta e la superficie resta sotto il tuo controllo. Le vere suite di benchmark (MS-COCO, VQA v2, GQA, OK-VQA) si innestano sulle stesse forme di funzione.

## Il concetto

```mermaid
flowchart TB
  Model[trained multimodal model] --> Embed[joint embeddings on eval set]
  Embed --> Sim[similarity matrix]
  Sim --> R1[R at 1]
  Sim --> R5[R at 5]
  Sim --> R10[R at 10]
  Model --> VQA[predict answer token per question]
  VQA --> EM[exact match accuracy]
  Model --> Caps[generated captions]
  Caps --> BLEU[BLEU-4 vs references]
```

### Recall@K da una matrice di similarità

Costruisci la matrice di similarità coseno `(N, N)` tra embedding di immagini e di didascalie. Per ogni riga, ordina le colonne per similarità decrescente. Il Recall@K è la frazione di righe in cui l'indice di colonna diagonale cade entro le prime K posizioni. Il Recall@K simmetrico (didascalia-immagine) si calcola sulla matrice trasposta. Si riportano entrambi i numeri. Per un'eval con N=100, R@1 = 0.6 significa che 60 delle 100 didascalie hanno recuperato la propria immagine corretta come prima corrispondenza.

### VQA exact match

Per ogni (immagine, domanda, risposta), codifica l'immagine, fai l'embedding della domanda, fondi tramite il decoder e leggi il token successivo. L'id del token predetto viene confrontato con l'id di riferimento; è corretto se uguale. Si fa la media sull'insieme di eval. I veri dataset VQA includono più risposte annotate da umani per domanda e usano una formula di soft accuracy (1.0 se almeno 3 su 10 annotatori concordano, scalata sotto); la lezione usa l'exact match a risposta singola per chiarezza.

### BLEU-4

```math
\text{BLEU-4} = \text{BP} \cdot \exp\big(\text{mean}(\log p_1, \log p_2, \log p_3, \log p_4)\big)
```

Dove `p_n` è la precisione modificata degli n-gram (conteggio troncato degli n-gram generati che compaiono in qualsiasi riferimento, diviso per il totale degli n-gram generati), e `BP` è la penalità di brevità:

```math
\text{BP} = \begin{cases} 1 & \text{if generated length} > \text{reference length} \\ \exp(1 - r/g) & \text{otherwise, where } r \text{ is reference length and } g \text{ is generated} \end{cases}
```

Lo smoothing serve per i campioni piccoli in cui qualche `p_n` è zero. L'implementazione usa il "metodo 1" di Chen e Cherry (aggiungere 1 a numeratore e denominatore per ogni conteggio zero), che è il default più sicuro nei regimi a pochi conteggi.

### Suite di eval sintetica

Una suite di eval da 50 campioni viene costruita in memoria con lo stesso schema di corpus mock della lezione 62, con un seed tenuto da parte. La suite è fatta di tre liste:

- `pairs`: 50 coppie (immagine, caption_ids) per il retrieval.
- `vqa`: 50 triple (immagine, question_ids, answer_id).
- `caps`: 50 voci (immagine, [reference_caption_ids, ...]) con fino a 3 riferimenti per immagine.

La suite è deterministica dal seed e separata dal corpus di addestramento, quindi le metriche sono calcolate su dati mai visti dal modello. Salvare la suite in JSON è lasciato come esercizio (vedi sotto).

| Metrica | Intervallo | Baseline casuale (N=50) |
|--------|-------|------------------------|
| R@1 | da 0 a 1 | 0.02 (1 / N) |
| R@5 | da 0 a 1 | 0.10 |
| R@10 | da 0 a 1 | 0.20 |
| VQA EM | da 0 a 1 | 1 / vocab |
| BLEU-4 | da 0 a 1 | piccola ma non nulla |

Per un addestramento di 50 step su dati sintetici, non ci si aspetta che le metriche siano alte; ci si aspetta che siano sopra la baseline casuale, ed è ciò che la demo verifica.

```figure
ch-recall-window
```

## Costruiscilo

`code/main.py` implementa:

- `recall_at_k(sim_matrix, k)`, che restituisce un float in `[0, 1]` per entrambe le direzioni.
- `vqa_exact_match(predictions, references)`, che restituisce la media dell'uguaglianza `int`.
- `bleu4(generated, references, smoothing=True)`, con supporto multi-reference.
- `build_eval_suite(seed, n_samples, vocab_size, max_len)`, che restituisce tre liste di eval deterministiche.
- `evaluate(model, suite)`, che esegue tutte e tre le metriche e restituisce un `dict` di numeri.
- Una demo che carica un modello multimodale appena inizializzato dalla lezione 62, lo valuta, poi lo addestra per 50 step e lo valuta di nuovo, stampando le metriche prima/dopo.

Eseguila:

```bash
python3 code/main.py
```

Output: la tabella delle metriche prima/dopo mostra il retrieval che migliora da quasi casuale verso il segnale appreso dal modello, il VQA che migliora sopra il caso e il BLEU-4 che migliora (la struttura sintetica basta per un aumento della precisione sui 4-gram).

## Usalo

Ogni metrica si mappa direttamente su un benchmark di produzione:

- **Retrieval.** MS-COCO 5K val e Flickr30K sono problemi R@K sulla stessa matrice di similarità. Lo zero-shot su ImageNet usa anch'esso quella matrice, con un embedding di prompt per classe, ma riporta l'accuratezza di classificazione top-1, che è R@1 sui prompt di classe. Sostituisci l'eval sintetica con i file reali e la firma della funzione non cambia.
- **VQA.** VQA v2, GQA, OK-VQA usano la stessa forma exact-match (con soft-acc invece dell'EM a risposta singola per VQA v2).
- **BLEU-4.** Il captioning di MS-COCO, NoCaps e il captioning di Flickr30K usano tutti BLEU-4 più CIDEr e METEOR. Aggiungere CIDEr è una funzione in più.

Per i benchmark reali, sostituisci `build_eval_suite` con un loader reale e mantieni i corpi delle funzioni. La matematica è indipendente dal benchmark.

## Test

`code/test_main.py` copre:

- recall@k restituisce 1.0 su una perfetta matrice di similarità identità e 0.0 su una capovolta per k < N
- recall@k rispetta il limite superiore `k <= N`
- bleu4 restituisce 1.0 quando il generato coincide esattamente con uno dei riferimenti
- bleu4 restituisce 0.0 con vocabolario disgiunto
- il vqa exact match è uguale alla frazione di coppie uguali
- build_eval_suite restituisce il numero atteso di coppie, elementi vqa e voci di didascalia

Eseguili:

```bash
python3 -m unittest code/test_main.py
```

## Esercizi

1. Aggiungi CIDEr alle metriche di captioning. CIDEr usa la pesatura TF-IDF sugli n-gram, che premia i token informativi.

2. Implementa il VQA a soft accuracy: più risposte umane per domanda, l'accuratezza è `min(human_count / 3, 1)` se una qualsiasi coincide. Replica VQA v2.

3. Aggiungi una variante di `bleu4` sicura rispetto ai NaN che gestisca sequenze generate vuote senza andare in crash.

4. Calcola il mean reciprocal rank (MRR) insieme a R@K. L'MRR è sensibile a dove finisce l'elemento corretto oltre i primi K; R@K è sensibile al fatto che finisca nei primi K.

5. Esegui l'eval sul modello a sei checkpoint durante l'addestramento (step 0, 10, 20, 30, 40, 50) e traccia la curva di apprendimento. Conferma che le traiettorie delle metriche seguono la traiettoria della loss.

## Termini chiave

| Termine | Cosa significa |
|------|---------------|
| R@K | Frazione di query in cui la corrispondenza corretta finisce nei primi K risultati |
| Exact match | Il punteggio VQA più semplice: la risposta predetta è uguale al riferimento |
| BLEU-4 | Media geometrica delle precisioni da 1 a 4-gram, con penalità di brevità |
| Multi-reference | Una metrica di captioning accetta più didascalie di riferimento per immagine |
| Held-out | L'insieme di eval è campionato da un seed disgiunto dal corpus di addestramento |

## Letture consigliate

- Il paper VQA v2 per la formula di soft accuracy e le statistiche del dataset.
- Il paper CIDEr per il captioning con n-gram pesati TF-IDF.
- BLEU originale (Papineni et al., 2002) per le varianti di smoothing.
- Gli script di eval del captioning MS-COCO per l'implementazione di riferimento canonica.
