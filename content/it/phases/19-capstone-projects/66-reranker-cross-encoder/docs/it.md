# Reranker cross-encoder

> Un bi-encoder calcola l'embedding di query e documento in modo indipendente. Un cross-encoder li concatena e legge entrambi insieme. Il cross-encoder è il lettore più intelligente e il più lento. Usato come secondo stadio sul top-k del bi-encoder, si ripaga da solo.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 11 lesson 06 (RAG), Phase 11 lesson 07 (advanced RAG); Phase 19 Track B foundations (lessons 20-29); Phase 19 lesson 65 (hybrid retrieval feeding this stage)
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Distinguere un retriever bi-encoder da un reranker cross-encoder in base alla forma dell'input, al numero di parametri e al costo per query.
- Implementare da zero un piccolo cross-encoder come blocco transformer che consuma una sequenza (query, documento) impacchettata ed emette un unico scalare di rilevanza.
- Collegare una pipeline in due stadi, recupera e poi riordina: recupera i top-N con un retriever economico, riordina gli N fino ai top-K con il cross-encoder, restituisci K.
- Misurare il compromesso tra latenza e qualità su un piccolo corpus di prova e scegliere l'N giusto per un dato budget di latenza.

## Il problema

Un bi-encoder proietta query e documento nello stesso spazio vettoriale e li ordina per coseno. Le due codifiche non si vedono mai. Il modello deve comprimere in un solo vettore tutto ciò che è utile di un documento, senza conoscere la query. È veloce - un embedding per documento al momento dell'indicizzazione e uno per query al momento della ricerca - ed è l'unico modo per ordinare su scala di corpus.

Il prezzo è la precisione. Due documenti con lo stesso argomento generale possono avere embedding quasi identici anche se uno risponde alla query e l'altro no. Il bi-encoder non sa distinguerli.

Un cross-encoder risolve il problema leggendo insieme query e documento. Il modello riceve `[query] [SEP] [document]` come sequenza unica, applica l'attenzione completa attraverso la giunzione e produce un solo scalare di rilevanza. Ogni token del documento può prestare attenzione a ogni token della query. Il modello decide lo score con il contesto completo.

Il prezzo è il throughput. Dove il bi-encoder calcola l'embedding una volta e poi risponde alle query per sempre, il cross-encoder esegue una passata per ogni coppia (query, documento). Per un corpus di 10 milioni di documenti sono 10 milioni di forward pass per query. Impossibile nel budget di una richiesta.

La soluzione è lavorare a stadi. Usa il bi-encoder per recuperare i top-N. Usa il cross-encoder per riordinare gli N fino a un top-K. N è piccolo (da 50 a 200) e il miglioramento di qualità del cross-encoder si concentra dove serve. La latenza totale resta nel budget della richiesta. La qualità totale è quella del cross-encoder, limitata dalla recall del bi-encoder a N.

## Il concetto

```mermaid
flowchart LR
  Query[Query] --> Bi[Bi-Encoder Retriever]
  Corpus[Corpus] --> Bi
  Bi --> TopN[Top-N Candidates]
  TopN --> Cross[Cross-Encoder]
  Query --> Cross
  Cross --> TopK[Top-K Reranked]
```

### La forma dell'input del cross-encoder

L'impacchettamento standard è `[CLS] query_tokens [SEP] document_tokens [SEP]`. L'output nella posizione CLS entra in una singola testa lineare che produce lo scalare di rilevanza. Alcune implementazioni usano il mean-pooling al posto di CLS; la differenza è piccola. Conta che il modello produce un numero per coppia.

Un cross-encoder da 22M di parametri (la classe di pesi del `ms-marco-MiniLM-L-6-v2` pubblicato) è il punto tipico in produzione. I modelli più piccoli perdono qualità più in fretta di quanta latenza risparmiano. I modelli più grandi (per esempio `bge-reranker-v2-m3` con 568M di parametri) si riservano al reranking offline o al reranking della prima pagina, dove K è piccolo.

### Perché questa lezione ne addestra uno minuscolo

Un vero cross-encoder è un transformer encoder sottoposto a fine-tuning. In produzione carichi un checkpoint e lo esegui. In questa lezione l'obiettivo è mostrarti la forma del modello e la forma della curva latenza-qualità, non addestrare un ranker allo stato dell'arte. Costruiamo quindi un piccolo `nn.Module` con un blocco transformer, attenzione multi-head (4 head di default) e una testa di regressione. È inizializzato in modo deterministico da un seed, così la demo è riproducibile senza pesi su disco.

Il modello giocattolo impara la forma giusta dal corpus di prova: le coppie query-documento rilevanti ottengono score previsti più alti delle coppie irrilevanti. La pipeline end-to-end riordina l'output del bi-encoder e il top-k del reranking è correlato alle etichette di riferimento.

### Latenza contro qualità

La pipeline in due stadi ha una sola variabile da regolare: N. Fai variare N da 5 a 100 su un set di query di controllo e ottieni la curva.

| N | Recall@1 dello stadio 2 | Forward pass del cross-encoder per query | Latenza |
|---|--------------------|---------------------------------------|---------|
| 5 | 0.62 | 5 | bassa |
| 20 | 0.81 | 20 | media |
| 50 | 0.86 | 50 | alta |
| 100 | 0.86 | 100 | molto alta |

I numeri qui sopra illustrano la forma, non sono misure di questa fixture. La forma però è reale. C'è sempre un ginocchio tra 20 e 50 candidati in cui il miglioramento del reranking si satura. Oltre il ginocchio paghi per niente.

Scegli N dalla curva di valutazione e dal budget di latenza. Il cross-encoder non può alzare la recall oltre quella del bi-encoder a N, quindi un N basso limita la qualità, non solo la latenza.

```figure
rerank-funnel
```

## Costruiscilo

`code/main.py` implementa:

- `CrossEncoder` - un piccolo `torch.nn.Module`: embedding dei token, un blocco transformer con attenzione multi-head e feedforward, una testa con mean-pooling che produce uno scalare.
- `tokenize_pair(query, document)` - impacchetta le due stringhe in un'unica sequenza di id con type id che segnano il confine, deterministica e con la sola libreria standard.
- `train_tiny(pairs)` - una passata di addestramento supervisionato su una lista di triple (query, documento, rilevanza) etichettate a mano, così il modello produce score sensati sulla fixture.
- `rerank(query, candidates, top_k)` - l'interfaccia di produzione.
- `pipeline(query, retriever, top_n, top_k)` - il flusso in due stadi.
- Un `main()` dimostrativo che carica il corpus dal pattern della lezione 65, recupera i top-N, riordina fino ai top-K, stampa le due liste affiancate e riporta la latenza di ogni stadio.

Eseguilo:

```bash
python3 code/main.py
```

L'output mostra i top-N del bi-encoder, i top-K del cross-encoder e un riepilogo dei tempi. Il cross-encoder impiega più tempo per chiamata ma non gira sull'intero corpus. Il totale dei due stadi resta nel budget della richiesta e sceglie la risposta che il bi-encoder aveva messo al secondo o terzo posto.

## Modalità di fallimento che la demo nasconde

**Il cross-encoder non è simmetrico.** `rerank(q, d)` e `rerank(d, q)` danno score diversi. Passa sempre prima la query. Se li scambi per errore, la recall crolla.

**N è troppo basso per far emergere il bug.** Se imposti N = K, il cross-encoder può riordinare i K candidati ma non può portare nei top K un candidato nuovo. La recall a K non si muove, quindi il miglioramento sembra nullo. Scegli N pari ad almeno tre volte K.

**I dati di addestramento finiscono nella valutazione.** Se le coppie etichettate a mano per l'addestramento includono le query di valutazione, il reranking sembra magico. Separa rigorosamente addestramento e valutazione, anche su una fixture.

**I pesi di produzione sono densi.** Un cross-encoder da 22M di parametri pesa 88MB in float32. Pianifica la memoria del model server prima di promettere un p95 sotto i 100ms.

**Il batching conta.** Un vero cross-encoder esegue gli N candidati in un unico batch. Questa lezione lo fa in `_batch_encode`, che costruisce i tensori batch di id e type id con `torch.tensor(...)` ed esegue un solo forward pass. Se salti il batching, la latenza si moltiplica per N.

## Usalo

Pattern di produzione:

- Fissa insieme bi-encoder, cross-encoder e N. Cambiarne uno invalida la valutazione.
- Metti in cache l'output del reranker con un hash di (query, document_id). La stessa query su un corpus stabile produce lo stesso ordine; i cache hit ti regalano un taglio di latenza.
- Registra lo score del cross-encoder al rango 1. Una query il cui score al primo posto è sotto una soglia specifica del corpus è un risultato fuori dominio; segnalalo all'LLM come "non sono sicuro".

## Mettilo in produzione

La lezione 68 valuta questa pipeline in due stadi end to end. La lezione 69 collega questo reranker dietro l'hybrid retriever della lezione 65 e davanti al generatore di risposte. Il reranker è il secondo stadio del sistema end-to-end.

## Esercizi

1. Fai variare N da 5 a 50 e traccia la recall@1 dell'output riordinato. Trova il ginocchio su questa fixture.
2. Addestra il cross-encoder per dieci epoch invece di una. Misura il margine di score tra coppie positive e negative a ogni epoch.
3. Sostituisci il mean-pooling con una testa sul token CLS. Confronta la convergenza su questa fixture.
4. Aggiungi una seconda testa al cross-encoder che preveda un'etichetta binaria "la risposta è nel documento". Usa entrambe le teste in inferenza: una per ordinare, una per applicare una soglia.
5. Sostituisci il bi-encoder mock deterministico con quello della lezione 65 e concatena i due stadi. Misura come cambia il top-K rispetto al solo bi-encoder.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Bi-encoder | "Retriever vettoriale" | Codifica query e documento in modo indipendente; il coseno li ordina |
| Cross-encoder | "Reranker" | Codifica (query, documento) insieme; produce un solo scalare di rilevanza |
| Pipeline in due stadi | "Recupera e riordina" | Un retriever economico restituisce N, un reranker costoso ne tiene K |
| N (budget di candidati) | "Pool di reranking" | Il numero di candidati a cui il cross-encoder assegna uno score per query |
| Testa con mean-pooling | "Media dell'ultimo hidden" | Media degli output dell'ultimo layer dell'encoder in un unico vettore |

## Letture consigliate

- Nogueira, Cho, "Passage Re-ranking with BERT", 2019 - the canonical cross-encoder ranker paper
- Reimers, Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", 2019 - on bi-encoders vs cross-encoders
- [SentenceTransformers Cross-Encoders documentation](https://www.sbert.net/examples/applications/cross-encoder/README.html)
- [BGE Reranker v2 model card](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- Phase 19 lesson 65 - the hybrid retriever feeding this rerank stage
- Phase 19 lesson 68 - the eval that measures the lift this rerank delivers
