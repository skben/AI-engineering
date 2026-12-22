# Sistema RAG end-to-end

> Sei lezioni di componenti. Una pipeline. Un ciclo di valutazione. Una demo che termina da sola. Questo è il sistema che metti in produzione.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 11 lessons 06 (RAG), 10 (evaluation); Phase 19 Track B foundations (lessons 20-29); Phase 19 lessons 64, 65, 66, 67, 68
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Comporre chunker, retriever ibrido, query rewriter, reranker cross-encoder e generatore di risposte in un'unica pipeline end-to-end.
- Implementare un generatore di risposte che cita le proprie affermazioni tramite l'ancora del chunk, con un ripiego che rifiuta di rispondere quando la confidenza è bassa.
- Eseguire la valutazione della lezione 68 sulla pipeline assemblata e dimostrare che la costruzione a stadi vince su ogni metrica rispetto agli stessi componenti presi isolatamente.
- Costruire una demo CLI che termina da sola: ingerisce un corpus di prova, esegue un insieme fisso di query e si chiude con codice zero stampando un rapporto riassuntivo.

## Il problema

Sei componenti presi isolatamente non dimostrano nulla. Il chunker può vincere sulla recall@5 rispetto al corpus e perdere sulla recall@5 del sistema, perché il retriever non riesce a ordinare ciò che il chunker emette. Il reranker può migliorare l'MRR su un pool di candidati sintetico e fallire con candidati reali di un bi-encoder, perché la recall del bi-encoder al budget di rerank è troppo bassa. Il query rewriter può promuovere il documento gold su una singola query e rompersi sulla successiva, perché l'LLM fittizio restituisce un'ipotesi degenere.

Il test di integrazione è l'intera pipeline eseguita end-to-end sugli stessi qrels di prova, con la stessa metrica, con un unico file orchestratore che collega tutto. È ciò che costruisce questa lezione. Se le metriche della pipeline integrata superano quelle della demo isolata di ciascuno stadio, hai dimostrato il sistema.

## Il concetto

```mermaid
flowchart LR
  Corpus[Source Documents] --> Chunk[Chunker]
  Chunk --> Index[Hybrid Index]
  Query[User Query] --> Rewrite[Query Rewriter]
  Rewrite --> Retrieve[Hybrid Retriever]
  Index --> Retrieve
  Retrieve --> Rerank[Cross-Encoder Reranker]
  Rerank --> Gen[Answer Generator]
  Query --> Gen
  Gen --> Answer[Cited Answer]
  Answer --> Eval[Eval]
  Eval --> Report[Self-Terminating Demo Report]
```

### Scelte di collegamento

La pipeline è un piccolo grafo. Ogni stadio è una funzione con una firma chiara.

| Stadio | Input | Output |
|--------|-------|--------|
| Chunker | Testo del documento | Lista di record Chunk |
| Retriever | Stringa della query | Top-N record Chunk |
| Rewriter (opzionale) | Stringa della query | Lista di riscritture + ipotesi |
| Reranker | Query, candidati | Top-K record Chunk con punteggi cross |
| Generatore | Query, top-K record Chunk | Stringa di risposta con citazioni |

La composizione è semplice quando ogni firma è stabile. La classe `Pipeline` della lezione contiene i cinque stadi e un metodo `query` che li esegue in ordine. Ogni stadio è sostituibile: passa un chunker, un retriever, un rewriter, un reranker o un generatore diverso e la pipeline funziona ancora.

### Generatore di risposte con citazioni

Il generatore è l'ultimo stadio e il più facile da rompere. La lezione include un generatore fittizio deterministico che:

1. Prende i top-K chunk dopo il rerank.
2. Seleziona fino a due chunk il cui testo ha la sovrapposizione più alta di token di contenuto con la query.
3. Emette una risposta che è la concatenazione di una frase presa da ciascun chunk selezionato, con ogni frase seguita da un'ancora `[doc_id:chunk_index]`.
4. Se nessun chunk ha una sovrapposizione sopra la soglia di rifiuto, emette "I do not know" senza citazione.

In produzione sostituisci il mock con una chiamata a un LLM reale, usando questo template di prompt:

```
You are answering a question using only the snippets below.
Cite every claim with the anchor in parentheses.
If the snippets do not answer the question, say "I do not know".

Question: {query}

Snippets:
{enumerated chunks with anchors}

Answer:
```

Il percorso di rifiuto a bassa confidenza è l'unico motivo per cui si registra il punteggio del cross-encoder in prima posizione. Se è sotto la soglia del corpus, il generatore rifiuta. È la valvola di sicurezza contro le risposte allucinate.

### La demo che termina da sola

La demo esegue tutto end-to-end. Stampa il dettaglio per stadio di una query, esegue la valutazione sui quattro qrels di prova, stampa una tabella delle metriche e termina con stato zero se tutte le metriche della lezione 68 rispettano le soglie fissate nella demo. Se una metrica è sotto soglia, la demo termina con stato diverso da zero e un messaggio che indica la metrica che fallisce.

È la forma di uno smoke test in CI. La pipeline gira offline, veloce, deterministica. Le soglie sono volutamente strette sul fixture, così una regressione in una qualsiasi delle sei lezioni fa fallire la demo.

```figure
rag-pipeline-flow
```

## Costruiscilo

`code/main.py` implementa:

- `Chunk` - il record che attraversa tutti gli stadi (estende la forma della lezione 64 con un chunk_index e il doc_id di origine).
- `Chunker` - seleziona una strategia dalla lezione 64 (di default lo split ricorsivo).
- `HybridIndex` - raggruppa BM25 + denso + RRF dalla lezione 65.
- `Rewriter` (opzionale) - sceglie tra HyDE, multi-query e decomposizione dalla lezione 67 in base alla lunghezza della query e alla presenza di congiunzioni.
- `Reranker` - il cross-encoder addestrato della lezione 66, con un training set di prova più piccolo così converge in pochi secondi.
- `Generator` - il generatore fittizio deterministico con citazioni e rifiuto a bassa confidenza.
- `Pipeline` - compone i cinque stadi con un metodo `query(question)` che restituisce `Result(answer, top_k, latency_ms_per_stage)`.
- `run_demo()` - ingerisce il corpus, esegue tre query di prova, esegue la valutazione, stampa i risultati e imposta il codice di uscita in base alle soglie.

Eseguilo:

```bash
python3 code/main.py
```

L'output è una traccia stampata di una query, la tabella completa della valutazione e un esito finale pass/fail. Sul fixture restituisce codice di uscita 0.

## Modi di fallire che la demo nasconde

**Deriva dei confini del chunker.** Se cambi la strategia del chunker tra la fase di etichettatura dei qrels e la demo, gli id dei documenti gold non corrispondono più. Blocca la strategia del chunker nel file dei qrels. La demo include un'intestazione che nomina il chunker.

**Il training set del reranker finisce nella valutazione.** Le 14 triple di addestramento della lezione 66 includono query simili a quelle di valutazione. In produzione, tieni le query di valutazione rigorosamente separate. Le query di valutazione della demo sono volutamente disgiunte dal training set del rerank.

**Il generatore fittizio nasconde il rischio di allucinazione.** Il mock non può allucinare perché emette solo testo preso dai chunk recuperati. La lezione lo segnala e indica il percorso di sostituzione in produzione con un modello reale.

**Niente streaming.** La pipeline restituisce la risposta completa alla fine di ogni stadio. Un sistema di produzione farebbe lo streaming dell'output del generatore. Lo streaming è fuori ambito; le metriche sulla risposta funzionano comunque sulla stringa finale.

**La latenza è offline.** Le chiamate LLM fittizie hanno tempo costante. Le chiamate LLM reali dominano. Pianifica un budget di latenza nell'ambito della richiesta; la misura per stadio della lezione cattura solo il lavoro della CPU.

## Usalo

Pattern di produzione:

- Tieni il file della pipeline sotto un unico orchestratore con interfacce di stadio esplicite. Evita di spargere il collegamento in giro per il repository.
- Esegui la valutazione prima di ogni merge che tocca uno stadio. Se la valutazione peggiora, il merge non passa.
- Conserva la traccia delle metriche per ogni esecuzione in CI, così puoi attribuire le regressioni alla sostituzione di uno stadio.
- Aggiungi uno smoke set di 20 query (sottoinsieme del set di regressione) che gira in meno di 30 secondi; il set di regressione completo gira ogni notte.

## Mettilo in produzione

Il file della pipeline di questa lezione ha la forma che le altre lezioni della Track F della Phase 19 danno per scontata. Le lezioni successive aggiungerebbero automazione dell'ingestione, re-indicizzazione incrementale, telemetria e un livello di serving sopra. Le metà di recupero, rerank, riscrittura e valutazione sono complete qui.

## Esercizi

1. Aggiungi un selettore di strategia per query dentro il rewriter: le euristiche della lezione 67 (lunghezza, congiunzioni, rapporto di gergo) scelgono HyDE, multi-query o decomposizione.
2. Aggiungi una chiamata a un LLM reale per il generatore dietro una variabile d'ambiente. Il default resta il mock. Misura la differenza di latenza.
3. Estendi la demo con un flag `--corpus path` che carica un corpus reale. Riesegui la valutazione e il controllo delle soglie.
4. Aggiungi un flag `--strategy` al chunker. Misura il contributo di ciascuna strategia alla recall end-to-end.
5. Aggiungi un'interfaccia di generatore in streaming e collegala alla valutazione. Conferma che la faithfulness viene calcolata sulla stringa finale e non sul prefisso trasmesso in streaming.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| Pipeline | "Pipeline RAG" | Gli stadi composti dall'ingestione alla risposta con citazioni |
| Citation anchor | "Link alla fonte" | Il riferimento (doc_id, chunk_index) associato a ogni affermazione |
| Refuse-on-low-confidence | "I do not know" | Il generatore non restituisce alcuna risposta quando il punteggio top-1 del reranker è sotto soglia |
| Smoke set | "Valutazione in CI" | Il sottoinsieme minimo di qrels che gira a ogni controllo di PR |
| Stage interface | "Firma di funzione" | Il tipo stabile di input e output di ogni stadio della pipeline |

## Letture consigliate

- [Anthropic, Building search and retrieval](https://www.anthropic.com/news/contextual-retrieval)
- [Pinterest, MCP internal search](https://medium.com/pinterest-engineering) - architettura di produzione di riferimento
- [Ragas: Automated Evaluation of RAG Pipelines](https://docs.ragas.io)
- Phase 11 lesson 06 - fondamenti del RAG
- Phase 19 lessons 64-68 - i componenti composti qui
