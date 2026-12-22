# Capstone 02 — RAG su una codebase (ricerca semantica tra repository)

> Nel 2026 ogni organizzazione di ingegneria seria ha una ricerca interna sul codice che capisce il significato, non solo le stringhe. Sourcegraph Amp, le risposte sulla codebase di Cursor, il grafo enterprise di Augment, il repomap di Aider, l'MCP interno di Pinterest: la forma è la stessa. Si ingeriscono molti repository, si fa il parsing con tree-sitter, si calcolano gli embedding di chunk a livello di funzione e di classe, si cerca in modo ibrido, si fa il re-ranking e si risponde con citazioni. Questo capstone ti chiede di costruirne uno che gestisca 2M di righe di codice in 10 repository e regga la re-indicizzazione incrementale a ogni git push.

**Type:** Capstone
**Languages:** Python (ingestion), TypeScript (API + UI, retrieval scaffold)
**Prerequisites:** Phase 5 (NLP foundations), Phase 7 (transformers), Phase 11 (LLM engineering), Phase 13 (tools), Phase 17 (infrastructure)
**Phases exercised:** P5 · P7 · P11 · P13 · P17
**Time:** 30 hours

## Problema

Nel 2026 ogni coding agent di frontiera include un livello di retrieval sulla codebase, perché le sole finestre di contesto non risolvono le domande che attraversano più repository. Il contesto da 1M di token di Claude aiuta, ma non elimina il bisogno di un retrieval ordinato per rilevanza. La semplice ricerca per coseno su chunk grezzi inquina i risultati sul codice generato, sulla duplicazione nei monorepo e sulla lunga coda di simboli importati di rado. La risposta di produzione è una ricerca ibrida (densa + BM25) su chunk consapevoli dell'AST, con un re-ranker, sostenuta da un grafo dei riferimenti tra simboli.

Lo impari indicizzando una vera flotta di repository, non un solo repository da tutorial, e misurando MRR@10, fedeltà delle citazioni e freschezza incrementale. I modi di guasto sono infrastrutturali: un monorepo da 100k file, un push che ritocca metà dei file, una query che deve attraversare quattro repository per rispondere in modo corretto.

## Concetto

Una pipeline di ingestione consapevole dell'AST analizza ogni file con tree-sitter, estrae i nodi di funzione e di classe e divide ai confini dei nodi invece che in finestre fisse di token. Ogni chunk ha tre rappresentazioni: un embedding denso (Voyage-code-3 o nomic-embed-code), termini BM25 sparsi e un breve riassunto in linguaggio naturale. Il riassunto aggiunge una terza modalità recuperabile: gli utenti chiedono «how is X authorized» e il riassunto cita «authz», anche se nel codice c'è solo `check_permission`.

Il retrieval è ibrido. Una query lancia sia la ricerca densa sia quella BM25, unisce i top-k e passa l'unione a un re-ranker cross-encoder (Cohere rerank-3 o bge-reranker-v2-gemma-2b). L'elenco riordinato va a un sintetizzatore a contesto lungo (Claude Sonnet 4.7 con prompt caching, oppure Llama 3.3 70B self-hosted), con l'istruzione di citare ogni affermazione indicando file e intervallo di righe. Le risposte senza citazioni vengono scartate da un post-filtro.

La freschezza incrementale è il problema infrastrutturale. Il git push innesca un diff: quali file sono cambiati, quali simboli sono cambiati. Solo i chunk interessati ricalcolano l'embedding. Gli archi tra simboli di file diversi coinvolti (import, chiamate di metodo) vengono ricalcolati. L'indice resta coerente senza rielaborare 2M di righe a ogni commit.

## Architettura

```
git push --> webhook --> ingest worker (LlamaIndex Workflow)
                           |
                           v
             tree-sitter parse + AST chunk
                           |
            +--------------+----------------+
            v              v                v
          dense        BM25 index       summary (LLM)
        (Voyage / bge)  (Tantivy)        (Haiku 4.5)
            |              |                |
            +------> Qdrant / pgvector <----+
                            |
                            v
                      symbol graph (Neo4j / kuzu)
                            |
  query --> LangGraph agent (retrieve -> rerank -> synth)
                            |
                            v
                 Claude Sonnet 4.7 1M context
                            |
                            v
                 answer + file:line citations
```

## Stack

- Parsing: tree-sitter con grammatiche per 17 linguaggi (Python, TS, Rust, Go, Java, C++, ecc.)
- Embedding densi: Voyage-code-3 (hosted) o nomic-embed-code-v1.5 (self-host), con bge-code-v1 come ripiego
- Indice sparso: Tantivy (Rust) con BM25F, con pesi per campo su nome del simbolo e corpo
- Database vettoriale: Qdrant 1.12 con ricerca ibrida, oppure pgvector + pgvectorscale per team sotto i 50M di vettori
- Modello per il riassunto dei chunk: Claude Haiku 4.5 o Gemini 2.5 Flash, con prompt caching
- Re-ranker: Cohere rerank-3 o bge-reranker-v2-gemma-2b self-hosted
- Orchestrazione: LlamaIndex Workflows per l'ingestione, LangGraph per l'agent di query
- Sintetizzatore: Claude Sonnet 4.7 (contesto da 1M) con prompt caching
- Grafo dei simboli: Neo4j (gestito) o kuzu (embedded) per gli archi di import e di chiamata
- Osservabilità: span Langfuse per ogni passo di retrieval e di sintesi

```figure
ce-hybrid-retrieval
```

## Costruiscilo

1. **Walker di ingestione.** Scorri la cronologia git a ogni hook di push. Raccogli i file modificati. Per ciascun file, fai il parsing con tree-sitter ed estrai i nodi di funzione e di classe con il loro intervallo completo di sorgente. Emetti record di chunk `{repo, path, start_line, end_line, symbol, body}`.

2. **Riassuntore dei chunk.** Raggruppa i chunk in chiamate a Haiku 4.5 con prompt caching sul preambolo di sistema. Prompt: «Summarize this function in one sentence, naming its public contract and side effects.» Salva il riassunto accanto al chunk.

3. **Pool di embedding.** Due code parallele: densa (Voyage-code-3, batch da 128) e riassunto (stesso modello, ma sulla stringa del riassunto). Scrivi i vettori in Qdrant con payload `{repo, path, start_line, end_line, symbol, kind}`.

4. **Indice BM25.** Indice Tantivy con pesi per campo: nome del simbolo peso 4, corpo del simbolo peso 1, riassunto peso 2. Permette query come «trova la funzione chiamata X» accanto a «trova la funzione che fa X».

5. **Grafo dei simboli.** Per ogni chunk, registra gli archi: import (questo file usa il simbolo Y dal repository Z), chiamate (questa funzione chiama il metodo M della classe C), ereditarietà. Salvali in kuzu. Servono in fase di query per estendere il retrieval oltre i confini dei repository.

6. **Agent di query.** LangGraph con tre nodi. `retrieve` lancia in parallelo ricerca densa e BM25 e deduplica per (repo, path, symbol). `rerank` esegue il cross-encoder sui primi 50 e tiene i primi 10. `synth` chiama Claude Sonnet 4.7 con i chunk riordinati nel contesto, mette in cache il prompt di sistema e richiede citazioni file:line.

7. **Imposizione delle citazioni.** Analizza l'output del modello; ogni affermazione senza un'ancora `(repo/path:start-end)` viene segnalata per una nuova richiesta o scartata. Restituisci all'utente solo la risposta con citazioni.

8. **Re-indicizzazione incrementale.** A ogni webhook, calcola il diff a livello di simbolo. Ricalcola l'embedding solo dei chunk il cui testo è cambiato. Ricalcola gli archi dei simboli per i chunk i cui import sono cambiati. Misura: un push di 50 file re-indicizzato in meno di 60 secondi su una flotta da 2M di LOC.

9. **Valutazione.** Etichetta 100 domande cross-repository con risposte gold file:line. Misura MRR@10, nDCG@10, fedeltà delle citazioni (frazione di affermazioni con ancore verificabili) e latenza p50/p99.

## Usalo

```
$ code-rag ask "how is S3 multipart abort wired into our retry budget?"
[retrieve]  12 chunks dense + 7 chunks bm25, 16 unique after dedup
[rerank]    top-5 kept (cohere rerank-3)
[synth]     claude-sonnet-4.7, cache hit rate 68%, 2.1s
answer:
  Multipart aborts are triggered by `AbortMultipartOnFail` in
  services/uploader/retry.go:122-148, which decrements the per-bucket
  retry budget defined in config/budgets.yaml:34-51 ...
  citations: [services/uploader/retry.go:122-148, config/budgets.yaml:34-51,
              libs/s3client/multipart.ts:44-61]
```

## Mettilo in produzione

La skill da consegnare è `outputs/skill-codebase-rag.md`. Dato un corpus di repository, avvia la pipeline di ingestione, l'indice ibrido e l'agent di query, e restituisce una risposta con citazioni per qualsiasi domanda cross-repository. Rubrica:

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | Qualità del retrieval | MRR@10 e nDCG@10 su un set di 100 domande tenute da parte |
| 20 | Fedeltà delle citazioni | Frazione di affermazioni della risposta con ancore file:line verificabili |
| 20 | Latenza e scala | Latenza p95 delle query a 10k QPS sulla dimensione del corpus indicizzato |
| 20 | Correttezza dell'indicizzazione incrementale | Tempo dal git push alla ricercabilità su un commit di 50 file |
| 15 | UX e formato delle risposte | Citazioni cliccabili, anteprime degli snippet, possibilità di fare domande successive |
| **100** | | |

## Esercizi

1. Sostituisci Voyage-code-3 con nomic-embed-code self-hosted. Misura la differenza di MRR@10. Riporta se il divario si chiude con il re-ranking attivo.

2. Inserisci nel corpus un 20% di codice generato (boilerplate prodotto da un LLM) e rivaluta. Osserva l'inquinamento del retrieval. Aggiungi un flag «generated» al payload e penalizza quei risultati.

3. Confronta la ricerca ibrida di Qdrant con pgvector + pgvectorscale alla dimensione del tuo corpus. Riporta il p99 con batch di dimensione 1.

4. Aggiungi un controllo di drift basato su campionamento: ogni settimana, riesegui la valutazione da 100 domande. Manda un alert se MRR@10 cala di oltre il 5%.

5. Estendi alla risoluzione dei simboli tra linguaggi diversi: una funzione Python che chiama un servizio Go via gRPC. Usa il grafo dei simboli per collegarle.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Chunking consapevole dell'AST | «Divisioni a livello di funzione» | Tagliare il codice ai confini dei nodi tree-sitter invece che in finestre fisse di token |
| Ricerca ibrida | «Densa + sparsa» | Eseguire in parallelo BM25 e ricerca vettoriale, unire i top-k, fare il re-ranking |
| Re-ranking con cross-encoder | «Ordinamento di secondo stadio» | Modello che valuta insieme ogni coppia (query, candidato), più accurato del coseno |
| Prompt caching | «Prompt di sistema in cache» | Funzione di Claude / OpenAI del 2026 che sconta fino al 90% i token di prefisso ripetuti |
| Grafo dei simboli | «Grafo del codice» | Archi per import, chiamate ed ereditarietà tra file e repository |
| Fedeltà delle citazioni | «Tasso di risposte fondate» | Frazione di affermazioni che un utente può verificare cliccando l'ancora e leggendo l'intervallo indicato |
| Re-indicizzazione incrementale | «Tempo da push a ricerca» | Tempo reale dal git push al momento in cui i simboli modificati diventano interrogabili |

## Letture consigliate

- [Sourcegraph Amp](https://ampcode.com) — intelligenza sul codice cross-repository in produzione
- [Sourcegraph Cody RAG architecture](https://sourcegraph.com/blog/how-cody-understands-your-codebase) — l'approfondimento di riferimento per questo capstone
- [Aider repo-map](https://aider.chat/docs/repomap.html) — vista del repository ordinata con tree-sitter
- [Augment Code enterprise graph](https://www.augmentcode.com) — RAG commerciale basato su grafo dei simboli
- [Qdrant hybrid search docs](https://qdrant.tech/documentation/concepts/hybrid-queries/) — implementazione di riferimento
- [Voyage AI code embeddings](https://docs.voyageai.com/docs/embeddings) — dettagli su Voyage-code-3
- [Cohere rerank-3](https://docs.cohere.com/reference/rerank) — riferimento per il cross-encoder
- [Pinterest MCP internal search](https://medium.com/pinterest-engineering) — riferimento per piattaforme interne
