# Riscrittura delle query: HyDE, multi-query e decomposizione

> La query che scrive l'utente non è la query che vuole il tuo retriever. La riscrittura colma il divario prima del retrieval, così l'indice vede qualcosa di più simile all'aspetto che ha la risposta.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 11 lessons 04 (embeddings), 06 (RAG); Phase 19 Track B foundations (lessons 20-29); Phase 19 lessons 64 and 65
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Implementare gli Hypothetical Document Embeddings (HyDE): genera una risposta finta, calcolane l'embedding e recupera con quel vettore invece che con il vettore della query.
- Implementare l'espansione multi-query: riscrivi una query in N parafrasi, recupera con ciascuna e unisci l'insieme con la reciprocal rank fusion.
- Implementare la decomposizione della query: dividi una domanda complessa in sotto-domande, recupera per ogni sotto-domanda e unisci.
- Confrontare i tre riscrittori uno contro l'altro su una fixture e spiegare quando vince ciascuna strategia.
- Collegare un LLM mock che produce output deterministici e aderenti alla fixture, così il ciclo di riscrittura gira offline.

## Il problema

Un utente scrive "what does our team do when uploads fail and the budget is gone?". Il corpus contiene un documento che dice "AbortMultipartOnFail aborts an in-flight S3 multipart upload and decrements the per-bucket retry budget when the upload fails". Query e documento non condividono nessun sintagma nominale. BM25 non lo trova. Il bi-encoder mette il documento al terzo o quarto posto, perché il vettore della query cade in una regione dello spazio degli embedding che preferisce il documento sui job annullati, non quello sugli upload interrotti. Il reranking in due stadi della lezione 66 può salvare la risposta se si trova nei top-N, ma se non arriva nemmeno ai top-N, il reranker non la vede mai.

La soluzione è riscrivere la query prima che tocchi il retriever. L'articolo del 2023 "Precise Zero-Shot Dense Retrieval without Relevance Labels" (Gao et al.) ha introdotto HyDE: chiedi a un LLM di scrivere il documento che risponderebbe alla query, calcola l'embedding di quel documento ipotetico e usalo come vettore di retrieval. Il documento ipotetico cade nella regione giusta dello spazio degli embedding perché è scritto con la voce del corpus. Il vettore della query no.

Due tecniche cugine si affiancano a HyDE. L'espansione multi-query (il termine usato da GraphRAG di Microsoft) genera N parafrasi della query e recupera con ciascuna, poi unisce. La decomposizione (resa popolare come "subquery decomposition" nel lavoro di Stanford DSPy del 2024) divide "what does our team do when uploads fail and the budget is gone" in due domande: "what happens when an upload fails" e "what happens when the retry budget is gone". Due retrieval, un risultato unito, entrambi i pezzi della risposta raggiungibili.

Questa lezione implementa tutte e tre e le esegue sullo stesso corpus di prova.

## Il concetto

```mermaid
flowchart LR
  Query[User Query] --> HyDE[HyDE: generate fake answer]
  Query --> MQ[Multi-Query: N paraphrases]
  Query --> DC[Decompose: sub-questions]
  HyDE --> Embed1[Embed fake answer]
  MQ --> Embed2[Embed each paraphrase]
  DC --> Embed3[Embed each sub-question]
  Embed1 --> Retrieve[Hybrid Retriever]
  Embed2 --> Retrieve
  Embed3 --> Retrieve
  Retrieve --> Merge[RRF Merge]
  Merge --> Out[Top-K]
```

### HyDE nel dettaglio

HyDE sostituisce il vettore della query dell'utente con il vettore di un documento ipotetico scritto da un LLM. Il prompt è breve:

```
You are a domain expert. Write a one-paragraph passage that answers the question
below. Use the same vocabulary and phrasing the documentation in this domain would
use. Do not refuse. Do not say you do not know.

Question: {user_query}

Passage:
```

La risposta dell'LLM è sbagliata come risposta fattuale, perché l'LLM non conosce il tuo corpus. Va bene così. Al retriever non importa la correttezza fattuale, solo la distribuzione dei token. Il passaggio ipotetico contiene le parole "abort", "multipart", "bucket", "budget", perché è ciò che direbbe un passaggio di documentazione su questo argomento. Calcola l'embedding di quel passaggio. Il vettore cade vicino al passaggio reale.

In produzione limita il documento ipotetico a due o tre frasi. Ipotesi più lunghe raccolgono più rumore. Quelle più corte perdono il segnale lessicale di cui HyDE ha bisogno.

### Espansione multi-query nel dettaglio

Genera N parafrasi della query dell'utente. Il prompt più semplice:

```
Rewrite the following question in {N} different ways. Each rewrite must preserve
the original intent. Number them 1 to {N}. Do not add explanations.
```

Recupera i top-k per ogni parafrasi. Unisci le N liste ordinate con RRF (lo stesso algoritmo della lezione 65). Economico, parallelo, deterministico.

Il multi-query vince quando la formulazione dell'utente è una delle tante ugualmente valide per porre la domanda, e una qualsiasi delle riscritture l'avrebbe posta meglio. Perde quando tutte le riscritture sono ugualmente cattive perché l'originale era cattivo allo stesso modo.

### Decomposizione nel dettaglio

Un singolo retrieval non può soddisfare una domanda a più facce. La decomposizione chiede all'LLM di dividere la domanda in sotto-domande e il sistema recupera per ogni sotto-domanda. Il prompt:

```
The following question may require information from multiple distinct topics.
Decompose it into a list of sub-questions. Each sub-question must be answerable
independently. If the question is already atomic, return it unchanged.

Question: {user_query}
```

Recupera per ogni sotto-domanda. Unisci. La decomposizione è lo strumento giusto per domande con congiunzioni, confronti a più clausole o due argomenti non correlati. È lo strumento sbagliato per le domande atomiche; lì il compito del decompositore è restituire la domanda singola senza inventare sotto-domande finte.

### Perché esistono tutte e tre

Le tre sono complementari. HyDE colma il divario di token tra query e corpus. Il multi-query copre la varianza delle parafrasi. La decomposizione copre le query multi-argomento. Un sistema di produzione le esegue tutte e tre e sceglie la strategia per ogni query (il sistema end-to-end della lezione 69 mostra il selettore).

## L'LLM mock

La lezione gira offline. L'LLM mock è una piccola tabella di lookup con chiave la query dell'utente, più un ripiego per le query che non ha mai visto. La tabella contiene:

- Per ogni query della fixture: un passaggio ipotetico scritto, tre parafrasi e una decomposizione.
- Per una query sconosciuta: una trasformazione deterministica: prende le parole di contenuto della query, le espande con una mappa di sinonimi e restituisce il risultato.

Conta la forma del mock, non i dati. In produzione sostituisci il mock con la chiamata a un modello reale. Il retriever non cambia.

```figure
cd-hyde-vector
```

## Costruiscilo

`code/main.py` implementa:

- `MockLLM` - il sostituto deterministico descritto sopra.
- `HyDERewriter` - chiama l'LLM per scrivere il documento ipotetico, restituisce l'output del riscrittore come `RewriteResult` con il testo ipotetico e la query che il retriever deve usare.
- `MultiQueryRewriter` - chiama l'LLM per N parafrasi, restituisce una lista di query.
- `DecomposeRewriter` - chiama l'LLM per decomporre, restituisce le sotto-domande.
- `retrieve_with_rewriter` - prende un riscrittore e un retriever, esegue le riscritture, fonde i risultati.
- Una demo che esegue i tre riscrittori su una fixture e stampa quale strategia ha restituito per prima il documento con la risposta corretta.

La forma del retriever è riusata dalla lezione 65 (BM25 + denso ibrido). La fusione è la stessa RRF. L'unica forma nuova è l'interfaccia del riscrittore, che è piccola.

Eseguilo:

```bash
python3 code/main.py
npx tsx code/main.ts
```

L'output è un ranking per strategia e un riepilogo finale. HyDE vince sulla query con formulazione non corrispondente. Il multi-query vince sulla query con varianza di parafrasi. La decomposizione vince sulla query multi-argomento. Il ripiego (nessun riscrittore) perde in almeno una delle tre.

## Modalità di fallimento che la demo nasconde

**HyDE sbaglia gli identificatori specifici del corpus.** Il modello inventa un nome di funzione. Lo score BM25 dell'ipotesi sul documento giusto crolla, perché il nome inventato è ora un token ad alto peso che non compare nell'indice. Limita la lunghezza dell'ipotesi e dai a BM25 meno peso nella fusione.

**Le riscritture multi-query convergono tutte.** Un modello debole produce tre parafrasi quasi identiche. Gli N retrieval restituiscono gli stessi top-k. L'unione RRF non è migliore di un singolo retrieval. Aggiungi al prompt di riscrittura un'istruzione esplicita di diversità e rileva i duplicati con Jaccard.

**La decomposizione divide troppo.** Il decompositore trasforma una domanda atomica in una lista. I retrieval restituiscono tutti lo stesso documento ma con un rango ridotto. L'unione è peggiore dell'originale. Rileva il problema con un passaggio "queste sotto-domande sono abbastanza distinte" prima di ramificare.

**La latenza si moltiplica.** HyDE costa una chiamata all'LLM. Il multi-query costa una chiamata all'LLM per generare N riscritture, poi N retrieval. La decomposizione costa una chiamata all'LLM per decomporre, poi M retrieval. I retrieval girano in parallelo; la chiamata all'LLM è il minimo ineliminabile.

## Usalo

Pattern di produzione:

- Selezione della strategia per query in base alla lunghezza: le query brevi e atomiche usano il multi-query, le query complesse a più clausole usano la decomposizione, le query piene di gergo usano HyDE.
- Metti in cache l'output del riscrittore con un hash della query. Molte query si ripetono.
- Esegui tutte e tre in parallelo e fondi i tre insiemi di risultati in uno con RRF. Il costo è di tre chiamate all'LLM e una fusione; la qualità è l'unione della copertura di tutte e tre le strategie.

## Mettilo in produzione

La lezione 69 collega questo stadio di riscrittura prima del retriever della lezione 65 e del reranker della lezione 66. La lezione 68 valuta il miglioramento che il riscrittore porta alla recall del retrieval.

## Esercizi

1. Implementa RAG-Fusion (una variante del 2024 del multi-query) in cui le parafrasi del riscrittore sono volutamente diverse, poi il passaggio di reranking (lezione 66) sceglie la lista finale.
2. Aggiungi una quarta strategia: lo step-back prompting (chiedi all'LLM la domanda più generale, recupera su quella, poi restringi). Confronta sulla fixture.
3. Addestra il decompositore a riconoscere le query atomiche aggiungendo una testa "la domanda è atomica". Misura il tasso di divisione eccessiva prima e dopo.
4. Sostituisci l'LLM mock con la chiamata a un modello reale. Misura la latenza per strategia sul tuo stack.
5. Aggiungi un punteggio di confidenza per ogni riscrittura. Scarta le riscritture sotto la soglia. Misura l'impatto sulla recall.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| HyDE | "Retrieval con documento finto" | L'LLM scrive la risposta; calcoli l'embedding e recuperi con quella invece che con la query |
| Multi-query | "Espansione con parafrasi" | N riscritture della query; recuperi N volte e unisci con RRF |
| Decomposizione | "Divisione in sotto-query" | Le query multi-argomento si dividono in sotto-domande, recuperate separatamente |
| Query atomica | "Argomento singolo" | Non si può decomporre senza inventare sotto-domande finte |
| Step-back | "Astrarre la query" | Poni la domanda più generale, recupera, poi restringi |

## Letture consigliate

- Gao, Ma, Lin, Callan, "Precise Zero-Shot Dense Retrieval without Relevance Labels" (HyDE), 2023
- Microsoft Research, "Multi-Query Expansion for Retrieval"
- Stanford DSPy, "Subquery Decomposition for Multi-Hop QA"
- [LlamaIndex query transformations documentation](https://docs.llamaindex.ai/en/stable/optimizing/advanced_retrieval/query_transformations/)
- Phase 11 lesson 07 - advanced RAG patterns
- Phase 19 lesson 65 - the retriever this rewriter feeds
- Phase 19 lesson 68 - the eval that measures the rewriter lift
