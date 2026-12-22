# Chunking Strategies, Compared

> Il chunking decide cosa il tuo retriever potrà mai far emergere. Se sbagli i confini, nessun modello di embedding, nessun reranker, nessun LLM può riparare il danno a valle.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 11 lessons 04 (embeddings), 06 (RAG), 07 (advanced RAG); Phase 19 Track B foundations (lessons 20-29)
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Implementare da zero cinque strategie di chunking: finestra fissa, frasi, split ricorsivo, clustering semantico e header markdown strutturali.
- Misurare il recall@k su un corpus fixture con span di risposta etichettati gold e spiegare perché una strategia vince sulla prosa e un'altra vince sui documenti tecnici.
- Leggere una distribuzione delle lunghezze dei chunk e riconoscere le modalità di fallimento che ogni strategia introduce: frasi orfane, tagli a metà simbolo, chunk con solo l'header, deriva semantica.
- Scegliere un default per un nuovo corpus senza eseguire il benchmark, ispezionando tre proprietà: tipo di documento, lunghezza media dei paragrafi e se il formato porta una struttura esplicita.

## Il problema

Ogni pipeline RAG inizia tagliando i documenti sorgente in pezzi abbastanza piccoli da stare in un modello di embedding e abbastanza grandi perché ogni pezzo porti un'idea autonoma. La scelta di dove tagliare non è un iperparametro. È il limite superiore di ciò che il retriever potrà mai restituire.

Una query che chiede "what does the budget abort threshold look like" può riuscire solo se il chunk che contiene la soglia di abort è raggiungibile. Se lo splitter a finestra fissa ha staccato il valore della soglia dal contesto circostante, l'embedding si sposta in un altro cluster, il punteggio BM25 scende, i reranker vedono rumore e la risposta generata dall'LLM è sbagliata. Il paper del 2024 "LongRAG: Enhancing Retrieval-Augmented Generation with Long-context LLMs" ha misurato un'oscillazione assoluta del 35 percento nel recall di retrieval dovuta solo alla scelta del chunking. Il lavoro successivo del 2025 sugli header di chunk contestuali ha ridotto il divario ma non l'ha chiuso.

Questa lezione costruisce cinque strategie affiancate, le esegue su un corpus fixture con span di risposta etichettati gold e ti lascia leggere da solo i numeri di recall.

## Il concetto

```mermaid
flowchart LR
  Doc[Source Document] --> S1[Fixed Window]
  Doc --> S2[Sentence]
  Doc --> S3[Recursive Split]
  Doc --> S4[Semantic Cluster]
  Doc --> S5[Structural Markdown]
  S1 --> Chunks1[Chunks]
  S2 --> Chunks2[Chunks]
  S3 --> Chunks3[Chunks]
  S4 --> Chunks4[Chunks]
  S5 --> Chunks5[Chunks]
  Chunks1 --> Index[Embedding Index]
  Chunks2 --> Index
  Chunks3 --> Index
  Chunks4 --> Index
  Chunks5 --> Index
  Index --> Eval[Recall@k vs Gold Spans]
```

### Finestra fissa

La baseline a forza bruta. Taglia ogni N caratteri. Facoltativamente con overlap, così una frase tagliata alla posizione N compare intera dentro il chunk che parte dalla posizione N - overlap. Veloce, deterministica, pessima sui confini. Usala come controllo, non come default.

### Frasi

Dividi sui confini di frase con una regex o una semplice macchina a stati. Impacchetta una o più frasi in un chunk fino a un budget di caratteri obiettivo. Smette di tagliare a metà parola. Taglia comunque a metà paragrafo e a metà sezione. È il default di molte prime pipeline RAG e una scelta ragionevole per la prosa senza altra struttura.

### Split ricorsivo

La strategia gerarchica resa popolare dalle librerie dell'era 2023. Prova a dividere prima sul separatore più forte (doppio a capo, paragrafo), ripiega sul successivo (a capo singolo), poi sulle frasi, poi sui caratteri. La ricorsione termina quando il chunk rientra nel budget. È forte sui documenti con struttura incoerente perché si adatta regione per regione.

### Clustering semantico

Fai l'embedding di ogni frase. Raggruppa le frasi contigue che condividono un centroide di argomento. Taglia ogni volta che la similarità corrente con il centroide scende sotto una soglia. I confini riflettono il significato, non i caratteri. Più lenta da costruire e dipendente dal modello di embedding, ma resistente ai documenti che cambiano argomento dentro un paragrafo.

### Header markdown strutturali

Per i documenti con struttura esplicita (markdown, reStructuredText, sezioni numerate in stile RFC), taglia ai confini degli heading. Ogni chunk diventa l'heading più tutto ciò che sta sotto fino al heading successivo dello stesso livello o superiore. Chunk più piccoli per argomento, ma disponibile solo quando il corpus è ben formato.

### Come il recall@k misura la scelta dei confini

Una query etichettata gold porta con sé gli offset di carattere esatti dello span di risposta dentro il documento sorgente. Dopo il chunking, ti chiedi: uno qualsiasi dei top-k chunk restituiti dal retriever si sovrappone allo span gold? Se sì, il recall@k per quella query è 1. Se no, è 0. Si fa la media sull'insieme di query. Esegui la stessa valutazione per ogni strategia e la dispersione ti mostra quale politica dei confini sopravvive al corpus che hai.

```figure
ci-chunk-boundaries
```

## Costruiscilo

`code/main.py` implementa:

- `fixed_window(text, size, overlap)` - la baseline.
- `sentence_chunks(text, target)` - semplice impacchettatore di frasi.
- `recursive_split(text, separators, target)` - ricorsione gerarchica.
- `semantic_chunks(text, similarity_threshold)` - clustering basato su centroidi sopra un embedding mock deterministico.
- `structural_markdown(text)` - splitter che riconosce gli header.
- `mock_embed(text, dim)` - un embedding basato su hash così il ciclo gira offline.
- `DenseIndex` - la stessa forma usata nella lezione sul retrieval ibrido della Track B della Phase 19.
- `eval_recall(strategy, corpus, queries, k)` - il ciclo di confronto.
- Un `main()` che esegue ogni strategia sul corpus fixture e stampa una tabella di recall@k.

Eseguilo:

```bash
python3 code/main.py
npx tsx code/main.ts
```

L'output è una piccola tabella con una riga per strategia e una colonna per k. Le frasi perdono sulla fixture strutturata. Structural-markdown vince sulla fixture markdown. Recursive regge bene sulla fixture mista perché la ricorsione si adatta. Il clustering semantico vince sulla fixture di prosa, dove non ci sono indizi strutturali utili.

## Modalità di fallimento che la tabella non nasconderà

**Frasi orfane.** L'impacchettamento per frasi produce chunk a cui manca la frase di argomento. L'embedding punta poi al cluster sbagliato.

**Tagli a metà simbolo.** La finestra fissa dentro codice o YAML spezza un identificatore a metà. Le due metà producono embedding rumorosi.

**Chunk con solo l'header.** Structural markdown emette un chunk che contiene solo `## Title`. Filtrali o allega il primo paragrafo del chunk successivo.

**Deriva semantica.** Il clustering semantico taglia troppo poco quando il corpus è uniformemente sul tema. Un chunk di 5000 caratteri impacchetta molte risposte specifiche in un unico embedding diffuso. Combina il semantico con un tetto rigido di caratteri.

**Embedding obsoleti.** Il clustering semantico usa un modello di embedding. Se cambi il modello, cambi anche i chunk. Fissa il modello di chunking separatamente dal modello di retrieval oppure ricostruisci l'indice insieme.

## Scegliere un default senza eseguire il benchmark

Tre proprietà decidono il chunker di default per un nuovo corpus.

| Proprietà | Valore | Default |
|----------|-------|---------|
| Tipo di documento | Prosa senza struttura | Split ricorsivo, target 800 |
| Tipo di documento | Markdown / RFC / documentazione API | Structural markdown |
| Tipo di documento | Codice | Consapevole dell'AST (fuori ambito; vedi Phase 19 lesson 02) |
| Lunghezza dei paragrafi | Lunghi, argomento singolo | Frasi, target 500 |
| Lunghezza dei paragrafi | Brevi, argomenti misti | Semantico, soglia 0.6 |

Nel dubbio, scegli lo split ricorsivo. È la baseline a strategia singola più forte.

## Usalo

Pattern di produzione:

- Esegui l'eval prima di rilasciare una nuova pipeline; non fidarti della strategia che la tua libreria usa di default.
- Rieseguila ogni volta che cambi il modello di embedding o il mix del corpus; il vincitore dipende dal corpus.
- Salva il nome della strategia nei metadati di ogni chunk, così potrai attribuire le regressioni in seguito.

## Mettilo in produzione

Il sistema RAG end-to-end della Track F nella lezione 69 usa come primo stadio il chunker scelto qui. L'harness di eval della lezione 68 legge il recall@k dalla stessa forma che `eval_recall` restituisce in questa lezione. Scegli la strategia che vince sul tuo corpus e passala a valle.

## Esercizi

1. Aggiungi una sesta strategia: finestra a token usando `tiktoken` invece dei conteggi di caratteri. Confrontala con la finestra fissa sulla stessa fixture.
2. Inietta una frazione del 30 percento di blocchi di codice nella fixture di prosa. Riesegui la tabella. Spiega perché ogni strategia tranne structural markdown perde recall.
3. Sostituisci l'embedding deterministico con quello del provider reale del tuo progetto. Misura la variazione di recall del clustering semantico. Riporta se la dispersione tra le strategie si allarga o si restringe.
4. Aggiungi un campo `summary` per chunk: una descrizione del centroide in una frase. Riesegui l'eval con il summary aggiunto al corpo del chunk. Misura l'aumento di recall.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Recall@k | "Abbiamo preso il chunk giusto?" | Frazione di query in cui uno qualsiasi dei top-k chunk si sovrappone allo span di risposta gold |
| Chunk overlap | "Finestra scorrevole" | Reinclude gli ultimi N caratteri del chunk precedente nel chunk successivo |
| Splitter strutturale | "Chunk consapevoli degli header" | Taglia ai confini H1/H2/H3; il testo dell'heading fa parte del chunk |
| Chunker semantico | "Chunk consapevoli dell'argomento" | Fa l'embedding delle frasi, raggruppa per similarità al centroide, taglia sulla deriva |
| Deriva del centroide | "Cambio di argomento" | La similarità coseno tra la media corrente e la frase successiva scende oltre una soglia |

## Letture consigliate

- [LongRAG: Enhancing Retrieval-Augmented Generation with Long-context LLMs (arXiv 2406.15319)](https://arxiv.org/abs/2406.15319)
- [Anthropic, Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
- [LlamaIndex, Chunking strategies for production RAG](https://docs.llamaindex.ai/en/stable/optimizing/production_rag/)
- Phase 11 lesson 06 - fondamenti del RAG
- Phase 11 lesson 07 - RAG avanzato
- Phase 19 lesson 65 - retrieval ibrido che ordina i chunk prodotti qui
- Phase 19 lesson 68 - l'harness di eval che valuta in produzione la scelta della strategia
