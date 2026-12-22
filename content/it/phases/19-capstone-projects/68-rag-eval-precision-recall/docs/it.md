# Valutazione RAG: precision, recall, MRR, nDCG, faithfulness, answer relevance

> Se non riesci a valutare nello stesso momento il recupero e la risposta, non puoi mettere il sistema in produzione. Le due cose non sono la stessa metrica, e lo stesso prompt fallisce su assi diversi.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 11 lessons 06 (RAG), 10 (evaluation); Phase 19 Track B foundations (lessons 20-29); Phase 19 lessons 64, 65, 66, 67
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Calcolare quattro metriche di recupero a partire dai qrels di riferimento: precision@k, recall@k, MRR (mean reciprocal rank) e nDCG@k.
- Calcolare due metriche sulla risposta: faithfulness (ogni affermazione è fondata sul contesto recuperato) e answer relevance (la risposta affronta la domanda).
- Costruire un file di qrels di prova (query, id dei documenti gold, testo della risposta gold) che la valutazione legge dall'inizio alla fine.
- Leggere i valori delle metriche per capire dove fallisce una pipeline: recupero, ranking, generazione o grounding.

## Il problema

Un sistema RAG ha almeno quattro componenti in movimento: chunker, retriever, reranker, generatore. Ognuno di essi può essere la causa di una risposta sbagliata. Senza metriche per ogni stadio voli alla cieca.

Un utente segnala una risposta sbagliata. È perché il chunker ha tagliato il tratto con la risposta? Perché il retriever non ha incluso il chunk nei top-k? Perché il reranker ha spinto il chunk giusto oltre la prima posizione? Perché il generatore ha ignorato il chunk e ha inventato qualcosa? Dalla sola risposta non puoi dirlo. Ti servono:

- Metriche di recupero per valutare ciò che è uscito dal retriever.
- Metriche di ranking per valutare in quale posizione dell'ordinamento si trovava il chunk giusto.
- La faithfulness per valutare se il generatore è rimasto dentro il contesto recuperato.
- L'answer relevance per valutare se la risposta affronta davvero la domanda.

Questa lezione costruisce tutte e sei le metriche su un file di qrels di prova. La valutazione è offline e deterministica; in produzione sostituisci l'LLM-as-judge fittizio con uno reale.

## Il concetto

```mermaid
flowchart LR
  Qrels[Qrels: query + gold docs + gold answer] --> Retriever[Retriever]
  Retriever --> Top[Top-K Docs]
  Top --> Retrieval[Precision/Recall/MRR/nDCG]
  Qrels --> Gen[Answer Generator]
  Top --> Gen
  Gen --> Answer[Generated Answer]
  Answer --> Faithful[Faithfulness]
  Top --> Faithful
  Answer --> Relevant[Answer Relevance]
  Qrels --> Relevant
```

### Precision@k

Tra i primi k documenti restituiti dal retriever, quale frazione appartiene all'insieme gold? Se il gold ha tre documenti e i top-3 ne contengono due giusti e uno sbagliato, la precision@3 è 2 / 3. Usa la precision quando un chunk recuperato irrilevante costa molto (il generatore spreca token su di esso, oppure il chunk inquina la risposta).

### Recall@k

Tra i documenti gold, quale frazione è nei primi k? Se il gold ha tre documenti e i top-5 li contengono tutti e tre, la recall@5 è 1.0. Usa la recall quando una risposta mancata costa molto (preferisci vedere un chunk sbagliato in più piuttosto che perdere del tutto il chunk con la risposta).

Nei sistemi RAG in produzione la metrica che si cita di solito è la recall@k. La generazione scarta senza fatica i chunk irrilevanti, ma non può inventare una risposta partendo da un chunk che non ha mai visto.

### MRR (Mean Reciprocal Rank)

Per ogni query, trova la posizione del primo documento rilevante nella lista ordinata. Il reciprocal rank è 1 / posizione. Poi si fa la media su tutto l'insieme di query. L'MRR è un riassunto in un solo numero di quanto bene il retriever mette la risposta migliore in cima.

L'MRR dà molto peso alla posizione 1. Una query in cui il documento gold è al rango 1 contribuisce con 1.0. Il rango 2 contribuisce con 0.5. Il rango 10 con 0.1. La metrica è dominata dalla parte alta della lista.

### nDCG@k

Normalized Discounted Cumulative Gain. La formula completa assegna un guadagno a ogni documento recuperato (spesso 1 se rilevante, 0 altrimenti), lo scala con il logaritmo della posizione, somma, e divide per il DCG ideale (il DCG che otterresti con un ordinamento perfetto). L'intervallo va da 0 a 1.

L'nDCG gestisce la rilevanza graduata: il gold può dire "il doc A vale 3, il doc B vale 2, il doc C vale 1". MRR e recall@k appiattiscono tutto su valori binari. Usa l'nDCG quando il corpus ha più documenti parzialmente rilevanti per ogni query.

### Faithfulness

Per ogni affermazione della risposta generata, controlla se è supportata dal contesto recuperato. L'implementazione standard usa un prompt LLM-as-judge che prende (affermazione, contesto) e restituisce sì o no. La metrica è la frazione di affermazioni che passano.

La faithfulness intercetta il caso in cui il generatore inventa contenuto. Anche se il retriever ha restituito i chunk giusti, un generatore che allucina è rotto. La faithfulness si chiama anche groundedness, support, attribution.

Questa lezione implementa la faithfulness con un giudice fittizio deterministico che controlla se i token di ogni affermazione si sovrappongono al contesto recuperato oltre una soglia. In produzione passi a una chiamata a un modello reale. La forma della metrica resta la stessa.

### Answer relevance

La risposta affronta davvero la domanda? La faithfulness chiede "la risposta è fondata sul contesto?". L'answer relevance chiede "la risposta è fondata sulla domanda?". Una risposta fedele ma fuori tema ottiene un punteggio alto di faithfulness e basso di relevance. Una risposta breve e in tema che ignora il contesto ottiene un punteggio alto di relevance e basso di faithfulness.

Anche qui l'implementazione standard usa un LLM-as-judge: prende (domanda, risposta) e chiede se la risposta affronta la domanda. Questa lezione implementa un sostituto basato su sovrapposizione di token più un giudice.

## I qrels di prova

```python
{
  "qid": "q1",
  "query": "what is the abort threshold for multipart uploads",
  "gold_doc_ids": ["d1", "d3"],
  "gold_answer_substring": "three failed parts",
  "graded_relevance": {"d1": 3, "d3": 2},
}
```

Ogni query contiene:
- la stringa della query,
- un insieme di id dei documenti gold (per precision / recall / MRR),
- un dizionario di rilevanza graduata (per l'nDCG),
- la sottostringa della risposta gold (conservata come metadato di riferimento in ogni qrel; in questa lezione la faithfulness si calcola giudicando le affermazioni estratte rispetto al contesto recuperato, non rispetto a questa sottostringa).

In produzione queste etichette le crei tu. Questa lezione include un fixture fatto a mano, così la valutazione funziona subito.

```figure
ci-rag-metric-ladder
```

## Costruiscilo

`code/main.py` implementa:

- `precision_at_k(retrieved, gold, k)` - la definizione letterale.
- `recall_at_k(retrieved, gold, k)` - la definizione letterale.
- `mean_reciprocal_rank(retrieved_list_of_lists, gold_list)` - la media sulle query.
- `ndcg_at_k(retrieved, graded_relevance, k)` - DCG / IDCG con guadagni binari o graduati.
- `extract_claims(answer)` - divide una risposta in affermazioni a forma di frase.
- `faithfulness(claims, context_texts, judge)` - frazione di affermazioni giudicate supportate.
- `answer_relevance(question, answer, judge)` - il giudice stabilisce se la risposta affronta la domanda.
- `MockJudge` - giudice deterministico basato sulla sovrapposizione di token, così la valutazione gira offline.
- `evaluate_pipeline(pipeline_fn, qrels, ks)` - l'orchestratore che esegue ogni metrica.
- Una demo che esegue tre varianti di pipeline (chunker di base, recupero ibrido, ibrido + rerank) sui qrels e stampa una tabella delle metriche.

Eseguilo:

```bash
python3 code/main.py
npx tsx code/main.ts
```

L'output mostra precision@k, recall@k, MRR, nDCG@k, faithfulness e answer relevance di ogni variante in un'unica tabella. La riga del recupero ibrido batte il chunker di base sulla recall; la riga con rerank batte l'ibrido sull'MRR.

## Leggere le metriche per diagnosticare i guasti

| Sintomo | Causa probabile | Cosa correggere |
|---------|-----------------|-----------------|
| Recall@k bassa, precision@k bassa | Il chunker ha tagliato la risposta o il retriever non riesce a trovarla | I confini del chunker (lezione 64) o la modalità del retriever (lezione 65) |
| Recall@k discreta, MRR bassa | Il chunk giusto è nei top-k ma non in posizione 1 | Il reranker (lezione 66) |
| MRR alta, faithfulness bassa | Il generatore inventa contenuto nonostante il contesto giusto | Il prompt di generazione; imponi di citare o rifiutare |
| Faithfulness alta, relevance bassa | La risposta è fondata ma fuori tema | Il query rewriter (lezione 67) o il prompt di generazione |
| Tutte e quattro alte, gli utenti si lamentano ancora | Il set di valutazione non è rappresentativo | Amplia i qrels con query reali degli utenti |

## Modi di fallire che la demo nasconde

**Bias dell'LLM-as-judge.** Un modello giudica i propri output più fedeli di quanto siano. Usa per il giudice una famiglia di modelli diversa da quella del generatore, oppure valuta a mano un campione.

**Qrels che invecchiano.** Le risposte gold si spostano al cambiare del corpus. Un documento che era gold per q1 a gennaio 2024 non è più la risposta giusta a ottobre 2024, perché il team ha rinominato la funzione. Pianifica una revisione trimestrale dei qrels.

**I micro-controlli di faithfulness non vedono le macro-affermazioni.** La faithfulness per singola frase può passare mentre la struttura complessiva della risposta induce in errore. Aggiungi una revisione qualitativa a campione sopra la metrica automatica.

**La recall@k nasconde i fallimenti per singola query.** Una recall media del 90% può nascondere il fatto che una classe di query manca sempre. Dividi i qrels per classe di query (letterale, parafrasata, multi-argomento) e riporta i risultati per ciascuna.

## Usalo

Pattern di produzione:

- Esegui la valutazione a ogni modifica del retriever o del generatore. Tratta una regressione della recall@k come un test fallito.
- Conserva la traccia delle metriche per ogni query. Quando un utente si lamenta, cerca il qrel corrispondente e verifica se il problema sarebbe stato intercettato.
- Organizza i qrels a livelli: un set smoke di 20 query che gira in CI; un set di regressione di 200 che gira ogni notte; un set approfondito di 2000 che gira ogni settimana.

## Mettilo in produzione

La lezione 69 collega l'intera pipeline (chunker, retriever, reranker, generatore) e fa girare questa valutazione sul sistema end-to-end.

## Esercizi

1. Aggiungi una quinta metrica di recupero: hit-rate@k. Confrontala con la recall@k. Spiega quando differiscono.
2. Implementa una faithfulness graduata: 0 (non supportata), 1 (parzialmente supportata), 2 (pienamente supportata). Aggiorna la metrica di conseguenza.
3. Sostituisci il giudice fittizio con una chiamata a un modello reale. Misura il disaccordo tra il giudice fittizio e quello reale sul fixture.
4. Aggiungi una suddivisione per classe di query ("literal", "paraphrased", "multi-topic"). Riporta le metriche per ciascuna.
5. Aggiungi una metrica di "lunghezza della risposta" e correlala con la faithfulness. Disegna la curva.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| Precision@k | "Hit rate sul recuperato" | Frazione dei top-k che sono gold |
| Recall@k | "Hit rate sul gold" | Frazione del gold presente nei top-k |
| MRR | "Posizione del primo successo" | Media di 1 / rango del primo documento rilevante |
| nDCG@k | "Qualità del ranking graduato" | DCG sui top-k diviso per il DCG ideale |
| Faithfulness | "Groundedness" | Frazione delle affermazioni della risposta supportate dal contesto recuperato |
| Answer relevance | "Ha affrontato la domanda?" | Se la risposta corrisponde all'intento della domanda |
| Qrels | "Etichette gold" | L'insieme etichettato di query con i relativi documenti e risposte gold |

## Letture consigliate

- Buckley, Voorhees, "Evaluating Evaluation Measure Stability", SIGIR 2000 - l'articolo canonico sulle metriche di ranking
- Jarvelin, Kekalainen, "Cumulated Gain-based Evaluation of IR Techniques" - l'articolo sull'nDCG
- [Ragas: Automated Evaluation of RAG Pipelines](https://docs.ragas.io)
- [Anthropic, Introducing Contextual Retrieval](https://www.anthropic.com/engineering/contextual-retrieval) - valuta il recupero con 1 meno recall@20
- Phase 11 lesson 10 - fondamenti del framework di valutazione
- Phase 19 lessons 64-67 - i componenti valutati qui
- Phase 19 lesson 69 - la pipeline end-to-end che questa valutazione giudica
