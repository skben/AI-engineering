# Sistemi di question answering

> Tre sistemi hanno dato forma al QA moderno. Quello estrattivo trovava gli span. Quello potenziato dal recupero li ancorava ai documenti. Quello generativo produceva le risposte. Ogni assistente AI moderno è un misto dei tre.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 11 (Machine Translation), Phase 5 · 10 (Attention Mechanism)
**Time:** ~75 minutes

## Il problema

Un utente scrive "When did the first iPhone launch?" e si aspetta "June 29, 2007". Non "La storia di Apple è lunga e varia". Non un "2007" isolato, senza una frase intorno. Una risposta diretta, ancorata alle fonti e corretta.

Nell'ultimo decennio tre architetture hanno dominato il QA (question answering).

- **QA estrattivo.** Data una domanda e un passaggio che sicuramente contiene la risposta, trova gli indici di inizio e fine dello span della risposta nel passaggio. SQuAD è il benchmark canonico.
- **QA open-domain.** Il passaggio non è dato. Prima recuperi il passaggio rilevante, poi estrai o generi una risposta. È la base di ogni pipeline RAG di oggi.
- **QA generativo / closed-book.** Un large language model risponde dalla sua memoria parametrica. Nessun recupero. È il più veloce in inferenza e il meno affidabile sui fatti.

La tendenza nel 2026 è ibrida: recuperi i pochi passaggi migliori, poi chiedi con un prompt a un modello generativo di rispondere basandosi su quei passaggi. Questo è RAG, e la lezione 14 tratta a fondo la metà dedicata al recupero. Questa lezione costruisce la metà dedicata al QA.

## Il concetto

![Architetture di QA: estrattiva, potenziata dal recupero, generativa](../assets/qa.svg)

**Estrattivo.** Codifichi domanda e passaggio insieme con un transformer (famiglia BERT). Addestri due teste che predicono gli indici dei token di inizio e fine della risposta. La loss è la cross-entropy sulle posizioni valide. L'output è uno span del passaggio. Non produce mai allucinazioni (per costruzione) e non gestisce mai domande a cui il passaggio non può rispondere (sempre per costruzione).

**Potenziato dal recupero (RAG).** Due fasi. Prima un retriever trova i primi `k` passaggi di un corpus. Poi un reader (estrattivo o generativo) produce la risposta usando quei passaggi. La separazione tra retriever e reader permette di addestrarli e valutarli in modo indipendente. Il RAG moderno spesso aggiunge un reranker tra i due.

**Generativo.** Un LLM solo decoder (GPT, Claude, Llama) risponde a partire dai pesi appresi. Nessuna fase di recupero. Eccellente sulla conoscenza comune, disastroso sui fatti rari o recenti. Il tasso di allucinazione è inversamente correlato alla frequenza del fatto nei dati di pre-addestramento.

```figure
qa-span
```

## Costruiscilo

### Passo 1: QA estrattivo con un modello pre-addestrato

```python
from transformers import pipeline

qa = pipeline("question-answering", model="deepset/roberta-base-squad2")

passage = (
    "Apple Inc. released the first iPhone on June 29, 2007. "
    "The device was announced by Steve Jobs at Macworld in January 2007."
)
question = "When was the first iPhone released?"

answer = qa(question=question, context=passage)
print(answer)
```

```python
{'score': 0.98, 'start': 57, 'end': 70, 'answer': 'June 29, 2007'}
```

`deepset/roberta-base-squad2` è addestrato su SQuAD 2.0, che include domande senza risposta. Per impostazione predefinita, la pipeline `question-answering` restituisce lo span con lo score più alto anche quando vince lo score nullo del modello: *non* restituisce automaticamente una risposta vuota. Per ottenere un comportamento esplicito di "nessuna risposta", passa `handle_impossible_answer=True` alla chiamata della pipeline: a quel punto la pipeline restituisce una risposta vuota solo quando lo score nullo supera lo score di ogni span. In entrambi i casi controlla sempre il campo `score`.

### Passo 2: una pipeline potenziata dal recupero (bozza)

```python
from sentence_transformers import SentenceTransformer
import numpy as np

encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

corpus = [
    "Apple Inc. released the first iPhone on June 29, 2007.",
    "Macworld 2007 featured the iPhone announcement by Steve Jobs.",
    "Android launched in 2008 as Google's mobile operating system.",
    "The first iPod was released in 2001.",
]
corpus_embeddings = encoder.encode(corpus, normalize_embeddings=True)


def retrieve(question, top_k=2):
    q_emb = encoder.encode([question], normalize_embeddings=True)
    sims = (corpus_embeddings @ q_emb.T).squeeze()
    order = np.argsort(-sims)[:top_k]
    return [corpus[i] for i in order]


def answer(question):
    passages = retrieve(question, top_k=2)
    combined = " ".join(passages)
    return qa(question=question, context=combined)


print(answer("When was the first iPhone released?"))
```

Pipeline a due fasi. Un retriever denso (Sentence-BERT) trova i passaggi rilevanti per similarità semantica. Un reader estrattivo (RoBERTa-SQuAD) estrae lo span della risposta dai migliori passaggi concatenati. Funziona su corpus piccoli. Per un corpus da un milione di documenti usa FAISS o un database vettoriale.

### Passo 3: generativo con RAG

```python
def rag_generate(question, llm):
    passages = retrieve(question, top_k=3)
    prompt = f"""Context:
{chr(10).join('- ' + p for p in passages)}

Question: {question}

Answer using only the context above. If the context does not contain the answer, say "I don't know."
"""
    return llm(prompt)
```

Lo schema del prompt conta. Dire esplicitamente al modello di basarsi sul contesto e di rispondere "I don't know" quando il contesto non basta riduce il tasso di allucinazione del 40-60% rispetto a un prompt ingenuo. Schemi più elaborati aggiungono citazioni, score di confidenza ed estrazione strutturata.

### Passo 4: una valutazione che rispecchi il mondo reale

SQuAD usa **Exact Match (EM)** e **F1 a livello di token**. EM è una corrispondenza rigorosa dopo la normalizzazione (minuscole, rimozione della punteggiatura, rimozione degli articoli): o la predizione corrisponde esattamente, o lo score è 0. F1 si calcola sulla sovrapposizione di token tra predizione e riferimento e dà un credito parziale. Entrambe sottovalutano le parafrasi: "June 29, 2007" contro "June 29th, 2007" di solito ottiene 0 di EM (l'ordinale rompe la normalizzazione), ma guadagna comunque un F1 consistente grazie ai token in comune.

Per il QA in produzione:

- **Accuratezza della risposta** (giudicata da un LLM o da persone, perché le metriche non colgono l'equivalenza semantica).
- **Accuratezza delle citazioni.** Il passaggio citato supporta davvero la risposta? È banale da verificare automaticamente con un confronto di stringhe tra le citazioni generate e i passaggi recuperati.
- **Calibrazione del rifiuto.** Quando la risposta non è nei passaggi recuperati, il sistema dice correttamente "I don't know"? Misura il tasso di falsa sicurezza.
- **Recall del recupero.** Prima di valutare il reader, misura se il retriever porta il passaggio giusto tra i primi `k`. Un reader non può rimediare a un passaggio mancante.

### RAGAS: il framework di eval per la produzione nel 2026

`RAGAS` è costruito apposta per i sistemi RAG ed è la scelta predefinita in produzione nel 2026. Valuta quattro dimensioni senza bisogno di riferimenti gold:

- **Faithfulness (fedeltà).** Ogni affermazione della risposta viene dal contesto recuperato? Si misura con l'implicazione basata su NLI. È la tua metrica principale per le allucinazioni.
- **Answer relevance (pertinenza della risposta).** La risposta affronta la domanda? Si misura generando domande ipotetiche a partire dalla risposta e confrontandole con la domanda reale.
- **Context precision (precisione del contesto).** Dei chunk recuperati, quale frazione era davvero rilevante? Precisione bassa = rumore nel prompt.
- **Context recall (recall del contesto).** L'insieme recuperato conteneva tutte le informazioni necessarie? Recall bassa = il reader non può riuscire.

Lo scoring senza riferimenti ti permette di valutare sul traffico reale di produzione senza risposte gold curate a mano. Aggiungi sopra un LLM come giudice per le domande aperte, dove le metriche di corrispondenza esatta sono inutili.

`pip install ragas`. Collega il tuo retriever + reader. Ottieni quattro valori scalari per query. Imposta allarmi sulle regressioni.

## Usalo

Lo stack del 2026.

| Caso d'uso | Consigliato |
|---------|-------------|
| Dato un passaggio, trovare lo span della risposta | `deepset/roberta-base-squad2` |
| Su un corpus fisso, closed-book non accettabile | RAG: retriever denso + LLM come reader |
| In tempo reale su un archivio di documenti | RAG con retriever ibrido (BM25 + denso) + reranker (lezione 14) |
| QA conversazionale (domande di follow-up) | LLM con cronologia della conversazione + RAG a ogni turno |
| Domini altamente fattuali e regolamentati | Estrattivo su un corpus autorevole; mai solo generativo |

Nel 2026 il QA estrattivo è passato di moda, perché RAG con gli LLM copre più casi. Viene però ancora usato nei contesti in cui serve la citazione letterale: ricerca giuridica, compliance normativa, strumenti di audit.

## Mettilo in produzione

Salva come `outputs/skill-qa-architect.md`:

```markdown
---
name: qa-architect
description: Choose QA architecture, retrieval strategy, and evaluation plan.
version: 1.0.0
phase: 5
lesson: 13
tags: [nlp, qa, rag]
---

Given requirements (corpus size, question type, factuality constraint, latency budget), output:

1. Architecture. Extractive, RAG with extractive reader, RAG with generative reader, or closed-book LLM. One-sentence reason.
2. Retriever. None, BM25, dense (name the encoder), or hybrid.
3. Reader. SQuAD-tuned model, LLM by name, or "domain-fine-tuned DistilBERT."
4. Evaluation. EM + F1 for extractive benchmarks; answer accuracy + citation accuracy + refusal calibration for production. Name what you are measuring and how you are measuring it.

Refuse closed-book LLM answers for regulatory or compliance-sensitive questions. Refuse any QA system without a retrieval-recall baseline (you cannot evaluate the reader without knowing the retriever surfaced the right passage). Flag questions that require multi-hop reasoning as needing specialized multi-hop retrievers like HotpotQA-trained systems.
```

## Esercizi

1. **Facile.** Prepara la pipeline estrattiva SQuAD vista sopra su 10 passaggi di Wikipedia. Scrivi a mano 10 domande. Misura quante volte la risposta è corretta. Se passaggi e domande sono puliti, dovresti vederne corrette 7-9.
2. **Medio.** Aggiungi un classificatore di rifiuto. Quando lo score del miglior risultato recuperato è sotto una soglia (per esempio 0.3 di coseno), restituisci "I don't know" invece di chiamare il reader. Regola la soglia su un insieme tenuto da parte.
3. **Difficile.** Costruisci una pipeline RAG su un corpus di 10.000 documenti a tua scelta. Implementa il recupero ibrido (BM25 + denso) con fusione RRF (vedi la lezione 14). Misura l'accuratezza delle risposte con e senza il passaggio ibrido. Documenta quali tipi di domande ne beneficiano di più.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| QA estrattivo | Trovare lo span della risposta | Predire gli indici di inizio e fine della risposta all'interno di un passaggio dato. |
| QA open-domain | QA su un corpus | Nessun passaggio dato; bisogna prima recuperare e poi rispondere. |
| RAG | Recupera e poi genera | Retrieval-augmented generation. Pipeline retriever + reader. |
| SQuAD | Benchmark canonico | Stanford Question Answering Dataset. Metriche EM + F1. |
| Allucinazione | Risposta inventata | Output del reader non supportato dal contesto recuperato. |
| Calibrazione del rifiuto | Sapere quando tacere | Il sistema dice correttamente "I don't know" quando non è in grado di rispondere. |

## Letture consigliate

- [Rajpurkar et al. (2016). SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250) — il paper del benchmark.
- [Karpukhin et al. (2020). Dense Passage Retrieval for Open-Domain QA](https://arxiv.org/abs/2004.04906) — DPR, il retriever denso canonico per il QA.
- [Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) — il paper che ha dato il nome a RAG.
- [Gao et al. (2023). Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997) — una rassegna completa su RAG.
