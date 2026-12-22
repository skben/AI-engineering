# Topic modeling: LDA e BERTopic

> LDA: i documenti sono miscele di topic, i topic sono distribuzioni sulle parole. BERTopic: i documenti formano cluster nello spazio degli embedding, e i cluster sono i topic. Stesso obiettivo, scomposizioni diverse.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 02 (BoW + TF-IDF), Phase 5 · 03 (Word2Vec)
**Time:** ~45 minutes

## Il problema

Hai 10.000 ticket di assistenza clienti, 50.000 articoli di notizie o 200.000 tweet. Devi sapere di che cosa parla la raccolta senza leggerla. Non hai categorie etichettate. Non sai nemmeno quante categorie esistano.

Il topic modeling risponde a questa domanda senza supervisione. Gli dai un corpus e ottieni un piccolo insieme di topic coerenti e, per ogni documento, una distribuzione su quei topic.

Dominano due famiglie di algoritmi. LDA (2003) tratta ogni documento come una miscela di topic latenti e ogni topic come una distribuzione sulle parole. L'inferenza è bayesiana. È ancora usato in produzione quando servono assegnazioni di topic ad appartenenza mista e distribuzioni di probabilità spiegabili a livello di parola.

BERTopic (2020) codifica i documenti con BERT, riduce la dimensionalità con UMAP, raggruppa con HDBSCAN ed estrae le parole dei topic tramite un TF-IDF basato sulle classi. Vince sui testi brevi, sui social media e ovunque la similarità semantica conti più della sovrapposizione di parole. A ogni documento corrisponde un solo topic, e questo è un limite per i contenuti lunghi.

Questa lezione costruisce l'intuizione per entrambi e dice quale scegliere per un dato corpus.

## Il concetto

![Modello a miscela LDA e clustering BERTopic a confronto](../assets/topic-modeling.svg)

**La storia generativa di LDA.** Ogni topic è una distribuzione sulle parole. Ogni documento è una miscela di topic. Per generare una parola in un documento, campioni un topic dalla miscela del documento, poi campioni una parola dalla distribuzione di quel topic. L'inferenza inverte il processo: date le parole osservate, deduce la distribuzione dei topic per ogni documento e la distribuzione delle parole per ogni topic. I calcoli li fanno il collapsed Gibbs sampling o il variational Bayes.

Output principali di LDA:

- `doc_topic`: matrice `(n_docs, n_topics)`, ogni riga somma a 1 (la miscela di topic del documento).
- `topic_word`: matrice `(n_topics, vocab_size)`, ogni riga somma a 1 (la distribuzione delle parole del topic).

**La pipeline di BERTopic.**

1. Codifica ogni documento con un sentence transformer (per esempio `all-MiniLM-L6-v2`). Vettori a 384 dimensioni.
2. Riduci la dimensionalità con UMAP a circa 5 dimensioni. Gli embedding di BERT hanno troppe dimensioni per il clustering.
3. Raggruppa con HDBSCAN. È basato sulla densità, produce cluster di dimensione variabile e un'etichetta per gli "outlier".
4. Per ogni cluster, calcola il TF-IDF basato sulle classi sui documenti del cluster per estrarre le parole principali.

L'output è un topic per documento (più un'etichetta -1 per gli outlier). Facoltativamente, un'appartenenza morbida tramite il vettore di probabilità di HDBSCAN.

```figure
topic-drift
```

## Costruiscilo

### Passo 1: LDA con scikit-learn

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import numpy as np


def fit_lda(documents, n_topics=5, max_features=1000):
    cv = CountVectorizer(
        max_features=max_features,
        stop_words="english",
        min_df=2,
        max_df=0.9,
    )
    X = cv.fit_transform(documents)
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=50,
        learning_method="online",
    )
    doc_topic = lda.fit_transform(X)
    feature_names = cv.get_feature_names_out()
    return lda, cv, doc_topic, feature_names


def print_top_words(lda, feature_names, n_top=10):
    for idx, topic in enumerate(lda.components_):
        top_idx = np.argsort(-topic)[:n_top]
        words = [feature_names[i] for i in top_idx]
        print(f"topic {idx}: {' '.join(words)}")
```

Nota: le stopword vengono rimosse, min_df e max_df filtrano i termini rari e quelli onnipresenti, e si usa CountVectorizer (non TfidfVectorizer) perché LDA si aspetta conteggi grezzi.

### Passo 2: BERTopic (produzione)

```python
from bertopic import BERTopic

topic_model = BERTopic(
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    min_topic_size=15,
    verbose=True,
)

topics, probs = topic_model.fit_transform(documents)
info = topic_model.get_topic_info()
print(info.head(20))
valid_topics = info[info["Topic"] != -1]["Topic"].tolist()
for topic_id in valid_topics[:5]:
    print(f"topic {topic_id}: {topic_model.get_topic(topic_id)[:10]}")
```

Il filtro su `Topic != -1` scarta il contenitore degli outlier di BERTopic (i documenti che HDBSCAN non è riuscito a raggruppare). `min_topic_size` controlla la dimensione minima dei cluster di HDBSCAN; il valore predefinito della libreria BERTopic è 10. Questo esempio lo imposta esplicitamente a 15 per la scala della lezione. Per corpus con più di 10.000 documenti, aumentalo a 50 o 100.

### Passo 3: valutazione

Entrambi i metodi producono parole per ogni topic. La domanda è se quelle parole siano coerenti tra loro.

- **Coerenza dei topic (c_v).** Combina la NPMI (normalized pointwise mutual information) delle coppie di parole principali su contesti a finestra scorrevole, aggrega gli score in vettori per topic e confronta quei vettori con la similarità del coseno. Più alto è meglio. Usa `gensim.models.CoherenceModel` con `coherence="c_v"`.
- **Diversità dei topic.** Frazione di parole uniche tra le parole principali di tutti i topic. Più alto è meglio (i topic non si sovrappongono).
- **Ispezione qualitativa.** Leggi le parole principali di ogni topic. Descrivono qualcosa di reale? Il giudizio umano resta l'ultima linea di difesa.

## Quando scegliere l'uno o l'altro

| Situazione | Scelta |
|-----------|------|
| Testi brevi (tweet, recensioni, titoli) | BERTopic |
| Documenti lunghi con miscele di topic | LDA |
| Niente GPU / calcolo limitato | LDA o NMF |
| Servono distribuzioni multi-topic a livello di documento | LDA |
| Integrazione con LLM per etichettare i topic | BERTopic (supporto diretto) |
| Deploy su edge con risorse limitate | LDA |
| Massima coerenza semantica | BERTopic |

La considerazione pratica più importante è la lunghezza dei documenti. Gli embedding di BERT troncano; i conteggi di LDA funzionano su qualsiasi lunghezza. Per documenti più lunghi del contesto del modello di embedding, fai chunking + aggregazione oppure usa LDA.

## Usalo

Lo stack del 2026:

- **BERTopic.** La scelta predefinita per i testi brevi e per tutto ciò in cui conta la semantica.
- **`gensim.models.LdaModel`.** LDA classico per la produzione, maturo e collaudato.
- **`sklearn.decomposition.LatentDirichletAllocation`.** LDA semplice per gli esperimenti.
- **NMF.** Fattorizzazione di matrici non negative. Alternativa veloce a LDA, di qualità comparabile sui testi brevi.
- **Top2Vec.** Progettazione simile a BERTopic. Comunità più piccola, ma buono su alcuni benchmark.
- **FASTopic.** Più recente, più veloce di BERTopic su corpus molto grandi.
- **Etichettatura con LLM.** Esegui un clustering qualsiasi, poi chiedi con un prompt a un modello di dare un nome a ogni cluster.

## Mettilo in produzione

Salva come `outputs/skill-topic-picker.md`:

```markdown
---
name: topic-picker
description: Pick LDA or BERTopic for a corpus. Specify library, knobs, evaluation.
version: 1.0.0
phase: 5
lesson: 15
tags: [nlp, topic-modeling]
---

Given a corpus description (document count, avg length, domain, language, compute budget), output:

1. Algorithm. LDA / NMF / BERTopic / Top2Vec / FASTopic. One-sentence reason.
2. Configuration. Number of topics: `recommended = max(5, round(sqrt(n_docs)))`, clamped to 200 for corpora under 40,000 docs; permit >200 only when the corpus is genuinely large (>40k) and note the increased compute cost. `min_df` / `max_df` filters and embedding model for neural approaches also belong here.
3. Evaluation. Topic coherence (c_v) via `gensim.models.CoherenceModel`, topic diversity, and a 20-sample human read.
4. Failure mode to probe. For LDA, "junk topics" absorbing stopwords and frequent terms. For BERTopic, the -1 outlier cluster swallowing ambiguous documents.

Refuse BERTopic on documents longer than the embedding model's context window without a chunking strategy. Refuse LDA on very short text (tweets, reviews under 10 tokens) as coherence collapses. Flag any n_topics choice below 5 as likely wrong; flag >200 on corpora under 40k docs as likely over-splitting.
```

## Esercizi

1. **Facile.** Addestra LDA con 5 topic sul dataset 20 Newsgroups. Stampa le 10 parole principali per topic. Etichetta a mano ogni topic. L'algoritmo ha trovato le categorie reali?
2. **Medio.** Addestra BERTopic sullo stesso sottoinsieme di 20 Newsgroups. Confronta con LDA il numero di topic trovati, le parole principali e la coerenza qualitativa. Quale dei due fa emergere le categorie reali in modo più pulito?
3. **Difficile.** Calcola la coerenza c_v sia per LDA sia per BERTopic sul tuo corpus. Esegui ciascuno con 5, 10, 20 e 50 topic. Traccia il grafico della coerenza in funzione del numero di topic. Riporta quale metodo è più stabile al variare del numero di topic.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Topic | Un argomento di cui parla il corpus | Una distribuzione di probabilità sulle parole (LDA) o un cluster di documenti simili (BERTopic). |
| Appartenenza mista | Il documento ha più topic | LDA assegna a ogni documento una distribuzione su tutti i topic. |
| UMAP | Riduzione della dimensionalità | Manifold learning che preserva la struttura locale; usato in BERTopic. |
| HDBSCAN | Clustering per densità | Trova cluster di dimensione variabile; produce un'etichetta di "rumore" (-1) per gli outlier. |
| Coerenza c_v | Metrica di qualità dei topic | NPMI delle parole principali del topic su finestre scorrevoli, trasformata in vettori di contesto confrontati con la similarità del coseno. |

## Letture consigliate

- [Blei, Ng, Jordan (2003). Latent Dirichlet Allocation](https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf) — il paper di LDA.
- [Grootendorst (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure](https://arxiv.org/abs/2203.05794) — il paper di BERTopic.
- [Röder, Both, Hinneburg (2015). Exploring the Space of Topic Coherence Measures](https://svn.aksw.org/papers/2015/WSDM_Topic_Evaluation/public.pdf) — il paper che ha introdotto c_v e le misure affini.
- [Documentazione di BERTopic](https://maartengr.github.io/BERTopic/) — il riferimento per la produzione. Ottimi esempi.
