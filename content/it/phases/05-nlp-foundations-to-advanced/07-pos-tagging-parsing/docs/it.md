# POS Tagging e parsing sintattico

> La grammatica è stata fuori moda per un po'. Poi ogni pipeline LLM ha avuto bisogno di validare l'estrazione strutturata, ed è tornata.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 01 (Text Processing), Phase 2 · 14 (Naive Bayes)
**Time:** ~45 minutes

## Il problema

La lezione 01 prometteva che la lemmatizzazione ha bisogno di un tag di part-of-speech. Senza sapere che `running` è un verbo, un lemmatizzatore non può ridurlo a `run`. Senza sapere che `better` è un aggettivo, non può ridurlo a `good`.

Quella promessa nascondeva un intero sotto-campo. Il part-of-speech tagging assegna categorie grammaticali. Il parsing sintattico ricostruisce la struttura ad albero della frase: quale parola modifica quale, quale verbo regge quali argomenti. L'NLP classico ha passato vent'anni a raffinare entrambi. Poi il deep learning li ha ridotti a un compito di classificazione dei token sopra un transformer pre-addestrato, e la comunità di ricerca è passata oltre.

Non la comunità applicata. Ogni pipeline di estrazione strutturata usa ancora POS e alberi di dipendenza sotto il cofano. Il JSON generato da un LLM viene validato rispetto a vincoli grammaticali. I sistemi di question answering scompongono le query usando i dependency parse. I valutatori di qualità della traduzione automatica controllano l'allineamento degli alberi di parsing.

Vale la pena conoscerlo. Questa lezione presenta i tagset, le baseline e il punto in cui smetti di implementare da zero e chiami spaCy.

## Il concetto

Il **POS tagging** etichetta ogni token con una categoria grammaticale. Il tagset del **Penn Treebank (PTB)** è il default per l'inglese. 36 tag con distinzioni che al lettore occasionale sembrano pignole: `NN` nome singolare, `NNS` nome plurale, `NNP` nome proprio singolare, `VBD` verbo al passato, `VBZ` verbo alla terza persona singolare del presente, e così via. Il tagset **Universal Dependencies (UD)** è più grossolano (17 tag) e indipendente dalla lingua; è diventato il default per il lavoro cross-linguistico.

```
The/DET cats/NOUN were/AUX running/VERB at/ADP 3pm/NOUN ./PUNCT
```

Il **parsing sintattico** produce un albero. Due stili principali:

- **Constituency parsing.** Sintagmi nominali, verbali e preposizionali si annidano l'uno nell'altro. L'output è un albero di categorie non terminali (NP, VP, PP) con le parole come foglie.
- **Dependency parsing.** Ogni parola ha un'unica parola testa da cui dipende, etichettata con una relazione grammaticale. L'output è un albero in cui ogni arco è una tripla (testa, dipendente, relazione).

Il dependency parsing ha vinto negli anni 2010 perché si generalizza bene tra le lingue, soprattutto quelle con ordine libero delle parole.

```
running is ROOT
cats is nsubj of running
were is aux of running
at is prep of running
3pm is pobj of at
```

```figure
pos-tagger
```

```figure
dependency-arcs
```

## Costruiscilo

### Passo 1: baseline del tag più frequente

Il POS tagger più stupido che funzioni. Per ogni parola, predici il tag che ha avuto più spesso nell'addestramento.

```python
from collections import Counter, defaultdict


def train_mft(train_examples):
    word_tag_counts = defaultdict(Counter)
    all_tags = Counter()
    for tokens, tags in train_examples:
        for token, tag in zip(tokens, tags):
            word_tag_counts[token.lower()][tag] += 1
            all_tags[tag] += 1
    word_best = {w: c.most_common(1)[0][0] for w, c in word_tag_counts.items()}
    default_tag = all_tags.most_common(1)[0][0]
    return word_best, default_tag


def predict_mft(tokens, word_best, default_tag):
    return [word_best.get(t.lower(), default_tag) for t in tokens]
```

Sul corpus Brown questa baseline arriva a ~85% di accuratezza. Non è buona, ma è il pavimento sotto cui nessun modello serio dovrebbe scendere.

### Passo 2: tagger HMM a bigrammi

Modella la probabilità congiunta della sequenza:

```math
P(\text{tags}, \text{words}) = \prod_i P(\text{tag}_i \mid \text{tag}_{i-1}) \cdot P(\text{word}_i \mid \text{tag}_i)
```

Due tabelle: probabilità di transizione (tag dato il tag precedente), probabilità di emissione (parola dato il tag). Stima entrambe dai conteggi con smoothing di Laplace. Decodifica con Viterbi (programmazione dinamica sul reticolo dei tag).

```python
import math


def train_hmm(train_examples, alpha=0.01):
    transitions = defaultdict(Counter)
    emissions = defaultdict(Counter)
    tags = set()
    vocab = set()

    for tokens, ts in train_examples:
        prev = "<BOS>"
        for token, tag in zip(tokens, ts):
            transitions[prev][tag] += 1
            emissions[tag][token.lower()] += 1
            tags.add(tag)
            vocab.add(token.lower())
            prev = tag
        transitions[prev]["<EOS>"] += 1

    return transitions, emissions, tags, vocab


def log_prob(table, given, key, smooth_denom, alpha):
    return math.log((table[given].get(key, 0) + alpha) / smooth_denom)


def viterbi(tokens, transitions, emissions, tags, vocab, alpha=0.01):
    tags_list = list(tags)
    n = len(tokens)
    V = [[0.0] * len(tags_list) for _ in range(n)]
    back = [[0] * len(tags_list) for _ in range(n)]

    for j, tag in enumerate(tags_list):
        em_denom = sum(emissions[tag].values()) + alpha * (len(vocab) + 1)
        tr_denom = sum(transitions["<BOS>"].values()) + alpha * (len(tags_list) + 1)
        tr = log_prob(transitions, "<BOS>", tag, tr_denom, alpha)
        em = log_prob(emissions, tag, tokens[0].lower(), em_denom, alpha)
        V[0][j] = tr + em
        back[0][j] = 0

    for i in range(1, n):
        for j, tag in enumerate(tags_list):
            em_denom = sum(emissions[tag].values()) + alpha * (len(vocab) + 1)
            em = log_prob(emissions, tag, tokens[i].lower(), em_denom, alpha)
            best_prev = 0
            best_score = -1e30
            for k, prev_tag in enumerate(tags_list):
                tr_denom = sum(transitions[prev_tag].values()) + alpha * (len(tags_list) + 1)
                tr = log_prob(transitions, prev_tag, tag, tr_denom, alpha)
                score = V[i - 1][k] + tr + em
                if score > best_score:
                    best_score = score
                    best_prev = k
            V[i][j] = best_score
            back[i][j] = best_prev

    last_best = max(range(len(tags_list)), key=lambda j: V[n - 1][j])
    path = [last_best]
    for i in range(n - 1, 0, -1):
        path.append(back[i][path[-1]])
    return [tags_list[j] for j in reversed(path)]
```

L'HMM a bigrammi su Brown arriva a ~93% di accuratezza. Il salto dall'85% al 93% è dovuto soprattutto alle probabilità di transizione: il modello impara che `DET NOUN` è comune e `NOUN DET` è raro.

### Passo 3: perché i tagger moderni fanno meglio

Le probabilità di transizione + emissione sono locali. Non riescono a cogliere che `saw` è un nome in "I bought a saw" ma un verbo in "I saw the movie." Un CRF con feature arbitrarie (suffisso, forma della parola, parola prima e dopo, la parola stessa) arriva a ~97%. Un BiLSTM-CRF o un transformer arriva a ~98%+.

Il tetto su questo compito è fissato dal disaccordo tra annotatori. Gli annotatori umani concordano circa il 97% delle volte sul Penn Treebank. I modelli oltre il 98% probabilmente fanno overfitting sul test set.

### Passo 4: schizzo del dependency parsing

Il dependency parsing completo da zero è fuori ambito; la trattazione canonica da manuale è in Jurafsky e Martin. Due famiglie classiche da conoscere:

- I parser **transition-based** (arc-eager, arc-standard) agiscono come un parser shift-reduce: leggono i token, li spingono su una pila e applicano azioni di reduce che creano archi. La decodifica greedy è veloce. L'implementazione classica è MaltParser. La versione neurale moderna: il parser transition-based di Chen e Manning.
- I parser **graph-based** (algoritmo di Eisner, biaffine di Dozat-Manning) assegnano un punteggio a ogni possibile arco testa-dipendente e scelgono l'albero di copertura massimo. Più lenti ma più accurati.

Per la maggior parte del lavoro applicato, chiama spaCy:

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("The cats were running at 3pm.")
for token in doc:
    print(f"{token.text:10s} tag={token.tag_:5s} pos={token.pos_:6s} dep={token.dep_:10s} head={token.head.text}")
```

```
The        tag=DT    pos=DET    dep=det        head=cats
cats       tag=NNS   pos=NOUN   dep=nsubj      head=running
were       tag=VBD   pos=AUX    dep=aux        head=running
running    tag=VBG   pos=VERB   dep=ROOT       head=running
at         tag=IN    pos=ADP    dep=prep       head=running
3pm        tag=NN    pos=NOUN   dep=pobj       head=at
.          tag=.     pos=PUNCT  dep=punct      head=running
```

Leggi la colonna `dep` dal basso verso l'alto e la struttura grammaticale della frase viene fuori da sola.

## Usalo

Ogni libreria NLP di produzione include parser POS e di dipendenza come parte di una pipeline standard.

- **spaCy** (`en_core_web_sm` / `md` / `lg` / `trf`). Veloce, accurato, integrato con tokenizzazione + NER + lemmatizzazione. `token.tag_` (Penn), `token.pos_` (UD), `token.dep_` (relazione di dipendenza).
- **Stanford NLP (stanza)**. L'erede di CoreNLP di Stanford. Stato dell'arte su più di 60 lingue.
- **trankit**. Basato su transformer, buona accuratezza UD.
- **NLTK**. `pos_tag`. Utilizzabile, lento, più datato. Va bene per la didattica.

### Dove conta ancora nel 2026

- **Lemmatizzazione.** La lezione 01 ha bisogno del POS per lemmatizzare correttamente. Sempre.
- **Estrazione strutturata dagli output degli LLM.** Valida che una frase generata rispetti i vincoli grammaticali (ad es. accordo soggetto-verbo, modificatori richiesti).
- **Sentiment basato sugli aspetti.** I dependency parse ti dicono quale aggettivo modifica quale nome.
- **Comprensione delle query.** "movies directed by Wes Anderson starring Bill Murray" si scompone in vincoli strutturati tramite il parse.
- **Trasferimento cross-linguistico.** I tag UD e le relazioni di dipendenza sono indipendenti dalla lingua, e permettono un'analisi strutturata zero-shot di nuove lingue.
- **Pipeline a basso calcolo.** Se non puoi distribuire un transformer, POS + dependency parse + gazetteer ti porta sorprendentemente lontano.

## Mettilo in produzione

Salva come `outputs/skill-grammar-pipeline.md`:

```markdown
---
name: grammar-pipeline
description: Design a classical POS + dependency pipeline for a downstream NLP task.
version: 1.0.0
phase: 5
lesson: 07
tags: [nlp, pos, parsing]
---

Given a downstream task (information extraction, rewrite validation, query decomposition, lemmatization), you output:

1. Tagset to use. Penn Treebank for English-only legacy pipelines, Universal Dependencies for multilingual or cross-lingual.
2. Library. spaCy for most production, stanza for academic-grade multilingual, trankit for highest UD accuracy. Name the specific model ID.
3. Integration pattern. Show the 3-5 lines that call the library and consume the needed attributes (`.pos_`, `.dep_`, `.head`).
4. Failure mode to test. Noun-verb ambiguity (`saw`, `book`, `can`) and PP-attachment ambiguity are the classical traps. Sample 20 outputs and eyeball.

Refuse to recommend rolling your own parser. Building parsers from scratch is a research project, not an application task. Flag any pipeline that consumes POS tags without handling lowercase/uppercase variants as fragile.
```

## Esercizi

1. **Facile.** Usando la baseline del tag più frequente su un piccolo corpus taggato (ad es. il sottoinsieme Brown di NLTK), misura l'accuratezza su frasi di test. Verifica il risultato di ~85%.
2. **Medio.** Addestra l'HMM a bigrammi qui sopra e riporta precision/recall per tag. Quali tag confonde di più l'HMM?
3. **Difficile.** Usa il dependency parse di spaCy per estrarre triple soggetto-verbo-oggetto da un campione di 1000 frasi. Valuta su 50 triple etichettate a mano. Documenta dove l'estrazione fallisce (spesso passive, coordinazioni e soggetti sottintesi).

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| POS tag | Il tipo della parola | Categoria grammaticale. PTB ne ha 36; UD ne ha 17. |
| Penn Treebank | Tagset standard | Specifico per l'inglese. Tempi verbali e numero dei nomi a grana fine. |
| Universal Dependencies | Tagset multilingue | Più grossolano del PTB; neutro rispetto alla lingua; default per il lavoro cross-linguistico. |
| Dependency parse | Albero della frase | Ogni parola ha una testa, ogni arco ha una relazione grammaticale. |
| Viterbi | Programmazione dinamica | Trova la sequenza di tag a probabilità massima date emissioni e transizioni. |

## Letture consigliate

- [Jurafsky and Martin — Speech and Language Processing, chapters 8 and 18](https://web.stanford.edu/~jurafsky/slp3/) — la trattazione canonica da manuale di POS e parsing.
- [Universal Dependencies project](https://universaldependencies.org/) — il tagset cross-linguistico e la raccolta di treebank usati da ogni parser multilingue.
- [spaCy linguistic features guide](https://spacy.io/usage/linguistic-features) — riferimento pratico per ogni attributo esposto su `Token`.
- [Chen and Manning (2014). A Fast and Accurate Dependency Parser using Neural Networks](https://nlp.stanford.edu/pubs/emnlp2014-depparser.pdf) — il paper che ha portato i parser neurali nel mainstream.
