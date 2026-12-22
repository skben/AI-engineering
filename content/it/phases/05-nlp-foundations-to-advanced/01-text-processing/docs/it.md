# Elaborazione del testo: tokenizzazione, stemming, lemmatizzazione

> Il linguaggio è continuo. I modelli sono discreti. Il preprocessing è il ponte.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 2 · 14 (Naive Bayes)
**Time:** ~45 minutes

## Il problema

Un modello non sa leggere "The cats were running.". Legge numeri interi.

Ogni sistema NLP si apre con le stesse tre domande. Dove inizia una parola. Qual è la radice della parola. Come trattiamo "run", "running", "ran" come la stessa cosa quando serve, e come cose diverse quando non serve.

Sbaglia la tokenizzazione e il modello impara dalla spazzatura. Se il tuo tokenizer tratta `don't` come un token ma `do n't` come due, la distribuzione di addestramento si spacca. Se il tuo stemmer riduce `organization` e `organ` alla stessa radice, il topic modeling muore. Se il tuo lemmatizzatore ha bisogno del contesto della parte del discorso ma tu non glielo passi, i verbi vengono trattati come nomi.

Questa lezione costruisce da zero i tre passi di preprocessing, poi mostra come NLTK e spaCy fanno lo stesso lavoro, così puoi vedere i compromessi.

## Il concetto

Tre operazioni. Ognuna ha un compito e una modalità di fallimento.

La **tokenizzazione** divide una stringa in token. "Token" è volutamente vago, perché la granularità giusta dipende dal task. A livello di parola per l'NLP classico. A livello di subword per i transformer. A livello di carattere per le lingue senza spazi.

Lo **stemming** taglia i suffissi con delle regole. Veloce, aggressivo, stupido. `running -> run`. `organization -> organ`. Il secondo caso è la modalità di fallimento.

La **lemmatizzazione** riduce una parola alla sua forma di dizionario usando conoscenze grammaticali. Più lenta, accurata, richiede una tabella di lookup o un analizzatore morfologico. `ran -> run` (deve sapere che "ran" è il passato di "run"). `better -> good` (deve conoscere le forme comparative).

Regola pratica. Usa lo stemming quando conta la velocità e puoi tollerare rumore (indicizzazione per la ricerca, classificazione grossolana). Usa la lemmatizzazione quando conta il significato (question answering, ricerca semantica, qualsiasi cosa che l'utente leggerà).

```figure
edit-distance
```

## Costruiscilo

### Passo 1: un tokenizer di parole basato su regex

Il tokenizer utile più semplice divide sui caratteri non alfanumerici e tiene la punteggiatura come token a sé. Non è perfetto, non è definitivo, ma sta in una riga.

```python
import re

def tokenize(text):
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\sA-Za-z0-9]", text)
```

Tre pattern in ordine di precedenza. Parole con un apostrofo interno opzionale (`don't`, `it's`). Numeri puri. Qualsiasi singolo carattere non di spaziatura e non alfanumerico come token autonomo (punteggiatura).

```python
>>> tokenize("The cats weren't running at 3pm.")
['The', 'cats', "weren't", 'running', 'at', '3', 'pm', '.']
```

Modalità di fallimento da notare. `3pm` si divide in `['3', 'pm']` perché alterniamo tra sequenze di lettere e sequenze di cifre. Va abbastanza bene per la maggior parte dei task. URL, email e hashtag si rompono tutti. In produzione, aggiungi pattern specifici prima di quelli generali.

### Passo 2: uno stemmer di Porter (solo lo step 1a)

L'algoritmo di Porter completo ha cinque fasi di regole. Il solo step 1a copre i suffissi inglesi più frequenti e insegna lo schema.

```python
def stem_step_1a(word):
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("ies"):
        return word[:-2]
    if word.endswith("ss"):
        return word
    if word.endswith("s") and len(word) > 1:
        return word[:-1]
    return word
```

```python
>>> [stem_step_1a(w) for w in ["caresses", "ponies", "caress", "cats"]]
['caress', 'poni', 'caress', 'cat']
```

Leggi le regole dall'alto verso il basso. La regola `ies -> i` è il motivo per cui `ponies -> poni` e non `pony`. Il vero Porter ha uno step 1b che lo correggerebbe. Le regole competono. Vincono quelle che vengono prima. L'ordine conta più di ogni singola regola.

### Passo 3: un lemmatizzatore basato su lookup

La lemmatizzazione vera e propria richiede la morfologia. Una versione didattica gestibile usa una piccola tabella di lemmi e un fallback.

```python
LEMMA_TABLE = {
    ("running", "VERB"): "run",
    ("ran", "VERB"): "run",
    ("runs", "VERB"): "run",
    ("better", "ADJ"): "good",
    ("best", "ADJ"): "good",
    ("cats", "NOUN"): "cat",
    ("cat", "NOUN"): "cat",
    ("were", "VERB"): "be",
    ("was", "VERB"): "be",
    ("is", "VERB"): "be",
}

def lemmatize(word, pos):
    key = (word.lower(), pos)
    if key in LEMMA_TABLE:
        return LEMMA_TABLE[key]
    if pos == "VERB" and word.endswith("ing"):
        return word[:-3]
    if pos == "NOUN" and word.endswith("s"):
        return word[:-1]
    return word.lower()
```

```python
>>> lemmatize("running", "VERB")
'run'
>>> lemmatize("cats", "NOUN")
'cat'
>>> lemmatize("better", "ADJ")
'good'
>>> lemmatize("watched", "VERB")
'watched'
```

L'ultimo caso è il momento didattico chiave. `watched` non è nella nostra tabella e il nostro fallback gestisce solo `ing`. La vera lemmatizzazione copre `ed`, i verbi irregolari, gli aggettivi comparativi, i plurali con cambi di suono (`children -> child`). Per questo i sistemi in produzione usano WordNet, il morphologizer di spaCy o un analizzatore morfologico completo.

### Passo 4: collegali in pipeline

```python
def preprocess(text, pos_tagger=None):
    tokens = tokenize(text)
    stems = [stem_step_1a(t.lower()) for t in tokens]
    tags = pos_tagger(tokens) if pos_tagger else [(t, "NOUN") for t in tokens]
    lemmas = [lemmatize(word, pos) for word, pos in tags]
    return {"tokens": tokens, "stems": stems, "lemmas": lemmas}
```

Il pezzo mancante è un POS tagger. La Fase 5 · 07 (POS Tagging) ne costruisce uno. Per ora, imposta tutto a `NOUN` come default e prendi atto del limite.

## Usalo

NLTK e spaCy forniscono le versioni da produzione. Poche righe ciascuno.

### NLTK

```python
import nltk
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger_eng")

from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag

text = "The cats were running."
tokens = word_tokenize(text)
stems = [PorterStemmer().stem(t) for t in tokens]
lemmatizer = WordNetLemmatizer()
tagged = pos_tag(tokens)


def nltk_pos_to_wordnet(tag):
    if tag.startswith("V"):
        return "v"
    if tag.startswith("J"):
        return "a"
    if tag.startswith("R"):
        return "r"
    return "n"


lemmas = [lemmatizer.lemmatize(t, nltk_pos_to_wordnet(tag)) for t, tag in tagged]
```

`word_tokenize` gestisce contrazioni, Unicode e casi limite che la tua regex non coglie. `PorterStemmer` esegue tutte e cinque le fasi. `WordNetLemmatizer` richiede che il POS tag sia tradotto dallo schema Penn Treebank di NLTK all'insieme di abbreviazioni di WordNet. Il collegamento di traduzione qui sopra è la parte che la maggior parte dei tutorial salta.

### spaCy

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("The cats were running.")

for token in doc:
    print(token.text, token.lemma_, token.pos_)
```

```
The      the     DET
cats     cat     NOUN
were     be      AUX
running  run     VERB
.        .       PUNCT
```

spaCy nasconde l'intera pipeline dietro `nlp(text)`. Tokenizzazione, POS tagging e lemmatizzazione vengono eseguiti tutti. Più veloce di NLTK su larga scala. Più accurato senza configurazione. Il compromesso è che non puoi sostituire facilmente i singoli componenti.

### Quando scegliere cosa

| Situazione | Scelta |
|-----------|------|
| Didattica, ricerca, sostituzione di componenti | NLTK |
| Produzione, più lingue, la velocità conta | spaCy |
| Pipeline con transformer (tokenizzerai comunque con il tokenizer del modello) | Usa `tokenizers` / `transformers` e salta il preprocessing classico |

### Le due modalità di fallimento di cui nessuno ti avverte

La maggior parte dei tutorial insegna gli algoritmi e si ferma. Due cose morderanno una vera pipeline di preprocessing, e non vengono quasi mai trattate.

**Deriva della riproducibilità.** NLTK e spaCy cambiano il comportamento della tokenizzazione e del lemmatizzatore tra una versione e l'altra. Ciò che produceva `['do', "n't"]` in spaCy 2.x può produrre `["don't"]` nella 3.x. Il tuo modello è stato addestrato su una distribuzione. L'inferenza ora gira su un'altra. L'accuratezza degrada in silenzio e nessuno sa perché. Fissa le versioni delle librerie in `requirements.txt`. Scrivi un test di regressione del preprocessing che congela la tokenizzazione attesa di 20 frasi di esempio. Eseguilo a ogni aggiornamento.

**Disallineamento tra addestramento e inferenza.** Addestri con un preprocessing aggressivo (minuscole, rimozione delle stopword, stemming), fai il deploy su input grezzo degli utenti e guardi le prestazioni crollare. È il fallimento più comune dell'NLP in produzione. Se fai preprocessing durante l'addestramento, devi eseguire la stessa identica funzione durante l'inferenza. Distribuisci il preprocessing come funzione dentro il pacchetto del modello, non come una cella di notebook che il team di serving riscrive.

## Mettilo in produzione

Un prompt riutilizzabile che aiuta gli ingegneri a scegliere una strategia di preprocessing senza leggere tre libri di testo.

Salvalo come `outputs/prompt-preprocessing-advisor.md`:

```markdown
---
name: preprocessing-advisor
description: Recommends a tokenization, stemming, and lemmatization setup for an NLP task.
phase: 5
lesson: 01
---

You advise on classical NLP preprocessing. Given a task description, you output:

1. Tokenization choice (regex, NLTK word_tokenize, spaCy, or transformer tokenizer). Explain why.
2. Whether to stem, lemmatize, both, or neither. Explain why.
3. Specific library calls. Name the functions. Quote the POS-tag translation if NLTK is involved.
4. One failure mode the user should test for.

Refuse to recommend stemming for user-visible text. Refuse to recommend lemmatization without POS tags. Flag non-English input as needing a different pipeline.
```

## Esercizi

1. **Facile.** Estendi `tokenize` in modo che tenga gli URL come token singoli. Test: `tokenize("Visit https://example.com today.")` deve produrre un solo token URL.
2. **Medio.** Implementa lo step 1b di Porter. Se una parola contiene una vocale e termina in `ed` o `ing`, rimuovi il suffisso. Gestisci la regola della doppia consonante (`hopping -> hop`, non `hopp`).
3. **Difficile.** Costruisci un lemmatizzatore che usa WordNet come tabella di lookup ma ricade sul tuo stemmer di Porter quando WordNet non ha una voce. Misura l'accuratezza su un corpus annotato confrontandola con WordNet da solo e Porter da solo.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Token | Una parola | Qualsiasi unità consumata dal modello. Può essere parola, subword, carattere o byte. |
| Stem | Radice di una parola | Risultato della rimozione dei suffissi basata su regole. Non è sempre una parola reale. |
| Lemma | Forma di dizionario | La forma che cercheresti nel dizionario. Per calcolarla correttamente serve il contesto grammaticale. |
| POS tag | Parte del discorso | Categoria come NOUN, VERB, ADJ. Serve per lemmatizzare con accuratezza. |
| Morfologia | Regole sulla forma delle parole | Come una parola cambia forma in base a tempo, numero, caso. La lemmatizzazione dipende da essa. |

## Letture consigliate

- [Porter, M. F. (1980). An algorithm for suffix stripping](https://tartarus.org/martin/PorterStemmer/def.txt): il paper originale, cinque pagine, ancora la spiegazione più chiara.
- [spaCy 101: linguistic features](https://spacy.io/usage/linguistic-features): come è cablata una pipeline reale.
- [NLTK book, capitolo 3](https://www.nltk.org/book/ch03.html): casi limite della tokenizzazione a cui non hai ancora pensato.
