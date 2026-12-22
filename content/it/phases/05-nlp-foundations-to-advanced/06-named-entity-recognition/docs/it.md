# Named Entity Recognition

> Estrai i nomi. Sembra facile finché non devi gestire confini ambigui, entità annidate e gergo di dominio.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 02 (BoW + TF-IDF), Phase 5 · 03 (Word Embeddings)
**Time:** ~75 minutes

## Il problema

"Apple sued Google over its iPhone search deal in the US." Cinque entità: Apple (ORG), Google (ORG), iPhone (PRODUCT), search deal (forse), US (GPE). Un buon sistema NER le estrae tutte con i tipi corretti. Uno cattivo perde iPhone, confonde Apple il frutto con Apple l'azienda e etichetta "US" come PERSON.

La NER è il cavallo di battaglia sotto ogni pipeline di estrazione strutturata. Parsing di curriculum, scansione di log di compliance, anonimizzazione di cartelle cliniche, comprensione delle query di ricerca, grounding delle risposte dei chatbot, estrazione da contratti legali. Non la vedi mai davvero; dipendi sempre da lei.

Questa lezione percorre il cammino classico (basato su regole, HMM, CRF) fino a quello moderno (BiLSTM-CRF, poi transformer). Ogni passo risolve un limite specifico del precedente. Lo schema è la lezione.

## Il concetto

Il **tagging BIO** (o BILOU) trasforma l'estrazione di entità in un problema di etichettatura di sequenze. Etichetta ogni token con `B-TYPE` (inizio di entità), `I-TYPE` (dentro l'entità) oppure `O` (fuori da qualsiasi entità).

```
Apple    B-ORG
sued     O
Google   B-ORG
over     O
its      O
iPhone   B-PRODUCT
search   O
deal     O
in       O
the      O
US       B-GPE
.        O
```

Le entità multi-token si concatenano: `New B-GPE`, `York I-GPE`, `City I-GPE`. Un modello che capisce BIO può estrarre span arbitrari.

La progressione delle architetture:

- **Basata su regole.** Regex + lookup in gazetteer. Alta precisione sulle entità note, copertura zero su quelle nuove.
- **HMM.** Hidden Markov Model. Probabilità di emissione del token dato il tag, probabilità di transizione da tag a tag. Decodifica con Viterbi. Addestrato su dati etichettati.
- **CRF.** Conditional Random Field. Come l'HMM ma discriminativo, quindi puoi mescolare feature arbitrarie (forma della parola, maiuscole, parole vicine). Nel 2026 è ancora il cavallo di battaglia classico di produzione per i deployment a basse risorse.
- **BiLSTM-CRF.** Feature neurali al posto di quelle scritte a mano. L'LSTM legge la frase in entrambe le direzioni, un layer CRF in cima impone sequenze di tag coerenti.
- **Basata su transformer.** Fine-tuning di BERT con una testa di classificazione dei token. Massima accuratezza. Massimo calcolo.

```figure
ner-bio-tagging
```

## Costruiscilo

### Passo 1: helper per il tagging BIO

```python
def spans_to_bio(tokens, spans):
    labels = ["O"] * len(tokens)
    for start, end, label in spans:
        labels[start] = f"B-{label}"
        for i in range(start + 1, end):
            labels[i] = f"I-{label}"
    return labels


def bio_to_spans(tokens, labels):
    spans = []
    current = None
    for i, label in enumerate(labels):
        if label.startswith("B-"):
            if current:
                spans.append(current)
            current = (i, i + 1, label[2:])
        elif label.startswith("I-") and current and current[2] == label[2:]:
            current = (current[0], i + 1, current[2])
        else:
            if current:
                spans.append(current)
                current = None
    if current:
        spans.append(current)
    return spans
```

```python
>>> tokens = ["Apple", "sued", "Google", "over", "iPhone", "sales", "."]
>>> labels = ["B-ORG", "O", "B-ORG", "O", "B-PRODUCT", "O", "O"]
>>> bio_to_spans(tokens, labels)
[(0, 1, 'ORG'), (2, 3, 'ORG'), (4, 5, 'PRODUCT')]
```

### Passo 2: feature scritte a mano

Per la NER classica (non neurale), le feature sono tutto. Quelle utili:

```python
def token_features(token, prev_token, next_token):
    return {
        "lower": token.lower(),
        "is_upper": token.isupper(),
        "is_title": token.istitle(),
        "has_digit": any(c.isdigit() for c in token),
        "suffix_3": token[-3:].lower(),
        "shape": word_shape(token),
        "prev_lower": prev_token.lower() if prev_token else "<BOS>",
        "next_lower": next_token.lower() if next_token else "<EOS>",
    }


def word_shape(word):
    out = []
    for c in word:
        if c.isupper():
            out.append("X")
        elif c.islower():
            out.append("x")
        elif c.isdigit():
            out.append("d")
        else:
            out.append(c)
    return "".join(out)
```

`word_shape("iPhone")` restituisce `xXxxxx`. `word_shape("USA-2024")` restituisce `XXX-dddd`. I pattern di maiuscole sono un segnale forte per i nomi propri.

### Passo 3: una semplice baseline a regole + dizionario

```python
ORG_GAZETTEER = {"Apple", "Google", "Microsoft", "OpenAI", "Meta", "Amazon", "Netflix"}
GPE_GAZETTEER = {"US", "USA", "UK", "India", "Germany", "France"}
PRODUCT_GAZETTEER = {"iPhone", "Android", "Windows", "ChatGPT", "Claude"}


def rule_based_ner(tokens):
    labels = []
    for token in tokens:
        if token in ORG_GAZETTEER:
            labels.append("B-ORG")
        elif token in GPE_GAZETTEER:
            labels.append("B-GPE")
        elif token in PRODUCT_GAZETTEER:
            labels.append("B-PRODUCT")
        else:
            labels.append("O")
    return labels
```

I gazetteer di produzione hanno milioni di voci estratte da Wikipedia e DBpedia. La copertura è buona. La disambiguazione (`Apple` l'azienda contro il frutto) è pessima. Ecco perché hanno vinto i modelli statistici.

### Passo 4: il passo CRF (uno schizzo, non l'implementazione completa)

Un CRF completo da zero in 50 righe non è istruttivo senza le basi di teoria della probabilità. Usa invece `sklearn-crfsuite`:

```python
import sklearn_crfsuite

def to_features(tokens):
    out = []
    for i, tok in enumerate(tokens):
        prev = tokens[i - 1] if i > 0 else ""
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        out.append({
            "word.lower()": tok.lower(),
            "word.isupper()": tok.isupper(),
            "word.istitle()": tok.istitle(),
            "word.isdigit()": tok.isdigit(),
            "word.suffix3": tok[-3:].lower(),
            "word.shape": word_shape(tok),
            "prev.word.lower()": prev.lower(),
            "next.word.lower()": nxt.lower(),
            "BOS": i == 0,
            "EOS": i == len(tokens) - 1,
        })
    return out


crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100, all_possible_transitions=True)
X_train = [to_features(s) for s in sentences_tokenized]
crf.fit(X_train, bio_labels_train)
```

`c1` e `c2` sono la regolarizzazione L1 e L2. `all_possible_transitions=True` permette al modello di imparare che le sequenze illegali (ad es. `I-ORG` dopo `O`) sono improbabili: è così che un CRF impone la coerenza BIO senza che tu debba scrivere il vincolo.

### Passo 5: cosa aggiunge un BiLSTM-CRF

Le feature diventano apprese. Input: embedding dei token (GloVe o fastText). L'LSTM legge da sinistra a destra e da destra a sinistra. Gli stati nascosti concatenati passano per un layer di output CRF. Il CRF continua a imporre la coerenza della sequenza di tag; l'LSTM sostituisce le feature scritte a mano con feature apprese.

```python
import torch
import torch.nn as nn


class BiLSTM_CRF_Head(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_labels):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, n_labels)

    def forward(self, token_ids):
        e = self.embed(token_ids)
        h, _ = self.lstm(e)
        emissions = self.fc(h)
        return emissions
```

Per il layer CRF usa `torchcrf.CRF` (pip install pytorch-crf). Il guadagno rispetto al CRF con feature a mano è misurabile ma più piccolo di quanto ti aspetti, a meno che tu non abbia decine di migliaia di frasi etichettate.

## Usalo

spaCy include NER di livello produzione già pronta.

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple sued Google over its iPhone search deal in the US.")
for ent in doc.ents:
    print(f"{ent.text:20s} {ent.label_}")
```

```
Apple                ORG
Google               ORG
iPhone               ORG
US                   GPE
```

Nota che `iPhone` è etichettato `ORG` invece di `PRODUCT` — il modello small di spaCy ha una copertura debole delle entità di prodotto. Il modello large (`en_core_web_lg`) fa meglio. Il modello transformer (`en_core_web_trf`) fa ancora meglio.

Hugging Face per la NER basata su BERT:

```python
from transformers import pipeline

ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
print(ner("Apple sued Google over its iPhone in the US."))
```

```
[{'entity_group': 'ORG', 'word': 'Apple', ...},
 {'entity_group': 'ORG', 'word': 'Google', ...},
 {'entity_group': 'MISC', 'word': 'iPhone', ...},
 {'entity_group': 'LOC', 'word': 'US', ...}]
```

`aggregation_strategy="simple"` fonde i token contigui B-X, I-X in uno span. Senza, ottieni etichette a livello di token e devi fonderle tu.

### NER basata su LLM (l'opzione del 2026)

La NER con LLM zero-shot e few-shot è ormai competitiva con i modelli sottoposti a fine-tuning in molti domini, e molto migliore quando i dati etichettati scarseggiano.

- **Prompting zero-shot.** Dai all'LLM un elenco di tipi di entità e uno schema di esempio. Chiedi un output JSON. Funziona subito; l'accuratezza è moderata sui domini nuovi.
- **Prompting in stile ZeroTuneBio.** Scomponi il compito in estrazione dei candidati → spiegazione del significato → giudizio → ricontrollo. Un prompt a più stadi (non one-shot) alza sensibilmente l'accuratezza sulla NER biomedica. Lo stesso schema funziona per i domini legale, finanziario e scientifico.
- **Prompting dinamico con RAG.** Per ogni chiamata di inferenza, recupera da un piccolo seed annotato gli esempi etichettati più simili e costruisci al volo il prompt few-shot. Nei benchmark del 2026, questo alza l'F1 di GPT-4 sulla NER biomedica dell'11-12% rispetto al prompting statico.
- **Scomposizione per tipo di entità.** Per i documenti lunghi, una singola chiamata che estrae tutti i tipi di entità insieme perde recall al crescere della lunghezza. Esegui un passaggio di estrazione per ogni tipo di entità. Costo di inferenza più alto, accuratezza sensibilmente più alta. È lo schema standard per le note cliniche e i contratti legali.

Raccomandazione di produzione per il 2026: parti da una baseline LLM zero-shot prima di raccogliere dati di addestramento. Spesso l'F1 è abbastanza buono da non richiedere mai un fine-tuning.

### Dove la NER classica vince ancora

Anche con gli LLM disponibili, la NER classica vince quando:

- Il budget di latenza è sotto i 50ms.
- Hai migliaia di esempi etichettati e ti serve un F1 del 98%+.
- Il dominio ha un'ontologia stabile in cui un CRF o BiLSTM pre-addestrato si trasferisce bene.
- I vincoli normativi richiedono un modello on-prem non generativo.

### Dove va in pezzi

- **Domain shift.** Una NER addestrata su CoNLL, sui contratti legali, rende peggio di un gazetteer. Fai fine-tuning sul tuo dominio.
- **Entità annidate.** "Bank of America Tower" è contemporaneamente un'ORG e una FACILITY. Il BIO standard non può rappresentare span sovrapposti. Servono NER annidata (multi-passaggio o modelli basati su span).
- **Entità lunghe.** "United States Federal Deposit Insurance Corporation." I modelli a livello di token a volte la spezzano. Usa `aggregation_strategy` o fai post-processing.
- **Tipi rari.** Etichette di NER medica come DRUG_BRAND, ADVERSE_EVENT, DOSE. I modelli generici non ne sanno nulla. Scispacy e BioBERT sono i punti di partenza lì.

## Mettilo in produzione

Salva come `outputs/skill-ner-picker.md`:

```markdown
---
name: ner-picker
description: Pick the right NER approach for a given extraction task.
version: 1.0.0
phase: 5
lesson: 06
tags: [nlp, ner, extraction]
---

Given a task description (domain, label set, language, latency, data volume), output:

1. Approach. Rule-based + gazetteer, CRF, BiLSTM-CRF, or transformer fine-tune.
2. Starting model. Name it (spaCy model ID, Hugging Face checkpoint ID, or "custom, trained from scratch").
3. Labeling strategy. BIO, BILOU, or span-based. Justify in one sentence.
4. Evaluation. Use `seqeval`. Always report entity-level F1 (not token-level).

Refuse to recommend fine-tuning a transformer for under 500 labeled examples unless the user already has a pretrained domain model. Flag nested entities as needing span-based or multi-pass models. Require a gazetteer audit if the user mentions "production scale" and labels are unchanged from CoNLL-2003.
```

## Esercizi

1. **Facile.** Implementa `bio_to_spans` (l'inversa di `spans_to_bio`) e verifica la coerenza dell'andata e ritorno su 10 frasi.
2. **Medio.** Addestra il CRF sklearn-crfsuite qui sopra sul dataset di NER inglese CoNLL-2003. Riporta l'F1 per entità usando `seqeval`. Risultato tipico: ~84 F1.
3. **Difficile.** Fai fine-tuning di `distilbert-base-cased` su un dataset di NER specifico di dominio (medico, legale o finanziario). Confrontalo con il modello small di spaCy. Documenta i controlli sul data leakage e scrivi cosa ti ha sorpreso.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| NER | Estrarre i nomi | Etichettare gli span di token con tipi (PERSON, ORG, GPE, DATE, ...). |
| BIO | Schema di tagging | `B-X` inizia, `I-X` continua, `O` è fuori. |
| BILOU | Un BIO migliore | Aggiunge `L-X` (last), `U-X` (unit) per confini più puliti. |
| CRF | Classificatore strutturato | Modella le transizioni tra etichette, non solo le emissioni. Impone sequenze valide. |
| Nested NER | Entità sovrapposte | Uno span è un'entità diversa da un suo sotto-span. BIO non può esprimerlo. |
| Entity-level F1 | La metrica NER corretta | Lo span predetto deve coincidere esattamente con quello vero. L'F1 a livello di token sovrastima l'accuratezza. |

## Letture consigliate

- [Lample et al. (2016). Neural Architectures for Named Entity Recognition](https://arxiv.org/abs/1603.01360) — il paper BiLSTM-CRF. Canonico.
- [Devlin et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805) — introduce lo schema di classificazione dei token diventato standard.
- [spaCy linguistic features — named entities](https://spacy.io/usage/linguistic-features#named-entities) — riferimento pratico per ogni attributo di `Doc.ents` e `Span`.
- [seqeval](https://github.com/chakki-works/seqeval) — la libreria di metriche corretta. Usala sempre.
