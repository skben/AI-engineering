# NLP multilingue

> Un modello, oltre 100 lingue, nessun dato di addestramento per la maggior parte di esse. Il transfer cross-lingua è il miracolo pratico degli anni 2020.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 04 (GloVe, FastText, Subword), Phase 5 · 11 (Machine Translation)
**Time:** ~45 minutes

## Il problema

L'inglese ha miliardi di esempi etichettati. L'urdu ne ha migliaia. Il maithili quasi nessuno. Qualunque sistema di NLP pratico che serva un pubblico globale deve funzionare sulla coda lunga di lingue per cui non esistono dati di addestramento specifici del compito.

I modelli multilingue risolvono il problema addestrando un solo modello su molte lingue contemporaneamente. La rappresentazione condivisa permette al modello di trasferire le competenze apprese nelle lingue con molte risorse a quelle con poche. Fai il fine-tuning del modello sulla sentiment analysis in inglese e produrrà previsioni di sentiment sorprendentemente buone in urdu fin da subito. Questo è il transfer cross-lingua zero-shot, e ha rimodellato il modo in cui l'NLP arriva al resto del mondo.

Questa lezione nomina i compromessi, i modelli canonici e la decisione che mette in difficoltà i team nuovi al lavoro multilingue: scegliere una lingua sorgente per il transfer.

## Il concetto

![Transfer cross-lingua tramite uno spazio di embedding multilingue condiviso](../assets/multilingual.svg)

**Vocabolario condiviso.** I modelli multilingue usano un tokenizer SentencePiece o WordPiece addestrato su testo di tutte le lingue di destinazione. Il vocabolario è condiviso: la stessa unità subword rappresenta lo stesso morfema nelle lingue affini. `anti-` in inglese e in italiano riceve lo stesso token.

**Rappresentazione condivisa.** Un transformer preaddestrato con masked language modeling su molte lingue impara che frasi semanticamente simili in lingue diverse producono stati nascosti simili. mBERT, XLM-R e NLLB lo mostrano tutti. Gli embedding di "cat" in inglese si raggruppano vicino a "chat" in francese e a "gato" in spagnolo, e lo stesso vale per gli embedding di frasi intere.

**Transfer zero-shot.** Fai il fine-tuning del modello su dati etichettati in una lingua (di solito l'inglese). In inferenza, eseguilo su qualsiasi altra lingua supportata dal modello. Non servono etichette nella lingua di destinazione. I risultati sono forti per lingue tipologicamente affini e più deboli per quelle distanti.

**Fine-tuning few-shot.** Aggiungi 100-500 esempi etichettati nella lingua di destinazione. L'accuratezza sale al 95-98% della baseline inglese nei compiti di classificazione. È la leva più conveniente in assoluto nell'NLP multilingue.

## I modelli

| Modello | Anno | Copertura | Note |
|-------|------|----------|-------|
| mBERT | 2018 | 104 lingue | Addestrato su Wikipedia. Primo LM multilingue pratico. Debole sulle lingue con poche risorse. |
| XLM-R | 2019 | 100 lingue | Addestrato su CommonCrawl (molto più grande di Wikipedia). Fissa la baseline cross-lingua. Base 270M, Large 550M. |
| XLM-V | 2023 | 100 lingue | XLM-R con vocabolario da 1M di token (contro 250k). Migliore sulle lingue con poche risorse. |
| mT5 | 2020 | 101 lingue | Architettura T5 per la generazione multilingue. |
| NLLB-200 | 2022 | 200 lingue | Modello di traduzione di Meta; include 55 lingue con poche risorse. |
| BLOOM | 2022 | 46 lingue + 13 linguaggi di programmazione | LLM aperto da 176B addestrato in modo multilingue. |
| Aya-23 | 2024 | 23 lingue | LLM multilingue di Cohere. Forte su arabo, hindi, swahili. |

Scegli in base al caso d'uso. La classificazione funziona bene con XLM-R-base come default ragionevole. I compiti di generazione richiedono mT5 o NLLB a seconda che si tratti di traduzione o di generazione aperta. Il lavoro in stile LLM si abbina ad Aya-23 o a Claude con prompt multilingue espliciti.

## La decisione sulla lingua sorgente (ricerca 2026)

Molti team usano l'inglese come sorgente di fine-tuning per default. Ricerche recenti (2026) mostrano che spesso è sbagliato.

La somiglianza tra lingue predice la qualità del transfer meglio della dimensione grezza del corpus. Per target slavi, il tedesco o il russo spesso battono l'inglese. Per target indoarii, l'hindi spesso batte l'inglese. La metrica di somiglianza **qWALS** (2026, basata sulle caratteristiche del World Atlas of Language Structures) quantifica questo effetto. **LANGRANK** (Lin et al., ACL 2019) è un metodo distinto e precedente che ordina le lingue sorgente candidate combinando somiglianza linguistica, dimensione del corpus e parentela genetica.

Regola pratica: se la tua lingua di destinazione ha un parente con molte risorse tipologicamente vicino, prova prima il fine-tuning su quello, poi confrontalo con il fine-tuning in inglese.

```figure
n5-crosslingual-bridge
```

## Costruiscilo

### Passo 1: classificazione cross-lingua zero-shot

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tok = AutoTokenizer.from_pretrained("joeddav/xlm-roberta-large-xnli")
model = AutoModelForSequenceClassification.from_pretrained("joeddav/xlm-roberta-large-xnli")


def classify(text, candidate_labels, hypothesis_template="This text is about {}."):
    scores = {}
    for label in candidate_labels:
        hypothesis = hypothesis_template.format(label)
        inputs = tok(text, hypothesis, return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = model(**inputs).logits[0]
        entail_score = torch.softmax(logits, dim=-1)[2].item()
        scores[label] = entail_score
    return dict(sorted(scores.items(), key=lambda x: -x[1]))


print(classify("I love this product!", ["positive", "negative", "neutral"]))
print(classify("मुझे यह उत्पाद पसंद है!", ["positive", "negative", "neutral"]))
print(classify("J'adore ce produit !", ["positive", "negative", "neutral"]))
```

Un modello, tre lingue, stessa API. XLM-R addestrato su dati NLI trasferisce bene alla classificazione tramite il trucco dell'entailment.

### Passo 2: spazio di embedding multilingue

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

pairs = [
    ("The cat is sleeping.", "Le chat dort."),
    ("The cat is sleeping.", "El gato está durmiendo."),
    ("The cat is sleeping.", "Die Katze schläft."),
    ("The cat is sleeping.", "The dog is barking."),
]

for eng, other in pairs:
    emb_eng = model.encode([eng], normalize_embeddings=True)[0]
    emb_other = model.encode([other], normalize_embeddings=True)[0]
    sim = float(np.dot(emb_eng, emb_other))
    print(f"  {eng!r} <-> {other!r}: cos={sim:.3f}")
```

Le traduzioni finiscono vicine nello spazio di embedding. Una frase inglese diversa finisce più lontana. È questo che fa funzionare retrieval, clustering e similarità cross-lingua.

### Passo 3: strategia di fine-tuning few-shot

```python
from transformers import TrainingArguments, Trainer
from datasets import Dataset


def few_shot_finetune(base_model, base_tokenizer, examples):
    ds = Dataset.from_list(examples)

    def tokenize_fn(ex):
        out = base_tokenizer(ex["text"], truncation=True, max_length=128)
        out["labels"] = ex["label"]
        return out

    ds = ds.map(tokenize_fn)
    args = TrainingArguments(
        output_dir="out",
        per_device_train_batch_size=8,
        num_train_epochs=5,
        learning_rate=2e-5,
        save_strategy="no",
    )
    trainer = Trainer(model=base_model, args=args, train_dataset=ds)
    trainer.train()
    return base_model
```

Per 100-500 esempi nella lingua di destinazione, `num_train_epochs=5` e `learning_rate=2e-5` sono i default sicuri. Learning rate più alti fanno collassare l'allineamento multilingue e ottieni un modello solo inglese.

## Una valutazione che funziona davvero

- **Accuratezza per lingua su set held-out.** Non aggregata. L'aggregato nasconde la coda lunga.
- **Benchmark contro una baseline monolingue.** Per le lingue con dati sufficienti, un modello monolingue addestrato da zero a volte batte quello multilingue. Verifica.
- **Test a livello di entità.** Entità nominate nella lingua di destinazione. I modelli multilingue hanno spesso una tokenizzazione debole per gli alfabeti lontani dal latino.
- **Coerenza cross-lingua.** Lo stesso significato in due lingue dovrebbe produrre la stessa predizione. Misura il divario.

## Usalo

Lo stack del 2026:

| Compito | Consigliato |
|-----|-------------|
| Classificazione, 100 lingue | XLM-R-base (~270M) con fine-tuning |
| Classificazione di testo zero-shot | `joeddav/xlm-roberta-large-xnli` |
| Embedding di frasi multilingue | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Traduzione, 200 lingue | `facebook/nllb-200-distilled-600M` (vedi lezione 11) |
| Generativo multilingue | Claude, GPT-4, Aya-23, mT5-XXL |
| NLP per lingue con poche risorse | XLM-V o un fine-tune specifico di dominio su una lingua affine con molte risorse |

Prevedi sempre un budget per il fine-tuning nella lingua di destinazione se le prestazioni contano. Lo zero-shot è un punto di partenza, non una risposta finale.

### La tassa della tokenizzazione (cosa va storto per le lingue con poche risorse)

I modelli multilingue condividono un unico tokenizer tra tutte le loro lingue. Quel vocabolario è addestrato su un corpus dominato da inglese, francese, spagnolo, cinese, tedesco. Per qualsiasi lingua fuori dall'insieme dominante, tre tasse si sommano in silenzio:

- **Tassa di fertilità.** Il testo in una lingua con poche risorse viene tokenizzato in molti più token per parola rispetto all'inglese. Una frase in hindi può richiedere da 3 a 5 volte i token di una frase inglese equivalente. Quel fattore 3-5x consuma finestra di contesto, efficienza di addestramento e latenza.
- **Tassa di recupero delle varianti.** Ogni refuso, variante diacritica, discrepanza di normalizzazione Unicode o variazione di maiuscole diventa una sequenza non correlata e "a freddo" nello spazio di embedding. Il modello non riesce a imparare le corrispondenze ortografiche che un madrelingua dà per ovvie.
- **Tassa di trabocco di capacità.** Le tasse 1 e 2 consumano posizioni di contesto, profondità dei layer e dimensioni dell'embedding. Ciò che resta per il ragionamento vero è sistematicamente inferiore a quanto ottiene da quello stesso modello una lingua con molte risorse.

Il sintomo pratico: il tuo modello si addestra normalmente su hindi, la curva di loss sembra giusta, la perplexity in valutazione sembra ragionevole, e gli output in produzione sono sottilmente sbagliati. La morfologia collassa a metà frase. Le flessioni rare restano irrecuperabili. **Non puoi uscire da un tokenizer difettoso aumentando i dati.**

Mitigazioni: scegli un tokenizer con buona copertura per la tua lingua di destinazione (il vocabolario da 1M di token di XLM-V è una correzione diretta); verifica la fertilità della tokenizzazione su testo held-out nella lingua di destinazione prima dell'addestramento; usa un fallback a livello di byte (SentencePiece `byte_fallback=True`, BPE a livello di byte in stile GPT-2) per alfabeti davvero di coda lunga, così nulla è mai OOV.

## Mettilo in produzione

Salva come `outputs/skill-multilingual-picker.md`:

```markdown
---
name: multilingual-picker
description: Pick source language, target model, and evaluation plan for a multilingual NLP task.
version: 1.0.0
phase: 5
lesson: 18
tags: [nlp, multilingual, cross-lingual]
---

Given requirements (target languages, task type, available labeled data per language), output:

1. Source language for fine-tuning. Default English; check LANGRANK or qWALS if target language has a typologically close high-resource language.
2. Base model. XLM-R (classification), mT5 (generation), NLLB (translation), Aya-23 (generative LLM).
3. Few-shot budget. Start with 100-500 target-language examples if available. Zero-shot only if labeling is infeasible.
4. Evaluation plan. Per-language accuracy (not aggregate), cross-lingual consistency, entity-level F1 on non-Latin scripts.

Refuse to ship a multilingual model without per-language evaluation — aggregate metrics hide long-tail failures. Flag scripts with low tokenization coverage (Amharic, Tigrinya, many African languages) as needing a model with byte-fallback (SentencePiece with byte_fallback=True, or byte-level tokenizer like GPT-2).
```

## Esercizi

1. **Facile.** Esegui la pipeline di classificazione zero-shot su 10 frasi per lingua in inglese, francese, hindi e arabo. Riporta l'accuratezza per ciascuna. Dovresti vedere un ottimo francese, un hindi discreto e un arabo variabile.
2. **Medio.** Usa `paraphrase-multilingual-MiniLM-L12-v2` per costruire un retriever cross-lingua su un piccolo corpus in lingue miste. Interroga in inglese, recupera documenti in qualsiasi lingua. Misura recall@5.
3. **Difficile.** Confronta il fine-tuning con sorgente inglese e con sorgente hindi per un compito di classificazione in hindi. Usa 500 esempi nella lingua di destinazione per il fine-tuning few-shot in entrambi i regimi. Riporta quale sorgente produce una migliore accuratezza in hindi e di quanto. È la tesi di LANGRANK in miniatura.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Modello multilingue | Un modello, molte lingue | Vocabolario e parametri condivisi tra le lingue. |
| Transfer cross-lingua | Addestra su una lingua, esegui su un'altra | Fine-tuning sulla sorgente, valutazione sulla destinazione senza etichette nella lingua di destinazione. |
| Zero-shot | Nessuna etichetta nella lingua di destinazione | Transfer senza fine-tuning sulla lingua di destinazione. |
| Few-shot | Poche etichette di destinazione | 100-500 esempi nella lingua di destinazione usati per il fine-tuning. |
| mBERT | Primo LM multilingue | BERT da 104 lingue preaddestrato su Wikipedia. |
| XLM-R | Baseline cross-lingua standard | RoBERTa da 100 lingue preaddestrato su CommonCrawl. |
| NLLB | MT da 200 lingue di Meta | No Language Left Behind. Include 55 lingue con poche risorse. |

## Letture consigliate

- [Conneau et al. (2019). Unsupervised Cross-lingual Representation Learning at Scale](https://arxiv.org/abs/1911.02116) — il paper di XLM-R.
- [Pires, Schlinger, Garrette (2019). How Multilingual is Multilingual BERT?](https://arxiv.org/abs/1906.01502) — il paper di analisi che ha dato inizio al filone di ricerca sul transfer cross-lingua.
- [Costa-jussà et al. (2022). No Language Left Behind](https://arxiv.org/abs/2207.04672) — il paper di NLLB-200.
- [Üstün et al. (2024). Aya Model: An Instruction Finetuned Open-Access Multilingual Language Model](https://arxiv.org/abs/2402.07827) — Aya, l'LLM multilingue di Cohere.
- [Language Similarity Predicts Cross-Lingual Transfer Learning Performance (2026)](https://www.mdpi.com/2504-4990/8/3/65) — il paper sulla lingua sorgente con qWALS / LANGRANK.
