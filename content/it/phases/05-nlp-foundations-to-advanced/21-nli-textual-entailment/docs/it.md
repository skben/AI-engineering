# Natural Language Inference — Implicazione testuale

> "t implica h" significa che un lettore umano che legge t concluderebbe che h è vera. L'NLI è il compito di prevedere implicazione / contraddizione / neutralità. Noioso in apparenza, portante in produzione.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 05 (Sentiment Analysis), Phase 5 · 13 (Question Answering)
**Time:** ~60 minutes

## Il problema

Hai costruito un summarizer. Ha prodotto un riassunto. Come fai a sapere che il riassunto non contiene un'allucinazione?

Hai costruito un chatbot. Ha risposto "yes." Come fai a sapere che la risposta è supportata dal passaggio recuperato?

Devi classificare per argomento 10.000 articoli di giornale. Non hai etichette di addestramento. Puoi riusare un modello?

Tutti e tre i problemi si riducono alla Natural Language Inference. L'NLI chiede: dati una premessa `t` e un'ipotesi `h`, `h` è implicata da `t`, contraddetta, o neutra (non correlata)?

- **Controllo delle allucinazioni:** `t` = documento sorgente, `h` = affermazione del riassunto. Non implicazione = allucinazione.
- **QA ancorato ai fatti (grounded):** `t` = passaggio recuperato, `h` = risposta generata. Non implicazione = invenzione.
- **Classificazione zero-shot:** `t` = documento, `h` = etichetta verbalizzata ("This is about sports"). Implicazione = etichetta prevista.

Un solo compito, tre usi in produzione. Per questo ogni framework di valutazione RAG include un modello NLI sotto il cofano.

## Il concetto

![NLI: classificazione a tre vie, premessa contro ipotesi](../assets/nli.svg)

**Le tre etichette.**

- **Implicazione (entailment).** `t` → `h`. "The cat is on the mat" implica "There is a cat."
- **Contraddizione.** `t` → ¬`h`. "The cat is on the mat" contraddice "There is no cat."
- **Neutra.** Nessuna inferenza in nessuna direzione. "The cat is on the mat" è neutra rispetto a "The cat is hungry."

**Non è implicazione logica.** L'NLI è inferenza in linguaggio *naturale*: ciò che un tipico lettore umano ne dedurrebbe, non la logica rigorosa. "John walked his dog" implica "John has a dog" nell'NLI, mentre la logica del primo ordine rigorosa lo ammetterebbe solo se assiomatizzassi il possesso.

**Dataset.**

- **SNLI** (2015). 570k coppie annotate da umani, con didascalie di immagini come premesse. Dominio ristretto.
- **MultiNLI** (2017). 433k coppie su 10 generi. Il corpus di addestramento standard nel 2026.
- **ANLI** (2019). NLI avversariale. Gli umani hanno scritto esempi progettati apposta per mettere in crisi i modelli esistenti. Più difficile.
- **DocNLI, ConTRoL** (2020–21). Premesse lunghe quanto un documento. Mettono alla prova l'inferenza multi-hop e a lungo raggio.

**L'architettura.** Un encoder transformer (BERT, RoBERTa, DeBERTa) legge `[CLS] premise [SEP] hypothesis [SEP]`. La rappresentazione di `[CLS]` alimenta una softmax a 3 vie. Addestra su MNLI, valuta su benchmark held-out e ottieni un'accuratezza superiore al 90% su coppie in-distribution.

**Zero-shot tramite NLI.** Dati un documento e delle etichette candidate, trasforma ogni etichetta in un'ipotesi ("This text is about sports"). Calcola la probabilità di implicazione per ciascuna. Scegli il massimo. È il meccanismo dietro la pipeline `zero-shot-classification` di Hugging Face.

```figure
nli-router
```

## Costruiscilo

### Passo 1: eseguire un modello NLI preaddestrato

```python
from transformers import pipeline

nli = pipeline("text-classification",
               model="facebook/bart-large-mnli",
               top_k=None)  # return all labels; replaces deprecated return_all_scores=True

premise = "The cat is sleeping on the couch."
hypothesis = "There is a cat in the room."

result = nli({"text": premise, "text_pair": hypothesis})[0]
print(result)
# [{'label': 'entailment', 'score': 0.97},
#  {'label': 'neutral', 'score': 0.02},
#  {'label': 'contradiction', 'score': 0.01}]
```

Per l'NLI in produzione, `facebook/bart-large-mnli` e `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` sono i default open. DeBERTa-v3 guida le classifiche.

### Passo 2: classificazione zero-shot

```python
zs = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

text = "The stock market rallied after the central bank cut interest rates."
labels = ["finance", "sports", "politics", "technology"]

result = zs(text, candidate_labels=labels)
print(result)
# {'labels': ['finance', 'politics', 'technology', 'sports'],
#  'scores': [0.92, 0.05, 0.02, 0.01]}
```

Il template per default è "This example is about {label}." Personalizzalo con `hypothesis_template`. Nessun dato di addestramento richiesto. Nessun fine-tuning. Funziona subito.

### Passo 3: controllo di fedeltà (faithfulness) per RAG

```python
def is_faithful(answer, context, threshold=0.5):
    result = nli({"text": context, "text_pair": answer})[0]
    entail = next(s for s in result if s["label"] == "entailment")
    return entail["score"] > threshold
```

È il cuore della faithfulness di RAGAS. Dividi la risposta generata in affermazioni atomiche. Controlla ogni affermazione rispetto al contesto recuperato. Riporta la frazione di quelle implicate.

### Passo 4: classificatore NLI scritto a mano (concettuale)

Vedi `code/main.py` per un giocattolo con la sola libreria standard: premessa e ipotesi vengono confrontate tramite sovrapposizione lessicale + rilevamento della negazione. Non è competitivo con i modelli transformer, ma mostra la forma del compito: due testi in ingresso, un'etichetta a 3 vie in uscita, loss = cross-entropy su `{entail, contradict, neutral}`.

## Insidie

- **Scorciatoie basate solo sull'ipotesi.** I modelli possono prevedere l'etichetta dalla sola ipotesi attorno al 60% su SNLI, perché "not", "nobody", "never" sono correlati alla contraddizione. Una forte baseline per rilevare la fuga di etichette.
- **Euristica della sovrapposizione lessicale.** L'euristica della sottosequenza ("ogni sottosequenza è implicata") supera SNLI ma fallisce su HANS/ANLI. Usa benchmark avversariali.
- **Degradazione sui documenti lunghi.** I modelli NLI a livello di frase perdono più di 20 punti di F1 su premesse lunghe quanto un documento. Usa modelli addestrati su DocNLI per i contesti lunghi.
- **Sensibilità al template zero-shot.** "This example is about {label}" contro "{label}" contro "The topic is {label}" può far oscillare l'accuratezza di oltre 10 punti. Regola il template.
- **Disallineamento di dominio.** MNLI si addestra sull'inglese generale. Testi legali, medici e scientifici richiedono modelli NLI specifici di dominio (es. SciNLI, MedNLI).

## Usalo

Lo stack del 2026:

| Caso d'uso | Modello |
|---------|-------|
| NLI generico | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` |
| Veloce / edge | `cross-encoder/nli-deberta-v3-base` |
| Classificazione zero-shot (leggera) | `facebook/bart-large-mnli` |
| NLI a livello di documento | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` |
| Multilingue | `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli` |
| Rilevamento delle allucinazioni in RAG | Livello NLI dentro RAGAS / DeepEval |

Il meta-pattern del 2026: l'NLI è il nastro adesivo della comprensione del testo. Ogni volta che ti serve "A supporta B?" o "A contraddice B?", usa l'NLI prima di fare un'altra chiamata a un LLM.

## Mettilo in produzione

Salva come `outputs/skill-nli-picker.md`:

```markdown
---
name: nli-picker
description: Pick an NLI model, label template, and evaluation setup for a classification / faithfulness / zero-shot task.
version: 1.0.0
phase: 5
lesson: 21
tags: [nlp, nli, zero-shot]
---

Given a use case (faithfulness check, zero-shot classification, document-level inference), output:

1. Model. Named NLI checkpoint. Reason tied to domain, length, language.
2. Template (if zero-shot). Verbalization pattern. Example.
3. Threshold. Entailment cutoff for the decision rule. Reason based on calibration.
4. Evaluation. Accuracy on held-out labeled set, hypothesis-only baseline, adversarial subset.

Refuse to ship zero-shot classification without a 100-example labeled sanity check. Refuse to use a sentence-level NLI model on document-length premises. Flag any claim that NLI solves hallucination — it reduces it; it does not eliminate it.
```

## Esercizi

1. **Facile.** Esegui `facebook/bart-large-mnli` su 20 triple (premessa, ipotesi, etichetta) scritte a mano che coprano tutte e tre le classi. Misura l'accuratezza. Aggiungi trappole avversariali dell'"euristica della sottosequenza" ("I did not eat the cake" contro "I ate the cake") e verifica se il modello si rompe.
2. **Medio.** Confronta il template zero-shot `"This text is about {label}"` con `"The topic is {label}"` e `"{label}"` su 100 titoli di AG News. Riporta l'oscillazione di accuratezza.
3. **Difficile.** Costruisci un verificatore di faithfulness per RAG: scomposizione in affermazioni atomiche + NLI per ciascuna. Valuta su 50 risposte generate da RAG con contesto di riferimento. Misura i tassi di falsi positivi e falsi negativi rispetto alle etichette manuali.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| NLI | Natural Language Inference | Classificazione a 3 vie della relazione premessa-ipotesi. |
| RTE | Recognizing Textual Entailment | Vecchio nome dell'NLI; stesso compito. |
| Implicazione (entailment) | "t implica h" | Un lettore tipico concluderebbe che h è vera dato t. |
| Contraddizione | "t esclude h" | Un lettore tipico concluderebbe che h è falsa dato t. |
| Neutra | "indecisa" | Nessuna inferenza da t a h in nessuna direzione. |
| Classificazione zero-shot | NLI come classificatore | Verbalizza le etichette come ipotesi, scegli la massima implicazione. |
| Faithfulness (fedeltà) | La risposta è supportata? | NLI su (contesto recuperato, risposta generata). |

## Letture consigliate

- [Bowman et al. (2015). A large annotated corpus for learning natural language inference](https://arxiv.org/abs/1508.05326) — SNLI.
- [Williams, Nangia, Bowman (2017). A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference](https://arxiv.org/abs/1704.05426) — MultiNLI.
- [Nie et al. (2019). Adversarial NLI](https://arxiv.org/abs/1910.14599) — il benchmark ANLI.
- [Yin, Hay, Roth (2019). Benchmarking Zero-shot Text Classification](https://arxiv.org/abs/1909.00161) — NLI come classificatore.
- [He et al. (2021). DeBERTa: Decoding-enhanced BERT with Disentangled Attention](https://arxiv.org/abs/2006.03654) — il cavallo da battaglia dell'NLI nel 2026.
