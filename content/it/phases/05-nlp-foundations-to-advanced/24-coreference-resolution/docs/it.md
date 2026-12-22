# Risoluzione delle coreferenze

> "Lei lo ha chiamato. Lui non ha risposto. Il dottore era a pranzo." Tre riferimenti a due persone e nessuno viene nominato. La risoluzione delle coreferenze capisce chi è chi.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 06 (NER), Phase 5 · 07 (POS & Parsing)
**Time:** ~60 minutes

## Il problema

Estrai ogni menzione di Apple Inc. da un articolo di 300 parole. È facile quando l'articolo dice "Apple". È difficile quando dice "l'azienda", "loro", "il gigante tecnologico di Cupertino" o "l'impresa di Jobs". Senza ricondurre queste menzioni alla stessa entità, la tua pipeline di NER perde il 60-80% delle menzioni.

La risoluzione delle coreferenze collega in un unico cluster ogni espressione che si riferisce alla stessa entità del mondo reale. È il collante tra l'NLP di superficie (NER, parsing) e la semantica a valle (IE, QA, riassunto, KG).

Perché conta nel 2026:

- Riassunto: "Il CEO ha annunciato..." contro "Tim Cook ha annunciato..." — il riassunto dovrebbe nominare il CEO.
- Question answering: "Chi ha chiamato lei?" richiede di risolvere "lei".
- Estrazione di informazioni: un knowledge graph con "PER1 ha fondato Apple" e "Jobs ha fondato Apple" come voci separate è sbagliato.
- IE multi-documento: unire le menzioni tra articoli sullo stesso evento è coreferenza cross-documento.

## Il concetto

![Clustering delle coreferenze: menzioni → entità](../assets/coref.svg)

**Il task.** Input: un documento. Output: un clustering delle menzioni (span) in cui ogni cluster si riferisce a una sola entità.

**Tipi di menzione.**

- **Entità nominata.** "Tim Cook"
- **Nominale.** "il CEO", "l'azienda"
- **Pronominale.** "lui", "lei", "loro", "esso"
- **Apposizione.** "Tim Cook, CEO di Apple,"

**Architetture.**

1. **Basata su regole (Hobbs, 1978).** Risoluzione dei pronomi basata sull'albero sintattico, con regole grammaticali. Buona baseline. Sorprendentemente difficile da battere sui pronomi.
2. **Classificatore mention-pair.** Per ogni coppia di menzioni $(m_i, m_j)$, predice se sono coreferenti. Il clustering avviene per chiusura transitiva. Lo standard prima del 2016.
3. **Mention-ranking.** Per ogni menzione, ordina gli antecedenti candidati (incluso "nessun antecedente"). Sceglie il primo.
4. **End-to-end basata su span (Lee et al., 2017).** Encoder transformer. Enumera tutti gli span candidati fino a una lunghezza massima. Predice gli score di menzione. Predice la probabilità di antecedente per ogni span. Fa clustering in modo greedy. È il default moderno.
5. **Generativa (2024+).** Dai un prompt a un LLM: "Elenca ogni pronome in questo testo e il suo antecedente." Funziona bene sui casi facili, fatica sui documenti lunghi e sui referenti rari.

**Le metriche di valutazione.** Cinque metriche standard (MUC, B³, CEAF, BLANC, LEA), perché nessuna metrica da sola cattura la qualità del clustering. La media delle prime tre si riporta come CoNLL F1. Lo stato dell'arte nel 2026 su CoNLL-2012: ~83 F1.

**Casi difficili noti.**

- Descrizioni definite che si riferiscono a entità introdotte pagine prima.
- Anafora associativa (bridging) ("le ruote" → un'auto menzionata in precedenza).
- Anafora zero in lingue come il cinese e il giapponese.
- Catafora (pronome prima del referente): "Quando **lei** entrò, Mary sorrise."

```figure
coref-links
```

## Costruiscilo

### Passo 1: coreferenza neurale preaddestrata (AllenNLP / spaCy-experimental)

```python
import spacy
nlp = spacy.load("en_coreference_web_trf")   # experimental model
doc = nlp("Apple announced new products. The company said it would ship them soon.")
for cluster in doc._.coref_clusters:
    print(cluster, "->", [m.text for m in cluster])
```

Su un documento più lungo, ottieni qualcosa come:
- Cluster 1: [Apple, The company, it]
- Cluster 2: [new products, them]

### Passo 2: resolver di pronomi basato su regole (didattico)

Guarda `code/main.py` per un'implementazione che usa solo la libreria standard:

1. Estrai le menzioni: entità nominate (span con iniziale maiuscola), pronomi (ricerca in un dizionario), descrizioni definite ("the X").
2. Per ogni pronome, guarda le K menzioni precedenti e assegna loro uno score in base a:
   - accordo di genere/numero (euristico)
   - recenza (vince la più vicina)
   - ruolo sintattico (preferiti i soggetti)
3. Collega l'antecedente con lo score più alto.

Non è competitivo con i modelli neurali. Però mostra lo spazio di ricerca e le decisioni che un modello end-to-end deve prendere.

### Passo 3: usare gli LLM per le coreferenze

```python
prompt = f"""Text: {text}

List every pronoun and noun phrase that refers to a person or company.
Cluster them by what they refer to. Output JSON:
[{{"entity": "Apple", "mentions": ["Apple", "the company", "it"]}}, ...]
"""
```

Due modi di fallire da tenere d'occhio. Primo, gli LLM uniscono troppo ("him" e "her" che si riferiscono a due persone distinte). Secondo, gli LLM perdono silenziosamente menzioni nei documenti lunghi. Verifica sempre con controlli sugli offset degli span.

### Passo 4: valutazione

Lo script standard di conll-2012 calcola MUC, B³, CEAF-φ4 e riporta la media. Per una eval interna, parti da precision e recall a livello di span sul tuo test set annotato, poi aggiungi l'F1 di collegamento delle menzioni.

## Insidie

- **Esplosione di singleton.** Alcuni sistemi riportano ogni menzione come cluster a sé. B³ è indulgente. MUC lo penalizza. Controlla sempre tutte e tre le metriche.
- **Pronomi in contesti lunghi.** Le prestazioni calano di ~15 F1 sui documenti oltre i 2,000 token. Fai il chunking con attenzione.
- **Assunzioni sul genere.** Le regole di genere codificate a mano non funzionano con referenti non binari, organizzazioni, animali. Usa modelli appresi o uno scoring neutro.
- **Deriva degli LLM sui documenti lunghi.** Una singola chiamata API non riesce a raggruppare in modo affidabile le menzioni su 50+ paragrafi. Usa una finestra scorrevole + merge.

## Usalo

Lo stack del 2026:

| Situazione | Scelta |
|-----------|------|
| Inglese, singolo documento | `en_coreference_web_trf` (spaCy-experimental) o la coref neurale di AllenNLP |
| Multilingue | SpanBERT / XLM-R addestrati su OntoNotes o Multilingual CoNLL |
| Coref di eventi cross-documento | Modelli end-to-end specializzati (SOTA 2025–26) |
| Baseline rapida con LLM | GPT-4o / Claude con un prompt di coref a output strutturato |
| Sistemi di dialogo in produzione | Fallback basato su regole + modello neurale primario + revisione manuale per gli slot critici |

Il pattern di integrazione che va in produzione nel 2026: esegui prima la NER, poi la coref, poi unisci i cluster di coref nelle entità NER. I task a valle vedono un'entità per cluster, non un'entità per menzione.

## Mettilo in produzione

Salva come `outputs/skill-coref-picker.md`:

```markdown
---
name: coref-picker
description: Pick a coreference approach, evaluation plan, and integration strategy.
version: 1.0.0
phase: 5
lesson: 24
tags: [nlp, coref, information-extraction]
---

Given a use case (single-doc / multi-doc, domain, language), output:

1. Approach. Rule-based / neural span-based / LLM-prompted / hybrid. One-sentence reason.
2. Model. Named checkpoint if neural.
3. Integration. Order of operations: tokenize → NER → coref → downstream task.
4. Evaluation. CoNLL F1 (MUC + B³ + CEAF-φ4 average) on held-out set + manual cluster review on 20 documents.

Refuse LLM-only coref for documents over 2,000 tokens without sliding-window merge. Refuse any pipeline that runs coref without a mention-level precision-recall report. Flag gender-heuristic systems deployed in demographically diverse text.
```

## Esercizi

1. **Facile.** Esegui il resolver basato su regole in `code/main.py` su 5 paragrafi scritti a mano. Misura l'accuratezza dei collegamenti tra menzioni rispetto alla ground truth.
2. **Medio.** Usa un modello neurale di coref preaddestrato su un articolo di notizie. Confronta i cluster con la tua annotazione manuale. Dove ha sbagliato?
3. **Difficile.** Costruisci una pipeline di NER potenziata dalla coref: prima la NER, poi il merge tramite i cluster di coref. Misura il miglioramento nella copertura delle entità rispetto alla sola NER su 100 articoli.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Menzione (mention) | Un riferimento | Uno span di testo che si riferisce a un'entità (nome, pronome, sintagma nominale). |
| Antecedente | Ciò a cui si riferisce "esso" | La menzione precedente con cui una successiva è coreferente. |
| Cluster | Le menzioni dell'entità | Insieme di menzioni che si riferiscono tutte alla stessa entità del mondo reale. |
| Anafora | Riferimento all'indietro | Una menzione successiva si riferisce a una precedente ("lui" → "John"). |
| Catafora | Riferimento in avanti | Una menzione precedente si riferisce a una successiva ("Quando lui arrivò, John..."). |
| Bridging | Riferimento implicito | "Ho comprato un'auto. Le ruote erano pessime." (le ruote di QUELLA auto.) |
| CoNLL F1 | Il numero nelle classifiche | Media degli F1 di MUC, B³, CEAF-φ4. |

## Letture consigliate

- [Jurafsky & Martin, SLP3 Cap. 26 — Coreference Resolution and Entity Linking](https://web.stanford.edu/~jurafsky/slp3/26.pdf) — il capitolo di riferimento del manuale.
- [Lee et al. (2017). End-to-end Neural Coreference Resolution](https://arxiv.org/abs/1707.07045) — end-to-end basato su span.
- [Joshi et al. (2020). SpanBERT](https://arxiv.org/abs/1907.10529) — un preaddestramento che migliora la coref.
- [Pradhan et al. (2012). CoNLL-2012 Shared Task](https://aclanthology.org/W12-4501/) — il benchmark.
- [Hobbs (1978). Resolving Pronoun References](https://www.sciencedirect.com/science/article/pii/0024384178900064) — il classico basato su regole.
