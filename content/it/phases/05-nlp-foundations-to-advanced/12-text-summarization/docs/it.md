# Riassunto automatico del testo

> I sistemi estrattivi ti dicono che cosa ha detto il documento. I sistemi astrattivi ti dicono che cosa intendeva l'autore. Compiti diversi, insidie diverse.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 02 (BoW + TF-IDF), Phase 5 · 11 (Machine Translation)
**Time:** ~75 minutes

## Il problema

Nel tuo feed arriva un articolo di 2.000 parole. Ti servono 120 parole che lo riassumano. Puoi scegliere le tre frasi più importanti dell'articolo (approccio estrattivo) oppure riscrivere il contenuto con parole tue (approccio astrattivo). Entrambi si chiamano riassunto automatico (summarization). Sono problemi completamente diversi.

Il riassunto estrattivo è un problema di ranking. Assegni uno score a ogni frase e restituisci le prime `k`. L'output è sempre grammaticale, perché è copiato alla lettera. Il rischio è perdere contenuti distribuiti lungo tutto l'articolo.

Il riassunto astrattivo è un problema di generazione. Un transformer produce testo nuovo condizionato sull'input. L'output è scorrevole e compresso, ma può contenere allucinazioni: fatti che nella fonte non c'erano. Il rischio è l'invenzione presentata con sicurezza.

Questa lezione li costruisce entrambi, ciascuno con la sua modalità di errore tipica.

## Il concetto

![TextRank estrattivo e transformer astrattivo a confronto](../assets/summarization.svg)

**Estrattivo.** Tratta l'articolo come un grafo in cui i nodi sono le frasi e gli archi sono le similarità. Esegui PageRank (o qualcosa di simile) sul grafo per assegnare a ogni frase uno score in base a quanto è collegata a tutto il resto. Le frasi con lo score più alto formano il riassunto. L'implementazione canonica è **TextRank** (Mihalcea e Tarau, 2004).

**Astrattivo.** Fai il fine-tuning di un transformer encoder-decoder (BART, T5, Pegasus) su coppie documento-riassunto. In inferenza, il modello legge il documento e genera il riassunto token per token tramite la cross-attention. Pegasus, in particolare, usa un obiettivo di pre-addestramento basato sulle frasi mancanti (gap-sentence) che lo rende eccellente nel riassunto anche senza molto fine-tuning.

La valutazione si fa con **ROUGE** (Recall-Oriented Understudy for Gisting Evaluation). ROUGE-1 e ROUGE-2 misurano la sovrapposizione di unigrammi e bigrammi. ROUGE-L misura la sottosequenza comune più lunga. Più alto è meglio, ma 40 di ROUGE-L è già "buono" e 50 è "eccezionale". Ogni paper riporta tutte e tre le metriche. Usa il pacchetto `rouge-score`.

```figure
summarize-collapse
```

## Costruiscilo

### Passo 1: TextRank (estrattivo)

```python
import math
import re
from collections import Counter


def sentence_split(text):
    return re.split(r"(?<=[.!?])\s+", text.strip())


def similarity(s1, s2):
    w1 = Counter(s1.lower().split())
    w2 = Counter(s2.lower().split())
    intersection = sum((w1 & w2).values())
    denom = math.log(len(w1) + 1) + math.log(len(w2) + 1)
    if denom == 0:
        return 0.0
    return intersection / denom


def textrank(text, top_k=3, damping=0.85, iterations=50, epsilon=1e-4):
    sentences = sentence_split(text)
    n = len(sentences)
    if n <= top_k:
        return sentences

    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                sim[i][j] = similarity(sentences[i], sentences[j])

    scores = [1.0] * n
    for _ in range(iterations):
        new_scores = [1 - damping] * n
        for i in range(n):
            total_out = sum(sim[i]) or 1e-9
            for j in range(n):
                if sim[i][j] > 0:
                    new_scores[j] += damping * sim[i][j] / total_out * scores[i]
        if max(abs(s - ns) for s, ns in zip(scores, new_scores)) < epsilon:
            scores = new_scores
            break
        scores = new_scores

    ranked = sorted(range(n), key=lambda k: scores[k], reverse=True)[:top_k]
    ranked.sort()
    return [sentences[i] for i in ranked]
```

Due cose meritano di essere nominate. La funzione di similarità usa la sovrapposizione di parole normalizzata con il logaritmo, cioè la variante originale di TextRank. Funziona anche il coseno tra vettori TF-IDF. Il fattore di smorzamento (damping) 0.85 e il numero di iterazioni sono i valori predefiniti di PageRank.

### Passo 2: astrattivo con BART

```python
from transformers import pipeline

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

article = """(long news article text)"""

summary = summarizer(article, max_length=120, min_length=60, do_sample=False)
print(summary[0]["summary_text"])
```

BART-large-CNN ha ricevuto il fine-tuning sul corpus CNN/DailyMail. Produce riassunti in stile giornalistico senza alcuna configurazione. Per altri domini (articoli scientifici, dialoghi, testi legali) usa il checkpoint Pegasus corrispondente oppure fai il fine-tuning sui tuoi dati di destinazione.

### Passo 3: valutazione con ROUGE

```python
from rouge_score import rouge_scorer

scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
scores = scorer.score(reference_summary, generated_summary)
print({k: round(v.fmeasure, 3) for k, v in scores.items()})
```

Usa sempre lo stemming. Senza, "running" e "run" contano come parole diverse e ROUGE sottostima la sovrapposizione.

### Oltre ROUGE (la valutazione dei riassunti nel 2026)

ROUGE è stata la metrica dominante per il riassunto per vent'anni, e nel 2026 da sola non basta più. Una meta-analisi su larga scala dei paper di NLG ha mostrato che:

- **BERTScore** (similarità tra embedding contestuali) ha guadagnato terreno fino al 2023 e oggi viene riportato accanto a ROUGE nella maggior parte dei paper sul riassunto.
- **BARTScore** tratta la valutazione come generazione: dà uno score al riassunto in base a quanto è probabile secondo un BART pre-addestrato, data la fonte.
- **MoverScore** (Earth Mover's Distance sugli embedding contestuali) ha raggiunto il primo posto nei benchmark di riassunto del 2025, perché coglie la sovrapposizione semantica meglio di ROUGE.
- **FactCC** e la **fedeltà basata su QA** erano comuni nel 2021-2023; oggi spesso sono sostituiti da **G-Eval** (una catena di prompt per GPT-4 che valuta coerenza, consistenza, scorrevolezza e pertinenza con ragionamento chain-of-thought).
- **G-Eval** e approcci simili con un LLM come giudice concordano con il giudizio umano circa l'80% delle volte, quando le rubriche sono ben progettate.

Raccomandazione per la produzione: riporta ROUGE-L per il confronto con i lavori precedenti, BERTScore per la sovrapposizione semantica, G-Eval per coerenza e fattualità. Calibra il tutto su 50-100 riassunti etichettati da persone.

### Passo 4: il problema della fattualità

I riassunti astrattivi sono soggetti ad allucinazioni. Quelli estrattivi hanno un rischio di allucinazione molto più basso, perché l'output è copiato alla lettera dalla fonte. Possono comunque fuorviare, se le frasi sorgente vengono decontestualizzate, sono superate o vengono citate fuori ordine. È il motivo principale per cui i sistemi in produzione preferiscono ancora i metodi estrattivi per i contenuti vicini alla compliance.

I tipi di allucinazione da saper nominare:

- **Scambio di entità.** La fonte dice "John Smith". Il riassunto dice "John Brown".
- **Deriva dei numeri.** La fonte dice "25,000". Il riassunto dice "25 million".
- **Inversione di polarità.** La fonte dice "ha rifiutato l'offerta". Il riassunto dice "ha accettato l'offerta".
- **Invenzione di fatti.** La fonte non cita il CEO. Il riassunto dice che il CEO ha approvato.

Approcci di valutazione che funzionano:

- **FactCC.** Un classificatore binario addestrato sull'implicazione (entailment) tra frase sorgente e frase del riassunto. Predice fattuale/non fattuale.
- **Fattualità basata su QA.** Fai a un modello di QA domande le cui risposte stanno nella fonte. Se il riassunto supporta risposte diverse, segnalalo.
- **F1 a livello di entità.** Confronta le entità nominate nella fonte e nel riassunto. Le entità presenti solo nel riassunto sono sospette.

Per tutto ciò che è rivolto agli utenti e in cui la fattualità conta (notizie, medicina, diritto, finanza), l'estrattivo è la scelta predefinita più sicura. L'astrattivo richiede un controllo di fattualità nel ciclo.

## Usalo

Lo stack del 2026:

| Caso d'uso | Consigliato |
|---------|-------------|
| Notizie, riassunto di 3-5 frasi, inglese | `facebook/bart-large-cnn` |
| Articoli scientifici | `google/pegasus-pubmed` o un T5 adattato |
| Multi-documento, testi lunghi | Qualsiasi LLM con contesto da 32k+, guidato da prompt |
| Riassunto di dialoghi | `philschmid/bart-large-cnn-samsum` |
| Estrattivo, basso rischio di allucinazione per costruzione | TextRank oppure LSA / LexRank di `sumy` |

Nel 2026 gli LLM con contesto lungo spesso battono i modelli specializzati, quando il calcolo non è un vincolo. Il compromesso è costo e riproducibilità: i modelli specializzati danno output più coerenti.

## Mettilo in produzione

Salva come `outputs/skill-summary-picker.md`:

```markdown
---
name: summary-picker
description: Pick extractive or abstractive, named library, factuality check.
version: 1.0.0
phase: 5
lesson: 12
tags: [nlp, summarization]
---

Given a task (document type, compliance requirement, length, compute budget), output:

1. Approach. Extractive or abstractive. Explain in one sentence why.
2. Starting model / library. Name it. `sumy.TextRankSummarizer`, `facebook/bart-large-cnn`, `google/pegasus-pubmed`, or an LLM prompt.
3. Evaluation plan. ROUGE-1, ROUGE-2, ROUGE-L (use rouge-score with stemming). Plus factuality check if abstractive.
4. One failure mode to probe. Entity swap is the most common in abstractive news summarization; flag samples where source entities do not appear in summary.

Refuse abstractive summarization for medical, legal, financial, or regulated content without a factuality gate. Flag input over the model's context window as needing chunked map-reduce summarization (not just truncation).
```

## Esercizi

1. **Facile.** Esegui TextRank su 5 articoli di notizie. Confronta le 3 frasi migliori con un riassunto di riferimento. Misura ROUGE-L. Su articoli in stile CNN/DailyMail dovresti vedere valori di ROUGE-L tra 30 e 45.
2. **Medio.** Implementa la fattualità a livello di entità: estrai le entità nominate dalla fonte e dal riassunto (spaCy), calcola la recall delle entità della fonte nel riassunto e la precisione delle entità del riassunto rispetto alla fonte. Precisione alta e recall bassa significano un riassunto sicuro ma stringato; precisione bassa significa entità allucinate.
3. **Difficile.** Confronta BART-large-CNN con un LLM (Claude o GPT-4) su 50 articoli CNN/DailyMail. Riporta ROUGE-L, fattualità (tramite F1 sulle entità) e costo per riassunto. Documenta dove vince ciascuno.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Estrattivo | Scegliere frasi | Restituire frasi copiate alla lettera dalla fonte. Non produce mai allucinazioni. |
| Astrattivo | Riscrivere | Generare testo nuovo condizionato sulla fonte. Può produrre allucinazioni. |
| ROUGE | Metrica per i riassunti | Sovrapposizione di n-grammi / LCS tra l'output del sistema e il riferimento. |
| TextRank | Estrattivo basato su grafo | PageRank sul grafo di similarità tra frasi. |
| Fattualità | È corretto? | Se le affermazioni del riassunto sono supportate dalla fonte. |
| Allucinazione | Contenuto inventato | Contenuto del riassunto che la fonte non supporta. |

## Letture consigliate

- [Mihalcea and Tarau (2004). TextRank: Bringing Order into Texts](https://aclanthology.org/W04-3252/) — il paper canonico sull'approccio estrattivo.
- [Lewis et al. (2019). BART: Denoising Sequence-to-Sequence Pre-training](https://arxiv.org/abs/1910.13461) — il paper di BART.
- [Zhang et al. (2019). PEGASUS: Pre-training with Extracted Gap-sentences](https://arxiv.org/abs/1912.08777) — Pegasus e l'obiettivo gap-sentence.
- [Lin (2004). ROUGE: A Package for Automatic Evaluation of Summaries](https://aclanthology.org/W04-1013/) — il paper di ROUGE.
- [Maynez et al. (2020). On Faithfulness and Factuality in Abstractive Summarization](https://arxiv.org/abs/2005.00661) — il paper che descrive il panorama della fattualità.
