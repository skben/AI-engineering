# Metriche classiche

> BLEU, ROUGE-L, F1, exact-match, accuracy. Cinque metriche che ancora oggi compongono la maggior parte dei numeri di valutazione degli LLM pubblicati. Implementale una per una dai principi di base, così sai cosa significa il numero.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 Track B foundations, lesson 70
**Time:** ~90 min

## Obiettivi di apprendimento

- Implementare exact-match, F1 e accuracy a livello di token con regole di tokenizzazione esplicite.
- Implementare BLEU-4 da zero: precisione n-gram modificata, media geometrica per n da 1 a 4, penalità di brevità.
- Implementare ROUGE-L tramite la sottosequenza comune più lunga, con la combinazione F-beta di precision e recall.
- Smistare sul campo metric_name della lezione 70, così il runner resta indipendente dalla metrica.
- Fissare il comportamento con vettori di riferimento tratti da esempi svolti, non da una libreria di terze parti.

```figure
cd-bleu-overlap
```

## Perché reimplementare

Leggerai articoli che riportano BLEU 28.3 e altri che riportano BLEU 0.283. Troverai punteggi ROUGE-L che differiscono di dieci punti tra due librerie, perché una converte in minuscolo e l'altra no. Il modo più rapido per smettere di essere confusi è scrivere le metriche da soli, poi indicare la riga in cui si decide il tokenizer e la riga in cui si applica lo smoothing. Dopo, confrontare i numeri tra articoli diventa una questione di leggere la configurazione della metrica, non di discutere sulle librerie.

Bastano la libreria standard più numpy. BLEU è conteggio e un clamp. ROUGE-L è programmazione dinamica. F1 è un'intersezione di insiemi sui token. La parte più difficile è scegliere un tokenizer e attenersi a quello.

## Tokenizzazione

Il tokenizer è `re.findall(r"\w+", text.lower())`. Minuscolo, sequenze di caratteri di parola (lettere, cifre e underscore), tutto il resto scartato. Ogni metrica di questa lezione usa esattamente questo tokenizer. Il runner non può sceglierlo. Se cambi tokenizer, stai eseguendo un benchmark diverso.

```python
TOKEN_RE = re.compile(r"\w+", re.UNICODE)
def tokenize(text):
    return TOKEN_RE.findall(text.lower())
```

È una semplificazione voluta. Le configurazioni di produzione dovranno occuparsi di CJK, contrazioni e identificatori di codice. Il punto della lezione è che il tokenizer è un contratto, non una manopola.

## Exact match

```python
def exact_match(pred, targets):
    return float(any(pred.strip() == t.strip() for t in targets))
```

Restituisce 1.0 o 0.0 per ogni task. L'aggregato su un dataset è la media. È il cavallo di battaglia per aritmetica, MCQ e brevi task di classificazione.

## F1 a livello di token

Prepara il multiinsieme dei token per la predizione e per il target. La precision è l'intersezione dei multiinsiemi divisa per il multiinsieme della predizione. La recall è la stessa intersezione divisa per il multiinsieme del target. F1 è la media armonica. L'implementazione gestisce i casi limite di predizione vuota e target vuoto.

```mermaid
flowchart LR
    A[pred text] -->|tokenize| P[pred tokens]
    B[target text] -->|tokenize| T[target tokens]
    P --> X[multiset intersection]
    T --> X
    X --> PR[precision = inter / pred]
    X --> RE[recall = inter / target]
    PR --> F[F1 = 2 P R / P + R]
    RE --> F
```

Per i task con più target prendiamo l'F1 migliore sulla lista dei target. Corrisponde al comportamento in stile SQuAD ampiamente riportato in letteratura.

## BLEU-4

BLEU è la metrica canonica della traduzione automatica e compare ancora nei lavori sul riassunto. La formulazione che usiamo è BLEU-4 a livello di frase, calcolato per ogni coppia predizione-riferimento, con la penalità di brevità standard e lo smoothing additivo di uno sui conteggi degli n-gram modificati, così un singolo 4-gram mancante non porta il punteggio a zero.

Per ogni coppia candidato-riferimento contiamo la precisione n-gram modificata per n uguale a 1, 2, 3, 4. La precisione modificata limita il conteggio degli n-gram del candidato al conteggio massimo di quell'n-gram in un qualsiasi riferimento, così un candidato non può gonfiare il punteggio ripetendo una frase. La media geometrica delle quattro precisioni viene moltiplicata per la penalità di brevità.

```mermaid
flowchart TD
    A[candidate tokens] --> B[count n-grams n=1..4]
    R[reference tokens] --> C[max count per n-gram]
    B --> D[clipped n-gram count]
    C --> D
    D --> E[modified precision p_n]
    A --> F[candidate length c]
    R --> G[reference length r]
    F --> BP[BP = 1 if c>=r else exp 1 - r/c]
    G --> BP
    E --> M[geometric mean of p_n]
    M --> S[BLEU = BP * geo mean]
    BP --> S
```

La regola di smoothing è quella che Lin e Och chiamano metodo 1: somma uno sia al numeratore sia al denominatore di ogni precisione n-gram prima di calcolare il logaritmo. Così si evita `log 0` quando un riferimento non ha alcun 4-gram corrispondente, e il valore resta vicino a quello non smussato sui candidati lunghi.

## ROUGE-L

ROUGE-L confronta la sottosequenza comune più lunga (LCS) delle sequenze di token del candidato e del riferimento. La LCS cattura l'ordine delle parole senza imporre la contiguità, ed è per questo che è la metrica di riassunto predefinita. Calcoliamo la lunghezza della LCS con una tabella di programmazione dinamica standard, poi ricaviamo la recall come `lcs / lunghezza del riferimento`, la precision come `lcs / lunghezza del candidato`, e le combiniamo con F-beta, dove beta uguale a uno dà la forma simmetrica F1.

```python
def lcs_length(a, b):
    n, m = len(a), len(b)
    dp = numpy.zeros((n + 1, m + 1), dtype=int)
    for i in range(n):
        for j in range(m):
            if a[i] == b[j]:
                dp[i+1, j+1] = dp[i, j] + 1
            else:
                dp[i+1, j+1] = max(dp[i+1, j], dp[i, j+1])
    return int(dp[n, m])
```

La tabella numpy rende l'implementazione leggibile; andrebbero bene anche liste Python pure. I task che scelgono ROUGE-L pagano il costo $O(n m)$ per task. Per lunghezze tipiche di un riassunto resta sotto il millisecondo.

## Accuracy

Per i task di classificazione l'accuracy si riduce all'exact-match: la predizione vale 1 se corrisponde a un qualsiasi target normalizzato nella lista. La esponiamo come funzione separata, così il dispatcher può smistare su `metric_name` senza confronti di stringhe dentro il runner.

## Contratto di dispatch

L'unico punto di ingresso è `score(metric_name, prediction, targets)`. Restituisce un float in `[0, 1]`. Il runner non si ramifica sul nome della metrica. Passa la chiamata e scrive il risultato. È la superficie che la lezione 75 collegherà alla specifica dei task della lezione 70.

```python
def score(metric_name, pred, targets):
    if metric_name == "exact_match":
        return exact_match(pred, targets)
    if metric_name == "f1":
        return max(f1_score(pred, t) for t in targets)
    if metric_name == "bleu_4":
        return max(bleu4(pred, t) for t in targets)
    if metric_name == "rouge_l":
        return max(rouge_l(pred, t) for t in targets)
    if metric_name == "accuracy":
        return accuracy(pred, targets)
    raise ValueError(f"unknown metric_name: {metric_name}")
```

`code_exec` è gestito nella lezione 72 e inserito lì nel dispatcher.

## Cosa non fa questa lezione

Non chiama un modello. Non normalizza le generazioni oltre quanto hanno già fatto le regole di post-elaborazione della lezione 70. Non calcola intervalli di confidenza. Non fa BLEURT o BERTScore (richiedono un modello e stanno in un'altra lezione). Il punto è la base: cinque metriche, un tokenizer, una tabella di dispatch.

## Come leggere il codice

`main.py` definisce ogni metrica come funzione libera più il dispatcher. I vettori di riferimento stanno nel blocco `_reference_examples` in fondo al file. La demo esegue il dispatcher su otto esempi e stampa i punteggi per metrica. I test in `code/tests/test_metrics.py` fissano i vettori di riferimento e mettono sotto stress ogni caso limite (predizione vuota, riferimento vuoto, nessun token in comune, exact match, clipping di una frase ripetuta).

Leggi `main.py` dall'alto in basso. Le funzioni sono ordinate per complessità. exact_match e accuracy sono una riga ciascuna. F1 sono sei righe. BLEU e ROUGE-L sono le parti pesanti e includono commenti dettagliati sulla regola di smoothing e sulla ricorrenza della LCS.

## Per andare oltre

Le metriche classiche sono necessarie, non sufficienti. Premiano la sovrapposizione superficiale e perdono il significato. La soluzione è sovrapporre metriche basate su modelli (BLEURT, BERTScore, GEval) una volta che ti fidi della base classica. È una lezione successiva. Per ora: fai funzionare queste cinque, fissale con dei test e avrai uno stack di metriche verificabile, veloce e riproducibile.
