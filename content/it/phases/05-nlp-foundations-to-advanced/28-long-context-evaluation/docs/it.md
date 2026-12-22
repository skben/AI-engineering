# Valutazione del contesto lungo — NIAH, RULER, LongBench, MRCR

> Gemini 3 Pro dichiara 10M token di contesto. A 1M token, MRCR a 8 needle scende al 26.3%. Dichiarato ≠ utilizzabile. La valutazione del contesto lungo ti dice la capacità reale del modello che stai mettendo in produzione.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 13 (Question Answering), Phase 5 · 23 (Chunking Strategies)
**Time:** ~60 minutes

## Il problema

Hai un contratto di 200 pagine. Il modello dichiara una finestra di contesto da 1M token. Incolli il contratto e chiedi: "Qual è la clausola di recesso?" Il modello risponde, ma risponde partendo dal frontespizio, perché la clausola di recesso si trova a 120k token di profondità, oltre il punto in cui il modello presta davvero attenzione.

Questo è il divario di capacità del contesto nel 2026. Le schede tecniche dicono 1M o 10M. La realtà dice che ne è utilizzabile il 60-70%, e "utilizzabile" dipende dal compito.

- **Recupero (singolo needle in un haystack):** quasi perfetto fino al massimo dichiarato sui modelli di frontiera.
- **Multi-hop / aggregazione:** peggiora bruscamente oltre ~128k nella maggior parte dei modelli.
- **Ragionamento su fatti dispersi:** è il primo compito a fallire.

La valutazione del contesto lungo misura questi assi. Questa lezione nomina i benchmark, spiega cosa misura davvero ciascuno e come costruire un test needle personalizzato per il tuo dominio.

## Il concetto

![NIAH baseline, RULER multi-task, LongBench holistic](../assets/long-context-eval.svg)

**Needle-in-a-Haystack (NIAH, 2023).** Inserisci un fatto ("la parola magica è ananas") a una profondità controllata in un contesto lungo. Chiedi al modello di recuperarlo. Fai variare profondità × lunghezza. È il benchmark originale per il contesto lungo. I modelli di frontiera ormai lo saturano: è una base di partenza necessaria ma non sufficiente.

**RULER (Nvidia, 2024).** 13 tipi di compito in 4 categorie: recupero (single / multi-key / multi-value), tracciamento multi-hop (variable tracking), aggregazione (frequenza delle parole comuni), QA. Lunghezza del contesto configurabile (da 4k a 128k+). Rivela i modelli che saturano NIAH ma falliscono sul multi-hop. Nella release del 2024, solo la metà di 17 modelli che dichiaravano un contesto da 32k+ manteneva la qualità a 32k.

**LongBench v2 (2024).** 503 domande a risposta multipla, contesti da 8k a 2M di parole, sei categorie di compiti: QA su documento singolo, QA su più documenti, long in-context learning, dialogo lungo, repository di codice, dati strutturati lunghi. Il benchmark di produzione per il comportamento reale sul contesto lungo.

**MRCR (Multi-Round Coreference Resolution).** Coreferenza multi-turno su larga scala. Varianti a 8, 24 e 100 needle. Mostra quanti fatti un modello riesce a gestire prima che l'attenzione si degradi.

**NoLiMa.** "Non-lexical needle". Il needle e la query non condividono alcuna sovrapposizione letterale; il recupero richiede un passaggio di ragionamento semantico. Più difficile di NIAH.

**HELMET.** Concatena molti documenti e pone una domanda su uno qualsiasi. Testa l'attenzione selettiva.

**BABILong.** Incorpora catene di ragionamento bAbI dentro haystack irrilevanti. Testa il ragionamento in un haystack, non solo il recupero.

### Cosa riportare davvero

- **Finestra di contesto dichiarata.** Il numero della scheda tecnica.
- **Lunghezza effettiva di recupero.** Superamento di NIAH a una certa soglia (es. 90%).
- **Lunghezza effettiva di ragionamento.** Superamento del compito multi-hop o di aggregazione a quella soglia.
- **Curva di degradazione.** Accuratezza rispetto alla lunghezza del contesto, tracciata per tipo di compito.

Due numeri per la tua scheda tecnica: effettivo per il recupero e effettivo per il ragionamento. Di solito quello per il ragionamento è il 25-50% della finestra dichiarata.

```figure
gx-niah-decay
```

## Costruiscilo

### Passo 1: un NIAH personalizzato per il tuo dominio

Vedi `code/main.py`. Lo scheletro:

```python
def build_haystack(filler_text, needle, depth_ratio, total_tokens):
    if not (0.0 <= depth_ratio <= 1.0):
        raise ValueError(f"depth_ratio must be in [0, 1], got {depth_ratio}")
    if total_tokens <= 0:
        raise ValueError(f"total_tokens must be positive, got {total_tokens}")

    filler_tokens = tokenize(filler_text)
    needle_tokens = tokenize(needle)
    if not filler_tokens:
        raise ValueError("filler_text produced no tokens")

    # Repeat filler until long enough to fill the haystack body.
    body_len = max(total_tokens - len(needle_tokens), 0)
    while len(filler_tokens) < body_len:
        filler_tokens = filler_tokens + filler_tokens
    filler_tokens = filler_tokens[:body_len]

    insert_at = min(int(body_len * depth_ratio), body_len)
    haystack = filler_tokens[:insert_at] + needle_tokens + filler_tokens[insert_at:]
    return " ".join(haystack)


def score_niah(model, haystack, question, expected):
    answer = model.complete(f"Context: {haystack}\nQ: {question}\nA:", max_tokens=50)
    return 1 if expected.lower() in answer.lower() else 0
```

Fai variare `depth_ratio` ∈ {0, 0.25, 0.5, 0.75, 1.0} × `total_tokens` ∈ {1k, 4k, 16k, 64k}. Traccia la heatmap. Quella è la scheda NIAH del tuo modello target.

### Passo 2: una variante multi-needle

```python
def build_multi_needle(filler, needles, total_tokens):
    depths = [0.1, 0.4, 0.7]
    chunks = [filler[:int(total_tokens * 0.1)]]
    for depth, needle in zip(depths, needles):
        chunks.append(needle)
        next_chunk = filler[int(total_tokens * depth): int(total_tokens * (depth + 0.3))]
        chunks.append(next_chunk)
    return " ".join(chunks)
```

Domande come "Quali sono le tre parole magiche?" richiedono di recuperarle tutte e tre. Il successo con un singolo needle non permette di prevedere il successo con più needle.

### Passo 3: tracciamento multi-hop di variabili (stile RULER)

```python
haystack = """X1 = 42. ... (filler) ... X2 = X1 + 10. ... (filler) ... X3 = X2 * 2."""
question = "What is X3?"
```

La risposta richiede di concatenare tre assegnazioni. I modelli di frontiera a 128k spesso scendono al 50-70% di accuratezza qui.

### Passo 4: LongBench v2 sul tuo stack

```python
from datasets import load_dataset
longbench = load_dataset("THUDM/LongBench-v2")

def eval_model_on_longbench(model, subset="single-doc-qa"):
    tasks = [x for x in longbench["test"] if x["task"] == subset]
    correct = 0
    for x in tasks:
        answer = model.complete(x["context"] + "\n\nQ: " + x["question"], max_tokens=20)
        if normalize(answer) == normalize(x["answer"]):
            correct += 1
    return correct / len(tasks)
```

Riporta l'accuratezza per categoria. I punteggi aggregati nascondono grandi differenze tra i compiti.

## Insidie

- **Valutazione solo con NIAH.** Superare NIAH a 1M token non dice nulla sul multi-hop. Esegui sempre RULER o un test multi-hop personalizzato.
- **Campionamento uniforme della profondità.** Molte implementazioni testano solo depth=0.5. Testa depth=0, 0.25, 0.5, 0.75, 1.0: l'effetto "lost in the middle" è reale.
- **Sovrapposizione lessicale con il filler.** Se il needle condivide parole chiave con il filler, il recupero diventa banale. Usa needle senza sovrapposizione, in stile NoLiMa.
- **Ignorare la latenza.** I prompt da 1M token impiegano 30-120 secondi per il prefill. Misura il time-to-first-token insieme all'accuratezza.
- **Numeri dichiarati dai fornitori.** OpenAI, Google e Anthropic pubblicano tutti i propri punteggi. Rieseguili sempre in modo indipendente sul tuo caso d'uso.

## Usalo

Lo stack del 2026:

| Situazione | Benchmark |
|-----------|-----------|
| Controllo rapido di sanità | NIAH personalizzato a 3 profondità × 3 lunghezze |
| Scelta del modello per la produzione | RULER (13 compiti) alla tua lunghezza target |
| Qualità del QA nel mondo reale | Sottoinsieme single-doc-QA di LongBench v2 |
| Ragionamento multi-hop | BABILong o tracciamento di variabili personalizzato |
| Conversazionale / dialogo | MRCR a 8 needle alla tua lunghezza target |
| Regressione all'aggiornamento del modello | Harness interno fisso NIAH + RULER, eseguito a ogni nuovo modello |

Regola pratica per la produzione: non fidarti mai di una finestra di contesto finché non hai NIAH + 1 compito di ragionamento alla lunghezza che intendi usare.

## Mettilo in produzione

Salva come `outputs/skill-long-context-eval.md`:

```markdown
---
name: long-context-eval
description: Design a long-context evaluation battery for a given model and use case.
version: 1.0.0
phase: 5
lesson: 28
tags: [nlp, long-context, evaluation]
---

Given a target model, target context length, and use case, output:

1. Tests. NIAH depth × length grid; RULER multi-hop; custom domain task.
2. Sampling. Depths 0, 0.25, 0.5, 0.75, 1.0 at each length.
3. Metrics. Retrieval pass rate; reasoning pass rate; time-to-first-token; cost-per-query.
4. Cutoff. Effective retrieval length (90% pass) and effective reasoning length (70% pass). Report both.
5. Regression. Fixed harness, rerun on every model upgrade, surface deltas.

Refuse to trust a context window from the model card alone. Refuse NIAH-only evaluation for any multi-hop workload. Refuse vendor self-reported long-context scores as independent evidence.
```

## Esercizi

1. **Facile.** Costruisci un NIAH con 3 profondità (0.25, 0.5, 0.75) × 3 lunghezze (1k, 4k, 16k). Eseguilo su un modello qualsiasi. Traccia il tasso di successo come heatmap 3×3.
2. **Medio.** Aggiungi una variante a 3 needle. Misura il recupero di tutti e 3 a ogni lunghezza. Confrontalo con il tasso di successo a singolo needle alla stessa lunghezza.
3. **Difficile.** Costruisci un compito di tracciamento di variabili (X1 → X2 → X3, con 3 hop) incorporato in 64k di filler. Misura l'accuratezza su 3 modelli di frontiera. Riporta la lunghezza effettiva di ragionamento per modello.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| NIAH | Needle in haystack | Pianta un fatto nel filler e chiedi al modello di recuperarlo. |
| RULER | NIAH potenziato | 13 tipi di compito tra recupero / multi-hop / aggregazione / QA. |
| Contesto effettivo | La capacità reale | Lunghezza alla quale l'accuratezza resta sopra la soglia. |
| Lost in the middle | Bias di profondità | I modelli prestano poca attenzione al contenuto al centro di input lunghi. |
| Multi-needle | Molti fatti insieme | Più fatti piantati; testa la gestione dell'attenzione, non solo il recupero. |
| MRCR | Coreferenza multi-round | Coreferenza a 8, 24 o 100 needle; espone la saturazione dell'attenzione. |
| NoLiMa | Needle non lessicale | Needle e query non condividono token letterali; richiede ragionamento. |

## Letture consigliate

- [Kamradt (2023). Needle in a Haystack analysis](https://github.com/gkamradt/LLMTest_NeedleInAHaystack) — il repo NIAH originale.
- [Hsieh et al. (2024). RULER: What's the Real Context Size of Your Long-Context LMs?](https://arxiv.org/abs/2404.06654) — il benchmark multi-task.
- [Bai et al. (2024). LongBench v2](https://arxiv.org/abs/2412.15204) — valutazione del contesto lungo nel mondo reale.
- [Modarressi et al. (2024). NoLiMa: Non-lexical needles](https://arxiv.org/abs/2404.06666) — needle più difficili.
- [Kuratov et al. (2024). BABILong](https://arxiv.org/abs/2406.10149) — ragionamento in un haystack.
- [Liu et al. (2024). Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) — il paper sul bias di profondità.
