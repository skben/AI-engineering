# Evaluation: Benchmarks, Evals, LM Harness

> Legge di Goodhart: quando una misura diventa un obiettivo, smette di essere una buona misura. Ogni laboratorio di frontiera manipola i benchmark. I punteggi MMLU salgono, mentre i modelli ancora non riescono a contare in modo affidabile le R in "strawberry." L'unica valutazione che conta è la TUA -- sul TUO task, con i TUOI dati.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 10, Lessons 01-05 (LLMs from Scratch)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Costruire un harness di valutazione personalizzato che esegue benchmark a scelta multipla e a risposta aperta su un language model
- Spiegare perché i benchmark standard (MMLU, HumanEval) si saturano e non riescono a distinguere i modelli di frontiera
- Implementare eval specifiche per un task con metriche appropriate: exact match, F1, BLEU e punteggio LLM-as-judge
- Progettare una suite di valutazione personalizzata per il tuo caso d'uso, senza affidarti solo alle classifiche pubbliche

## Il problema

MMLU è stato pubblicato nel 2020 con 15,908 domande su 57 materie. In tre anni, i modelli di frontiera lo hanno saturato. GPT-4 ha ottenuto l'86.4%. Claude 3 Opus l'86.8%. Llama 3 405B l'88.6%. La classifica si è compressa in un intervallo di 3 punti in cui le differenze sono rumore statistico, non reali divari di capacità.

Nel frattempo, quegli stessi modelli falliscono in compiti che un bambino di 10 anni risolve senza pensarci. Claude 3.5 Sonnet, con l'88.7% su MMLU, inizialmente non riusciva a contare le lettere in "strawberry" -- un compito che richiede zero conoscenza del mondo e zero ragionamento, solo un'iterazione a livello di carattere. HumanEval testa la generazione di codice con 164 problemi. I modelli ottengono più del 90% mentre producono ancora codice che va in crash sui casi limite che qualunque sviluppatore junior individuerebbe.

Il divario tra le prestazioni sui benchmark e l'affidabilità nel mondo reale è il problema centrale della valutazione degli LLM. I benchmark ti dicono come va un modello sul benchmark. Non ti dicono quasi nulla su come andrà quel modello sul tuo task specifico, con i tuoi dati specifici, nelle tue specifiche modalità di fallimento. Se stai costruendo un bot di assistenza clienti, MMLU è irrilevante. Se stai costruendo un assistente per il codice, HumanEval copre solo la generazione a livello di funzione -- non dice nulla su debugging, refactoring o spiegazione di codice distribuito su più file.

Ti servono eval personalizzate. Non perché i benchmark siano inutili -- sono utili per una selezione approssimativa dei modelli -- ma perché la valutazione finale deve corrispondere esattamente alle tue condizioni di deploy.

## Il concetto

### Il panorama delle valutazioni

Esistono tre categorie di valutazione, ciascuna con un diverso costo e una diversa qualità del segnale.

**I benchmark** sono suite di test standardizzate. MMLU, HumanEval, SWE-bench, MATH, ARC, HellaSwag. Esegui un modello sul benchmark e ottieni un punteggio. Il vantaggio: tutti usano lo stesso test, quindi puoi confrontare i modelli. Lo svantaggio: modelli e dati di addestramento contaminano sempre più questi benchmark. I laboratori addestrano su dati che includono le domande dei benchmark. I punteggi salgono. La capacità magari no.

**Le eval personalizzate** sono suite di test che costruisci per il tuo caso d'uso specifico. Definisci gli input, gli output attesi e la funzione di punteggio. Un riassuntore di documenti legali viene valutato su documenti legali. Un generatore di SQL viene valutato sullo schema del tuo database. Costano molto da creare, ma sono l'unica valutazione che predice le prestazioni in produzione.

**Le valutazioni umane** usano annotatori retribuiti per giudicare gli output del modello secondo criteri come utilità, correttezza, fluidità e sicurezza. Sono il gold standard per i task a risposta aperta in cui il punteggio automatico fallisce. Chatbot Arena ha raccolto più di 2 milioni di voti di preferenza umana su oltre 100 modelli. Lo svantaggio: costo ($0.10-$2.00 per giudizio) e velocità (da ore a giorni).

```mermaid
graph TD
    subgraph Eval["Evaluation Landscape"]
        direction LR
        B["Benchmarks\n(MMLU, HumanEval)\nCheap, standardized\nGameable, stale"]
        C["Custom Evals\nYour task, your data\nHighest signal\nExpensive to build"]
        H["Human Evals\n(Chatbot Arena)\nGold standard\nSlow, costly"]
    end

    B -->|"rough model selection"| C
    C -->|"ambiguous cases"| H

    style B fill:#1a1a2e,stroke:#ffa500,color:#fff
    style C fill:#1a1a2e,stroke:#51cf66,color:#fff
    style H fill:#1a1a2e,stroke:#e94560,color:#fff
```

### Perché i benchmark smettono di funzionare

Tre meccanismi fanno sì che i punteggi dei benchmark smettano di riflettere la capacità reale.

**Contaminazione dei dati.** I corpora di addestramento vengono raccolti da internet. Le domande dei benchmark vivono su internet. I modelli vedono le risposte durante l'addestramento. Non è barare in senso tradizionale -- i laboratori non includono intenzionalmente i dati dei benchmark. Ma lo scraping su scala web rende quasi impossibile escluderli.

**Insegnare per il test.** I laboratori ottimizzano le miscele di addestramento per le prestazioni sui benchmark. Se il 5% della miscela di addestramento è a scelta multipla in stile MMLU, il modello impara il formato e la distribuzione delle risposte. MMLU ha 4 opzioni di risposta. I modelli imparano che la distribuzione delle risposte è approssimativamente uniforme tra A/B/C/D, e questo aiuta anche quando il modello non conosce la risposta.

**Saturazione.** Quando ogni modello di frontiera ottiene l'85-90% su un benchmark, il benchmark smette di discriminare. Il restante 10-15% delle domande può essere ambiguo, etichettato male o richiedere conoscenze di dominio oscure. Passare dall'87% all'89% su MMLU può significare che il modello ha memorizzato altre due domande oscure, non che è diventato più intelligente.

### Perplexity: un rapido controllo di salute

La perplexity misura quanto un modello è sorpreso da una sequenza di token. Formalmente, è l'esponenziale della log-verosimiglianza negativa media:

```math
\text{PPL} = \exp\left(-\frac{1}{N} \sum_i \log P(\text{token}_i \mid \text{context})\right)
```

Una perplexity di 10 significa che il modello è, in media, incerto quanto lo sarebbe scegliendo in modo uniforme tra 10 opzioni a ogni posizione di token. Più bassa è, meglio è. GPT-2 ottiene una perplexity di ~30 su WikiText-103. GPT-3 ~20. Llama 3 8B ~7.

La perplexity è utile per confrontare modelli sullo stesso test set, ma ha dei punti ciechi. Un modello può avere una perplexity bassa perché è bravo a predire i pattern comuni, pur essendo pessimo sui pattern rari ma importanti. Inoltre non dice nulla su instruction following, ragionamento o accuratezza fattuale. Usala come controllo di coerenza, non come verdetto finale.

### LLM-as-Judge

Usa un modello forte per valutare l'output di un modello più debole. L'idea è semplice: chiedi a GPT-4o o a Claude Sonnet di valutare una risposta su una scala da 1 a 5 per correttezza, utilità e sicurezza. Costa circa $0.01 per giudizio con GPT-4o-mini e correla sorprendentemente bene con i giudizi umani -- circa l'80% di accordo sulla maggior parte dei task.

Il prompt di valutazione conta più del modello. Un prompt vago ("Rate this response") produce punteggi rumorosi. Un prompt strutturato con una rubrica ("Score 5 if the answer is factually correct and cites a source, 4 if correct but unsourced, 3 if partially correct...") produce punteggi coerenti e riproducibili.

Modalità di fallimento: i modelli giudice mostrano position bias (preferiscono la prima risposta nei confronti a coppie), verbosity bias (preferiscono le risposte più lunghe) e self-preference (GPT-4 valuta più in alto gli output di GPT-4 rispetto a output equivalenti di Claude). Mitigazioni: casualizzare l'ordine, normalizzare per la lunghezza, usare un giudice diverso dal modello che si sta valutando.

### Rating ELO da confronti a coppie

L'approccio di Chatbot Arena. Mostri due risposte allo stesso prompt provenienti da modelli diversi. Una persona (o un giudice LLM) sceglie la migliore. Da migliaia di questi confronti calcoli un rating ELO per ogni modello -- lo stesso sistema usato negli scacchi.

Vantaggi dell'ELO: la classifica relativa è più affidabile del punteggio assoluto, gestisce bene i pareggi e converge con meno confronti rispetto a valutare ogni output in modo indipendente. All'inizio del 2026, le classifiche di Chatbot Arena mostrano GPT-4o, Claude 3.5 Sonnet e Gemini 1.5 Pro a meno di 20 punti ELO l'uno dall'altro in cima.

```mermaid
graph LR
    subgraph ELO["ELO Rating Pipeline"]
        direction TB
        P["Prompt"] --> MA["Model A Output"]
        P --> MB["Model B Output"]
        MA --> J["Judge\n(Human or LLM)"]
        MB --> J
        J --> W["A Wins / B Wins / Tie"]
        W --> E["ELO Update\nK=32"]
    end

    style P fill:#1a1a2e,stroke:#0f3460,color:#fff
    style J fill:#1a1a2e,stroke:#e94560,color:#fff
    style E fill:#1a1a2e,stroke:#51cf66,color:#fff
```

### Framework di valutazione

**lm-evaluation-harness** (EleutherAI): il framework open-source standard per le valutazioni. Supporta più di 200 benchmark. Esegui qualsiasi modello Hugging Face su MMLU, HellaSwag, ARC e altri con un solo comando. È usato dalla Open LLM Leaderboard.

**RAGAS**: framework di valutazione pensato specificamente per le pipeline RAG. Misura la faithfulness (la risposta corrisponde al contesto recuperato?), la rilevanza (il contesto recuperato è rilevante per la domanda?) e la correttezza della risposta.

**promptfoo**: valutazione guidata da configurazione per il prompt engineering. Definisci i test case in YAML, li esegui su più modelli e ottieni un report pass/fail. Utile per il test di regressione dei prompt -- per assicurarti che una modifica al prompt non rompa i test case esistenti.

### Costruire eval personalizzate

L'unica valutazione che conta per la produzione. Il processo:

1. **Definisci il task.** Cosa deve fare esattamente il modello? Sii preciso. "Rispondere alle domande" è troppo vago. "Data un'email di reclamo di un cliente, estrai il nome del prodotto, la categoria del problema e il sentiment" è un task che puoi valutare.

2. **Crea i test case.** Minimo 50 per una eval di prototipo, 200+ per la produzione. Ogni test case è una coppia (input, expected_output). Includi i casi limite: input vuoti, input avversari, input ambigui, input in altre lingue.

3. **Definisci il punteggio.** Exact match per gli output strutturati. BLEU/ROUGE per la similarità testuale. LLM-as-judge per la qualità in task a risposta aperta. F1 per i task di estrazione. Combina più metriche con dei pesi.

4. **Automatizza.** Ogni eval parte con un solo comando. Nessun passaggio manuale. Salva i risultati in un formato che permetta il confronto nel tempo.

5. **Segui l'andamento nel tempo.** Il punteggio di una eval, da solo, non significa nulla. Ti serve la linea di tendenza. Il punteggio è migliorato dopo l'ultima modifica al prompt? È peggiorato dopo il cambio di modello? Versiona la tua eval insieme ai tuoi prompt.

| Tipo di eval | Costo per giudizio | Accordo con gli umani | Ideale per |
|-----------|------------------|----------------------|----------|
| Exact match | ~$0 | 100% (quando applicabile) | Output strutturati, classificazione |
| BLEU/ROUGE | ~$0 | ~60% | Traduzione, riassunto |
| LLM-as-judge | ~$0.01 | ~80% | Generazione a risposta aperta |
| Valutazione umana | $0.10-$2.00 | N/A (è la verità di riferimento) | Task ambigui e ad alto rischio |

```figure
perplexity-loss
```

## Costruiscilo

### Passo 1: un framework di valutazione minimale

Definisci le astrazioni di base. Un caso di valutazione ha un input, un output atteso e un dizionario di metadati facoltativo. Uno scorer prende una predizione e un riferimento e restituisce un punteggio tra 0 e 1.

```python
import json
from collections import Counter

class EvalCase:
    def __init__(self, input_text, expected, metadata=None):
        self.input_text = input_text
        self.expected = expected
        self.metadata = metadata or {}

class EvalSuite:
    def __init__(self, name, cases, scorers):
        self.name = name
        self.cases = cases
        self.scorers = scorers

    def run(self, model_fn):
        results = []
        for case in self.cases:
            prediction = model_fn(case.input_text)
            scores = {}
            for scorer_name, scorer_fn in self.scorers.items():
                scores[scorer_name] = scorer_fn(prediction, case.expected)
            results.append({
                "input": case.input_text,
                "expected": case.expected,
                "prediction": prediction,
                "scores": scores,
            })
        return results
```

### Passo 2: funzioni di punteggio

Costruisci exact match, F1 sui token e uno scorer LLM-as-judge simulato.

```python
def exact_match(prediction, expected):
    return 1.0 if prediction.strip().lower() == expected.strip().lower() else 0.0

def token_f1(prediction, expected):
    pred_tokens = set(prediction.lower().split())
    exp_tokens = set(expected.lower().split())
    if not pred_tokens or not exp_tokens:
        return 0.0
    common = pred_tokens & exp_tokens
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(exp_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)

def llm_judge_simulated(prediction, expected):
    pred_words = set(prediction.lower().split())
    exp_words = set(expected.lower().split())
    if not exp_words:
        return 0.0
    overlap = len(pred_words & exp_words) / len(exp_words)
    length_penalty = min(1.0, len(prediction) / max(len(expected), 1))
    return round(overlap * 0.7 + length_penalty * 0.3, 3)
```

### Passo 3: il sistema di rating ELO

Implementa i confronti a coppie con gli aggiornamenti ELO. È esattamente il sistema che Chatbot Arena usa per classificare i modelli.

```python
class ELOTracker:
    def __init__(self, k=32, initial_rating=1500):
        self.ratings = {}
        self.k = k
        self.initial_rating = initial_rating
        self.history = []

    def _ensure_player(self, name):
        if name not in self.ratings:
            self.ratings[name] = self.initial_rating

    def expected_score(self, rating_a, rating_b):
        return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

    def record_match(self, player_a, player_b, outcome):
        self._ensure_player(player_a)
        self._ensure_player(player_b)

        ea = self.expected_score(self.ratings[player_a], self.ratings[player_b])
        eb = 1 - ea

        if outcome == "a":
            sa, sb = 1.0, 0.0
        elif outcome == "b":
            sa, sb = 0.0, 1.0
        else:
            sa, sb = 0.5, 0.5

        self.ratings[player_a] += self.k * (sa - ea)
        self.ratings[player_b] += self.k * (sb - eb)

        self.history.append({
            "a": player_a, "b": player_b,
            "outcome": outcome,
            "rating_a": round(self.ratings[player_a], 1),
            "rating_b": round(self.ratings[player_b], 1),
        })

    def leaderboard(self):
        return sorted(self.ratings.items(), key=lambda x: -x[1])
```

### Passo 4: calcolo della perplexity

Calcola la perplexity a partire dalle probabilità dei token. In pratica le otterresti dai logit del modello. Qui le simuliamo con una distribuzione di probabilità.

```python
import numpy as np

def perplexity(log_probs):
    if not log_probs:
        return float("inf")
    avg_neg_log_prob = -np.mean(log_probs)
    return float(np.exp(avg_neg_log_prob))

def token_log_probs_simulated(text, model_quality=0.8):
    np.random.seed(hash(text) % 2**31)
    tokens = text.split()
    log_probs = []
    for i, token in enumerate(tokens):
        base_prob = model_quality
        if len(token) > 8:
            base_prob *= 0.6
        if i == 0:
            base_prob *= 0.7
        prob = np.clip(base_prob + np.random.normal(0, 0.1), 0.01, 0.99)
        log_probs.append(float(np.log(prob)))
    return log_probs
```

### Passo 5: aggregare i risultati

Calcola statistiche riassuntive su una run di valutazione: media, mediana, pass rate a una soglia e dettaglio per metrica.

```python
def summarize_results(results, threshold=0.8):
    all_scores = {}
    for r in results:
        for metric, score in r["scores"].items():
            all_scores.setdefault(metric, []).append(score)

    summary = {}
    for metric, scores in all_scores.items():
        arr = np.array(scores)
        summary[metric] = {
            "mean": round(float(np.mean(arr)), 3),
            "median": round(float(np.median(arr)), 3),
            "std": round(float(np.std(arr)), 3),
            "min": round(float(np.min(arr)), 3),
            "max": round(float(np.max(arr)), 3),
            "pass_rate": round(float(np.mean(arr >= threshold)), 3),
            "n": len(scores),
        }
    return summary

def print_summary(summary, suite_name="Eval"):
    print(f"\n{'=' * 60}")
    print(f"  {suite_name} Summary")
    print(f"{'=' * 60}")
    for metric, stats in summary.items():
        print(f"\n  {metric}:")
        print(f"    Mean:      {stats['mean']:.3f}")
        print(f"    Median:    {stats['median']:.3f}")
        print(f"    Std:       {stats['std']:.3f}")
        print(f"    Range:     [{stats['min']:.3f}, {stats['max']:.3f}]")
        print(f"    Pass rate: {stats['pass_rate']:.1%} (threshold >= 0.8)")
        print(f"    N:         {stats['n']}")
```

### Passo 6: eseguire l'intera pipeline

Metti tutto insieme. Definisci un task, crea i test case, simula due modelli, esegui le eval, calcola l'ELO dai confronti a coppie e stampa la classifica.

```python
def demo_model_good(prompt):
    responses = {
        "What is the capital of France?": "Paris",
        "What is 2 + 2?": "4",
        "Who wrote Hamlet?": "William Shakespeare",
        "What language is PyTorch written in?": "Python and C++",
        "What is the boiling point of water?": "100 degrees Celsius",
    }
    return responses.get(prompt, "I don't know")

def demo_model_bad(prompt):
    responses = {
        "What is the capital of France?": "Paris is the capital city of France",
        "What is 2 + 2?": "The answer is four",
        "Who wrote Hamlet?": "Shakespeare",
        "What language is PyTorch written in?": "Python",
        "What is the boiling point of water?": "212 Fahrenheit",
    }
    return responses.get(prompt, "Unknown")

cases = [
    EvalCase("What is the capital of France?", "Paris"),
    EvalCase("What is 2 + 2?", "4"),
    EvalCase("Who wrote Hamlet?", "William Shakespeare"),
    EvalCase("What language is PyTorch written in?", "Python and C++"),
    EvalCase("What is the boiling point of water?", "100 degrees Celsius"),
]

suite = EvalSuite(
    name="General Knowledge",
    cases=cases,
    scorers={
        "exact_match": exact_match,
        "token_f1": token_f1,
        "llm_judge": llm_judge_simulated,
    },
)

results_good = suite.run(demo_model_good)
results_bad = suite.run(demo_model_bad)

print_summary(summarize_results(results_good), "Model A (concise)")
print_summary(summarize_results(results_bad), "Model B (verbose)")
```

Il modello "buono" dà risposte esatte. Il modello "cattivo" dà parafrasi verbose. L'exact match punisce duramente il modello verboso. F1 sui token e LLM-as-judge sono più indulgenti. Questo mostra perché la scelta della metrica conta: lo stesso modello sembra ottimo o pessimo a seconda di come lo valuti.

### Passo 7: torneo ELO

Esegui confronti a coppie tra i modelli su più round.

```python
elo = ELOTracker(k=32)

for case in cases:
    pred_a = demo_model_good(case.input_text)
    pred_b = demo_model_bad(case.input_text)

    score_a = token_f1(pred_a, case.expected)
    score_b = token_f1(pred_b, case.expected)

    if score_a > score_b:
        outcome = "a"
    elif score_b > score_a:
        outcome = "b"
    else:
        outcome = "tie"

    elo.record_match("model_a_concise", "model_b_verbose", outcome)

print("\nELO Leaderboard:")
for name, rating in elo.leaderboard():
    print(f"  {name}: {rating:.0f}")
```

### Passo 8: confronto della perplexity

Confronta la perplexity di "modelli" di diversi livelli di qualità.

```python
test_text = "The quick brown fox jumps over the lazy dog in the garden"

for quality, label in [(0.9, "Strong model"), (0.7, "Medium model"), (0.4, "Weak model")]:
    log_probs = token_log_probs_simulated(test_text, model_quality=quality)
    ppl = perplexity(log_probs)
    print(f"  {label} (quality={quality}): perplexity = {ppl:.2f}")
```

## Usalo

### lm-evaluation-harness (EleutherAI)

Lo strumento standard per eseguire benchmark su qualsiasi modello.

```python
# pip install lm-eval
# Command line:
# lm_eval --model hf --model_args pretrained=meta-llama/Llama-3.1-8B --tasks mmlu --batch_size 8

# Python API:
# import lm_eval
# results = lm_eval.simple_evaluate(
#     model="hf",
#     model_args="pretrained=meta-llama/Llama-3.1-8B",
#     tasks=["mmlu", "hellaswag", "arc_easy"],
#     batch_size=8,
# )
# print(results["results"])
```

### promptfoo

Valutazione guidata da configurazione per il prompt engineering. Definisci i test in YAML ed eseguili su più provider.

```yaml
# promptfoo.yaml
providers:
  - openai:gpt-4o-mini
  - anthropic:claude-3-haiku

prompts:
  - "Answer in one word: {{question}}"

tests:
  - vars:
      question: "What is the capital of France?"
    assert:
      - type: contains
        value: "Paris"
  - vars:
      question: "What is 2 + 2?"
    assert:
      - type: equals
        value: "4"
```

### RAGAS per la valutazione dei RAG

```python
# pip install ragas
# from ragas import evaluate
# from ragas.metrics import faithfulness, answer_relevancy, context_precision
#
# result = evaluate(
#     dataset,
#     metrics=[faithfulness, answer_relevancy, context_precision],
# )
# print(result)
```

RAGAS misura ciò che le eval generiche non vedono: se la risposta del modello è ancorata al contesto recuperato, e non solo se la risposta è "corretta" in astratto.

## Mettilo in produzione

Questa lezione produce `outputs/prompt-eval-designer.md` -- un prompt riutilizzabile che progetta suite di eval personalizzate per qualsiasi task. Gli dai la descrizione di un task e genera test case, funzioni di punteggio e una raccomandazione sulla soglia pass/fail.

Produce anche `outputs/skill-llm-evaluation.md` -- un framework decisionale per scegliere la giusta strategia di valutazione in base al tipo di task, al budget e ai requisiti di latenza.

## Esercizi

1. Aggiungi uno scorer di "consistenza" che fa passare lo stesso input nel modello 5 volte e misura quanto spesso gli output coincidono. Risposte incoerenti su input deterministici rivelano prompt fragili o impostazioni di temperature alte.

2. Estendi l'ELO tracker perché supporti più funzioni di giudizio (exact match, F1, LLM-as-judge) e le pesi. Confronta come cambia la classifica quando dai molto peso all'exact match rispetto a quando lo dai all'F1.

3. Costruisci una suite di eval per un task specifico: la classificazione di email in 5 categorie. Crea 100 test case con esempi diversificati, inclusi casi limite (email che potrebbero appartenere a più categorie, email vuote, email in altre lingue). Misura come si comportano diversi "modelli" (basato su regole, keyword matching, LLM simulato).

4. Implementa il rilevamento della contaminazione: dato un insieme di domande di valutazione e un corpus di addestramento, verifica quale percentuale delle domande di valutazione (o di parafrasi molto vicine) compare nei dati di addestramento. È così che i ricercatori verificano la validità di un benchmark.

5. Costruisci uno strumento di "model diff". Dati i risultati di valutazione di due versioni di un modello, evidenzia quali test case specifici sono migliorati, quali sono peggiorati e quali sono rimasti uguali. È l'equivalente per le eval di un diff del codice -- essenziale per capire se una modifica ha aiutato o danneggiato.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| MMLU | "Il benchmark" | Massive Multitask Language Understanding -- 15,908 domande a scelta multipla su 57 materie, saturato oltre l'88% entro il 2025 |
| HumanEval | "La eval del codice" | 164 problemi Python di completamento di funzioni di OpenAI, testa solo la generazione di funzioni isolate |
| SWE-bench | "La eval di codice reale" | 2,294 issue GitHub da 12 repository Python, misura la correzione di bug end-to-end, compresa la generazione dei test |
| Perplexity | "Quanto è confuso il modello" | $\exp(-\mathop{\mathrm{avg}}(\log P(\text{token}_i \text{ given context})))$ -- più è bassa, più il modello assegna probabilità alta ai token effettivi |
| Rating ELO | "La classifica degli scacchi per i modelli" | Un rating di abilità relativa calcolato dai record di vittorie/sconfitte a coppie, usato da Chatbot Arena per classificare oltre 100 modelli |
| LLM-as-judge | "Usare l'AI per valutare l'AI" | Un modello forte assegna un punteggio agli output di un modello più debole secondo una rubrica, ~80% di accordo con i giudici umani a ~$0.01 per giudizio |
| Contaminazione dei dati | "Il modello ha visto il test" | I dati di addestramento includono le domande dei benchmark, gonfiando i punteggi senza migliorare la capacità reale |
| Eval suite | "Un mucchio di test" | Una raccolta versionata di triple (input, expected_output, scorer) che misura una capacità specifica |
| Pass rate | "Che percentuale ne azzecca" | Frazione dei casi di valutazione con un punteggio sopra una soglia -- più utile del punteggio medio perché misura l'affidabilità |
| Chatbot Arena | "Il sito di classifica dei modelli" | Piattaforma LMSYS con più di 2M di voti di preferenza umana, che produce la classifica LLM più affidabile tramite rating ELO |

## Letture consigliate

- [Hendrycks et al., 2021 -- "Measuring Massive Multitask Language Understanding"](https://arxiv.org/abs/2009.03300) -- il paper su MMLU, ancora il benchmark per LLM più citato nonostante la saturazione
- [Chen et al., 2021 -- "Evaluating Large Language Models Trained on Code"](https://arxiv.org/abs/2107.03374) -- il paper su HumanEval di OpenAI, che ha stabilito la metodologia di valutazione della generazione di codice
- [Zheng et al., 2023 -- "Judging LLM-as-a-Judge"](https://arxiv.org/abs/2306.05685) -- analisi sistematica dell'uso degli LLM per valutare altri LLM, con i risultati su position bias e verbosity bias
- [Arena (formerly LMSYS Chatbot Arena)](https://arena.ai/leaderboard) -- piattaforma di confronto dei modelli in crowdsourcing con più di 2M di voti, la classifica LLM del mondo reale più affidabile
