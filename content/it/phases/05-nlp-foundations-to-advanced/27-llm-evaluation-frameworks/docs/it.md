# Valutazione degli LLM — RAGAS, DeepEval, G-Eval

> Exact match e F1 non colgono l'equivalenza semantica. La revisione umana non scala. LLM-as-judge è la risposta per la produzione, con abbastanza calibrazione da potersi fidare del numero.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 13 (Question Answering), Phase 5 · 14 (Information Retrieval)
**Time:** ~75 minutes

## Il problema

Il tuo sistema RAG risponde: "June 29th, 2007."
Il riferimento gold è: "June 29, 2007."
L'Exact Match dà 0. L'F1 dà ~75%. Un essere umano darebbe 100%.

Ora moltiplica per 10,000 casi di test. Moltiplica ancora per ogni modifica al retriever, al chunking, al prompt o al modello. Ti serve un valutatore che capisca il significato, costi poco su larga scala, non menta sulle regressioni e faccia emergere i modi di fallimento giusti.

Nel 2026 tre framework dominano questo problema.

- **RAGAS.** Retrieval-Augmented Generation ASsessment. Quattro metriche RAG (faithfulness, answer relevance, context precision, context recall) con backend NLI + giudice LLM. Basato sulla ricerca, leggero.
- **DeepEval.** Pytest per gli LLM. Metriche G-Eval, task completion, allucinazione, bias. Nativo per CI/CD.
- **G-Eval.** Un metodo (e una metrica di DeepEval): LLM-as-judge con chain-of-thought, criteri personalizzati, score 0-1.

Tutti e tre si appoggiano a LLM-as-judge. Questa lezione costruisce l'intuizione sul metodo e sullo strato di fiducia che lo circonda.

## Il concetto

![Quattro dimensioni di valutazione, architettura LLM-as-judge](../assets/llm-evaluation.svg)

**LLM-as-judge.** Sostituisci una metrica statica con un LLM che assegna uno score agli output data una rubrica. Data `(query, context, answer)`, dai un prompt a un LLM giudice: "Score 0-1 on faithfulness." Restituisci lo score.

Perché funziona: gli LLM approssimano il giudizio umano a una minima frazione del costo. GPT-4o-mini a ~$0.003 per caso valutato permette eval di regressione su 1000 campioni con meno di $5.

Perché fallisce in silenzio:

1. **Bias del giudice.** I giudici preferiscono risposte più lunghe, risposte della propria famiglia di modelli, risposte che imitano lo stile del prompt.
2. **Errori di parsing del JSON.** JSON malformato → score NaN → escluso silenziosamente dall'aggregato. Chi usa RAGAS conosce questo dolore. Proteggiti con try/except + un modo di fallimento esplicito.
3. **Deriva tra versioni del modello.** Aggiornare il giudice cambia ogni metrica. Congela modello e versione del giudice.

**Le quattro metriche RAG.**

| Metrica | Domanda | Backend |
|--------|----------|---------|
| Faithfulness | Ogni affermazione della risposta viene dal contesto recuperato? | Entailment basato su NLI |
| Answer relevance | La risposta affronta la domanda? | Genera domande ipotetiche dalla risposta; confrontale con la domanda reale |
| Context precision | Dei chunk recuperati, quale frazione era rilevante? | Giudice LLM |
| Context recall | Il retrieval ha restituito tutto ciò che serviva? | Giudice LLM rispetto alla risposta gold |

**G-Eval.** Definisci un criterio personalizzato: "La risposta ha citato la fonte corretta?" Il framework lo espande automaticamente in passi di valutazione chain-of-thought, poi assegna uno score 0-1. Utile per dimensioni di qualità specifiche del dominio che RAGAS non copre.

**Calibrazione.** Non fidarti mai dello score grezzo del giudice finché non hai una correlazione con etichette umane. Esegui 100 esempi etichettati a mano. Traccia giudice contro umano. Calcola il rho di Spearman. Se rho < 0.7, la rubrica del tuo giudice va rivista.

```figure
n5-judge-gauge
```

## Costruiscilo

### Passo 1: faithfulness con NLI (stile RAGAS)

```python
from typing import Callable
from transformers import pipeline

nli = pipeline("text-classification",
               model="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
               top_k=None)

# `llm` is any callable: prompt str -> generated str.
# Example: llm = lambda p: client.messages.create(model="claude-haiku-4-5", ...).content[0].text
LLM = Callable[[str], str]


def atomic_claims(answer: str, llm: LLM) -> list[str]:
    prompt = f"""Break this answer into simple factual claims (one per line):
{answer}
"""
    return llm(prompt).splitlines()


def faithfulness(answer: str, context: str, llm: LLM) -> float:
    claims = atomic_claims(answer, llm)
    if not claims:
        return 0.0
    supported = 0
    for claim in claims:
        result = nli({"text": context, "text_pair": claim})[0]
        entail = next((s for s in result if s["label"] == "entailment"), None)
        if entail and entail["score"] > 0.5:
            supported += 1
    return supported / len(claims)
```

Scomponi la risposta in affermazioni atomiche. Controlla con NLI ogni affermazione rispetto al contesto recuperato. Faithfulness = frazione di affermazioni supportate.

### Passo 2: answer relevance

```python
import numpy as np
from sentence_transformers import SentenceTransformer

# encoder: any model implementing .encode(texts, normalize_embeddings=True) -> ndarray
# e.g., encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")

def answer_relevance(question: str, answer: str, encoder, llm: LLM, n: int = 3) -> float:
    prompt = f"Write {n} questions this answer could be the answer to:\n{answer}"
    generated = [line for line in llm(prompt).splitlines() if line.strip()][:n]
    if not generated:
        return 0.0
    q_emb = np.asarray(encoder.encode([question], normalize_embeddings=True)[0])
    g_embs = np.asarray(encoder.encode(generated, normalize_embeddings=True))
    sims = [float(q_emb @ g_emb) for g_emb in g_embs]
    return sum(sims) / len(sims)
```

Se la risposta suggerisce domande diverse da quella posta, la rilevanza cala.

### Passo 3: metrica personalizzata con G-Eval

```python
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams, LLMTestCase

metric = GEval(
    name="Correctness",
    criteria="The answer should be factually accurate and match the expected output.",
    evaluation_steps=[
        "Read the expected output.",
        "Read the actual output.",
        "List factual claims in the actual output.",
        "For each claim, mark supported or unsupported by the expected output.",
        "Return score = fraction supported.",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
)

test = LLMTestCase(input="When was the first iPhone released?",
                   actual_output="June 29th, 2007.",
                   expected_output="June 29, 2007.")
metric.measure(test)
print(metric.score, metric.reason)
```

I passi di valutazione sono la rubrica. Passi espliciti sono più stabili di prompt impliciti del tipo "score 0-1".

### Passo 4: gate in CI

```python
import deepeval
from deepeval.metrics import FaithfulnessMetric, ContextualRelevancyMetric


def test_rag_system():
    cases = load_regression_cases()
    faith = FaithfulnessMetric(threshold=0.85)
    rel = ContextualRelevancyMetric(threshold=0.7)
    for case in cases:
        faith.measure(case)
        assert faith.score >= 0.85, f"faithfulness regression on {case.id}"
        rel.measure(case)
        assert rel.score >= 0.7, f"relevancy regression on {case.id}"
```

Distribuiscilo come file pytest. Eseguilo a ogni PR. Blocca i merge in caso di regressioni.

### Passo 5: eval giocattolo da zero

Guarda `code/main.py`. Approssimazioni che usano solo la libreria standard di faithfulness (sovrapposizione tra le affermazioni della risposta e il contesto) e relevance (sovrapposizione tra i token della risposta e quelli della domanda). Non è roba da produzione. Mostra la forma.

## Insidie

- **Nessuna calibrazione.** Un giudice con correlazione 0.3 con le etichette umane è rumore. Richiedi un'esecuzione di calibrazione prima di andare in produzione.
- **Autovalutazione.** Usare lo stesso LLM per generare e per giudicare gonfia gli score del 10-20%. Usa una famiglia di modelli diversa per il giudice.
- **Bias di posizione nel giudizio a coppie.** I giudici preferiscono la prima opzione presentata. Randomizza sempre l'ordine ed esegui entrambi.
- **L'aggregato grezzo nasconde i fallimenti.** Uno score medio di 0.85 nasconde spesso un 5% di fallimenti catastrofici. Ispeziona sempre il quantile inferiore.
- **Degrado del golden dataset.** Set di eval senza versione che derivano nel tempo rompono il confronto longitudinale. Applica un tag al dataset a ogni modifica.
- **Costo degli LLM.** Su larga scala, le chiamate al giudice dominano il costo. Usa il modello più economico che rispetta la soglia di calibrazione. GPT-4o-mini, Claude Haiku, Mistral-small.

## Usalo

Lo stack del 2026:

| Caso d'uso | Framework |
|---------|-----------|
| Monitoraggio della qualità RAG | RAGAS (4 metriche) |
| Gate di regressione in CI/CD | DeepEval + pytest |
| Criteri di dominio personalizzati | G-Eval dentro DeepEval |
| Monitoraggio online del traffico reale | RAGAS in modalità senza riferimento |
| Controlli a campione con l'umano nel ciclo | LangSmith o Phoenix con UI di annotazione |
| Red teaming / eval di sicurezza | Promptfoo + DeepEval |

Stack tipico: RAGAS per il monitoraggio, DeepEval per la CI, G-Eval per le dimensioni nuove. Usali tutti e tre: i loro disaccordi sono utili.

## Mettilo in produzione

Salva come `outputs/skill-eval-architect.md`:

```markdown
---
name: eval-architect
description: Design an LLM evaluation plan with calibrated judge and CI gates.
version: 1.0.0
phase: 5
lesson: 27
tags: [nlp, evaluation, rag]
---

Given a use case (RAG / agent / generative task), output:

1. Metrics. Faithfulness / relevance / context-precision / context-recall + any custom G-Eval metrics with criteria.
2. Judge model. Named model + version, rationale for cost vs accuracy.
3. Calibration. Hand-labeled set size, target Spearman rho vs human > 0.7.
4. Dataset versioning. Tag strategy, change log, stratification.
5. CI gate. Thresholds per metric, regression-window logic, bottom-quantile alert.

Refuse to rely on a judge untested against ≥50 human-labeled examples. Refuse self-evaluation (same model generates + judges). Refuse aggregate-only reporting without bottom-10% surfacing. Flag any pipeline where judge upgrade lands without parallel baseline eval.
```

## Esercizi

1. **Facile.** Usa RAGAS su 10 esempi RAG con allucinazioni note. Verifica che la metrica di faithfulness le catturi tutte.
2. **Medio.** Etichetta a mano 50 risposte di QA con 0-1 per la correttezza. Valutale con G-Eval. Misura il rho di Spearman tra giudice e umano.
3. **Difficile.** Costruisci un gate pytest in CI con DeepEval. Fai regredire intenzionalmente il retriever. Verifica che il gate fallisca. Aggiungi un avviso sul quantile inferiore tramite un controllo di soglia sul 10% più basso.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| LLM-as-judge | Valutare con un LLM | Dare un prompt a un modello giudice per assegnare agli output uno score 0-1 data una rubrica. |
| RAGAS | La libreria di metriche RAG | Framework di eval open source con 4 metriche RAG senza riferimento. |
| Faithfulness | La risposta è ancorata? | Frazione delle affermazioni della risposta implicate dal contesto recuperato. |
| Context precision | I chunk recuperati erano rilevanti? | Frazione dei chunk top-K che contavano davvero. |
| Context recall | Il retrieval ha trovato tutto? | Frazione delle affermazioni della risposta gold supportate dai chunk recuperati. |
| G-Eval | Giudice LLM personalizzato | Rubrica + passi di eval chain-of-thought + score 0-1. |
| Calibrazione | Fidarsi ma verificare | Correlazione di Spearman tra lo score del giudice e quello umano. |

## Letture consigliate

- [Es et al. (2023). RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217) — il paper di RAGAS.
- [Liu et al. (2023). G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://arxiv.org/abs/2303.16634) — il paper di G-Eval.
- [DeepEval docs](https://deepeval.com/docs/metrics-introduction) — stack open per la produzione.
- [Zheng et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) — bias, calibrazione, limiti.
- [MLflow GenAI Scorer](https://mlflow.org/blog/third-party-scorers) — framework unificante che integra RAGAS, DeepEval, Phoenix.
