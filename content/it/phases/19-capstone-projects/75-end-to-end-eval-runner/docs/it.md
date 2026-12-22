# Runner di valutazione end-to-end

> Cinque lezioni di impianto, una lezione per incollarle. Il runner legge la specifica dei task dalla lezione 70, chiama un modello attraverso un adapter, assegna i punteggi con le lezioni 71 e 72, allega il report di calibrazione della lezione 73 ed emette la leaderboard della lezione 74. La demo si autotermina.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 Track B foundations, lessons 70 through 74
**Time:** ~90 min

## Obiettivi di apprendimento

- Definire un'interfaccia `ModelAdapter` che qualsiasi modello (mock, locale, API) possa soddisfare con una piccola superficie di metodi.
- Eseguire la valutazione su un file JSONL di fixture, con esecuzione dei task in parallelo su un pool di worker.
- Comporre in un solo passaggio il livello delle metriche (exact_match, F1, BLEU-4, ROUGE-L, code_exec) con il livello di calibrazione.
- Emettere record `EvalRun` per modello e passarli direttamente all'aggregatore della leaderboard.
- Produrre sia un report JSON sia una tabella markdown; autoterminare con exit zero su un'esecuzione pulita, diverso da zero su un fallimento di validazione o di runtime.

```figure
eval-grid
```

## La pipeline

```mermaid
flowchart TD
    A[tasks.jsonl from lesson 70] --> B[validate]
    B --> C[render prompts]
    C --> D[model adapter generate]
    D --> E[post_process]
    E --> F{metric_name}
    F -->|exact_match/f1/bleu_4/rouge_l/accuracy| G[score from lesson 71]
    F -->|code_exec| H[run_candidate from lesson 72]
    G --> R[EvalRun record]
    H --> R
    D --> S[confidence and per-token nll]
    S --> T[CalibrationReport from lesson 73]
    R --> U[aggregate from lesson 74]
    T --> V[per-model calibration block]
    U --> W[leaderboard JSON + markdown]
    V --> W
```

Il runner è il punto di integrazione. Ognuna delle lezioni da 70 a 74 possiede un modulo che il runner compone. Il runner non duplica alcuna logica di quei moduli: li importa.

## L'interfaccia dell'adapter

L'adapter è la giuntura tra il runner e qualsiasi modello. L'interfaccia è volutamente piccola.

```python
class ModelAdapter:
    model_id: str

    def generate(self, prompt: str, task: TaskSpec) -> Generation: ...
```

`Generation` è una dataclass con:

- `text`: l'output in testo libero del modello
- `confidence`: un float in `[0, 1]` che rappresenta la probabilità auto-dichiarata dal modello per la risposta
- `token_nll`: somma opzionale delle log-verosimiglianze negative sui token generati
- `token_count`: numero opzionale di token generati

I mock adapter nel runner offrono tre varianti: `RuleBasedAdapter` (deterministico, quasi perfetto), `NoisyAdapter` (troppo sicuro, spesso sbagliato) e `BiasedAdapter` (bravo in una categoria, pessimo in un'altra). La demo li esegue tutti e tre sulla fixture della lezione 70.

## Esecuzione parallela

Il runner usa `concurrent.futures.ThreadPoolExecutor` per eseguire i task in parallelo per ogni modello. Il numero di worker è per default il minore tra otto e il numero di task. I thread bastano perché il collo di bottiglia delle chiamate reali ai modelli è l'I/O di rete. Il percorso code-exec avvia il proprio sottoprocesso dentro il task e l'executor si limita a schedulare l'attesa.

Per test deterministici, il runner espone `run_eval(adapters, tasks, parallel=False)` così i test possono fissare l'ordine di esecuzione.

## Il ciclo di punteggio a passaggio singolo

Per ogni task:

1. Renderizza il prompt (prefisso few-shot più il corpo del prompt).
2. Chiama l'adapter e cronometra la chiamata.
3. Post-elabora la generazione secondo la regola del task.
4. Smista al livello delle metriche.
5. Costruisci un record `EvalRun` con il punteggio e i metadati della metrica.
6. Aggiungi la coppia `(confidence, correct)` al buffer di calibrazione.

Il segnale `correct` è `score >= 1.0` per le metriche in stile exact_match (`exact_match`, `accuracy`, `code_exec`) e `score >= 0.5` per le metriche graduate. La soglia sta in `_correct_from_score` e il runner non espone un override pubblico.

## Aggregazione

Dopo che ogni task ha un risultato, il runner chiama `aggregate` e `pairwise_diffs` dalla lezione 74 e `CalibrationReport.from_predictions` dalla lezione 73. L'output è un'unica busta JSON:

```json
{
  "leaderboard": [...],
  "pairwise": [...],
  "calibration": {
    "model_id_a": {"ece": 0.04, "brier": 0.10, "populated_bins": 8, ...},
    ...
  },
  "summary": {
    "tasks": 10,
    "models": 3,
    "wall_seconds": 1.2
  }
}
```

Il runner scrive anche una tabella markdown su stdout, così l'utente può incollare il risultato in una review di PR.

## Demo che si autotermina

La demo esegue tre mock adapter sui dieci task di fixture della lezione 70. Il tempo reale dovrebbe stare sotto i dieci secondi. Il codice di uscita è zero su un'esecuzione pulita.

I criteri di esecuzione pulita sono:

- Ogni task validato secondo la lezione 70.
- Ogni task valutato secondo le lezioni 71 e 72.
- Il report di calibrazione aggregato secondo la lezione 73 senza errori.
- La leaderboard ha messo l'adapter basato su regole strettamente sopra l'adapter casuale.

Se una qualsiasi di queste condizioni cade, il runner esce con codice diverso da zero e un errore strutturato nella busta JSON.

## Cosa non fa questa lezione

Non chiama un modello reale. Non implementa un flusso di API key né la gestione dei rate limit. Non implementa lo streaming né la generazione parziale; l'adapter restituisce una generazione per chiamata. Non fa retry né caching. Queste preoccupazioni stanno al livello dell'adapter; il runner è agnostico rispetto alla metrica e al provider.

## Come leggere il codice

`main.py` è l'integrazione. Importa dagli altri cinque moduli di lezione tramite un piccolo helper `_load_sibling` che li risolve per percorso relativo. Le dataclass `Generation`, `EvalReport` e `ModelAdapter` sono definite localmente. I mock adapter stanno in fondo al file.

Leggi `main.py` dall'alto in basso. Dai un'occhiata agli import, poi guarda `run_eval`, poi `_score_one`, poi gli adapter. La demo in fondo è il punto di ingresso.

I test in `code/tests/test_runner.py` fissano l'interfaccia dell'adapter, il ciclo a passaggio singolo, l'equivalenza parallelo-contro-sequenziale, il buffer di calibrazione e la forma della busta JSON.

## Per andare oltre

Questo runner è il livello di base. Un sistema di valutazione di produzione aggiunge: una cache dei risultati indicizzata da `(task_id, model_id, model_version)`, un registro dei costi che tiene traccia di dollari e token per esecuzione, un livello di retry che rallenta in caso di rate limit, una politica di campionamento per i task pass-at-k e un formato di output in streaming per le suite lunghe. Ognuna di queste è una singola preoccupazione che avvolge il runner senza cambiare i livelli di metrica o di aggregazione. Questa separazione è il senso del contratto.

Aggiungi un adapter per un provider reale dopo che i mock funzionano. Scegline uno con un piano gratuito, scrivi trenta righe di colla e guarda la leaderboard accendersi. Poi aggiungi il secondo provider e lascia che sia l'harness a fare il lavoro.
