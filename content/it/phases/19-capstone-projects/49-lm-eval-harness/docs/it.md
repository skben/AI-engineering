# Harness di valutazione per modelli linguistici

> Un harness di valutazione per modelli linguistici è il codice che esegue un modello su un insieme fisso di task e riporta punteggi confrontabili: la definizione del task, la metrica, il runner e la leaderboard in una forma breve e sostituibile. In questa lezione costruisci da zero un piccolo harness di valutazione per LM, con la stessa forma di lm-evaluation-harness di EleutherAI. Un modello che va bene su un task che non sai definire è un modello che va bene per caso.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 19 lessons 42 to 45
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Definire un task come file JSONL con `prompt`, `targets`, `metric` e `extras` opzionale per ogni esempio.
- Implementare cinque metriche: exact match, rouge-l F1, controllo eseguibile, scelta multipla e contenimento di sottostringa.
- Costruire un runner che raggruppa in batch gli esempi per task e li invia a un adapter di modello sostituibile.
- Produrre un JSON di leaderboard con i punteggi per task, la latenza e una media complessiva riproducibile.

## Il problema

Ogni settimana arriva un nuovo modello linguistico. Il messaggio di marketing è che va bene. La domanda onesta è: bene in cosa? La risposta onesta è la leaderboard che hai scritto tu, perché la leaderboard del fornitore è quella su cui hanno fatto il tuning.

Senza un harness nel tuo repo confronti due modelli a sensazione. Con un harness li confronti con il punteggio su un insieme fisso di task con una metrica fissa, in un output JSON di cui puoi fare il diff. L'harness è il contratto tra la run di ieri e quella di oggi. Senza, le regressioni vanno in produzione.

La trappola è fare overfitting dell'harness su un singolo modello. La soluzione è tenere fuori dall'harness ogni scelta specifica di un modello: l'harness è abbastanza piccolo da leggerlo in quindici minuti, i task sono abbastanza piccoli da stare nel repo, le metriche sono scritte da zero così un collega può verificarle e l'adapter è l'unico posto in cui vive il codice specifico del modello. Cambi l'adapter e la leaderboard si muove; cambi i task e la leaderboard si muove. Nient'altro dovrebbe muoversi.

## Il concetto

```mermaid
flowchart TD
  tasks[task JSONLs: prompt, targets, metric, extras] --> loader[load_all_tasks]
  loader --> runner[run_leaderboard]
  runner --> adapter[ModelAdapter.generate batch]
  adapter --> metrics[METRIC_FNS dispatch by name]
  metrics --> scores[per example score]
  scores --> board[Leaderboard: per task + overall]
  board --> out[leaderboard.json]
```

### Specifica del task

Ogni esempio è una riga JSONL:

```json
{"id": "arith-00", "prompt": "compute: 2 + 2", "targets": ["4"], "metric": "exact_match"}
```

Per le metriche che richiedono helper di punteggio, `extras` porta il payload aggiuntivo:

```json
{
  "id": "code-00",
  "prompt": "python: write a function f that doubles its input",
  "targets": ["ok"],
  "metric": "code_exec",
  "extras": {"io_pairs": [[1, 2], [3, 6]]}
}
```

Un task è un file `.jsonl` sotto `outputs/tasks/`. Il nome del file è il nome del task. Tutti gli esempi di un file condividono una metrica.

### I cinque task della fixture

| Task | Metrica | Cosa verifica |
|------|--------|---------------|
| arithmetic | exact_match | Correttezza a livello di token su una risposta deterministica |
| summary | rouge_l | F1 della sottosequenza comune più lunga rispetto a un riassunto di riferimento di una riga |
| code-exec | code_exec | Test eseguibile: la funzione predetta deve soddisfare una lista di coppie input-output |
| multiple-choice | multiple_choice | La prima lettera della predizione deve corrispondere a una lettera ammessa |
| generation | substring_contains | Il testo libero deve contenere almeno una sottostringa target |

### Il contratto delle metriche

Ogni metrica è una funzione da `(prediction, targets, extras) -> float in [0.0, 1.0]`. L'harness fa la media dei punteggi per esempio per ottenere il punteggio del task, poi la media dei punteggi dei task per ottenere quello complessivo. Le funzioni di metrica sono minuscole:

- `exact_match`: minuscolo, riduzione degli spazi, uguaglianza.
- `substring_contains`: stessa normalizzazione, test di sottostringa.
- `multiple_choice`: primo carattere in maiuscolo.
- `rouge_l`: lunghezza della LCS divisa per le lunghezze di predizione e riferimento, F1 di precision e recall.
- `code_exec`: esegue la predizione in un namespace ristretto, chiama `f(x)` su ogni coppia input-output, conta le corrispondenze.

La metrica code_exec esegue la predizione in un namespace con i builtins ridotti. Il test della lezione verifica che `import os` fallisca perché `os` non è nel namespace: da una predizione di codice non si può raggiungere il filesystem.

### L'adapter del modello

```python
class ModelAdapter(Protocol):
    def generate(self, prompts: Sequence[str]) -> List[str]: ...
    @property
    def name(self) -> str: ...
```

L'adapter è la giuntura. La lezione include `ToyAdapter`, un pattern matcher deterministico che restituisce la risposta giusta per ogni prompt dei cinque task della fixture. Un adapter reale chiama il modello e restituisce il suo output. All'harness non importa quale.

### Il runner

`run_task` raggruppa `batch_size` prompt alla volta e li invia alla funzione di metrica. `run_leaderboard` percorre ogni task e fa la media. `write_leaderboard` emette un JSON con una stringa di schema, così future modifiche di formato non rompono in silenzio le dashboard.

```mermaid
flowchart LR
  examples[N examples] --> batches[B-sized batches]
  batches --> adapter[adapter.generate]
  adapter --> per[per example score 0..1]
  per --> avg[task score]
  avg --> over[overall = mean of task scores]
```

```figure
eval-harness-matrix
```

## Costruiscilo

`code/main.py` è l'artefatto eseguibile.

### Passo 1: semina i task della fixture

`seed_fixture_tasks(target_dir)` scrive i cinque file `.jsonl`. La prima esecuzione di `main.py` li crea quando la directory è vuota.

### Passo 2: carica i task

`load_all_tasks(task_dir)` legge ogni `.jsonl` e restituisce un dict dal nome del task a una lista di record `Example`. Le righe di commento che iniziano con `#` e le righe vuote vengono saltate, così i contributori possono annotare i file.

### Passo 3: implementa le metriche

Ogni metrica è una piccola funzione con un unit test. La suite di test della lezione include 13 casi che coprono normalizzazione, sovrapposizione parziale, esecuzione di codice e rifiuto di codice non sicuro.

### Passo 4: scrivi il runner

`run_task` itera i batch e produce un `TaskResult` con punteggio, numero di risposte corrette, numero totale e latenza. `run_leaderboard` percorre tutti i task e produce una `Leaderboard` con la media complessiva.

### Passo 5: emetti il JSON

`write_leaderboard` serializza la leaderboard. Il flag `--include-per-example` scarica i record per esempio, così puoi fare il diff delle predizioni rispetto alla run precedente quando i punteggi si muovono.

Eseguilo:

```bash
python3 code/main.py
npx tsx code/main.ts
```

Lo script crea le fixture alla prima esecuzione, le valuta con l'adapter toy (che risponde correttamente a ogni fixture) e scrive `outputs/leaderboard.json`. Il punteggio complessivo è 1.0 con l'adapter toy; il test con l'adapter stub in `test_main.py` mostra che lo stesso harness produce 0.0 quando l'adapter non sa rispondere.

## Usalo

Per collegare un modello reale, scrivi un adapter. La forma:

```python
class HttpAdapter:
    name = "vendor.v1"

    def __init__(self, endpoint, api_key):
        self.endpoint = endpoint
        self.api_key = api_key

    def generate(self, prompts):
        out = []
        for prompt in prompts:
            response = http_post(self.endpoint, prompt, self.api_key)
            out.append(response["text"])
        return out
```

Sostituisci `ToyAdapter` con `HttpAdapter` all'inizio di `main()`. L'harness, i task, le metriche e la leaderboard restano uguali.

Tre pattern da far rispettare quando porti l'harness in un progetto reale:

- **Fissa i file dei task.** Il leaderboard.json porta il contenuto dei task fissato con un hash oppure porta con sé i JSONL; altrimenti il punteggio si muove quando si muove il file del task e non puoi capire quale dei due.
- **Fai il diff delle predizioni, non solo dei punteggi.** Il flag `--include-per-example` ti fa vedere che cosa ha detto il modello il giorno in cui il punteggio è sceso.
- **Limita la dimensione del batch.** Gli adapter reali hanno limiti di frequenza (rate limit). Una piccola dimensione del batch mantiene l'harness compatibile tra i fornitori.

## Mettilo in produzione

`outputs/skill-lm-eval-harness.md` contiene la ricetta: specifica dei task in JSONL, cinque metriche, adapter sostituibile, runner a batch, JSON di leaderboard con stringa di schema. I file dei task in `outputs/tasks/` sono le fixture; copiali in un progetto reale come punto di partenza.

## Esercizi

1. Aggiungi un sesto task con una metrica personalizzata scritta da zero (sovrapposizione in stile BLEU, punteggio di riferimento in stile BLEURT, qualsiasi cosa con un contratto chiaro).
2. Estendi `code_exec` in modo che catturi lo stdout e accetti come target una lista di stdout attesi.
3. Aggiungi un comando di diff della leaderboard: dati due file `leaderboard.json`, stampa quali task si sono mossi e di quanto.
4. Limita la latenza per esempio. Avvolgi la chiamata all'adapter in un timeout; mostra una colonna `timeouts` separata nella leaderboard.
5. Fissa il contenuto dei task con uno sha256 nella leaderboard, così un lettore futuro può verificare di aver valutato gli stessi task.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Specifica del task | "Il formato di eval" | File JSONL con prompt, targets, metric e extras opzionale per ogni esempio |
| Metrica | "Come dai il punteggio" | Funzione da (prediction, targets, extras) a un float in [0, 1] |
| Adapter | "Il client del modello" | Oggetto con un metodo generate(prompts) -> list[str]; l'unico codice specifico del modello |
| Leaderboard | "Il tabellone" | JSON con punteggi per task, conteggi totali, latenza e una media complessiva |
| Metrica code exec | "Eseguilo e controlla" | Esegue la predizione in un namespace ristretto e la confronta con coppie input-output |

## Letture consigliate

- L'lm-evaluation-harness originale come riferimento di produzione, molto più grande ma con la stessa forma.
- lighteval di HuggingFace per un'implementazione alternativa dello stesso contratto.
- La Phase 19 lesson 46 tratta i pattern di gradient accumulation usati nello stack di addestramento che l'harness valuta.
- La Phase 19 lesson 47 tratta il formato di checkpoint su cui calcoli i punteggi; fissa l'hash del checkpoint nella leaderboard.
- La Phase 19 lesson 48 tratta lo stack di addestramento distribuito che ha prodotto il modello sotto test.
