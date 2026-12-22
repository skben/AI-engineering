# Formato della specifica dei task

> Un harness di valutazione vale quanto il contratto che i suoi task rispettano. Blocca la forma del JSONL e il vocabolario delle metriche prima di scrivere una sola funzione di scoring.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 19 Track B foundations
**Time:** ~90 min

## Obiettivi di apprendimento

- Definire uno schema di record JSONL per i task che copra aritmetica, scelta multipla, esecuzione di codice, classificazione e riassunto a testo libero in un'unica forma.
- Fissare un vocabolario chiuso di nomi di metriche, così le lezioni successive (71-73) possono smistare su un solo campo.
- Specificare gli esempi few-shot e le regole di post-elaborazione come parte del task, non del runner, così lo stesso prompt produce lo stesso target su modelli diversi.
- Implementare un validatore rigoroso che rifiuta i record malformati prima che arrivino al runner.
- Fornire un set di 10 task di prova che esercita ogni ramo della specifica, così il validatore ha qualcosa di concreto su cui lavorare.

```figure
ci-task-spec-gate
```

## Perché una specifica bloccata

Una codebase di ricerca accumula script di valutazione più in fretta dei test. Dopo sei mesi, ogni notebook ha una propria forma di JSON, ogni metrica è reimplementata due volte e nulla può essere confrontato tra un'esecuzione e l'altra. La soluzione è noiosa. Scegli uno schema. Scrivi un validatore. Rifiuta tutto il resto. È quello che fa questa lezione.

La forma riprende idee degli harness in stile BIG-bench, HELM e lm-eval, ma i nomi dei campi sono nostri. Ogni campo ha un solo proprietario. Il runner legge il task. La metrica legge i target. Il passo di post-elaborazione normalizza la generazione. Nessun campo è modificabile a metà pipeline.

## La forma del record

Un task è un oggetto JSON su una sola riga. L'harness legge `tasks.jsonl` e valida ogni riga in modo indipendente. Una riga errata interrompe quel record, non l'esecuzione.

```json
{
  "task_id": "arith_001",
  "category": "arithmetic",
  "prompt": "Compute the result. Question: 17 + 24\nAnswer:",
  "targets": ["41"],
  "metric_name": "exact_match",
  "few_shot_examples": [
    {"prompt": "Question: 2 + 2\nAnswer:", "completion": "4"}
  ],
  "post_process": "strip_whitespace",
  "metadata": {"difficulty": "easy"}
}
```

I campi obbligatori sono `task_id`, `category`, `prompt`, `targets`, `metric_name`, `post_process`. `few_shot_examples` e `metadata` sono opzionali. I campi sconosciuti al livello più alto fanno fallire la validazione.

## Regole dei campi

`task_id` è una stringa senza spazi. Il validatore impone l'unicità in tutto il file.

`category` è uno tra `arithmetic`, `mcq`, `code_exec`, `classification`, `summary`. La categoria limita quali coppie di metrica e post-elaborazione sono ammesse. Un task `code_exec` deve usare `metric_name = code_exec` e un task `mcq` deve usare `metric_name = exact_match` con un target di una sola lettera.

`prompt` è una stringa non vuota. Il validatore vieta gli spazi finali e rifiuta i record che contengono già un blocco few-shot nel corpo del prompt. Il rendering few-shot avviene nel runner, non lo fa l'autore.

`targets` è una lista non vuota di stringhe. Per `exact_match` basta che un elemento corrisponda. Per `f1` e `rouge_l` vince il target con il punteggio più alto. Per `mcq` la lista contiene esattamente un elemento.

`metric_name` è uno tra `exact_match`, `f1`, `bleu_4`, `rouge_l`, `accuracy`, `code_exec`. Il vocabolario è chiuso. Una nuova metrica richiede una nuova lezione e una nuova voce qui.

`few_shot_examples` è una lista di coppie `{prompt, completion}`. Il validatore limita la lista a otto voci per mantenere i prompt entro un limite.

`post_process` è uno tra `none`, `strip_whitespace`, `lower`, `extract_letter`, `extract_code_block`, `extract_first_line`. Ogni regola ha un solo comportamento deterministico. Il validatore vieta di combinare le regole.

## Comportamento del validatore

```mermaid
flowchart TD
    A[read tasks.jsonl] --> B[parse line as JSON]
    B -->|error| Z[record error, continue]
    B --> C[check required fields]
    C -->|missing| Z
    C --> D[check field types]
    D -->|bad type| Z
    D --> E[check category-metric pair]
    E -->|illegal| Z
    E --> F[check task_id uniqueness]
    F -->|dup| Z
    F --> G[append to validated set]
    Z --> H{more lines?}
    G --> H
    H -->|yes| B
    H -->|no| I[return validated, errors]
```

Il validatore restituisce due liste: i record validati e i record in errore, con la riga incriminata, la regola violata e il campo in difetto. Il runner si rifiuta di partire se la lista degli errori non è vuota, a meno che non sia impostato esplicitamente il flag `--allow-bad-tasks`.

## Rendering few-shot

Il runner concatena gli esempi few-shot davanti al prompt, separati da una riga vuota. Lo stesso percorso di codice gira per ogni modello, quindi l'unica fonte di varianza è il modello stesso. Gli autori scrivono gli esempi una volta, non una volta per provider.

```python
def render(task):
    parts = []
    for ex in task.get("few_shot_examples", []):
        parts.append(ex["prompt"] + " " + ex["completion"])
    parts.append(task["prompt"])
    return "\n\n".join(parts)
```

## Regole di post-elaborazione

Il passo di post-elaborazione gira dopo la generazione e prima della metrica. È deterministico e senza stato.

- `none` restituisce la stringa invariata.
- `strip_whitespace` rimuove gli spazi iniziali e finali.
- `lower` converte la stringa in minuscolo.
- `extract_letter` restituisce il primo carattere che corrisponde a `[A-E]`, usato per le MCQ.
- `extract_code_block` restituisce il corpo del primo blocco recintato da triplo backtick, usato per l'esecuzione di codice.
- `extract_first_line` restituisce la prima riga non vuota, usato per la classificazione dei riassunti.

Un task che richiede una regola fuori da questa lista appartiene a una nuova lezione.

## Cosa non fa questa lezione

Non assegna punteggi. Non chiama un modello. Non esegue codice. Quello arriva nelle lezioni 71, 72 e 75. Questa lezione blocca il contratto che tutte rispettano.

Il fixture da 10 task copre due elementi di aritmetica, due MCQ, due di esecuzione di codice, due di classificazione e due di riassunto. Il validatore li supera tutti e 10. Un fixture separato (`tasks_bad.jsonl`) viola ogni regola e il validatore restituisce esattamente altrettanti errori.

## Come leggere il codice

`main.py` definisce `TaskSpec`, `validate_task`, `validate_file` e un punto di ingresso da CLI. Il caricatore dei fixture è `load_fixtures`. Gli helper di rendering e post-elaborazione stanno accanto alla validazione, così il runner della lezione 75 importa un solo modulo.

Leggi `main.py` dall'alto in basso. Poi leggi `code/tests/test_spec.py`. I test fissano ogni regola di validazione e ogni comportamento di post-elaborazione. La demo in fondo a `main.py` valida il fixture incluso e stampa un riepilogo.

## Per andare oltre

Le suite di valutazione reali aggiungono categorie come gli schemi aggiungono colonne. La mossa sobria è rifiutarsi di aggiungere una categoria senza aggiungere anche una metrica, una regola di post-elaborazione e almeno un task di prova. Tratta la specifica come una migrazione di database. Ogni modifica viene rivista, versionata e accompagnata da test. Il validatore di questa lezione è il cancello.
