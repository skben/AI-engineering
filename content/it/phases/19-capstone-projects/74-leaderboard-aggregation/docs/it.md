# Aggregazione della leaderboard

> I punteggi per singolo task sono facili. Le classifiche per modello su task eterogenei sono più difficili. La significatività statistica su una leaderboard di mille predizioni è la parte che tutti saltano. Questa lezione non la salta.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 Track B foundations, lessons 70, 71, 73
**Time:** ~90 min

## Obiettivi di apprendimento

- Aggregare i punteggi per task di più modelli e più task in una riga ordinata per modello.
- Normalizzare punteggi eterogenei in modo che tassi di successo e valori BLEU non influenzino troppo l'aggregato.
- Ordinare i modelli per media e per win-rate, e spiegare quando ciascuno è il riepilogo giusto.
- Calcolare intervalli di confidenza bootstrap sul punteggio medio per modello e sulle differenze a coppie.
- Produrre la leaderboard come report JSON e come tabella markdown che il runner della lezione 75 può incollare in un commento di CI.

```figure
ci-leaderboard-ci
```

## La forma dell'input

L'aggregatore consuma una lista di record `EvalRun`:

```python
@dataclass
class EvalRun:
    model_id: str
    task_id: str
    metric_name: str
    score: float          # in [0, 1]
    category: str
```

Il runner della lezione 75 emette un record per ogni coppia `(model, task)`. All'aggregatore non importa come sia stato prodotto il punteggio. Si aspetta che la normalizzazione sia già avvenuta: ogni punteggio sta in `[0, 1]`.

## L'output

Escono tre tabelle:

```mermaid
flowchart LR
    A[list of EvalRun] --> B[per-task pivot model x task]
    B --> C[per-model mean]
    B --> D[per-model win rate]
    C --> E[bootstrap CI on mean]
    D --> F[pairwise CI on diff]
    E --> G[leaderboard rows]
    F --> G
    G --> H[JSON + markdown table]
```

La riga della leaderboard contiene: `model_id`, `mean_score`, `mean_ci_lo`, `mean_ci_hi`, `win_rate`, `tasks_completed` e una mappa opzionale `categories` per la media per categoria.

## Normalizzazione

Se un task ha punteggi in `[0, 1]` e un altro in `[0, 100]`, il secondo domina in silenzio la media. L'aggregatore verifica che ogni punteggio in ingresso stia in `[0, 1]` e altrimenti rifiuta l'esecuzione. La correzione sta a monte: la metrica dovrebbe già restituire una frazione. Le lezioni da 71 a 73 impongono questo contratto.

## Media e win-rate

I due schemi di ranking servono obiettivi diversi.

Il punteggio medio è la media dei punteggi per task di un modello. È il numero in evidenza che le leaderboard riportano. È sensibile agli outlier e allo squilibrio tra task.

Il win-rate conta quanto spesso un modello batte tutti gli altri sullo stesso task. Per ogni task vince il modello con il punteggio più alto (un pareggio dà una vittoria piena a ogni modello a pari merito). Il win rate è uguale alle vittorie diviso il numero di task in cui il modello ha un punteggio. È meno sensibile agli outlier e alle differenze di scala, ma perde informazione.

```python
def win_rate(model_id, runs_by_task, all_models):
    wins, total = 0, 0
    for task_id, runs in runs_by_task.items():
        scores = {r.model_id: r.score for r in runs if r.model_id in all_models}
        if model_id not in scores:
            continue
        total += 1
        best = max(scores.values())
        if scores[model_id] >= best:
            wins += 1
    return wins / total if total else 0.0
```

L'harness riporta entrambi. Il runner della lezione 75 ordina per media in modo predefinito; la colonna markdown del win-rate è lì nel caso l'utente preferisca quella.

## Intervalli di confidenza bootstrap

Le medie per modello arrivano con un intervallo di confidenza stimato tramite ricampionamento bootstrap sui task. Ricampioniamo gli id dei task con reinserimento, calcoliamo la media sull'insieme ricampionato, ripetiamo `B` volte e prendiamo l'intervallo percentile al livello `alpha`.

```mermaid
flowchart TD
    A[per-task scores for model M] --> B[loop B times]
    B --> C[sample N tasks with replacement]
    C --> D[mean of sampled scores]
    D --> E[record bootstrap mean]
    E --> B
    E --> F[sort B means]
    F --> G[take alpha/2 and 1 - alpha/2 percentiles]
    G --> H[CI lo, CI hi]
```

Per i confronti a coppie facciamo il bootstrap della differenza per task `score_A - score_B`, prendiamo l'intervallo percentile e lo riportiamo. L'utente legge se l'intervallo esclude lo zero. Se lo esclude, la differenza è significativa al livello alpha. Se non lo esclude, la leaderboard tratta i modelli come a pari merito.

Gli helper di basso livello (`bootstrap_mean_ci`, `bootstrap_pairwise_diff`) usano per default `B=1000`; gli aggregatori pubblici (`aggregate`, `pairwise_diffs`) usano per default `b=500`, così la demo e i test restano veloci. L'alpha predefinito è 0.05. La lezione tiene il bootstrap in puro numpy, senza scipy.

## Categorie

Se `EvalRun.category` è impostato, l'aggregatore riporta anche la media per categoria. È la colonna che su ogni leaderboard dice `math`, `reasoning`, `code`, `safety`. Permette al runner di notare se un modello è bravo in generale ma debole nel codice, un'informazione che la media in evidenza nasconde.

## Rendering in markdown

La leaderboard viene resa come tabella markdown:

```text
| Rank | Model | Mean | 95% CI | Win rate | Tasks |
|------|-------|------|--------|----------|-------|
| 1    | gpt   | 0.78 | 0.74-0.82 | 0.62 | 50 |
| 2    | claude| 0.75 | 0.71-0.79 | 0.34 | 50 |
| 3    | random| 0.10 | 0.07-0.13 | 0.04 | 50 |
```

La tabella è ordinata per punteggio medio. L'intervallo di confidenza è reso con due decimali. Gli id di modello lunghi vengono troncati a venti caratteri.

## Cosa non fa questa lezione

Non esegue modelli. Non chiama il livello delle metriche. Non implementa l'ECE adattivo né altre varianti di calibrazione; quelle sono nella lezione 73. Non implementa la pesatura dei task. Qui ogni task conta uguale. Le leaderboard di produzione pesano i task; lasciamo aperto l'aggancio tramite il campo `weight`, ma l'aggregatore lo ignora. Aggiungi la pesatura in una lezione successiva se ti serve.

## Come leggere il codice

`main.py` definisce `EvalRun`, `LeaderboardRow`, `aggregate`, `bootstrap_mean_ci`, `bootstrap_pairwise_diff` e `render_markdown`. La demo costruisce una suite sintetica di tre modelli e dodici task, aggrega e stampa la leaderboard più la tabella delle differenze a coppie. I test in `code/tests/test_leaderboard.py` fissano il bootstrap, il rendering markdown, i casi limite del win-rate e il comportamento con input vuoto.

Leggi `main.py` dall'alto in basso. Prima viene la forma dei dati (EvalRun, LeaderboardRow), poi l'aggregatore, terzo il bootstrap, ultimo il rendering. Ogni funzione ha un contratto mirato.

## Per andare oltre

Gli intervalli per modello sono non appaiati, ma i confronti tra modelli dovrebbero essere appaiati. Se i modelli A e B hanno eseguito entrambi gli stessi cento task, il test appropriato è il bootstrap appaiato sulle differenze task per task, che `bootstrap_pairwise_diff` già implementa. Oltre a questo, ti serve un bootstrap gerarchico che rispetti le famiglie di task (i problemi di matematica non sono indipendenti tra loro; un pattern di errore aritmetico ne colpisce dieci). Quello è un seguito. Lo scopo di questa lezione è fare bene le fondamenta, così la valutazione riporta un numero che puoi difendere.
