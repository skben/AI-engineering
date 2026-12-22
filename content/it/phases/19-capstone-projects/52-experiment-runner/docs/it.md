# Runner degli esperimenti

> Il ciclo è onesto quanto le sue misure. Costruisci il runner che prende una specifica, la esegue in un sottoprocesso in sandbox ed emette un blob JSON di metriche di cui il valutatore può fidarsi.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 19 Track A lessons 20-29
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Codificare un esperimento come specifica tipizzata che il runner può serializzare verso un sottoprocesso.
- Avviare un sottoprocesso con un timeout rigido sul tempo reale e un limite morbido di memoria, ed esporli entrambi come condizioni terminali.
- Catturare stdout, stderr e il blob strutturato di metriche in un unico record di risultato.
- Costruire una tabella di ablazione che varia una manopola di configurazione alla volta su una specifica base fissa.
- Mantenere ogni risultato deterministico dato un seed, in modo che il valutatore veda gli stessi numeri tra una run e l'altra.

## Perché un sottoprocesso

Un ciclo di ricerca esegue codice non fidato. L'ipotesi viene da un sampler, lo script dell'esperimento viene dallo stesso percorso; trattare l'uno o l'altro come sicuro nello stesso processo significa chiedere un crash che butta giù l'orchestratore. I sottoprocessi sono l'isolamento più semplice che il linguaggio offre: un processo separato, uno spazio di indirizzamento indipendente, un handle di segnali sul lato del genitore.

Il runner di questa lezione non implementa una sandbox completa. Non ci sono cgroup, filtri seccomp o rimappature di namespace. Ha invece un timeout sul tempo reale, un ciclo di polling per la crescita della memoria e un percorso di kill che termina il processo al superamento di uno dei due limiti. È il contratto di runtime che ogni sandbox più elaborata estende. La lezione tiene il contratto abbastanza piccolo da leggerlo in una sola seduta.

## La forma di ExperimentSpec

```text
ExperimentSpec
  spec_id        : str            (stable id, "exp_001")
  hypothesis_id  : int            (link back to the queue from lesson 50)
  script_path    : str            (path to the python script to run)
  config         : dict           (passed to the script as one json arg)
  seed           : int            (deterministic seed for the experiment)
  wall_timeout_s : float          (hard timeout, killed on exceed)
  memory_cap_mb  : int            (soft cap, polled; killed on exceed)
  metric_keys    : list[str]      (which fields the evaluator will read)
```

Lo script vive su disco; il runner scrive la configurazione in un percorso di file temporaneo che lo script legge. Ci si aspetta che lo script stampi su stdout una singola riga JSON le cui chiavi siano un sovrainsieme di `metric_keys`. Tutto il resto su stdout viene catturato ma ignorato dal parser delle metriche.

```figure
cg-runner-limits
```

## Architettura

```mermaid
flowchart TD
    A[ExperimentSpec] --> B[serialise config to temp file]
    B --> C[spawn subprocess]
    C --> D[stdout / stderr pipes]
    C --> E[wall clock timer]
    C --> F[memory poller]
    E -- exceeded --> K[kill process]
    F -- exceeded --> K
    D --> P[parse final json line]
    K --> R[result with terminal=timeout or oom]
    P --> R[result with metrics]
    R --> O[ExperimentResult]
```

Il runner è una classe con un metodo principale. Il poller è un piccolo thread che si sveglia a ogni intervallo di polling e legge l'equivalente di `psutil` del sottoprocesso dal filesystem proc quando è disponibile, ripiegando su un no-op quando la piattaforma non lo espone.

## Perché un limite morbido di memoria

I limiti rigidi di memoria richiedono `resource.setrlimit` e funzionano solo su POSIX. La lezione adotta un approccio portabile: legge la resident set size dalla piattaforma e uccide il sottoprocesso se supera il limite. Il limite è morbido perché il poller ha un intervallo diverso da zero; un processo può superare il limite tra un polling e l'altro e poi scendere di nuovo. Il runner registra l'RSS massimo osservato, così il valutatore può vedere quanto la run si è avvicinata al limite.

Sui sistemi senza supporto all'ispezione dei processi, il poller registra un avviso una tantum e si disattiva. Il timeout sul tempo reale continua ad applicarsi. I test della lezione coprono entrambi i percorsi.

## Catturare stdout e stderr

Il runner legge entrambe le pipe svuotandole al completamento. Stdout viene scansionato riga per riga; l'ultima riga che si analizza come JSON con tutte le `metric_keys` richieste viene presa come blob di metriche. Le righe JSON precedenti vengono conservate nel risultato come `intermediate_metrics`; il valutatore può usarle per le curve di apprendimento.

Stderr viene catturato alla lettera nel risultato. Il runner non solleva mai un'eccezione per un exit code diverso da zero; registra invece il codice nel risultato. Ogni uscita diversa da zero viene etichettata `"crash"` anche quando lo script ha stampato metriche, così il valutatore tratta le run parziali come fallimenti per impostazione predefinita.

## Tabella di ablazione

```python
def ablate(base: ExperimentSpec, knob: str, values: list[Any]) -> list[ExperimentSpec]:
    ...
```

Data una specifica base e il nome di una manopola, l'helper restituisce una specifica per ogni valore con `config[knob]` sovrascritto. Ogni specifica riceve uno `spec_id` derivato (`f"{base.spec_id}_{knob}_{value}"`). Il runner include un `AblationRunner` che le esegue in ordine e restituisce una `AblationTable` indicizzata per valore della manopola.

Perché una manopola alla volta. Le scansioni fattoriali complete esplodono in modo esponenziale e producono risultati che il valutatore non sa interpretare. Una manopola alla volta produce un asse pulito che il valutatore può tracciare. La lezione supporta le scansioni multi-manopola solo come ablazioni ripetute a manopola singola, composte dal chiamante.

## Determinismo

Ogni specifica porta un seed. Il runner inoltra il seed allo script tramite il dict di configurazione (`config["__seed"] = spec.seed`). Gli script di esperimento finti in `code/experiments/` rispettano il seed e producono metriche identiche tra una run e l'altra. Il valutatore della lezione cinquantatré dipende da questo; senza determinismo una "regressione" potrebbe essere solo un'altra inizializzazione casuale.

## Lo script di esperimento finto

La lezione include un solo script di esperimento: `code/experiments/sparsity_experiment.py`. È uno script vero che legge il proprio file di configurazione, simula una piccola run di addestramento con un passaggio casuale di numpy e stampa un blob JSON di metriche. Lo script rispetta una manopola `sleep_s` per testare i timeout e una manopola `allocate_mb` per testare il poller della memoria.

La simulazione non addestra nulla di reale. È un calcolo numerico che imita la forma di un ciclo di addestramento: una curva di loss, una perplexity finale, un tempo reale. Lo scopo della lezione è il runner, non la simulazione. Uno script di esperimento vero importerebbe un modello.

## Forma del risultato

```text
ExperimentResult
  spec_id              : str
  hypothesis_id        : int
  exit_code            : int
  terminal             : "ok" | "timeout" | "oom" | "crash"
  wall_time_s          : float
  peak_rss_mb          : float | None
  metrics              : dict
  intermediate_metrics : list[dict]
  stdout_tail          : str
  stderr_tail          : str
```

Il valutatore legge prima `metrics` e `terminal`. Se terminal è diverso da `"ok"`, l'esperimento conta come run fallita e il verdetto del valutatore è automatico. Altrimenti le metriche passano al test di significatività.

## Come leggere il codice

`code/main.py` definisce `ExperimentSpec`, `ExperimentResult`, `ExperimentRunner`, `AblationRunner` e una demo deterministica. La gestione dei sottoprocessi è una classe. Il poller della memoria è un piccolo thread. L'helper di ablazione è una sola funzione.

`code/experiments/sparsity_experiment.py` è l'esperimento finto usato nei test. Legge dal proprio argv il percorso del file di configurazione e scrive una singola riga JSON di metriche al termine.

`code/tests/test_runner.py` copre il percorso di successo, il percorso di timeout, il percorso di crash, la tabella di ablazione e il controllo di determinismo su due run.

## Dove si colloca

La lezione cinquanta genera l'ipotesi. La lezione cinquantuno scarta tutto ciò che la letteratura ha già risolto. La lezione cinquantadue esegue l'esperimento per ciò che resta. La lezione cinquantatré legge il risultato, esegue il test di significatività e scrive il verdetto che l'orchestratore archivia contro l'id dell'ipotesi.
