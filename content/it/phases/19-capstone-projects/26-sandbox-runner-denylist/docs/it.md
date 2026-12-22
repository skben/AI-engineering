# Lezione capstone 26: sandbox runner con denylist e path jail

> Il gate di verifica decide se una chiamata a uno strumento debba girare. La sandbox decide cosa succede quando gira. Questa lezione include un runner di sottoprocessi che rifiuta eseguibili pericolosi, rifiuta forme pericolose di argv, confina ogni percorso di file a una radice di progetto, tronca l'output troppo grande e uccide i processi fuori controllo con un timeout di tempo reale. È il secondo dei due livelli che stanno tra il modello e il sistema operativo.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 19 · 25 (verification gates and observation budget), Phase 14 · 33 (instructions as constraints), Phase 14 · 38 (verification gates)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Costruire una classe `Sandbox` che avvolge `subprocess.run` con timeout, cattura e troncamento.
- Rifiutare un comando per nome rispetto a una denylist e per struttura rispetto a un ispettore di argv.
- Rifiutare qualsiasi argomento di percorso che si risolva fuori da una radice di progetto dichiarata.
- Rifiutare i metacaratteri della shell quando la modalità shell è disattivata.
- Restituire un `SandboxResult` strutturato che l'osservabilità a valle e l'eval harness possano ingerire.

## Il problema

Un agent di coding che può chiamare la shell può installare backdoor, esfiltrare chiavi, mettere fuori uso il laptop di uno sviluppatore e far lievitare una fattura cloud in un solo turno. La difesa meno costosa è non dargli la shell. La seconda meno costosa è una sandbox che dice no a un elenco preciso di pattern.

Nelle trace degli agent ricorrono tre classi di fallimento.

La prima sono gli eseguibili pericolosi. Un modello sotto pressione per sistemare un problema di percorso proverà `sudo`, `chmod -R 777`, `rm -rf`, `mkfs`, `dd`. Nessuno di questi appartiene all'esecuzione di un agent. La denylist li intercetta per nome e per alias.

La seconda sono i trucchi con argv. Un modello a cui è stato detto niente shell farà passare un attacco attraverso un interprete: `python3 -c "import os; os.system('rm -rf /')"`, `bash -c '...'`, `node -e '...'`, `perl -e '...'`. La sandbox deve sapere che qualsiasi interprete eseguito con un flag simile a `-c` è solo una chiamata shell con qualche passaggio in più.

La terza è la fuga dal percorso. Al modello viene detto di leggere `./src/main.py` e invece legge `../../etc/passwd`. La sandbox confina ogni argomento di percorso risolvendolo tramite `os.path.realpath` e verificandone il prefisso.

La sandbox non è un confine di sicurezza in senso di sistema operativo. Un attaccante determinato con esecuzione di codice può comunque evadere. La sandbox è un guardrail in fase di sviluppo: rende rumorosi i modi di fallire più comuni e impedisce all'agent di fare danni per pura inettitudine.

## Il concetto

```mermaid
flowchart TD
  Call[ToolCall<br/>already passed gate chain] --> Run["Sandbox.run()"]
  Run --> S1[1. resolve executable against denylist<br/>rm, sudo, mkfs, ...]
  S1 --> S2[2. inspect argv<br/>interpreter -c, shell metachars when shell=False]
  S2 --> S3[3. resolve path-like arguments<br/>against project_root via realpath]
  S3 --> S4[4. spawn subprocess<br/>capture, wall-clock timeout, env scrub]
  S4 --> S5[5. truncate stdout/stderr to max_output_bytes]
  S5 --> Result[SandboxResult<br/>exit_code, stdout, stderr,<br/>truncated, timed_out, denied, reason]
```

La sandbox ha quattro assi di rifiuto: nome, argv, percorso, struttura. Ogni asse è una funzione pura della chiamata, ancora senza sottoprocesso. Il sottoprocesso viene avviato solo dopo che ogni asse è passato.

I codici di uscita di `SandboxResult` sono quelli convenzionali: 0 successo, diverso da zero fallimento, più tre codici sentinella per denied (-100), timed_out (-101) e truncated (il codice di uscita è quello reale, con un flag impostato). Le lezioni a valle leggono questo risultato strutturato invece di analizzare stderr.

```figure
cg-path-jail
```

## Architettura

```mermaid
flowchart LR
  Harness[AgentHarness<br/>lesson 20-25] -->|call| Sandbox[Sandbox<br/>denylist<br/>path jail<br/>argv inspect<br/>timeout<br/>truncation]
  Sandbox -->|exec| Popen[subprocess.Popen]
  Sandbox --> Result[SandboxResult]
```

La denylist è un frozenset di basename di eseguibili. Gli alias (`/bin/rm`, `/usr/bin/rm`) si risolvono tutti nello stesso basename. L'ispettore di argv conosce la forma degli interpreti: qualsiasi argv in cui argv[0] è un interprete e un argomento successivo inizia con `-c` o `-e` viene negato. I metacaratteri della shell (`;`, `|`, `&`, `>`, `<`, backtick, `$()`) causano un rifiuto quando la chiamata non ha richiesto esplicitamente una shell.

Il path jail è il pezzo più sottile. La sandbox accetta un `project_root` alla costruzione. Qualsiasi argomento che somigli a un percorso (contiene `/` o corrisponde a un file esistente) viene normalizzato con `os.path.realpath`, poi confrontato con il realpath della radice del progetto. Se il bersaglio risolto non sta sotto la radice, rifiuto. I tentativi di fuga tramite symlink (un symlink nella radice del progetto che punta all'esterno) vengono bloccati controllando il realpath, non il percorso letterale.

## Cosa costruirai

L'implementazione è `main.py` più una cartella di test.

1. Dataclass `SandboxResult`: exit_code, stdout, stderr, truncated, timed_out, denied, reason, duration_ms.
2. Dataclass `SandboxConfig`: project_root, max_output_bytes, timeout_seconds, denylist, interpreter_block.
3. Classe `Sandbox`: `run(argv, *, shell=False, cwd=None)` restituisce un `SandboxResult`.
4. Helper interni di rifiuto: `_check_executable_denylist`, `_check_argv_interpreter`, `_check_shell_metachars`, `_check_path_jail`.
5. Troncamento dell'output con un flag `truncated` chiaro e una riga marcatore nello stream catturato.
6. Demo in fondo: una sequenza di chiamate legittime e avversarie. Ognuna viene mostrata con il suo risultato.

La sandbox usa `subprocess.run` con `shell=False` per impostazione predefinita e `capture_output=True`. Il timeout di tempo reale usa l'argomento `timeout`; su `TimeoutExpired`, la sandbox uccide il gruppo di processi e sintetizza un SandboxResult.

## Perché questa non è una vera sandbox

La sandbox della lezione non usa namespace, cgroup, seccomp, gVisor, Firecracker né alcun isolamento a livello di kernel. Tutto ciò che il sottoprocesso può fare, la sandbox può farlo. La protezione è strutturale: all'agent vengono negate le invocazioni pericolose più comuni, e il rifiuto rumoroso finisce nell'osservabilità invece di essere eseguito in silenzio.

Per gli agent di produzione si aggiungono altri livelli: eseguire dentro un container Docker senza privilegi, eseguire dentro una microVM, rimuovere le capability, montare la radice del progetto in sola lettura e una directory di scratch in lettura-scrittura, impostare ulimit su memoria e CPU, ripulire l'ambiente fino a una whitelist nota come sicura. La lezione 29 fa qualcosa di tutto questo. L'isolamento a livello di sistema operativo è fuori ambito per questa lezione.

## Eseguirlo

```bash
cd phases/19-capstone-projects/26-sandbox-runner-denylist
python3 code/main.py
npx tsx code/main.ts
python3 -m pytest code/tests/ -v
```

La demo crea una directory temporanea, ci mette un file pulito, poi esegue una batteria di chiamate. Le chiamate legali riescono. Le chiamate negate restituiscono un SandboxResult con `denied=True` e un motivo. I timeout restituiscono `timed_out=True`. Il troncamento imposta `truncated=True`. La demo stampa una tabella JSON degli esiti ed esce con zero.

## Come si compone con il resto del Track A

La lezione 25 ha prodotto la catena di gate. La lezione 26 è l'esecutore che gira dopo un ALLOW dei gate. L'eval harness della lezione 27 confronta i risultati della sandbox con il codice di uscita atteso per ciascun compito. La lezione 28 emette uno span `gen_ai.tool.execution` attorno a ogni invocazione di `Sandbox.run`. La demo end-to-end della lezione 29 collega un vero agent di coding attraverso entrambi i livelli.
