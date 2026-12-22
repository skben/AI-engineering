# Metrica di esecuzione del codice

> Il codice generato è corretto quando supera i test. L'harness di valutazione deve estrarre il codice, eseguirlo senza mandare in crash l'host e calcolare i tassi di successo in modo onesto. Questa lezione costruisce questa superficie.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 Track B foundations, lessons 70 and 71
**Time:** ~90 min

## Obiettivi di apprendimento

- Estrarre un blocco di codice da una generazione in testo libero, in modo coerente con la regola di post-elaborazione della lezione 70.
- Eseguire il codice candidato in un sottoprocesso isolato, con timeout in tempo reale (wall-clock), limite sull'output e denylist degli import.
- Assegnare a un task come punteggio la frazione di stringhe di asserzione fornite che passano sul candidato.
- Calcolare pass-at-k per i task che campionano più generazioni da un solo modello.
- Trattare crash del sandbox, errori di sintassi e timeout come modalità di fallimento di prima classe, con codici di uscita distinti che il runner può registrare.

```figure
sandbox-runner
```

## Perché un sottoprocesso isolato

L'`exec` inline è un rischio per la sicurezza e la stabilità. Un `while True: pass` generato blocca la valutazione per sempre. Un `import shutil; shutil.rmtree('/')` generato è catastrofico esattamente quanto sembra. La soluzione è avviare un interprete Python nuovo per ogni candidato, passare il codice su stdin, scrivere i risultati delle asserzioni su stdout e terminare il processo se sfora il tempo. Il processo di valutazione host continua a girare.

Valutazioni reali come HumanEval, MBPP, BigCodeBench e LiveCodeBench usano tutte un sandbox a sottoprocesso. Alcune ci mettono Docker sopra. Noi ci fermiamo al sottoprocesso per un motivo: è portabile, è stdlib e intercetta le modalità di fallimento che contano per una valutazione didattica. I deploy in produzione aggiungono seccomp, isolamento di rete e un filesystem in sola lettura. La prossima lezione sull'hardening sta fuori da questo percorso.

## La forma di un task di esecuzione del codice

Un task `code_exec` porta stringhe di asserzione in `targets`. Il runner estrae un blocco di codice delimitato dalla generazione, costruisce intorno ad esso un harness di test ed esegue il risultato.

```mermaid
flowchart TD
    A[generation text] -->|extract_code_block| B[code string]
    C[task.targets list of assertions] --> D[build runner script]
    B --> D
    D --> E[spawn python subprocess<br/>timeout, denylist, output cap]
    E -->|stdout JSON| F[per-assertion results]
    E -->|timeout| G[result: timeout]
    E -->|nonzero exit| H[result: error]
    F --> I[score = passed / total]
    G --> I
    H --> I
```

Il punteggio è una frazione in `[0, 1]`. Un task con tre asserzioni di cui due passano ottiene 0.667. Il runner restituisce sempre la stessa forma, qualunque cosa fallisca: i crash del sottoprocesso vengono mappati su un codice di errore normalizzato, non su un traceback Python che risale fino all'harness.

## La denylist

La denylist è basata sugli import. Prima di eseguire il codice candidato, lo script del runner riscrive gli import dei moduli pericolosi in uno stub che solleva `ImportError("denied")`. La lista è volutamente prudente: `os.system`, `subprocess`, `socket`, `requests`, `urllib`, `urllib.request`, `urllib.error`, `urllib.parse`, `ctypes`, `shutil`, `http.client`, `asyncio.subprocess`.

Non facciamo finta che sia a prova di bomba. Un codice avversario determinato può evadere da qualsiasi sandbox in-process in Python. La denylist è una rete di sicurezza. Il timeout in tempo reale e il limite sull'output sono i controlli portanti.

```python
DENIED = {
    "os.system": True,
    "subprocess": True,
    "socket": True,
    "shutil": True,
    "requests": True,
    "urllib": True,
    "ctypes": True,
}
```

Avvolgiamo il candidato anteponendo `import sys` e una guardia che sostituisce a runtime `os.system` con una funzione che solleva un'eccezione (monkey-patch). Il template completo è in `main.py`.

## Timeout in tempo reale

Ogni sottoprocesso riceve un budget predefinito di tre secondi di tempo reale. Il runner usa `subprocess.run(..., timeout=t)`. Se il timeout scatta, il runner intercetta `TimeoutExpired`, termina il processo e registra per il task un motivo di uscita `timeout`. Il punteggio di quel task è zero. Il runner va avanti.

Il timeout è l'argomento `timeout_s` di `run_candidate`; il runner della lezione 75 lo imposta una volta per esecuzione tramite `code_exec_timeout_s`. I test unitari di lunga durata possono chiedere di più, ma `run_candidate` limita il valore tra 0.1 e trenta secondi per mantenere la suite entro un limite.

## Limite sull'output

Il sottoprocesso può inondare stdout, esaurendo la memoria dell'host. Il runner trasferisce stdout in un buffer e termina il figlio non appena il totale parziale supera i 256 KB. Il risultato viene registrato come `exit_code = error` con la stringa di dettaglio `"output overflow"`. Nella pratica succede quando una generazione scrive per errore un ciclo infinito che stampa.

## Pass-at-k

Pass-at-k è lo stimatore non distorto usato da HumanEval e simili. Dati `n` campioni indipendenti per task e `c` di essi che passano, la probabilità che un campione di dimensione `k` tra gli `n` contenga almeno una soluzione corretta è:

```
pass_at_k(n, c, k) = 1 - C(n - c, k) / C(n, k)
```

Quando `n - c < k`, il numeratore `C(n - c, k)` è zero per la convenzione usuale (non puoi scegliere `k` fallimenti da meno di `k`), quindi il valore è `1`. L'implementazione gestisce direttamente il caso limite. Esponiamo `pass_at_k(n, c, k)` perché lo usi il livello della leaderboard nella lezione 74.

```mermaid
flowchart LR
    A[task with n=10 samples] --> B[run each sample]
    B --> C[c samples passed]
    C --> D[pass_at_1 = c/n]
    C --> E[pass_at_5 = 1 - C n-c, 5 / C n, 5]
    C --> F[pass_at_10 = 1 if c>0 else 0]
```

## Codici di uscita

Il runner restituisce uno di cinque esiti per task:

- `pass` quando ogni asserzione è passata.
- `assertion_fail` quando il codice è stato eseguito ma almeno un'asserzione è fallita.
- `syntax_error` quando il codice non è stato importato o aveva un SyntaxError.
- `timeout` quando il tempo reale è scaduto.
- `error` per qualsiasi altro crash, inclusi i colpi sulla denylist e l'overflow dell'output (l'overflow emerge con il dettaglio `"output overflow"`).

Il punteggio resta una frazione. Il codice di uscita è un metadato. Le lezioni successive possono decidere se contare un timeout come zero o come dato mancante.

## Cosa non fa questa lezione

Non ti dà un vero sandbox. Non esegue codice non fidato preso dal web aperto. Non gestisce task con stato, come I/O su file o chiamate di rete. Quelli richiedono un container o una microVM. Lo scopo di questa lezione è il contratto: un sottoprocesso isolato, una denylist, un timeout, un limite sull'output, un vocabolario pulito di codici di uscita e la matematica di pass-at-k.

## Come leggere il codice

`main.py` definisce `extract_code`, `run_candidate`, `score_code_exec` e `pass_at_k`. Lo script del runner del sottoprocesso viene costruito come stringa e passato con `-c` a un interprete Python nuovo. I test in `code/tests/test_exec.py` esercitano i quattro codici di uscita più pass-at-k su esempi svolti nello stile di HumanEval.

Leggi `main.py` dall'alto in basso. Il template del runner è il pezzo portante. Fissalo finché non riesci a prevedere la busta JSON che l'assertion loop scrive indietro al processo padre.

## Per andare oltre

Una volta che la forma del sottoprocesso funziona, la preoccupazione successiva è la portabilità. Versioni diverse di Python gestiscono SIGKILL in modo diverso su Windows. La soluzione più pulita è mettere il runner in un'immagine Docker. Il passo dopo è sostituire le stringhe di asserzione con veri file di test unitari, così la valutazione corrisponde a ciò che fa la CI di produzione. A quel punto smetti di chiamare test le stringhe di asserzione: sono test giocattolo e hanno modalità di fallimento giocattolo.
