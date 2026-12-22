# Analisi dinamica del tuo programma: debugger, tracce e conferma delle affermazioni statiche

> Un breakpoint raggiunto è un'osservazione su un'esecuzione di una build. Questa lezione costruisce l'harness che trasforma quelle osservazioni in verdetti confermato, confutato e non osservato sulle affermazioni fatte dalle lezioni statiche.

**Type:** Build
**Languages:** Python, TypeScript, C, arm64 assembly, lldb command language
**Prerequisites:** Phase 13 · 33 (disassembly and control flow), Phase 13 · 35 (evidence, confidence, and unknowns)
**Time:** ~130 minutes

## Obiettivi di apprendimento

- Spiegare che cosa serve a un debugger dal sistema operativo su Linux (`ptrace`) e su macOS (porte di task Mach e porte di eccezione), e perché una shell in sandbox non può avviare un processo da debuggare.
- Impostare breakpoint software per nome e per indirizzo del listato, impostare un watchpoint hardware e leggere i limiti che il processore impone a entrambi.
- Pilotare lldb in modalità batch da Python con uno stop hook che registra registri, memoria e variabili del frame a ogni fermata, e rileggere la trascrizione come una timeline.
- Verificare contro quella timeline le affermazioni statiche delle lezioni 32, 33, 34 e 41: registri degli argomenti, offset dei campi delle struct, quale arco ha preso un salto condizionale e quali chiamate sono avvenute.
- Eseguire lo stesso piano su una build `-O2`, leggere i breakpoint che vengono risolti e non vengono mai raggiunti, e dire che cosa questo dimostra e che cosa no.
- Salvare e caricare un core file, e indicare che cosa lascia fuori un core in stile stack.
- Mettere a confronto i comandi di gdb e lldb, e collocare `strace`, `ltrace`, `bpftrace`, `dtrace` e `rr` sul sistema operativo giusto, con versioni e licenze.
- Enunciare i fatti sulla firma del codice in macOS che permettono a lldb di fare il debug di un binario che hai compilato tu, e le due condizioni in cui si rifiuta.

## Il problema

La lezione 41 ha letto `struct account` dal DWARF e ha detto che `balance` si trova all'offset 4. La lezione 33 ha costruito il grafo del flusso di controllo di `classify` e ha detto che il primo salto va al blocco `return -1` quando il saldo è negativo. La lezione 32 ha detto che i primi due argomenti arrivano in `x0` e `x1`. Ognuna di queste frasi è stata ricavata dai byte. Nessuna è stata osservata.

Poi un agent legge lo stesso programma e riferisce "main chiama `bump`, `classify` e `sum_balances`". La tabella dei simboli le elenca tutte e tre, quindi la frase sembra sicura. Compili il programma a `-O2`, imposti un breakpoint su ogni funzione e lo esegui. Il processo stampa le sue quattro righe ed esce. Ogni breakpoint riporta `hit count = 0`.

L'agent non sbagliava sul sorgente. Sbagliava sulla build di cui gli era stato chiesto. Il compilatore ha messo inline tutte e tre le chiamate e ha ridotto `sum_balances(rows, 3)` alla costante 315. L'unico modo per saperlo, per questo binario su questa macchina, è eseguirlo sotto un debugger e guardare.

Questa lezione costruisce un harness che fa il guardare. Compila `account.c`, legge il listato, pianifica una sessione lldb, la esegue e valuta ogni affermazione statica rispetto a ciò che mostrano le fermate. La valutazione ha tre esiti. `confirmed` significa che una fermata ha mostrato che l'affermazione è vera per questa esecuzione. `refuted` significa che una fermata ha mostrato che è falsa. `not-observed` significa che nessuna fermata poteva verificarla, e il record dice perché. La lezione 35 poi memorizza ogni verdetto come record `observed` con autorità `controlled-replay`.

```figure
re-42-run-timeline
```

## Un debugger è tre servizi di sistema e una tabella

Un debugger fa quattro cose a un processo di cui non possiede il codice. Ferma il processo, legge e scrive i suoi registri, legge e scrive la sua memoria, e viene avvisato quando il processo si ferma di nuovo. Il kernel fornisce ognuna di queste cose come servizio, e i servizi cambiano da sistema operativo a sistema operativo.

Su Linux il servizio è `ptrace(2)`. La pagina di manuale dice che "provides a means by which one process (the tracer) may observe and control the execution of another process". `PTRACE_TRACEME` permette a un figlio di annunciare che il genitore lo traccerà, `PTRACE_ATTACH` prende un processo non correlato, `PTRACE_PEEKDATA` legge "a word at the address addr in the tracee's memory", `PTRACE_GETREGS` legge i registri e `PTRACE_SINGLESTEP` esegue un'istruzione. Il modulo Yama limita l'attach: `/proc/sys/kernel/yama/ptrace_scope` al valore predefinito 1 significa "the target process must be a descendant of the caller", 2 significa che solo un amministratore può fare attach, e 3 significa che non può farlo nessuno.

Su macOS `ptrace` è un'interfaccia più piccola. Il manuale di Apple elenca `PT_TRACE_ME`, `PT_ATTACHEXC`, `PT_STEP`, `PT_CONTINUE` e `PT_KILL`, e dice che con `PT_ATTACHEXC` "Signals from the child go to the parent as Mach exceptions". Memoria e registri non passano affatto da `ptrace`. Il `debugserver` di lldb chiama `task_for_pid()` per ottenere una porta di task Mach per il processo, poi `task_set_exception_ports()` perché i breakpoint arrivino come messaggi di eccezione. Il demone di sistema `taskgated` decide chi può chiamare `task_for_pid`.

Puoi vedere il costo di questo design in una trascrizione che questa lezione conserva. La shell della sessione gira dentro una sandbox Seatbelt. Lo stesso piano che fuori dalla sandbox produce undici fermate, dentro produce questo:

```text
(lldb) run
error: process exited with status -1 (attach failed ((os/kern) invalid address))
```

Il processo è stato creato e poi non è stato possibile adottarlo. L'errore riguarda i diritti del debugger e non dice nulla del programma. L'harness lo registra come fallimento di avvio, con zero fermate e nessun verdetto.

La tabella è la tabella dei breakpoint. Il debugger ricorda quale byte di istruzione ha sostituito e a quale indirizzo, così può rimettere l'originale quando continui, e conta i raggiungimenti (hit) per ogni posizione. `breakpoint list` stampa quella tabella, e l'harness la legge alla fine di ogni esecuzione.

## Breakpoint: un byte o una word sostituiti

Un breakpoint software è un'istruzione su cui il processore genera una trap, scritta sopra i primi byte dell'istruzione in cui vuoi fermarti. Su x86-64 è `INT3`, opcode `CC`, lunga un byte, che il manuale Intel descrive come "intended for calling the debug exception handler". Su arm64 è `BRK #imm16`, un'istruzione di quattro byte la cui eccezione "records the exception in ESR_ELx, using the EC value 0x3C". Il manuale Arm aggiunge che l'indirizzo di ritorno preferito è l'istruzione `BRK` stessa, ed è per questo che una fermata riporta l'indirizzo dell'istruzione sostituita e non quello della successiva.

lldb imposta i breakpoint per nome, per file e riga, o per indirizzo. Per nome salta il prologo:

```text
(lldb) breakpoint set -n bump
Breakpoint 1: where = account-O0`bump + 12 at account.c:13:19, address = 0x00000001000004bc
```

`bump + 12` è la quarta istruzione. Le tre precedenti sono `sub sp, sp, #0x10`, `str x0, [sp, #0x8]` e `str w1, [sp, #0x4]`, la preparazione del frame che la line table DWARF attribuisce alla riga di apertura della funzione. Alla fermata, `x0` e `x1` contengono ancora gli argomenti, perché il prologo li ha solo copiati.

Per indirizzo, lldb deve sapere a quale modulo appartiene l'indirizzo. Un semplice `breakpoint set -a 0x100000504` prima che il processo esista è un indirizzo di caricamento senza una sezione dietro, e in una prima prova è rimasto `unresolved` per tutta l'esecuzione con `hit count = 0`. La forma che usa l'harness nomina il modulo:

```text
(lldb) breakpoint set -a 0x100000504 -s account-O0
Breakpoint 4: address = 0x0000000100000504
```

Con `-s` il numero è un indirizzo di file dentro `account-O0`, lldb aggiunge lo slide di caricamento, e dopo l'esecuzione la posizione riporta `resolved, hit count = 2`. Il listato della lezione 33 dà indirizzi di file, quindi questa è la forma che collega un listato statico a una fermata dinamica.

### Decodifica il salto a mano

Il primo salto condizionale in `classify` a `-O0` è la word `36f800a8` a `0x1000004f0`, che `llvm-objdump` stampa come `tbz w8, #0x1f, 0x100000504`. Decodificala a partire dalla codifica Arm A64 di `TBZ`.

1. Il bit 31 è `b5`, il bit alto del numero di bit. Vale 0.
2. I bit da 30 a 25 sono `011011`, il gruppo test-and-branch. Il bit 24 è 0, che seleziona `TBZ` e non `TBNZ`.
3. I bit da 23 a 19 sono `b40`, i cinque bit bassi del numero di bit: `11111` = 31. Con `b5` = 0 il bit testato è il 31, il bit di segno di un valore a 32 bit.
4. I bit da 18 a 5 sono `imm14`: `00000000000101` = 5. L'offset del salto è `imm14 * 4` = 20 = `0x14`, quindi la destinazione è `0x1000004f0 + 0x14 = 0x100000504`.
5. I bit da 4 a 0 sono `Rt`: `01000` = 8, quindi il registro è `w8`.

`w8` è stato caricato un'istruzione prima da `ldr w8, [x8, #0x4]`, cioè `a->balance` all'offset 4. `TBZ` salta quando il bit è zero. Il salto è preso quando il bit di segno è a zero, cioè `balance >= 0`. Il sorgente scriveva `if (a->balance < 0) return -1;`, quindi il compilatore ha invertito la condizione: l'arco preso salta il blocco `return -1`, e il fall-through a `0x1000004f4` ci entra. L'affermazione statica che l'harness porta con sé è quindi un'affermazione su un arco con un predicato: preso quando `a->balance >= 0`, fall-through altrimenti. Il lift del secondo salto funziona allo stesso modo. `subs w8, w8, #0xc8` calcola `balance - 200` e `b.le 0x100000524` è preso quando il risultato è al massimo zero, cioè `balance <= 200`.

## I watchpoint sono hardware e sono pochi

Un watchpoint ferma il processo quando la memoria a un indirizzo viene acceduta. Non può essere un'istruzione sostituita, perché qualunque istruzione in qualunque punto potrebbe fare l'accesso. Per questo i processori hanno un piccolo insieme di comparatori di indirizzo. Su x86-64 sono i registri di debug: `DR0`–`DR3` contengono "the addresses of up to 4 breakpoints", e `DR7` abilita ciascuno e ne imposta la condizione (esecuzione, scrittura o lettura-scrittura) e la lunghezza (1, 2, 4 o 8 byte). Su arm64 le coppie sono `DBGWVR<n>_EL1`, che "holds the data virtual address used for watchpoint matching", e `DBGWCR<n>_EL1` per i controlli, e il manuale Arm dice "An implementation can include between 2-64 watchpoints".

lldb riporta il numero che gli è stato dato:

```text
(lldb) watchpoint set variable a->balance
Watchpoint created: Watchpoint 1: addr = 0x16fdfe00c size = 4 state = enabled type = m
(lldb) watchpoint list
Number of supported hardware watchpoints: 4
```

Quattro su questa macchina. L'indirizzo osservato `0x16fdfe00c` è `x0 + 4`: il puntatore alla struct alla fermata in `bump` più l'offset DWARF di `balance`. `size = 4` è l'`int`. `type = m` significa modify. Quando gli slot finiscono, lldb rifiuta il watchpoint successivo, e siccome una regione non allineata o non potenza di due può occupare due slot, il numero di watchpoint che puoi impostare può essere inferiore a quattro.

I watchpoint sui dati segnalano dopo l'accesso. Il manuale Intel dice "an instruction that writes memory overwrites the original data before the debug exception generated by a data breakpoint is generated", e lldb conserva il vecchio valore nella propria cache per stamparli entrambi:

```text
Watchpoint 1 hit:
old value: 250
new value: 255
* thread #1, queue = 'com.apple.main-thread', stop reason = watchpoint 1
    frame #0: 0x00000001000004d0 account-O0`bump(a=0x000000016fdfe008, by=5) at account.c:14:12
```

La fermata è a `0x1000004d0`, l'istruzione dopo `str w8, [x9, #0x4]` a `0x1000004cc`. C'è una stranezza che conviene conoscere prima di fare il parsing dell'output. Subito dopo `watchpoint set`, lldb stampa `Watchpoint 1 hit:` con un old value vuoto e `new value: 250`. È la lettura iniziale, e l'harness ignora un hit senza old value.

## Stepping, stop hook e modalità batch

La grammatica dei comandi di lldb è `<noun> <verb> [-options] [arguments]`. I verbi di stepping sono `thread step-in` (`s`), `thread step-over` (`n`), `thread step-inst` (`si`), `thread step-inst-over` (`ni`) e `thread step-out` (`finish`). `thread until 12` esegue fino a una riga. `thread return <expr>` ritorna in anticipo con un valore. L'harness non fa stepping. Si ferma a indirizzi pianificati e lascia la lettura a uno stop hook:

```text
target stop-hook add -o "register read x0 x1 pc" -o "memory read -s4 -fx -c24 $x0" -o "frame variable -P 1"
```

`-o` si può ripetere, e i comandi vengono eseguiti in ordine a ogni fermata. `register read` nomina i due registri degli argomenti e il program counter. `memory read -s4 -fx -c24 $x0` stampa in esadecimale 24 word da quattro byte a partire dall'indirizzo in `x0`, cioè 96 byte, tre righe di `struct account`. `frame variable -P 1` stampa argomenti e variabili locali ed espande i puntatori di un livello, così `a` mostra i suoi cinque campi.

La modalità batch è `lldb -b`. Il manuale dice che `--batch` esegue i comandi da `-s`, `-S`, `-o` e `-O` e poi esce, e che se un comando si è fermato "due to a signal or crash, the debugger will return to the interactive prompt". L'harness scrive il piano in un file e lo passa con `-s`. Un'impostazione conta: `settings set interpreter.stop-command-source-on-error false`. Senza di essa, il primo `continue` dopo l'uscita del processo termina l'intero file, e `breakpoint list` non viene mai eseguito. Con essa, lldb stampa `error: Process must be launched.` e va avanti.

Due fatti sulla forma dell'output decidono come funziona il parser. Primo, l'output dell'hook viene stampato mentre l'hook gira, e il blocco `Process N stopped` con la sua riga `frame #0` viene stampato dopo. Il parser quindi raccoglie le righe di registri, memoria e variabili in un blocco in sospeso e lo attacca alla prossima riga `frame #0` che vede. Un blocco il cui program counter è in `dyld` a `_dyld_start` è la fermata d'ingresso prima che il programma parta, e nessuna riga `frame #0` lo rivendica mai. Secondo, un breakpoint con `--auto-continue` non segnala affatto la sua fermata, e lo stop hook non gira per lui. Una prima versione di questo harness usava l'auto-continue e non registrava nulla. Il piano usa invece breakpoint semplici e un budget fisso di comandi `continue`.

## Il piano viene dal listato

`Plan.commands()` costruisce il file di comandi dal testo `llvm-objdump -d` del binario che eseguirà. Per `account-O0`:

```text
breakpoint set -n bump
breakpoint set -n classify
breakpoint set -n sum_balances
breakpoint set -a 0x100000504 -s account-O0
breakpoint set -a 0x1000004f4 -s account-O0
breakpoint set -a 0x100000524 -s account-O0
breakpoint set -a 0x100000514 -s account-O0
target stop-hook add -o "register read x0 x1 pc" -o "memory read -s4 -fx -c24 $x0" -o "frame variable -P 1"
run
watchpoint set variable a->balance
watchpoint list
continue
...
breakpoint list
watchpoint list -v
```

I tre breakpoint per nome sono gli ingressi delle funzioni. I quattro breakpoint per indirizzo sono la destinazione e il fall-through di ciascun salto condizionale che `Listing.conditional_branches()` trova in `classify`: `tbz` a `0x1000004f0` e `b.le` a `0x100000510`. Il watchpoint viene impostato alla prima fermata, che il piano si aspetta sia `bump`. Seguono sedici comandi `continue`, più di quanti ne serva a qualsiasi esecuzione, e quelli avanzati falliscono senza danni dopo l'uscita. Il budget non è conoscenza del programma. È un tetto.

Le affermazioni vengono costruite dagli stessi input da `claims_for()`:

| Id | Tipo | Affermazione | Fonte |
|---|---|---|---|
| `arg-registers` | argument-register | a ogni ingresso i primi argomenti arrivano in `x0` e `x1` | lezione 32 e AAPCS64 |
| `field-offsets` | field-offset | `struct account` è di 32 byte con `kind` a 0, `balance` a 4, `code` a 8, `rate` a 16, `label` a 24 | lezione 41 e il dump DWARF |
| `branch-1` | branch-taken | `tbz` a `0x1000004f0` va a `0x100000504` quando `a->balance >= 0`, altrimenti a `0x1000004f4` | archi della lezione 33 e lift della lezione 34 |
| `branch-2` | branch-taken | `b.le` a `0x100000510` va a `0x100000524` quando `a->balance <= 200`, altrimenti a `0x100000514` | archi della lezione 33 e lift della lezione 34 |
| `calls` | call-edge | `main` chiama `bump` una volta, `classify` tre volte, `sum_balances` una volta | testo sorgente e `nm` |
| `store-once` | store | `bump` scrive `a->balance` una volta e il nuovo valore è il vecchio più `by` | pseudocodice della lezione 34 |
| `stride` | struct-stride | `list[i].balance` si trova a `list + 32*i + 4` | lezione 41 e la regola sugli aggregati della psABI |
| `output` | behaviour | il programma stampa `class 0 1 -1` e `sum 315` | aritmetica del sorgente |

Gli offset dei campi vengono da `struct_layout()`, che legge dal dump del dSYM `DW_TAG_structure_type` con `DW_AT_byte_size (0x20)` e le cinque voci `DW_TAG_member` con il loro `DW_AT_data_member_location`. Il piano non scrive mai il numero 4. Lo legge.

## L'esecuzione a -O0: undici fermate

La prima fermata è il breakpoint su `bump`. L'hook ha stampato questo prima del blocco della fermata:

```text
      x0 = 0x000000016fdfe008
      x1 = 0x0000000000000005
      pc = 0x00000001000004bc  account-O0`bump + 12 at account.c:13:19
0x16fdfe008: 0x00000073 0x000000fa 0x00000009 0x00000000
0x16fdfe018: 0x00000000 0x3ff40000 0x00000719 0x00000001
0x16fdfe028: 0x0000006c 0xffffffd8 0x00000003 0x00000000
0x16fdfe038: 0x00000000 0x40000000 0x00000721 0x00000001
(account *) a = 0x000000016fdfe008 {
  kind = 's'
  balance = 250
  code = 9
  rate = 1.25
  label = 0x0000000100000719 "savings"
}
(int) by = 5
```

Leggi le otto word della prima riga confrontandole con gli offset DWARF. La word 0 all'offset 0 è `0x73`, cioè `'s'`, il byte `kind`, seguito da tre byte di padding. La word 1 all'offset 4 è `0xfa` = 250, `balance`. La word 2 all'offset 8 è `0x9`, `code`, uno `short` nella metà bassa con due byte di padding sopra. La word 3 all'offset 12 è padding prima del `double` allineato a 8 byte. Le word 4 e 5 all'offset 16 sono `0x3ff4000000000000`, la codifica IEEE-754 di 1.25. Le word 6 e 7 all'offset 24 sono `0x100000719`, il puntatore `label` dentro `__TEXT`. Le otto word successive iniziano con `0x6c` = `'l'` e `0xffffffd8` = -40: la terza riga, `loan`, 32 byte più avanti. Ogni numero concorda con `frame variable`, quindi `_check_layout()` registra `field-offsets` come `confirmed` a questa fermata, e lo fa di nuovo a ciascuna delle undici fermate in cui `x0` contiene un puntatore alla struct.

`x0` è uguale ad `a` e `x1` è uguale a `by`, quindi `arg-registers` è confermata a questo ingresso. L'harness confronta solo gli argomenti dichiarati. Alle fermate in `classify`, `x1` vale ancora `0x5`, un residuo di `bump`, e `classify` ha un solo argomento, quindi non viene confrontato nulla con esso. Un registro in cui non vive nessun argomento è rumore, e l'affermazione della lezione 32 non dice nulla su di esso.

La seconda fermata è il watchpoint, old value 250, new value 255, `by` = 5. Un solo hit in tutta l'esecuzione, quindi `store-once` è confermata. Poi vengono tre attivazioni di `classify`, ciascuna con la sua fermata d'ingresso e una o due fermate sugli archi:

| Fermata | Indirizzo | Motivo della fermata | Che cosa verifica |
|---|---|---|---|
| 2 | `0x1000004e8` | breakpoint 2.1 | ingresso, `a->balance` = 100, `x0` = `a` |
| 3 | `0x100000504` | breakpoint 4.1 | `tbz` preso, 100 >= 0, `branch-1` confermata |
| 4 | `0x100000524` | breakpoint 6.1 | `b.le` preso, 100 <= 200, `branch-2` confermata |
| 5 | `0x1000004e8` | breakpoint 2.1 | ingresso, `a->balance` = 255 |
| 6 | `0x100000504` | breakpoint 4.1 | `tbz` preso, 255 >= 0 |
| 7 | `0x100000514` | breakpoint 7.1 | `b.le` in fall-through, 255 > 200 |
| 8 | `0x1000004e8` | breakpoint 2.1 | ingresso, `a->balance` = -40 |
| 9 | `0x1000004f4` | breakpoint 5.1 | `tbz` in fall-through, -40 < 0 |
| 10 | `0x100000544` | breakpoint 3.1 | ingresso di `sum_balances`, `x1` = 3 |

`_check_branches()` raggruppa le fermate in attivazioni, legge il saldo all'ingresso e, per ogni fermata su un arco, calcola il successore previsto dal predicato ricavato con il lift. Cinque fermate sugli archi, cinque concordanze: `branch-1` confermata tre volte, `branch-2` due. La fermata 5 mostra il saldo a 255, che è il valore che il watchpoint ha visto scrivere. L'esecuzione è un unico programma e le prove si collegano.

Alla fermata 10 l'hook ha letto 24 word da `list`. `_check_stride()` prende la word 1, la word 9 e la word 17, cioè gli offset 4, 36 e 68: 100, 255 e -40. Confronta ciascuna con il saldo che `classify` ha visto allo stesso indirizzo, le somma ottenendo 315 e confronta la somma con la riga `sum 315` stampata dal programma. Poi il processo esce con stato 0 e `breakpoint list` mostra conteggi di hit pari a 1, 3, 1 per i nomi e 2, 1, 1, 1 per i quattro archi. Tutte e otto le affermazioni finiscono `confirmed`, con 25 record dietro, 23 legati a una fermata e due all'esecuzione conclusa.

## L'esecuzione a -O2: zero fermate

Lo stesso sorgente a `-O2` è un programma diverso. `llvm-objdump -d` di `main` ha quattro istruzioni `bl`, tutte verso `printf`. Al posto delle chiamate ha `mov w8, #-0x1`, `mov w8, #0x1`, uno zero tramite `xzr` e `mov w8, #0x13b`, cioè 315. Il compilatore ha calcolato ogni risultato in fase di compilazione. `nm` elenca ancora `_bump`, `_classify` e `_sum_balances`, perché sono funzioni esterne e le copie out-of-line devono esistere perché altri oggetti possano chiamarle. Il dSYM ha voci `DW_TAG_subprogram` per tutte e quattro le funzioni e zero voci `DW_TAG_inlined_subroutine`, quindi nemmeno le informazioni di debug registrano l'inlining.

Il piano per questa build ha tre breakpoint per nome e nessun breakpoint sugli archi. `classify` a `-O2` è di sei istruzioni, `ldr`, `cmp`, `cset`, `cmp`, `csinv`, `ret`, senza alcun salto condizionale. Le affermazioni sugli archi del listato `-O0` non hanno un indirizzo in questo binario, e l'harness non le porta con sé. Un'affermazione su un arco appartiene alla build il cui listato contiene quell'arco.

L'esecuzione:

```text
(lldb) breakpoint set -n bump
Breakpoint 1: where = account-O2`bump at account.c:13:16, address = 0x0000000100000460
(lldb) run
sizeof 32 align 8
offsets 0 4 8 16 24
class 0 1 -1
sum 315
Process 48444 exited with status = 0 (0x00000000)
(lldb) watchpoint set variable a->balance
error: Command requires a process which is currently stopped.
(lldb) breakpoint list
1: name = 'bump', locations = 1, resolved = 1, hit count = 0
```

Ogni breakpoint è stato risolto. L'indirizzo esiste, il simbolo esiste, e lldb ci ha scritto un `BRK`. Il conteggio degli hit è zero perché nessun fetch di istruzione ha mai raggiunto l'indirizzo. I verdetti:

| Affermazione | Verdetto | Record |
|---|---|---|
| `calls` | refuted | dopo un'esecuzione completa con stato di uscita 0, fermate d'ingresso bump 0, classify 0, sum_balances 0 |
| `output` | confirmed | le quattro righe e lo stato di uscita 0 |
| `arg-registers` | not-observed | nessuna fermata l'ha verificata, conteggi di hit tutti a 0 |
| `field-offsets` | not-observed | nessuna fermata l'ha verificata |
| `store-once` | not-observed | nessuna fermata in bump, quindi il watchpoint non è mai stato impostato |
| `stride` | not-observed | nessuna fermata in sum_balances |

Sii preciso su che cosa dice la confutazione. L'affermazione era che `main` chiama le tre funzioni in questo programma. Per questa build e questa esecuzione non lo fa, e l'harness ha verificato che l'esecuzione si fosse conclusa, perché un conteggio di hit pari a zero prima dell'uscita significherebbe solo che l'esecuzione non aveva ancora raggiunto la chiamata. L'affermazione non diceva che le funzioni sono codice morto, e nemmeno l'esecuzione lo dice: sono esportate e un altro oggetto potrebbe chiamarle. Le altre quattro affermazioni non sono né confermate né confutate. La struct ha ancora `balance` all'offset 4 in questa build, e il DWARF di `-O2` lo dice, ma nessuna fermata in questa esecuzione ha letto la memoria per mostrarlo. `not-observed` mantiene questa distinzione, e la lezione 35 tiene aperta l'incognita finché un'esecuzione non la osserva.

## Core dump

Un core file è la memoria e i registri del processo scritti su disco, così il debugger può leggere un programma fermo dopo che il programma non c'è più. Il `core(5)` di Apple dice "A small number of signals which cause abnormal termination of a process also cause a record of the process's in-core state to be written to disk", in `/cores/core.pid`, "provided the terminated process had write permission in the directory, and the directory existed". Su questa macchina `sysctl` riporta `kern.coredump: 1` e `kern.corefile: /cores/core.%P`, `/cores` esiste con modalità `drwxrwxr-t root admin`, e l'`ulimit -c` della shell è 0. Nessun core del kernel viene scritto finché non alzi il limite con `ulimit -c unlimited`, o a livello di sistema con `launchctl limit core unlimited`.

lldb scrive un core su richiesta, senza un crash. Al breakpoint su `bump`:

```text
(lldb) process save-core --style stack account-O0-stack.core
Saving 49152 bytes of data for memory region at 0x16fdf4000

Modified-memory or stack-memory only corefile created.  This corefile may 
not show library/framework/app binaries on a different system, or when 
those binaries have been updated/modified. Copies are not included
in this corefile.  Use --style full to include all process memory.
```

Il file era di 53,248 byte. Per caricarlo serve il binario accanto:

```text
(lldb) target create "./account-O0" --core "account-O0-stack.core"
(lldb) bt
* thread #1, stop reason = ESR_EC_BRK_AARCH64 (fault address: 0x0)
  * frame #0: 0x00000001000004bc account-O0`bump(a=0x000000016fdfe008, by=5) at account.c:13:19
    frame #1: 0x0000000100000640 account-O0`main at account.c:40:5
    frame #2: 0x000000019a949d54 dyld`start + 7184
(lldb) frame variable *a
(account) *a = (kind = 's', balance = 250, code = 9, rate = 1.25, label = "")
(lldb) frame variable a->label
(const char *) a->label = 0x0000000100000719 ""
```

Il backtrace e i campi interi sono intatti, perché vivono sullo stack che il core ha salvato. `label` viene stampato come stringa vuota con il puntatore intatto. Il puntatore `0x100000719` è corretto; i byte a cui punta sono il letterale `"savings"` nel segmento `__TEXT` dell'eseguibile, e un core in stile stack non include quel segmento. Il puntatore è un'osservazione. La stringa non è disponibile, e lldb non se la inventa. `--style full` include tutta la memoria del processo, e un core completo di questo programma da 34 KB sulla macchina di ricerca era di 2.1 GB, perché il processo mappa la shared cache. Il motivo della fermata riporta `ESR_EC_BRK_AARCH64`: il core ha registrato l'eccezione `BRK` sollevata dal breakpoint.

Su Linux il kernel scrive il core secondo `/proc/sys/kernel/core_pattern`, un modello con `%p` per il PID, `%e` per il nome del comando, `%s` per il segnale e `%t` per l'ora, e una `|` iniziale invia il dump in pipe a un programma. Le distribuzioni con systemd usano quella pipe per `systemd-coredump`, e `coredumpctl list`, `info`, `dump` e `debug` recuperano ciò che ha memorizzato. `gdb prog core` e `lldb -c core prog` aprono entrambi il risultato.

## gdb e lldb a confronto

I due debugger fanno lo stesso lavoro con parole diverse. `COMMAND_MAP` nell'harness contiene 35 righe, stampate da `python3 code/main.py commands`. Quelle che usa questa lezione:

| Operazione | gdb | lldb | alias lldb |
|---|---|---|---|
| breakpoint su una funzione | `break bump` | `breakpoint set -n bump` | `b bump` |
| breakpoint su un indirizzo in un modulo | `break *0x1000004f0` | `breakpoint set -a 0x1000004f0 -s account-O0` | |
| eseguire comandi a ogni fermata | `define hook-stop` ... `end` | `target stop-hook add -o '...'` | |
| elencare i breakpoint con i conteggi di hit | `info breakpoints` | `breakpoint list` | `br l` |
| osservare le scritture su una variabile | `watch a->balance` | `watchpoint set variable a->balance` | `wa s v a->balance` |
| elencare i watchpoint | `info watchpoints` | `watchpoint list -v` | `wa l -v` |
| leggere un registro | `p $x0` | `register read x0` | |
| leggere la memoria come word | `x/8xw 0x16fdfe008` | `memory read -s4 -fx -c8 0x16fdfe008` | `x -s4 -fx -c8 0x16fdfe008` |
| mostrare gli argomenti | `info args` | `frame variable --no-locals` | |
| eseguire un'istruzione | `stepi` | `thread step-inst` | `si` |
| eseguire fino al ritorno della funzione | `finish` | `thread step-out` | `finish` |
| scrivere un core file | `gcore core` | `process save-core --style stack core` | |
| aprire un core file | `gdb account-O0 core` | `lldb -c core account-O0` | |

Il `p` di lldb è un alias di `dwim-print`, che stampa una variabile semplice passando per `frame variable` e ripiega su `expression` per tutto il resto. `v` è `frame variable`. In un harness preferisci `frame variable`: legge le location DWARF e non esegue mai codice nel processo sotto debug.

Versioni e licenze al 2026-10-14. lldb porta il numero di versione di LLVM, e l'ultima release su llvm.org è LLVM 23.1.3 del 2026-10-06, sotto Apache License 2.0 con le eccezioni LLVM. Homebrew lo distribuisce come formula separata `lldb`. I Command Line Tools su questa macchina includono `lldb-1703.0.236.21`, con la numerazione propria di Apple, con un Python 3.9.6 incorporato, e l'lldb di Apple è già firmato per fare debug. GDB 18.1 è uscito il 2026-09-25 sotto GPL-3.0-or-later. Le sue note di rilascio elencano modifiche per Windows, `.gdb_index`, `FPMR` di AArch64 e `gdb.Corefile` di Python, e nessuna voce per Darwin. GDB non ha supporto nativo per i processi Apple silicon fino alla 18.1: una serie di 15 patch "Initial AArch64-Darwin support" è stata pubblicata a ottobre 2025, e a febbraio 2026 un maintainer ha indicato la strada per integrarla, passando prima per la cessione del copyright e le patch di BFD. La formula Homebrew `gdb` ha bottle arm64 e compila con un finto `--target=x86_64-apple-darwin20`, e la pull request che li ha aggiunti dice "it is not possible to debug aarch64-darwin binaries via GDB". Qualsiasi debugger non Apple su macOS ha anche bisogno di un certificato autofirmato e dell'entitlement `com.apple.security.cs.debugger`, altrimenti `task_for_pid` fallisce con "(os/kern) failure (0x5)". Il posto di gdb in questo corso è Linux, dove Debian stable distribuisce gdb 16.3 per arm64, e dove vive `rr`.

## Tracing: che cosa il programma ha chiesto al kernel

Un debugger mostra lo stato del programma a una fermata. Un tracer mostra gli effetti del programma sul sistema senza fermarlo a lungo. Gli strumenti dipendono dal sistema operativo.

| Strumento | OS | Versione | Licenza | Che cosa registra |
|---|---|---|---|---|
| `strace` | Linux | 7.2, 2026-08-18 | LGPL-2.1-or-later | chiamate di sistema con argomenti e valori di ritorno |
| `ltrace` | Linux | 0.7.3 ultimo tarball, snapshot git in Debian | GPL-2.0 | chiamate a librerie dinamiche |
| `bpftrace` | Linux | v0.27.0, 2026-09-10 | Apache-2.0 | probe del kernel e utente tramite eBPF |
| `dtrace` e `dtruss` | macOS | `Sun D 1.19` in macOS 26.2 | CDDL, da OpenSolaris di Sun | probe D; `dtruss` stampa le chiamate di sistema |

`dtruss` dice nel suo manuale che "Since this uses DTrace, only users with root privileges can run this command". Il `dtrace(1)` di Apple aggiunge che "With default System Integrity Protection settings, D programs are not permitted to access kernel address values or kernel memory contents" e che le azioni distruttive non sono consentite con SIP. `sudo dtruss ./account-O0` su questa macchina non è stato eseguito in questa lezione, perché l'harness gira senza root, e la lezione lo registra come non verificato. Una traccia risponde a una domanda diversa da quella dell'harness: "questa esecuzione ha emesso una `write` per ogni riga di `printf`?" è una domanda da traccia, "`x1` conteneva 5 in `bump`?" è una domanda da debugger. Entrambe valgono per singola esecuzione.

## Registrazione e replay

`rr` registra un'esecuzione una volta e la riproduce in modo deterministico sotto gdb, con esecuzione all'indietro: imposti un watchpoint sul valore che ti interessa e `reverse-cont` va all'indietro fino alla scrittura. Il progetto si descrive così: "You record a failure once, then debug the recording, deterministically, as many times as you want". La release attuale è la 5.9.0 del 2025-02-13, sotto licenza MIT con un blocco BSD-2-Clause. Funziona solo su Linux. Ha bisogno dei contatori di prestazioni hardware per contare i salti, quindi gira su Intel Nehalem e successivi, su alcuni core AMD Zen e su "certain AArch64 microarchitectures (e.g. ARM Neoverse N1 or the Apple Silicon M-series)" sotto Linux. Dentro una macchina virtuale i contatori devono essere virtualizzati, e il wiki del progetto dice "No other virtualization on Mac does either", quindi Docker e Colima su questa macchina non possono eseguirlo. Pernosco è il servizio commerciale costruito sulle registrazioni di rr.

gdb ha un registratore software tutto suo. `record full` registra "a log of the process execution" con un limite predefinito di 200,000 istruzioni, e `record btrace` usa il branch tracing di Intel e "does not record data". Nessuno dei due è disponibile in lldb. Su questa macchina macOS la registrazione è la trascrizione salvata dall'harness: lo stesso piano sullo stesso binario produce le stesse fermate nello stesso ordine, e i test sulle fixture fissano quell'ordine.

## Che cosa dimostra un'esecuzione

Un'esecuzione dimostra un input su una build. Lo standard C definisce il comportamento indefinito come "behavior, upon use of a nonportable or erroneous program construct or of erroneous data, for which this document imposes no requirements", quindi un programma che fa overflow di un `int` con segno può legittimamente stampare risultati diversi a `-O0` e a `-O2`. La lezione 36 lo ha incontrato con le celle di overflow di `percent_change`. UBSan trasforma la domanda in una fermata: `-fsanitize=signed-integer-overflow -fsanitize-trap=undefined` fa sì che l'overflow "execute a trap instruction", che arriva in lldb come fermata con un motivo.

Il codice ottimizzato sposta anche ciò che vuoi osservare. Il manuale di GDB dice "the optimizer has rearranged your code; the debugger shows you what is really there" e che una variabile eliminata dall'ottimizzazione è una che "GDB never sees". GDB stampa un valore di questo tipo come `<optimized out>`, e il suo sorgente lo distingue da `<unavailable>`: optimized out "does not actually exist in the program", unavailable "exists in the program (at the machine level), but GDB has no means to get to it". lldb stampa `<variable not available>` quando il program counter è fuori da ogni intervallo della location list DWARF della variabile. Un watchpoint su una variabile locale che vive in un registro non scatta mai, perché un registro non è memoria. L'esecuzione `-O2` qui sopra mostra il caso estremo: l'intera funzione è stata ridotta via, e il silenzio di un watchpoint mai impostato non dimostra nulla.

L'harness quindi scrive tre tipi di record e mai un quarto. Una fermata che ha verificato l'affermazione e concorda è `confirmed`. Una fermata che l'ha verificata e non concorda è `refuted`. Un'affermazione che nessuna fermata poteva verificare è `not-observed`, con il motivo, e i conteggi di hit dei breakpoint fanno parte di quel motivo. Il registro della lezione 35 accetta i primi due come record `observed` con autorità `controlled-replay`, e tiene il terzo come incognita aperta.

## Fare il debug solo delle tue build su macOS

Su Apple silicon il linker firma per te. L'`ld(1)` di Apple dice di `-adhoc_codesign`: "The default for Apple Silicon binaries is to be ad-hoc codesigned." `codesign -dvvv account-O0` sulla fixture stampa:

```text
Format=Mach-O thin (arm64)
CodeDirectory v=20400 size=387 flags=0x20002(adhoc,linker-signed) hashes=9+0 location=embedded
Signature=adhoc
TeamIdentifier=not set
```

`0x20002` è `CS_ADHOC` (`0x2`) più `CS_LINKER_SIGNED` (`0x20000`), "Automatically signed by the linker" nell'header di code-signing di Apple. `codesign -d --entitlements -` non stampa nulla dopo il nome dell'eseguibile: il binario non ha entitlement. lldb lo ha avviato, ha raggiunto ogni breakpoint, ha impostato un watchpoint hardware e ha scritto un core, con `DevToolsSecurity -status` che riportava "Developer mode is currently disabled" e System Integrity Protection attiva.

Due entitlement controllano chi può fare il debug di che cosa, e stanno su lati opposti. `com.apple.security.cs.debugger` è per il debugger: "A Boolean value that indicates whether the app is a debugger and may attach to other processes or get task ports". Il `debugserver` di Apple ne porta la forma privata, e `codesign -d --entitlements -` sulla copia dei Command Line Tools elenca `com.apple.private.cs.debugger`, `com.apple.private.set-exception-port`, `com.apple.private.thread-set-state` e `com.apple.private.logging.diagnostic`. `com.apple.security.get-task-allow` è per il target. Xcode lo inserisce nelle build di debug, lo rimuove all'esportazione, e la notarizzazione rifiuta un binario che lo ha ancora. Gli ingegneri di Apple enunciano la regola del rifiuto: la porta di task viene negata quando il target ha il hardened runtime attivo e non ha `get-task-allow`. Una normale build con `clang` non è hardened e non attiva nessuna delle due condizioni. Se mai firmi una fixture con `codesign --options runtime`, rifirmala con `codesign -s - -f --entitlements get-task-allow.plist` prima di fare il debug.

Altri tre fatti chiudono la sezione. Primo, potresti vedere la finestra "Developer Tools Access needs to take control of another process for debugging to continue" la prima volta in una sessione di login; `sudo DevToolsSecurity -enable` elimina la password aggiuntiva per i membri dei gruppi `admin` o `_developer`. Secondo, non disattivi SIP per fare il debug del tuo codice. Apple dice "You don't need to disable SIP to run and debug apps from Xcode", e l'unico componente di SIP che tocca il debug è quello che `csrutil enable --without debug` allenta, per i processi altrui. Terzo, la sandbox Seatbelt di questa sessione blocca del tutto `task_for_pid`, e la fixture `sandbox-O0.lldb.txt` mostra il risultato. Un'esecuzione che non può partire è un fatto dell'ambiente, e l'harness lo riporta come tale.

Tutto ciò che c'è in questa lezione si applica a programmi che hai compilato tu. Gli stessi comandi farebbero attach a un altro processo solo se il suo proprietario lo avesse consentito, e niente qui insegna come cambiare questa situazione.

## Costruiscilo

Esegui la demo:

```bash
cd phases/13-tools-and-protocols/42-dynamic-analysis-of-your-own-program
python3 code/main.py
npx tsx code/main.ts
```

L'output è un unico report JSON sulle trascrizioni salvate. Per ogni build elenca i breakpoint con la loro risoluzione e i conteggi di hit, il numero di watchpoint hardware, ogni fermata con i suoi registri e argomenti, lo stato di uscita, l'output del programma, gli errori stampati da lldb, e le affermazioni con i loro verdetti e i record di prova dietro. Aggiunge il giro di andata e ritorno del core, i risultati dell'API Python, il fallimento nella sandbox e quali strumenti esterni mancano su questa macchina.

Forma attesa:

```json
{
  "program": "account.c",
  "variants": {
    "O0": {
      "binary": "account-O0",
      "breakpoints": {"1": {"spec": "name=bump", "address": "0x1000004bc", "resolved": true, "hits": 1}, "...": "..."},
      "hardwareWatchpoints": 4,
      "watchpoints": {"1": {"address": "0x16fdfe00c", "size": 4, "type": "m", "hits": [[250, 255]], "hitCount": 1}},
      "stops": [{"index": 0, "pc": "0x1000004bc", "function": "bump", "kind": "entry", "registers": {"x0": "0x16fdfe008", "x1": "0x5"}, "...": "..."}],
      "exitStatus": 0,
      "claims": [{"id": "arg-registers", "verdict": "confirmed", "confirmed": 5, "refuted": 0, "not-observed": 0, "...": "..."}],
      "evidence": [{"claim": "arg-registers", "verdict": "confirmed", "stop": 0, "observation": "bump: x0 = 0x16fdfe008 and a = 0x000000016fdfe008, x1 = 0x5 and by = 5"}]
    },
    "O2": {"stops": [], "claims": [{"id": "calls", "verdict": "refuted", "...": "..."}], "...": "..."}
  },
  "core": {"savedAt": {"function": "bump", "pc": "0x1000004bc"}, "labelString": "", "...": "..."},
  "types": {"python": "3.9.6", "size": 32, "...": "..."},
  "sandbox": {"stops": 0, "errors": ["process exited with status -1 (attach failed ((os/kern) invalid address))"]},
  "absentTools": ["bpftrace", "gdb", "llvm-objdump", "ltrace", "rr", "strace"]
}
```

Leggi `code/main.py` in questo ordine:

1. `Listing` fa il parsing del testo di `llvm-objdump -d` in funzioni e istruzioni, e `Function.conditional_branches()` trova i salti con le loro destinazioni e i fall-through.
2. `struct_layout()` legge le voci di struttura e dei membri dal testo di `llvm-dwarfdump`.
3. `lift_condition()` trasforma un salto condizionale in un predicato, il passo della lezione 34 per `tbz`, `cbz` e le forme compare-and-branch.
4. `Plan.commands()` scrive il file di comandi lldb a partire dal listato, e `Plan.lldb_command()` è l'invocazione batch.
5. `parse_transcript()` percorre l'output in ordine e costruisce i record `Stop` con registri, memoria, variabili e valori dei watchpoint, più la tabella dei breakpoint e lo stato di uscita.
6. `claims_for()` enuncia le otto affermazioni, e `evaluate()` le valuta fermata per fermata con le funzioni `_check_*`.
7. `rollup()` riduce i record a un verdetto per affermazione, con refuted che ha la precedenza su confirmed.
8. `capture()` e `capture_extras()` hanno prodotto le fixture, e `live()` ripete l'intero ciclo su una build nuova quando `clang` e `lldb` possono girare.

Esistono altri quattro comandi. `python3 code/main.py plan O0` stampa il file di comandi per una build. `python3 code/main.py commands` stampa la tabella gdb e lldb. `python3 code/main.py tools` riporta quali strumenti esterni sono nel `PATH`. `python3 code/main.py live O0` compila `account.c` in una directory temporanea, pianifica dal listato appena prodotto, esegue lldb e valuta le affermazioni rispetto a quell'esecuzione. Dentro una sandbox riporta che lldb non è riuscito ad avviare il processo, con l'errore, ed esce con 1.

## Usalo

Usa l'harness su un tuo programma in questo ordine.

1. Compilalo con `-g` e con il livello di ottimizzazione che distribuirai. Tieni insieme il binario, il suo dSYM o il suo DWARF e il testo di `llvm-objdump -d`.
2. Scrivi le affermazioni prima di eseguire. Ognuna nomina una funzione, un registro o un indirizzo o un offset, un valore o un arco atteso, e la lezione o il documento da cui proviene. Un'affermazione scritta dopo aver visto la fermata descrive la fermata e non verifica nulla.
3. Genera il piano dal listato e leggilo. Ogni indirizzo deve ricondursi a una riga del listato. Se un breakpoint non ha una riga del genere, toglilo.
4. Esegui una volta in modalità batch e conserva la trascrizione con la riga di comando e la versione del debugger nell'intestazione. La trascrizione è la prova. I verdetti derivano da essa, e chiunque può ricavarli di nuovo.
5. Valuta. Leggi ogni record `not-observed` e il suo motivo prima di leggere le conferme. I motivi ti dicono quali affermazioni hanno bisogno di un altro input, di un'altra build o di un altro breakpoint.
6. Esegui la build ottimizzata con le stesse affermazioni. Aspettati breakpoint risolti con zero hit dove il compilatore ha fatto inlining, e lascia aperte quelle affermazioni.
7. Inserisci i record confermati e confutati nel registro della lezione 35 come `observed`, autorità `controlled-replay`, un record per fermata. Lascia quelli non osservati come incognite, con i conteggi di hit dei breakpoint allegati.

## Laboratorio interattivo

### Lab A: leggi una fermata a mano

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/42-dynamic-analysis-of-your-own-program/code
python3 -q
```

Esegui:

```python
from main import *
t = load_transcript("session-O0.lldb.txt")
s = t.stops[0]
hex(s.pc), s.function, s.reason, s.registers
[hex(w) for w in s.memory[:8]]
s.struct_pointer().fields
```

Prima della seconda riga, annota quale word ti aspetti che contenga 250 e quali due word contengano 1.25. Poi esegui `struct.unpack("<d", struct.pack("<II", s.memory[4], s.memory[5]))` e confronta. Poi guarda `t.stops[1].watch_hit` e `t.stops[1].pc`, e trova quell'indirizzo in `account-O0.objdump.txt`: è l'istruzione dopo la store.

### Lab B: il salto e il suo successore

```python
plan = make_plan("O0")
plan.branches()
classify = plan.listing.function("classify")
[lift_condition(classify, b, "a->balance")[0] for b in plan.branches()]
[(hex(s.pc), s.struct_pointer().field_int("balance")) for s in t.stops_in("classify")]
```

Abbina ogni fermata su un arco alla sua fermata d'ingresso e decidi, prima di guardare le prove, quale successore prevede il predicato. Poi esegui `[e.to_dict() for e in evaluate(plan, t, struct_layout(open("fixtures/account-O0.dwarfdump.txt").read(), "account")) if e.claim.startswith("branch")]` e confronta.

### Lab C: l'esecuzione che non si è mai fermata

```python
o2 = load_transcript("session-O2.lldb.txt")
len(o2.stops), o2.exit_status, o2.hits()
o2.errors[:3]
make_plan("O2").branches()
rollup(evaluate(make_plan("O2"), o2, struct_layout(open("fixtures/account-O2.dwarfdump.txt").read(), "account")))
```

Spiega con parole tue ogni `not-observed`, poi apri `account-O2.objdump.txt` e trova in `main` le quattro costanti che hanno sostituito le chiamate. Poi conta i `DW_TAG_inlined_subroutine` in `account-O2.dwarfdump.txt` con `count_tags()`.

### Lab D: rompi le prove

```python
text = open("fixtures/session-O0.lldb.txt").read().replace("x1 = 0x0000000000000005", "x1 = 0x0000000000000006", 1)
broken = parse_transcript(text)
[e.to_dict() for e in evaluate(plan, broken, struct_layout(open("fixtures/account-O0.dwarfdump.txt").read(), "account")) if e.claim == "arg-registers"][:2]
```

Un solo registro modificato trasforma il primo record `arg-registers` in `refuted`, e con esso il rollup, mentre gli altri quattro ingressi restano `confirmed`. Poi cancella la riga `old value: 250` prima della fermata sul watchpoint e guarda `store-once` scendere a `not-observed`. Un valutatore che non si può far fallire non sta valutando.

Se lldb riesce ad avviare un processo nella tua shell, concludi con `python3 main.py live O0` e `python3 main.py live O2`. Gli indirizzi dello stack saranno diversi da quelli delle fixture. I verdetti non dovrebbero esserlo.

## Laboratorio pratico

Estendi l'harness con un'affermazione sul ciclo in `sum_balances`.

Requisiti:

- Trova il back edge del ciclo di `sum_balances` nel listato `-O0` con `conditional_branches()` e aggiungi un breakpoint sull'intestazione del ciclo.
- Aggiungi un'affermazione secondo cui l'intestazione viene eseguita `count + 1` volte per `count` = 3, cioè il back edge della lezione 33 più il test di uscita.
- Estendi lo stop hook o il piano in modo che l'hook legga lo slot sullo stack del contatore del ciclo a ogni fermata sull'intestazione, e scrivi un `_check_loop()` che registri la sequenza dei valori del contatore.
- Cattura di nuovo la trascrizione con `python3 main.py capture O0` su una macchina dove lldb può avviare processi, e riesegui la suite. Il test sul piano fallirà finché il file di comandi committato non corrisponde al nuovo piano, ed è proprio lo scopo di quel test.
- Aggiungi un test che modifica un valore del contatore nella trascrizione e verifica che l'affermazione diventi `refuted`.

Il successo significa che il report mostra le fermate sull'intestazione in ordine con i valori del contatore, e che l'esecuzione `-O2` tiene la nuova affermazione `not-observed` con il motivo che il ciclo è stato vettorizzato o eliminato in compilazione.

## Artefatto della lezione

Questa lezione include `outputs/skill-dynamic-analysis-of-your-own-program.md`. Usalo per trasformare un programma che hai compilato, il suo listato e un elenco di affermazioni statiche in una trascrizione del debugger salvata e in un verdetto per affermazione, con la fermata che ha prodotto ogni verdetto e il motivo per ogni affermazione rimasta non osservata. Si applica a Claude, Cursor, Codex, OpenClaw, Hermes o a qualsiasi agent che legga SKILL.md.

## Verificalo

Esegui la demo e la suite deterministica:

```bash
cd phases/13-tools-and-protocols/42-dynamic-analysis-of-your-own-program
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

La suite gira senza lldb. Legge le trascrizioni catturate una volta in `code/fixtures/`. La verifica deve dimostrare che:

- il parser del listato trova le quattro funzioni con i loro intervalli e i due salti condizionali di `classify` a `-O0` con destinazione e fall-through
- il lift di `tbz w8, #0x1f` è `a->balance >= 0` e il lift di `subs` più `b.le` è `a->balance <= 200`
- `main` a `-O0` chiama `bump`, `classify` tre volte e `sum_balances`, e `main` a `-O2` chiama solo `printf`
- i mnemonici `j<cc>` di x86-64 sono condizionali e `jmp` e `callq` no
- il dump DWARF produce una struct di 32 byte con membri a 0, 4, 8, 16 e 24
- il DWARF di `-O2` ha quattro subprogram e zero voci inlined-subroutine, e `nm` elenca ancora le tre funzioni
- il piano è uguale al file di comandi committato per entrambe le build, e l'intestazione della trascrizione registra il comando lldb che l'ha eseguito
- la trascrizione `-O0` ha undici fermate nelle funzioni attese, stato di uscita 0 e le quattro righe di output
- l'output dell'hook è attaccato alla fermata che lo segue, con `x1` = 5, la memoria che parte da `x0` e la stringa della label
- la tabella dei breakpoint riporta la risoluzione e i conteggi di hit 1, 3, 1, 2, 1, 1, 1
- il watchpoint è di 4 byte, di tipo modify, a `x0 + 4`, raggiunto una volta con old value 250 e new value 255, e vengono riportati quattro slot hardware
- la trascrizione `-O2` ha zero fermate, tre breakpoint risolti con zero hit, nessun watchpoint e un errore per ogni `continue` inutilizzato
- l'avvio in sandbox fallisce prima di qualunque fermata con l'errore di attach
- il giro di andata e ritorno del core mantiene il backtrace e `balance` = 250 e perde la stringa dietro `label`
- l'API Python legge i cinque campi, la dimensione 32 e gli intervalli delle funzioni senza un processo
- una trascrizione x86-64 scritta a mano viene letta con `rdi`, `rsi` e `rip`
- ogni affermazione è confermata a `-O0` con 5, 11, 3, 2, 1, 1, 1, 1 record
- le prove sui salti nominano il valore, la condizione e l'arco
- le prove sugli offset dei campi decodificano le word attraverso il layout DWARF
- le prove sulla store e sullo stride riportano il valore vecchio e quello nuovo e i saldi delle tre righe
- l'esecuzione `-O2` confuta gli archi di chiamata e lascia le altre affermazioni not-observed
- un valore di registro modificato è refuted, un hit del watchpoint cancellato è not-observed, e refuted vince nel rollup
- la mappa dei comandi ha le forme gdb e lldb per ogni riga, e la tabella hardware nomina quattro registri di debug x86
- la demo elenca gli strumenti mancanti invece di fallire, e la modalità live riporta per nome lo strumento mancante
- i dati della figura vengono da entrambe le sessioni e il modulo del sito incorpora gli stessi dati

## Modalità di guasto in produzione

| Guasto | Che cosa dice il report debole | Che cosa deve dimostrare l'harness |
|---|---|---|
| Breakpoint risolto con zero hit | "la funzione viene eseguita" oppure "la funzione è morta" | un'esecuzione completa con stato di uscita, conteggi di hit e il verdetto `refuted` solo per l'arco di chiamata |
| Registro letto alla fermata sbagliata | "`x1` = 5 dentro `classify`" | confrontare solo gli argomenti dichiarati alla fermata d'ingresso |
| Struct letta senza offset | una colonna di word esadecimali | ogni word mappata su un `DW_AT_data_member_location` e confrontata con `frame variable` |
| Salto valutato dal mnemonico | "`tbz` significa preso quando è negativo" | il predicato ricavato dalla codifica e la fermata sul successore |
| Watchpoint su una variabile locale in un registro | "non è avvenuta nessuna scrittura" | il watchpoint è stato impostato su un indirizzo ed è stato raggiunto, oppure il record è `not-observed` |
| Breakpoint con auto-continue | una trascrizione pulita senza fermate | breakpoint semplici, uno stop hook e un budget di continue |
| Breakpoint per indirizzo senza modulo | `unresolved, hit count = 0` | `-s MODULE` perché l'indirizzo del listato si risolva in un indirizzo di caricamento |
| Il primo errore di comando termina il batch | nessun `breakpoint list` alla fine | `interpreter.stop-command-source-on-error false` |
| Core in stile stack letto come memoria completa | `label = ""` riportato come valore del programma | lo stile del core, il puntatore e il segmento in cui punta |
| Shell in sandbox | "lldb è rotto" | `attach failed ((os/kern) invalid address)` registrato come fatto dell'ambiente |
| Target hardened senza `get-task-allow` | "macOS vieta il debug" | le due condizioni della regola di Apple, e una nuova firma del tuo binario |
| Trascrizione scartata dopo la valutazione | verdetti senza fonte | il file della trascrizione, la sua riga di comando e la versione del debugger |

## Regola operativa

Pianifica le fermate dal listato, esegui una volta in modalità batch, conserva la trascrizione e valuta ogni affermazione statica a ogni fermata che può verificarla. Scrivi confermato o confutato solo a partire da una fermata, scrivi non osservato con i conteggi di hit e il motivo, e non lasciare mai che un breakpoint risolto prenda il posto di un'esecuzione. Fai il debug solo delle build che hai prodotto tu.

## Letture consigliate

- [Tutorial di LLDB: grammatica dei comandi, breakpoint, watchpoint, stop hook](https://lldb.llvm.org/use/tutorial.html)
- [Pagina di manuale lldb(1): --batch, --one-line, --source, --core](https://lldb.llvm.org/man/lldb.html)
- [Mappa dei comandi da GDB a LLDB](https://lldb.llvm.org/use/map.html)
- [Riferimento Python di LLDB: SBTarget, SBFrame, SBValue e l'interprete incorporato](https://lldb.llvm.org/use/python-reference.html)
- [Avvertenze di LLDB: la build di Python a cui lldb si collega](https://lldb.llvm.org/resources/caveats.html)
- [Release di LLVM 23.1.3](https://github.com/llvm/llvm-project/releases/tag/llvmorg-23.1.3)
- [Annuncio della release di GDB 18.1, 2026-09-25](https://sourceware.org/pipermail/gdb-announce/2026/000150.html)
- [Manuale di GDB: Process Record and Replay](https://sourceware.org/gdb/current/onlinedocs/gdb.html/Process-Record-and-Replay.html)
- [Manuale di GDB: Debugging Optimized Code](https://sourceware.org/gdb/current/onlinedocs/gdb.html/Optimized-Code.html)
- [Wiki di GDB: Permissions on Darwin, firma del codice di un debugger](https://sourceware.org/gdb/wiki/PermissionsDarwin)
- [gdb-patches: serie Initial AArch64-Darwin support, ottobre 2025](https://sourceware.org/pipermail/gdb-patches/2025-October/222196.html)
- [Pull request della formula Homebrew gdb che aggiunge le bottle arm64](https://github.com/Homebrew/homebrew-core/pull/209753)
- [ptrace(2), pagina di manuale Linux](https://man7.org/linux/man-pages/man2/ptrace.2.html)
- [debugserver di lldb, MachTask.mm: task_for_pid e task_set_exception_ports](https://github.com/llvm/llvm-project/blob/main/lldb/tools/debugserver/source/MacOSX/MachTask.mm)
- [Intel SDM Volume 2: INT n, INTO, INT3, INT1](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
- [Intel SDM Volume 3: registri di debug da DR0 a DR7 (Debug, Branch Profile, TSC, and Resource Monitoring Features)](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
- [Arm A64 ISA: BRK, Breakpoint instruction](https://developer.arm.com/documentation/ddi0602/latest/Base-Instructions/BRK--Breakpoint-instruction-)
- [Arm A64 ISA: TBZ, Test bit and branch if zero](https://developer.arm.com/documentation/ddi0602/latest/Base-Instructions/TBZ--Test-bit-and-branch-if-zero-)
- [Arm Architecture Reference Manual, D2.9 Watchpoint exceptions](https://developer.arm.com/documentation/ddi0487/latest/)
- [Apple ld(1): -adhoc_codesign](https://keith.github.io/xcode-man-pages/ld.1.html)
- [Apple ld64 LinkEdit.hpp: CS_LINKER_SIGNED](https://github.com/apple-oss-distributions/ld64/blob/59a99ab60399c5e6c49e6945a9e1049c42b71135/src/ld/LinkEdit.hpp)
- [Apple: Debugging Tool Entitlement, com.apple.security.cs.debugger](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.security.cs.debugger)
- [Apple: Hardened Runtime](https://developer.apple.com/documentation/security/hardened-runtime)
- [Apple: Resolving common notarization issues, l'entitlement get-task-allow](https://developer.apple.com/documentation/security/resolving-common-notarization-issues)
- [Apple: Disabling and Enabling System Integrity Protection](https://developer.apple.com/documentation/security/disabling-and-enabling-system-integrity-protection)
- [Apple Developer Forums: debugserver potrebbe non ottenere la porta di task di un processo hardened](https://developer.apple.com/forums/thread/127544)
- [Apple DevToolsSecurity(8)](https://keith.github.io/xcode-man-pages/DevToolsSecurity.8.html)
- [Apple core(5)](https://keith.github.io/xcode-man-pages/core.5.html)
- [Apple Technical Note TN2124: Mac OS X Debugging Magic, core dump](https://developer.apple.com/library/archive/technotes/tn2124/_index.html)
- [Testo di aiuto di `process save-core` in lldb](https://github.com/llvm/llvm-project/pull/143126)
- [core(5), pagina di manuale Linux](https://man7.org/linux/man-pages/man5/core.5.html)
- [coredumpctl(1)](https://man7.org/linux/man-pages/man1/coredumpctl.1.html)
- [Apple dtrace(1)](https://keith.github.io/xcode-man-pages/dtrace.1.html)
- [Apple dtruss(1m)](https://keith.github.io/xcode-man-pages/dtruss.1m.html)
- [Release di strace](https://github.com/strace/strace/releases)
- [ltrace](https://ltrace.org/)
- [CHANGELOG di bpftrace](https://github.com/bpftrace/bpftrace/blob/master/CHANGELOG.md)
- [Progetto rr](https://rr-project.org/)
- [Release di rr 5.9.0](https://github.com/rr-debugger/rr/releases/tag/5.9.0)
- [Wiki di rr: Building And Installing, requisiti hardware e di VM](https://github.com/rr-debugger/rr/wiki/Building-And-Installing)
- [Clang UndefinedBehaviorSanitizer](https://clang.llvm.org/docs/UndefinedBehaviorSanitizer.html)
- [Bozza di lavoro ISO/IEC 9899:2024 N3220, clausola 3.5 undefined behavior](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n3220.pdf)
- [DWARF Debugging Information Format Version 5](https://dwarfstd.org/doc/DWARF5.pdf)
- [Procedure Call Standard for the Arm 64-bit Architecture (AAPCS64)](https://github.com/ARM-software/abi-aa/blob/main/aapcs64/aapcs64.rst)
- [System V Application Binary Interface, AMD64 Architecture Processor Supplement](https://gitlab.com/x86-psABIs/x86-64-ABI)
