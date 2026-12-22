# Oltre il codice nativo: bytecode Python, JVM, .NET e WebAssembly

> Un file bytecode è un programma più gli appunti del compilatore su di esso, e questa lezione costruisce i lettori che mostrano quali appunti conserva ogni contenitore.

**Type:** Build
**Languages:** Python, TypeScript, Java, C#, WebAssembly text
**Prerequisites:** Phase 13 · 32 (ELF from scratch), 33 (disassembly and control flow)
**Time:** ~150 minutes

## Obiettivi di apprendimento

- Leggere l'header `.pyc` di 16 byte della PEP 552 e fare l'unmarshal del code object senza il modulo `marshal`, per file scritti da quattro versioni dell'interprete.
- Fare il parsing di un file class JVM dal capitolo 4 della JVMS: constant pool, campi, metodi, l'attributo `Code` e le tabelle che `javac -g` aggiunge.
- Disassemblare gli opcode JVM in `Ledger.class` e verificare l'elenco con `javap -c` su quattro build dello stesso sorgente.
- Leggere un modulo WebAssembly sezione per sezione, decodificare ogni corpo di funzione e verificare il risultato con `wasm-objdump -d`.
- Percorrere i metadati ECMA-335 di un assembly .NET, dalla data directory PE alle righe `MethodDef` e al CIL di ogni metodo, controllando con la libreria di lettura che usa ILSpy.
- Misurare, per una funzione in cinque contenitori, quali nomi, tipi e strutture di controllo ogni formato conserva e quali perde.

## Il problema

Hai costruito `ledger.py` e hai trovato `ledger.cpython-314.pyc` in `__pycache__`. Hai chiesto a un agent cosa contiene il file. L'agent ha eseguito un decompilatore. Lo strumento ha stampato `Unsupported opcode` e una riga che diceva `# WARNING: Decompyle incomplete`. L'agent ha concluso che il file fosse offuscato.

Il file non era offuscato. I suoi primi due byte sono `2b 0e`, la parola little-endian 3627. È il numero che scrive CPython 3.14, e le tabelle degli opcode del decompilatore si fermano alla 3.13. Lo strumento era obsoleto. L'agent non ha letto l'header, quindi non ha saputo distinguere i due casi.

La lezione 33 ha mostrato cosa perde il codice nativo: i nomi dei parametri, i tipi e lo `switch` diventato jump table. I contenitori di bytecode perdono meno, e ciascuno perde qualcosa di diverso. Un pyc conserva ogni nome di variabile e nessun tipo. Un file class conserva i tipi e conserva i nomi locali solo se lo chiedi. Un modulo Wasm conserva la struttura di controllo e scarta i nomi, a meno che una custom section non li porti. Un assembly .NET conserva i nomi dei parametri in una tabella e lascia i nomi locali a un file separato. Non puoi giudicare l'output di un decompilatore su nessuno di questi finché non sai quali appunti il contenitore aveva fin dall'inizio.

Questa lezione costruisce quattro lettori nella libreria standard di Python. Ognuno legge il contenitore dal primo byte, elenca una funzione e viene controllato con lo strumento nativo del formato su fixture che hai costruito tu. L'ultima sezione mette `grade` di `ledger` fianco a fianco in tutti e cinque i contenitori.

```figure
re-43-five-containers
```

## L'header del pyc è fatto di quattro parole

La PEP 552 definisce l'header come quattro parole a 32 bit. La prima è il magic number. La seconda è un campo di bit. Il bit 0 impostato significa che il file è basato su hash. Il bit 1 impostato significa `check_source`: l'interprete calcola l'hash del sorgente all'import e lo confronta. Con il bit 0 a zero, la terza e la quarta parola sono l'mtime e la dimensione del sorgente. Con il bit 0 impostato, contengono un SipHash a 64 bit del sorgente.

Il magic number sta in `Include/internal/pycore_magic_number.h`. Dalla 3.11 la regola è che Python 3.n parte da 2900 + 50n, e ogni modifica del bytecode dentro un ciclo di rilascio ne aggiunge uno. Il token memorizzato è il numero a 16 bit seguito da `\r\n`, quindi un pyc aperto in modalità testo ottiene un magic sbagliato. I valori finali sono 3495 per la 3.11, 3531 per la 3.12, 3571 per la 3.13, 3627 per la 3.14 e 3666 per la 3.15. Python 3.15.0 è stato rilasciato il 2026-10-09 e non è installato sulla macchina che ha costruito queste fixture, quindi il suo numero viene dal file header e non da un file presente qui.

Le fixture contengono due file pyc per interprete. `compile_pyc.py` li ha scritti con `py_compile.compile(..., dfile="ledger.py")`, in modo che il nome di file memorizzato sia `ledger.py` e non il percorso della macchina di build. I primi 16 byte dei file 3.14:

```text
checked-hash   2b 0e 0d 0a  03 00 00 00  c7 16 c7 fc c5 1d 81 01
timestamp      2b 0e 0d 0a  00 00 00 00  8d 60 cf 6a  f1 01 00 00
```

Leggi l'header timestamp parola per parola. `03 00 00 00` o `00 00 00 00` è la parola dei flag. `8d 60 cf 6a` è 0x6acf608d = 1791975565, l'mtime di `ledger.py` quando il file è stato costruito. `f1 01 00 00` è 497, la dimensione del sorgente. Il file checked-hash porta invece i flag 3 e otto byte di hash. I quattro interpreti concordano su tutto nell'header tranne la parola magic:

| Interpreter | Magic bytes | Word | File bytes | `grade.co_code` bytes | `grade` instructions |
|---|---|---|---|---|---|
| 3.11.14 | `a7 0d 0d 0a` | 3495 | 1054 | 80 | 31 |
| 3.12.12 | `cb 0d 0d 0a` | 3531 | 937 | 62 | 26 |
| 3.13.12 | `f3 0d 0d 0a` | 3571 | 943 | 70 | 26 |
| 3.14.6 | `2b 0e 0d 0a` | 3627 | 965 | 96 | 35 |

`read_pyc_header()` in `code/main.py` restituisce questi campi e ricava la versione dalla parola. `importlib.util.MAGIC_NUMBER` fornisce gli stessi quattro byte per l'interprete in esecuzione. `python3 code/main.py compare` compila il sorgente con ogni `python3.11`–`python3.15` trovato in `PATH`. Per ciascuno stampa l'header che vede il nostro lettore accanto ai fatti che quell'interprete riporta su se stesso.

## Marshal scrive il code object campo per campo

Il byte 16 di ogni fixture è `e3`. Cioè `0x80 | ord('c')`: il codice di tipo marshal per un code object con `FLAG_REF` impostato, che dice al lettore di ricordare l'oggetto per i successivi riferimenti `r`. La documentazione di marshal dice che il formato non è documentato di proposito e che i code object non sono compatibili tra le versioni. Entrambe le affermazioni sono vere, e il formato è comunque abbastanza piccolo da poterlo leggere. `Python/marshal.c` elenca i codici di tipo: `N` None, `i` un intero a 32 bit, `s` bytes, `z` e `Z` stringhe ASCII brevi, `(` e `)` tuple, `c` un code object, `r` un riferimento all'indietro. I contenitori riservano il loro slot di riferimento prima dei figli, quindi il lettore fa lo stesso.

`w_complex_object()` scrive un code object in un ordine fisso. Per la 3.11–3.15 è `argcount`, `posonlyargcount`, `kwonlyargcount`, `stacksize`, `flags` come interi a 32 bit, poi `code`, `consts`, `names`, `localsplusnames`, `localspluskinds`, `filename`, `name`, `qualname` come oggetti, poi `firstlineno`, poi `linetable` ed `exceptiontable`. Decodifica a mano il code object del modulo del file 3.14 a partire dal byte 17:

```text
00 00 00 00   argcount 0
00 00 00 00   posonlyargcount 0
00 00 00 00   kwonlyargcount 0
01 00 00 00   stacksize 1
00 00 00 00   flags 0
f3 22 00 00 00   type 's' with FLAG_REF, 34 bytes of co_code follow
80 00  52 06  74 00  52 01  17 00  74 01 ...
```

I byte di codice sono due per istruzione: `80 00` è `RESUME 0`, `52 06` è `LOAD_CONST 6`, `74 00` è `STORE_NAME 0` e `17 00` è `MAKE_FUNCTION`. L'elenco della 3.14 nelle fixture stampa le stesse cinque istruzioni a livello di modulo. Dopo `code` vengono le costanti, che contengono i quattro code object annidati, e dopo di esse `names`: `('LABELS', 'percent_change', 'grade', 'total', 'grade_label')`.

`Unmarshaller` in `code/main.py` legge questo layout e quello più vecchio usato da 3.9 e 3.10, dove `nlocals`, `varnames`, `freevars` e `cellvars` erano campi separati. Costruisce un `CodeObject` con gli stessi nomi di attributo dell'oggetto reale. `varnames` filtra `localsplusnames` con il bit `CO_FAST_LOCAL` di `localspluskinds`. Per `grade` in ciascuno dei quattro file restituisce `('score', 'bucket')`, `firstlineno` 10 e una `linetable` non vuota. Il test `test_unmarshaller_agrees_with_the_running_interpreter` confronta ogni campo con `marshal.loads()` sul file scritto dall'interprete in esecuzione. Gli altri tre file sono leggibili dal nostro codice e illeggibili da `marshal` con questo interprete.

## Quattro interpreti, quattro bytecode per grade

La documentazione di dis porta un avviso su ogni versione: il bytecode è un dettaglio implementativo di CPython e non c'è alcuna garanzia che resti lo stesso. Le fixture mostrano cosa significa per undici righe di Python. `python3.1N -m dis ledger.py` è stato catturato per ogni interprete.

Nella 3.11 `grade` inizia così:

```text
 11           2 LOAD_FAST                0 (score)
              4 LOAD_CONST               1 (10)
              6 BINARY_OP                2 (//)
             10 STORE_FAST               1 (bucket)
 12          12 LOAD_FAST                1 (bucket)
             14 LOAD_CONST               2 (9)
             16 COMPARE_OP               5 (>=)
             22 POP_JUMP_FORWARD_IF_FALSE     2 (to 28)
```

`BINARY_OP` sta all'offset 6 e l'istruzione successiva al 10. I due byte nel mezzo sono una voce di inline cache della PEP 659, lo specializing adaptive interpreter. `COMPARE_OP` al 16 è seguito dal 22, quindi possiede due voci di cache. Le cache sono nascoste a meno che tu non passi `show_caches=True`. La 3.12 sostituisce `LOAD_CONST` più `RETURN_VALUE` con `RETURN_CONST`, rinomina il salto in `POP_JUMP_IF_FALSE` e riduce `grade` da 80 a 62 byte. La 3.13 stampa le etichette `L1`–`L4` invece degli offset e dà alla CLI `-C` per le cache e `-O` per gli offset. La 3.14 rimuove di nuovo `RETURN_CONST`, aggiunge `LOAD_SMALL_INT` e `LOAD_FAST_BORROW` e inserisce `NOT_TAKEN` dopo ogni salto condizionale:

```text
 12         20       LOAD_FAST_BORROW         1 (bucket)
            22       LOAD_SMALL_INT           9
            24       COMPARE_OP             188 (bool(>=))
            26       CACHE                    0 (counter: 0)
            28       POP_JUMP_IF_FALSE        3 (to L1)
            30       CACHE                    0 (counter: 0)
            32       NOT_TAKEN
```

L'elenco `-C -O` mostra 13 voci `CACHE` dentro `grade`: cinque dopo `BINARY_OP`, una dopo ogni `COMPARE_OP`, una dopo ogni `POP_JUMP_IF_FALSE`. La fixture adaptive mostra a cosa servono le cache. Dopo 200 chiamate, `dis.dis(grade, adaptive=True)` stampa `RESUME_CHECK` e `COMPARE_OP_INT` dove l'elenco semplice aveva `RESUME` e `COMPARE_OP`, e `total` mostra `FOR_ITER_LIST`, `BINARY_OP_ADD_INT` e `JUMP_BACKWARD_NO_JIT`. Le forme specializzate vivono negli stessi byte di `co_code`. Un pyc non le contiene mai, perché la specializzazione avviene in memoria.

Per questo i decompilatori hanno limiti di versione. uncompyle6 3.9.3 dichiara di accettare bytecode da Python 1.0 a 3.8. decompyle3 3.9.3 legge 3.7 e 3.8. xdis 6.3.0, il disassemblatore cross-version alla base di entrambi, legge fino alla 3.13. pycdc ha tabelle di opcode fino a `python_3_13.cpp` nel suo file di build e, davanti a un opcode sconosciuto, stampa `Unsupported opcode` e marca l'output come incompleto. PyLingual dichiara di coprire ogni versione rilasciata dalla 3.6 e usa interpreti dalla 3.8 alla 3.15 per ricompilare e controllare il proprio output. Per un file 3.14, i primi tre rifiutano o falliscono e solo gli ultimi due si applicano. Leggi la parola magic prima di scegliere uno strumento.

## Il file class conserva un dizionario di sé

La JVMS Java SE 25, sezione 4.1, dà il layout come un'unica struttura: `magic`, `minor_version`, `major_version`, `constant_pool_count`, il constant pool, `access_flags`, `this_class`, `super_class`, interfacce, campi, metodi, attributi. Il magic è `0xCAFEBABE`. Una macchina virtuale Java SE 25 accetta versioni major da 45 a 69, e un minor di 65535 segna un file con funzionalità in preview. I primi dieci byte di `Ledger-g.class` sono `ca fe ba be 00 00 00 41 00 5e`: major 65 è Java 21, e `0x5e` = 94 è il conteggio del constant pool. `Ledger-jdk25.class`, costruito da javac 25.0.2 dallo stesso sorgente, inizia con `ca fe ba be 00 00 00 45`: major 69.

Il constant pool è dove il file class conserva il proprio dizionario. La voce `#13` nella build `-g` è un `Methodref` che punta alla classe `#8` e al name-and-type `#14`. Seguendo gli indici si ottiene `Ledger.grade:(I)I`, che è esattamente ciò che `javap -v` stampa dopo `//`. Il descrittore `(I)I` è un parametro `int` e un risultato `int`. `([I)I` su `total` dice che il parametro è un array di `int`. Ogni metodo, campo e classe che il codice tocca ha una voce simile, e il verifier della sezione 4.10 rifiuta un file le cui istruzioni non concordano con esse. La classe `ClassFile` in `code/main.py` legge tutti i 17 tag costanti della tabella 4.4 e tratta un `Long` o un `Double` come due slot. Solleva un errore su un tag sconosciuto e su byte dopo l'ultimo attributo.

Gli attributi sono appesi alla classe, a ogni campo, a ogni metodo e all'attributo `Code` stesso. La JVMS dice che la macchina virtuale deve ignorare gli attributi che non conosce, ed è per questo che le tabelle di debug possono essere aggiunte o tolte senza cambiare il corpo di un metodo. Il manuale di javac dice che `-g` genera tutte le informazioni di debug comprese le variabili locali, che il default genera solo i numeri di riga e il file sorgente, e che `-g:none` non genera nulla. Le tre build lo misurano:

| Build | Bytes | Constant pool count | `LineNumberTable` | `LocalVariableTable` | `SourceFile` | `grade` code bytes |
|---|---|---|---|---|---|---|
| `javac -g` | 1832 | 94 | 7 methods | 6 methods | yes | 50 |
| `javac` | 1581 | 82 | 7 methods | none | yes | 50 |
| `javac -g:none` | 1404 | 79 | none | none | no | 50 |

I 50 byte di codice di `grade` sono identici nei tre file, e il test lo verifica. Quello che `-g` aggiunge per `grade` è una riga di `LocalVariableTable`: start 0, length 50, slot 0, nome `score`, descrittore `I`. Senza di essa un decompilatore vede lo slot 0 di tipo `int` e deve inventare un nome. `StackMapTable` resta in ogni build perché il verifier ne ha bisogno, e l'attributo `BootstrapMethods` resta perché `main` concatena stringhe tramite `invokedynamic`.

## Decodificare tableswitch a mano

Il capitolo 6 della JVMS definisce ogni istruzione come un byte di opcode e gli operandi che quell'opcode indica. Gli offset di salto sono valori con segno a 16 bit relativi all'indirizzo dell'opcode di salto, il che differisce da x86-64, dove lo spostamento è relativo all'istruzione successiva. `tableswitch` e `lookupswitch` iniziano con da zero a tre byte di padding, in modo che i loro operandi a 32 bit partano da un indirizzo multiplo di quattro.

I byte di `grade` dal pc 4 in `Ledger-g.class`:

```text
aa                 tableswitch at pc 4
00 00 00           padding to pc 8
00 00 00 2c        default: 4 + 44 = 48
00 00 00 06        low 6
00 00 00 0a        high 10
00 00 00 2a        case 6:  4 + 42 = 46
00 00 00 28        case 7:  4 + 40 = 44
00 00 00 26        case 8:  4 + 38 = 42
00 00 00 24        case 9:  4 + 36 = 40
00 00 00 24        case 10: 4 + 36 = 40
```

Trentasei byte, una istruzione, e l'intero `switch (score / 10)` con il suo caso condiviso per 9 e 10. La build nativa dello stesso `switch` nella lezione 33 richiedeva un controllo dei limiti, un `lea`, un `movslq`, un `add`, un salto indiretto e cinque relocation in un'altra sezione. Qui i target sono nell'istruzione, e lo è anche il fatto che appartengano allo stesso insieme.

`disassemble_jvm()` copre tutti i 202 opcode definiti con le larghezze dei loro operandi, segue la regola del padding e rende gli operandi come fa `javap`. `compare_with_javap()` fa il parsing del testo catturato di `javap -c -p`, compreso il blocco `tableswitch` su più righe, e controlla offset, mnemonico e operando di ogni istruzione. Tutte e quattro le build concordano su 108 istruzioni su 108. Il test `test_branch_offsets_are_relative_to_the_branch_instruction` verifica che `ifne` al pc 1 atterri sul 6, `if_icmpge` al 13 sul 33 e `goto` al 30 di nuovo sul 10.

radare2 6.2.4, costruito dai sorgenti per queste lezioni, legge lo stesso file. `rabin2 -I` riporta `arch java`, `lang java 21`, `linenum true` e `lsyms true`, che è la sua lettura della versione e delle due tabelle di debug. `pd 14 @ sym.Ledger.grade` stampa il `tableswitch` con frecce verso i suoi cinque target. Stampa anche `Unable to parse code attribute: 2` su questo file, che è una limitazione che lo strumento dichiara da sé e un motivo per tenere `javap` come oracolo. I decompilatori per questo formato sono maturi rispetto a quelli di Python. CFR 0.152 ha licenza MIT. Procyon 0.6.0 e Vineflower 1.12.0 sono Apache-2.0, e Vineflower è un fork di Fernflower con supporto a Java 21. Fernflower stesso vive dentro il repository IntelliJ Community. JADX 1.5.6 copre il formato Android DEX, e JD-GUI ha avuto l'ultimo rilascio nel 2019. Harrand, Soto-Valero, Monperrus e Baudry ne hanno misurati otto nel 2020. Il migliore ha prodotto output sintatticamente corretto per l'84 percento delle classi e semanticamente equivalente per il 78 percento. Il loro meta-decompilatore ha recuperato il 37.6 percento delle classi che nessun singolo strumento gestiva. Tipi, nomi e stack verificati rendono il formato decompilabile. Non rendono completo nessun decompilatore in particolare.

## Un modulo Wasm è un elenco di sezioni

La specifica core definisce un modulo come il preambolo `00 61 73 6d 01 00 00 00`, la stringa `\0asm` e la versione 1, seguito da sezioni. Ogni sezione è un byte di id, una dimensione `u32` in LEB128 e il suo contenuto. Gli id da 1 a 13 sono le sezioni note, ciascuna al massimo una volta e in ordine. L'id 0 è una custom section con un nome, ammessa ovunque. Tutti gli interi sono LEB128, quindi `e4 00` è 100 e `80 08` è 1024. `wasm-objdump -h` su `ledger.wasm` elenca sette sezioni, e `WasmModule` trova le stesse sette con gli stessi offset di payload:

| Section | Payload | Count | What it holds for ledger |
|---|---|---|---|
| Type | 10 to 26 | 3 | `(i32) -> nil`, `(i32, i32) -> i32`, `(i32) -> i32` |
| Import | 28 to 39 | 1 | `env.log` with type 0 |
| Function | 41 to 46 | 4 | type index for each defined function |
| Memory | 48 to 51 | 1 | one page, no maximum |
| Export | 53 to 110 | 5 | `memory` and the four function names |
| Code | 113 to 271 | 4 | bodies of 23, 63, 44, and 23 bytes |
| Data | 273 to 290 | 1 | `F\0D\0C\0B\0A\0` at offset 1024 |

La separazione tra le sezioni Function e Code esiste perché un browser possa iniziare a compilare prima che arrivi l'intero file. Ogni voce di codice è una dimensione, un vettore di dichiarazioni locali e un'espressione. Per `grade` il vettore dei locali è `01 7f`: un gruppo di un `i32`. È `bucket`, con il suo tipo e senza il suo nome.

Il flusso di controllo è strutturato per costruzione. La specifica dice che i salti possono avere come target solo costrutti `block`, `loop` o `if` che li racchiudono. Le etichette sono indicizzate per profondità di annidamento. `br_table` esegue un salto indiretto tramite un operando che indicizza un elenco di etichette. Decodifica lo switch di `grade` all'offset di file `0xa3`:

```text
0e                  br_table
0b                  11 labels follow
04 04 04 04 04 04   buckets 0 to 5: label 4, the outermost block, returns 0
03 02 01 00         buckets 6, 7, 8, 9: labels 3, 2, 1, 0
00                  bucket 10: label 0, shared with 9
04                  default label 4
```

Ogni etichetta è una profondità. L'etichetta 0 è il `block` più interno, e il codice dopo il suo `end` è `i32.const 4` seguito da `br 4` fuori dal result block. I sei `block` prima della tabella, le undici etichette e i cinque `br` dopo di essa sono l'intero `switch`, e un validatore rifiuta qualsiasi salto che esca dalla struttura. `disassemble_wasm()` tiene traccia della profondità in modo che l'elenco sia indentato come `wasm-objdump`, copre ogni opcode a byte singolo da `unreachable` a `i64.extend32_s` e coincide con il `wasm-objdump -d` catturato su 77 istruzioni su 77 per entrambe le build.

I nomi sono l'unica cosa che un modulo semplice scarta. `wasm-objdump` stampa comunque `<grade>` perché la sezione Export associa quella stringa all'indice di funzione 2, e il lettore fa lo stesso. I nomi dei locali non esistono da nessuna parte nel file di 290 byte. `wat2wasm --debug-names` aggiunge una custom section chiamata `name` con sottosezioni per il nome del modulo, i nomi delle funzioni e i nomi dei locali. Il file cresce a 425 byte. Il lettore trova `{0: 'score', 1: 'bucket'}` per la funzione 2 e `{0: 'values', 1: 'count', 2: 'sum', 3: 'i'}` per la funzione 3. `wasm-strip` rimuove di nuovo la sezione. Il repository tool-conventions descrive altri due veicoli. DWARF può essere incorporato come custom section `.debug_*`. Una custom section `sourceMappingURL` può puntare a una source map i cui numeri di colonna sono offset in byte nel binario.

Gli strumenti si sono mossi nel 2026. wabt 1.0.42, rilasciato il 2026-09-15, ha rimosso `wasm-decompile`, e la build Homebrew su questa macchina ha esattamente gli undici strumenti rimasti. wasm-tools 1.261.0 fornisce `print`, `objdump` e `demangle`. Binaryen version_133 fornisce `wasm-dis`. Anche radare2 6.2.4 legge il modulo. Il suo `rabin2 -I` dice `arch wasm`. Il suo simbolo per `grade` inizia a `0x8e`, dove comincia il vettore dei locali, mentre `wasm-objdump` etichetta la funzione a `0x8b`, dove comincia il suo campo dimensione. Il suo elenco usa i mnemonici più vecchi `get_local`, `set_local` e `brtable 11 4 4 ...` con il conteggio delle etichette stampato. I byte sono gli stessi nei tre strumenti e cambiano le grafie, quindi un confronto deve nominare lo strumento con cui è stato catturato. La ricerca per questa lezione non ha trovato alcun modulo processore WebAssembly nella directory dei processori di Ghidra, e quell'elenco non è stato letto per intero. Il plugin di terze parti ghidra-wasm-plugin v2.4.0 è rivolto a Ghidra 12.0. La specifica stessa è un unico documento vivo. La pagina W3C di `wasm-core-2` è una Candidate Recommendation Draft del 13 ottobre 2026 il cui abstract descrive la release 3.0, e l'editors' draft porta la stessa data.

## I metadati ECMA-335 sono il database del programma stesso

Un assembly .NET è un file PE. `LedgerNet.dll` inizia con `MZ`, ha tre sezioni chiamate `.text`, `.rsrc` e `.reloc`, e dichiara la macchina `0x14c` perché il compilatore ha emesso codice indipendente dalla piattaforma. La data directory 14 dell'optional header, il CLR Runtime Header, punta all'RVA `0x2008`. ECMA-335 II.25.3.3 definisce i 72 byte che stanno lì:

```text
48 00 00 00   Cb 72
02 00 05 00   MajorRuntimeVersion 2, MinorRuntimeVersion 5
78 21 00 00   MetaData RVA 0x2178
84 07 00 00   MetaData size 1924
01 00 00 00   Flags: COMIMAGE_FLAGS_ILONLY
05 00 00 06   EntryPointToken 0x06000005, MethodDef row 5, which is Main
```

La radice dei metadati all'RVA `0x2178` inizia con la firma `42 53 4a 42`, che si legge `BSJB`, poi la versione 1.1 e la stringa `v4.0.30319`. Seguono cinque header di stream: `#~` all'offset `0x6c`, poi `#Strings`, `#US`, `#GUID` e `#Blob`. II.24.2 dice che ogni tipo di stream compare al massimo una volta. Lo stream `#~` inizia con un byte `HeapSizes`, zero qui, quindi ogni indice di stringa, GUID e blob è largo due byte, e una maschera `Valid` a 64 bit che nomina le tabelle presenti. Sono impostati quattordici bit:

| Table | Id | Rows | Row size | What the rows say |
|---|---|---|---|---|
| Module | 0x00 | 1 | 10 | the module name and its GUID |
| TypeRef | 0x01 | 21 | 6 | `System.Object`, `System.Console`, 19 more |
| TypeDef | 0x02 | 4 | 14 | `<Module>`, `Ledger`, and two compiler helpers |
| Field | 0x04 | 2 | 6 | `Labels` and a static array initialiser |
| MethodDef | 0x06 | 6 | 14 | the five methods and `.cctor` |
| Param | 0x08 | 5 | 6 | `before`, `after`, `score`, `values`, `score` |
| MemberRef | 0x0a | 16 | 6 | 12 attribute constructors and the 4 methods that `Main` calls |
| CustomAttribute | 0x0c | 12 | 6 | attributes the compiler and the SDK add |
| StandAloneSig | 0x11 | 3 | 2 | the three local variable signatures |
| Assembly, AssemblyRef, ClassLayout, FieldRva, NestedClass | | 1, 2, 1, 1, 1 | | identity, references, layout |

La dimensione di una riga non è memorizzata da nessuna parte. II.22 assegna a ogni colonna un tipo, e II.24.2.6 dà la regola di dimensionamento. Un indice di heap è di due o quattro byte secondo `HeapSizes`. Un indice di tabella semplice è di due byte finché quella tabella ha meno di 65536 righe. Un indice codificato che può puntare dentro n tabelle con b bit di tag è di due byte finché ognuna di quelle tabelle ha meno di 2^(16-b) righe. `CliAssembly` calcola le 14 dimensioni di riga da queste regole e dai conteggi di righe. Il dump System.Reflection.Metadata nelle fixture riporta le stesse dimensioni e gli stessi offset di tabella, ed è così che il test dimostra l'aritmetica.

III.1.9 definisce il token: il byte alto è la tabella, i tre byte bassi sono la riga in base 1. `0x06000002` è la riga 2 di `MethodDef`. Quella riga ha RVA `0x2060`, nome `Grade` e un blob di firma `00 01 08 08`: convenzione di chiamata di default, un parametro, ritorno `int32`, parametro `int32`. Il suo `ParamList` punta alla riga 3 di `Param`, il cui nome è `score`. La tabella Param è il motivo per cui ILSpy può stampare `Grade(int score)` da una build release stripped. All'RVA `0x2060` il corpo del metodo inizia con un header fat:

```text
13 30         flags 0x13: fat, init locals; size 3 dwords
02 00         MaxStack 2
2d 00 00 00   CodeSize 45
01 00 00 11   LocalVarSigTok 0x11000001
```

La riga 1 di `StandAloneSig` contiene `07 01 08`: `LOCAL_SIG`, un locale, `int32`. Il locale ha un tipo e nessun nome. ECMA-335 conserva i nomi dei locali nel formato di scambio per il debug della Partition V, e l'SDK .NET li scrive in un PDB. Questa fixture è stata costruita con `DebugType` none, quindi nessuna tabella e nessun file porta il nome `bucket`. `PercentChange` ha invece un header tiny: il suo primo byte `3a` è `0x0e << 2 | 2`, un corpo di 14 byte senza locali e uno stack di default di 8.

I 45 byte di codice di `Grade` si decodificano con la tabella degli opcode della Partition III. `switch` è l'opcode `0x45` seguito da un conteggio `u32` e da altrettanti target `int32` relativi all'istruzione dopo la tabella:

```text
IL_0000: 02           ldarg.0
IL_0001: 1f 0a        ldc.i4.s 10
IL_0003: 5b           div
IL_0004: 0a           stloc.0
IL_0005: 06           ldloc.0
IL_0006: 1c           ldc.i4.6
IL_0007: 59           sub
IL_0008: 45 05 00 00 00 08 00 00 00 06 00 00 00 04 00 00 00 02 00 00 00 02 00 00 00
                      switch (IL_0029, IL_0027, IL_0025, IL_0023, IL_0023)
IL_0021: 2b 08        br.s IL_002b
IL_0023: 1a 2a        ldc.i4.4, ret
```

Il compilatore ha sottratto 6 prima dello `switch`, quindi il caso 6 è il primo target. `disassemble_cil()` rende i token attraverso le tabelle: `ldsfld Labels`, `call Grade`, `call System.Console::WriteLine` e `ldstr ' '` dall'heap `#US`. L'oracolo per tutto questo è `MetaDump`, un breve programma C# nelle fixture costruito su `System.Reflection.Metadata`, la libreria dentro ILSpy. Stampa il conteggio di righe, la dimensione e l'offset di ogni tabella, l'RVA, la firma, i nomi dei parametri e i byte IL di ogni metodo, e i 226 campi di `System.Reflection.Emit.OpCodes`. `compare_with_metadump()` concorda su tutti i 246 controlli. La tabella del runtime ha 218 opcode più otto segnaposto `prefix`. La tabella della lezione ha 219 voci perché include `no.` da III.2.2, che la tabella Emit non ha mai avuto.

Strumenti per il formato: ILSpy 11.0 (MIT, rilasciato il 2026-08-12) gira su macOS tramite la sua build desktop Avalonia. `ilspycmd` 11.1.0.9782 stampa l'IL con `-il` e seleziona un metodo per token con `-m 0x06000002`. dnSpyEx 6.6.0 continua dnSpy solo su Windows. Il disassemblatore IL `ildasm` viene distribuito come pacchetti NuGet invece che dentro l'SDK. Anche radare2 6.2.4 legge i metadati: `rabin2 -I` dice `arch cil` e `class PE32`, e `is` elenca `Ledger.Grade(int:score):int` con il nome del parametro ed entrambi i tipi presi dalle tabelle Param e dalle firme. In questa build non ha un disassemblatore CIL. Questa fixture è stata costruita con .NET SDK 8.0.205 perché è l'SDK installato sulla macchina di build. .NET 10 è la versione corrente dal 2025-11-11 e scrive le stesse strutture ECMA-335.

## Cosa conserva ogni contenitore

Metti `grade` di tutti e cinque i contenitori in una tabella. Ogni riga viene da `python3 code/main.py keeps`, che esegue i lettori sulle fixture:

| Container | Body bytes | Function name | Parameter names | Parameter and return types | Local names | Line numbers | Control flow |
|---|---|---|---|---|---|---|---|
| ELF object, clang -O0 | 118 | `grade` in `.symtab` | none | none | none | none, no `.debug_*` sections | 5 jumps and 1 indirect jump through a relocation table |
| CPython 3.14 pyc | 96 | `co_qualname` | `score` | none | `bucket` | `co_linetable`, first line 10 | 4 compare and `POP_JUMP_IF_FALSE` pairs |
| JVM class, `javac -g` | 50 | constant pool | `score` in `LocalVariableTable` | `(I)I` | none beyond the parameter | `LineNumberTable`, 6 rows | 1 `tableswitch` |
| WebAssembly | 63 | Export section | only with a name section | `(i32) -> i32` | only with a name section | none | 6 nested blocks, 1 `br_table`, 4 `br` |
| .NET assembly | 45 | `MethodDef` | `score` in `Param` | `static int32(int32)` | none, types only in `StandAloneSig` | none without a PDB | 1 `switch`, 1 `br.s` |

La tabella spiega i risultati dei decompilatori che vedrai. La lezione 34 ha confrontato `int total(const int *, int)` con l'`int total(long param_1, uint param_2)` che Ghidra ha inferito dal codice nativo, perché il codice nativo non conserva nessuna di queste colonne. Un pyc conserva ogni nome e nessun tipo, e il suo flusso di controllo è fatto di salti la cui forma cambia a ogni rilascio, quindi i decompilatori Python si rompono a ogni versione e recuperano i nomi gratis. Un file class conserva i tipi e gli stack verificati, conserva i nomi quando `-g` è attivo ed esprime lo `switch` come una sola istruzione. Un modulo Wasm conserva la struttura per costruzione, quindi `wasm2wat` è un round trip senza perdite e l'unica perdita sono i nomi. Un assembly .NET conserva la descrizione più completa, perché le tabelle dei metadati sono normative, e ha comunque bisogno di un PDB per il nome di un locale.

La tabella ti dice con cosa ha dovuto lavorare il decompilatore, e quali dei suoi output copiano un fatto memorizzato e quali ne inferiscono uno. Un nome di parametro nell'output di ILSpy è una copia. Un nome di locale nello stesso output è un'inferenza, a meno che non fosse presente un PDB. La lezione 35 registra questa differenza come l'autorità di ogni affermazione.

## Costruiscilo

Esegui la demo:

```bash
cd phases/13-tools-and-protocols/43-bytecode-and-managed-formats
python3 code/main.py
npx tsx code/main.ts
```

L'output è un unico report JSON. Per ogni pyc fornisce entrambi gli header, le dimensioni del file e di `grade`, il conteggio delle istruzioni e i nomi degli opcode dall'elenco catturato, e se l'interprete in esecuzione può leggerlo. Per ogni build class fornisce la versione, le dimensioni, i conteggi delle tabelle di debug e la concordanza con `javap`. Per ogni build Wasm fornisce sezioni, tipi, funzioni, contenuto della name section e la concordanza con `wasm-objdump`. Per l'assembly fornisce l'header CLI, gli stream, i conteggi di righe delle tabelle, i metodi e la concordanza con System.Reflection.Metadata. Si chiude con la tabella keeps e l'elenco degli interpreti trovati in `PATH`.

Leggi `code/main.py` in quest'ordine:

1. `Reader` contiene il cursore e le larghezze degli interi. `uleb()` e `sleb()` sono i lettori LEB128 di cui hanno bisogno Wasm e l'heap blob di .NET.
2. `read_pyc_header()`, `Unmarshaller` e `PycFile` leggono un pyc. `parse_dis_text()` legge gli elenchi `dis` catturati, così il confronto tra versioni non richiede quattro interpreti al momento dei test.
3. `ClassFile` legge il file class e `disassemble_jvm()` ne decodifica il codice. `parse_javap_code()` e `compare_with_javap()` sono il controllo con l'oracolo.
4. `WasmModule` legge le sezioni e `disassemble_wasm()` decodifica un'espressione con la sua profondità. `compare_with_wasm_objdump()` è il controllo con l'oracolo.
5. `CliAssembly` percorre PE, header CLI, radice dei metadati, stream e tabelle. `TABLE_SCHEMAS` e `CODED_INDEXES` sono II.22 e II.24.2.6 come dati. `disassemble_cil()` decodifica un corpo e `compare_with_metadump()` lo controlla.
6. `NativeObject` legge abbastanza ELF da elencare i simboli di funzione e prende come testo l'elenco della lezione 33. `what_each_keeps()` e `figure_data()` costruiscono il confronto.

Esistono altri cinque comandi. `python3 code/main.py pyc FILE`, `class FILE`, `wasm FILE` e `dll FILE` stampano la struttura e un elenco di ogni funzione in un file che dai loro. `python3 code/main.py compare` compila `ledger.py` con ogni interprete in `PATH` e stampa ciò che ciascuno ha scritto.

## Usalo

Usa i lettori in quest'ordine su un contenitore che hai costruito tu.

1. Leggi i primi byte e dai un nome al formato. Due byte seguiti da `0d 0a` sono un pyc, `ca fe ba be` un file class, `00 61 73 6d` un modulo, `4d 5a` con la data directory 14 impostata un assembly.
2. Leggi l'header e annota la versione del produttore che indica. Per un pyc è la parola magic, per un file class la versione major, per un assembly le stringhe di versione del runtime e dei metadati.
3. Controlla ogni decompilatore che pensi di usare rispetto a quella versione prima di eseguirlo. Registra il limite e dove lo strumento lo documenta.
4. Esegui il lettore e lo strumento nativo del formato sullo stesso file e confrontali riga per riga. Una discrepanza è un bug nel lettore o un cambiamento nello strumento, e va capita prima che l'elenco diventi evidenza.
5. Compila la tabella keeps per la funzione che ti interessa. Segna ogni fatto come conservato o perso e nomina la tabella, l'attributo o la sezione da cui viene.
6. Solo allora leggi l'output del decompilatore. Segna ogni nome e tipo al suo interno come copia di un fatto conservato o come inferenza.

Tieni i file di testo degli oracoli insieme ai contenitori. Quando cambia la versione di un interprete, JDK, SDK o wabt, ricostruisci con `build_fixtures.sh` e ricattura, perché un elenco cambiato è una fixture cambiata.

## Laboratorio interattivo

### Lab A: leggi l'header, poi il code object

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/43-bytecode-and-managed-formats/code
python3 -q
```

Esegui:

```python
from main import *
pyc = load_pyc("ledger.cpython-311.pyc")
pyc.header.to_dict()
pyc.module.names
pyc.functions()["grade"].varnames
len(pyc.functions()["grade"].code)
```

Annota la parola magic prima della prima chiamata. Poi carica `ledger.cpython-314.pyc` e confronta le due lunghezze di `code`. Poi prova `import marshal; marshal.loads(pyc.data[16:])` sul file 3.11 con il tuo interprete e leggi l'errore.

### Lab B: la catena del constant pool

```python
cls = load_class("Ledger-g.class")
cls.constant(13)
cls.constant(14)
cls.describe_constant(13)
[row["text"] for row in jvm_listing(cls, "grade")]
```

Segui a mano `#13` fino a `#8` e `#14`, poi fino alle voci `Utf8`, prima di chiamare `describe_constant`. Poi carica `Ledger-gnone.class` e chiama `cls.method("grade").attribute_names()` su entrambi. L'array `Code` è lo stesso, gli attributi no.

### Lab C: profondità ed etichette

```python
module = load_wasm("ledger.wasm")
[(row["depth"], row["text"]) for row in wasm_listing(module, "grade")]
module.function_name(2)
load_wasm("ledger-names.wasm").names["locals"][2]
```

Trova la riga `br_table` e leggine la profondità. Conta le righe `end` che la seguono e abbina ciascuna a un numero di etichetta nella tabella. Poi apri `ledger.wat` e trova il `block $six` che l'etichetta 3 nomina.

### Lab D: dal token ai byte

```python
asm = load_assembly("LedgerNet.dll")
asm.method("Grade")
body = asm.method_body(asm.method("Grade")["RVA"])
body.fat, body.max_stack, body.code_size, hex(body.local_signature_token)
asm.token_text(0x11000001)
[row["text"] for row in cil_listing(asm, "GradeLabel")]
```

Calcola a mano l'offset di file dell'RVA `0x2060` dall'header della sezione `.text` e confrontalo con `asm.rva_to_offset(0x2060)`. Poi cerca `asm.row(0x08, 3)` e trova dove vive il nome `score`.

## Laboratorio pratico

Aggiungi un quinto linguaggio sorgente al confronto, oppure un sesto fatto alla tabella.

Requisiti:

- Scrivi una funzione con un ciclo e una variabile locale in un linguaggio di cui hai il compilatore, per esempio Kotlin verso un file class o Rust verso un modulo Wasm. Committa l'output e l'elenco dell'oracolo con il comando esatto in `build_fixtures.sh`.
- Fai in modo che il lettore corrispondente concordi con l'oracolo su ogni istruzione. Aggiungi opcode solo quando la fixture ne ha bisogno.
- Estendi `what_each_keeps()` con il nuovo contenitore, e con un fatto in più per ogni contenitore: se il corpo porta una tabella delle eccezioni o una regione `try`.
- Aggiungi il nuovo contenitore a `figure_data()` e rigenera `site/figures-re-43.js`.
- Scrivi un test che fallisce quando un lettore riporta un fatto come conservato senza nominare la tabella, l'attributo o la sezione che lo contiene.

Successo significa che `python3 code/main.py keeps` mostra la nuova riga con evidenza per ogni cella, e che ogni confronto con l'oracolo concorda ancora.

## Artefatto della lezione

Questa lezione include `outputs/skill-bytecode-and-managed-formats.md`. Usalo per trasformare un contenitore di bytecode in un report dell'header, un elenco verificato di una funzione e una tabella dei fatti che segna ogni nome, tipo e struttura come conservato o perso. Richiede lo strumento nativo del formato come oracolo, un controllo di versione prima di qualsiasi decompilatore e una dichiarazione di dove sarebbe vissuto ogni fatto perso.

## Verificalo

Esegui la demo e la suite deterministica:

```bash
cd phases/13-tools-and-protocols/43-bytecode-and-managed-formats
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

La verifica deve dimostrare che:

- i quattro header pyc portano le parole magic 3495, 3531, 3571 e 3627, flag 3 e un hash di 8 byte, e i file timestamp portano flag 0, mtime 1791975565 e dimensione 497
- ogni parola magic per la 3.11 e successive sta nell'intervallo che la regola `2900 + 50n` dà al suo rilascio
- l'unmarshaller restituisce gli stessi nomi, costanti, byte di codice, nomi di variabile e line table di `marshal.loads()` sul file scritto dall'interprete in esecuzione
- tutti e quattro i file conservano i nomi del modulo, `('score', 'bucket')` per `grade`, la prima riga 10 e `ledger.py` come nome di file
- `grade.co_code` è di 80, 62, 70 e 96 byte nelle quattro versioni e gli elenchi catturati hanno 31, 26, 26 e 35 istruzioni
- l'elenco della 3.11 ha `POP_JUMP_FORWARD_IF_FALSE`, la 3.12 e la 3.13 hanno `RETURN_CONST`, e la 3.14 ha `LOAD_SMALL_INT`, `LOAD_FAST_BORROW` e `NOT_TAKEN`
- l'elenco `-C -O` della 3.14 mostra 13 voci di cache in `grade`, cinque delle quali dopo `BINARY_OP`, e l'elenco adaptive mostra `COMPARE_OP_INT`
- un header senza `0d 0a`, un header troncato e un corpo che non è un code object sollevano `FormatError`
- un elenco di istruzioni esiste solo per il pyc scritto dall'interprete in esecuzione e coincide con l'output `dis` catturato
- i file class hanno major 65 o 69, dimensioni 1581, 1832, 1404 e 1581, e conteggi del constant pool 82, 94, 79 e 82
- la costante `#13` si risolve in `Method Ledger.grade:(I)I` e `#47` in `String F`
- il disassemblatore JVM concorda con `javap -c -p` su 108 istruzioni su 108 in tutte e quattro le build
- `tableswitch` al pc 4 è di 36 byte con low 6, high 10, default 48 e target 46, 44, 42, 40, 40
- i tre livelli di debug cambiano i conteggi degli attributi e lasciano identici i 50 byte di codice di `grade`
- i target di `ifne`, `if_icmpge` e `goto` sono relativi all'opcode di salto
- un magic sbagliato, byte in coda e un opcode non definito sollevano `FormatError`
- le sette sezioni Wasm hanno gli offset di payload che stampa `wasm-objdump -h`, e la build con i nomi aggiunge una custom section `name` da 293 a 425
- i tipi, l'import `env.log`, i cinque export e il segmento di dati a 1024 si decodificano come scritto in `ledger.wat`
- il disassemblatore Wasm concorda con `wasm-objdump -d` su 77 istruzioni su 77 in entrambe le build
- `grade` ha 6 blocchi annidati, un `br_table` con etichette `4 4 4 4 4 4 3 2 1 0 0` e default 4 a profondità 6, e un locale `i32`
- i nomi delle funzioni vengono dagli export senza una name section e i nomi dei locali solo con essa
- LEB128 `e4 00` è 100, `7f` è -1, `80 08` è 1024, e i tipi dei blocchi si rendono come in `wasm-objdump`
- un preambolo sbagliato, la versione 2 e un opcode sconosciuto sollevano `FormatError`
- l'assembly è PE32 con machine `0x14c`, header CLI all'RVA `0x2008`, runtime 2.5, `ILONLY` e entry point `0x06000005`
- la versione dei metadati è `v4.0.30319`, esistono cinque stream e le 14 tabelle hanno i conteggi e le dimensioni di riga che riporta l'oracolo
- il lettore .NET concorda con System.Reflection.Metadata su 246 controlli su 246
- `Grade` ha il parametro `score`, la firma `static int32(int32)`, un header fat con `MaxStack` 2 e 45 byte di codice, e un locale `int32` senza nome
- i target `switch` del CIL, `br.s` e gli operandi di `ldsfld`, `call` e `ldstr` si risolvono attraverso le tabelle e gli heap
- la tabella degli opcode CIL copre ogni opcode del runtime e aggiunge solo `no.`
- la tabella keeps riporta il nome del parametro in quattro contenitori e in nessuno per il codice nativo, e i tipi in tre
- ogni riga di oracolo nella demo si legge n su n
- la figura interattiva incorpora gli stessi dati che produce `figure_data()`

## Modalità di guasto in produzione

| Failure | What the weak tool reports | What the analysis must prove |
|---|---|---|
| Decompiler older than the interpreter | `Unsupported opcode`, output marked incomplete, or a claim of obfuscation | The magic word, the release it names, and the tool's documented ceiling |
| pyc read with the wrong interpreter | `marshal.loads` raises or returns garbage | Our unmarshaller reads names, constants, and sizes from any 3.9 to 3.15 file, and instructions come from the matching `dis` |
| Specialised opcodes mistaken for the file's content | `COMPARE_OP_INT` in a listing | A pyc holds the unspecialised form, specialisation happens in memory after warm-up |
| Local names reported for a default javac build | `var1`, `var2` presented as source names | `LocalVariableTable` is present only with `-g`, the 50 code bytes are identical either way |
| Branch target off by the instruction length | A JVM listing whose jumps land mid-instruction | Offsets relative to the branch opcode, checked against `javap` |
| Switch padding skipped | A `tableswitch` with a wrong default and shifted cases | Zero to three padding bytes to a 4-aligned pc, 36 bytes for five cases |
| Wasm names assumed stripped | "no symbols" | Exports name every exported function, locals need the `name` section, `wasm-strip` removes only that section |
| Three tools, three spellings | `get_local` versus `local.get`, a function at `0x8b` versus `0x8e` | Same bytes, and the listing that the comparison was captured with |
| Table row size guessed | Every row after the first table misread | Row sizes from `HeapSizes`, row counts, and coded index widths, equal to the oracle's |
| Local names expected in a release assembly | `V_0` presented as the source name | Locals have types in `StandAloneSig` and names only in a PDB that `DebugType` none did not write |
| Reader guesses an unknown opcode or type code | A plausible mnemonic | `FormatError` with the offset, and the oracle comparison stops there |
| Oracle captured from another build | Tests pass on stale text | `build_fixtures.sh` names every tool version and writes `versions.txt` and `sha256.txt` |

## Regola operativa

Leggi prima l'header e nomina il produttore a cui punta. Leggi il contenitore con un lettore che rifiuta ciò che non conosce e controlla il suo elenco con lo strumento nativo del formato sullo stesso file. Poi di', per ogni nome e tipo nell'output di un decompilatore, se il contenitore lo ha memorizzato o se lo strumento lo ha inferito.

## Letture consigliate

- [PEP 552: Deterministic pycs](https://peps.python.org/pep-0552/)
- [CPython `Include/internal/pycore_magic_number.h`](https://github.com/python/cpython/blob/main/Include/internal/pycore_magic_number.h)
- [Python `marshal` module documentation](https://docs.python.org/3/library/marshal.html)
- [CPython `Python/marshal.c`](https://github.com/python/cpython/blob/main/Python/marshal.c)
- [Python 3.14 `dis` module documentation](https://docs.python.org/3.14/library/dis.html)
- [PEP 659: Specializing Adaptive Interpreter](https://peps.python.org/pep-0659/)
- [PEP 626: Precise line numbers for debugging and other tools](https://peps.python.org/pep-0626/)
- [PEP 790: Python 3.15 Release Schedule](https://peps.python.org/pep-0790/)
- [uncompyle6 on PyPI](https://pypi.org/project/uncompyle6/), [decompyle3 on PyPI](https://pypi.org/project/decompyle3/), [xdis on PyPI](https://pypi.org/project/xdis/), [pycdc on GitHub](https://github.com/zrax/pycdc), [PyLingual on GitHub](https://github.com/syssec-utd/pylingual)
- [The Java Virtual Machine Specification, Java SE 25, Chapter 4: The class File Format](https://docs.oracle.com/javase/specs/jvms/se25/html/jvms-4.html)
- [The Java Virtual Machine Specification, Java SE 25, Chapter 6: The Java Virtual Machine Instruction Set](https://docs.oracle.com/javase/specs/jvms/se25/html/jvms-6.html)
- [javac manual, Java SE 25](https://docs.oracle.com/en/java/javase/25/docs/specs/man/javac.html) e [javap manual](https://docs.oracle.com/en/java/javase/25/docs/specs/man/javap.html)
- [CFR](https://www.benf.org/other/cfr/), [Procyon](https://github.com/mstrobel/procyon), [Vineflower](https://github.com/Vineflower/vineflower), [Fernflower in intellij-community](https://github.com/JetBrains/intellij-community/tree/master/plugins/java-decompiler/engine), [JADX](https://github.com/skylot/jadx)
- [Harrand, Soto-Valero, Monperrus, Baudry, "Java Decompiler Diversity and its Application to Meta-decompilation" (JSS 2020)](https://arxiv.org/abs/2005.11315)
- [ECMA-335, Common Language Infrastructure, 6th edition (June 2012)](https://ecma-international.org/publications-and-standards/standards/ecma-335/)
- [PE Format, Microsoft Learn](https://learn.microsoft.com/en-us/windows/win32/debug/pe-format)
- [System.Reflection.Metadata.Ecma335.TableIndex](https://learn.microsoft.com/en-us/dotnet/api/system.reflection.metadata.ecma335.tableindex)
- [ILSpy on GitHub](https://github.com/icsharpcode/ILSpy), [ilspycmd on NuGet](https://www.nuget.org/packages/ilspycmd), [dnSpyEx on GitHub](https://github.com/dnSpyEx/dnSpy)
- [WebAssembly Core Specification: Binary Format, Modules](https://webassembly.github.io/spec/core/binary/modules.html) e [Values](https://webassembly.github.io/spec/core/binary/values.html)
- [WebAssembly Core Specification: Custom Sections (name section)](https://webassembly.github.io/spec/core/appendix/custom.html)
- [WebAssembly tool-conventions: Debugging](https://github.com/WebAssembly/tool-conventions/blob/main/Debugging.md)
- [wabt 1.0.42 release notes](https://github.com/WebAssembly/wabt/releases/tag/1.0.42), [wasm-tools](https://github.com/bytecodealliance/wasm-tools), [Binaryen](https://github.com/WebAssembly/binaryen), [ghidra-wasm-plugin](https://github.com/nneonneo/ghidra-wasm-plugin)
- [radare2 on GitHub](https://github.com/radareorg/radare2), version 6.2.4 built from source for this lesson
