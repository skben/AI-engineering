# Dal codice macchina allo pseudocodice: IR, SSA e strutturazione da zero

> L'output di un decompilatore è un'affermazione con una derivazione nascosta. Quando costruisci tu la derivazione, ogni riga di quell'output diventa qualcosa che puoi verificare.

**Type:** Build
**Languages:** Python, C
**Prerequisites:** Phase 13 · 32 (ELF from scratch), Phase 13 · 33 (disassembly and control flow)
**Time:** ~150 minutes

## Obiettivi di apprendimento

- Portare (lift) le istruzioni x86-64 decodificate in una piccola IR con flag, load, store, salti, chiamate e ritorni espliciti.
- Trasformare gli slot del frame in variabili locali e i registri argomento System V in parametri.
- Costruire una SSA minimale con funzioni phi sulle frontiere di dominanza, poi sostituire, semplificare e rimuovere il codice morto.
- Recuperare `if`, `if` con `else`, `while` e `do while` dal grafo del flusso di controllo con post-dominatori e archi all'indietro.
- Spiegare la moltiplicazione per `0x66666667` come una divisione per 10 e dimostrare l'identità.
- Leggere riga per riga lo pseudocodice di Ghidra per le stesse funzioni e indicare l'istruzione, o l'ipotesi, dietro ogni differenza.

## Il problema

Hai chiesto a rea lo pseudocodice di `percent_change` in `ledger-x86_64-O1.o`. Ghidra 12.1.4 ha risposto in circa dieci secondi:

```c
undefined1  [16] percent_change(int param_1,int param_2,ulong param_3)

{
  long lVar1;
  undefined1 auVar2 [16];
  undefined1 auVar3 [16];
  
  if (param_1 != 0) {
    lVar1 = (long)((param_2 - param_1) * 100);
    auVar3._0_8_ = lVar1 / (long)param_1 & 0xffffffff;
    auVar3._8_8_ = lVar1 % (long)param_1 & 0xffffffff;
    return auVar3;
  }
  auVar2._8_8_ = 0;
  auVar2._0_8_ = param_3;
  return auVar2 << 0x40;
}
```

Il sorgente è lungo quattro righe. Prende due valori `int` e restituisce un `int`. Ghidra riporta un valore di ritorno di 16 byte e un terzo parametro che il sorgente non ha. I sedici byte di codice macchina sono corretti e Ghidra li ha decodificati tutti correttamente. La firma è un'ipotesi, e nulla nel testo la segnala come tale.

rea restituisce questo testo come risultato `procedure_pseudo_code` e vi associa una limitazione. La limitazione dice "Pseudocode is Ghidra decompiler output, not original source and not text-equivalent to Hopper output". Lo strumento `compare_functions` confronta lo pseudocodice come righe di testo. Il suo stesso record di dimensione dice "Assembly is opaque provider text" e che la normalizzazione delle rilocazioni non è disponibile. rea non può guardare dentro il testo, e nemmeno un agent che si limita a leggerlo.

Il record DX-Ball di rea mostra il costo. Il primo risultato del decompilatore era `FUN_00406400(void)` che chiamava `__ftol()`. La vista delle istruzioni mostrava un input sullo stack e un'espressione x87. L'agent è andato avanti solo perché le due viste non concordavano.

Questa lezione costruisce la derivazione che il decompilatore nasconde. Parti dalle 56 istruzioni che la lezione 33 ha decodificato, le porti in una IR, le rinomini in SSA, le semplifichi e le strutturi. Poi affianchi il tuo pseudocodice a quello di Ghidra per `percent_change`, `grade` e `total`, e giustifichi ogni differenza. I test compilano il tuo output con clang e lo eseguono contro il sorgente su una griglia di input.

```figure
lifting-stages-percent-change
```

## La fixture e l'oracolo

`code/fixtures/ledger.c` è la fixture condivisa di questa parte del corso:

```c
int percent_change(int before, int after) {
    if (before == 0) return 0;
    return (after - before) * 100 / before;
}

int grade(int score) {
    switch (score / 10) {
    case 10:
    case 9: return 4;
    case 8: return 3;
    case 7: return 2;
    case 6: return 1;
    default: return 0;
    }
}

int total(const int *values, int count) {
    int sum = 0;
    for (int i = 0; i < count; i++) sum += values[i];
    return sum;
}
```

Anche `grade_label` è nel file e nell'oggetto, e la demo porta in IR anche quella. Le tre funzioni qui sopra sono quelle che questa lezione mette alla prova.

L'oggetto è stato compilato con `clang -target x86_64-unknown-linux-gnu -O1 -fno-asynchronous-unwind-tables -c ledger.c`. L'oggetto `-O0` gli sta accanto per la sezione sugli slot dello stack. `code/fixtures/README.md` elenca entrambi i comandi, lo SHA-256 di ciascun oggetto e il comando rea che ha prodotto le fixture di Ghidra. La compilazione è riproducibile byte per byte con la toolchain fissata.

L'oracolo per il decoder è `llvm-objdump -d -r`. Il suo testo per entrambi gli oggetti è salvato in `ledger-x86_64-O1.objdump.txt` e `ledger-x86_64-O0.objdump.txt`. Un test legge quei file e confronta ogni istruzione per indirizzo, per byte e per testo AT&T. Questo copre tutte le 56 istruzioni a `-O1` e ogni istruzione a `-O0`. Quando `llvm-objdump` è installato nel percorso fissato, un secondo test lo esegue dal vivo e confronta di nuovo.

Ecco `percent_change` come lo stampa l'oracolo:

```text
0000000000000000 <percent_change>:
       0: 85 ff                        	testl	%edi, %edi
       2: 74 09                        	je	0xd <percent_change+0xd>
       4: 29 fe                        	subl	%edi, %esi
       6: 6b c6 64                     	imull	$0x64, %esi, %eax
       9: 99                           	cltd
       a: f7 ff                        	idivl	%edi
       c: c3                           	retq
       d: 31 c0                        	xorl	%eax, %eax
       f: c3                           	retq
```

## Fase 1: dai byte alle istruzioni

La lezione 33 ha costruito il decoder. Questa lezione ne tiene una piccola copia, così il codice gira da solo. La copia copre esattamente gli opcode che clang ha emesso per `ledger.c` a `-O0` e `-O1`. Per qualsiasi altra cosa solleva `DecodeError` con l'indirizzo e il byte dell'opcode.

Il decoder segue l'ordine dei byte dell'Intel SDM, Volume 2, sezione 2.1. Prima i prefissi, poi l'opcode, poi ModR/M, poi SIB, poi lo spiazzamento (displacement), poi l'immediato. La sezione 2.2.1 aggiunge il prefisso REX, un byte da `0x40` a `0x4F`, che deve stare subito prima dell'opcode. REX.W seleziona un operando a 64 bit, REX.R estende il campo `reg`, REX.X estende l'indice SIB e REX.B estende `r/m` o la base SIB. La sezione 2.1.3 definisce i tre campi ModR/M `mod`, `reg` e `r/m`, e i tre campi SIB `scale`, `index` e `base`. In modalità 64 bit, `mod = 00` con `r/m = 101` indica uno spiazzamento a 32 bit relativo all'istruzione successiva (sezione 2.2.1.6).

| Byte dell'opcode | Forma | Esempio dalla fixture |
|---|---|---|
| `01 29 31 39 85 89` | `op Ev, Gv` | `29 fe` `subl %edi, %esi` |
| `03 2b 3b 8b 8d` | `op Gv, Ev` | `03 04 97` `addl (%rdi,%rdx,4), %eax` |
| `63` con REX.W | `movsxd Gv, Ev` | `48 63 c7` `movslq %edi, %rax` |
| `69` e `6b` | `imul Gv, Ev, imm` | `48 69 c0 67 66 66 66` |
| `83 /0 /5 /7` | `add sub cmp Ev, imm8` | `83 c1 fa` `addl $-0x6, %ecx` |
| `c1 /5 /7` | `shr sar Ev, imm8` | `48 c1 f9 22` `sarq $0x22, %rcx` |
| `f7 /7` | `idiv Ev` | `f7 ff` `idivl %edi` |
| `ff /0 /4` | `inc Ev`, `jmp Ev` | `48 ff c2` `incq %rdx` |
| `70` to `7f`, `eb`, `e8` | `jcc rel8`, `jmp rel8`, `call rel32` | `74 09` `je 0xd` |
| `99`, `c3`, `90`, `0f 1f` | `cltd`, `retq`, `nop` | `66 0f 1f 44 00 00` `nopw (%rax,%rax)` |

Il `leaq (%rip), %rcx` a `grade+0x23` è lungo sette byte con spiazzamento zero. L'oggetto porta una rilocazione `R_X86_64_PC32.rodata+0x10` all'offset `0x36`, il campo dello spiazzamento. Il lifter la risolve nella fase 3.

## Fase 2: blocchi e dominatori

Un blocco base (basic block) è una sequenza di istruzioni con un solo ingresso in alto e una sola uscita in basso. È la definizione di Allen (1970), e ogni articolo sui decompilatori la riprende. `build_blocks()` raccoglie i leader: l'ingresso della funzione, ogni destinazione di salto dentro la funzione e ogni indirizzo che segue un salto o un ritorno. Ogni blocco ottiene i successori dalla sua ultima istruzione. Un salto condizionale ha due successori e un `jmp` ne ha uno. Un `ret` non ne ha, e un blocco che termina con un'istruzione ordinaria prosegue nel leader successivo.

`total` a `-O1` ha cinque blocchi:

| Blocco | Istruzioni | Successori |
|---|---|---|
| `0x40` | `testl %esi, %esi` poi `jle 0x5c` | `0x5c`, `0x44` |
| `0x44` | `movl %esi, %ecx`, `xorl %edx, %edx`, `xorl %eax, %eax`, `nopw` | `0x50` |
| `0x50` | `addl (%rdi,%rdx,4), %eax`, `incq %rdx`, `cmpq %rdx, %rcx`, `jne 0x50` | `0x50`, `0x5b` |
| `0x5b` | `retq` | uscita |
| `0x5c` | `xorl %eax, %eax` poi `retq` | uscita |

`immediate_dominators()` è l'algoritmo iterativo di Cooper, Harvey e Kennedy (2001). Percorre i blocchi in ordine postordine inverso e interseca i dominatori dei predecessori già elaborati finché nulla cambia. Su grafi così piccoli finisce in due passate. Per `total` dice che `0x44` domina `0x50`. Dice anche che `0x50` domina se stesso tramite l'arco all'indietro, ed è così che la fase 8 trova il ciclo.

La stessa funzione viene eseguita altre due volte. `dominance_frontiers()` la usa per la SSA nella fase 5. `post_dominators()` la esegue sul grafo invertito con un nodo di uscita virtuale per trovare i punti di giunzione nella fase 8.

## Fase 3: portare le istruzioni in una piccola IR

L'IR ha sei tipi di istruzione: `Assign`, `Store`, `Branch`, `Jump`, `IndirectJump` e `Return`. Le espressioni sono costanti, variabili, operazioni binarie con una larghezza, cast (`sext`, `zext`, `trunc`) e load. Esistono altre cinque forme che servono solo per essere semplificate più avanti: `Flags`, `Cond`, `Concat`, `SignFill` e `Symbolic`.

I registri sono variabili battezzate con il nome della loro famiglia a 64 bit. Una scrittura su `%eax` è un `Assign` a `rax` con larghezza 32, e una lettura di `%eax` è una lettura di `rax` a larghezza 32. In modalità 64 bit una scrittura a 32 bit estende con zeri l'intero registro, quindi una lettura successiva a 64 bit dello stesso valore è uno `zext`. Il lifter non conosce la definizione che raggiunge l'uso, quindi registra la larghezza di lettura e lascia che sia la SSA a inserire il cast nella fase 5.

| Istruzione | Istruzioni IR |
|---|---|
| `subl %edi, %esi` | `flags = cmp(esi, edi)` poi `esi = esi - edi` |
| `testl %edi, %edi` | `flags = test(edi, edi)` |
| `je 0xd` | `if je(flags) goto 0xd else goto 0x4` |
| `xorl %eax, %eax` | `eax = 0` |
| `cltd` | `edx = signfill(eax)` |
| `idivl %edi` | `dividend = edx:eax`, `eax = dividend / edi`, `edx = dividend % edi` |
| `movslq %edi, %rax` | `rax = sext64(edi)` |
| `sarq $0x22, %rcx` | `rcx = rcx >>s 34` |
| `shrq $0x3f, %rax` | `rax = rax >>u 63` |
| `addl (%rdi,%rdx,4), %eax` | `flags = add(eax, load32(rdi + rdx * 4))` poi `eax = eax + load32(rdi + rdx * 4)` |
| `leaq (%rip), %rcx` con la sua rilocazione | `rcx = &.rodata+0x14` |
| `pushq %rbp`, `movq %rsp, %rbp`, `subq $0x10, %rsp`, `popq %rbp` | niente, gestione del frame |
| `retq` | `return rax` |

### I flag sono una variabile

Ogni istruzione che imposta i codici di condizione scrive una sola variabile chiamata `flags`, e ogni salto condizionale la legge. Un `cmp a, b` scrive `cmp(a, b)`, un `test a, b` scrive `test(a, b)` e `sub` scrive la stessa forma `cmp` come effetto collaterale. Un `jcc` diventa `Branch(Cond(cc, flags), target, fallthrough)`. È il codice di condizione a decidere l'operatore di confronto quando i due si incontrano nella fase 6:

| Codice | Dopo `cmp(a, b)` | Dopo `test(a, a)` |
|---|---|---|
| `je` | `a == b` | `a == 0` |
| `jne` | `a != b` | `a != 0` |
| `jl`, `jge`, `jle`, `jg` | con segno `<`, `>=`, `<=`, `>` | confronto con segno con 0 |
| `jb`, `jae`, `jbe`, `ja` | senza segno `<`, `>=`, `<=`, `>` | confronto senza segno con 0 |

`xorl %eax, %eax` viene portato direttamente in `eax = 0`. I flag che imposta sono scritti come flag in stile `add` che nessun salto della fixture legge. L'idioma `xor` conta in `grade`, dove Ghidra lo ha perso.

### cltd e idiv

`cltd` riempie `%edx` con il bit di segno di `%eax`. `idivl %edi` divide la coppia a 64 bit `%edx:%eax` per `%edi`, mette il quoziente in `%eax` e il resto in `%edx`. Il lifter scrive prima la coppia in un temporaneo chiamato `dividend`. L'istruzione del resto legge così il vecchio `%eax` e non il quoziente appena calcolato. In SSA la metà alta compare come `signfill` della metà bassa. Il semplificatore riduce la coppia alla metà bassa, e la divisione diventa una `/` a 32 bit.

### Slot dello stack a -O0

A `-O0` clang tiene ogni variabile locale nel frame. `percent_change` salva `%edi` in `-0x8(%rbp)` e `%esi` in `-0xc(%rbp)`, poi li rilegge a ogni uso. Il lifter cerca `pushq %rbp` seguito da `movq %rsp, %rbp`. Dopo quel prologo, un operando di memoria con base `%rbp`, senza indice e con uno spiazzamento diventa una variabile chiamata `local_<hex>`. `-0x8(%rbp)` è `local_8`, `-0xc(%rbp)` è `local_c`.

Le istruzioni del frame in sé non producono IR, e nemmeno `subq` e `addq` su `%rsp`. Ogni altro operando di memoria resta un `Load` o uno `Store`.

### Rilocazioni

Il `leaq (%rip), %rcx` in `grade` ha spiazzamento zero nel file. La rilocazione all'offset `0x36` dice `R_X86_64_PC32.rodata+0x10`. Il linker scriverà `S + A - P` nel campo. `S` è l'indirizzo di `.rodata`, `A` è l'addendo `0x10` e `P` è l'indirizzo del campo. L'istruzione calcola poi `next_ip + disp = (P + 4) + S + A - P = S + A + 4`.

Il lifter applica la stessa aritmetica senza un linker. L'offset di destinazione è l'addendo più la distanza dal campo alla fine dell'istruzione, `0x10 + 4 = 0x14`. L'IR dice `rcx = &.rodata+0x14`, e la tabella lì contiene i cinque valori `int` `1, 2, 3, 4, 4`.

## Fase 4: parametri dalla convenzione di chiamata

La System V AMD64 psABI, sezione 3.2.3, passa gli argomenti di classe INTEGER in `%rdi`, `%rsi`, `%rdx`, `%rcx`, `%r8`, `%r9`, in quest'ordine. Il risultato torna in `%rax` e poi in `%rdx`. La sezione 3.2.1 dice che `%rbp`, `%rbx` e da `%r12` a `%r15` appartengono al chiamante e devono essere preservati. Tutto il resto appartiene al chiamato.

`collect_params()` applica una sola regola: un registro argomento letto prima di qualsiasi scrittura nella funzione è un parametro. Il registro più alto fra questi fissa il conteggio, quindi una funzione che legge `%rsi` e mai `%rdi` ha comunque due parametri. `percent_change` legge `%edi` e `%esi`, quindi ha `param_1` e `param_2`. `grade` legge solo `%edi`. `total` legge `%rdi` come base a 64 bit e `%esi` come conteggio a 32 bit.

Ora il `param_3` di Ghidra ha una spiegazione. `idivl` scrive `%rdx`, e la psABI ammette un ritorno INTEGER a 128 bit in `%rax:%rdx`. In un file oggetto non c'è un chiamante che dica quanto è largo il valore di ritorno. Ghidra ha tenuto entrambi i registri come valore di ritorno.

Sul percorso dello zero, `xorl %eax, %eax` scrive solo `%eax`. Ghidra ha letto lì `%rdx` come input della funzione, e quell'input è diventato `param_3`. Le istruzioni sono giuste. La firma è un'ipotesi sulle parti che le istruzioni lasciano aperte.

## Fase 5: SSA, un nome per definizione

Dopo il lifting, `grade` scrive `rax` quattro volte e `rcx` tre volte. Cytron, Ferrante, Rosen, Wegman e Zadeck (1991) definiscono la forma static single assignment. Ogni variabile è assegnata esattamente una volta, e le funzioni phi nei punti di giunzione scelgono fra le definizioni che li raggiungono. La loro costruzione ha due passi. La sezione 5.1 posiziona le funzioni phi usando le frontiere di dominanza, e la sezione 5.2 rinomina ogni definizione e ogni uso con una visita dell'albero dei dominatori. `insert_phis()` e `rename()` seguono quelle due sezioni.

L'elenco SSA di `total` mostra cosa produce la costruzione:

```text
block 0x44 -> 0x50
  ecx_1 = esi_0
  edx_1 = 0
  eax_1 = 0
block 0x50 -> 0x50, 0x5b
  eax_2 = phi(0x44: eax_1, 0x50: eax_3)
  rdx_2 = phi(0x44: edx_1, 0x50: rdx_3)
  flags_2 = phi(0x44: flags_1, 0x50: flags_5)
  flags_3 = add(eax_2, load32(rdi_0 + rdx_2 * 4))
  eax_3 = eax_2 + load32(rdi_0 + rdx_2 * 4)
  flags_4 = inc(rdx_2, 1)
  rdx_3 = rdx_2 + 1
  flags_5 = cmp(zext64(ecx_1), rdx_3)
  if jne(flags_5) goto 0x50 else goto 0x5b
```

La versione 0 di un registro è il suo valore all'ingresso. `esi_0` e `rdi_0` sono i parametri. L'intestazione del ciclo `0x50` ha due predecessori, il blocco di preparazione e se stessa, quindi ogni variabile con una definizione nel ciclo ottiene lì una phi. La phi `flags_2` è morta in partenza. La SSA minimale la inserisce perché `flags` ha definizioni in entrambi i predecessori, e la fase 6 la rimuove perché nessuno la legge.

Il passo di rinomina sistema anche le larghezze. `edx_1 = 0` è una definizione a 32 bit e `rdx_3 = rdx_2 + 1` è a 64 bit, quindi la phi `rdx_2` prende la larghezza maggiore. La lettura di `%rcx` in `cmpq %rdx, %rcx` è a 64 bit mentre la sua definizione `ecx_1 = esi_0` è a 32 bit, quindi l'uso diventa `zext64(ecx_1)`. Ogni cast nello pseudocodice finale nasce da questa regola.

La parte "lite" è l'uscita dalla SSA. `coalesce_webs()` unisce ogni phi con i suoi argomenti in una sola variabile, chiamata web, e le dà un solo nome. Funziona per le forme che un compilatore emette per queste funzioni. Può rompersi con le copie parallele, dove due phi in una stessa giunzione si scambiano i valori, e la lezione non gestisce quel caso. La sezione 7 di Cytron descrive l'uscita generale tramite colorazione.

## Fase 6: semplificare, sostituire, rimuovere il codice morto

`optimize()` ripete tre passate finché nulla cambia. Il semplificatore riscrive le espressioni dal basso verso l'alto con queste regole:

| Prima | Dopo |
|---|---|
| `Cond(je, cmp(a, b))` | `a == b`, e lo stesso per gli altri nove codici |
| `Cond(jle, test(a, a))` | `a <= 0` |
| `x + (-6)` | `x - 6` |
| `trunc32(zext64(x))` dove `x` è a 32 bit | `x` |
| `trunc32(a + b)` su operandi a 64 bit | `trunc32(a) + trunc32(b)` |
| `(signfill(x): x) / d` | `x / d` a larghezza 32 |
| `load32(base + idx * 4)` | `base[idx]` |
| `trunc32(p >>s 34) + trunc32(p >>u 63)` con `p = sext64(x) * 0x66666667` | `x / 10` |

La sostituzione in avanti sposta una definizione nel suo unico uso. La regola ha tre condizioni. L'uso è nello stesso blocco. L'uso è un'istruzione e non una phi. Quando la definizione contiene un load, nessuno store o chiamata sta fra la definizione e l'uso. Una costante o un indirizzo di sezione viene sostituito ovunque tranne dentro una phi, perché l'argomento di una phi deve restare una variabile per il web.

La rimozione del codice morto cancella un assegnamento o una phi la cui destinazione non ha usi e la cui espressione non contiene chiamate. L'ordine delle passate conta. In `percent_change` il resto `edx_2 = dividend_1 % edi_0` è morto, quindi se ne va per primo. Resta `edx_1 = signfill(eax_1)` con un solo uso, che viene sostituito in `dividend_1 = edx_1:eax_1`.

La regola della coppia riduce poi `signfill(eax_1):eax_1` a `eax_1`, e la divisione diventa `eax_1 / edi_0`. Ora `eax_1 = esi_1 * 100` ha un solo uso, ed `esi_1 = esi_0 - edi_0` ha un solo uso, ed entrambi si spostano nell'istruzione di ritorno. Le definizioni di `flags` sono state sostituite nelle condizioni dei salti e scompaiono. Quattro istruzioni diventano una riga:

```c
return (param_2 - param_1) * 100 / param_1;
```

### La moltiplicazione per 0x66666667

`grade` divide il punteggio per 10, e clang non emette alcuna `idiv`. Emette `imulq $0x66666667, %rax, %rax`, poi `sarq $0x22, %rcx` su una copia, poi `shrq $0x3f, %rax`, poi somma i due. Granlund e Montgomery, "Division by Invariant Integers using Multiplication" (PLDI 1994), descrivono il metodo. Il compilatore sceglie un moltiplicatore `m` e uno shift `s`. Per ogni `x` nell'intervallo, `(x * m) >> s` deve essere uguale a `x / d`.

Qui `m = 0x66666667 = 1717986919` e `s = 34`. L'aritmetica torna: `2^34 / 10 = 1717986918.4`, e il soffitto è `1717986919`. L'errore è `m * 10 - 2^34 = 6`. Perché l'identità valga per ogni `x` a 32 bit, l'errore per `2^31` deve restare sotto `2^34`, quindi l'errore deve essere al massimo 8. Sei è al massimo otto, quindi `(x * m) >> 34` è uguale a `floor(x / 10)` per ogni `int` non negativo.

Per `x` negativo il floor arrotonda allontanandosi da zero, mentre il C arrotonda verso zero. `shrq $0x3f` estrae il bit di segno del prodotto, che vale 1 esattamente quando `x` è negativo. Sommarlo corregge l'arrotondamento.

`magic_divisor(m, s)` verifica una coppia candidata. Calcola `d` come quoziente intero di `2^s` per `m` e prova `d` e `d + 1`. Accetta un `d` solo quando `m` è uguale al soffitto di `2^s / d` e il limite d'errore vale. Lo stesso moltiplicatore con `s = 33` dà `d = 5`, che è corretto, perché `0x66666667` è anche il soffitto di `2^33 / 5`. Un test verifica l'identità contro `c_div(x, 10)` su 2.406 valori, compresi entrambi gli estremi dell'intervallo `int`.

Con il riconoscimento attivo, `grade` si legge `ecx_1 = param_1 / 10 - 6;`. Con il riconoscimento disattivato, la demo stampa la forma grezza:

```c
rax_1 = (long)param_1 * 0x66666667;
ecx_1 = (int)(rax_1 >> 34) + (int)((unsigned long)rax_1 >> 63) - 6;
```

Entrambe compilano ed entrambe calcolano gli stessi valori. Tieni l'interruttore. Quando leggi codice di un compilatore che non hai studiato, la forma grezza è quella onesta.

## Fase 7: tipi dall'uso

Il codice macchina ha larghezze e non ha tipi. `infer_types()` trasforma tre tipi di indizio in tipi C. Un web le cui definizioni sono larghe 32 bit è `int`, e un web a 64 bit è `long`. Un web che è la base di un accesso a elemento `base[idx]` con elementi da 4 byte è `int *`. Il tipo puntatore si propaga lungo le copie e le phi, quindi `local_8 = param_1` a `-O0` rende entrambi `int *`. Il tipo di ritorno è la larghezza del valore nelle istruzioni `return`.

Il risultato per `total` è `int total(int *param_1, int param_2)`. Ghidra ha scritto `int total(long param_1,uint param_2)`. Entrambi sono coerenti con le istruzioni. Il lifter ha usato il load scalato come indizio di puntatore. Ghidra ha tenuto la larghezza del registro e ha scritto l'accesso come `*(int *)(param_1 + uVar2 * 4)`. Nessuno dei due vede `const`, e nessuno dei due distingue `int *` da `unsigned *`.

Lee, Avgerinos e Brumley (TIE, NDSS 2011) inquadrano il recupero dei tipi come risoluzione di vincoli su un reticolo. Il risultato è un limite superiore e uno inferiore invece di un'unica ipotesi. Noonan, Loginov e Cok (Retypd, PLDI 2016) aggiungono polimorfismo e ricorsione. Riportano un recall del 98 per cento sulle annotazioni di puntatori `const` a partire dagli idiomi che il compilatore lascia dietro di sé. Questa lezione usa le due regole più economiche di quel filone e dice cosa non riescono a vedere.

L'aritmetica senza segno resta nelle espressioni e non nei tipi delle variabili. `ja` dopo `cmpl $0x4, %ecx` si stampa come `(unsigned int)ecx_1 > 4`, e `shrq` si stampa come `(unsigned long)rax_1 >> 63`. Le variabili restano con segno, così chi legge vede il valore del registro e l'unico punto in cui l'istruzione lo tratta come senza segno.

## Fase 8: strutturazione dal grafo

Cifuentes (1994), capitolo 6, confronta le regioni del grafo con le forme di un linguaggio ad alto livello. Prima i cicli (6.6.1), poi i condizionali a due vie (6.6.2), poi quelli a n vie (6.6.3). Yakdan, Eschweiler, Gerhards-Padilla e Smith (NDSS 2015) prendono l'altra strada. Ricavano la condizione sotto cui ogni nodo viene eseguito e costruiscono la struttura da quelle condizioni, senza forme fisse. La motivazione è una misura. Hex-Rays su un campione ha prodotto 1.571 istruzioni `goto` in 49.514 righe, una ogni 32 righe, e la loro strutturazione non ne ha prodotte nessuna su 1.530 funzioni di coreutils.

`structure()` è un piccolo esponente della prima famiglia. Ha bisogno di due fatti dalla fase 2. Il post-dominatore immediato di un blocco che termina con un `Branch` è la giunzione del condizionale. Un arco all'indietro è un arco verso un blocco che domina la sua sorgente. Il ciclo naturale è l'insieme dei blocchi che raggiungono la sorgente dell'arco all'indietro senza passare dall'intestazione.

Per un `Branch` con giunzione `j`:

- Se `j` è la destinazione del salto, emetti `if (!cond) { regione del fallthrough }` e continua da `j`.
- Se `j` è il fallthrough, emetti `if (cond) { regione della destinazione }` e continua da `j`.
- Se `j` è l'uscita della funzione, entrambi i rami ritornano. Emetti il ramo più piccolo come `if (cond) {... }` e l'altro ramo dopo di esso, senza `else`. È il ritorno anticipato in `percent_change` e `total`.
- Altrimenti emetti `if (cond) { destinazione } else { fallthrough }` e continua da `j`. È il caso di `percent_change` a `-O0`, dove entrambi i rami scrivono `local_4` e si incontrano nell'epilogo.

Per l'intestazione di un ciclo:

- Se l'intestazione termina con un `Branch` con un successore fuori dal ciclo, emetti `while (cond) { corpo }`. `total` a `-O0` ha questa forma: l'intestazione confronta `local_14` con `local_c` ed esce con `jge`.
- Se l'intestazione è anche il blocco con l'arco all'indietro, oppure esce il latch, emetti `do { corpo } while (cond);`. `total` a `-O1` ha questa forma: il blocco `0x50` somma, incrementa, confronta e salta a se stesso.

Un `IndirectJump` termina un blocco senza successori. `grade` a `-O0` ha una vera jump table, `jmpq *%rax` attraverso cinque offset relativi in `.rodata+0x0`, e la lezione 33 risolve quelle destinazioni. Qui il lifter stampa una nota. Quattro blocchi a `0x76`, `0x7f`, `0x88` e `0x91` sono raggiunti solo tramite il salto indiretto e non sono stati portati in IR. Il laboratorio pratico aggiunge lo `switch`.

### Cosa ha fatto -O1 allo switch

A `-O1` clang non ha tenuto una jump table per `grade`. Ha calcolato `score / 10 - 6` e confrontato il risultato con 4 come numero senza segno. Poi ha caricato il valore di ritorno da una tabella di cinque `int` a `.rodata+0x14`. Il confronto senza segno è una sola istruzione che copre sia `score / 10 < 6` sia `score / 10 > 10`. Una differenza negativa è un grande valore senza segno, quindi fallisce lo stesso controllo.

La tabella contiene `1, 2, 3, 4, 4` per i quozienti da 6 a 10. Lo `switch` con cinque istruzioni `return` è diventato un `if` e una lettura di array. Il lifter emette esattamente questo, e chiama la tabella `lookup_14` dal suo offset di sezione.

La lunghezza della tabella è un'euristica. `table_values()` legge dall'inizio della tabella fino al successivo offset di `.rodata` a cui fa riferimento una qualsiasi rilocazione di `.text`, oppure fino alla fine della sezione. In questo oggetto il successivo offset referenziato è `0x28`, la tabella di `grade_label`, quindi `lookup_14` ha `(0x28 - 0x14) / 4 = 5` elementi. Il confronto senza segno con 4 concorda. Nemmeno Ghidra conosce la lunghezza. Ha scritto `*(uint *)(&DAT_001000b4 + (ulong)uVar2 * 4)`, un indirizzo in byte più uno scostamento, e ha lasciato al lettore il compito di cercare i cinque valori.

## Fianco a fianco con Ghidra

La demo stampa ogni coppia. Il testo di Ghidra viene da `code/fixtures/ghidra/*.json`, i record Evidence che rea ha restituito il 2026-10-14. Il comando era `npx -y rea-agents@6.5.0 decompile ledger-x86_64-O1.o <function> --provider ghidra --format json`. Ogni record porta `confidence: observed` e `authority: shipped-artifact`. Il testo è osservato. Le affermazioni dentro il testo sono derivate, e i record non dicono quali.

### percent_change

```text
lifter                                         | ghidra
-----------------------------------------------+-----------------------------------------------
int percent_change(int param_1, int param_2)   | undefined1  [16] percent_change(int param_1,int param_2,ulong param_3)
{                                              | {
  if (param_1 == 0) {                          |   long lVar1;
    return 0;                                  |   undefined1 auVar2 [16];
  }                                            |   undefined1 auVar3 [16];
  return (param_2 - param_1) * 100 / param_1;  |   if (param_1 != 0) {
}                                              |     lVar1 = (long)((param_2 - param_1) * 100);
                                               |     auVar3._0_8_ = lVar1 / (long)param_1 & 0xffffffff;
                                               |     auVar3._8_8_ = lVar1 % (long)param_1 & 0xffffffff;
                                               |     return auVar3;
                                               |   }
                                               |   auVar2._8_8_ = 0;
                                               |   auVar2._0_8_ = param_3;
                                               |   return auVar2 << 0x40;
                                               | }
```

| Differenza | Istruzione o ipotesi |
|---|---|
| Tipo di ritorno `undefined1 [16]` contro `int` | Ipotesi. `idivl` scrive `%rax` e `%rdx`, e nessun chiamante fissa la larghezza del ritorno. Sono stati tenuti entrambi i registri. |
| `param_3` | Ipotesi che discende dalla prima. Sul percorso dello zero si scrive solo `%eax`, quindi `%rdx` viene letto come input. |
| `lVar1 / (long)param_1 & 0xffffffff` contro `/ param_1` | Istruzione. `cltd` più `idivl` è una divisione a 64 bit di un valore a 32 bit con estensione del segno, troncata a 32 bit. Entrambi i testi la descrivono. Il nostro ha ridotto la coppia con la regola `signfill`. |
| `lVar1 % (long)param_1` mantenuto | Discende dal tipo di ritorno. Il resto in `%rdx` è morto nella nostra analisi e vivo in quella di Ghidra. |
| `if (param_1 != 0)` con il caso dello zero dopo | Ordine delle istruzioni. `je 0xd` salta al ritorno dello zero. Ghidra ha messo per primo il ramo di calcolo, noi abbiamo messo per primo il ramo più piccolo. Entrambi sono corretti. |
| `return auVar2 << 0x40` | Ipotesi. Un valore a 16 byte con `param_3` nella metà bassa, spostato nella metà alta, è il modo in cui il decompilatore esprime `%rax = 0` con `%rdx` sconosciuto. |

La versione riparata in `code/fixtures/ghidra/ledger-x86_64-O1.ghidra-repaired.c` modifica solo questa funzione, e il test la confronta con il sorgente su 81 coppie di input.

### grade

```text
lifter                                         | ghidra
-----------------------------------------------+-----------------------------------------------
static const int lookup_14[5] = {1, 2, 3, 4, 4}; | uint grade(int param_1)
int grade(int param_1)                         | {
{                                              |   uint uVar1;
  int eax_1;                                   |   uint uVar2;
  int ecx_1;                                   |   
                                               |   uVar2 = param_1 / 10 - 6;
  ecx_1 = param_1 / 10 - 6;                    |   uVar1 = -(param_1 >> 0x1f) ^ (uint)((ulong)((long)param_1 * 0x66666667) >> 0x3f);
  eax_1 = 0;                                   |   if (uVar2 < 5) {
  if ((unsigned int)ecx_1 <= 4) {              |     uVar1 = *(uint *)(&DAT_001000b4 + (ulong)uVar2 * 4);
    eax_1 = lookup_14[(unsigned long)(unsigned int)ecx_1]; |   }
  }                                            |   return uVar1;
  return eax_1;                                | }
}                                              |
```

| Differenza | Istruzione o ipotesi |
|---|---|
| `param_1 / 10 - 6` in entrambi | Istruzione. Entrambi hanno riconosciuto l'idioma `0x66666667`. |
| `uVar1 = -(param_1 >> 0x1f) ^ (uint)(... >> 0x3f)` contro `eax_1 = 0` | Istruzione `xorl %eax, %eax` a `grade+0x1a`. Il registro è zero. Ghidra ha espresso lo `xor` come il segno di `param_1` in or esclusivo con il bit di segno del prodotto, due scritture dello stesso bit, e non le ha annullate. Il valore è 0 per ogni `int`, e il test lo dimostra su 141 punteggi. Chi si fida del testo crede che il valore predefinito dipenda dal punteggio. |
| `uVar2 < 5` contro `(unsigned int)ecx_1 <= 4` | Istruzione `cmpl $0x4, %ecx` poi `ja`. Stessa condizione. Ghidra ha tipizzato `uVar2` come `uint`, noi facciamo il cast all'uso. |
| `*(uint *)(&DAT_001000b4 + (ulong)uVar2 * 4)` contro `lookup_14[...]` | Istruzione più rilocazione. Ghidra ha caricato l'oggetto con `.rodata` a `0x001000a0`, quindi `0x001000b4` è `.rodata + 0x14`. Ha applicato la rilocazione e ha tenuto un indirizzo in byte. Noi abbiamo dato un nome alla tabella e ne abbiamo letto i cinque valori. |
| Ritorno `uint` contro `int` | Ipotesi da entrambe le parti. Le istruzioni dicono solo 32 bit. |

### total

```text
lifter                                         | ghidra
-----------------------------------------------+-----------------------------------------------
int total(int *param_1, int param_2)           | int total(long param_1,uint param_2)
{                                              | {
  int eax_1;                                   |   int iVar1;
  int ecx_1;                                   |   ulong uVar2;
  long rdx_1;                                  |   
                                               |   if (0 < (int)param_2) {
  if (param_2 <= 0) {                          |     uVar2 = 0;
    return 0;                                  |     iVar1 = 0;
  }                                            |     do {
  ecx_1 = param_2;                             |       iVar1 = iVar1 + *(int *)(param_1 + uVar2 * 4);
  rdx_1 = 0;                                   |       uVar2 = uVar2 + 1;
  eax_1 = 0;                                   |     } while (param_2 != uVar2);
  do {                                         |     return iVar1;
    eax_1 = eax_1 + param_1[rdx_1];            |   }
    rdx_1 = rdx_1 + 1;                         |   return 0;
  } while ((unsigned long)(unsigned int)ecx_1 != rdx_1); | }
  return eax_1;                                |
}                                              |
```

| Differenza | Istruzione o ipotesi |
|---|---|
| `int *param_1` contro `long param_1` | Inferenza da parte nostra a partire da `addl (%rdi,%rdx,4), %eax`. Ghidra ha tenuto la larghezza. |
| `uint param_2` e `(int)param_2` contro `int param_2` | Ghidra ha scelto senza segno perché `cmpq %rdx, %rcx` confronta il conteggio esteso con zeri. Noi abbiamo tenuto `int` e fatto il cast al confronto. |
| `do { } while` in entrambi | Istruzione `jne 0x50` dal blocco a se stesso. Il compilatore ha ruotato il ciclo. L'oggetto `-O0` mantiene il `while`. |
| `ecx_1 = param_2` mantenuto contro `param_2 != uVar2` | La nostra regola di sostituzione resta dentro un solo blocco. La copia `movl %esi, %ecx` è nel blocco di preparazione e il confronto è nel ciclo, quindi la variabile resta. Ghidra l'ha propagata. |
| `(unsigned long)(unsigned int)ecx_1` | Istruzione. `movl %esi, %ecx` estende con zeri, e il confronto a 64 bit legge l'intero registro. |

Il test di comportamento compila il testo di Ghidra per `grade` e `total` senza modifiche. Aggiunge due righe `typedef` e una definizione di `DAT_001000b4` dai venti byte a `.rodata+0x14`. Entrambe le funzioni coincidono con il sorgente sulla griglia.

## Cosa dice la ricerca sulla lettura dello pseudocodice

LLM4Decompile (EMNLP 2024) ha misurato Ghidra da solo al 20,12 per cento di rieseguibilità su HumanEval-Decompile. Circa una funzione su cinque è stata ricompilata e ha superato le asserzioni che accompagnano il benchmark. Raffinando l'output di Ghidra con il loro modello da 6,7B, il valore è salito al 52,74 per cento. DecompileBench (Findings of ACL 2025) ha eseguito sei decompilatori industriali e sei approcci basati su LLM su 23.400 funzioni di 130 programmi. Gli output degli LLM si leggevano meglio e avevano una correttezza funzionale inferiore del 52,2 per cento.

Liu, Raff e Micinski (arXiv 2609.05370, settembre 2026) spiegano il divario. Hanno usato 300 funzioni di librerie GitHub e 287 funzioni legate a CVE. Il modello di raffinamento più forte ha portato il tasso di compilazione di Ghidra dal 75 al 90 per cento mentre il tasso di corrispondenza comportamentale scendeva dal 74 al 62 per cento. Candidati che superavano ogni test del benchmark divergevano comunque su input generati con il fuzzing. Succedeva nel 4,9 per cento dei casi su otto sistemi, e fino al 13 per cento per un sistema. Fino a un decimo delle vulnerabilità divulgate spariva dal codice raffinato.

La causa che individuano è semplice. Campi, tipi, chiamati e guardie inventati hanno sostituito le incognite visibili che il decompilatore aveva lasciato nel testo.

È per questo che il lifter stampa `(unsigned long)(unsigned int)ecx_1` invece di un nome più grazioso. Stampa una nota invece di uno `switch` per il salto non risolto, e `lookup_14` invece di un'etichetta che un modello inventerebbe. Ogni riga ha una derivazione che puoi leggere in `code/main.py`. Il `undefined1 [16]` di Ghidra è brutto e onesto. La pulita `int percent_change(int, int)` di un modello di raffinamento è giusta per la ragione sbagliata. Lo stesso modello produrrà una firma pulita ma sbagliata alla funzione successiva.

## Costruiscilo

Esegui la demo:

```bash
cd phases/13-tools-and-protocols/34-lifting-to-pseudocode
python3 code/main.py
```

La demo decodifica tutte e quattro le funzioni dell'oggetto `-O1` e confronta ogni istruzione con il testo `llvm-objdump` salvato. Per `percent_change`, `grade` e `total` stampa l'IR prima della SSA, l'elenco SSA con le funzioni phi e lo pseudocodice accanto al testo di Ghidra. Poi stampa `grade` con il riconoscimento della divisione disattivato, le versioni `-O0` di `percent_change`, `total` e `grade_label`, e un riepilogo:

```json
{
  "functions": ["grade", "grade_label", "percent_change", "total"],
  "instructions": 56,
  "blocks": {"percent_change": 3, "grade": 3, "total": 5, "grade_label": 4},
  "phis": {"percent_change": 0, "grade": 1, "total": 2, "grade_label": 1},
  "objdumpDifferences": 0
}
```

Leggi `code/main.py` in quest'ordine:

1. `read_object()` legge le intestazioni di sezione, la tabella dei simboli e le sezioni `.rela` di un oggetto rilocabile ELF64.
2. `decode_one()` e `render_att()` decodificano una istruzione e la stampano come fa `llvm-objdump`.
3. `build_blocks()`, `immediate_dominators()` e `dominance_frontiers()` costruiscono i fatti del grafo.
4. `lift_insn()` trasforma una istruzione in istruzioni IR e risolve le rilocazioni.
5. `insert_phis()` e `rename()` costruiscono la SSA e inseriscono i cast di larghezza.
6. `make_simplifier()`, `substitute_once()` e `remove_dead_code()` girano dentro `optimize()`.
7. `collect_params()`, `coalesce_webs()` e `infer_types()` danno nome e tipo ai web.
8. `structure()` con `post_dominators()` e `natural_loops()` emette il corpo C.
9. `lift_function()` mette insieme le fasi e `lift_all()` porta in IR un intero oggetto con le firme dei chiamati.

## Usalo

Per portare in IR una funzione del tuo oggetto, compilalo con `clang -target x86_64-unknown-linux-gnu -c` e chiama `lift_all(read_object(path))`. Quando il decoder solleva `DecodeError`, leggi il byte dell'opcode dal messaggio e cercalo nella mappa degli opcode dell'SDM. Poi aggiungi una voce alle tabelle in cima al file. Quando il lifter solleva un errore su un mnemonico, aggiungi una regola a `lift_insn()`. Quando lo strutturatore emette un `goto`, stampa il grafo con `IrPrinter` e decidi quale regola di forma manca. Ogni aggiunta è piccola, e ognuna è verificata contro `llvm-objdump` o clang dai test esistenti.

Quando Ghidra è installato, esegui rea sulla stessa funzione e affianca i due testi. Compila la tabella delle differenze prima di credere a uno dei due testi. Una differenza con un'istruzione dietro è una scelta di presentazione. Una differenza senza alcuna istruzione dietro è un'ipotesi, e l'ipotesi può stare da entrambe le parti.

## Laboratorio interattivo

### Laboratorio A: una funzione attraverso cinque fasi

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/34-lifting-to-pseudocode/code
python3 -q
```

Esegui:

```python
from main import *
obj = read_object(FIXTURES / "ledger-x86_64-O1.o")
lifted = lift_function(obj, "percent_change")
for insn in lifted.decoded: print(f"0x{insn.address:x}: {insn.raw.hex(' ')}  {insn.att()}")
print(lifted.ir_text)
print(lifted.ssa_text)
print(lifted.pseudocode)
```

Segui `%esi` da `subl %edi, %esi` a `esi_1 = esi_0 - edi_0` fino a `(param_2 - param_1)`. Il byte `fe` è il ModR/M di `subl`, con `mod = 11`, `reg = edi` e `r/m = esi`.

### Laboratorio B: l'idioma della divisione

```python
print(lift_function(obj, "grade", recognize_division=False).pseudocode)
print(magic_divisor(0x66666667, 34), magic_divisor(0x66666667, 33), magic_divisor(0x66666667, 31))
```

La prima riga stampa la moltiplicazione grezza e gli shift. La seconda stampa `10 5 None`. Ricava perché lo stesso moltiplicatore divide per 5 con uno shift in meno, e perché lo shift 31 non rispetta il limite d'errore.

### Laboratorio C: un nuovo oggetto ferma il decoder

Compila la fixture a `-O2` e portala in IR:

```bash
clang -target x86_64-unknown-linux-gnu -O2 -fno-asynchronous-unwind-tables -c fixtures/ledger.c -o "$TMPDIR/ledger-O2.o"
python3 -c 'from main import *; from pathlib import Path; import os; lift_all(read_object(Path(os.environ["TMPDIR"]) / "ledger-O2.o"))'
```

Il decoder si ferma a `0x56` con `opcode 81 is outside the fixture subset`. L'opcode `81` è la forma del gruppo 1 con un immediato a 32 bit. L'istruzione è `andl $0x7ffffff8, %edx`, e clang l'ha usata nel ciclo vettorizzato di `total`. Aggiungila accanto a `0x83` in `decode_one()`, rieseguì e annota quale opcode ti ferma dopo. Il sottoinsieme cresce una voce alla volta, e ogni voce è verificata contro `llvm-objdump`.

### Laboratorio D: il valore predefinito di Ghidra in grade

```python
print(ghidra_pseudocode("grade"))
for score in (-25, 0, 59, 60, 100, 115):
    sign = -(score >> 31)
    product_sign = ((score * 0x66666667) & ((1 << 64) - 1)) >> 63
    print(score, sign ^ product_sign)
```

Ogni riga stampa 0. L'espressione `uVar1` di Ghidra è corretta e illeggibile, e l'istruzione `xorl %eax, %eax` lo dice in due byte.

## Laboratorio pratico

Aggiungi il recupero dello `switch` per `grade` a `-O0`.

Requisiti:

- Leggi le cinque rilocazioni in `.rela.rodata` di `ledger-x86_64-O0.o`, ciascuna `R_X86_64_PC32.text+offset`, e calcola le cinque destinazioni dei case dalla tabella a `.rodata+0x0`.
- Aggiungi all'IR un terminatore `Switch` con l'espressione indice, l'elenco delle destinazioni e il default ricavato dal `ja` prima del load dalla tabella.
- Dai al blocco dello switch un successore per ogni destinazione, così dominatori, post-dominatori e SSA continuano a funzionare.
- Emetti `switch (local_10) { case 0:... }` con un `case` per destinazione e l'epilogo condiviso dopo la giunzione.
- Mantieni la nota per ogni salto indiretto di cui non riesci a delimitare la tabella.
- Compila il risultato con clang e confrontalo con il sorgente sulla griglia di punteggi dei test.

Il successo significa che `grade` a `-O0` e `grade` a `-O1` producono lo stesso output sulla griglia, con un solo `switch` e nessun `goto`.

## Laboratorio valutato

Cinque domande sulle fixture di questa lezione. Trova ogni risposta con il codice che hai costruito, poi scrivila in `code/lab_answers.json`. Scrivi i numeri come numeri o come stringhe esadecimali tipo `"0x40"`, e gli elenchi come liste JSON.

1. `t1`: i parametri che la convenzione di chiamata assegna a percent_change a -O1.
2. `t2`: le funzioni phi nella forma SSA di total a -O1.
3. `t3`: il divisore che magic_divisor trova per 0x66666667 con shift 34.
4. `t4`: l'ultima istruzione dello pseudocodice di percent_change a -O1, come una riga di testo.
5. `t5`: il tipo C recuperato di param_1 di total a -O1.

Controlla le tue risposte:

```bash
cd phases/13-tools-and-protocols/34-lifting-to-pseudocode
python3 code/lab.py
```

Il verificatore calcola ogni valore atteso da `code/main.py` sulle fixture salvate. Stampa `PASS`, `FAIL` o `TODO` per ogni compito e un punteggio, e termina con codice 0 solo quando tutti e cinque passano. `python3 code/lab.py my-answers.json` controlla un altro file. `code/tests/test_lab.py` dimostra che il verificatore accetta le risposte giuste e ne rifiuta una sbagliata.

### Guardalo in azione

La macchina [Inside a Decompiler](https://aiengineeringfromscratch.com/inside-a-decompiler?opt=O0) esegue questa lezione come pressa di lifting, perni dei tipi, dima di strutturazione e stampante, con l'IR, la SSA e lo pseudocodice che stampa `code/main.py`. Questo link apre l'oggetto `-O0`: tre slot dello stack diventano variabili locali e la dima chiude entrambe le ganasce per l'if/else.

## Artefatto

Questa lezione produce `outputs/skill-lifting-to-pseudocode.md`. Usalo per portare in IR una funzione con una derivazione per ogni riga e per compilare la tabella delle differenze rispetto al testo di un decompilatore. L'artefatto richiede il disassemblato di riferimento, le rilocazioni, la convenzione di chiamata, il controllo di compilazione, il confronto del comportamento e un verdetto per ogni riga che differisce.

## Verificalo

Esegui la demo e la suite deterministica:

```bash
cd phases/13-tools-and-protocols/34-lifting-to-pseudocode
python3 code/main.py
python3 -m unittest discover -s code/tests -v
```

La suite ha 25 test. La verifica dimostra che:

- il decoder concorda con il testo `llvm-objdump` salvato su ogni istruzione di entrambi gli oggetti, e con un `llvm-objdump` dal vivo quando è installato
- REX, ModR/M, SIB e l'offset del campo spiazzamento di `leaq (%rip), %rcx` sono decodificati come descrive l'SDM
- un opcode fuori dal sottoinsieme solleva `DecodeError` invece di tirare a indovinare
- il lettore ELF elenca le quattro funzioni e le tre rilocazioni di `.text`
- `total` ha cinque blocchi, `0x44` domina `0x50`, e `0x50` è l'intestazione di un ciclo con se stessa come corpo
- `%rdi` e `%rsi` diventano `param_1` e `param_2`, e `param_1` in `total` è `int *`
- `test` e `cmp` con `je`, `jle`, `ja` e `jge` diventano `==`, `<=`, `>` senza segno e `<`
- la SSA posiziona due funzioni phi vive nell'intestazione del ciclo di `total` e nessuna in `percent_change`
- lo pseudocodice di `percent_change`, `grade` e `total` è uguale al testo atteso
- `grade` si legge `param_1 / 10 - 6` con il riconoscimento attivo e la moltiplicazione grezza con il riconoscimento disattivato
- `0x66666667` con shift 34 divide per 10, con shift 33 divide per 5, e l'identità vale sulla griglia
- gli slot dello stack a `-O0` diventano `local_4`, `local_8`, `local_c`, e il frame pointer non compare mai
- la tabella a `.rodata+0x14` si legge `1, 2, 3, 4, 4` attraverso la rilocazione
- il salto indiretto in `grade` a `-O0` viene segnalato con i suoi quattro blocchi non portati in IR
- le fixture di Ghidra contengono il ritorno a 16 byte, il `param_3`, lo `xor` non semplificato e il `long param_1`
- le sei unità emesse compilano con `clang -std=c11 -Wall -Werror` per `x86_64-unknown-linux-gnu`
- le funzioni portate in IR, il testo di Ghidra riparato e il sorgente stampano le stesse 232 righe sulla griglia di input

## Modalità di guasto in produzione

| Guasto | Cosa riporta la lettura superficiale | Cosa deve mostrare la derivazione |
|---|---|---|
| Il decompilatore allarga il valore di ritorno | "restituisce una struct da 16 byte" | `idivl` scrive `%rdx`, e nessun chiamante fissa la larghezza |
| Il decompilatore aggiunge un parametro | "prende tre argomenti" | Il registro viene letto su un solo percorso perché la larghezza del ritorno è stata ipotizzata |
| Un idioma non viene riconosciuto | "moltiplica per una costante magica" | Il moltiplicatore è il soffitto di `2^s / d` e il limite d'errore vale |
| Un idioma è riconosciuto e uno `xor` va perso | "il valore predefinito dipende dall'input" | `xorl %eax, %eax` scrive zero, due scritture dello stesso bit si annullano |
| Puntatore tipizzato come intero | "prende un long" | Un load scalato da 4 byte dal registro è un indizio di puntatore |
| Lunghezza della tabella ignota | "legge oltre la tabella" | Il successivo offset referenziato o la fine della sezione la delimita, e il controllo di intervallo concorda |
| Forma del ciclo interpretata male | "ciclo while" | L'intestazione non ha uscita, il latch salta all'indietro, quindi è `do while` |
| Salto indiretto indovinato | "switch con cinque case" | Le destinazioni vengono da `.rela.rodata`, oppure il salto è segnalato come non risolto |
| Sostituzione oltre uno store | "un'unica espressione" | Un valore caricato spostato oltre uno store o una chiamata cambia significato |
| Un modello di raffinamento modifica il testo | "compila e sembra giusto" | Tasso di compilazione in aumento, corrispondenza comportamentale in calo, guardie inventate al posto delle incognite visibili |
| Il decoder indovina un opcode sconosciuto | "il disassemblato sembra a posto" | `DecodeError` con l'indirizzo e il byte, poi una voce di tabella verificata contro `llvm-objdump` |

## Regola operativa

Tratta lo pseudocodice come una derivazione che non hai visto. Riproducilo dalle istruzioni con un lifter che sai leggere. Affianca i due testi e scrivi l'istruzione o l'ipotesi dietro ogni riga che differisce. Compila entrambi ed eseguili entrambi contro il sorgente quando lo hai. Una riga senza un'istruzione dietro resta un'ipotesi, per quanto pulita si legga.

## Letture consigliate

- [Intel SDM Volume 2, chapter 2, Instruction Format](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
- [System V AMD64 psABI, section 3.2, Function Calling Sequence](https://gitlab.com/x86-psABIs/x86-64-ABI)
- [Cytron et al., Efficiently Computing Static Single Assignment Form and the Control Dependence Graph, TOPLAS 1991](https://doi.org/10.1145/115372.115320)
- [Cooper, Harvey, Kennedy, A Simple, Fast Dominance Algorithm, 2001](https://www.cs.tufts.edu/~nr/cs257/archive/keith-cooper/dom14.pdf)
- [Cifuentes, Reverse Compilation Techniques, PhD thesis, QUT 1994](https://eprints.qut.edu.au/36820/)
- [Yakdan et al., No More Gotos, NDSS 2015](https://www.ndss-symposium.org/ndss2015/ndss-2015-programme/no-more-gotos-decompilation-using-pattern-independent-control-flow-structuring-and-semantics/)
- [Granlund, Montgomery, Division by Invariant Integers using Multiplication, PLDI 1994](https://doi.org/10.1145/178243.178249)
- [Lee, Avgerinos, Brumley, TIE, NDSS 2011](https://www.ndss-symposium.org/ndss2011/tie-principled-reverse-engineering-of-types-in-binary-programs/)
- [Noonan, Loginov, Cok, Polymorphic Type Inference for Machine Code, PLDI 2016](https://arxiv.org/abs/1603.05495)
- [LLM4Decompile, EMNLP 2024](https://arxiv.org/abs/2403.05286)
- [DecompileBench, Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.1194/)
- [Liu, Raff, Micinski, When LLM Decompilers Recompile More and Preserve Less, 2026](https://arxiv.org/abs/2609.05370)
- [rea 6.5.0 Ghidra provider notes](https://github.com/morluto/rea/blob/rea-agents-6.5.0/docs/ghidra-provider.md)
- Sorgente di rea 6.5.0 al tag `3b79af2` che questa lezione descrive: `src/domain/functionComparisonDimensions.ts`, `website/evidence/dx-ball-sound-pan.md`.
