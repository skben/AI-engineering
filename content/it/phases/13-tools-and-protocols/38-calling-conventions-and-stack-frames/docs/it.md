# Convenzioni di chiamata e stack frame: System V, Windows x64 e AArch64

> Un disassemblato mostra quali registri legge una funzione. Solo l'ABI dice che cosa significano quei registri, e l'ABI è scelta dall'header dell'oggetto: per questo la lezione legge prima l'header e poi confronta ogni registro con la regola che ce l'ha messo.

**Type:** Build
**Languages:** Python, TypeScript, C, x86-64 and AArch64 assembly
**Prerequisites:** Phase 13 · 32 (ELF from scratch), Phase 13 · 33 (disassembly and control flow)
**Time:** ~140 minutes

## Obiettivi di apprendimento

- Scegliere la convenzione di chiamata a partire dall'header dell'oggetto: ELF x86-64 è la psABI System V, COFF AMD64 è Microsoft x64, ELF AArch64 è AAPCS64, Mach-O arm64 è la variante di Apple.
- Decodificare byte per byte il prologo di una funzione per ogni ABI e collocare ogni registro salvato, l'indirizzo di ritorno e il frame pointer al proprio offset rispetto allo stack pointer d'ingresso.
- Dedurre i registri dei parametri di una funzione dai registri che legge prima di scriverli, e gli slot degli argomenti sullo stack dai load sopra lo stack pointer d'ingresso.
- Distinguere le sequenze di registri indipendenti di System V dagli slot posizionali di Microsoft x64, ed entrambe dai contatori NGRN e NSRN di AAPCS64.
- Verificare ogni deduzione con la firma nel sorgente, con la regola della specifica e con i dati di unwind del compilatore in `.pdata`, `.xdata` e `.eh_frame`.
- Confrontare come Ghidra, IDA, Binary Ninja, radare2, rizin e angr chiamano e ricostruiscono gli stessi fatti, e annotare dove il loro output non concorda con il sorgente.

## Il problema

Hai compilato `convention.c` per Linux x86-64 con `-O2` e hai chiesto a radare2 6.2.4 gli argomenti di `eight_args`. Te ne ha restituiti sette: `rdi`, `rsi`, `rdx`, `r8`, `r9`, `rsp+0x8` e `rsp+0x10`. Il sorgente C ha otto parametri. I byte leggono `%rcx` una sola volta, in `leaq (%rdx,%rcx), %rax`, e il recupero delle variabili dello strumento non ha contato un registro che compare solo dentro un indirizzo.

Poi hai aperto in rizin 0.9.1 la build Windows dello stesso file. Ha riportato la convenzione come `amd64` e ha trovato `r8`, `rcx`, `rdx` e tre slot sullo stack. L'oggetto è COFF, quindi la convenzione è Microsoft x64, il quarto argomento in registro è `r9` e gli slot sullo stack sono quattro. I due strumenti perdono registri diversi nello stesso sorgente.

Un listato è una sequenza di istruzioni. Una convenzione di chiamata è un contratto che vive fuori dal listato: quali registri portano gli argomenti, quali il chiamato deve preservare, dove stanno l'indirizzo di ritorno e gli argomenti sullo stack, e che cosa il chiamante deve lasciare sopra lo stack pointer. Quattro documenti definiscono i contratti che contano qui. La psABI System V AMD64 (Version 1.0, build datata 12 marzo 2025), sezioni da 3.2.1 a 3.2.3. Le pagine Microsoft su convenzione di chiamata x64, uso dello stack e prolog ed epilog (date delle pagine dal 2018-12-17 al 2025-03-19). La AAPCS64 di Arm, release 2025Q4 (23 gennaio 2026), sezioni da 6.1 a 6.9. Le note di piattaforma arm64 di Apple. Questa lezione legge quelle regole, le applica a un unico file C compilato in tre modi e costruisce l'analizzatore che trasforma un listato in un elenco verificato di posizioni dei parametri, registri salvati e offset del frame.

```figure
re-38-three-frames
```

## Un header sceglie il regolamento

`convention.c` ha dodici funzioni: `leaf_add`, `eight_args`, `mixed`, `by_value`, `big_ret`, `sum_varargs`, `keeps` e cinque chiamanti di funzioni `extern` con le stesse forme. Le struct usano `long long`, perché `long` è di 4 byte sul target MSVC e di 8 byte sugli altri, e una struct che cambia dimensione cambia convenzione. Apple clang 17.0.0 l'ha compilato sette volte da questa macchina: `-target x86_64-unknown-linux-gnu`, `x86_64-pc-windows-msvc` e `aarch64-unknown-linux-gnu` con `-O0` e `-O2`, e `arm64-apple-macos` con `-O2`. Non ci sono header Linux o Windows installati, quindi il file dichiara ciò che gli serve e include solo `stdarg.h` e `stddef.h` di clang.

`describe_object()` in `code/main.py` legge il magic number di 4 byte e un campo della macchina, e nomina il contratto:

| Header | Campo | Valore | Regolamento |
|---|---|---|---|
| `7f 45 4c 46` ELF | `e_machine` all'offset 0x12 | 62 | psABI System V AMD64 |
| `64 86` COFF | `Machine` all'offset 0 | 0x8664 | Microsoft x64 |
| `7f 45 4c 46` ELF | `e_machine` | 183 | AAPCS64 |
| `cf fa ed fe` Mach-O 64 | `cputype` all'offset 4 | 0x0100000c | AAPCS64 con le differenze di Apple |

I tre contratti divergono su quasi ogni riga della tabella che segue. Ogni valore è citato dal documento indicato nella riga d'intestazione, e ognuno è verificato da un test sulle fixture.

| Regola | psABI System V | Microsoft x64 | AAPCS64 |
|---|---|---|---|
| Argomenti interi | `%rdi %rsi %rdx %rcx %r8 %r9`, prossimo registro libero | `RCX RDX R8 R9`, per posizione | da `x0` a `x7`, secondo NGRN |
| Argomenti in virgola mobile | da `%xmm0` a `%xmm7`, prossimo registro libero | da `XMM0` a `XMM3`, per posizione | da `v0` a `v7`, secondo NSRN |
| Risultato intero | `%rax`, poi `%rdx` | `RAX` | `x0`, poi `x1` |
| Risultato in virgola mobile | `%xmm0`, poi `%xmm1` | `XMM0` | `v0` |
| Risultato troppo grande per i registri | indirizzo passato in `%rdi` "as if it were the first argument", restituito in `%rax` | puntatore in `RCX`, argomenti spostati a destra, restituito in `RAX` | indirizzo in `x8`, da `x0` a `x7` intatti |
| Preservati dal chiamato | `%rbp %rbx` da `%r12` a `%r15` | `RBX RBP RDI RSI RSP` da `R12` a `R15`, da `XMM6` a `XMM15` | da `r19` a `r29`, `SP`, 64 bit bassi da `v8` a `v15` |
| Primo argomento sullo stack all'ingresso | `8(%rsp)` | `40(%rsp)`, sopra uno shadow store di 32 byte | `0(sp)` |
| Sotto lo stack pointer | red zone di 128 byte | "considered volatile" | nessuna red zone (Apple: 128 byte) |
| Allineamento alla chiamata | `(%rsp + 8)` multiplo di 16 all'ingresso | allineato a 16 byte fuori da prolog ed epilog | `SP mod 16 = 0` |
| Marcatore variadico | `%al` contiene un limite superiore dei registri vettoriali usati | i float sono duplicati nel registro intero | nessuno nei registri; Apple usa slot di stack da 8 byte |

## System V: due sequenze di registri indipendenti e una red zone

La psABI 3.2.3 classifica ogni eightbyte di ogni argomento come INTEGER, SSE o MEMORY e poi assegna i registri da due liste che non interagiscono. "INTEGER" prende "the next available register of the sequence %rdi, %rsi, %rdx, %rcx, %r8 and %r9". SSE prende da `%xmm0` a `%xmm7`. "If there are no registers available for any eightbyte of an argument, the whole argument is passed on the stack", e gli argomenti in memoria "are pushed on the stack in reversed (right-to-left) order".

`eight_args(a, b, c, d, e, f, g, h)` con `-O2` occupa 27 byte:

```text
      10: 48 01 fe                     	addq	%rdi, %rsi
      13: 48 8d 04 0a                  	leaq	(%rdx,%rcx), %rax
      17: 48 01 f0                     	addq	%rsi, %rax
      1a: 4c 01 c0                     	addq	%r8, %rax
      1d: 4c 01 c8                     	addq	%r9, %rax
      20: 48 03 44 24 08               	addq	0x8(%rsp), %rax
      25: 48 03 44 24 10               	addq	0x10(%rsp), %rax
      2a: c3                           	retq
```

Sei registri, poi due load a `8(%rsp)` e `16(%rsp)`. La figura 3.3 della psABI mette "memory argument eightbyte 0" a `16(%rbp)` quando `%rbp` è la base del frame, cioè `8(%rsp)` all'ingresso prima di qualunque push. `g` sta a 8, `h` a 16.

`mixed(int i, double d, long long l, float f)` mostra le due liste. Gli interi prendono `%edi` e `%rsi`, il primo e il secondo registro INTEGER. Il double e il float prendono `%xmm0` e `%xmm1`, il primo e il secondo registro SSE. La prima istruzione è `cvtsi2sd %edi, %xmm2`, e `%xmm2` è un registro scratch che la funzione scrive prima di leggerlo. Un analizzatore che tratta la destinazione di `cvtsi2sd` come una lettura inventa un terzo argomento in virgola mobile. radare2 ha fatto esattamente questo e ha riportato `mixed` come `(double arg1, double arg2, double arg3)` in `xmm0`, `xmm1`, `xmm2`.

`by_value(struct pair p)` passa una struct di 16 byte come due eightbyte INTEGER in `%rdi` e `%rsi`, e la restituisce allo stesso modo: `leaq 0x1(%rdi), %rax; leaq -0x1(%rsi), %rdx; retq`. `big_ret(long long seed)` restituisce 32 byte, cioè classe MEMORY, e la psABI dice "the caller provides space for the return value and passes the address of this storage in %rdi as if it were the first argument". `seed` si sposta in `%rsi`, e la funzione inizia con `movq %rdi, %rax` perché "On return %rax will contain the address that has been passed in by the caller in %rdi".

La red zone è l'altra firma di System V. psABI 3.2.2: "The 128-byte area beyond the location pointed to by %rsp is considered to be reserved and shall not be modified by signal or interrupt handlers." Con `-O0`, `eight_args` è `pushq %rbp; movq %rsp, %rbp` seguito da sei store da `-0x8(%rbp)` a `-0x30(%rbp)` senza alcun `subq`. Gli store stanno 48 byte sotto lo stack pointer. La build `-O2` di `sum_varargs` alloca 88 byte con `subq $0x58, %rsp` e poi scrive la register save area da `-0x58(%rsp)` giù fino a `-0x80(%rsp)`: 128 byte sotto lo stack pointer, l'intera red zone. Compila lo stesso file con `-mno-red-zone` e `leaf_add` acquista un `pushq %rax` e un `addq $0x8, %rsp` per tenere i suoi 8 byte di variabili locali sopra lo stack pointer.

Le chiamate variadiche aggiungono un registro. "%al is used as hidden argument to specify the number of vector registers used", un limite superiore da 0 a 8. `call_varargs` lo imposta con `xorl %eax, %eax` a `-O2` e con `movb $0x0, %al` a `-O0`. `sum_varargs` lo legge per primo: `testb %al, %al; je` salta otto salvataggi `movaps %xmmN` quando non è stato usato nessun registro vettoriale.

## Microsoft x64: posizioni, uno shadow store e nessuna red zone

Le regole Microsoft sono posizionali. "Integer arguments are passed in registers RCX, RDX, R8, and R9. Floating point arguments are passed in XMM0L, XMM1L, XMM2L, and XMM3L." e "Any floating-point and double-precision arguments in the first four parameters are passed in XMM0 - XMM3, depending on position." La stessa `mixed` arriva come `%ecx`, `%xmm1`, `%r8`, `%xmm3`: lo slot 0 è un int, quindi `RCX`; lo slot 1 è un double, quindi `XMM1`; lo slot 3 è un float, quindi `XMM3`. `XMM0` e `XMM2` restano vuoti.

Il chiamante deve anche lasciare spazio. "The caller must always allocate sufficient space to store four register parameters, even if the callee doesn't take that many parameters." Le pagine lo chiamano shadow store o home address, e i quattro slot sono "effectively owned by the called function". All'ingresso `0(%rsp)` è l'indirizzo di ritorno, da `8(%rsp)` a `39(%rsp)` ci sono le quattro home, e il primo argomento sullo stack sta a `40(%rsp)`. `eight_args` con `-O2` legge `0x28(%rsp)`, `0x30(%rsp)`, `0x38(%rsp)`, `0x40(%rsp)`: 40, 48, 56, 64.

Il lato del chiamante mostra l'aritmetica. `call8` con `-O2` è `subq $0x48, %rsp` seguito dagli store di 5, 6, 7, 8 da `0x20(%rsp)` a `0x38(%rsp)` prima di `movl $1, %ecx` e simili. 72 byte sono 32 per lo shadow store, 32 per quattro argomenti sullo stack e 8 perché l'indirizzo di ritorno cada su un confine di 16 byte. `call_varargs` ha solo argomenti in registro e alloca comunque `subq $0x28, %rsp`: 32 per lo shadow store e 8 per l'allineamento. `keeps` fa il push di tre registri non volatili (24 byte) e poi `subq $0x20, %rsp`, così `ext` trova il suo shadow store di 32 byte sotto l'indirizzo di ritorno.

Le struct seguono una regola propria. "Any argument that doesn't fit in 8 bytes, or isn't 1, 2, 4, or 8 bytes, must be passed by reference." e "16-byte arguments are passed by reference." `by_value` riceve quindi un puntatore a una copia in `%rdx`, dopo un puntatore nascosto al risultato in `%rcx`: "the caller must allocate memory for the return value and pass a pointer to it as the first argument. The remaining arguments are then shifted one argument to the right." `call_pair` costruisce la copia a `0x20(%rsp)` con `movaps`, passa `leaq 0x20(%rsp), %rdx`, passa il buffer del risultato con `leaq 0x38(%rsp), %rcx` e rilegge `.b` da `0x40(%rsp)`.

Non c'è red zone. "All memory beyond the current address of RSP is considered volatile: The OS, or a debugger, may overwrite this memory during a user debug session, or an interrupt handler." La `leaf_add` a `-O0` ha bisogno di 8 byte di variabili locali e li ottiene con `pushq %rax` all'ingresso e `popq %rcx` prima di `retq`, due istruzioni da un byte invece di un `subq` e un `addq`. La pagina sull'uso dello stack definisce la funzione foglia che può farlo: "A leaf function is one that does not require a function table entry. It can't make changes to any nonvolatile registers, including RSP".

I chiamati variadici salvano i loro registri nelle home. "For vararg or unprototyped functions, any floating point values must be duplicated in the corresponding general-purpose register." `sum_varargs` con `-O2` salva `%rdx`, `%r8`, `%r9` in `0x18(%rsp)`, `0x20(%rsp)`, `0x28(%rsp)` dopo un `pushq %rax`, cioè agli offset d'ingresso 16, 24, 32: le home del secondo, terzo e quarto parametro in registro. Il suo `va_list` è `leaq 0x18(%rsp), %rax`, la home di `%rdx`, il primo argomento senza nome.

## AAPCS64, e che cosa cambia Apple

AAPCS64 6.8.2 percorre un elenco di regole con due contatori. C.9: un argomento intero "is copied to the least significant bits in x[NGRN]" e NGRN viene incrementato. C.1 fa lo stesso per gli argomenti in virgola mobile con NSRN. C.12: un composito di al massimo `8 - NGRN` double-word è "copied into consecutive general-purpose registers". C.13 stabilisce "The NGRN is set to 8" quando un argomento finisce sullo stack, quindi da lì in poi nulla torna nei registri. `eight_args` usa da `x0` a `x7` e non tocca mai lo stack. `mixed` è `w0`, `d0`, `x1`, `s1`. `by_value` è `x0` e `x1` in ingresso e in uscita.

La 6.9 dice che un risultato che verrebbe passato nei registri "is returned in the same registers", altrimenti "The address of the memory block shall be passed as an additional argument to the function in x8". `big_ret` scrive `str x0, [x8]`, `stur q0, [x8, #0x8]`, `str x9, [x8, #0x18]` e non scrive mai `x0`. `call_big` imposta `mov x8, sp`, e `seed` resta in `x0`, perché la 6.9 aggiunge "there is no requirement for the callee to preserve the value stored in x8" e `x8` non è uno dei registri degli argomenti.

6.1.1: "A subroutine invocation must preserve the contents of the registers r19-r29 and SP." 6.4.5.2: a un'interfaccia pubblica "SP mod 16 = 0". Lo stack è full-descending e "No thread is permitted to access (for reading or for writing) the inactive region" sotto di esso, quindi la `leaf_add` Linux a `-O0` emette `sub sp, sp, #0x10` per 8 byte di variabili locali, dove System V usava la red zone.

La 6.4.6 definisce il frame record: "a frame record of two 64-bit values on the stack ... The lowest addressed double-word shall point to the previous frame record and the highest addressed double-word shall contain the value passed in LR on entry to the current function." e "The location of the frame record within a stack frame is not specified." clang mostra entrambe le posizioni in questo stesso file. `keeps` a `-O2` su Linux mette il record in fondo con `stp x29, x30, [sp, #-0x30]!; mov x29, sp`. La stessa funzione a `-O0` lo mette in cima con `sub sp, sp, #0x20; stp x29, x30, [sp, #0x10]; add x29, sp, #0x10`.

Le note arm64 di Apple mantengono i registri e l'allineamento e cambiano il frame, la red zone e le chiamate variadiche. "The frame pointer register (x29) must always address a valid frame record. Some functions, such as leaf functions or tail calls, may opt not to create an entry in this list." La build Apple di `keeps` salva prima `x22, x21, x20, x19` e mette il record in cima: `stp x29, x30, [sp, #0x20]; add x29, sp, #0x20`. "The platforms reserve register x18. Don't use this register." "The ARM64 red zone consists of the 128 bytes immediately below the stack pointer", eppure clang ha comunque emesso `sub sp, sp, #0x10` per la foglia a `-O0`, quindi il compilatore non la usa per default. Gli argomenti variadici sono assegnati "to the appropriate number of 8-byte stack slots" e "the type va_list is an alias for char*". `call_varargs` su Apple salva 10, 20, 30 in `[sp]`, `[sp, #8]`, `[sp, #0x10]` e passa solo `w0`; la build Linux passa `w1`, `w2`, `w3` e fa una tail call con `b extva`. La `sum_varargs` di Apple legge `add x8, sp, #0x10`, lo stack pointer del chiamante, come suo `va_list`; la `sum_varargs` Linux salva da `x1` a `x7` e da `q0` a `q7` in un frame di 224 byte e inizializza i campi della struttura `__gr_offs` a -56 e `__vr_offs` a -128 con un solo `mov x8, #-0x38; movk x8, #0xff80, lsl #32`.

Anche i simboli differiscono. Mach-O antepone `_` a ogni simbolo C, quindi il listato mostra `_keeps` e la prima funzione compare sotto l'etichetta privata `ltmp0`. L'analizzatore rinomina le etichette tramite la tabella dei simboli.

## Decodifica un prologo a mano, tre volte

`keeps(int n)` chiama `ext(i)` in un ciclo e conserva `n`, `i` e `acc` attraverso la chiamata, quindi ogni ABI deve salvare dei registri. Leggi i primi byte della build `-O2` per ogni target.

System V, 4 byte:

1. `55` è `push r64` con il registro nei tre bit bassi: `50 + 5`, `%rbp`. Profondità 8, `%rbp` salvato all'offset d'ingresso -8.
2. `41 56`: `41` è un REX con `B` impostato, `56` è `50 + 6`. REX.B estende 6 a 14: `pushq %r14` a -16.
3. `53` è `50 + 3`: `pushq %rbx` a -24.

Tre push fanno 24 byte. L'indirizzo di ritorno ne aggiunge 8, e 32 è multiplo di 16, quindi il `callq ext` dentro il ciclo è allineato senza bisogno di un `subq`. Non c'è alcun `movq %rsp, %rbp`, quindi questa build non ha frame pointer. Il corpo usa `%rbp` come registro preservato dal chiamato che contiene `acc` (`xorl %ebp, %ebp`, `addl %eax, %ebp`). L'epilogo è lo specchio: `5b 41 5e 5d c3`.

Microsoft x64, 7 byte:

1. `56` è `pushq %rsi` a -8. `57` è `pushq %rdi` a -16. `53` è `pushq %rbx` a -24. Qui tutti e tre sono non volatili, e `RDI` e `RSI` erano registri degli argomenti sotto System V.
2. `48 83 ec 20`: REX.W, opcode `83 /5` con un immediato a 8 bit, ModRM `ec` è `11 101 100`: `subq $0x20, %rsp`. Profondità 56.

56 più l'indirizzo di ritorno fa 64, allineato. I 32 byte sono lo shadow store dovuto a `ext`. La pagina sull'epilog ammette solo "an add RSP,constant or lea RSP,constant[FPReg], followed by a series of zero or more 8-byte register pops and a return or a jmp", e i byte sono `48 83 c4 20 5b 5f 5e c3`.

AArch64, 16 byte in quattro word, little-endian:

1. `a9bd7bfd` è `stp` con pre-indice. I bit 31:30 `10` selezionano registri a 64 bit, i bit 25:23 `011` selezionano il pre-indice, il bit 22 vale 0 per lo store. imm7 ai bit 21:15 è `1111010`, cioè -6, scalato per 8: -48. Rt2 a 14:10 è 30, Rn a 9:5 è 31 (`sp`), Rt a 4:0 è 29. `stp x29, x30, [sp, #-0x30]!`: lo stack pointer scende di 48, `x29` va a -48 e `x30` a -40.
2. `f9000bf5` è `str` con un offset senza segno a 12 bit scalato per 8: imm12 a 21:10 è 2, Rn è `sp`, Rt è 21. `str x21, [sp, #0x10]`, offset d'ingresso -32.
3. `910003fd` è `add` con immediato: imm12 è 0, Rn è `sp`, Rd è 29. `mov x29, sp`: il frame pointer punta al record a -48.
4. `a9024ff4` è `stp` con offset con segno: imm7 è 4, scalato a 32. Rt2 è 19, Rt è 20. `stp x20, x19, [sp, #0x20]`: `x20` a -16, `x19` a -8.

Il frame è di 48 byte: `x29` a 0, `x30` a 8, `x21` a 16, 8 byte di padding a 24, `x20` a 32, `x19` a 40. La word più bassa del record punta al record precedente e la successiva contiene LR, come richiede la 6.4.6. `cmp w0, #0x1` sta tra il primo e il secondo store; lo scheduler l'ha spostato nel prologo, e l'analizzatore tollera un confronto o un'istruzione aritmetica tra le operazioni sullo stack.

## Il compilatore ha scritto gli stessi fatti due volte

Il parsing del prologo è una derivazione. Il compilatore ne emette una seconda per l'unwinder, e le due devono concordare.

Su Windows la seconda derivazione è `.pdata` e `.xdata`. Compila l'oggetto `-O2` senza `-fno-asynchronous-unwind-tables` e `llvm-objdump -h` mostra `.xdata` di 0x34 byte e `.pdata` di 0x48 byte. 0x48 è 72, sei voci `RUNTIME_FUNCTION` da 12 byte con tre rilocazioni `IMAGE_REL_AMD64_ADDR32NB` ciascuna. Le sei sono `sum_varargs`, `keeps`, `call8`, `call_varargs`, `call_pair` e `call_big`. Le altre sei funzioni sono foglie, e la pagina sulla gestione delle eccezioni dice "If the search doesn't find a function table entry, the code is assumed to be part of a leaf function, and RSP directly addresses the return pointer."

I byte di `.xdata` per `keeps` sono `01 07 04 00 07 32 03 30 02 70 01 60`. `UNWIND_INFO` inizia con Version in 3 bit e Flags in 5 bit: versione 1, nessun flag. SizeOfProlog è 7, CountOfCodes è 4, FrameRegister e FrameOffset sono 0. Ogni `UNWIND_CODE` è un offset nel prolog e un byte di opcode e info. `07 32`: all'offset 7, l'op 2 è `UWOP_ALLOC_SMALL`, info 3 significa `3 * 8 + 8 = 32` byte. `03 30`: l'op 0 è `UWOP_PUSH_NONVOL`, il registro 3 è `rbx`. `02 70`: `rdi`. `01 60`: `rsi`. I codici sono memorizzati in ordine inverso di esecuzione, e nominano gli stessi tre push e la stessa allocazione di 32 byte dei byte `56 57 53 48 83 ec 20`. La voce di `sum_varargs` è `01 01 01 00 01 02 00 00`: un prolog di 1 byte con un solo codice, `UWOP_ALLOC_SMALL` di 8 byte. È così che l'unwinder vede `pushq %rax`: come un'allocazione, perché `%rax` è volatile e non viene salvato nulla.

Su Linux la seconda derivazione è `.eh_frame`, che la psABI 4.2.4 definisce e la sezione 6.4 di DWARF 5 codifica. `llvm-dwarfdump --eh-frame` sull'oggetto rilocabile stampa una FDE per funzione e risolve le rilocazioni `R_X86_64_PC32`, quindi gli intervalli sono utilizzabili. Per `keeps`:

```text
  DW_CFA_def_cfa_offset: +16
  DW_CFA_def_cfa_offset: +24
  DW_CFA_def_cfa_offset: +32
  DW_CFA_offset: RBX -32
  DW_CFA_offset: R14 -24
  DW_CFA_offset: RBP -16
```

Il CFA è lo stack pointer prima della chiamata, 8 sopra lo stack pointer d'ingresso, quindi `RBP -16` è l'offset d'ingresso -8, `R14 -24` è -16, `RBX -32` è -24, e l'offset CFA più profondo, 32, è il frame di 24 byte più l'indirizzo di ritorno. La FDE AArch64 di `keeps` dice `DW_CFA_def_cfa: W29 +48` con `W29 -48`, `W30 -40`, `W21 -32`, `W20 -16`, `W19 -8`. Lì il CFA è lo stack pointer d'ingresso stesso, quindi gli offset sono gli offset del frame senza conversione, e il CFA è definito a partire da `x29` finché il frame record è attivo. `eh_frame_cross_check()` esegue questo confronto per tutte le 12 FDE di entrambi gli oggetti. Una voce ha richiesto attenzione: `call8` sotto System V fa il push di due argomenti in uscita a metà del corpo, quindi il suo offset CFA più profondo è 32 mentre il frame del prologo è 8, e il controllo confronta lo stack pointer più profondo raggiunto dal corpo, 24, più 8.

## Come lo chiamano gli strumenti

Ogni strumento di questo campo ha una struttura dati per la convenzione di chiamata e un passo che ne assegna una a ciascuna funzione. I nomi cambiano e cambiano le lacune. Gli strumenti chiusi sono descritti dalla loro documentazione; quelli aperti sono stati eseguiti sulle fixture e il loro output è stato salvato accanto agli oggetti.

**Ghidra 12.1.4 (Apache-2.0).** Le regole vivono nei file di specifica del compilatore, `.cspec`, accanto al linguaggio SLEIGH. `x86-64-gcc.cspec` dichiara un `<default_proto>` chiamato `__stdcall`, "Derived from System V Application Binary Interface AMD64 Architecture Processor Supplement April 2016", con elenchi `<pentry>` per `XMM0_Qa` fino a `XMM7_Qa` e `RDI, RSI, RDX, RCX, R8, R9`, una voce di stack all'offset 8, una regola `join_dual_class` per i tipi fino a 16 byte, output `XMM0_Qa, XMM1_Qa, RAX, RDX` e `hidden_return` per il resto. `x86-64-win.cspec` dichiara `__fastcall` con quattro elementi `<group>` che accoppiano `XMM0_Qa` con `RCX`, `XMM1_Qa` con `RDX` e così via, cioè la regola posizionale, una voce di stack all'offset 40, `convert_to_ptr` per le struct di 3, 5, 6 o 7 byte con il commento "only structs of size 8,16,32,64 bits can be packed to register", `unaffected` che elenca `RBX RBP RDI RSI RSP` da `R12` a `R15` e da `XMM6` a `XMM15`, e un `localrange` di stack da 8 a 39, che è lo shadow store. `AARCH64.cspec` dichiara `__cdecl` la cui prima voce è `x8` con `storage="hiddenret"`, poi da `q0` a `q7` e da `x0` a `x7`, `convert_to_ptr` per le struct di 17 byte o più, e `killedbycall` che include `x8` con il commento "indirect result location register, which is not reflected in the pentry list". La fase finale del decompilatore si chiama "Establish Function's Prototype"; gli analizzatori sono "Call Convention ID" e "Decompiler Parameter ID"; l'opzione di programma "Prototype Evaluation" sceglie il modello predefinito.

**IDA Pro e IDA Free (Hex-Rays, commerciale; release attuale 9.4, build 9.4.260714).** Il tipo della funzione è una dichiarazione C impostata tramite SetType, e "IDA will use the type information to comment the disassembly with the information about function arguments." Le posizioni che nessuna convenzione standard produce si scrivono nella convenzione propria di IDA: `int __usercall func@<ebx>(int x, int y@<esi>)` mette il risultato in `EBX` e `y` in `ESI`, e `@<^12.4>` indica una posizione sullo stack tramite offset e dimensione. `__userpurge` è lo stesso con pulizia dello stack a carico del chiamato. La stessa pagina elenca `__spoils` per l'insieme dei registri sovrascritti, `__hidden`, `__return_ptr` e `__struct_ptr` per gli argomenti impliciti che questa lezione recupera a mano. L'azione "Decompile as call" del decompilatore accetta un prototipo `__usercall` per una singola istruzione. IDA Free supporta solo x86 e x86-64.

**Binary Ninja 6.0 "Krypton" (Vector 35, commerciale, con un'edizione Free che decompila x86, x86_64, ARMv7 e AArch64).** Una `Platform` "contains all information related to the execution environment of the binary, mainly the calling conventions used, the operating system, and the architecture", e l'elenco comprende `linux-x86_64`, `windows-x86_64`, `linux-aarch64` e `mac-aarch64`, ciascuna con una `default_calling_convention`. Una `CallingConvention` ha `int_arg_regs`, `float_arg_regs`, `callee_saved_regs`, `caller_saved_regs`, `int_return_reg`, `high_int_return_reg`, `float_return_reg` e due flag che codificano direttamente le differenze di questa lezione: `arg_regs_share_index`, "When True, the Nth argument consumes the Nth slot of both the integer and float register lists regardless of its type", e `stack_reserved_for_arg_regs`, "the shadow/home space used by the Windows x64 calling convention". `eligible_for_heuristics`, `required_arg_regs` e `required_clobbered_regs` guidano il suo rilevamento euristico della convenzione. I tipi di piattaforma sono header C sotto `types/platform/`, uno per nome di piattaforma.

**radare2 6.2.4 (LGPL-3.0, eseguito qui).** `afcl` elenca le convenzioni che il plugin di architettura conosce: `amd64 amd64syscall dlang golang golang_abi0 ms p9 reg swift` per x86-64 e `arm64 dlang golang p9 reg swift` per AArch64. `afc` riporta la convenzione della funzione corrente, `afcr` stampa da `cc.amd64.arg0: rdi` fino a `arg5: r9` e `ret0: rax`, e i profili sono file SDB chiamati `cc-ARCH-BITS.sdb`. radare2 ha scelto `amd64` per l'oggetto ELF e `ms` per l'oggetto COFF, che è la divisione corretta. `afv` elenca argomenti e variabili, e `afs` stampa una firma. Sull'oggetto Linux `-O2` `afv` ha trovato sette argomenti per `eight_args` e ha perso `rcx`; sull'oggetto Windows ha trovato `rcx, rdx, r8` e quattro slot sullo stack e ha perso `r9`. Entrambi i registri mancanti compaiono solo dentro un `lea`. Su `mixed` ha riportato `double arg1 @ xmm0, arg2 @ xmm1, arg3 @ xmm2` su Linux e nessun argomento su Windows. Su AArch64 ha trovato da `x0` a `x7` per `eight_args`, e per `big_ret` ha elencato `x0` e `double arg2 @ d1`, mentre la funzione legge `x8` e carica una costante in `q1`. Ogni firma di `afs` inizia con `void`, perché il tipo di ritorno non viene dedotto. A `-O0`, dove ogni argomento viene salvato nel frame, `afv` ha trovato tutti gli otto argomenti di `eight_args`, con `rbp+0x10` e `rbp+0x18` per la coppia sullo stack.

**rizin 0.9.1 (LGPL-3.0, eseguito qui) e Cutter 2.5.0.** `afcl` elenca `amd64 amd64syscall ms reg swift`. `afc` ha restituito `amd64` per l'oggetto COFF, quindi il profilo Microsoft esiste ma non è stato selezionato in base al formato. `afi` ha elencato sette argomenti per `eight_args` su Linux, di nuovo senza `rcx`, e su Windows `r8, rcx, rdx` con tre slot sullo stack, senza `r9` e senza lo slot a `0x40`. `afv` non esiste; il comando per elencare è `afvl`. Cutter è il front end grafico sopra rizin.

**angr 10.0.3 (BSD-2, eseguito qui).** `CFGFast` seguito da `CompleteCallingConventions(recover_variables=True)` imposta `function.calling_convention` a `SimCCSystemVAMD64`, `SimCCMicrosoftAMD64` o `SimCCAArch64`, in base al formato del binario, e `function.prototype` a una firma. Ha recuperato tutti gli otto argomenti di `eight_args` su tutti e tre i target, il puntatore nascosto di `big_ret` su x86-64 come `(BOT*, long long) -> BOT*`, la struct per riferimento della `by_value` Windows come `(BOT*, BOT*) -> BOT*`, e la `sum_varargs` variadica System V come `(long long, ...)`. Le sue lacune sono diverse da quelle di radare2: `mixed` è tornata come `(long long, long long, double, float)` su System V e AArch64, i registri giusti nell'ordine sbagliato, perché la lista intera viene stampata prima di quella float; la `big_ret` AArch64 è tornata come `(long long) -> double`, quindi la convenzione `x8` è stata persa e gli store vettoriali sono stati letti come un risultato; e la `sum_varargs` AArch64 è tornata con 16 parametri, l'intera register save area.

**Altri.** Hopper 6.6.0 è un disassembler e decompilatore commerciale per macOS e Linux; la sua gestione delle convenzioni non è stata eseguita né documentata per questa lezione. lldb 1703 e gdb mostrano il frame dal vivo con `frame info` e `register read`, cioè la vista dinamica degli stessi offset della lezione 42. Compiler Explorer mostra i tre listati affiancati a partire dal sorgente, ed è il modo più rapido per confermare una regola prima di cercarla nei byte.

| Concetto | Ghidra | IDA | Binary Ninja | radare2 / rizin | angr | questa lezione |
|---|---|---|---|---|---|---|
| L'oggetto convenzione | `prototype` in un `.cspec` | parola chiave della convenzione di chiamata nel tipo della funzione | `CallingConvention` su una `Platform` | nome `afc`, `cc-ARCH-BITS.sdb` | sottoclasse di `SimCC` | `expected_locations(abi, name)` |
| Default per target | `<default_proto>` per cspec | impostazione del compilatore | `Platform.default_calling_convention` | `afc=`, `anal.cc` | in base al formato | `describe_object()` |
| Registri degli argomenti | elenco `<pentry>`, `<group>` per il posizionale | `@<reg>` in `__usercall` | `int_arg_regs`, `float_arg_regs`, `arg_regs_share_index` | `cc.NAME.argN` | `ARG_REGS`, `FP_ARG_REGS` | `INT_ARG_REGS`, `FLOAT_ARG_REGS` |
| Shadow store | `localrange` stack da 8 a 39 | implicito | `stack_reserved_for_arg_regs` | `cc.ms.argn=stack` | `STACKARG_SP_DIFF` | `STACK_ARG_BASE[WIN64] = 40` |
| Puntatore nascosto al risultato | `hidden_return`, `storage="hiddenret"` | `__return_ptr`, `__hidden` | tipo di ritorno troppo grande per `int_return_reg` | non modellato | primo argomento `BOT*` | `HIDDEN_RETURN_REG` |
| Preservati dal chiamato | `<unaffected>` | `__spoils` elenca l'opposto | `callee_saved_regs` | profilo | `CALLEE_CLEANUP` e arch | `CALLEE_SAVED` |
| Assegnarne una a una funzione | analizzatore "Call Convention ID", "Establish Function's Prototype" | utente o libreria di tipi | rilevamento euristico con `required_arg_regs` | `afc`, `afva`, `aaft` | `CallingConventionAnalysis` | lettura-prima-della-scrittura più il regolamento |

## Costruiscilo

Esegui la demo:

```bash
cd phases/13-tools-and-protocols/38-calling-conventions-and-stack-frames
python3 code/main.py
npx tsx code/main.ts
```

L'output è un unico report JSON. Per ciascuno dei sette oggetti indica il formato, la macchina e l'ABI, e per ciascuna delle dodici funzioni fornisce i byte del prologo, i registri salvati con gli offset d'ingresso, la dimensione del frame, il frame pointer, i registri dei parametri, gli offset degli argomenti sullo stack, gli spill, il registro di ritorno o il puntatore nascosto, le profondità delle chiamate, e i registri e gli store in uscita dei chiamanti. Ogni funzione termina con i suoi controlli: la regola, il valore atteso dalla firma, il valore osservato nei byte e se concordano. Il report si chiude con i due controlli incrociati di unwind e le catture degli strumenti. Sulle 84 analisi di funzione girano 489 controlli, e tutti e 489 concordano.

Forma attesa:

```json
{
  "objects": {
    "convention-x86_64-windows-O2": {
      "format": "COFF", "machine": "AMD64", "abi": "Microsoft x64", "checks": "73/73 agree",
      "functions": {
        "keeps": {
          "prologue": ["56  pushq %rsi", "57  pushq %rdi", "53  pushq %rbx", "48 83 ec 20  subq $0x20, %rsp"],
          "frameBytes": 56,
          "savedRegisters": [{"register": "rsi", "entryOffset": -8}, {"register": "rdi", "entryOffset": -16}, {"register": "rbx", "entryOffset": -24}],
          "parameterRegisters": ["rcx"],
          "returnRegisters": ["rax"],
          "calls": [{"callee": "ext", "depth": 56}],
          "checks": [{"rule": "Microsoft x64: the caller must always allocate ...", "expected": "at least 32 bytes ...", "observed": [56], "agree": true}, "..."]
        }
      }
    }
  },
  "sehCrossCheck": ["..."],
  "ehFrameCrossCheck": {"...": "..."}
}
```

Leggi `code/main.py` in quest'ordine:

1. `describe_object()` legge l'header ELF, COFF o Mach-O e la tabella dei simboli, e restituisce l'ABI e l'elenco delle funzioni.
2. `parse_listing()` divide il testo di `llvm-objdump -d -r` in funzioni, conserva il target di rilocazione di ogni call e jump, ed elimina i commenti con il marcatore della sintassi giusta: `#` per AT&T, `//` e `;` per AArch64, dove `#` introduce un immediato.
3. `effect_x86()` ed `effect_arm()` trasformano un'istruzione in letture, letture di indirizzo, scritture, load, store e una variazione dello stack pointer. L'ultimo operando AT&T è la destinazione; il primo operando AArch64 è la destinazione tranne che negli store, nei confronti e nei branch. `lea` legge un indirizzo e non carica nulla. La destinazione di `mov`, `cvtsi2sd`, `setcc` e dell'idioma di azzeramento `xor r, r` è solo una scrittura. Una call scrive l'intero insieme volatile. Uno store pre-indicizzato sposta `sp` prima dell'accesso e un load post-indicizzato lo sposta dopo.
4. `analyze_function()` percorre il corpo una volta fino al primo `ret` o tail jump. Tiene traccia della profondità dello stack pointer sotto il suo valore d'ingresso, così un operando di memoria `disp(%rsp)` sta all'offset d'ingresso `disp - depth` e `disp(%rbp)` sta a `frame_pointer + disp`. Registra i registri di classe argomento letti prima di essere scritti, i load a partire dall'offset del primo argomento sullo stack dell'ABI, gli store dei registri argomento nel frame, gli accessi sotto lo stack pointer corrente e la profondità a ogni call.
5. `_return_registers()` mantiene un registro risultato quando il suo ultimo accesso prima dell'uscita è una scrittura. Una lettura come operando dati elimina il candidato; una lettura come base di indirizzo no, ed è ciò che tiene vivo `rax` in `big_ret` sotto Microsoft x64, dove `movq %rcx, %rax` è seguito da store attraverso `(%rax)`.
6. `expected_locations()` applica i tre regolamenti a una firma C: le due liste System V con le classi degli eightbyte, gli slot posizionali Microsoft con le struct per riferimento, e i contatori AAPCS64 con `x8` per i risultati oltre i 16 byte.
7. `run_checks()` confronta le due cose e aggiunge le regole del frame: i registri preservati dal chiamato che vengono scritti devono essere salvati, `(rsp + 8) % 16 == 0` o `sp % 16 == 0` a ogni call, 32 byte di shadow a ogni call Microsoft, nessun accesso sotto lo stack pointer con Microsoft e AAPCS64 e al massimo 128 byte con System V, e un epilogo che rispecchia il prologo con lo stack pointer di nuovo al valore d'ingresso.
8. `seh_cross_check()` ed `eh_frame_cross_check()` leggono i dati di unwind degli oggetti compilati senza `-fno-asynchronous-unwind-tables` e li confrontano con il parsing del prologo.

Esistono altri tre comandi. `python3 code/main.py analyze convention-x86_64-windows-O2 keeps` stampa una sola funzione. `python3 code/main.py object FILE` stampa il verdetto dell'header. `python3 code/main.py seh` stampa l'`UNWIND_INFO` decodificato di ogni funzione che ne ha uno.

## Usalo

Usa l'analizzatore in quest'ordine su un nuovo oggetto che hai compilato.

1. Esegui `python3 code/main.py object FILE.o` e annota l'ABI che indica. Se l'header e il tuo comando di build non concordano, fermati: uno dei due è sbagliato.
2. Cattura `llvm-objdump -d -r FILE.o` accanto all'oggetto ed esegui l'analisi. Leggi i byte del prologo e i registri salvati prima di ogni altra cosa, e confronta la dimensione del frame con i push e il `sub`.
3. Confronta i registri dei parametri e gli offset sullo stack con la firma nel tuo sorgente. Un registro che la firma non spiega è un puntatore nascosto, un marcatore variadico o un registro scratch che l'analizzatore ha scambiato per un argomento. L'ultimo caso è un bug nella tabella degli effetti. Correggilo con una regola generale per quell'istruzione.
4. Leggi gli eventuali controlli che non concordano. Ognuno nomina la regola su cui si basa, quindi verifica prima la regola, poi i byte, poi l'analizzatore.
5. Quando l'oggetto ha dati di unwind, esegui il controllo incrociato. Due derivazioni che concordano sono la prova più forte che questa lezione produce.
6. Quando è installato un altro strumento, cattura il suo output con il comando esatto e confronta. Dove concorda hai tre derivazioni. Dove differisce hai un registro preciso e un'istruzione precisa da esaminare, e quello è un risultato per la lezione 35.

## Laboratorio interattivo

### Lab A: un'istruzione, tre effetti

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/38-calling-conventions-and-stack-frames/code
python3 -q
```

Esegui:

```python
from main import *
effect(Instruction(0, "48 8d 04 0a", "leaq", "(%rdx,%rcx), %rax"), SYSV)
effect(Instruction(0, "f2 0f 2a d7", "cvtsi2sd", "%edi, %xmm2"), SYSV)
effect(Instruction(0, "a9bd7bfd", "stp", "x29, x30, [sp, #-0x30]!"), AAPCS64)
```

Prima di ogni chiamata, annota le letture, le letture di indirizzo, le scritture e la variazione dello stack che ti aspetti. Poi cambia `[sp, #-0x30]!` in `[sp], #0x30` con `ldp` e osserva la variazione passare da `sp_delta` a `post_sp_delta`.

### Lab B: il frame di keeps

```python
info, listing = load_fixture("convention-aarch64-linux-O2")
keeps = analyze_function("keeps", listing["keeps"], info.abi)
keeps.saved
keeps.frame_pointer
[c.to_dict() for c in frame_cells(keeps)]
```

Confronta gli offset con la decodifica a mano qui sopra. Poi carica `convention-arm64-macos-O2` ed esegui le stesse tre righe; il record si sposta a -16 e quattro registri stanno sotto di esso. Poi carica `convention-x86_64-linux-O2-fp` e leggi `saved` per `keeps`: il frame pointer è tornato, e con lui un `pushq %rax` il cui unico compito è rendere `(rsp + 8)` multiplo di 16 alla call.

### Lab C: lettura-prima-della-scrittura su mixed

```python
info, listing = load_fixture("convention-x86_64-linux-O2")
mixed = analyze_function("mixed", listing["mixed"], info.abi)
mixed.param_registers
mixed.return_registers
expected_locations(SYSV, "mixed")["parameters"]
expected_locations(WIN64, "mixed")["parameters"]
```

La lista System V è `rdi, xmm0, rsi, xmm1` e quella Microsoft è `rcx, xmm1, r8, xmm3`. Ora carica l'oggetto Windows ed esegui di nuovo le prime tre righe. Poi apri la cattura di radare2 per l'oggetto Linux e trova `[afv mixed]`: tre double. Trova l'istruzione che spiega il terzo.

### Lab D: il secondo parere dell'unwinder

```python
for row in seh_cross_check():
    print(row["function"], row["sizeOfProlog"], row["unwindPushes"], row["unwindAllocBytes"], row["agree"])
for row in eh_frame_cross_check("convention-x86_64-linux-O2-eh"):
    print(row["function"], row["cfiSaved"], row["cfiMaxOffset"], row["deepestStack"], row["agree"])
```

Trova il `pushq %rax` di `sum_varargs` nella tabella SEH e spiega perché il codice di unwind lo registra come un'allocazione. Poi trova `call8` nella tabella `.eh_frame` e spiega il 32.

## Laboratorio pratico

Aggiungi un quarto target e un quarto regolamento.

Requisiti:

- Compila `convention.c` con `-target x86_64-apple-macos -O2` e cattura il suo listato. Estendi `describe_object()` perché legga il `cputype` Mach-O 0x01000007 e lo associ alla psABI System V, che Apple segue su x86-64, con il prefisso `_` sui simboli.
- Verifica che ogni funzione superi i controlli System V. Annota l'unica differenza che trovi nei prologhi: Darwin mantiene il frame pointer a ogni livello di ottimizzazione.
- Aggiungi una build `-fstack-protector-strong` dell'oggetto Linux x86-64. Estendi la scansione del prologo in modo che il load del canary da `%fs:0x28` e lo store sotto le variabili locali vengano registrati come una cella `canary`, e il confronto prima di `ret` come il controllo che protegge l'epilogo.
- Aggiungi un test che fallisce quando uno store del canary viene contato come argomento salvato (spill).
- Disegna a mano il frame di un codice in stile `with_canary` prima di eseguire l'analizzatore, e tieni il disegno accanto al test.

Il successo significa che `python3 code/main.py` riporta il nuovo oggetto con tutti i controlli concordi, e che le celle del frame della funzione protetta mostrano il canary tra le variabili locali e i registri salvati.

## Artefatto della lezione

Questa lezione include `outputs/skill-calling-conventions-and-stack-frames.md`. Usalo per trasformare un oggetto che hai compilato, il suo listato e le firme C in posizioni dei parametri, un layout del frame, un registro di ritorno e una verifica di ogni deduzione rispetto alla regola su cui si basa e ai dati di unwind del compilatore. Richiede prima il verdetto dell'header sull'ABI, vieta di leggere come letture le destinazioni di `cvtsi2sd` o `xor r, r`, e termina con il primo disaccordo.

## Verificalo

Esegui la demo e la suite deterministica:

```bash
cd phases/13-tools-and-protocols/38-calling-conventions-and-stack-frames
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

La verifica deve dimostrare che:

- gli header ELF, COFF e Mach-O dei sette oggetti indicano System V, Microsoft x64, AAPCS64 e Apple arm64
- la tabella dei simboli di ogni oggetto elenca le stesse dodici funzioni, con il prefisso `_` di Mach-O e l'etichetta `ltmp0` risolta
- il parser del listato conserva `ext` come target della call e lascia intatti immediati AArch64 come `#-0x30`
- `leaq (%rdx,%rcx), %rax` legge due registri di indirizzo e non carica nulla; `xorl %eax, %eax` e `cvtsi2sd` sono solo scritture; uno `stp` pre-indicizzato sposta `sp` prima dello store e un `ldp` post-indicizzato dopo il load
- `keeps` a `-O2` è `55 41 56 53` su System V con un frame di 24 byte e nessun frame pointer, `56 57 53 48 83 ec 20` su Microsoft x64 con un frame di 56 byte, e `a9bd7bfd` per primo su AArch64 con il record a -48
- la build Apple mette il record a -16 sopra quattro registri salvati
- ogni funzione ha un frame pointer a `-O0` su Linux e nessuno a `-O2`, e `-fno-omit-frame-pointer` lo riporta insieme a un push di allineamento
- la foglia a `-O0` usa 8 byte di red zone sotto System V, `pushq %rax` sotto Microsoft x64 e `sub sp, sp, #0x10` sotto AAPCS64; `-mno-red-zone` elimina l'uso della red zone
- ogni epilogo rispecchia il suo prologo e lo stack pointer torna al valore d'ingresso
- `eight_args` legge sei registri e gli slot 8 e 16, quattro registri e gli slot da 40 a 64, oppure da `x0` a `x7`, a entrambi i livelli di ottimizzazione
- `mixed` è `rdi, xmm0, rsi, xmm1` sotto System V e `rcx, xmm1, r8, xmm3` sotto Microsoft x64, con `xmm0` come risultato in entrambi i casi
- la struct di 16 byte viaggia in due registri sotto System V e AAPCS64 e per riferimento dietro un puntatore nascosto sotto Microsoft x64
- la struct di 32 byte ritorna tramite `rdi`, `rcx` o `x8`
- il chiamato variadico legge `%al`, salva nelle home `rdx, r8, r9` a 16, 24, 32, salva da `x1` a `x7` e da `q0` a `q7`, oppure legge lo stack pointer del chiamante su Apple
- i chiamanti impostano i registri attesi, salvano 7 e 8 a 0 e 8 oppure da 5 a 8 da 32 a 56, azzerano `%al` per la chiamata variadica e passano l'indirizzo del buffer del risultato in `rdi`, `rcx` o `x8`
- tutti i 489 controlli concordano con le loro regole
- le sei voci `UNWIND_INFO` corrispondono al parsing del prologo e le foglie non ne hanno
- le 24 FDE corrispondono agli offset dei registri salvati e allo stack pointer più profondo
- le catture degli strumenti registrano `amd64` e `ms` di radare2, `amd64` di rizin sull'oggetto COFF, il `rcx` mancante, i tre double e i prototipi di angr
- i dati della figura incorporati nel modulo del sito sono uguali all'output dell'analizzatore

## Modalità di guasto in produzione

| Guasto | Che cosa riporta lo strumento debole | Che cosa deve dimostrare l'analisi |
|---|---|---|
| Oggetto COFF letto come System V | `rdi` e `rsi` come argomenti che la funzione non legge mai | L'header dice 0x8664; la convenzione è Microsoft x64 |
| Registro letto solo dentro un `lea` | Sette argomenti per una funzione a otto argomenti | I registri base e indice sono letture |
| Destinazione di `cvtsi2sd` contata come lettura | Un terzo argomento double in `xmm2` | La prima scrittura su `xmm2` è una scrittura; `mixed` ha due argomenti SSE |
| Slot posizionali letti come sequenze | `xmm0` indicato come argomento double su Windows | Lo slot 1 è `XMM1`, lo slot 3 è `XMM3` |
| `push rbp` preso per un frame pointer | Un frame pointer in una funzione `-O2` che usa `rbp` come accumulatore | Solo `mov %rsp, %rbp` dopo il push ne crea uno |
| Red zone misurata dallo stack pointer d'ingresso | 216 byte "sotto lo stack pointer" | 128 byte sotto lo stack pointer corrente dopo un `sub` di 88 byte |
| Shadow store trattato come variabili locali | Argomenti sullo stack da 8 a 32 | Gli argomenti sullo stack Microsoft iniziano a 40 |
| `lea` trattato come load | Un argomento sullo stack a `0x60(%rsp)` in un chiamato variadico | `lea` calcola `overflow_arg_area`; non carica nulla |
| Puntatore nascosto letto come argomento normale | `big_ret(void *, long long)` | Il puntatore viene usato per scrivere e copiato in `rax`, `rax`, oppure resta in `x8` |
| CFA più profondo confrontato con il frame del prologo | Una discrepanza su un chiamante che fa il push di argomenti in uscita | Confronta con lo stack pointer più profondo raggiunto dal corpo |
| Convenzione dedotta dall'ISA | `amd64` per un oggetto COFF | Il formato sceglie il regolamento, poi l'ISA sceglie i registri |
| Prototipo preso per buono da un solo strumento | Tre double, o sedici parametri variadici | La firma nel sorgente o una seconda derivazione devono concordare |

## Regola operativa

Leggi l'header prima della prima istruzione, e nomina il regolamento. Colloca ogni registro salvato e ogni argomento a un offset dallo stack pointer d'ingresso, e verificalo rispetto alla regola che ce l'ha messo e ai dati di unwind che il compilatore ha scritto per lo stesso frame. Tratta il prototipo di uno strumento come un'affermazione finché i byte o il sorgente non lo confermano.

## Letture consigliate

- [System V Application Binary Interface, AMD64 Architecture Processor Supplement, Version 1.0 (sezioni da 3.2.1 a 3.2.3, 4.2.4)](https://gitlab.com/x86-psABIs/x86-64-ABI)
- [Convenzione di chiamata Microsoft x64](https://learn.microsoft.com/en-us/cpp/build/x64-calling-convention)
- [Uso dello stack in Microsoft x64](https://learn.microsoft.com/en-us/cpp/build/stack-usage)
- [Prolog ed epilog in Microsoft x64](https://learn.microsoft.com/en-us/cpp/build/prolog-and-epilog)
- [Gestione delle eccezioni Microsoft x64: RUNTIME_FUNCTION, UNWIND_INFO, UNWIND_CODE](https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64)
- [Arm Procedure Call Standard for the Arm 64-bit Architecture (AAPCS64), release 2025Q4](https://github.com/ARM-software/abi-aa/blob/main/aapcs64/aapcs64.rst)
- [Apple: Writing ARM64 code for Apple platforms](https://developer.apple.com/documentation/xcode/writing-arm64-code-for-apple-platforms)
- [DWARF Debugging Information Format Version 5, sezione 6.4 Call Frame Information](https://dwarfstd.org/doc/DWARF5.pdf)
- [Default del frame pointer nel driver Clang, `useFramePointerForTargetByDefault` in `CommonArgs.cpp`](https://github.com/llvm/llvm-project/blob/main/clang/lib/Driver/ToolChains/CommonArgs.cpp)
- [Riferimento della riga di comando di Clang: `-fomit-frame-pointer`, `-momit-leaf-frame-pointer`](https://clang.llvm.org/docs/ClangCommandLineReference.html)
- [Modifica di Fedora 38: frame pointer attivi per default](https://fedoraproject.org/wiki/Changes/fno-omit-frame-pointer)
- [Ubuntu 24.04: performance engineering con i frame pointer attivi per default](https://ubuntu.com/blog/ubuntu-performance-engineering-with-frame-pointers-by-default)
- [Specifica del compilatore di Ghidra: `x86-64-gcc.cspec`](https://github.com/NationalSecurityAgency/ghidra/blob/master/Ghidra/Processors/x86/data/languages/x86-64-gcc.cspec)
- [Specifica del compilatore di Ghidra: `x86-64-win.cspec`](https://github.com/NationalSecurityAgency/ghidra/blob/master/Ghidra/Processors/x86/data/languages/x86-64-win.cspec)
- [Specifica del compilatore di Ghidra: `AARCH64.cspec`](https://github.com/NationalSecurityAgency/ghidra/blob/master/Ghidra/Processors/AARCH64/data/languages/AARCH64.cspec)
- [Hex-Rays: SetType e la convenzione `__usercall`](https://docs.hex-rays.com/ida-actions/settype)
- [Hex-Rays: Decompile as call](https://docs.hex-rays.com/ida-actions/hx_userdefinedcall)
- [Binary Ninja API 6.0: modulo `callingconvention`](https://api.binary.ninja/binaryninja.callingconvention-module.html)
- [Binary Ninja API 6.0: modulo `platform`](https://api.binary.ninja/binaryninja.platform-module.html)
- [Documentazione utente di Binary Ninja: tipi di piattaforma](https://docs.binary.ninja/guide/types/platformtypes.html)
- [The Official Radare2 Book: convenzioni di chiamata](https://book.rada.re/analysis/calling_conventions.html)
- [The Official Radare2 Book: analisi del codice](https://book.rada.re/analysis/code_analysis.html)
- [Documentazione di angr: passi di analisi del decompilatore, compreso il recupero della convenzione di chiamata](https://docs.angr.io/en/latest/analyses/decompiler.html)
- [Release di radare2 6.2.4](https://github.com/radareorg/radare2/releases/tag/6.2.4)
- [Release di rizin 0.9.1](https://github.com/rizinorg/rizin/releases/tag/v0.9.1)
