# Idiomi del compilatore: cosa fa l'ottimizzazione al tuo codice e come rileggerlo

> Un compilatore ottimizzante sostituisce i costrutti del sorgente con forme di istruzioni più economiche. Ogni forma ha una derivazione, e questa lezione costruisce il riconoscitore che esegue la derivazione al contrario e la confronta con il sorgente.

**Type:** Build
**Languages:** Python, TypeScript, C, x86-64 assembly, AArch64 assembly
**Prerequisites:** Phase 13 · 33 (disassembly and control flow), Phase 13 · 34 (lifting to pseudocode), Phase 13 · 38 (calling conventions)
**Time:** ~150 minutes

## Obiettivi di apprendimento

- Ricavare il numero magico e lo shift per la divisione per una costante qualsiasi con il limite di Granlund-Montgomery, e recuperare il divisore dalle costanti emesse da clang.
- Nominare i cinque modi in cui LLVM abbassa uno `switch` e leggere dall'oggetto il numero di voci, la posizione della tabella e le voci stesse.
- Leggere un ciclo vettorizzato come corsie, accumulatori, elementi per iterazione, maschera del numero di iterazioni, riduzione e ciclo di resto.
- Riconoscere tail call, callee inlined, select senza branch e cicli diventati `memset` o `memcpy`.
- Riportare ogni idioma con le istruzioni che lo provano e la sua forma sorgente decodificata, su x86-64 e su AArch64, da `-O0` a `-O3`.
- Confrontare il risultato con ciò che mostrano Ghidra, angr, radare2, rizin e lldb per gli stessi byte.

## Il problema

Hai compilato `idioms.c` con `-O2` e hai chiesto a un agent cosa fa `div7u`. L'agent ha letto `imulq $0x24924925, %rax, %rax` e ha risposto che la funzione moltiplica per 613566757, fa uno shift e somma. Ogni parola è vera. La funzione calcola `x / 7`.

Lo stesso oggetto contiene uno `switch` con sette casi che non ha alcun salto, uno `switch` con cinque casi che è una jump table, uno `switch` con due casi che è un `sete` e un `cmovne`, e un ciclo su `n` interi che elabora otto interi per iterazione in due registri `xmm` e poi finisce il resto in un secondo ciclo. A `-O0` lo stesso sorgente produceva `divl`, jump table da sette voci e un solo ciclo scalare. A `-O1` lo switch a sette casi era diventato una tabella di valori e il ciclo vettoriale non esisteva ancora.

Queste forme sono idiomi. Un compilatore emette ciascuna di esse seguendo una regola che puoi leggere nel suo sorgente, e ciascuna può essere decodificata fino al costrutto da cui è nata. La decodifica è aritmetica, e l'aritmetica si può verificare. La lezione 34 ne ha dimostrato uno, la moltiplicazione per `0x66666667`. Questa lezione costruisce il riconoscitore per tutti, lo esegue su 18 build del nostro codice e verifica tutti i 373 report rispetto al sorgente C.

```figure
re-39-idioms-by-level
```

## Un idioma è una forma con una derivazione

Un idioma è una sequenza di istruzioni che il compilatore emette per un costrutto del sorgente. Tre cose lo rendono riconoscibile. Ha una forma fissa, gli operandi portano costanti che la derivazione prevede, e la forma è diversa da quella che un programmatore scriverebbe a mano.

Il riconoscitore in `code/main.py` lavora sul testo di `llvm-objdump -d -r`, che la lezione 33 ha stabilito come oracolo per i confini delle istruzioni. Analizza ogni funzione in istruzioni con indirizzo, byte, mnemonico, operandi e la riga di rilocazione che la segue. Dal file oggetto legge solo due cose: i byte di `.rodata`, dove stanno le tabelle di valori, e le voci di `.rela.rodata`, dove stanno i target delle jump table prima del linking.

Ogni rilevamento è un record `Idiom` con un `kind`, una forma `source` decodificata, una lista di indirizzi `evidence`, un dizionario `detail` e un flag `verified`. Il flag viene dal sorgente C. `parse_source()` legge `idioms.c`, trova ogni funzione ed estrae i divisori dopo `/` e `%`, i moltiplicatori dopo `*`, i casi di `switch` con i loro valori, gli operatori `? :`, i cicli `for` e i callee. Un idioma di divisione è verificato quando il suo divisore compare nella lista delle divisioni della funzione. Una tabella di lookup è verificata quando le sue voci coincidono con i valori dei casi, a meno di un fattore costante. Una tail call è verificata quando il callee viene chiamato nel sorgente. Il report della demo termina con una lista `unverified`, e la suite di test verifica che la lista sia vuota per tutte le 18 build.

Decodificare richiede dei nomi. Il riconoscitore esegue un piccolo valutatore simbolico su ogni basic block della funzione, in ordine di listato, con i nomi dei parametri dal sorgente messi nei registri degli argomenti delle convenzioni System V e AAPCS64 della lezione 38. Gli slot dello stack sono tracciati dal testo del loro operando, così il codice `-O0` si legge attraverso gli spill. All'ingresso di ogni blocco gli stati dei predecessori vengono uniti, e dove differiscono un nome assegnato da un idioma precedente prevale su una costante. È così che `cmovll %edx, %eax` in `digest` si rilegge come `sum % 10 < 5 ? sum % 10 : 5`: l'idioma del ciclo ha chiamato l'accumulatore `sum`, l'idioma della divisione ha chiamato il suo quoziente `sum / 10`, e l'idioma del modulo ha chiamato il suo risultato `sum % 10`. Il sorgente scrive `rem > 5 ? 5 : rem`. Le due espressioni danno il minore tra `rem` e 5, e coincidono quando `rem == 5`.

## Divisione per una costante

Granlund e Montgomery, "Division by Invariant Integers using Multiplication" (PLDI 1994), sostituiscono `n / d` con una moltiplicazione e uno shift. Scegli uno shift `s` e un moltiplicatore `m = ceil(2^s / d)`. Allora `floor(n * m / 2^s)` è uguale a `floor(n / d)` per ogni `n` nell'intervallo, purché l'errore `e = m * d - 2^s` sia abbastanza piccolo. Per `n` a 32 bit senza segno il limite è `e <= 2^(s - 32)`. Per `n` con segno e `|n| < 2^31` il limite è `e <= 2^(s - 31)`, e una correzione del segno aggiunge 1 quando `n` è negativo, perché il floor arrotonda nel verso sbagliato per i quozienti negativi.

`magic_numbers(d, bits, signed)` in `main.py` cerca `s` partendo da 32 verso l'alto e restituisce la prima coppia che soddisfa il limite. Quella ricerca riproduce ogni costante emessa da clang nelle fixture.

### 10 senza segno, a mano

`2^35 / 10 = 3435973836.8`. L'arrotondamento per eccesso è `3435973837 = 0xCCCCCCCD`. L'errore è `0xCCCCCCCD * 10 - 2^35 = 2`, e il limite a `s = 35` è `2^3 = 8`. A `s = 34` l'errore sarebbe 6 contro un limite di 4, quindi 35 è lo shift minimo. Verifica con `n = 123`: `123 * 3435973837 = 422624781951`, e `422624781951 >> 35 = 12`.

clang emette esattamente questo per `div10u` a `-O2` su x86-64:

```text
       0: 89 f9                        	movl	%edi, %ecx
       2: b8 cd cc cc cc               	movl	$0xcccccccd, %eax
       7: 48 0f af c1                  	imulq	%rcx, %rax
       b: 48 c1 e8 23                  	shrq	$0x23, %rax
```

`0x23` è 35. L'istruzione `movl %edi, %ecx` estende con zeri l'argomento a 32 bit in un registro a 64 bit, ed è la forma senza segno. Il riconoscitore legge il moltiplicatore dal `movl $imm` che alimenta la `imulq` a due operandi, legge lo shift e chiama `divisor_from_magic(0xCCCCCCCD, 35)`. Quella funzione prova `2^35 // m = 10` e 11, e accetta 10 perché `magic_numbers(10)` restituisce lo stesso moltiplicatore e lo stesso shift.

Su AArch64 la stessa funzione è `mov w8, #0xcccd; movk w8, #0xcccc, lsl #16; umull x8, w0, w8; lsr x0, x8, #35`. La costante arriva in due metà da 16 bit, la moltiplicazione è `umull` e lo shift è scritto in decimale. Il riconoscitore ricompone le metà e riporta lo stesso divisore.

### 7 senza segno, a mano, con la correzione per addizione

`2^35 / 7 = 4908534052.57`. L'arrotondamento per eccesso è `4908534053 = 0x124924925`, che richiede 33 bit. L'errore è 3 contro un limite di 8, quindi lo shift è 35, e nessuno shift minore funziona. Una moltiplicazione a 32 bit non può contenere il moltiplicatore, quindi il compilatore moltiplica per i 32 bit bassi `0x24924925` e risomma il dividendo con una sequenza fissa:

```text
      32: 48 69 c0 25 49 92 24         	imulq	$0x24924925, %rax, %rax
      39: 48 c1 e8 20                  	shrq	$0x20, %rax
      3d: 29 c7                        	subl	%eax, %edi
      3f: d1 ef                        	shrl	%edi
      41: 01 f8                        	addl	%edi, %eax
      43: c1 e8 02                     	shrl	$0x2, %eax
```

Leggila come `t = (n * 0x24924925) >> 32`, poi `q = (((n - t) >> 1) + t) >> 2`. Lo shift totale è `32 + 1 + 2 = 35`. Con `n = 100`: `t = 14`, `(100 - 14) >> 1 = 43`, `43 + 14 = 57`, `57 >> 2 = 14`. Il riconoscitore rileva la coda `sub`, `shr`, `add`, `shr` dopo uno shift a 32 bit, risomma `2^32` al moltiplicatore e recupera 7. `evaluate_division()` esegue questa sequenza esatta e il test la confronta con `n // 7` sui valori limite a 32 bit. La forma AArch64 è `sub w9, w0, w8; add w8, w8, w9, lsr #1; lsr w0, w8, #2`, un'istruzione in meno perché l'addizione con shift è una sola istruzione.

### 3 con segno, a mano

`2^32 / 3 = 1431655765.33`, arrotondamento per eccesso `1431655766 = 0x55555556`, errore 2, e il limite con segno a `s = 32` è `2^1 = 2`. Il limite regge senza alcun margine, quindi lo shift è 32 e clang usa `shrq $0x20`. Con `n = -7`: il prodotto è `-10021590362`, lo shift aritmetico di 32 dà `-3`, il bit di segno è attivo, quindi la correzione aggiunge 1 e il risultato è `-2`, che è `-7 / 3` in C. Le fixture con segno `div10s` e `div3s` portano entrambe la correzione come `shrq $0x3f` su una copia del prodotto seguito da `addl`.

### Cosa non sono le costanti

Il moltiplicatore da solo non indica nessun divisore. `0x66666667` con shift 34 è 10. Lo stesso moltiplicatore con shift 33 è 5, come ha mostrato la lezione 34. Il riconoscitore quindi accoppia sempre il moltiplicatore con lo shift totale, e il campo `clangMatchesAlgorithm` registra che la coppia è quella prodotta dalla ricerca. Le potenze di due non usano mai la moltiplicazione. `magic_numbers()` le rifiuta, perché il compilatore emette invece uno shift con un bias di segno, e `mod8s` nella sezione successiva mostra quella forma.

### L'idioma appartiene al selettore di istruzioni

A `-O0`, `div10u` è `movl $0xa, %ecx; xorl %edx, %edx; divl %ecx`. `div10s` è `cltd; idivl %ecx`. Nello stesso oggetto, `digest` divide la somma del suo ciclo per 10 con `imulq $0x66666667`. Un solo flag spiega la differenza. La fixture `idioms-x86_64-nofastisel-O0.o` è stata compilata con `-O0 -mllvm -fast-isel=false`, e in essa ogni divisione è la moltiplicazione, compresa `div10u` con `movl $0xcccccccd, %ecx; imulq %rcx, %rax; shrq $0x23`. La divisione hardware è la scelta del selettore di istruzioni veloce a `-O0`. La moltiplicazione è l'abbassamento di SelectionDAG, che è ciò che producono `UnsignedDivisionByConstantInfo` e `SignedDivisionByConstantInfo` di LLVM. Il blocco di `digest` che contiene la divisione contiene anche uno `switch`, e quel blocco è passato a SelectionDAG. Il riconoscitore riporta entrambe le forme, `hardware idivl` e `magic multiply`, e la figura mostra la funzione `-O0` mista.

## Il modulo segue il quoziente

`x % d` è `x - (x / d) * d`. Il compilatore calcola il quoziente con l'idioma visto sopra, lo rimoltiplica e sottrae. Su x86-64 la moltiplicazione di ritorno per 10 è `addl %ecx, %ecx; leal (%rcx,%rcx,4), %ecx`, cioè `2 * q * 5`. Su AArch64 è una sola istruzione, `msub w0, w8, w9, w0`, che calcola `w0 - w8 * w9` con `w9 = 10`. Il riconoscitore segue il registro del quoziente attraverso le copie, tiene traccia del fattore accumulato attraverso `add`, `lea`, `shl` e `imul`, e accetta una `sub` quando il fattore è uguale al divisore.

Quando lo stesso quoziente alimenta anche un'altra espressione, entrambi gli idiomi restano nel report. A `-O1` il compilatore calcola `sum / 10` una sola volta in `digest` e lo usa per l'indice dello `switch` e per il modulo. Su x86-64 combina addirittura il quoziente due volte, `leal (%rax,%rsi), %edi` per il modulo e `addl %esi, %eax` per lo switch. Il riconoscitore riporta una divisione e un modulo e segna il quoziente come condiviso. Un report che perdesse la divisione qui renderebbe illeggibile l'indice dello `switch`.

Il modulo con segno per una potenza di due ha una sua forma, perché il quoziente non viene mai calcolato:

```text
      92: 8d 48 07                     	leal	0x7(%rax), %ecx
      95: 85 ff                        	testl	%edi, %edi
      97: 0f 49 cf                     	cmovnsl	%edi, %ecx
      9a: 83 e1 f8                     	andl	$-0x8, %ecx
      9d: 29 c8                        	subl	%ecx, %eax
```

Per una `x` negativa il codice aggiunge un bias di 7 prima di mascherare, così che il troncamento arrotondi verso zero come richiede C. Il valore mascherato è `x` arrotondato a un multiplo di 8, e la sottrazione lascia `x % 8`. AArch64 lo fa con `negs w8, w0; and w9, w0, #0x7; and w8, w8, #0x7; csneg w0, w9, w8, mi`: maschera sia `x` sia `-x`, poi sceglie e nega in base al segno. Ghidra chiama la sua regola per questo caso `RuleSignMod2nOpt`, con la descrizione "Convert INT_SREM forms: `(V + (sign >> (64-n)) & (2^n-1)) - (sign >> (64-n)) => V s% 2^n`".

A `-O0` AArch64 scrive il modulo come `sdiv w9, w8, w10; mul w9, w9, w10; subs w0, w8, w9`. Il riconoscitore accetta anche questa forma e riporta `hardware sdiv + mul + subs`.

## Cinque modi di abbassare uno switch

LLVM decide la forma di uno `switch` in due punti. `SimplifyCFG::simplifySwitchLookup` gira da `-O1` in su e trasforma uno switch i cui casi producono tutti costanti in una tabella di valori, quando i casi sono almeno tre e il target può costruire tabelle di lookup. I suoi tipi di tabella sono `SingleValueKind`, `LinearMapKind`, `BitMapKind` e `ArrayKind`. La pipeline `-O0` non esegue mai questo pass. Gli switch rimanenti arrivano a `SwitchLowering::findJumpTables` nella selezione delle istruzioni, che costruisce una jump table quando il cluster ha almeno `min-jump-table-entries` voci, 4 per default, ed è abbastanza denso: `NumCases * 100 >= Range * MinDensity` con `jump-table-density` pari a 10 per le funzioni normali e 40 sotto `-Os`. Ciò che resta diventa una ricerca binaria sulle costanti dei casi, con `splitWorkItem` che sceglie il pivot. Le fixture contengono una funzione per ogni esito.

| Funzione | Sorgente | `-O0` x86-64 | `-O2` x86-64 | `-O2` AArch64 |
|---|---|---|---|---|
| `linear_switch` | i casi da 0 a 6 restituiscono da 10 a 70 | jump table, 7 voci | mappa lineare `10*k + 10`, default -1 | `madd` e `csinv` |
| `table_switch` | i casi da 0 a 6 restituiscono da 10 a 60 poi 71 | jump table, 7 voci | tabella di lookup a `.rodata+0x28` | tabella di lookup a `.rodata+0x0` |
| `call_switch` | i casi da 0 a 4 chiamano uno di cinque puntatori | jump table, 5 voci | jump table, 5 voci | albero di confronti, pivot 1 |
| `sparse_switch` | casi 1, 100, 10000, 1000000, 100000000 | catena di confronti | albero di confronti, pivot 9999 | albero di confronti, pivot 9999 |
| `two_cases` | i casi 3 e 4 restituiscono 7 e 9 | catena di confronti | catena di select `k != 3 ? (k == 4)*9 : 7` | due `csel` |

### La tabella di lookup, letta dall'oggetto

`table_switch` a `-O2`:

```text
      d0: b8 ff ff ff ff               	movl	$0xffffffff, %eax
      d5: 83 ff 06                     	cmpl	$0x6, %edi
      d8: 77 0c                        	ja	0xe6 <table_switch+0x16>
      da: 89 f8                        	movl	%edi, %eax
      dc: 48 8d 0d 00 00 00 00         	leaq	(%rip), %rcx
		00000000000000df:  R_X86_64_PC32	.rodata+0x24
      e3: 8b 04 81                     	movl	(%rcx,%rax,4), %eax
      e6: c3                           	retq
```

Il controllo dei limiti `cmpl $6; ja` significa 7 voci valide. L'addendo della rilocazione `0x24` più i 4 byte del campo RIP-relative colloca la tabella a `.rodata+0x28`, la regola che la lezione 33 ha derivato. I byte lì sono `0a 00 00 00 14 00 00 00 ...`, quindi le voci sono `[10, 20, 30, 40, 50, 60, 71]`, e coincidono con i valori dei casi del sorgente. L'assembler ha chiamato questa tabella `.Lswitch.table.table_switch` nel file `.s`, con un commento `@switch.table.table_switch`. Nell'oggetto restano solo la rilocazione e i byte. Non c'è nessun salto, quindi il control-flow graph ha tre blocchi.

La forma AArch64 compone l'indirizzo della tabella con `adrp x8` e `add x8, x8, #0x0`, ciascuna con la propria rilocazione verso `.rodata`, e carica con `ldr w0, [x8, w0, uxtw #2]`. Il riconoscitore legge l'addendo dalla rilocazione della `add`.

### La mappa lineare, senza alcuna tabella

`linear_switch` restituisce `10 * (k + 1)` per `k` da 0 a 6. `simplifySwitchLookup` rileva la relazione affine ed emette aritmetica:

```text
      b0: 83 ff 07                     	cmpl	$0x7, %edi
      b3: 8d 04 bf                     	leal	(%rdi,%rdi,4), %eax
      b6: 8d 4c 00 0a                  	leal	0xa(%rax,%rax), %ecx
      ba: b8 ff ff ff ff               	movl	$0xffffffff, %eax
      bf: 0f 42 c1                     	cmovbl	%ecx, %eax
```

Il valutatore legge `leal (%rdi,%rdi,4)` come `5*k`, `leal 0xa(%rax,%rax)` come `10*k + 10`, e la `cmovb` dopo `cmpl $7` come `k < 7 ? 10*k + 10 : -1`. Il riconoscitore poi controlla la formula contro ogni caso del sorgente e segna l'idioma come verificato. AArch64 arriva alla stessa espressione con `madd w8, w0, w8, w9` e `csinv w0, w8, wzr, lo`, dove `csinv` con `wzr` produce `-1` sul percorso di default.

### La jump table, letta dalle rilocazioni

`call_switch` a `-O2` è la forma che la lezione 33 ha recuperato in `grade` a `-O0`: `cmpl $4; ja`, una `leaq` verso `.rodata-0x4`, una `movslq` di una voce da 4 byte, `addq` e `jmpq *%rax`. Le cinque voci sono rilocazioni in `.rela.rodata`, e `target = addend - 4k` dà `0x10c, 0x107, 0x10e, 0x110, 0x109`, cinque blocchi distinti che fanno ciascuno un tail jump attraverso un puntatore a funzione. La fixture `dispatch` porta questo a 16 casi: 16 voci di rilocazione su x86-64, e su AArch64 una tabella compressa di 16 byte singoli letti con `ldrb w11, [x9, x8]`, scalati per 4 con `add x10, x10, x11, lsl #2` e basati su un `adr` del primo blocco di caso. Il riconoscitore decodifica `[0x24, 0x74, 0x54, ...]` dalla tabella di byte e riporta `compressed: true`.

### Lo stesso switch a quattro livelli

`digest` contiene uno switch su `sum / 10` con casi da 6 a 10 e valori 1, 2, 4, 8, 8, poi moltiplica il risultato per 16. Su x86-64 è una jump table a `-O0`, una tabella di lookup a `-O1` con voci `[16, 32, 64, 128, 128]`, e di nuovo una jump table a `-O2` e `-O3` i cui quattro blocchi di caso memorizzano `0x10`, `0x20`, `0x40`, `0x80`. Da `-O1` in su la moltiplicazione per 16 si è spostata dentro i casi. A `-O0` i casi memorizzano 1, 2, 4 e 8, e la moltiplicazione resta dopo lo switch. Per la tabella di lookup a `-O1` il riconoscitore confronta le voci con i valori del sorgente, trova un rapporto costante e riporta `foldedFactor: 16`. Su AArch64 la forma `-O2` è un albero di confronti con pivot a 8, test di uguaglianza per 6, 7 e 8, e un test di intervallo `sub w9, w9, #9; cmp w9, #2; b.hs` che copre i casi 9 e 10 in due istruzioni. Il riconoscitore riporta `rangeTests: [[9, 10]]`.

Due flag spostano questi confini. `-fno-jump-tables` trasforma `table_switch`, `call_switch` e lo switch di `digest` in alberi di confronti su x86-64, con pivot 2 e 4 per la funzione a sette casi. Su AArch64, `-mllvm -min-jump-table-entries=4` lascia `call_switch` come albero di confronti, quindi su quel target il numero di voci non è stato l'input decisivo per uno switch a cinque casi di chiamate indirette. La fixture `idioms-arm64-jt4-O2.o` registra quell'esecuzione.

GCC mette entrambe le decisioni in `tree-switch-conversion.cc`, con le classi `jump_table_cluster`, `bit_test_cluster`, `switch_decision_tree` e `switch_conversion`. Il suo `-ftree-switch-conversion` è attivo a `-O2`, `-fjump-tables` e `-fbit-tests` a `-O1`, e la soglia della jump table viene da `case-values-threshold`, il cui default è il valore della macchina. Su questa macchina non è installato nessun GCC, quindi quei nomi vengono dal sorgente e dal manuale di GCC, e Compiler Explorer è il posto dove verificarli.

## Cicli: vettorizzati, srotolati o sostituiti

Il vettorizzatore di cicli di LLVM è attivo a `-O2`, `-O3` e `-Os`, e spento a `-O0` e `-O1`, una regola che risale a LLVM 3.4 nel gennaio 2014. `sum_n` a `-O2` mostra ogni parte della forma:

```text
     1f6: 83 fe 07                     	cmpl	$0x7, %esi
     1f9: 77 09                        	ja	0x204 <sum_n+0x14>
     206: 81 e2 f8 ff ff 7f            	andl	$0x7ffffff8, %edx
     230: f3 0f 6f 14 37               	movdqu	(%rdi,%rsi), %xmm2
     235: 66 0f fe c2                  	paddd	%xmm2, %xmm0
     239: f3 0f 6f 54 37 10            	movdqu	0x10(%rdi,%rsi), %xmm2
     23f: 66 0f fe ca                  	paddd	%xmm2, %xmm1
     243: 48 83 c6 20                  	addq	$0x20, %rsi
     24a: 75 e4                        	jne	0x230 <sum_n+0x40>
     24c: 66 0f fe c8                  	paddd	%xmm0, %xmm1
     250: 66 0f 70 c1 ee               	pshufd	$0xee, %xmm1, %xmm0
     262: 66 0f 7e c8                  	movd	%xmm1, %eax
     270: 03 04 97                     	addl	(%rdi,%rdx,4), %eax
     279: 75 f5                        	jne	0x270 <sum_n+0x80>
```

La guardia `cmpl $7; ja` manda i numeri di iterazioni inferiori a 8 al ciclo scalare. La maschera `andl $0x7ffffff8` arrotonda per difetto il numero di iterazioni a un multiplo di 8. Il corpo carica 32 byte per iterazione in due accumulatori `xmm`, quattro corsie da 32 bit ciascuno, quindi il fattore di vettorizzazione è 4 e il fattore di interleave è 2. Dopo il ciclo, `paddd`, due `pshufd`, altre due `paddd` e `movd` riducono le otto corsie a un solo intero. Il ciclo a `0x270` è il resto scalare per gli ultimi 0-7 elementi. Il riconoscitore trova il ciclo dal suo back edge, vede i registri SIMD, legge il numero di corsie da `paddd`, conta gli accumulatori distinti, divide il passo `0x20` per 4 e riporta `4 lanes x 2 accumulators = 8 elements per iteration`, con la maschera, la guardia, la riduzione e il ciclo di resto come campi. AArch64 fa lo stesso con `ldp q2, q3`, due `add v.4s`, `addv s0, v0.4s` e `fmov w8, s0`.

Un numero di iterazioni fisso elimina il ciclo. `sum4` è una `movdqu`, la riduzione e `movd`, senza back edge. `poly8` non si può vettorizzare, perché ogni iterazione dipende dall'accumulatore precedente, quindi il compilatore la srotola otto volte: otto load a offset da 0 a `0x1c` da `%rdi`, ciascuno seguito da uno shift di 5 e da una sottrazione che calcolano `acc * 31`. Il riconoscitore conta i load a offset consecutivi da una stessa base e riporta `loop unrolled by 8, no back edge`. Su AArch64 gli stessi load arrivano come quattro coppie `ldp`.

Spegni il vettorizzatore con `-fno-vectorize -fno-slp-vectorize` e `sum_n` diventa un ciclo scalare srotolato per 8, con otto `addl k(%rdi,%rdx,4), %eax` e `addq $8`, più un ciclo di resto. `sum4` diventa quattro addizioni. Il riconoscitore riporta `unrolled loop` con `copies: 8` e `indexStep: 8` per il primo e `copies: 4` per il secondo.

La lezione 33 ha trovato due back edge in `total` a `-O2` e li ha chiamati due cicli. Questa lezione li nomina: un corpo vettoriale e un resto scalare dello stesso ciclo sorgente. Un back edge è un ciclo solo quando il suo target può raggiungerlo di nuovo. `is_loop()` lo verifica, perché `digest` su AArch64 contiene salti all'indietro verso un blocco di default condiviso che non sono cicli, e la prima versione del riconoscitore li contava come cicli vettoriali.

### Cicli che diventano chiamate a libreria

`LoopIdiomRecognize` trasforma un ciclo che scrive zero in ogni byte in una chiamata a `memset`, da `-O1` in su. `fill` a `-O2` è `testl %esi, %esi; jle; movl %esi, %edx; xorl %esi, %esi; jmp memset@PLT`. La chiamata è un tail jump con la rilocazione `R_X86_64_PLT32 memset-0x4`, e il `retq` della funzione sta solo sul percorso vuoto. Il riconoscitore riporta `store loop recognized as memset(...)` e lo verifica rispetto al ciclo sorgente, perché il sorgente non nomina mai `memset`.

`copy16` chiama `memcpy` con una costante 16, e il backend x86 la espande inline come `movups (%rsi), %xmm0; movups %xmm0, (%rdi)`, entro il suo limite di 8 store per `memcpy`. A `-O0` la stessa chiamata sono due coppie `movq` da 8 byte. Con `-fno-builtin` la chiamata resta una chiamata, `jmp memcpy@PLT` con `movl $0x10, %edx`, e `fill` mantiene il suo ciclo, che il vettorizzatore poi trasforma in un ciclo di due store `movups` da 16 byte per iterazione. Il riconoscitore riporta `vectorized store loop: 2 x 16-byte stores = 32 bytes per iteration` per quella build.

## Chiamate che spariscono o diventano salti

`tail_caller` restituisce `tail_target(x + 1)`. A `-O0` è `addl $0x1, %edi; callq tail_target@PLT; addq $0x10, %rsp; popq %rbp; retq`. A `-O2` è `incl %edi; jmp tail_target@PLT` e nient'altro. Il frame del chiamante è sparito e il callee ritorna al chiamante del chiamante. Su AArch64 il salto è `b tail_target` con `R_AARCH64_JUMP26`. Il riconoscitore tratta un `jmp` o `b` che porta una rilocazione di chiamata come una tail call. La discesa ricorsiva della lezione 33 deve trattarlo come un'uscita dalla funzione, perché il target è fuori dalla funzione.

`twice_sum` chiama `leaf_add`. A `-O0` la chiamata c'è, `callq leaf_add@PLT`. Da `-O1` il corpo di `leaf_add`, `leal (%rdi,%rsi), %eax`, compare dentro `twice_sum` e non resta nessuna chiamata. A `-O0` clang marca ogni funzione `optnone` e `noinline` ed esegue solo l'always-inliner. Il riconoscitore sa dal sorgente che `twice_sum` chiama `leaf_add`, non trova alcuna chiamata o tail jump verso di essa, e allora cerca la forma del corpo del callee nel chiamante: il mnemonico e gli operandi sorgente senza la destinazione, così `add w8, w1, w0` nel chiamante AArch64 corrisponde a `add w0, w1, w0` nel callee. Una corrispondenza è la prova.

`dispatch` combina entrambe: una jump table da 16 voci in cui ogni caso è `movl %esi, %edi; jmp fN@PLT`. Il riconoscitore riporta uno switch e 16 tail call, tutte verificate rispetto alle 16 chiamate nel sorgente.

## Branch diventati spostamenti di dati

`clamp_max` è `movl %esi, %eax; cmpl %esi, %edi; cmovgl %edi, %eax`. Il valutatore chiama `%edi` come `a` e `%esi` come `b`, registra il confronto e legge la `cmovg` come `a > b ? a : b`, che è il testo del sorgente. `abs_int` è `movl %edi, %eax; negl %eax; cmovsl %edi, %eax` e si legge come `-x < 0 ? x : -x`; AArch64 la scrive come `cmp w0, #0; cneg w0, w0, mi` e si legge come `x < 0 ? -x : x`. `is_pos` è `xorl %eax, %eax; testl %edi, %edi; setg %al`, che si legge come `(x > 0)`. Si chiama `-fif-conversion` nei termini di GCC e selezione `cmov` in quelli di LLVM. Il pass `X86CmovConversion` di LLVM può riportare una `cmov` a branch quando lo giudica conveniente, ed è per questo che lo stesso sorgente può mostrare l'una o l'altra forma in un ciclo.

A `-O0` nessuna di queste esiste. `clamp_max` è un confronto, una `jle`, due store nello stesso slot e un load. Il riconoscitore non riporta nulla a `-O0` e riporta `branchless select` da `-O1`, che è uno dei fatti che la figura rende visibili.

`mul9` è una sola `leal (%rdi,%rdi,8), %eax`, e il riconoscitore riporta `strength reduction` con `x * 9`, perché il sorgente moltiplica per 9. Lo fa solo quando il sorgente ha quel fattore; una `lea` che scala un indice di tabella non è una moltiplicazione.

## Due funzionalità di hardening che sembrano idiomi

Lo stack protector è una funzionalità del compilatore, e lascia una forma che un agent altrimenti leggerà come logica del programma. `canary.c` compilato con `-fstack-protector-strong` per x86-64 Linux dà:

```text
       7: 64 48 8b 04 25 28 00 00 00   	movq	%fs:0x28, %rax
      10: 48 89 44 24 40               	movq	%rax, 0x40(%rsp)
      26: 64 48 8b 0c 25 28 00 00 00   	movq	%fs:0x28, %rcx
      2f: 48 3b 4c 24 40               	cmpq	0x40(%rsp), %rcx
      34: 75 05                        	jne	0x3b <with_canary+0x3b>
      3b: e8 00 00 00 00               	callq	0x40 <plain_leaf>
		000000000000003c:  R_X86_64_PLT32	__stack_chk_fail-0x4
```

`%fs:0x28` è `stack_guard` in `tcbhead_t` di glibc, all'offset di byte 40, e `getIRStackGuard` di LLVM nomina quello slot per glibc, bionic e Fuchsia. Il prologo copia la guardia sopra il buffer, l'epilogo confronta, e il percorso di fallimento chiama `__stack_chk_fail`. Su AArch64 Linux la guardia viene dalla globale `__stack_chk_guard` attraverso la GOT con `adrp` e `ldr`, e il fallimento è `bl __stack_chk_fail`. Il riconoscitore riporta la sorgente della guardia, lo slot, il confronto e la chiamata di fallimento. `plain_leaf`, che non ha array, non ha canary sotto `strong`, che protegge le funzioni con array, `alloca` o variabili locali di cui si prende l'indirizzo. Le note di ricerca registrano anche la forma MSVC sotto `/GS`, un cookie mescolato con `%rsp` e controllato da `__security_check_cookie`; su questa macchina non esiste un linker MSVC, quindi quella forma è descritta solo a partire dall'output assembly del compilatore.

`-fcf-protection=full` mette `endbr64`, byte `f3 0f 1e fa`, come prima istruzione di ogni funzione. È un landing pad per i salti indiretti sui processori con control-flow enforcement, e altrove viene eseguita come una `nop`. I pattern di inizio funzione x86-64 di Ghidra includono per questo le varianti con prefisso `endbr64` di `push rbp; mov rbp, rsp`. Il riconoscitore la riporta come `cet landing pad`, così una funzione che inizia con quattro byte insoliti non viene scambiata per dati.

## Cosa piegano i decompilatori

Ogni decompilatore della lezione 37 esegue alcune di queste derivazioni come regole di riscrittura. Il decompilatore di Ghidra le nomina in `ruleaction.cc`. `RuleDivOpt` è "Convert INT_MULT and shift forms into INT_DIV or INT_SDIV", con le forme `sub( (zext(V)*c), d) >> e => V / (2^n/(c-1)) where n = d*8 + e` e la variante con segno con `sext` e `s>>`. `RuleModOpt` è "Simplify expressions that optimize INT_REM and INT_SREM". `RuleDivTermAdd` gestisce la correzione per addizione, `RuleSignDiv2` trasforma `(V + -1*(V s>> 31)) s>> 1` in `V s/ 2`, e `RulePositiveDiv` trasforma una divisione con segno di valori con bit di segno a zero in quella senza segno. La lezione 37 ha catturato Ghidra 12.1.4 su `grade` della lezione 33 a `-O1`, e l'output dice `uVar2 = param_1 / 10 - 6;`. La divisione è piegata.

L'input di quelle regole è visibile senza Java. pypcode 4.0.1 del venv esegue il lifting con la stessa specifica SLEIGH che usa Ghidra, e `code/fixtures/idioms-x86_64-O2.lifts.json` contiene il P-code grezzo di `div10s`: 112 voci per sette istruzioni, di cui 7 sono i marcatori `IMARK` che aprono ogni istruzione, tra cui `RAX = RAX * unique[95a00:8]` dopo `unique[95a00:8] = sext(0x66666667)`, `RCX = RCX >> unique[d1a00:4]` e `RAX = RAX s>> unique[c5c00:4]`. La `shrq` porta 41 operazioni e la `sarq` ne porta 40, e la maggior parte calcola i flag. `RuleDivOpt` riconosce la moltiplicazione e i due shift in questo flusso, e l'eliminazione del codice morto rimuove i flag che nessuno legge.

angr 10.0.3 è stato eseguito sul nostro oggetto `-O2`, e `idioms-x86_64-O2.angr.json` contiene l'output del suo decompilatore per 20 funzioni. Piega la forma senza segno: `div10u` è `return a0 / 10;`. Non piega la forma con segno: `div10s` è `v1 = a0 * 1717986919; return ((long long)(v1) >> 0x22) + (v1 >> 63);` e `mod10s` è `a0 - (...) * 2 * 5`. Per `div7u` stampa `(a0 / 7 + ((a0 * 6 / 7 & 0xffffffff) >> 1 & 0xffffffff) & 0xffffffff) >> 2`, dove i termini di correzione sopravvivono come aritmetica. Piega `mul9` in `a0 * 9`, `linear_switch` in `(a0 < 7 ? a0 * 10 + 10 : 0xffffffff)`, `clamp_max` in `((int)a1 < (int)a0 ? a0 : a1)`, `is_pos` in `a0 > 0` e `fill` in `return memset(a0, 0, a1);`. Stampa `table_switch` come un load `*(int *)(4 * a0 + 4195400)` senza i valori, `sum_n` con gli intrinseci `_mm_add_epi32` e `_mm_shuffle_epi32`, e `tail_caller` come `tail_target(); return;` con l'argomento perso. In `digest` la jump table diventa `goto *((void *)(...))` con l'aritmetica della tabella scritta per esteso.

radare2 6.2.4 e rizin 0.9.1, compilati dai sorgenti nella cache di ricerca, sono stati eseguiti sullo stesso oggetto. `pdc` di radare2 stampa `div10s` come `rax = rax * 0x66666667; rcx >>>= 0x3f; rax >>= 0x22; eax += ecx`, uno pseudo-C a livello di registri senza alcun folding, e `table_switch` come `eax = dword [rcx + rax*4]` con un commento `RELOC 32 .rodata` sulla `lea`. rizin non ha un decompilatore integrato; il suo `aoi` stampa il RzIL della `imul` come prodotto a 128 bit. lldb-1703.0.236.21 carica l'oggetto ELF e il suo `disassemble -n div10s` stampa le stesse sette istruzioni di `llvm-objdump`, perché entrambi usano il disassemblatore di LLVM. Capstone 5.0.7 decodifica gli stessi byte e riporta gruppi come `ret` e `mode64`; è un decodificatore, e un idioma non è mai nell'output di un decodificatore. IDA Pro e Binary Ninja non sono stati eseguiti qui. La loro documentazione descrive le fasi in cui avviene questo tipo di riscrittura, l'ottimizzazione del microcode e i pass da MLIL a HLIL, e questa lezione non afferma nulla su quali idiomi piegano.

Compiler Explorer è lo strumento per la direzione in avanti. Incolla `idioms.c`, scegli una voce di compilatore come "x86-64 clang 18.1.0" o "ARM64 GCC 14.2.0" e imposta i flag. Il servizio elenca circa 1.050 voci di compilatori C e ha un'API: `GET /api/compilers/c` restituisce gli identificatori e `POST /api/compiler/<id>/compile` restituisce l'assembly come JSON. L'articolo di Matt Godbolt su ACM Queue del 2019 percorre con questo strumento gli idiomi di divisione, population count, condizionale concatenato e sommatoria. Usalo per l'output di GCC, che questa macchina non può produrre, e confronta le soglie delle jump table di GCC e i default di vettorizzazione a `-O2` di GCC 12 con l'output di clang nelle fixture.

## Costruiscilo

Esegui la demo:

```bash
cd phases/13-tools-and-protocols/39-compiler-idioms-and-optimization
python3 code/main.py
npx tsx code/main.ts
```

L'output è un unico report JSON. Per ciascuna delle 18 build elenca ogni funzione e i suoi idiomi, con kind, forma sorgente, indirizzi di prova, verifica e campi di dettaglio. Termina con una matrice dei kind per build, il confronto `-O2` contro `-O3` per entrambe le architetture e la lista `unverified`.

Forma attesa:

```json
{
  "builds": {
    "idioms-x86_64-O2": {
      "arch": "x86_64", "level": "O2", "flags": "x86_64",
      "functions": {
        "div7u": [{"kind": "division", "source": "x / 7", "evidence": ["0x30", "0x32", "0x39", "0x3d", "0x3f", "0x41", "0x43"], "verified": true, "form": "magic multiply with add fix-up", "magic": "0x24924925", "effectiveMagic": "0x124924925", "shift": 35, "...": "..."}],
        "table_switch": [{"kind": "switch", "source": "switch (k) as lookup table", "table": ".rodata+0x28", "entries": 7, "values": [10, 20, 30, 40, 50, 60, 71], "...": "..."}],
        "sum_n": [{"kind": "vector loop", "lanes": 4, "accumulators": 2, "elementsPerIteration": 8, "...": "..."}]
      }
    }
  },
  "kindMatrix": {"idioms-x86_64-O2": {"division": 5, "modulo": 3, "switch": 6, "vector loop": 3, "...": "..."}},
  "sameCodeAtO2AndO3": {"x86_64": {"identical": true}, "arm64": {"identical": false, "differences": ["..."]}},
  "unverified": []
}
```

Leggi `code/main.py` in quest'ordine:

1. `parse_listing()` trasforma il testo di `llvm-objdump -d -r` in funzioni, istruzioni e rilocazioni associate per entrambe le architetture.
2. `ElfFile` legge sezioni, simboli e voci `.rela.*`, e `words()` legge le voci delle tabelle.
3. `magic_numbers()`, `divisor_from_magic()` e `evaluate_division()` sono la derivazione di Granlund-Montgomery in avanti, all'indietro e come sequenza di istruzioni.
4. `parse_source()` estrae dal file C i costrutti di cui ha bisogno la verifica.
5. `Evaluator` è il pass simbolico blocco per blocco che dà un nome a registri e slot dello stack.
6. `find_divisions()` e `find_modulos()` riconoscono le forme con moltiplicazione, shift, correzione, moltiplicazione di ritorno e potenza di due.
7. `find_switches()` classifica jump table, tabelle di lookup, mappe lineari, catene di select, alberi di confronti e catene di confronti.
8. `find_vector_loops()`, `find_unrolled_loops()`, `find_tail_calls()`, `find_inlined_calls()`, `find_selects()`, `find_memory_builtins()`, `find_stack_protector()`, `find_cet()` e `find_strength_reduction()` coprono il resto.
9. `analyze_function()` li esegue in ordine, passando il nome del risultato di ogni idioma al valutatore successivo.

Esistono altri tre comandi. `python3 code/main.py scan FILE.objdump.txt [FUNCTION]` esegue il riconoscitore su un solo listato, con l'oggetto e il file C corrispondente trovati accanto. `python3 code/main.py magic DIVISOR [signed]` stampa il moltiplicatore, lo shift, l'errore e se l'identità vale sui valori limite. `python3 code/main.py figure-data` stampa i dati che la figura incorpora.

## Usalo

Usa il riconoscitore in quest'ordine su un nuovo oggetto che hai compilato.

1. Cattura `llvm-objdump -d -r` dall'oggetto e tieni accanto il comando esatto del compilatore. Il riconoscitore legge l'architettura dall'intestazione del listato.
2. Esegui `scan` sul listato e leggi per prime le voci `unverified`. Ciascuna è un costrutto che il parser del sorgente non ha visto oppure una forma che il riconoscitore ha letto male, ed entrambe meritano uno sguardo agli indirizzi di prova.
3. Per ogni divisione, leggi il campo `algorithm`. Quando `clangMatchesAlgorithm` è true, il compilatore ha scelto lo shift valido minimo. Quando è false, il compilatore aveva un motivo che ancora non conosci; annota le costanti.
4. Per ogni switch, confronta il `lowering` tra i livelli che hai compilato. Una tabella che diventa un albero, o un albero che diventa una tabella, segna una soglia che puoi nominare dal sorgente di LLVM.
5. Per ogni ciclo, leggi `elementsPerIteration` e `scalarRemainderLoop`, poi conferma che i due back edge riportati dalla lezione 33 siano un solo ciclo sorgente.
6. Esegui un decompilatore sullo stesso oggetto, cita il suo testo accanto a ogni idioma e annota quali ha piegato. Quel registro è la baseline per la lezione 45.

## Laboratorio interattivo

### Laboratorio A: deriva un numero magico, poi trovalo

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/39-compiler-idioms-and-optimization/code
python3 -q
```

Esegui:

```python
from main import *
magic_numbers(10), magic_numbers(10, signed=True)
magic_numbers(7), magic_numbers(7, signed=True)
divisor_from_magic(0x66666667, 34, signed=True), divisor_from_magic(0x66666667, 33, signed=True)
```

Calcola `ceil(2^35 / 10)` su carta prima della prima chiamata. Poi aggiungi una funzione `unsigned div13(unsigned x) { return x / 13; }` a una copia di `idioms.c`, compilala a `-O2` con il comando in `build_fixtures.sh` e confronta la costante nel listato con `magic_numbers(13)`.

### Laboratorio B: la tabella e l'albero

```python
listing = load_listing("idioms-x86_64-O2.objdump.txt")
elf = load_elf("idioms-x86_64-O2.o")
sources = load_source("idioms.c")
[i.to_dict() for i in analyze_function(listing, "table_switch", elf, sources)]
[i.to_dict() for i in analyze_function(listing, "sparse_switch", elf, sources)]
elf.words(".rodata", 0x28, 7)
```

Riporta `71` a `70` in una copia di `table_switch`, ricompila a `-O2` e guarda la tabella di lookup diventare una mappa lineare. Poi cambia un valore di caso in 1000 e guarda che resti una tabella `ArrayKind`.

### Laboratorio C: il ciclo con tre impostazioni

```python
for name in ("idioms-x86_64-O1", "idioms-x86_64-O2", "idioms-x86_64-novec-O2"):
    print(name, [i.source for i in analyze_function(load_listing(name + ".objdump.txt"), "sum_n", load_elf(name + ".o"), sources)])
```

Disegna a mano il control-flow graph di `sum_n` a `-O2`, segna la guardia, la maschera, il corpo vettoriale, la riduzione e il ciclo di resto, e confronta con i campi `detail`.

### Laboratorio D: il quoziente condiviso

```python
for name in ("idioms-x86_64-O1", "idioms-arm64-O1"):
    print([(i.kind, i.source, i.detail.get("sharedQuotient")) for i in analyze_function(load_listing(name + ".objdump.txt"), "digest", load_elf(name + ".o"), sources)])
```

Leggi il listato `-O1` di `digest` e trova le due istruzioni che combinano il quoziente con la sua correzione di segno su x86-64. Poi spiega perché la build AArch64 ne richiede una sola.

## Laboratorio pratico

Aggiungi trucchi sui bit alle fixture ed estendi il riconoscitore.

Requisiti:

- Scrivi le funzioni `popcount`, `ctz` e `rotl` con i builtin di GCC e una rotazione con shift e or, compilale a `-O2` con e senza `-mpopcnt -mbmi`, e committa gli oggetti con i loro listati.
- Riconosci la sequenza di population count `0x55555555`, `0x33333333`, `0x0f0f0f0f`, `0x01010101` che `TargetLowering::expandCTPOP` emette, e riportala come `popcount` con le quattro costanti come prova.
- Riconosci `rep bsfl` come la codifica `tzcnt`-o-`bsf` e `roll %cl` come la rotazione, e decodifica entrambe nel builtin.
- Aggiungi i nuovi kind alla verifica di `parse_source()`, così che un idioma `popcount` sia verificato solo quando il sorgente chiama `__builtin_popcount`.
- Aggiungi un test per ogni idioma che legga le costanti dal listato della fixture.

Il successo significa che `python3 code/main.py` riporta i tre nuovi kind con `verified: true` in entrambe le build, e la suite riporta ancora una lista `unverified` vuota.

## Artefatto della lezione

Questa lezione include `outputs/skill-compiler-idioms-and-optimization.md`. Usalo per trasformare un listato, un oggetto e il suo sorgente in un report di idiomi verificato con un confronto tra decompilatori. Richiede indirizzi di prova per ogni affermazione, la derivazione del numero magico per ogni divisione, il tipo di abbassamento e la sorgente delle voci per ogni switch, e una riga di decompilatore citata per ogni idioma.

## Verificalo

Esegui la demo e la suite deterministica:

```bash
cd phases/13-tools-and-protocols/39-compiler-idioms-and-optimization
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

La verifica deve dimostrare che:

- il parser del listato legge 25 funzioni dall'oggetto `-O2`, conserva i byte e associa `R_X86_64_PC32 .rodata+0x24` alla `leaq` in `table_switch`
- il lettore ELF restituisce `[10, 20, 30, 40, 50, 60, 71]` da `.rodata+0x28` e dieci rilocazioni in `.rela.rodata`
- `magic_numbers` restituisce `0xcccccccd` con shift 35, `0x66666667` con 34, `0x124924925` con 35 e la forma con addizione, `0x55555556` con 32 e `0xaaaaaaab` con 33
- l'identità vale sui valori limite a 32 bit per ogni divisore da 2 a 64 che non sia una potenza di due, con e senza segno
- `divisor_from_magic` recupera 10, 5, 7 e 3 dalle loro coppie e rifiuta una coppia sbagliata
- la sequenza di correzione per addizione calcola esattamente `n // 7`
- le quattro divisioni x86-64 riportano il moltiplicatore, lo shift, il divisore e la forma corretti, e le quattro divisioni AArch64 decodificano `mov` e `movk`
- `-O0` usa `divl` e `idivl`, `-O0 -fast-isel=false` usa la moltiplicazione, e `digest` a `-O0` mescola le due
- il modulo è riconosciuto come moltiplicazione di ritorno, `msub`, potenza di due, `sdiv` più `mul` più `subs`, e `idivl` hardware
- un quoziente condiviso mantiene sia la divisione sia il modulo a `-O1`
- i cinque abbassamenti sono classificati a `-O2` su entrambe le architetture, con la formula, i valori, i target, i pivot e l'espressione di select
- gli switch a `-O0` sono jump table su x86-64 e catene di confronti su AArch64
- lo switch di `digest` è una jump table, poi una tabella di lookup con fattore piegato 16, poi una jump table con quattro target distinti su x86-64, e un albero di confronti con il test di intervallo da 9 a 10 su AArch64
- `-fno-jump-tables` produce alberi di confronti, e `dispatch` a 16 casi legge i suoi target dalle rilocazioni su x86-64 e da una tabella di byte compressa su AArch64
- il ciclo vettoriale riporta 4 corsie, 2 accumulatori, 8 elementi per iterazione, la maschera, la guardia, la riduzione e il ciclo di resto
- i cicli a numero di iterazioni fisso sono completamente vettorizzati o completamente srotolati, e `-fno-vectorize` srotola per 8
- `-O1` non ha vettorizzazione, `-O2` e `-O3` sono identici su x86-64, e su AArch64 differiscono solo in `call_switch`, dove `-O3` ha 17 istruzioni e `-O2` ne ha 18
- `-fno-builtin` trasforma il ciclo di store in un ciclo di store vettorizzato e mantiene `memcpy` una chiamata
- sono riconosciute le tail call, la sostituzione con `memset`, la copia inline da 16 byte e la copia a due move di `-O0`
- il callee inlined viene trovato da `-O1` dalla forma del suo corpo
- le select si decodificano in `a > b ? a : b`, `-x < 0 ? x : -x`, `(x > 0)` e `sum % 10 < 5 ? sum % 10 : 5`
- lo stack protector riporta `%fs:0x28`, lo slot e `__stack_chk_fail`, e `endbr64` è riportata su ogni funzione della build CET
- il parser del sorgente legge i parametri puntatore a funzione, i casi dello switch, le chiamate e i nomi degli accumulatori
- ogni idioma in ogni build è verificato e le matrici dei kind coincidono
- la figura interattiva incorpora gli stessi dati che produce l'analisi

## Modi di fallimento in produzione

| Fallimento | Cosa riporta lo strumento debole | Cosa deve dimostrare l'analisi |
|---|---|---|
| Moltiplicazione per una grande costante dispari | "multiplies by 1717986919" | La costante è `ceil(2^s / d)` per un solo `d`, l'errore soddisfa il limite e lo shift è il minimo valido |
| Correzione per addizione dopo uno shift a 32 bit | Cinque istruzioni aritmetiche | Il moltiplicatore è largo 33 bit e la coda è la forma con addizione dello stesso metodo |
| Stesso moltiplicatore, shift diverso | Lo stesso divisore | Lo shift seleziona il divisore: 34 è 10, 33 è 5 |
| Modulo con segno per potenza di due | "adds 7, masks, subtracts" | Il bias arrotonda verso zero e il risultato è `x % 8` |
| Load indicizzato da `.rodata` | "a jump table" | Una tabella di lookup di valori, con voci lette dai byte all'addendo più 4 |
| Aritmetica affine e una `cmov` | "computes 10k + 10" | Uno switch abbassato come mappa lineare, verificato rispetto a ogni caso del sorgente |
| Catena di confronti con divisioni ordinate | "a sequence of ifs" | Una ricerca binaria sulle costanti dei casi con i pivot nominati |
| Salto all'indietro verso un blocco di default | "a loop" | Il target esce dalla regione con un salto incondizionato; è una coda condivisa |
| Due back edge in una funzione | "two loops" | Un solo ciclo sorgente: il corpo vettoriale e il suo resto scalare |
| `jmp memset@PLT` senza `ret` | "the function has no return" | Una tail call che ritorna attraverso il callee, in sostituzione di un ciclo di store |
| Callee assente dal call graph | "never called" | Inlined: la forma del corpo del callee compare nel chiamante |
| Load e confronto di `%fs:0x28` | "reads thread-local data" | Il canary dello stack protector, con il percorso di fallimento verso `__stack_chk_fail` |
| Quattro byte strani all'inizio di una funzione | "data before the function" | `endbr64`, il landing pad CET |
| Il decompilatore mostra aritmetica grezza | "the tool is wrong" | Lo strumento non ha applicato un folding; la derivazione dà la forma sorgente e l'output citato registra la lacuna |

## Regola operativa

Riconosci la forma, esegui la derivazione al contrario e scrivi le costanti che la provano. Riporta ogni idioma con i suoi indirizzi di prova e la sua forma sorgente decodificata, verifica ciascuno rispetto al sorgente che hai compilato e cita ciò che ogni decompilatore ha stampato per gli stessi byte.

## Letture consigliate

- [Granlund, Montgomery, "Division by Invariant Integers using Multiplication" (PLDI 1994)](https://gmplib.org/~tege/divcnst-pldi94.pdf)
- [Warren, Hacker's Delight, 2nd edition, Chapter 10: Integer Division By Constants](https://www.informit.com/store/hackers-delight-9780321842688)
- [Lemire, Kaser, Kurz, "Faster Remainder by Direct Computation" (2019)](https://arxiv.org/abs/1902.01961)
- [libdivide, header-only division by runtime constants](https://github.com/ridiculousfish/libdivide)
- [LLVM `DivisionByConstantInfo.cpp`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Support/DivisionByConstantInfo.cpp)
- [LLVM `SwitchLoweringUtils.cpp`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/CodeGen/SwitchLoweringUtils.cpp) e [`TargetLoweringBase.cpp`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/CodeGen/TargetLoweringBase.cpp)
- [LLVM `SimplifyCFG.cpp`, `simplifySwitchLookup`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Transforms/Utils/SimplifyCFG.cpp)
- [LLVM Auto-Vectorization documentation](https://llvm.org/docs/Vectorizers.html) e [LLVM 3.4 release notes](https://releases.llvm.org/3.4/docs/ReleaseNotes.html)
- [LLVM `LoopIdiomRecognize.cpp`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Transforms/Scalar/LoopIdiomRecognize.cpp)
- [LLVM `X86CmovConversion.cpp`](https://github.com/llvm/llvm-project/blob/release/20.x/llvm/lib/Target/X86/X86CmovConversion.cpp)
- [LLVM `StackProtector.cpp`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/CodeGen/StackProtector.cpp) e [`X86ISelLoweringCall.cpp`, `getIRStackGuard`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/X86/X86ISelLoweringCall.cpp)
- [glibc `sysdeps/x86_64/nptl/tls.h`, `tcbhead_t`](https://sourceware.org/git/?p=glibc.git;a=blob;f=sysdeps/x86_64/nptl/tls.h)
- [GCC `tree-switch-conversion.cc`](https://github.com/gcc-mirror/gcc/blob/master/gcc/tree-switch-conversion.cc), [GCC Optimize Options](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html) e [GCC 12 release notes](https://gcc.gnu.org/gcc-12/changes.html)
- [Ghidra decompiler `ruleaction.cc`](https://github.com/NationalSecurityAgency/ghidra/blob/master/Ghidra/Features/Decompiler/src/decompile/cpp/ruleaction.cc)
- [angr decompiler documentation](https://docs.angr.io/en/latest/analyses/decompiler.html)
- [radare2 book: decompilers](https://book.rada.re/arch/decompile.html)
- [Compiler Explorer API](https://github.com/compiler-explorer/compiler-explorer/blob/main/docs/API.md)
- [Godbolt, "Optimizations in C++ Compilers: A practical journey", ACM Queue 17(5), 2019](https://queue.acm.org/detail.cfm?id=3372264)
- [Microsoft, `/GS` (Buffer Security Check)](https://learn.microsoft.com/en-us/cpp/build/reference/gs-buffer-security-check)
