# Recuperare dati e tipi: struct, array, oggetti C++ e DWARF

> Un decompilatore stampa `a->balance` quando ha una tabella dei tipi e `*(int *)(param_1 + 4)` quando non ce l'ha. Questa lezione costruisce la tabella a partire dagli accessi, legge quella vera da DWARF 5 e mostra dove le due coincidono.

**Type:** Build
**Languages:** Python, TypeScript, C, C++, x86-64 assembly
**Prerequisites:** Phase 13 · 33 (disassembly and control flow), Phase 13 · 34 (lifting to pseudocode)
**Time:** ~140 minutes

## Obiettivi di apprendimento

- Leggere l'accesso al membro di una struct come registro base più displacement, e l'accesso a un array come base più indice per stride, secondo le regole di indirizzamento dell'Intel SDM.
- Applicare a mano le regole di allineamento System V a `struct account` e spiegare ogni byte di padding.
- Costruire un pass di recupero dei tipi che trasforma gli accessi di un listato in offset dei campi, larghezze, kind, uno stride e una dimensione, con la prova per ciascuno.
- Scrivere un lettore DWARF 5 per `.debug_info`, `.debug_abbrev`, `.debug_str_offsets` e `.debug_addr` di un oggetto rilocabile, e verificarlo con `llvm-dwarfdump`.
- Confrontare il layout recuperato con il layout DWARF e nominare ogni differenza come prova mancante, accesso unificato o kind non dimostrabile.
- Leggere dalle rilocazioni una vtable C++ Itanium, il suo typeinfo e i suoi nomi mangled, e risolvere una chiamata virtuale in uno slot.

## Il problema

Hai compilato `account.c` senza `-g` e hai chiesto a un agent cosa fa `bump`. L'agent ha mandato l'oggetto a Ghidra 12.1.4 e ha ottenuto questo:

```c
void bump(long param_1,int param_2)
{
  *(int *)(param_1 + 4) = param_2 + *(int *)(param_1 + 4);
  return;
}
```

Lo stesso sorgente compilato con `-g` dà questo dallo stesso decompilatore:

```c
int bump(account *a,int by)
{
  a->balance = by + a->balance;
  return a->balance;
}
```

Le istruzioni sono identiche nei due oggetti. La differenza è una tabella dei tipi. Con la tabella il decompilatore sa che il primo parametro punta a una struttura di 32 byte il cui campo all'offset 4 è un `int` da 4 byte chiamato `balance`. Senza di essa il decompilatore sa solo che in `%rdi` è arrivato qualcosa largo 8 byte e che 4 byte a `+4` sono stati letti e scritti.

Tutto ciò che sta in quella tabella ha una fonte. L'offset 4 viene dal byte di displacement di `addl 0x4(%rax), %ecx`. La larghezza 4 viene dal suffisso `l`. Il nome viene da una voce `DW_TAG_member` in `.debug_info`. Questa lezione costruisce entrambe le metà: un pass che recupera ciò che le istruzioni dimostrano, e un lettore che decodifica ciò che il compilatore ha registrato. Il divario tra le due è ciò che costa un nome di tipo.

```figure
re-41-struct-recovery
```

## L'accesso a un membro è un displacement

Intel SDM Volume 1, sezione 3.7.5, definisce l'indirizzo effettivo come `Offset = Base + (Index * Scale) + Displacement`, con una scala di 1, 2, 4 o 8 e un displacement di 8, 16 o 32 bit. La sezione 3.7.5.1 aggiunge la forma in modalità 64 bit `RIP + Displacement`. L'accesso al membro di una struct usa la prima forma senza indice: il registro base contiene l'indirizzo dell'oggetto e il displacement è l'offset del membro. L'accesso a un array aggiunge il termine dell'indice, e la scala o una moltiplicazione separata porta la dimensione dell'elemento.

Prendi `bump` a `-O0`. Il listato di `llvm-objdump -d -r` dice:

```text
       4: 48 89 7d f8                  	movq	%rdi, -0x8(%rbp)
       e: 48 8b 45 f8                  	movq	-0x8(%rbp), %rax
      12: 03 48 04                     	addl	0x4(%rax), %ecx
      15: 89 48 04                     	movl	%ecx, 0x4(%rax)
```

Decodifica `03 48 04` con le regole della lezione 33. `03` è `ADD r32, r/m32`. Il ModRM `48` è `01 001 000`: `mod = 01` significa un operando in memoria con displacement a 8 bit, `reg = 001` è `%ecx`, `r/m = 000` è `%rax`. Il byte di displacement è `04`. L'istruzione legge 4 byte a `%rax + 4` e li somma in `%ecx`. Il suffisso `l` che stampa `llvm-objdump` è la dimensione dell'operando, quindi il campo è largo 4 byte. `%rax` veniva dallo slot di frame a `-0x8(%rbp)`, e quello slot aveva ricevuto `%rdi`, il primo argomento intero nella convenzione di chiamata System V. Ne seguono tre fatti: il primo parametro è un puntatore, l'oggetto a cui punta ha un campo da 4 byte all'offset 4, e `bump` legge e scrive quel campo.

Nulla in questi byte dice `int`, `balance` o `struct account`. Nulla dice quanto sia grande l'oggetto. I restanti 28 byte della struct sono invisibili a `bump`.

## Le regole di layout System V

La psABI x86-64, sezione 3.1.2, dà tre regole per gli aggregati. "Structures and unions assume the alignment of their most strictly aligned component. Each member is assigned to the lowest available offset with the appropriate alignment. The size of any object is always a multiple of the object's alignment." La Figura 3.1 dello stesso documento dà dimensioni e allineamenti degli scalari: `char` 1 e 1, `short` 2 e 2, `int` 4 e 4, `double` 8 e 8, qualsiasi puntatore 8 e 8.

Applica le regole alla struct in `account.c`:

```c
struct account {
    char kind;
    int balance;
    short code;
    double rate;
    const char *label;
};
```

| Membro | Dimensione | Allineamento | Offset minimo che va bene | Padding prima |
|---|---|---|---|---|
| `kind` | 1 | 1 | 0 | 0 |
| `balance` | 4 | 4 | 4 | 3 (byte da 1 a 3) |
| `code` | 2 | 2 | 8 | 0 |
| `rate` | 8 | 8 | 16 | 6 (byte da 10 a 15) |
| `label` | 8 | 8 | 24 | 0 |

L'ultimo membro finisce a 32. L'allineamento più stretto è 8, e 32 è un multiplo di 8, quindi la dimensione è 32 senza padding finale. Nove byte su 32 sono padding, e la psABI dice "The contents of any padding is undefined".

L'ordine dei membri decide la dimensione. Gli stessi cinque membri nell'ordine `double, pointer, int, short, char` occupano gli offset 0, 8, 16, 20, 22 e terminano a 23, che si arrotonda a 24. `sysv_layout()` in `code/main.py` applica le tre regole e produce entrambi i risultati. Il modulo `ctypes` di Python applica le stesse regole attraverso la convenzione del compilatore dell'host, e `ctypes.sizeof`, `ctypes.alignment` e l'`.offset` di ogni campo danno 32, 8 e `0, 4, 8, 16, 24` per la stessa struct. Il programma stesso stampa la terza copia quando lo compili ed esegui su questa macchina:

```text
sizeof 32 align 8
kind 0 balance 4 code 8 rate 16 label 24
sum 315 tag -3 projected 318.75 label_length 7
```

Quella build nativa è arm64. L'Arm AAPCS64 enuncia le stesse regole sugli aggregati nella sua sezione 5.10.1, e il documento Apple per arm64 mantiene queste cinque dimensioni di scalari, quindi i numeri coincidono tra i due target. Gli oggetti x86-64 della lezione sono compilati con `-target x86_64-unknown-linux-gnu` così che il lettore ELF della lezione 33 e il lettore DWARF qui sotto funzionino su di essi.

## Leggi a mano il resto della struct

`bump` vede un solo campo. Le altre quattro funzioni in `account.c` vedono il resto, e ciascuna mostra una forma di istruzione diversa. Tutti gli indirizzi qui sotto vengono da `account-x86_64-O0-g.objdump.txt`.

`sum_balances` indicizza un array della struct:

```text
      51: 48 8b 45 f8                  	movq	-0x8(%rbp), %rax
      55: 48 63 4d ec                  	movslq	-0x14(%rbp), %rcx
      59: 48 c1 e1 05                  	shlq	$0x5, %rcx
      5d: 48 01 c8                     	addq	%rcx, %rax
      60: 8b 40 04                     	movl	0x4(%rax), %eax
```

`%rax` è `list`, `%rcx` è `i` esteso con segno a 64 bit, e `shlq $0x5` lo moltiplica per 32. Dopo l'`addq`, `%rax` è `list + 32 * i`, e il load legge 4 byte all'offset 4 dell'elemento `i`. Il conteggio dello shift è l'unico punto di questo oggetto in cui la dimensione della struct compare come numero. Il ciclo che contiene queste istruzioni va da `0x49` al `jmp 0x49` a `0x72`.

`tag` legge due campi stretti:

```text
      8c: 0f be 00                     	movsbl	(%rax), %eax
      98: 0f bf 48 08                  	movswl	0x8(%rax), %ecx
```

`movsbl` carica un byte all'offset 0 e lo estende con segno, quindi il campo a 0 è un intero con segno da 1 byte. `movswl` carica due byte all'offset 8 con estensione del segno, quindi il campo a 8 è un intero con segno da 2 byte. A `-O1` il primo accesso diventa `cmpb $0x6c, (%rdi)`, che dice ancora 1 byte all'offset 0 e non dice nulla sul segno.

`projected` legge un float:

```text
      cc: f2 0f 2a 40 04               	cvtsi2sdl	0x4(%rax), %xmm0
      d5: f2 0f 59 40 10               	mulsd	0x10(%rax), %xmm0
```

`cvtsi2sdl` converte un intero con segno a 32 bit dalla memoria in un double, il che conferma che l'offset 4 contiene un intero con segno da 4 byte. `mulsd` moltiplica per un double dalla memoria, quindi l'offset 16 contiene un valore in virgola mobile da 8 byte.

`label_length` legge un puntatore e poi lo segue:

```text
      f3: 48 8b 40 18                  	movq	0x18(%rax), %rax
      f7: 48 63 4d f4                  	movslq	-0xc(%rbp), %rcx
      fb: 80 3c 08 00                  	cmpb	$0x0, (%rax,%rcx)
```

La `movq` legge 8 byte all'offset 24. Da sola è un intero da 8 byte o un puntatore. La `cmpb` usa il valore caricato come base di un operando in memoria. Un valore usato come indirizzo è un puntatore. La `cmpb` legge 1 byte all'indice `%rcx` da esso, e a `-O1` il puntatore viene avanzato con `leaq 0x1(%rcx), %rcx` dentro il ciclo, quindi gli elementi puntati distano 1 byte l'uno dall'altro.

Metti insieme le cinque funzioni e la struct è `{ i8 a 0, i32 a 4, i16 a 8, f64 a 16, pointer a 24 }` con uno stride di 32. I vuoti da 1 a 3 e da 10 a 15 sono esattamente il padding che le regole della psABI avevano previsto. Ciò che le istruzioni non dicono: i nomi dei membri, che il puntatore è `const char *`, il tipo dichiarato del byte con segno a 0, che il sorgente scrive `char`, e che le cinque funzioni ricevono lo stesso tipo. L'ultima affermazione viene da `main`, che passa un solo oggetto di frame a tutte e cinque. A `-O0` i siti di chiamata lo rendono visibile: `leaq -0x70(%rbp), %rdi` seguito da `addq $0x20, %rdi` prima di `callq bump`, e `addq $0x40, %rdi` prima di `callq tag`. Gli offset 0, `0x20` e `0x40` sono tre elementi di un solo array, e la `memcpy` di `0x60` byte che lo riempie sono 96 byte, cioè tre elementi da 32.

## Il pass

`trace_function()` in `code/main.py` percorre le istruzioni di una funzione in ordine di indirizzo e mantiene un piccolo stato astratto. Un holder è un registro a 64 bit o uno slot di frame come `-0x8(%rbp)`. Ogni holder ha uno di tre valori. Un `Pointer` è una radice più un offset costante più un insieme di stride, dove uno stride registra che a esso è stato sommato un multiplo sconosciuto di quel numero di byte. Un `Index` è un intero di valore sconosciuto che è un multiplo di una scala. Qualsiasi altra cosa è niente.

Lo stato parte con i sei registri argomento System V che contengono da `Pointer("param0", 0)` a `Pointer("param5", 0)`. Poi ogni istruzione applica una regola:

- Una `movq` tra un registro a 64 bit e uno slot di frame copia il valore. Una scrittura a 32 bit o più stretta in un registro lo rende un `Index` con scala 1.
- Una `leaq` con base puntatore produce un puntatore con il displacement sommato, e con un registro indice aggiunge `scale * index_scale` agli stride. Una `leaq` la cui base è `%rbp` o `%rsp` nomina un oggetto di frame, ed è così che `main` passa `rows`.
- `shlq $n` su un `Index` moltiplica la sua scala per `2^n`, e `imulq $k` la moltiplica per `k`.
- `addq` di un puntatore e di un indice mantiene il puntatore e aggiunge la scala dell'indice agli stride. `addq $k` a un puntatore sposta il suo offset e viene registrato anche come incremento di quel registro.
- Una chiamata rende sconosciuti tutti i registri caller-saved, e i registri argomento che contengono puntatori vengono registrati come sito di chiamata.
- Ogni operando in memoria il cui registro base contiene un puntatore diventa un `Access` con la radice e l'offset del puntatore, la larghezza e il kind dal mnemonico e un flag di store.

Larghezza e kind vengono dal solo mnemonico. `access_width()` mappa i suffissi `b`, `w`, `l` e `q` a 1, 2, 4 e 8 byte, `movsbl` e `movswl` a load stretti con segno, `movzbl` a senza segno, le istruzioni SSE scalari `sd` e `ss` a float da 8 e 4 byte, `cvtsi2sdl` a una sorgente intera con segno da 4 byte, e la famiglia `movaps` da 16 byte a un vettore. `leaq` e le forme `nop` non sono accessi.

```python
if memory.base in FRAME_REGISTERS:
    return Pointer(f"frame({memory.base}{format_signed(memory.displacement) if memory.displacement else ''})", 0)
base = env.get(memory.base)
if not isinstance(base, Pointer):
    return Unknown
strides = set(base.strides)
if memory.index is not None:
    index_value = env.get(memory.index)
    strides.add((index_value.scale if isinstance(index_value, Index) else 1) * memory.scale)
return Pointer(base.root, base.offset + memory.displacement, frozenset(strides), base.origin)
```

Un load di 8 byte attraverso un puntatore produce un nuovo puntatore la cui radice nomina il campo da cui è venuto, come `param0->0x18`. Quando quel valore viene poi usato come base, o avanzato con `leaq`, il campo da cui veniva viene marcato come puntatore dimostrato. È la regola che trasforma l'offset 24 da "8 byte" in "puntatore".

### Quattro tipi di prova per lo stride

`infer_layout()` unisce gli accessi di ogni funzione testimone e raccoglie lo stride da quattro fonti, ciascuna con l'istruzione che l'ha prodotto.

| Kind | Da dove viene | Build che lo mostra |
|---|---|---|
| `scale` | un `Index` con scala superiore a 1 ha raggiunto un puntatore, da `shlq $0x5` o `imulq` | `-O0`, `shlq $0x5, %rcx` a `0x59` |
| `loop-step` | un incremento a 64 bit del registro base o indice dentro un ciclo che contiene anche l'accesso | `-O1`, `addq $0x20, %rdx` a `0x24` |
| `offset-delta` | accessi della stessa larghezza attraverso un registro base dentro un ciclo, a offset distanti una costante | `-O2`, otto load a distanza 32 |
| `call-site` | gli offset a cui un oggetto di frame viene passato alle funzioni testimone | `-O0`, `main` passa `rows`, `rows+0x20`, `rows+0x40` |

Un ciclo è un `jmp` all'indietro o un branch condizionale, e un incremento conta solo quando l'intervallo del ciclo contiene sia l'incremento sia l'accesso. Quella regola esclude l'`addl $0x1, %eax` che fa avanzare `i` a `-O0`, perché è un'addizione a 32 bit e perché l'accesso non passa per `%eax`. Lo stride finale è il massimo comun divisore di tutti i valori trovati. La dimensione è lo stride quando lo stride è almeno grande quanto la fine dell'ultimo campo.

### Il ciclo vettorizzato a -O2

A `-O2` clang vettorizza `sum_balances`. Il corpo del ciclo da `0x50` a `0xaa` legge otto elementi per passata:

```text
      3b: 48 8d 87 e4 00 00 00         	leaq	0xe4(%rdi), %rax
      50: 66 0f 6e 50 80               	movd	-0x80(%rax), %xmm2
      55: 66 0f 6e 98 60 ff ff ff      	movd	-0xa0(%rax), %xmm3
      61: 66 0f 6e 90 40 ff ff ff      	movd	-0xc0(%rax), %xmm2
      69: 66 0f 6e a0 20 ff ff ff      	movd	-0xe0(%rax), %xmm4
      7d: 66 0f 6e 10                  	movd	(%rax), %xmm2
      81: 66 0f 6e 58 e0               	movd	-0x20(%rax), %xmm3
      8a: 66 0f 6e 50 c0               	movd	-0x40(%rax), %xmm2
      8f: 66 0f 6e 60 a0               	movd	-0x60(%rax), %xmm4
      a0: 48 05 00 01 00 00            	addq	$0x100, %rax
      aa: 75 a4                        	jne	0x50 <sum_balances+0x40>
```

`%rax` parte da `list + 0xe4`. Gli otto displacement collocano i load agli offset `0x04, 0x24, 0x44, 0x64, 0x84, 0xa4, 0xc4, 0xe4` da `list`, cioè `4, 36, 68, 100, 132, 164, 196, 228`. L'incremento è `0x100`, cioè 256. Un pass che registra gli offset così come li vede riporta otto campi e una struct di almeno 232 byte. Il listato è corretto e la conclusione è sbagliata.

`fold_unrolled()` applica una sola regola. Dentro un ciclo, prendi gli accessi della stessa larghezza attraverso un registro base. I loro offset distano `d`, qui 32. Se il passo del ciclo è `k * d` e ci sono esattamente `k` offset distinti, il ciclo è stato srotolato `k` volte, e ogni accesso è lo stesso accesso a elemento all'offset `(offset - lowest) mod d`. Qui `256 = 8 * 32` con otto offset, quindi tutti gli otto load si ripiegano sull'offset 4, e la prova dello stride registra `offset-delta 32`, `unrolled 32` e `loop-step 256`. Il ciclo di resto scalare a `0xe0` aggiunge `scale 32` da `shlq $0x5, %rdx` e `loop-step 32` da `addq $0x20, %rdx`. Il massimo comun divisore di tutti e cinque i valori è 32.

La figura ha un pulsante che disattiva il folding. Con esso spento, la build `-O2` mostra sette campi oltre il byte 32 e nessuna dimensione. Quello stato è ciò che vede chi si fida del displacement senza il ciclo.

## DWARF 5 dai byte

La build `-g` di `account.c` porta otto sezioni di debug. `.debug_info` è di 493 byte, `.debug_abbrev` di 179, `.debug_str` di 230, `.debug_str_offsets` di 124, `.debug_addr` di 112, `.debug_line` di 312, `.debug_line_str` di 12 e `.debug_frame` di 264. L'introduzione dello standard DWARF 5 elenca `.debug_str_offsets`, `.debug_addr` e `.debug_line_str` come novità della Versione 5. Il lettore in `code/main.py` ha bisogno delle prime cinque.

### L'intestazione dell'unità

La sezione 7.5.1.1 dello standard dà l'intestazione completa dell'unità di compilazione: `unit_length`, `version`, `unit_type`, `address_size` e `debug_abbrev_offset`. I primi dodici byte di `.debug_info` sono:

```text
e9 01 00 00   unit_length = 0x1e9 = 489
05 00         version = 5
01            unit_type = DW_UT_compile
08            address_size = 8
00 00 00 00   debug_abbrev_offset = 0
```

Il byte `unit_type` è nuovo nella Versione 5, e lo standard lo dice nella stessa sezione. La lunghezza conta i byte dopo di sé, quindi l'unità successiva comincerebbe a `4 + 489 = 493`, la fine della sezione. `llvm-dwarfdump --debug-info` stampa gli stessi cinque valori sulla sua riga `Compile Unit:`, e il primo test analizza quella riga e confronta.

### Abbreviazioni

La sezione 2.1 dice che ogni debugging information entry "consists of an identifying tag and a series of attributes". La voce stessa memorizza solo un codice di abbreviazione. Il codice seleziona una dichiarazione in `.debug_abbrev` (sezione 7.5.3) che nomina il tag, dice se seguono figli ed elenca ogni attributo con la sua form. Questo oggetto ha 14 dichiarazioni. Due contano qui:

```text
[12] DW_TAG_structure_type  DW_CHILDREN_yes
     DW_AT_name              DW_FORM_strx1
     DW_AT_byte_size         DW_FORM_data1
     DW_AT_decl_file         DW_FORM_data1
     DW_AT_decl_line         DW_FORM_data1
[13] DW_TAG_member           DW_CHILDREN_no
     DW_AT_name              DW_FORM_strx1
     DW_AT_type              DW_FORM_ref4
     DW_AT_decl_file         DW_FORM_data1
     DW_AT_decl_line         DW_FORM_data1
     DW_AT_data_member_location  DW_FORM_data1
```

`parse_abbreviations()` legge un codice ULEB128, un tag ULEB128, un byte dei figli, poi coppie attributo e form fino a una coppia `0, 0`. La sezione 7.5.6 dà le codifiche delle form: `data1` è un byte, `ref4` è un offset di 4 byte relativo all'unità, `strx1` è un indice di 1 byte nella tabella degli offset delle stringhe, `sec_offset` e `data4` sono 4 byte, `addrx` è un indice ULEB128 nella tabella degli indirizzi, `exprloc` è una lunghezza ULEB128 e altrettanti byte, e `flag_present` non ha alcun byte.

### Decodifica a mano il membro balance

La voce della struttura per `account` comincia all'offset `0x195` con i byte `0c 15 20 00 03`. Il codice di abbreviazione è 12, la struttura. `DW_AT_name` è l'indice di stringa `0x15`, `DW_AT_byte_size` è `0x20` = 32, `DW_AT_decl_file` è 0 e `DW_AT_decl_line` è 3, che è la riga di `struct account {` nel sorgente.

La seconda voce di membro comincia a `0x1a3` con `0d 10 88 01 00 00 00 05 04`:

1. `0d` è l'abbreviazione 13, un membro.
2. `10` è `DW_AT_name` come `strx1`: indice di stringa 16.
3. `88 01 00 00` è `DW_AT_type` come `ref4`: offset `0x188` dall'inizio dell'unità, che è la voce `DW_TAG_base_type` chiamata `int`.
4. `00` è `DW_AT_decl_file` e `05` è `DW_AT_decl_line`: riga 5 di `account.c`.
5. `04` è `DW_AT_data_member_location`: offset 4.

La sezione 5.7.6 dice che una voce di membro "may have either a DW_AT_data_member_location attribute or a DW_AT_data_bit_offset attribute" e che una costante intera "is the offset in bytes from the beginning of the containing entity". Quel byte è lo stesso numero del displacement in `addl 0x4(%rax), %ecx`, e `compare_layouts()` è la funzione che mette i due uno accanto all'altro.

### Stringhe e indirizzi passano per due tabelle

L'indice di stringa 16 non è un offset in `.debug_str`. Il lettore prende `DW_AT_str_offsets_base` dalla voce dell'unità, che è 8, e legge la voce da 4 byte a `8 + 4 * 16` in `.debug_str_offsets`. Quella voce contiene l'offset di `"balance"` in `.debug_str`. La stessa indirezione vale per gli indirizzi. La voce di `sum_balances` comincia con i byte `07 07`: abbreviazione 7, un subprogram, poi `DW_AT_low_pc` come indice `addrx` 7. La voce da 8 byte a `8 + 8 * 7` in `.debug_addr` è `0x30`, l'indirizzo della funzione in `.text`. Le prime sei voci di quella tabella sono gli indirizzi dei sei letterali stringa.

In un oggetto rilocabile nessuna delle due tabelle contiene i valori finali. Ogni voce di `.debug_str_offsets` è zero nel file, e `.rela.debug_str_offsets` contiene 29 rilocazioni `R_X86_64_32` contro `.debug_str` con l'offset reale nell'addendo. `.debug_addr` ha 13 rilocazioni `R_X86_64_64` contro `.text` e `.rodata.str1.1`. `.debug_info` ha quattro rilocazioni proprie: l'offset delle abbreviazioni, `DW_AT_str_offsets_base` come `.debug_str_offsets+0x8`, `DW_AT_stmt_list` e `DW_AT_addr_base` come `.debug_addr+0x8`. `ElfObject.relocated()` applica `S + A` per i tipi a 32 e 64 bit prima che il lettore analizzi una sezione. Un simbolo di sezione ha valore 0 in un file oggetto, quindi il campo riceve l'addendo. `llvm-dwarfdump` fa la stessa risoluzione, ed è per questo che il suo output mostra nomi e indirizzi con ogni indice risolto.

### Tipi, funzioni e posizioni

`DwarfInfo.type_name()` segue i riferimenti `DW_AT_type`. Il membro `label` punta a un `DW_TAG_pointer_type`, che punta a un `DW_TAG_const_type`, che punta al tipo base `char`, quindi il nome si compone in `const char *`. `type_size()` restituisce `DW_AT_byte_size` per i tipi base e le strutture, 8 per un puntatore e numero di elementi per dimensione dell'elemento per un array. `type_kind()` riduce `DW_AT_encoding` di un tipo base a `int` con segno, o `float`, e un tipo puntatore a `pointer`, che è il vocabolario usato dal confronto.

`DwarfInfo.functions()` legge sei voci `DW_TAG_subprogram`. `bump` va da `0x0` a `0x21`, cioè `DW_AT_low_pc` più la lunghezza `DW_AT_high_pc`. Il suo frame base è `DW_OP_reg6 RBP`, e il suo parametro `a` ha l'espressione di posizione `91 78`: `DW_OP_fbreg` con il valore SLEB128 `0x78`, che è -8. È lo slot di frame `-0x8(%rbp)` in cui il listato ha memorizzato `%rdi` all'indirizzo `0x4`. Le informazioni di debug e le istruzioni descrivono lo stesso slot da due lati.

## Confronta i due layout

`compare_layouts()` percorre i membri DWARF e cerca un campo inferito allo stesso offset. Un membro senza campo è `no-evidence`. Un campo di dimensione diversa è `size-mismatch`. Un membro puntatore il cui campo non è mai stato dereferenziato è `pointer-unproven`. Un kind in disaccordo, come un float dove le istruzioni usavano aritmetica intera, è `kind-mismatch`. I campi inferiti che iniziano dentro un membro o dentro il padding sono `unexpected`. La dimensione confronta lo stride con `DW_AT_byte_size`.

I numeri per le tre build, da `python3 code/main.py`:

| Build | Accessi attraverso il primo parametro | Campi | Prova dello stride | Membri corrispondenti | Dimensione |
|---|---|---|---|---|---|
| `-O0` | 11 | 5 | `scale 32`, `call-site 32`, `call-site 64` | 5 su 5 | 32, coincide |
| `-O1` | 9 | 5 | `loop-step 32` | 5 su 5 | 32, coincide |
| `-O2` | 17 | 5 dopo il folding, 12 prima | `offset-delta 32`, `unrolled 32`, `loop-step 256`, `scale 32`, `loop-step 32` | 5 su 5 | 32, coincide |

I vuoti inferiti sono i byte da 1 a 3 e da 10 a 15 in ogni build, e sono esattamente i byte di padding del layout DWARF. Ogni campo inferito sta a un multiplo della propria dimensione, come richiedono le regole della psABI, e `natural_alignment_ok()` lo registra.

Aggiungi le funzioni una alla volta e il quadro cambia. Con `bump` da sola il layout è un campo all'offset 4, la dimensione è sconosciuta e il limite inferiore è 8. `sum_balances` aggiunge lo stride. `tag` aggiunge gli offset 0 e 8. `projected` aggiunge il float a 16. `label_length` aggiunge il puntatore a 24 e dimostra che è un puntatore. `main` aggiunge i siti di chiamata a `-O0` e non aggiunge nulla a `-O1` e `-O2`, perché il compilatore ha fatto l'inlining di ogni chiamata. La figura percorre quest'ordine per ogni build.

Tre cose restano fuori portata. I nomi non sono nelle istruzioni. Il qualificatore `const` non è nelle istruzioni. Il tipo puntato da `label` è solo "elementi a distanza di 1 byte", dalla `leaq 0x1(%rcx), %rcx` nel ciclo sulla stringa, che è coerente con `char`, con `unsigned char` e con `_Bool`. A `-O1` il segno del byte all'offset 0 è sconosciuto, perché `cmpb $0x6c, (%rdi)` confronta senza estendere. Il pass riporta lì `int8` e `i8` a `-O0`, dove `movsbl` estende il segno. Sono i fatti che la lezione 35 registra come incognite.

## Oggetti C++

`shapes.cpp` definisce `Shape` con un distruttore virtuale, un `area()` virtuale puro e un `name()` virtuale, e `Rect`, che deriva da `Shape` e aggiunge due membri `int`. L'ABI C++ Itanium governa come clang dispone questi oggetti su x86-64 Linux.

### Nomi mangled

La sezione 5.1.2 dell'ABI dice "a name is mangled by prefixing `_Z` to an encoding of its name". L'oggetto ha 19 simboli di questo tipo. `_ZNK4Rect4areaEv` si legge come `_Z`, poi `N` per un nome annidato, `K` per una funzione membro const, `4Rect` e `4area` come nomi sorgente con prefisso di lunghezza, `E` per chiudere il nome annidato e `v` per una lista di parametri vuota. `llvm-cxxfilt` stampa `Rect::area() const`. `_Z8describeRK5Shapei` è `describe(Shape const&, int)`: `R` è un riferimento, `K` è const, `5Shape` è la classe, `i` è `int`. I nomi speciali della sezione 5.1.4 sono `_ZTV` per una vtable, `_ZTI` per il typeinfo e `_ZTS` per la stringa del nome del typeinfo. Costruttori e distruttori sono `C1`, `C2`, `D0`, `D1` e `D2`, quindi `_ZN4RectD0Ev` e `_ZN4RectD2Ev` si stampano entrambi come `Rect::~Rect()`: il distruttore deleting e il distruttore dell'oggetto base condividono un nome sorgente.

`Demangler` in `code/main.py` copre quel sottoinsieme più i codici dei tipi builtin della sezione 5.1.5.2 e le sostituzioni `S_` della sezione 5.1.10. Il test lo esegue su tutti e 19 i nomi e confronta con l'output catturato di `llvm-cxxfilt --no-strip-underscore`. Il flag conta su macOS, dove lo strumento rimuove per default un underscore iniziale e poi non riconosce `Z8describe...`.

### La vtable dalle sue rilocazioni

La sezione 2.5.2 dell'ABI elenca in ordine i componenti di una tabella virtuale: offset delle chiamate virtuali, offset delle basi virtuali, offset to top, il puntatore al typeinfo e infine i puntatori alle funzioni virtuali. L'address point, il valore che contiene il vptr di un oggetto, è l'indirizzo del primo puntatore a funzione (sezione 2.6.2). `Rect` non ha basi virtuali, quindi la sua tabella è offset to top, typeinfo e funzioni.

Il simbolo `_ZTV4Rect` è di 0x30 byte, sei slot da 8 byte. Nell'oggetto ogni byte è zero. Il contenuto sta in `.rela.data.rel.ro._ZTV4Rect`:

```text
0000000000000008 R_X86_64_64              _ZTI4Rect
0000000000000010 R_X86_64_64              _ZN4RectD2Ev
0000000000000018 R_X86_64_64              _ZN4RectD0Ev
0000000000000020 R_X86_64_64              _ZNK4Rect4areaEv
0000000000000028 R_X86_64_64              _ZNK4Rect4nameEv
```

Lo slot 0 contiene l'offset to top, che è 0 e non ha bisogno di rilocazione. Lo slot 1 è il typeinfo. L'address point è a `+16`. Da lì, lo slot 0 è il distruttore dell'oggetto completo, lo slot 1 il distruttore deleting, lo slot 2 `area`, lo slot 3 `name`. `read_vtable()` legge la dimensione del simbolo, le rilocazioni nel suo intervallo e lo zero all'offset 0. La tabella di `Shape` ha la stessa forma con `__cxa_pure_virtual` nello slot 2, che è la funzione di runtime che raggiunge una chiamata virtuale pura.

### RTTI

La sezione 2.9.4 descrive `std::type_info` come un vptr seguito da un puntatore al nome mangled del tipo, ed elenca le classi derivate. `_ZTI4Rect` ha tre rilocazioni: `_ZTVN10__cxxabiv120__si_class_type_infoE+0x10`, `_ZTS4Rect` e `_ZTI5Shape`. La prima è la vtable di `__si_class_type_info`, la classe che l'ABI usa per un tipo con una sola base pubblica non virtuale all'offset zero, e il `+0x10` è l'address point di quella vtable. La seconda punta alla stringa `4Rect`, che è il nome mangled del tipo, e `name()` su un `type_info` restituisce esattamente quella stringa. La terza è la base. `_ZTI5Shape` usa `__class_type_info` e non ha un puntatore alla base. `read_typeinfo()` restituisce questi tre fatti.

### La chiamata virtuale

`describe` a `-O0` fa una chiamata virtuale:

```text
       f: 48 8b 7d f8                  	movq	-0x8(%rbp), %rdi
      13: 48 8b 07                     	movq	(%rdi), %rax
      16: ff 50 10                     	callq	*0x10(%rax)
```

La prima `movq` carica il puntatore all'oggetto. La seconda legge 8 byte all'offset 0 dell'oggetto, che è il vptr, perché l'ABI lo colloca per primo in una classe con funzioni virtuali. La `callq` passa per `0x10` oltre il vptr, e `0x10 / 8` è lo slot 2. `find_virtual_calls()` riconosce il pattern e riporta entrambi i candidati: `Rect::area() const` da `_ZTV4Rect` e `__cxa_pure_virtual` da `_ZTV5Shape`. Quale dei due viene eseguito dipende dall'oggetto, ed è per questo che la chiamata è indiretta.

DWARF registra lo stesso slot. Le voci `DW_TAG_subprogram` per `area` in entrambe le classi portano `DW_AT_vtable_elem_location (DW_OP_constu 0x2)`, `name` porta lo slot 3 e i distruttori portano lo slot 0. `Rect` è un `DW_TAG_structure_type` di 16 byte con una voce `DW_TAG_inheritance` per `Shape` all'offset 0 e membri `w` a 8 e `h` a 12. `Shape` è di 8 byte con un membro artificiale `_vptr$Shape`. Due derivazioni indipendenti danno lo slot 2 per `area`: la tabella delle rilocazioni e le voci di debug.

A `-O1` l'oggetto non ha alcuna vtable. `main` costruisce `Rect` come variabile locale, quindi il compilatore ha risolto `r.name()` e `describe(r, 2)` in fase di compilazione e ne ha fatto l'inlining. Nulla prende l'indirizzo della tabella, quindi la tabella non viene emessa. `describe` contiene ancora `movq (%rdi), %rax` e `callq *0x10(%rax)`, perché il suo parametro può essere qualunque `Shape`. Una vtable mancante è un fatto su un singolo file oggetto, e il test `test_the_optimised_object_keeps_the_call_pattern_but_drops_the_vtables` controlla entrambe le metà.

L'ABI Microsoft differisce in ognuno di questi dettagli. I nomi decorati iniziano con `?` e codificano la convenzione di chiamata, quindi `void test(void)` compilata come C++ `__cdecl` è `?test@@ZAXXZ`. Il localizzatore RTTI sta a `vfptr[-1]` come `_RTTICompleteObjectLocator`, e i simboli sono `??_7` per una vftable e `??_R4` per il localizzatore. La documentazione di Microsoft stessa dice che "no standards for C++ naming between compiler vendors". Le fixture di questa lezione sono solo Itanium.

## Come gli strumenti presentano i tipi recuperati

Ogni riga qui sotto che nomina un output è stata prodotta su questa macchina e catturata in `code/fixtures/tools/`. Le righe degli strumenti che qui non sono installati descrivono la loro documentazione e lo dicono.

| Strumento | Versione, licenza | Dove stanno i tipi | Sulle nostre fixture |
|---|---|---|---|
| Ghidra | 12.1.4, 2026-09-21, Apache-2.0 | Data Type Manager con tipi built-in, definiti dall'utente e derivati; archivi `.gdt`; i tipi usati da un programma vengono copiati al suo interno | Con DWARF: `/DWARF/account.c/account size=32 align=8` e `a->balance = by + a->balance;`. Senza: `*(int *)(param_1 + 4)` con `long param_1`, `tag(char *param_1)` e `*(char **)(param_1 + 0x18)` |
| IDA Pro | 9.4, 2026-07-13, commerciale; IDA Free è non commerciale con un decompilatore cloud solo per x86 | Finestra Local Types, librerie di tipi `.til`, import DWARF e PDB in una cartella `dwarf` o `pdb` | Non installato. Solo documentazione |
| Binary Ninja | 6.0, 2026-09-03, commerciale con un'edizione Free | Modifica dei tipi, import ed export di header, archivi di tipi, informazioni di debug da DWARF e PDB, librerie di tipi, tipi di piattaforma | Non installato. Solo documentazione |
| radare2 | 6.2.4, 2026-10-05, LGPLv3 | `ts`, `tsc`, `afvd` | `ts` e `tsc account` non hanno stampato nulla per l'oggetto rilocabile con `bin.dbginfo=true`; `pdf` mostra `mov dword [rax + 4], ecx` con commenti sulle righe sorgente da DWARF |
| rizin | 0.9.1, 2026-06-29, core LGPL | `ts`, `tsc`, `afvd` | `tsc account` ha stampato `struct account { char kind; int balance; short code; double rate; const char *label; };` da DWARF; la build senza `-g` elenca solo i tipi degli header inclusi |
| lldb | lldb-1703.0.236.21 | `image lookup -t` | `byte-size = 32` e il testo completo di `compiler_type` dall'oggetto ELF |
| gdb | non installato qui | `ptype /o` stampa "the offsets and sizes of fields in a struct" con i buchi segnati | Solo documentazione |
| pyelftools | 0.33, pubblico dominio | API Python su `.debug_info` | Uno script di 43 righe stampa gli stessi cinque membri e `unit version 5` |
| llvm-dwarfdump | Apple LLVM 17.0.0 | `--debug-info`, `--debug-abbrev`, `--debug-str-offsets` | L'oracolo per ogni test del lettore |

L'output di Ghidra senza DWARF mostra le stesse due regole al lavoro. Il suo decompilatore ha assegnato `char *` al parametro di `tag` perché la funzione confronta un byte attraverso di esso, e `char **` al campo a `0x18` perché `label_length` dereferenzia il valore caricato e confronta byte. Sono le stesse due regole che applica il pass di questa lezione: la larghezza dall'istruzione, il puntatore dalla dereferenziazione. La documentazione del decompilatore di Ghidra dice che i varnode p-code "do not necessarily have a data-type associated with them" e che il decompilatore "ultimately assigns a formal data-type" per propagazione. L'opzione "Infer constant pointers" estende la stessa propagazione alle costanti. Ghidra 12.1 ha aggiunto al decompilatore il recupero dei bitfield, che le fixture di questa lezione non esercitano.

La tabella fatta a mano è l'altra metà della storia. Il Data Type Manager di Ghidra, i Local Types di IDA, gli archivi di tipi di Binary Ninja e `td` di rizin permettono tutti di tipizzare la struct a partire dal layout recuperato e di guardare il decompilatore riprodurre il risultato. Il pass ti dice cosa tipizzare e quali campi stai indovinando.

rea 6.5.0 con il suo provider Ghidra restituisce il testo del decompilatore come record. Tutto ciò che vale per la riga di Ghidra vale per esso, e il record porta i nomi dei tipi senza la prova che li ha prodotti. Eseguire `python3 code/main.py infer` sullo stesso listato ti dà quella prova.

## Ricerca sull'inferenza dei tipi

Il pass qui è la metà di generazione dei vincoli di un sistema di inferenza dei tipi, limitato a una sola struct raggiunta da un parametro. Il campo di ricerca è andato più avanti.

- TIE (Lee, Avgerinos, Brumley, NDSS 2011) ha inquadrato la ricostruzione dei tipi come generazione e risoluzione di vincoli su una IR binaria, ha misurato conservatività e precisione e ha confrontato con un decompilatore commerciale su 87 programmi coreutils.
- Retypd (Noonan, Loginov, Cok, PLDI 2016) ha aggiunto sottotipizzazione, polimorfismo e tipi ricorsivi, e ha riportato la ricostruzione delle annotazioni `const` dei puntatori con il 98% di recall. Esiste un'implementazione open source con il nome di GrammaTech.
- OSPREY (Zhang e altri, IEEE S&P 2021) tratta ogni posizione di memoria come una variabile casuale e inferisce i tipi più probabili.
- DIRTY (Chen e altri, USENIX Security 2022) e ReSym (Xie e altri, CCS 2024) rielaborano l'output del decompilatore con modelli appresi, e ReSym riporta il 72.9% di precisione sui layout completi di struct.
- RecStruct (Chen e altri, USENIX Security 2026) recupera struct annidate senza un decompilatore, con esecuzione simbolica insensibile al flusso e union-find sugli slot dello stack.

La struct sullo stack è la prima cosa che il pass di questa lezione salta. A `-O1`, `main` tiene `rows` sullo stack e il codice inlined legge `0x24(%rsp)`, `0x40(%rsp)`, `0x48(%rsp)`, `0x30(%rsp)` e `0x38(%rsp)`. Quegli offset modulo 32 sono 4, 0, 8, 16 e 24: la stessa struct, senza alcun parametro da cui partire. Il Laboratorio pratico ti chiede di recuperarla.

## Costruiscilo

Esegui la demo:

```bash
cd phases/13-tools-and-protocols/41-recovering-data-and-types
python3 code/main.py
npx tsx code/main.ts
```

L'output è un unico report JSON con cinque parti. `dwarf` contiene l'intestazione dell'unità, le strutture e le funzioni dell'oggetto `-O0`. `oracles` contiene il layout con le regole psABI, il layout `ctypes`, il layout DWARF, l'esecuzione nativa e un flag `agree`. `builds` contiene gli accessi, il layout inferito e il confronto per ciascuno dei tre oggetti. `cxx` contiene i nomi demangled, entrambe le vtable, entrambi i record typeinfo, la chiamata virtuale e gli slot DWARF. `tools` elenca gli output catturati degli strumenti.

Forma attesa:

```json
{
  "dwarf": {"unit": {"unitLength": 489, "version": 5, "unitType": "DW_UT_compile", "addressSize": 8, "abbrevOffset": 0}, "...": "..."},
  "oracles": {"agree": true, "psabiRules": {"size": 32, "align": 8, "...": "..."}, "...": "..."},
  "builds": {
    "O0": {"layout": {"stride": 32, "size": 32, "gaps": [1, 2, 3, 10, 11, 12, 13, 14, 15], "...": "..."}, "comparison": {"matches": 5, "members": 5, "...": "..."}},
    "O1": {"...": "..."},
    "O2": {"...": "..."}
  },
  "cxx": {"virtualCalls": [{"slot": 2, "candidates": {"Shape": "__cxa_pure_virtual", "Rect": "_ZNK4Rect4areaEv"}, "...": "..."}], "...": "..."}
}
```

Leggi `code/main.py` in quest'ordine:

1. `ElfObject` legge sezioni, simboli e rilocazioni, e `relocated()` applica `S + A` a una sezione di debug.
2. `parse_abbreviations()` e `DwarfInfo._parse_unit()` leggono l'intestazione, la tabella delle abbreviazioni e le voci, poi risolvono `strx` e `addrx` attraverso le due tabelle.
3. `DwarfInfo.struct_layouts()` e `functions()` trasformano le voci in record `StructLayout` e `FunctionInfo`, con `type_name()`, `type_size()` e `type_kind()`.
4. `parse_listing()`, `parse_memory()` e `access_width()` leggono il testo di `llvm-objdump`.
5. `trace_function()` è la macchina a stati astratta, e `fold_unrolled()` e `infer_layout()` trasformano gli accessi in un layout.
6. `compare_layouts()` produce le righe di stato, e `sysv_layout()` e `ctypes_layout()` sono gli altri due oracoli.
7. `Demangler`, `read_vtable()`, `read_typeinfo()` e `find_virtual_calls()` coprono l'oggetto C++.

Esistono altri quattro comandi. `python3 code/main.py dwarf FILE.o` stampa le strutture e le funzioni di qualsiasi oggetto rilocabile DWARF 5. `python3 code/main.py infer LISTING.txt [FILE.o]` esegue il pass su un listato e, con un oggetto, confronta con il suo DWARF. `python3 code/main.py demangle NAME...` e `python3 code/main.py vtable FILE.o` coprono la metà C++.

## Usalo

Su un nuovo oggetto che hai compilato tu:

1. Cattura `llvm-objdump -d -r` dell'oggetto e tienilo accanto all'oggetto. Il pass legge quel testo.
2. Esegui `python3 code/main.py infer` sul listato. Leggi per prima la riga dei testimoni: nomina le funzioni il cui primo parametro è stato usato come base di memoria. Se una funzione manca, il suo parametro non ha mai raggiunto un operando in memoria, oppure lo ha raggiunto attraverso un percorso che il pass non traccia.
3. Leggi ogni campo con il suo numero di accessi. Un accesso è un testimone. Registra come inferito un campo con un solo testimone.
4. Leggi la prova dello stride. Una voce `call-site` o `scale` è forte. Una singola voce `loop-step` senza altri kind è debole, perché un ciclo srotolato riporta il passo di più elementi. Se compare `unrolled`, controlla il folding a mano.
5. Se esiste una build `-g`, esegui il confronto e leggi ogni riga che non sia `match`. Una riga `no-evidence` nomina un membro che nessuna funzione ha toccato. Una riga `unexpected` nomina un accesso che il pass non ha saputo collocare.
6. Digita il layout nel type manager del tuo strumento come struct e annota quali campi, nomi e kind sono congetture.

Tieni a portata di mano i tre oracoli. Quando le regole, `ctypes` e DWARF non concordano su un layout che hai scritto, hai trovato una struct packed, un bit-field o un target con regole diverse.

## Laboratorio interattivo

### Laboratorio A: decodifica la voce del membro

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/41-recovering-data-and-types/code
python3 -q
```

Esegui:

```python
from main import *
elf = load_object("account-x86_64-O0-g.o")
dwarf = DwarfInfo(elf)
dwarf.header()
elf.section(".debug_info").data[0x1a3:0x1ac].hex(" ")
dwarf.dies[0x1a3].attributes
dwarf.type_name(dwarf.type_of(dwarf.dies[0x1a3]))
```

Decodifica su carta i nove byte con l'abbreviazione 13 prima di guardare il dizionario. Poi leggi la sezione grezza senza rilocazioni, `elf.section(".debug_str_offsets").data[8:16].hex()`, e quella rilocata, `elf.relocated(".debug_str_offsets")[8:16].hex()`, e spiega la differenza.

### Laboratorio B: traccia una funzione

```python
listing = load_listing("account-x86_64-O0-g.objdump.txt")
trace = trace_function("label_length", listing["label_length"])
[(hex(a.address), a.root, a.offset, a.width, a.kind) for a in trace.accesses]
trace.pointer_uses
trace_function("sum_balances", listing["sum_balances"]).loops
```

Scrivi, prima di eseguire, quale accesso dimostra che l'offset 24 è un puntatore. Poi esegui le stesse righe sul listato `-O1` e trova la `leaq 0x1(%rcx), %rcx` in `trace.increments`.

### Laboratorio C: ripiega il ciclo vettorizzato

```python
o2 = load_listing("account-x86_64-O2-g.objdump.txt")
trace = trace_function("sum_balances", o2["sum_balances"])
sorted({a.offset for a in trace.accesses})
folded, evidence = fold_unrolled(trace, trace.accesses)
sorted({a.offset for a in folded}), [(e.kind, e.value, e.text) for e in evidence]
```

Poi esegui `analyze_build("O2", fold=False)["comparison"]` e conta le righe `unexpected`. Cambia la regola di folding in modo che richieda che il passo del ciclo sia esattamente `k * d` con `k` almeno 2, e conferma che il ciclo `-O1`, con un solo accesso e passo 32, viene lasciato in pace.

### Laboratorio D: la vtable e i nomi

```python
shapes = load_object("shapes-x86_64-O0-g.o")
read_vtable(shapes, "_ZTV4Rect")
read_typeinfo(shapes, "_ZTI4Rect")
demangle("_ZNK4Rect4areaEv"), demangle("_Z8describeRK5Shapei")
find_virtual_calls(load_listing("shapes-x86_64-O0-g.objdump.txt"), [read_vtable(shapes, "_ZTV5Shape"), read_vtable(shapes, "_ZTV4Rect")])
```

Calcola su carta lo slot da `callq *0x10(%rax)`, poi confermalo con `DwarfInfo(shapes).struct("Rect").virtual_methods`. Poi carica `shapes-x86_64-O1-g.o` e prova `read_vtable` su di esso. Leggi l'`ElfError` e spiega perché il simbolo è assente.

## Laboratorio pratico

Recupera la struct sullo stack in `main` a `-O1`.

Requisiti:

- Estendi `trace_function()` in modo che una regione di slot di frame possa essere una radice. Inizializzala dagli store `movaps` che riempiono da `0x0(%rsp)` a `0x5f(%rsp)` da `.data.rel.ro`, che è l'inizializzatore di 96 byte di `rows`.
- Attribuisci gli accessi inlined `0x24(%rsp)`, `0x40(%rsp)`, `0x48(%rsp)`, `0x30(%rsp)` e `0x38(%rsp)` a quella radice e riporta i loro offset modulo uno stride candidato.
- Deriva lo stride 32 dal ciclo da `0x120` a `0x12c`, dove `%r14` parte da 4 e avanza di `0x20` fino a `0x64`, e mostra che il limite del ciclo `0x64` sono tre elementi più l'offset del campo.
- Confronta il risultato con il layout DWARF e raggiungi cinque corrispondenze, e annota quali kind restano non dimostrati.
- Aggiungi un test che fallisce quando la radice di frame viene attribuita a un parametro.

Il successo significa che `python3 code/main.py infer` sul listato `-O1` elenca `main` come testimone con una radice di frame, e il confronto mostra cinque corrispondenze dal solo `main`.

## Artefatto della lezione

Questa lezione include `outputs/skill-recovering-data-and-types.md`. Usalo per trasformare un listato e una build di debug opzionale in un layout di struct con la prova per ogni campo, uno stride con le sue fonti, un confronto con DWARF e un elenco di ciò che è rimasto sconosciuto. Richiede la tabella degli accessi, la prova dello stride, il controllo del folding, l'oracolo DWARF quando esiste, e una dichiarazione dei nomi e dei qualificatori che nessuna istruzione può fornire.

## Verificalo

Esegui la demo e la suite deterministica:

```bash
cd phases/13-tools-and-protocols/41-recovering-data-and-types
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

La verifica deve dimostrare che:

- l'intestazione dell'unità, le 14 abbreviazioni e i cinque offset dei membri concordano con `llvm-dwarfdump`
- i nomi arrivano attraverso la tabella `.debug_str_offsets` rilocata e `str_offsets_base` e `addr_base` dell'unità sono 8
- sei funzioni portano gli intervalli, `DW_OP_reg6 RBP` e le posizioni `DW_OP_fbreg` che mostra il dump, e i loro indirizzi bassi sono uguali agli inizi di funzione del listato
- un oggetto senza `.debug_info` solleva un errore, e i decodificatori LEB128 gestiscono `0x78` come -8
- `pyelftools` e `lldb` stampano lo stesso layout del lettore
- le regole psABI, `ctypes`, DWARF e l'esecuzione nativa danno gli offset `0, 4, 8, 16, 24` e dimensione 32, e la struct riordinata è di 24 byte
- il parser del listato legge 13 istruzioni in `bump`, associa `R_X86_64_PLT32 bump-0x4` alla chiamata a `0x194` e trova il salto all'indietro a `0x72`
- gli operandi in memoria, le larghezze, i kind e i segni si decodificano dal testo AT&T e dal mnemonico
- `bump` a `-O0` rilegge il suo puntatore dallo slot di frame e fa tre accessi all'offset 4
- lo stride viene da `shlq $0x5` a `-O0`, da `addq $0x20, %rdx` a `-O1` e da otto load ripiegati da un passo di 256 a `-O2`
- `label_length` dimostra il puntatore all'offset 24 dereferenziandolo
- `main` passa un solo oggetto di frame agli offset 0, `0x20` e `0x40` a `-O0` e non chiama altro che `printf` a `-O1`
- ogni build fa corrispondere cinque membri su cinque con dimensione 32 e vuoti uguali al padding DWARF
- senza folding la build `-O2` riporta sette campi oltre il byte 32 e nessuna dimensione
- il demangler riproduce tutte e 19 le stringhe di `llvm-cxxfilt`
- entrambe le vtable, entrambi i record typeinfo e la chiamata virtuale a `0x16` si risolvono nello slot 2, e DWARF concorda
- l'oggetto C++ a `-O1` mantiene il pattern di chiamata e non ha vtable
- le catture di Ghidra, rizin e radare2 mostrano la struct con DWARF e gli offset grezzi senza
- la figura interattiva incorpora gli stessi dati che produce l'analisi

## Modi di fallimento in produzione

| Fallimento | Cosa riporta lo strumento debole | Cosa deve dimostrare l'analisi |
|---|---|---|
| Ciclo srotolato | Otto campi a distanza di 32 byte e una struct di 232 byte | Il passo del ciclo 256 è uguale a 8 volte il delta di offset 32, quindi un solo campo all'offset 4 |
| Stride letto da un solo incremento | `sizeof` 256 da `addq $0x100` | Il massimo comun divisore di ogni fonte di stride, con l'`addq $0x20` della coda scalare |
| Campo da 8 byte chiamato puntatore | `void *` all'offset 24 | Un accesso successivo usa il valore caricato come base, oppure il kind resta `int64` |
| Puntatore chiamato intero | `long` all'offset 24 | La dereferenziazione a `0xfb`, registrata come prova del puntatore |
| Confronto stretto | `char` con segno | `cmpb` non porta alcun segno; solo `movsbl` o `movzbl` lo fa |
| Cinque funzioni supposte di tipo condiviso | Una sola struct senza prova di aliasing | Siti di chiamata in `main` che passano un solo oggetto di frame, oppure un'asserzione esplicita dell'analista |
| Stringhe lette da `.debug_str` per indice | Nomi senza senso da un oggetto rilocabile | `str_offsets_base` più la voce rilocata di `.debug_str_offsets` |
| Indirizzi letti come numeri | `low_pc` pari a 0 per ogni funzione | `addrx` attraverso la tabella `.debug_addr` rilocata |
| Oggetto DWARF 4 | Un lettore che interpreta male l'intestazione | Controllo della versione sul secondo campo dell'intestazione; la 4 non ha il byte `unit_type` |
| Vtable mancante | "the class has no virtual functions" | L'oggetto `-O1` ha fatto l'inlining di ogni chiamata; l'oggetto `-O0` ha la tabella e le sue rilocazioni |
| Slot della vtable letto dalla base sbagliata | Numeri di slot sfalsati di due | L'address point è 16 byte oltre il simbolo, dopo offset-to-top e typeinfo |
| Nome mangled troncato | `Z8describeRK5Shapei` lasciato così com'è | `--no-strip-underscore` su macOS, oppure un demangler che controlla `_Z` |
| Struct tipizzata dalla congettura di uno strumento | `char *param_1` preso come tipo del campo | La larghezza e la dereferenziazione, scritte come prova, e il nome segnato come congettura |

## Regola operativa

Recupera un campo da un accesso e uno stride da un ciclo, e allega a ciascuno l'istruzione. Ripiega i cicli srotolati prima di fidarti di un offset oltre lo stride. Leggi DWARF attraverso le sue abbreviazioni e le sue tabelle rilocate, mai per indice in una sezione di stringhe. Confronta campo per campo e scrivi come sconosciuti ogni membro senza prova, ogni puntatore non dimostrato e ogni nome. In un oggetto C++, leggi la vtable dalle sue rilocazioni e lo slot dalla chiamata, poi usa DWARF per confermare lo slot che hai letto.

## Letture consigliate

- [System V Application Binary Interface, AMD64 Architecture Processor Supplement, section 3.1.2: Data Representation](https://gitlab.com/x86-psABIs/x86-64-ABI)
- [Procedure Call Standard for the Arm 64-bit Architecture (AAPCS64), section 5.10: Composite Types](https://github.com/ARM-software/abi-aa/blob/main/aapcs64/aapcs64.rst)
- [Writing ARM64 code for Apple platforms](https://developer.apple.com/documentation/xcode/writing-arm64-code-for-apple-platforms)
- [Intel 64 and IA-32 Architectures Software Developer's Manual, Volume 1, section 3.7.5: Specifying an Offset](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
- [DWARF Debugging Information Format Version 5, sections 2.1, 5.7.6, 7.5.1.1, 7.5.3, 7.5.6](https://dwarfstd.org/doc/DWARF5.pdf)
- [Itanium C++ ABI, sections 2.5 (Virtual Table Layout), 2.9 (Run-Time Type Information), 5.1 (External Names)](https://itanium-cxx-abi.github.io/cxx-abi/abi.html)
- [Microsoft Learn: Decorated names](https://learn.microsoft.com/en-us/cpp/build/reference/decorated-names?view=msvc-170) e [Name Decoration](https://learn.microsoft.com/en-us/cpp/error-messages/tool-errors/name-decoration?view=msvc-170)
- [llvm-dwarfdump command guide](https://llvm.org/docs/CommandGuide/llvm-dwarfdump.html) e [llvm-cxxfilt command guide](https://llvm.org/docs/CommandGuide/llvm-cxxfilt.html)
- [Python ctypes: Structure layout, sizeof, alignment](https://docs.python.org/3/library/ctypes.html)
- [Ghidra Data Type Manager](https://github.com/NationalSecurityAgency/ghidra/blob/master/Ghidra/Features/Base/src/main/help/help/topics/DataTypeManagerPlugin/data_type_manager_description.htm), [Decompiler Concepts](https://github.com/NationalSecurityAgency/ghidra/blob/master/Ghidra/Features/Decompiler/src/main/help/help/topics/DecompilePlugin/DecompilerConcepts.html), [Decompiler Options](https://github.com/NationalSecurityAgency/ghidra/blob/master/Ghidra/Features/Decompiler/src/main/help/help/topics/DecompilePlugin/DecompilerOptions.html) e [Ghidra 12.1.4 release](https://github.com/NationalSecurityAgency/ghidra/releases/tag/Ghidra_12.1.4_build)
- [IDA 9.1 user guide: Types](https://docs.hex-rays.com/9.1/user-guide/types), [IDA 9.4 release post](https://hex-rays.com/blog/ida-9.4-release-a-new-dyld-shared-cache-swift-analysis-new-teams-add-on-and-more-) e [IDA Free](https://hex-rays.com/ida-free)
- [Binary Ninja user guide: Types](https://docs.binary.ninja/guide/types/) e [Binary Ninja 6.0 Krypton](https://binary.ninja/2026/09/03/binary-ninja-6.0-krypton.html)
- [radare2 6.2.4 release](https://github.com/radareorg/radare2/releases/tag/6.2.4) e [rizin v0.9.1 release](https://github.com/rizinorg/rizin/releases/tag/v0.9.1)
- [GDB manual: Examining the Symbol Table, ptype /o](https://sourceware.org/gdb/current/onlinedocs/gdb.html/Symbols.html)
- [pyelftools on PyPI](https://pypi.org/project/pyelftools/)
- [Lee, Avgerinos, Brumley, "TIE: Principled Reverse Engineering of Types in Binary Programs" (NDSS 2011)](https://www.ndss-symposium.org/ndss2011/tie-principled-reverse-engineering-of-types-in-binary-programs/)
- [Noonan, Loginov, Cok, "Polymorphic Type Inference for Machine Code" (PLDI 2016)](https://arxiv.org/abs/1603.05495) e [the retypd repository](https://github.com/GrammaTech/retypd)
- [Zhang et al., "OSPREY: Recovery of Variable and Data Structure via Probabilistic Analysis for Stripped Binary" (IEEE S&P 2021)](https://ieeexplore.ieee.org/document/9519451/)
- [Chen et al., "Augmenting Decompiler Output with Learned Variable Names and Types" (USENIX Security 2022)](https://www.usenix.org/conference/usenixsecurity22/presentation/chen-qibin)
- [Xie et al., "ReSym: Harnessing LLMs to Recover Variable and Data Structure Symbols from Stripped Binaries" (CCS 2024)](https://dl.acm.org/doi/10.1145/3658644.3670340)
- [Chen et al., "RecStruct" (USENIX Security 2026)](https://www.usenix.org/conference/usenixsecurity26/presentation/chen-yuxin)
