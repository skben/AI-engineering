# Linking, caricamento e binari strippati: PLT, GOT, import, fixup e identificazione delle funzioni

> Un programma linkato chiama funzioni che non contiene. Questa lezione legge le tabelle che il link editor ha scritto per quelle chiamate in tre formati, segue una chiamata fino allo slot che il loader riempie e trova le funzioni di una build dopo che i nomi sono spariti.

**Type:** Build
**Languages:** Python, TypeScript, C, x86-64 and arm64 assembly
**Prerequisites:** Phase 13 · 32 (ELF from scratch), 33 (disassembly and control flow), 38 (calling conventions)
**Time:** ~160 minutes

## Obiettivi di apprendimento

- Decidere, a partire da un record di rilocazione e dalle tabelle dei simboli, che cosa ne fa il link editor: una distanza fissa, una voce PLT con uno slot GOT o una rilocazione dinamica.
- Leggere la sezione dinamica, la PLT e la GOT di un eseguibile ELF position-independent e seguire una chiamata al loro interno con le formule della psABI.
- Leggere un oggetto COFF (file header di 20 byte, voci di sezione di 40 byte, simboli di 18 byte, rilocazioni di 10 byte) e le directory di import, export e base relocation di un'immagine PE32+.
- Decodificare una catena di chained fixup Mach-O parola per parola e confrontare ogni parola con `dyld_info`.
- Dire che cosa rimuove `strip` e che cosa sopravvive in ciascun formato, ed eseguire il programma strippato per dimostrare che funziona ancora.
- Recuperare gli inizi delle funzioni di una build arm64 strippata con `LC_FUNCTION_STARTS`, scansioni dei prologhi e target delle chiamate, dare un punteggio a ciascun metodo rispetto alla tabella dei simboli del gemello non strippato e dare un nome alle funzioni con una firma in stile FLIRT.

## Il problema

Hai linkato `main.c` con `libledger.dylib` e hai chiesto a un agent quale funzione chiama `main` a `0x1000005a0`. L'agent ha disassemblato l'istruzione e ha letto `bl 0x100000694`. Quell'indirizzo contiene dodici byte: `adrp x16`, `ldr x16, [x16, #0x38]`, `br x16`. L'agent ha seguito il load fino a `0x100004038`, ha letto gli otto byte `00 00 00 00 00 00 10 80` e ha riferito una chiamata attraverso un puntatore corrotto verso lo spazio del kernel.

Poi hai strippato la build statica dello stesso programma e hai chiesto quante funzioni ha. L'agent ha eseguito `nm`, ha visto un solo nome, `__mh_execute_header`, e ha risposto uno.

Entrambe le risposte leggono il file come se fosse il processo in esecuzione. La parola a `0x100004038` è un chained fixup. Il bit 63 dice bind, dodici bit dicono dove si trova il fixup successivo e i bit bassi dicono quale import collegare. dyld sostituisce la parola con l'indirizzo di `_puts` prima che `main` parta. Il file strippato ha perso la tabella dei simboli e ha conservato `LC_FUNCTION_STARTS`, che elenca tutti e cinque gli inizi di funzione in nove byte.

Questa lezione costruisce cinque lettori in Python con la sola libreria standard. Un lettore COFF per i nostri oggetti e un lettore PE32+ per le directory di import, export e base relocation. Un lettore Mach-O per i load command, gli stub, la tabella dei simboli indiretti, la catena di chained fixup e l'exports trie, verificato parola per parola con `dyld_info`. Un lettore ELF per la sezione dinamica, la PLT e la GOT, più un pianificatore che dice che cosa creerebbe un link PIE dei nostri oggetti. Un cercatore di funzioni per una build strippata, con quattro metodi e un punteggio per ciascuno. Un costruttore di firme nella forma di FLIRT, con i byte di rilocazione resi wildcard e un CRC16 della coda.

Su questa macchina linka solo Mach-O. Gli eseguibili arm64 e la dylib sono stati linkati, strippati ed eseguiti. Gli oggetti ELF e COFF sono stati compilati qui con `clang -target`, e non è installato alcun link editor ELF o PE: le due immagini linkate in quei formati sono state quindi scritte byte per byte a partire dalle specifiche da due script Python nella cartella fixtures. `llvm-objdump` le legge, e così fa la sonda delle librerie. Non sono state eseguite, e il testo lo dice dove conta.

```figure
re-40-call-through-three-formats
```

## Che cosa fa il link editor con una rilocazione

La lezione 32 ha letto i record di rilocazione e la lezione 33 ha applicato `S + A - P` a una `lea`. Un record nomina un posto `P`, un tipo, un simbolo `S` e un addendo `A`. La Table 4.9 della psABI x86-64 dà una formula per tipo, con `L` per il posto della voce PLT del simbolo, `G` per il suo offset nella GOT, `GOT` per l'indirizzo della GOT e `B` per la base di caricamento dell'immagine. Tre esiti coprono i nostri oggetti.

Il link editor scrive il valore nel campo e il record sparisce. `R_X86_64_PC32` verso un simbolo definito negli input è questo caso. La distanza tra due byte della stessa immagine non cambia mai, qualunque sia l'indirizzo di caricamento.

Il link editor crea una voce PLT e uno slot GOT. `R_X86_64_PLT32` verso una funzione non definita è questo caso. La chiamata riceve `L + A - P`, la distanza dalla voce. La voce salta attraverso lo slot. Un record `R_X86_64_JUMP_SLOT` in `.rela.plt` dice al dynamic linker di riempire lo slot.

Il link editor conserva una rilocazione per il loader. `R_X86_64_64` è un indirizzo assoluto di otto byte, e un eseguibile position-independent non conosce il proprio indirizzo finché non viene caricato. Il record diventa `R_X86_64_RELATIVE` con formula `B + A` in `.rela.dyn`.

`main-x86_64-O1.o` ha 18 record: 14 in `.text`, 2 in `.data.rel.ro` e 2 in `.rodata`. `plan_dynamic_link()` in `code/main.py` applica loro le tre regole insieme a `ledger-x86_64-O1.o`:

| Record | Numero | Decisione | Perché |
|---|---|---|---|
| `R_X86_64_PC32` verso `.rodata`, `.L.str`, `fns`, la tabella in `.rodata` | 16 | sul posto | il simbolo è definito negli input |
| `R_X86_64_PLT32` verso `percent_change`, `grade`, `total`, `grade_label` | 4 | diretto, senza PLT | definiti in `ledger-x86_64-O1.o`, quindi il link editor riduce PLT32 a PC32 |
| `R_X86_64_PLT32` verso `puts` due volte e `printf` due volte | 4 | voce PLT e slot GOT | non definiti, forniti da una libreria condivisa |
| `R_X86_64_64` verso `grade` in `fns[]` | 2 | `R_X86_64_RELATIVE` | un campo assoluto in un PIE |

Due import danno una `.plt` di 48 byte (PLT0 più due voci da 16), una `.got.plt` di 40 byte (tre slot riservati più due) e una `.rela.plt` di 48 byte. I due record relativi danno una `.rela.dyn` di 48 byte. Questi numeri vengono dalla specifica applicata ai nostri record. Il `tiny-dyn-x86_64` costruito a mano implementa la parte PLT di questo piano per gli stessi due import, e le sue dimensioni coincidono con il piano.

Il compilatore scrive `PLT32` su ogni chiamata, definita o non definita, da binutils 2.31 (H.J. Lu, 2018-02-13) e LLVM 7.0.0 (D43383, 2018-02-20). Decide il link editor. Un `PLT32` in un oggetto dice quindi "una chiamata", e non dice nulla sul fatto che esisterà una voce PLT. In altre build compaiono altri due tipi. `R_X86_64_GOTPCRELX` e `R_X86_64_REX_GOTPCRELX` (`G + GOT + A - P`) chiedono uno slot GOT senza PLT: li produce `-fno-plt`, e il link editor può rilassarli in una `lea` o una `call` diretta quando il simbolo è locale (psABI Appendix B). `R_X86_64_32` e `R_X86_64_32S` non possono contenere un indirizzo in un PIE e il link fallisce. Nessuno dei due tipi compare nei nostri due oggetti.

## La sezione dinamica, la PLT e la GOT

Il capitolo 5 della gABI dice che un eseguibile che partecipa al linking dinamico ha un program header `PT_INTERP`, che deve precedere ogni segmento caricabile, e un `PT_DYNAMIC`, che copre la sezione `.dynamic`. La sezione è un array di coppie `Elf64_Dyn`, un tag con segno e un valore, terminato da `DT_NULL`.

`tiny-dyn-x86_64` è un file di 5,184 byte scritto da `build_tiny_dyn_elf.py` a partire dalla gABI e dalla psABI. La sua sezione dinamica contiene dodici coppie a `0x1000`:

| Tag | Numero | Valore | Significato |
|---|---|---|---|
| `DT_NEEDED` | 1 | `libc.so.6` | un offset nella tabella delle stringhe, `0xb`, la libreria da caricare |
| `DT_HASH` | 4 | `0x1a0` | la tabella hash SysV |
| `DT_STRTAB` | 5 | `0x188` | `.dynstr` |
| `DT_SYMTAB` | 6 | `0x140` | `.dynsym`, 24 byte per voce |
| `DT_STRSZ` | 10 | `0x15` | 21 byte di stringhe |
| `DT_SYMENT` | 11 | `0x18` | 24 |
| `DT_PLTGOT` | 3 | `0x10c0` | `.got.plt` |
| `DT_PLTRELSZ` | 2 | `0x30` | due record da 24 byte |
| `DT_PLTREL` | 20 | 7 | i record sono `DT_RELA` |
| `DT_JMPREL` | 23 | `0x1b8` | `.rela.plt` |
| `DT_FLAGS_1` | `0x6ffffffb` | `0x08000000` | `DF_1_PIE`, un tag GNU |
| `DT_NULL` | 0 | 0 | fine |

La gABI spiega perché `DT_JMPREL` è separato: "contiene l'indirizzo delle voci di rilocazione associate esclusivamente alla procedure linkage table. Separare queste voci di rilocazione permette al dynamic linker di ignorarle durante l'inizializzazione del processo, se il lazy binding è abilitato." `DF_BIND_NOW` in `DT_FLAGS`, `DF_1_NOW` in `DT_FLAGS_1` o `LD_BIND_NOW` nell'ambiente disattivano il lazy binding, e il dynamic linker le elabora all'avvio.

### PLT0 e la voce di puts

La sezione 5.2 della psABI dà le due forme nella Figure 5.2. Ecco i byte del nostro file:

```text
     1f0: ff 35 d2 0e 00 00    pushq  0xed2(%rip)      # 0x10c8 = GOT+8
     1f6: ff 25 d4 0e 00 00    jmpq   *0xed4(%rip)     # 0x10d0 = GOT+16
     1fc: 0f 1f 40 00          nopl   (%rax)

     200: ff 25 d2 0e 00 00    jmpq   *0xed2(%rip)     # 0x10d8 = GOT+24, the slot for puts
     206: 68 00 00 00 00       pushq  $0x0             # index 0 into DT_JMPREL
     20b: e9 e0 ff ff ff       jmp    0x1f0            # PLT0
```

Fai i conti una volta. Lo spostamento relativo a RIP è relativo all'istruzione successiva. `0x1f6 + 0xed2 = 0x10c8`, cioè `.got.plt + 8`. `0x1fc + 0xed4 = 0x10d0`, cioè `.got.plt + 16`. `0x206 + 0xed2 = 0x10d8`, il quarto slot. `0x210 - 0x20 = 0x1f0`, PLT0. Ogni voce è di 16 byte, quindi la voce di `exit` inizia a `0x210`, fa push di `$0x1` e legge `0x10e0`.

La GOT riserva tre slot. psABI 5.2: la voce zero contiene l'indirizzo di `_DYNAMIC`, e "anche le voci uno e due della global offset table sono riservate". La nostra `.got.plt` contiene `0x1000, 0, 0, 0x206, 0x216`. glibc riempie lo slot uno con la sua `struct link_map` e lo slot due con `_dl_runtime_resolve` quando carica il file. Lo slot tre contiene `0x206` nel file, cioè la `pushq` dentro `puts@plt`. psABI: lo slot "inizialmente ... contiene l'indirizzo dell'istruzione pushq successiva".

Quindi la prima chiamata esegue `call 0x200`; `jmpq *0x10d8` atterra su `pushq $0`; `jmp 0x1f0` fa push di GOT+8 e salta attraverso GOT+16 nel resolver. Il resolver legge il record 0 di `DT_JMPREL`, `R_X86_64_JUMP_SLOT puts`, cerca `puts` in `libc.so.6`, scrive il suo indirizzo in `0x10d8` e ci salta. La seconda chiamata esegue `call`, `jmpq *0x10d8` e arriva. Drepper scrive che "il costo per tutte le chiamate tranne la prima è quindi 'solo' un salto indiretto". La nota della psABI su `%r11` spiega una scelta di registri della lezione 38: è un registro scratch, così "il codice nella PLT non deve salvare alcun registro".

Il punto di chiamata in `.text` contiene `e8 d4 ff ff ff` a `0x227`, e `0x22c - 0x2c = 0x200`. `llvm-objdump` stampa per esso `callq 0x200 <puts@plt>` e dà il nome alla voce a partire dal record di `.rela.plt`, che è anche il modo in cui la nomina `plt_entries()`.

### Che cosa manca al file

Il file non ha `PT_GNU_RELRO`. Jakub Jelinek propose RELRO sulla mailing list di binutils il 2004-01-06: spostare le sezioni scritte solo durante la rilocazione all'inizio del segmento scrivibile, così che il dynamic linker possa poi renderle di sola lettura con `mprotect`. Lo script predefinito di GNU ld mette dentro `.init_array`, `.fini_array`, `.data.rel.ro`, `.dynamic` e `.got`, e di `.got.plt` tiene dentro solo i tre slot riservati, 24 byte, perché gli altri slot vengono scritti in modo lazy. Questo è il RELRO parziale. `-z now` imposta `DF_BIND_NOW` e sposta dentro l'intera `.got.plt`, RELRO completo, perché dopo l'avvio non viene scritto nulla. `_dl_protect_relro` di glibc chiama `mprotect(start, end - start, PROT_READ)` sull'intervallo allineato alle pagine. `-fno-plt` fa un passo in più dal lato del compilatore: le chiamate passano per `jmpq *name@GOTPCREL(%rip)`, il lazy binding diventa impossibile e il manuale di GCC dice che "tutti i simboli esterni vengono risolti al momento del caricamento".

Il file non ha nemmeno sezioni di versione. Un vero link con `libc.so.6` aggiunge `.gnu.version`, un `Elfxx_Half` per ogni voce di `.dynsym`, e `.gnu.version_r`, un `Verneed` per ogni libreria con record `Vernaux` per ogni nome di versione. `printf@GLIBC_2.2.5` significa: la voce di `printf` in `.gnu.version` contiene un indice; il `Vernaux` il cui `vna_other` è uguale a quell'indice ha `vna_name` "GLIBC_2.2.5", sotto il `Verneed` il cui `vn_file` è "libc.so.6". L'indice 0 è locale, 1 è globale, e il bit 15 (`VERSYM_HIDDEN`, `0x8000`) nasconde una versione al link editor.

La tabella hash è una `DT_HASH` SysV con un solo bucket e una catena di tre voci, 24 byte. Il dynamic linker ha bisogno di `DT_HASH` o `DT_GNU_HASH` per cercare simboli nel file. Questo file non esporta nulla e non è stato eseguito qui, quindi non è verificato se glibc accetti una tabella con un solo bucket.

### .dynsym, .symtab e strip

La gABI fa di `.dynsym` e `.dynstr` sezioni allocate, e di `.symtab` e `.strtab` sezioni non allocate. Il dynamic linker legge la prima coppia e mai la seconda. Drepper: "La normale tabella dei simboli non viene usata a runtime e quindi non è necessario rimuoverla da un binario. Non ha alcun impatto sulle prestazioni."

`strip --strip-all` di GNU rimuove `.symtab`, `.strtab`, `.debug_*` e `.comment`. Tutte le sezioni allocate restano: `.interp`, `.dynsym`, `.dynstr`, `.gnu.hash`, `.gnu.version*`, `.rela.dyn`, `.rela.plt`, `.plt`, `.text`, `.rodata`, `.eh_frame`, `.init_array`, `.dynamic`, `.got`, `.got.plt`, `.data`, `.bss` e le note. Gli header di sezione restano, a meno che tu non aggiunga `--strip-section-headers` (binutils 2.41) o esegua `llvm-strip --strip-sections`. `--strip-debug` conserva i simboli. `--only-keep-debug` scrive il file di debug che `--add-gnu-debuglink` nomina dal file strippato, con un CRC32 in `.gnu_debuglink`, e `ld --build-id` scrive `.note.gnu.build-id` così che un debugger possa abbinare i due.

## L'oggetto COFF

`clang -target x86_64-pc-windows-msvc -O1 -fno-asynchronous-unwind-tables -c` ha prodotto `main-x86_64.obj` e `ledger-x86_64.obj`. La pagina PE Format definisce l'oggetto: un file header di 20 byte, nessun optional header, una tabella delle sezioni con voci da 40 byte, una tabella dei simboli con record da 18 byte e record di rilocazione da 10 byte per ogni sezione.

`CoffObject` in `code/main.py` li legge tutti e quattro. Il file header dice machine `0x8664`, 10 sezioni, 37 record di simbolo, `SizeOfOptionalHeader` 0. La tabella delle sezioni nomina `.text`, `.data`, `.bss`, sei sezioni chiamate `.rdata` e `/16`. Un nome che inizia con `/` è un offset decimale nella tabella delle stringhe, che inizia con la propria dimensione su quattro byte; `/16` si risolve in `.llvm_addrsig`, che è il nome stampato da `llvm-objdump -h`.

I 37 record comprendono record ausiliari. Un simbolo di sezione (storage class 3) ne porta uno che contiene la lunghezza della sezione, il numero di rilocazioni, un checksum e una selezione COMDAT. Cinque delle sezioni `.rdata` hanno selezione 2, "any", e contengono ciascuna un letterale stringa sotto un nome con mangling MSVC: `??_C@_04JDDJEAHN@even?$AA@` è la stringa "even". Il link editor ne tiene una copia per ciascuna. L'ultimo record è `.file` con il record ausiliario "main.c". `llvm-objdump -t` li stampa come `[ 0]`, `AUX scnlen ...`, `[ 2]` e così via, saltando gli indici ausiliari, e il test confronta le nostre coppie di indice e nome con quel testo.

Le rilocazioni: 14 `IMAGE_REL_AMD64_REL32` in `.text` e 4 `IMAGE_REL_AMD64_ADDR64` in `.rdata`. `REL32` è "l'indirizzo relativo a 32 bit a partire dal byte che segue la rilocazione". È `R_X86_64_PC32` con il `-4` incorporato: il record ELF porta l'addendo `-4` perché il record ha un campo addendo, mentre il record COFF non ne ha. `ledger-x86_64.obj` ha tre `REL32` a `0x36`, `0x84` e `0x93`, e `ledger-x86_64-O1.o` della lezione 32 ha i suoi tre `R_X86_64_PC32` agli stessi tre offset. Il codice è lo stesso, e i formati differiscono solo nel punto in cui è scritto il quattro. `ADDR64` è un indirizzo assoluto di otto byte, la tabella `labels` di puntatori a stringhe, e nell'immagine diventa una base relocation, come `R_X86_64_64` diventa `R_X86_64_RELATIVE`.

| | ELF `Elf64_Rela` | Rilocazione COFF | Mach-O `relocation_info` |
|---|---|---|---|
| dimensione del record | 24 byte | 10 byte | 8 byte |
| campi | offset, tipo e simbolo in `r_info`, addendo | offset, indice del simbolo, tipo | indirizzo, poi una parola a 32 bit con symbolnum:24, pcrel:1, length:2, extern:1, type:4 |
| addendo | esplicito | nessuno, sta nel campo | nessuno, oppure un record `ARM64_RELOC_ADDEND` prima di quello vero |
| la chiamata a `puts` | `R_X86_64_PLT32 puts-0x4` | `IMAGE_REL_AMD64_REL32 puts` | `ARM64_RELOC_BRANCH26 _puts` |

## L'immagine PE: import, export e base relocation

`tiny-x86_64.exe` è un file di 2,560 byte scritto da `build_tiny_pe.py`. Ha lo stesso compito del piccolo ELF: chiamare `puts` ed `exit` da `msvcrt.dll`. Esporta inoltre un nome e porta una base relocation, così le tre directory che servono a questa lezione sono tutte presenti. `pefile` 2024.8.26 e `llvm-objdump -p` lo leggono entrambi, ed entrambe le catture sono fixture.

Percorri gli header. Lo stub MS-DOS inizia con `MZ` e all'offset `0x3c` contiene `e_lfanew`, `0x40`. A `0x40` c'è la firma `PE\0\0`. Poi il file header COFF: machine `0x8664`, 4 sezioni, `SizeOfOptionalHeader` 240, characteristics `0x22` (immagine eseguibile, large address aware). L'optional header inizia con il campo `Magic`, `0x20b`, che significa PE32+. `AddressOfEntryPoint` è `0x1000`, `ImageBase` è `0x140000000`, `SectionAlignment` `0x1000`, `FileAlignment` `0x200`, `SizeOfImage` `0x5000`, `Subsystem` 3 (console). `DllCharacteristics` `0x8160` si decodifica in `HIGH_ENTROPY_VA 0x0020`, `DYNAMIC_BASE 0x0040`, `NX_COMPAT 0x0100` e `TERMINAL_SERVER_AWARE 0x8000`. Poi 16 data directory di RVA e dimensione. Quattro sono impostate: Export a `0x2080` dimensione `0x4d`, Import a `0x2000` dimensione `0x28`, Base Relocation a `0x4000` dimensione `0xc`, IAT a `0x2040` dimensione `0x18`.

Gli indirizzi in un'immagine sono RVA, offset dalla base di caricamento. La tabella delle sezioni li mappa sugli offset nel file: `.text` RVA `0x1000` al file `0x200`, `.rdata` RVA `0x2000` a `0x400`, `.data` RVA `0x3000` a `0x600`, `.reloc` RVA `0x4000` a `0x800`. `PeImage.rva_to_offset()` è quella tabella.

### La directory di import

All'RVA `0x2000` si trova un array di import descriptor da 20 byte terminato da un descriptor a zero. Il nostro ne ha uno: Import Lookup Table `0x2028`, timestamp 0, forwarder chain 0, nome `0x2068`, Import Address Table `0x2040`. L'RVA del nome punta a "msvcrt.dll". La lookup table contiene voci a 64 bit terminate da zero. Il bit 63 impostato significa import per ordinale, con l'ordinale nei bit da 15 a 0. Il bit 63 a zero significa che i bit da 30 a 0 sono l'RVA di una voce hint/name: un hint a 16 bit, "un indice nella export name pointer table", poi il nome ASCII. Le nostre sono `0x2058` (hint 0, "puts") e `0x2060` (hint 0, "exit").

La specifica dice che la IAT è "identica al contenuto della import lookup table finché l'immagine non viene collegata". La nostra IAT a `0x2040` contiene gli stessi due RVA, e il test verifica che i 24 byte a `0x2028` siano uguali ai 24 byte a `0x2040`. "Durante il binding, le voci della import address table vengono sovrascritte con gli indirizzi a 32 bit (per PE32) o a 64 bit (per PE32+) dei simboli importati." Il loader di Windows lo fa prima che parta l'entry point. Non c'è lazy binding e non c'è stub. Il codice raggiunge direttamente lo slot:

```text
    100b: ff 15 2f 10 00 00    call qword ptr [rip + 0x102f]   # 0x1011 + 0x102f = 0x2040, the IAT slot of puts
    1013: ff 15 2f 10 00 00    call qword ptr [rip + 0x102f]   # 0x1019 + 0x102f = 0x2048, the IAT slot of exit
```

`FF /2` è la call near indiretta. Le due istruzioni hanno gli stessi byte perché ciascuna sta otto byte dopo l'altra e legge uno slot otto byte dopo l'altro. `iat_calls()` scansiona la sezione di codice in cerca di `ff 15`, somma sei e lo spostamento, e nomina lo slot a partire dalla directory di import.

### La directory di export

All'RVA `0x2080` c'è la export directory table di 40 byte: flag, timestamp, versione, un RVA del nome che punta a "tiny-x86_64.exe", ordinal base 1, 1 voce nella address table, 1 name pointer. Seguono tre tabelle. La Export Address Table a `0x20a8` contiene un RVA, `0x1000`. La Export Name Pointer Table a `0x20ac` contiene un RVA verso la stringa "tiny_entry". La Export Ordinal Table a `0x20b0` contiene un indice non spostato a 16 bit, 0. Il nome `k` corrisponde alla voce di indirizzo `ordinals[k]`, e l'ordinale esportato è `ordinals[k] + ordinal base`. La specifica aggiunge una regola che non usiamo: una voce di indirizzo che punta dentro la sezione di export è una stringa di forwarder come `MYDLL.expfunc`, e la name pointer table è "ordinata lessicalmente per permettere ricerche binarie".

### Base relocation

`.reloc` contiene blocchi. Ogni blocco inizia con un RVA di pagina e una dimensione del blocco, poi voci a 16 bit con il tipo nei quattro bit alti e un offset nella pagina nei dodici bassi. Il nostro unico blocco: pagina `0x3000`, dimensione 12, voce `0xa000`, tipo 10, `IMAGE_REL_BASED_DIR64`, offset 0, e una voce di riempimento di tipo 0, `IMAGE_REL_BASED_ABSOLUTE`. Gli otto byte all'RVA `0x3000` contengono `0x1400020d0`, la base dell'immagine più l'RVA della stringa "linked by hand". Se il loader colloca l'immagine altrove, aggiunge la differenza a quel campo. La specifica: "I file immagine non contengono rilocazioni COFF ... Un'immagine contiene informazioni di rilocazione sotto forma di base relocation nella sezione .reloc (a meno che l'immagine non abbia l'attributo IMAGE_FILE_RELOCS_STRIPPED)." `/DYNAMICBASE` è attivo per impostazione predefinita nell'attuale link.exe, quindi le immagini portano `.reloc` e `DYNAMIC_BASE`.

Un'immagine PE non ha una tabella dei simboli da strippare. Il campo `PointerToSymbolTable` del file header "dovrebbe essere zero per un'immagine perché le informazioni di debug COFF sono deprecate", e i nomi vivono in un PDB separato. Ciò che sopravvive in ogni immagine è la directory di import, la directory di export e, per il codice a 64 bit, `.pdata`, le cui voci `RUNTIME_FUNCTION` indicano l'inizio e la fine di ogni funzione che alloca stack o chiama un'altra funzione. Le funzioni foglia non vi compaiono.

## L'immagine Mach-O: load command, stub e tabella dei simboli indiretti

`ledger_main` è l'eseguibile arm64 linkato. `otool -h` stampa 19 load command e i flag `0x00200085`. `MH_NOUNDEFS 0x1`, `MH_DYLDLINK 0x4`, `MH_TWOLEVEL 0x80` e `MH_PIE 0x200000` sommati danno quel valore. I 19 comandi sono quattro `LC_SEGMENT_64` (`__PAGEZERO`, `__TEXT`, `__DATA_CONST`, `__LINKEDIT`), due `LC_LOAD_DYLIB` (`@rpath/libledger.dylib` e poi `/usr/lib/libSystem.B.dylib`) e uno ciascuno di `LC_DYLD_CHAINED_FIXUPS`, `LC_DYLD_EXPORTS_TRIE`, `LC_SYMTAB`, `LC_DYSYMTAB`, `LC_LOAD_DYLINKER`, `LC_UUID`, `LC_BUILD_VERSION`, `LC_SOURCE_VERSION`, `LC_MAIN`, `LC_RPATH`, `LC_FUNCTION_STARTS`, `LC_DATA_IN_CODE` e `LC_CODE_SIGNATURE`. `MachoFile.command_names()` restituisce la stessa lista nello stesso ordine di `otool -l`.

`__TEXT` inizia a `0x100000000`. `__text` è di 256 byte a `0x100000558`, `main` e nient'altro, perché le quattro funzioni di ledger vivono nella dylib. `__stubs` è di 84 byte a `0x100000658`, sette stub da dodici byte. `__DATA_CONST` inizia a `0x100004000` con `__got`, 64 byte, otto slot di puntatore con tipo di sezione `S_NON_LAZY_SYMBOL_POINTERS`, e `__const`, 32 byte, le tabelle `fns[]` e `names[]` di `main.c`.

### Uno stub, a mano

Lo stub di `_puts` si trova a `0x100000694`:

```text
    30 00 00 90    adrp x16, 0x100004000
    10 1e 40 f9    ldr  x16, [x16, #0x38]
    00 02 1f d6    br   x16
```

`0x90000030` è `adrp`. Il registro sta nei cinque bit bassi, 16. `immlo` sono i bit da 30 a 29, 0. `immhi` sono i bit da 23 a 5, 1. Il valore è `immhi << 2 | immlo = 4`, in pagine da 4,096 byte, quindi la pagina di destinazione è la pagina dell'istruzione, `0x100000000`, più `0x4000`. `0xf9401e10` è `ldr` con un offset senza segno a 12 bit scalato di 8: i bit da 21 a 10 valgono 7, per 8 fa `0x38`, quindi il load legge `0x100004038`. `0xd61f0200` è `br x16`. Lo stub arm64 nel sorgente di ld64 è esattamente questo `StubAtom` di tre istruzioni.

Quale nome appartenga allo slot lo dice la tabella dei simboli indiretti. `LC_DYSYMTAB` punta a 15 indici nella tabella dei simboli. Una sezione di stub dice in `reserved1` dove inizia la sua sequenza di indici e in `reserved2` quanto è grande ciascuno stub (12). Una sezione di puntatori usa `reserved1` e otto byte per slot. `__stubs` inizia all'indice 0 e `__got` all'indice 7, quindi lo stub 5 corrisponde alla voce 10 della tabella dei simboli, `_puts`, e lo slot 7 di `__got` corrisponde alla stessa voce. `otool -Iv` stampa entrambe le sequenze, e `indirect_table()` riproduce ogni riga.

### Namespace a due livelli

`nm -m` stampa `(undefined) external _puts (from libSystem)` e `(undefined) external _grade (from libledger)`. La libreria viene dal record del simbolo stesso. `nlist.h` definisce `GET_LIBRARY_ORDINAL(n_desc)` come i bit da 15 a 8 di `n_desc`: 1 per il primo `LC_LOAD_DYLIB`, 2 per il secondo, `0xfe` per il lookup dinamico, `0xff` per l'eseguibile. `ld(1)`: "Con -two_levelnamespace (il default), il linker cerca i simboli solo nelle dylib sulla riga di comando, e registra in quale dylib sono stati trovati." `nm_lines()` rende i dodici record a partire da `n_type`, `n_sect`, `n_desc` e `n_value`, e il test confronta il suo output riga per riga con l'`nm -m` catturato. Rilinka con `-Wl,-flat_namespace` e leggi `otool -h` per vedere sparire il bit `MH_TWOLEVEL`.

## Chained fixup, byte per byte

`LC_DYLD_CHAINED_FIXUPS` è un `linkedit_data_command`: `dataoff 0x8000`, `datasize 208`. I 208 byte seguono `fixup-chains.h`.

L'header è composto da sette campi a 32 bit: `fixups_version 0`, `starts_offset 32`, `imports_offset 80`, `symbols_offset 112`, `imports_count 8`, `imports_format 1` (`DYLD_CHAINED_IMPORT`), `symbols_format 0` (non compresso). `llvm-objdump --macho --chained-fixups` stampa questi sette valori e il test li confronta.

All'offset 32, `dyld_chained_starts_in_image`: `seg_count 4` e quattro offset, uno per segmento, zero per i segmenti senza fixup. Solo `__DATA_CONST` ne ha uno. Il suo `dyld_chained_starts_in_segment` contiene `size 24`, `page_size 0x4000`, `pointer_format 6` (`DYLD_CHAINED_PTR_64_OFFSET`, "il target è un offset vm"), `segment_offset 0x4000`, `max_valid_pointer 0`, `page_count 1` e un `page_start` pari a 0. `DYLD_CHAINED_PTR_START_NONE`, `0xffff`, indicherebbe una pagina senza fixup.

La catena inizia all'offset di file `0x4000 + 0`. Ogni parola a 64 bit porta due cose: che cosa scrivere lì e dove si trova la parola successiva.

```text
  dyld_chained_ptr_64_bind    ordinal:24  addend:8  reserved:19  next:12  bind:1 = 1
  dyld_chained_ptr_64_rebase  target:36   high8:8   reserved:7   next:12  bind:1 = 0
```

Leggi la prima parola, `0x8010000000000000`. Il bit 63 è impostato: un bind. `next` sono i bit da 62 a 51, `0x002`, in unità di 4 byte, quindi il fixup successivo è 8 byte più avanti. L'ordinale è 0. Leggi la dodicesima parola a `0x4058`, `0x00000000000006db`. Bit 63 a zero: un rebase. `next` è 0, la fine della catena. Il target è `0x6db`, un offset vm, e la base dell'immagine `0x100000000` lo rende `0x1000006db`, la stringa "odd" in `__cstring`. La parola precedente, `0x00100000000006d6`, fa il rebase di `names[0]` verso "even".

Il percorso visita dodici parole: otto bind in `__got` con ordinali da 0 a 7, due bind in `__const` con ordinale 0 (entrambe le voci di `fns[]` puntano a `_grade`) e i due rebase di `names[]`. `chained_fixups()` le restituisce con i loro offset di file e le parole grezze, e il test confronta le dodici coppie `(offset, raw)` con `dyld_info -fixup_chain_details`, che per la prima stampa `raw: 0x8010000000000000 bind: (next: 002, bindOrdinal: 0x000000)`.

La tabella degli import all'offset 80 ha otto voci a 32 bit: `lib_ordinal:8`, `weak_import:1`, `name_offset:23`, con i nomi all'offset 112. Gli ordinali da 0 a 3 sono `_grade`, `_grade_label`, `_percent_change`, `_total` dalla libreria 1, e quelli da 4 a 7 sono `___stack_chk_fail`, `___stack_chk_guard`, `_printf`, `_puts` dalla libreria 2. `fixup_rows()` unisce le due tabelle nelle righe che stampa `dyld_info -fixups`, come `__DATA_CONST __got 0x100004038 bind libSystem/_puts`, e il test le confronta tutte e dodici.

Quindi il "puntatore corrotto" a `0x100004038` è l'import 7. dyld percorre questa catena una volta, al caricamento, e scrive l'indirizzo di `_puts` nello slot. La sessione WWDC22 di Apple lo ha detto così: "nella posizione del puntatore a 64 bit in DATA, alcuni bit contengono l'offset verso la posizione del fixup successivo. Lì dentro è impacchettato anche un bit che dice se il fixup è un bind o un rebase." Xcode 13 ha reso il formato quello predefinito per un deployment target di macOS 12 o iOS 15, e Xcode 13.3 lo ha esteso a macOS 11 e iOS 13.4. In questo formato non c'è lazy binding. Ogni slot viene collegato prima che `main` parta.

### Il layout che ha sostituito

`ledger_main_nochain` è lo stesso link con `-Wl,-no_fixup_chains`. Ha invece `LC_DYLD_INFO_ONLY`, con quattro tabelle codificate a byte: rebase 8 byte, bind 72, lazy bind 120, export 64. Ha anche tre sezioni che mancano al file con le catene: `__TEXT,__stub_helper` (108 byte), una `__got` di soli 16 byte che contiene `___stack_chk_guard` e `dyld_stub_binder`, e `__DATA,__la_symbol_ptr` (56 byte, sette slot). `dyld_info -fixups` elenca sette righe `lazy-bind` e sette rebase che puntano ciascuno slot lazy al proprio trampolino in `__stub_helper`. Il trampolino fa push di un indice e salta a `dyld_stub_binder`, che risolve il nome e scrive lo slot. È la PLT e la GOT della sezione precedente in forma Mach-O: `__la_symbol_ptr` è `.got.plt`, `__stub_helper` è PLT0 e la `pushq $index`, e `dyld_stub_binder` è `_dl_runtime_resolve`. `code/main.py` riporta gli offset e le sezioni di questo file e non decodifica gli opcode di bind; è il laboratorio pratico a chiederlo.

### L'exports trie

`LC_DYLD_EXPORTS_TRIE` è un albero di prefissi. Ogni nodo è una dimensione terminale uleb128, poi, se non è zero, flag uleb128 e un offset uleb128, poi un byte con il numero di figli e, per ogni figlio, una stringa di arco e un offset di nodo uleb128. `exports_trie()` lo percorre. Su `libledger.dylib` restituisce `_percent_change 0x410`, `_grade 0x428`, `_total 0x464`, `_grade_label 0x498`, i quattro offset che stampa `dyld_info -exports`. Sull'eseguibile restituisce `__mh_execute_header`, `_fns` e `_main`.

## Che cosa lascia strip

`strip(1)` di Apple dice che, senza opzioni su un eseguibile linkato dinamicamente, si comporta come `-u -r`: salva i simboli non definiti e i simboli referenziati dinamicamente. `-x` rimuove i simboli locali. `-N` rimuove l'intera tabella dei simboli e la tabella delle stringhe. "Per le librerie condivise dinamiche, il livello massimo di stripping è di solito -x", perché "Solo i simboli globali sono usati dal processo di linking dinamico".

Osservato sulle nostre fixture. `strip ledger_main` ha portato `LC_SYMTAB` da 12 a 10 record e ha rimosso `_main`, `_fns` e `_names`. Gli otto import non definiti restano, perché dyld ha bisogno dei loro nomi per il binding, e `__mh_execute_header` resta perché è `REFERENCED_DYNAMICALLY`. Il decimo record è uno stab di tipo `N_OPT` chiamato `radr://5614542`, che gli strumenti di Apple scrivono perché la tabella non sia mai vuota; `nm` non lo stampa. Il programma strippato stampa le stesse tre righe dell'originale ed esce con 0. `LC_FUNCTION_STARTS` ha ancora un inizio, `main`.

`strip libledger.dylib` senza opzioni è andato oltre il solito `-x` della man page: `LC_SYMTAB` ha 0 record e `nm` stampa "no symbols". L'exports trie elenca ancora le quattro funzioni agli stessi offset, perché dyld collega attraverso il trie e mai attraverso `LC_SYMTAB`. `LC_FUNCTION_STARTS` elenca ancora quattro inizi. Il laboratorio C linka un nuovo `main.c` con la dylib strippata per mostrare che anche il link editor si serve del trie.

| Cosa | ELF dopo `--strip-all` | Immagine PE | Mach-O dopo `strip` |
|---|---|---|---|
| tabella dei simboli statica | sparita | mai presente in un'immagine | nomi locali e definiti spariti, gli import non definiti restano |
| nomi che il loader collega | `.dynsym` e `.dynstr` restano | la directory di import resta | gli import restano in `LC_SYMTAB` e nella tabella degli import delle catene |
| nomi esportati | `.dynsym` resta | la directory di export resta | l'exports trie resta |
| inizi delle funzioni | FDE di `.eh_frame`, se non compilato senza unwind table | `.pdata` per le funzioni non foglia | `LC_FUNCTION_STARTS` resta |
| informazioni di debug | `.debug_*` sparite | nel PDB, mai nell'immagine | nel dSYM, mai nell'immagine |
| header di sezione o di load command | restano, salvo `--strip-section-headers` | restano | restano |

## Trovare le funzioni senza simboli

`static-arm64-O2` linka `main-arm64-O2.o` e `ledger-arm64-O2.o` in un unico eseguibile con cinque funzioni in `__text`. `nm -n` del file non strippato è la verità di riferimento: `_main` a `0x100000500` (244 byte), `_percent_change` a `0x1000005f4` (24), `_grade` a `0x10000060c` (60), `_total` a `0x100000648` (248), `_grade_label` a `0x100000740` (72). `static-arm64-O2.stripped` non ha alcun simbolo `N_SECT` dentro `__text`. `FunctionFinder` vi esegue quattro metodi e `score()` confronta ogni lista con la verità.

### LC_FUNCTION_STARTS

Il comando punta a nove byte in `__LINKEDIT`: `80 0a f4 01 18 3c f8 01 00`. Il formato è una serie di delta uleb128, il primo a partire dall'indirizzo di `__TEXT`. `80 0a` è `0x500`, quindi il primo inizio è `0x100000500`. `f4 01` è `0xf4`, quindi `0x1000005f4`. `18` dà `0x10000060c`, `3c` dà `0x100000648`, `f8 01` dà `0x100000740`, e `00` chiude la lista. Cinque su cinque, nessun falso positivo, a `-O0` e a `-O2`. Il link editor scrive questa tabella per l'unwinder e per il crash reporter, e `strip` non la tocca. Ghidra la legge nel suo analizzatore "Mach-O Function Starts", `dyld_info -function_starts` la stampa e LIEF la espone come `function_starts`.

### Scansioni dei prologhi

I pattern di inizio AARCH64 di Ghidra iniziano con `fd 7b bf a9`, cioè `stp x29, x30, [sp, #-0x10]!`. Sui nostri file trova 0 su 5 a entrambi i livelli. clang emette prima `sub sp, sp, #N` e poi `stp x29, x30, [sp, #M]` con un offset positivo, quindi la forma pre-index non compare mai. Una maschera per `sub sp, sp, #imm`, `(word & 0xff0003ff) == 0xd10003ff`, trova 5 su 5 a `-O0`, dove ogni funzione ha un frame, e 1 su 5 a `-O2`, dove `percent_change`, `grade`, `total` e `grade_label` sono funzioni foglia senza alcun frame. `percent_change` inizia con `cbz w0, ...`. Una scansione dei prologhi riporta ciò che il compilatore ha scelto di emettere, e la lezione 38 ha mostrato quanto spesso sia nulla.

Nessuna delle due scansioni ha prodotto un falso positivo qui, perché il programma è piccolo. Pattern di un byte come il `55` di `push rbp` su x86-64 compaiono dentro altre istruzioni: per questo i file di pattern x86-64 di Ghidra abbinano un post-pattern come `55 48 89 e5` a un pre-pattern come `ret` o `nop` che deve chiudere la funzione precedente.

### Target delle chiamate

Ogni `bl` in `__text` nomina un inizio di funzione, perché un `bl` verso la metà di una funzione è qualcosa che un compilatore non emette per il C. La codifica è `0x94000000` con un offset in parole a 26 bit con segno. Il `bl` a `0x1000005a0` contiene `3d 00 00 94`: `0x3d` è 61, per 4 fa `0xf4`, quindi il target è `0x100000694`. In `ledger_main` quello è lo stub di `_puts`. Nella build statica, `call_targets()` raccoglie i target dentro `__text`, scarta quelli che cadono in `__stubs` e aggiunge l'entry `LC_MAIN`, perché nessuno chiama `main`. Cinque su cinque a entrambi i livelli. Nucleus (Andriesse, Slowinska, Bos, 2017) costruisce su questa idea il proprio rilevamento delle funzioni per il codice generato da compilatore, e Andriesse e altri hanno misurato nel 2016 che i confini delle funzioni sono la parte difficile del disassemblaggio, più difficile dei confini delle istruzioni.

## Una firma in stile FLIRT

Hex-Rays descrive FLIRT nella sua documentazione: un pattern è "i primi 32 byte di una funzione in cui tutti i byte variabili sono marcati", i byte variabili vengono da fixup e riferimenti esterni, i pattern stanno in un albero e, oltre il pattern, "calcoliamo il CRC16 dei byte a partire dalla posizione 33 fino al primo byte variabile" e memorizziamo quella lunghezza. Due funzioni con lo stesso pattern e lo stesso CRC si distinguono per un byte di coda in una posizione in cui differiscono, poi per i nomi che referenziano. Una collisione che nulla separa viene "risolta dall'intelligenza naturale". Le funzioni più corte di quattro byte senza riferimenti esterni sono escluse, e "il file di firme non contiene alcun byte delle librerie originali, tranne i nomi delle funzioni".

`signatures_from_object()` costruisce tutto questo da `ledger-arm64-O2.o` e `main-arm64-O2.o`, come FLAIR lo costruisce dagli oggetti di una libreria. Ogni record `relocation_info` copre una parola di quattro byte, e quei byte diventano variabili. Il layout della riga `.pat`, documentato nel parser di rizin, è il pattern, la lunghezza del CRC, il CRC16, la lunghezza della funzione, `:0000` e il nome, e `^offset name` per ogni nome referenziato:

```text
A00000342800004B890C8052087D091B000DC01AC0035FD6 00 0000 0018 :0000 _percent_change
E8CC8C52C8CCAC72087C289B09FD7FD308FD62930801090B081900511F110071 04 9AAF 003C :0000 _grade ^0000 l_switch.table.grade ^0001 l_switch.table.grade
E8CC8C52C8CCAC72087C289B09FD7FD308FD62930801090B081900511F110071 04 9AAF 0048 :0000 _grade_label ^0000 l_switch.table.grade_label ^0001 l_switch.table.grade_label ^0002 _labels ^0003 _labels
```

`_percent_change` è di 24 byte, quindi il suo pattern è l'intera funzione e la lunghezza del CRC è 0. `_grade` è di 60 byte con la prima rilocazione al byte 36, quindi il CRC copre quattro byte. Il CRC16 è quello usato dai parser `.pat` pubblici: polinomio `0x8408`, valore iniziale `0xffff`, complemento, poi scambio dei due byte. Il suo valore per la stringa ASCII "123456789" è `0x6e90`, e il test lo fissa.

`match_signatures()` prova ogni firma a ogni inizio di funzione della build strippata, prima il pattern, poi il CRC. A `-O0` tutte e cinque le funzioni ricevono il loro nome e nulla collide. A `-O2` le due righe sopra collidono. `grade_label` ha inlinato `grade`, quindi le due funzioni condividono i primi 36 byte e i quattro byte del CRC. Entrambe le firme corrispondono a `0x10000060c` e a `0x100000740`. La coda le separa: al byte 44 `_grade` ha `20` e `_grade_label` ha `28`, cioè `ldr w0, [x9, w8, uxtw #2]` contro `ldr x8, [x9, w8, uxtw #3]`, e le lunghezze sono 60 contro 72. Il report registra entrambe le collisioni e il byte che le ha decise. Cinque su cinque con un nome, a entrambi i livelli.

Il test `test_object_bytes_equal_linked_bytes_outside_relocated_words` verifica la premessa: ogni byte non variabile di ciascuna funzione dell'oggetto è uguale al byte allo stesso offset nell'eseguibile linkato, quindi il link editor ha cambiato solo le parole rilocate. `_total` non ha rilocazioni né alcun byte variabile.

### Che cosa fanno gli strumenti con la stessa idea

IDA Pro 9.4 distribuisce firme FLIRT per processore e lo strumento `sigmake` per costruirle; IDA Free copre solo x86 e x86-64 ed è per uso non commerciale. Lumina è un server che indicizza i metadati delle funzioni con un md5 della funzione e salta le funzioni sotto i 32 byte. Ghidra 12.1.4 (Apache-2.0) ha Function ID: un hash completo su mnemonici e modi di indirizzamento che è "robusto rispetto ai cambiamenti dovuti al linking" e un hash specifico che aggiunge gli operandi costanti, con un punteggio per ogni istruzione corrispondente e le funzioni padre e figlie come criteri di spareggio; i suoi database distribuiti coprono solo le librerie di Visual Studio, e tu popoli i tuoi a partire dai tuoi binari. Binary Ninja 6.0 Krypton (commerciale, con un'edizione Free) usa WARP (Apache-2.0): il GUID della funzione è un UUIDv5 sui GUID dei basic block, ciascuno un UUIDv5 sui byte del blocco dopo aver azzerato "tutte le istruzioni rilocabili" ed eliminato i NOP, con le funzioni chiamate, chiamanti e adiacenti come vincoli. BinDiff 8 (Apache-2.0) abbina le funzioni tra due binari con un ordine fisso di passi, dal matching degli hash attraverso gli MD index del flow graph fino al matching delle sequenze di chiamate, e pesa la somiglianza in base ad archi, blocchi e istruzioni corrispondenti e all'MD index del flow graph. Diaphora 3.4.3 (AGPL-3.0, solo IDA) aggiunge il prodotto dei piccoli primi (small primes product): ogni mnemonico corrisponde a un numero primo e una funzione è il prodotto, un'impronta di multinsieme indipendente dall'ordine. radare2 6.2.4 (LGPL-3.0) ha le zignature (`zg`, `z/`, `zb`) e legge i file FLIRT `.sig` con `zfs`; rizin 0.9.1 (LGPL-3.0) crea `.pat` o `.sig` da un binario aperto con `Fc` e ne applica uno con `Fs`.

IDA e Binary Ninja sono chiusi e qui sono descritti a partire dalla loro documentazione. radare2 e rizin non sono installati su questa macchina, e i loro comandi sono citati dai loro libri e sorgenti. Gli strumenti eseguiti su queste fixture sono `clang`, `ld`, `llvm-objdump`, `otool`, `nm`, `strip` e `dyld_info` dei Command Line Tools, e LIEF 1.0.0, pyelftools 0.33 e pefile 2024.8.26 attraverso la sonda. LIEF ha letto tutti i formati qui presenti, compresi gli oggetti COFF, che supporta dalla 0.17.0, e ha riportato dieci binding e due rebase su `ledger_main`, gli stessi dodici fixup. pyelftools ha letto solo i file ELF. pefile ha rifiutato `main-x86_64.obj` con `PEFormatError: 'DOS Header magic not found.'` e ha letto la piccola immagine.

## Costruiscilo

Esegui la demo:

```bash
cd phases/13-tools-and-protocols/40-linking-loading-and-stripped-binaries
python3 code/main.py
npx tsx code/main.ts
```

L'output è un unico report JSON in cinque parti. `elf` contiene i conteggi delle rilocazioni dei due oggetti, il piano di link e la sezione dinamica, la PLT e la GOT di `tiny-dyn-x86_64`. `coff` contiene le sezioni, le rilocazioni, le funzioni e i nomi non definiti dei due oggetti. `pe` contiene gli header, le directory, gli import, gli export, le base relocation e le chiamate IAT di `tiny-x86_64.exe`. `macho` contiene `ledger_main` con i suoi stub, chained fixup, righe di fixup ed export, il layout legacy di `ledger_main_nochain`, la dylib e i due report di strip. `identification` contiene la verità di riferimento, i quattro metodi con i punteggi e le firme con le loro collisioni, a `-O0` e `-O2`.

Forma attesa:

```json
{
  "elf": {"linkPlan": {"pltSymbols": ["puts", "printf"], "sizes": {".plt": 48, ".got.plt": 40, ".rela.plt": 48, ".rela.dyn": 48}, "...": "..."}, "tiny-dyn-x86_64": {"...": "..."}},
  "coff": {"main-x86_64.obj": {"...": "..."}},
  "pe": {"imports": [{"dll": "msvcrt.dll", "iat": "0x2040", "...": "..."}], "...": "..."},
  "macho": {"ledger_main": {"flags": "0x200085", "fixupRows": ["__DATA_CONST __got 0x100004000 bind libledger/_grade", "..."], "...": "..."}, "strip": {"...": "..."}},
  "identification": {"O2": {"methods": {"functionStarts": {"recall": "5/5"}, "prologueSub": {"recall": "1/5"}, "...": "..."}, "correctNames": 5}}
}
```

Leggi `code/main.py` in questo ordine:

1. `ElfFile` legge header, sezioni, entrambe le tabelle dei simboli e le rilocazioni, e `dynamic_entries()`, `jump_slots()`, `plt_entries()` e `plt0()` leggono l'immagine linkata.
2. `plan_dynamic_link()` applica la Table 4.9 e la sezione 5.2 ai record di rilocazione degli oggetti rilocabili.
3. `CoffObject` legge il file header, la tabella delle sezioni, i simboli da 18 byte con i loro record ausiliari e le rilocazioni da 10 byte.
4. `PeImage` legge lo stub MS-DOS, la firma PE, l'optional header, le data directory, le sezioni e le directory di import, export e base relocation, e `iat_calls()` decodifica `ff 15`.
5. `MachoFile` legge i load command, i segmenti, i record `nlist`, la tabella dei simboli indiretti, gli stub, i chained fixup, l'exports trie e le rilocazioni degli oggetti.
6. `FunctionFinder` esegue i quattro cercatori di inizi e `score()` confronta ciascuno con la verità.
7. `signatures_from_object()` e `match_signatures()` costruiscono e applicano le firme in stile FLIRT.
8. Le funzioni `parse_*` leggono il testo catturato degli strumenti con cui i test confrontano.

Altri comandi: `python3 code/main.py elf FILE`, `coff FILE`, `pe FILE` e `macho FILE` stampano un singolo report. `python3 code/main.py plan OBJECT...` stampa il piano di link per un qualsiasi insieme di oggetti ELF. `python3 code/main.py functions STRIPPED UNSTRIPPED OBJECT...` dà un punteggio ai cercatori e alle firme su un'altra coppia di build tue.

## Usalo

Usa i lettori in questo ordine su un programma che hai compilato tu.

1. Leggi gli header e indica il formato e il tipo: oggetto rilocabile, eseguibile o libreria condivisa. Il lettore rifiuta ciò che non conosce, e quel rifiuto è un'informazione.
2. Elenca gli import con chi li fornisce: `DT_NEEDED` e `.dynsym`, la directory di import, oppure la tabella degli import delle catene e `LC_LOAD_DYLIB`. Ogni chiamata a un nome di quella lista esce dall'immagine.
3. Segui a mano una chiamata fino al suo slot. Annota i byte della chiamata, i byte dello stub o della PLT, l'indirizzo dello slot, la parola nel file e ciò che il loader vi scrive. Se la parola nel file sembra spazzatura, decodificala come fixup prima di chiamarla spazzatura.
4. Confronta la tabella dei simboli con gli export e con gli inizi delle funzioni. I nomi di cui ha bisogno il loader sopravvivono a `strip`. I nomi che servono solo a un debugger no. Di' a quale gruppo apparteneva un nome mancante.
5. In una build strippata, esegui i cercatori che puoi eseguire e dai loro un punteggio rispetto al gemello non strippato finché ne hai ancora uno. Preferisci le tabelle scritte dal link editor, `LC_FUNCTION_STARTS`, `.pdata` o `.eh_frame`, ai pattern di byte, e usa i target delle chiamate per colmare le lacune.
6. Costruisci firme dai tuoi oggetti e applicale. Registra ogni collisione e il byte che l'ha risolta. Un nome rivendicato da due firme è un'incognita finché la coda o un nome referenziato non decide.

Conserva il testo catturato degli strumenti insieme ai file. Quando la toolchain cambia, ricattura, perché un listato cambiato è una fixture cambiata.

## Laboratorio interattivo

### Laboratorio A: la PLT a mano

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/40-linking-loading-and-stripped-binaries/code
python3 -q
```

Esegui:

```python
from main import *
elf = load_elf("tiny-dyn-x86_64")
[(e.tag_name, e.text) for e in elf.dynamic_entries()]
elf.plt0()
[(e.symbol, hex(e.address), hex(e.slot), hex(e.slot_initial)) for e in elf.plt_entries()]
[hex(w) for w in elf.got_plt_words()]
```

Prima di ogni chiamata, calcola la risposta dai byte nel testo qui sopra. Poi cambia `IMPORTS` in `build_tiny_dyn_elf.py` in tre nomi, ricostruisci e prevedi le nuove dimensioni di `.plt`, `.got.plt` e `.rela.plt` prima di leggerle.

### Laboratorio B: un chained fixup

```python
exe = load_macho("ledger_main")
stub = next(s for s in exe.stubs() if s.symbol == "_puts")
stub.lines()
raw = int.from_bytes(exe.read(stub.slot, 8), "little")
hex(raw), raw >> 63, (raw >> 51) & 0xfff, raw & 0xffffff
[(i.index, i.name, i.library) for i in exe.chained_fixups()["imports"]]
```

Decodifica prima la parola di bind su carta: il bit di bind, il campo `next` in unità di quattro byte, l'ordinale. Poi leggi la parola otto byte più avanti e conferma che è il fixup successivo. Poi leggi l'ultima parola della catena a `0x100004058` e spiega perché il suo `next` è zero.

### Laboratorio C: strip e nuovo link

Nella directory delle fixture, linka un nuovo programma con la dylib completamente strippata:

```bash
cd phases/13-tools-and-protocols/40-linking-loading-and-stripped-binaries/code/fixtures
clang -target arm64-apple-macos -O1 main.c -L. -lledger.stripped -Wl,-rpath,@executable_path -o /tmp/relinked
nm /tmp/relinked | grep ' U '
dyld_info -exports libledger.stripped.dylib
```

Il link riesce con una libreria il cui `LC_SYMTAB` è vuoto, perché il link editor legge l'exports trie. Poi esegui `python3 ../main.py macho libledger.stripped.dylib` e confronta `symtab`, `exports` e `functionStarts`. Poi strippa la build statica con `-N` e guarda che cosa stampa ancora `dyld_info -function_starts`.

### Laboratorio D: la collisione

```python
from main import *
stripped = load_macho("static-arm64-O2.stripped")
sigs = signatures_from_object(load_macho("ledger-arm64-O2.o"))
[s.pat_line() for s in sigs]
starts = FunctionFinder(stripped).function_starts()
match_signatures(sigs, stripped, starts)
```

Leggi i due record di collisione. Poi costruisci le firme da `ledger-arm64-O0.o`, confrontale con `static-arm64-O0.stripped` e spiega, a partire dalle righe `.pat`, perché a `-O0` non si verifica alcuna collisione. Poi accorcia `PATTERN_LENGTH` a 16 e conta quante funzioni collidono.

## Laboratorio pratico

Decodifica le tabelle di binding legacy e aggiungi il cercatore PE.

Requisiti:

- Decodifica gli stream di opcode di rebase, bind e lazy bind di `LC_DYLD_INFO_ONLY` di `ledger_main_nochain` in righe con segmento, sezione, indirizzo, tipo e target, e rendile uguali alle 21 righe del testo `dyld_info -fixups` catturato.
- Aggiungi a `build_tiny_dyn_elf.py` un program header `PT_GNU_RELRO` e un `DT_FLAGS` con `DF_BIND_NOW`, sposta `.got.plt` dentro l'intervallo coperto e fai in modo che `llvm-objdump -p` mostri il nuovo header. Scrivi nel README delle fixture quale parte del RELRO completo questo riproduce e quale parte può eseguire solo glibc.
- Scrivi un lettore di `.pdata` per un'immagine PE32+ e un cercatore di funzioni che usi gli indirizzi di inizio di `RUNTIME_FUNCTION`. Compila un oggetto con `clang -target x86_64-pc-windows-msvc -c` senza `-fno-asynchronous-unwind-tables`, leggi le sue rilocazioni di `.pdata` e indica quali delle sue funzioni sono funzioni foglia che la tabella omette.
- Scrivi un test per ogni lettore che confronti con il testo catturato degli strumenti.

Il successo significa che `python3 code/main.py macho ledger_main_nochain` stampa le stesse 21 righe di fixup che stampa `dyld_info`, che il piccolo ELF porta un `PT_GNU_RELRO` elencato da `llvm-objdump` e che il cercatore `.pdata` nomina le funzioni che può e elenca le funzioni foglia che non può nominare.

## Artefatto della lezione

Questa lezione include `outputs/skill-linking-loading-and-stripped-binaries.md`. Usalo per trasformare un programma che hai compilato in una lista dei suoi import con chi li fornisce, una chiamata tracciata fino allo slot che il loader riempie, una dichiarazione di ciò che `strip` ha rimosso e di ciò che è sopravvissuto, e un recupero con punteggio degli inizi e dei nomi delle funzioni in una build strippata. Richiede il gemello non strippato come verità di riferimento, un listato catturato degli strumenti per ogni affermazione e un registro di ogni collisione.

## Verificalo

Esegui la demo e la suite deterministica:

```bash
cd phases/13-tools-and-protocols/40-linking-loading-and-stripped-binaries
python3 code/main.py
npx tsx code/main.ts
python3 code/tests/test_main.py
```

La verifica deve dimostrare che:

- la sezione dinamica di `tiny-dyn-x86_64` corrisponde a `llvm-objdump -p` tag per tag, e `DT_FLAGS_1` porta `DF_1_PIE`
- i due record `R_X86_64_JUMP_SLOT` corrispondono a `llvm-objdump -R` e nominano `puts` ed `exit`
- PLT0 fa push di GOT+8 e salta attraverso GOT+16, ogni voce legge il proprio slot e fa push del proprio indice, e ogni slot contiene l'indirizzo della propria `pushq`
- le sezioni e i program header del piccolo ELF corrispondono a `llvm-objdump -h -p`
- i record di rilocazione dei due oggetti ELF corrispondono a `llvm-objdump -r`
- il piano di link trova due simboli PLT, quattro chiamate dirette, due rilocazioni relative e le dimensioni della piccola immagine
- la tabella delle sezioni COFF, i 37 record di simbolo con i record ausiliari e le rilocazioni corrispondono a `llvm-objdump -h -t -r`, e `/16` si risolve in `.llvm_addrsig`
- i tre record COFF `REL32` di `ledger` si trovano ai tre offset ELF `PC32`
- gli header PE, `DllCharacteristics` e le data directory corrispondono a `llvm-objdump -p`
- la directory di import, le voci hint/name e la IAT corrispondono a `llvm-objdump` e `pefile`, e la IAT è uguale alla lookup table prima del binding
- la directory di export e la base relocation `DIR64` si decodificano, e il puntatore rilocato nomina la stringa "linked by hand"
- `ff 15` all'RVA `0x100b` si risolve nello slot IAT di `puts`
- i flag Mach-O, i nomi dei 19 load command e le due librerie corrispondono a `otool`
- i sette stub si decodificano negli otto slot di `__got` e la tabella dei simboli indiretti corrisponde a `otool -Iv`
- l'header dei chained fixup corrisponde a `llvm-objdump --macho --chained-fixups`
- il percorso della catena riproduce tutte e dodici le parole grezze di `dyld_info -fixup_chain_details`
- le righe di fixup e la tabella degli import corrispondono a `dyld_info -fixups` e `-imports`
- l'exports trie corrisponde a `dyld_info -exports` per la dylib e per la sua copia strippata
- `nm_lines()` è uguale a `nm -m` per l'eseguibile e per la sua copia strippata
- `strip` ha rimosso `_main`, `_fns` e `_names`, ha conservato nove nomi e uno stab `radr://5614542`, e il programma strippato stampa lo stesso output
- il layout legacy ha `LC_DYLD_INFO_ONLY`, sette lazy pointer e rebase verso `__stub_helper`
- le rilocazioni degli oggetti arm64 corrispondono a `llvm-objdump -r`
- `LC_FUNCTION_STARTS` recupera cinque su cinque a entrambi i livelli ed è uguale a `nm` e a `dyld_info -function_starts`
- la scansione `sub sp` trova cinque su cinque a `-O0` e uno su cinque a `-O2`, e la scansione del frame `stp` non ne trova nessuno
- i target dei `bl` più l'entry `LC_MAIN` recuperano cinque su cinque
- le firme nominano tutte e cinque le funzioni a entrambi i livelli e registrano la collisione di `grade` risolta dal byte 44
- il CRC16 di "123456789" è `0x6e90`, e gli otto byte sotto la coppia di load dalla GOT di `main` sono variabili
- ogni byte non variabile dell'oggetto è uguale al byte linkato
- la demo e i dati della figura riportano gli stessi indirizzi, e il modulo del sito incorpora gli stessi dati in ES5

## Modalità di guasto in produzione

| Guasto | Che cosa riporta lo strumento debole | Che cosa deve dimostrare l'analisi |
|---|---|---|
| Un `bl` o una `call` atterra in uno stub | "chiama una funzione senza nome a 0x694" | i byte dello stub, lo slot che carica e l'import che lo slot collega |
| Una parola della GOT letta dal file | "puntatore corrotto 0x8010000000000007" | il bit 63 è bind, `next` è 2, l'ordinale 7 è `_puts` dalla libreria 2 |
| `PLT32` in un oggetto | "ogni chiamata passa per la PLT" | i simboli definiti sono ridotti a una distanza diretta, solo quelli non definiti ricevono una voce |
| RELRO parziale letto come completo | "la GOT è di sola lettura" | gli slot di `.got.plt` dopo i tre riservati stanno fuori da `PT_GNU_RELRO` senza `-z now` |
| `REL32` COFF confrontato con `PC32` ELF | "la build Windows ha rilocazioni diverse" | stessi offset, il `-4` sta nell'addendo ELF e nel campo COFF |
| IAT letta prima del caricamento | "gli import puntano a stringhe" | la IAT è uguale alla lookup table finché il loader non collega, e le stringhe sono voci hint/name |
| Una dylib strippata | "nessun simbolo, nulla di esportato" | l'exports trie e `LC_FUNCTION_STARTS` elencano ogni funzione |
| `nm` su un eseguibile strippato | "una funzione" | `LC_FUNCTION_STARTS` elenca cinque inizi, lunga nove byte |
| Una scansione dei prologhi a `-O2` | "una funzione" | quattro funzioni foglia non hanno frame, i target delle chiamate e la tabella degli inizi le trovano |
| Due funzioni condividono 36 byte | "grade_label è grade" | il byte di coda al 44 e le lunghezze 60 e 72 risolvono la collisione |
| Uno strumento eseguito sulla build di un'altra macchina | i numeri di questo testo | ricattura ogni listato dalle tue fixture |

## Regola operativa

Segui ogni chiamata esterna dal punto di chiamata fino allo slot che il loader riempie, e decodifica la parola in quello slot come la definisce il formato prima di chiamarla indirizzo. Strippa solo dopo aver registrato ciò di cui il loader ha ancora bisogno. Recupera gli inizi delle funzioni dalle tabelle scritte dal link editor prima di cercare byte, dai un punteggio a ogni cercatore rispetto a un gemello con i simboli e registra ogni collisione di firme con il byte che l'ha risolta.

## Letture consigliate

- [System V gABI, capitolo 5: Program Loading and Dynamic Linking](https://www.sco.com/developers/gabi/latest/ch5.dynamic.html)
- [System V Application Binary Interface, AMD64 Architecture Processor Supplement: sezione 5.2 e Table 4.9](https://gitlab.com/x86-psABIs/x86-64-ABI)
- [Drepper, "How To Write Shared Libraries", versione 4.1.2](https://akkadia.org/drepper/dsohowto.pdf)
- [Drepper, "ELF Symbol Versioning"](https://akkadia.org/drepper/symbol-versioning)
- [Jelinek, "Little hardening DSOs/executables against exploits", mailing list di binutils, 2004-01-06](https://www.sourceware.org/ml/binutils/2004-01/msg00070.html)
- [Taylor, "Linker relro", 2008](https://www.airs.com/blog/archives/189)
- [Commit di binutils bd7ab16b: PLT32 per le chiamate, 2018-02-13](https://gnu.googlesource.com/binutils-gdb/+/bd7ab16b4537788ad53521c45469a1bdae84ad4a) e [LLVM D43383](https://reviews.llvm.org/D43383)
- [GNU Binutils: strip](https://sourceware.org/binutils/docs/binutils/strip.html) e [llvm-objcopy](https://llvm.org/docs/CommandGuide/llvm-objcopy.html)
- [Microsoft, PE Format](https://learn.microsoft.com/en-us/windows/win32/debug/pe-format)
- [Riferimento dell'istruzione CALL, FF /2](https://www.felixcloutier.com/x86/call)
- [Apple, mach-o/loader.h](https://github.com/apple-oss-distributions/xnu/blob/main/EXTERNAL_HEADERS/mach-o/loader.h) e [mach-o/nlist.h](https://github.com/apple-oss-distributions/xnu/blob/main/EXTERNAL_HEADERS/mach-o/nlist.h)
- [Apple dyld, mach-o/fixup-chains.h](https://github.com/apple-oss-distributions/dyld/blob/main/include/mach-o/fixup-chains.h)
- [Apple ld64, stub_arm64.hpp](https://github.com/apple-oss-distributions/ld64/blob/main/src/ld/passes/stubs/stub_arm64.hpp)
- [Note di rilascio di Xcode 13: chained fixup](https://developer.apple.com/documentation/xcode-release-notes/xcode-13-release-notes) e [sessione WWDC22 110362, "Link fast: Improve build and launch times"](https://developer.apple.com/videos/play/wwdc2022/110362/)
- [strip(1)](https://keith.github.io/xcode-man-pages/strip.1.html), [ld(1)](https://keith.github.io/xcode-man-pages/ld.1.html) e [dyld(1)](https://keith.github.io/xcode-man-pages/dyld.1.html)
- [Hex-Rays, IDA F.L.I.R.T. Technology: In-Depth](https://docs.hex-rays.com/core/flirt/concepts/ida-f.l.i.r.t.-technology-in-depth) e [panoramica di Lumina](https://docs.hex-rays.com/add-ons/lumina/overview)
- [Guida di Ghidra Function ID](https://github.com/NationalSecurityAgency/ghidra/blob/master/Ghidra/Features/FunctionID/src/main/help/help/topics/FunctionID/FunctionID.html) e [pattern di inizio funzione AARCH64](https://github.com/NationalSecurityAgency/ghidra/blob/master/Ghidra/Processors/AARCH64/data/patterns/AARCH64_LE_patterns.xml)
- [Vector 35, WARP](https://github.com/Vector35/warp) e [guida WARP di Binary Ninja](https://docs.binary.ninja/guide/warp.html)
- [Manuale di BinDiff](https://www.zynamics.com/bindiff/manual/) e [sorgente di BinDiff](https://github.com/google/bindiff)
- [Diaphora](https://github.com/joxeankoret/diaphora)
- [rizin pat.c, il parser .pat](https://github.com/rizinorg/rizin/blob/dev/librz/sign/pat.c), [radare2 flirt.c](https://github.com/radareorg/radare2/blob/master/libr/anal/flirt.c) e [libro di radare2: Zignatures](https://book.rada.re/signatures/zignatures.html)
- [Andriesse et al., "An In-Depth Analysis of Disassembly on Full-Scale x86/x64 Binaries" (USENIX Security 2016)](https://www.usenix.org/conference/usenixsecurity16/technical-sessions/presentation/andriesse) e [Andriesse, Slowinska, Bos, "Compiler-Agnostic Function Detection in Binaries" (EuroS&P 2017)](https://danielandriesse.com/papers/eurosp-2017.pdf)
- [Bao et al., ByteWeight (USENIX Security 2014)](https://www.usenix.org/conference/usenixsecurity14/technical-sessions/presentation/bao) e [Shin, Song, Moazzezi, "Recognizing Functions in Binaries with Neural Networks" (USENIX Security 2015)](https://www.usenix.org/conference/usenixsecurity15/technical-sessions/presentation/shin)
- [Changelog di LIEF](https://lief.re/doc/latest/changelog.html), [pyelftools](https://github.com/eliben/pyelftools) e [pefile](https://github.com/erocarrera/pefile)
