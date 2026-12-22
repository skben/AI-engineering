# Anatomia di un programma: un lettore ELF da zero

> Un programma compilato è un insieme di tabelle che puntano l'una all'altra. Un lettore scritto da te produce un output che puoi controllare byte per byte.

**Type:** Build
**Languages:** Python (stdlib), TypeScript, C (fixture only)
**Prerequisites:** Phase 0 · 01 (Dev Environment) with clang installed, Python 3.10 or later, hexadecimal arithmetic
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Enunciare la regola di autorizzazione per ogni target di questo percorso e i quattro limiti del 17 U.S.C. 1201(f).
- Leggere l'header ELF, la tabella degli header di sezione e entrambe le tabelle di stringhe con `struct.unpack`.
- Decodificare le voci di `.symtab` e i record `.rela` con i nomi definiti dalla gABI e dalla psABI x86-64.
- Restituire i byte esatti di una funzione con nome e associare ogni offset del file alla struttura che lo possiede.
- Leggere i program header e convertire un indirizzo virtuale in un offset del file tramite `PT_LOAD`.
- Leggere i load command di un oggetto Mach-O e indicare l'idea ELF a cui corrisponde ciascuno.

## Prima di iniziare: autorizzazione e legge

Ogni target delle lezioni dalla 32 alla 36 è un programma che hai scritto e compilato tu. Il sorgente è `code/fixtures/ledger.c`, quattro brevi funzioni C. Possiedi il sorgente, il comando di compilazione e i file oggetto che ha prodotto. Non c'è nessuna licenza da leggere, nessuna protezione da superare e nessuna terza parte di cui apri il codice. Il percorso non tratta mai protezioni software, controlli di licenza o programmi che non possiedi.

La regola esiste perché la legge tratta il disassemblaggio come una copia. In *Sega Enterprises Ltd. v. Accolade, Inc.*, 977 F.2d 1510 (9th Cir. 1992), la corte ha stabilito che le copie intermedie fatte durante il disassemblaggio sono copie ai sensi del Copyright Act. Ha poi stabilito che "where disassembly is the only way to gain access to the ideas and functional elements embodied in a copyrighted computer program and where there is a legitimate reason for seeking such access, disassembly is a fair use of the copyrighted work, as a matter of law." 

Il secondo caso è *Sony Computer Entertainment, Inc. v. Connectix Corp.*, 203 F.3d 596 (9th Cir. 2000). Connectix ha copiato il BIOS della PlayStation mentre costruiva un emulatore, e la corte ha considerato quelle copie fair use. Entrambi i casi hanno protetto lo studio. Nessuno dei due ha protetto codice copiato nel prodotto finale.

Due norme fissano i limiti. Il 17 U.S.C. 1201(f) consente a chi "has lawfully obtained the right to use a copy of a computer program" di aggirare un controllo di accesso "for the sole purpose of identifying and analyzing those elements of the program that are necessary to achieve interoperability of an independently created computer program with other programs". Quattro limiti si sommano: una copia lecita, lo scopo di interoperabilità, elementi che non erano già "readily available" e un'analisi che per il resto non viola il diritto d'autore. La sezione 1201(f) è un'eccezione solo alla regola contro l'elusione. La questione della copia resta affidata al fair use.

Nell'Unione europea, l'articolo 5(3) della Direttiva 2009/24/CE riguarda lo studio. Chi ha il diritto di usare una copia può "observe, study or test the functioning of the program in order to determine the ideas and principles which underlie any element of the program". Il diritto si applica durante il caricamento, la visualizzazione, l'esecuzione, la trasmissione o la memorizzazione del programma.

L'articolo 6 consente la decompilazione senza l'autorizzazione del titolare dei diritti quando è "indispensable to obtain the information necessary to achieve the interoperability of an independently created computer program". Le condizioni corrispondono a quelle del 1201(f). Gli atti li compie un licenziatario, le informazioni non erano già facilmente disponibili e gli atti restano limitati alle parti necessarie. L'articolo 6(2) vieta di usare il risultato per qualsiasi altro scopo o per un programma sostanzialmente simile nella sua espressione. L'articolo 8 rende nulle le clausole contrattuali contrarie all'articolo 6 o all'articolo 5(3).

| Fonte | Cosa consente | Condizioni |
|---|---|---|
| 17 U.S.C. 1201(f) | Aggirare un controllo di accesso per analizzare un programma | Copia lecita, scopo di interoperabilità, informazioni non facilmente disponibili, nessuna violazione |
| Direttiva 2009/24/CE art. 5(3) | Osservare, studiare e testare un programma in esecuzione | Il diritto di usare la copia, atti nell'ambito del normale caricamento ed esecuzione |
| Direttiva 2009/24/CE art. 6 | Decompilazione | Licenziatario, scopo di interoperabilità, informazioni non facilmente disponibili, limitata alle parti necessarie |
| *Sega v. Accolade* | Disassemblaggio come fair use | L'unico modo per raggiungere le idee e gli elementi funzionali, un motivo legittimo |
| *Sony v. Connectix* | Copie intermedie durante il reverse engineering | Un prodotto finale che non viola il diritto d'autore |

Queste note vengono dalle norme e dalle sentenze, e non sono una consulenza legale. Quando un target futuro non è tuo, ottieni un'autorizzazione scritta prima di aprire il file e conserva l'autorizzazione insieme alle tue prove. La sezione 2.1 del manuale Reverse Engineering 101 riporta le citazioni complete e i casi della CGUE.

## Il problema

Hai compilato `ledger.c` e hai eseguito `llvm-objdump -t` sull'oggetto. L'output elenca `percent_change` con valore `0000000000000000` e dimensione `0000000000000010`. Quali 16 byte del file da 1.768 byte sono quella funzione? L'elenco mostra anche `R_X86_64_PC32 .rodata+0x10` all'offset `0x36`, e i quattro byte in quel punto del file sono zero. Cosa diventeranno, e perché l'addend è `0x10` quando la tabella inizia a `0x14`?

rea risponde alle domande sul layout con `inspect_binary_layout`, e quello strumento esiste solo su Linux x64 con pwntools 4.15.0 dietro `REA_PWNTOOLS_PYTHON`. Su questo Mac non c'è. `address_to_file_offset` richiede una sessione Ghidra e una copia completa dei byte originali del file con uno SHA-256 corrispondente. `inspect_artifact` elenca il contenuto di un contenitore per percorso e hash del contenuto. Non apre mai le tabelle dentro un file oggetto. Quindi il lettore lo scrivi tu, in circa 950 righe di Python con `struct.unpack` e nessuna dipendenza. I test confrontano ogni tabella con il testo di `llvm-objdump` catturato una volta sola nelle fixture.

```figure
elf-byte-map
```

## Il file è fatto di tabelle che puntano a tabelle

La System V gABI, capitolo 4, Figura 4-1, disegna due viste dello stesso file. La vista di linking ha un header ELF, una tabella dei program header opzionale, le sezioni e una tabella degli header di sezione obbligatoria. La vista di esecuzione ha un header ELF, una tabella dei program header obbligatoria, i segmenti e una tabella degli header di sezione opzionale. La gABI aggiunge una frase che governa tutto il lettore: "Only the ELF header has a fixed position in the file". Ogni altra struttura si trova tramite un offset memorizzato in un'altra struttura.

La gABI fissa anche i tipi scalari e dice che "ELF uses no bit-fields". `Elf64_Addr` e `Elf64_Off` sono di 8 byte, `Elf64_Half` di 2, `Elf64_Word` di 4 e `Elf64_Xword` di 8. La psABI x86-64, sezione 4.1.1, richiede `ELFCLASS64`, `ELFDATA2LSB`, `e_machine` `EM_X86_64` (62) ed `e_flags` 0. Little-endian con larghezze fisse significa che `struct.unpack` con il prefisso `<` legge ogni record in una sola chiamata.

I primi 64 byte di `ledger-x86_64-O1.o`:

```text
00000000: 7f45 4c46 0201 0100 0000 0000 0000 0000  .ELF............
00000010: 0100 3e00 0100 0000 0000 0000 0000 0000  ..>.............
00000020: 0000 0000 0000 0000 2804 0000 0000 0000  ........(.......
00000030: 0000 0000 4000 0000 0000 4000 0b00 0100  ....@.....@.....
```

Leggili confrontandoli con la pagina "ELF Header" della gABI. `e_ident` sono i 16 byte `7f 45 4c 46` (il magic), classe 2 (64 bit), data 1 (little-endian), versione 1, OS ABI 0 (System V) e padding.

Poi `e_type` `0x0001` è `ET_REL`, un oggetto rilocabile. `e_machine` `0x003e` è 62, `EM_X86_64`. `e_entry` è zero perché un oggetto non ha un entry point. `e_phoff` è zero perché un oggetto non ha program header. `e_shoff` è `0x428`, l'offset nel file della tabella degli header di sezione. L'ultima riga contiene `e_ehsize` `0x40`, `e_phentsize` 0, `e_phnum` 0, `e_shentsize` `0x40`, `e_shnum` `0x0b` (11 header) ed `e_shstrndx` `0x0001`.

Il lettore trasforma quella riga in una sola chiamata:

```python
fields = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
```

La stringa di formato è la figura della gABI letta da sinistra a destra: due halfword, una word, tre valori da 8 byte, una word e sei halfword. Il lettore rifiuta un file il cui magic, la cui classe o il cui ordine dei byte sono diversi, e rifiuta valori di `e_shentsize` o `e_phentsize` diversi da 64 e 56. Una larghezza sbagliata renderebbe sbagliato ogni offset successivo, quindi il controllo sta in cima.

## Header di sezione e due tabelle di stringhe

Ogni header di sezione è un `Elf64_Shdr` di 64 byte (gABI Figura 4-8): `sh_name`, `sh_type`, `sh_flags`, `sh_addr`, `sh_offset`, `sh_size`, `sh_link`, `sh_info`, `sh_addralign` e `sh_entsize`. La stringa di formato è `<IIQQQQIIQQ`. `sh_name` è un offset nella sezione il cui indice è `e_shstrndx`, e il nome termina al primo byte zero. In questo oggetto `e_shstrndx` è 1, e clang ha chiamato quella sezione `.strtab`, quindi un'unica tabella serve sia i nomi delle sezioni sia i nomi dei simboli.

Il lettore stampa gli 11 header dell'oggetto -O1:

```text
Idx Name             Type         Flags   Offset     Size       Addr Link Info Align
  0                  NULL                    0x0      0x0        0x0    0    0     0
  1 .strtab          STRTAB                0x368     0xbe        0x0    0    0     1
  2 .text            PROGBITS     AX        0x40     0x9f        0x0    0    0    16
  3 .rela.text       RELA         I        0x2a8     0x48        0x0   10    2     8
  4 .rodata          PROGBITS     A         0xe0     0x50        0x0    0    0     8
  5 .rela.rodata     RELA         I        0x2f0     0x78        0x0   10    4     8
  6 .rodata.str1.1   PROGBITS     AMS      0x130      0xa        0x0    0    0     1
  7 .comment         PROGBITS     MS       0x13a     0x2f        0x0    0    0     1
  8 .note.GNU-stack  PROGBITS              0x169      0x0        0x0    0    0     1
  9 .llvm_addrsig    LLVM_ADDRSIG E        0x368      0x0        0x0   10    0     1
 10 .symtab          SYMTAB                0x170    0x138        0x0    1    9     8
```

L'indice 0 è l'header nullo riservato. `.text` contiene 159 byte di codice all'offset `0x40` del file, subito dopo l'header, con i flag `A` (allocata in memoria) e `X` (eseguibile). `.rodata` contiene 80 byte di dati di sola lettura. `.rodata.str1.1` contiene le cinque stringhe di etichetta `F\0D\0C\0B\0A\0`, 10 byte, con i flag `M` (unibile, mergeable) e `S` (stringhe).

`.comment` contiene il timbro del compilatore da 47 byte `\0Apple clang version 17.0.0 (clang-1700.6.3.2)\0`. `.llvm_addrsig` ha tipo `0x6fff4c03`, dentro l'intervallo specifico del sistema operativo da `SHT_LOOS` a `SHT_HIOS` che la gABI riserva, e il file `ELF.h` di LLVM gli dà un nome. Il suo flag `E` è `SHF_EXCLUDE`, quindi un linker la scarta.

Le colonne `sh_link` e `sh_info` sono i puntatori tra le tabelle. `.rela.text` ha `sh_info` 2 e `sh_link` 10: modifica la sezione 2 e prende i simboli dalla sezione 10. `.symtab` ha `sh_link` 1, la tabella di stringhe per i nomi dei simboli, e `sh_info` 9, l'indice del primo simbolo non locale. `sh_addr` è zero in ogni riga perché un oggetto non ha ancora indirizzi. Li assegna il linker.

Due regole della gABI permettono al lettore di disegnare una mappa completa del file. Le sezioni "are contiguous and do not overlap", e un file "may contain inactive space". Il lettore ordina ogni struttura per offset e riempie i buchi:

```text
     0x0 +64    header   ELF header
    0x40 +159   section  .text
    0xdf +1     gap      inactive space
    0xe0 +80    section  .rodata
   0x130 +10    section  .rodata.str1.1
   0x13a +47    section  .comment
   0x169 +7     gap      inactive space
   0x170 +312   section  .symtab
   0x2a8 +72    section  .rela.text
   0x2f0 +120   section  .rela.rodata
   0x368 +190   section  .strtab
   0x426 +2     gap      inactive space
   0x428 +704   table    section header table
```

I tre buchi sommano 10 byte, e ognuno è dovuto all'allineamento. `.rodata` ha `sh_addralign` 8, quindi inizia a `0xe0` invece che a `0xdf`. `.symtab` ha allineamento 8, quindi sette byte restano inutilizzati dopo `.comment`. La tabella degli header di sezione stessa è allineata a 8.

Le sezioni di tipo `SHT_NOBITS` non occupano alcun byte nel file, quindi la mappa le salta. In questo oggetto nessuna sezione ha quel tipo. Una `.bss` in un programma linkato sì, e un lettore che lì si fida di `sh_size` legge oltre la fine del file.

## Simboli: binding, tipo, sezione, valore, dimensione

Un `Elf64_Sym` è di 24 byte (gABI Figura 4-18): `st_name`, `st_info`, `st_other`, `st_shndx`, `st_value`, `st_size`, formato `<IBBHQQ`. `st_info` impacchetta due campi: il binding nei quattro bit alti e il tipo nei quattro bassi. La gABI chiama i binding `STB_LOCAL` 0, `STB_GLOBAL` 1, `STB_WEAK` 2, e i tipi `STT_NOTYPE` 0, `STT_OBJECT` 1, `STT_FUNC` 2, `STT_SECTION` 3, `STT_FILE` 4. I due bit bassi di `st_other` contengono la visibilità, qui sempre `STV_DEFAULT` 0.

```text
Idx            Value   Size Bind   Type    Section          Name
  0              0x0      0 LOCAL  NOTYPE  *UND*
  1              0x0      0 LOCAL  FILE    *ABS*            ledger.c
  2              0x0     20 LOCAL  OBJECT  .rodata          labels.rel
  3              0x0      0 LOCAL  SECTION .rodata          .rodata
  4              0x2      2 LOCAL  OBJECT  .rodata.str1.1   .L.str.1
  5              0x4      2 LOCAL  OBJECT  .rodata.str1.1   .L.str.2
  6              0x6      2 LOCAL  OBJECT  .rodata.str1.1   .L.str.3
  7              0x8      2 LOCAL  OBJECT  .rodata.str1.1   .L.str.4
  8              0x0      0 LOCAL  SECTION .rodata.str1.1   .rodata.str1.1
  9              0x0     16 GLOBAL FUNC    .text            percent_change
 10             0x10     46 GLOBAL FUNC    .text            grade
 11             0x40     31 GLOBAL FUNC    .text            total
 12             0x60     63 GLOBAL FUNC    .text            grade_label
```

L'indice 0 è il simbolo indefinito riservato. `st_shndx` indica la sezione che definisce il simbolo, con tre valori riservati: `SHN_UNDEF` 0, `SHN_ABS` `0xfff1` per il nome del file e `SHN_COMMON` `0xfff2`. I simboli di sezione hanno un nome vuoto, quindi `llvm-objdump` stampa per loro il nome della sezione stessa, e il lettore fa lo stesso. La regola della gABI per cui "all symbols with STB_LOCAL binding precede the weak and global symbols" si vede nelle prime nove righe, ed è per questo che `.symtab` ha registrato 9 in `sh_info`.

In un oggetto rilocabile `st_value` è un offset dentro la sezione del simbolo, perché `sh_addr` è zero. L'offset nel file di una funzione è quindi `sh_offset + st_value - sh_addr`, e la sua lunghezza è `st_size`:

```python
section = elf.sections[symbol.st_shndx]
file_offset = section.sh_offset + (symbol.st_value - section.sh_addr)
code = elf.data[file_offset : file_offset + symbol.st_size]
```

Per `percent_change` questo dà `0x40 + 0`, e i 16 byte sono `85 ff 74 09 29 fe 6b c6 64 99 f7 ff c3 31 c0 c3`. Le dimensioni contano quanto gli inizi. `grade` finisce all'offset `0x3e` di `.text`. I due byte `66 90` che seguono sono un `nop` aggiunto dal compilatore perché `total` inizi a `0x40`, un confine di 16 byte. Quei due byte non appartengono a nessun simbolo. La lezione 33 usa `st_size` come condizione di arresto per un disassembler, e la lezione 36 li maschera prima di confrontare una ricompilazione.

## Rilocazioni: cosa significano i byte a zero

Un `Elf64_Rela` è di 24 byte (gABI Figura 4-23): `r_offset`, `r_info` e un `r_addend` con segno, formato `<QQq`. La gABI divide `r_info` con due macro: `ELF64_R_SYM(i)` è `i >> 32` e `ELF64_R_TYPE(i)` è `i & 0xffffffff`. In un file rilocabile `r_offset` è un offset dentro la sezione indicata dallo `sh_info` della tabella. I nomi dei tipi e le formule vengono dalla psABI x86-64, Tabella 4.9. Lì `S` è il valore del simbolo, `A` l'addend, `P` il punto da modificare e `L` la voce della PLT. `R_X86_64_64` è `S + A`, `R_X86_64_PC32` è `S + A - P` e `R_X86_64_PLT32` è `L + A - P`.

L'oggetto -O1 ha otto record:

```text
  .rela.text       0x36 R_X86_64_PC32          .rodata+0x10
  .rela.text       0x84 R_X86_64_PC32          .rodata+0x24
  .rela.text       0x93 R_X86_64_PC32          .rodata-0x4
  .rela.rodata      0x0 R_X86_64_PC32          .rodata.str1.1
  .rela.rodata      0x4 R_X86_64_PC32          .L.str.1+0x4
  .rela.rodata      0x8 R_X86_64_PC32          .L.str.2+0x8
  .rela.rodata      0xc R_X86_64_PC32          .L.str.3+0xc
  .rela.rodata     0x10 R_X86_64_PC32          .L.str.4+0x10
```

Smonta il primo. L'offset `0x36` cade dentro `grade`, che va da `0x10` a `0x3e`. L'istruzione a `0x33` è `48 8d 0d 00 00 00 00`, una `lea` di un indirizzo relativo a RIP, e il suo spiazzamento di quattro byte sta a `0x36`. Il processore somma lo spiazzamento all'indirizzo dell'istruzione successiva, `0x3a`.

Il compilatore vuole che il risultato sia `.rodata + 0x14`, dove inizia una tabella di cinque valori a 32 bit `1, 2, 3, 4, 4`. Quindi il valore memorizzato deve essere `(.rodata + 0x14) - 0x3a`. La formula `S + A - P` con `P = 0x36` dà `.rodata + A - 0x36`. Uguagliando le due espressioni si ottiene `A = 0x14 - 4 = 0x10`. L'addend contiene l'offset di destinazione meno i quattro byte tra lo spiazzamento e la fine dell'istruzione.

Quella tabella è il modo in cui clang ha compilato lo `switch` di `grade` a -O1. Il codice calcola `score / 10` con una moltiplicazione per `0x66666667` e due shift, sottrae 6, confronta con 4 e indicizza la tabella. L'oggetto ELF -O1 non conserva alcun simbolo per la tabella. Il riferimento è il simbolo di sezione `.rodata` più un addend, e solo la build arm64 dello stesso sorgente la chiama `l_switch.table.grade`. Il secondo record, a `0x84` in `grade_label`, punta a una seconda tabella di valori da 8 byte a `.rodata + 0x28`. Il terzo, a `0x93`, punta a `.rodata + 0x0`, l'inizio di `labels.rel`.

I cinque record di `.rela.rodata` riempiono `labels.rel`. Ogni voce sta all'offset `4i` e riceve l'addend `4i`, quindi `S + A - P` si riduce all'indirizzo della stringa meno la base della tabella. `grade_label` legge una voce con `movslq`, ci risomma la base della tabella e ottiene il puntatore. Il primo record indica il simbolo di sezione `.rodata.str1.1` con addend 0 perché la stringa `F` è il primo byte di quella sezione. Gli altri indicano da `.L.str.1` a `.L.str.4`, le etichette locali del compilatore per `D`, `C`, `B` e `A`.

Lo stesso sorgente si compila in tre tabelle diverse a tre livelli di ottimizzazione. Il lettore mostra la differenza senza un disassembler:

| Build | Dove vive `labels` | Come seleziona `grade` | Come `grade_label` raggiunge `grade` |
|---|---|---|---|
| -O0 | `.data`, cinque puntatori da 8 byte, cinque record `R_X86_64_64` | Una jump table in `.rodata`: cinque record `R_X86_64_PC32` che puntano dentro `.text` | Una chiamata con `R_X86_64_PLT32 grade-0x4` |
| -O1 | `.rodata` come `labels.rel`, cinque voci relative a 32 bit | Una tabella di valori a `.rodata+0x14`, un `R_X86_64_PC32` | Inline, nessuna chiamata |
| -O2 | Come -O1 | Come -O1 | Inline, `total` cresce a 140 byte |

A -O0 lo `switch` è una vera jump table le cui cinque voci puntano di nuovo dentro `.text` a `+0x91`, `+0x8c`, `+0x87`, `+0x82` e `+0x86`. La chiamata a `grade` porta lo stesso addend `-0x4` per lo stesso motivo della `lea`. A -O1 l'ottimizzatore ha visto che ogni case restituisce una costante e ha sostituito i salti con una tabella di risultati. La lezione 33 decodifica entrambe le forme.

## Program header: la vista del loader

Un oggetto rilocabile non ha program header, quindi `e_phnum` è 0. Un eseguibile o un oggetto condiviso li ha, e il loader non legge nient'altro. Un `Elf64_Phdr` è di 56 byte (gABI Figura 5-1): `p_type`, `p_flags`, `p_offset`, `p_vaddr`, `p_paddr`, `p_filesz`, `p_memsz`, `p_align`, formato `<IIQQQQQQ`. La gABI fissa tre regole per le voci `PT_LOAD`. Compaiono in ordine crescente di `p_vaddr`, e un `p_memsz` maggiore di `p_filesz` significa riempimento con zeri. `p_vaddr` è congruente a `p_offset` modulo `p_align`.

Ogni target di questo percorso è un programma che hai costruito tu, e nessun linker su questo Mac produce un eseguibile Linux da `ledger.o`. Quindi la fixture `tiny-x86_64` viene da `code/fixtures/build_tiny_elf.py`, che scrive 736 byte con `struct.pack`. Il file contiene un header ELF, due program header, un `_start` di 36 byte, una `.rodata` di 3 byte, una tabella dei simboli e sei header di sezione. `_start` scrive `ok\n` sul file descriptor 1 ed esce con stato 42. Su Linux x86-64 funziona. Qui è una fixture per il percorso dei program header.

```text
Program headers:
  PT_LOAD          r-x offset=0x0 vaddr=0x400000 filesz=0x2e0 memsz=0x2e0 align=0x1000
  PT_GNU_STACK     rw- offset=0x0 vaddr=0x0 filesz=0x0 memsz=0x0 align=0x10

entry 0x4000b0 is file offset 0xb0 through PT_LOAD
```

L'unico `PT_LOAD` mappa l'intero file da 736 byte a `0x400000`. Il lettore converte un indirizzo in un offset del file trovando il `PT_LOAD` che lo contiene e calcolando `p_offset + (address - p_vaddr)`. Per l'entry point questo dà `0 + (0x4000b0 - 0x400000) = 0xb0`, l'inizio di `.text`.

È questo il calcolo dietro `address_to_file_offset` di rea. Per un target Ghidra, quello strumento restituisce `{address, file_offset}`. Il provider Hopper restituisce anche `provider_file_offset` e `image_base_file_offset`. Lo strumento richiede una copia originale completa del file, e lo SHA-256 di quella copia deve corrispondere al target. La documentazione di `inspect_binary_layout` di rea aggiunge una riga da tenere a mente: "A linked address is not a runtime address". Un eseguibile indipendente dalla posizione viene caricato a una base scelta dal kernel, e l'offset nel file è l'unica coordinata stabile.

I program header spiegano anche perché un eseguibile strippato continua a funzionare. Un linker può rimuovere del tutto la tabella degli header di sezione, ed `e_shoff` diventa zero. Uno strumento che percorre le sezioni allora non vede niente. Il loader non le ha mai guardate.

## Le stesse idee in Mach-O

Apple non pubblica una specifica in prosa per Mach-O. La specifica sono gli header nel sorgente di XNU: `EXTERNAL_HEADERS/mach-o/loader.h`, `nlist.h` e `reloc.h`. La fixture `ledger-arm64-O1.o` è lo stesso `ledger.c` compilato con `clang -target arm64-apple-macos -O1 -fno-asynchronous-unwind-tables -c`.

Un `mach_header_64` è di 32 byte: `magic`, `cputype`, `cpusubtype`, `filetype`, `ncmds`, `sizeofcmds`, `flags`, `reserved`. Il magic è `0xfeedfacf`, `MH_MAGIC_64`. `cputype` è `0x0100000c`, `CPU_TYPE_ARM64`. `filetype` è 1, `MH_OBJECT`. `ncmds` è 5 e `sizeofcmds` è 616: i load command occupano i 616 byte dopo l'header, e ognuno inizia con `{cmd, cmdsize}`. Il flag `0x2000` è `MH_SUBSECTIONS_VIA_SYMBOLS`.

```text
Load commands:
  0 LC_SEGMENT_64                cmdsize=472 at 0x20
  1 LC_BUILD_VERSION             cmdsize=24 at 0x1f8
  2 LC_LINKER_OPTIMIZATION_HINT  cmdsize=16 at 0x210
  3 LC_SYMTAB                    cmdsize=24 at 0x220
  4 LC_DYSYMTAB                  cmdsize=80 at 0x238
```

`LC_SEGMENT_64` (0x19) è la risposta di Mach-O a entrambe le tabelle ELF. Il suo `segment_command_64` ha `segname`, `vmaddr`, `vmsize`, `fileoff`, `filesize`, `maxprot`, `initprot`, `nsects` e `flags`. Poi, nello stesso comando, seguono `nsects` record di tipo `section_64`, da 80 byte ciascuno. Il commento di `loader.h` su `MH_OBJECT` dice che le sezioni stanno "in one unnamed segment with no segment padding". La fixture lo mostra: un segmento con nome vuoto, `fileoff` 648, `filesize` 456 e cinque sezioni.

```text
  Idx Section                    Addr   Size Offset Reloff Nreloc Type
    1 __TEXT,__text               0x0   0xd0    648   1104      6 S_REGULAR
    2 __DATA,__const             0xd0   0x28    856   1152      5 S_REGULAR
    3 __TEXT,__cstring           0xf8    0xa    896      0      0 S_CSTRING_LITERALS
    4 __TEXT,__const            0x108   0x40    912      0      0 S_REGULAR
    5 __LD,__compact_unwind     0x148   0x80    976   1192      4 S_REGULAR
```

Ogni sezione indica il proprio segmento padre in `segname`, quindi due sezioni chiamate `__const` sono distinte perché una è `__DATA,__const` e l'altra `__TEXT,__const`. Le rilocazioni sono per sezione, tramite `reloff` e `nreloc`, mentre ELF ha una sezione `.rela.X` separata per ogni destinazione.

Ogni `relocation_info` è di 8 byte. Prima viene un `r_address` con segno. Segue un campo a 32 bit, impacchettato come `r_symbolnum` (24 bit), `r_pcrel` (1), `r_length` (2), `r_extern` (1) e `r_type` (4). I sei record di `__text` sono tre coppie di `ARM64_RELOC_PAGE21` e `ARM64_RELOC_PAGEOFF12`, una coppia per ogni riferimento a una tabella. Una `adrp` più una `add` arm64 fanno quello che fa una sola `lea` x86-64, quindi ogni riferimento richiede due record. I cinque record di `__DATA,__const` sono `ARM64_RELOC_UNSIGNED` con `r_length` 3, quindi ognuno modifica un puntatore assoluto da 8 byte.

A -O1 la build arm64 ha mantenuto `labels` come semplici puntatori, mentre la build x86-64 ne ha fatto una tabella relativa.

`LC_SYMTAB` (0x2) contiene `symoff` 1240, `nsyms` 17, `stroff` 1512, `strsize` 176, e 1512 più 176 fa 1688, la dimensione del file. Ogni `nlist_64` è di 16 byte: `n_strx`, `n_type`, `n_sect`, `n_desc`, `n_value`. `n_type` è un campo di bit. `N_TYPE` (maschera `0x0e`) uguale a `N_SECT` (`0xe`) significa definito nella sezione il cui ordinale a base 1 è `n_sect`. `N_EXT` (`0x01`) marca un simbolo esterno.

`nlist_64` non ha un campo dimensione. Per ottenere i 24 byte di `_percent_change` il lettore prende l'indirizzo del simbolo successivo nella stessa sezione, `_grade` a `0x18`. Qui i simboli C hanno un `_` iniziale, quindi la funzione è `_percent_change`.

`LC_DYSYMTAB` (0xb) registra la stessa regola dei locali prima degli altri che in ELF sta in `sh_info`: `ilocalsym` 0, `nlocalsym` 13, `iextdefsym` 13, `nextdefsym` 4. `LC_BUILD_VERSION` (0x32) registra `platform` 1 (macOS), `minos` 26.0 e `sdk` 26.2 come interi impacchettati `XXXX.YY.ZZ`. Quel comando è il motivo per cui la fixture arm64 è committata come byte. Una build su un Mac con un altro SDK produce un file diverso.

`compare_formats` del lettore mette i due file uno accanto all'altro:

| Idea | ELF, `ledger-x86_64-O1.o` | Mach-O, `ledger-arm64-O1.o` |
|---|---|---|
| Identità del file | `e_ident` `7f 45 4c 46`, classe 64, data LSB | `magic` `0xfeedfacf` |
| Macchina | `e_machine` 62, `EM_X86_64` | `cputype` `0x100000c`, `CPU_TYPE_ARM64` |
| Tipo di file | `e_type` 1, `ET_REL` | `filetype` 1, `MH_OBJECT` |
| Dove sono le tabelle | `e_shoff` `0x428`, 11 header di sezione | 5 load command, 616 byte dopo l'header |
| Il codice | `.text` a `0x40`, dimensione `0x9f`, flag `AX` | `__TEXT,__text` a 648, dimensione `0xd0`, nel segmento senza nome |
| Nomi dei simboli | `.symtab` (sezione 10), nomi in `.strtab` tramite `sh_link` 1 | `LC_SYMTAB` `symoff` 1240, `nsyms` 17, nomi a `stroff` 1512 |
| Dimensione dei simboli | `st_size`: `percent_change` è di 16 byte | Nessun campo: simbolo successivo meno questo, 24 byte |
| Rilocazioni | `.rela.text`, 3 record, `R_X86_64_PC32` | `__text` `reloff` 1104, 6 record, `PAGE21` e `PAGEOFF12` |
| Byte della funzione | `percent_change`: 16 byte a `0x40` | `_percent_change`: 24 byte a `0x288` |

rea legge Mach-O tramite `inspect_macho`, che esegue `otool -h -l`, `nm -gjU`, `dyld_info -imports -exports` e `dwarfdump --uuid` attraverso `xcrun`. Al tuo lettore non serve nessuno di questi, e legge gli stessi `symoff` e `stroff` che stampa `otool -l`. Lo strumento `open_binary` di rea riconosce ELF, MZ, PE e Mach-O thin o universal dai magic byte. Legge anche da sé `e_machine` all'offset 18. Sono i primi 20 byte di quello che hai costruito qui. Per un file senza header, fornisci `format: raw-binary`, l'architettura e l'indirizzo di entry. Il provider Ghidra rifiuta un binario universal e chiede una slice estratta (thinned). Il tuo lettore fa lo stesso quando vede `0xcafebabe`.

## Costruiscilo

Esegui il lettore basato sulla libreria standard:

```bash
cd phases/13-tools-and-protocols/32-program-anatomy-elf-from-scratch
python3 code/main.py
npx tsx code/main.ts
```

La demo legge `ledger-x86_64-O1.o` e ne stampa l'header, le sezioni, i simboli, le rilocazioni e la mappa degli offset del file. Poi stampa le stringhe di byte delle quattro funzioni, legge `ledger-arm64-O1.o` e stampa la tabella di confronto. Termina con i program header di `tiny-x86_64`. Righe attese:

```text
percent_change: 16 bytes at file offset 0x40: 85 ff 74 09 29 fe 6b c6 64 99 f7 ff c3 31 c0 c3
grade: 46 bytes at file offset 0x50: 48 63 c7 48 69 c0 67 66 66 66 ...
entry 0x4000b0 is file offset 0xb0 through PT_LOAD
```

Passa un percorso per leggere un solo file: `python3 code/main.py code/fixtures/ledger-x86_64-O0.o`. Il lettore sceglie ELF o Mach-O dai primi quattro byte.

Leggi `code/main.py` in questo ordine:

1. `ElfFile._read_header()` controlla magic, classe, ordine dei byte e dimensioni delle voci, poi spacchetta l'header.
2. `ElfFile._read_sections()` e `read_cstring()` leggono la tabella degli header di sezione e risolvono i nomi tramite `e_shstrndx`.
3. `ElfFile._read_symbols()` divide `st_info`, risolve i nomi tramite `sh_link` e mantiene leggibili gli indici di sezione riservati.
4. `ElfFile._read_relocations()` percorre ogni sezione `SHT_RELA`, divide `r_info` e dà un nome ai tipi secondo la Tabella 4.9.
5. `ElfFile.function_span()` e `function_bytes()` trasformano un simbolo in un intervallo del file e nei byte che contiene.
6. `ElfFile.file_offset_map()` ordina ogni struttura per offset e riempie lo spazio inattivo.
7. `ElfFile._read_program_headers()` e `address_to_file_offset()` gestiscono gli eseguibili.
8. `MachOFile` legge l'header, i load command, `LC_SEGMENT_64` con le sue sezioni, `LC_SYMTAB`, `LC_BUILD_VERSION` e le rilocazioni per sezione.
9. `compare_formats()` nomina la stessa idea in entrambi i file con i valori letti da ciascuno.

## Usalo

Importa il lettore nelle lezioni successive con `from main import ElfFile`, dopo aver aggiunto a `sys.path` la directory `code` di questa lezione. La lezione 33 gli chiede `function_bytes` e `relocations_for(".text")`. La lezione 35 registra il suo output come prova osservata. La lezione 36 gli chiede gli offset delle rilocazioni da mascherare prima di un confronto byte per byte.

Compila il tuo codice C in un oggetto con lo stesso comando `clang -target x86_64-unknown-linux-gnu -c` ed esegui il lettore su di esso. Aggiungi un nome di rilocazione solo quando la Tabella 4.9 della psABI x86-64 lo elenca. Aggiungi un tipo di sezione solo quando la gABI o la toolchain che lo produce lo documenta. Quando il lettore incontra un valore per cui non ha un nome, stampa il numero in esadecimale invece di tirare a indovinare.

## Laboratorio interattivo

### Lab A: l'header a mano

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/32-program-anatomy-elf-from-scratch/code
python3 -q
```

Esegui:

```python
import struct
from main import ElfFile, FIXTURES
data = (FIXTURES / "ledger-x86_64-O1.o").read_bytes()
data[:4], data[4], data[5]
struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
elf = ElfFile(data)
elf.header.e_shoff, elf.header.e_shnum, elf.sections[elf.header.e_shstrndx].name
```

La tupla mostra `e_type` 1, `e_machine` 62 ed `e_shoff` 1064, cioè `0x428`. L'ultima riga mostra che la sezione 1, `.strtab`, contiene i nomi delle sezioni.

### Lab B: la tabella di valori dietro lo switch

```python
rodata = elf.section_bytes(elf.section(".rodata"))
[int.from_bytes(rodata[i : i + 4], "little") for i in range(0x14, 0x28, 4)]
[int.from_bytes(rodata[i : i + 8], "little") for i in range(0x28, 0x50, 8)]
[r for r in elf.relocations_for(".text") if r.symbol == ".rodata"]
```

Entrambe le tabelle contengono `1, 2, 3, 4, 4`. Verificale con `ledger.c`: `grade(65)` calcola `65 / 10 - 6 = 0` e legge la voce 0, che vale 1, il valore di `case 6`. `grade(100)` legge la voce 4, che vale 4, il valore condiviso da `case 10` e `case 9`.

### Lab C: tre build dello stesso sorgente

```python
for level in ("O0", "O1", "O2"):
    obj = ElfFile.from_path(FIXTURES / f"ledger-x86_64-{level}.o")
    print(level, [s.name for s in obj.sections if s.name in (".data", ".rodata")])
    print(level, sorted({r.type_name for r in obj.relocations}))
    print(level, {s.name: s.st_size for s in obj.symbols if s.type == "FUNC"})
```

L'oggetto -O0 ha una sezione `.data` e tre tipi di rilocazione. Gli oggetti -O1 e -O2 non hanno `.data` e hanno un solo tipo. `total` è di 66 byte a -O0, 31 a -O1 e 140 a -O2.

### Lab D: la stessa funzione in Mach-O

```python
from main import MachOFile
macho = MachOFile.from_path(FIXTURES / "ledger-arm64-O1.o")
[(c.name, c.cmdsize) for c in macho.load_commands]
macho.function_span("_percent_change")
macho.function_bytes("_percent_change")[:4].hex()
```

L'intervallo è di 24 byte all'offset 648 del file. I primi quattro byte sono `a0000034`, la forma little-endian dell'istruzione `0x340000a0`, che `llvm-objdump -d` stampa come `cbz w0, 0x14`. È la guardia `before == 0`, lo stesso test che la build x86-64 codifica come `85 ff 74 09`.

## Laboratorio pratico

Estendi il lettore a un programma linkato. Su una macchina Linux x86-64, compila `clang -O1 -shared -fPIC code/fixtures/ledger.c -o libledger.so` e `clang -O1 code/fixtures/ledger.c -o ledger_main` con un `main` che aggiungi tu, poi esegui il lettore su entrambi.

Requisiti:

- Leggi `.dynsym` con lo stesso layout `Elf64_Sym`, dato che `SHT_DYNSYM` è 11 e il record non cambia.
- Leggi `.dynamic` come record `Elf64_Dyn` di `d_tag` e `d_val`, e dai un nome a `DT_NEEDED`, `DT_STRTAB`, `DT_SYMTAB`, `DT_RELA` e `DT_JMPREL` secondo la pagina "Dynamic Section" della gABI.
- Elenca i simboli indefiniti con `st_shndx` `SHN_UNDEF` come import, e i record `R_X86_64_JUMP_SLOT` in `.rela.plt` come i punti di chiamata che li raggiungono.
- Associa ogni segmento `PT_LOAD` alle sezioni che contiene, usando la regola della gABI per cui "an object file segment contains one or more sections".
- Dimostra con `address_to_file_offset` che i byte di ogni funzione definita nell'oggetto condiviso sono i byte che restituisce `function_bytes`.
- Cattura il testo di `llvm-objdump -h -t -r -p` e `llvm-objdump -T` per entrambi i file in `code/fixtures/` e confronta il lettore con esso nei test.

Il successo significa che l'elenco degli import, la mappa dei segmenti e ogni intervallo di funzione concordano con l'output catturato degli strumenti, senza eseguire alcuno strumento durante i test.

## Laboratorio valutato

Cinque domande sulle fixture di questa lezione. Trova ogni risposta con il codice che hai costruito, poi scrivila in `code/lab_answers.json`. Scrivi i numeri come numeri o come stringhe esadecimali come `"0x40"`, e gli elenchi come liste JSON.

1. `t1`: e_shoff di ledger-x86_64-O1.o, come numero.
2. `t2`: st_size di percent_change in ledger-x86_64-O1.o.
3. `t3`: offset nel file di .text in ledger-x86_64-O1.o, in esadecimale.
4. `t4`: nomi dei tipi di rilocazione in ledger-x86_64-O0.o, ordinati, come lista.
5. `t5`: i cinque valori int a .rodata+0x14 in ledger-x86_64-O1.o, come lista.

Controlla le tue risposte:

```bash
cd phases/13-tools-and-protocols/32-program-anatomy-elf-from-scratch
python3 code/lab.py
npx tsx code/lab.ts
```

Il checker calcola ogni valore atteso da `code/main.py` sulle fixture committate. Stampa `PASS`, `FAIL` o `TODO` per ogni compito e un punteggio, ed esce con 0 solo quando tutti e cinque passano. `python3 code/lab.py my-answers.json` controlla un altro file. `code/tests/test_lab.py` dimostra che il checker accetta le risposte giuste e ne rifiuta una sbagliata.

### Guardalo in azione

La macchina [Inside a Decompiler](https://aiengineeringfromscratch.com/inside-a-decompiler) esegue questa lezione come sue prime due stazioni. La bobina legge l'header del file oggetto che contiene `percent_change`, e l'armadio apre `.text` e legge il simbolo. Disattiva Symbols per vedere quali fatti portava la tabella dei simboli.

## Artefatto della lezione

Questa lezione produce `outputs/skill-program-anatomy-elf-from-scratch.md`. Usalo con Claude, Cursor, Codex, OpenClaw, Hermes o qualsiasi agent che legga SKILL.md. La skill trasforma un oggetto compilato o un eseguibile costruito dall'utente in un report sul layout. Il report fornisce l'intervallo nel file di ogni struttura, simbolo e rilocazione, verificato rispetto all'output catturato degli strumenti.

## Verificalo

Esegui la demo e la suite deterministica:

```bash
cd phases/13-tools-and-protocols/32-program-anatomy-elf-from-scratch
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

La suite dimostra che:

- ogni indice, nome, dimensione, indirizzo e tipo di sezione corrisponde al testo catturato di `llvm-objdump -h` per i tre oggetti x86-64 e il piccolo eseguibile
- ogni valore, binding, tipo, sezione, dimensione e nome di simbolo corrisponde al testo catturato di `llvm-objdump -t`
- ogni offset, nome di tipo, simbolo e addend di rilocazione corrisponde al testo catturato di `llvm-objdump -r`, compresi `R_X86_64_PLT32` e `R_X86_64_64` a -O0
- entrambi i program header di `tiny-x86_64` corrispondono al testo catturato di `llvm-objdump -p`, e gli oggetti non ne hanno
- `percent_change` è di 16 byte all'offset `0x40` del file con i byte attesi, e ogni funzione sta dentro `.text`
- la mappa degli offset del file copre ogni byte di ogni fixture una sola volta, con i tre buchi di allineamento dell'oggetto -O1 al loro posto
- l'entry point di `tiny-x86_64` corrisponde all'offset `0xb0` del file tramite `PT_LOAD`, e un oggetto rilocabile rifiuta la conversione degli indirizzi
- l'header Mach-O, ogni load command, il segmento, le cinque sezioni, `LC_SYMTAB` e `LC_BUILD_VERSION` corrispondono al testo catturato di `--private-headers`
- i simboli Mach-O e le 15 rilocazioni corrispondono al testo catturato di `llvm-objdump`, e `_percent_change` è di 24 byte all'offset 648
- un magic sbagliato, una classe a 32 bit, un file big-endian, una tabella troncata, un binario universal e un file sorgente C sollevano tutti `FormatError`
- `build_tiny_elf.py` riproduce byte per byte il `tiny-x86_64` committato
- il modulo della figura `site/figures-re-32.js` contiene i byte esatti di `ledger-x86_64-O1.o`

## Modalità di guasto in produzione

| Guasto | Cosa riporta la lettura superficiale | Cosa deve dimostrare il lettore |
|---|---|---|
| `st_value` usato come offset nel file | "`percent_change` è a 0" | L'offset è `sh_offset + st_value - sh_addr`, qui `0x40` |
| Padding contato come codice | "`grade` è di 48 byte" | `st_size` è 46 e il `66 90` che segue non appartiene a nessun simbolo |
| Nomi di sezione letti dalla tabella sbagliata | Nomi spazzatura o un'eccezione | `e_shstrndx` indica la tabella, qui la sezione 1 |
| `sh_size` considerato affidabile per `SHT_NOBITS` | Una lettura oltre la fine del file | `.bss` non ha byte nel file e la mappa la salta |
| Byte a zero letti come operando | "`lea 0(%rip)`" | Il record di `.rela.text` a `0x36` indica `.rodata+0x10` |
| Addend letto come offset di destinazione | "la tabella inizia a `0x10`" | `S + A - P` con la fine dell'istruzione dà `0x14` |
| Sezioni percorse su un eseguibile strippato | "il file non contiene codice" | `PT_LOAD` mappa ogni indirizzo usato dal loader |
| Un indirizzo linkato trattato come indirizzo di runtime | Un offset sbagliato con una base casuale | L'offset nel file ricavato da `PT_LOAD` è la coordinata stabile |
| Una sezione Mach-O cercata solo per `sectname` | Due sezioni `__const` si fondono in una | Il nome è `segname,sectname` |
| Un campo dimensione atteso in `nlist_64` | Un'eccezione o zero byte | Il simbolo successivo nella stessa sezione chiude la funzione |
| Un binario universal letto come un unico Mach-O | "il magic `0xcafebabe` è sconosciuto" | Rifiutalo e chiedi una slice estratta |
| L'oggetto arm64 ricompilato su un altro Mac | "la fixture è cambiata" | `LC_BUILD_VERSION` registra l'SDK, quindi la fixture sono i byte committati |

## Regola operativa

Leggi l'header di cui puoi fidarti, segui gli offset che contiene e dai a ogni campo il nome della specifica che lo definisce. Conserva come fixture committata l'output degli strumenti con cui hai fatto il confronto, così il confronto gira senza lo strumento. Quando un valore non ha un nome nella specifica, stampa il numero. Il lettore che puoi controllare byte per byte è quello su cui si costruisce ogni lezione successiva.

## Letture consigliate

- [System V gABI, capitolo 4: Object Files](https://www.sco.com/developers/gabi/latest/ch4.intro.html) e le pagine [ELF Header](https://www.sco.com/developers/gabi/latest/ch4.eheader.html), [Sections](https://www.sco.com/developers/gabi/latest/ch4.sheader.html), [Symbol Table](https://www.sco.com/developers/gabi/latest/ch4.symtab.html) e [Relocation](https://www.sco.com/developers/gabi/latest/ch4.reloc.html)
- [System V gABI, capitolo 5: Program Header](https://www.sco.com/developers/gabi/latest/ch5.pheader.html) e [Dynamic Linking](https://www.sco.com/developers/gabi/latest/ch5.dynamic.html)
- [System V ABI, AMD64 Architecture Processor Supplement](https://gitlab.com/x86-psABIs/x86-64-ABI), Tabella 4.9 Relocation Types
- [`loader.h` di Apple XNU](https://github.com/apple-oss-distributions/xnu/blob/main/EXTERNAL_HEADERS/mach-o/loader.h), [`nlist.h`](https://github.com/apple-oss-distributions/xnu/blob/main/EXTERNAL_HEADERS/mach-o/nlist.h) e [`reloc.h`](https://github.com/apple-oss-distributions/xnu/blob/main/EXTERNAL_HEADERS/mach-o/reloc.h)
- [17 U.S.C. 1201](https://uscode.house.gov/view.xhtml?req=granuleid:USC-prelim-title17-section1201&num=0&edition=prelim) e [Direttiva 2009/24/CE](https://eur-lex.europa.eu/eli/dir/2009/24/oj/eng)
- [Sega v. Accolade, 977 F.2d 1510](https://law.resource.org/pub/us/case/reporter/F2/977/977.F2d.1510.92-15655.html) e [Sony v. Connectix, 203 F.3d 596](https://law.resource.org/pub/us/case/reporter/F3/203/203.F3d.596.99-15852.html)
- [rea 6.5.0 `docs/binary-diagnostics.md`](https://github.com/morluto/rea/blob/rea-agents-6.5.0/docs/binary-diagnostics.md) e [`docs/ghidra-provider.md`](https://github.com/morluto/rea/blob/rea-agents-6.5.0/docs/ghidra-provider.md)
