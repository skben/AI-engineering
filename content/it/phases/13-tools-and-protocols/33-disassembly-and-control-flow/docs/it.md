# Disassembly e control flow: dai byte a un grafo che puoi verificare

> Un listato di disassembly è un'affermazione su quali byte sono istruzioni, e questa lezione costruisce il decoder e il grafo che verificano quell'affermazione.

**Type:** Build
**Languages:** Python, TypeScript, C, x86-64 assembly
**Prerequisites:** Phase 13 · 32 (ELF from scratch)
**Time:** ~150 minutes

## Obiettivi di apprendimento

- Decodificare il sottoinsieme di istruzioni x86-64 presenti nelle fixture del ledger, a partire dalle regole di Intel SDM Volume 2, Capitolo 2.
- Dimostrare il decoder contro `llvm-objdump -d` su ogni istruzione di ogni build delle fixture.
- Eseguire un linear sweep e una recursive descent sugli stessi byte e spiegare dove ciascuno sbaglia.
- Tagliare le istruzioni in basic block e costruire un grafo di control flow con archi tipizzati.
- Calcolare i dominatori immediati con l'algoritmo iterativo di Cooper, Harvey e Kennedy, e trovare i cicli a partire dai back edge.
- Recuperare i target di un salto indiretto dalle voci di relocation che puntano alla sua tabella.

## Il problema

Hai compilato `ledger.c` con `-O0` e hai chiesto a un agent che cosa fa `grade`. L'agent ha chiamato un disassembler, ha letto il listato e ha risposto che la funzione termina con `jmpq *%rax` senza target noto. Poi ha scritto uno pseudocodice con un solo `return 0`.

Apri lo stesso oggetto in `llvm-objdump -d` e vedi quattro blocchi dopo il salto che memorizzano 4, 3, 2 e 1. Il listato li conteneva fin dall'inizio. Nulla nel listato dice come l'esecuzione li raggiunga, quindi lo strumento li ha trattati come codice morto.

Un listato risponde a una sola domanda: quali byte formano quale istruzione. Non dice quali istruzioni vengono eseguite, in quale ordine o da dove. Per rispondere servono altre tre strutture: i byte che il control flow può raggiungere, i basic block e gli archi tra di essi.

rea 6.5.0 non ha un disassembler proprio. Per l'analisi approfondita, il suo README ti chiede di portare Ghidra, Hopper o IDA. Per l'ispezione offline, rea può anche chiamare un GNU objdump o un Rizin che installi tu. Il suo call graph si ferma ai target non risolti: "Callers/callees contain only resolved functions.... Targetless computed flow remains unknown.". Questa lezione costruisce la parte che produce quei fatti, così puoi giudicarli quando uno strumento li riporta.

```figure
re-33-sweep-vs-descent
```

## Il formato delle istruzioni ha una regola per ogni campo

Intel SDM Volume 2, Figura 2-1 fornisce l'ordine dei byte di ogni istruzione. Prima vengono i prefissi opzionali, poi da uno a tre byte di opcode, poi un byte ModRM opzionale e un byte SIB opzionale. Segue un displacement di 0, 1, 2 o 4 byte, poi un immediato di 0, 1, 2 o 4 byte. L'intera istruzione è lunga al massimo 15 byte (SDM 2.3.11). AMD APM Volume 3, Capitolo 1, Sezioni da 1.1 a 1.7 descrivono lo stesso formato in meno pagine e sono un buon controllo incrociato.

Ogni campo decide che cosa significa il campo successivo. Un decoder è quindi una catena di piccole decisioni, e dietro ogni decisione c'è una frase del manuale.

### I prefissi sono in quattro gruppi

SDM 2.1.1 elenca i prefissi legacy. Il gruppo 1 contiene `F0` lock e i prefissi di ripetizione `F2` e `F3`. Il gruppo 2 contiene i sei override di segmento (`2E` è `%cs`) e i branch hint. Il gruppo 3 è `66`, l'override della dimensione dell'operando. Il gruppo 4 è `67`, l'override della dimensione dell'indirizzo.

Il manuale dice che si può usare un prefisso per ciascun gruppo. I compilatori ne emettono di più. Il padding di allineamento in `ledger-x86_64-O0.o` all'offset `0xf2` è `66 66 66 66 66 2e 0f 1f 84 00 00 00 00 00`, cinque copie di `66` di fila. `llvm-objdump` lo stampa come `nopw %cs:(%rax,%rax)` e lo stesso fa il decoder che costruisci. Il decoder raccoglie ogni byte di prefisso che incontra e solo dopo chiede quali sono contati.

`66` ha un secondo compito. Per le istruzioni SSE è un prefisso obbligatorio che seleziona l'opcode, quindi `66 0f ef c0` è `pxor %xmm0, %xmm0` e non qualcosa a 16 bit. `F3 0f 6f` è `movdqu`. Il decoder cerca prima la coppia formata dal prefisso obbligatorio e dal secondo byte di opcode. Solo quando quella coppia non ha una voce, `66` significa operando a 16 bit.

### REX aggiunge quattro bit e deve stare accanto all'opcode

SDM 2.2.1 definisce REX come un byte da `40` a `4F` con la forma `0100WRXB`. `W` seleziona un operando a 64 bit. `R` estende il campo reg di ModRM. `X` estende il campo index di SIB. `B` estende il campo r/m di ModRM, il campo base di SIB o il registro nel byte di opcode (Tabella 2-4). REX deve venire subito prima dell'opcode o dei byte di escape, e un REX seguito da un prefisso legacy viene ignorato.

In `48 89 e5` il byte `48` è un REX con `W` impostato. L'opcode `89` è `MOV r/m, r`, e il ModRM `e5` seleziona `%rsp` in `%rbp`. Togli il REX e gli stessi byte diventano `movl %esp, %ebp`.

REX cambia anche i nomi dei registri a byte. Con qualsiasi REX presente, le codifiche da 4 a 7 selezionano `%spl`, `%bpl`, `%sil` e `%dil` invece di `%ah`, `%ch`, `%dh` e `%bh`. Per questo motivo il decoder tiene due tabelle.

### Gli opcode vivono in due mappe

Un opcode a un byte è il caso comune. `0F` fa l'escape verso la mappa a due byte, e `0F 38` o `0F 3A` fanno l'escape verso mappe a tre byte che le fixture non usano mai (SDM 2.1.2). Alcuni opcode usano il campo reg di ModRM come tre bit di opcode in più, scritti `/digit` nel manuale. `83 /7` è `cmp` con un immediato a 8 bit, `83 /5` è `sub` e `FF /4` è il `jmp` indiretto.

Il decoder in `code/main.py` copre gli opcode dei quattro oggetti fixture più qualche vicino. L'elenco comprende le otto forme aritmetiche, `mov`, `lea`, `movslq`, `movzbl`, `imul`, gli shift, `test` e `idiv`. Prosegue con `push`, `pop`, `call`, `ret`, i sedici salti condizionali, il `nop` multibyte e cinque opcode SSE2. Qualsiasi altro opcode solleva `DecodeError` con l'indirizzo e il motivo. Un decoder che tira a indovinare è peggio di uno che si ferma.

### ModRM e SIB selezionano gli operandi

SDM 2.1.3 divide ModRM in `mod` (bit 7:6), `reg` (5:3) e `r/m` (2:0). `mod = 11` significa che r/m è un registro. `mod = 00`, `01` e `10` indicano memoria senza displacement, con displacement a 8 bit o con displacement a 32 bit. `r/m = 100` significa che segue un byte SIB. SIB si divide in `scale` (7:6), `index` (5:3) e `base` (2:0), e un index pari a `100` significa nessun registro di indice.

Due righe speciali della Tabella 2-2 contano in modalità a 64 bit. `mod = 00` con `r/m = 101` non è `(%rbp)`. È un displacement a 32 bit relativo all'istruzione successiva (SDM 2.2.1.6). `mod = 00` con una base SIB pari a `101` è un displacement a 32 bit senza registro base.

Prendi `8d 44 08 fa` da `grade` a `-O0`. L'opcode `8D` è `lea`. Il ModRM `44` è `01 000 100`: un displacement a 8 bit, reg `%eax`, e segue un SIB. Il SIB `08` è `00 001 000`: scale 1, index `%rcx`, base `%rax`. Il byte di displacement `fa` è -6. Il testo AT&T è `leal -0x6(%rax,%rcx), %eax`, che calcola `score / 10 - 6`, l'indice dello switch.

### Il displacement è dove scrive il link editor

`48 8d 0d 00 00 00 00` è `leaq (%rip), %rcx`. I quattro byte a zero sono il campo displacement di un operando RIP-relative. In un oggetto rilocabile sono segnaposto. La voce in `.rela.text` all'offset `0x69` dice `R_X86_64_PC32.rodata-0x4`. La psABI (Tabella 4.9) definisce `R_X86_64_PC32` come `S + A - P`: l'indirizzo del simbolo più l'addendo meno l'indirizzo del campo.

Il processore somma il campo all'indirizzo dell'istruzione successiva, quindi il target finale è `S + A + (end - P)`. Per questa `lea` il campo sono gli ultimi quattro byte, quindi `end - P` vale 4 e il target è `.rodata + (-4) + 4 =.rodata + 0x0`. L'addendo di -4 compensa in anticipo quei quattro byte. Ogni operando RIP-relative nelle fixture porta questo -4 dentro il suo addendo, quindi `.rodata+0x10` sulla `lea` a `-O1` significa `.rodata+0x14`.

Il decoder registra l'offset del campo displacement dentro ogni istruzione. `resolve_reference()` cerca quell'offset nella tabella delle relocation e riporta dove punterà l'operando dopo il linking. È quell'unica funzione a trasformare `leaq (%rip), %rcx` in "la tabella a `.rodata+0x0`".

### Gli immediati sono al massimo a 32 bit, con un'eccezione

SDM 2.2.1.5 dice che in modalità a 64 bit gli immediati restano al massimo a 32 bit e sono estesi con il segno. L'eccezione è `MOV r64, imm64` (`B8+r` con `REX.W`), che la sintassi AT&T chiama `movabsq`. Il decoder legge gli immediati a 8 bit come con segno per l'aritmetica (`83 c1 fa` è `addl $-0x6, %ecx`) e come senza segno per i conteggi di shift e i selettori di shuffle (`pshufd $0xee`). Questa distinzione corrisponde a ciò che stampa `llvm-objdump`.

I branch near, `push` e `pop` usano per impostazione predefinita un operando a 64 bit e ignorano `66` (SDM 2.2.1.7). Per questo il decoder li chiama `pushq`, `popq`, `callq` e `retq` senza leggere un prefisso di dimensione dell'operando.

## Decodifica un'istruzione a mano

Prima di fidarti del codice, decodifica su carta `48 69 c0 67 66 66 66` da `grade`.

1. `48` è tra `40` e `4F`, quindi è un REX con `W = 1`. La dimensione dell'operando è di 64 bit.
2. `69` è `IMUL r, r/m, imm32`.
3. `c0` è il ModRM `11 000 000`: forma registro, reg `%rax`, r/m `%rax`.
4. I quattro byte successivi sono l'immediato, little-endian: `0x66666667`.
5. L'ordine AT&T è immediato, sorgente, destinazione: `imulq $0x66666667, %rax, %rax`.

Sono sette byte, e `llvm-objdump` stampa lo stesso testo. La costante è il reciproco che permette a clang di dividere per 10 con una moltiplicazione e il `sarq $0x22` che segue, che trasla di 34. Incontrerai di nuovo questa coppia nella lezione 34, dove il lifter la riconverte in `score / 10`.

Il decoder esegue questi cinque passi in `Decoder.decode()`, `_State.modrm()` e `_State.finish()`. Leggili in quest'ordine e associa ogni ramo alla sezione dell'SDM citata nella sua docstring.

## Linear sweep

Schwarz, Debray e Andrews descrivono il linear sweep nella Sezione 3.1 di "Disassembly of Executable Code Revisited" (WCRE 2002). Parti dal primo byte della sezione di codice, decodifica un'istruzione, continua dal byte successivo e fermati alla fine. `objdump` funziona così, e così fa `llvm-objdump`.

```python
def linear_sweep(code: bytes, start: int = 0, end: int | None = None) -> SweepResult:
    position = start
    while position < end:
        try:
            instruction = decode(code[:end], position)
        except DecodeError:
            undecodable.append((position, code[position]))
            position += 1
            continue
        instructions.append(instruction)
        position = instruction.end
```

Il metodo ha una sola modalità di guasto, e la Figura 1 dell'articolo la mostra. I byte che sono dati vengono decodificati come istruzioni, e il decoder perde per un po' i veri confini delle istruzioni. Su x86 il decoder di solito si risincronizza entro pochi byte, ed è questo a rendere difficile vedere l'errore. Il rilevamento avviene solo su un opcode non valido, e la conclusione dell'articolo è che questi algoritmi "fail silently" (falliscono in silenzio).

Lo sweep è anche l'oracolo di questa lezione. Il decoder deve concordare con `llvm-objdump -d` su ogni istruzione di ogni fixture, e `llvm-objdump` è esso stesso un linear sweep. Il testo catturato sta in `code/fixtures/*.objdump.txt`. Il test analizza ogni riga in indirizzo, byte e testo, scarta i commenti dopo `#` e confronta. I quattro oggetti contengono 86, 56, 84 e 11 istruzioni, 237 in totale, e il decoder le riproduce tutte.

## Recursive descent

La Sezione 3.2 dello stesso articolo chiama il secondo metodo recursive traversal. Parti da un entry point noto e decodifica fino a un trasferimento di controllo. Per un salto diretto, continua dal target. Per un branch condizionale, continua sia dal target sia dall'istruzione successiva, e per una call, continua dopo di essa, perché il chiamato ritorna. Per un return, fermati. Tieni un insieme di indirizzi visitati in modo che la visita termini.

```python
if instruction.flow == "branch":
    worklist.append(instruction.target)
    address = instruction.end
elif instruction.flow == "indirect-jump":
    table = resolver(instruction, instructions) if resolver else None
    if table is None:
        unresolved.append(instruction)
        break
```

La modalità di guasto è quella opposta. Un salto indiretto non ha un target nei suoi byte. La visita si ferma lì, e ogni blocco raggiungibile solo attraverso quel salto resta sconosciuto. La Figura 2 dell'articolo mostra un secondo pericolo: un insieme di target derivato dalle relocation che punta nel mezzo di un'istruzione. La descent in `main.py` registra quel caso come conflitto e ferma quel percorso, così la sovrapposizione è visibile invece di essere decodificata due volte in silenzio.

Andriesse e altri hanno misurato nove disassembler su 981 binari generati da compilatori (USENIX Security 2016). Dati inline e codice sovrapposto erano più rari nell'output reale dei compilatori di quanto assumesse la letteratura, e la primitiva difficile era il recupero dei confini delle funzioni. Tieni a mente entrambe le scoperte. La trappola della sezione successiva è rara nell'output dei compilatori. Il salto indiretto in `grade` è comune.

## Una fixture in cui lo sweep sbaglia e la descent ha ragione

`code/fixtures/sweep-trap.s` è un assembly scritto a mano di 24 byte, con una tabella di quattro byte dentro il corpo della funzione. La funzione indicizza la tabella con `movzbl (%rcx,%rax), %eax` e la salta.

```asm
lookup:
        movslq  %edi, %rax
        leaq    .Ltable(%rip), %rcx
        movzbl  (%rcx,%rax), %eax
        jmp     .Ldone
.Ltable:
        .byte   0x31, 0xc0, 0x90, 0x48
.Ldone:
        addl    $1, %eax
        retq
```

Compilala con `clang -target x86_64-unknown-linux-gnu -c sweep-trap.s`. I quattro byte della tabella sono stati scelti in modo che si decodifichino come istruzioni plausibili. `31 c0` è `xorl %eax, %eax`. `90` è `nop`. `48` è un prefisso REX, quindi lo sweep lo unisce ai tre byte del vero `addl $1, %eax` e stampa `addq $0x1, %rax`. L'output catturato di `llvm-objdump` mostra esattamente questo:

```text
       e: eb 04                        	jmp	0x14 <lookup+0x14>
      10: 31 c0                        	xorl	%eax, %eax
      12: 90                           	nop
      13: 48 83 c0 01                  	addq	$0x1, %rax
      17: c3                           	retq
```

Nulla in questo listato sembra rotto. Ogni byte è stato decodificato, ogni mnemonico è reale e il `retq` c'è. Il listato è comunque sbagliato in tre modi. Il salto a `0xe` ha come target `0x14`, e nessuna istruzione nel listato inizia a `0x14`. L'istruzione che gira davvero a `0x14` è un `addl` a 32 bit, e il listato mostra un `addq` a 64 bit un byte prima. I quattro byte della tabella compaiono come codice.

La recursive descent dal simbolo `lookup` decodifica sei istruzioni, segue il salto a `0x14` e riporta `addl $0x1, %eax`. Non rivendica nessuno dei quattro byte della tabella e nessuno degli otto byte di padding prima di `plus_one`. `trap_report()` in `main.py` stampa il confronto:

```json
"linearSweep": {
  "instructions": 9,
  "atJumpTarget": {"starts": "0x13", "text": "addq\t$0x1, %rax", "startsAtTarget": false},
  "claimedDataBytes": 4,
  "claimedPaddingBytes": 8
},
"recursiveDescent": {
  "instructions": 6,
  "atJumpTarget": "addl\t$0x1, %eax",
  "claimedDataBytes": 0,
  "claimedPaddingBytes": 0
}
```

Il test `test_sweep_and_objdump_share_the_same_mistake` verifica che `llvm-objdump` abbia stampato `addq $0x1, %rax` a `0x13`. L'oracolo è un linear sweep ed eredita il suo punto cieco. L'accordo con l'oracolo controlla il decoder, e la descent controlla quali istruzioni vengono eseguite.

## Basic block

Allen ha definito il basic block in "Control Flow Analysis" (1970). È una sequenza di istruzioni in cui si entra solo dalla prima istruzione e si esce solo dall'ultima. Yakdan e altri lo riformulano per la decompilazione nella Sezione II.A.2 di "No More Gotos" (NDSS 2015), con il nodo header come entry della funzione.

La costruzione è una scansione in due passate sulle istruzioni decodificate, ordinate per indirizzo. La prima passata raccoglie i leader. Un leader è l'entry, il target di un branch o di un salto, il target di una tabella o l'istruzione dopo qualsiasi trasferimento di controllo. La seconda passata avvia un nuovo blocco a ogni leader e a ogni buco nella sequenza di indirizzi.

```python
for instruction in self.instructions:
    if instruction.address in leaders or current is None or current.end != instruction.address:
        current = Block(instruction.address, [])
        self.blocks[instruction.address] = current
    current.instructions.append(instruction)
```

Gli archi derivano dall'ultima istruzione di ogni blocco. Un return non ha successori. Un salto ne ha uno, etichettato `jump`. Un branch condizionale ne ha due, etichettati `taken` e `fallthrough`. Un'istruzione semplice alla fine di un blocco passa (fall through) al blocco successivo, cosa che succede quando l'istruzione successiva è un target di branch. Un salto indiretto ha i target della sua tabella, etichettati `table`, oppure nessuno, e il blocco viene registrato in `unresolved`.

Dalla stessa scansione escono altri due fatti. Un blocco che l'entry non può raggiungere è irraggiungibile, e lo sweep su `grade` a `-O0` ne produce cinque. Un blocco il cui indirizzo di inizio cade dentro un'istruzione del listato di un altro metodo è il caso di sovrapposizione della trappola.

## Il control-flow graph di total

`total` a `-O1` è di 31 byte e 13 istruzioni:

```text
      40: 85 f6                        	testl	%esi, %esi
      42: 7e 18                        	jle	0x5c <total+0x1c>
      44: 89 f1                        	movl	%esi, %ecx
      46: 31 d2                        	xorl	%edx, %edx
      48: 31 c0                        	xorl	%eax, %eax
      4a: 66 0f 1f 44 00 00            	nopw	(%rax,%rax)
      50: 03 04 97                     	addl	(%rdi,%rdx,4), %eax
      53: 48 ff c2                     	incq	%rdx
      56: 48 39 d1                     	cmpq	%rdx, %rcx
      59: 75 f5                        	jne	0x50 <total+0x10>
      5b: c3                           	retq
      5c: 31 c0                        	xorl	%eax, %eax
      5e: c3                           	retq
```

I leader sono `0x40` (entry), `0x44` (dopo il `jle`), `0x50` (target del `jne`), `0x5b` (dopo il `jne`) e `0x5c` (target del `jle`). Cinque blocchi, cinque archi:

| Da | A | Tipo | Perché |
|---|---|---|---|
| `0x40` | `0x44` | fallthrough | `jle` non preso, il conteggio è positivo |
| `0x40` | `0x5c` | taken | il conteggio è zero o negativo, return 0 |
| `0x44` | `0x50` | fallthrough | il `nopw` è allineamento dentro il blocco, l'esecuzione lo attraversa |
| `0x50` | `0x50` | taken | `jne 0x50`, il ciclo |
| `0x50` | `0x5b` | fallthrough | uscita dal ciclo, restituisce la somma |

Il `nopw` di sei byte a `0x4a` è padding perché la testa del ciclo a `0x50` stia su un confine di 16 byte. È raggiungibile, quindi appartiene al blocco `0x44`. Il `nop` di un byte a `0x5f` dopo l'ultimo `retq` è anch'esso padding, e nulla lo raggiunge. Lo sweep sulla funzione crea per esso un sesto blocco, e `unreachable()` lo elenca.

A `-O2` la stessa funzione è di 140 byte con due cicli. Il corpo SSE2 a `0x80` somma otto valori per passata con `paddd`, e il resto scalare gira a `0xc0`. Il CFG ha due back edge, `0x80 -> 0x80` e `0xc0 -> 0xc0`, e la suite di test li controlla entrambi.

## Dominatori con l'algoritmo iterativo

Un blocco `d` domina un blocco `b` quando ogni percorso dall'entry a `b` passa per `d`. Il dominatore immediato di `b` è il dominatore di `b` più vicino a `b`. La nozione risale a Prosser (1959) attraverso Allen (1970), ed è la struttura di cui la lezione 34 ha bisogno per collocare correttamente `if` e `while`.

Cooper, Harvey e Kennedy hanno scritto "A Simple, Fast Dominance Algorithm" (2001). Sostengono che la formulazione data-flow, eseguita in reverse postorder con una rappresentazione compatta, batte Lengauer-Tarjan (1979) su grafi sotto i mille nodi circa. Il loro articolo dice che il suo scopo è "not to present a new algorithm". Mostra che gli algoritmi semplici possono vincere in pratica e sono ottimi strumenti didattici. Il CFG di una funzione ha quasi mai mille nodi.

```python
def intersect(first: int, second: int) -> int:
    while first != second:
        while number[first] > number[second]:
            first = idom[first]
        while number[second] > number[first]:
            second = idom[second]
    return first

changed = True
while changed:
    changed = False
    for start in order[1:]:
        processed = [p for p in self.predecessors(start) if p in idom]
        candidate = processed[0]
        for other in processed[1:]:
            candidate = intersect(other, candidate)
        if idom.get(start) != candidate:
            idom[start] = candidate
            changed = True
```

`number` contiene la posizione in reverse postorder di ogni blocco, con l'entry a 0. `intersect` fa salire due dita lungo l'albero dei dominatori corrente finché si incontrano. L'articolo scrive il confronto con i numeri in postorder e `<`. Questo codice usa numeri in reverse postorder, quindi il confronto è `>`. Tutto il resto segue lo pseudocodice dell'articolo.

Per `total` a `-O1` il risultato è `idom(0x44) = 0x40`, `idom(0x50) = 0x44`, `idom(0x5b) = 0x50` e `idom(0x5c) = 0x40`. L'arco `0x50 -> 0x50` è un back edge perché il suo target domina la sua sorgente, e un back edge indica un ciclo (Allen 1970). `back_edges()` lo restituisce. Il test `test_dominators_on_a_hand_built_diamond_with_a_loop` esegue lo stesso codice su una sequenza di 16 byte con un punto di join, così `intersect` vede due predecessori.

## La jump table in grade a -O0

A `-O0` clang compila lo `switch` in `grade` nell'idioma della jump table position-independent:

```text
      5d: 83 e8 04                     	subl	$0x4, %eax
      60: 77 38                        	ja	0x9a <grade+0x6a>
      62: 48 8b 45 f0                  	movq	-0x10(%rbp), %rax
      66: 48 8d 0d 00 00 00 00         	leaq	(%rip), %rcx
		0000000000000069:  R_X86_64_PC32	.rodata-0x4
      6d: 48 63 04 81                  	movslq	(%rcx,%rax,4), %rax
      71: 48 01 c8                     	addq	%rcx, %rax
      74: ff e0                        	jmpq	*%rax
```

Leggilo come quattro fatti. Il `subl $0x4` seguito da `ja` è un controllo dei limiti: gli indici sopra 4 vanno al caso default a `0x9a`, quindi la tabella ha cinque voci. La `leaq` con la sua relocation mette l'indirizzo della tabella in `%rcx`, e la sezione precedente ha mostrato che quell'indirizzo è `.rodata+0x0`. La `movslq` carica una voce a 32 bit con segno scalata di 4. L'`addq` somma la base della tabella, quindi ogni voce è la distanza dalla tabella al suo blocco del caso.

Nel file oggetto ogni byte della tabella è zero. I target esistono solo come relocation in `.rela.rodata`:

```text
RELOCATION RECORDS FOR [.rodata]:
OFFSET           TYPE                     VALUE
0000000000000000 R_X86_64_PC32            .text+0x91
0000000000000004 R_X86_64_PC32            .text+0x8c
0000000000000008 R_X86_64_PC32            .text+0x87
000000000000000c R_X86_64_PC32            .text+0x82
0000000000000010 R_X86_64_PC32            .text+0x86
```

Applica `S + A - P` alla voce `k` all'offset `4k`. Il valore memorizzato è `.text + A - (.rodata + 4k)`, e il codice vi somma `.rodata + 0`, quindi il target è `.text + A - 4k`. La voce 0 è `0x91 - 0 = 0x91`, la voce 1 è `0x8c - 4 = 0x88` e la voce 2 è `0x87 - 8 = 0x7f`. Le voci 3 e 4 sono `0x82 - 12 = 0x76` e `0x86 - 16 = 0x76`. I casi 6, 7, 8, 9 e 10 di `score / 10` vanno ai blocchi che memorizzano 1, 2, 3, 4 e 4. Corrisponde al sorgente C riga per riga, compreso il caso condiviso per 9 e 10.

`recover_table()` fa questa aritmetica. `jump_table_resolver()` riconosce l'idioma andando all'indietro dal `jmpq`. Trova l'`addq` che ha prodotto il registro, la `movslq` che l'ha caricato, la `leaq` che ha prodotto la base e il `ja` di controllo dei limiti. La descent poi inserisce i quattro target distinti e continua. Un eseguibile linkato ha valori finali nella tabella e nessuna relocation. La stessa funzione allora legge le voci a 32 bit con segno e somma l'indirizzo della tabella, e `evidence` registra quale percorso ha prodotto i target.

I numeri per `grade` a `-O0`, da `python3 code/main.py cfg code/fixtures/ledger-x86_64-O0.o grade`:

| Metodo | Istruzioni | Blocchi | Archi | Byte | Che cosa non va |
|---|---|---|---|---|---|
| linear sweep | 34 | 9 | 7 | 118 di codice + 10 di padding | 5 blocchi irraggiungibili, nessun arco verso i quattro blocchi dei casi, padding decodificato come `nopw` |
| recursive descent | 25 | 3 | 2 | 82 di codice | 36 byte di codice mai raggiunti, `jmpq *%rax` a `0x74` non risolto |
| descent con la tabella | 33 | 8 | 11 | 118 di codice | niente |

Con la tabella l'albero dei dominatori è completo. L'`idom` di ogni blocco dei casi è `0x62`, il blocco con il salto. L'`idom` di `0xa1` è l'entry `0x30`, perché il percorso default da `0x9a` raggiunge `0xa1` senza passare per `0x62`.

## Che cosa ha fatto l'ottimizzatore a grade a -O1

Vedrai `grade` descritta come uno switch che si compila in una jump table. I byte dicono qualcosa di più specifico. A `-O1` e `-O2` in `grade` non c'è nessun salto indiretto:

```text
      2c: 83 f9 04                     	cmpl	$0x4, %ecx
      2f: 77 0c                        	ja	0x3d <grade+0x2d>
      31: 89 c8                        	movl	%ecx, %eax
      33: 48 8d 0d 00 00 00 00         	leaq	(%rip), %rcx
		0000000000000036:  R_X86_64_PC32	.rodata+0x10
      3a: 8b 04 81                     	movl	(%rcx,%rax,4), %eax
      3d: c3                           	retq
```

L'addendo di relocation `0x10` più il solito 4 mette la tabella a `.rodata+0x14`. Il caricamento è una semplice `movl`, e i byte lì sono `01 00 00 00 02 00 00 00 03 00 00 00 04 00 00 00 04 00 00 00`. Il compilatore ha sostituito i cinque blocchi dei casi con una tabella dei cinque valori di ritorno. C'è una relocation, una tabella e un controllo dei limiti. Il control flow è di tre blocchi e tre archi con un solo branch condizionale. `find_value_tables()` lo riporta come `value-table` con voci `[1, 2, 3, 4, 4]` ed `evidence: "bytes"`.

`grade_label` a `-O2` va un passo oltre. L'array `labels` di cinque puntatori a stringa è diventato una tabella di cinque offset a 32 bit a `.rodata+0x0`. Ogni voce porta una relocation `R_X86_64_PC32` verso la sezione delle stringhe, e la funzione somma l'indirizzo della tabella alla voce che carica. `recover_table()` legge quelle cinque relocation e restituisce gli offset `0, 2, 4, 6, 8` in `.rodata.str1.1`, che contengono `F`, `D`, `C`, `B` e `A`. La stessa aritmetica che recupera una jump table recupera una tabella di dati relativa, perché entrambe sono `S + A - P` a un offset noto.

La lezione dalle due build è dare un nome a ciò che mostrano i byte. Una jump table cambia il control-flow graph. Una value table cambia un caricamento. Chiamarle entrambe "lo switch" nasconde la differenza che la lezione 34 deve ricostruire.

## Che cosa ti danno rea e Ghidra qui

rea 6.5.0 con il provider Ghidra 12.1.4 restituisce il testo del Listing di una funzione da `procedure_assembly` come una sola stringa. `inspect_native_instruction` restituisce byte, lunghezza, testo del decoder, token degli operandi, riferimenti tipizzati e flow di una singola istruzione, con il return classificato dal p-code. `xrefs` restituisce gli indirizzi sorgente unici e ordinati da `ReferenceManager.getReferencesTo` di Ghidra. `analyze_function` porta il CFG e il `body` della funzione. `procedure_info` fornisce il body come intervalli inclusivi e avverte che "Gaps and shared tails must not be treated as owned bytes".

Ognuno di questi fatti è la recursive descent di Ghidra più i suoi analyzer, serializzati. Il profilo di analisi di rea fissa le versioni dei contratti per `instruction_flow_evidence`, `function_references` e `jump_table_evidence`. Un risultato nomina quindi le regole che lo hanno prodotto. Quello che non può fare è mostrare il proprio lavoro. Quando Ghidra non trova la tabella, il flow è "unknown", e i blocchi dei casi mancano da callers, callees e CFG.

Ora hai il lavoro. Esegui `python3 code/main.py cfg` sullo stesso oggetto e confronta gli inizi dei blocchi, il numero di archi e la tabella recuperata con ciò che restituisce il provider. Dove concordano hai due derivazioni indipendenti. Dove differiscono hai un indirizzo preciso da guardare, ed è ciò che la lezione 35 registra come unknown.

Una nota sul decoder come programma. Capstone 6.0.0-Alpha10 (2026-07-21) ha corretto letture e scritture fuori dai limiti sotto CVE-2026-55893 e CVE-2026-55894, e la 5.0.9 (2026-05-28) ha riportato indietro le correzioni delle CVE. Un decoder legge byte che non ha scritto. Il limite di 15 byte, il controllo di troncamento in `_Cursor.byte()` e il rifiuto di indovinare un opcode sconosciuto proteggono `main.py` da input per cui non è stato costruito.

## Costruiscilo

Esegui la demo:

```bash
cd phases/13-tools-and-protocols/33-disassembly-and-control-flow
python3 code/main.py
npx tsx code/main.ts
```

L'output è un unico report JSON. Per ogni oggetto fixture fornisce l'accordo con l'oracolo. Per ogni funzione fornisce i conteggi di istruzioni, blocchi e archi con i tre metodi. Elenca anche i blocchi irraggiungibili, i salti indiretti non risolti, i back edge, i dominatori immediati ed eventuali tabelle. Termina con il confronto della trappola.

Forma attesa:

```json
{
  "fixtures": {
    "ledger-x86_64-O0.o": {
      "oracle": "86/86 instructions agree with llvm-objdump",
      "functions": {
        "grade": {
          "range": "0x30-0xa6",
          "paddingBytes": 10,
          "linearSweep": {"instructions": 34, "blocks": 9, "edges": 7, "unreachableBlocks": ["0x76", "0x7f", "0x88", "0x91", "0xa6"], "...": "..."},
          "recursiveDescent": {"instructions": 25, "blocks": 3, "edges": 2, "unresolvedIndirectJumps": ["0x74"], "...": "..."},
          "recursiveDescentWithTables": {"instructions": 33, "blocks": 8, "edges": 11, "...": "..."},
          "tables": [{"kind": "jump-table", "table": ".rodata+0x0", "count": 5, "entries": ["0x91", "0x88", "0x7f", "0x76", "0x76"], "evidence": "relocation", "...": "..."}]
        }
      }
    }
  },
  "sweepTrap": {"...": "..."}
}
```

Leggi `code/main.py` in quest'ordine:

1. `ElfObject` legge gli header di sezione, i simboli e le voci `.rela.*`, e `symbolize()` dà un nome a un indirizzo come fa `llvm-objdump`.
2. `Decoder.decode()` legge prefissi e REX, poi smista sulla mappa di opcode a uno o due byte.
3. `_State.modrm()` legge ModRM, SIB e il displacement, e registra l'offset del campo displacement.
4. `resolve_reference()` applica `S + A - P` alla relocation su un campo displacement o immediato.
5. `linear_sweep()` e `recursive_descent()` sono i due metodi, ciascuno con il proprio guasto registrato.
6. `recover_table()` e `jump_table_resolver()` leggono una tabella attraverso le sue relocation o i suoi byte.
7. `ControlFlowGraph` costruisce leader, blocchi e archi tipizzati, e `dominators()` è l'algoritmo iterativo.
8. `analyze_function()` esegue ogni metodo su una funzione e `compare_with_oracle()` controlla il decoder.

Esistono altri due comandi. `python3 code/main.py disasm FILE.o` stampa un listato con il target della relocation dopo ogni istruzione che ne ha una. `python3 code/main.py cfg FILE.o FUNCTION` stampa l'analisi di una funzione.

## Usalo

Usa i tre metodi in quest'ordine su un nuovo oggetto.

1. Esegui prima il confronto con l'oracolo. Un decoder che non concorda con `llvm-objdump` su un'istruzione semplice ha un bug, e ogni struttura successiva lo eredita.
2. Esegui la recursive descent da ogni simbolo di funzione e leggi `unresolved`. Ogni voce è un salto o una call indiretti di cui non hai i target.
3. Per ogni salto non risolto, cerca l'idioma della tabella e la relocation che vi punta. Se l'idioma non corrisponde, leggi i byte prima del salto e annota ciò che vedi. Quella nota è il primo unknown della lezione 35.
4. Confronta lo sweep e la descent byte per byte. I byte rivendicati solo dallo sweep sono padding o dati. I byte che nessuno dei due rivendica sono irraggiungibili o appartengono a una funzione che non hai trovato.
5. Costruisci il CFG dalla descent con le tabelle recuperate e leggi i back edge. Ognuno è un ciclo che la lezione 34 trasformerà in `while` o `for`.

Tieni i file di testo dell'oracolo insieme agli oggetti. Quando passi a una nuova versione del compilatore, catturali di nuovo, perché un listato cambiato è una fixture cambiata.

## Laboratorio interattivo

### Lab A: decodifica su carta, poi controlla

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/33-disassembly-and-control-flow/code
python3 -q
```

Esegui:

```python
from main import *
decode(bytes.fromhex("48 8d 0d 00 00 00 00"), 0).text
decode(bytes.fromhex("8d 44 08 fa"), 0).text
decode(bytes.fromhex("66 66 66 66 66 2e 0f 1f 84 00 00 00 00 00"), 0).length
```

Scrivi che cosa ti aspetti prima di ogni chiamata. Poi togli il `48` dalla prima e osserva la dimensione dell'operando cambiare. Poi prova `decode(bytes.fromhex("0f 0a"), 0)` e leggi il `DecodeError`.

### Lab B: la relocation su una lea

```python
elf = load_fixture("ledger-x86_64-O0.o")
code = elf.section(".text").data
lea = decode(code, 0x66)
lea.displacement_offset
resolve_reference(elf, lea)
```

Il riferimento dice `.rodata+0x0`. Cambia l'indirizzo in `0x116` in `grade_label` e leggi il riferimento in `.data`. Poi decodifica la `callq` a `0x10e` e risolvila. Il campo immediato porta `R_X86_64_PLT32 grade-0x4`, e il target risolto è `0x30`, cioè `grade`.

### Lab C: guarda i due metodi in disaccordo

```python
trap = load_fixture("sweep-trap.o")
text = trap.section(".text").data
[i.text for i in linear_sweep(text, 0, 0x20).instructions]
[i.text for i in recursive_descent(text, [0], 0x20).sorted_instructions()]
```

Conta le istruzioni in ciascun elenco e trova quella che inizia a `0x13`. Poi cambia l'ultimo byte della tabella in `sweep-trap.s` da `0x48` a `0xe8`, ricompila ed esegui di nuovo entrambi. Lo sweep ora inghiotte l'`addl` e il `retq` in una `callq` con un target fuori dalla sezione. La funzione sembra non avere un return.

### Lab D: dominatori a mano

```python
analysis = analyze_function(load_fixture("ledger-x86_64-O1.o"), "total")
analysis.cfg.edges
analysis.cfg.reverse_postorder()
analysis.cfg.dominators()
analysis.cfg.back_edges()
```

Disegna su carta i cinque blocchi e calcola i dominatori prima di guardare il risultato. Poi esegui le stesse quattro righe su `grade` a `-O0` e spiega perché `idom(0xa1)` è `0x30` e non `0x62`.

## Laboratorio pratico

Aggiungi alle fixture un sito di chiamata indiretta ed estendi l'analisi.

Requisiti:

- Scrivi una funzione C che chiama attraverso un puntatore a funzione scelto da un piccolo array. Compilala a `-O0` e `-O1` e committa gli oggetti con il loro testo `llvm-objdump`.
- Fai concordare il decoder con l'oracolo su entrambi gli oggetti. Aggiungi opcode solo quando un'istruzione della fixture ne ha bisogno.
- Estendi `recursive_descent()` in modo che una call indiretta registri il sito di chiamata in `calls` con `None` come target e continui dopo di essa.
- Scrivi un resolver che legga l'array di puntatori a funzione attraverso le sue relocation e riporti i possibili callee.
- Aggiungi l'insieme dei callee al report della funzione come `indirectCalls`, con il tipo di evidenza per ogni target.
- Scrivi un test che fallisca quando il resolver restituisce un target che non è un simbolo di funzione.

Successo significa che `python3 code/main.py cfg` nomina ogni possibile callee con la relocation che lo dimostra, e il confronto con l'oracolo passa ancora su ogni oggetto.

## Laboratorio con valutazione

Cinque domande sulle fixture di questa lezione. Trova ogni risposta con il codice che hai costruito, poi scrivila in `code/lab_answers.json`. Scrivi i numeri come numeri o come stringhe esadecimali come `"0x40"`, e gli elenchi come liste JSON.

1. `t1`: istruzioni che la recursive descent decodifica in grade a -O1.
2. `t2`: basic block in total a -O1.
3. `t3`: indirizzo dell'header del ciclo in total a -O1, in esadecimale.
4. `t4`: in sweep-trap.o, l'indirizzo in cui inizia l'istruzione del linear sweep che copre 0x14, in esadecimale.
5. `t5`: voci nella jump table di grade a -O0.

Controlla le tue risposte:

```bash
cd phases/13-tools-and-protocols/33-disassembly-and-control-flow
python3 code/lab.py
npx tsx code/lab.ts
```

Il checker calcola ogni valore atteso da `code/main.py` sulle fixture committate. Stampa `PASS`, `FAIL` o `TODO` per ogni task e un punteggio, ed esce con 0 solo quando tutti e cinque passano. `python3 code/lab.py my-answers.json` controlla un altro file. `code/tests/test_lab.py` dimostra che il checker accetta le risposte giuste e rifiuta una sbagliata.

### Guardalo in esecuzione

La macchina [Inside a Decompiler](https://aiengineeringfromscratch.com/inside-a-decompiler?program=trap&sweep=linear) esegue questa lezione come banco di decodifica e tabellone dei blocchi. Questo link apre `sweep-trap.o` con il linear sweep: il banco mostra i quattro byte di dati decodificati come codice, e un segnaposto indica il target del salto a `0x14` dentro l'`addq` a `0x13`. Passa il decoder alla recursive descent per vedere il salto scavalcare i dati.

## Artefatto della lezione

Questa lezione include `outputs/skill-disassembly-and-control-flow.md`. Usalo per trasformare un oggetto e il nome di una funzione in un listato verificato, blocchi, archi tipizzati, dominatori e ogni trasferimento non risolto. Richiede un confronto con l'oracolo, entrambi i metodi di disassembly, la contabilità dei byte, l'evidenza di relocation per ogni tabella recuperata e una dichiarazione di ciò che è rimasto sconosciuto.

## Verificalo

Esegui la demo e la suite deterministica:

```bash
cd phases/13-tools-and-protocols/33-disassembly-and-control-flow
python3 code/main.py
npx tsx code/main.ts
python3 code/tests/test_main.py
```

La verifica deve dimostrare che:

- il decoder concorda con `llvm-objdump -d` su tutte le 237 istruzioni dei quattro oggetti fixture
- REX.W seleziona operandi a 64 bit e REX.R e REX.B estendono i campi dei registri
- ModRM e SIB rendono l'operando di memoria AT&T, compresi scale, index e displacement con segno
- un displacement RIP-relative viene registrato con l'offset del suo campo dentro l'istruzione
- prefissi legacy ripetuti e un override di segmento si decodificano come nell'oracolo
- un prefisso obbligatorio `66` seleziona l'opcode SSE e lascia i registri a 32 bit
- gli immediati a 8 bit sono estesi con il segno per l'aritmetica e senza segno per i conteggi di shift
- un'istruzione oltre i 15 byte, un'istruzione troncata e un opcode sconosciuto sollevano `DecodeError`
- `R_X86_64_PC32` su una `lea` si risolve nella tabella e `R_X86_64_PLT32` su una `call` si risolve nel callee
- lo sweep decodifica come codice la tabella della trappola e non ha alcuna istruzione al target del salto
- la descent non rivendica mai la tabella né il padding e legge `addl $0x1, %eax` al target
- `llvm-objdump` commette sulla trappola lo stesso errore dello sweep
- una voce dentro un'istruzione viene registrata come conflitto
- un salto indiretto non risolto ferma la descent e viene elencato
- `total` a `-O1` ha cinque blocchi, cinque archi tipizzati, un back edge e i dominatori immediati attesi
- un diamante costruito a mano con un ciclo dà i dominatori che l'algoritmo definisce
- `total` a `-O2` ha due cicli
- `grade` a `-O0` produce una jump table di cinque voci da `.rela.rodata` con target `0x91, 0x88, 0x7f, 0x76, 0x76`
- senza la tabella `grade` a `-O0` ha tre blocchi e un salto non risolto
- `grade` a `-O1` e `-O2` è una value table `[1, 2, 3, 4, 4]` senza salto indiretto
- `grade_label` a `-O2` legge una tabella di stringhe relativa attraverso cinque relocation
- la figura interattiva incorpora gli stessi dati che produce l'analisi

## Modalità di guasto in produzione

| Guasto | Che cosa riporta lo strumento debole | Che cosa deve dimostrare l'analisi |
|---|---|---|
| Dati dentro `.text` | Un listato plausibile con ogni byte decodificato | La descent non rivendica nessun byte di dati e il target del salto inizia un'istruzione |
| Padding dopo l'ultimo return | Un'istruzione `nopw` alla fine della funzione | I byte sono irraggiungibili dall'entry |
| Salto indiretto attraverso una tabella | "jmp rax" e quattro blocchi morti | Indirizzo della tabella dalla relocation della `lea`, numero di voci dal controllo dei limiti, target da `.rela.rodata` |
| Switch trasformato in una value table | "una jump table con una relocation" | Un caricamento `movl` da `.rodata+0x14`, tre blocchi, nessun trasferimento indiretto |
| Call con displacement zero | `callq 0x113`, l'istruzione successiva | `R_X86_64_PLT32 grade-0x4` si risolve in `0x30` |
| Il decoder indovina un opcode sconosciuto | Un mnemonico che sembra giusto | `DecodeError` con l'indirizzo, e lo sweep registra il byte |
| Istruzione più lunga di 15 byte | Un'«istruzione» molto lunga | Il cursore solleva prima di leggere il byte 16 |
| Branch nel mezzo di un'istruzione | Due listati sovrapposti | Un record di conflitto con entrambi gli indirizzi |
| Ciclo riportato come codice lineare | Nessun `while` nello pseudocodice | Un back edge il cui target domina la sua sorgente |
| Oracolo catturato da un compilatore diverso | I test passano su testo obsoleto | Il README della fixture nomina il compilatore e il comando esatti |

## Regola operativa

Decodifica contro un oracolo, percorri il control flow da entry noti e rendi conto di ogni byte come rivendicato, padding, dato o irraggiungibile. Recupera ogni target indiretto da una relocation o da una tabella a cui puoi puntare. Registra il resto come unknown, con l'indirizzo.

## Letture consigliate

- [Intel 64 and IA-32 Architectures Software Developer's Manual, Volume 2, Chapter 2: Instruction Format](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
- [AMD64 Architecture Programmer's Manual Volume 3, Chapter 1: Instruction Encoding](https://docs.amd.com/v/u/en-US/24594_3.38_APM_Vol3_PUB)
- [System V Application Binary Interface, AMD64 Architecture Processor Supplement, Table 4.9: Relocation Types](https://gitlab.com/x86-psABIs/x86-64-ABI)
- [Schwarz, Debray, Andrews, "Disassembly of Executable Code Revisited" (WCRE 2002)](https://www2.cs.arizona.edu/~debray/Publications/disasm.pdf)
- [Andriesse et al., "An In-Depth Analysis of Disassembly on Full-Scale x86/x64 Binaries" (USENIX Security 2016)](https://www.usenix.org/conference/usenixsecurity16/technical-sessions/presentation/andriesse)
- [Allen, "Control Flow Analysis" (1970)](https://doi.org/10.1145/800028.808479)
- [Cooper, Harvey, Kennedy, "A Simple, Fast Dominance Algorithm" (2001)](https://www.cs.tufts.edu/~nr/cs257/archive/keith-cooper/dom14.pdf)
- [Lengauer, Tarjan, "A fast algorithm for finding dominators in a flowgraph" (1979)](https://doi.org/10.1145/357062.357071)
- [Capstone 6.0.0-Alpha10 release notes](https://github.com/capstone-engine/capstone/releases/tag/6.0.0-Alpha10)
- rea 6.5.0 source at tag `3b79af2` that this lesson describes: `README.md`, `docs/ghidra-provider.md`, `docs/ghidra-dos.md`, `docs/reverse-engineering-tools.md`, `bridge/ghidra/ReaGhidraBridge.java`, `src/contracts/officialToolContracts.ts`, `src/ghidra/GhidraAnalysisProfile.ts`.
