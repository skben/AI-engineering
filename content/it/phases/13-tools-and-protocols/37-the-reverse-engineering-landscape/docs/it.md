# Il panorama del reverse engineering: storia, famiglie di strumenti e come è fatto un decompilatore

> Cinque strumenti leggono lo stesso oggetto e restituiscono quattro indirizzi, tre conteggi di blocchi e due risposte per un solo switch, e questa lezione costruisce l'harness che mostra quale è quale.

**Type:** Build
**Languages:** Python, TypeScript, C, x86-64 assembly, Java (one Ghidra script)
**Prerequisites:** Phase 13 · 32 (ELF from scratch), Phase 13 · 33 (disassembly and control flow), Phase 13 · 34 (lifting to pseudocode)
**Time:** ~150 minutes

## Obiettivi di apprendimento

- Collocare i principali strumenti del settore su una linea del tempo datata dal 1973 al 2026 e indicare a quale famiglia appartiene ciascuno.
- Nominare le otto fasi di un decompilatore e il termine che Ghidra, Binary Ninja, Hex-Rays, radare2, rizin e angr usano per ciascuna fase.
- Portare una istruzione in ESIL, RzIL, P-code e VEX e spiegare quali di questi scrivono i flag subito e quali memorizzano un thunk.
- Ridurre gli indirizzi di cinque strumenti a un solo offset di `.text` e dimostrare la riduzione su una funzione.
- Costruire un harness di confronto che legge gli output catturati degli strumenti e riporta l'accordo su inizi di istruzione, blocchi, archi e inizi di funzione.
- Indicare, dall'evidenza catturata, dove ogni strumento inventa codice, ne perde, o si ferma a un salto indiretto.

## Il problema

Chiedi a un agent di riassumere cosa dicono tre strumenti di reverse engineering su `grade` in `ledger-x86_64-O1.o`. L'agent esegue ogni strumento, legge tre elenchi e riporta che la funzione sta a `0x08000050` in uno strumento, a `0x400010` in un altro e a `0x100010` nel terzo. Conclude che gli strumenti non concordano su dove sia la funzione.

Gli strumenti concordano. L'oggetto è rilocabile e non ha un indirizzo di caricamento, quindi ogni strumento ne sceglie uno. Sottrai l'indirizzo che ogni strumento ha dato a `.text` e ogni risposta è `0x10`. L'agent ha confrontato gli indirizzi grezzi perché nulla gli diceva cosa significasse l'indirizzo in ciascuno strumento.

Più tardi lo stesso agent legge `grade` nella build `-O0` e riporta 3, 8, 8 e 9 blocchi base da quattro strumenti. Tutti e quattro i numeri sono reali. Uno strumento si è fermato a `jmp rax`. Due strumenti hanno letto la jump table attraverso le sue rilocazioni. Uno strumento ha diviso un blocco al salto per mettere un'etichetta. Un conteggio di blocchi senza la ragione che lo sostiene è un numero senza un'affermazione.

Questa lezione è la mappa che ti serve prima di fidarti di uno qualsiasi di quei numeri. Le lezioni da 32 a 36 hanno costruito un decoder, un lifter, un record di evidenza e una ricostruzione. La seconda metà del percorso li mette accanto agli strumenti che la gente usa. Per farlo servono la storia del settore, le famiglie in cui cadono gli strumenti, la pipeline che ogni decompilatore esegue e un harness che confronta quello che dicono gli strumenti su oggetti che hai compilato tu.

```figure
re-37-field-map
```

## Cinquantatré anni in passi datati

Il settore è più vecchio della maggior parte dei suoi strumenti. Ogni data qui sotto ha una fonte primaria nelle Letture consigliate.

### Dal 1973 al 1991: prima i debugger, poi i disassemblatori

Le prime tesi sulla decompilazione sono del 1973. Le scrissero Hollander a Stanford e Housel a Purdue, ed entrambe oggi sono note tramite citazioni. Gli strumenti pratici dell'epoca erano i debugger. Maranzano e Bourne scrissero il tutorial di `adb` ai Bell Labs nel 1977, e il debugger fu distribuito con UNIX V7 nel 1979. `DEBUG` di Tim Paterson, con un disassemblatore 8086, uscì con PC-DOS 1.00 nell'agosto 1981. Il GDB di Richard Stallman entrò in distribuzione nel 1986. SoftICE mise un debugger del kernel sotto DOS nel 1987.

Vennero poi i disassemblatori batch. Sourcer, di V Communications nel 1988, eseguiva più passate su un programma DOS e scriveva un elenco commentato. GNU binutils iniziò con snapshot non numerati nel 1988, e `objdump` porta un copyright del 1990. Ilfak Guilfanov scrisse la prima riga di IDA nel gennaio 1991 e rilasciò IDA 0.1 come shareware il 20 maggio 1991.

### Dal 1991 al 2009: disassemblatori interattivi e primi decompilatori

Cristina Cifuentes finì "Reverse Compilation Techniques" al QUT nel luglio 1994. Il suo decompilatore, `dcc`, portava programmi DOS i80286 in C, e il suo articolo del 1995 con Gough fissò le fasi che ogni decompilatore successivo ha mantenuto. REC seguì nel 1997 e Boomerang nel 2002, il primo decompilatore open source, con licenza BSD.

IDA divenne un prodotto commerciale presso DataRescue nel 1996, ottenne un SDK per plugin nel 1999 e passò a Hex-Rays, fondata nel 2005. L'Hex-Rays Decompiler 1.0 uscì il 17 settembre 2007. Nello stesso anno Mike Van Emmerik presentò "Static Single Assignment for Decompilation", la tesi che mise la SSA al centro del flusso dati dei decompilatori. "Structural Comparison of Executable Objects" di Halvar Flake (2004) avviò la famiglia del diffing, e BinDiff andò in vendita nell'agosto 2004.

radare nacque nel febbraio 2006 come editor esadecimale forense con offset a 64 bit. radare2, la riscrittura modulare con licenza LGPL-3.0, ebbe il suo primo rilascio il 7 marzo 2009.

### Dal 2009 al 2019: framework e rappresentazioni intermedie

LLDB fu annunciato come sottoprogetto di LLVM l'8 giugno 2010. BAP, la Binary Analysis Platform con il suo linguaggio intermedio BIL, comparve a CAV 2011. Google acquisì zynamics, i produttori di BinDiff, il 1 marzo 2011. Hopper comparve sul Mac App Store verso la fine del 2011. Matt Godbolt avviò Compiler Explorer nel 2012 perché un programmatore C++ potesse vedere l'assembly prodotto da un compilatore.

angr ricevette la sua prima riga di codice nell'agosto 2013. L'articolo su Phoenix (Schwartz, Lee, Woo, Brumley, USENIX Security 2013) mostrò una strutturazione che preserva la semantica con 40 istruzioni `goto` su 8.676 funzioni. DREAM (Yakdan e altri, NDSS 2015) eliminò le istruzioni `goto` con una strutturazione indipendente dai pattern. Vector 35 fu fondata il 14 gennaio 2015, e Binary Ninja andò in vendita il 23 luglio 2016 con il suo Low Level IL e una API Python. angr fu rilasciato pubblicamente nel 2015 e si piazzò terzo alla DARPA Cyber Grand Challenge nell'agosto 2016. BinDiff divenne gratuito nel marzo 2016. Cutter 1.0 diede a radare2 una GUI Qt nel dicembre 2017. Nel 2018 Guilfanov presentò "Decompiler internals: microcode" a Recon, la prima descrizione pubblica dell'IR di Hex-Rays.

### Dal 2019 al 2026: decompilatori aperti e svolta della ricerca

Ghidra 9.0 fu rilasciato dalla NSA alla RSA Conference il 5 marzo 2019 con licenza Apache-2.0, con il sorgente completo su GitHub un mese dopo. angr 8.19.2.4 aggiunse un decompilatore preliminare nello stesso anno. Binary Ninja 2.0 distribuì il suo decompilatore High Level IL il 20 maggio 2020. Rizin fu annunciato come fork di radare2 l'8 dicembre 2020, e il team di Cutter passò a esso. IDA Freeware 7.6 aggiunse un decompilatore x64 nel cloud nel maggio 2021.

BinDiff 8 fu reso open source con licenza Apache-2.0 il 25 settembre 2023. SAILR (Basque e altri, USENIX Security 2024) divenne lo strutturatore predefinito di angr e sostenne che andrebbero rimosse solo le istruzioni `goto` spurie, perché Linux 6.1 ne ha 3.754 nel suo sorgente. Binary Ninja 4.0 aggiunse un'edizione Free nel febbraio 2024, e IDA 9.0 aggiunse `idalib` per l'uso headless. Gli articoli sui decompilatori appresi vanno da SLaDe (2023) a LLM4Decompile (2024) fino a DecompileBench (2025) e a due studi del 2026 sulla leggibilità assistita da agent e sui decompilatori che ricompilano di più e preservano di meno.

Le versioni che questa lezione ha eseguito sono quelle correnti al 14 ottobre 2026: Ghidra 12.1.4 (21 settembre 2026), radare2 6.2.4 (5 ottobre 2026), rizin 0.9.1 (29 giugno 2026) e angr 10.0.3 (10 ottobre 2026). Binary Ninja 6.0 "Krypton" (3 settembre 2026) e IDA 9.4 (13 luglio 2026) sono gli strumenti chiusi correnti. Questa lezione non li ha eseguiti.

## Le famiglie di strumenti

Uno strumento appartiene a una famiglia in base a ciò che produce. Le famiglie si sovrappongono in uno stesso programma, ed è nella sovrapposizione che nasce la maggior parte della confusione.

### Disassemblatori

Una scansione lineare (linear sweep) decodifica dal primo byte di una sezione di codice all'ultimo. `objdump -d` di GNU e `llvm-objdump -d` funzionano così, e nessuno dei due costruisce un grafo del flusso di controllo. `objdump` di GNU tratta i simboli come confini di istruzione e scansiona fra di essi. binutils 2.47 (26 luglio 2026) è GPL-3.0-or-later. LLVM 23.1.3 è Apache-2.0 con l'eccezione LLVM. I Command Line Tools di Apple distribuiscono `llvm-objdump` come "Apple LLVM version 17.0.0", ed è la copia che questa lezione ha catturato.

Un disassemblatore interattivo esegue una discesa ricorsiva dagli ingressi noti, aggiunge euristiche per gli inizi di funzione e mantiene un database. IDA Pro (moduli di processore, code di autoanalisi, firme FLIRT), Ghidra (`Disassembler` più gli analizzatori di Auto Analysis), Binary Ninja (discesa ricorsiva, poi scansione lineare sulle regioni sconosciute), Hopper, radare2 e rizin (`aa`, `aaa`, `af`), con Cutter e iaito come GUI, appartengono tutti a questa famiglia. Andriesse e altri (USENIX Security 2016) ne hanno misurati nove su binari generati da compilatore. L'accuratezza sulle istruzioni era vicina al 100 per cento, e la primitiva difficile erano gli inizi di funzione, con tassi di falsi negativi del 20 per cento o più.

### Decompilatori

Decompilatori commerciali: l'Hex-Rays Decompiler (dodici famiglie di destinazione da x86 a RISC-V), l'HLIL di Binary Ninja con il suo rendering Pseudo C e la vista pseudo-codice di Hopper. Decompilatori aperti: il decompilatore di Ghidra, un motore C++ con licenza Apache-2.0 che r2ghidra e rz-ghidra riutilizzano come plugin e che pypcode riutilizza come lifter; il decompilatore di angr su AIL con strutturazione SAILR sotto BSD-2-Clause; r2dec e jsdec in JavaScript; Boomerang e `dcc` come storia. radare2 ha anche un `pdc` integrato, "pseudo disassembler output in C-like syntax". rizin non ha un decompilatore integrato. Il comando `pdc` non esiste in rizin 0.9.1, e `pdg` richiede il plugin rz-ghidra.

### Debugger

GDB (1986) con i front-end GEF e pwndbg, LLDB (2010), WinDbg con Time Travel Debugging (2017), OllyDbg (congelato nel 2014), x64dbg (GPL-3.0, 2014), il Ghidra Debugger con i suoi connettori Python, il debugger di Binary Ninja e i debugger integrati di radare2 e rizin. La lezione 42 ne usa due sulle tue compilazioni.

### Framework di analisi binaria

angr (IR VEX, esecuzione simbolica, `CFGFast` e `CFGEmulated`, decompilatore), BAP (BIL, OCaml), Dyninst, Jakstab e ByteWeight sono i framework che Andriesse ha nominato. Ghidra è una libreria tramite PyGhidra, Binary Ninja tramite `import binaryninja` e IDA tramite `idalib`.

### Librerie di formato e di motore

LIEF 1.0.0 (12 luglio 2026, Apache-2.0) analizza ELF, PE, Mach-O, COFF e i formati Android. CLE, "CLE Loads Everything", è il loader di angr. Capstone 5.0.9 (28 maggio 2026, BSD-3-Clause) decodifica; Keystone 0.9.2 (GPL-2.0) assembla; Unicorn 2.1.4 (GPL-2.0) emula. radare2 6.2.4 include Capstone 5, e rizin 0.9.1 include nel proprio albero Capstone, Zydis e tree-sitter.

### Strumenti di diffing e visualizzatori lato compilatore

BinDiff 8 (Apache-2.0) con il suo plugin BinExport 12 per IDA Pro, Binary Ninja e Ghidra; Diaphora 3.4.3 (11 ottobre 2026, AGPL-3.0) come plugin per IDA; `radiff2` e `rz-diff`. Compiler Explorer (BSD-2-Clause) mostra l'assembly che un compilatore emette per un frammento di sorgente, che è la direzione in avanti di tutto il resto di questo elenco. La lezione 44 usa la famiglia del diffing.

### Versioni, licenze e cosa ha eseguito questa lezione

| Strumento | Versione letta il 2026-10-14 | Licenza | Ingresso headless | Eseguito qui |
|---|---|---|---|---|
| Ghidra | 12.1.4 | Apache-2.0 | `analyzeHeadless`, `pyghidra.start()` | sì, su tutti e quattro gli oggetti |
| radare2 | 6.2.4 | LGPL-3.0 | `r2 -qc '<cmds>' file`, `rabin2` | sì |
| rizin | 0.9.1 | LGPL-3.0 | `rizin -qc '<cmds>' file`, `rz-bin` | sì |
| angr | 10.0.3 | BSD-2-Clause | `angr.Project` in Python | sì |
| llvm-objdump | Apple LLVM 17.0.0 | Apache-2.0 con eccezione LLVM | `llvm-objdump -d -r` | sì |
| Binary Ninja | 6.0 "Krypton" | commerciale; edizione Free per uso non commerciale | `binaryninja.load()` con una licenza Commercial, Ultimate o headless | no, solo documentazione |
| IDA Pro | 9.4 | abbonamento commerciale; IDA Free per x86 e x86-64 non commerciali | `idat`, `ida -A -S`, `idalib` | no, solo documentazione |
| Hopper | 6.6.0 | commerciale, perpetua | nessuno documentato | no, solo documentazione |
| Cutter | 2.5.0 | GPL-3.0 | GUI sopra rizin | no |

L'edizione Free di Binary Ninja decompila solo x86, x86-64, ARMv7 e AArch64 e non ha API. IDA Free non ha IDAPython, né SDK, né `idalib`, e il suo decompilatore gira nel cloud. Ogni affermazione su questi due strumenti in questa lezione viene dalla loro documentazione e dalle note di rilascio, e la figura li segna come non eseguiti.

## La pipeline del decompilatore, fase per fase

Cifuentes diede un nome alle fasi nel 1994: analisi sintattica, analisi semantica, generazione del codice intermedio, generazione del grafo del flusso di controllo, analisi del flusso dati, analisi del flusso di controllo e generazione del codice. Le divise in un front end dipendente dalla macchina, una parte centrale indipendente da macchina e linguaggio, e un back end dipendente dal linguaggio. Ogni decompilatore da allora mantiene quella forma e rinomina le parti. La tabella qui sotto dà le otto fasi che questa lezione usa e il nome che ogni strumento dà loro. La figura mostra la stessa tabella con le colonne degli strumenti selezionabili.

| Fase | Ghidra | Binary Ninja | Hex-Rays / IDA | radare2 | rizin | angr |
|---|---|---|---|---|---|---|
| Loader | `ElfLoader`, `MachoLoader`, `PeLoader`; `.ldefs` sceglie il linguaggio | `BinaryView`, `BinaryViewType` | modulo loader (`LDSC`) | RBin (`rabin2`) | RzBin (`rz-bin`) | CLE (`cle.Loader`, `main_object`) |
| Disassemblaggio | `Disassembler`; SLEIGH `.slaspec` compilato in `.sla`; analizzatori "Disassemble Entry Points", "Function Start Search" | plugin di architettura; Recursive Descent, poi fasi di scansione lineare | modulo di processore (`ana.cpp`, `emu.cpp`, `out.cpp`); code di autoanalisi; FLIRT | plugin RArch verso `RAnalOp`; `aa`, `aaa`, `af` | plugin RzAnalysis; `aa`, `aaa`, `af` | blocchi Capstone; ricerca degli inizi di funzione di `CFGFast` |
| Recupero del CFG | "Generate Basic Blocks and the CFG"; `BlockGraph`; "Decompiler Switch Analysis" | `Function`, `BasicBlock`; fase "Control Flow Graph (CFG) Analysis" | `mbl_graph_t`, pronto a `MMAT_LOCOPT` | `afb`, `agf`, `aab` | `afb`, `agf`, `aab` (Nucleus) | `CFGFast`, `CFGEmulated`; `kb.functions`; IRSB |
| Lifting | "Generate Raw P-code"; Varnode in `ram`, `register`, `const`, `unique` | Lifted IL, LLIL, Mapped MLIL, MLIL | microcode (`minsn_t`, `mop_t`); `MMAT_GENERATED` | ESIL (`asm.esil`, `ae`) | RzIL (`aoi`, `aez`) | VEX (`pyvex.lift`, IRSB), poi AIL |
| SSA | `Heritage`, `ActionHeritage`; `MULTIEQUAL`, `INDIRECT` | LLIL SSA, MLIL SSA, HLIL SSA; `HLIL_VAR_PHI` | nessuna SSA con nome; flusso dati use-def da `MMAT_GLBOPT1` a `3` | nessuna; ESIL è fatto per l'emulazione | nessuna; RzIL è fatto per l'emulazione | `_stage_transform_to_ssa_level0` e `level1`; `SeqNodeDephication` |
| Flusso dati e tipi | `ActionDeadCode`, `ActionInferTypes`, il pool di `Rule`; prototipo da `.cspec` | propagazione di costanti MLIL, variabili e tipi; `analyzeReturns` | "Transform microcode"; `MMAT_CALLS`, `MMAT_GLBOPT`, `MMAT_LVARS`; TIL | `afv`, `afc`, `aaft`; emulazione ESIL | `afv`, `afc`, `aft` | `CallingConventionAnalysis`, `VariableRecoveryFast`, `Typehoon` |
| Strutturazione | `CollapseStructure`; `BlockIf`, `BlockWhileDo`, `BlockSwitch`, `BlockGoto` | `HLIL_IF`, `HLIL_WHILE`, `HLIL_SWITCH`; AST a `root` | "Generate ctree"; analisi strutturale; regioni goto | `pdc`; `pdd` (r2dec); `pdg` (r2ghidra) | `pdg` (rz-ghidra); jsdec | `RegionIdentifier`; `RecursiveStructurer` con `SAILRStructurer` |
| Emissione | "Emit Final C Tokens"; `PrintC`, `ActionNameVars`, `ActionSetCasts` | rendering HLIL; Pseudo C, Pseudo Rust, Pseudo Python | "Beautify ctree; Print ctree"; `cfunc_t` | testo di `pdc`, `pdd`, `pdg` | testo di `pdg` | `CStructuredCodeGenerator`; `codegen.text` |

### Loader

Il loader analizza il contenitore, mappa le sezioni e legge simboli e rilocazioni. In un oggetto rilocabile nulla ha ancora un indirizzo, quindi il loader ne sceglie uno. radare2 e rizin mappano il file a `0x08000000`, il che mette `.text` a `0x08000040` perché la sezione inizia all'offset di file `0x40`. CLE colloca `.text` a `0x400000`. L'`ElfLoader` di Ghidra lo colloca a `0x100000`. `llvm-objdump` stampa offset di sezione e nessuna base.

I loader differiscono anche sulle rilocazioni. Ghidra le elabora all'importazione, e CLE le applica. radare2 stampa un avviso quando apre l'oggetto: le rilocazioni non sono state applicate, e `bin.relocs.apply=true` lo cambia. Ciò che un loader fa con le rilocazioni decide cosa può vedere ogni fase successiva, e ne vedrai l'effetto nella jump table di `-O0` più avanti.

### Disassemblaggio

La lezione 33 ha costruito entrambi i metodi. Ogni strumento della tabella tranne `llvm-objdump` esegue la discesa ricorsiva e poi aggiunge una ricerca degli inizi di funzione. La documentazione di Binary Ninja nomina le fasi in ordine: Recursive Descent, Call Target Analysis, CFG Analysis come "linear disassembly of the unknown regions" e Tail Call Analysis. Ghidra esegue i suoi analizzatori per priorità, con "Disassemble Entry Points" e "Function Start Search" all'inizio. IDA mantiene code di autoanalisi, ciascuna con una priorità, e firme FLIRT per il codice di libreria. `CFGFast` di angr documenta quattro fonti di inizi di funzione: simboli, una scansione dei prologhi, destinazioni di chiamata e una scansione completa dei byte rimanenti. Quest'ultima fonte è dove angr inventa funzioni nel padding.

### Recupero del CFG

Ogni strumento taglia i blocchi come ha fatto la lezione 33, con una differenza che misurerai. angr chiude un blocco a una `call`, perché il suo IRSB è un blocco a ingresso singolo e uscite multiple e una chiamata è un'uscita. Ghidra, radare2 e rizin proseguono attraverso una chiamata. Su `grade_label` a `-O0`, che chiama `grade`, angr riporta 2 blocchi e gli altri tre ne riportano 1. Le istruzioni sono le stesse.

### Lifting

Binary Ninja definisce il lifting come "translating from a lower level language to an intermediate language considered higher". Le IR differiscono per lo scopo. P-code e VEX sono stati costruiti per l'analisi e la decompilazione. ESIL e RzIL sono stati costruiti per l'emulazione, e nessuno dei due ha una fase SSA. Il microcode di Hex-Rays parte come codice in stile RISC con 72 opcode e attraversa livelli di maturità da `MMAT_GENERATED` a `MMAT_LVARS`. Binary Ninja porta in Lifted IL, poi riduce i flag a condizioni in LLIL, e MLIL "translates registers and memory accesses into variables". La sezione successiva mette quattro di queste IR fianco a fianco su una istruzione.

### SSA

La tesi di Van Emmerik elenca ciò che la SSA offre a un decompilatore: propagazione delle espressioni, identificazione di parametri e valori di ritorno senza assumere un'ABI, analisi della preservazione, analisi dei tipi come problema di flusso dati sparso e analisi di salti e chiamate indirette. Ghidra chiama la sua costruzione SSA `Heritage` e aggiunge due operazioni che esistono solo nel grafo, `MULTIEQUAL` per la phi e `INDIRECT` per gli effetti collaterali. Binary Ninja espone una forma SSA a ogni livello di IL. angr ha due fasi SSA dentro `Clinic`. Hex-Rays non nomina una forma SSA e usa un flusso dati use-def nelle sue passate di ottimizzazione globale. ESIL e RzIL non ne hanno.

### Flusso dati e tipi

Il ciclo principale di semplificazione di Ghidra esegue "Eliminate Dead Code", "Propagate Local Types" e "Perform Term Rewriting" finché nulla cambia, con la riscrittura svolta da un pool di oggetti `Rule`. Hex-Rays trasforma il microcode, rileva gli argomenti delle chiamate a `MMAT_CALLS` e alloca le variabili locali a `MMAT_LVARS`. angr esegue `CallingConventionAnalysis`, `VariableRecoveryFast` e `Typehoon`, una implementazione dell'inferenza di tipo polimorfica di Noonan, Loginov e Cok. La lezione 41 riguarda questa fase.

### Strutturazione

`CollapseStructure` di Ghidra cerca sottografi che corrispondono a una struttura, li riduce a un solo nodo e, quando si blocca, rimuove un arco e lo segna come non strutturato. Hex-Rays riduce il CFG a `if`, `while`, `do` e `switch` e lascia il resto come regioni goto. angr identifica regioni a ingresso singolo e uscita singola e le struttura con `SAILRStructurer` per impostazione predefinita, con `PhoenixStructurer` e `DreamStructurer` come alternative. La lezione 34 ha scritto a mano uno strutturatore.

### Emissione

Ghidra emette token C tramite `PrintC` con un pretty-printer di Oppen dopo `ActionNameVars` e `ActionSetCasts`. Hex-Rays abbellisce e stampa il ctree. Binary Ninja rende HLIL come Pseudo C, Pseudo Rust o Pseudo Python. angr restituisce `codegen.text`. radare2 stampa `pdc`, `pdd` o `pdg`.

## Una istruzione in quattro IR

Prendi `48 83 ec 10`, `subq $0x10, %rsp`. Decodificala su carta con le regole della lezione 33.

1. `48` è REX con `W = 1`. L'operando è a 64 bit.
2. `83` è l'opcode aritmetico del gruppo 1 con un immediato a 8 bit. Il campo reg di ModRM sceglie l'operazione.
3. `ec` è ModRM `11 101 100`. `mod = 11` è la forma a registro. `reg = 101` è `/5`, cioè `sub`. `r/m = 100` è `%rsp`.
4. `10` è l'immediato, 16.

A quattro lifter sono stati dati quei quattro byte. Le fixture contengono i comandi esatti e il testo completo.

L'ESIL di radare2 6.2.4 è una sola stringa separata da virgole di 30 token:

```text
16,0x8000000000000000,-,!,16,rsp,-=,63,$o,^,of,:=,63,$s,sf,:=,$z,zf,:=,$p,pf,:=,64,$b,cf,:=,4,$b,af,:=
```

È una macchina a stack. `16,rsp,-=` sottrae sul posto. Ogni flag viene poi scritto con un operatore interno: `$o` overflow, `$s` segno, `$z` zero, `$p` parità, `$b` prestito (borrow).

L'RzIL di rizin 0.9.1 è una S-expression con 14 effetti `set`:

```text
(seq (set op1 (var rsp)) (set op2 (bv 64 0x10)) (set sub (- (var op1) (var op2))) (set rsp (var sub))
     (set _result (var sub)) (set pf (! (lsb (let _val (cast 8 false (var _result)) ...))))
     (set zf (is_zero (var _result))) (set sf (msb (var _result))) ... (set cf (|| ...)) (set of (|| ...)) (set af (|| ...)))
```

Ogni flag è un'espressione booleana su bitvector. Il solo flag di parità è un `let` a quattro livelli.

Il P-code dalla specifica SLEIGH `x86:LE:64:default` tramite pypcode 4.0.1 sono nove operazioni dopo l'`IMARK`:

```text
CF = RSP < 0x10
OF = sborrow(RSP, 0x10)
RSP = RSP - 0x10
SF = RSP s< 0x0
ZF = RSP == 0x0
unique[58300:8] = RSP & 0xff
unique[58400:1] = popcount(unique[58300:8])
unique[58500:1] = unique[58400:1] & 0x1
PF = unique[58500:1] == 0x0
```

Trasferimenti fra registri con temporanei nello spazio `unique`. I flag sono calcolati all'istruzione, subito (eagerly), e `CF` e `OF` sono calcolati prima che la sottrazione sovrascriva `RSP`.

Il VEX di pyvex 10.0.3 sono sette istruzioni dopo l'`IMark`:

```text
t2 = GET:I64(offset=48)
t0 = Sub64(t2,0x0000000000000010)
PUT(offset=144) = 0x0000000000000008
PUT(offset=152) = t2
PUT(offset=160) = 0x0000000000000010
PUT(offset=168) = 0x0000000000000000
PUT(offset=48) = t0
```

Non compare alcun flag. VEX nomina i registri con il loro offset nello stato dell'ospite, e l'offset 48 è `rsp`. Gli offset da 144 a 168 sono `cc_op`, `cc_dep1`, `cc_dep2` e `cc_ndep`. Il lifter memorizza il codice operazione 8, che è la sottrazione a 64 bit, e i due operandi. Un salto successivo che legge un flag lo calcola dal thunk. È per questo che `pcode.writesFlags` è true e `vex.computesFlags` è false nel rapporto dell'harness, ed è per questo che VEX è il più corto dei quattro.

Gli stessi quattro lifter su `48 63 c7`, `movslq %edi, %rax`, la prima istruzione di `grade` a `-O1`, danno 5 token ESIL (`32,edi,~,rax,=`), 1 `set` RzIL, 1 operazione P-code (`RAX = sext(EDI)`) e 4 istruzioni VEX. Nessun lifter scrive un flag, perché l'istruzione non ne ha. L'elenco di Ghidra per quella istruzione, catturato tramite lo script headless, stampa la stessa operazione come `(register, 0x0, 8) INT_SEXT (register, 0x38, 4)`: l'offset di registro 0 è `RAX`, l'offset `0x38` è `RDI`, e le dimensioni sono 8 e 4 byte.

`83 f9 04`, `cmpl $0x4, %ecx`, dal controllo dei limiti in `grade`, dà 30 token ESIL, 13 effetti `set` RzIL, 10 operazioni P-code e 7 istruzioni VEX con `cc_op` 7, la sottrazione a 32 bit. Nulla scrive `%ecx`. Le due larghezze di sottrazione che incontrerai in VEX sono 7 per 32 bit e 8 per 64 bit, e il traduttore che costruisci porta quella tabella.

## Quattro basi di indirizzo per una funzione

Prima che l'harness possa confrontare qualcosa deve essere coerente con se stesso su dove sta una funzione. Fai l'aritmetica una volta a mano per `grade` in `ledger-x86_64-O1.o`.

| Strumento | Indirizzo di `.text` | Indirizzo di `grade` | Offset |
|---|---|---|---|
| `llvm-objdump` | `0x0` | `0x10` | `0x10 - 0x0 = 0x10` |
| radare2, rizin | `0x08000040` | `0x08000050` | `0x08000050 - 0x08000040 = 0x10` |
| angr | `0x400000` | `0x400010` | `0x400010 - 0x400000 = 0x10` |
| Ghidra | `0x100000` | `0x100010` | `0x100010 - 0x100000 = 0x10` |

La tabella dei simboli dice che `grade` sta a `.text + 0x10` con dimensione 46. Ogni strumento concorda una volta tolta la base. L'harness legge la base da ogni cattura: `iSj` in radare2 e rizin, la voce di sezione `.text` nella cattura di angr, il blocco di memoria `.text` nella cattura di Ghidra e zero per la scansione. Il test `test_every_tool_places_grade_at_offset_0x10_from_its_own_base` fissa questo fatto.

## Dove gli strumenti concordano e dove si dividono

L'harness in `code/main.py` legge le catture, riduce ogni indirizzo e confronta. Questi sono i numeri che riporta, e i test ne asseriscono ciascuno.

### Il caso di accordo: ledger a -O1

Quattro funzioni, 56 istruzioni nella scansione, 54 dentro i simboli e 2 nel padding. Ogni strumento riporta gli stessi inizi di istruzione in ogni funzione: 9, 14, 13 e 18. I quattro costruttori di grafo riportano 3, 3, 5 e 4 blocchi e 2, 3, 5 e 4 archi, e gli insiemi di archi sono identici, coppia per coppia, in radare2, rizin, angr e Ghidra. I cinque blocchi e i cinque archi di `total` sono quelli che la lezione 33 ha disegnato a mano.

L'unica differenza è nel padding. I 3 byte fra le funzioni (`66 90` dopo `grade`, `90` dopo `total`) sono decodificati dalla scansione, che non ha motivo di fermarsi, e da angr, che crea `sub_40003e` e `sub_40005f` senza simbolo. radare2, rizin e Ghidra non ne rivendicano nessuno.

### Il caso vettorizzato: ledger a -O2

`total` ha 41 istruzioni in 10 blocchi con 13 archi, in ciascuno dei quattro costruttori di grafo. Il ciclo SSE2 e il ciclo scalare del resto della lezione 33 sono tagliati allo stesso modo ovunque. angr aggiunge di nuovo due funzioni nel padding.

### La jump table: grade a -O0

Qui gli strumenti si dividono, e la divisione è la lezione.

| Strumento | Blocchi | Archi | Cosa dice la cattura |
|---|---|---|---|
| radare2 | 3 | 2 | il blocco a `0x62` non ha successori; i byte da `0x76` a `0x9a` non vengono mai raggiunti; mancano 8 inizi di istruzione |
| rizin | 8 | 11 | il blocco a `0x62` porta uno `switch_op` con 5 case e 4 destinazioni distinte |
| angr | 8 | 7 | i blocchi dei case esistono, e il trasferimento a `0x62` va a un nodo di destinazione non risolvibile |
| Ghidra | 9 | 12 | l'etichetta `switchD` a `0x74` divide il blocco; quattro flussi `COMPUTED_JUMP` verso `0x76`, `0x7f`, `0x88`, `0x91` |

Tutti e quattro hanno decodificato le stesse 33 istruzioni quando le hanno raggiunte. radare2 si è fermato a `jmp rax` e ha lasciato 36 byte non rivendicati, e l'harness chiama quell'intervallo codice mancato. rizin e Ghidra hanno trovato le quattro destinazioni distinte che la lezione 33 ha letto dalle cinque rilocazioni in `.rela.rodata`. angr elenca i blocchi dei case dentro `grade` e comunque non ha alcun arco dal blocco del salto verso di essi; la sua cattura registra il trasferimento a `0x62` come diretto a un nodo di destinazione non risolvibile, e il suo decompilatore ha stampato un `goto` calcolato. Ghidra ha un blocco e un arco in più di rizin per lo stesso flusso di controllo perché la sua analisi dello switch ha messo un'etichetta sul `jmp rax` e il modello dei blocchi inizia un nuovo blocco a un'etichetta.

Il grafo della lezione 33 aveva 8 blocchi e 11 archi. rizin lo riproduce esattamente. Il punto è vedere che 9 e 11 e 7 e 2 non sono quattro misure del codice trovato. Sono quattro risposte a quanto lontano uno strumento ha seguito un salto indiretto e dove ha scelto di tagliare.

### Dati nel codice: sweep-trap

`lookup` è di 24 byte con i 4 byte di tabella `31 c0 90 48` a `0x10`. La scansione riporta 8 inizi di istruzione in quell'intervallo. L'harness elenca le sue differenze rispetto alla maggioranza: inizi in più a `0x10`, `0x12` e `0x13`, e un inizio mancante a `0x14`. È l'`addq $0x1, %rax` della lezione 33 con un byte di anticipo. radare2, rizin e Ghidra riportano 6 inizi, 2 blocchi, 1 arco, e lasciano da `0x10` a `0x14` non rivendicato. angr riporta gli stessi 2 blocchi e 1 arco per `lookup` e poi inventa `sub_400010` sui byte della tabella: 2 istruzioni in un blocco di 4 byte che termina a `0x14`, dove inizia il secondo blocco di `lookup`, quindi il byte REX a `0x13` non appartiene ad alcuna istruzione. L'ultimo riscontro dell'harness per questo oggetto è che nessun costruttore di grafo decodifica da `0x10` a `0x14`, quindi quei byte stanno dentro una funzione e sono dati.

### Inventato e mancato, per strumento

Sui quattro oggetti l'harness nomina 9 funzioni che angr inventa senza simbolo, ognuna nel padding o sulla tabella trappola. Nomina un intervallo che radare2 manca, i 36 byte dei case di `grade` a `-O0`. Nomina 9 intervalli che la scansione lineare decodifica e che nessun costruttore di grafo tratta come codice: gli otto vuoti di padding più la tabella trappola. Non nomina alcuna funzione mancata in nessuno strumento.

## Tre decompilatori su grade

Tre degli strumenti catturati emettono testo simile a C per `grade` a `-O1`. Il sorgente è `switch (score / 10)` con cinque case, compilato in un controllo dei limiti e una tabella di valori di ritorno.

Ghidra 12.1.4:

```c
uint grade(int param_1)
{
  uint uVar1;
  uint uVar2;

  uVar2 = param_1 / 10 - 6;
  uVar1 = -(param_1 >> 0x1f) ^ (uint)((ulong)((long)param_1 * 0x66666667) >> 0x3f);
  if (uVar2 < 5) {
    uVar1 = *(uint *)(&DAT_001000b4 + (ulong)uVar2 * 4);
  }
  return uVar1;
}
```

angr 10.0.3:

```c
extern unsigned int g_4000b4[4];

unsigned int grade(int a0)
{
    unsigned int v1;  // ecx
    unsigned int v2;  // eax

    v1 = (unsigned int)((long long)(a0 * 1717986919) >> 0x22) + (unsigned int)(a0 * 1717986919 >> 63) - 6;
    v2 = 0;
    if (v1 <= 4)
        v2 = g_4000b4[v1];
    return v2;
}
```

radare2 6.2.4, `pdc`:

```c
void sym.grade (int64_t arg1) {
    rax = edi
    rax = rax * 0x66666667
    rcx = rax
    rcx >>= 0x22
    rax >>>= 0x3f
    ecx += eax
    ecx += 0xfffffffa
    eax = 0
    v = ecx - 4
    if (((unsigned) v) <= 0) {
        eax = ecx
        rcx = rip
        eax = dword [rcx + rax*4]
    }
    return
}
```

Leggi i tre confrontandoli con la pipeline. La riscrittura dei termini di Ghidra ha ripiegato la moltiplicazione per `0x66666667` e lo shift di 34 in `param_1 / 10`, che è l'idioma della lezione 34. angr ha portato in IR gli stessi byte e ha lasciato l'aritmetica come `a0 * 1717986919 >> 0x22`. Il `pdc` di radare2 è emulazione ESIL più sintassi pseudo: nomi di registri, nessuna variabile, nessun tipo, e il controllo dei limiti stampato come `<= 0` dopo una sottrazione senza segno. Ghidra ha tipizzato il load dalla tabella tramite `DAT_001000b4`; angr ha dichiarato `g_4000b4[4]`, quattro elementi dove il sorgente ne ha cinque. Né Ghidra né angr hanno recuperato l'enumerazione dei case, perché a `-O1` nei byte non resta alcuno switch. A `-O0`, dove la jump table esiste, Ghidra ha stampato `switch(param_1 / 10)` con i case da 6 a 10 e un default, e angr ha stampato un `goto` calcolato.

rizin non ha un proprio decompilatore, e la cattura registra che `pdc` lì non esiste. L'HLIL di Binary Ninja e il ctree di Hex-Rays sono i due output che questa lezione non ha potuto catturare.

## Costruiscilo

Esegui la demo:

```bash
cd phases/13-tools-and-protocols/37-the-reverse-engineering-landscape
python3 code/main.py
npx tsx code/main.ts
```

L'output è un solo rapporto JSON. Si apre con le versioni degli strumenti registrate al momento della cattura e con gli strumenti presenti sulla tua macchina, che potrebbero essere tutti assenti. Poi, per ciascuno dei quattro oggetti, dà le estensioni dei simboli, i vuoti di padding, la base usata da ogni strumento, gli inizi di funzione che ogni strumento ha trovato o inventato e, per ogni funzione, l'accordo sugli inizi di istruzione, i conteggi di blocchi, i conteggi di archi e gli archi che mancano a ogni strumento. Termina con il bilancio dei byte per strumento, le note degli strumenti stessi, un elenco di riscontri in frasi semplici e la sezione IR: l'output del traduttore per le tre istruzioni accanto ai conteggi misurati sui lift catturati.

Forma attesa:

```json
{
  "captureTools": {"llvm-objdump": "Apple LLVM version 17.0.0", "radare2": "radare2 6.2.4 ...", "rizin": "rizin 0.9.1 ...", "angr": "10.0.3", "ghidra": "12.1.4"},
  "localTools": {"radare2": "absent", "...": "..."},
  "fixtures": {
    "ledger-x86_64-O0.o": {
      "bases": {"llvm-objdump": "0x0", "radare2": "0x8000040", "angr": "0x400000", "ghidra": "0x100000", "...": "..."},
      "functions": {"grade": {"blocks": {"radare2": 3, "rizin": 8, "angr": 8, "ghidra": 9}, "edges": {"radare2": 2, "rizin": 11, "angr": 7, "ghidra": 12}, "...": "..."}},
      "findings": ["radare2 never reaches bytes 0x76-0x9a inside grade that the other graph builders decode", "..."]
    }
  },
  "ir": {"translator": [{"text": "subq $0x10, %rsp", "flags": {"pcodeLike": "eager", "vexLike": "thunk"}, "...": "..."}], "observed": {"...": "..."}}
}
```

Leggi `code/main.py` in quest'ordine:

1. `read_text_symbols()` legge le intestazioni di sezione e i simboli `STT_FUNC` di `.text`. La tabella dei simboli è l'unica verità di riferimento che l'harness ha, e `TextSection.gaps()` ne ricava il padding.
2. `parse_objdump()`, `parse_r2_family()`, `parse_angr()` e `parse_ghidra()` trasformano ciascuno una cattura in un `ToolView`: una base, le istruzioni come offset verso lunghezza e una `FunctionView` per funzione con blocchi, archi e l'eventuale testo decompilato. Ogni parser conosce il vocabolario di uno strumento e nient'altro.
3. `majority()` e `ranges()` sono i due helper che ogni confronto usa.
4. `function_report()` confronta gli inizi di istruzione con la maggioranza dei costruttori di grafo, poi i conteggi dei blocchi, poi gli insiemi di archi, ed elenca cosa manca a ogni strumento.
5. `byte_report()` contabilizza ogni byte come codice dentro un simbolo, padding, non rivendicato, inventato o mancato, e nomina i byte dentro i simboli che nessun costruttore di grafo decodifica.
6. `findings()` li trasforma in frasi, e `compare()` assembla un rapporto per oggetto.
7. `decode_small()`, `to_pcode_like()` e `to_vex_like()` sono il traduttore: tre codifiche in forma di registro, uno stile eager, uno stile thunk.
8. `observed_ir()` misura i lift catturati, e `figure_data()` assembla la linea del tempo, la tabella delle fasi e le evidenze che la figura mostra.

Esistono altri tre comandi. `python3 code/main.py compare FIXTURE.o` stampa il rapporto di un oggetto. `python3 code/main.py ir 4883ec10` stampa le due forme del traduttore per una istruzione. `python3 code/main.py figure-data` stampa i dati incorporati nella figura.

Le catture sono state fatte una volta da `code/fixtures/capture_tools.py`, che registra ogni comando e versione in `captures.json`. L'harness e i test non avviano mai uno strumento. Se hai gli strumenti, esegui lo script di cattura per aggiornare i file, e leggi il README delle fixture per l'ambiente che richiede.

## Usalo

Usa l'harness su un nuovo oggetto in quest'ordine.

1. Compila tu l'oggetto e conserva il comando del compilatore. Leggi la sua tabella dei simboli prima di aprire qualsiasi strumento, così sai quante funzioni ci sono e dove sta il padding.
2. Cattura ogni strumento una volta in modalità headless. Conserva l'output grezzo e il comando esatto accanto all'oggetto. Un disaccordo che non puoi rileggere non è un riscontro.
3. Controlla la base. Scegli una funzione e conferma che ogni strumento la colloca allo stesso offset dopo che hai sottratto il suo indirizzo di `.text`. Se uno non lo fa, fermati e scopri cosa ha caricato quello strumento.
4. Confronta prima gli inizi di istruzione. Se i costruttori di grafo discordano qui, il resto del confronto riguarda la decodifica e non l'analisi.
5. Confronta blocchi e archi, e leggi le note di ogni strumento prima di giudicare un conteggio. Uno `switch_op`, un `COMPUTED_JUMP` o un nodo di destinazione non risolvibile spiega la maggior parte delle differenze.
6. Contabilizza i byte. Il padding che uno strumento rivendica è un'euristica al lavoro. I byte di simbolo che uno strumento lascia sono una visita interrotta. I byte di simbolo che nessun costruttore di grafo rivendica sono dati.
7. Scrivi quali strumenti non hai eseguito. Una descrizione dalla documentazione è utile ed è un tipo di evidenza diverso da una cattura.

## Laboratorio interattivo

### Laboratorio A: una funzione, quattro basi

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/37-the-reverse-engineering-landscape/code
python3 -q
```

Esegui:

```python
from main import *
views = load_views("ledger-x86_64-O1.o")
{tool: hex(view.base) for tool, view in views.items()}
{tool: hex(view.functions["grade"].start + view.base) for tool, view in views.items()}
```

Scrivi i quattro indirizzi grezzi prima di eseguire la seconda riga e controllali con la tabella di questa lezione. Poi sostituisci `grade` con `grade_label` e calcola a mano dove sta in Ghidra.

### Laboratorio B: la jump table da quattro lati

```python
report = compare("ledger-x86_64-O0.o")
report["functions"]["grade"]["blocks"]
report["functions"]["grade"]["edgesMissingPerTool"]["radare2"]
report["notes"]["rizin"]
report["notes"]["ghidra"]
report["bytes"]["radare2"]["misses"]
```

Conta gli archi che mancano a radare2 e associa ciascuno a una riga dell'elenco `-O0` della lezione 33. Poi leggi la nota di Ghidra e trova l'etichetta `switchD` nella cattura di Ghidra.

### Laboratorio C: flag eager contro un thunk

```python
translate("48 83 ec 10")["pcodeLike"]
translate("48 83 ec 10")["vexLike"]
translate("83 f9 04")["vexLike"]
{row["name"]: (row["pcode"]["ops"], row["vex"]["statements"]) for row in observed_ir()["instructions"]}
```

Trova la costante `cc_op` in entrambi gli output e spiega perché una è 8 e l'altra 7. Poi prova `translate("48 01 c8")` e leggi il `TranslateError`.

### Laboratorio D: la trappola sotto cinque strumenti

```python
report = compare("sweep-trap.o")
report["functions"]["lookup"]["instructionStarts"]
report["bytes"]["dataInsideSymbols"]
report["functionStarts"]["angr"]
```

Decodifica su carta i byte `31 c0 90 48 83 c0 01` come farebbe una scansione, poi come farebbe una discesa dopo il `jmp`. Associa i tuoi due elenchi agli inizi in più e mancanti che l'harness riporta.

## Laboratorio pratico

Aggiungi una quinta cattura ed estendi l'harness.

Requisiti:

- Scegli uno strumento che questa lezione non ha catturato e che puoi eseguire sulla tua macchina: `objdump` di GNU, LIEF con Capstone, una sessione di Binary Ninja Free esportata a mano o Ghidra con un diverso insieme di analizzatori. Cattura il suo output su tutti e quattro gli oggetti con il comando esatto e la versione in `captures.json`.
- Scrivi un parser che trasforma la cattura in un `ToolView` con la base dello strumento, le istruzioni, le funzioni, i blocchi dove lo strumento li ha e gli archi dove li ha.
- Aggiungi lo strumento a `TOOLS` e, se costruisce un grafo, a `DESCENT_TOOLS`. Esegui la demo e leggi cosa è cambiato negli insiemi di maggioranza.
- Scrivi un test che asserisce i conteggi dei blocchi dello strumento su `ledger-x86_64-O1.o` e un test che asserisce cosa fa con la tabella trappola.
- Scrivi un paragrafo per la lezione che dica, con le parole dello strumento stesso, come chiama il loader, il disassemblatore e il CFG.

Il successo significa che `python3 code/main.py` riporta il nuovo strumento in `captureTools`, ogni funzione in `ledger-x86_64-O1.o` mantiene `allDescentToolsAgree` true, e i riscontri per `sweep-trap.o` dicono cosa ha fatto il nuovo strumento con i byte da `0x10` a `0x14`.

## Artefatto della lezione

Questa lezione include `outputs/skill-the-reverse-engineering-landscape.md`. Usalo per eseguire più strumenti su un oggetto che hai compilato, ridurre i loro indirizzi a una sola base e riportare, per funzione, dove concordano su inizi di istruzione, blocchi e archi, e quali byte ogni strumento inventa o manca. Richiede catture con comandi e versioni registrati, una tabella dei simboli letta dal file e una dichiarazione di quali strumenti sono stati descritti solo dalla documentazione.

## Verificalo

Esegui la demo e la suite deterministica:

```bash
cd phases/13-tools-and-protocols/37-the-reverse-engineering-landscape
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

La verifica dovrebbe dimostrare che:

- il lettore ELF trova quattro simboli di funzione in `ledger-x86_64-O1.o` con dimensioni 16, 46, 31 e 63, e due vuoti di padding
- le catture della scansione contengono 86, 56, 84 e 11 istruzioni per i quattro oggetti
- radare2 e rizin riportano le stesse istruzioni, gli stessi blocchi e gli stessi archi su `ledger-x86_64-O1.o`, e solo radare2 ha il testo di `pdc`
- angr segna `sub_40003e` e `sub_40005f` come funzioni senza simbolo
- i blocchi di Ghidra per `total` sono i cinque blocchi della lezione 33 e i suoi flussi di chiamata non sono archi del grafo
- ogni strumento colloca `grade` all'offset `0x10` dopo aver tolto la sua base
- ogni strumento concorda su ogni inizio di istruzione in ogni funzione di `ledger-x86_64-O1.o`
- i quattro costruttori di grafo riportano lì 3, 3, 5, 4 blocchi e 2, 3, 5, 4 archi, con insiemi di archi identici
- `total` a `-O2` ha 10 blocchi e 13 archi in ogni costruttore di grafo
- `grade` a `-O0` ha 3, 8, 8 e 9 blocchi e 2, 11, 7 e 12 archi in radare2, rizin, angr e Ghidra, con le ragioni nelle note di ciascuno strumento
- `grade_label` a `-O0` è un solo blocco ovunque tranne in angr, che chiude un blocco alla chiamata
- angr inventa una funzione per ogni vuoto di padding più una sulla tabella trappola, e nessun altro strumento inventa o manca una funzione
- la scansione guadagna gli inizi `0x10`, `0x12`, `0x13` e perde `0x14` sulla trappola, e nessun costruttore di grafo decodifica da `0x10` a `0x14`
- i riscontri nominano l'intervallo mancato in radare2 e ogni funzione inventata in angr
- il manifest registra una versione e un comando per tutti i 21 file di cattura
- tre strumenti decompilano `grade`, e solo Ghidra ripiega l'idioma della divisione
- il traduttore scrive CF, OF, SF, ZF, PF subito in uno stile e un thunk `cc_op` nell'altro, non scrive alcun registro per `cmp` e nessun flag per `movslq`
- il traduttore rifiuta forme di memoria, altri opcode, bit REX aggiuntivi e lunghezze sbagliate
- i numeri `cc_op` 8 e 7 del traduttore sono uguali a quelli nel VEX catturato
- i lift catturati danno 9, 1, 10 operazioni P-code e 7, 4, 7 istruzioni VEX per le tre istruzioni
- la linea del tempo va dal 1973 al 2026 in ordine, la pipeline ha otto fasi e sei strumenti con un termine in ogni cella, e i due strumenti chiusi sono segnati come non eseguiti
- la figura interattiva incorpora gli stessi dati che produce l'harness

## Modalità di guasto in produzione

| Guasto | Cosa dice il rapporto superficiale | Cosa deve dimostrare l'harness |
|---|---|---|
| Indirizzi grezzi da strumenti diversi | "gli strumenti discordano su dove sia grade" | un solo offset dopo aver tolto ogni base, verificato su una funzione |
| Conteggio dei blocchi come misura del codice trovato | "Ghidra ha trovato più codice" | gli stessi inizi di istruzione, con il blocco in più spiegato da un'etichetta |
| Uno strumento come oracolo | "objdump mostra che i byte della tabella sono istruzioni" | la scansione è lineare; tre costruttori di grafo lasciano i byte non rivendicati |
| Funzioni di padding contate come scoperte | "angr ha trovato sette funzioni in più" | ognuna sta in un vuoto di padding o su dati, e nessuna ha un simbolo |
| Una visita interrotta riportata come codice morto | "i quattro blocchi dei case sono irraggiungibili" | 36 byte mancati da uno strumento e raggiunti da tre |
| Conteggi di archi confrontati senza le note | "rizin e Ghidra discordano su grade" | le stesse quattro destinazioni calcolate, una divisione in più a un'etichetta |
| L'aritmetica di un decompilatore letta come il programma | "la funzione moltiplica per 1717986919" | l'idioma della lezione 34, ripiegato da uno strumento e lasciato da un altro |
| Uno strumento chiuso descritto come se fosse stato eseguito | "Binary Ninja riporta cinque blocchi" | la figura e la tabella lo segnano come solo documentazione |
| Catture senza comandi | "abbiamo eseguito radare2" | il manifest con versione, comando e data per ogni file |
| Una IR senza flag letta come un lift con perdita | "VEX ha scartato i flag" | il thunk in `cc_op`, `cc_dep1`, `cc_dep2`, valutato al salto |

## Regola operativa

Cattura ogni strumento una volta con il suo comando e la sua versione, riduci ogni indirizzo a una sola base e confronta gli inizi di istruzione prima dei blocchi e i blocchi prima degli archi. Contabilizza ogni byte come rivendicato, padding, dati o mancato. Leggi la nota di uno strumento prima di giudicare il suo conteggio, e dì quali strumenti hai solo letto.

## Letture consigliate

- [Cifuentes, "Reverse Compilation Techniques", PhD thesis, QUT (1994)](https://eprints.qut.edu.au/36820/)
- [Cifuentes and Gough, "Decompilation of Binary Programs", Software: Practice and Experience (1995)](https://doi.org/10.1002/spe.4380250706)
- [Van Emmerik, "Static Single Assignment for Decompilation", PhD thesis, University of Queensland (2007)](https://espace.library.uq.edu.au/view/UQ:158682)
- [Schwartz, Lee, Woo, Brumley, "Native x86 Decompilation Using Semantics-Preserving Structural Analysis and Iterative Control-Flow Structuring" (USENIX Security 2013)](https://www.usenix.org/conference/usenixsecurity13/technical-sessions/presentation/schwartz)
- [Yakdan et al., "No More Gotos" (NDSS 2015)](https://www.ndss-symposium.org/ndss2015/ndss-2015-programme/no-more-gotos-decompilation-using-pattern-independent-control-flow-structuring-and-semantics/)
- [Basque et al., "Ahoy SAILR! There is No Need to DREAM of C" (USENIX Security 2024)](https://www.usenix.org/conference/usenixsecurity24/presentation/basque)
- [Andriesse et al., "An In-Depth Analysis of Disassembly on Full-Scale x86/x64 Binaries" (USENIX Security 2016)](https://www.usenix.org/conference/usenixsecurity16/technical-sessions/presentation/andriesse)
- [Flake, "Structural Comparison of Executable Objects" (DIMVA 2004)](https://dl.gi.de/items/7f573931-cb51-49ef-a12c-0452a9fb0ea4)
- [Maranzano and Bourne, "A Tutorial Introduction to ADB", Bell Labs (1977)](http://squoze.net/UNIX/v7/files/doc/18_adb.pdf)
- [Stallman, KTH lecture on GDB entering distribution (30 October 1986)](https://www.gnu.org/philosophy/stallman-kth.html)
- [Hex-Rays, "IDA: celebrating 30 years of binary analysis innovation"](https://hex-rays.com/blog/ida-celebrating-30-years-of-binary-analysis-innovation)
- [Guilfanov, "Decompiler internals: microcode", Recon Brussels 2018 (slides)](https://www.recon.cx/2018/brussels/resources/slides/RECON-BRX-2018-Decompiler-internals-microcode.pdf)
- [Hex-Rays, microcode view and maturity levels](https://docs.hex-rays.com/core/decompiler/how-tos/microcode-view)
- [Hex-Rays, IDA 9.4 release notes](https://docs.hex-rays.com/release-notes/9_4)
- [Hex-Rays, IDA Free](https://hex-rays.com/ida-free)
- [Ghidra releases (12.1.4)](https://github.com/NationalSecurityAgency/ghidra/releases)
- [Ghidra P-code reference](https://github.com/NationalSecurityAgency/ghidra/blob/master/GhidraDocs/languages/html/pcoderef.html)
- [Ghidra decompiler source, main work flow and Action classes](https://github.com/NationalSecurityAgency/ghidra/tree/master/Ghidra/Features/Decompiler/src/decompile/cpp)
- [Ghidra analyzeHeadless README](https://github.com/NationalSecurityAgency/ghidra/blob/master/Ghidra/RuntimeScripts/support/analyzeHeadlessREADME.md)
- [Binary Ninja, BNIL overview](https://docs.binary.ninja/dev/bnil-overview.html)
- [Binary Ninja, "Architecture Agnostic Function Detection in Binaries" (2017)](https://binary.ninja/2017/11/06/architecture-agnostic-function-detection-in-binaries.html)
- [Binary Ninja, batch processing and headless licences](https://docs.binary.ninja/dev/batch.html)
- [Binary Ninja 6.0 "Krypton" release post](https://binary.ninja/2026/09/03/binary-ninja-6.0-krypton.html)
- [Binary Ninja Free](https://binary.ninja/free/)
- [radare2 book, ESIL](https://book.rada.re/emulation/esil.html)
- [radare2 book, decompilers](https://book.rada.re/arch/decompile.html)
- [radare2 releases (6.2.4)](https://github.com/radareorg/radare2/releases)
- [rizin, RzIL design notes](https://github.com/rizinorg/rizin/blob/dev/doc/rzil.md)
- [rizin releases (0.9.1)](https://github.com/rizinorg/rizin/releases)
- [Announcing Rizin (8 December 2020)](https://rizin.re/posts/announcing-rizin/)
- [Cutter releases (2.5.0)](https://github.com/rizinorg/cutter/releases)
- [angr documentation, CFG recovery](https://docs.angr.io/en/latest/analyses/cfg.html)
- [angr documentation, the decompiler and its analysis passes](https://docs.angr.io/en/latest/analyses/decompiler.html)
- [angr documentation, intermediate representation (VEX)](https://docs.angr.io/en/latest/advanced-topics/ir.html)
- [angr on PyPI (10.0.3)](https://pypi.org/project/angr/)
- [pypcode on PyPI](https://pypi.org/project/pypcode/)
- [llvm-objdump command guide](https://llvm.org/docs/CommandGuide/llvm-objdump.html)
- [GNU objdump manual](https://sourceware.org/binutils/docs/binutils/objdump.html)
- [LIEF documentation](https://lief.re/doc/stable/index.html)
- [Capstone releases](https://github.com/capstone-engine/capstone/releases)
- [BinDiff releases (v8, open source)](https://github.com/google/bindiff/releases/tag/v8)
- [Diaphora](https://github.com/joxeankoret/diaphora)
- [Hopper Disassembler downloads](https://www.hopperapp.com/download.html)
- [Compiler Explorer](https://github.com/compiler-explorer/compiler-explorer)
- [LLDB announced as an LLVM subproject (2010)](https://blog.llvm.org/2010/06/new-lldb-debugger.html)
- [Boomerang decompiler](https://boomerang.sourceforge.net/)
- [Tan et al., "LLM4Decompile" (EMNLP 2024)](https://aclanthology.org/2024.emnlp-main.203/)
- [Gao et al., "DecompileBench" (Findings of ACL 2025)](https://aclanthology.org/2025.findings-acl.1194/)
- [Liu, Raff, Micinski, "When LLM Decompilers Recompile More and Preserve Less" (2026)](https://arxiv.org/abs/2609.05370)
