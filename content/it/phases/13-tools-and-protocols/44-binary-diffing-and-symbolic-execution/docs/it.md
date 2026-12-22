# Binary diffing ed esecuzione simbolica: abbinare funzioni e risolvere per gli input

> Un abbinamento tra due funzioni è un'affermazione fatta da una firma con una certa qualità, e un input risolto è un modello di una condizione di percorso; questa lezione costruisce entrambi e li controlla con radiff2, Ghidra, angr e z3.

**Type:** Build
**Languages:** Python, C, x86-64 assembly, Java (one Ghidra script)
**Prerequisites:** Phase 13 · 33 (disassembly and control flow), 34 (lifting to pseudocode), 36 (rebuild and prove equal)
**Time:** ~150 minutes

## Obiettivi di apprendimento

- Costruire cinque firme di funzione a partire da un oggetto e dal suo listato: byte esatti, byte con i campi di relocation mascherati, sequenza di mnemonici, forma del flow graph e nome del simbolo.
- Eseguire un matcher greedy a stadi in stile BinDiff, in cui una firma produce un abbinamento solo quando è unica su entrambi i lati, e registrare lo stadio e la qualità dietro ogni abbinamento.
- Riprodurre il caso in cui due funzioni con byte identici falliscono un correlatore di byte sulle immagini caricate e lo superano dopo il masking, con l'aritmetica di relocation che spiega i quattro byte cambiati.
- Riprodurre i rapporti di similarità di radiff2 a partire dalla distanza di Levenshtein e spiegare perché un rapporto compare solo quando il confronto usa gli 82 byte che radare2 ha raggiunto.
- Enumerare i percorsi di una funzione su una piccola IR, portare una condizione per percorso e risolvere ogni foglia per gli input con una ricerca limitata.
- Misurare l'esplosione dei percorsi su un ciclo con limite simbolico e confrontare conteggi, classi e modelli con angr 10.0.3 e z3 5.1.0.

## Il problema

Hai ricompilato `ledger.c` con `-O2` e hai chiesto a un agent se qualcosa fosse cambiato rispetto alla build `-O1`. L'agent ha eseguito un differ e ha riferito che `grade` era stata modificata, perché i suoi byte differiscono nei due programmi caricati. Poi ha speso il suo budget per spiegare un cambiamento che non esiste. I 46 byte di `grade` sono identici nei due file oggetto. Il differ ha confrontato le immagini dopo la relocation, e `.rodata` si trova 0x70 byte più avanti nel programma `-O2`, quindi uno spostamento in `grade` è cresciuto di 0x70.

Lo stesso pomeriggio hai chiesto quale punteggio fa restituire 4 a `grade`. L'agent ha letto lo pseudocodice e ha risposto "90". È una risposta. La funzione restituisce 4 per ogni punteggio da 90 a 109, e la domanda non aveva un limite, quindi la risposta dell'agent era un campione dove ti serviva un insieme.

Entrambi i fallimenti nascono dallo stesso vuoto. Un abbinamento e un input risolto sono ciascuno un'affermazione con un metodo dietro. Questa lezione costruisce i due metodi in Python con la sola libreria standard e affianca gli strumenti di produzione. Dove strumenti e codice concordano hai due derivazioni. Dove non concordano hai un indirizzo, un byte o un limite da guardare.

```figure
re-44-matches-and-paths
```

## Una firma di funzione è un'affermazione con una qualità

Flake ha inquadrato il binary diffing nel 2004 come la costruzione di un isomorfismo tra gli insiemi di funzioni di due eseguibili simili. Dullien e Rolles lo hanno esteso nel 2005 ai basic block e alle istruzioni. La pagina dei concetti di BinDiff descrive la strategia che ne è uscita. Calcola un attributo per ogni funzione su entrambi i lati. Un valore che compare esattamente una volta per lato è un abbinamento. Un valore che compare più di una volta è ambiguo e viene approfondito con l'attributo successivo dentro quella classe di equivalenza. Un valore senza controparte resta non abbinato. Dopo ogni passata, i chiamanti e i chiamati dei nuovi abbinamenti formano piccoli insiemi in cui l'attributo successivo ha buone probabilità di essere unico, e il processo si ripete con l'attributo seguente.

Ogni algoritmo di abbinamento porta una qualità. La pagina valuta come molto buoni l'hash matching dei byte grezzi della funzione e il name hash matching, come buoni l'indice MD del flow graph e il prime signature matching (ogni mnemonico un piccolo numero primo, prodotto sull'intera funzione), come medio le string reference, e come scarsi il conteggio dei cicli o la sequenza degli indirizzi. La confidenza di un abbinamento è la qualità media degli algoritmi che lo hanno prodotto, pesata da una sigmoide. La similarità di una funzione è circa il 25% di archi del flow graph abbinati, il 15% di basic block abbinati, il 10% di istruzioni abbinate e il 50% la differenza nell'indice MD del flow graph, moltiplicati per la confidenza.

Questa lezione tiene cinque di quegli attributi e la regola che conta: unico su entrambi i lati o nessun abbinamento. Scarta l'indice MD, perché la pagina dei concetti lo nomina senza una formula, e usa al suo posto una semplice sequenza dei gradi. Le etichette di qualità restano, perché un abbinamento vale quanto il più debole dei fatti che lo hanno prodotto.

## Cinque firme da un record di funzione

Il differ legge due cose per oggetto. L'ELF dà byte, dimensioni dei simboli e record `.rela.*`. Il listato `llvm-objdump -d` dà confini delle istruzioni e mnemonici, e la lezione 33 ha dimostrato che un decoder è uguale a quel listato su ogni istruzione di questi oggetti. `function_record()` controlla che i byte di ogni istruzione elencata siano uguali ai byte dell'oggetto a quell'indirizzo e solleva un errore altrimenti. Un listato obsoleto è una fixture cambiata.

Prendi `grade` in `ledger-x86_64-O1.o`. Il simbolo dice offset 0x10 e dimensione 46, quindi il record copre da 0x10 a 0x3e ed esclude il `nop` di due byte che allinea la funzione successiva.

La firma dei byte esatti è lo SHA-256 dei 46 byte. La firma dei byte mascherati azzera prima ogni campo di relocation. C'è un solo campo: il record `R_X86_64_PC32 .rodata+0x10` all'offset 0x36, largo quattro byte, lo spostamento del `leaq (%rip), %rcx` a 0x33. In un oggetto RELA quei quattro byte contengono già zero, quindi le due firme concordano su ogni funzione di ogni oggetto qui. La maschera esiste per la sezione successiva.

La firma dei mnemonici calcola l'hash della sequenza di 14 mnemonici:

```text
movslq imulq movq sarq shrq addl addl xorl cmpl ja movl leaq movl retq
```

La firma della forma del flow graph viene dai basic block e dagli archi tipizzati della lezione 33, limitati ai blocchi raggiungibili dall'entry. `grade` a `-O1` ha tre blocchi e tre archi. Il blocco 0x10 termina con `ja 0x3d` con un arco taken e un arco fallthrough, il blocco 0x31 cade in 0x3d, e 0x3d ritorna. La sequenza dei gradi elenca (in, out) per blocco in ordine, quindi la firma si legge `3b 3e [0/2,1/1,2/0]`. Per `grade` a `-O0` il record risolve il salto indiretto attraverso le cinque voci `.rela.rodata` esattamente come ha fatto la lezione 33, il che dà otto blocchi e undici archi con quattro archi `table`.

La firma del nome è il nome del simbolo. È il fatto più forte quando esiste e non vale nulla quando la build è stripped.

Un altro campo viaggia insieme per il caso della patch più avanti. Quando una funzione ha una relocation `lea` in `.rodata`, un controllo dei limiti e un load indicizzato, `referenced_table()` legge la tabella come ha fatto la lezione 36: il `cmpl $0x4` prima di `ja` dà cinque voci e il load `movl (%rcx,%rax,4), %eax` dà quattro byte ciascuna. Per `grade` a `-O1` la tabella a `.rodata+0x14` si legge `1, 2, 3, 4, 4`.

## Il matcher greedy

`match_functions()` esegue gli stadi in ordine. Per ogni stadio raggruppa le funzioni ancora non abbinate di ciascun lato in base alla firma di quello stadio e accetta ogni valore che ha esattamente una funzione per lato. L'abbinamento registra lo stadio, la qualità dello stadio, ogni altra firma che concorda e un rapporto di similarità.

```python
for stage in order:
    for signature, candidates in left_groups.items():
        partners = right_groups.get(signature, [])
        if len(candidates) != 1 or len(partners) != 1:
            continue
        a, b = candidates[0], partners[0]
        agreeing = [s.id for s in STAGES if a.signatures()[s.id] == b.signatures()[s.id]]
        matches.append(Match(a, b, stage, agreeing, radare2_ratio(a.raw, b.raw), data_equal))
```

L'ordine della lezione esegue prima i quattro stadi strutturali e per ultimo i nomi, così gli stadi strutturali vengono messi alla prova e i nomi li valutano dopo. Per `-O1` contro `-O2`:

| Function | Stage | Agreeing signatures | Similarity |
|---|---|---|---|
| `percent_change` | exact bytes | all five | 1.000 |
| `grade` | exact bytes | all five | 1.000 |
| `total` | name | name only | 0.171 |
| `grade_label` | exact bytes | all five | 1.000 |

`total` è passata da 31 byte e 13 istruzioni a 140 byte e 41 istruzioni, perché clang ha vettorizzato il ciclo con SSE2 e ha tenuto un ciclo scalare per il resto. La sua forma è passata da cinque blocchi e cinque archi a dieci blocchi e tredici archi. Nulla di strutturale sopravvive, e solo il simbolo collega i due.

Per `-O0` contro `-O1` lo stesso ordine produce un abbinamento sbagliato:

| Function at -O0 | Matched at -O1 | Stage | Names agree |
|---|---|---|---|
| `percent_change` | `grade_label` | flow-graph shape | no |
| `grade` | `grade` | name | yes |
| `total` | `total` | name | yes |
| `grade_label` | unmatched | | |

`percent_change` a `-O0` è un diamante di quattro blocchi: un entry che si dirama su `before == 0`, due rami e un join che ritorna. La sua sequenza dei gradi è `0/2, 1/1, 1/1, 2/0`. `grade_label` a `-O1` ha `grade` inlined e lo stesso diamante attorno al controllo dei limiti. La forma è unica su entrambi i lati e la regola la accetta. L'etichetta di qualità media è l'avvertimento, e lo stadio dei nomi, eseguito dopo, la contraddice. L'abbinamento falso consuma anche `grade_label` a destra, quindi le vere coppie `percent_change` e `grade_label` restano non abbinate.

L'ordine di BinDiff esegue il name matching come secondo stadio quando esistono nomi reali, e `BINDIFF_ORDER` nel codice fa lo stesso. Con quell'ordine tutte e quattro le funzioni `-O0` si abbinano alle loro versioni `-O1` per nome, che è il risultato riportato da Ghidra più avanti. La lezione tiene entrambi gli ordini nella demo, così il fallimento è visibile. Una forma di flow graph di quattro nodi è la forma di ogni `if` ed `else` che si ricongiungono prima del return.

## Byte identici, operando rilocato

Ghidra applica le relocation quando importa un oggetto. Il suo correlatore di byte confronta quindi le immagini caricate, e la lezione 36 mascherava i campi di relocation per questo motivo. `load_image()` riproduce l'import. Percorre le sezioni allocate nell'ordine degli header, allinea ciascuna al suo `sh_addralign` e le dispone a partire da 0x100000. Poi applica ogni record: `S + A - P` scritto come valore con segno a 32 bit per `R_X86_64_PC32` e `R_X86_64_PLT32`, `S + A` a 64 bit per `R_X86_64_64`.

Il layout concorda con Ghidra 12.1.4 su ogni inizio di sezione in entrambi i programmi, cosa che la suite di test verifica rispetto all'output catturato di Version Tracking:

| Section | `-O1` program | `-O2` program |
|---|---|---|
| `.text` | 0x100000, 159 bytes | 0x100000, 271 bytes |
| `.rodata` | 0x1000a0 | 0x100110 |
| `.rodata.str1.1` | 0x1000f0 | 0x100160 |

`.text` è più lunga di 112 byte a `-O2`, la crescita di `total`, quindi `.rodata` inizia 0x70 byte più avanti. `grade` sta a 0x100010 in entrambi i programmi. Il suo `leaq` all'offset 0x33 ha il campo di spostamento a 0x36 e termina a 0x3a. L'addendo di relocation 0x10 più il solito 4 porta la tabella a `.rodata+0x14`.

Nell'immagine `-O1`: `0x1000a0 + 0x14 - 0x10003a = 0x7a = 122`. Nell'immagine `-O2`: `0x100110 + 0x14 - 0x10003a = 0xea = 234`. I byte del campo sono `7a 00 00 00` in un'immagine ed `ea 00 00 00` nell'altra. Un byte su 46 differisce, il rapporto di Levenshtein è 0.978 e lo stadio dei byte esatti fallisce. Lo stadio dei byte mascherati azzera il campo e passa. `grade_label` si è spostata dello stesso 0x70 della sua tabella, quindi i suoi spostamenti sono rimasti uguali e passa sui byte esatti in entrambe le viste.

Ghidra riporta la stessa divisione. Su `-O1` contro `-O2`, Exact Function Bytes Match ha trovato `percent_change` e `grade_label`, Exact Function Instructions Match ha trovato quelle due più `grade`, ed Exact Function Mnemonics Match ha trovato le stesse tre. Il correlatore di istruzioni maschera gli operandi, il che copre lo spostamento. La vista immagine della lezione dà abbinamenti di byte esatti per esattamente le due funzioni che il correlatore di byte di Ghidra ha trovato e concordanza di byte mascherati per esattamente le tre che ha trovato il suo correlatore di istruzioni. La suite di test verifica entrambe le uguaglianze.

`compare_functions` di rea 6.5.0 confronta riga per riga il testo del provider. Sulla dimensione assembly allega la limitazione "relocation normalization is unavailable". Il loader e la maschera di questa lezione forniscono quella normalizzazione.

## Cosa misura radiff2

radare2 6.2.4 include `radiff2`. Con `-AC` analizza entrambi i file e stampa una riga per funzione: dimensione e indirizzo a sinistra, MATCH o UNMATCH, un rapporto, e dimensione e indirizzo a destra. Le righe catturate per i nostri oggetti:

| Pair | `percent_change` | `grade` | `total` | `grade_label` |
|---|---|---|---|---|
| `-O0` vs `-O1` | UNMATCH 0.130435 | UNMATCH 0.426829 | UNMATCH 0.106061 | UNMATCH 0.269841 |
| `-O1` vs `-O2` | MATCH 1.000000 | MATCH 1.000000 | UNMATCH 0.171429 | MATCH 1.000000 |
| `-O1` vs `-O1` | MATCH 1.000000 | MATCH 1.000000 | MATCH 1.000000 | MATCH 1.000000 |

Il rapporto nel sorgente di radare2 è `1 - distance / max(len_a, len_b)`, dove la distanza è la distanza di Levenshtein tra le due impronte di funzione e un'impronta è la concatenazione dei basic block della funzione in ordine di indirizzo. La soglia di abbinamento è 0.7. `radare2_ratio()` in `code/main.py` implementa la stessa formula sui byte grezzi della funzione e riproduce 0.130435, 0.106061, 0.269841 e 0.171429 a sei decimali.

Non riproduce 0.426829 per `grade` a `-O0`. Sui 118 byte della funzione il rapporto è 0.296610. radare2 stampa `118` nella colonna della dimensione. La sua impronta è più corta. Senza relocation applicate non può risolvere la jump table, quindi la sua analisi raggiunge il blocco di entrata, il blocco che termina con `jmpq *%rax`, il caso default e il return: 82 byte, gli stessi 82 che la plain recursive descent della lezione 33 rivendicava. La distanza di Levenshtein tra quegli 82 byte e i 46 byte a `-O1` è 47, e `1 - 47/82 = 0.426829`. Con `-e bin.relocs.apply=true` radare2 trova tutti i 118 byte e stampa 0.288136, che è uguale al rapporto della lezione sulle immagini rilocate, dove i quattro byte di spostamento differiscono dai campi zero dell'oggetto. Due strumenti concordano solo quando confrontano gli stessi byte, e la colonna della dimensione non dice quali byte siano entrati.

`-O` limita l'impronta ai byte degli opcode e azzera gli operandi. I rapporti `-O0` contro `-O1` salgono a 0.239130, 0.512195, 0.303030 e 0.523810, e `total` a `-O1` contro `-O2` sale a 0.192857. Esistono anche distanze sull'intero file: `-s` (Myers) riporta similarità 0.956 e distanza 162 tra i due oggetti, `-ss` (Levenshtein) 0.927 e 137. Quei numeri includono header, tabelle dei simboli e sezioni di relocation e non dicono nulla sulle funzioni.

## I correlatori di Version Tracking di Ghidra

Lo strumento Version Tracking di Ghidra abbina un programma sorgente a un programma di destinazione con dei correlatori. I correlatori di funzione sono Exact Function Bytes Match, Exact Function Instructions Match (operandi mascherati), Exact Function Mnemonics Match e Duplicate Function Instructions Match (1:N e N:M). I correlatori di dati sono Exact, Duplicate e Similar Data Match. I correlatori di simboli abbinano i nomi esattamente, come duplicati o per similarità. I correlatori di riferimenti usano gli abbinamenti accettati per trovarne altri. Le funzioni devono essere definite nel programma di destinazione, e la lunghezza minima della funzione è per default di 10 byte. Auto Version Tracking esegue Exact Symbol Name, Exact Data, Exact Function Bytes, Exact Function Instructions, Exact Function Mnemonics, Duplicate Function Instructions, poi un correlatore di riferimenti, e crea abbinamenti impliciti per quelli accettati. Un correlatore BSim è stato aggiunto nella 11.2.

La lezione ha catturato i correlatori in modalità headless. `capture_ghidra_vt.sh` importa i tre oggetti in un progetto ed esegue `ListVersionTrackingMatches.java`, un breve script che estende `AbstractGhidraVersionTrackingScript`, apre i programmi sorgente e di destinazione per percorso, esegue i sei correlatori non di riferimento nell'ordine di Auto Version Tracking e stampa una riga per blocco, funzione, correlatore e abbinamento. Ogni numero di questa sezione viene da quei due file di testo.

| Correlator | `-O0` to `-O1` | `-O1` to `-O2` |
|---|---|---|
| Exact Symbol Name Match | 4 functions | 4 functions, 5 data items (`labels.rel`, `.L.str.1` to `.L.str.4`) |
| Exact Data Match | 0 | 0 |
| Exact Function Bytes Match | 0 | 2 (`percent_change`, `grade_label`) |
| Exact Function Instructions Match | 0 | 3 (adds `grade`) |
| Exact Function Mnemonics Match | 0 | 3 |
| Duplicate Function Instructions Match | 0 | 0 |

Ogni funzione è cambiata tra `-O0` e `-O1`, quindi si sono abbinati solo i nomi, che è il risultato che il matcher della lezione dà nell'ordine di BinDiff. Ogni abbinamento ha stampato similarità 1.000 e confidenza 10.000. La pagina di aiuto descrive i correlatori esatti come similarità 1.0 e confidenza 1.0, quindi la scala della confidenza stampata è una questione aperta che questa lezione registra e non risolve.

Program Differences, sotto Tools, è un'altra cosa. Confronta due programmi con lo stesso spazio di indirizzi su byte, etichette, code unit, riferimenti, commenti e funzioni a indirizzi uguali. È un diff allineato per indirizzo e non abbina nulla che si sia spostato.

## Diaphora e Binary Ninja, dalla loro documentazione

Diaphora è un plugin di IDA Pro, rilasciato per la prima volta nel 2015 e alla versione 3.4.2 al 2026-08-18. È AGPL-3.0 dalla 2.0 e richiede IDAPython, quindi gira in IDA Home o IDA Pro e non in IDA Free. Esporta ogni database in SQLite ed esegue le sue euristiche come query SQL. Ogni euristica ha un nome, una categoria Best, Partial o Unreliable, un tipo di rapporto e flag opzionali come SAME_CPU o SLOW. I nomi nel sorgente attuale somigliano agli stadi di questa lezione, ma sono più numerosi: Bytes hash, Same address and mnemonics, Same cleaned assembly, Mnemonics small-primes-product, Same nodes, edges, loops and strongly connected components, Topological sort hash e fuzzy hash dello pseudocodice che richiedono il decompilatore Hex-Rays. Le sue note di rilascio mostrano la storia della taratura: le euristiche lente girano solo sotto le 2,000 funzioni circa, e "Same graph" è stata spostata nella categoria unreliable. Quello spostamento è il diamante di quattro blocchi di questa lezione, visto su larga scala.

Binary Ninja 6.0, rilasciato il 2026-09-03, ha aggiunto Binary Similarity come framework con provider e resolver. Include BinDiff come provider strutturale e WARP per abbinamenti esatti di funzione che tollerano operandi rilocabili, e la sua guida dice di usare WARP quando le funzioni coincidono a parte le istruzioni rilocabili e BinDiff quando restano strutturalmente collegate dopo la ricompilazione. La funzionalità è solo nell'edizione Ultimate. Binary Ninja non ha qui un'installazione tramite package manager e non è stato eseguito, quindi questo paragrafo viene dalla sua documentazione e da nient'altro.

BinDiff stesso è open source dal 2023-09-25 con licenza Apache-2.0, con la v8 come ultima release. Richiede un disassemblatore e il plugin BinExport, che supporta IDA Pro 9.4 o successivo, Binary Ninja e Ghidra. Il percorso gratuito per chi impara è Ghidra più BinExport più la riga di comando di BinDiff. La lezione non l'ha eseguito, e il suo Laboratorio pratico ti chiede di farlo.

## Stesso codice, costante diversa

La lezione 36 ha conservato una ricostruzione candidata di `grade` la cui tabella ha 3 come ultima voce, dove l'originale ha 4. `grade_case10_wrong.o` ha gli stessi 46 byte di codice di `grade` a `-O1`. Il matcher li accoppia sui byte esatti con tutte le firme concordi. Il controllo della tabella referenziata legge `1, 2, 3, 4, 4` attraverso una relocation e `1, 2, 3, 4, 3` attraverso l'altra e riporta `dataEqual: false`. Le altre tre funzioni `-O1` restano non abbinate a sinistra, perché l'oggetto candidato contiene una sola funzione.

Questa è la forma della patch analysis. Un differ di funzioni che si ferma ai byte dice che nulla è cambiato. L'Exact Data Match di Ghidra e il string-reference matching di BinDiff esistono per lo stesso motivo. La versione della lezione è piccola: per ogni coppia abbinata, confronta i byte a cui puntano le relocation di ciascuna funzione, con il conteggio ricavato dal controllo dei limiti e la larghezza dal load.

## Esecuzione simbolica: percorsi, condizioni, solver

King ha descritto l'esecuzione simbolica nel 1976. Gli input diventano simboli. Ogni istruzione aggiorna uno store simbolico. Ogni diramazione aggiunge una condizione al percorso, e un solver decide se il percorso è fattibile e produce un input concreto che lo segue. Una funzione con diramazioni diventa un albero di percorsi, e una foglia è un return con una condizione allegata.

Baldoni, Coppa, D'Elia, Demetrescu e Finocchi hanno fatto una rassegna del campo nel 2018. La loro sezione 5 indica l'esplosione dei percorsi come costo centrale: un esecutore può fare fork a ogni diramazione, quindi il numero di stati può crescere in modo esponenziale nel numero di diramazioni, e un ciclo il cui limite dipende da un input simbolico dà un insieme illimitato di percorsi. Le mitigazioni che elencano sono potare i percorsi irrealizzabili risolvendo a ogni diramazione, i riassunti per funzioni e cicli, il merging degli stati e la sotto-approssimazione. L'esecuzione concolica esegue il programma in modo concreto e simbolico insieme, registra le condizioni lungo l'esecuzione concreta, ne nega una e chiede al solver l'input successivo. DART (2005), CUTE (2005) e SAGE (2008) sono i sistemi più noti.

KLEE (Cadar, Dunbar, Engler, OSDI 2008) è una macchina virtuale simbolica su bitcode LLVM, quindi il suo input è l'output di `clang -emit-llvm` e non un binario. Include un modello di ambiente POSIX e una libreria di replay. Sui 89 programmi GNU coreutils ha raggiunto l'84.5% di copertura delle righe contro il 67.7% dei test degli sviluppatori e ha trovato 56 bug gravi. KLEE 3.2 è stato rilasciato il 2025-12-23 con licenza NCSA, con LLVM 16 raccomandato.

angr lavora sui binari. `angr.Project` contiene un loader CLE che mappa l'oggetto e applica le relocation, un lifter che trasforma un blocco in IR VEX (`block.vex`) con pypcode come alternativa, e una factory per gli stati. Un `SimState` contiene registri, memoria e un solver. Un `SimulationManager` avanza stash di stati chiamati `active`, `deadended`, `found`, `avoided` ed `errored`, e `explore(find=..., avoid=...)` lo avvolge. A ogni passo i motori girano in ordine: failure, syscall, hook, unicorn per i dati concreti e VEX come ripiego. claripy è il front end del solver sopra Z3, e in angr 10.0 è un'implementazione Rust inclusa, importata come `from angr import claripy`. angr 10.0.3 è stato caricato il 2026-10-10, è BSD-2-Clause e richiede Python 3.12 o successivo. Z3 5.1.0, rilasciato il 2026-08-16 con licenza MIT, è il solver dietro angr, Triton e il backend opzionale di KLEE.

## Un piccolo esecutore sulla IR della lezione 34

L'esecutore in `code/main.py` usa una piccola IR con le forme di istruzione della lezione 34: `Assign`, `Branch`, `Jump`, `Return`, più il terminatore `Switch` che il Laboratorio pratico della lezione 34 richiedeva. Le espressioni sono `Const`, `Var`, `Bin` con una larghezza, `Cast`, `Load` da una tabella concreta con nome e `Not`. Le quattro funzioni fixture sono sollevate a mano al livello che la lezione 34 raggiunge dopo la semplificazione, dove la moltiplicazione per `0x66666667` è diventata `score / 10`, e ogni blocco IR elenca gli indirizzi delle istruzioni da cui proviene. `check_ir_against_listing()` verifica che gli indirizzi coprano il listato della funzione esattamente una volta.

`grade` a `-O0` in quella IR:

```text
0x30: local_8 = score; local_10 = score / 10 - 6; if (local_10 >u 4) goto 0x9a else 0x62
0x62: switch local_10 -> 0x91, 0x88, 0x7f, 0x76, 0x76
0x76: local_4 = 4; goto 0xa1        0x7f: local_4 = 3; goto 0xa1
0x88: local_4 = 2; goto 0xa1        0x91: local_4 = 1; goto 0xa1
0x9a: local_4 = 0                    0xa1: return local_4
```

I target dello switch vengono da `jump_table_targets()`, la stessa aritmetica di relocation della lezione 33, quindi la IR legge la fixture.

`execute()` tiene una worklist di stati di percorso. Uno stato ha il blocco corrente, la traccia dei blocchi, la lista delle condizioni e un ambiente che associa ogni variabile a un'espressione sugli input. `Assign` sostituisce l'ambiente nella sorgente e memorizza il risultato. `Branch` sostituisce nella condizione, poi interroga il solver due volte: una con la condizione aggiunta, una con la sua negazione. Un lato che il solver non può soddisfare viene scartato, ed è la potatura eager che la rassegna descrive. `Switch` raggruppa le voci della tabella per target e fa fork una volta per ogni target distinto con la disgiunzione delle uguaglianze delle voci, che è il modo in cui angr tratta anche un target di salto simbolico. `Return` sostituisce nel valore e chiude la foglia. Una traccia più lunga del limite di passi marca il percorso come troncato e lo ferma.

Segui a mano il percorso fino a `return 4`. L'entry assegna `local_10 = score / 10 - 6`. La condizione del branch `local_10 >u 4` è falsa su questo percorso, quindi la lista delle condizioni contiene `!(score / 10 - 6 >u 4)`. Le voci 3 e 4 dello switch puntano entrambe a 0x76, quindi il fork verso 0x76 aggiunge `score / 10 - 6 == 3 || score / 10 - 6 == 4`. Il blocco 0x76 assegna `local_4 = 4`, salta a 0xa1, e il return si sostituisce in `4`. La foglia è la coppia di quella condizione e quel valore.

Il solver è `BoundedSearch`. Tiene un dominio finito per input, enumera il prodotto dei domini e valuta ogni vincolo con la semantica del C: wraparound a 32 bit, divisione con troncamento, confronti con e senza segno e shift aritmetici o logici. Una divisione per zero o un indice di tabella fuori dalla tabella fa fallire il vincolo a quell'assegnazione. Per `score` da -200 a 1200 i cinque percorsi di `grade` costano 44,460 valutazioni e pochi millisecondi. Risolvere ogni foglia per l'insieme di input dà:

| Leaf | Returns | Condition | Scores in the bound |
|---|---|---|---|
| 0x76 | 4 | `!(q >u 4) && (q == 3 \|\| q == 4)` | 90 to 109, 20 inputs |
| 0x7f | 3 | `!(q >u 4) && q == 2` | 80 to 89, 10 inputs |
| 0x88 | 2 | `!(q >u 4) && q == 1` | 70 to 79, 10 inputs |
| 0x91 | 1 | `!(q >u 4) && q == 0` | 60 to 69, 10 inputs |
| 0x9a | 0 | `q >u 4` | 1,351 inputs, the rest of the bound |

`q` sta per `score / 10 - 6`. Le stesse classi escono da `grade` a `-O1`, dove la IR ha due percorsi, il percorso della tabella che restituisce `lookup_14[q]` e il percorso di default che restituisce 0, e la domanda diventa un vincolo sul valore restituito, perché non c'è un blocco case da raggiungere. La tabella `lookup_14` è letta dal `.rodata` dell'oggetto a 0x14.

Il limite è il confine del metodo. Una ricerca limitata è completa dentro il suo dominio e muta fuori. Tra -200 e 1200 nessun punteggio da 60 a 109 restituisce 0 e nessun punteggio da 110 in su restituisce un valore diverso da zero. z3 dimostra entrambe le cose per tutti i 2^32 punteggi, e la sezione successiva mostra dove i due metodi restituiscono testimoni diversi.

## L'esplosione dei percorsi misurata

`total` a `-O1` è il ciclo della lezione 33: un test su `count`, un corpo del ciclo che somma `values[rdx]` e incrementa `rdx`, e un `jne` all'indietro verso il corpo finché `rdx != rcx`. Nella IR `rcx` è `zext64(count)` e `rdx` parte da 0. Ogni passaggio attraverso l'arco all'indietro fa fork su `rdx != count` con `rdx` costante, quindi il percorso per `count = c` esegue il corpo `c` volte ed esce. Con `count` limitato da 0 a 2 l'esecutore trova 3 percorsi. Da 0 a 4 ne trova 5, e da 0 a 8 ne trova 9. Ogni percorso restituisce la somma triangolare del suo conteggio: (0, 0), (1, 1), (2, 3), fino a (8, 36). angr riporta 3, 5 e 9 stati deadended e le stesse nove coppie conteggio-somma a tutti e tre i livelli di ottimizzazione, compreso `-O2`, il cui ciclo vettoriale richiede un conteggio di almeno 8 e quindi non cambia mai il numero di percorsi in questo intervallo.

Senza limite l'esecutore non finisce mai, perché ogni numero di iterazioni è un percorso fattibile in più. Il tetto della lezione di 24 blocchi per percorso, eseguito con `count` fino a 64, restituisce 22 percorsi, ne tronca 2 e non avvia mai gli altri 41 dei 65 che esistono. Il report fornisce questi tre numeri. Cresce anche il costo della risoluzione: 33 valutazioni con limite 2, 115 con 4, 531 con 8 e 6,900 per l'esecuzione con tetto.

## angr e z3 sulle stesse domande

`capture_angr.py` ha eseguito angr 10.0.3 sui tre oggetti. CLE ha caricato ogni oggetto rilocabile con il backend ELF a 0x400000, ha applicato 13 relocation per `-O0` e 8 per gli altri e ha risolto i quattro simboli. Per `grade` con un argomento simbolico a 64 bit, `run()` si è concluso con 5 stati deadended a `-O0` e 2 a `-O1` e `-O2`, in 0.475, 0.408 e 0.318 secondi. Aggiungendo `eax == v` a ogni stato deadended e chiedendo al solver il minimo e il massimo con segno si sono ottenuti 60–69, 70–79, 80–89 e 90–109 per `v` da 1 a 4 a ogni livello, e da -2147483648 a 2147483647 per 0. Entrambi i controlli incrociati erano unsat.

La forma reach-a-block ha usato CFGFast su `grade` a `-O0`, che elenca gli otto blocchi trovati dalla lezione 33, poi `explore(find=0x400076)` per il blocco che memorizza 4. Ha trovato uno stato con tre ancora attivi in 0.47 secondi, con minimo 90 e massimo 109 sull'argomento e campioni 91, 93, 94, 97 e 101.

Per `percent_change`, due stati deadended con i vincoli `before[31:0] != 0` e `before[31:0] == 0`. Chiedendo allo stato non nullo `eax == 50` si è ottenuto `before = 21055744, after = 332315210` a `-O0`, `40566804, 834296877` a `-O1` e `-24484867, 993934694` a `-O2`. La ricerca limitata in -16..16 risponde `before = -10, after = -15`. z3, posta la stessa domanda sul listato della lezione 34, risponde `before = -25092599, after = 305712160`. La suite di test valuta tutte e cinque le coppie con l'evaluator della IR e ciascuna dà 50. Un modello dimostra che un input esiste. Non è l'input, e tre strumenti corretti ne hanno dati tre diversi.

`capture_z3.py` modella il listato `-O1` di `grade` in bit-vector a 32 bit con la moltiplicazione, i due shift e la tabella, e pone altre quattro domande. Il listato differisce dallo `switch` sorgente per qualche punteggio a 32 bit: unsat in 0.068 secondi, quindi la funzione compilata è uguale al sorgente su tutti i 2^32 input. Il listato differisce dalla ricostruzione a soglie della lezione 36: sat al punteggio 706346536, dove `score / 10` è 70634653 e lo switch cade nel default mentre le soglie restituiscono 4. La stessa differenza ristretta a 0..109: unsat, ed è per questo che la griglia della lezione 36 non poteva vederla. Per `percent_change`, `before == 3` con risultato -133 è sat con `after = 1073741823`, la cella di overflow della lezione 36, e la ricerca limitata trova un secondo testimone dentro il suo dominio, `after = -1`, dove `(-1 - 3) * 100 / 3` si tronca a -133 senza alcun overflow.

## Costruiscilo

Esegui la demo:

```bash
cd phases/13-tools-and-protocols/44-binary-diffing-and-symbolic-execution
python3 code/main.py
```

L'output è un unico report JSON. `diffs` contiene gli abbinamenti sui file oggetto e sulle immagini caricate per `-O0` contro `-O1` e `-O1` contro `-O2`, più la coppia `-O0` nell'ordine di BinDiff. `toolComparison` affianca lo stadio della lezione al verdetto e al rapporto di radiff2 e ai correlatori Ghidra per ogni funzione. `patch` è il caso `grade_case10_wrong.o`. `radare2Ratios` riproduce i numeri di radiff2, `gradeRelocationCase` mostra il layout e i due spostamenti, e `symbolic` contiene percorsi, classi e conteggi dell'esplosione.

Leggi `code/main.py` in quest'ordine:

1. `ElfObject` legge sezioni, simboli e record `.rela.*`. `parse_listing()` legge il testo di `llvm-objdump`.
2. `jump_table_targets()` e `build_cfg()` danno i blocchi raggiungibili e gli archi tipizzati. `FunctionRecord.signatures()` costruisce le cinque firme.
3. `load_image()` dispone le sezioni allocate e applica `S + A - P` e `S + A`.
4. `match_functions()` è il matcher a stadi. `levenshtein()` e `radare2_ratio()` danno la similarità.
5. `parse_radiff2()` e `parse_ghidra_vt()` leggono gli output catturati degli strumenti per il confronto.
6. `evaluate()`, `substitute()` e `BoundedSearch` sono la semantica delle espressioni e il solver.
7. `execute()` enumera i percorsi. `solve_returns()` chiede a ogni foglia un insieme di input.
8. `grade_ir_o0()`, `grade_ir_o1()`, `percent_change_ir_o1()` e `total_ir_o1()` sono i sollevamenti a mano con i loro indirizzi di istruzione.

Esistono altri tre comandi. `python3 code/main.py diff A.o B.o` confronta due oggetti i cui listati stanno accanto, e `--image` confronta le loro immagini caricate. `python3 code/main.py paths grade O0` stampa percorsi e classi di una funzione, `paths total 8` il ciclo con un limite. `python3 code/main.py figure-data` stampa i dati che la figura interattiva incorpora.

## Usalo

Usa il differ e l'esecutore in quest'ordine su due build del tuo programma.

1. Cattura un listato per ogni oggetto e lascia che `function_record()` lo verifichi sui byte. Correggi il listato prima di tutto il resto.
2. Confronta prima i file oggetto. Leggi lo stadio di ogni abbinamento e tratta gli abbinamenti per forma del flow graph come suggerimenti finché una seconda firma non concorda.
3. Confronta le immagini caricate. Una funzione che scende da byte esatti a byte mascherati si è spostata rispetto ai suoi dati, e l'aritmetica dello spostamento nomina la sezione che si è mossa.
4. Per ogni abbinamento, confronta le tabelle referenziate. Stesso codice con costanti diverse è una funzione modificata.
5. Esegui lo stadio dei nomi e confronta. Quando la build ha simboli, esegui l'ordine di BinDiff e usa il risultato strutturale solo per valutare gli stadi.
6. Quando uno strumento riporta un rapporto, scopri quali byte vi sono entrati prima di confrontarlo con il tuo.
7. Per la funzione di cui vuoi gli input, scrivi la IR con un indirizzo per istruzione, esegui `execute()` con un limite su ogni contatore di ciclo simbolico e risolvi ogni foglia. Riporta il limite insieme al risultato.
8. Esegui la stessa query con angr o z3 quando disponibili e confronta i limiti delle classi. Un campione è un modello.

## Laboratorio interattivo

### Lab A: cinque firme a mano

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/44-binary-diffing-and-symbolic-execution/code
python3 -q
```

Esegui:

```python
from main import *
grade = {r.name: r for r in fixture_records("ledger-x86_64-O1.o")}["grade"]
grade.raw.hex(" ")
grade.masked_bytes() == grade.raw
grade.mnemonics
grade.cfg_shape()
grade.signatures()
```

Annota i quattro byte all'offset 0x26 della funzione prima di stampare `grade.raw`. Poi esegui le stesse righe su `grade` da `ledger-x86_64-O0.o` e conta gli archi `table` in `grade.edges`.

### Lab B: guarda la relocation rompere l'hash dei byte

```python
case = grade_relocation_case()
case["layout"]
case["displacements"], case["rodataShift"]
case["objectBytesEqual"], case["imageBytesEqual"], case["maskedImageBytesEqual"]
```

Calcola `0x100110 + 0x14 - 0x10003a` su carta prima di leggere `displacements`. Poi cambia la base in `load_image()` a 0x400000 e verifica che gli spostamenti non cambino, perché entrambi gli operandi si muovono insieme.

### Lab C: l'abbinamento falso e l'ordine che lo evita

```python
report = diff_fixtures("ledger-x86_64-O1.o", "ledger-x86_64-O2.o")
[(m.left.name, m.right.name, m.stage) for m in report.matches]
report = diff_fixtures("ledger-x86_64-O0.o", "ledger-x86_64-O1.o")
[(m.left.name, m.right.name, m.stage, m.names_agree) for m in report.matches]
report = diff_fixtures("ledger-x86_64-O0.o", "ledger-x86_64-O1.o", stages=BINDIFF_ORDER)
[(m.left.name, m.right.name, m.stage) for m in report.matches]
```

Stampa `records(...)["percent_change"].cfg_shape()` per `-O0` e `grade_label` per `-O1` e leggi le due sequenze dei gradi. Poi scrivi un sesto stadio che calcola l'hash dei mnemonici ordinati, in modo che l'ordine non conti più, e verifica se li separa.

### Lab D: percorsi e limite

```python
report = grade_paths("O0")
[(p["trace"], p["condition"], p["returns"]) for p in report["paths"]]
report["returns"]["4"]
total_paths(2), total_paths(4), total_paths(8)
total_paths(64, step_limit=24)["truncated"]
```

Cambia `SCORE_DOMAIN` in `range(0, 110)` e riesegui `grade_paths("O0")`. La classe per 0 si riduce a 60 input e i due controlli incrociati reggono ancora. Poi imposta il dominio a `range(90, 100)` e leggi quali foglie non hanno alcun modello.

## Laboratorio pratico

Esegui BinDiff sulle fixture e confrontalo con i tre risultati che hai già.

Requisiti:

- Installa l'estensione BinExport in Ghidra 12.1.4 ed esporta i tre programmi ledger. Registra il tag di release di BinExport e la versione di Ghidra.
- Installa la riga di comando di BinDiff 8 e produci i risultati `-O0` contro `-O1` e `-O1` contro `-O2` con l'opzione di sola similarità.
- Cattura similarità e confidenza per funzione in `code/fixtures/` con i comandi esatti in `build_fixtures.sh`.
- Estendi `tool_comparison()` con una colonna `bindiff` e aggiungi un test che confronta l'insieme abbinato di BinDiff su `-O1` contro `-O2` con l'insieme dei byte mascherati della lezione.
- Scrivi un paragrafo che nomina l'algoritmo che BinDiff ha usato per `grade` e se ha confrontato le immagini caricate.

Successo significa che la demo stampa quattro colonne di strumenti per funzione e il nuovo test afferma una uguaglianza o una differenza spiegata.

## Artefatto della lezione

Questa lezione include `outputs/skill-binary-diffing-and-symbolic-execution.md`. Usalo per trasformare due build e una funzione in un diff a stadi con una qualità dichiarata per ogni abbinamento, una spiegazione di ogni funzione non abbinata o cambiata e un report dei percorsi con un insieme di input risolto per foglia e il limite che lo ha prodotto.

## Verificalo

Esegui la demo e la suite:

```bash
cd phases/13-tools-and-protocols/44-binary-diffing-and-symbolic-execution
python3 code/main.py
python3 -m unittest discover -s code/tests -v
```

La verifica deve dimostrare che:

- le tabelle dei simboli danno le quattro funzioni con dimensioni 46, 118, 66, 39 a `-O0`, 16, 46, 31, 63 a `-O1` e 16, 46, 140, 63 a `-O2`
- i record `.rela.text` dell'oggetto `-O1` si descrivono come li stampa `llvm-objdump -r`
- ogni istruzione elencata sta nell'estensione del suo simbolo e i suoi byte sono uguali all'oggetto, e un byte cambiato solleva un errore
- `total` a `-O1` ha cinque blocchi, cinque archi e un self loop, e la sua stringa di forma è deterministica
- `grade` a `-O0` recupera cinque target di jump table da `.rela.rodata` e ha otto blocchi e undici archi
- senza la tabella, `grade` a `-O0` raggiunge 82 byte in quattro blocchi
- `percent_change` a `-O0` e `grade_label` a `-O1` hanno la stessa forma di quattro blocchi
- gli hash esatto e mascherato concordano su ogni funzione di un oggetto rilocabile
- `-O1` e `-O2` condividono i byte di tre funzioni, `-O0` e `-O1` non ne condividono nessuno
- la tabella referenziata di `grade` si legge `1, 2, 3, 4, 4` e quella del candidato `1, 2, 3, 4, 3`
- il loader colloca `.text`, `.rodata` e `.rodata.str1.1` dove li ha collocati Ghidra in entrambi i programmi
- `R_X86_64_PC32` è scritto come `S + A - P` e dà lo spostamento 122, e le voci `R_X86_64_64` in `.data` ricevono gli indirizzi delle stringhe
- i byte di `grade` concordano negli oggetti e differiscono nelle immagini per uno scarto di 0x70, e il masking ripristina l'abbinamento
- `-O1` contro `-O2` abbina tre funzioni sui byte esatti e `total` per nome; la vista immagine abbina `grade` per byte mascherati con similarità 1 - 1/46
- l'ordine della lezione produce un abbinamento falso per forma del flow graph su `-O0` contro `-O1`, e l'ordine di BinDiff abbina tutte e quattro per nome
- il candidato della patch si abbina sui byte e fallisce sui dati referenziati
- il rapporto di Levenshtein riproduce 0.130435, 0.106061, 0.269841, 0.171429, 0.426829 su 82 byte, e i rapporti sui byte rilocati che radiff2 stampa con le relocation applicate
- l'insieme MATCH di radiff2 è uguale allo stadio dei byte esatti, e i correlatori di byte e istruzioni di Ghidra sono uguali agli insiemi esatto e mascherato della vista immagine
- Ghidra ha trovato solo nomi su `-O0` contro `-O1`, con similarità 1.0 e confidenza 10.0 su ogni abbinamento
- la IR sollevata a mano copre ogni istruzione elencata una volta, e l'evaluator segue la semantica del C
- `grade` ha cinque percorsi a `-O0` con le condizioni dello switch e due a `-O1` con le stesse classi
- le classi limitate 60–69, 70–79, 80–89, 90–109 sono uguali a quelle di angr a tutti e tre i livelli e a quelle di z3, con 5 e 2 stati deadended e l'intervallo reach-a-block 90–109
- i due controlli incrociati non hanno alcun modello nel limite, in angr o in z3, e z3 dimostra il listato uguale allo switch sorgente
- ogni modello di `percent_change` dalla ricerca limitata, da angr e da z3 si valuta al valore richiesto
- `total` dà 3, 5, 9 percorsi con le somme triangolari, come angr, e il tetto dei passi restituisce 22 e tronca 2
- i dati della figura portano entrambe le viste, i numeri della relocation e cinque foglie con i loro insiemi di input, e il modulo del sito incorpora gli stessi dati

## Modalità di guasto in produzione

| Failure | What the weak tool reports | What the analysis must prove |
|---|---|---|
| Byte hash on a loaded image | "grade modified" between two builds with identical code | The field offset, the two displacements, and the section shift; the masked hash matches |
| Masked hash on a relocatable object | "masking made no difference" | The fields were already zero; the relocation records and the referenced constants carry the change |
| Flow-graph shape alone | A confident pair of unrelated functions | A second signature agrees, or the names contradict and the match is dropped |
| Names before structure on a stripped build | Nothing matches | The structural stages with their qualities, and the unmatched list |
| A ratio compared across tools | "radiff2 says 0.43 and the lesson says 0.30" | Which bytes each side fingerprinted; 82 bytes without relocations, 118 with |
| Same code, different constant | "exact match" | The table read through the relocation and the bounds check |
| One model reported as the input | "the score is 90" | The class 90 to 109 with its count, and the bound it was found in |
| Bounded search reported as unsat | "no input gives -133" | Unsat inside the bound only; z3 finds 1073741823 outside it |
| Symbolic loop without a bound | A timeout | The bound or the cap, the paths returned, truncated, and never started |
| Closed tool described as run | Numbers with no capture | A capture file with the command and version, or a sentence saying documentation only |

## Regola operativa

Abbina una firma alla volta, accetta solo valori unici su entrambi i lati e conserva lo stadio e la sua qualità insieme all'abbinamento. Confronta gli oggetti e le immagini caricate e spiega ogni funzione che cambia stadio tra i due. Enumera i percorsi con un solver a ogni diramazione, limita ogni ciclo simbolico e riporta un insieme di input con il suo limite. Un singolo modello senza limite è un campione.

## Letture consigliate

- [BinDiff concepts: matching strategy, algorithms, and quality ratings](https://github.com/google/bindiff/blob/main/docs/concepts.md)
- [BinDiff repository and the v8 open-source release](https://github.com/google/bindiff/releases/tag/v8)
- [BinExport README: IDA Pro, Binary Ninja, and Ghidra exporters](https://github.com/google/binexport)
- [Flake, "Structural Comparison of Executable Objects" (DIMVA 2004) and Dullien, Rolles, "Graph-based comparison of Executable Objects" (SSTIC 2005), shipped in the BinDiff repository](https://github.com/google/bindiff/tree/main/docs/papers)
- [Diaphora README and heuristics source](https://github.com/joxeankoret/diaphora)
- [Ghidra Version Tracking correlators help page](https://github.com/NationalSecurityAgency/ghidra/blob/master/Ghidra/Features/VersionTracking/src/main/help/help/topics/VersionTrackingPlugin/VT_Correlators.html)
- [Ghidra Auto Version Tracking help page](https://www.ghidradocs.com/11.0_PUBLIC/help/VersionTracking/help/topics/VersionTrackingPlugin/VT_AutoVT.html)
- [Ghidra 12.1.4 release](https://github.com/NationalSecurityAgency/ghidra/releases)
- [Binary Ninja 6.0 "Krypton" release notes](https://binary.ninja/2026/09/03/binary-ninja-6.0-krypton.html) e [Binary Similarity user guide](https://docs.binary.ninja/guide/similarity.html)
- [radare2 book: radiff2](https://book.rada.re/tools/radiff2/intro.html) e [radare2 6.2.4 source](https://github.com/radareorg/radare2/releases/tag/6.2.4)
- [King, "Symbolic execution and program testing" (CACM 1976)](https://dl.acm.org/doi/10.1145/360248.360252)
- [Baldoni et al., "A Survey of Symbolic Execution Techniques" (ACM Computing Surveys 2018)](https://dl.acm.org/doi/10.1145/3182657)
- [Cadar, Sen, "Symbolic execution for software testing: three decades later" (CACM 2013)](https://dl.acm.org/doi/10.1145/2408776.2408795)
- [Cadar, Dunbar, Engler, "KLEE: Unassisted and Automatic Generation of High-Coverage Tests for Complex Systems Programs" (OSDI 2008)](https://www.usenix.org/legacy/events/osdi08/tech/full_papers/cadar/cadar.pdf) e [KLEE 3.2 release](https://github.com/klee/klee/releases/tag/v3.2)
- [Shoshitaishvili et al., "SoK: (State of) The Art of War: Offensive Techniques in Binary Analysis" (IEEE S&P 2016)](https://oaklandsok.github.io/papers/shoshitaishvili2016.pdf)
- [angr documentation: loading, simulation managers, and the simulation pipeline](https://docs.angr.io/en/latest/core-concepts/toplevel.html) e [angr 10.0.3 on PyPI](https://pypi.org/project/angr/)
- [Z3 5.1.0 release](https://github.com/Z3Prover/z3/releases/tag/z3-5.1.0)
- [Triton dynamic binary analysis library](https://github.com/JonathanSalwan/Triton)
- [System V Application Binary Interface, AMD64 Architecture Processor Supplement, Table 4.9: Relocation Types](https://gitlab.com/x86-psABIs/x86-64-ABI)
