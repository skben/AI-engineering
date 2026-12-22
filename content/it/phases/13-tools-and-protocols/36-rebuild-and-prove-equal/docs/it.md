# Ricostruisci e dimostra l'uguaglianza: test differenziali, confronto di byte e ciclo delle evidenze

> Superare i tuoi test dimostra l'accordo sui tuoi test, quindi l'uguaglianza richiede una griglia che raggiunga ogni caso limite e byte che coincidano dopo il mascheramento delle rilocazioni.

**Type:** Build
**Languages:** Python, C, TypeScript
**Prerequisites:** Phase 13 · 34 (lifting to pseudocode), Phase 13 · 35 (evidence, confidence, and unknowns)
**Time:** ~110 minutes

## Obiettivi di apprendimento

- Scrivere una ricostruzione a partire dall'elenco delle istruzioni e indicare il record di evidenza da cui proviene.
- Costruire una griglia di input con una classe per ogni rischio: guardia sullo zero, valori negativi, divisione con troncamento, overflow a 32 bit e trap della divisione.
- Eseguire l'originale e la ricostruzione in un solo programma e registrare ogni cella, compreso un trap.
- Ricompilare la ricostruzione con i flag originali e confrontare i byte della funzione dopo aver mascherato i campi di rilocazione.
- Leggere le costanti a cui punta una rilocazione e confrontarle, così che un letterale sbagliato non possa passare.
- Pilotare il server MCP di rea da un piccolo client stdio e registrare ogni passo con il suo id di evidenza.
- Emettere un record di prova fail-closed il cui id è un hash sulle sue affermazioni e sui suoi collegamenti alle evidenze.

## Il problema

Hai chiesto a rea il dossier della funzione `percent_change` nella nostra fixture `ledger-x86_64-O1.o`. Ghidra 12.1.4 ha restituito lo pseudocodice, e l'agent ha scritto da esso questo C:

```c
int percent_change(int before, int after) {
    if (before == 0) return 0;
    return (int)(((long)after - before) * 100 / before);
}
```

Quattro test passano: `(100, 150)` dà 50, `(200, 100)` dà -50, `(0, 5)` dà 0, `(50, 100)` dà 100. L'agent ha anche ricostruito `grade` come quattro istruzioni `if` su 90, 80, 70 e 60. Passano altri sei test. Il rapporto dice "verified".

Quel rapporto non risponde a nessuna di queste domande:

- Cosa restituisce l'originale quando `(after - before) * 100` non sta in 32 bit?
- Cosa restituisce l'originale per un punteggio di 110?
- La ricostruzione compila negli stessi 16 byte dell'originale?
- Quando due funzioni compilate contengono gli stessi byte, le loro rilocazioni puntano alle stesse costanti?
- Da quale record di evidenza proviene la ricostruzione, e l'agent ha letto l'elenco delle istruzioni o lo pseudocodice?
- Che stato ottiene la prova su un host senza compilatore C?

Ogni obiettivo di questa lezione è un programma che abbiamo scritto e compilato noi. Le regole di ambito e di legge della lezione 32 valgono invariate.

```figure
re-36-prove-equal
```

## Cosa dice l'evidenza

Il ciclo dell'agent in `code/main.py` ha fatto sei chiamate a rea 6.5.0 via stdio. L'esecuzione registrata è `code/fixtures/runs/agent-run.json`. Il server ha risposto a `initialize` con la versione di protocollo `2025-11-25`. Tre chiamate hanno restituito record Evidence:

| Passo | Strumento | Tempo | Id di evidenza |
|---|---|---|---|
| 2 | `analyze_function percent_change` | 6.31 s | `ev_e88b10dc0c6400e51bb6f7fdc3eaea8d2c97cc02463f0db3e6afeefc273197cd` |
| 3 | `analyze_function grade` | 0.02 s | `ev_67b6d3f992eaf49a2e16de084b6ebfdd9884e8c5c7f75e175b7bb20f4f748ce1` |
| 4 | `read_bytes 0x1000b4, 20` | 0.00 s | `ev_c26146cfedf4c1ee146d8ff00cfa9a5d3f5335bdd9c97ccf4e1af5f6ea3ed6bc` |

La prima chiamata ha pagato l'importazione in Ghidra e l'auto-analisi. Ogni record porta `confidence: "observed"`, `authority: "shipped-artifact"` e lo SHA-256 dell'oggetto, `9a4a8082ba5e285a732552981a6935e0c5255725664f380e37c44ebfb04d803f`. Ghidra carica l'oggetto rilocabile con `.text` a `0x100000`, quindi `percent_change` sta a `0x100000` e `grade` a `0x100010`.

Il `long` viene dallo pseudocodice di `percent_change`:

```c
undefined1  [16] percent_change(int param_1,int param_2,ulong param_3)
{
  long lVar1;
  undefined1 auVar3 [16];
  if (param_1 != 0) {
    lVar1 = (long)((param_2 - param_1) * 100);
    auVar3._0_8_ = lVar1 / (long)param_1 & 0xffffffff;
    auVar3._8_8_ = lVar1 % (long)param_1 & 0xffffffff;
    return auVar3;
  }
  ...
}
```

Il decompilatore ha visto `cltd` e `idivl` scrivere sia `edx` sia `eax` e ha modellato un valore di ritorno di 16 byte con una divisione a 64 bit. L'elenco nello stesso record dice qualcosa di più semplice:

```
0x100000: TEST EDI, EDI
0x100002: JZ 0x0010000d
0x100004: SUB ESI, EDI
0x100006: IMUL EAX, ESI, 0x64
0x100009: CDQ
0x10000a: IDIV EDI
0x10000c: RET
0x10000d: XOR EAX, EAX
0x10000f: RET
```

Ogni operazione è larga 32 bit. `IMUL EAX, ESI, 0x64` moltiplica a 32 bit e tiene la metà bassa. `CDQ` estende il segno di `eax` in `edx`, e `IDIV EDI` divide la coppia a 64 bit per un divisore a 32 bit. Una ricostruzione che segue l'elenco è `100 * (after - before) / before` in `int`.

Il record di `grade` ha la stessa forma. Lo pseudocodice nomina una tabella, `*(uint *)(&DAT_001000b4 + (ulong)uVar2 * 4)`, e un'espressione predefinita illeggibile costruita da `0x66666667`. L'elenco mostra la divisione per 10 come `IMUL RAX, RAX, 0x66666667`, `SAR RCX, 0x22`, `SHR RAX, 0x3f`, `ADD ECX, EAX`. Poi `ADD ECX, -0x6`, `CMP ECX, 0x4` e `JA` tengono le decine da 6 a 10. `XOR EAX, EAX` prima del confronto è il valore predefinito 0. `LEA RCX, [0x1000b4]` e `MOV EAX, dword ptr [RCX + RAX*0x4]` leggono una tabella di cinque elementi da 4 byte.

Il passo 4 ha letto quei 20 byte: `01000000 02000000 03000000 04000000 04000000`. La tabella è `1, 2, 3, 4, 4` per le decine 6, 7, 8, 9, 10. È lo `switch` in `ledger.c`, con `case 10` e `case 9` che condividono il valore 4.

Entrambe le prove nelle pagine di evidenza di rea sono partite dall'elenco e da `read_bytes` delle costanti. Il primo pseudocodice di DX-Ball era `FUN_00406400(void)` senza input sullo stack, e la vista delle istruzioni lo ha corretto. Leggi prima l'elenco. Cita l'id del record, poi scrivi il C.

## Scrivi i candidati

La cartella `code/fixtures/candidates/` contiene otto ricostruzioni, una funzione per file. Quattro seguono l'elenco o compilano nello stesso codice. Quattro sono plausibili e sbagliate, oppure sbagliate in un modo che un test scritto a mano riesce a trovare.

| File | Sorgente | Cosa fa |
|---|---|---|
| `percent_change_mul_first.c` | `100 * (after - before) / before` | l'elenco in C |
| `percent_change_split.c` | `(after * 100 - before * 100) / before` | testo diverso, stessi byte dopo che clang lo semplifica |
| `percent_change_wide.c` | `(int)(((long)after - before) * 100 / before)` | il `long` dello pseudocodice, divide prima che avvenga il wrap |
| `percent_change_div_first.c` | `(after - before) / before * 100` | divide per primo, quindi l'arrotondamento è diverso |
| `grade_switch.c` | `switch (score / 10)` con i cinque case | il sorgente originale |
| `grade_table.c` | `unsigned slot = score / 10 - 6; slot < 5 ? points[slot] : 0` | l'elenco in C |
| `grade_thresholds.c` | `if (score >= 90) return 4; ...` | nessun limite superiore sulla fascia più alta |
| `grade_case10_wrong.c` | `case 10: return 3;` | una voce di tabella sbagliata |

Ogni file compila con il comando della fixture, `clang -target x86_64-unknown-linux-gnu -O1 -fno-asynchronous-unwind-tables -c`. Gli oggetti compilati sono salvati accanto ai sorgenti, così i test girano su un host senza clang.

## Gamba uno: esegui e confronta

La definizione di differential testing di McKeeman del 1998 richiede "two or more comparable systems" alimentati con "mechanically generated test cases", e considera una differenza di risultato, un blocco o un crash come un candidato bug. Ha dato un nome alla parte difficile: "The ugliest problem in testing is evaluating the result of a test." Qui l'oracolo è la funzione originale. Non serve conoscere la risposta giusta. Serve che l'originale e la ricostruzione non discordino da nessuna parte su una griglia che raggiunga ogni rischio.

### Progetta la griglia

`input_grid()` in `code/main.py` costruisce 92 celle. Per `percent_change` prende ogni coppia fra dieci valori di `before` e sette valori di `after`:

```
before: 0, 1, -1, 3, -3, 7, 100, -100, 2147483647, -2147483648
after:  0, 5, -5, 105, 536870911, 2147483647, -2147483648
```

Per `grade` prende 22 punteggi: entrambi i lati di ogni limite di fascia, i negativi, 0, 110 e i due limiti di `int`. `classify()` etichetta ogni cella. L'overflow ha 32 celle, i negativi 17, i confini 14, i casi semplici 12 e la guardia sullo zero 7. Il troncamento negativo ne ha 5, l'arrotondamento 2, oltre lo switch 2 e il trap 1.

Ogni classe esiste per una ragione. Le celle della guardia sullo zero controllano il salto `TEST EDI, EDI`. Le celle negative controllano la divisione con troncamento: il C e `idiv` arrotondano verso zero, quindi `-9 / 10` è 0 e `-10 / 10` è -1. Le celle di arrotondamento controllano che la moltiplicazione avvenga prima della divisione, quindi `(105 - 100) * 100 / 100` è 5 e non 0. Le celle di overflow fanno sì che `(after - before) * 100` superi i 32 bit. L'unica cella di trap fa sì che il prodotto con wrap sia uguale a `INT_MIN` con `before` uguale a -1.

Yang, Chen, Eide e Regehr hanno costruito Csmith per generare programmi senza comportamento indefinito. Un disaccordo dell'oracolo su un comportamento indefinito è rumore e mai una segnalazione di bug. L'overflow con segno è indefinito in C. Il nostro oracolo è un oggetto compilato con un comportamento fisso, quindi le celle di overflow rientrano nell'ambito. La lezione è sapere quali celle poggiano sullo standard e quali sui byte compilati.

### Il driver e il trap

`code/driver.c` legge una cella per riga da stdin e stampa gli input, il risultato dell'originale e il risultato della ricostruzione. `build_harness()` compila il candidato con `-Dpercent_change=cand_percent_change -Dgrade=cand_grade`, così le due versioni si collegano in un unico programma con nomi diversi. Su un host Linux x86-64 l'originale è l'oggetto della fixture stesso. Su qualsiasi altro host è `ledger.c` compilato in modo nativo, e il rapporto registra `original_kind: fixture-source`.

Il driver installa un gestore di `SIGFPE` con `sigsetjmp` e `siglongjmp`. Per `before = -1` e `after = 536870911`, la differenza è 536870912 e il prodotto a 32 bit va in wrap a -2147483648. Su x86-64, `idiv` con quel dividendo e un divisore di -1 solleva l'eccezione di errore di divisione. Il quoziente non sta in 32 bit (Intel SDM Volume 2, IDIV). Il gestore lo trasforma nel valore registrato `trap`.

Su AArch64, `sdiv` non ha trap e restituisce -2147483648 per gli stessi operandi. La nostra esecuzione su un Mac arm64 ha registrato esattamente questo. L'oracolo dipende dall'architettura, e il rapporto dice quale ha girato.

### Risultati

`prove_behaviour(PLAUSIBLE)` costruisce la ricostruzione `long` e quella a soglie. I dieci casi ingenui passano. La griglia fallisce su 28 celle:

| Funzione | Input | Classe | Originale | Ricostruzione |
|---|---|---|---|---|
| `percent_change` | 3, 2147483647 | overflow | -133 | -1431655899 |
| `percent_change` | 100, 2147483647 | overflow | -101 | 2147483547 |
| `percent_change` | 2147483647, 5 | overflow | 0 | -99 |
| `grade` | 110 | oltre lo switch | 0 | 4 |
| `grade` | 2147483647 | oltre lo switch | 0 | 4 |

Tutti i 26 fallimenti di `percent_change` sono celle di overflow con `|before| > 1`. Per `before` uguale a 1 o -1 il quoziente a 64 bit si tronca di nuovo al valore con wrap, quindi quelle celle concordano per caso. La versione a soglie di `grade` fallisce perché lo switch originale non ha un case per le decine da 11 in su, e `110 / 10` fa 11.

`prove_behaviour(EQUAL)` costruisce `percent_change_mul_first.c` e `grade_switch.c`. Tutte le 92 celle concordano. `percent_change_div_first.c` fallisce due dei quattro casi ingenui, ed è l'unico caso che un test scritto a mano trova davvero.

`oracle_disagreements()` controlla una seconda cosa. `percent_change_model()` e `grade_model()` sono modelli Python dell'elenco, con `wrap32()` per la moltiplicazione a 32 bit e `idiv32()` per la regola dell'architettura. Il rapporto confronta il modello con l'originale osservato su ogni cella. Zero disaccordi significa che il modello e il binario concordano su ogni cella. Il modello è un'evidenza derivata e l'esecuzione è un'evidenza osservata. Il rapporto le tiene in campi separati.

## Gamba due: ricompila e confronta

Il comportamento su una griglia è una gamba. La seconda gamba chiede se la ricostruzione, compilata con lo stesso compilatore e gli stessi flag, produce gli stessi byte. Il progetto DX-Ball ha riportato "63 matching bytes" per la sua funzione di supporto. Il progetto TH04 ha riportato una corrispondenza di 2.139 byte. Ciascuno ha usato il compilatore della propria epoca. rea da solo non può farlo. Il suo `compare_functions` confronta riga per riga il testo del provider e vi associa la limitazione "Assembly is opaque provider text; relocation normalization is unavailable."

### Leggi l'oggetto

`ElfObject` in `code/main.py` legge un oggetto rilocabile ELF64 con `struct.unpack_from`. Controlla il magic, la classe a 64 bit, i dati little-endian, `e_machine` 62 ed `e_type` 1. Poi percorre le intestazioni di sezione, la tabella delle stringhe, `.symtab` e ogni sezione `.rela`. Nella fixture, `percent_change` inizia all'offset 0 di `.text` con dimensione 16 e `grade` a `0x10` con dimensione 46. `total` inizia a `0x40` con dimensione 31 e `grade_label` a `0x60` con dimensione 63.

I 16 byte di `percent_change` sono `85 ff 74 09 29 fe 6b c6 64 99 f7 ff c3 31 c0 c3`. La funzione non ha rilocazioni. `grade` ne ha una: offset `0x26` dentro la funzione, tipo `R_X86_64_PC32`, simbolo `.rodata`, addendo `0x10`. Appartiene al `leaq` di 7 byte all'offset `0x23`, i cui ultimi quattro byte sono il campo dello spiazzamento.

### Maschera, poi confronta i record

In un oggetto RELA l'addendo sta nel record di rilocazione, e i quattro byte del campo sono zero. Anche il candidato `grade_switch.o` ha zero lì. Un confronto di byte semplice passa mentre le due rilocazioni indicano posti diversi. `mask_relocations()` azzera comunque il campo da entrambe le parti, così lo stesso metodo vale per gli oggetti REL e per Mach-O, dove il campo porta l'addendo.

Poi `prove_bytes()` confronta i record di rilocazione per offset, tipo e sezione di destinazione. L'originale dice `.rodata+0x10` e il candidato dice `.rodata-0x4`. L'addendo differisce perché l'oggetto candidato non ha una tabella `labels.rel` davanti alla sua tabella dello switch. Un addendo diverso è un offset diverso, non una funzione diversa.

### Leggi le costanti a cui punta la rilocazione

Per un campo relativo al PC che chiude la sua istruzione, la CPU aggiunge l'indirizzo dell'istruzione successiva, quindi la destinazione è simbolo più addendo più 4. Nell'originale è `.rodata+0x14`, e nel candidato è `.rodata+0x0`. `read_table()` legge lì cinque elementi da 4 byte. Entrambi contengono `1, 2, 3, 4, 4`.

Il numero cinque viene dall'elenco: `CMP ECX, 0x4` con `JA` ammette gli indici da 0 a 4, e `[RCX + RAX*0x4]` legge 4 byte per indice. `CLAIMS` in `code/main.py` registra quella forma per `grade` e registra zero rilocazioni per `percent_change`.

Questo passo esiste a causa di un bug documentato dal progetto TH08. Il suo confronto precedente "replayed the target address into the instruction's relocation field, then compared instruction bytes without checking the floating-literal data at that address. Source `0.0` could therefore appear exact against target `128.0`." La correzione ha verificato 1.548 riferimenti a letterali in virgola mobile e ne ha corretti altri dodici. `grade_case10_wrong.c` è la nostra versione di quel bug. I suoi 46 byte di codice sono uguali all'originale, il suo record di rilocazione ha la stessa forma e la sua tabella è `1, 2, 3, 4, 3`. Solo il controllo delle costanti lo boccia.

### Risultati

| Candidato | Dimensione | Byte mascherati | Record di rilocazione | Tabella | Stato |
|---|---|---|---|---|---|
| `percent_change_mul_first` | 16 vs 16 | uguali | nessuno | nessuna | pass |
| `percent_change_split` | 16 vs 16 | uguali | nessuno | nessuna | pass |
| `percent_change_wide` | 16 vs 26 | dimensione diversa | nessuno | nessuna | fail |
| `percent_change_div_first` | 16 vs 18 | dimensione diversa | nessuno | nessuna | fail |
| `grade_switch` | 46 vs 46 | uguali | stessa forma | `1,2,3,4,4` entrambe | pass |
| `grade_table` | 46 vs 46 | uguali | stessa forma | `1,2,3,4,4` entrambe | pass |
| `grade_thresholds` | 46 vs 39 | dimensione diversa | 1 vs 0 | nessuna | fail |
| `grade_case10_wrong` | 46 vs 46 | uguali | stessa forma | `1,2,3,4,4` vs `1,2,3,4,3` | fail |

Due risultati meritano un secondo sguardo. `percent_change_split.c` ha un testo sorgente diverso e byte identici, perché clang tratta l'overflow con segno come indefinito e riduce `after * 100 - before * 100` a una sola moltiplicazione. Anche `grade_table.c` coincide byte per byte, quindi il compilatore è arrivato alla stessa tabella da un indice di array e da uno `switch`. Una corrispondenza di byte dimostra che questo compilatore, con questi flag, ha prodotto lo stesso codice dal candidato. Non dimostra che il candidato sia il testo sorgente originale.

La dimensione è una diagnostica e non un criterio di accettazione. Le pagine di evidenza di rea registrano un candidato di 1.825 byte con la lunghezza giusta e 467 byte diversi. La ricostruzione `wide` è di 26 byte perché `movslq`, `imulq`, `cqto` e `idivq` hanno sostituito le forme a 32 bit. L'elenco ci aveva detto la larghezza prima di qualsiasi compilazione.

## Il ciclo dell'agent su rea

Sessantacinque degli strumenti MCP di rea non hanno un comando CLI, e `verify_reconstruction` è uno di questi. `McpStdioClient` in `code/main.py` è il client più piccolo che li raggiunge. Avvia `npx -y rea-agents@6.5.0 mcp`, scrive una richiesta JSON-RPC per riga su stdin e legge un oggetto JSON per riga da stdout in un thread. Invia `initialize` con la versione di protocollo `2025-11-25`, poi `notifications/initialized`, poi `tools/call`. La scadenza predefinita per chiamata è 330 s, lo stesso numero che rea concede per un avvio a freddo di Ghidra.

`agent_loop()` fa le sei chiamate e registra ciascuna:

```json
{
  "step": 2,
  "tool": "analyze_function",
  "arguments": {"procedure": "percent_change"},
  "seconds": 6.31,
  "is_error": false,
  "evidence_id": "ev_e88b10dc0c6400e51bb6f7fdc3eaea8d2c97cc02463f0db3e6afeefc273197cd",
  "confidence": "observed",
  "authority": "shipped-artifact",
  "limitations": ["Resolved reference metadata identifies computed, indirect, external, call, jump, and data edges; unresolved targetless flows remain unknown, and function classifications distinguish thunks and externals.", "..."],
  "result_sha256": "..."
}
```

I record Evidence completi sono salvati con i loro id nello stesso file. Lo pseudocodice e l'elenco da cui è nata la ricostruzione fanno parte della fixture. `table_address()` trova l'operando `LEA` nell'elenco di `grade` e lo passa a `read_bytes`. `open_binary`, `get_evidence_bundle` e `close_binary` non restituiscono alcun record Evidence e sono registrati con un id nullo.

`run_agent(live=True)` pilota rea quando `npx` è nel percorso e `GHIDRA_INSTALL_DIR` indica una directory. Altrimenti riproduce la fixture e lo dice su stderr. I test vanno un passo oltre. `code/tests/fake_rea_server.py` è un server sostitutivo che risponde a ogni `tools/call` con il record registrato per lo stesso strumento e gli stessi argomenti. Il client e il ciclo girano contro di esso a ogni esecuzione dei test, senza rea, Ghidra o Java installati.

### Cosa può e non può dire il verificatore di rea

`verify_reconstruction` di rea prende affermazioni che puntano a evidenze di confronto e restituisce pass, fail o unknown per ciascuna. La sua limitazione fissa dice "Pass means every declared claim passed; it does not establish global implementation equivalence." Un'affermazione su una funzione confronta il testo del provider da `compare_functions`. Un'affermazione comportamentale confronta due catture di processo registrate da `compare_process_captures`. Quando un record sorgente ha una copertura delle chiamate incompleta, un'affermazione sulle chiamate è `unknown`. Nulla dentro rea compila una funzione ricostruita né la esegue sulla tua griglia di input. Le due gambe di questa lezione sono la parte che rea lascia a te.

Il registro degli obblighi di rea si aspetta un record di prova con `predicate_type: "rea.reconstruction-proof"`, `operation: "verify_reconstruction_obligations"`, `confidence: "observed"` e `normalized_result.passed === true`. Nessuno strumento pubblico di rea ne emette uno. `build_proof()` in `code/main.py` lo conia:

```json
{
  "predicate_type": "rea.reconstruction-proof",
  "operation": "verify_reconstruction_obligations",
  "confidence": "observed",
  "authority": "controlled-replay",
  "normalized_result": {
    "passed": true,
    "status": "pass",
    "claims": [
      {"claim_id": "percent_change.behaviour", "kind": "behavioral", "status": "pass", "evidence_ids": ["ev_e88b10dc..."]},
      {"claim_id": "grade.behaviour", "kind": "behavioral", "status": "pass", "evidence_ids": ["ev_67b6d3f9..."]},
      {"claim_id": "percent_change.bytes", "kind": "structural-function", "status": "pass", "evidence_ids": ["ev_e88b10dc..."]},
      {"claim_id": "grade.bytes", "kind": "structural-function", "status": "pass", "evidence_ids": ["ev_67b6d3f9..."]},
      {"claim_id": "grade.referenced-constants", "kind": "structural-function", "status": "pass", "evidence_ids": ["ev_67b6d3f9..."]}
    ]
  },
  "evidence_links": ["ev_e88b10dc...", "ev_67b6d3f9..."],
  "evidence_id": "ev_..."
}
```

L'id è `ev_` più lo SHA-256 del record senza l'id, calcolato su JSON compatto con chiavi ordinate. `aggregate()` è fail-closed: vince `fail`, poi `unknown`, e un elenco di affermazioni vuoto è `unknown`. Su un host senza compilatore C le due affermazioni di comportamento sono `unknown`, quindi il record dice `unknown` anche quando entrambe le affermazioni sui byte passano. `authority` è `controlled-replay`, perché la prova viene dal nostro harness e non dal solo file oggetto.

## Cosa dice la ricerca

Liu, Raff e Micinski hanno misurato nel 2026 otto sistemi di decompilazione in nove configurazioni. Candidati che superavano ogni test incluso nel benchmark divergevano comunque su input generati con il fuzzing. Il tasso era del 4,9 per cento complessivo e fino al 13 per cento per un sistema. Su 300 funzioni di librerie GitHub e 287 funzioni legate a CVE, il modello di raffinamento più forte ha portato il tasso di compilazione di Ghidra dal 75 al 90 per cento. Sulle stesse funzioni il tasso di corrispondenza comportamentale è sceso dal 74 al 62 per cento. Hanno ricondotto la causa a campi, tipi, chiamati e guardie inventati che hanno sostituito le incognite visibili che un decompilatore tradizionale lascia.

Il nostro `percent_change_wide.c` è uno di quei tipi inventati. Lo pseudocodice offriva un `long`, la ricostruzione lo ha tenuto, e il risultato ha compilato, ha superato dieci test e ha fallito 26 celle di overflow. La ricostruzione di `grade` a soglie è una guardia inventata. Entrambe conterebbero come rieseguibili secondo la metrica di LLM4Decompile, che ricompila l'output ed esegue le asserzioni del benchmark. Il pseudo-C di Ghidra da solo ha superato il 20,12 per cento di quelle asserzioni su HumanEval-Decompile.

DecompileBench ha misurato 23.400 funzioni di 130 programmi reali. Ha trovato che i metodi basati su LLM hanno una correttezza funzionale inferiore del 52,2 per cento rispetto ai decompilatori industriali, con punteggi di comprensibilità più alti.

Le tre prove che il settore usa sono le tre gambe che puoi costruire. Phoenix e DREAM ricompilano l'output ed eseguono i test del programma originale. McKeeman e Csmith eseguono input generati contro l'originale tenendo gli input dentro il comportamento definito. Ramos ed Engler controllano due funzioni C con esecuzione simbolica limitata, che dimostra l'uguaglianza su tutti i percorsi esplorati fino a una certa dimensione dell'input. Questa lezione costruisce le prime due. La terza è il laboratorio pratico nel registro delle evidenze della lezione 35, quando una griglia è troppo piccola per fidarsene.

## Costruiscilo

Esegui l'harness basato sulla libreria standard:

```bash
cd phases/13-tools-and-protocols/36-rebuild-and-prove-equal
python3 code/main.py
npx tsx code/main.ts
```

Con clang nel percorso, la demo compila entrambe le coppie di candidati ed esegue 92 celle per ciascuna. Ricompila otto candidati, riproduce l'esecuzione dell'agent e conia il record di prova. Senza clang legge gli oggetti salvati e riporta le affermazioni di comportamento come `unknown`.

Forma attesa su un Mac arm64:

```json
{
  "host": "aarch64 Darwin",
  "originalKind": "fixture-source",
  "gridCells": 92,
  "plausible": {"naivePassed": true, "gridMismatches": 28, "oracleDisagreements": 0},
  "equal": {"naivePassed": true, "gridMismatches": 0, "oracleDisagreements": 0},
  "legTwo": {
    "percent_change_mul_first": {"status": "pass", "reasons": []},
    "percent_change_wide": {"status": "fail", "reasons": ["size 16 vs 26 bytes"]},
    "grade_case10_wrong": {"status": "fail", "reasons": ["referenced constants differ: [1, 2, 3, 4, 4] vs [1, 2, 3, 4, 3]"]}
  },
  "agentRun": {"mode": "replayed fixture", "server": {"name": "rea", "version": "6.5.0", "protocolVersion": "2025-11-25"}},
  "proof": {"status": "pass", "evidence_id": "ev_..."}
}
```

Leggi `code/main.py` in quest'ordine:

1. `wrap32()`, `c_div()`, `idiv32()` e le due funzioni `*_model()` contengono la semantica degli interi dell'elenco.
2. `input_grid()` e `classify()` costruiscono ed etichettano le 92 celle.
3. `build_harness()` ed `execute()` compilano un programma dall'originale, dai candidati rinominati e da `driver.c`, poi eseguono le celle.
4. `prove_behaviour()` restituisce il rapporto della gamba uno con i disaccordi e i disaccordi del modello.
5. `ElfObject` legge intestazioni, simboli e record `.rela`. `mask_relocations()` e `read_table()` preparano il confronto.
6. `prove_bytes()` restituisce il rapporto della gamba due con dimensioni, intervalli mascherati, forma delle rilocazioni e tabelle.
7. `McpStdioClient` e `agent_loop()` pilotano rea e registrano ogni passo.
8. `build_proof()` e `aggregate()` coniano il record fail-closed.

## Usalo

Per dimostrare l'uguaglianza di una nuova funzione, ripeti questi passi:

1. Recupera `analyze_function` per la funzione e registra l'id di evidenza. Leggi l'elenco prima dello pseudocodice.
2. Scrivi il candidato a partire dalle larghezze delle operazioni dell'elenco. Mantieni il nome della funzione originale.
3. Elenca ogni moltiplicazione, addizione, sottrazione e divisione nell'elenco. Aggiungi input alla griglia che facciano andare in wrap ciascuna alla propria larghezza.
4. Aggiungi entrambi i lati di ogni costante di confronto nell'elenco. Per `grade` erano 6 e 4 dopo la sottrazione.
5. Aggiungi ogni divisore che può causare un trap sulla destinazione, e registra quale architettura ha eseguito la griglia.
6. Esegui entrambe le gambe e leggi i motivi prima dello stato.
7. Tieni il record di prova accanto al candidato. I suoi `evidence_links` dicono a chi legge su quali record poggia l'affermazione.

Riesegui entrambe le gambe dopo ogni aggiornamento del compilatore. Una corrispondenza di byte è un'affermazione su un compilatore con un insieme di flag.

## Laboratorio interattivo

### Laboratorio A: il modello e l'esecuzione

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/36-rebuild-and-prove-equal/code
python3 -q
```

Esegui:

```python
from main import *
percent_change_model(3, INT_MAX)
percent_change_model(-1, 536870911, "x86_64")
percent_change_model(-1, 536870911, "aarch64")
report = prove_behaviour(PLAUSIBLE)
report.naive_passed, len(report.mismatches), report.mismatches[0]
```

La prima chiamata dà -133, il prodotto con wrap diviso per 3. La seconda dà `'trap'` e la terza dà -2147483648. Il rapporto mostra dieci casi ingenui superati e 28 celle della griglia fallite. Confronta `report.oracle_disagreements` con una lista vuota.

### Laboratorio B: leggi l'oggetto

```python
obj = ElfObject(ORIGINAL_OBJECT)
grade = obj.function("grade")
grade.size, grade.data[0x26:0x2a].hex(), grade.relocations
read_table(obj, grade.relocations[0], 5, 4)
```

I byte del campo sono `00000000`. La rilocazione indica `.rodata` con addendo `0x10`, e la tabella si legge `[1, 2, 3, 4, 4]`.

### Laboratorio C: rompi una costante

```python
report = prove_bytes("grade", CANDIDATES / "grade_case10_wrong.o")
report.masked_equal, report.relocations_match, report.tables_equal, report.reasons()
```

I byte coincidono, i record coincidono e le tabelle no. Ora modifica `grade_case10_wrong.c` in modo che `case 10` torni a restituire 4, ricompilalo con il comando della fixture e osserva lo stato passare a `pass`.

### Laboratorio D: pilota rea

Con rea 6.5.0 e Ghidra 12.1.4 installati:

```bash
GHIDRA_INSTALL_DIR=/opt/homebrew/Cellar/ghidra/12.1.4/libexec \
JAVA_HOME=/opt/homebrew/opt/openjdk@21 \
python3 code/main.py --live
GHIDRA_INSTALL_DIR=/opt/homebrew/Cellar/ghidra/12.1.4/libexec \
JAVA_HOME=/opt/homebrew/opt/openjdk@21 \
npx tsx code/main.ts --live
```

La prima `analyze_function` richiede alcuni secondi mentre Ghidra importa l'oggetto. Confronta i nuovi id di evidenza con l'esecuzione salvata. Gli stessi byte con lo stesso profilo di analisi danno gli stessi id, perché l'id è un hash del contenuto che esclude il percorso del file.

## Laboratorio pratico

Estendi entrambe le gambe a `total` e `grade_label` dello stesso oggetto.

Requisiti:

- Per `total`, l'input è un array e un conteggio. Costruisci celle con conteggio 0, un conteggio negativo, un elemento e somme che vanno in wrap a 32 bit.
- Per `grade_label`, la funzione chiama `grade` inline e legge `labels.rel`, una tabella di cinque offset relativi di stringhe con le proprie rilocazioni in `.rela.rodata`.
- Aggiungi una voce `CLAIMS` per `grade_label` con due rilocazioni e una tabella di cinque elementi da 4 byte, e confronta le stringhe a cui puntano gli elementi.
- Registra su quali celle il modello e l'esecuzione discordano, se ce ne sono, e spiega ognuna a partire dall'elenco.
- Aggiungi una affermazione per gamba per funzione al record di prova e mantieni l'aggregato fail-closed.

Il successo significa che il record di prova elenca quattro funzioni, ogni affermazione porta un id di evidenza, e `grade_label` fallisce quando una stringa di etichetta differisce.

## Laboratorio valutato

Cinque domande sulle fixture di questa lezione. Trova ogni risposta con il codice che hai costruito, poi scrivila in `code/lab_answers.json`. Scrivi i numeri come numeri o come stringhe esadecimali tipo `"0x40"`, e gli elenchi come liste JSON.

1. `t1`: percent_change_model(3, 105) su x86_64.
2. `t2`: percent_change_model(0, 5) su x86_64.
3. `t3`: grade_model(100).
4. `t4`: il numero di celle in input_grid().
5. `t5`: il numero di celle della griglia in cui il modello x86_64 va in trap.

Controlla le tue risposte:

```bash
cd phases/13-tools-and-protocols/36-rebuild-and-prove-equal
python3 code/lab.py
npx tsx code/lab.ts
```

Il verificatore calcola ogni valore atteso da `code/main.py` sulle fixture salvate. Stampa `PASS`, `FAIL` o `TODO` per ogni compito e un punteggio, e termina con codice 0 solo quando tutti e cinque passano. `python3 code/lab.py my-answers.json` controlla un altro file. `code/tests/test_lab.py` dimostra che il verificatore accetta le risposte giuste e ne rifiuta una sbagliata.

### Guardalo in azione

La macchina [Inside a Decompiler](https://aiengineeringfromscratch.com/inside-a-decompiler) finisce con lo pseudocodice e lo registra come dedotto: la pagina non lo dimostra. Questa lezione è il passo che trasforma quell'affermazione in una verificata.

## Skill di output

Questa lezione produce `outputs/skill-rebuild-and-prove-equal.md`. Usala per trasformare l'evidenza di una funzione e una ricostruzione candidata in una prova a due gambe e in un record di prova. La skill richiede l'elenco prima dello pseudocodice, una griglia con ogni classe di rischio, il mascheramento delle rilocazioni più un controllo delle costanti, e un aggregato fail-closed.

## Verificalo

Esegui la demo e la suite di test:

```bash
cd phases/13-tools-and-protocols/36-rebuild-and-prove-equal
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

I 35 test dimostrano che:

- `c_div()` tronca verso zero e `wrap32()` segue il complemento a due
- il modello dà -133 per `(3, INT_MAX)`, `trap` per la cella di trap su x86-64, e -2147483648 su AArch64
- la griglia ha 92 celle e ogni classe di rischio, e i casi ingenui evitano ogni classe difficile
- il lettore ELF trova quattro funzioni agli offset e alle dimensioni registrati
- `percent_change` è di 16 byte senza rilocazioni e `grade` ha una `R_X86_64_PC32` a `0x26`
- i byte del campo di rilocazione sono zero e il mascheramento non cambia nulla in questo oggetto RELA
- tutti gli otto candidati salvati raggiungono lo stato atteso, con i motivi registrati
- `grade_case10_wrong` supera i byte mascherati e fallisce solo il controllo delle costanti
- le esecuzioni registrate della gamba uno mostrano dieci passaggi ingenui, 28 disaccordi e zero disaccordi del modello
- con un compilatore, entrambe le coppie si ricostruiscono e si rieseguono con lo stesso esito
- l'esecuzione dell'agent punta all'oggetto salvato tramite SHA-256, in ordine, con id `ev_` su ogni passo Evidence
- il record `read_bytes` è uguale alla tabella che trova il lettore ELF
- il client pilota il server finto e registra gli stessi id di evidenza dell'esecuzione reale
- un risultato di errore dal server finisce nel record dell'esecuzione
- `aggregate()` è fail-closed e l'id della prova si ricalcola dal suo contenuto

## Modalità di guasto in produzione

| Guasto | Cosa dice il rapporto superficiale | Cosa deve dimostrare l'harness |
|---|---|---|
| La ricostruzione tiene il `long` del decompilatore | "dieci test passano" | 26 celle di overflow differiscono dall'originale |
| Le soglie sostituiscono uno switch | "ogni fascia di voto passa" | 110 e oltre restituiscono 0 nell'originale |
| Dividere prima di moltiplicare | "la formula è algebricamente uguale" | le celle di arrotondamento differiscono, i casi ingenui falliscono |
| Cella di trap saltata | "nessun crash" | x86-64 solleva `#DE`, AArch64 restituisce `INT_MIN`, il rapporto nomina l'host |
| Confronto di byte senza mascheramento | "byte uguali" | i record di rilocazione indicano offset diversi |
| Mascheramento senza leggere le costanti | "byte uguali dopo il mascheramento" | `1,2,3,4,3` differisce da `1,2,3,4,4` |
| Dimensione presa come accettazione | "stessa lunghezza" | byte diversi dentro la stessa lunghezza |
| Compilatore o flag diversi | "i byte differiscono, ricostruzione sbagliata" | lo stesso sorgente dà byte diversi, quindi il confronto è nullo |
| Modello trattato come osservazione | "il modello concorda" | l'esecuzione è osservata, il modello è derivato, i disaccordi sono elencati |
| Affermazione senza id di evidenza | "verified" | ogni affermazione collega un record `ev_` della funzione che copre |
| Nessun compilatore sull'host CI | "passed" | le affermazioni di comportamento sono `unknown` e l'aggregato è `unknown` |
| Pseudocodice letto come sorgente | "il decompilatore dice long" | l'elenco mostra `IMUL EAX`, `CDQ`, `IDIV EDI` |

## Regola operativa

Scrivi la ricostruzione dall'elenco e nomina il record da cui proviene. Eseguila contro l'originale su una griglia che fa andare in wrap ogni valore intermedio e attraversa ogni costante di confronto. Ricompilala con i flag originali, maschera i campi di rilocazione, confronta i record e leggi le costanti a cui puntano. Registra ogni affermazione con il suo id di evidenza, e lascia che un'affermazione non verificata resti sconosciuta.

## Letture consigliate

- [McKeeman, Differential Testing for Software, Digital Technical Journal 10(1), 1998](https://www.cs.tufts.edu/comp/150FP/archive/bill-mckeeman/DifferentailTesting.pdf)
- [Yang, Chen, Eide, Regehr, Finding and Understanding Bugs in C Compilers, PLDI 2011](https://doi.org/10.1145/1993498.1993532)
- [Ramos, Engler, Practical, Low-Effort Equivalence Verification of Real Code, CAV 2011](https://doi.org/10.1007/978-3-642-22110-1_55)
- [Schwartz, Lee, Woo, Brumley, Native x86 Decompilation Using Semantics-Preserving Structural Analysis, USENIX Security 2013](https://www.usenix.org/conference/usenixsecurity13/technical-sessions/presentation/schwartz)
- [Liu, Raff, Micinski, When LLM Decompilers Recompile More and Preserve Less, arXiv 2609.05370, 2026](https://arxiv.org/abs/2609.05370)
- [Gao et al., DecompileBench, Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.1194/)
- [Tan et al., LLM4Decompile, arXiv 2403.05286, 2024](https://arxiv.org/abs/2403.05286)
- [System V gABI, Chapter 4, Relocation](https://www.sco.com/developers/gabi/latest/ch4.reloc.html)
- [x86-64 psABI repository, relocation types](https://gitlab.com/x86-psABIs/x86-64-ABI)
- [Intel 64 and IA-32 Architectures Software Developer's Manual, Volume 2, IDIV](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
- [Arm Architecture Reference Manual for A-profile, DDI 0487, SDIV](https://developer.arm.com/documentation/ddi0487/latest)
- [rea 6.5.0 MCP contracts](https://github.com/morluto/rea/blob/rea-agents-6.5.0/docs/mcp-contracts.md)
- [rea 6.5.0 reconstruction obligation ledgers](https://github.com/morluto/rea/blob/rea-agents-6.5.0/docs/reconstruction-obligation-ledgers.md)
