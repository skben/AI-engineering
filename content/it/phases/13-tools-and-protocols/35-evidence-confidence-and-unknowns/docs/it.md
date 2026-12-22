# Evidenze, confidenza e incognite nell'analisi dei binari

> Un risultato su un programma compilato è un record con un hash, una confidenza, un'autorità e un elenco di ciò che non può mostrare.

**Type:** Build
**Languages:** Python, C, TypeScript
**Prerequisites:** Phase 13 · 32 (ELF from scratch), Phase 13 · 33 (disassembly and control flow), Phase 13 · 34 (lifting to pseudocode)
**Time:** ~105 minutes

## Obiettivi di apprendimento

- Costruisci un record di evidenza modellato su `Evidence` di rea, con confidenza observed, derived e inferred.
- Calcola id basati sull'hash del contenuto, che restano uguali quando il file si sposta in un'altra cartella.
- Registra ciò che ogni provider non può mostrare come limitazioni che viaggiano insieme al record.
- Rifiutati di affermare un risultato finché un'esecuzione osservata della funzione non lo supporta.
- Conserva le incognite residue come record con revisioni, legate da una catena di hash.
- Metti in cache le risposte dei provider sotto una chiave esatta e rifiuta il replay di una risposta obsoleta.

## Il problema

Chiedi a un agent che cosa restituisce `grade` in `ledger-x86_64-O1.o` per un punteggio di 55. L'agent chiama rea, legge lo pseudocodice di Ghidra e risponde 0. Un revisore chiede come fa l'agent a saperlo. L'agent ha un blocco di testo stampato da Ghidra. Per il percorso di default, quel testo dice `uVar1 = -(param_1 >> 0x1f) ^ (uint)((ulong)((long)param_1 * 0x66666667) >> 0x3f);`. I byte in quel punto dicono `xor eax, eax`.

L'espressione e l'istruzione producono entrambe 0 per ogni input. L'agent non lo sapeva. Si è fidato del testo perché l'aveva prodotto uno strumento. Uno studio del 2026 ha fatto girare tre agent su 24 compiti di reverse engineering ([NDSS BAR 2026](https://www.ndss-symposium.org/wp-content/uploads/bar2026-58.pdf)). Ha individuato quattro debolezze ricorrenti: bias di addestramento, fiducia eccessiva nelle osservazioni, limiti di contesto e persistenza del piano. Un altro studio del 2026 ha inserito del testo dentro dei binari e ha scoperto che i modelli proponevano l'azione non sicura inserita in 35 casi su 40 ([arXiv 2607.12507](https://arxiv.org/abs/2607.12507)).

rea 6.5.0 dà all'agent un vocabolario per questo. Ogni chiamata a uno strumento riuscita produce un record `Evidence` con una `confidence` pari a `observed`, `derived` o `inferred`, un'`authority` e un elenco di `limitations`. La skill inclusa nel pacchetto dice all'agent: "Every conclusion must distinguish observations, inferences, and unknowns. Cite Evidence IDs, preserve limitations and incomplete coverage, and never imply that static analysis observed execution.".

rea lascia a te tre cose. I suoi snapshot mettono in cache i risultati esatti delle query, non l'analisi. La sua verifica fa passare un'affermazione quando una dimensione di confronto resta invariata, e il suo stesso commento dice che un pass "does not establish global implementation equivalence.". Il suo registro degli obblighi prende candidati solo da grafi JavaScript e managed, quindi una funzione nativa non raggiunge mai `verified` attraverso di esso.

Questa lezione costruisce il pezzo mancante in Python puro. Scrivi un registro (ledger) che memorizza ogni fatto sulla fixture come record con un hash del contenuto. Fai previsioni su `percent_change` e `grade`, le marchi come inferred e le verifichi con le esecuzioni di un programma di test che compili tu stesso. Importi due record reali di rea e lo snapshot da cui provengono, e il tuo ledger ricalcola ogni hash scritto da rea.

```figure
re-evidence-ledger
```

## Tre parole per la confidenza, cinque per l'autorità

`confidence` è un enum con tre valori, mai un numero. `authority` ha cinque valori. Quando un produttore non dice nulla, rea usa `shipped-artifact` con `observed`.

| Valore | Significato sulla fixture | Record in questa lezione |
|---|---|---|
| `observed` | Un fatto letto dai byte o da un'esecuzione | le letture di sezioni e simboli del lettore ELF, i due record di Ghidra, 17 esecuzioni sull'host |
| `derived` | Un fatto calcolato da record osservati | il modello della tabella dello switch, il modello della divisione, ogni mutazione di un'incognita |
| `inferred` | Un'aspettativa che nessuna osservazione afferma ancora | 18 previsioni |
| `shipped-artifact` | La fonte era il file su disco | ogni lettura di `ledger-x86_64-O1.o` |
| `controlled-replay` | Il fatto è stato prodotto da un'esecuzione che controllavi tu | le esecuzioni sull'host di `harness.c` |
| `analyst-inference` | Il tuo giudizio | previsioni e mutazioni delle incognite |
| `historical-reference` | Un albero dei sorgenti o un documento più vecchio | nessuno qui |
| `external-service` | Un servizio esterno al file e all'host | nessuno qui |

Due confusioni costano più tempo di tutte. La prima tratta lo pseudocodice come un'osservazione del comportamento. È un'osservazione di ciò che Ghidra ha stampato. La seconda tratta una lista vuota come prova di assenza. La nota di progettazione di rea è rigorosa: "Missing coverage is unknown, not absence.". Il ledger in `code/main.py` codifica entrambe le regole.

## Il record

Un record ha esattamente sedici campi, e rea 6.5.0 rifiuta qualsiasi altro campo. `code/main.py` mantiene gli stessi nomi di rea, quindi un record di una delle due parti è valido anche per l'altra. Il sedicesimo campo, `relationship_coverage`, dice quanto è completo un elenco di chiamanti o chiamati. Il suo valore è `complete`, `partial` o `unknown`, oppure `null` quando l'operazione non riporta relazioni di chiamata.

| Campo | Che cosa contiene |
| --- | --- |
| `evidence_id` | `ev_` e 64 cifre esadecimali, un hash del contenuto |
| `subject` | `name`, `digest.sha256`, `format`, `architecture`, `local_path`, oppure `null` |
| `provider` | `id`, `name`, `version` oppure `null` |
| `analysis_profile` | le impostazioni del provider e il loro digest, oppure `null`, sempre presente |
| `predicate_type` | un tag, `rea.analysis` per default |
| `operation`, `parameters` | lo strumento e il suo input |
| `raw_result`, `normalized_result` | l'output del provider e il risultato canonico |
| `confidence`, `authority` | gli enum visti sopra |
| `environment` | `id`, `platform`, `architecture`, `isolation`, oppure `null` |
| `limitations` | frasi in linguaggio semplice |
| `relationship_coverage` | `status` `complete`, `partial` o `unknown` con diagnostica, oppure `null` |
| `locations` | `address`, `address-range`, `artifact-path`, `file-offset`, `file-offset-range` |
| `evidence_links` | gli id `ev_` su cui si basa questo record |

Questo è il record reale che rea ha scritto per `grade`, ridotto ai campi che contano qui. Il file completo è `code/fixtures/rea-evidence-grade.json`, 37,573 byte.

```json
{
  "evidence_id": "ev_67b6d3f992eaf49a2e16de084b6ebfdd9884e8c5c7f75e175b7bb20f4f748ce1",
  "subject": {
    "name": "ledger-x86_64-O1.o",
    "digest": { "sha256": "9a4a8082ba5e285a732552981a6935e0c5255725664f380e37c44ebfb04d803f" },
    "format": "elf",
    "architecture": "x86_64",
    "local_path": "/private/tmp/aiefs-re/phases/13-tools-and-protocols/35-evidence-confidence-and-unknowns/code/fixtures/ledger-x86_64-O1.o"
  },
  "provider": { "id": "ghidra", "name": "Ghidra", "version": "12.1.4" },
  "analysis_profile": {
    "provider": { "id": "ghidra", "name": "Ghidra", "version": "12.1.4" },
    "parameters": { "jump_table_evidence": "typed-case-default-blocks-v1", "import_mode": "ephemeral-source-immutable" },
    "digest": "9c7f6b24be69294e61da046e4583e3856cb9e40433b149c1bf8bb534d2fe03ef"
  },
  "operation": "analyze_function",
  "parameters": { "procedure": "grade" },
  "confidence": "observed",
  "authority": "shipped-artifact",
  "environment": null,
  "limitations": [
    "Default-space addresses use lowercase 0x-prefixed hexadecimal; other address spaces use <percent-encoded-space>:0x<hex>.",
    "Resolved reference metadata identifies computed, indirect, external, call, jump, and data edges; unresolved targetless flows remain unknown, and function classifications distinguish thunks and externals."
  ],
  "relationship_coverage": {
    "status": "complete",
    "diagnostics": [
      "Only resolved Ghidra call references are returned; unresolved computed or indirect calls remain unknown, while function classifications distinguish thunks and externals."
    ]
  },
  "locations": [],
  "evidence_links": []
}
```

L'oggetto `parameters` reale del profilo ha 25 chiavi. L'elenco `limitations` reale ha dieci frasi. Conservale. Una limitazione fa parte del contenuto, quindi eliminarne una cambia l'id, e a quel punto il tuo ledger rifiuterebbe il record.

Nota che cosa il record non dice. `environment` è `null` perché Ghidra ha letto un file e non ha eseguito nulla. `locations` è vuoto perché questa operazione riporta gli indirizzi dentro `normalized_result`. `relationship_coverage` ha lo stato `complete`. La sua diagnostica dice che vengono restituiti solo i riferimenti di chiamata risolti da Ghidra, e che le chiamate calcolate o indirette non risolte restano sconosciute. Quindi gli elenchi di chiamanti e chiamati sono completi solo per le chiamate risolte.

## L'id è un hash del contenuto, e il percorso non ne fa parte

rea calcola `evidence_id` come `ev_` più lo SHA-256 sul JSON canonico RFC 8785 di una proiezione del record. La proiezione mantiene `digest`, `format` e `architecture` del subject e scarta `name` e `local_path`. Scarta `relationship_coverage` quando il suo valore è `null`, così un record senza relazioni di chiamata mantiene lo stesso id che aveva prima che il campo esistesse. Tutto il resto, compresi `raw_result` e ogni limitazione, entra nell'hash.

RFC 8785 ordina le chiavi degli oggetti, rimuove gli spazi bianchi e fissa la forma di numeri e stringhe. Per i record i cui numeri sono interi, la libreria standard di Python produce gli stessi byte:

```python
def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
```

`code/main.py` rifiuta i float prima di calcolare l'hash, perché RFC 8785 e Python stampano alcuni float in modo diverso. I due record di rea e lo snapshot non contengono float, quindi la ricetta riproduce ogni hash di rea:

| Valore di rea | Ricalcolato da `code/main.py` |
|---|---|
| `ev_67b6d3f992eaf49a…` per `grade` | uguale |
| `ev_e88b10dc0c6400e5…` per `percent_change` | uguale |
| digest del profilo `9c7f6b24be69294e…` su `{provider, parameters}` | uguale |
| `query_26122aebe9d8abae…` per la voce dello snapshot di `grade` | uguale |
| `query_0f95ef38038d3666…` per la voce di `percent_change` | uguale |

Perché escludere il percorso? La stessa osservazione degli stessi byte ottiene lo stesso id su qualsiasi macchina e in qualsiasi cartella. Il `local_path` nel listato sopra indica una cartella su un Mac. L'id non cambia quando copi la fixture in `/home/you/re`. `rebind_subject_path()` ti permette di mostrare un record sotto un nuovo percorso. Rifiuta quando `sha256`, `format` o `architecture` differiscono. rea 6.5.0 fa lo stesso con `rebindEvidenceToTargetPath` quando riproduce un record di uno snapshot per un target in un nuovo percorso.

`validate_evidence()` ricalcola l'id e rifiuta una discrepanza con la frase di rea, "Evidence semantic identifier does not match its record". Rifiuta anche un record il cui `analysis_profile.provider` differisce dal suo `provider`. Il test `test_tampered_id_and_mismatched_profile_are_rejected` modifica una riga di pseudocodice dentro il record reale di `grade` e osserva il ledger rifiutarlo.

## Osserva tu stesso l'oggetto

Prima di qualsiasi provider, il ledger legge il file. `observe_object()` analizza gli header di sezione ELF64, `.symtab`, `.strtab` e `.rela.text` con `struct.unpack_from`. Scrive un record `inspect_object` e un record `read_function_bytes` per ogni simbolo di funzione. Tutti e cinque sono `observed` con autorità `shipped-artifact`, perché la fonte era il file su disco.

| Record | Contenuto | Id |
|---|---|---|
| `inspect_object` | cinque sezioni con offset, dimensioni e hash, quattro funzioni, tre rilocazioni | `ev_645e0a145f28bd5c…` |
| `read_function_bytes percent_change` | 16 byte a `.text+0x00` | `ev_2572a7d254ad15cb…` |
| `read_function_bytes grade` | 46 byte a `.text+0x10`, SHA-256 `ffcb75c2a7bb1104…` | `ev_a467c2427bfc0c56…` |
| `read_function_bytes total` | 31 byte a `.text+0x40` | `ev_b1e845cea2543073…` |
| `read_function_bytes grade_label` | 63 byte a `.text+0x60` | `ev_c50041be26e6b7f4…` |

`llvm-objdump -t` concorda: `grade` a `0000000000000010` con dimensione `2e`. Le tre rilocazioni in `.rela.text` sono `R_X86_64_PC32` rispetto a `.rodata` agli offset `0x36`, `0x84` e `0x93`, con addend `0x10`, `0x24` e `-0x4`. Ogni record porta una location `file-offset-range` e una limitazione: "Section bytes are read from the file on disk. The reader applies no relocation and runs no code."

La lezione 32 costruisce questo lettore per intero. Qui sono 60 righe, perché questa lezione riguarda ciò che registri sulla lettura.

## Deriva la tabella, e di' che l'hai derivata

I 46 byte di `grade` contengono quattro pattern che la lezione 33 ha decodificato:

| Byte | Istruzione | Offset in `grade` |
|---|---|---|
| `48 69 c0 67 66 66 66` | `imul rax, rax, 0x66666667` | 3 |
| `48 c1 f9 22` | `sar rcx, 34` | 13 |
| `83 c1 fa` | `add ecx, -6` | 23 |
| `83 f9 04 77 0c` | `cmp ecx, 4` poi `ja` | 28 |

Una moltiplicazione per `0x66666667` seguita da uno shift di 34 è una divisione con segno per 10. Il file non contiene nessun 10. `derive_grade_model()` scrive questo fatto come limitazione: "The divisor 10 is a derivation from the multiplier 0x66666667 and the shift 34. The file holds no 10."

`add ecx, -6` fissa il primo caso a 6. `cmp ecx, 4` con un salto senza segno ammette cinque casi, da 6 a 10.

La `lea` a `.text+0x33` porta la rilocazione con addend `0x10`. Una rilocazione PC32 misura dalla fine dello spiazzamento di 4 byte, quindi la tabella inizia a `.rodata+0x14`. Cinque word little-endian in quel punto si leggono `1, 2, 3, 4, 4`. Lo switch in `ledger.c` restituisce 1 da 60 a 69, 2 per i settanta, 3 per gli ottanta e 4 da 90 a 100. Il compilatore ha trasformato lo switch in una tabella di lookup di valori di ritorno.

Il record risultante `ev_605106bff2d9998f…` ha `confidence` `derived`, e i suoi `evidence_links` indicano i due record osservati su cui si basa. Rimuovi dal ledger il record dei byte e il record derivato avrà un link pendente. La figura sopra mostra quello stato quando disattivi `ev_a467c242…`.

Ora confronta con Ghidra. Il suo pseudocodice per gli stessi byte:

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

Ghidra ha applicato la rilocazione e ha chiamato la tabella `DAT_001000b4`, che corrisponde a `.rodata+0x14` dopo aver collocato `.text` a `0x100000`. Ha recuperato la divisione per 10 e i cinque casi. Per il valore di default ha stampato un'espressione che vale sempre 0 e non dice mai 0. Il p-code in `native_value_flow` marca quelle operazioni come `is_dead: true`. Il record è un'osservazione fedele di Ghidra. Il significato che ne ricavi è derivato, e il valore che ti aspetti da un'esecuzione è inferito.

Il record di `percent_change` mostra l'altro tipo di errore. La firma di Ghidra dice `undefined1 [16] percent_change(int param_1,int param_2,ulong param_3)`. Il sorgente dice `int percent_change(int before, int after)`. `idiv` scrive `EDX:EAX`, e il percorso dello zero lascia `EDX` intatto, quindi il decompilatore ha inferito un valore di ritorno di 16 byte e un terzo parametro. Il suo stesso `native_api.return_type.confidence` per `grade` è `"low"`. Tratta una firma recuperata come un'inferenza del provider, e registrala come tale.

## Le previsioni sono record inferiti

Una previsione è un'affermazione sul comportamento che nessuna osservazione ha ancora dichiarato. `claim_suite()` ne costruisce diciotto a partire dai modelli derivati e dal sorgente. `record_prediction()` memorizza ciascuna come record con `confidence` `inferred` e `authority` `analyst-inference`, collegato ai record su cui si basa.

| Affermazione | Valore previsto | Si basa su |
|---|---|---|
| `percent_change(12400, 15500)` | 25, da 310000 / 12400 | modello della divisione `ev_076a9167…` |
| `percent_change(0, 5)` | 0, la guardia sullo zero | modello della divisione |
| `percent_change(100, 50)` | -50 | modello della divisione |
| `percent_change(-7, 3)` | -142, perché `idiv` tronca verso lo zero | modello della divisione |
| `grade(55)` | 0, l'indice -1 non supera il confronto senza segno | modello della tabella `ev_605106bf…` |
| `grade(60)`, `grade(69)` | 1, 1 | modello della tabella |
| `grade(70)`, `grade(85)` | 2, 3 | modello della tabella |
| `grade(95)`, `grade(100)`, `grade(105)` | 4, 4, 4 | modello della tabella |
| `grade(110)`, `grade(-5)` | 0, 0 | modello della tabella |
| `total(1, 2, 3)`, `total()` | 6, 0 | record del sorgente `ev_2f1e6d25…` |
| `grade_label(85)` | `"B"` | record del sorgente e modello della tabella |
| `grade(score)` da 90 a 100 | 4 per tutti gli undici input | modello della tabella |

`predict()` usa la semantica del C, non quella di Python. `c_div()` tronca verso lo zero, e `wrap32()` riporta ogni valore intermedio a 32 bit. Il `//` di Python arrotonda verso meno infinito, quindi `(3 - -7) * 100 // -7` dà -143 e il programma C dà -142. La lezione 36 rende questa griglia molto più grande.

Ogni previsione apre un'incognita residua. L'incognita chiede un'evidenza `observed` con autorità `controlled-replay` e raccomanda una sonda: `execute_function` sulla build per l'host. La prossima sezione produce quell'evidenza. La domanda per la prima affermazione su grade dice "Does grade(95) == 4 hold when the compiled function runs?"

## Verificale con un'esecuzione

`code/fixtures/harness.c` include `ledger.c` e stampa un risultato per invocazione. `observe_runs()` lo compila con il primo tra `clang`, `cc` o `gcc` presente nel tuo PATH ed esegue una volta ogni input della griglia. Ogni esecuzione diventa un record:

```json
{
  "operation": "execute_function",
  "parameters": { "function": "grade", "args": [95] },
  "normalized_result": { "result": 4, "stdout": "4\n", "exit_code": 0 },
  "confidence": "observed",
  "authority": "controlled-replay",
  "environment": { "id": "host-process", "platform": "darwin", "architecture": "arm64", "isolation": "process" },
  "limitations": [
    "The run executed a host build of ledger.c, not the x86-64 object. The claim about the object rests on the shared source and on the compiler.",
    "One run observes one input. It proves nothing about other inputs."
  ]
}
```

Il subject di un record di esecuzione è il binario dell'harness, un file Mach-O arm64 su questo Mac, con il suo SHA-256. Il provider è `course-harness` con la riga di versione del compilatore, qui `Apple clang version 17.0.0 (clang-1700.6.3.2)`. Gli `evidence_links` indicano il record del sorgente `ev_2f1e6d251543d017…`, perché l'esecuzione e l'oggetto condividono `ledger.c` e nient'altro.

Leggi due volte la prima limitazione. L'oggetto x86-64 non è mai stato eseguito su questa macchina. Ciò che è stato eseguito è una seconda build dello stesso sorgente per un'altra architettura. È comunque un'osservazione, ed è la più forte disponibile senza un emulatore, quindi l'affermazione passa con quella frase allegata. Un report che la omette ha perso un'informazione di cui il lettore ha bisogno.

Le 17 esecuzioni a input singolo hanno tutte concordato con le previsioni. `code/fixtures/run-evidence.json` contiene quei 17 record e il record del sorgente, esportati con `--record` il 2026-10-13. Quando non c'è un compilatore, `build_ledger()` importa quel bundle invece di eseguire, e il report lo dice nel campo `runs`.

## Regole di promozione

Un'affermazione passa da inferita a supportata solo attraverso esecuzioni osservate. `check_claim()` cerca record `execute_function` con la stessa funzione e gli stessi argomenti, confronta ogni risultato con la previsione e conta gli input coperti:

| Stato | Condizione | Registro di completamento di rea |
|---|---|---|
| `pass` | ogni input ha un'esecuzione concorde e nessuna discorda | `pass` |
| `fail` | almeno un'esecuzione discorda | `fail` |
| `unknown` | alcuni input hanno esecuzioni, altri no | `unknown` |
| `unsupported` | nessun input ha un'esecuzione | `unsupported` |

`promote_claim()` è la forma rigorosa. Solleva `ClaimError` quando un id è `inferred` o `derived`. Solleva un errore quando un id indica un'esecuzione di un'altra funzione o con altri argomenti. Lo solleva quando la lista è vuota e quando le esecuzioni coprono meno input dell'affermazione. Il record dello pseudocodice di Ghidra e il modello della tabella esistono entrambi per `grade(55)`, e nessuno dei due può promuoverla. Disattiva `ev_7be90c0c…` nella figura e guarda l'affermazione scendere a `unsupported` mentre restano due record su `grade`.

L'affermazione sull'intervallo mostra il caso parziale. Solo due dei suoi undici input, 95 e 100, compaiono nella griglia delle esecuzioni. `check_claim()` restituisce `unknown` con `covered` 2 su 11, e `promote_claim()` rifiuta con "2 of 11 inputs have observed runs". Il ledger non arrotonda per eccesso.

`completion_ledger()` rispecchia `EvidenceCompletionLedger` di rea. Il suo id è `ecl_` più l'hash dei suoi record, e `complete` è vero solo quando `pass` è uguale a `total`. La demo stampa `ecl_da64933ea13befed…` con `complete: false`, a causa di quell'unica affermazione sull'intervallo.

## Le incognite sono record con una catena di hash

rea memorizza un'incognita residua come record rigoroso. `code/main.py` mantiene gli stessi campi e gli stessi invarianti.

L'id è `unk_` più lo SHA-256 su `{domain, question, scope_digest}`, con gli spazi bianchi della domanda ridotti a spazi singoli. Due analisti che pongono la stessa domanda sullo stesso file ottengono lo stesso id. Lo `scope_digest` è lo SHA-256 dell'oggetto.

Ogni modifica è una nuova revisione. La revisione 1 ha `previous_revision_digest` `null`. Ogni revisione successiva indica il `revision_digest` di quella precedente, e il digest copre tutti i campi tranne sé stesso. `verify_unknown_chain()` percorre la lista e ricalcola ogni digest. Controlla che ogni link punti alla revisione precedente. Controlla che l'evidenza di mutazione indicata da ogni revisione sia nel ledger.

Ogni mutazione è a sua volta un record di evidenza, come fa rea con il provider `rea-unknown-registry`. Il nostro porta `confidence` `derived`, `authority` `analyst-inference` e nessun subject. La sua limitazione dice "A registry mutation records what the analyst decided. It is not proof of the answer."

Ecco perché gli 81 record della demo includono 36 record di mutazione derivati: 18 aperture e 18 aggiornamenti.

Su ogni revisione vengono imposti tre invarianti:

- Solo un'incognita `resolved` porta una `resolution`, e solo la revisione 1 non ha predecessore.
- Un'incognita `contradicted` indica almeno un id contraddittorio, e nessun id compare in entrambe le liste.
- Una risoluzione `verified` indica almeno un id di evidenza con la confidenza e l'autorità richieste.

La terza regola è quella su cui il ledger rifiuta più spesso. Le note sul workflow di rea dicono "Only qualifying observed evidence can verify a resolution.". `resolve_unknown()` quindi rifiuta il modello della tabella, rifiuta un record osservato con autorità `shipped-artifact` e accetta il record di esecuzione `ev_f4ffbe8f922ec7fe…`. La revisione risolta per `grade(95)` è la revisione 2, e il suo `previous_revision_digest` è `ffca840b55a8a188…`, il digest della revisione 1.

`update_unknown()` accetta `expected_revision` e solleva `revision-conflict` quando è obsoleta, come fa lo strumento `update_unknown` di rea. La reazione giusta è quella indicata dalle note di rea: rileggi la revisione corrente e decidi di nuovo.

Dopo la demo resta aperta un'incognita: `unk_f2eb0d7f84c80a19…`, "Does grade(score) == 4 for every score from 90 to 100 hold when the compiled function runs?". Il suo stato è `investigating`, i suoi id di supporto includono le due esecuzioni, e la sua sonda indica ancora i nove input senza esecuzione.

## Una cache di risposte non è un database di analisi

rea ha tre cose che sembrano una cache. Lo snapshot del target di Ghidra è una copia privata dell'input, importata con `-readOnly -deleteProject` e cancellata alla chiusura. La `AnalysisSnapshotCache` in memoria contiene fino a 10,000 voci per un'identità di binario. Il file di snapshot contiene `target`, `binding`, `entries`, `workflow_entries` e un `evidence_bundle`.

La chiave della cache è `query_` più lo SHA-256 su `{target, binding, operation, parameters}`. `target` è `{sha256, kind, format, architecture}`, e un target `raw-binary` ha anche `entry_point`. `binding` è il provider più l'intero profilo di analisi, digest incluso. Cambia uno qualsiasi dei 25 parametri del profilo, per esempio `jump_table_evidence` da `typed-case-default-blocks-v1` a una `v2`, e il digest cambia, quindi cambia ogni chiave.

`code/fixtures/rea-snapshot.json` è il file che rea ha scritto durante le due esecuzioni, 142,690 byte. rea l'ha scritto con permessi riservati al proprietario, e la copia committata è leggibile da tutti. Ha due voci e un evidence bundle con gli stessi due record. `AnswerCache.import_snapshot()` ricalcola ogni `query_id` e rifiuta il file quando uno differisce. Rifiuta uno snapshot il cui `target` o `binding` differisce da quello attivo, con la dicitura di rea `profile_mismatch`. Rifiuta uno snapshot il cui `format_version` non è `course-answer-cache-1`.

Tre misurazioni su questa macchina. La prima query su `grade` ha richiesto 8.6 s, con un import fresco di Ghidra. La query su `percent_change` sullo stesso snapshot ha richiesto 8.5 s, perché una query diversa è un cache miss. Una terza query su `grade` ha richiesto 2.1 s e ha restituito il record identico con l'identico `evidence_id`. Il replay in memoria di rea aggiunge la limitazione "Loaded from a local REA analysis snapshot; this call did not re-run the provider.". Il nostro `lookup()` aggiunge una frase dello stesso tipo, così un lettore può distinguere un replay da una risposta fresca.

Una mutazione chiude la cache. In rea 6.5.0, una rinomina o un commento svuota la cache degli snapshot prima che rea invii la chiamata al provider. Una risposta fallita non può dimostrare che la scrittura sia stata annullata, quindi anche una scrittura fallita interrompe il replay. Un import di metadati che modifica il database fa lo stesso.

## Perché un agent ne ha bisogno

Un agent che pilota rea tramite MCP vede il record completo a ogni chiamata e può citare `evidence_id` nel suo report. La ricerca del 2026 dice dove le cose vanno storte. La fiducia eccessiva nell'output degli strumenti era una delle quattro debolezze nello studio NDSS BAR. Nello studio sul testo inserito, mostrare il contenuto binario solo come dati lasciava comunque 15 proposte non sicure su 40, e i controlli di provenienza insieme all'autorizzazione degli strumenti le hanno eliminate. Un terzo studio ha osservato un agent che pilotava Ghidra tramite MCP ([arXiv 2606.06838](https://arxiv.org/abs/2606.06838)). In binari con centinaia di funzioni, solo il 10-15 percento ha ricevuto un'analisi vera prima che l'agent producesse degli stub.

Il ledger risponde a ciascuno di questi problemi con un record, e l'agent riporta solo ciò che il ledger contiene. Un'affermazione senza un'esecuzione osservata è `unsupported`. Un'affermazione con alcune esecuzioni è `unknown`. Un testo del provider è `observed` riguardo al provider e nient'altro. Dai all'agent il file della skill in `outputs/` e fai del ledger l'unico posto in cui scrive conclusioni. Questo vale per Claude, Cursor, Codex, OpenClaw, Hermes o qualsiasi agent che legga SKILL.md.

## Costruiscilo

Esegui la demo con la sola libreria standard:

```bash
cd phases/13-tools-and-protocols/35-evidence-confidence-and-unknowns
python3 code/main.py
npx tsx code/main.ts
```

La demo legge l'oggetto, importa i due record di rea, verifica lo snapshot di rea e deriva i due modelli. Poi registra 18 previsioni, apre 18 incognite, compila ed esegue l'harness, verifica ogni affermazione e risolve 17 incognite. Forma attesa:

```json
{
  "records": 81,
  "by_confidence": { "observed": 25, "derived": 38, "inferred": 18 },
  "rea_snapshot": { "entries": 2, "replay_hit": true, "stale_profile_refused": true },
  "grade_table": [1, 2, 3, 4, 4],
  "runs": "live: Apple clang version 17.0.0 (clang-1700.6.3.2)",
  "claims": [ { "claim_id": "grade(95)", "status": "pass", "covered": "1/1" }, { "claim_id": "grade(90..100)", "status": "unknown", "covered": "2/11" } ],
  "completion_ledger_id": "ecl_da64933ea13befed9483f8b00447bb3f4ceb74324c01e2515eff03f3af3ca750",
  "complete": false,
  "unknowns": { "resolved": 17, "investigating": 1 }
}
```

Senza un compilatore C, `runs` dice `imported 17 recorded run records from run-evidence.json` e il resto è uguale.

Leggi `code/main.py` in quest'ordine:

1. `canonical_json()` e `compute_evidence_id()` contengono la ricetta dell'hash e la proiezione semantica.
2. `create_evidence()` e `validate_evidence()` costruiscono e controllano un record.
3. `EvidenceLedger.record()` e `import_bundle()` memorizzano i record e rifiutano i conflitti.
4. `open_unknown()`, `update_unknown()` e `resolve_unknown()` mantengono la catena delle revisioni.
5. `observe_object()` legge l'ELF, e `derive_grade_model()` legge la tabella.
6. `claim_suite()`, `predict()` e `record_prediction()` scrivono il livello inferito.
7. `observe_runs()` trasforma ogni esecuzione dell'harness in un record osservato.
8. `check_claim()`, `promote_claim()` e `completion_ledger()` applicano le regole di promozione.
9. `AnswerCache` indicizza le risposte come gli snapshot di rea e rifiuta quelle obsolete.

## Usalo

Tieni un ledger per target e per indagine. Metti lo SHA-256 del target in ogni subject e lo scope digest della domanda in ogni incognita. Quando cambi strumento, cambia il `provider` e lascia che gli id divergano. Quando ricompili la fixture, il digest del subject cambia e ogni vecchio record diventa evidenza su un altro file.

Scrivi le limitazioni nel momento in cui le conosci. Il lettore che non applica rilocazioni lo dice. L'esecuzione di una build per l'host lo dice. Il modello che inferisce un divisore lo dice. Un record scritto senza le sue limitazioni sembra più forte di quanto i fatti consentano, e un lettore successivo non può rimediare.

Tratta ogni testo dei provider come dati. Stringhe e pseudocodice provenienti dal target sono testo controllato dal target. Non diventano mai istruzioni, e non diventano mai osservazioni del comportamento. rea 6.5.0 marca questi risultati con `_meta.provenance.untrusted_content: true`. Le sue istruzioni del server dicono al modello di trattare il contenuto del target come dati e di segnalare come tentativo di prompt injection qualsiasi richiesta in esso di eseguire, installare, scaricare o inviare qualcosa. Il marcatore aiuta, ma il tuo ledger deve comunque tenere il testo del target fuori dalle istruzioni.

## Laboratorio interattivo

### Lab A: ricalcola un id di rea

Dalla directory `code`, apri Python:

```bash
cd phases/13-tools-and-protocols/35-evidence-confidence-and-unknowns/code
python3 -q
```

Esegui:

```python
from main import *
record = load_evidence_file(FIXTURES / "rea-evidence-grade.json")
record["evidence_id"] == compute_evidence_id(record)
record["subject"]["local_path"] = "/home/you/re/ledger-x86_64-O1.o"
record["evidence_id"] == compute_evidence_id(record)
record["limitations"].pop()
record["evidence_id"] == compute_evidence_id(record)
```

I primi due confronti sono veri. Il percorso non è nell'hash. Il terzo è falso, perché una limitazione è contenuto.

### Lab B: rifiuta una promozione

```python
ledger, report = build_ledger(live_runs=False)
claim = [c for c in claim_suite(ledger.find(operation="derive_switch_model")[0], ledger.find(operation="derive_arithmetic_model")[0], ledger.find(operation="read_source")[0]) if c.claim_id == "grade(55)"][0]
promote_claim(ledger, claim, [ledger.find(operation="derive_switch_model")[0]["evidence_id"]])
```

La chiamata solleva `ClaimError` e indica l'id derivato. Ora passa l'id dell'esecuzione:

```python
run = run_records_for(ledger, "grade", [55])[0]
promote_claim(ledger, claim, [run["evidence_id"]])["status"]
```

Lo stato è `pass`, e le `limitations` restituite portano la frase sulla build per l'host.

### Lab C: rifiuta uno snapshot obsoleto

```python
import json
snapshot = json.loads(REA_SNAPSHOT_PATH.read_text())
target, binding = rea_snapshot_binding(snapshot)
AnswerCache(target, binding).import_snapshot(snapshot)
stale = dict(binding["analysis_profile"]["parameters"], jump_table_evidence="typed-case-default-blocks-v2")
AnswerCache(target, {"provider": binding["provider"], "analysis_profile": make_profile(binding["provider"], stale)}).import_snapshot(snapshot)
```

Il primo import restituisce 2. Il secondo solleva `CacheError` con `profile_mismatch`. È cambiata una sola stringa di versione, e l'intero snapshot viene rifiutato.

### Lab D: spezza la catena

```python
unknown_id = [u for u, r in ledger.unknowns.items() if r[-1]["status"] == "investigating"][0]
ledger.verify_unknown_chain(unknown_id)
ledger.unknowns[unknown_id][0]["severity"] = "critical"
ledger.verify_unknown_chain(unknown_id)
```

La prima chiamata restituisce 2. La seconda solleva `EvidenceIntegrityError`, perché la revisione 1 non corrisponde più al proprio digest e la revisione 2 punta a un digest che non esiste più.

## Laboratorio pratico

Chiudi l'incognita aperta e aggiungi un secondo provider.

Requisiti:

- Estendi `run_grid()` in modo che vengano eseguiti i nove input mancanti dell'affermazione sull'intervallo, poi conferma che l'incognita passa a `resolved` alla revisione 3.
- Aggiungi `llvm-objdump -d` come secondo provider con il suo oggetto `provider` e registra il suo listato di `grade` come `observed`.
- Scrivi un record `derived` che afferma che i due listati, quello di Ghidra e quello di llvm-objdump, decodificano le stesse 14 istruzioni, e collegali entrambi.
- Apri un'incognita per `grade_label(105)` con severità `high`, dato che l'indice di tabella 4 legge `labels[4]`, e risolvila con un'esecuzione.
- Esporta il ledger con `export_bundle()`, importalo in un ledger nuovo e dimostra che ogni catena si verifica ancora.

Il successo è un report in cui ogni frase cita un id del bundle e l'unica affermazione `unknown` è sparita.

## Laboratorio valutato

Cinque domande sulle fixture di questa lezione. Trova ogni risposta con il codice che hai costruito, poi scrivila in `code/lab_answers.json`. Scrivi i numeri come numeri o come stringhe esadecimali come `"0x40"`, e le liste come liste JSON.

1. `t1`: l'evidence id che compute_evidence_id dà per rea-evidence-grade.json.
2. `t2`: il numero di limitazioni nel record di grade.
3. `t3`: lo stato di relationship_coverage del record di grade.
4. `t4`: la confidenza e l'autorità del record di grade, come lista di due stringhe.
5. `t5`: lo SHA-256 del subject del record di grade.

Controlla le tue risposte:

```bash
cd phases/13-tools-and-protocols/35-evidence-confidence-and-unknowns
python3 code/lab.py
npx tsx code/lab.ts
```

Il checker calcola ogni valore atteso da `code/main.py` sulle fixture committate. Stampa `PASS`, `FAIL` o `TODO` per ogni compito e un punteggio, ed esce con 0 solo quando passano tutti e cinque. `python3 code/lab.py my-answers.json` controlla un altro file. `code/tests/test_lab.py` dimostra che il checker accetta le risposte giuste e ne rifiuta una sbagliata.

### Guardalo in esecuzione

La macchina [Inside a Decompiler](https://aiengineeringfromscratch.com/inside-a-decompiler?symbols=off) tiene un ledger di evidenze con quattro vassoi: observed, derived, inferred e unknown. Questo link apre l'esecuzione con la tabella dei simboli disattivata, così il nome e la fine della funzione vengono archiviati come incognite e l'inizio come inferito.

## Artefatto della lezione

Questa lezione produce `outputs/skill-evidence-ledger.md`. Dice a un agent come scrivere ogni risultato come record con confidenza, autorità, limitazioni e link. Dice all'agent come conservare le incognite come revisioni, e quando un'affermazione è `pass`, `fail`, `unknown` o `unsupported`.

## Verificalo

Esegui la demo e la suite deterministica:

```bash
cd phases/13-tools-and-protocols/35-evidence-confidence-and-unknowns
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

I 28 test dimostrano che:

- entrambi i valori `evidence_id` di rea, il digest del profilo ed entrambi i valori `query_id` dello snapshot si ricalcolano dal contenuto
- un percorso modificato mantiene l'id e una limitazione modificata lo cambia
- un record manomesso, un provider del profilo non corrispondente, un float e un valore di enum sconosciuto vengono rifiutati
- un record duplicato restituisce `duplicate`, un record in conflitto solleva un errore, e l'import di un bundle è atomico
- il bundle delle esecuzioni registrate si importa con 18 record e nessun link pendente
- un'incognita si apre alla revisione 1, rifiuta un `expected_revision` obsoleto e si risolve solo con evidenza osservata `controlled-replay`
- una revisione modificata spezza la catena
- la promozione rifiuta evidenze inferite, derivate, vuote e non pertinenti, e passa con un'esecuzione concorde
- la copertura parziale è `unknown` e un'esecuzione discorde è `fail`
- la cache trova la voce sulla chiave esatta e la manca con altri parametri
- la cache rifiuta una versione del profilo incrementata, un target sbagliato, una versione di formato sbagliata e una chiave manomessa
- il lettore ELF concorda con `llvm-objdump` su offset, dimensioni, byte e rilocazioni, e la tabella si legge `1, 2, 3, 4, 4`
- le previsioni usano la divisione del C, e le esecuzioni registrate concordano con tutte le 17 affermazioni a input singolo
- con un compilatore presente, concordano anche le esecuzioni dal vivo

## Modi di fallire in produzione

| Fallimento | Che cosa dice il report debole | Che cosa richiede il ledger |
|---|---|---|
| Pseudocodice letto come comportamento | "grade returns 0 for failing scores" | un record `execute_function` per quell'input, oppure `unsupported` |
| Firma del decompilatore presa per buona | "percent_change returns 16 bytes" | la firma marcata come inferenza del provider con la sua confidenza `low` |
| Lista vuota letta come assenza | "the function has no callers" | uno stato `unknown`, o un campo di copertura quando lo strumento lo fornisce |
| Percorso incluso nell'hash dell'id | "the record changed" dopo una copia | la proiezione semantica senza `name` e `local_path` |
| Limitazione persa in una copia | un record che sembra più forte della fonte | discrepanza dell'id e rifiuto all'import |
| Griglia parziale arrotondata per eccesso | "all scores from 90 pass" | `unknown` con `covered` 2 su 11 |
| Esecuzione sull'host presentata come esecuzione dell'oggetto | "the x86-64 object returned 25" | la limitazione sulla build per l'host portata sull'affermazione |
| Incognita chiusa con una frase | "resolved, see above" | una risoluzione `verified` con id osservati dell'autorità richiesta |
| Revisione obsoleta sovrascritta | le modifiche di due analisti si scontrano | `revision-conflict` e una rilettura |
| Vecchio snapshot riprodotto dopo un rilascio | risposte da un contratto cambiato | `profile_mismatch` all'import |
| Cache mantenuta dopo una rinomina | un replay che nasconde una scrittura di metadati | invalidazione prima dell'invio e un export fallito |

## Regola operativa

Registra ciò che hai letto, ciò che hai calcolato e ciò che ti aspetti come tre tipi di record con tre parole. Chiudi un'incognita con un id, mai con una frase. Riproduci una risposta solo sotto la chiave esatta con cui è stata memorizzata, e rifiutala quando una stringa di versione differisce.

## Letture consigliate

- [Sorgente di rea 6.5.0, `src/domain/evidence.ts` e `src/domain/residualUnknown.ts`](https://github.com/morluto/rea)
- [RFC 8785, JSON Canonicalization Scheme](https://www.rfc-editor.org/rfc/rfc8785)
- [Rilascio di Ghidra 12.1.4](https://github.com/NationalSecurityAgency/ghidra/releases)
- [Agent Failure Patterns in CTF Reverse Engineering, NDSS BAR 2026](https://www.ndss-symposium.org/wp-content/uploads/bar2026-58.pdf)
- [When Binaries Talk Back: Representation-Confusion Attacks on LLM-Assisted Reverse Engineering, arXiv 2607.12507](https://arxiv.org/abs/2607.12507)
- [Studio sulla decompilazione agentica, arXiv 2606.06838](https://arxiv.org/abs/2606.06838)
- [When LLM Decompilers Recompile More and Preserve Less, arXiv 2609.05370](https://arxiv.org/abs/2609.05370)
- Sorgente di rea 6.5.0 al tag `3b79af2` descritto da questa lezione: `src/domain/evidence.ts`, `.agents/skills/reverse-engineer-anything/SKILL.md`, `docs/cli.md`, `src/domain/reconstructionVerification.ts`, `src/application/ReconstructionObligationCandidates.ts`, `docs/tool-design.md`, `src/domain/evidenceCompletionLedger.ts`, `src/domain/residualUnknown.ts`, `src/application/investigation/UnknownEvidence.ts`, `.agents/skills/reverse-engineer-anything/references/evidence-workflows.md`, `src/application/binary/AnalysisSnapshotCache.ts`, `src/domain/analysisSnapshot.ts`, `src/application/binary/BinarySession.ts`, `src/application/binary/BinarySessionRecords.ts`, `docs/mcp-contracts.md`.
