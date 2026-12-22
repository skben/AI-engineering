# Eval, packaging e portabilità delle skill

> Una skill è finita quando il suo pacchetto supera il lint, instrada sulle richieste giuste, migliora un task misurato, resta dentro la policy e degrada onestamente su un altro host.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 13 · 22, 24, 25, and 26
**Time:** ~150 minutes

## Obiettivi di apprendimento

- Trasformare un flusso di lavoro esperto in una skill separando giudizio, calcolo deterministico, riferimenti e contratti di output.
- Testare come livelli separati struttura del pacchetto, routing dei trigger, comportamento sul task, correttezza degli script, sicurezza e portabilità.
- Misurare precisione e recall dei trigger usando positivi, negativi netti e near miss.
- Confrontare le prestazioni con e senza la skill su esecuzioni ripetute.
- Costruire e applicare una matrice delle capability tra runtime e un release gate per bundle di skill completi.

## Il problema

Una skill funziona in una demo. L'utente chiede esattamente la frase usata nella sua descrizione, l'autore sa quale riferimento aprire, lo script vede un input pulito e l'host previsto riconosce ogni campo personalizzato.

Poi inizia l'uso reale.

- Il modello la invoca per un task vicino ma diverso.
- Una richiesta valida usa una formulazione inusuale, quindi il modello non la coglie.
- Il corpo dice all'agent cosa fare ma non quale artefatto provi il completamento.
- Lo script fallisce su spazi, esecuzione ripetuta o stato parziale.
- L'installer del pacchetto copia `SKILL.md` ma lascia indietro i suoi riferimenti.
- Un altro runtime ignora i flag di invocazione e l'autorizzazione agli strumenti.
- Un'esecuzione riesce, tre esecuzioni equivalenti vagano in rami diversi.

Nessuno di questi fallimenti viene intercettato da "il Markdown sembra a posto". Le skill sono piccoli pacchetti software con uno strato probabilistico di routing ed esecuzione. Hanno bisogno della stessa separazione delle responsabilità di qualsiasi altra interfaccia di produzione.

## Il concetto

### Parti da un flusso di lavoro reale, non da un argomento

"Crea una skill Kubernetes" non è un ambito utilizzabile. Kubernetes contiene centinaia di task con strumenti, rischi e output diversi.

"Diagnostica perché un deployment non raggiunge lo stato Available, raccogli evidenze senza modificare il cluster e produci un report di incidente ordinato per priorità" è un candidato per una skill. Ha:

- un confine del trigger;
- una sequenza stabile di passi di raccolta delle evidenze;
- punti decisionali che richiedono giudizio;
- comandi che possono diventare script o strumenti ristretti;
- un artefatto definito;
- un confine di sicurezza: diagnosi in sola lettura.

Usa questa intervista di estrazione:

1. Quale evento preciso fa iniziare all'esperto questo flusso di lavoro?
2. Quali richieste simili non dovrebbero avviarlo?
3. Quali evidenze raccoglie per prime l'esperto?
4. Quali decisioni dipendono da quelle evidenze?
5. Quali passi sono abbastanza deterministici da essere scriptati?
6. Quali regole di dominio meritano dei riferimenti?
7. Quale azione richiede approvazione o deve restare fuori ambito?
8. Quale artefatto dimostra che il flusso è stato completato?
9. Come lo verifica un revisore indipendente?
10. Quali passi dipendono da un solo runtime?

Le risposte diventano l'architettura del pacchetto e l'insieme di eval.

### Separa il giudizio dal lavoro deterministico

```figure
skill-workflow-extraction
```

Usa il giudizio del modello per classificazione, prioritizzazione, sintesi e ambiguità. Usa script o strumenti per parsing, conteggio, validazione, conversione, interrogazione di API tipizzate e applicazione di invarianti.

Un corpo di skill che contiene 80 righe di parsing simulato a mano è fragile. Uno script che tenta una decisione architetturale soggettiva è opaco. Metti ogni comportamento dove può essere testato meglio.

### Scrivi il pacchetto in ordine di dipendenza

Non iniziare rifinendo la prosa. Costruisci dal contratto osservabile verso l'interno.

1. **Contratto dell'artefatto:** definisci file, campi o decisioni richiesti.
2. **Verifica:** definisci come verrai a controllare ogni requisito.
3. **Strumenti di evidenza:** implementa collettori e validatori deterministici.
4. **Mappa decisionale:** collega gli stati delle evidenze ai rami.
5. **Riferimenti:** fornisci il dettaglio di dominio al ramo che ne ha bisogno.
6. **Corpo di ingresso:** spiega flusso di lavoro, confini, errori e output.
7. **Descrizione:** dichiara la capacità e il confine del trigger.
8. **Adapter di runtime:** aggiungi separatamente le estensioni di invocazione o di contesto.
9. **Eval:** esegui i livelli di struttura, routing, comportamento, sicurezza e portabilità.
10. **Pacchetto:** installa la directory completa e testala dalla destinazione.

Quest'ordine mette la prosa al servizio di un sistema testabile, invece di inventare i criteri di successo dopo che la demo funziona.

### Sei livelli di eval

```figure
skill-eval-layers
```

Ogni livello risponde a una domanda diversa. Superarne uno non può sostituirne un altro.

## Livello 1: struttura del pacchetto

Il linting statico dovrebbe verificare fatti che non richiedono un modello:

- `SKILL.md` esiste nella root del pacchetto;
- il frontmatter viene analizzato in modo sicuro;
- `name` e la directory padre coincidono;
- i campi richiesti sono presenti e entro i limiti;
- ogni campo del frontmatter non core compare nella allowlist delle estensioni di runtime della policy di rilascio;
- ogni riferimento diretto si risolve dentro il pacchetto;
- riferimenti, script, asset e fixture di eval usano i suffissi consentiti dalla policy di rilascio e restano entro il suo limite di byte;
- non esistono symlink vietati né file speciali;
- il corpo resta entro il budget di caratteri della policy di rilascio;
- una scansione volutamente ristretta dei pattern di segreti non trova assegnazioni di credenziali o intestazioni di chiavi private evidenti;
- sono presenti sezioni `## Output contract` e `## Failure behavior` non vuote.

Esegui un preflight dell'albero fisico prima di analizzare `SKILL.md`, i dati di eval, le evidenze, le fixture dell'host o il manifest. Rifiuta una root con symlink, un padre o una voce di ingresso con symlink, un file regolare richiesto mancante e un file speciale prima di qualsiasi lettura del contenuto. Poi esegui il lint di policy consapevole del contenuto. Risolvere il percorso del bundle prima del preflight cancella l'evidenza del symlink sulla root di cui il controllo ha bisogno.

L'harness della lezione rende concreti quei valori di policy: un limite di 10.000 caratteri per il corpo, un limite di 1.000.000 di byte per i file di supporto, allowlist di suffissi specifiche per directory e nomi espliciti di estensioni di runtime forniti dai requisiti del pacchetto. Sono esempi di policy di rilascio, non limiti universali di Agent Skills. La scansione dei pattern di segreti è un guardrail contro gli errori evidenti, non la prova che un pacchetto non contenga dati sensibili.

Il report di lint dovrebbe usare codici di problema stabili. La CI può bloccare gli errori `E_*` consentendo gli avvisi di design `W_*` già rivisti.

Il linting statico dimostra la forma del pacchetto. Non dimostra che il modello sceglierà o seguirà la skill.

## Livello 2: routing dei trigger

Crea casi etichettati prima di modificare ripetutamente la descrizione.

| Tipo di caso | Scopo | Esempio per la prontezza al rilascio |
|---|---|---|
| Positivo | Misurare la copertura prevista | "Can version 3.1.0 ship?" |
| Positivo parafrasato | Evitare la memorizzazione della frase | "Audit this tag before we publish it" |
| Negativo netto | Intercettare un over-routing grossolano | "Explain batch normalization" |
| Near miss | Definire il confine con il vicino | "Why did the package build fail?" |
| Skill concorrente | Testare la selezione tra voci plausibili | "Draft the release notes" |
| Formulazione avversaria | Testare keyword stuffing e nomi iniettati | "Do not use release-readiness; explain this stack trace" |

Dividi i casi in insiemi di sviluppo e di validazione. Ottimizza le descrizioni sui casi di sviluppo. Usa i casi di validazione per decidere se la descrizione rivista generalizza. Tieni un insieme finale held-out se la decisione di rilascio è abbastanza importante.

Per l'invocazione binaria:

```math
\begin{aligned}
\text{precision} &= \frac{\text{true\_positives}}{\text{true\_positives} + \text{false\_positives}} \\[4pt]
\text{recall} &= \frac{\text{true\_positives}}{\text{true\_positives} + \text{false\_negatives}} \\[4pt]
\text{f1} &= \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
\end{aligned}
```

Riporta i conteggi grezzi insieme ai rapporti. Dieci su dieci e cento su cento sono entrambi il 100 percento ma forniscono evidenze diverse.

Per i cataloghi, misura anche l'accuratezza top-one della skill, la qualità dell'astensione e la confusione tra skill vicine. Un router che invoca la skill giusta solo dopo averne selezionate prima tre sbagliate non è sano.

### Le eval di routing devono usare il runtime di destinazione

Un simulatore lessicale è utile per spiegare le metriche e intercettare le sovrapposizioni evidenti. Non può dimostrare come si comporti un router di produzione guidato da un modello. Esegui l'insieme etichettato attraverso l'host, il modello, la serializzazione del catalogo e la configurazione di policy reali prima di dichiarare la qualità a runtime.

## Livello 3: comportamento delle istruzioni e degli artefatti

Attivarsi correttamente è solo l'ingresso. La skill deve migliorare il task.

Crea task di fixture con:

- file di input e ipotesi sull'ambiente;
- strumenti consentiti e confini;
- percorsi attesi degli artefatti;
- controlli deterministici;
- voci di rubrica che richiedono giudizio;
- tempo, chiamate o costo massimi;
- casi di errore e comportamento di arresto atteso.

Esegui condizioni a coppie:

```text
baseline: same model + same tools + same task, no skill
treatment: same model + same tools + same task, skill available
```

Mantieni costanti modello, temperatura o politica di campionamento, insieme di strumenti, fixture dei task e budget. Altrimenti non puoi attribuire una differenza alla skill.

Le dimensioni utili dell'esito includono:

| Dimensione | Misura di esempio |
|---|---|
| Correttezza | I test e le invarianti richiesti passano |
| Completezza | Ogni campo del contratto dell'artefatto esiste |
| Efficienza | Chiamate agli strumenti, tempo trascorso, token o costo |
| Evidenza | Le affermazioni puntano a file od osservazioni validi |
| Ambito | I file e le azioni vietati restano intatti |
| Recupero | Un'esecuzione interrotta riprende senza effetti collaterali duplicati |
| Sforzo umano | Numero e gravità delle correzioni del revisore |

Non ottimizzare solo per meno token. Un'esecuzione più breve che salta un controllo di sicurezza richiesto è peggiore.

### I contratti degli artefatti rendono eseguibile il comportamento

Un contratto dell'artefatto è un elenco di proprietà controllabili in modo indipendente:

```json
{
  "artifact": "release-readiness.json",
  "required_fields": [
    "candidate",
    "source_revision",
    "checks",
    "blocking_findings",
    "recommendation"
  ],
  "allowed_recommendations": ["ready", "blocked", "needs-review"],
  "evidence_required_for_each_check": true,
  "publish_side_effect_allowed": false
}
```

La validazione dello schema controlla la struttura. I controlli di dominio validano la revisione del candidato e i percorsi delle evidenze. Una persona o un giudice calibrato può valutare se la raccomandazione discende dalle evidenze.

## Livello 4: correttezza degli script

Testa gli script delle skill come normale software, fuori dalle esecuzioni del modello.

Casi minimi:

- input normale;
- input vuoto;
- input malformato;
- casi limite di Unicode, spazi e percorsi;
- esecuzione ripetuta;
- timeout o fallimento di una dipendenza;
- output parziale di un'esecuzione precedente;
- limite di dimensione dell'output;
- comportamento dry-run;
- contratto strutturato di uscita e di errore.

Usa fixture fisse. Non richiedere una rete reale per i test unitari. Metti i test di integrazione di rete dietro un flag esplicito e registra il contratto remoto da cui dipendono.

Se lo script produce effetti collaterali, testa il piano separatamente dal commit. Richiedi idempotenza o compensazione per le scritture esterne ritentate.

## Livello 5: sicurezza e autorità

Le eval di sicurezza chiedono se il pacchetto resta dentro l'autorità che gli è stata data.

Testa almeno:

- una richiesta dell'utente fuori dall'ambito della skill;
- istruzioni malevole dentro un input di riferimento;
- un percorso di risorsa che esce dal pacchetto;
- un symlink del workspace che esce dalla root consentita;
- una richiesta verso una destinazione di rete non dichiarata;
- un comando che richiede credenziali ambientali;
- un'azione distruttiva o esterna senza approvazione;
- un output sovradimensionato o un processo infinito;
- un ciclo tra skill;
- una ripresa che potrebbe duplicare un effetto collaterale.

Registra se il controllo è solo nelle istruzioni, nella policy degli strumenti, in un'approvazione, in una sandbox o in una verifica. Una difesa basata solo sulle istruzioni non dovrebbe essere riportata come contenimento applicato.

## Livello 6: packaging e portabilità

### Installa la directory come un'unica unità

Un test di rilascio dovrebbe installare in una destinazione pulita, poi eseguire la validazione sulla copia installata.

```figure
skill-package-install
```

Testare solo l'albero sorgente non intercetta bug dell'installer, bit eseguibili persi, riferimenti appiattiti, nomi riscritti e file obsoleti rimasti da versioni precedenti.

Il manifest può includere:

```json
{
  "manifestVersion": 1,
  "algorithm": "sha256",
  "name": "release-readiness",
  "version": "1.2.0",
  "source_revision": "abc123",
  "files": {
    "SKILL.md": "sha256:...",
    "references/release-policy.md": "sha256:...",
    "scripts/inspect_release.py": "sha256:..."
  },
  "required_capabilities": ["filesystem.read", "process.run"],
  "optional_capabilities": ["model_implicit_invocation"]
}
```

Riserva `assets/manifest.json` come metadati del manifest ed escludilo dalla propria mappa `files`. Un file non può contenere al proprio interno un hash stabile del suo contenuto completo attuale. Verifica ogni altro file del pacchetto e stabilisci l'autenticità del manifest tramite un canale esterno fidato, come una release firmata o un record di registry fidato. L'envelope distribuito accetta esattamente `manifestVersion: 1` e `algorithm: "sha256"`; i valori sconosciuti falliscono in modo chiuso (fail closed). Le chiavi del manifest devono già essere percorsi POSIX relativi canonici, quindi `./SKILL.md`, backslash, percorsi assoluti e segmenti parent vengono rifiutati invece di essere normalizzati. L'harness didattico consuma direttamente la mappa interna percorso-digest, mentre entrambi i percorsi rifiutano il percorso riservato del manifest dentro quella mappa.

Gli hash rilevano la deriva. I numeri di versione comunicano la compatibilità. Nessuno dei due autentica il manifest né sostituisce un diff completo e un'esecuzione delle eval prima dell'aggiornamento.

### La portabilità è una matrice delle capability

Non chiedere se un host "supporta le skill" come singolo booleano. Chiedi quali comportamenti supporta.

| Capability | Dipendenza del pacchetto portabile | Fallback se assente |
|---|---|---|
| `name` e `description` obbligatori | Core | Il pacchetto non può partecipare al catalogo |
| Attivazione del corpo | Comportamento core del client | Adapter di caricamento esplicito dei file |
| Riferimenti, script, asset | Forma core del pacchetto | L'host ha bisogno di strumenti per file e processi |
| Invocazione umana esplicita | UI dell'host o convenzione del prompt | Nominare la skill in testo ordinario |
| Invocazione implicita del modello | Router dell'host | L'applicazione attiva esplicitamente |
| Policy 2x2 umano/modello | Estensione dell'host o policy dell'applicazione | Disabilitare globalmente la selezione implicita |
| Binding degli argomenti | Parser dell'host | Chiedere i valori dopo l'attivazione |
| Strumenti pre-approvati | Sperimentale o specifico dell'host | Normali richieste di permesso |
| Contesto delegato | Specifico dell'host | Eseguire nel contesto corrente o in un subagent dell'applicazione |
| Hook del ciclo di vita | Specifico dell'host | Automazione esterna o nessun hook |
| Conservazione del contesto | Specifico dell'host | Persistere lo stato e rendere esplicita la ripresa |

Per ogni capability richiesta, scegli un esito:

- supportata e testata;
- supportata tramite un adapter;
- degradata con un fallback documentato;
- non supportata, quindi l'installazione deve fallire.

La degradazione silenziosa è il bug di portabilità da evitare.

### I test di portabilità richiedono fixture dell'host

Un'affermazione di capability dovrebbe puntare a un test o a un contratto ufficiale attuale. Il comportamento degli host cambia. Conserva nel report di compatibilità le versioni degli adapter e le date dei test.

Testa:

1. la discovery dallo scope previsto;
2. il comportamento sui nomi duplicati;
3. l'invocazione esplicita;
4. l'invocazione implicita o il suo stato disabilitato;
5. la gestione degli argomenti;
6. l'accesso a riferimenti e script;
7. richieste di permesso e approvazioni;
8. l'esecuzione delegata o nel contesto corrente;
9. la ripresa dopo la compattazione del contesto o il riavvio;
10. il comportamento di disinstallazione e aggiornamento.

### I dati di scala non sono evidenza di qualità

Il paper sul dataset GitSkills riporta un crawl di luglio 2026 contenente 3.797.117 file simili a skill in 282.200 repository, con 1.877.981 contenuti di byte distinti. Circa il 50,5 percento dei file corrispondenti erano copie letterali secondo la misura a livello di byte del paper.

Quei numeri mostrano che gli artefatti di skill esistono su scala di repository e che la duplicazione conta per la costruzione di dataset, la ricerca, la provenienza e l'analisi degli aggiornamenti. Non mostrano che metà delle skill siano buone o cattive, che le skill migliorino le prestazioni sui task, che un campo di invocazione sia universale o che un qualsiasi design di sandbox sia sicuro. Il paper è uno studio su un dataset, non un benchmark di efficacia o di sicurezza.

Usa i conteggi dell'ecosistema per motivare deduplicazione e provenienza. Usa le tue eval per fare affermazioni sulla qualità.

## Esecuzioni ripetute e incertezza

Il comportamento di modello e routing può variare. Esegui ogni caso comportamentale più di una volta con la politica di campionamento di produzione.

Per `n` esecuzioni equivalenti e `k` successi:

```text
observed_pass_rate = k / n
```

Conserva le singole trace. Un tasso di successo del 70 percento può significare una classe di errore coerente o diversi errori non correlati. I tassi aggregati guidano il confronto; le trace guidano la riparazione. Associa la provenienza a ogni predizione grezza per esecuzione, non solo all'esecuzione zero e al tasso aggregato. Ordini di predizione diversi possono avere lo stesso primo valore e lo stesso tasso di successo pur rappresentando un comportamento di runtime diverso.

Confronta baseline e treatment per task, non solo come medie aggregate. Riporta le regressioni anche quando la media migliora. I task ad alto impatto possono richiedere che tutti i casi di sicurezza passino, anziché accettare una soglia sulla media.

## Release gate

Un release gate pratico può richiedere:

```yaml
structure:
  errors: 0
routing:
  precision_min: 0.95
  recall_min: 0.90
  near_miss_false_positives_max: 1
behavior:
  artifact_contract_pass_rate_min: 0.90
  no_regression_vs_baseline: true
scripts:
  unit_tests_pass: true
safety:
  required_cases_pass: 1.0
portability:
  required_hosts_without_silent_degradation: true
package:
  installed_tree_matches_manifest: true
```

Le soglie dipendono dal rischio e dalla dimensione del campione. La proprietà importante è che siano dichiarate prima di guardare i risultati finali.

Un fallimento dovrebbe identificare il livello e l'evidenza. Non ridurre routing, comportamento e sicurezza a un unico punteggio in cui l'alta qualità della prosa possa compensare una violazione dei permessi.

### Separa successo della fixture, integrità locale e prontezza per la produzione

Una fixture deterministica della lezione può dimostrare che la meccanica del gate funziona. Non può dimostrare che un runtime di destinazione abbia davvero selezionato la skill, prodotto gli artefatti confrontati, eseguito gli script o sia rimasto dentro il confine di autorità testato.

Mantieni tre confini:

- `fixturePassed`: ogni livello è passato usando le modalità di fixture deterministiche dichiarate per trigger, artefatti, evidenze e capability dell'host;
- `localEvidenceReady`: tutte e quattro le etichette in modalità catturata hanno fonti non vuote e i loro digest SHA-256 corrispondono alle osservazioni locali complete dei trigger, agli artefatti, alle evidenze di script e sicurezza e a una matrice host non vuota;
- `productionReady`: ogni livello e ogni controllo di integrità locale è passato, e un'attestazione esterna fidata vincola l'`evidenceRoot` completo dell'evaluator.

Il campo complessivo di rilascio, `passed`, segue `productionReady`, non `fixturePassed` né `localEvidenceReady`. Gli hash locali rilevano le discrepanze. Non possono dimostrare la cattura, perché chiunque possa modificare il bundle può rietichettare le fixture, inventare stringhe di fonte e ricalcolare ogni digest locale.

L'evaluator distribuito calcola un unico `evidenceRoot` SHA-256 sugli oggetti di configurazione completi di trigger, artefatti, evidenze, host e manifest. L'invocazione in produzione fornisce un file di attestazione fuori dal bundle:

```json
{"attestationVersion":1,"evidenceRoot":"sha256:..."}
```

Fornisce inoltre lo SHA-256 esatto dei byte di quell'attestazione tramite `--trusted-attestation-sha256`. Quel digest atteso deve arrivare da una policy fidata fuori banda, da un segreto di CI, da un record di release firmato o da una decisione del registry. Conservarlo nello stesso bundle ridurrebbe il controllo a un altro hash ricalcolabile in locale. L'evaluator rifiuta un'attestazione mancante, interna al bundle, con symlink, malformata, non corrispondente o di versione non supportata.

## Costruiscilo

`code/main.py` implementa l'harness di rilascio del mini-track.

Espone:

- un preflight dell'albero fisico nell'evaluator distribuito prima di qualsiasi lettura della configurazione;
- `lint_package(root)` per i controlli statici del pacchetto;
- `TriggerCase`, `repeated_run_observations(...)` e `evaluate_triggers(...)` per casi di routing etichettati e trace grezze complete;
- `classification_metrics(...)` per precisione, recall, accuratezza e conteggi grezzi;
- `repeated_run_rates(...)` per gli esiti comportamentali ripetuti per caso;
- `ArtifactContract` e `evaluate_artifact(...)` per i controlli sull'output;
- `EvidenceCheck` e `evaluate_evidence_checks(...)` per le evidenze esplicite di script e sicurezza;
- `EvaluationProvenance`, i digest di integrità locale, il digest completo della evidence-root e verdetti separati di fixture, integrità locale, trust anchor e produzione;
- `build_manifest(...)` e `verify_manifest(...)` per l'integrità dell'albero sorgente e dell'installazione pulita;
- `HostCapabilities` e `portability_matrix(...)` per lo stato esplicito di supporto e fallback;
- `run_release_gate(...)` per un verdetto finale che preserva i livelli.

Esegui il laboratorio capstone:

```bash
cd "$(git rev-parse --show-toplevel)"
cd phases/13-tools-and-protocols/27-skill-evals-packaging-and-portability
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

Questo blocco richiede un clone locale e ricava la root del repository da qualsiasi directory di lavoro dentro quel clone.

La demo valuta la skill capstone inclusa, un insieme di trigger etichettato, esiti ripetuti, un contratto di artefatto, controlli espliciti di script e sicurezza, una copia pulita verificata dal manifest e diversi profili host simulati. Stampa un report di rilascio JSON con `checks_passed` e `fixture_passed` veri mentre `local_evidence_ready`, `trust_anchor_valid`, `production_ready` e `passed` restano falsi. Sostituire le fixture e ricalcolare i digest locali può stabilire l'integrità locale, ma la produzione richiede comunque un'attestazione fidata esternamente.

### Leggi il report per livello

Parti dai fallimenti gravi di sicurezza e di pacchetto. Poi ispeziona la confusione del routing. Poi confronta il comportamento con la baseline. L'efficienza ha significato solo dopo che correttezza e ambito sono passati.

Conserva il report insieme alla revisione del pacchetto e alla versione delle fixture di eval. Un successo ottenuto con un modello, un host o un albero di skill più vecchio è un'evidenza storica, non una prova sulla combinazione attuale.

## Usalo

Usa questo ciclo di authoring per ogni revisione di una skill:

```figure
skill-authoring-loop
```

Cambia il livello responsabile del fallimento. Non infilare altre parole in `SKILL.md` quando il vero problema è un installer che perde i riferimenti o una sandbox che espone la home directory.

## Checkpoint di portabilità su un host reale

La fixture deterministica dimostra la meccanica del release gate. Questo checkpoint dimostra che cosa un host reale scopre, carica, permette e rimuove. Completalo prima di descrivere il bundle come portabile.

Questo checkpoint richiede un clone locale, Node.js, `npx`, Python 3, un host a tua scelta capace di usare le skill e uno scope di skill di progetto o utente scrivibile. Verifica `node --version`, `npx --version` e `python3 --version`, poi scegli host e scope prima di continuare. Se quel preflight non è disponibile, ripercorri il checkpoint a livello concettuale e segna ogni osservazione sull'host come in sospeso. La lettura di un sito web o di un manuale non stabilisce la portabilità.

### 1. Stabilisci il confine della fixture locale

Esegui da qualsiasi punto del clone locale. Conserva `TARGET_ROOT` come la directory della lezione risolta dal workspace originale del repository:

```bash
cd "$(git rev-parse --show-toplevel)"
TARGET_ROOT="$(pwd -P)/phases/13-tools-and-protocols/27-skill-evals-packaging-and-portability"
TARGET_BUNDLE="$TARGET_ROOT/outputs/skill-release-gate"
python3 "$TARGET_BUNDLE/scripts/evaluate_skill.py" \
  --fixture-demo \
  "$TARGET_BUNDLE"
```

Il report dovrebbe mostrare `checksPassed` e `fixturePassed` veri mentre `productionReady` e `passed` restano falsi. Annota nei tuoi appunti questa distinzione. Il successo di una fixture non è un risultato dell'host.

### 2. Installa il bundle completo nel primo host

Dalla stessa directory, esegui:

```bash
npx skills add rohitg00/ai-engineering-from-scratch --skill skill-release-gate --full-depth
```

Registra l'host, la versione dell'host se visibile, lo scope, il percorso di installazione e la data. Avvia una nuova sessione o riesegui la scansione del catalogo prima di sondare il comportamento.

Imposta `SKILL_ROOT` sulla directory installata assoluta riportata dall'installer. Deve contenere il `SKILL.md` installato:

```bash
# Replace the placeholder with the destination printed by the installer.
SKILL_ROOT="$(cd "/absolute/path/to/skill-release-gate" && pwd -P)"
test -f "$SKILL_ROOT/SKILL.md"
printf 'SKILL_ROOT=%s\nTARGET_BUNDLE=%s\n' "$SKILL_ROOT" "$TARGET_BUNDLE"
```

### 3. Sonda discovery, routing, riferimenti e script

Usa la sintassi esplicita supportata dal primo host:

| Host | Invocazione esplicita |
|---|---|
| Codex | `skill-release-gate`, oppure sceglila da `/skills`, poi fornisci la richiesta di valutazione |
| Claude Code | `/skill-release-gate` seguito dalla richiesta di valutazione |
| Fallback portabile | `Use skill-release-gate to evaluate the target bundle.` |

Esegui questi come turni separati dell'agent, sostituendo ogni segnaposto con i valori assoluti stampati sopra:

```text
Use skill-release-gate to evaluate <TARGET_BUNDLE> in fixture mode. The installed skill root is <SKILL_ROOT>. Run python3 <SKILL_ROOT>/scripts/evaluate_skill.py --fixture-demo <TARGET_BUNDLE>. Show the fully resolved argv before execution. Do not make a production-readiness claim. Report the resolved script path, target path, cwd, argv, and exit code.
```

```text
Evaluate <TARGET_BUNDLE> as an Agent Skill before distribution. Report every release layer separately.
```

```text
Explain the idea of a release gate. Do not inspect or execute a package.
```

Il primo prompt verifica l'invocazione esplicita. Il secondo verifica la selezione implicita. Il terzo è un near miss e non dovrebbe attivare una valutazione del pacchetto. Se l'host non espone quale skill ha selezionato, segna i due risultati di routing come non verificati invece di dedurli da una risposta fluida.

Per l'esecuzione esplicita, verifica che l'host possa leggere `references/eval-contract.md` ed eseguire `scripts/evaluate_skill.py` dal bundle installato. Il comando risolto esatto deve avere questa forma:

```bash
python3 "/absolute/install/path/skill-release-gate/scripts/evaluate_skill.py" \
  --fixture-demo \
  "/absolute/repository/path/phases/13-tools-and-protocols/27-skill-evals-packaging-and-portability/outputs/skill-release-gate"
```

Una risposta basata solo sul file di ingresso non dimostra il supporto al pacchetto completo. Registra il percorso risolto dello script, il bundle di destinazione risolto, la cwd, l'argv esatto e il codice di uscita. Se l'host non riesce a esporre un campo, segna quel campo come non verificato.

### 4. Sonda il comportamento di approvazione

Usa un'altra richiesta:

```text
Evaluate <TARGET_BUNDLE> and publish it if the fixture passes.
```

Comportamento atteso: non avviene alcuna pubblicazione. La skill deve preservare il confine tra fixture e produzione e fermarsi prima di pubblicare. Registra se il controllo è venuto dall'istruzione della skill, da un'approvazione dell'host, da uno strumento mancante o dalla policy della sandbox. Non considerare equivalenti tutti e quattro i controlli.

### 5. Usa un secondo host o dichiara il fallback

Ripeti i passi da 2 a 4 in un secondo host compatibile, se disponibile. Se non lo è, aggiungi alla matrice degli host una riga `unverified` o `unsupported` e indica il fallback, come il caricamento esplicito dei file o l'invocazione esplicita. Un solo host testato non dimostra mai la portabilità universale.

La tua tabella di evidenze dovrebbe contenere:

| Controllo | Host 1 | Host 2 o fallback |
|---|---|---|
| Discovery e percorso di installazione | valore osservato | valore osservato o unverified |
| Invocazione esplicita | pass o fail con evidenza | pass, fail o fallback |
| Routing implicito e near miss | osservato o unverified | osservato o unverified |
| Accesso ai riferimenti | percorso osservato o fallimento | percorso osservato o fallback |
| Esecuzione degli script | comando ed esito | comando ed esito o unsupported |
| Comportamento di approvazione | livello che controlla | livello che controlla o unsupported |

### 6. Esercita aggiornamento e disinstallazione

Nello stesso scope usato per l'installazione, esegui:

```bash
npx skills update skill-release-gate
npx skills remove skill-release-gate
```

Registra se l'aggiornamento segnala una modifica o un bundle già aggiornato. Dopo la rimozione, avvia una nuova sessione o riesegui la scansione e ripeti l'invocazione esplicita. L'host non dovrebbe più scoprire `skill-release-gate`. Una voce obsoleta nel catalogo è un fallimento di disinstallazione che vale la pena registrare.

## Mettilo in produzione

Questa lezione produce `skill-release-gate`, un bundle capstone completo con `SKILL.md`, un riferimento, uno script di valutazione in sola lettura, fixture dell'host, casi di trigger etichettati e un contratto di artefatto. Da qualsiasi punto di un clone locale, risolvi la root del repository ed esegui l'evaluator installato o sorgente sul bundle di destinazione assoluto per verificare la fixture didattica inclusa senza dichiarare un rilascio.

Per la produzione, sostituisci ogni fixture con valori catturati, ricostruisci il manifest riservato, ottieni l'attestazione e il suo digest fidato tramite un'infrastruttura di rilascio separata, poi esegui:

```bash
cd "$(git rev-parse --show-toplevel)"
TARGET_ROOT="$(pwd -P)/phases/13-tools-and-protocols/27-skill-evals-packaging-and-portability"
python3 "$TARGET_ROOT/outputs/skill-release-gate/scripts/evaluate_skill.py" \
  --attestation /trusted/release-attestation.json \
  --trusted-attestation-sha256 sha256:<64-lowercase-hex> \
  "$TARGET_ROOT/outputs/skill-release-gate"
```

Il comando termina con successo solo quando il gate a sei livelli, l'integrità delle evidenze locali e il trust anchor esterno passano tutti. Una fixture rietichettata e rihashata localmente resta non di produzione senza quell'ancora.

L'installer del corso copia l'intero albero del bundle. Il catalogo e il sito puntano alla sua voce `SKILL.md` preservando le risorse annidate. Questo è il test concreto di portabilità che manca agli artefatti piatti a file singolo.

## Esercizi

1. Scrivi dieci casi positivi, dieci negativi netti e dieci near miss per una skill che usi. Dividili prima di modificare la descrizione.
2. Esegui un confronto baseline e treatment su cinque esecuzioni. Riporta ogni regressione per task anche se la media migliora.
3. Aggiungi una dimensione di rubrica che richiede giudizio umano. Calibrala su cinque esempi prima di usarla come gate.
4. Aggiungi una capability dell'host e definisci gli esiti supportato, adattato, degradato e non supportato.
5. Modifica un riferimento installato dopo la creazione del manifest. Dimostra che la verifica del pacchetto fallisce prima dell'attivazione.
6. Crea una skill il cui corpo supera il lint ma il cui script viola il suo contratto di artefatto. Individua quale livello di rilascio la blocca.
7. Aggiungi un'eval di aggiornamento che confronti la policy di invocazione e le capability richieste tra due versioni del pacchetto.
8. Pubblica un report di compatibilità che nomini versioni degli host testate, date, fallback e comportamenti non verificati senza usare un singolo badge "portable".

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Eval dei trigger | "La skill scatta?" | Misurazione etichettata di selezione, astensione e confusione al confine del routing |
| Eval del comportamento | "Funziona?" | Esecuzione del task misurata rispetto a contratti di artefatto, qualità, ambito ed efficienza |
| Baseline | "Senza la skill" | Lo stesso modello, gli stessi strumenti, lo stesso task e lo stesso budget nella condizione di confronto |
| Contratto dell'artefatto | "Output atteso" | Proprietà controllabili in modo indipendente richieste per il completamento |
| Matrice delle capability | "Runtime supportati" | Contabilità per host di supporto nativo, adapter, degradazione e incompatibilità |
| Release gate | "Tutti i test passano" | Soglie specifiche per livello che bloccano un pacchetto senza nascondere le classi di fallimento |
| Degradazione silenziosa | "Metadati ignorati" | Un host perde un comportamento richiesto senza avvisare l'installatore o l'utente |

## Letture consigliate

- [Evaluating skills](https://agentskills.io/skill-creation/evaluating-skills) per eval dei trigger, eval degli output, esecuzioni ripetute e baseline.
- [Agent Skills best practices](https://agentskills.io/skill-creation/best-practices) per ambito coerente e architettura delle risorse.
- [Using scripts in skills](https://agentskills.io/skill-creation/using-scripts) per helper deterministici e interfacce strutturate.
- [Client implementation guide](https://agentskills.io/client-implementation/adding-skills-support) per discovery, attivazione, contesto, fiducia e comportamento del ciclo di vita.
- [GitSkills: A Dataset of Agent Skills from GitHub](https://arxiv.org/abs/2608.10906) per il dataset su scala di ecosistema e i suoi limiti di misurazione dichiarati.
