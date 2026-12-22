# Agent Skills: contratto portabile e confine del runtime

> Una skill non è un prompt lungo con un nome di file migliore. È un pacchetto individuabile di istruzioni, risorse e helper eseguibili che entra nel contesto di un agent attraverso un contratto di runtime.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 13 · 01 (The Tool Interface), Phase 13 · 05 (Tool Schema Design)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Definire una skill per agent senza confonderla con un prompt, con le istruzioni del repository, con un tool, un hook, un subagent o un plugin.
- Leggere il contratto portabile di `SKILL.md` e separarlo dalle estensioni specifiche del runtime.
- Spiegare scoperta, selezione, attivazione, caricamento delle risorse, uso dei tool e verifica come fasi distinte del ciclo di vita.
- Validare un pacchetto skill prima che un runtime lo inserisca nel catalogo di un agent.
- Scegliere tra una skill, un tool MCP, un hook, un subagent o codice ordinario per un compito concreto.

## Primo successo in dieci minuti

Fallo prima della spiegazione lunga. Creerai una piccola skill, installerai
il bundle completo del reviewer in un vero host di agent, lo invocherai, verificherai
il risultato e lo rimuoverai. Così il ciclo di vita è dimostrato da un risultato osservabile.

### Controlli preliminari per il laboratorio sull'host reale

Il checkpoint sull'host reale richiede Node.js, `npx`, Python 3, un host
compatibile con le skill e i permessi di scrittura nell'ambito di progetto o utente che scegli
nell'installer. Verifica prima i comandi locali:

```bash
node --version
npx --version
python3 --version
```

Decidi quale host e quale ambito userai prima dell'installazione. Se un
requisito non è disponibile, leggi questa lezione sul sito web oppure continua con
l'esercizio manuale sul pacchetto qui sotto. Quell'alternativa insegna il contratto, ma
non dimostra la scoperta da parte dell'host, l'invocazione, l'esecuzione degli script inclusi né
il comportamento della disinstallazione. Lascia quelle osservazioni segnate come in sospeso.

### 1. Parti da una directory di lavoro vuota

Esegui questi comandi da una qualsiasi directory padre in cui tieni i tuoi lavori di studio:

```bash
mkdir -p agent-skills-first-run
cd agent-skills-first-run
TARGET_ROOT="$(pwd -P)"
printf 'TARGET_ROOT=%s\n' "$TARGET_ROOT"
ls -A
```

L'ultimo comando non deve stampare nulla. Se stampa dei file, scegli un'altra
directory vuota, così la revisione ha un confine chiaro.

Crea una directory per la tua prima skill:

```bash
mkdir -p my-first-skill
```

Crea `my-first-skill/SKILL.md` con questo contenuto:

```markdown
---
name: my-first-skill
description: Turn rough meeting notes into a compact decision record when the user asks to capture a technical decision.
---

# Decision record

Extract the decision, context, alternatives, owner, and next review date.
If the notes do not contain a decision, ask one clarifying question instead
of inventing one.
```

Verifica di aver creato il file nella directory prevista:

```bash
test -f my-first-skill/SKILL.md
```

Nessun output e codice di uscita 0 significano che il file esiste.

### 2. Installa il bundle completo del reviewer

Resta in `agent-skills-first-run` ed esegui:

```bash
npx skills add rohitg00/ai-engineering-from-scratch --skill skill-contract-reviewer --full-depth
```

Scegli l'host di agent e l'ambito che stai usando. L'installer deve elencare
`skill-contract-reviewer` e la destinazione in cui ha scritto. `--full-depth` è
obbligatorio perché la skill di questa lezione è un bundle annidato con riferimenti, uno
script e una risorsa.

Imposta `SKILL_ROOT` sulla directory assoluta indicata dall'installer. Deve
essere la directory che contiene il `SKILL.md` installato, non la directory
sorgente della lezione e non l'area di lavoro corrente:

```bash
# Replace the placeholder with the destination printed by the installer.
SKILL_ROOT="$(cd "/absolute/path/to/skill-contract-reviewer" && pwd -P)"
test -f "$SKILL_ROOT/SKILL.md"
printf 'SKILL_ROOT=%s\n' "$SKILL_ROOT"
```

Se la sessione dell'agent era già aperta, avviane una nuova oppure usa il comando di
nuova scansione delle skill di quell'host. Non dare per scontato che ogni host ricarichi a caldo il suo catalogo.

### 3. Invocala in modo esplicito

Nell'agent in cui l'hai installata, con `agent-skills-first-run` come directory
di lavoro, usa la sintassi supportata dal tuo host:

| Host | Invocazione esplicita |
|---|---|
| Codex | `skill-contract-reviewer`, oppure sceglila da `/skills`, poi fornisci la richiesta di revisione |
| Claude Code | `/skill-contract-reviewer` seguito dalla richiesta di revisione |
| Alternativa portabile | `Use skill-contract-reviewer to review the target package.` |

Nella richiesta usa i valori assoluti stampati per `SKILL_ROOT` e `TARGET_ROOT`.
Pretendi che l'host li espanda prima dell'esecuzione e mostri il comando esatto
già risolto, non un comando che dipende dalla directory di lavoro del processo:

```text
Use skill-contract-reviewer to review <TARGET_ROOT>/my-first-skill. The installed bundle root is <SKILL_ROOT>. Run python3 <SKILL_ROOT>/scripts/check_skill.py <TARGET_ROOT>/my-first-skill. Before running it, show the fully resolved argv. Return the validation report, selected primitives, and one sentence for each selection. Include the resolved script path, resolved target path, cwd, argv, and exit code as execution evidence.
```

Il comando risolto deve avere questa forma, senza segnaposto residui:

```bash
python3 "/absolute/install/path/skill-contract-reviewer/scripts/check_skill.py" \
  "/absolute/workspace/path/agent-skills-first-run/my-first-skill"
```

Un risultato valido ha tutte e tre queste proprietà:

1. L'host trova `skill-contract-reviewer` per nome.
2. Il reviewer legge il contratto del pacchetto ed esegue il validatore incluso.
3. La risposta contiene un report di validazione senza errori strutturali per
   l'esempio, più una selezione motivata dei primitivi.

L'evidenza di esecuzione deve inoltre riportare il percorso dello script, quello del target, la cwd, l'argument
vector esatto e il codice di uscita. Un report scorrevole senza questi campi non
dimostra che lo script companion installato sia stato eseguito.

Se l'host segnala che la skill non è disponibile, verifica la destinazione
dell'installazione, riesegui la scansione o riavvia una volta, e ripeti la richiesta esplicita. Non
riscrivere la descrizione della skill per nascondere un errore di installazione.

### 4. Prova la selezione implicita

Avvia un nuovo turno dell'agent e inserisci lo stesso compito senza nominare la skill:

```text
Review <TARGET_ROOT>/my-first-skill as a reusable agent package and tell me whether its package contract is valid.
```

Se l'host mostra le skill selezionate, annota se ha scelto
`skill-contract-reviewer`. Se l'host non espone il routing, segna la selezione
implicita come non verificata. L'invocazione esplicita è l'alternativa portabile.

### 5. Pulisci

Rimuovi solo il bundle del reviewer installato:

```bash
npx skills remove skill-contract-reviewer
```

Seleziona lo stesso host e lo stesso ambito usati durante l'installazione. Dopo una nuova
scansione o una nuova sessione, una richiesta esplicita di `skill-contract-reviewer` dovrebbe segnalare
che non è disponibile. Tieni `my-first-skill` per le lezioni successive, oppure rimuovi la
directory del laboratorio quando hai finito il percorso.

## Il problema

Supponi che il tuo team abbia un flusso di rilascio affidabile. Trova le modifiche già integrate, controlla le note di migrazione, aggiorna il changelog, esegue un comando di packaging e produce una checklist di revisione.

Mettere questo flusso in un solo prompt lo rende facile da incollare e difficile da gestire. Il prompt non ha un'identità stabile, né una regola di scoperta, né un confine per le risorse, né una forma di pacchetto testabile, e non risponde alle domande di base: chi può invocarlo? Quando il modello deve selezionarlo? Quali script può eseguire? Di quali file ci si può fidare? Che cosa sopravvive quando il contesto viene compattato?

L'errore opposto è trattare come skill ogni istruzione riutilizzabile. Convenzioni del repository, automazione deterministica, tool esterni, hook di eventi e agent delegati risolvono problemi diversi. Ficcarli tutti in `SKILL.md` produce una directory che sembra portabile ma dipende dal comportamento non documentato di un solo host.

Il primo compito di ingegneria è la classificazione. Decidi che cos'è l'artefatto prima di decidere come impacchettarlo.

## Il concetto

### Le skill codificano conoscenza procedurale

Una skill per agent è una directory il cui punto d'ingresso è `SKILL.md`. Il file d'ingresso contiene un frontmatter YAML seguito da istruzioni in Markdown. La directory può contenere anche riferimenti, script e risorse.

```figure
skill-package-anatomy
```

L'unità di deploy è la directory, non il solo file Markdown. Un `SKILL.md` copiato da solo, con i riferimenti mancanti, è un pacchetto rotto anche se il frontmatter viene letto correttamente.

### Le astrazioni vicine

| Artefatto | Compito principale | Quando viene caricato o eseguito | Che cosa non deve scambiarsi per |
|---|---|---|---|
| Prompt | Dare forma a una singola interazione con il modello | Incluso da un'applicazione o dall'utente | Un pacchetto versionato con risorse |
| Istruzioni del repository | Spiegare le regole permanenti di una codebase | Un runtime di coding entra in quell'ambito | Un flusso di lavoro riutilizzabile |
| Skill per agent | Fornire conoscenza procedurale riutilizzabile | Attivazione esplicita o implicita | Un confine di autorizzazione rigido |
| Tool MCP | Esporre una capacità remota tipizzata | Il modello o l'applicazione lo chiama | Una procedura operativa dettagliata |
| Hook | Eseguire logica deterministica a un evento | Si verifica l'evento dichiarato | Un routing probabilistico del modello |
| Subagent | Delegare lavoro con contesto e stato separati | Un orchestratore lo crea o lo chiama | Un bundle statico di istruzioni |
| Plugin | Distribuire un'estensione di runtime più ampia | L'host lo installa o lo abilita | Il contratto portabile della skill in sé |
| Libreria di skill apprese | Conservare comportamenti scoperti con l'esperienza | Una policy recupera un programma o una traiettoria precedente | Un pacchetto `SKILL.md` conforme agli standard |

Una skill di rilascio può dire all'agent come ispezionare un rilascio. Un server MCP può esporre il registro dei rilasci. Un hook può vietare i push diretti. Un subagent può verificare in modo indipendente il candidato. Questi pezzi si compongono perché mantengono responsabilità diverse.

### La parola "skill" indica due idee diverse

I sistemi di ricerca chiamano a volte skill un programma appreso, una traiettoria riuscita o un frammento di policy specifico per un ambiente. Un agent può creare questi artefatti durante l'esplorazione, recuperarli per somiglianza con il compito, eseguirli e rivedere la libreria in base al feedback. Phase 14 · 10 costruisce una libreria di questo tipo, per l'apprendimento continuo.

Una Agent Skill in questo mini-percorso è un'altra cosa. È un pacchetto scritto da un autore, con un contratto dichiarato sul filesystem, metadati di catalogo, divulgazione progressiva, invocazione mediata dal runtime e tool controllati dall'host. Può essere generata o migliorata da un agent, ma l'apprendimento non è richiesto dal formato.

| Dimensione | Pacchetto Agent Skill | Libreria di skill apprese |
|---|---|---|
| Unità principale | Directory con `SKILL.md` | Programma, policy, traiettoria o record di memoria |
| Creazione | Scritta, generata o curata | Di solito scoperta dall'esperienza nell'ambiente |
| Selezione | Descrizione di catalogo più policy del runtime | Recupero o policy sullo stato del compito |
| Esecuzione | Il modello segue le istruzioni e chiama i tool dell'host | L'ambiente esegue un comportamento o un artefatto di codice memorizzato |
| Portabilità | Il contratto del pacchetto può passare tra host compatibili | Spesso legata a un solo ambiente e spazio di azioni |
| Valutazione | Routing, artefatto, sicurezza e compatibilità con l'host | Ricompensa, tasso di successo, trasferimento e crescita della libreria |

Entrambe le idee impacchettano competenza riutilizzabile. Non devono condividere affermazioni sull'implementazione solo perché condividono il nome.

### Il nucleo portabile

La specifica Agent Skills richiede due campi di frontmatter:

```yaml
---
name: release-readiness
description: Inspect a release candidate when the user asks whether a version is ready to publish.
---
```

`name` è l'identificatore stabile. Deve rispettare le regole di denominazione della specifica e coincidere con la directory padre. `description` è sia documentazione sia metadato di routing. Deve dire che cosa fa la skill e quando si applica.

I campi opzionali portabili sono:

| Campo | Scopo | Nota sulla portabilità |
|---|---|---|
| `license` | Indicare i termini del pacchetto | Specifica di base |
| `compatibility` | Indicare i requisiti dell'ambiente | Specifica di base |
| `metadata` | Trasportare dati di estensione in forma di stringhe | Specifica di base |
| `allowed-tools` | Suggerire tool pre-approvati | Sperimentale; il supporto degli host varia |

Il corpo Markdown contiene le istruzioni operative. Deve definire il flusso di lavoro, i punti di decisione, il comportamento in caso di errore e i percorsi diretti alle risorse di supporto.

```markdown
# Release readiness

Use this workflow for a release candidate, not for ordinary development builds.

1. Read `references/release-policy.md`.
2. Run `python3 scripts/inspect_release.py --format json`.
3. Stop if the report contains a blocking failure.
4. Produce the checklist from `assets/release-checklist.md`.
5. Ask for approval before any publish or tag action.
```

### Le estensioni di runtime sono un secondo livello

Alcuni host accettano frontmatter aggiuntivo o configurazione companion. Quei campi possono essere utili, ma non sono automaticamente portabili.

| Comportamento | Esempio di estensione dell'host | Nucleo portabile? |
|---|---|:---:|
| Nascondere una skill dal routing del modello mantenendo l'invocazione diretta dell'utente | `disable-model-invocation` | No |
| Nascondere una skill dal menu dei comandi dell'utente mantenendo il routing del modello | `user-invocable` | No |
| Mostrare l'aiuto sugli argomenti in un menu di comandi | `argument-hint` | No |
| Eseguire la skill in un contesto delegato | `context`, `agent` | No |
| Fissare le impostazioni del modello o del ragionamento | `model`, `effort` | No |
| Registrare automazioni legate al ciclo di vita | `hooks` | No |
| Disattivare l'invocazione implicita in Codex | policy di `agents/openai.yaml` | No |

Tratta ogni estensione come un adattatore. Mantieni valido il flusso di lavoro di base anche senza, documenta l'alternativa e testa l'host che la usa. Un runtime può ignorare un campo sconosciuto, rifiutarlo o conservarlo senza implementarne il comportamento.

### Il frontmatter è metadato eseguibile

I metadati cambiano il comportamento del sistema prima che il corpo della skill venga letto.

- Un `name` malformato può far fallire la scoperta.
- Una `description` vaga può instradare le richieste sbagliate.
- Un flag riservato agli umani può togliere la skill dal catalogo del modello.
- Un'autorizzazione sui tool può cambiare il fatto che l'host chieda il permesso.
- Un'impostazione di contesto può spostare l'esecuzione in una sessione agent separata.

Rivedi il frontmatter come codice di configurazione. Validalo, versionalo e includi il suo comportamento negli eval.

### Il ciclo di vita della skill

```figure
skill-runtime-lifecycle
```

Ogni freccia è un confine con i propri modi di fallire.

1. La **scoperta** trova i possibili pacchetti nelle posizioni configurate.
2. La **validazione** rifiuta i pacchetti malformati o non sicuri prima della pubblicazione nel catalogo.
3. La **catalogazione** espone un `name` e una `description` compatti, non il pacchetto intero.
4. La **selezione** decide se la skill è pertinente.
5. L'**attivazione** carica il corpo nel contesto visibile al modello.
6. La **divulgazione** legge riferimenti o risorse solo quando un ramo del flusso li richiede.
7. L'**esecuzione** usa i tool dell'host secondo le sue regole di permessi e isolamento.
8. La **verifica** controlla l'artefatto prodotto in modo indipendente dall'affermazione del modello.

Fondere queste fasi genera modelli mentali sbagliati. Una skill scoperta non è attiva. Una skill attiva non è autorizzata a fare tutto ciò che descrive. Una chiamata a un tool consentita non è la prova che il risultato sia corretto.

### Skill e tool sono ortogonali

MCP risponde a: "Quali capacità può chiamare questa applicazione e quali sono i loro schemi?" Una skill risponde a: "Come dovrebbe un agent affrontare questa classe di compiti?"

```figure
skill-tool-orthogonality
```

La skill può nominare un tool, ma è l'host a possedere il vero registro delle capacità. Se il tool è assente, la skill deve indicare un'alternativa o fallire in modo chiaro. Non deve mai far intendere che nominare una capacità la crei.

### Skill e istruzioni del repository hanno ambiti diversi

Le istruzioni del repository descrivono l'ambiente in cui ti trovi già: comandi, convenzioni, file generati e confini. Una skill fornisce una procedura riutilizzabile per un compito che può ricorrere in molti repository.

Quando si applicano entrambe, la richiesta attiva dell'utente e le regole del repository vincolano la skill. Una skill generica di refactoring non deve scavalcare una regola del repository che vieta di modificare i file generati.

### Le skill non si importano a vicenda

Una skill può indicare all'agent di invocarne un'altra, ma questo non è un import a livello di linguaggio. La seconda skill passa comunque per scoperta, idoneità, attivazione, permessi e gestione del contesto del runtime.

Scrivi le dipendenze tra skill come archi osservabili del flusso di lavoro:

```markdown
After producing the candidate changelog, invoke the `release-risk-review` skill.
Pass the candidate path and require a blocking or non-blocking verdict.
If that skill is unavailable, stop and report the missing dependency.
```

Così la dipendenza è testabile e l'host ha modo di far rispettare la policy.

## Costruiscilo

`code/main.py` implementa un piccolo validatore orientato agli standard e un selettore di artefatti. Usa solo la libreria standard, così ogni regola resta visibile.

Il validatore espone:

- `parse_frontmatter(text)` per separare i metadati dal corpo.
- `validate_skill_text(text, directory_name, allowed_runtime_extensions=())` per controllare campi obbligatori, denominazione, estensioni sconosciute, presenza del corpo e limiti portabili.
- `ValidationIssue` e `SkillReport` per restituire evidenze strutturate invece di un unico booleano opaco.
- `FrontmatterSyntaxError` per l'input che non si può interpretare in modo sicuro.

Il selettore espone `TaskShape` e `select_primitives(task)`. Associa i bisogni di un compito a codice ordinario, istruzioni del repository, una skill, un hook, un subagent o un tool MCP.

Esegui il laboratorio:

```bash
cd "$(git rev-parse --show-toplevel)"
cd phases/13-tools-and-protocols/22-skills-and-agent-sdks
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

Questo blocco di comandi richiede un clone locale e deve partire da un punto qualsiasi
di quel clone, così che `git rev-parse --show-toplevel` possa risolvere la radice del repository.

La demo stampa JSON per una skill portabile valida, una skill con estensioni dell'host, un pacchetto non valido e diverse decisioni sulla forma dei compiti. Ispeziona i codici dei problemi. Un validatore di pacchetti deve spiegare come correggere un artefatto senza tirare a indovinare al posto dell'autore.

### L'ordine di validazione conta

Valida i fatti strutturali economici prima delle regole di contenuto più profonde:

```figure
skill-validation-order
```

Questo ordine evita che gli errori secondari nascondano la prima invariante violata.

## Usalo

Prima di scrivere una skill, compila questa scheda decisionale:

| Domanda | Se sì | Primitivo probabile |
|---|---|---|
| Serve un giudizio del modello riutilizzabile su più passaggi? | La procedura è stabile ma le decisioni variano | Skill |
| Deve succedere ogni volta che scatta un evento? | Perdere anche una sola esecuzione è inaccettabile | Hook o codice applicativo |
| Il modello ha bisogno di una capacità esterna con input tipizzati? | L'operazione vive fuori dal contesto del modello | Tool o server MCP |
| Il lavoro richiede contesto, stato o responsabilità isolati? | Un worker separato restituisce un risultato delimitato | Subagent |
| Questa guida è specifica di un solo repository? | Descrive comandi e vincoli locali | Istruzioni del repository |
| Basta una sola interazione? | Non serve alcun ciclo di vita del pacchetto | Prompt |

Molti flussi di produzione usano più di una riga. La scheda evita che un solo artefatto finga di offrire ogni proprietà.

## Mettilo in produzione

Questa lezione produce il bundle `skill-contract-reviewer` sotto `outputs/`. Contiene:

- un `SKILL.md` portabile che rivede un pacchetto skill proposto;
- checklist di riferimento per il contratto portabile e per la selezione dei primitivi;
- uno script di validazione deterministico;
- fixture sulla forma dei compiti che coprono prompt, skill, tool, hook, codice ordinario e subagent.

Installa il bundle completo, non solo il suo file d'ingresso:

```bash
cd "$(git rev-parse --show-toplevel)"
python3 scripts/install_skills.py /tmp/aiefs-skills --phase 13 --type skill
```

L'installer del corso riporta ogni skill della Phase 13 copiata e scrive
`/tmp/aiefs-skills/manifest.json`. Questa destinazione pulita verifica la forma del pacchetto;
il ciclo del primo successo qui sopra verifica scoperta e invocazione in un host reale.

Le lezioni seguenti approfondiscono ogni fase del ciclo di vita. La lezione 24 costruisce scoperta e divulgazione progressiva. La lezione 25 costruisce policy di invocazione e routing. La lezione 26 separa i permessi dal sandboxing. La lezione 27 trasforma l'intero pacchetto in un artefatto di rilascio valutato.

## Esercizi

1. Classifica cinque flussi di lavoro del tuo team usando `TaskShape`. Difendi ogni caso in cui scegli più di un primitivo.
2. Aggiungi test di confine che dimostrino che un valore di `compatibility` di 500 caratteri passa e che uno di 501 caratteri fallisce come errore di specifica.
3. Aggiungi un'estensione di runtime alla allowlist. Scrivi un test che dimostri che lo stesso file resta distinguibile da una skill solo portabile.
4. Dividi un prompt di 400 righe in `SKILL.md`, un riferimento, un contratto di script e un template di output. Fai in modo che ogni file si occupi di un solo tipo di informazione.
5. Progetta una risposta di errore per una skill che fa riferimento a un tool MCP non disponibile. Non sostituire in silenzio un tool con uno dai permessi più ampi.
6. Rivedi una skill esistente ed etichetta ogni frase come routing, procedura, policy, puntatore a riferimento o contratto di output. Sposta ciò che non appartiene.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Agent skill | "Un prompt salvato" | Una directory individuabile di istruzioni procedurali e risorse opzionali |
| Nucleo portabile | "I campi che ogni runtime condivide" | Il contratto definito dalla specifica Agent Skills |
| Estensione di runtime | "Frontmatter in più" | Configurazione specifica dell'host il cui comportamento richiede un adattatore compatibile |
| Attivazione | "La skill è stata eseguita" | Il corpo della skill è entrato nel contesto visibile al modello; l'esecuzione può arrivare dopo |
| Dipendenza tra skill | "Importare un'altra skill" | Un arco di invocazione mediato dal runtime, con controlli di disponibilità e di policy |
| Contratto del tool | "Uno schema di funzione" | Input, output, permessi, effetti collaterali, errori ed evidenze per una capacità |

## Letture consigliate

- [Agent Skills specification](https://agentskills.io/specification) per il contratto portabile di directory e frontmatter.
- [Agent Skills best practices](https://agentskills.io/skill-creation/best-practices) per ambito, istruzioni e organizzazione delle risorse.
- [OpenAI: Build skills](https://learn.chatgpt.com/docs/build-skills) per il comportamento attuale di scoperta e invocazione in Codex.
- [Claude Code skills](https://code.claude.com/docs/en/skills) per le estensioni di invocazione, argomenti, tool e contesto delegato di un runtime.
