# Discovery delle skill e progressive disclosure

> Una skill diventa utile prima che il suo corpo venga caricato. Nome e descrizione si guadagnano un posto nel catalogo; i file più profondi entrano nel contesto solo quando il task li raggiunge.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 13 · 22 (Agent Skills: Portable Contract and Runtime Boundary)
**Time:** ~105 minutes

## Obiettivi di apprendimento

- Costruire una pipeline di discovery sul filesystem che separi scope, validazione, policy di collisione e pubblicazione del catalogo.
- Spiegare i tre livelli di disclosure: metadati del catalogo, istruzioni attive e risorse specifiche del task.
- Progettare i riferimenti in modo che un agent raggiunga direttamente il dettaglio necessario senza caricare l'intero pacchetto.
- Gestire il budget dello spazio del catalogo in modo indipendente dal contesto delle skill attive.
- Rifiutare path traversal e symlink escape quando una skill legge le proprie risorse.

## Il problema

Il tuo agent ha 200 skill installate. Caricare all'avvio della sessione ogni `SKILL.md`, file di riferimento, script e template seppellirebbe il task corrente sotto procedure irrilevanti. Non caricare nulla costringerebbe l'utente a ricordare i percorsi esatti del filesystem.

Il compromesso abituale è un catalogo: mostri al modello un'identità compatta e una descrizione di routing per ogni skill idonea, poi carichi il corpo completo solo dopo la selezione. Questo crea due nuovi problemi di ingegneria.

Primo, la discovery non è solo una ricerca ricorsiva di file. Le skill possono esistere negli scope di progetto, utente, amministratore, plugin o built-in. Due pacchetti possono avere lo stesso nome. Un symlink può puntare fuori dalla root fidata. Un pacchetto malformato può consumare spazio del catalogo o diventare impossibile da invocare.

Secondo, la progressive disclosure può diventare una confusione progressiva. Se `SKILL.md` dice "leggi la guida pertinente" e il pacchetto contiene dodici guide, il modello deve tirare a indovinare. Se ogni guida rimanda ad altri tre file, il caricamento diventa una visita illimitata di un grafo.

Un buon runtime rende la discovery deterministica e la disclosure intenzionale.

## Il concetto

### La discovery è una pipeline da compilatore

Tratta il filesystem come input sorgente. Non pubblicare percorsi grezzi direttamente al modello.

```figure
skill-discovery-pipeline
```

Ogni stadio dovrebbe produrre dati strutturati e fallimenti strutturati. Un log di discovery dovrebbe rispondere a queste domande:

- Quali root sono state cercate?
- Quali candidati sono stati trovati?
- Quali candidati sono stati rifiutati e perché?
- Quale pacchetto ha vinto una collisione?
- Quali voci del catalogo sono state accorciate o omesse a causa del budget?

Senza queste evidenze, "il modello non ha usato la mia skill" è quasi impossibile da diagnosticare.

### Lo scope è una policy di runtime

La specifica portabile definisce un pacchetto di skill, non un percorso di installazione universale né un ordine di precedenza. È l'host a decidere dove cercare.

Un runtime generico potrebbe usare questi scope:

| Scope | Root di esempio | Proprietà prevista |
|---|---|---|
| Workspace | `<repo>/.agents/skills/` | Maintainer del progetto |
| User | `<user-data>/skills/` | Un singolo sviluppatore |
| Administrator | `<system>/skills/` | Policy della macchina o dell'organizzazione |
| Plugin | Un bundle di plugin firmato | Publisher e installatore del plugin |
| Built-in | Pacchetto del runtime | Vendor del runtime |

Ad agosto 2026, Codex documenta la discovery di progetto da `$CWD/.agents/skills` attraverso le directory antenate fino alla root del repository, più le posizioni utente, amministratore e built-in. Supporta directory di skill con symlink. I nomi duplicati possono comparire entrambi invece di essere uniti. Questi sono comportamenti di Codex, non requisiti di `SKILL.md`; quando scrivi un adapter, verifica la [documentazione attuale delle skill di Codex](https://learn.chatgpt.com/docs/build-skills).

Non inventare mai la precedenza dai nomi delle directory. Dichiarala come policy e testala. Il laboratorio della lezione usa un rank intero esplicito per ogni `Scope`, così lo stesso insieme di candidati si risolve sempre allo stesso modo.

### Le collisioni richiedono un'identità oltre `name`

Due pacchetti chiamati `release-readiness` possono essere entrambi legittimi. Uno può essere un override del workspace e uno un default dell'utente. Una voce di catalogo ha quindi bisogno almeno di:

```json
{
  "name": "release-readiness",
  "description": "Inspect a release candidate for this repository.",
  "scope": "workspace",
  "source": "/repo/.agents/skills/release-readiness",
  "selected": true
}
```

Le policy di collisione più comuni includono:

| Policy | Vantaggio | Rischio |
|---|---|---|
| Tenere ogni candidato | Niente viene nascosto | Il modello vede nomi ambigui |
| Vince lo scope a precedenza più alta | Invocazione semplice | Un pacchetto locale può oscurare uno fidato |
| Rifiutare i duplicati | Nessun shadowing silenzioso | Gli override legittimi smettono di funzionare |
| Qualificare i nomi per fonte | Identità esplicita | I nomi visibili all'utente diventano più lunghi |

Scegli una sola policy per l'host. Conserva nella diagnostica i candidati rifiutati o oscurati, anche quando sono assenti dal catalogo del modello.

### Tre livelli di disclosure

La specifica Agent Skills descrive un caricamento a stadi. Il punto chiave è che ogni livello ha uno scopo diverso.

```figure
skill-disclosure-levels
```

#### Livello 1: metadati del catalogo

Il modello ha bisogno di informazioni sufficienti per distinguere la skill dalle sue vicine. La specifica stima circa 100 token per voce di catalogo, ma la serializzazione e la tokenizzazione effettive spettano all'host.

Una buona descrizione ha due proposizioni:

```yaml
description: Validate a release candidate and produce a readiness report. Use when the user asks whether a version, tag, or package is ready to publish.
```

La prima proposizione dichiara la capacità. La seconda dichiara il confine del trigger. La Lesson 25 valuta questo confine con prompt positivi e prompt near-miss.

#### Livello 2: istruzioni attive

Dopo l'attivazione, il corpo dovrebbe funzionare come una mappa e una procedura. La specifica raccomanda di tenere `SKILL.md` sotto le 500 righe. È un segnale di design, non un obiettivo da riempire.

Il corpo dovrebbe contenere:

- il confine del task;
- il flusso di lavoro di default;
- le condizioni di ramificazione;
- riferimenti diretti ai file più profondi;
- i contratti di strumenti e script;
- il comportamento in caso di errore e di arresto;
- l'output atteso e la sua verifica.

Non spostare il flusso centrale in un riferimento solo per accorciare il file di ingresso. L'attivazione deve dare al modello contesto sufficiente per iniziare correttamente.

#### Livello 3: risorse di supporto

I riferimenti forniscono prosa o dati. Gli script forniscono calcolo deterministico. Gli asset vengono copiati, compilati o trasformati in deliverable, non trattati come istruzioni.

| Directory | Il modello la legge? | Il modello la esegue? | Contenuto tipico |
|---|:---:|:---:|---|
| `references/` | Sì, quando serve | No | schemi, policy, guide di dominio |
| `scripts/` | Può ispezionarla | Tramite uno strumento autorizzato | validatori, convertitori, collettori |
| `assets/` | Solo se utile | No | template, fixture, immagini, file di partenza |

Questi nomi sono convenzioni, non capacità magiche. L'host ha comunque bisogno di accesso ai file e di uno strumento di esecuzione.

### I riferimenti specifici per ramo battono gli scarichi per argomento

Scrivi il file di ingresso come una mappa di decisione:

```markdown
## Choose the path

- For a Python package, read `references/python-release.md`.
- For a container image, read `references/container-release.md`.
- For a documentation-only release, read `references/docs-release.md`.
- If the release combines artifact types, read only the guides for those artifacts.
```

Così ogni riferimento ha una condizione di caricamento osservabile. "Leggi `references/` per saperne di più" no.

Mantieni il grafo dei riferimenti poco profondo. Le linee guida ufficiali raccomandano link diretti da `SKILL.md` ed evitare catene profonde. Un solo hop rende verificabile la raggiungibilità e riduce la probabilità che un vincolo necessario non entri mai nel contesto.

```figure
skill-reference-map
```

### Il budget del catalogo e il contesto attivo sono budget diversi

Sia `c_i` il costo serializzato nel catalogo della skill `i`, `B_c` il budget del catalogo, `b_j` il costo del corpo attivo e `r_k` le risorse effettivamente caricate.

```text
catalog_cost = sum(c_i for every published skill)
active_cost = sum(b_j for every activated skill) + sum(r_k for every disclosed resource)
```

Ridurre un budget non riduce automaticamente l'altro. Descrizioni brevi possono risparmiare spazio nel catalogo mentre un corpo attivato di 900 righe travolge comunque il task. Dividere il corpo in riferimenti può ridurre il costo attivo solo se il runtime e le istruzioni evitano davvero di caricare i rami irrilevanti.

Codex attualmente assegna alla lista iniziale delle skill un budget pari al 2 percento della finestra di contesto quando la dimensione della finestra è nota. Il valore di 8.000 caratteri è solo un fallback quando quella dimensione non è nota; non è un secondo limite da combinare con la regola del 2 percento. Quando il catalogo supera il budget applicabile, le descrizioni possono essere accorciate o omesse. Considera quei valori come policy attuale di Codex, non come una proprietà dello standard Agent Skills.

### I percorsi delle risorse sono un confine di fiducia

Una skill dovrebbe leggere solo file interni al proprio pacchetto. I controlli letterali sul prefisso della stringa non bastano:

```text
references/../../../../.ssh/config
references/external-link -> /private/company-secrets
```

Risolvi la root del pacchetto e il candidato con la semantica del filesystem, rifiuta gli input assoluti e verifica che il candidato risolto resti sotto la root risolta. Decidi prima della discovery se i symlink sono ammessi. Se lo sono, controlla ogni volta il target risolto.

```figure
skill-resource-containment
```

Il contenimento del percorso non stabilisce la fiducia nel contenuto. Un riferimento valido dentro il pacchetto può comunque contenere istruzioni malevole. La Lesson 26 affronta quella minaccia.

### Il caricamento deve essere osservabile

Registra gli eventi di disclosure senza loggare segreti:

```json
{
  "event": "skill.resource.loaded",
  "skill": "release-readiness",
  "resource": "references/python-release.md",
  "reason": "candidate contains pyproject.toml",
  "bytes": 2840
}
```

Il motivo trasforma una scelta di contesto in evidenza rivedibile. Aiuta anche a individuare le istruzioni che spingono l'agent a caricare ogni file "per sicurezza".

## Costruiscilo

`code/main.py` costruisce un motore deterministico di discovery e disclosure.

La superficie di discovery include:

- `Scope` per i metadati di fonte e precedenza;
- `SkillCandidate` per un candidato del filesystem non ancora validato;
- `discover_scope(scope)` per enumerare le directory di skill immediate;
- `resolve_collisions(candidates, precedence)` per applicare un'unica policy dichiarata;
- `CatalogEntry` e `build_catalog(...)` per pubblicare metadati limitati;
- `CatalogBudget` per contabilizzare le voci serializzate senza fingere che i caratteri siano token universali.

La superficie di disclosure include:

- `load_skill_body(entry, ...)` per l'attivazione del Livello 2;
- `validate_reference(skill_dir, reference)` per il contenimento del percorso;
- `load_reference(...)` per letture limitate del Livello 3.

Esegui il laboratorio:

```bash
cd "$(git rev-parse --show-toplevel)"
cd phases/13-tools-and-protocols/24-skill-discovery-and-progressive-disclosure
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

Questo blocco richiede un clone locale e ricava la root del repository da qualsiasi directory di lavoro dentro quel clone.

La demo crea scope temporanei di progetto e utente, inserisce una collisione, costruisce un catalogo con un budget volutamente piccolo, attiva una skill e tenta sia una lettura valida di un riferimento sia una traversal escape. Non viene installato alcun file permanente.

### Perché la discovery è superficiale

`discover_scope` controlla le directory figlie immediate alla ricerca di `SKILL.md`. Non tratta ricorsivamente ogni `SKILL.md` annidato come pacchetto separato. Questo preserva il confine del pacchetto ed evita di pubblicare per errore esempi o fixture contenuti in una skill installata.

### Perché il laboratorio non analizza YAML arbitrario

Il laboratorio supporta il frontmatter scalare necessario al suo catalogo. Un runtime di produzione dovrebbe usare un parser YAML sicuro con uno schema esplicito, limiti di dimensione e la costruzione di oggetti personalizzati disabilitata. "Solo stdlib" è un vincolo didattico, non il permesso di inventare in silenzio un dialetto YAML parziale.

## Usalo

Applica questa checklist a qualsiasi adapter di discovery:

1. Elenca ogni root configurata e chi può scriverci.
2. Stabilisci se i pacchetti con symlink sono ammessi.
3. Valida nome del pacchetto, nome della directory, metadati richiesti e dimensione del corpo di ingresso.
4. Conserva fonte e scope nell'identità interna.
5. Dichiara e testa il comportamento sui nomi duplicati.
6. Misura il catalogo serializzato esatto inviato al modello.
7. Registra perché un corpo o una risorsa è stato caricato.
8. Mantieni le letture delle risorse dentro la root del pacchetto risolta.
9. Fallisci in modo chiaro quando un file referenziato manca.
10. Ricostruisci il catalogo quando cambiano installazioni o policy.

## Mettilo in produzione

Questa lezione produce il bundle `skill-catalog-builder`. Scansiona root ordinate esplicitamente, rifiuta i file di ingresso con symlink e le discrepanze tra nome e directory, risolve le collisioni tra scope diversi, rifiuta i duplicati a pari precedenza e adatta i metadati selezionati ai budget dichiarati per voce, per descrizione e in caratteri serializzati.

Il suo report JSON contiene voci selezionate, candidati oscurati, voci omesse, errori di validazione, precedenza e uso del budget. Il caricamento di corpo e riferimenti resta un'operazione di runtime separata, quindi il costruttore del catalogo non esegue script né ammette l'intero pacchetto nel contesto.

## Esercizi

1. Aggiungi uno scope plugin e collocalo tra la precedenza user e quella built-in. Dimostra il risultato della collisione con un test.
2. Cambia la policy di collisione da precedenza più alta a nomi qualificati. Conserva entrambe le voci nel catalogo.
3. Aggiungi un limite di dimensione in byte a `load_reference`. Testa un file esattamente al limite e uno un byte sopra.
4. Crea due descrizioni che suonino quasi identiche. Riscrivile in modo che i confini dei trigger non si sovrappongano.
5. Aggiungi un manifest con gli hash di ogni riferimento e script. Rileva una risorsa modificata prima di caricarla.
6. Strumenta la demo per riportare separatamente i conteggi di byte del Livello 1, 2 e 3.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Skill discovery | "Trova ogni SKILL.md" | Cercare negli scope configurati, validare i pacchetti, associare la provenienza e applicare la policy |
| Catalogo delle skill | "L'elenco delle skill installate" | Metadati di routing compatti, visibili al modello, per i pacchetti idonei |
| Policy di collisione | "Quale duplicato vince" | Una regola dichiarata per candidati con lo stesso nome provenienti da fonti diverse |
| Progressive disclosure | "Lazy loading" | Ammissione a stadi nel contesto, dal catalogo al corpo alle risorse specifiche per ramo |
| Grafo dei riferimenti | "I file collegati dalla skill" | La struttura delle risorse raggiungibili e le loro condizioni di caricamento |
| Contenimento del percorso | "Resta nella cartella" | Verificare che i target risolti delle risorse restino dentro la root del pacchetto risolta |

## Letture consigliate

- [Agent Skills specification](https://agentskills.io/specification) per la forma del pacchetto e i livelli di progressive disclosure.
- [Optimizing skill descriptions](https://agentskills.io/skill-creation/optimizing-descriptions) per i metadati di routing del catalogo.
- [Agent Skills best practices](https://agentskills.io/skill-creation/best-practices) per i riferimenti diretti e la dimensione del file di ingresso.
- [OpenAI: Build skills](https://learn.chatgpt.com/docs/build-skills) per gli scope di discovery e i limiti del catalogo attuali di Codex.
