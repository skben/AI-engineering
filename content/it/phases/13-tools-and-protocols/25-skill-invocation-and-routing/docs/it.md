# Invocazione e routing delle skill

> L'invocazione è una decisione di autorità seguita da una decisione di pertinenza. Una buona descrizione aiuta il modello a scegliere; una buona policy decide se quella scelta è consentita.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 13 · 24 (Skill Discovery and Progressive Disclosure)
**Time:** ~105 minutes

## Obiettivi di apprendimento

- Distinguere l'invocazione esplicita dell'utente, l'invocazione implicita del modello, l'invocazione dell'applicazione e l'invocazione da skill a skill.
- Modellare la visibilità per l'utente e l'idoneità per il modello come dimensioni di policy indipendenti.
- Scrivere descrizioni di routing con trigger positivi e confini near-miss.
- Separare idoneità, selezione, attivazione, binding degli argomenti ed esecuzione nelle trace e nei test.
- Adattare i campi di invocazione specifici del runtime senza presentarli come frontmatter portabile.

## Il problema

Installi una skill `database-migration`. L'utente può eseguirla per nome, ma anche il modello vede la sua descrizione e la seleziona quando qualcuno fa una domanda generica sui database. La skill propone allora una modifica dello schema per un task che richiedeva solo una spiegazione.

Aggiungi `user-invocable: false`, aspettandoti di impedire alle persone di eseguirla a mano. In un altro runtime quel campo viene ignorato. Aggiungi `disable-model-invocation: true`, aspettandoti che la skill sparisca del tutto. Nel runtime che lo comprende, l'utente può comunque invocarla esplicitamente.

Non c'è nulla di sbagliato nei nomi dei campi. A essere sbagliato è il modello mentale. "L'utente la vede", "il modello la può selezionare", "l'applicazione la può precaricare" e "gli strumenti al suo interno possono eseguire" sono fatti separati. Un singolo booleano chiamato `invocable` non può esprimerli.

Il routing ha un secondo modo di fallire. Se le descrizioni sono vaghe, diverse skill diventano plausibili. Se le descrizioni sono imbottite di parole chiave, task non correlati le attivano. Il catalogo è un'interfaccia probabilistica: abbastanza compatta da starci, abbastanza specifica da instradare.

## Il concetto

### Cinque canali possono avviare il ciclo di vita

| Attore | Forma dell'invocazione | Uso tipico | Rischio principale |
|---|---|---|---|
| Utente umano | Nomina una skill nella UI o nel prompt | Selezione deliberata del flusso di lavoro | L'utente si aspetta una disponibilità o un'autorità che l'host non concede |
| Modello o agent autonomo | Seleziona una voce del catalogo dal contesto del task | Procedura esperta automatica | Routing falso positivo |
| Applicazione | Attiva o precarica una skill tramite codice di runtime | Flusso di prodotto fisso | Accoppiamento nascosto a un solo host |
| Un'altra skill o subagent | Richiede una skill precisa come dipendenza del flusso | Composizione | Cicli, dipendenza mancante o contaminazione del contesto |
| Harness di valutazione | Attiva una skill precisa in uno scenario fisso | Misurazione ripetibile | Testa la skill aggirando per errore la policy di produzione oggetto di studio |

La specifica portabile Agent Skills definisce il pacchetto. Non standardizza un'unica UI universale a slash command, un flag di routing implicito, un'API applicativa o un ciclo di vita dei subagent.

### Le cinque fasi dell'invocazione

```figure
skill-invocation-stages
```

Usa queste parole con precisione:

- **Idonea (eligible)** significa che la policy permette a questo attore di richiedere la skill.
- **Selezionata (selected)** significa che l'utente l'ha nominata o che un router l'ha giudicata pertinente.
- **Attivata (activated)** significa che le sue istruzioni sono entrate nel contesto di lavoro.
- **In esecuzione (executing)** significa che l'agent ha iniziato il lavoro del modello o degli strumenti sotto quelle istruzioni.
- **Completata (completed)** significa che l'output ha superato un controllo di successo indipendente.

Una trace che registra solo `skill_used=true` nasconde il confine in cui è avvenuto un errore.

### L'invocazione umana e quella del modello formano una matrice 2x2

| L'utente può invocare | Il modello può invocare | Modalità | Esempi adatti |
|:---:|:---:|---|---|
| Sì | Sì | Condivisa | Spiegazione del codice, pianificazione dei test, revisione della documentazione |
| Sì | No | Solo umano | Preparazione alla pubblicazione, export di fatturazione, piano di pulizia distruttiva |
| No | Sì | Solo modello | Guida di stile interna, riferimento di dominio, procedura di supporto automatica |
| No | No | Disabilitata o solo applicazione | Rollout graduale, pacchetto deprecato, precaricamento programmatico |

La matrice è un modello di policy, non YAML standard.

Un host attuale usa `disable-model-invocation: true` per la riga solo umano e `user-invocable: false` per la riga solo modello. Il default è entrambi. Un altro host usa `agents/openai.yaml` con `allow_implicit_invocation: false` per mantenere l'invocazione esplicita e disabilitare la selezione implicita. Questi sono adapter di runtime. Host sconosciuti possono ignorarli.

Il dettaglio fuorviante è importante: `user-invocable: false` non significa "il modello non può usarla". Rimuove l'invocazione diretta da parte dell'utente nell'host che lo definisce. `disable-model-invocation: true` non significa "la skill è disabilitata". Rimuove la selezione avviata dal modello, mantenendo l'accesso esplicito dell'utente.

### L'invocazione esplicita parte dall'identità

Un'invocazione esplicita fornisce direttamente l'identità:

```text
/release-readiness v2.4.0
```

oppure:

```text
release-readiness check v2.4.0 without publishing
```

Le interfacce attuali di Codex documentano `/skills` per la selezione e i semplici nomi di skill nelle richieste per l'invocazione esplicita. Claude Code documenta `/skill-name` e l'espansione degli argomenti specifica dell'host. La sintassi esatta, la visibilità nei menu, le regole di quoting e l'espansione delle variabili spettano all'host.

Una richiesta esplicita passa comunque dalla policy. Nominare una skill non dovrebbe aggirare permessi mancanti, vincoli del workspace, gate di approvazione o isolamento del runtime.

### L'invocazione implicita parte dalla descrizione

Per il routing implicito, il modello vede inizialmente i metadati del catalogo, non il corpo completo. La descrizione è quindi l'interfaccia di routing della skill.

Debole:

```yaml
description: Helps with releases.
```

Troppo ampia:

```yaml
description: Use for release, version, package, build, deploy, publish, tag, changelog, GitHub, CI, or software tasks.
```

Delimitata:

```yaml
description: Inspect an already prepared release candidate and produce a readiness report. Use when the user asks whether a version, tag, package, or image is ready to publish; do not use for ordinary build failures or feature development.
```

La versione delimitata contiene:

1. **Capacità:** ispezionare un candidato già preparato.
2. **Output:** report di prontezza.
3. **Confine positivo:** chiede se un artefatto di rilascio è pronto.
4. **Confine negativo:** build ordinarie e sviluppo sono fuori ambito.

I confini negativi sono utili quando due skill vicine condividono il vocabolario. Non sostituiscono le eval con near miss.

### Il routing è una classificazione con opzione di astensione

Per una skill `s` e una richiesta `x`, immagina un punteggio del router:

```text
score(s, x) = capability_match + trigger_match + context_match - exclusion_match - ambiguity_penalty
```

Il punteggio esatto può essere una decisione di un LLM anziché un calcolo aritmetico. Il principio ingegneristico resta valido: la selezione dovrebbe superare una soglia e una skill concorrente. Quando l'evidenza è debole, astieniti.

```figure
skill-routing-abstention
```

Per le skill ad alto impatto, il routing implicito può essere inappropriato anche con una descrizione solida. Usa una policy solo umano quando il costo di un falso positivo supera la comodità della selezione automatica.

### L'idoneità deve precedere il ranking

Non assegnare un punteggio a ogni skill scoperta, scegliere la corrispondenza più forte e solo dopo controllare la policy di quella skill. Una corrispondenza migliore ma bloccata impedirebbe a torto di considerare un candidato idoneo con punteggio più basso.

Usa quest'ordine per il routing implicito:

1. Filtra le skill scoperte in base all'attore richiedente e all'adapter dell'host attivo.
2. Assegna un punteggio solo ai candidati idonei.
3. Seleziona la corrispondenza idonea più forte se supera la soglia e le regole di ambiguità.
4. Astieniti quando nessun candidato è idoneo o nessun punteggio idoneo è abbastanza forte.

Supponi che `incident-triage` ottenga `0.80` ma la sua estensione dell'host disabiliti l'invocazione del modello. `incident-review` ottiene `0.55` e consente l'invocazione del modello. Il router dovrebbe valutare `incident-review` come miglior candidato idoneo. Non dovrebbe scegliere `incident-triage`, negarlo e fermarsi.

Quest'ordine evita anche che i cambi di policy alterino il significato di un punteggio di pertinenza. L'idoneità definisce l'insieme di selezione. La pertinenza ordina quell'insieme.

### Le eval di routing richiedono i near miss

I casi positivi dimostrano il recall:

```json
{"prompt":"Is version 2.4.0 ready to publish?","expected":"release-readiness"}
```

I negativi netti dimostrano la precisione di base:

```json
{"prompt":"Explain rotary position embeddings.","expected":null}
```

I near miss espongono la qualità del confine:

```json
{"prompt":"Why did today's package build fail?","expected":"build-diagnostics"}
```

Il near miss condivide `package` e `build` con la skill di rilascio ma appartiene altrove. Un insieme di routing fatto solo di positivi ovvi e negativi non correlati sopravvaluterà la qualità.

### Gli argomenti hanno tre rappresentazioni

Un argomento di invocazione attraversa diversi confini:

```figure
skill-argument-boundaries
```

A ogni confine, preserva l'intento senza trattare il testo come codice.

- Il parser dell'host decide sintassi dei comandi e quoting.
- La skill riceve testo o variabili associati secondo le regole dell'host.
- Le istruzioni validano i valori richiesti e i default.
- Una chiamata a uno strumento converte i valori in uno schema tipizzato e li rivalida.

Non interpolare gli argomenti grezzi nei comandi shell. Preferisci uno script invocato con un vettore di argomenti o uno strumento MCP tipizzato.

### L'invocazione da parte dell'applicazione è orchestrazione esplicita

Un prodotto può attivare una skill perché il suo flusso conosce già il tipo di task. Per esempio, un servizio di revisione delle pull request può precaricare `pull-request-risk-review` dopo che l'utente preme Review.

Questo elimina l'incertezza del routing ma crea una dipendenza dall'API del runtime. Tieni quell'adapter fuori dal corpo portabile:

```figure
skill-host-adapter
```

La skill dovrebbe restare comprensibile quando la apre un diverso client conforme.

### L'invocazione da skill a skill è un arco simile a uno strumento

Supponi che `release-readiness` richieda `security-change-review` quando i file delle dipendenze sono cambiati.

Il chiamante dovrebbe fornire:

- l'identità della skill di destinazione;
- un task delimitato e i percorsi degli artefatti;
- il contratto di risposta atteso;
- il motivo dell'invocazione;
- un fallback se non è disponibile;
- una profondità massima o una regola contro i cicli.

```json
{
  "target_skill": "security-change-review",
  "task": "Review dependency changes in the candidate diff",
  "inputs": ["artifacts/release.diff"],
  "expected": "risk-report.json",
  "max_depth": 2
}
```

La seconda skill non viene incollata alla cieca nella prima. È l'host a decidere come attivarla e se condivida il contesto, giri in un fork o ritorni tramite il risultato di uno strumento.

### Il ciclo di vita del contesto dipende dall'host

Dopo l'attivazione, il corpo della skill può restare nella conversazione, essere riassunto durante la compattazione o girare in un contesto delegato. Le autorizzazioni agli strumenti possono durare un turno mentre le istruzioni persistono più a lungo. Un subagent può ricevere la skill senza l'intera cronologia del genitore.

Non scrivere una skill che dipenda da un'ipotesi invisibile sulla durata. Metti gli output durevoli in file o in uno stato tipizzato, rendi sicura la ripresa e indica cosa va ricaricato dopo un'interruzione.

```markdown
On resume, read `artifacts/release-readiness.json` if it exists.
Revalidate the candidate commit before continuing.
Do not repeat an external write whose idempotency key is already recorded.
```

## Costruiscilo

`code/main.py` implementa policy e routing come adapter separati.

Il modello include:

- `Actor` per i chiamanti umano, modello, agent autonomo, applicazione, skill e harness;
- `SkillMetadata` per l'identità di routing;
- `InvocationPolicy` per la matrice umano/modello;
- `InvocationRequest` e `InvocationDecision` per input ed esiti tracciabili;
- `CorePolicyAdapter` per il comportamento portabile senza estensioni dell'host;
- `ExtensionPolicyAdapter` per i campi di runtime riconosciuti;
- `build_invocation_matrix(policy)` per la vista 2x2;
- `route_request(skills, request, adapter)` per il filtraggio dell'idoneità prima di ranking di pertinenza, selezione e rifiuto.

Eseguilo:

```bash
cd phases/13-tools-and-protocols/25-skill-invocation-and-routing
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

La demo stampa una matrice e le decisioni per i canali esplicito umano, implicito del modello, agent autonomo, applicazione, composizione di skill e harness. I risultati dell'adapter di estensione mostrano una corrispondenza lessicale migliore ma bloccata che viene rimossa prima che un'alternativa idonea venga ordinata. Include anche allowlist a nome esatto. Non serve alcuna API di modello. Il router deterministico esiste per rendere ispezionabili i confini di policy, non per sostenere che la corrispondenza lessicale riproduca il routing di un modello in produzione.

### Perché gli adapter core ed extension sono separati

Se un solo parser assegna un significato a ogni campo del frontmatter osservato, promuove in silenzio le convenzioni di runtime a falso standard. Adapter separati costringono il chiamante a dichiarare quali semantiche dell'host sono attive.

Il `CorePolicyAdapter` usa solo la policy fornita dall'applicazione. L'`ExtensionPolicyAdapter` riconosce un insieme esplicito di campi dell'host e registra quale campo ha cambiato la decisione.

## Usalo

Scrivi un contratto di invocazione prima di pubblicare una skill:

```yaml
actors:
  human: allow
  model: deny
  application: allow
  skill: deny
explicit_name: release-readiness
arguments:
  candidate: required
  publish: fixed_false
ambiguity: ask_user
missing_dependency: stop
context:
  durable_state: artifacts/release-readiness.json
  max_composition_depth: 2
```

Questo contratto è documentazione di design per adapter e test. Non è frontmatter portabile di `SKILL.md`, a meno che uno standard non lo adotti esplicitamente.

## Mettilo in produzione

Questa lezione produce il bundle `skill-invocation-router`. Include un riferimento sul modello di invocazione, una policy host di esempio e una CLI non eseguente che valuta una richiesta umana, del modello, di agent autonomo, di applicazione, di composizione di skill o di harness e restituisce una decisione JSON con canale, adapter, punteggio e motivo.

La CLI a richiesta singola è una sonda di policy, non una valutazione completa dei trigger. Usa il design con positivi etichettati e near miss della Lesson 27 per calcolare i conteggi della matrice di confusione, precisione, recall e stabilità su esecuzioni ripetute.

## Esercizi

1. Crea tutte e quattro le righe della matrice umano/modello e scrivi un caso d'uso legittimo per ciascuna.
2. Aggiungi l'attivazione solo applicazione a `CorePolicyAdapter`. Dimostra che i chiamanti umano e modello restano negati.
3. Scrivi dieci near miss per una skill di deployment. Ogni prompt deve condividere il vocabolario con la skill pur appartenendo a un flusso diverso.
4. Aggiungi un margine di ambiguità tra i due punteggi di routing più alti. Restituisci `ask` quando il margine è troppo piccolo.
5. Aggiungi una profondità massima di composizione alle richieste da skill a skill e rileva un ciclo tra due skill.
6. Esegui lo stesso insieme etichettato attraverso gli adapter core ed extension. Spiega ogni decisione cambiata.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Invocazione esplicita | "Slash command" | Un attore fornisce direttamente l'identità della skill, soggetto alla policy |
| Invocazione implicita | "Sceglie il modello" | Un router seleziona tra i metadati idonei del catalogo in base al contesto del task |
| User-invocable | "Gli umani possono usarla" | Una proprietà di menu o invocazione diretta specifica dell'host, non un campo core |
| Model-invocable | "L'agent può usarla" | Idoneità alla selezione implicita da parte del modello secondo la policy dell'host |
| Adapter di invocazione | "Parser del frontmatter" | Codice che mappa i campi e le API di un host in un modello di policy dichiarato |
| Near miss | "Hard negative" | Una richiesta che non deve attivare la skill ma somiglia agli input previsti per essa |
| Astensione | "Nessuna skill selezionata" | Un risultato di routing deliberato quando l'evidenza è assente o ambigua |

## Letture consigliate

- [Optimizing skill descriptions](https://agentskills.io/skill-creation/optimizing-descriptions) per trigger positivi, specificità e valutazione.
- [Evaluating skills](https://agentskills.io/skill-creation/evaluating-skills) per il design delle eval di trigger e di output.
- [OpenAI: Build skills](https://learn.chatgpt.com/docs/build-skills) per gli attuali controlli di invocazione esplicita e implicita di Codex.
- [Claude Code skills](https://code.claude.com/docs/en/skills) per `user-invocable`, `disable-model-invocation`, argomenti e contesto delegato di un host.
