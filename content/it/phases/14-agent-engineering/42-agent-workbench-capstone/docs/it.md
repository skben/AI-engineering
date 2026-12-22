# Progetto finale: rilascia un pacchetto riutilizzabile per l'Agent Workbench

> Il mini-percorso finisce con un pacchetto che puoi mettere in qualsiasi repo. Undici lezioni di superfici compresse in una directory che copi con `cp -r`, così il mattino dopo hai un agent che lavora in modo affidabile. Il progetto finale è l'artefatto su cui si regge questo corso.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phases 14 · 31 to 14 · 41
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Impacchetta le sette superfici del workbench in un'unica directory drop-in.
- Fissa schemi, script e template, così un nuovo repo parte da una base nota e funzionante.
- Aggiungi un singolo script di installazione che posa il pacchetto in modo idempotente.
- Decidi che cosa resta nel pacchetto e che cosa ne resta fuori, difendendo il taglio per ogni voce.
- Mostra una modifica al repository assistita da un agent, con prove che un revisore può riprodurre.

## Il problema

Un workbench che vive in un Google Doc, nella cronologia di una chat e in tre script ricordati a metà è un workbench che si ricostruisce ogni trimestre. La cura è un pacchetto versionato: un repo o una directory con le superfici, gli schemi, gli script e un installer a un solo comando.

Alla fine di questa lezione avrai `outputs/agent-workbench-pack/` su disco e un `bin/install.sh` che lo installa in qualsiasi repo di destinazione.

## Il concetto

```mermaid
flowchart TD
  Pack[agent-workbench-pack/] --> Docs[AGENTS.md + docs/]
  Pack --> Schemas[schemas/]
  Pack --> Scripts[scripts/]
  Pack --> Bin[bin/install.sh]
  Bin --> Repo[target repo]
  Repo --> Surfaces[all seven workbench surfaces wired]
```

### La struttura del pacchetto

```
outputs/agent-workbench-pack/
├── AGENTS.md
├── docs/
│   ├── agent-rules.md
│   ├── reliability-policy.md
│   ├── handoff-protocol.md
│   └── reviewer-rubric.md
├── schemas/
│   ├── agent_state.schema.json
│   ├── task_board.schema.json
│   └── scope_contract.schema.json
├── scripts/
│   ├── init_agent.py
│   ├── run_with_feedback.py
│   ├── verify_agent.py
│   └── generate_handoff.py
├── bin/
│   └── install.sh
└── README.md
```

### Cosa resta dentro e cosa resta fuori

Dentro:

- Gli schemi delle superfici. Sono il contratto.
- I quattro script qui sopra. Sono il runtime.
- I quattro documenti. Sono le regole e la rubrica.

Fuori:

- I task specifici del progetto. I task stanno sulla board del repo di destinazione, non nel pacchetto.
- Le chiamate agli SDK dei vendor. Il pacchetto non dipende da un framework.
- La prosa di onboarding. Il pacchetto vive accanto all'onboarding esistente del team, non dentro.

### L'installer

Un breve `bin/install.sh` (o `bin/install.py`):

1. Si rifiuta di installare sopra un pacchetto esistente senza `--force`.
2. Copia il pacchetto nel repo di destinazione.
3. Collega la CI se esiste `.github/workflows/`.
4. Stampa i passi successivi: compila la board, imposta i comandi di accettazione, esegui lo script di init.

### Versionamento

Il pacchetto porta con sé un file `VERSION`. Le modifiche a schemi e script che richiedono migrazioni incrementano la major. Le modifiche solo ai documenti incrementano la patch. L'`agent_state.json` del repo di destinazione registra rispetto a quale versione del pacchetto è stato inizializzato.

```figure
wb-pack-install
```

## Costruiscilo

`code/main.py` assembla il pacchetto in `outputs/agent-workbench-pack/` accanto alla lezione. Lo popola con gli schemi e gli script delle lezioni precedenti di questo mini-percorso e con i documenti che hai già scritto.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Lo script copia e fissa le superfici, scrive il README, stampa l'albero del pacchetto ed esce con zero. Rieseguirlo è idempotente.

## Pattern di produzione sul campo

Un pacchetto ha valore solo se sopravvive a fork, aggiornamenti e un upstream poco collaborativo. Quattro pattern lo rendono possibile.

**`VERSION` è il contratto, non il marketing.** Le major richiedono una migrazione dello stato. Le minor richiedono di rieseguire il checker. Le patch riguardano solo i documenti. A ogni installazione l'installer scrive `.workbench-version` nel repo di destinazione. `lint_pack.py` si rifiuta di rilasciare se il lock del target non coincide con il `VERSION` del pacchetto. È così che `npm`, `Cargo` e `pyproject.toml` sopravvivono a 10 anni di cambiamenti, e gli agent non cambiano queste regole.

**Una sola sorgente per la distribuzione tra strumenti.** Nx rilascia un solo `nx ai-setup` che installa `AGENTS.md`, `CLAUDE.md`, `.cursor/rules/`, `.github/copilot-instructions.md` e un server MCP a partire da un'unica configurazione. Il pacchetto dovrebbe fare lo stesso: l'installer crea i link simbolici (`ln -s AGENTS.md CLAUDE.md`), così un'unica fonte di verità arriva a ogni coding agent. Fare un fork del pacchetto per supportare uno strumento al posto di un altro è un modo di fallire.

**Un `uninstall.sh` che si rifiuta di procedere su uno stato non banale.** Disinstallare il pacchetto non deve cancellare `agent_state.json`, `task_board.json` o `outputs/` dell'utente. Il disinstallatore rimuove schemi, script, documenti e `AGENTS.md` (con l'opt-out `--keep-agents-md`) e si rifiuta di proseguire se i file di stato hanno modifiche non committate. Lo stato appartiene all'utente, e il pacchetto non ne è proprietario.

**Skill pubblicabile, con distribuzione in stile SkillKit.** Il pacchetto esce come skill di SkillKit: `skillkit install agent-workbench-pack` lo installa su 32 agent AI da un'unica sorgente. Il repo del pacchetto è la fonte di verità e SkillKit è il canale di distribuzione. Il vendor lock-in svanisce, mentre le sette superfici restano le stesse.

## Usalo

Tre luoghi in cui esce il pacchetto:

- **Come directory da mettere in un repo.** `cp -r outputs/agent-workbench-pack /path/to/repo`.
- **Come repo template pubblico.** Si fa il fork e si personalizza, con `VERSION` a controllare la deriva.
- **Come skill di SkillKit.** Collegata al tuo prodotto di agent, così un solo comando la installa.

Il pacchetto è la ricetta. Ogni installazione è una porzione servita.

## Mettilo in produzione

`outputs/skill-workbench-pack.md` genera un pacchetto su misura per il progetto: regole affinate sulla storia del team, glob di scope adattati al repo, dimensioni della rubrica estese con una voce specifica del dominio.

## Esercizi

1. Decidi quale quinto documento opzionale merita di entrare nel pacchetto canonico. Difendi il taglio.
2. Riscrivi l'installer in Python con un flag `--dry-run`. Confronta l'ergonomia con bash.
3. Aggiungi un `bin/uninstall.sh` che rimuove il pacchetto in sicurezza e si rifiuta di procedere se i file di stato hanno una cronologia non banale. Che cosa conta come non banale?
4. Aggiungi un `lint_pack.py` che fallisce quando il pacchetto si discosta da `VERSION`. Collegalo alla CI del repo del pacchetto stesso.
5. Scrivi il runbook di migrazione da un workbench fatto a mano a questo pacchetto. Qual è l'ordine delle operazioni che riduce al minimo il downtime?

## Pratica per la carriera: dimostra una modifica a un repository

La demo di packaging dimostra che l'assemblatore funziona e produce file. Non dimostra che il tuo agent sa completare un nuovo task, che i controlli generati provano quel task o che un sistema in deploy funziona. Tieni separate queste affermazioni.

Scegli un piccolo task reale in un repository tuo o che hai il permesso di modificare. Usa un coding agent a cui hai già accesso. Basta una correzione di bug, una feature circoscritta o un miglioramento operativo. Installare più agent non fa parte dell'esercizio.

Prevedi una sessione di lavoro separata, oltre al laboratorio di packaging. Copia il template di evidenze linkato più sotto nella tua directory `learning-artifacts/`. Lascia intatti il template e il pacchetto già inclusi, che servono da riferimento.

### 1. Inquadra il task e scegli l'autonomia

Usa il task frame della lezione 43 e il piano delle evidenze della lezione 44. Registra la revisione di partenza, l'obiettivo osservabile, i non-obiettivi, i percorsi consentiti e le evidenze di accettazione. Individua l'utente o l'operatore reale che ha bisogno di quel comportamento.

Scegli una modalità di lavoro: passi guidati, implementazione con checkpoint o un'esecuzione autonoma circoscritta. Spiega perché incertezza, conseguenze e reversibilità la giustificano. Un piccolo refactor locale può richiedere meno checkpoint di una modifica al controllo degli accessi.

Fissa un budget di tempo reale e un limite di token o di costo, se l'agent li espone. Registra con onestà le misure non disponibili. Definisci una condizione di arresto per fallimenti ripetuti, nuovi permessi, budget esaurito o una decisione di contratto irrisolta, e indica chi può risolverla.

### 2. Prepara l'ambiente più piccolo che sia utile

Recupera l'implementazione, i chiamanti, i test e le istruzioni locali pertinenti. Registra perché ciascuna fonte merita di stare nel contesto e quale evidenza attuale prevarrebbe su una nota obsoleta. Per impostazione predefinita non caricare l'intero repository.

Fai una scelta esplicita per ogni estensione rilevante: una skill fornisce una procedura ripetibile, uno strumento MCP fornisce l'accesso, un hook esegue un controllo deterministico, un plugin raggruppa capacità. Tieni un'estensione solo se il task la richiede, con i permessi minimi che le permettono di funzionare.

Registra il costo di contesto o di manutenzione di un'aggiunta proposta che scarti. Ricontrolla una memoria o un'istruzione obsoleta, poi ritirala o sostituiscila nella tua configurazione, se le evidenze lo giustificano. Riesegui il controllo interessato per confermare che la rimozione non abbia fatto perdere un vincolo necessario.

### 3. Cattura la baseline e implementa

Prima di modificare, esegui il controllo esistente più vicino e mostra lo stato attuale del comportamento richiesto. Conserva comando, revisione, risultato e posizione delle evidenze. Anche una feature che non esiste ancora ha una baseline: registra la risposta osservata o l'operazione non supportata.

Lascia che l'agent implementi dentro il contratto. Tieni un registro degli interventi, con il motivo di ogni correzione, cambio di permessi o revisione del piano. La delega è facoltativa: se serve, applica il contratto di proprietà e integrazione della lezione 45 prima di aggiungere un altro worker.

### 4. Metti alla prova le evidenze

Scegli una prova che osservi la superficie modificata. Per una UI, ricostruisci e ispeziona il percorso servito alle larghezze rilevanti. Per un'API, ispeziona la richiesta e la risposta serializzata. Per una CLI, esegui il comando compilato e controlla exit code e output. Seleziona i controlli di cui il tuo task ha bisogno e spiega i loro limiti.

Scrivi un risultato atteso a partire dal contratto del task, in modo indipendente dall'implementazione dell'agent. In una copia usa e getta, introduci un risultato errato specifico, come accettare un valore non valido o perdere un campo obbligatorio della risposta. Esegui lo stesso controllo di accettazione: deve fallire per quel motivo.

Se resta verde, rafforza l'asserzione o l'osservazione prima di fidarti. Ripristina l'implementazione corretta e riesegui con successo. Conserva entrambe le ricevute. Un errore di sintassi o un setup dei test rotto non vale come rilevamento della regressione.

Rivedi il diff finale, test modificati compresi, rispetto all'obiettivo originale e ai percorsi consentiti. Chiedi a un collega, o a una sessione di revisione separata, di contestare la prova più debole senza modificare l'implementazione. Il giudizio finale resta tuo: l'accordo di un altro agent non è un'evidenza di esecuzione.

### 5. Prova operatività e ripristino

Esegui l'artefatto modificato in un ambiente locale o di staging usa e getta. Etichetta ogni osservazione `local`, `staging` o `live`, con l'esatta revisione o identità dell'artefatto. Una prova locale sostiene un'affermazione locale. Per questo esercizio non serve il deploy in produzione.

Scegli un segnale di fallimento legato al task, una soglia, una finestra di osservazione e un responsabile. Spiega la risposta da dare quando la soglia viene superata. Fai scattare il segnale in sicurezza durante la prova e conserva il log, la metrica o la risposta osservati.

Prova il rollback a un artefatto noto e funzionante, e controlla che il comportamento precedente sia ripristinato. Tieni conto dei dati persistenti, quando ci sono: sostituire solo un binario può non annullare una modifica ai dati. Registra ogni passo di ripristino che non hai potuto verificare.

### 6. Migliora la prossima esecuzione e passa il testimone

Confronta il risultato con la baseline, includendo il tempo trascorso, i dati d'uso disponibili e gli interventi umani. Un solo task mostra che cosa è successo su quel task. Non stabilisce che un agent sia in generale più veloce o più affidabile.

Promuovi una correzione osservata a test, a confine di permessi più stretto, ad automazione o a esempio più chiaro, usando la lezione 46. Riesegui il controllo interessato. Rimuovi le mutazioni temporanee e lascia esplicite, per la sessione successiva, il branch finale, i file modificati, i rischi aperti e la prossima azione.

### Rubrica di revisione manuale

Chiedi al revisore di ispezionare i file di evidenza e di riprodurre almeno il controllo di accettazione più debole. Usa `demonstrated`, `needs revision` o `unverified` per ogni riga, con un riferimento all'evidenza e un motivo. Campi compilati e script di packaging che passano non sostituiscono queste osservazioni.

| Dimensione | Evidenza che il revisore dovrebbe contestare |
|---|---|
| Task e autonomia | Comportamento iniziale, obiettivo circoscritto, permessi giustificati, budget e una regola di arresto utilizzabile |
| Contesto e ambiente | Fonti pertinenti, accesso agli strumenti giustificato e una decisione di ritiro ricontrollata |
| Verifica | Comportamento effettivo prima/dopo e un risultato volutamente errato che lo stesso controllo rifiuta |
| Revisione e operatività | Diff ispezionato, contestazione indipendente, osservazione di runtime etichettata e ripristino provato |
| Iterazione e passaggio di consegne | Un miglioramento verificato, limiti dichiarati con onestà, stato finale pulito e un'azione successiva riproducibile |

Risolvi i riscontri `needs revision` prima di dichiarare completato il task. Lascia `unverified` le evidenze non disponibili e restringi di conseguenza l'affermazione. Il portfolio dimostra il tuo giudizio ingegneristico su un task circoscritto: non è una garanzia di assunzione né di deploy.

## Artefatto da consegnare

Conserva il pacchetto riutilizzabile e la tua copia completata di [career-agent-evidence.md](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering/42-agent-workbench-capstone/outputs/career-agent-evidence.md). Il template collega in un unico caso di studio revisionabile il task frame, il piano di esecuzione, le ricevute di runtime, la revisione, la prova di ripristino e il passaggio di consegne.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Workbench pack | "Lo starter kit" | Una directory versionata che porta tutte e sette le superfici |
| Installer | "Script di setup" | `bin/install.sh`, che installa il pacchetto in modo idempotente |
| Versione del pacchetto | "VERSION" | Major per le modifiche a schemi e script, patch per quelle solo ai documenti |
| Pacchetto drop-in | "cp -r e via" | Il pacchetto funziona senza personalizzazioni per repo fin dal primo giorno |
| Template forkabile | "Template di GitHub" | Repo pubblico da cui "Use this template" di GitHub può clonare |

## Letture consigliate

- Phases 14 · 31 to 14 · 41: ogni superficie che questo pacchetto raggruppa
- [SkillKit](https://github.com/rohitg00/skillkit): installa questa skill su 32 agent AI
- [Nx Blog, Teach Your AI Agent How to Work in a Monorepo](https://nx.dev/blog/nx-ai-agent-skills): un generatore a sorgente unica per sei strumenti
- [agents.md — the open spec](https://agents.md/): ciò che il router del tuo pacchetto deve implementare
- [HKUDS/OpenHarness](https://github.com/HKUDS/OpenHarness): implementazione di riferimento di un equivalente del pacchetto
- [Augment Code, A good AGENTS.md is a model upgrade](https://www.augmentcode.com/blog/how-to-write-good-agents-dot-md-files): lo standard di qualità per i documenti del pacchetto
- [Anthropic, Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- [Anthropic, Harness design for long-running application development](https://www.anthropic.com/engineering/harness-design-long-running-apps)
- Phase 14 · 30: sviluppo di agent guidato dalle eval, che usa il gate di verifica del pacchetto
- Phase 14 · 41: il benchmark prima/dopo che questo pacchetto migliora
