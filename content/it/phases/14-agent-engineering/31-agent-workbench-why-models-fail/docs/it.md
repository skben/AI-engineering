# Agent Workbench Engineering: perché i modelli capaci falliscono ancora

> Un modello capace non basta. Gli agent affidabili hanno bisogno di un workbench: istruzioni, stato, ambito, feedback, verifica, revisione e handoff. Toglili e perfino un modello di frontiera produce lavoro che non è sicuro rilasciare.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 01 (Agent Loop), Phase 14 · 26 (Failure Modes)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Separare la capacità del modello dall'affidabilità dell'esecuzione.
- Nominare le sette superfici del workbench che decidono se un agent arriva al rilascio.
- Confrontare un'esecuzione solo con prompt e una guidata dal workbench su un piccolo task di repository.
- Produrre un report dei modi di fallimento che associa ogni superficie mancante al sintomo che ha causato.

## Il problema

Metti un modello di frontiera in un repo vero e gli chiedi di aggiungere la validazione dell'input. Apre quattro file, scrive codice plausibile, dichiara successo e si ferma. Esegui i test. Due falliscono. Viene toccato un terzo file che con la validazione non c'entrava niente. Non c'è traccia di che cosa l'agent abbia assunto, di che cosa abbia provato per primo, di che cosa resti da fare.

Il modello non ha sbagliato su Python. Ha sbagliato sul lavoro. Non aveva idea di che cosa contasse come finito, di dove potesse scrivere, di quali test fossero autorevoli, di come la sessione successiva dovesse riprendere.

Non è un bug del modello. È un bug del workbench. Alla superficie attorno all'agent mancano le parti che trasformano una generazione one-shot in ingegneria affidabile e riprendibile.

## Il concetto

Un workbench è l'ambiente operativo che avvolge il modello durante un task. Ha sette superfici:

| Superficie | Che cosa porta | Fallimento quando manca |
|---------|-----------------|----------------------|
| Istruzioni | Regole di avvio, azioni vietate, definizione di fatto | L'agent indovina che cosa significhi rilasciare |
| Stato | Task corrente, file toccati, blocchi, prossima azione | Ogni sessione riparte da zero |
| Ambito | File consentiti, file vietati, criteri di accettazione | Le modifiche sconfinano in codice non correlato |
| Feedback | Output reale dei comandi catturato nel ciclo | L'agent dichiara successo su un 400 |
| Verifica | Test, lint, smoke run, controllo dell'ambito | Un "sembra a posto" arriva su main |
| Revisione | Un secondo passaggio con un ruolo diverso | Chi costruisce si corregge i compiti da solo |
| Handoff | Che cosa è cambiato, perché, che cosa resta | La sessione successiva riscopre tutto |

Il workbench è indipendente dal modello. Puoi cambiare il modello e tenere le superfici. Non puoi cambiare le superfici e tenere l'affidabilità.

```mermaid
flowchart LR
  Task[Task] --> Scope[Scope Contract]
  Scope --> State[Repo Memory]
  State --> Agent[Agent Loop]
  Agent --> Feedback[Runtime Feedback]
  Feedback --> Verify[Verification Gate]
  Verify --> Review[Reviewer]
  Review --> Handoff[Handoff]
  Handoff --> State
```

Il ciclo si chiude sul file di stato, non sulla cronologia della chat. La chat è volatile. Il repo è il sistema di riferimento (system of record).

### Workbench contro prompt engineering

Il prompting dice al modello che cosa vuoi in questo turno. Un workbench dice al modello come lavorare attraverso i turni e attraverso le sessioni. La maggior parte delle storie di fallimento degli agent sono fallimenti del workbench travestiti da prompt engineering.

### Workbench contro framework

Un framework ti dà un runtime (LangGraph, AutoGen, Agents SDK). Un workbench dà all'agent un posto in cui lavorare dentro quel runtime. Servono entrambi. Questo mini-percorso riguarda il secondo.

### Ragionare dalle primitive, non dalle tassonomie dei vendor

In questo momento si scrive molto di "harness engineering". Ne parlano Addy Osmani, OpenAI, Anthropic, LangChain, Martin Fowler, MongoDB, HumanLayer, Augment Code, Thoughtworks, la awesome list di walkinglabs e un flusso costante di articoli su Medium e Hacker News. Non sono d'accordo sul confine di che cosa sia un harness, su che cosa rientri nell'ambito e su quale vocabolario usare. Non abbiamo bisogno di schierarci. Le sette superfici sono un livello di UX; sotto ogni workbench c'è lo stesso insieme di primitive dei sistemi distribuiti che regge qualsiasi backend affidabile.

Togli per un attimo l'etichetta "agent". Un'esecuzione di un agent è calcolo che attraversa tempo, processi e macchine. Per renderla affidabile servono le stesse primitive che servono a qualsiasi sistema di produzione.

| Primitiva | Che cos'è | Che cosa porta per un agent |
|-----------|------------|------------------------------|
| Function | Handler tipizzato. Puro dove possibile. Possiede i propri input e output. | Una tool call, un controllo di regola, un passo di verifica, un'invocazione del modello |
| Worker | Processo di lunga durata che possiede una o più function e un ciclo di vita | Il builder, il reviewer, il verifier, un server MCP |
| Trigger | Sorgente di eventi che invoca una function | Tick del ciclo dell'agent, richiesta HTTP, messaggio in coda, cron, modifica di un file, hook |
| Runtime | Il confine che decide che cosa gira dove, con quali timeout e risorse | Il processo di Claude Code, il runtime di LangGraph, un container worker |
| HTTP / RPC | Il filo tra chiamante e worker | Protocollo delle tool call, richiesta MCP, API del modello |
| Queue | Buffer durevole tra trigger e worker; back-pressure, retry, idempotenza | La task board, il log di feedback, la inbox di revisione |
| Session persistence | Stato che sopravvive a crash, riavvii, cambi di modello | `agent_state.json`, checkpoint, store KV, il repo stesso |
| Authorization policy | Chi può chiamare quale function con quale ambito | File consentiti/vietati, confini di approvazione, elenchi di capability MCP |

Ora mappa le sette superfici del workbench su queste primitive.

- **Istruzioni**: policy + metadati delle function. Le regole sono controlli (function). Il router (`AGENTS.md`) è una policy agganciata all'avvio del runtime.
- **Stato**: session persistence. Uno store con chiavi che il runtime legge a ogni passo. File, KV o DB; contano le semantiche di persistenza, non il backend di storage.
- **Ambito**: authorization policy per task. I glob consentiti/vietati sono una ACL. Le approvazioni richieste sono un reticolo di permessi.
- **Feedback**: log delle invocazioni scritto in una coda. Ogni chiamata di shell è un record, durevole, riproducibile.
- **Verifica**: una function. Deterministica sugli input. Attivata alla chiusura del task. Fallisce in modo chiuso (fail closed).
- **Revisione**: un worker separato con autorizzazione di sola lettura sugli artefatti del builder e di sola scrittura sui report di revisione.
- **Handoff**: un record durevole emesso da un trigger di fine sessione. Il trigger di avvio della sessione successiva lo legge.

Il ciclo dell'agent è esso stesso un worker che consuma eventi (messaggio dell'utente, risultato di uno strumento, tick di un timer), chiama function (il modello, poi gli strumenti che il modello sceglie), scrive record (stato, feedback) ed emette trigger (verifica, revisione, handoff). Nessun mistero; la stessa forma di un job processor.

### I pattern in circolazione, tradotti in primitive

Ogni pattern di harness diffuso si riduce alle otto primitive. Tabella di traduzione.

| Pattern di vendor o community | Che cos'è davvero |
|------------------------------|--------------------|
| Ralph Loop (Claude Code, Codex, libro agentic_harness): reiniettare l'intento originale in una finestra di contesto nuova quando l'agent tenta di fermarsi presto | Un trigger che rimette in coda un task con un contesto pulito; la session persistence porta avanti l'obiettivo |
| Plan / Execute / Verify (PEV) | Tre worker, uno per ruolo, che comunicano tramite stato e una coda tra le fasi |
| Separazione harness-compute (OpenAI Agents SDK, aprile 2026): separare il control plane dall'execution plane | Una riformulazione di control-plane / data-plane. Precede l'etichetta "agent" di decenni |
| Open Agent Passport (OAP, marzo 2026): firmare e verificare ogni tool call rispetto a una policy dichiarativa prima dell'esecuzione | Una authorization policy applicata da un worker pre-azione, con una coda di audit firmata |
| Guides and Sensors (Birgitta Böckeler / Thoughtworks): regole feedforward + observability di feedback | Authorization policy + function di verifica + trace di observability |
| Compattazione progressiva in 5 stadi (reverse engineering di Claude Code, aprile 2026) | Un worker di gestione dello stato che gira in stile cron sulla session persistence per tenerla entro un budget |
| Hook / middleware (LangChain, Claude Code): intercettano le chiamate al modello e agli strumenti | Trigger + function avvolti attorno al percorso di invocazione del runtime |
| Skill come Markdown con progressive disclosure (Anthropic, Flue) | Un registro di function in cui i metadati vengono caricati nel contesto just-in-time |
| Sandbox agent (Codex, Sandcastle, Vercel Sandbox) | Il compute plane: un runtime con filesystem, rete e ciclo di vita isolati |
| Server MCP | Worker che espongono function su un RPC stabile, con elenchi di capability come autorizzazione |

Ogni voce di quella tabella è la comunità degli agent che arriva a una primitiva che nei sistemi distribuiti aveva già un nome e le dà un nome nuovo. Etichette utili per il marketing; non utili come vocabolario ingegneristico.

### Che cosa dicono davvero i riscontri

L'affermazione "l'harness conta più del modello" ha ormai dei numeri dietro. Vale la pena conoscerli, perché sono anche l'unico argomento onesto contro "aspetta solo un modello più intelligente".

- Terminal Bench 2.0: a parità di modello, un cambio di harness ha portato un coding agent da fuori dai primi 30 al quinto posto (LangChain, *Anatomy of an Agent Harness*).
- Vercel: ha eliminato l'80% degli strumenti del proprio agent; il tasso di successo è salito dall'80% al 100% (MongoDB).
- Harvey: gli agent legali hanno più che raddoppiato l'accuratezza con la sola ottimizzazione dell'harness (MongoDB).
- L'88% dei progetti di agent AI enterprise non arriva in produzione. I fallimenti si concentrano sul runtime, non sul ragionamento (preprints.org, *Harness Engineering for Language Agents*, marzo 2026).
- Uno studio di benchmark del 2025 su tre framework open source diffusi ha riportato un completamento dei task di circa il 50%; il WebAgent a contesto lungo è crollato dal 40-50% a meno del 10% in condizioni di contesto lungo, soprattutto per cicli infiniti e perdita dell'obiettivo (ripreso ampiamente nei resoconti di inizio 2026).

Il punto non è "l'harness vince per sempre". I modelli assorbono i trucchi dell'harness col tempo. Il punto è che oggi l'ingegneria portante sta attorno al modello, non dentro, e le primitive che reggono quel carico sono quelle di cui ogni sistema di produzione ha sempre avuto bisogno.

### Dove i resoconti dei vendor si fermano

Qui non serve essere diplomatici.

- *Anatomy of an Agent Harness* di LangChain passa in rassegna i componenti centrali dell'harness: prompt, strumenti, hook, sandbox, orchestrazione, memoria, skill, subagent e un "dumb loop" di runtime. Non nomina le code, i worker come unità di deployment, la semantica dei trigger, la session persistence come tema separato né la authorization policy. Tratta l'harness come un oggetto che si configura, non come un sistema che si fa girare in produzione.
- *Agent Harness Engineering* di Addy Osmani fissa l'inquadramento `Agent = Model + Harness` e il pattern a cricchetto (ratchet), ma non dice di che cosa sia fatto un harness. Si legge come una presa di posizione, non come una specifica.
- Anthropic e OpenAI vanno più a fondo sulle superfici ma restano dentro i propri runtime. L'annuncio della "separazione harness-compute" nell'Agents SDK di aprile 2026 è il primo pezzo di un vendor che sposa esplicitamente la divisione control-plane / data-plane. È un'idea primitiva, non nuova.
- Il libro agentic_harness tratta l'harness come un oggetto di configurazione (*Agentic Engineering* di Jaymin West, capitolo 6) e la sua frase più forte è "the harness is the primary security boundary in an agentic system." È solo authorization policy, riformulata.
- I thread di Hacker News arrivano sempre allo stesso punto. Il thread di aprile 2026 *The agent harness belongs outside the sandbox* sostiene che l'harness dovrebbe stare "more like a hypervisor that sits outside everything and authorises access based on context and user." Cioè, ancora, la authorization policy come piano separato.

Non devi dissentire da nessuno di questi pezzi per notare la lacuna. Stanno scrivendo descrizioni di UX di un sistema che esiste già. Noi stiamo scrivendo il sistema. Quando il sistema è costruito bene, le sette superfici discendono dalle primitive. Quando è costruito male, nessuna rifinitura di `AGENTS.md` ripara la coda che manca.

Quindi, quando senti parlare altrove di "harness engineering", traduci in primitive. Prompt e regole sono policy e function. Lo scaffolding è il runtime. I guardrail sono autorizzazione + verifica. Gli hook sono trigger. La memoria è session persistence. Il Ralph Loop è un requeue. I subagent sono worker. Le sandbox sono compute plane. Il vocabolario cambia; l'ingegneria no. Il workbench è la UX rivolta all'agent; l'harness, nel senso che sopravvive alla prossima riformulazione dei vendor, è fatto di function, worker, trigger, runtime, code, persistenza e policy collegati correttamente.

```figure
wb-seven-surfaces
```

## Costruiscilo

`code/main.py` esegue due volte un piccolo task di repo. Prima solo con prompt, poi con le sette superfici collegate. Stesso modello, stesso task. Lo script conta quali superfici mancavano nell'esecuzione fallita e stampa un report dei modi di fallimento.

Il task di repo è piccolo di proposito: aggiungere la validazione dell'input a un handler a file singolo in stile FastAPI e scrivere un test che passi.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: un log affiancato delle due esecuzioni, un `failure_modes.json` che riassume l'esecuzione solo con prompt e un verdetto di una riga per l'esecuzione con il workbench.

L'agent è un piccolo stub basato su regole; il punto sono le superfici, non il modello. Nel resto di questo mini-percorso ricostruirai ogni superficie come artefatto reale e riutilizzabile.

## Usalo

Tre posti in cui le superfici del workbench esistono già nel mondo reale, anche se nessuno le chiama così:

- **Claude Code, Codex, Cursor.** `AGENTS.md` e `CLAUDE.md` sono la superficie delle istruzioni. I comandi slash sono l'ambito. Gli hook sono la verifica.
- **LangGraph, OpenAI Agents SDK.** I checkpoint e gli store di sessione sono la superficie dello stato. Gli handoff sono la superficie dell'handoff.
- **CI su un repo vero.** Test, lint e type-check sono la verifica. Il template di PR è l'handoff. CODEOWNERS è la revisione.

L'ingegneria del workbench è la disciplina di rendere esplicite e riutilizzabili quelle superfici, invece di lasciare che ogni team le riscopra.

## Mettilo in produzione

`outputs/skill-workbench-audit.md` è una skill portabile che verifica un repo esistente rispetto alle sette superfici del workbench e riporta quali mancano, quali sono parziali e quali sono in salute. Mettila accanto a qualsiasi setup di agent; ti dice che cosa correggere per primo.

## Esercizi

1. Scegli un repo in cui già usi un agent. Dai un punteggio alle sette superfici da 0 (mancante) a 2 (in salute). Qual è la tua superficie più debole?
2. Estendi `main.py` in modo che l'esecuzione solo con prompt produca anche un finto "successo". Verifica che il gate di verifica lo avrebbe intercettato.
3. Aggiungi un'ottava superficie per il tuo prodotto. Giustifica perché non si riduce a una delle sette esistenti.
4. Riesegui lo script con un altro agent stub che allucina la scrittura di un file in più. Quale superficie lo intercetta per prima?
5. Mappa i cinque modi di fallimento ricorrenti nel settore della Phase 14 · 26 sulle sette superfici. Quale modo è progettata ad assorbire ciascuna superficie?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Workbench | "Il setup" | Superfici progettate attorno al modello che rendono il lavoro affidabile |
| Superficie | "Un documento" o "uno script" | Un input con nome, leggibile da una macchina, che l'agent legge o scrive a ogni turno |
| System of record | "Gli appunti" | Il file che l'agent tratta come verità quando la cronologia della chat non c'è più |
| Definizione di fatto | "Accettazione" | Una checklist oggettiva, basata su file, che l'agent non può falsificare |
| Audit del workbench | "Controllo di prontezza del repo" | Un passaggio sulle sette superfici che segnala i pezzi mancanti prima che il lavoro inizi |

## Letture consigliate

Leggile come punti dati, non come autorità. Ciascuna è una tassonomia parziale. Traduci ogni concetto in una primitiva (function, worker, trigger, runtime, HTTP/RPC, queue, persistenza, policy) prima di decidere se adottarlo.

Inquadramenti dei vendor:

- [Addy Osmani, Agent Harness Engineering](https://addyosmani.com/blog/agent-harness-engineering/) — `Agent = Model + Harness` e il pattern a cricchetto; scarso sull'infrastruttura
- [LangChain, The Anatomy of an Agent Harness](https://blog.langchain.com/the-anatomy-of-an-agent-harness/) — componenti centrali dell'harness: prompt, strumenti, hook, orchestrazione, sandbox, memoria, skill, subagent, runtime; omette code, deployment, authz
- [OpenAI, Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/) — la visione del team Codex sulle superfici attorno al proprio runtime
- [OpenAI, Unrolling the Codex agent loop](https://openai.com/index/unrolling-the-codex-agent-loop/) — il ciclo dell'agent ridotto a un `while` sulle chiamate di funzione
- [Anthropic, Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) — superfici a lungo orizzonte dentro un runtime specifico
- [Anthropic, Harness design for long-running application development](https://www.anthropic.com/engineering/harness-design-long-running-apps) — note di progettazione applicata
- [LangChain Deep Agents harness capabilities](https://docs.langchain.com/oss/python/deepagents/harness) — superficie di configurazione del runtime

Contributi di practitioner con dettagli utilizzabili:

- [Martin Fowler / Birgitta Böckeler, Harness engineering for coding agent users](https://martinfowler.com/articles/harness-engineering.html) — guide (feedforward) + sensori (feedback); l'inquadramento di teoria del controllo più pulito
- [HumanLayer, Skill Issue: Harness Engineering for Coding Agents](https://www.humanlayer.dev/blog/skill-issue-harness-engineering-for-coding-agents) — "it's not a model problem, it's a configuration problem"
- [MongoDB, The Agent Harness: Why the LLM Is the Smallest Part of Your Agent System](https://www.mongodb.com/company/blog/technical/agent-harness-why-llm-is-smallest-part-of-your-agent-system) — riscontri: Vercel dall'80% al 100%, Harvey con accuratezza doppia, Terminal Bench dai primi 30 ai primi 5
- [Augment Code, Harness Engineering for AI Coding Agents](https://www.augmentcode.com/guides/harness-engineering-ai-coding-agents) — percorso guidato che parte dai vincoli
- [Sequoia podcast, Harrison Chase on Context Engineering Long-Horizon Agents](https://sequoiacap.com/podcast/context-engineering-our-way-to-long-horizon-agents-langchains-harrison-chase/) — le questioni di runtime prima di quelle del modello

Libri, paper e implementazioni di riferimento:

- [Jaymin West, Agentic Engineering — Chapter 6: Harnesses](https://www.jayminwest.com/agentic-engineering-book/6-harnesses) — trattazione di lunghezza pari a un libro, tratta l'harness come il principale confine di sicurezza
- [preprints.org, Harness Engineering for Language Agents (March 2026)](https://www.preprints.org/manuscript/202603.1756) — inquadramento accademico come controllo / agency / runtime
- [walkinglabs/awesome-harness-engineering](https://github.com/walkinglabs/awesome-harness-engineering) — lista di letture curata su contesto, valutazione, observability, orchestrazione
- [ai-boost/awesome-harness-engineering](https://github.com/ai-boost/awesome-harness-engineering) — lista curata alternativa (strumenti, eval, memoria, MCP, permessi)
- [HKUDS/OpenHarness](https://github.com/HKUDS/OpenHarness) — harness open per agent con agent personale integrato

Thread di Hacker News da leggere per i disaccordi, non per il consenso:

- [HN: Effective harnesses for long-running agents](https://news.ycombinator.com/item?id=46081704)
- [HN: Improving 15 LLMs at Coding in One Afternoon. Only the Harness Changed](https://news.ycombinator.com/item?id=46988596)
- [HN: The agent harness belongs outside the sandbox](https://news.ycombinator.com/item?id=47990675) — sostiene l'autorizzazione come piano separato

Riferimenti incrociati dentro questo curriculum:

- Phase 14 · 23 — convenzioni OpenTelemetry GenAI: il livello di observability a cui rimanda la letteratura sui sensori
- Phase 14 · 26 — catalogo dei modi di fallimento che le sette superfici sono progettate per assorbire
- Phase 14 · 27 — difese dalla prompt injection che stanno alla primitiva della authorization policy
- Phase 14 · 29 — runtime di produzione (coda, eventi, cron): dove vivono nel deployment le primitive di questa lezione
