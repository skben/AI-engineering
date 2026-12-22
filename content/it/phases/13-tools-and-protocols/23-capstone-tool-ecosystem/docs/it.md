# Capstone: ecosistema di strumenti stateless

> Un sistema di agent in produzione è un insieme di confini, non un cumulo di funzionalità. Questo capstone separa una simulazione in-process leggibile dai client di protocollo, dall'authorization server, dalla sandbox e dall'esportatore di telemetria di cui un deploy reale ha comunque bisogno.

**Type:** Build
**Languages:** Python (stdlib, in-process simulation), TypeScript
**Prerequisites:** Phase 13 · 01 through 22, using MCP revision `2026-07-28`
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Comporre chiamate agli strumenti, risultati a forma di task, lavoro delegato, risorse UI, policy di autorizzazione e record di trace in un unico flusso.
- Portare versione del protocollo, identità del client e capability in ogni richiesta MCP, invece di affidarsi a una sessione di connessione.
- Scoprire un server prima di usarlo e gestire il lavoro di lunga durata con l'estensione ufficiale Tasks.
- Distinguere una simulazione a forma di protocollo da un'implementazione di MCP, A2A, OAuth o OpenTelemetry.
- Associare ogni confine simulato al componente di produzione che deve sostituirlo.
- Mantenere `AGENTS.md`, una Agent Skill, gli adapter di runtime, gli strumenti e la policy di sicurezza ciascuno nel proprio ruolo.
- Spiegare quali affermazioni si possono verificare dall'output locale e quali richiedono test di integrazione dal vivo.

## Il problema

Progetta un sistema di ricerca e reportistica. Un utente chiede articoli sui protocolli per agent. Il sistema cerca in un catalogo di articoli, delega il riassunto, genera un report, restituisce una risorsa UI e registra il percorso compiuto nel sistema.

Quella frase nasconde diversi contratti indipendenti:

- uno schema di strumento rivolto al modello;
- una busta di richiesta stateless e un contratto di discovery del server;
- una decisione del gateway su attore, scope e identità dello strumento;
- un contratto per le operazioni di lunga durata;
- un protocollo di delega;
- un bridge tra host e app;
- propagazione ed esportazione delle trace;
- una procedura operativa riutilizzabile.

`code/main.py` mantiene visibili quei confini usando normali funzioni e dizionari Python. Non apre un transport, non contatta arXiv, non esegue OAuth, non chiama un server A2A, non renderizza una MCP App e non esporta telemetria. Così il flusso di controllo è facile da ispezionare, senza presentare una simulazione come un servizio conforme.

## Il concetto

### Architettura target

```mermaid
flowchart LR
  U[User] --> C[Agent client]
  C --> G[Authorization gateway]
  G --> M[Research MCP server]
  M --> T[Search and report tools]
  M --> R[Resources and prompts]
  M --> Q[Task store]
  M --> A[A2A client]
  A --> W[Writer agent]
  M --> UI[MCP App resource]
  C --> O[Telemetry exporter]
  G --> O
  M --> O
  A --> O
```

L'architettura è una composizione concettuale di pattern di protocollo pubblici. Non afferma nulla sugli interni privati di alcun prodotto.

### Trace target

```mermaid
flowchart TD
  I[agent.invoke_agent] --> SD[server/discover]
  I --> L1[llm.chat]
  I --> S[tools/call: arxiv_search]
  I --> D[A2A SendMessage]
  D --> X[Opaque writer-agent execution]
  I --> G[tools/call: generate_report]
  G --> K[tasks/get polling]
  K --> V[completed Task with final result]
  V --> UI[ui:// report resource]
  I --> L2[llm.chat final synthesis]
```

In un'implementazione reale, ogni hop propaga il contesto della trace. Nomi e attributi degli span devono seguire le convenzioni semantiche di OpenTelemetry supportate dalla versione di strumentazione scelta. Un identificatore di trace condiviso da solo non dimostra che la parentela sia corretta, né che l'esportazione o l'ingestione nel backend siano avvenute.

### Superfici di protocollo attuali

Usa i nomi di metodo definiti dal protocollo attuale, non nomi ricordati da una bozza precedente:

| Confine | Superficie attuale | Cosa simula il capstone |
|---|---|---|
| Discovery MCP | `server/discover` obbligatorio | Una funzione diretta che restituisce versioni, capability e identità del server |
| Contesto della richiesta MCP | Versione, capability e identità del client in ogni `params._meta` | Metadati di richiesta nuovi passati a ogni chiamata simulata |
| Chiamata a uno strumento MCP | `tools/call` | Dispatch diretto di funzioni Python |
| Polling dei task MCP | `io.modelcontextprotocol/tasks` con `tasks/get` | Un handle di lavoro seguito da un task completato con il suo risultato finale |
| Delega A2A | `SendMessage` in gRPC e JSON-RPC; `POST /message:send` in HTTP+JSON | Uno span annidato, senza chiamata remota né ritardo artificiale |
| MCP App che chiama uno strumento del server | `app.callServerTool({ name, arguments })` | Una stringa HTML senza bridge attivo |
| Autorizzazione OAuth | Authorization server, metadati della protected resource, validazione di audience e scope | Lookup statico del token e appartenenza allo scope |
| OpenTelemetry | SDK, propagator, exporter e collector o backend | Dizionari di span in memoria |

I nomi del protocollo sono solo il primo livello. I test di produzione devono esercitare serializzazione, errori di autenticazione, cancellazione, timeout, retry e compatibilità di versione sulla rete reale.

### MCP stateless cambia il confine di integrazione

La revisione `2026-07-28` rimuove le sessioni di protocollo e l'handshake `initialize` / `notifications/initialized`. Rimuove anche `Mcp-Session-Id`. Ogni richiesta porta questi campi `_meta` con namespace:

```json
{
  "io.modelcontextprotocol/protocolVersion": "2026-07-28",
  "io.modelcontextprotocol/clientCapabilities": {
    "extensions": {
      "io.modelcontextprotocol/tasks": {}
    }
  },
  "io.modelcontextprotocol/clientInfo": {
    "name": "capstone-client",
    "version": "1.0.0"
  }
}
```

Il server deve implementare `server/discover`. I risultati ordinari usano `resultType: "complete"`; un handle di task usa `resultType: "task"`. Ogni risultato dovrebbe identificare il server in `_meta.io.modelcontextprotocol/serverInfo`.

L'estensione dei task ha `tasks/get`, `tasks/update` e `tasks/cancel`. Uno strumento può restituire prima `resultType: "task"`; `tasks/get` restituisce a sua volta `resultType: "complete"`, e il `Task` completato contiene il risultato finale. I vecchi metodi `tasks/result` e `tasks/list` non fanno parte dell'estensione attuale. Un client deve dichiarare `io.modelcontextprotocol/tasks` nella stessa richiesta che può ricevere un handle di task. In caso contrario il server restituisce `-32021` con `requiredCapabilities` costruito come l'oggetto delle capability client mancanti, incluso `extensions.io.modelcontextprotocol/tasks`.

### Postura di sicurezza

Il deploy previsto usa una difesa in profondità:

- autorizzazione OAuth con PKCE dove il tipo di client lo richiede;
- binding di risorsa e audience per i token di accesso emessi;
- RBAC del gateway che controlla lo strumento e lo scope richiesti;
- credenziali upstream tenute fuori dal contesto visibile al modello;
- un manifest delle descrizioni degli strumenti bloccato (pinned) o revisionato;
- una revisione Rule of Two per input non fidato, dati sensibili e azioni con conseguenze;
- una sandbox di esecuzione i cui limiti di filesystem, processi, rete, credenziali e risorse sono applicati al di fuori della skill.

La demo implementa solo token statici, controlli di scope e hash delle descrizioni. È utile per il flusso delle policy, non per validare la sicurezza.

### Le skill sono procedura, non transport

Una Agent Skill può dire al runtime come eseguire il flusso di ricerca, quali contratti di strumento aspettarsi, quali evidenze salvare e quando fermarsi. Non può far esistere un server MCP, stabilire la compatibilità A2A, concedere scope o creare una sandbox.

```mermaid
flowchart TD
  RI[Repository instructions] --> H[Host runtime]
  SK[Agent Skill procedure] --> H
  H --> P[Invocation and permission policy]
  P --> MCP[MCP client adapter]
  P --> A2A[A2A client adapter]
  P --> EX[Sandboxed executor]
```

Distribuisci l'intera directory della skill quando la procedura fa riferimento a file di supporto. L'artefatto piatto di questo vecchio capstone è un blueprint del corso, non una prova che un host conservi un bundle portabile. Le lezioni da 24 a 27 costruiscono e testano l'intero ciclo di vita del bundle.

### I metadati dell'artefatto del corso sono un adapter locale

Il catalogo e l'installer del corso riconoscono file piatti chiamati `skill-*.md`, ma questa è una convenzione del repository, non il contratto del pacchetto portabile delle Agent Skills. Il loro parser minimale del frontmatter legge solo le chiavi di primo livello. Questa lezione tiene quindi i campi di identità portabili e i campi del catalogo del corso allo stesso livello:

```yaml
---
name: ecosystem-blueprint
description: Produce a full Phase 13 ecosystem architecture for a product need.
version: "1.0.0"
phase: "13"
lesson: "23"
tags: [mcp, capstone, ecosystem, architecture, a2a, otel]
---
```

`name` e `description` sono i campi di identità portabili. `version`, `phase`, `lesson` e `tags` sono estensioni di catalogo specifiche del corso. Il parser del corso richiede `tags` come lista inline, così `--tag capstone` può trovarla.

Una skill portabile in forma di directory può usare la mappa opzionale `metadata` per dati di estensione con valori stringa. Questo non rende `metadata` intercambiabile con lo schema di catalogo di questo repository. Se questo file piatto annida `version` o `tags` sotto `metadata`, il parser minimale salta quelle chiavi indentate, il catalogo registra una versione vuota e il filtro per tag non riesce a trovare l'artefatto. Gli host di produzione dovrebbero usare un parser YAML sicuro e validare lo schema documentato da loro stessi.

### Simulazione contro produzione

| Livello | `code/main.py` | Sostituto in produzione | Evidenza richiesta |
|---|---|---|---|
| Discovery | `server_discover()` più `TOOLS` statico | `server/discover` seguito da `tools/list` consapevole della cache | Trascrizione sulla rete, ordine deterministico e validazione dello schema |
| Autenticazione | Dizionario indicizzato per token | Autorizzazione OAuth e validazione del resource server | Test su issuer, audience, scope, scadenza e casi di errore |
| Autorizzazione | Appartenenza allo scope | Policy del gateway legata ad attore, strumento, target e tenant | Casi di audit con allow e deny |
| Ricerca | Fixture statiche di articoli | API di ricerca o server MCP | Test su provenienza delle fonti, ranking ed errori |
| Task | Handle locale più `tasks/get` immediato | Store durevole `io.modelcontextprotocol/tasks` con `tasks/get`, `tasks/update`, `tasks/cancel` e TTL | Test su transizioni di stato, input, cancellazione e recupero |
| Delega | Sleep più span annidato | Client A2A e Agent Card remota | Test su contratto, timeout, retry e opacità |
| App | Stringa HTML e URI | Risorsa MCP Apps e bridge `App` | Test su CSP, permessi, chiamate agli strumenti e browser |
| Telemetria | Lista in memoria | SDK OTel ed exporter | Ricevuta del collector e asserzioni sul trace-parent |
| Sandbox | Nessuna | Executor isolato imposto dall'host | Test su escape, egress, segreti e limiti di risorse |

Questa tabella è il confine di consegna. Un'esecuzione locale che passa valida solo la simulazione.

### Mappa della Phase 13

| Lezioni | Contributo |
|---|---|
| 01-05 | Interfacce degli strumenti, chiamate, schemi, risultati strutturati e validazione deterministica |
| 06-14 | Buste di richiesta MCP stateless, discovery, transport, risorse, prompt, estensioni e Apps |
| 15-18 | Difese dal poisoning, OAuth, gateway, registry e autenticazione in produzione |
| 19 | Delega di messaggi e task con A2A |
| 20 | Progettazione delle trace OpenTelemetry GenAI |
| 21 | Routing tra provider di modelli |
| 22 | Contratto portabile delle skill e confine del runtime |

```figure
t3-capstone-chain
```

## Costruiscilo

Esegui l'harness in-process:

```bash
cd phases/13-tools-and-protocols/23-capstone-tool-ecosystem
python3 code/main.py
npx tsx code/main.ts
```

Ispeziona sei cose:

1. `server/discover` annuncia la revisione `2026-07-28` e l'estensione Tasks.
2. Alice può leggere e generare un report, mentre la chiamata di Bob con scope di scrittura viene negata.
3. Ogni span locale in una singola esecuzione dell'orchestrator condivide un solo identificatore di trace e registra gli identificatori degli span padre.
4. Il report inizia come handle di task. `tasks/get` restituisce un task completato il cui risultato finale contiene testo e un riferimento `ui://`.
5. Il writer delegato resta opaco perché l'orchestrator registra solo lo span di confine.
6. Nessun output afferma che sia avvenuta una connessione di rete, uno scambio OAuth, un'esportazione al collector, un rendering nel browser o un'esecuzione in sandbox.

Lo script viene eseguito due volte, quindi produce due trace radice. Le voci di audit sono locali al processo e si azzerano alla prossima esecuzione.

## Usalo

Promuovi un livello alla volta:

1. Sostituisci `server_discover()` e la lista statica degli strumenti con vere chiamate `server/discover` e `tools/list`. Invia versione, identità e capability in ogni richiesta.
2. Sostituisci i token statici con un authorization server e la validazione della protected resource.
3. Implementa l'estensione `io.modelcontextprotocol/tasks` e testa `tasks/get`, `tasks/update`, `tasks/cancel`, timeout, TTL e recupero dopo il riavvio. Non aggiungere `tasks/result` né `tasks/list`.
4. Sostituisci lo stub di delega con un client A2A che risolve una Agent Card e invia un messaggio.
5. Costruisci l'App con l'SDK ufficiale e chiama gli strumenti del server tramite `app.callServerTool`.
6. Esporta gli span verso un collector di test e verifica la parentela lato ricevente.
7. Esegui strumenti e script dentro il contratto di sandbox della Lesson 26.
8. Impacchetta la procedura come bundle in forma di directory completa e supera il release gate della Lesson 27.

Ogni promozione richiede un test di integrazione che attraversi il nuovo confine. Non eliminare i test di policy di livello più basso quando la rete diventa reale.

## Mettilo in produzione

Questa lezione produce `outputs/skill-ecosystem-blueprint.md`, un artefatto del corso a file singolo di tipo legacy. Richiede un'architettura di una pagina che copra primitive, sicurezza, delega, telemetria, packaging e il rischio operativo più difficile. I suoi campi di catalogo di primo livello sono esercitati dai parser reali di catalogo e installer del repository.

Poiché non è un bundle in forma di directory, non può contenere riferimenti, script, asset o fixture di eval. Usa il formato di pacchetto delle Lesson 22 e da 24 a 27 quando pubblichi una skill riutilizzabile fuori da questo corso.

## Esercizi

1. Esegui `code/main.py`. Separa i fatti dimostrati dall'output dalle affermazioni di produzione che richiedono ancora evidenze di integrazione.
2. Aggiungi un secondo backend statico e definisci la regola di collisione per due strumenti con lo stesso nome. Poi sostituisci entrambe le liste con vere chiamate `tools/list`.
3. Sostituisci lo stub del writer con un server di test A2A. Registra la Agent Card, la richiesta di messaggio, il percorso di timeout e l'artifact restituito.
4. Aggiungi uno store di task che sopravvive al riavvio del processo. Dimostra che un client può riprendere con `tasks/get`, rispettare `pollIntervalMs` e leggere il risultato finale del task completato senza `tasks/result`.
5. Costruisci una MCP App minimale e verifica `app.callServerTool` in un browser con una CSP restrittiva e permessi espliciti.
6. Esporta gli span simulati tramite un SDK OTel verso un collector locale. Verifica ricezione, identificatori di trace, parentela e stato di errore.
7. Scrivi `AGENTS.md` per le regole di manutenzione valide in tutto il repository e un bundle di skill separato per la procedura di ricerca riutilizzabile. Spiega perché nessuno dei due file concede autorità sugli strumenti.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Capstone | "Tutto collegato insieme" | Un'integrazione a stadi in cui i confini simulati e quelli reali restano espliciti |
| Simulazione a forma di protocollo | "In pratica è MCP" | Dati e chiamate locali che somigliano a un protocollo senza implementarne il contratto sulla rete |
| Estensione Tasks | "Chiamata di strumento lunga" | Un ciclo di vita opzionale `io.modelcontextprotocol/tasks` con identità durevole, polling, input del client, risultato finale e semantica di cancellazione |
| Confine di opacità | "Ci pensa l'altro agent" | Il chiamante vede l'interfaccia dichiarata e gli artifact, non il ragionamento privato né lo stato interno |
| Adapter di runtime | "Integrazione della skill" | Codice dell'host che associa la procedura portabile a discovery, invocazione, strumenti, policy e contesto |
| Evidenza di integrazione | "Il test è passato" | Una trascrizione, un artefatto o un'osservazione lato ricevente che dimostra che il confine reale è stato attraversato |

## Letture consigliate

- [MCP specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28) per richieste stateless, discovery, strumenti, autorizzazione e comportamento dei transport.
- [MCP 2026-07-28 key changes](https://modelcontextprotocol.io/specification/2026-07-28/changelog) per la rimozione delle sessioni, i metadati per richiesta, MRTR, le estensioni e le deprecazioni.
- [MCP Tasks extension](https://tasks.extensions.modelcontextprotocol.io/specification/draft/tasks) per `tasks/get`, `tasks/update`, `tasks/cancel` e i risultati finali portati dai task terminali.
- [MCP Apps SDK](https://github.com/modelcontextprotocol/ext-apps/blob/main/docs/overview.md) per `App` e `app.callServerTool`.
- [A2A protocol](https://a2a-protocol.org/latest/) per Agent Card, consegna dei messaggi, task, artifact e binding di transport.
- [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) per le convenzioni su trace e attributi.
- [Agent Skills specification](https://agentskills.io/specification) per il contratto del pacchetto portabile usato dal livello procedurale.
