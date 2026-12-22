# L'interfaccia degli strumenti: perché gli agent hanno bisogno di I/O strutturato

> Un modello linguistico produce token. Un programma compie azioni. Il divario tra i due è l'interfaccia degli strumenti: un contratto che permette al modello di richiedere un'azione e all'host di eseguirla. Ogni stack del 2026 (function calling su OpenAI, Anthropic e Gemini; il `tools/call` di MCP; le task part di A2A) è una codifica diversa dello stesso ciclo a quattro passi. Questa lezione dà un nome al ciclo e mostra il meccanismo minimo per eseguirlo.

**Type:** Learn
**Languages:** Python (stdlib, no LLM)
**Prerequisites:** Phase 11 (LLM completion APIs)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Spiegare perché un LLM che sa solo generare testo non può, da solo, compiere azioni nel mondo reale.
- Disegnare il ciclo di tool call a quattro passi (descrivi → decidi → esegui → osserva) e dire chi possiede ogni passo.
- Scrivere la definizione di uno strumento in quattro parti: nome, descrizione, input in JSON Schema e una funzione executor deterministica.
- Distinguere gli strumenti puri da quelli con effetti collaterali e spiegare perché la distinzione conta per la sicurezza.

## Il problema

Un LLM emette una distribuzione di probabilità sul token successivo. Questa è l'intera superficie di output. Se chiedi a un modello di chat "che tempo fa adesso a Bengaluru", può scrivere una frase plausibile, ma non può collegarsi a un'API meteo. La frase potrebbe essere giusta per coincidenza oppure vecchia di tre giorni.

Colmare questo divario è lo scopo dell'interfaccia degli strumenti. Il programma host (il runtime del tuo agent, Claude Desktop, ChatGPT, Cursor o uno script personalizzato) pubblicizza al modello una lista di strumenti richiamabili. Il modello, quando decide che serve un'azione, emette un payload strutturato che nomina uno strumento e i suoi argomenti. L'host analizza il payload, esegue davvero lo strumento e restituisce il risultato. Il ciclo continua finché il modello non decide che non servono altre chiamate.

La prima versione di questo contratto è uscita nel giugno 2023 come parametro "functions" di OpenAI. Anthropic ha seguito con i blocchi `tool_use` in Claude 2.1. Gemini ha aggiunto `functionDeclarations` pochi mesi dopo. Oggi ogni provider espone la stessa forma: in ingresso una lista di strumenti tipizzata con JSON Schema, in uscita una tool call con payload JSON. Il Model Context Protocol (novembre 2024) ha generalizzato il contratto, così un solo registro di strumenti serve ogni modello. A2A (aprile 2026, v1.0) ha sovrapposto la stessa primitiva alla delega da agent ad agent.

Il ciclo a quattro passi è l'invariante che sta sotto tutto questo. Ogni altra cosa nella Fase 13 è un'elaborazione.

## Il concetto

### Passo uno: descrivi

L'host dichiara ogni strumento al modello con tre campi. La quarta parte, l'executor, resta sul lato host e non raggiunge mai il modello.

- **Nome.** Un identificatore stabile e leggibile da una macchina. `get_weather`, non "coso del meteo".
- **Descrizione.** Un breve paragrafo in linguaggio naturale. "Use when the user asks about current conditions for a specific city. Do not use for historical data."
- **Schema di input.** Un oggetto JSON Schema (draft 2020-12) che descrive gli argomenti dello strumento.

Il modello riceve la lista. I provider moderni serializzano queste dichiarazioni nel system prompt con un template specifico del provider, quindi tu, come chiamante, hai a che fare solo con la forma strutturata.

### Passo due: decidi

Dati il messaggio dell'utente e gli strumenti disponibili, il modello sceglie uno di tre comportamenti.

1. **Rispondere direttamente** in testo. Nessuna tool call.
2. **Chiamare uno o più strumenti.** Emettere oggetti di chiamata strutturati. Con `parallel_tool_calls: true` (default su OpenAI e Gemini, opt-in su Anthropic) il modello può emettere più chiamate in un solo turno.
3. **Rifiutare.** Gli output strutturati in strict mode possono produrre un blocco `refusal` tipizzato al posto di una chiamata.

Il payload di una tool call ha tre campi stabili: un `id` della chiamata, un `name` dello strumento e un oggetto JSON `arguments`. L'id esiste perché l'host possa correlare il risultato successivo con la chiamata specifica, cosa che conta quando le chiamate parallele tornano fuori ordine.

### Passo tre: esegui

L'host riceve la chiamata, valida gli argomenti rispetto allo schema dichiarato ed esegue l'executor. Argomenti non validi significano che il modello ha allucinato un campo o ha usato il tipo sbagliato, una modalità di fallimento molto comune nei modelli deboli. Gli host di produzione fanno una di tre cose con argomenti non validi: fallire subito e mostrare l'errore al modello, riparare il JSON con un parser vincolato, oppure ritentare il modello includendo l'errore di validazione nel prompt.

L'executor stesso è codice ordinario. Python, TypeScript, un comando di shell, una query a un database. Produce un risultato, di solito una stringa ma può essere qualsiasi valore JSON o un blocco di contenuto strutturato (testo, immagine o riferimento a una risorsa in MCP). Il risultato deve essere serializzabile.

### Passo quattro: osserva

L'host aggiunge il risultato dello strumento alla conversazione (come messaggio con ruolo `tool` e `id` corrispondente) e richiama il modello. Ora il modello ha l'output dello strumento nel contesto e può produrre una risposta finale o richiedere altre chiamate. Questo continua finché il modello smette di emettere chiamate o l'host raggiunge un limite di sicurezza sul numero di iterazioni.

### La divisione della fiducia

Gli strumenti sono di due tipi che contano per la sicurezza.

- **Puri.** Sola lettura, deterministici, senza effetti collaterali. `get_weather`, `search_docs`, `get_current_time`. Sicuri da chiamare in modo speculativo.
- **Con conseguenze.** Modificano lo stato, spendono denaro, toccano dati dell'utente. `send_email`, `delete_file`, `execute_trade`. Devono essere protetti da un controllo.

La "Rule of Two" di Meta del 2026 per la sicurezza degli agent dice che un singolo turno può combinare al massimo due tra: input non fidato, dati sensibili, azione con conseguenze. L'interfaccia degli strumenti è il punto in cui fai rispettare questa regola: rifiutando le chiamate, richiedendo la conferma dell'utente o escalando gli scope. Vedi la Fase 13 · 15 per il capitolo completo sulla sicurezza e la Fase 14 · 09 per le policy di permessi a livello di agent.

### Dove vive il ciclo

| Contesto | Chi descrive | Chi decide | Chi esegue |
|---------|---------------|-------------|--------------|
| Function calling a turno singolo (OpenAI/Anthropic/Gemini) | Sviluppatore dell'app | LLM | Sviluppatore dell'app |
| MCP | Server MCP | LLM tramite client MCP | Server MCP |
| A2A | Chi pubblica l'Agent Card | Agent chiamante | Agent chiamato |
| Browser web (agent con function calling) | Estensione del browser / WebMCP | LLM | Runtime del browser |

Ovunque, gli stessi quattro passi. I nomi delle colonne cambiano; la struttura no.

### Perché non chiedere semplicemente al modello di emettere JSON?

"Chiedi al modello di rispondere in JSON" era il pattern precedente al function calling. Fallisce nel ~5-15 percento dei casi sui modelli di frontiera e molto di più sui modelli più piccoli. Le modalità di fallimento includono parentesi graffe mancanti, virgole finali, campi allucinati e tipi sbagliati. Servono poi un passaggio di riparazione del JSON, un retry o un decoder vincolato.

Il function calling nativo è meglio per tre ragioni. Primo, il provider addestra il modello end-to-end sulla forma esatta della chiamata, quindi il tasso di JSON valido sale al 98-99 percento in strict mode. Secondo, il payload della chiamata sta in uno slot di protocollo dedicato, non dentro testo libero, quindi una tool call non finisce mai nella risposta visibile all'utente. Terzo, i provider impongono la conformità allo schema con il constrained decoding (strict mode di OpenAI, `tool_use` di Anthropic, `responseSchema` di Gemini). L'output è garantito valido.

La Fase 13 · 02 mette a confronto le tre API dei provider. La Fase 13 · 04 approfondisce gli output strutturati.

### Circuit breaker

Il ciclo termina quando il modello smette di emettere chiamate o l'host raggiunge un numero massimo di turni. Gli host di produzione lo impostano tra 5 e 20 turni. Oltre, quasi certamente sei in un ciclo da cui il modello non sa uscire. Claude Code ha 20 come default; OpenAI Assistants 10; la modalità agent di Cursor 25.

L'alternativa, i cicli illimitati, si ripresenta ogni sei mesi come post-mortem del tipo "l'agent ha speso $400 di chiamate API durante la notte". Non andare in produzione senza un limite.

La Fase 14 · 12 copre in profondità il recupero dagli errori e l'auto-riparazione; la Fase 17 copre i limiti di frequenza in produzione.

### Dove va la Fase 13 da qui

- Le lezioni da 02 a 05 rifiniscono la superficie delle tool call a livello di provider.
- Le lezioni da 06 a 14 generalizzano il ciclo in MCP.
- Le lezioni da 15 a 18 difendono il ciclo da server ostili, utenti avversari e superfici di autenticazione remota non autenticate.
- Le lezioni da 19 a 22 estendono il pattern alla collaborazione da agent ad agent, all'osservabilità, al routing e al packaging.
- La lezione 23 mette in produzione un ecosistema completo che usa ogni primitiva.

Ogni lezione rimanente è un'elaborazione di questo ciclo a quattro passi. Tienilo a mente come invariante.

```figure
tp-tool-loop
```

## Usalo

`code/main.py` esegue il ciclo a quattro passi senza un LLM. Una funzione "decider" finta simula il modello facendo pattern matching sul messaggio dell'utente; l'executor, il validatore di schema e l'harness del passo di osservazione sono reali. Eseguilo per vedere l'intera coreografia richiesta/risposta con lo stato intermedio stampabile, poi sostituisci il decider finto con un provider reale in una lezione successiva.

Cosa guardare:

- Il registro degli strumenti contiene quattro campi per strumento: nome, descrizione, schema e un riferimento all'executor. Solo i primi tre vanno al modello.
- Il validatore è un sottoinsieme minimo di JSON Schema (tipi, required, enum, min/max) scritto solo con la stdlib. La Fase 13 · 04 ne fornisce uno più completo.
- Il ciclo limita il numero di iterazioni a cinque. Gli agent di produzione hanno bisogno proprio di questo tipo di circuit breaker.

## Mettilo in produzione

Questa lezione produce `outputs/skill-tool-interface-reviewer.md`. Data la bozza della definizione di uno strumento (nome + descrizione + schema + traccia dell'executor), la skill la controlla per l'idoneità al ciclo: il nome è stabile per le macchine, la descrizione è un brief d'uso completo, lo schema usa correttamente JSON Schema 2020-12 e la classificazione puro-contro-con-conseguenze è esplicita.

## Esercizi

1. Aggiungi un quarto strumento a `code/main.py` chiamato `get_stock_price(ticker)`. Scrivi la sua descrizione come "Use when the user asks for a current stock price by ticker. Do not use for historical prices or market summaries." Esegui l'harness e conferma che il decider finto instrada verso il nuovo strumento le query che menzionano ticker.

2. Rompi il validatore di schema. Passa una chiamata il cui oggetto `arguments` manca di un campo obbligatorio e conferma che l'host la rifiuta prima dell'esecuzione. Poi passa una chiamata con un campo extra sconosciuto. Decidi: l'host dovrebbe rifiutare o ignorare? Motiva la scelta con un argomento di sicurezza.

3. Classifica ogni strumento dell'harness come puro o con conseguenze. Aggiungi un flag `consequential: true` alle voci del registro che ne hanno bisogno e cambia il ciclo in modo che stampi una riga "would confirm with user" ogni volta che viene scelto uno strumento con conseguenze. Questa è la forma del controllo di conferma di cui ogni host di produzione ha bisogno.

4. Disegna su carta il ciclo a quattro passi con la tabella delle colonne dei provider qui sopra compilata per il tuo client preferito (Claude Desktop, Cursor, ChatGPT o uno stack personalizzato). Confrontala con la variante specifica di MCP nella Fase 13 · 06.

5. Leggi la guida al function calling di OpenAI dall'inizio alla fine. Individua il campo che sta nella richiesta ma non nel ciclo a quattro passi presentato qui. Spiega cosa aggiunge e perché è comodo anziché essenziale.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Strumento (tool) | "Una cosa che il modello può chiamare" | Una tripla di nome + input tipizzato con JSON Schema + funzione executor |
| Function calling | "Uso nativo degli strumenti" | Supporto API a livello di provider per emettere tool call strutturate invece di prosa |
| Tool call | "La richiesta di agire del modello" | Un payload JSON con `id`, `name`, `arguments` emesso dal modello |
| Risultato dello strumento | "Cosa ha restituito lo strumento" | L'output dell'executor, incapsulato in un messaggio con ruolo `tool` e id corrispondente |
| Tool call parallele | "Molte chiamate insieme" | Più oggetti di chiamata in un turno del modello, indipendenti e ordinabili per id |
| Strict mode | "JSON garantito" | Constrained decoding che costringe l'output del modello a validarsi rispetto allo schema dichiarato |
| Strumento puro | "Strumento di sola lettura" | Nessun effetto collaterale; sicuro da rieseguire |
| Strumento con conseguenze | "Strumento d'azione" | Modifica lo stato esterno; richiede controllo, audit o conferma dell'utente |
| Ciclo a quattro passi | "Il ciclo delle tool call" | descrivi → decidi → esegui → osserva |
| Host | "Runtime dell'agent" | Il programma che tiene il registro degli strumenti, chiama il modello ed esegue l'executor |

## Letture consigliate

- [OpenAI — Function calling guide](https://platform.openai.com/docs/guides/function-calling) — riferimento canonico per le dichiarazioni di strumenti e le forme delle chiamate in stile OpenAI
- [Anthropic — Tool use overview](https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/overview) — il formato dei blocchi `tool_use` / `tool_result` di Claude
- [Google — Gemini function calling](https://ai.google.dev/gemini-api/docs/function-calling) — `functionDeclarations` e semantica delle chiamate parallele in Gemini
- [Model Context Protocol — Specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28) — l'attuale generalizzazione stateless e indipendente dal provider dell'interfaccia degli strumenti
- [JSON Schema — 2020-12 release notes](https://json-schema.org/draft/2020-12/release-notes) — il dialetto di schema che parla ogni API moderna di strumenti
