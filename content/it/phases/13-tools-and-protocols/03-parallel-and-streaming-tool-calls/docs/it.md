# Tool call parallele e streaming con gli strumenti

> Tre ricerche meteo indipendenti in serie sono tre round trip. Eseguile in parallelo e il tempo totale crolla a quello della singola chiamata più lenta. Oggi ogni provider di frontiera emette più tool call in un solo turno. Il vantaggio è reale; l'impianto è sottile. Questa lezione percorre entrambe le metà: il fan-out parallelo e la ricomposizione degli argomenti in streaming, con particolare attenzione alla trappola della correlazione degli id.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, thread pool + streaming harness)
**Prerequisites:** Phase 13 · 02 (function calling deep dive)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Spiegare perché esiste `parallel_tool_calls: true` e quando disattivarlo.
- Correlare i chunk di argomenti in streaming all'id corretto della tool call durante il fan-out parallelo.
- Ricomporre le stringhe `arguments` parziali in JSON completo senza fare il parsing troppo presto.
- Eseguire un benchmark meteo su tre città che dimostri la latenza sequenziale contro quella parallela.

## Il problema

Senza chiamate parallele, un agent che risponde a "che tempo fa a Bengaluru, Tokyo e Zurigo" fa questo:

```
user -> LLM
LLM -> call get_weather(Bengaluru)
host -> run executor, reply with result
LLM -> call get_weather(Tokyo)
host -> run executor, reply with result
LLM -> call get_weather(Zurich)
host -> run executor, reply with result
LLM -> final text answer
```

Tre round trip con l'LLM, ciascuno dei quali paga anche la latenza dell'executor. Circa 4x il tempo di orologio ideale.

Con le chiamate parallele:

```
user -> LLM
LLM -> call get_weather(Bengaluru); call get_weather(Tokyo); call get_weather(Zurich)
host -> run all three executors concurrently, reply with three results
LLM -> final text answer
```

Un solo round trip con l'LLM. Il tempo degli executor è il massimo dei tre, non la somma. I benchmark di produzione su OpenAI, Anthropic e Gemini mostrano una riduzione del 60-70 percento del tempo di orologio sui carichi di fan-out.

Il prezzo è la complessità della correlazione. Quando le tre chiamate finiscono fuori ordine, i risultati devono portare il `tool_call_id` corrispondente perché il modello possa allinearli. Quando i risultati arrivano in streaming, devi ricomporre i frammenti parziali di argomenti in JSON completo prima di eseguire. Gemini 3 ha aggiunto gli id univoci in parte per risolvere un problema reale in cui due chiamate parallele allo stesso strumento erano indistinguibili.

## Il concetto

### Abilitare il parallelo

- **OpenAI.** `parallel_tool_calls: true` attivo di default. Imposta `false` per forzare il seriale.
- **Anthropic.** Parallelo tramite `disable_parallel_tool_use: false` (default da Claude 3.5 in su). Imposta `true` per il seriale.
- **Gemini.** Sempre capace di parallelo; `tool_config.function_calling_config.mode = "AUTO"` lascia decidere al modello.

Disattiva il parallelo quando gli strumenti hanno dipendenze di ordine (`create_file` poi `write_file`), quando l'output di una chiamata informa l'input di un'altra, o quando il rate limiter non regge il fan-out.

### Correlazione degli id

Ogni chiamata che il modello emette ha un `id`. Ogni risultato che l'host restituisce deve includere lo stesso id. Senza, i risultati sono ambigui.

- **OpenAI.** `tool_call_id` su ogni messaggio con ruolo tool.
- **Anthropic.** `tool_use_id` su ogni blocco `tool_result`.
- **Gemini.** `id` su ogni `functionResponse` (Gemini 3 in su; Gemini 2 faceva la corrispondenza per nome, e questo si rompeva con chiamate parallele dallo stesso nome).

### Eseguire le chiamate in modo concorrente

L'host esegue l'executor di ogni chiamata nel proprio thread, coroutine o worker remoto. L'harness più semplice usa un thread pool; la produzione usa asyncio con `asyncio.gather` o concorrenza strutturata. L'ordine di completamento è imprevedibile: l'id è l'identificatore.

Un bug comune: rispondere con i risultati nell'ordine della lista di chiamate invece che nell'ordine di completamento. Di solito funziona perché al modello interessa solo il `tool_call_id`, ma se un risultato viene perso o duplicato, una lista di risposta riordinata rispetto all'ordine di arrivo dei risultati rende il buco più difficile da trovare nei log. Meglio rispondere nell'ordine di completamento con id espliciti.

### Tool call in streaming

Quando il modello fa streaming, gli `arguments` arrivano a pezzi. Tre flussi separati di chunk per tre chiamate parallele si intrecciano sul filo. Serve un accumulatore per id.

Forma per provider:

- **OpenAI.** Ogni chunk è `choices[0].delta.tool_calls[i].function.arguments` (stringa parziale). Il chunk porta `index` (posizione nella lista delle chiamate). Accumuli per indice, leggi `id` quando compare la prima volta e fai il parsing del JSON quando `finish_reason = "tool_calls"`.
- **Anthropic.** Gli eventi dello stream sono `message_start`, poi un `content_block_start` per blocco con tipo `tool_use` (contenente id, name, input vuoto). Gli eventi `content_block_delta` portano chunk `input_json_delta`. `content_block_stop` chiude ogni blocco.
- **Gemini.** `streamFunctionCallArguments` (Gemini 3 in su) emette chunk con un `functionCallId` così le chiamate si intrecciano in modo pulito. Prima di Gemini 3, lo streaming restituiva una chiamata completa alla volta.

### JSON parziale e la trappola del parsing anticipato

Non puoi fare il parsing di `arguments` finché non è completo. Un JSON parziale come `{"city": "Beng` non è valido e solleverà un errore. Il gate corretto è il segnale di fine chiamata del provider: `finish_reason = "tool_calls"` di OpenAI, `content_block_stop` di Anthropic o l'evento di fine stream di Gemini. Solo allora tenta `json.loads`. Un approccio più robusto usa un parser JSON incrementale che produce eventi man mano che la struttura si completa; la guida allo streaming di OpenAI lo raccomanda per una UX che mostra un indicatore "thinking" dal vivo. Contare le parentesi graffe non è affidabile come test di completezza (le graffe dentro stringhe tra virgolette o contenuto con escape causano falsi positivi) e va usato solo come euristica informale di debug.

### Completamento fuori ordine

```
call_A: fast API, returns first
call_B: slow API, returns second
call_C: median API, returns third
```

La risposta dell'host deve comunque citare gli id:

```
[{role: "tool", tool_call_id: "call_A", content: ...},
 {role: "tool", tool_call_id: "call_B", content: ...},
 {role: "tool", tool_call_id: "call_C", content: ...}]
```

L'ordine nella risposta non conta per la correttezza su OpenAI o Anthropic. Gemini accetta qualsiasi ordine purché gli id corrispondano.

### Benchmark: sequenziale contro parallelo

L'harness in `code/main.py` simula tre executor con latenza di 400, 600 e 800 ms. Il sequenziale lo esegue in 1800 ms totali. Il parallelo in max(400, 600, 800) = 800 ms. La differenza è costante, non proporzionale, quindi il risparmio cresce con il numero di strumenti.

Avvertenza del mondo reale: le chiamate parallele stressano le API a valle. Un fan-out a 10 verso un servizio con rate limit fallirà. La Fase 13 · 17 copre il backpressure a livello di gateway; la semantica dei retry è prevista per una fase futura.

### Tempo di orologio del fan-out in streaming

Se il modello stesso fa streaming, puoi iniziare a eseguire non appena gli argomenti di una chiamata sono completi, invece di aspettare che tutte le chiamate si finalizzino. È un'ottimizzazione che OpenAI documenta ma che non tutti gli SDK espongono. L'harness di questa lezione lo fa: appena lo stream simulato produce un oggetto di argomenti completo, l'host avvia quella chiamata.

```figure
tp-parallel-fanout
```

## Usalo

`code/main.py` ha due metà. La prima esegue tre chiamate meteo simulate in sequenza e in parallelo con `concurrent.futures.ThreadPoolExecutor` e stampa il tempo di orologio. La seconda metà riproduce una risposta in streaming finta (chunk di `arguments` per tre chiamate parallele intrecciati su un unico stream) e li ricompone per id con `StreamAccumulator`. Niente LLM, niente rete, solo la logica di ricomposizione.

Cosa guardare:

- Il timer sequenziale arriva a 1.8 secondi. Il timer parallelo arriva a 0.8 secondi con le stesse latenze finte.
- L'accumulatore gestisce i chunk che arrivano fuori ordine mettendoli in buffer per id e facendo il parsing solo quando il JSON di ciascuna chiamata è completo.
- L'executor parte non appena gli argomenti di un id si finalizzano, non dopo la fine di tutti gli stream.

## Mettilo in produzione

Questa lezione produce `outputs/skill-parallel-call-safety-check.md`. Dato un registro di strumenti, la skill controlla quali strumenti sono sicuri da parallelizzare, quali hanno dipendenze di ordine e quali sovraccaricherebbero i rate limit a valle, restituendo un registro rivisto con flag `parallel_safe` per strumento.

## Esercizi

1. Esegui `code/main.py` e varia le latenze simulate. Conferma che il rapporto parallelo-su-sequenziale è circa `max/sum` (le esecuzioni reali deviano leggermente dall'ideale per lo scheduling dei thread, la serializzazione e l'overhead dell'harness). A quale distribuzione di latenze il parallelo smette di contare?

2. Estendi l'accumulatore per gestire il caso "la chiamata è stata annullata a metà stream" scartando il suo buffer ed emettendo un evento `cancelled`. Quale provider documenta esplicitamente questo caso? Controlla la semantica di `content_block_stop` di Anthropic e il comportamento di `finish_reason: "length"` di OpenAI.

3. Sostituisci il thread pool con `asyncio.gather`. Fai il benchmark di entrambi. Dovresti vedere piccoli vantaggi con async per il minor costo di context switch, ma solo se gli executor fanno vero I/O.

4. Scegli due strumenti che NON dovrebbero essere parallelizzati (per esempio `create_file` poi `write_file`). Aggiungi al registro un grafo `ordering_dependency` e condiziona il fan-out parallelo a quel grafo. È il meccanismo minimo per lo scheduling consapevole delle dipendenze, che una futura fase di agent engineering formalizza.

5. Leggi la sezione sul parallel function calling di OpenAI e la documentazione su `disable_parallel_tool_use` di Anthropic. Individua l'unico tipo di strumento reale per cui Anthropic raccomanda di disattivare il parallelismo. (Suggerimento: mutazioni con conseguenze sulla stessa risorsa.)

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Tool call parallele | "Fan-out in un turno" | Il modello emette più tool call in un solo messaggio dell'assistente |
| `parallel_tool_calls` | "Il flag di OpenAI" | Abilita o disabilita l'emissione di più chiamate |
| `disable_parallel_tool_use` | "L'inverso di Anthropic" | Flag di opt-out; il default è parallelo abilitato |
| Id della tool call | "Maniglia di correlazione" | Identificatore per chiamata che il messaggio di risultato deve riportare |
| Accumulatore | "Buffer dello stream" | Buffer di stringa per id per i chunk parziali di `arguments` |
| Completamento fuori ordine | "Il più veloce per primo" | Le chiamate parallele finiscono in ordine imprevedibile; gli id sono la colla |
| Grafo delle dipendenze | "Vincoli di ordine" | Strumenti i cui output alimentano gli input di altri strumenti; non parallelizzabili |
| Trappola del parsing anticipato | "JSON.parse è esploso" | Tentare il parsing di una stringa `arguments` incompleta |
| `streamFunctionCallArguments` | "Funzionalità di Gemini 3" | Chunk di argomenti in streaming con id univoco per chiamata |
| Risposta in ordine di completamento | "Non aspettare tutti" | Rispondere con i risultati man mano che arrivano, indicizzati per id |

## Letture consigliate

- [OpenAI — Parallel function calling](https://platform.openai.com/docs/guides/function-calling#parallel-function-calling) — comportamento di default e flag di opt-out
- [Anthropic — Parallel tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use) — `disable_parallel_tool_use` e raggruppamento dei risultati
- [Google — Gemini function calling parallel section](https://ai.google.dev/gemini-api/docs/function-calling) — chiamate parallele correlate per id da Gemini 3
- [OpenAI — Streaming responses with tools](https://platform.openai.com/docs/api-reference/responses-streaming) — ricomposizione degli argomenti a chunk per gli stream di OpenAI
- [Anthropic — Streaming messages](https://docs.anthropic.com/en/api/messages-streaming) — `content_block_delta` con `input_json_delta`
