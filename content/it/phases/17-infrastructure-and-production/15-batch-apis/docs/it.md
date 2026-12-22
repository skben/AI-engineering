# API batch — lo sconto del 50% come standard di settore

> Ogni grande provider offre un'API batch asincrona con uno sconto del 50% e circa 24 ore di tempo di consegna. OpenAI, Anthropic, Google e la maggior parte delle piattaforme di inferenza (il livello batch di Fireworks, Together batch) implementano lo stesso pattern. Combina il batch con il prompt caching e le pipeline notturne scendono a circa il 10% del costo sincrono senza cache. La regola è brutalmente semplice: se tollera ore di latenza, va sul batch. Pipeline di generazione di contenuti, classificazione di documenti, estrazione di dati, generazione di report, etichettatura in blocco, tagging di cataloghi: tutto ciò che tollera 24 ore di latenza è denaro lasciato sul tavolo finché non passa al batch. Il pattern di produzione del 2026 è smistare ogni nuovo carico di lavoro LLM in tre corsie: interattivo (sincrono con caching), semi-interattivo (coda asincrona con ripiego), batch (notturno, con input in cache combinato). I carichi che fingono di essere interattivi ma tollerano minuti di latenza sprecano di più.

**Type:** Learn
**Languages:** Python (stdlib, toy batch-vs-sync cost simulator)
**Prerequisites:** Phase 17 · 14 (Prompt & Semantic Caching)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Nominare le tre API batch dei provider (OpenAI, Anthropic, Google) e le garanzie comuni di sconto del 50% + consegna in 24 ore.
- Calcolare il costo della combinazione di batch + input in cache su un carico notturno di classificazione e confrontarlo con la baseline sincrona senza cache.
- Smistare un carico di lavoro in interattivo / semi-interattivo / batch e giustificare la corsia.
- Riconoscere le due trappole: l'interattività parziale (l'utente si aspetta meno di 24 ore) e la deriva dello schema di output (il formato del file batch cambia da provider a provider).

## Il problema

Il tuo team mette in produzione una pipeline notturna di generazione di report. 50.000 documenti: riassumi ciascuno, raggruppa i riassunti, redigi un brief esecutivo. In modalità sincrona richiede 4 ore e costa 2.000 $ a notte. Senti parlare delle API batch.

Il batch ti dà il 50% di sconto. Attivi anche il prompt caching sul prompt di sistema (condiviso da tutte le 50k chiamate). Combinati, la bolletta scende a 180 $ a notte: ~9% della baseline. Stessa pipeline, tre modifiche di configurazione.

Il batch è la leva più economica nella cassetta degli attrezzi dei costi LLM, e nessuno la tira. Il motivo è soprattutto organizzativo: i team pensano "tempo reale" quando lo SLA in realtà è "entro domattina". Questa lezione serve a non lasciare sul tavolo il 90% della bolletta.

## Il concetto

### Le tre API batch

**OpenAI Batch API**: caricamento di un file JSONL con un elenco di richieste. Consegna promessa entro 24 ore (di solito ~2-8 ore nella pratica). Sconto del 50% sui token di input e output. Endpoint `/v1/batches`. Gli input idonei alla cache ottengono anche il prezzo dell'input in cache, in più.

**Anthropic Message Batches**: caricamento JSONL. Consegna in 24 ore. Sconto del 50%. Supporta `cache_control`: le scritture in cache sono esplicite, le letture avvengono automaticamente all'interno del batch.

**Google Vertex AI Batch Prediction**: input da BigQuery o GCS. Sconto simile del 50% per Gemini. Si integra con le pipeline di Vertex.

### Semantica: asincrono, non lento

Il batch significa "prometto di restituire entro 24 ore", non "ci metterà 24 ore". Il P50 tipico è 2-6 ore. Il provider pianifica il tuo batch nelle finestre fuori picco, quando l'inventario di GPU è sottoutilizzato.

### Combinarlo con il caching

Un riassunto di 50k documenti con lo stesso prompt di sistema da 4K token:

- Sincrono senza cache: 50000 × ($input × 4000 + $output × 200) alle tariffe piene.
- Sincrono con cache: il prompt di sistema viene messo in cache dopo la prima scrittura; i restanti 49999 hanno l'input 10x più economico.
- Batch con cache: tutto quanto sopra più il 50% di sconto sia sulla lettura sia sulla scrittura.

La combinazione batch + cache vale ~10% della bolletta sincrona senza cache. Qualsiasi carico che gira di notte e ha un prompt di sistema condiviso dovrebbe usarla.

### Smistamento dei carichi di lavoro

**Interattivo**: l'utente aspetta la risposta. Conta il TTFT. Chiamata sincrona con prompt caching. Non si può usare il batch.

**Semi-interattivo**: l'utente invia un compito e ricontrolla dopo qualche minuto. Coda asincrona con ripiego sul sincrono se il batch non è disponibile. Pensa all'indicizzazione RAG a volume moderato.

**Batch**: l'utente si aspetta i risultati "entro domattina" o "entro fine giornata". Pipeline di contenuti, classificazione su larga scala, analisi offline. Sempre batch, sempre con il caching combinato.

Errore comune: classificare tutto come interattivo perché la pipeline è in produzione. La produzione non è una specifica di latenza: lo è lo SLA.

### La trappola dell'interattività parziale

Alcune funzionalità sembrano interattive ma tollerano 5-10 minuti. Esempio: un report notturno sulla salute dei clienti con un pulsante "aggiorna". L'utente clicca su aggiorna; aspettare 10 minuti va bene. Il team lo mette in produzione in modo sincrono. 50 aggiornamenti concorrenti costano 10x quanto costerebbe farli in batch e consegnarli via email.

La domanda da porsi: "Cosa significano 24 ore per questo utente?" Se la risposta è "non se ne accorgerebbe", usa il batch.

### La trappola dello schema di output

I formati dei file batch cambiano da provider a provider:

- OpenAI: JSONL, una richiesta per riga.
- Anthropic: JSONL, un messaggio per riga; formato della risposta incorporato.
- Vertex: tabella BigQuery o prefisso GCS con TFRecord.

Scrivere "un solo client batch" valido per tutti i provider significa scrivere codice adattatore per ciascun provider. I gateway che pubblicizzano il batch multi-provider (Portkey, alcuni livelli di LiteLLM) incapsulano comunque in modo sottile il formato grezzo.

### Numeri da ricordare

- Sconto batch tra i provider: 50% fisso su input + output.
- SLA di consegna: 24 ore garantite, P50 tipico di 2-6 ore.
- Batch + input in cache combinati: ~10% del costo sincrono senza cache.
- Regola di smistamento: se una latenza di 24 ore è accettabile, usa sempre il batch.

```figure
batch-lane-triage
```

## Usalo

`code/main.py` calcola i costi per sincrono, sincrono+cache, batch e batch+cache su un carico da 50k documenti. Riporta il risparmio in $ e in percentuale.

## Mettilo in produzione

Questa lezione produce `outputs/skill-batch-triager.md`. Date le caratteristiche del carico di lavoro, lo smista in interattivo/semi/batch e stima il risparmio.

## Esercizi

1. Esegui `code/main.py`. Per una pipeline da 100k documenti con prompt di sistema da 3K token e output da 500 token, calcola il risparmio dello stack completo (batch + cache) rispetto alla baseline sincrona.
2. Scegli tre funzionalità di un prodotto reale che conosci. Smistale ciascuna in interattivo/semi/batch.
3. Un utente si lamenta che il suo report ha impiegato 3 ore. Era uno smistamento batch sbagliato o un caso interattivo legittimo? Scrivi il criterio di decisione.
4. Lo SLA di consegna della tua API batch è 24 ore ma il P99 è 20 ore. Come lo comunichi all'utente? Qual è il comportamento del sistema a valle nel caso limite?
5. Calcola il punto di pareggio: a quale lunghezza di prefisso condiviso batch + cache diventa più economico che eseguire di notte sulla tua GPU riservata?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| API batch | "Sconto asincrono" | 50% di sconto con consegna in 24 ore |
| JSONL | "Formato batch" | Una richiesta JSON per riga; standard di OpenAI/Anthropic |
| Message Batches | "Il batch di Anthropic" | Nome del prodotto API batch di Anthropic |
| Batch prediction | "Il batch di Vertex" | Prodotto API batch di Vertex AI |
| SLA di consegna | "La promessa delle 24 ore" | Una garanzia, non il tempo tipico; il tipico è 2-6 ore |
| Smistamento del carico | "Decisione sull'interattività" | Decisione di instradamento interattivo / semi / batch |
| Schema di output | "Formato della risposta" | Layout JSONL specifico del provider; non portabile |
| Sconto combinato | "Batch + cache" | ~10% della bolletta sincrona senza cache quando si applicano entrambi |

## Letture consigliate

- [OpenAI Batch API](https://platform.openai.com/docs/guides/batch) — formato JSONL e semantica di `/v1/batches`.
- [Anthropic Message Batches](https://docs.anthropic.com/en/docs/build-with-claude/batch-processing) — formato batch e interazione con `cache_control`.
- [Vertex AI Batch Prediction](https://cloud.google.com/vertex-ai/generative-ai/docs/multimodal/batch-prediction-gemini) — semantica batch di Gemini.
- [Finout — OpenAI vs Anthropic API Pricing 2026](https://www.finout.io/blog/openai-vs-anthropic-api-pricing-comparison)
- [Zen Van Riel — LLM API Cost Comparison 2026](https://zenvanriel.com/ai-engineer-blog/llm-api-cost-comparison-2026/)
