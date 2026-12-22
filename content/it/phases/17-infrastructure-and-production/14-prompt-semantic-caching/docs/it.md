# Prompt caching e semantic caching: l'economia

> **Istantanea dei prezzi datata 2026-04.** Le cifre qui sotto riflettono i listini dei vendor rilevati alla pubblicazione di questa lezione; verificale sulla documentazione collegata prima di citarle altrove.

> Il caching avviene su due livelli. L2 (a livello di provider) il prompt/prefix caching riutilizza la KV dell'attenzione per i prefissi ripetuti: la documentazione di Anthropic sul prompt caching dichiara fino al 90% di riduzione dei costi e all'85% di riduzione della latenza sui prompt lunghi; per Claude 3.5 Sonnet le letture dalla cache costano 0.30 $/M contro 3.00 $/M a freddo, con un TTL di 5 minuti e un sovrapprezzo di scrittura di 2x per l'opzione con TTL di 1 ora (docs.anthropic.com, 2026-04). Il prompt caching di OpenAI si applica automaticamente ai prompt da ≥1024 token e prezza l'input in cache con uno sconto di circa il 90% rispetto a quello fresco (platform.openai.com, 2026-04); la tariffa esatta in cache per modello dipende dal listino in vigore. L1 (a livello di app) il semantic caching evita del tutto l'LLM quando la similarità degli embedding dà un hit. Il "95% di accuratezza" dei vendor si riferisce alla correttezza del match, non al tasso di hit: i tassi di hit riportati in produzione vanno dal 10% (chat aperta) fino al 70% (FAQ strutturate), con gli agent vocali su un insieme fisso di prompt riportati al 50-80%; nessuno dei due provider pubblica una baseline ufficiale, quindi trattali come telemetria della community e non come garanzie. Le insidie in produzione: la parallelizzazione uccide il caching (N richieste parallele emesse prima della prima scrittura in cache possono far lievitare la spesa di diverse volte), e il contenuto dinamico dentro il prefisso impedisce del tutto gli hit di cache. ProjectDiscovery ha riportato il passaggio da un tasso di hit del 7% al 74% (2025-11) spostando il testo dinamico fuori dal prefisso in cache.

**Type:** Learn
**Languages:** Python (stdlib, toy two-layer cache simulator)
**Prerequisites:** Phase 17 · 04 (Serving Engine Internals), Phase 17 · 06 (SGLang RadixAttention)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Distinguere il prompt/prefix caching L2 (riuso della KV presso il provider) dal semantic caching L1 (l'LLM viene saltato per prompt simili).
- Spiegare la marcatura esplicita `cache_control` di Anthropic e le due opzioni di TTL (5 minuti contro 1 ora) con i rispettivi moltiplicatori di prezzo.
- Calcolare il risparmio mensile atteso dati tasso di hit, mix di prompt/risposta e prezzi dei token.
- Riconoscere l'anti-pattern della parallelizzazione, che gonfia le bollette di 5-10x, e l'anti-pattern del contenuto dinamico, che fa crollare il tasso di hit.

## Il problema

Aggiungi il prompt caching al tuo servizio RAG. La bolletta resta uguale. Misuri il tasso di hit: è il 7%. I tuoi prompt sembrano statici ma non lo sono: il prompt di sistema include la data corrente formattata al minuto, un ID di richiesta e un riordino casuale degli esempi per la diversità. Ogni richiesta scrive una nuova voce in cache e ne legge zero.

Separatamente, il tuo agent esegue dieci chiamate a strumenti in parallelo per ogni domanda dell'utente. Tutte e dieci arrivano al provider prima che la prima scrittura in cache sia completata. Dieci scritture, zero letture. La bolletta è 5-10x quella che "con il caching" avrebbe dovuto costare.

Il caching è un protocollo, non un flag. Due livelli, due modalità di guasto diverse.

## Il concetto

### L2 — prompt/prefix caching del provider

Il provider conserva la KV dell'attenzione per un prefisso memorizzabile in cache e la riutilizza alla richiesta successiva che corrisponde al prefisso. Paghi una volta il costo di scrittura; le letture sono quasi gratuite.

**Anthropic (serie Claude 3.5 / 3.7 / 4)**: marcatore `cache_control` esplicito nella richiesta. Sei tu a indicare quali blocchi sono memorizzabili. TTL: 5 minuti (la scrittura costa 1.25x la base) oppure 1 ora (la scrittura costa 2x la base). Letture dalla cache: 0.30 $/M su Claude 3.5 Sonnet contro 3.00 $/M a freddo, cioè 10x meno (docs.anthropic.com, al 2026-04). Le tariffe cambiano per modello (Opus/Haiku sono pubblicate a parte); verifica sempre sulla pagina dei prezzi in vigore.

**OpenAI**: caching automatico per i prompt da ≥1024 token (platform.openai.com, 2026-04). Nessun flag esplicito. L'input in cache costa circa 10x meno di quello fresco sui listini attuali di gpt-4o/gpt-5. Né la documentazione né le note di rilascio pubblicano una baseline ufficiale del tasso di hit; le segnalazioni della community si concentrano attorno al 30–60% con una progettazione accurata del prompt. Monitora `usage.cached_tokens` per misurare il tuo.

**Google (Gemini)**: context caching tramite API esplicita; con un contesto da 1M di token il caching conviene ancora di più.

**Self-hosted (vLLM, SGLang)**: la Phase 17 · 06 tratta RadixAttention: lo stesso pattern, sul tuo calcolo.

### L1 — semantic caching a livello di app

Prima ancora di chiamare l'LLM, calcola l'hash del prompt, ottieni l'embedding e cerca una richiesta in cache simile (similarità coseno oltre una soglia, tipicamente 0.95+). In caso di hit, restituisci la risposta in cache. In caso di miss, chiama l'LLM e salva il risultato.

Open source: Redis Vector Similarity, GPTCache, Qdrant. Commerciali: Portkey Cache, Helicone Cache.

Le dichiarazioni di accuratezza dei vendor si riferiscono a quanto spesso la risposta in cache restituita era semanticamente appropriata, non a quanto spesso ottieni un hit. Tassi di hit in produzione:

- Chat aperta: 10-15%.
- FAQ / assistenza strutturate: 40-70%.
- Domande sul codice: 20-30% (le piccole varianti uccidono gli hit).
- Agent vocali con prompt ripetuti: 50-80% (la normalizzazione vocale produce un insieme fisso).

### L'anti-pattern della parallelizzazione

Il tuo agent esegue 10 chiamate a strumenti in parallelo. Tutte e 10 hanno lo stesso prompt di sistema da 4K token. Le scritture in cache di Anthropic sono per richiesta; la prima scrittura in cache si completa circa 300 ms dopo che il provider ha visto il prompt. Le richieste da 2 a 10 arrivano nella stessa finestra di millisecondi e ognuna vede un cache miss. Paghi 10 sovrapprezzi di scrittura e 0 sconti di lettura.

Rimedio: raggruppa partendo da una sola richiesta: invia prima la richiesta 1 da sola, poi lancia dalla 2 alla 10 quando la cache della 1 è popolata. Aggiunge 300 ms alla prima chiamata a uno strumento; evita il rincaro della bolletta di 5-10x.

### L'anti-pattern del contenuto dinamico

Il tuo prompt di sistema è fatto così:

```
You are a helpful assistant. The current time is 14:32:17.
User ID: abc123. Today is Tuesday...
```

Ogni richiesta è unica. Ogni richiesta scrive. Zero hit.

Rimedio: sposta tutto ciò che è davvero statico nel prefisso memorizzabile; aggiungi il contenuto dinamico dopo il confine della cache:

```
[cacheable]
You are a helpful assistant. [rules, examples, instructions]
[/cacheable]
[dynamic, not cached]
Current time: 14:32:17. User: abc123.
```

ProjectDiscovery è passata così dal 7% al 74% di tasso di hit e ha pubblicato l'anatomia del caso.

### Combina batch e cache per i carichi notturni

Le API batch (Phase 17 · 15) danno il 50% di sconto con 24 ore di tempo di consegna. L'input in cache, sopra a questo, porta a circa 10x ulteriori. I carichi notturni di classificazione, etichettatura e generazione di report possono scendere a circa il 10% del costo sincrono senza cache combinando le due cose.

### Numeri da ricordare

I prezzi sono rilevati nel 2026-04 dalla documentazione dei vendor collegata e cambiano ogni pochi mesi: ricontrollali prima di farci affidamento.

- Lettura in cache Anthropic: 0.30 $/M su Claude 3.5 Sonnet, circa 10x meno dell'input fresco (docs.anthropic.com).
- Sovrapprezzo di scrittura in cache Anthropic: 1.25x (TTL 5 minuti) o 2x (TTL 1 ora).
- Auto-cache di OpenAI: si applica ai prompt da ≥1024 token; l'input in cache costa circa il 10% di quello fresco sui listini attuali (platform.openai.com).
- Tasso di hit della semantic cache (riportato dalla community): ~10% in chat aperta; fino a ~70% nelle FAQ strutturate; 50-80% per gli agent vocali su un insieme fisso di prompt. Non è una baseline documentata dai vendor.
- ProjectDiscovery: tasso di hit dal 7% al 74% spostando il dinamico fuori dal prefisso (blog del progetto, 2025-11).
- Anti-pattern della parallelizzazione: segnalazioni tipiche di rincari della bolletta di 5–10x quando N richieste parallele mancano la prima scrittura in cache.

```figure
semantic-cache-hit
```

## Usalo

`code/main.py` simula il caching L1 + L2 su carichi misti. Riporta tassi di hit e bolletta, e mostra la penalità della parallelizzazione.

## Mettilo in produzione

Questa lezione produce `outputs/skill-cache-auditor.md`. Dati il template del prompt e il traffico, verifica la memorizzabilità in cache e consiglia come ristrutturare.

## Esercizi

1. Esegui `code/main.py`. Attiva e disattiva il flag di parallelizzazione. Di quanto cambia la bolletta?
2. Il tuo prompt di sistema contiene una data. Spostala fuori. Mostra il calcolo del tasso di hit prima e dopo.
3. Calcola il punto di pareggio tra il TTL di 1 ora (scrittura 2x) e il TTL di 5 minuti (scrittura 1.25x) in base alla frequenza di arrivo delle tue richieste.
4. La semantic cache con soglia 0.95 ha un hit del 20%. Con 0.85 arriva al 50% ma compaiono risposte in cache sbagliate. Scegli la soglia giusta e motivala.
5. Raggruppi 10 sotto-query parallele per ogni domanda dell'utente. Riscrivile in modo favorevole alla cache senza aggiungere latenza end-to-end.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Prompt cache L2 | "Prefix cache" | Il provider conserva la KV per il prefisso ripetuto |
| `cache_control` | "Marcatore di cache di Anthropic" | Attributo esplicito che marca i blocchi memorizzabili in cache |
| Sovrapprezzo di scrittura in cache | "Tassa di scrittura" | Costo extra del primo passaggio da miss a cache (1.25x o 2x) |
| Semantic cache L1 | "Cache degli embedding" | Hash ed embedding a livello di app prima di chiamare l'LLM |
| GPTCache | "Libreria di caching per LLM" | Diffusa libreria OSS di cache L1 |
| Tasso di hit della cache | "Hit / totale" | Frazione di richieste servite dalla cache |
| Anti-pattern della parallelizzazione | "La trappola delle N scritture" | N richieste parallele mancano la cache N volte |
| Trappola del contenuto dinamico | "La trappola dell'ora nel prompt" | Byte dinamici nel prefisso uccidono il tasso di hit |
| RadixAttention | "Cache intra-replica" | Implementazione di prefix cache di SGLang |

## Letture consigliate

- [Anthropic Prompt Caching](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching) — semantica ufficiale di `cache_control` e dei TTL.
- [OpenAI Prompt Caching](https://platform.openai.com/docs/guides/prompt-caching) — comportamento del caching automatico e requisiti.
- [TianPan — Semantic Caching for LLMs Production](https://tianpan.co/blog/2026-04-10-semantic-caching-llm-production)
- [ProjectDiscovery — Cut LLM Costs 59% With Prompt Caching](https://projectdiscovery.io/blog/how-we-cut-llm-cost-with-prompt-caching)
- [DigitalOcean / Anthropic — Prompt Caching](https://www.digitalocean.com/blog/prompt-caching-with-digital-ocean)
