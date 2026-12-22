# Serving LLM multi-regione e località della KV cache

> Il load balancing round-robin è attivamente dannoso per l'inferenza LLM con cache. Una richiesta che non atterra sul nodo che detiene il suo prefisso paga il costo pieno del prefill: circa 800 ms al P50 su un prompt lungo contro ~80 ms con un cache hit. Nel 2026 il pattern di produzione è un router cache-aware (vLLM Router in Rust, router llm-d) che consuma gli eventi della KV cache e instrada in base alla corrispondenza dell'hash del prefisso. Ricerche recenti (GORGO) rendono la latenza di rete tra regioni un termine esplicito dell'obiettivo di routing. Le offerte commerciali di "cross-region inference" (cross-region inference di Bedrock, multi-cluster gateway di GKE) trattano l'inferenza come opaca: gestiscono la disponibilità, non il TTFT. JPMorgan e Mayo Clinic hanno eseguito il failover di us-east-1 a novembre 2024 in ~22 minuti. La realtà del DR: il 32% dei fallimenti DR degli LLM dipende dal fatto che i team hanno fatto il backup dei pesi ma si sono dimenticati dei file del tokenizer o delle configurazioni di quantizzazione.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy prefix-cache-aware router simulator)
**Prerequisites:** Phase 17 · 04 (vLLM Serving), Phase 17 · 06 (SGLang RadixAttention)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Spiega perché il load balancing round-robin rompe l'inferenza con cache e quantifica la penalità sul TTFT.
- Disegna lo schema di un router cache-aware: input (eventi della KV cache), algoritmo (corrispondenza dell'hash del prefisso), spareggio (utilizzo della GPU).
- Nomina la causa del 32% di fallimenti DR per gli LLM (file del tokenizer / configurazioni di quantizzazione mancanti) e formula una checklist DR di tre file.
- Distingui le offerte commerciali cross-region (Bedrock CRI, GKE Multi-Cluster Gateway) dal routing KV-aware.

## Il problema

Il tuo servizio gira in us-east-1, us-west-2 ed eu-west-1. Metti davanti un ALB con round-robin. Il tasso di cache hit sui prefissi in produzione scende all'8%. Il TTFT P50 triplica. I log di vLLM mostrano che ogni richiesta paga il costo pieno del prefill.

Il round-robin è ottimale per i servizi stateless. L'inferenza LLM è stateful per costruzione: la KV cache codifica tutto ciò che il modello ha visto. Instradare alla cieca significa instradare nella cache sbagliata.

Separatamente, il tuo team ha un piano di DR. Fai il backup dei pesi del modello su S3 cross-region. Arriva un'interruzione regionale; tenti il failover; la replica rifiuta di partire. Ti sei dimenticato che tokenizer.json, la configurazione di quantizzazione e la configurazione dello scaling RoPE stavano in un bucket separato che non hai sincronizzato.

Il serving LLM multi-regione è un problema di cache, un problema di routing e un problema di igiene del DR, non un problema di load balancer.

## Il concetto

### Routing cache-aware

Arriva una richiesta con un prompt. Il router calcola l'hash del prefisso (ad esempio i primi 512 token); chiede a ciascuna replica "hai in cache questo prefisso?". Le repliche pubblicano gli eventi della KV cache su un canale pub/sub quando allocano ed espellono blocchi. Il router sceglie la replica che corrisponde, e ripiega sullo spareggio basato sull'utilizzo della GPU se nessuna corrisponde.

**vLLM Router** (Rust, production-stack 2026): si sottoscrive agli eventi `kv.cache.block_added`, mantiene un indice hash del prefisso → replica, instrada con una ricerca $O(1)$. Ripiega sulla coda meno profonda quando non c'è corrispondenza.

**Router llm-d**: stesso pattern, nativo Kubernetes. Pubblica gli eventi tramite l'API ControlPlane.

**SGLang RadixAttention** (Phase 17 · 06) è l'equivalente all'interno di una replica. Il routing tra repliche sta rigorosamente a monte.

### Numeri

TTFT P50 su un prompt da 2K token, Llama 3.3 70B FP8, H100:
- Cache hit (stessa replica, prefisso residente): ~80 ms.
- Cache miss (prefill a freddo): ~800 ms.

Un divario di 10x. Se il tuo router ottiene il 60-80% di hit sulla cache dei prefissi tra le repliche, approssimi le prestazioni di una singola replica con la capacità di N repliche. Se ne ottiene il 10%, approssimi lo scaling ingenuo.

### Il cross-region ha un nuovo vincolo: la latenza di rete

RTT tra regioni:
- us-east-1 ↔ us-west-2: ~65 ms.
- us-east-1 ↔ eu-west-1: ~75 ms.
- us-east-1 ↔ ap-southeast-1: ~220 ms.

Se il routing porta una richiesta da us-east-1 a un prefisso caldo in ap-southeast-1, il prefill risparmiato (da 800 a 80 ms, cioè 720 ms) si riduce a circa 500 ms una volta pagati i ~220 ms di RTT, e il margine svanisce se la regione remota mette in coda la richiesta o ha già espulso il prefisso. GORGO (ricerca 2026) lo rende esplicito: minimizza `prefill_time + network_latency` congiuntamente, non il solo prefill. Spesso la risposta è tenere il routing regionale, tranne che sui prefissi enormi da diversi MB dove il prefill domina.

### La "cross-region inference" commerciale qui non aiuta

La cross-region inference di AWS Bedrock instrada automaticamente le richieste verso altre regioni durante la pressione sulla capacità. Ottimizza la disponibilità, non il TTFT, e tratta l'inferenza come opaca. GKE Multi-Cluster Gateway è uguale: failover a livello di servizio, nessuna consapevolezza della KV cache.

Serve comunque un router cache-aware a livello applicativo anche usando questi servizi. Loro gestiscono il caso "us-east-1 è in fiamme". Il routing cache-aware gestisce il caso del TTFT.

### Igiene del DR: il problema del 32% di file mancanti

Statistica del 2026 molto citata: il 32% dei fallimenti DR degli LLM avviene perché i team hanno fatto il backup dei pesi ma si sono dimenticati di:

- `tokenizer.json` o `tokenizer.model`
- Configurazioni di quantizzazione (`quantize_config.json`, scale AWQ, zero-point GPTQ)
- Configurazioni specifiche del modello (scaling RoPE, maschere di attenzione, chat template)
- Configurazione del motore (`vllm_config.yaml`, default di campionamento, manifest degli adapter LoRA)

La soluzione è un manifest DR minimo di tre file:

1. Tutti i file sotto il repo HF del modello (pesi + configurazioni + tokenizer).
2. Configurazione di serving specifica del motore.
3. Manifest di deployment (YAML K8s, Dockerfile, lock delle dipendenze).

In più: fai un drill di DR ogni trimestre. Il drill di JPMorgan su us-east-1 ha raggiunto 22 minuti di recupero a novembre 2024 solo perché il playbook era stato provato.

### La residenza dei dati è ortogonale

I dati sanitari (PHI) dei clienti UE non possono lasciare l'UE. Se il tuo router cache-aware manda una richiesta partita da Parigi a us-east-1 per una corrispondenza di prefisso, hai violato il GDPR a prescindere dal guadagno di TTFT. Partiziona i router per confine di residenza prima di ottimizzare per la cache.

### Numeri da ricordare

- Divario di TTFT tra cache hit e miss: ~10x (80 ms contro 800 ms su un prompt da 2K).
- RTT inter-regione US-UE: ~75 ms.
- Fallimento DR: il 32% dimentica le configurazioni di tokenizer/quantizzazione.
- Failover di JPMorgan su us-east-1 a novembre 2024: 22 minuti (SLA di 30 minuti).

```figure
cache-aware-router
```

## Usalo

`code/main.py` simula tre strategie di routing (round-robin, cache-aware regionale, cache-aware globale) su un carico multi-regione. Riporta il tasso di cache hit, il TTFT P50/P99 e il costo del traffico cross-region.

## Mettilo in produzione

Questa lezione produce `outputs/skill-multi-region-router.md`. Date regioni, vincoli di residenza e SLA, progetta un piano di routing.

## Esercizi

1. Esegui `code/main.py`. A quale lunghezza del prompt il routing cross-region batte il routing solo locale, dato un RTT di 75 ms?
2. Il tuo tasso di cache hit scende dal 70% al 12%. Diagnostica tre possibili cause e gli osservabili che confermerebbero ciascuna.
3. Progetta un manifest DR per un modello 70B quantizzato AWQ servito in vLLM con 5 adapter LoRA. Elenca ogni file e configurazione.
4. Argomenta se la cross-region inference di Bedrock sia "sufficiente" per una fintech con SLO di TTFT stringenti. Cita comportamenti specifici.
5. Una richiesta partita da Parigi corrisponde a un prefisso in us-east-1. La instradi? Scrivi la policy.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Cache-aware routing | "LB intelligente" | Instrada in base alla corrispondenza dell'hash del prefisso verso la replica che detiene la KV cache |
| KV-cache events | "Pub-sub della cache" | Le repliche pubblicano aggiunta/espulsione dei blocchi; il router li indicizza |
| Prefix hash | "Chiave di cache" | Hash dei primi N token usato come chiave di ricerca dal router |
| GORGO | "Ricerca sul routing cross-region" | arXiv 2602.11688; la latenza di rete come termine esplicito |
| Cross-region inference | "Bedrock CRI" | Prodotto AWS; failover per disponibilità, nessuna consapevolezza del TTFT |
| DR manifest | "L'elenco del backup" | Ogni file necessario per il ripristino, non solo i pesi |
| Data residency | "Confine GDPR" | Vincolo legale su quale regione può vedere i dati degli utenti |
| RTT | "Tempo di andata e ritorno" | Latenza di rete; 75 ms US-UE, 220 ms US-APAC |
| LLM-aware LB | "LB per cache hit" | Router cache-aware come categoria di prodotto |

## Letture consigliate

- [BentoML — Multi-cloud and cross-region inference](https://bentoml.com/llm/infrastructure-and-operations/multi-cloud-and-cross-region-inference)
- [arXiv — GORGO (2602.11688)](https://arxiv.org/html/2602.11688v1) — riuso della KV cache tra regioni con un termine di latenza di rete.
- [TianPan — Multi-Region LLM Serving Cache Locality](https://tianpan.co/blog/2026-04-17-multi-region-llm-serving-data-residency-routing)
- [AWS Bedrock Cross-Region Inference](https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html) — documentazione sul failover per disponibilità.
- [vLLM Production Stack Router](https://github.com/vllm-project/production-stack) — sorgente del router cache-aware.
