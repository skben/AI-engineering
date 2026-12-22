# Stack di serving in produzione — KV offloading e routing consapevole della cache

> Uno stack di serving in produzione collega router, engine e osservabilità in un unico deployment Kubernetes, e tratta la KV cache come una risorsa che può lasciare la GPU. Il KV offloading estrae la KV cache dalla memoria GPU e la riutilizza tra query ed engine (DRAM della CPU, poi disco/Ceph). Il production-stack di vLLM è il deployment di riferimento; LMCache è il livello di offloading. Il KV Offloading Connector di vLLM 0.11.0 (gennaio 2026) lo rende asincrono e collegabile tramite la Connector API (v0.9.0+). Il percorso di offload di solito è nascosto al percorso della richiesta, anche se cache miss e promozioni possono aggiungere latenza end-to-end. LMCache è utile anche senza prefissi condivisi: quando una GPU esaurisce gli slot KV, le richieste prelazionate possono essere ripristinate dalla CPU invece di ricalcolare il prefill. Benchmark pubblicati su 16x H100 (80GB HBM) distribuite su 4 a3-highgpu-4g: quando la KV cache supera l'HBM, sia l'offload nativo su CPU sia LMCache migliorano sostanzialmente il throughput; con un footprint KV ridotto, tutte le configurazioni eguagliano la baseline con un piccolo overhead.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy KV-spill simulator)
**Prerequisites:** Phase 17 · 04 (Serving Engine Internals), Phase 17 · 06 (SGLang/RadixAttention)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Disegnare i livelli del production-stack di vLLM: router, engine, KV offload, osservabilità.
- Spiegare la KV Offloading Connector API (v0.9.0+) e come il percorso asincrono della 0.11.0 nasconde la latenza di offload.
- Quantificare quando la DRAM della CPU con LMCache aiuta (KV > HBM) e quando aggiunge solo overhead (KV abbastanza piccola da stare nell'HBM).
- Scegliere tra l'offload nativo su CPU di vLLM e il connector LMCache in base ai vincoli di deployment.

## Il problema

Il tuo serving vLLM mostra le GPU al 100% di HBM, con eventi di preemption ogni volta che la concorrenza sale. Le richieste vengono espulse, rimesse in coda, e rifai il prefill dello stesso prompt da 2K token quattro volte in un minuto. Il calcolo GPU è speso in prefill ridondanti; il goodput è ben sotto il throughput grezzo.

Aggiungere GPU costa in modo lineare. Aggiungere HBM non è possibile. Ma la DRAM della CPU costa poco: un socket ha 512 GB+ con una latenza di ordini di grandezza peggiore dell'HBM, ma adatta a una KV cache "temporaneamente calda".

LMCache estrae la KV cache nella DRAM della CPU, così le richieste prelazionate si riprendono in fretta, e i prefissi ripetuti tra engine condividono la cache senza che ciascun engine rifaccia il prefill.

## Il concetto

### Il production-stack di vLLM

`github.com/vllm-project/production-stack` è il deployment Kubernetes di riferimento:

- **Router** — consapevole della cache (Phase 17 · 11). Consuma eventi KV.
- **Engine** — worker vLLM. Uno per GPU o per gruppo TP/PP.
- **KV cache offload** — deployment LMCache o connector nativo.
- **Osservabilità** — scraping Prometheus, dashboard Grafana, trace OTel.
- **Control plane** — service discovery, configurazione, aggiornamenti progressivi.

Distribuito come Helm chart + operator.

### La KV Offloading Connector API (v0.9.0+)

vLLM 0.9.0 ha introdotto una Connector API per backend di KV cache collegabili. Il tuo engine scarica i blocchi sul connector; il connector li memorizza (RAM, disco, object storage, LMCache). Quando una richiesta ha bisogno di un blocco, il connector lo ricarica.

vLLM 0.11.0 (gennaio 2026) aggiunge un percorso di offload asincrono: l'offload può avvenire in background, così nel caso comune l'engine non resta bloccato. Latenza end-to-end e throughput dipendono ancora dalla forma del carico, dal hit rate della KV cache e dalla pressione del sistema; le note di vLLM stesso segnalano che l'offload con kernel custom può ridurre il throughput quando il hit rate è basso e che lo scheduling asincrono ha problemi noti di interazione con lo speculative decoding.

### Offload nativo su CPU vs LMCache

**Offload nativo su CPU di vLLM**: locale all'engine. Memorizza i blocchi KV nella RAM dell'host. Rapido da implementare, nessun salto di rete. Non attraversa gli engine.

**Connector LMCache**: su scala di cluster. Memorizza i blocchi in un server LMCache condiviso (DRAM della CPU + livello Ceph/S3). I blocchi sono accessibili a qualsiasi engine. Esistono benchmark pubblicati su 16x H100.

Scegli il nativo quando un singolo engine ha pressione sull'HBM. Scegli LMCache quando più engine condividono prefissi (RAG con system prompt comuni, multi-tenant con template condivisi).

### Comportamento nei benchmark

Il test con 16x H100 (80 GB HBM) distribuite su 4 a3-highgpu-4g:

- Footprint KV basso (prompt brevi, bassa concorrenza): tutte le configurazioni eguagliano la baseline, LMCache aggiunge ~3-5% di overhead.
- Footprint moderato: LMCache comincia ad aiutare sul riuso dei prefissi tra engine.
- KV oltre l'HBM: sia l'offload nativo su CPU sia LMCache migliorano sostanzialmente il throughput; LMCache ottiene un guadagno maggiore grazie alla condivisione tra engine.

### Quando LMCache è decisivo

- Serving multi-tenant in cui i system prompt sono condivisi tra tenant.
- RAG in cui i chunk di documento si ripetono tra le query.
- Varianti fine-tuned (LoRA) sullo stesso modello base, dove il riuso della KV del modello base taglia il lavoro ridondante.
- Carichi con molta preemption: ripristinare dalla CPU costa meno che rifare il prefill.

### Quando NON abilitarlo

- Pressione sull'HBM ridotta: paghi overhead senza beneficio.
- Contesti brevi (<1K token): il tempo di trasferimento > il re-prefill.
- Carico single-tenant con un solo prompt: non c'è riuso da catturare.

### Integrazione con il serving disaggregato

Il serving disaggregato della Phase 17 · 17 + LMCache si compongono: i trasferimenti KV dal pool di prefill al pool di decode finiscono in LMCache se non usati; le query successive li prelevano da LMCache. Il router consapevole della cache della Phase 17 · 11 può instradare verso l'engine la cui cache locale O condivisa via LMCache combacia.

### Numeri da ricordare

- vLLM 0.9.0: rilasciata la Connector API.
- vLLM 0.11.0 (gen 2026): percorso di offload asincrono; l'impatto sulla latenza end-to-end dipende dal carico, dal hit rate della KV e dalla pressione del sistema (non è una garanzia assoluta).
- Benchmark 16x H100: LMCache aiuta quando il footprint KV supera l'HBM.
- Pressione ridotta sull'HBM: 3-5% di overhead senza beneficio.

```figure
zero-sharding
```

## Usalo

`code/main.py` simula un carico con molta preemption con e senza LMCache. Riporta i re-prefill evitati, il guadagno di throughput e l'utilizzo di HBM di pareggio.

## Mettilo in produzione

Questa lezione produce `outputs/skill-vllm-stack-decider.md`. Dati la forma del carico e il deployment vLLM, decide tra nativo, LMCache o nessuno dei due.

## Esercizi

1. Esegui `code/main.py`. A quale utilizzo di HBM LMCache comincia a convenire?
2. Un tenant condivide un system prompt da 6K token su 200 query/ora. Calcola il risparmio atteso di LMCache per tenant.
3. Il server LMCache è un single point of failure. Progetta la strategia HA (repliche, fallback al nativo).
4. LMCache salva su Ceph su disco rotante. Per una KV da 4K token su 70B FP8 (500 MB), qual è il tempo di lettura rispetto al re-prefill?
5. Discuti se il percorso asincrono di vLLM 0.11.0 sia "gratuito": dove si nasconde l'overhead?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Production-stack | "the reference deployment" | Helm chart + operator Kubernetes di vLLM |
| Connector API | "KV backend interface" | Interfaccia collegabile per KV store di vLLM 0.9.0+ |
| Native CPU offload | "engine-local spill" | Memorizza la KV nella RAM host dello stesso engine |
| LMCache | "cluster KV cache" | Server di KV cache tra engine su DRAM della CPU + disco |
| 0.11.0 async | "non-blocking offload" | Offload nascosto dietro lo stream dell'engine |
| Preemption | "evict to make room" | Rimescolamento della KV cache quando l'HBM è piena |
| Prefix reuse | "same system prompt" | Più query condividono l'inizio; cache hit |
| Ceph tier | "disk tier" | Storage durevole sotto la DRAM nella gerarchia della cache |

## Letture consigliate

- [vLLM Blog — KV Offloading Connector (Jan 2026)](https://blog.vllm.ai/2026/01/08/kv-offloading-connector.html)
- [vLLM Production Stack GitHub](https://github.com/vllm-project/production-stack) — Helm chart + operator.
- [LMCache for Enterprise-Scale LLM Inference (arXiv:2510.09665)](https://arxiv.org/html/2510.09665v2)
- [LMCache GitHub](https://github.com/LMCache/LMCache) — implementazione del connector.
- [vLLM 0.11.0 release notes](https://github.com/vllm-project/vllm/releases) — dettagli sul percorso asincrono.
