# Prefill/decode disaggregati — NVIDIA Dynamo e llm-d

> Il prefill è compute-bound; il decode è memory-bound. Eseguirli entrambi sulla stessa GPU spreca una delle due risorse. La disaggregazione li separa in pool distinti e trasferisce la KV cache dall'uno all'altro tramite NIXL (RDMA/InfiniBand, o TCP come ripiego). NVIDIA Dynamo (annunciato al GTC 2025, 1.0 GA) sta sopra vLLM/SGLang/TRT-LLM: il suo Planner Profiler + SLA Planner adattano in automatico i rapporti prefill:decode per rispettare gli SLO. NVIDIA pubblica guadagni di throughput di questo ordine: developer.nvidia.com (2025-06) mostra un miglioramento di ~6x per DeepSeek-R1 MoE su GB200 NVL72 + Dynamo nel regime di latenza media, e la pagina di prodotto di Dynamo (developer.nvidia.com, senza data) dichiara fino a 50x di throughput MoE su GB300 NVL72 + Dynamo rispetto a Hopper. Il dato "30x" è un aggregato della community sui report full-stack Blackwell + Dynamo + DeepSeek-R1; non abbiamo trovato una singola fonte primaria che dica esattamente 30x, quindi consideralo un'indicazione di direzione. llm-d (Red Hat + AWS) è nativo Kubernetes: prefill / decode / router come Service indipendenti con HPA per ruolo. llm-d 0.5 aggiunge offloading gerarchico della KV, routing LoRA consapevole della cache, rete UCCL, scale-to-zero. Aspetti economici: un riepilogo interno di più dichiarazioni di clienti suggerisce risparmi del 30–40% su una spesa di inferenza da $2M (cioè $600-800K/anno) passando dal serving colocato a quello disaggregato con Dynamo a SLA costante; la cifra specifica $2M→$600-800K è un composito interno, non un singolo caso di studio pubblicato: usala come ancora per l'ordine di grandezza, non come citazione di riferimento. I prompt brevi (<512 token, output breve) non giustificano il costo del trasferimento.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy disaggregated-vs-colocated simulator)
**Prerequisites:** Phase 17 · 04 (Serving Engine Internals), Phase 17 · 08 (Inference Metrics)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Spiegare perché prefill e decode hanno allocazioni GPU ottimali diverse e quantificare lo spreco con la colocazione.
- Disegnare l'architettura disaggregata: pool di prefill, pool di decode, trasferimento della KV via NIXL, router.
- Indicare la condizione in cui la disaggregazione NON conviene (prompt brevi, output brevi).
- Distinguere NVIDIA Dynamo (sopra lo stack) da llm-d (nativo Kubernetes) e abbinare ciascuno a un contesto operativo.

## Il problema

Esegui Llama 3.3 70B su 8 H100. Con un carico misto (prompt lunghi + output brevi) le GPU restano inattive durante il decode, perché la maggior parte del calcolo è stata spesa nel prefill. Con un carico diverso (prompt brevi + output lunghi) accade l'opposto. Prefill + decode colocati significano sovradimensionare entrambi.

Impatto sul budget: il 20-40% del tempo GPU viene sprecato sulla risorsa sbagliata. Stai comprando calcolo H100 per eseguire un decode memory-bound, oppure banda HBM H100 per eseguire un prefill compute-bound. Entrambi sono sprechi costosi.

La disaggregazione separa prefill e decode in pool distinti, dimensionati sul collo di bottiglia di ciascuno. La KV cache viene trasferita dal pool di prefill al pool di decode tramite un'interconnessione ad alta banda.

## Il concetto

### Perché i colli di bottiglia sono diversi

**Prefill** — esegue il transformer sull'intero prompt di input in un solo forward. Dominano le moltiplicazioni di matrici; è compute-bound. H100 FP8 offre ~2000 TFLOPS di throughput utile. L'efficienza del batch è buona: un forward elabora molti token.

**Decode** — genera un token alla volta, leggendo tutti i pesi a ogni iterazione. È limitato dalla banda di memoria. HBM3 offre ~3 TB/s. L'efficienza del batch è buona solo con alta concorrenza: la lettura dei pesi si ammortizza sul batch.

Se li colochi, compri GPU ottimizzate per entrambi. H100 è buona in entrambi ma costa uguale in ogni caso. Su larga scala vuoi un pool di prefill su H100 / orientato al calcolo, e un pool di decode su H200 / orientato alla memoria, oppure con quantizzazione aggressiva.

### L'architettura

```
            ┌──────────────┐
  Request → │    Router    │ ───────────────────────┐
            └──────┬───────┘                        │
                   │                                │
                   ▼ (prompt only)                  │
            ┌──────────────┐    KV cache    ┌───────▼──────┐
            │ Prefill pool │ ─── NIXL ────► │ Decode pool  │
            │  (compute)   │                │  (memory)    │
            └──────────────┘                └──────┬───────┘
                                                   │ tokens
                                                   ▼
                                                 Client
```

NIXL è il trasporto inter-nodo di NVIDIA. Usa RDMA/InfiniBand quando disponibile, altrimenti ripiega su TCP. La latenza di trasferimento è reale: tipicamente 20-80 ms per la KV cache di un prompt da 4K token su 70B FP8. Ecco perché i prompt brevi non giustificano la disaggregazione: la tassa di trasferimento supera il risparmio.

### Dynamo vs llm-d

**NVIDIA Dynamo** (annunciato al GTC 2025, 1.0 GA):
- Sta sopra vLLM, SGLang, TRT-LLM come orchestratore.
- Il Planner Profiler misura il carico, lo SLA Planner configura in automatico i rapporti prefill:decode.
- Core in Rust, estensibilità in Python.
- Guadagni di throughput: NVIDIA riporta 6x per DeepSeek-R1 MoE su GB200 NVL72 + Dynamo nel regime di latenza media (developer.nvidia.com, 2025-06); i report della community di "fino a 30x" su stack completi Blackwell + Dynamo + DeepSeek-R1 non hanno una singola fonte primaria e vanno considerati indicativi.
- GB300 NVL72 + Dynamo: fino a 50x di throughput MoE rispetto a Hopper secondo la pagina di prodotto di Dynamo (developer.nvidia.com, senza data).

**llm-d** (Red Hat + AWS, nativo Kubernetes):
- Prefill / decode / router come Service Kubernetes indipendenti.
- HPA per ruolo con segnali di profondità della coda (prefill) / utilizzo della KV (decode).
- `topologyConstraint packDomain: rack` raggruppa le clique prefill+decode sullo stesso rack per un trasferimento KV ad alta banda.
- llm-d 0.5 (2026): offloading gerarchico della KV, routing LoRA consapevole della cache, rete UCCL, scale-to-zero.

Usa Dynamo se vuoi un orchestratore gestito che sta sopra lo stack. Usa llm-d se vuoi primitive native Kubernetes e hai scelto l'ecosistema CNCF.

### Aspetti economici

Composito interno (non un singolo caso di studio pubblicato: ancora per l'ordine di grandezza):

- $2M/anno di spesa di inferenza con serving colocato.
- Passaggio alla disaggregazione con Dynamo.
- Stesso volume di richieste, stesso SLA di latenza P99.
- Risparmi riportati: $600K–$800K/anno (riduzione del 30–40%).
- Nessun hardware nuovo.

Sintetizziamo questa cifra da più dichiarazioni di clienti anziché da un singolo caso di studio citabile; il dato pubblicato più vicino è il TTFT 2x più veloce / throughput più alto del 61% di Baseten con il routing KV di Dynamo (baseten.co, 2025-10), e la proiezione di VAST + CoreWeave di un 60–130% di token/$ in più con un hit rate della KV del 40–60% (vastdata.com, 2025-12). I risparmi vengono dal dimensionamento corretto di ciascun pool; i carichi dominati dal prefill (RAG con prefissi da 8K+) ne beneficiano più di quelli bilanciati.

### Quando NON disaggregare

- Prompt < 512 token e output < 200 token: la tassa di trasferimento supera il guadagno.
- Cluster piccolo (< 4 GPU): non c'è abbastanza diversità tra i pool.
- Il team non sa gestire due pool GPU con scaling per ruolo: Dynamo aiuta, ma non in modo banale.
- Nessuna fabric RDMA: la tassa di trasferimento TCP è più pesante.

### Il router si integra con la Phase 17 · 11

I router disaggregati sono consapevoli della KV cache (Phase 17 · 11). Una richiesta arriva sul pool di decode che contiene il suo prefisso; se non c'è corrispondenza, passa da prefill → decode. Hit rate e disaggregazione si compongono: il router consapevole della cache determina se serve davvero un nuovo prefill.

### MoE su Blackwell è dove stanno i numeri veri

GB300 NVL72 + Dynamo mostra 50x di throughput MoE rispetto alle baseline Hopper. Il routing degli expert MoE è pesante in calcolo nel prefill ma pesante in memoria nel decode (cache degli expert), quindi la disaggregazione è un doppio vantaggio. Il serving dei modelli frontier nel 2026 è dominato da MoE (DeepSeek-V3, future varianti di GPT-5).

### Numeri da ricordare

I numeri dei benchmark cambiano: NVIDIA e lo stack di inferenza pubblicano risultati aggiornati ogni trimestre. Ricontrolla prima di citarli.

- DeepSeek-R1 su GB200 NVL72 + Dynamo: ~6x di throughput rispetto alla baseline nel regime di latenza media (developer.nvidia.com, 2025-06); le affermazioni della community di "fino a 30x" su stack completi Blackwell + Dynamo sono aggregati indicativi senza una singola fonte primaria.
- GB300 NVL72 + Dynamo: fino a 50x di throughput MoE rispetto a Hopper (developer.nvidia.com, senza data).
- Ancora sui risparmi (composito interno, non un singolo caso di studio): $600-800K/anno su una spesa annua di $2M a SLA costante.
- Soglia di disaggregazione: prompt >512 token + output >200 token.
- Trasferimento KV via NIXL: 20-80 ms per la KV di un prompt da 4K su 70B FP8.

```figure
prefill-decode-split
```

## Usalo

`code/main.py` simula il serving colocato vs quello disaggregato. Riporta throughput, costo per richiesta e il punto di incrocio sulla lunghezza del prompt.

## Mettilo in produzione

Questa lezione produce `outputs/skill-disaggregation-decider.md`. Dati carico di lavoro e cluster, decide se disaggregare.

## Esercizi

1. Esegui `code/main.py`. A quale lunghezza di prompt la disaggregazione batte la colocazione?
2. Progetta il pool di prefill e il pool di decode per un servizio RAG con lunghezza di prefisso P99 di 8K e output di 300.
3. Dynamo vs llm-d: scegline uno per un'azienda solo Kubernetes senza preferenze sul runtime Python.
4. Calcola il costo del trasferimento KV: un prefill da 4K su 70B FP8 = ~500 MB di KV. Con RDMA a 100 GB/s, il trasferimento = 5 ms. Con TCP a 10 GB/s = 50 ms. Quale conta per il tuo SLA?
5. Il routing degli expert MoE cambia i pattern di accesso alla KV. Come si comporta la disaggregazione con un MoE che attiva expert diversi per ogni token?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Disaggregated serving | "split prefill/decode" | Pool GPU separati per ciascuna fase |
| NIXL | "NVIDIA transport" | Trasferimento KV inter-nodo di Dynamo (RDMA/TCP) |
| NVIDIA Dynamo | "the orchestrator" | Coordinatore sopra lo stack per vLLM/SGLang/TRT-LLM |
| llm-d | "Kubernetes native" | Stack disaggregato K8s di Red Hat + AWS |
| Planner Profiler | "Dynamo auto-config" | Misura il carico, configura i rapporti tra i pool |
| SLA Planner | "Dynamo policy" | Adatta in automatico prefill:decode per rispettare gli SLO |
| `packDomain: rack` | "llm-d topology" | Raggruppa prefill+decode sullo stesso rack per una KV veloce |
| UCCL | "unified collective" | Livello di rete di llm-d 0.5 per lo scale-to-zero |
| MoE expert routing | "expert per token" | Pattern di DeepSeek-V3; la disaggregazione aiuta |

## Letture consigliate

- [NVIDIA — Introducing Dynamo](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/)
- [NVIDIA — Disaggregated LLM Inference on Kubernetes](https://developer.nvidia.com/blog/deploying-disaggregated-llm-inference-workloads-on-kubernetes/)
- [TensorRT-LLM Disaggregated Serving blog](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog5_Disaggregated_Serving_in_TensorRT-LLM.html)
- [llm-d GitHub](https://github.com/llm-d/llm-d)
- [llm-d 0.5 release notes](https://github.com/llm-d/llm-d/releases)
