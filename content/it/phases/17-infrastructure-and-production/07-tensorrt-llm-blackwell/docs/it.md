# Compilazione dell'inferenza specializzata per l'hardware — FP8 e NVFP4 su Blackwell

> La compilazione dell'inferenza specializzata per l'hardware scambia portabilità con throughput, e TensorRT-LLM — solo NVIDIA, ottimizzato per Blackwell — è l'esempio più chiaro di uno scambio che paga. Su GB200 NVL72 con orchestrazione Dynamo, SemiAnalysis InferenceX ha misurato $0.012 per milione di token su un modello da 120B nel Q1-Q2 2026, contro $0.09/M su H100 + vLLM — un divario economico di 7x. Lo stack combina due formati in virgola mobile con due tecniche di serving: FP8 resta fondamentale per la KV cache e i kernel di attenzione perché ha la gamma dinamica di cui hanno bisogno; NVFP4 (microscaling a 4 bit) gestisce pesi e attivazioni; la multi-token prediction (MTP) e il prefill/decode disaggregato aggiungono un altro 2-3x. Il supporto ai modelli day-0 carica direttamente i pesi FP4 senza conversione post-addestramento. Il rovescio per i team di ingegneria del 2026: TRT-LLM è open-source ma specifico per NVIDIA — specializzato per CUDA e Blackwell — quindi adottarlo scambia portabilità con throughput. Fai i conti sul tuo mix di modelli e hardware prima di impegnarti.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy FP8/NVFP4 memory and cost calculator)
**Prerequisites:** Phase 17 · 04 (Serving Engine Internals), Phase 10 · 13 (Quantization)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Spiega perché FP8 resta fondamentale per la KV cache e l'attenzione anche quando i pesi sono in NVFP4.
- Calcola l'ingombro in HBM di un modello di frontiera in BF16, FP8 e NVFP4 e ragiona su da dove vengono i risparmi.
- Nomina le funzionalità specifiche di Blackwell sfruttate da TRT-LLM (FP4 day-0, MTP, serving disaggregato, primitive all-to-all).
- Decidi quando il vincolo NVIDIA di TRT-LLM vale il divario di costo di 7x rispetto a vLLM su Hopper.

## Il problema

La frontiera dell'economia dell'inferenza nel 2026 è «quanti token per dollaro». La risposta dipende da quattro scelte impilate: generazione hardware (Hopper H100/H200 vs Blackwell B200/GB200), precisione (BF16 → FP8 → NVFP4), motore di serving (vLLM vs SGLang vs TRT-LLM) e orchestrazione (semplice vs disaggregata vs Dynamo).

Su Hopper con vLLM, un MoE da 120B gira a ~$0.09 per milione di token. Su Blackwell con TRT-LLM + Dynamo, lo stesso modello gira a ~$0.012 — 7x più economico. Parte di quel divario è hardware (Blackwell ha un throughput LLM per GPU 11-15x rispetto a Hopper). Parte è lo stack: pesi FP4, draft MTP, prefill/decode disaggregato e all-to-all NVLink 5 per la comunicazione degli esperti MoE.

Non puoi replicarlo fuori dallo stack NVIDIA. Quello è il compromesso — portabilità in cambio di economia. Capire quali scelte di stack danno quale quota del divario è lo scopo di questa lezione.

## Il concetto

### Perché FP8 resta il minimo per la KV cache

Un errore comune nel 2026: pensare che NVFP4 si applichi ovunque. Non è così. La KV cache ha bisogno di FP8 (virgola mobile a 8 bit) perché memorizza chiavi e valori di attenzione che coprono un'ampia gamma dinamica. Quantizzare la KV a FP4 causa una perdita di accuratezza catastrofica — la coda della distribuzione cade e gli score di attenzione collassano. I bit di esponente di FP8 danno alla KV cache la gamma che le serve.

NVFP4 (2025-2026) si applica a pesi e attivazioni. Microscaling: ogni blocco di pesi ha il proprio fattore di scala, così i blocchi piccoli possono coprire gamme dinamiche diverse senza la perdita della scala per tensore. Per le attivazioni, FP4 regge perché le attivazioni hanno una gamma ristretta all'interno di un layer.

La tipica configurazione Blackwell:

- Pesi: NVFP4 (microscaling a 4 bit).
- Attivazioni: NVFP4.
- KV cache: FP8.
- Accumulatore di attenzione: FP32 (stabilità del softmax).

### Le primitive specifiche di Blackwell che TRT-LLM usa

- **Pesi FP4 day-0**: i fornitori di modelli rilasciano direttamente pesi FP4; TRT-LLM li carica senza conversione post-addestramento. Nessun passo AWQ / GPTQ per FP4.
- **Multi-token prediction (MTP)**: stessa idea di EAGLE (Phase 17 · 05) ma integrata nella build di TRT-LLM.
- **Serving disaggregato**: prefill e decode su pool di GPU separati, KV cache trasferita su NVLink o InfiniBand. Stessa idea di Dynamo (Phase 17 · 20).
- **Primitive di comunicazione all-to-all**: NVLink 5 ha ridotto di 3x la latenza di comunicazione degli esperti MoE rispetto a Hopper. I kernel MoE di TRT-LLM sono ottimizzati per questo.
- **NVFP4 + MXFP8 microscaling**: gestione dei fattori di scala accelerata in hardware sui Tensor Core di Blackwell.

### I numeri da memorizzare

- HGX B200 a $0.02/M token su GPT-OSS-120B via TRT-LLM.
- GB200 NVL72 a $0.012/M token via Dynamo (che orchestra TRT-LLM).
- H100 + vLLM ≈ $0.09/M token su un carico comparabile.
- Guadagno di throughput di 2.8x in tre mesi di aggiornamenti di TRT-LLM (2026).
- Throughput LLM per GPU 11-15x, Blackwell vs Hopper.
- MLPerf Inference v6.0 (aprile 2026): Blackwell domina ogni task presentato.

### Cosa costa davvero FP4 in qualità

NVFP4 è aggressivo. Sui carichi ad alto ragionamento (chain-of-thought, matematica, generazione di codice con contesto lungo), i pesi FP4 degradano in modo visibile. La calibrazione per blocco mitiga ma non elimina. I team che rilasciano modelli di ragionamento usano spesso pesi FP8 + attivazioni FP4 come compromesso, oppure restano su H200 con FP8 ovunque.

La regola: convalida sempre la qualità sul task con il tuo set di eval prima di impegnarti sui pesi NVFP4.

### Perché è una decisione di vincolo NVIDIA

TRT-LLM è C++ + CUDA + kernel closed-source. I modelli vanno compilati per uno specifico SKU di GPU. Niente AMD, niente Intel, niente ARM. Se la tua strategia infrastrutturale è multi-vendor, TRT-LLM non è praticabile per il tier servito da TRT-LLM — puoi comunque servire da vLLM su hardware misto. Se sei solo NVIDIA, il divario di 7x ripaga il vincolo.

### Ricetta pratica 2026

Per una bolletta di inferenza annua da oltre $100M, restare su Hopper + vLLM lascia sul tavolo 7-10x. Migra i carichi dominanti per costo su Blackwell + TRT-LLM + Dynamo. Tieni il tier di sperimentazione su H100 + vLLM per la velocità di iterazione sui modelli. Convalida la qualità di ogni modello convertito in NVFP4 prima della produzione.

### Il bonus della disaggregazione

Il serving disaggregato di TRT-LLM (pool di prefill e decode separati) è trattato in profondità nella Phase 17 · 20. Su Blackwell il moltiplicatore si somma: pesi FP4 × speedup MTP × posizionamento disaggregato × routing cache-aware. Il numero 7x presuppone questo stack completo.

```figure
pipeline-parallel
```

## Usalo

`code/main.py` calcola l'ingombro in HBM, il throughput di decode (regime memory-bound) e i $/M-token per un modello su tre stack: H100 + BF16 + vLLM, H100 + FP8 + vLLM, B200 + NVFP4/FP8 + TRT-LLM. Eseguilo per vedere l'effetto composto e la quota di divario che ogni cambiamento contribuisce.

## Mettilo in produzione

Questa lezione produce `outputs/skill-trtllm-blackwell-advisor.md`. Dati un carico, la dimensione del modello e il volume annuo di token, decide se lo stack Blackwell + TRT-LLM vale il vincolo NVIDIA.

## Esercizi

1. Esegui `code/main.py`. Su un MoE da 120B con il 30% di parametri attivi, calcola il throughput di decode limitato dalla banda di memoria su H100 BF16, H100 FP8 e B200 NVFP4/FP8. Da dove viene il salto più grande?
2. Un cliente spende $2M/anno su H100 + vLLM. Qual è il numero di pareggio di GPU Blackwell da acquistare per ammortizzare in 12 mesi una migrazione a TRT-LLM, dato il divario economico di 7x?
3. Vedi l'accuratezza scendere di 3 punti su MATH dopo la conversione dei pesi a NVFP4. Nomina due vie di recupero: una quality-first (mantieni pesi FP8), una cost-first (calibra con dati in-domain).
4. Leggi i risultati di inferenza MLPerf v6.0. Quale task ha il divario Blackwell-su-Hopper più piccolo, e perché?
5. Calcola la HBM necessaria per un modello da 405B con pesi NVFP4 + KV cache FP8 a contesto 128k. Entra in un singolo nodo GB200 NVL72?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| FP8 | «float a otto bit» | Virgola mobile a 8 bit; usata per KV cache e attenzione per la gamma dinamica |
| NVFP4 | «micro a quattro bit» | Formato FP a 4 bit con microscaling di NVIDIA; pesi e attivazioni su Blackwell |
| MXFP8 | «MX otto» | Variante FP8 con microscaling; accelerata in hardware sui Tensor Core di Blackwell |
| Day-0 FP4 | «rilascia pesi FP4» | I fornitori di modelli rilasciano pesi già in FP4; nessun passo di conversione post-addestramento |
| MTP | «multi-token prediction» | Il draft di speculative decoding integrato in TRT-LLM (Phase 17 · 05) |
| Disaggregated serving | «prefill/decode separati» | Prefill e decode su pool di GPU separati; KV trasferita su NVLink/IB |
| All-to-all | «comunicazione esperti MoE» | Pattern di comunicazione che instrada i token alle GPU degli esperti; NVLink 5 lo riduce di 3x |
| InferenceX | «bench di inferenza SemiAnalysis» | Il benchmark di costo per token accettato dal settore nel 2026 |

## Letture consigliate

- [NVIDIA — Blackwell Ultra MLPerf Inference v6.0](https://developer.nvidia.com/blog/nvidia-blackwell-ultra-sets-new-inference-records-in-mlperf-debut/) — risultati MLPerf di aprile 2026.
- [NVIDIA — MoE Inference on Blackwell](https://developer.nvidia.com/blog/delivering-massive-performance-leaps-for-mixture-of-experts-inference-on-nvidia-blackwell/) — all-to-all NVLink 5 e kernel MoE.
- [TensorRT-LLM Overview](https://nvidia.github.io/TensorRT-LLM/overview.html) — documentazione ufficiale del motore.
- [NVIDIA — Introducing Dynamo](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/) — orchestrazione disaggregata sopra TRT-LLM.
- [MLPerf Inference](https://mlcommons.org/benchmarks/inference-datacenter/) — la suite di benchmark che pubblica i numeri di Blackwell.
