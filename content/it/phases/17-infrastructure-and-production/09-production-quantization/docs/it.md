# Quantizzazione in produzione: AWQ, GPTQ, K-quant GGUF, FP8, MXFP4/NVFP4

> Il formato di quantizzazione non è una scelta universale: dipende da hardware, motore di serving e carico di lavoro. GGUF Q4_K_M o Q5_K_M domina CPU ed edge, distribuito tramite llama.cpp e Ollama. GPTQ vince dentro vLLM quando ti serve multi-LoRA sulla stessa base. AWQ con i kernel Marlin-AWQ offre ~741 tok/s su un modello di classe 7B, con il miglior Pass@1 a INT4: il default 2026 per la produzione nei datacenter. FP8 resta la via di mezzo su Hopper, Ada e Blackwell: quasi senza perdite e ampiamente supportato. NVFP4 e MXFP4 (microscaling di Blackwell) sono aggressivi e richiedono una validazione per blocco. Due trappole colpiscono i team: il dataset di calibrazione deve corrispondere al dominio di deploy, e la KV cache è separata dalla quantizzazione dei pesi: la lezione di AWQ "ora il mio modello pesa 4 GB" dimentica i 10-30 GB di KV cache alle dimensioni di batch di produzione.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy memory and throughput comparison across formats)
**Prerequisites:** Phase 10 · 13 (Quantization foundations), Phase 17 · 04 (Serving Engine Internals)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Nomina i sei formati di quantizzazione di produzione e i loro punti di forza nel 2026.
- Scegli un formato dati l'hardware (CPU contro GPU, Hopper contro Blackwell), il motore (vLLM, TRT-LLM, llama.cpp) e il carico di lavoro (chat di routine, reasoning, multi-LoRA).
- Calcola la memoria dei pesi risparmiata e la KV cache lasciata intatta per un formato scelto.
- Nomina la trappola del dataset di calibrazione che degrada i modelli quantizzati sul traffico di dominio.

## Il problema

La quantizzazione riduce la memoria e la banda HBM, che è esattamente ciò di cui ha bisogno il decode. Un modello 70B in FP16 pesa 140 GB di pesi. Quantizza i pesi a INT4 (AWQ o GPTQ) e il modello pesa 35 GB: entra in una H100 con spazio per la KV cache, che conta perché con 128 sequenze concorrenti a 2k di contesto la sola KV cache occupa 20-30 GB.

Ma la quantizzazione non è gratis. Una quantizzazione aggressiva degrada la qualità, soprattutto sui compiti pesanti di reasoning. Formati diversi funzionano con motori diversi. Hardware diversi supportano nativamente precisioni diverse. Lo zoo dei formati del 2026 è reale e non puoi copiare la scelta di qualcun altro: devi scegliere in base al tuo stack.

## Il concetto

### I sei formati

| Formato | Bit | Punto di forza | Motori |
|--------|------|-----------|---------|
| GGUF Q4_K_M / Q5_K_M | 4-5 | CPU, edge, laptop | llama.cpp, Ollama |
| GPTQ | 4-8 | Multi-LoRA su vLLM | vLLM, TGI |
| AWQ | 4 | Produzione su GPU da datacenter | vLLM (Marlin-AWQ), TGI |
| FP8 | 8 | Datacenter Hopper/Ada/Blackwell | vLLM, TRT-LLM, SGLang |
| MXFP4 | 4 | Blackwell multi-utente | TRT-LLM |
| NVFP4 | 4 | Blackwell multi-utente | TRT-LLM |

### GGUF: il default per CPU/edge

GGUF è un formato di file, non uno schema di quantizzazione in senso stretto: raggruppa le varianti K-quant (Q2_K, Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0) in un unico contenitore. Q4_K_M e Q5_K_M sono i default di produzione: qualità quasi pari a BF16 con 4-5 bit. È la scelta migliore per il serving su CPU o edge perché llama.cpp è di gran lunga il motore di inferenza su CPU più veloce.

Penalità di throughput in vLLM: ~93 tok/s su 7B, perché il formato non è ottimizzato per i kernel GPU. Usa GGUF quando il target di deploy è CPU/edge. Altrimenti no.

### GPTQ: multi-LoRA in vLLM

GPTQ è un algoritmo di quantizzazione post-training con un passaggio di calibrazione. I kernel Marlin lo rendono veloce su GPU (accelerazione di 2.6x rispetto a GPTQ senza Marlin). ~712 tok/s su 7B.

Il vantaggio esclusivo: GPTQ-Int4 supporta gli adapter LoRA in vLLM. Se servi un modello base più 10-50 varianti fine-tuned (ciascuna come LoRA), GPTQ è la tua strada. NVFP4 non supporta ancora LoRA a inizio 2026.

### AWQ: il default per GPU da datacenter

Activation-aware Weight Quantization. Protegge durante la quantizzazione l'1% circa dei pesi più salienti. Kernel Marlin-AWQ: accelerazione di 10.9x rispetto all'implementazione ingenua. ~741 tok/s su 7B, miglior Pass@1 tra i formati INT4.

Scegli AWQ per il nuovo serving su GPU, a meno che ti serva multi-LoRA (GPTQ) o l'FP4 aggressivo di Blackwell (NVFP4).

### FP8: la via di mezzo affidabile

Floating point a 8 bit. Quasi senza perdite. Ampiamente supportato. I Tensor Core di Hopper accelerano FP8 nativamente. Blackwell lo eredita. FP8 è il default sicuro del 2026 quando la qualità non è negoziabile (reasoning, medicale, generazione di codice). Il risparmio di memoria è la metà di quello di INT4, ma il rischio per la qualità è molto più basso.

### MXFP4 / NVFP4: l'aggressivo di Blackwell

FP4 a microscaling. Ogni blocco di pesi ha un proprio fattore di scala. Aggressivo, ma accelerato in hardware sui Tensor Core di Blackwell. Dimezza i byte per token rispetto a FP8: il vantaggio economico della Phase 17 · 07.

Avvertenze:
- Ancora nessun supporto LoRA (inizio 2026).
- Calo di qualità visibile sui carichi pesanti di reasoning.
- Valida sul tuo eval set, modello per modello.

### La trappola della calibrazione

AWQ e GPTQ richiedono un dataset di calibrazione, tipicamente C4 o WikiText. Per i modelli di dominio (codice, medicale, legale), calibrare su testo web generico fa prendere all'algoritmo decisioni sbagliate su quali pesi proteggere. Il Pass@1 su HumanEval può calare di diversi punti.

La soluzione: calibra su dati del dominio. Di solito bastano centinaia di campioni di dominio. Prova sull'eval set prima di rilasciare.

### La trappola della KV cache

AWQ riduce i pesi a 4 bit. La KV cache è separata e resta a FP16/FP8. Per un modello 70B con AWQ:

- Pesi: ~35 GB (INT4, da 140 GB).
- KV cache con 128 sequenze concorrenti × 2k di contesto: ~20 GB.
- Attivazioni: ~5 GB.
- Totale: ~60 GB: entra su una H100 da 80GB.

Il ragionamento ingenuo "ho quantizzato il mio modello a 4 GB" dimentica gli altri 30-50 GB. Pianifica la HBM in modo olistico.

Separatamente, la quantizzazione della KV cache (KV FP8 o KV INT8) è una scelta diversa, con i suoi compromessi: incide direttamente sull'accuratezza dell'attenzione e non è un guadagno gratuito.

### AWQ INT4 è rischioso per il reasoning

Chain-of-thought, matematica, generazione di codice con contesto lungo: tutti soffrono visibilmente di una quantizzazione aggressiva. AWQ INT4 perde ~3-5 punti su MATH. Per i carichi pesanti di reasoning, rilascia FP8 o BF16; accetta il costo in memoria.

### Guida alla scelta 2026

- Serving su CPU/edge: GGUF Q4_K_M. Fine.
- Serving su GPU, chat di routine, senza LoRA: AWQ.
- Serving su GPU, multi-LoRA: GPTQ con Marlin.
- Carico di reasoning: FP8.
- Datacenter Blackwell, qualità validata: NVFP4 + KV FP8.
- Caso ambiguo: esegui una eval da 1,000 campioni su ogni formato candidato.

```figure
gpu-memory-breakdown
```

## Usalo

`code/main.py` calcola l'ingombro di memoria (pesi + KV + attivazioni) e il throughput relativo dei sei formati per una gamma di dimensioni di modello. Mostra dove domina la KV cache, dove paga la compressione dei pesi e dove FP8 è la scelta sicura.

La macchina [Inside an LLM Serving GPU](https://aiengineeringfromscratch.com/inside-an-llm-serving-gpu?dtype=fp8&users=64) mostra FP8 su una NVIDIA L4. I pesi scendono da 15.28 GB a 8.81 GB, il pool KV cresce da 24,094 a 142,369 token e l'output misurato con 64 utenti passa da 250.85 a 735.91 token al secondo.

## Mettilo in produzione

Questa lezione produce `outputs/skill-quantization-picker.md`. Dati hardware, dimensione del modello, tipo di carico e tolleranza sulla qualità, sceglie un formato e produce un piano di calibrazione/validazione.

## Esercizi

1. Esegui `code/main.py`. Per un modello 70B con 128 sequenze concorrenti e 2k di contesto, calcola la HBM totale per ogni formato. Quale formato ti permette di entrare in una sola H100 80GB?
2. Hai un modello di coding 7B. Scegli un formato e giustificalo. Se ti fossi sbagliato sulla tolleranza alla qualità, qual è il percorso di recupero?
3. Calcola la dimensione del dataset di calibrazione necessaria per calibrare AWQ su un modello di dominio medicale. Perché più dati non sono sempre meglio?
4. Leggi il paper o le note di rilascio del kernel Marlin-AWQ. Spiega in tre frasi perché AWQ arriva a 741 tok/s su 7B mentre GPTQ puro arriva a ~712.
5. Quando ha senso combinare pesi AWQ con KV cache FP8 invece di tenere la KV in BF16?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| GGUF | "Il formato di llama.cpp" | Formato di file che raggruppa le varianti K-quant; default per CPU/edge |
| Q4_K_M | "Q4 K M" | K-quant a 4 bit di livello medio; il default GGUF di produzione |
| GPTQ | "gi-pi-ti-qu" | INT4 post-training con calibrazione; supporta LoRA in vLLM |
| AWQ | "a-vu-qu" | INT4 activation-aware; kernel Marlin; miglior Pass@1 a INT4 |
| Marlin kernels | "Kernel INT4 veloci" | Kernel CUDA custom per INT4 su Hopper; accelerazione di 10x |
| FP8 | "Float a otto bit" | Precisione di default sicura su Hopper/Ada/Blackwell |
| MXFP4 / NVFP4 | "Microscaling a quattro" | FP a 4 bit di Blackwell con fattori di scala per blocco |
| Calibration dataset | "Dati di calibrazione" | Testo di input usato per scegliere i parametri di quantizzazione; deve corrispondere al dominio |
| KV cache quantization | "KV INT8" | Scelta separata dai pesi; incide sull'accuratezza dell'attenzione |

## Letture consigliate

- [VRLA Tech — LLM Quantization 2026](https://vrlatech.com/llm-quantization-explained-int4-int8-fp8-awq-and-gptq-in-2026/) — benchmark comparativi.
- [Jarvis Labs — vLLM Quantization Complete Guide](https://jarvislabs.ai/blog/vllm-quantization-complete-guide-benchmarks) — numeri di throughput per formato.
- [PremAI — GGUF vs AWQ vs GPTQ vs bitsandbytes 2026](https://blog.premai.io/llm-quantization-guide-gguf-vs-awq-vs-gptq-vs-bitsandbytes-compared-2026/) — scelta formato per formato.
- [vLLM docs — Quantization](https://docs.vllm.ai/en/latest/features/quantization/index.html) — formati e flag supportati.
- [AWQ paper (arXiv:2306.00978)](https://arxiv.org/abs/2306.00978) — formulazione originale di AWQ.
- [GPTQ paper (arXiv:2210.17323)](https://arxiv.org/abs/2210.17323) — formulazione originale di GPTQ.
