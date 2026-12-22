# Inferenza edge — Apple Neural Engine, Qualcomm Hexagon, WebGPU/WebLLM, Jetson

> Il vincolo di fondo sull'edge è la banda di memoria, non il calcolo. La DRAM mobile sta tra 50 e 90 GB/s; la HBM3 dei datacenter supera i 2-3 TB/s: un divario di 30-50 volte. Il decode è limitato dalla memoria, quindi il divario è decisivo. Nel 2026 il panorama si divide in quattro. La Neural Engine di Apple M4/A18 arriva a 38 TOPS con memoria unificata (nessuna copia CPU↔NPU). L'Hexagon di Qualcomm Snapdragon X Elite / 8 Gen 4 raggiunge 45 TOPS. WebGPU + WebLLM esegue Llama 3.1 8B (Q4) a ~41 tok/s su M3 Max (circa il 70-80% del nativo); 17.6k stelle su GitHub, API compatibile con OpenAI, copertura mobile di ~70-75%. NVIDIA Jetson Orin Nano Super (8GB) ospita Llama 3.2 3B / Phi-3; AGX Orin esegue gpt-oss-20b via vLLM a ~40 tok/s; Jetson T4000 (JetPack 7.1) vale il doppio di AGX Orin. TensorRT Edge-LLM supporta EAGLE-3, NVFP4 e chunked prefill — mostrato al CES 2026 da Bosch, ThunderSoft e MediaTek.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy bandwidth-bound decode simulator)
**Prerequisites:** Phase 17 · 04 (Serving Engine Internals), Phase 17 · 09 (Production Quantization)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Spiegare perché l'inferenza LLM su mobile è limitata dalla banda di memoria e il calcolo è secondario.
- Elencare i quattro target edge (Apple ANE, Qualcomm Hexagon, WebGPU/WebLLM, NVIDIA Jetson) e abbinare ciascuno a un caso d'uso.
- Indicare il divario di copertura di WebGPU nel 2026 (Firefox Android che recupera terreno) e l'arrivo su Safari iOS 26.
- Scegliere un formato di quantizzazione per ogni target (Core ML INT4 + FP16 per ANE, QNN INT8/INT4 per Hexagon, WebGPU Q4 per il browser, NVFP4 per Jetson Thor).

## Il problema

Un cliente vuole un chatbot on-device: voice-first, privato per impostazione predefinita, funzionante offline. Su un MacBook Pro M3 Max, Llama 3.1 8B Q4 gira a ~55 tok/s: va bene. Su un iPhone 16 Pro lo stesso modello gira a 3 tok/s: non va bene. Su un Android di fascia media con Snapdragon 8 Gen 3, 7 tok/s. Nel browser via WebGPU su Chrome Android v121+, 4-8 tok/s a seconda del dispositivo.

La variabilità del throughput non è un problema di porting. È il divario di banda, moltiplicato per il formato di quantizzazione, moltiplicato per l'accessibilità dell'NPU dallo user-space. L'inferenza edge nel 2026 è fatta di quattro problemi diversi con quattro soluzioni diverse.

## Il concetto

### La banda è il vero tetto

Il decode legge l'intero insieme dei pesi per ogni token. Un modello da 7B in Q4 occupa 3.5 GB. Leggere 3.5 GB a 50 GB/s richiede 70 ms: un tetto teorico di ~14 tok/s. A 90 GB/s (DRAM mobile di fascia alta) il tetto sale a ~25 tok/s. Nessuna quantità di calcolo aiuta sotto questo valore.

La HBM3 dei datacenter a 3 TB/s legge gli stessi 3.5 GB in 1.2 ms: il tetto è 830 tok/s. Stesso modello, stessi pesi. Sottosistema di memoria diverso.

### Apple Neural Engine (M4 / A18)

- Fino a 38 TOPS. Memoria unificata (CPU e ANE condividono lo stesso pool): nessun costo di copia.
- Accesso tramite Core ML + modelli compilati `.mlmodel`, oppure tramite Metal Performance Shaders (MPS) con PyTorch.
- Il backend Metal di llama.cpp usa MPS, non direttamente l'ANE; l'ANE nativo richiede la conversione a Core ML.
- Miglior percorso pratico per le app iOS nel 2026: Core ML con pesi INT4 + attivazioni FP16.

### Qualcomm Hexagon (Snapdragon X Elite / 8 Gen 4)

- Fino a 45 TOPS. Integrato con CPU e GPU nel SoC ma in un dominio di memoria separato.
- L'SDK QNN (Qualcomm Neural Network) e AI Hub offrono la conversione da PyTorch/ONNX.
- Chat template, Llama 3.2 e Phi-3 sono tutti disponibili come artefatti di prima classe su AI Hub.

### NPU Intel / AMD (Lunar Lake, Ryzen AI 300)

- 40-50 TOPS. Il software è indietro rispetto ad Apple e Qualcomm; OpenVINO sta migliorando ma resta di nicchia.
- Ideale per le app copilot su Windows ARM; nativo su desktop AMD/Intel per il local-first.

### WebGPU + WebLLM

- Esegue i modelli nel browser tramite compute shader WebGPU; nessuna installazione.
- Llama 3.1 8B Q4 a ~41 tok/s su M3 Max: circa il 70-80% del nativo con lo stesso backend.
- 17.6k stelle su GitHub per WebLLM; API JS compatibile con OpenAI; Apache 2.0.
- Copertura 2026: Chrome Android v121+, Safari iOS 26 GA, Firefox Android ancora indietro. In totale ~70-75% di copertura mobile.

### La famiglia NVIDIA Jetson

- Orin Nano Super (8GB): ospita Llama 3.2 3B e Phi-3 con buoni tok/s.
- AGX Orin: esegue gpt-oss-20b via vLLM a ~40 tok/s.
- Thor / T4000 (JetPack 7.1): prestazioni doppie rispetto ad AGX Orin, con supporto a EAGLE-3 e NVFP4.
- TensorRT Edge-LLM (2026) supporta lo speculative decoding EAGLE-3, i pesi NVFP4 e il chunked prefill: le ottimizzazioni da datacenter portate sull'edge.

### Scelta della quantizzazione per target

| Target | Formato | Note |
|--------|--------|-------|
| Apple ANE | Pesi INT4 + attivazioni FP16 | Percorso di conversione Core ML |
| Qualcomm Hexagon | QNN INT8 / INT4 | Convertitori di AI Hub |
| WebGPU / WebLLM | Q4 MLC (q4f16_1) | Usa `mlc_llm convert_weight` + `.wasm` compilato; GGUF non è supportato |
| Jetson Orin Nano | Q4 GGUF o TRT-LLM INT4 | Limitato dalla memoria |
| Jetson AGX / Thor | NVFP4 + KV FP8 | Percorso Edge-LLM |

### La trappola del contesto lungo sull'edge

I 128K di contesto di Llama 3.1 sono una funzionalità da datacenter. Su un telefono con 8 GB di RAM, 4 GB di modello + 2 GB di KV cache per 32K token + overhead del sistema operativo = OOM. I deploy edge tengono il contesto a 4K-8K, a meno di accettare una quantizzazione aggressiva della KV (KV Q4).

### La voce è la killer app

Gli agent vocali sono sensibili alla latenza (primo token < 500 ms). L'inferenza locale elimina del tutto la latenza di rete. Abbinala al riconoscimento vocale (le varianti Whisper Turbo girano sull'edge) e l'inferenza edge diventa il ciclo vocale di qualità da produzione.

### Numeri da ricordare

- Apple M4 / A18 ANE: 38 TOPS.
- Qualcomm Hexagon SD X Elite: 45 TOPS.
- WebLLM su M3 Max: ~41 tok/s su Llama 3.1 8B Q4.
- AGX Orin: ~40 tok/s su gpt-oss-20b via vLLM.
- Divario di banda datacenter-edge: 30-50x.
- Copertura mobile di WebGPU: ~70-75% (Firefox Android in ritardo).

```figure
edge-bandwidth-pipe
```

## Usalo

`code/main.py` calcola i tetti teorici di throughput del decode a partire dal calcolo limitato dalla banda, sui vari target edge. Li confronta con i benchmark osservati ed evidenzia dove il collo di bottiglia è la banda, non il calcolo.

## Mettilo in produzione

Questa lezione produce `outputs/skill-edge-target-picker.md`. Date la piattaforma (iOS/Android/browser/Jetson), il modello e il budget di latenza/memoria, sceglie un formato di quantizzazione e una pipeline di conversione.

## Esercizi

1. Esegui `code/main.py`. Per un modello da 7B in Q4 su Snapdragon 8 Gen 3 (~77 GB/s di banda), calcola il tetto del decode. Confrontalo con i 6-8 tok/s osservati: il runtime è efficiente?
2. WebGPU su Android richiede Chrome v121+. Progetta un ripiego per i browser più vecchi: lato server, tramite la stessa API compatibile con OpenAI.
3. La tua app iOS richiede streaming con 4K di contesto. Quale combinazione modello/formato ti permette di restare sotto i 4 GB di memoria attiva su un iPhone 16?
4. Jetson AGX Orin esegue gpt-oss-20b a 40 tok/s. Jetson Nano ospita solo un 3B. Se il tuo prodotto punta a entrambi, come unifichi lo stack di inferenza?
5. Sostieni o confuta che "WebLLM è pronto per la produzione nel 2026". Cita la copertura, le prestazioni e il divario di Firefox Android.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| ANE | "Apple neural engine" | NPU on-device nelle serie M e A; memoria unificata |
| Hexagon | "NPU Qualcomm" | NPU di Snapdragon; SDK QNN per accedervi |
| WebGPU | "GPU del browser" | API GPU del browser standardizzata dal W3C; Chrome/Safari 2026 |
| WebLLM | "runtime LLM del browser" | Progetto MLC-LLM; Apache 2.0; JS compatibile con OpenAI |
| Jetson | "L'edge di NVIDIA" | Famiglia Orin Nano / AGX / Thor / T4000 |
| TRT Edge-LLM | "TensorRT per l'edge" | Port edge 2026 di TensorRT-LLM; EAGLE-3 + NVFP4 |
| Memoria unificata | "pool condiviso" | CPU e NPU vedono la stessa RAM; nessun costo di copia |
| Limitato dalla banda | "limitato dalla memoria" | Decode vincolato dai byte/s con cui si leggono i pesi |
| Core ML | "Conversione Apple" | Framework Apple per modelli nativi ANE |
| QNN | "Stack Qualcomm" | Qualcomm Neural Network SDK |

## Letture consigliate

- [On-Device LLMs State of the Union 2026](https://v-chandra.github.io/on-device-llms/) — panorama e benchmark.
- [NVIDIA Jetson Edge AI](https://developer.nvidia.com/blog/getting-started-with-edge-ai-on-nvidia-jetson-llms-vlms-and-foundation-models-for-robotics/) — Orin / AGX / Thor.
- [NVIDIA TensorRT Edge-LLM](https://developer.nvidia.com/blog/accelerating-llm-and-vlm-inference-for-automotive-and-robotics-with-nvidia-tensorrt-edge-llm/) — annuncio del port edge 2026.
- [WebLLM (arXiv:2412.15803)](https://arxiv.org/html/2412.15803v2) — progettazione e benchmark.
- [Apple Core ML](https://developer.apple.com/documentation/coreml) — conversione nativa per ANE.
- [Qualcomm AI Hub](https://aihub.qualcomm.com/) — modelli pre-convertiti per Hexagon.
