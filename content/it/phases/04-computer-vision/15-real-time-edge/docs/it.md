# Visione in tempo reale — Deploy sull'edge

> L'inferenza sull'edge è la disciplina di far girare a 30 fps, su un dispositivo con 2 GB di RAM, un modello accurato al 90%. Ogni punto percentuale di accuratezza si paga in millisecondi di latenza.

**Type:** Learn + Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 04 (Image Classification), Phase 10 Lesson 11 (Quantization)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Misurare latenza di inferenza, memoria di picco e throughput di qualsiasi modello PyTorch, e leggere il compromesso tra FLOPs, parametri e latenza
- Quantizzare un modello di visione a INT8 con la quantizzazione post-training di PyTorch e verificare che la perdita di accuratezza sia < 1%
- Esportare in ONNX e compilare con ONNX Runtime o TensorRT; nominare i tre errori di esportazione più comuni e le relative soluzioni
- Spiegare quando scegliere MobileNetV3, EfficientNet-Lite, ConvNeXt-Tiny o MobileViT per un vincolo sull'edge

## Il problema

Un modello di visione in fase di addestramento è un mostro in virgola mobile. 100M di parametri, 10 GFLOPs per forward pass, 2 GB di VRAM. Niente di tutto questo entra in un telefono, nell'unità infotainment di un'auto, in una telecamera industriale o in un drone. Mettere in produzione un sistema di visione significa far stare le stesse predizioni in un budget 100 volte più piccolo.

Tre leve fanno la maggior parte del lavoro: la scelta del modello (un'architettura più piccola con la stessa ricetta), la quantizzazione (INT8 invece di FP32) e il runtime di inferenza (ONNX Runtime, TensorRT, Core ML, TFLite). Regolarle bene è la differenza tra una demo che gira su una workstation e un prodotto che esce su un modulo camera da 30 $.

Questa lezione imposta prima la disciplina della misura (non puoi ottimizzare ciò che non sai misurare), poi passa in rassegna le tre leve. L'obiettivo non è imparare ogni runtime per l'edge, ma sapere quali leve esistono e come verificare che ciascuna faccia ciò che pensi.

## Il concetto

### I tre budget

```mermaid
flowchart LR
    M["Model"] --> LAT["Latency<br/>ms per image"]
    M --> MEM["Memory<br/>peak MB"]
    M --> PWR["Power<br/>mJ per inference"]

    LAT --> SHIP["Ship / no-ship<br/>decision"]
    MEM --> SHIP
    PWR --> SHIP

    style LAT fill:#fecaca,stroke:#dc2626
    style MEM fill:#fef3c7,stroke:#d97706
    style PWR fill:#dbeafe,stroke:#2563eb
```

- **Latenza**: p50, p95, p99. Riportare solo p50 (o la media) nasconde il comportamento di coda, che nei sistemi in tempo reale conta.
- **Memoria di picco**: il massimo che il dispositivo vede in assoluto, non la media a regime. Conta perché gli OOM sono fatali sui target embedded.
- **Potenza / energia**: millijoule per inferenza su un dispositivo a batteria. Spesso approssimata con utilizzo di CPU/GPU * tempo.

Una tabella di (modello, latenza, memoria, accuratezza) è ciò su cui si basa una decisione sull'edge. Ogni cella è misurata sul dispositivo di destinazione, non sulla workstation.

### Disciplina della misura

Tre regole che ogni profilo per l'edge dovrebbe seguire:

1. **Fai il warm up** del modello con 5-10 forward pass fittizi prima di misurare. Cache fredde e compilazione JIT producono primi numeri non rappresentativi.
2. **Sincronizza** i carichi GPU con `torch.cuda.synchronize()` prima e dopo il blocco cronometrato. Senza di essa misuri il dispatch dei kernel, non la loro esecuzione.
3. **Fissa le dimensioni dell'input** alla risoluzione di produzione. La latenza a 224x224 non è la latenza a 512x512.

### I FLOPs come proxy

I FLOPs (operazioni in virgola mobile per inferenza) sono un proxy economico e indipendente dal dispositivo per la latenza. Utili per confrontare architetture, fuorvianti come tempo assoluto di esecuzione. Un modello con il 10% di FLOPs in più può essere 2x più veloce in pratica perché usa operazioni adatte all'hardware (le convoluzioni depthwise si compilano bene, le convoluzioni 7x7 grandi no).

Regola: usa i FLOPs per la ricerca di architetture, usa la latenza sul dispositivo per le decisioni di deploy.

### La quantizzazione in un paragrafo

Sostituisci pesi e attivazioni FP32 con INT8. La dimensione del modello scende di 4x, la banda di memoria scende di 4x, il calcolo scende di 2-4x sull'hardware che ha kernel INT8 (ogni SoC mobile moderno, ogni GPU NVIDIA con Tensor Core). La perdita di accuratezza nei task di visione è tipicamente di 0.1-1 punti percentuali con la quantizzazione statica post-training.

Tipi:

- **Dinamica** — quantizza i pesi a INT8, le attivazioni sono calcolate in virgola mobile. Facile, piccolo speedup.
- **Statica (post-training)** — quantizza i pesi e calibra gli intervalli delle attivazioni su un piccolo set di calibrazione. Molto più veloce della dinamica.
- **Quantization-aware training (QAT)** — simula la quantizzazione durante l'addestramento, così il modello impara ad adattarsi. Migliore accuratezza, richiede dati etichettati.

Per la visione, la quantizzazione statica post-training dà il 95% del beneficio con il 5% dello sforzo. Usa il QAT solo quando la perdita di accuratezza del PTQ è inaccettabile.

### Pruning e distillazione

- **Pruning** — rimuove i pesi poco importanti (basato sulla magnitudine) o interi canali (strutturato). Funziona bene sui modelli sovraparametrizzati; è meno utile sulle architetture già compatte.
- **Distillazione** — addestra un piccolo student a imitare i logit di un grande teacher. Spesso recupera gran parte dell'accuratezza persa riducendo il modello. È lo standard per i modelli edge in produzione.

### I runtime di inferenza

- **PyTorch eager** — lento, non adatto al deploy. Usalo solo per lo sviluppo.
- **TorchScript** — legacy. Superato da `torch.compile` e dall'esportazione ONNX.
- **ONNX Runtime** — il runtime neutrale. CPU, CUDA, CoreML, TensorRT, OpenVINO hanno tutti provider ONNX. Parti da qui.
- **TensorRT** — il compilatore di NVIDIA. La migliore latenza sulle GPU NVIDIA (workstation e Jetson). Si integra con ONNX Runtime o si usa da solo.
- **Core ML** — il runtime di Apple per iOS/macOS. Richiede `.mlmodel` o `.mlpackage`.
- **TFLite** — il runtime di Google per Android/ARM. Richiede `.tflite`.
- **OpenVINO** — il runtime di Intel per CPU/VPU. Richiede `.xml` + `.bin`.

In pratica: esporti PyTorch -> ONNX -> scegli il runtime per il target. ONNX è la lingua franca.

### Scelta dell'architettura per l'edge

| Budget | Modello | Perché |
|--------|-------|-----|
| < 3M params | MobileNetV3-Small | Si compila ovunque, buona baseline |
| 3-10M | EfficientNet-Lite-B0 | Migliore accuratezza per parametro su TFLite |
| 10-20M | ConvNeXt-Tiny | Migliore accuratezza per parametro, adatto alla CPU |
| 20-30M | MobileViT-S o EfficientViT | Transformer con accuratezza ImageNet |
| 30-80M | Swin-V2-Tiny | Se lo stack supporta la window attention |

Quantizza tutti questi a INT8 a meno che tu non abbia un motivo specifico per non farlo.

```figure
cnn-param-count
```

## Costruiscilo

### Passo 1: misura la latenza correttamente

```python
import time
import torch

def measure_latency(model, input_shape, device="cpu", warmup=10, iters=50):
    model = model.to(device).eval()
    x = torch.randn(input_shape, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "p50_ms": times[len(times) // 2],
        "p95_ms": times[int(len(times) * 0.95)],
        "p99_ms": times[int(len(times) * 0.99)],
        "mean_ms": sum(times) / len(times),
    }
```

Fai il warm up, sincronizza, usa `time.perf_counter()`. Riporta i percentili, non solo la media.

### Passo 2: conteggio di parametri e FLOP

```python
def parameter_count(model):
    return sum(p.numel() for p in model.parameters())

def flops_estimate(model, input_shape):
    """
    Rough FLOP count for a conv/linear-only model. For production use `fvcore` or `ptflops`.
    """
    total = 0
    def conv_hook(m, inp, out):
        nonlocal total
        c_out, c_in, kh, kw = m.weight.shape
        h, w = out.shape[-2:]
        total += 2 * c_in * c_out * kh * kw * h * w
    def linear_hook(m, inp, out):
        nonlocal total
        total += 2 * m.in_features * m.out_features
    hooks = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    model.eval()
    with torch.no_grad():
        model(torch.randn(input_shape))
    for h in hooks:
        h.remove()
    return total
```

Nei progetti reali usa `fvcore.nn.FlopCountAnalysis` o `ptflops`; gestiscono correttamente ogni tipo di modulo.

### Passo 3: quantizzazione statica post-training

```python
def quantise_ptq(model, calibration_loader, backend="x86"):
    import torch.ao.quantization as tq
    model = model.eval().cpu()
    model.qconfig = tq.get_default_qconfig(backend)
    tq.prepare(model, inplace=True)
    with torch.no_grad():
        for x, _ in calibration_loader:
            model(x)
    tq.convert(model, inplace=True)
    return model
```

Tre passi: configura, prepara (inserisce gli observer), calibra con dati reali, converti (fonde e quantizza). Richiede che il modello sia fuso (`Conv -> BN -> ReLU` -> `ConvBnReLU`), cosa che `torch.ao.quantization.fuse_modules` gestisce.

### Passo 4: esporta in ONNX

```python
def export_onnx(model, sample_input, path="model.onnx"):
    model = model.eval()
    torch.onnx.export(
        model,
        sample_input,
        path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
    )
    return path
```

`opset_version=17` è il default sicuro nel 2026. `dynamic_axes` ti permette di eseguire il modello ONNX con una dimensione di batch arbitraria.

### Passo 5: benchmark e confronto dei regimi

```python
import torch.nn as nn
from torchvision.models import mobilenet_v3_small

def compare_regimes():
    model = mobilenet_v3_small(weights=None, num_classes=10)
    params = parameter_count(model)
    flops = flops_estimate(model, (1, 3, 224, 224))
    lat_fp32 = measure_latency(model, (1, 3, 224, 224), device="cpu")
    print(f"FP32 MobileNetV3-Small: {params:,} params  {flops/1e9:.2f} GFLOPs  "
          f"p50={lat_fp32['p50_ms']:.2f}ms  p95={lat_fp32['p95_ms']:.2f}ms")
```

Esegui la stessa funzione per `resnet50`, `efficientnet_v2_s` e `convnext_tiny` e avrai la tabella di confronto che ti serve per una decisione di deploy.

## Usalo

Gli stack di produzione convergono su uno di tre percorsi:

- **Web / serverless**: PyTorch -> ONNX -> ONNX Runtime (provider CPU o CUDA). Il più semplice, abbastanza buono per la maggior parte dei casi.
- **Edge NVIDIA (Jetson, server GPU)**: PyTorch -> ONNX -> TensorRT. La migliore latenza, il maggior sforzo ingegneristico.
- **Mobile**: PyTorch -> ONNX -> Core ML (iOS) o TFLite (Android). Quantizza prima dell'esportazione.

Per la misura, `torch-tb-profiler`, `nvprof` / `nsys` e Instruments su macOS danno una scomposizione layer per layer. `benchmark_app` (OpenVINO) e `trtexec` (TensorRT) danno numeri standalone da riga di comando.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-edge-deployment-planner.md` — un prompt che sceglie backbone, strategia di quantizzazione e runtime dati il dispositivo di destinazione e lo SLA di latenza.
- `outputs/skill-latency-profiler.md` — una skill che scrive uno script completo di benchmark della latenza con warmup, sincronizzazione, percentili e tracciamento della memoria.

## Esercizi

1. **(Facile)** Misura la latenza p50 di `resnet18`, `mobilenet_v3_small`, `efficientnet_v2_s` e `convnext_tiny` a 224x224 su CPU. Riporta la tabella e individua quale architettura ha la migliore accuratezza per ms.
2. **(Media)** Applica la quantizzazione statica post-training a `mobilenet_v3_small`. Riporta latenza FP32 vs INT8 e perdita di accuratezza su un sottoinsieme di test di CIFAR-10 o simile.
3. **(Difficile)** Esporta `convnext_tiny` in ONNX, eseguilo con `onnxruntime` usando `CPUExecutionProvider` e confronta la latenza con la baseline PyTorch eager. Individua il primo layer in cui ONNX Runtime è più veloce e spiega perché.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Latenza | "Quanto è veloce" | Tempo dall'input all'output; percentili p50/p95/p99, non la media |
| FLOPs | "La dimensione del modello" | Operazioni in virgola mobile per forward pass; proxy approssimativo del costo di calcolo |
| Quantizzazione INT8 | "8 bit" | Sostituire pesi/attivazioni FP32 con interi a 8 bit; ~4x più piccolo, 2-4x più veloce |
| PTQ | "Quantizzazione post-training" | Quantizzare un modello addestrato senza riaddestrarlo; facile, di solito basta |
| QAT | "Addestramento consapevole della quantizzazione" | Simulare la quantizzazione durante l'addestramento; migliore accuratezza, richiede dati etichettati |
| ONNX | "Il formato neutrale" | Formato di scambio dei modelli supportato da ogni runtime di inferenza mainstream |
| TensorRT | "Il compilatore NVIDIA" | Compila ONNX in un engine ottimizzato per GPU NVIDIA |
| Distillazione | "Teacher -> student" | Addestrare un piccolo modello a imitare i logit di uno grande; recupera gran parte dell'accuratezza persa |

## Letture consigliate

- [EfficientNet (Tan & Le, 2019)](https://arxiv.org/abs/1905.11946) — scaling composto per architetture efficienti
- [MobileNetV3 (Howard et al., 2019)](https://arxiv.org/abs/1905.02244) — architettura mobile-first con h-swish e squeeze-excite
- [Accelerating Inference Up to 6x Faster in PyTorch with Torch-TensorRT (NVIDIA)](https://developer.nvidia.com/blog/accelerating-inference-up-to-6x-faster-in-pytorch-with-torch-tensorrt/) — come ottenere davvero i numeri di throughput del paper
- [ONNX Runtime docs](https://onnxruntime.ai/docs/) — quantizzazione, ottimizzazione del grafo, scelta dei provider
