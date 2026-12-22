# Configurazione della GPU e cloud

> Addestrare su CPU va bene per imparare. Addestrare sul serio richiede una GPU.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 0, Lesson 01
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Verificare la disponibilità di una GPU locale con `nvidia-smi` e con l'API CUDA di PyTorch
- Configurare Google Colab con una GPU T4 per esperimenti gratuiti nel cloud
- Fare il benchmark della moltiplicazione tra matrici su CPU e su GPU e misurare l'accelerazione
- Stimare il modello più grande che entra nella tua VRAM usando la regola pratica per fp16

## Il problema

La maggior parte delle lezioni delle fasi 1-3 gira senza problemi su CPU. Ma quando inizi ad addestrare CNN, transformer o LLM (dalla fase 4 in poi), ti serve l'accelerazione della GPU. Un ciclo di addestramento che su CPU richiede 8 ore, su GPU ne richiede 10 minuti.

Hai tre opzioni: GPU locale, GPU nel cloud o Google Colab (gratuito).

## Il concetto

```
Your options:

1. Local NVIDIA GPU
   Cost: $0 (you already have it)
   Setup: Install CUDA + cuDNN
   Best for: Regular use, large datasets

2. Google Colab (free tier)
   Cost: $0
   Setup: None
   Best for: Quick experiments, no GPU at home

3. Cloud GPU (Lambda, RunPod, Vast.ai)
   Cost: $0.20-2.00/hr
   Setup: SSH + install
   Best for: Serious training, large models
```

```figure
s0-gpu-dispatch
```

## Costruiscilo

### Opzione 1: GPU NVIDIA locale

Controlla se ne hai una:

```bash
nvidia-smi
```

Installa PyTorch con CUDA. Su Linux la wheel predefinita include già CUDA. Su Windows, copia il comando per CUDA dal selettore su pytorch.org.

```bash
pip install torch torchvision torchaudio
```

Poi controlla che PyTorch veda la GPU:

```python
import torch

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

### Opzione 2: Google Colab

1. Vai su [colab.research.google.com](https://colab.research.google.com)
2. Runtime > Cambia tipo di runtime > GPU T4
3. Esegui `!nvidia-smi` per verificare

Carica i notebook di questo corso direttamente su Colab.

### Opzione 3: GPU nel cloud

Per Lambda Labs, RunPod o Vast.ai:

```bash
ssh user@your-gpu-instance

pip install torch torchvision torchaudio
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

### Niente GPU? Nessun problema.

La maggior parte delle lezioni funziona su CPU. Quelle che richiedono una GPU lo dicono esplicitamente e includono i link a Colab.

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {device}")
```

## Costruiscilo: benchmark GPU contro CPU

```python
import torch
import time

size = 5000

a_cpu = torch.randn(size, size)
b_cpu = torch.randn(size, size)

start = time.time()
c_cpu = a_cpu @ b_cpu
cpu_time = time.time() - start
print(f"CPU: {cpu_time:.3f}s")

if torch.cuda.is_available():
    a_gpu = a_cpu.to("cuda")
    b_gpu = b_cpu.to("cuda")

    torch.cuda.synchronize()
    start = time.time()
    c_gpu = a_gpu @ b_gpu
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    print(f"GPU: {gpu_time:.3f}s")
    print(f"Speedup: {cpu_time / gpu_time:.0f}x")
```

## Esercizi

1. Esegui il benchmark qui sopra e confronta i tempi di CPU e GPU
2. Se non hai una GPU, eseguilo su Google Colab e confronta
3. Controlla quanta memoria GPU hai e stima il modello più grande che ci puoi far stare (regola pratica: 2 byte per parametro in fp16)

### Suggerimenti

**Esercizio 1.** Esegui il codice della sezione Costruiscilo così com'è, poi annota il tempo della CPU, il tempo della GPU e la riga dello speedup. Eseguilo una seconda volta: la prima esecuzione su GPU include il costo di avvio, quindi i numeri da confrontare sono quelli della seconda.

**Esercizio 2.** In Colab, seleziona Runtime > Cambia tipo di runtime > GPU, poi incolla il benchmark in una cella. Prima esegui `!nvidia-smi` in un'altra cella: deve mostrare il nome di una GPU, altrimenti il risultato del benchmark non ha significato.

**Esercizio 3.** Leggi la memoria totale con `torch.cuda.get_device_properties(0).total_memory / 1e9`, come in `code/gpu_check.py`. Dividi la memoria in byte per 2 per ottenere il numero di parametri in fp16, poi tieniti un margine, perché anche le attivazioni e il contesto CUDA occupano memoria.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| CUDA | "Programmazione GPU" | La piattaforma di calcolo parallelo di NVIDIA che ti permette di eseguire codice sulla GPU |
| VRAM | "Memoria della GPU" | La RAM video sulla GPU, separata dalla RAM di sistema. Limita la dimensione del modello. |
| fp16 | "Mezza precisione" | Virgola mobile a 16 bit: usa metà della memoria di fp32 con una perdita di accuratezza minima |
| Tensor Core | "Hardware veloce per le matrici" | Core GPU specializzati nella moltiplicazione tra matrici, da 4 a 8 volte più veloci dei core normali |
