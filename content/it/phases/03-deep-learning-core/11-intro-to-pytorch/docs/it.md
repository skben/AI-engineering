# Introduzione a PyTorch

> Hai costruito il motore partendo da pistoni e albero motore. Ora impara quello che guidano davvero tutti.

**Type:** Build
**Languages:** Python
**Prerequisites:** Lesson 03.10 (Build Your Own Mini Framework)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Costruire e addestrare reti neurali con nn.Module, nn.Sequential e l'autograd di PyTorch
- Usare i tensori di PyTorch, l'accelerazione GPU e il training loop standard (zero_grad, forward, loss, backward, step)
- Convertire i componenti del tuo mini framework scritto da zero nei loro equivalenti PyTorch
- Misurare e confrontare la velocità di addestramento tra il tuo framework in puro Python e PyTorch sullo stesso compito

## Il problema

Hai un mini framework funzionante. Layer lineari, ReLU, dropout, batch norm, Adam, un DataLoader, un training loop. Addestra una rete a 4 layer su un problema di classificazione di cerchi in puro Python.

È anche 500 volte più lento di PyTorch sullo stesso problema.

Il tuo mini framework elabora un campione alla volta con cicli Python annidati. PyTorch invia le stesse operazioni a kernel C++/CUDA ottimizzati che girano su GPU. Su una singola NVIDIA A100, PyTorch addestra una ResNet-50 (25.6M parametri) su ImageNet (1.28M immagini) in circa 6 ore. Il tuo framework impiegherebbe circa 3.000 ore sullo stesso compito, sempre che non finisca prima la memoria.

La velocità non è l'unico divario. Il tuo framework non ha supporto GPU. Non ha differenziazione automatica: hai scritto a mano backward() per ogni module. Non ha serializzazione. Non ha addestramento distribuito. Non ha mixed precision. Non c'è modo di fare il debug del flusso dei gradienti senza istruzioni print.

PyTorch colma tutte queste lacune. E lo fa mantenendo lo stesso identico modello mentale che hai già costruito: Module, forward(), parameters(), backward(), optimizer.step(). I concetti si trasferiscono uno a uno. La sintassi è quasi identica. La differenza è che PyTorch nasconde dietro la stessa interfaccia che hai progettato da zero un decennio di ingegneria dei sistemi.

## Il concetto

### Perché ha vinto PyTorch

Nel 2015 TensorFlow richiedeva di definire un grafo di calcolo statico prima di eseguire qualsiasi cosa. Costruivi il grafo, lo compilavi, poi ci facevi passare i dati. Il debug significava fissare visualizzazioni di grafi. Cambiare l'architettura significava ricostruire il grafo da zero.

PyTorch è nato nel 2017 con una filosofia diversa: l'eager execution. Scrivi Python. Viene eseguito subito. `y = model(x)` calcola davvero y in quel momento, non "aggiunge un nodo a un grafo che calcolerà y più tardi". Questo significava che gli strumenti di debug standard di Python funzionavano. print() funzionava. pdb funzionava. Gli if/else nel forward pass funzionavano.

Nel 2020 il mercato si era espresso. La quota di PyTorch nei paper di ricerca sul ML è passata dal 7% (2017) a oltre il 75% (2022). Meta, Google DeepMind, OpenAI, Anthropic e Hugging Face usano tutte PyTorch come framework principale. TensorFlow 2.x ha adottato l'eager execution in risposta, un'ammissione tacita che il design di PyTorch era quello giusto.

La lezione: l'esperienza di sviluppo si accumula. Un framework più lento del 10% ma più veloce del 50% da debuggare vince sempre.

### Tensori

Un tensore è un array multidimensionale con tre proprietà fondamentali: shape, dtype e device.

```python
import torch

x = torch.zeros(3, 4)           # shape: (3, 4), dtype: float32, device: cpu
x = torch.randn(2, 3, 224, 224) # batch of 2 RGB images, 224x224
x = torch.tensor([1, 2, 3])     # from a Python list
```

La **shape** è la dimensionalità. Uno scalare ha shape (), un vettore (n,), una matrice (m, n), un batch di immagini (batch, channels, height, width).

Il **dtype** controlla precisione e memoria.

| dtype | Bit | Intervallo | Caso d'uso |
|-------|------|-------|----------|
| float32 | 32 | ~7 cifre decimali | Addestramento di default |
| float16 | 16 | ~3.3 cifre decimali | Mixed precision |
| bfloat16 | 16 | Stesso intervallo di float32, meno precisione | Addestramento di LLM |
| int8 | 8 | da -128 a 127 | Inferenza quantizzata |

Il **device** determina dove avviene il calcolo.

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.randn(3, 4, device=device)
x = x.to("cuda")
x = x.cpu()
```

Ogni operazione richiede che tutti i tensori siano sullo stesso device. È l'errore PyTorch n. 1 in cui incappano i principianti: `RuntimeError: Expected all tensors to be on the same device`. Lo risolvi spostando tutto sullo stesso device prima del calcolo.

Il **reshaping** costa tempo costante: cambia i metadati, non i dati.

```python
x = torch.randn(2, 3, 4)
x.view(2, 12)      # reshape to (2, 12) -- must be contiguous
x.reshape(6, 4)    # reshape to (6, 4) -- works always
x.permute(2, 0, 1) # reorder dimensions
x.unsqueeze(0)     # add dimension: (1, 2, 3, 4)
x.squeeze()        # remove size-1 dimensions
```

### Autograd

Il tuo mini framework richiedeva di implementare backward() per ogni module. PyTorch no. Registra ogni operazione sui tensori in un grafo aciclico orientato (il grafo computazionale) e poi lo percorre al contrario per calcolare i gradienti in automatico.

```mermaid
graph LR
    x["x (leaf)"] --> mul["*"]
    w["w (leaf, requires_grad)"] --> mul
    mul --> add["+"]
    b["b (leaf, requires_grad)"] --> add
    add --> loss["loss"]
    loss --> |".backward()"| add
    add --> |"grad"| b
    add --> |"grad"| mul
    mul --> |"grad"| w
```

La differenza chiave rispetto al tuo framework: PyTorch usa l'autodiff basato su nastro (tape). Ogni operazione viene aggiunta a un "nastro" durante il forward pass. Chiamare `.backward()` riavvolge il nastro al contrario.

```python
x = torch.randn(3, requires_grad=True)
y = x ** 2 + 3 * x
z = y.sum()
z.backward()
print(x.grad)  # dz/dx = 2x + 3
```

Tre regole dell'autograd:

1. Solo i tensori foglia (leaf) con `requires_grad=True` accumulano gradienti
2. I gradienti si accumulano per default: chiama `optimizer.zero_grad()` prima di ogni backward pass
3. `torch.no_grad()` disabilita il tracciamento dei gradienti (da usare durante la valutazione)

### nn.Module

`nn.Module` è la classe base di ogni componente di rete neurale in PyTorch. Hai già costruito questa astrazione nella Lezione 10. La versione di PyTorch aggiunge la registrazione automatica dei parametri, la scoperta ricorsiva dei module, la gestione dei device e la serializzazione tramite state dict.

```python
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x
```

Quando assegni un `nn.Module` o un `nn.Parameter` come attributo in `__init__`, PyTorch lo registra automaticamente. `model.parameters()` raccoglie ricorsivamente ogni parametro registrato. Per questo non devi mai raccogliere i pesi a mano come nel mini framework.

Blocchi costruttivi principali:

| Module | Cosa fa | Parametri |
|--------|-------------|------------|
| nn.Linear(in, out) | $Wx + b$ | in*out + out |
| nn.Conv2d(in_ch, out_ch, k) | Convoluzione 2D | in_ch*out_ch*k*k + out_ch |
| nn.BatchNorm1d(features) | Normalizza le attivazioni | 2 * features |
| nn.Dropout(p) | Azzeramento casuale | 0 |
| nn.ReLU() | $\max(0, x)$ | 0 |
| nn.GELU() | Gaussian error linear | 0 |
| nn.Embedding(vocab, dim) | Tabella di lookup | vocab * dim |
| nn.LayerNorm(dim) | Normalizzazione per campione | 2 * dim |

### Funzioni di loss e ottimizzatori

PyTorch include versioni pronte per la produzione di tutto ciò che hai costruito.

**Funzioni di loss** (da `torch.nn`):

| Loss | Compito | Input |
|------|------|-------|
| nn.MSELoss() | Regressione | Qualsiasi shape |
| nn.CrossEntropyLoss() | Classificazione multiclasse | Logit (non softmax) |
| nn.BCEWithLogitsLoss() | Classificazione binaria | Logit (non sigmoid) |
| nn.L1Loss() | Regressione (robusta) | Qualsiasi shape |
| nn.CTCLoss() | Allineamento di sequenze | Log-probabilità |

Nota: `CrossEntropyLoss` combina internamente `LogSoftmax` + `NLLLoss`. Passa i logit grezzi, non gli output della softmax. È un errore comune che produce gradienti sbagliati senza darti alcun avviso.

**Ottimizzatori** (da `torch.optim`):

| Ottimizzatore | Quando usarlo | LR tipico |
|-----------|-------------|-----------|
| SGD(params, lr, momentum) | CNN, pipeline ben calibrate | 0.01--0.1 |
| Adam(params, lr) | Punto di partenza di default | 1e-3 |
| AdamW(params, lr, weight_decay) | Transformer, fine-tuning | 1e-4--1e-3 |
| LBFGS(params) | Piccola scala, secondo ordine | 1.0 |

### Il training loop

Ogni training loop di PyTorch segue lo stesso pattern in 5 passi. Lo conosci già dalla Lezione 10.

```mermaid
sequenceDiagram
    participant D as DataLoader
    participant M as Model
    participant L as Loss fn
    participant O as Optimizer

    loop Each Epoch
        D->>M: batch = next(dataloader)
        M->>L: predictions = model(batch)
        L->>L: loss = criterion(predictions, targets)
        L->>M: loss.backward()
        O->>M: optimizer.step()
        O->>O: optimizer.zero_grad()
    end
```

Il pattern canonico:

```python
for epoch in range(num_epochs):
    model.train()
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
```

Cinque righe dentro il ciclo sui batch. Cinque righe che hanno addestrato GPT-4, Stable Diffusion e LLaMA. L'architettura cambia. I dati cambiano. Queste cinque righe no.

### Dataset e DataLoader

Il `Dataset` di PyTorch è una classe astratta con due metodi: `__len__` e `__getitem__`. Il `DataLoader` lo avvolge aggiungendo batching, shuffling e caricamento dati multi-processo.

```python
from torch.utils.data import Dataset, DataLoader

class MNISTDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]

loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4)
```

`num_workers=4` avvia 4 processi che caricano i dati in parallelo mentre la GPU si addestra sul batch corrente. Nei carichi limitati dal disco (immagini grandi, audio) questo da solo può raddoppiare la velocità di addestramento.

### Addestramento su GPU

Spostare un modello sulla GPU:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
```

Questo sposta ricorsivamente ogni parametro e buffer sulla GPU. Poi sposta ogni batch durante l'addestramento:

```python
inputs, targets = inputs.to(device), targets.to(device)
```

La **mixed precision** dimezza l'uso di memoria e raddoppia il throughput sulle GPU moderne (A100, H100, RTX 4090) eseguendo forward/backward in float16 e tenendo i pesi master in float32:

```python
from torch.amp import autocast, GradScaler

scaler = GradScaler()
for inputs, targets in loader:
    with autocast(device_type="cuda"):
        outputs = model(inputs)
        loss = criterion(outputs, targets)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
```

### Confronto: mini framework, PyTorch e JAX

| Caratteristica | Mini framework (L10) | PyTorch | JAX |
|---------|---------------------|---------|-----|
| Autodiff | backward() manuale | Autograd basato su tape | Trasformazioni funzionali |
| Esecuzione | Eager (cicli Python) | Eager (kernel C++) | Tracciata + compilata JIT |
| Supporto GPU | No | Sì (CUDA, ROCm, MPS) | Sì (CUDA, TPU) |
| Velocità (MLP su MNIST) | ~300s/epoch | ~0.5s/epoch | ~0.3s/epoch |
| Sistema di module | Classe Module personalizzata | nn.Module | Funzioni senza stato (Flax/Equinox) |
| Debug | print() | print(), pdb, breakpoint() | Più difficile (il tracing JIT rompe print) |
| Ecosistema | Nessuno | Hugging Face, Lightning, timm | Flax, Optax, Orbax |
| Curva di apprendimento | L'hai costruito tu | Moderata | Ripida (paradigma funzionale) |
| Uso in produzione | Problemi giocattolo | Meta, OpenAI, Anthropic, HF | Google DeepMind, Midjourney |

```figure
dropout-mask
```

## Costruiscilo

Un MLP a 3 layer addestrato su MNIST usando solo le primitive di PyTorch. Nessun wrapper di alto livello. Niente `torchvision.datasets`. Scarichiamo e analizziamo noi stessi i dati grezzi.

### Passo 1: caricare MNIST dai file grezzi

MNIST viene distribuito come 4 file gzip: immagini di training (60,000 x 28 x 28), etichette di training, immagini di test (10,000 x 28 x 28), etichette di test. Li scarichiamo e analizziamo il formato binario.

```python
import torch
import torch.nn as nn
import struct
import gzip
import urllib.request
import os

def download_mnist(path="./mnist_data"):
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]
    os.makedirs(path, exist_ok=True)
    for f in files:
        filepath = os.path.join(path, f)
        if not os.path.exists(filepath):
            urllib.request.urlretrieve(base_url + f, filepath)

def load_images(filepath):
    with gzip.open(filepath, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        data = f.read()
        images = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        images = images.reshape(num, rows * cols).float() / 255.0
    return images

def load_labels(filepath):
    with gzip.open(filepath, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        data = f.read()
        labels = torch.frombuffer(bytearray(data), dtype=torch.uint8).long()
    return labels
```

### Passo 2: definire il modello

Un MLP a 3 layer: 784 -> 256 -> 128 -> 10. Attivazioni ReLU. Dropout per la regolarizzazione. Niente batch norm per tenere le cose semplici.

```python
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)
```

Il layer di output produce 10 logit grezzi (uno per cifra). Niente softmax: la gestisce internamente `CrossEntropyLoss`.

Numero di parametri: $784 \cdot 256 + 256 + 256 \cdot 128 + 128 + 128 \cdot 10 + 10 = 235{,}146$. Minuscolo per gli standard moderni. GPT-2 small ne ha 124M. Questo si addestra in pochi secondi.

### Passo 3: training loop

Il pattern canonico forward-loss-backward-step.

```python
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total
```

Nota `torch.no_grad()` durante la valutazione. Disabilita l'autograd, riducendo l'uso di memoria e accelerando l'inferenza. Senza, PyTorch costruisce un grafo computazionale che non userai mai.

### Passo 4: collegare tutto

```python
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    download_mnist()
    train_images = load_images("./mnist_data/train-images-idx3-ubyte.gz")
    train_labels = load_labels("./mnist_data/train-labels-idx1-ubyte.gz")
    test_images = load_images("./mnist_data/t10k-images-idx3-ubyte.gz")
    test_labels = load_labels("./mnist_data/t10k-labels-idx1-ubyte.gz")

    train_dataset = torch.utils.data.TensorDataset(train_images, train_labels)
    test_dataset = torch.utils.data.TensorDataset(test_images, test_labels)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=64, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=256, shuffle=False
    )

    model = MNISTModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device}")
    print(f"Parameters: {num_params:,}")
    print(f"Train samples: {len(train_dataset):,}")
    print(f"Test samples: {len(test_dataset):,}")
    print()

    for epoch in range(10):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device
        )
        print(
            f"Epoch {epoch+1:2d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}"
        )

    torch.save(model.state_dict(), "mnist_mlp.pt")
    print(f"\nModel saved to mnist_mlp.pt")
    print(f"Final test accuracy: {test_acc:.4f}")
```

Output atteso dopo 10 epoch: ~97.8% di accuratezza sul test. Tempo di addestramento su CPU: ~30 secondi. Su GPU: ~5 secondi. Sul tuo mini framework con la stessa architettura: ~45 minuti.

## Usalo

### Confronto rapido: mini framework e PyTorch

| Mini framework (Lezione 10) | PyTorch |
|---------------------------|---------|
| `model = Sequential(Linear(784, 256), ReLU(), ...)` | `model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), ...)` |
| `pred = model.forward(x)` | `pred = model(x)` |
| `optimizer.zero_grad()` | `optimizer.zero_grad()` |
| `grad = criterion.backward()` then `model.backward(grad)` | `loss.backward()` |
| `optimizer.step()` | `optimizer.step()` |
| Nessuna GPU | `model.to("cuda")` |
| Backward manuale per ogni module | L'autograd gestisce tutto |

L'interfaccia è quasi identica. La differenza è tutto ciò che c'è sotto il cofano.

### Salvare e caricare i modelli

```python
torch.save(model.state_dict(), "model.pt")

model = MNISTModel()
model.load_state_dict(torch.load("model.pt", weights_only=True))
model.eval()
```

Salva sempre `state_dict()` (il dizionario dei parametri), non l'oggetto modello. Salvare l'oggetto modello usa pickle, che si rompe quando rifattorizzi il codice. Gli state dict sono portabili.

### Schedule del learning rate

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=10
)
for epoch in range(10):
    train_one_epoch(model, train_loader, criterion, optimizer, device)
    scheduler.step()
```

PyTorch include oltre 15 scheduler: StepLR, ExponentialLR, CosineAnnealingLR, OneCycleLR, ReduceLROnPlateau. Tutti si collegano alla stessa interfaccia dell'ottimizzatore.

## Mettilo in produzione

Questa lezione produce due artefatti:

- `outputs/prompt-pytorch-debugger.md` -- un prompt per diagnosticare i più comuni fallimenti di addestramento in PyTorch
- `outputs/skill-pytorch-patterns.md` -- un riferimento skill sui pattern di addestramento in PyTorch

## Esercizi

1. **Aggiungi la batch normalization.** Inserisci `nn.BatchNorm1d` dopo ogni layer lineare (prima dell'attivazione). Confronta accuratezza sul test e velocità di addestramento con la versione solo dropout. La batch norm dovrebbe raggiungere il 98%+ in meno epoch.

2. **Implementa un learning rate finder.** Addestra per un'epoch con un learning rate che cresce esponenzialmente (da 1e-7 a 1.0). Traccia il grafico loss contro LR. L'LR ottimale è appena prima che la loss inizi a salire. Usalo per scegliere un LR migliore per il modello MNIST.

3. **Porta su GPU con mixed precision.** Aggiungi `torch.amp.autocast` e `GradScaler` al training loop. Misura il throughput (campioni/secondo) con e senza mixed precision su GPU. Su una A100 aspettati uno speedup di ~2x.

4. **Costruisci un Dataset personalizzato.** Scarica Fashion-MNIST (stesso formato di MNIST ma con capi d'abbigliamento). Implementa una classe `FashionMNISTDataset(Dataset)` con `__getitem__` e `__len__`. Addestra lo stesso MLP e confronta l'accuratezza. Fashion-MNIST è più difficile: aspettati ~88% contro ~98%.

5. **Sostituisci Adam con SGD + momentum.** Addestra con `SGD(params, lr=0.01, momentum=0.9)`. Confronta le curve di convergenza. Poi aggiungi uno scheduler `CosineAnnealingLR` e verifica se SGD raggiunge Adam entro l'epoch 10.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Tensor | "Un array multidimensionale" | Un array tipizzato e consapevole del device, con il supporto alla differenziazione automatica integrato in ogni operazione |
| Autograd | "Backprop automatica" | Un sistema basato su tape che registra le operazioni durante il forward pass, poi le riavvolge al contrario per calcolare gradienti esatti |
| nn.Module | "Un layer" | La classe base di qualsiasi blocco di calcolo differenziabile: registra i parametri, supporta l'annidamento, gestisce le modalità train/eval |
| state_dict | "I pesi del modello" | Un OrderedDict che associa i nomi dei parametri ai tensori: la rappresentazione portabile e serializzabile di un modello addestrato |
| .backward() | "Calcola i gradienti" | Percorre il grafo computazionale al contrario, calcolando e accumulando i gradienti di ogni tensore foglia con requires_grad=True |
| .to(device) | "Sposta sulla GPU" | Trasferisce ricorsivamente tutti i parametri e i buffer sul device indicato (CPU, CUDA, MPS) |
| DataLoader | "La pipeline dei dati" | Un iteratore che raggruppa in batch, rimescola e, se serve, parallelizza il caricamento dei dati da un Dataset |
| Mixed precision | "Usa float16" | Addestrare con forward/backward in float16 per velocità, tenendo i pesi master in float32 per stabilità numerica |
| Eager execution | "Eseguilo subito" | Le operazioni vengono eseguite appena chiamate, non rimandate a una fase di compilazione successiva: la scelta di design che distingue PyTorch da TF 1.x |
| zero_grad | "Azzera i gradienti" | Impostare a zero tutti i gradienti dei parametri prima del backward pass successivo, perché PyTorch accumula i gradienti per default |

## Letture consigliate

- Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library" (2019) -- il paper originale che spiega i compromessi di design di PyTorch
- PyTorch Tutorials: "Learning PyTorch with Examples" (https://pytorch.org/tutorials/beginner/pytorch_with_examples.html) -- il percorso ufficiale dai tensori a nn.Module
- PyTorch Performance Tuning Guide (https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html) -- mixed precision, worker del DataLoader, pinned memory e altre ottimizzazioni per la produzione
- Horace He, "Making Deep Learning Go Brrrr" (https://horace.io/brrr_intro.html) -- perché l'addestramento su GPU è veloce, con strategie di ottimizzazione specifiche per PyTorch
