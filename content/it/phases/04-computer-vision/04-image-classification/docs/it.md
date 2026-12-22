# Classificazione di immagini

> Un classificatore è una funzione dai pixel a una distribuzione di probabilità sulle classi. Tutto il resto è impianto.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 2 Lesson 09 (Model Evaluation), Phase 3 Lesson 10 (Mini Framework), Phase 4 Lesson 03 (CNNs)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Costruire una pipeline completa di classificazione di immagini su CIFAR-10: dataset, augmentation, modello, training loop, valutazione
- Spiegare il ruolo di ogni componente (dataloader, loss, ottimizzatore, scheduler, augmentation) e prevedere come si manifesta nella curva della loss il malfunzionamento di ciascuno
- Implementare da zero mixup, cutout e label smoothing e giustificare quando vale la pena aggiungere ciascuno
- Leggere una matrice di confusione e una tabella di precision/recall per classe per diagnosticare i problemi del dataset e del modello oltre l'accuratezza aggregata

## Il problema

Ogni compito di visione che va in produzione si riduce, a un certo livello, alla classificazione di immagini. Il rilevamento classifica regioni. La segmentazione classifica pixel. Il retrieval ordina per similarità rispetto ai centroidi delle classi. Fare bene la classificazione (il ciclo sul dataset, la policy di augmentation, la loss, la valutazione) è la competenza che si trasferisce a ogni altro compito della fase.

La maggior parte dei bug di classificazione non sta nel modello. Vive nella pipeline: una normalizzazione sbagliata, un training set non rimescolato, un'augmentation che distorce le etichette, uno split di validazione contaminato dai dati di addestramento, un learning rate che diverge in silenzio dopo l'epoch 30. Una CNN che con una configurazione corretta raggiungerebbe il 93% su CIFAR-10 con una configurazione rotta ottiene di solito il 70-75%, e la curva della loss sembra plausibile per tutto il tempo.

Questa lezione collega a mano l'intera pipeline, così che ogni parte sia ispezionabile. Non userai nulla di `torchvision.datasets` che possa nascondere un bug.

## Il concetto

### La pipeline di classificazione

```mermaid
flowchart LR
    A["Dataset<br/>(images + labels)"] --> B["Augment<br/>(random transforms)"]
    B --> C["Normalise<br/>(mean/std)"]
    C --> D["DataLoader<br/>(batch + shuffle)"]
    D --> E["Model<br/>(CNN)"]
    E --> F["Logits<br/>(N, C)"]
    F --> G["Cross-entropy loss"]
    F --> H["Argmax<br/>at eval"]
    G --> I["Backward"]
    I --> J["Optimizer step"]
    J --> K["Scheduler step"]
    K --> E

    style A fill:#dbeafe,stroke:#2563eb
    style E fill:#fef3c7,stroke:#d97706
    style G fill:#fecaca,stroke:#dc2626
    style H fill:#dcfce7,stroke:#16a34a
```

Ogni riga di questo ciclo è un posto dove può nascondersi un bug. La cross-entropy prende logit grezzi, non output della softmax, quindi qualsiasi `model(x).softmax()` prima della loss calcola in silenzio il gradiente sbagliato. Le augmentation si applicano solo agli input, non alle etichette, tranne il mixup, che mescola entrambi. `optimizer.zero_grad()` deve avvenire una volta per passo; saltarlo accumula i gradienti e sembra un learning rate follemente instabile. Ognuno di questi bug appiattisce la curva di apprendimento senza sollevare alcun errore.

### Cross-entropy, logit e softmax

Un classificatore produce `C` numeri per immagine chiamati logit. Applicare la softmax li converte in una distribuzione di probabilità:

```math
\mathop{\mathrm{softmax}}(z)_i = \frac{\exp(z_i)}{\sum_j \exp(z_j)}
```

La cross-entropy misura la log-probabilità negativa della classe corretta:

```math
\begin{aligned}
\mathrm{CE}(z, y) &= -\log\left( \mathop{\mathrm{softmax}}(z)_y \right) \\
&= -z_y + \log\left( \sum_j \exp(z_j) \right)
\end{aligned}
```

La forma a destra è quella numericamente stabile (log-sum-exp). `nn.CrossEntropyLoss` di PyTorch fonde softmax + NLL in un'unica operazione e prende direttamente i logit grezzi. Applicare tu stesso la softmax prima è quasi sempre un bug: calcoli $\log(\mathop{\mathrm{softmax}}(\mathop{\mathrm{softmax}}(z)))$, una quantità priva di significato.

### Perché l'augmentation funziona

Una CNN ha un bias induttivo per la traslazione (dalla condivisione dei pesi) ma nessuna invarianza incorporata a ritagli, ribaltamenti, variazioni di colore od occlusioni. L'unico modo per insegnarle quelle invarianze è mostrarle pixel che le mettano alla prova. Ogni trasformazione casuale durante l'addestramento è un modo di dire: "queste due immagini hanno la stessa etichetta; impara le feature che ignorano la differenza".

```
Original crop:  "dog facing left"
Flip:           "dog facing right"       <- same label, different pixels
Rotate(+15):    "dog, slight tilt"
Colour jitter:  "dog in warmer light"
RandomErasing:  "dog with patch missing"
```

La regola: l'augmentation deve preservare l'etichetta. Cutout e rotazione su una cifra possono trasformare un "6" in un "9"; per quel dataset usi intervalli di rotazione più piccoli e scegli augmentation che rispettino le invarianze specifiche delle cifre.

### Mixup e cutmix

L'augmentation ordinaria trasforma i pixel ma mantiene le etichette one-hot. **Mixup** e **cutmix** rompono questa regola interpolando entrambi.

```
Mixup:
  lambda ~ Beta(a, a)
  x = lambda * x_i + (1 - lambda) * x_j
  y = lambda * y_i + (1 - lambda) * y_j

Cutmix:
  paste a random rectangle of x_j into x_i
  y = area-weighted mix of y_i and y_j
```

Perché aiuta: il modello smette di memorizzare target one-hot a punta e impara a interpolare tra le classi. La loss di addestramento sale, l'accuratezza sul test sale. È l'upgrade di robustezza più economico in assoluto per qualsiasi classificatore.

### Label smoothing

Un cugino del mixup. Invece di addestrare contro `[0, 0, 1, 0, 0]`, si addestra contro `[eps/C, eps/C, 1-eps+eps/C, eps/C, eps/C]` per un piccolo `eps` come 0.1 (il target one-hot mescolato con una distribuzione uniforme, in modo che la somma resti 1). Impedisce al modello di produrre logit arbitrariamente netti e migliora la calibrazione a costo quasi nullo. È integrato in `nn.CrossEntropyLoss(label_smoothing=0.1)` da PyTorch 1.10.

### Valutazione oltre l'accuratezza

L'accuratezza aggregata nasconde lo sbilanciamento. Un classificatore binario 90-10 che predice sempre la classe maggioritaria ottiene il 90%. Gli strumenti che ti dicono davvero cosa sta succedendo:

- **Accuratezza per classe** — un numero per classe; fa emergere subito le categorie che rendono meno.
- **Matrice di confusione** — griglia $C \times C$ con riga $i$ colonna $j$ = numero di elementi di classe vera $i$ predetti come classe $j$; la diagonale è corretta, fuori diagonale è dove vive il tuo modello.
- **Top-1 / Top-5** — indica se la classe corretta è tra le prime 1 o 5 predizioni; il Top-5 conta per ImageNet perché classi come "Norwich terrier" contro "Norfolk terrier" sono davvero ambigue.
- **Calibrazione (ECE)** — una predizione con confidenza 0.8 è giusta l'80% delle volte? Le reti moderne sono sistematicamente troppo sicure di sé; si corregge con temperature scaling o label smoothing.

```figure
receptive-field
```

## Costruiscilo

### Passo 1: un dataset sintetico deterministico

CIFAR-10 sta su disco. Per rendere questa lezione riproducibile e veloce costruiamo un dataset sintetico che somiglia a CIFAR: immagini RGB 32x32 con una struttura specifica per classe che il modello deve imparare. Esattamente la stessa pipeline funziona senza modifiche sul vero CIFAR-10.

```python
import numpy as np
import torch
from torch.utils.data import Dataset


def synthetic_cifar(num_per_class=1000, num_classes=10, seed=0):
    rng = np.random.default_rng(seed)
    X = []
    Y = []
    for c in range(num_classes):
        centre = rng.uniform(0, 1, (3,))
        freq = 2 + c
        for _ in range(num_per_class):
            yy, xx = np.meshgrid(np.linspace(0, 1, 32), np.linspace(0, 1, 32), indexing="ij")
            r = np.sin(xx * freq) * 0.5 + centre[0]
            g = np.cos(yy * freq) * 0.5 + centre[1]
            b = (xx + yy) * 0.5 * centre[2]
            img = np.stack([r, g, b], axis=-1)
            img += rng.normal(0, 0.08, img.shape)
            img = np.clip(img, 0, 1)
            X.append(img.astype(np.float32))
            Y.append(c)
    X = np.stack(X)
    Y = np.array(Y)
    idx = rng.permutation(len(X))
    return X[idx], Y[idx]


class ArrayDataset(Dataset):
    def __init__(self, X, Y, transform=None):
        self.X = X
        self.Y = Y
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        img = self.X[i]
        if self.transform is not None:
            img = self.transform(img)
        img = torch.from_numpy(img).permute(2, 0, 1)
        return img, int(self.Y[i])
```

Ogni classe ha la sua palette di colori e il suo pattern di frequenza, più rumore gaussiano per costringere il modello a imparare il segnale invece di memorizzare i pixel. Dieci classi, mille immagini ciascuna, permutate.

### Passo 2: normalizzazione e augmentation

Le due trasformazioni che ogni pipeline di visione ha.

```python
def standardize(mean, std):
    mean = np.array(mean, dtype=np.float32)
    std = np.array(std, dtype=np.float32)
    def _fn(img):
        return (img - mean) / std
    return _fn


def random_hflip(p=0.5):
    def _fn(img):
        if np.random.random() < p:
            return img[:, ::-1, :].copy()
        return img
    return _fn


def random_crop(pad=4):
    def _fn(img):
        h, w = img.shape[:2]
        padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        y = np.random.randint(0, 2 * pad)
        x = np.random.randint(0, 2 * pad)
        return padded[y:y + h, x:x + w, :]
    return _fn


def compose(*fns):
    def _fn(img):
        for fn in fns:
            img = fn(img)
        return img
    return _fn
```

Applica un padding a riflessione prima del ritaglio, non a zeri, perché i bordi neri sono un segnale che il modello imparerebbe a ignorare in modo non utile.

### Passo 3: Mixup

Mescola due immagini e due etichette dentro il passo di addestramento. Implementato come trasformazione di batch, così vive accanto al forward pass invece che dentro il dataset.

```python
def mixup_batch(x, y, num_classes, alpha=0.2):
    if alpha <= 0:
        return x, torch.nn.functional.one_hot(y, num_classes).float()
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    x_mixed = lam * x + (1 - lam) * x[idx]
    y_onehot = torch.nn.functional.one_hot(y, num_classes).float()
    y_mixed = lam * y_onehot + (1 - lam) * y_onehot[idx]
    return x_mixed, y_mixed


def soft_cross_entropy(logits, soft_targets):
    log_probs = torch.log_softmax(logits, dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()
```

`soft_cross_entropy` è la cross-entropy rispetto a una distribuzione di etichette soft. Si riduce al solito caso one-hot quando il target è esattamente one-hot.

### Passo 4: il training loop

La ricetta completa: un passaggio sui dati, gradienti una volta per batch, scheduler fatto avanzare una volta per epoch.

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

def train_one_epoch(model, loader, optimizer, device, num_classes, use_mixup=True):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if use_mixup:
            x_m, y_soft = mixup_batch(x, y, num_classes)
            logits = model(x_m)
            loss = soft_cross_entropy(logits, y_soft)
        else:
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y, label_smoothing=0.1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * x.size(0)
        total += x.size(0)
        # Training accuracy vs the un-mixed labels `y` is only an approximation
        # when mixup is on (the model saw soft targets, not y). Treat it as a
        # rough progress signal; rely on val accuracy for real performance.
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            correct += (pred == y).sum().item()
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    total, correct = 0, 0
    loss_sum = 0.0
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        pred = logits.argmax(dim=-1)
        for t, p in zip(y.cpu(), pred.cpu()):
            cm[t, p] += 1
        loss_sum += loss.item() * x.size(0)
        total += x.size(0)
        correct += (pred == y).sum().item()
    return loss_sum / total, correct / total, cm
```

Cinque invarianti da controllare ogni volta che scrivi un training loop:

1. `model.train()` prima dell'addestramento, `model.eval()` prima della valutazione: cambia il comportamento di dropout e batchnorm.
2. `.zero_grad()` prima di `.backward()`.
3. `.item()` quando accumuli le metriche, così nulla tiene in vita il grafo computazionale.
4. `@torch.no_grad()` durante la valutazione: risparmia memoria e tempo e previene incidenti sottili.
5. Argmax sui logit grezzi, non sulla softmax: stesso risultato, un'operazione in meno.

### Passo 5: mettere tutto insieme

Usa la `TinyResNet` della lezione precedente, addestra per qualche epoch, valuta.

```python
from main import synthetic_cifar, ArrayDataset
from main import standardize, random_hflip, random_crop, compose
from main import mixup_batch, soft_cross_entropy
from main import train_one_epoch, evaluate
# TinyResNet comes from the previous lesson (03-cnns-lenet-to-resnet).
# Adjust the import path to wherever you stored the previous lesson's code.
from cnns_lenet_to_resnet import TinyResNet  # example placeholder

X, Y = synthetic_cifar(num_per_class=500)
split = int(0.9 * len(X))
X_train, Y_train = X[:split], Y[:split]
X_val, Y_val = X[split:], Y[split:]

mean = [0.5, 0.5, 0.5]
std = [0.25, 0.25, 0.25]
train_tf = compose(random_hflip(), random_crop(pad=4), standardize(mean, std))
eval_tf = standardize(mean, std)

train_ds = ArrayDataset(X_train, Y_train, transform=train_tf)
val_ds = ArrayDataset(X_val, Y_val, transform=eval_tf)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = TinyResNet(num_classes=10).to(device)
optimizer = SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
scheduler = CosineAnnealingLR(optimizer, T_max=10)

for epoch in range(10):
    tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device, 10, use_mixup=True)
    va_loss, va_acc, _ = evaluate(model, val_loader, device, 10)
    scheduler.step()
    print(f"epoch {epoch:2d}  lr {scheduler.get_last_lr()[0]:.4f}  "
          f"train {tr_loss:.3f}/{tr_acc:.3f}  val {va_loss:.3f}/{va_acc:.3f}")
```

Sul dataset sintetico si arriva a un'accuratezza di validazione quasi perfetta entro cinque epoch, ed è questo il punto: la pipeline è corretta, il modello può imparare ciò che è apprendibile. Sostituisci il dataset con il vero CIFAR-10 e lo stesso ciclo si addestra fino a ~90% senza modifiche.

### Passo 6: leggere la matrice di confusione

L'accuratezza da sola non ti dice mai dove il modello sbaglia. La matrice di confusione sì.

```python
def print_confusion(cm, labels=None):
    c = cm.shape[0]
    labels = labels or [str(i) for i in range(c)]
    print(f"{'':>6}" + "".join(f"{l:>5}" for l in labels))
    for i in range(c):
        row = cm[i].tolist()
        print(f"{labels[i]:>6}" + "".join(f"{v:>5}" for v in row))
    print()
    tp = cm.diag().float()
    fp = cm.sum(dim=0).float() - tp
    fn = cm.sum(dim=1).float() - tp
    prec = tp / (tp + fp).clamp_min(1)
    rec = tp / (tp + fn).clamp_min(1)
    f1 = 2 * prec * rec / (prec + rec).clamp_min(1e-9)
    for i in range(c):
        print(f"{labels[i]:>6}  prec {prec[i]:.3f}  rec {rec[i]:.3f}  f1 {f1[i]:.3f}")

_, _, cm = evaluate(model, val_loader, device, 10)
print_confusion(cm)
```

Le righe sono le classi vere, le colonne le predizioni. Un gruppo di conteggi fuori diagonale tra le classi 3 e 5 significa che il modello confonde quelle due e ti dà un punto di partenza per una raccolta dati mirata o per un'augmentation specifica per classe.

## Usalo

`torchvision` racchiude tutto quanto sopra in componenti idiomatici. Per il vero CIFAR-10 la pipeline completa sono quattro righe più un training loop.

```python
from torchvision.datasets import CIFAR10
from torchvision.transforms import Compose, RandomCrop, RandomHorizontalFlip, ToTensor, Normalize

mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)
train_tf = Compose([
    RandomCrop(32, padding=4, padding_mode="reflect"),
    RandomHorizontalFlip(),
    ToTensor(),
    Normalize(mean, std),
])
eval_tf = Compose([ToTensor(), Normalize(mean, std)])

train_ds = CIFAR10(root="./data", train=True,  download=True, transform=train_tf)
val_ds   = CIFAR10(root="./data", train=False, download=True, transform=eval_tf)
```

Due cose da notare: media e deviazione standard sono **specifiche del dataset** (calcolate sul training set di CIFAR-10, non su ImageNet) e il padding a riflessione è la policy di ritaglio predefinita nella community. Copiare e incollare qui le statistiche di ImageNet è una perdita di circa l'1% di accuratezza che nessuno nota finché qualcuno non fa il profiling del modello.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-classifier-pipeline-auditor.md` — un prompt che controlla uno script di addestramento rispetto ai cinque invarianti sopra e segnala la prima violazione.
- `outputs/skill-classification-diagnostics.md` — una skill che, data una matrice di confusione e un elenco di nomi di classi, riassume i fallimenti per classe e propone la singola correzione di maggior impatto.

## Esercizi

1. **(Facile)** Addestra lo stesso modello con e senza mixup per cinque epoch sul dataset sintetico. Traccia il grafico della loss di train e di val per entrambi. Spiega perché la loss di addestramento con mixup è più alta ma l'accuratezza di validazione è simile o migliore.
2. **(Medio)** Implementa Cutout (azzera un quadrato 8x8 casuale in ogni immagine di addestramento) ed esegui un'ablazione contro: nessuna augmentation, hflip+crop, hflip+crop+cutout, hflip+crop+mixup. Riporta l'accuratezza di validazione di ciascuna.
3. **(Difficile)** Costruisci una pipeline CIFAR-100 (100 classi, stessa dimensione di input) e riproduci un addestramento di ResNet-34 entro l'1% dall'accuratezza pubblicata. Extra: esplora tre learning rate e due weight decay, registra su un CSV locale, produci la tabella finale delle principali confusioni dalla matrice di confusione.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Logits | "Output grezzi" | Il vettore pre-softmax di C numeri per immagine; la cross-entropy si aspetta questi, non i valori passati per la softmax |
| Cross-entropy | "La loss" | Log-probabilità negativa della classe corretta; combina log-softmax e NLL in un'unica operazione stabile |
| DataLoader | "Il creatore di batch" | Avvolge un dataset con shuffling, batching e (opzionalmente) caricamento multi-worker; si becca la colpa di metà dei bug di addestramento |
| Augmentation | "Trasformazioni casuali" | Qualsiasi trasformazione a livello di pixel in fase di addestramento che preservi l'etichetta; insegna invarianze che la CNN non ha nativamente |
| Mixup / Cutmix | "Mescola due immagini" | Fonde sia gli input sia le etichette così che il classificatore impari interpolazioni fluide invece di confini netti |
| Label smoothing | "Target più morbidi" | Sostituisce il one-hot con (1-eps+eps/C, eps/C, ...); migliora la calibrazione e aumenta leggermente l'accuratezza |
| Top-k accuracy | "Top-5" | La classe corretta è tra le k predizioni a probabilità più alta; usata su dataset con classi davvero ambigue |
| Confusion matrix | "Dove vivono gli errori" | Tabella C x C in cui la voce (i, j) conta le immagini di classe vera i predette come j; la diagonale è giusta, fuori diagonale ti dice cosa correggere |

## Letture consigliate

- [CS231n: Training Neural Networks](https://cs231n.github.io/neural-networks-3/) — ancora il giro più chiaro della pipeline di addestramento, in una sola pagina
- [Bag of Tricks for Image Classification (He et al., 2019)](https://arxiv.org/abs/1812.01187) — tutti i piccoli trucchi che insieme aggiungono il 3-4% all'accuratezza di ResNet su ImageNet
- [mixup: Beyond Empirical Risk Minimization (Zhang et al., 2017)](https://arxiv.org/abs/1710.09412) — il paper originale sul mixup; tre pagine di teoria più esperimenti convincenti
- [Why temperature scaling matters (Guo et al., 2017)](https://arxiv.org/abs/1706.04599) — il paper che ha dimostrato che le reti moderne sono mal calibrate e le ha corrette con un unico parametro scalare
