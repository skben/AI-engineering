# Transfer Learning & Fine-Tuning

> Qualcuno ha speso un milione di ore di GPU per insegnare a una rete che aspetto hanno bordi, texture e parti di oggetti. Dovresti prendere in prestito quelle feature prima di addestrare la tua rete.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 03 (CNNs), Phase 4 Lesson 04 (Image Classification)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Distinguere la feature extraction dal fine-tuning e scegliere quella giusta in base alla dimensione del dataset, alla distanza di dominio e al budget di calcolo
- Caricare un backbone preaddestrato, sostituire la sua testa di classificazione e addestrare solo la testa fino a una baseline funzionante in meno di 20 righe
- Sbloccare progressivamente i layer con learning rate discriminativi, in modo che le feature generiche iniziali ricevano aggiornamenti più piccoli di quelle finali, specifiche del task
- Diagnosticare i tre fallimenti più comuni: feature drift per un LR troppo alto sui blocchi sbloccati, collasso delle statistiche di BN su dataset minuscoli e catastrophic forgetting

## Il problema

Addestrare una ResNet-50 su ImageNet costa circa 2.000 ore di GPU. Pochissimi team hanno questo budget per ogni task che rilasciano. Quello che quasi ogni team mette davvero in produzione è un backbone preaddestrato con una nuova testa addestrata su poche centinaia o poche migliaia di immagini specifiche del task.

Non è una scorciatoia. Il primo blocco convoluzionale di qualsiasi CNN addestrata su ImageNet impara bordi e filtri simili a Gabor. I blocchi successivi imparano texture e semplici motivi. I blocchi centrali imparano parti di oggetti. I blocchi finali imparano combinazioni che iniziano a somigliare alle 1.000 categorie di ImageNet. Il primo 90% di quella gerarchia si trasferisce quasi invariato a imaging medico, ispezione industriale, dati satellitari e ogni altro task di visione, perché la natura ha un vocabolario limitato di bordi e texture. L'ultimo 10% è ciò che addestri davvero.

Per fare bene il transfer ti aspettano tre bug: distruggere le feature preaddestrate con un learning rate troppo alto, privare il modello di informazione congelando troppo e lasciare che le statistiche correnti di BatchNorm derivino verso un dataset minuscolo, da cui il resto della rete non ha mai imparato. Questa lezione li percorre tutti e tre di proposito.

## Il concetto

### Feature extraction vs fine-tuning

Due regimi, scelti in base a quanto ti fidi delle feature preaddestrate e a quanti dati hai.

```mermaid
flowchart TB
    subgraph FE["Feature extraction — backbone frozen"]
        FE1["Pretrained backbone<br/>(no gradient)"] --> FE2["New head<br/>(trained)"]
    end
    subgraph FT["Fine-tuning — end-to-end"]
        FT1["Pretrained backbone<br/>(tiny LR)"] --> FT2["New head<br/>(normal LR)"]
    end

    style FE1 fill:#e5e7eb,stroke:#6b7280
    style FE2 fill:#dcfce7,stroke:#16a34a
    style FT1 fill:#fef3c7,stroke:#d97706
    style FT2 fill:#dcfce7,stroke:#16a34a
```

Regole pratiche:

| Dimensione del dataset | Distanza di dominio | Ricetta |
|--------------|-----------------|--------|
| < 1k immagini | vicino a ImageNet | Congela il backbone, addestra solo la testa |
| 1k-10k | vicino | Congela i primi 2-3 stage, fai il fine-tuning del resto |
| 10k-100k | qualsiasi | Fine-tuning end-to-end con LR discriminativo |
| 100k+ | lontano | Fine-tuning di tutto; valuta l'addestramento da zero se il dominio è abbastanza lontano |

«Vicino a ImageNet» significa grosso modo foto RGB naturali con contenuto simile a oggetti. TAC mediche, immagini satellitari dall'alto e microscopia sono domini lontani: le feature aiutano comunque, ma dovrai lasciare adattare più layer.

### Perché congelare funziona

Le feature ImageNet che una CNN impara non sono specializzate sulle 1.000 categorie. Sono specializzate sulle statistiche delle immagini naturali: bordi con orientamenti specifici, texture, pattern di contrasto, primitive di forma. Quelle statistiche sono stabili in quasi ogni dominio visivo che un essere umano sappia nominare. Per questo un modello addestrato su ImageNet e valutato zero-shot su CIFAR-10 con una semplice nuova testa lineare (senza fine-tuning del backbone) raggiunge più dell'80% di accuratezza. La testa impara quali delle feature già apprese pesare per questo task.

### Learning rate discriminativi

Quando sblocchi, i layer iniziali dovrebbero addestrarsi più lentamente di quelli finali. I layer iniziali codificano feature generiche che vuoi preservare; quelli finali codificano struttura specifica del task che devi spostare molto.

```
Typical recipe:

  stage 0 (stem + first group): lr = base_lr / 100    (mostly fixed)
  stage 1:                       lr = base_lr / 10
  stage 2:                       lr = base_lr / 3
  stage 3 (last backbone group): lr = base_lr
  head:                          lr = base_lr  (or slightly higher)
```

In PyTorch è solo una lista di gruppi di parametri passata all'optimizer. Un modello, cinque learning rate, zero codice extra.

### Il problema di BatchNorm

I layer BN contengono i buffer `running_mean` e `running_var` calcolati su ImageNet. Se il tuo task ha una distribuzione dei pixel diversa (illuminazione diversa, sensore diverso, spazio colore diverso), quei buffer sono sbagliati. Tre opzioni, in ordine di preferenza:

1. **Fai il fine-tuning con BN in modalità train.** Lascia che BN aggiorni le sue statistiche correnti insieme al resto. È la scelta predefinita quando il dataset del task ha dimensione media (>= 5k esempi).
2. **Congela BN in modalità eval.** Mantieni le statistiche di ImageNet e addestra solo i pesi. È corretto quando il dataset è abbastanza piccolo da rendere rumorosa la media mobile di BN.
3. **Sostituisci BN con GroupNorm.** Elimina del tutto il problema della media mobile. Si usa nei backbone di detection e segmentazione, dove la dimensione del batch per GPU è minuscola.

Sbagliare questo fa crollare in silenzio l'accuratezza del 5-15%.

### Progettazione della testa

La testa di classificazione è composta da 1-3 layer lineari più un dropout opzionale. Ogni backbone di torchvision include una testa predefinita che devi sostituire:

```
backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)          # ResNet
backbone.classifier[1] = nn.Linear(..., num_classes)                    # EfficientNet, MobileNet
backbone.heads.head = nn.Linear(..., num_classes)                       # torchvision ViT
```

Per dataset piccoli, di solito basta un singolo layer lineare. Aggiungere un layer nascosto (Linear -> ReLU -> Dropout -> Linear) aiuta quando la distribuzione del task è più lontana da quella di addestramento del backbone.

### Layer-wise LR decay

Una versione più morbida del LR discriminativo, usata nel fine-tuning moderno (BEiT, DINOv2, fine-tune di ViT-B). Invece di raggruppare i layer in stage, dai a ogni layer un LR leggermente più piccolo di quello sopra di lui:

```math
\text{lr\_layer}_k = \text{base\_lr} \cdot \text{decay}^{L - k}
```

Con decay = 0.75 e L = 12 blocchi transformer, il primo blocco si addestra a `0.75^11 ≈ 0.04x` dell'LR della testa. Conta più per i fine-tune di transformer che per le CNN, dove di solito bastano gli LR raggruppati per stage.

### Cosa valutare

Le esecuzioni di transfer learning richiedono due numeri che non monitoreresti in un addestramento da zero:

- **Accuratezza solo preaddestrata**: l'accuratezza della testa con il backbone congelato. È il tuo minimo.
- **Accuratezza dopo fine-tuning**: lo stesso modello dopo l'addestramento end-to-end. È il tuo massimo.

Se l'accuratezza dopo il fine-tuning è inferiore a quella solo preaddestrata, hai un bug di learning rate o di BN. Stampa sempre entrambe.

```figure
transfer-learning
```

## Costruiscilo

### Passo 1: Carica un backbone preaddestrato e ispezionalo

```python
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
print(backbone)
print()
print("classifier head:", backbone.fc)
print("feature dim:", backbone.fc.in_features)
```

`ResNet18` ha quattro stage (`layer1..layer4`) più uno stem e una testa `fc`. Ogni backbone di classificazione di torchvision ha una struttura analoga.

### Passo 2: Feature extraction: congela tutto, sostituisci la testa

```python
def make_feature_extractor(num_classes=10):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

model = make_feature_extractor(num_classes=10)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print(f"trainable: {trainable:>10,}")
print(f"frozen:    {frozen:>10,}")
```

Solo `model.fc` è addestrabile. Il backbone è un feature extractor congelato.

### Passo 3: Fine-tuning discriminativo

Un'utility che costruisce gruppi di parametri con learning rate specifici per stage.

```python
def discriminative_param_groups(model, base_lr=1e-3, decay=0.3):
    stages = [
        ["conv1", "bn1"],
        ["layer1"],
        ["layer2"],
        ["layer3"],
        ["layer4"],
        ["fc"],
    ]
    groups = []
    for i, names in enumerate(stages):
        lr = base_lr * (decay ** (len(stages) - 1 - i))
        params = [p for n, p in model.named_parameters()
                  if any(n.startswith(k) for k in names)]
        if params:
            groups.append({"params": params, "lr": lr, "name": "_".join(names)})
    return groups

model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 10)
for p in model.parameters():
    p.requires_grad = True

groups = discriminative_param_groups(model)
for g in groups:
    print(f"{g['name']:>10s}  lr={g['lr']:.2e}  params={sum(p.numel() for p in g['params']):>8,}")
```

`decay=0.3` significa che ogni stage si addestra al 30% della velocità di quello successivo. `fc` riceve `base_lr`, `layer4` riceve `0.3 * base_lr`, `conv1` riceve `0.3^5 * base_lr ≈ 0.00243 * base_lr`. Sembra estremo, ma empiricamente funziona.

### Passo 4: Gestione di BatchNorm

Un helper per congelare le statistiche correnti di BN senza congelarne i pesi.

```python
def freeze_bn_stats(model):
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False
    return model
```

Chiamalo dopo aver impostato `model.train()` all'inizio di ogni epoch. `model.train()` porta tutto in modalità di addestramento; questo helper lo annulla solo per i layer BN.

### Passo 5: Un ciclo di fine-tuning end-to-end minimale

```python
from torch.optim import SGD
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.nn.functional as F

def fine_tune(model, train_loader, val_loader, device, epochs=5, base_lr=1e-3, freeze_bn=False):
    model = model.to(device)
    groups = discriminative_param_groups(model, base_lr=base_lr)
    optimizer = SGD(groups, momentum=0.9, weight_decay=1e-4, nesterov=True)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        if freeze_bn:
            freeze_bn_stats(model)
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * x.size(0)
            tr_total += x.size(0)
            tr_correct += (logits.argmax(-1) == y).sum().item()
        scheduler.step()

        model.eval()
        va_total, va_correct = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(-1)
                va_total += x.size(0)
                va_correct += (pred == y).sum().item()
        print(f"epoch {epoch}  train {tr_loss/tr_total:.3f}/{tr_correct/tr_total:.3f}  "
              f"val {va_correct/va_total:.3f}")
    return model
```

Cinque epoch con la ricetta qui sopra su CIFAR-10 portano `ResNet18-IMAGENET1K_V1` da ~70% di accuratezza linear-probe zero-shot a ~93% di accuratezza dopo il fine-tuning. La sola testa si fermerebbe intorno all'86% senza mai toccare il backbone.

### Passo 6: Sblocco progressivo

Una schedule che sblocca uno stage per epoch, dalla fine verso l'inizio. Attenua il feature drift al costo di qualche epoch in più.

```python
def progressive_unfreeze_schedule(model):
    stages = ["layer4", "layer3", "layer2", "layer1"]
    yielded = set()

    def start():
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True

    def unfreeze(epoch):
        if epoch < len(stages):
            name = stages[epoch]
            yielded.add(name)
            for n, p in model.named_parameters():
                if n.startswith(name):
                    p.requires_grad = True
            return name
        return None

    return start, unfreeze
```

Chiama `start()` una volta prima della prima epoch. Chiama `unfreeze(epoch)` all'inizio di ogni epoch. Ricostruisci l'optimizer ogni volta che cambia l'insieme dei parametri addestrabili, altrimenti i parametri congelati conservano momenti in cache che lo confondono.

## Usalo

Per la maggior parte dei task reali bastano `torchvision.models` e tre righe. Il meccanismo più pesante visto sopra conta quando incontri i problemi che i default delle librerie non possono risolvere.

```python
from torchvision.models import resnet50, ResNet50_Weights

model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
model.fc = nn.Linear(model.fc.in_features, num_classes)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
```

Altri due default di livello produzione:

- `timm` include ~800 backbone di visione preaddestrati con un'API coerente (`timm.create_model("resnet50", pretrained=True, num_classes=10)`). Per qualsiasi fine-tune oltre lo zoo di torchvision, è lo standard.
- Per i transformer, `transformers.AutoModelForImageClassification.from_pretrained(name, num_labels=N)` ti dà ViT / BEiT / DeiT con la stessa semantica di caricamento dei modelli di testo.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-fine-tune-planner.md`: un prompt che sceglie tra feature extraction, fine-tuning progressivo ed end-to-end in base alla dimensione del dataset, alla distanza di dominio e al budget di calcolo.
- `outputs/skill-freeze-inspector.md`: una skill che, dato un modello PyTorch, riporta quali parametri sono addestrabili, quali layer BatchNorm sono in modalità eval e se l'optimizer riceve davvero i parametri addestrabili.

## Esercizi

1. **(Facile)** Addestra una `ResNet18` come linear probe (backbone congelato) e come fine-tune completo sullo stesso dataset sintetico tipo CIFAR. Riporta le due accuratezze affiancate. Spiega quale divario ti dice che le feature si trasferiscono bene e quale ti dice che non lo fanno.
2. **(Medio)** Introduci un bug di proposito: imposta `base_lr = 1e-1` sullo stage del backbone invece che sulla testa. Mostra la loss di addestramento che esplode, poi recupera applicando l'helper `discriminative_param_groups`. Registra l'LR a cui ogni stage inizia a divergere.
3. **(Difficile)** Prendi un dataset di imaging medico (per esempio CheXpert-small, PatchCamelyon o HAM10000) e confronta tre regimi: (a) backbone congelato preaddestrato su ImageNet + testa lineare; (b) fine-tune end-to-end del modello preaddestrato su ImageNet; (c) addestramento da zero. Riporta accuratezza e costo di calcolo di ciascuno. A quale dimensione del dataset l'addestramento da zero diventa competitivo?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Feature extraction | "Congela e addestra la testa" | Parametri del backbone congelati, solo la nuova testa di classificazione riceve il gradiente |
| Fine-tuning | "Riaddestra end-to-end" | Tutti i parametri sono addestrabili, di solito con un LR molto più piccolo rispetto all'addestramento da zero |
| LR discriminativo | "LR più piccolo per i layer iniziali" | Gruppi di parametri dell'optimizer in cui l'LR degli stage iniziali è una frazione di quello degli stage finali |
| Layer-wise LR decay | "Gradiente di LR morbido" | LR per layer moltiplicato per decay^(L - k); comune nei fine-tune di transformer |
| Catastrophic forgetting | "Il modello ha perso ImageNet" | Un LR troppo alto sovrascrive le feature preaddestrate prima che il segnale del nuovo task sia stato appreso |
| BN statistics drift | "La media corrente è sbagliata" | running_mean/var di BatchNorm calcolati su una distribuzione diversa da quella del task attuale, con un danno silenzioso all'accuratezza |
| Linear probe | "Backbone congelato + testa lineare" | Valutazione delle feature preaddestrate: accuratezza del miglior classificatore lineare sopra la rappresentazione congelata |
| Catastrophic collapse | "Tutto predice una sola classe" | Succede quando si fa fine-tuning con un LR abbastanza alto da distruggere le feature prima che i gradienti della testa possano stabilizzarsi |

## Letture consigliate

- [How transferable are features in deep neural networks? (Yosinski et al., 2014)](https://arxiv.org/abs/1411.1792): il paper che ha quantificato la trasferibilità delle feature tra i layer
- [Universal Language Model Fine-tuning (ULMFiT, Howard & Ruder, 2018)](https://arxiv.org/abs/1801.06146): la ricetta originale di LR discriminativo / sblocco progressivo; le idee si trasferiscono direttamente alla visione
- [timm documentation](https://huggingface.co/docs/timm): il riferimento per i backbone di visione moderni e per i default esatti di fine-tune con cui sono stati addestrati
- [A Simple Framework for Linear-Probe Evaluation (Kornblith et al., 2019)](https://arxiv.org/abs/1805.08974): perché l'accuratezza del linear probe conta e come riportarla correttamente
