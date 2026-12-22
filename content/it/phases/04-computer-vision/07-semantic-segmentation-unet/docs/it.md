# Segmentazione semantica — U-Net

> La segmentazione è classificazione su ogni pixel. U-Net la rende possibile accoppiando un encoder che riduce la risoluzione con un decoder che la riaumenta, e collegandoli con skip connection.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 03 (CNNs), Phase 4 Lesson 04 (Image Classification)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Distinguere segmentazione semantica, di istanza e panottica e scegliere il compito giusto per un dato problema
- Costruire da zero in PyTorch una U-Net con blocchi encoder, un bottleneck, un decoder con convoluzioni trasposte e skip connection
- Implementare la cross-entropy per pixel, la Dice loss e la loss combinata che oggi è lo standard per la segmentazione medica e industriale
- Leggere le metriche IoU e Dice per classe e capire se un punteggio basso dipende dal recall sugli oggetti piccoli, dalla precisione dei bordi o dallo sbilanciamento delle classi

## Il problema

La classificazione produce un'etichetta per immagine. Il rilevamento produce qualche box per immagine. La segmentazione produce un'etichetta per pixel. Per un input di dimensione `H x W`, l'output è un tensor di forma `H x W` (semantica) o `H x W x N_instances` (di istanza). Sono milioni di predizioni per immagine, non una sola.

Questa struttura spiega perché la segmentazione alimenta quasi ogni prodotto di visione a predizione densa: imaging medico (maschere di tumori), guida autonoma (strada, corsie, ostacoli), immagini satellitari (impronte degli edifici, confini delle coltivazioni), analisi di documenti (zone di layout), robotica (regioni afferrabili). Nessuno di questi compiti si risolve mettendo un box attorno all'oggetto: serve la silhouette esatta.

Il problema architetturale è semplice da enunciare ma non da risolvere. La rete deve vedere allo stesso tempo il contesto globale dell'immagine (che tipo di scena è) e il dettaglio locale dei pixel (quale pixel esattamente è strada e quale marciapiede). Una CNN standard comprime lo spazio per guadagnare contesto, e così butta via il dettaglio. U-Net è stato il design che ha ottenuto entrambe le cose.

## Il concetto

### Semantica, di istanza, panottica

```mermaid
flowchart LR
    IN["Input image"] --> SEM["Semantic<br/>(pixel → class)"]
    IN --> INS["Instance<br/>(pixel → object id,<br/>only foreground classes)"]
    IN --> PAN["Panoptic<br/>(every pixel → class + id)"]

    style SEM fill:#dbeafe,stroke:#2563eb
    style INS fill:#fef3c7,stroke:#d97706
    style PAN fill:#dcfce7,stroke:#16a34a
```

- **Semantica** dice "questo pixel è strada, quel pixel è auto". Due auto vicine si fondono in un'unica macchia.
- **Di istanza** dice "questo pixel è l'auto #3, quel pixel è l'auto #5". Ignora gli elementi di sfondo ("stuff" = cielo, strada, erba).
- **Panottica** unisce le due: ogni pixel riceve un'etichetta di classe, ogni istanza un id univoco, e vengono segmentati sia gli "stuff" sia i "things".

Questa lezione tratta la segmentazione semantica. La prossima (Mask R-CNN) tratta quella di istanza.

### La forma della U-Net

```mermaid
flowchart LR
    subgraph ENC["Encoder (contracting)"]
        E1["64<br/>H x W"] --> E2["128<br/>H/2 x W/2"]
        E2 --> E3["256<br/>H/4 x W/4"]
        E3 --> E4["512<br/>H/8 x W/8"]
    end
    subgraph BOT["Bottleneck"]
        B1["1024<br/>H/16 x W/16"]
    end
    subgraph DEC["Decoder (expanding)"]
        D4["512<br/>H/8 x W/8"] --> D3["256<br/>H/4 x W/4"]
        D3 --> D2["128<br/>H/2 x W/2"]
        D2 --> D1["64<br/>H x W"]
    end
    E4 --> B1 --> D4
    E1 -. skip .-> D1
    E2 -. skip .-> D2
    E3 -. skip .-> D3
    E4 -. skip .-> D4
    D1 --> OUT["1x1 conv<br/>classes"]

    style ENC fill:#dbeafe,stroke:#2563eb
    style BOT fill:#fef3c7,stroke:#d97706
    style DEC fill:#dcfce7,stroke:#16a34a
```

L'encoder dimezza la risoluzione spaziale quattro volte e raddoppia i canali. Il decoder fa il contrario: raddoppia la risoluzione spaziale quattro volte e dimezza i canali. Le skip connection concatenano, a ogni risoluzione, le feature dell'encoder corrispondenti con quelle del decoder. La conv 1x1 finale mappa `64 -> num_classes` a piena risoluzione.

Perché servono le skip connection: quando il decoder prova a produrre predizioni a livello di pixel, ha visto solo feature map piccole. Senza le skip non riesce a localizzare i bordi con precisione, perché quell'informazione è stata compressa via nell'encoder. Le skip connection gli passano le feature map ad alta risoluzione che l'encoder ha calcolato in discesa.

### Upsampling trasposto o bilineare

Il decoder deve espandere le dimensioni spaziali. Due opzioni:

- **Convoluzione trasposta** (`nn.ConvTranspose2d`): upsampling apprendibile. Era la scelta predefinita della U-Net originale. Può produrre artefatti a scacchiera se stride e dimensione del kernel non si dividono in modo esatto.
- **Upsampling bilineare + conv 3x3**: un upsampling morbido seguito da una conv. Meno artefatti, meno parametri; oggi è la scelta moderna predefinita.

Nella pratica si trovano entrambe. Per una prima U-Net, il bilineare è più sicuro.

### Cross-entropy su una griglia di pixel

Per la segmentazione semantica con $C$ classi, l'output del modello è `(N, C, H, W)`. Il target è `(N, H, W)` con ID di classe interi. La cross-entropy è identica al caso della classificazione, solo applicata a ogni posizione spaziale:

```math
\text{Loss} = \mathop{\mathrm{mean}}\limits_{(n, h, w)} \left[ -\log\left( \mathop{\mathrm{softmax}}(\text{logits}[n, :, h, w])[\text{target}[n, h, w]] \right) \right]
```

In PyTorch `F.cross_entropy` gestisce questa forma nativamente. Nessun reshape necessario.

### La Dice loss e perché ti serve

La cross-entropy tratta tutti i pixel allo stesso modo. È sbagliato quando una classe domina l'inquadratura (imaging medico: 99% sfondo, 1% tumore). La rete può raggiungere il 99% di accuratezza predicendo sfondo ovunque, ed essere comunque inutile.

La Dice loss risolve il problema ottimizzando direttamente la sovrapposizione tra la maschera predetta e quella vera:

```math
\begin{aligned}
\mathop{\mathrm{Dice}}(p, y) &= \frac{2 \sum (p \cdot y)}{\sum p + \sum y + \epsilon} \\
\text{Dice}_{\text{loss}} &= 1 - \text{Dice}
\end{aligned}
```

dove `p` è la mappa di probabilità sigmoid/softmax per una classe e `y` è la maschera binaria di ground truth. La loss è zero solo quando la sovrapposizione è perfetta. Poiché si basa su un rapporto, lo sbilanciamento delle classi non conta.

In pratica, usa la **loss combinata**:

```math
L = L_{\text{cross\_entropy}} + \lambda \cdot L_{\text{dice}} \qquad (\lambda \approx 1)
```

La cross-entropy dà gradienti stabili all'inizio dell'addestramento; la Dice concentra la parte finale dell'addestramento sul far coincidere davvero la forma della maschera. Questa combinazione è lo standard nell'imaging medico ed è difficile da battere su qualunque dataset con classi sbilanciate.

### Metriche di valutazione

- **Pixel accuracy**: percentuale di pixel predetti correttamente. Economica. Inaffidabile sui dati sbilanciati, per lo stesso motivo dell'accuratezza nella classificazione.
- **IoU per classe**: intersection over union per la maschera di ogni classe; la media sulle classi è la mIoU.
- **Dice (F1 sui pixel)**: simile alla IoU; $\text{Dice} = 2 \cdot \text{IoU} / (1 + \text{IoU})$. L'imaging medico preferisce la Dice, la comunità della guida autonoma preferisce la IoU; sono legate da una relazione monotona.
- **Boundary F1**: misura quanto i bordi predetti sono vicini a quelli di ground truth, penalizzando anche piccoli spostamenti. Importante per compiti ad alta precisione come l'ispezione dei semiconduttori.

Riporta la IoU per classe, non solo la mIoU. La IoU media nasconde una classe al 15% quando le altre nove sono all'85%.

### Il compromesso sulla risoluzione dell'input

L'encoder della U-Net dimezza la risoluzione quattro volte, quindi le skip connection si allineano esattamente solo quando l'input è divisibile per 16. Le altre dimensioni richiedono padding oppure il resize nel blocco up (Passo 2). Le immagini mediche sono spesso 512x512 o 1024x1024. I crop per la guida autonoma sono 2048x1024. Il costo in memoria della U-Net cresce con `H * W * C_max`, e a 1024x1024 con 1024 canali nel bottleneck il forward pass usa già gigabyte di VRAM.

Due soluzioni standard:
1. Suddividi l'input in tile: elabora tile 256x256 con sovrapposizione e ricuci il risultato.
2. Sostituisci il bottleneck con convoluzioni dilatate, che mantengono più alta la risoluzione spaziale ma allargano il campo recettivo (la famiglia DeepLab).

Per un primo modello, un input 256x256 con una U-Net da 64 canali di base si addestra comodamente con 8 GB di VRAM.

```figure
segmentation-flood
```

## Costruiscilo

### Passo 1: blocco encoder

Due conv 3x3 con batch norm e ReLU. La prima conv cambia il numero di canali; la seconda lo mantiene.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)
```

Questo blocco si riusa ovunque. `bias=False` perché il beta della BN si occupa già del bias.

### Passo 2: blocchi down e up

```python
class Down(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_c, out_c),
        )

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_c, out_c)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)
```

Il controllo sulla sola forma spaziale (`shape[-2:]`) gestisce gli input con dimensioni non divisibili per 16: un `F.interpolate` sicuro allinea il tensor prima della concatenazione. Confrontare la forma completa scatterebbe anche per differenze nel numero di canali, che invece devono produrre un errore evidente, non un'interpolazione silenziosa.

### Passo 3: la U-Net

```python
class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, base=64):
        super().__init__()
        self.inc = DoubleConv(in_channels, base)
        self.d1 = Down(base, base * 2)
        self.d2 = Down(base * 2, base * 4)
        self.d3 = Down(base * 4, base * 8)
        self.d4 = Down(base * 8, base * 16)
        self.u1 = Up(base * 16 + base * 8, base * 8)
        self.u2 = Up(base * 8 + base * 4, base * 4)
        self.u3 = Up(base * 4 + base * 2, base * 2)
        self.u4 = Up(base * 2 + base, base)
        self.outc = nn.Conv2d(base, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.d1(x1)
        x3 = self.d2(x2)
        x4 = self.d3(x3)
        x5 = self.d4(x4)
        x = self.u1(x5, x4)
        x = self.u2(x, x3)
        x = self.u3(x, x2)
        x = self.u4(x, x1)
        return self.outc(x)

net = UNet(in_channels=3, num_classes=2, base=32)
x = torch.randn(1, 3, 256, 256)
print(f"output: {net(x).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
```

Forma dell'output `(1, 2, 256, 256)`: stessa dimensione spaziale dell'input, `num_classes` canali. Circa 7.7M di parametri con `base=32`.

### Passo 4: le loss

```python
def dice_loss(logits, targets, num_classes, eps=1e-6):
    probs = F.softmax(logits, dim=1)
    targets_one_hot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = (probs * targets_one_hot).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets_one_hot.sum(dim=dims)
    dice = (2 * intersection + eps) / (denom + eps)
    return 1 - dice.mean()


def combined_loss(logits, targets, num_classes, lam=1.0):
    ce = F.cross_entropy(logits, targets)
    dc = dice_loss(logits, targets, num_classes)
    return ce + lam * dc, {"ce": ce.item(), "dice": dc.item()}
```

La Dice si calcola per classe e poi si fa la media (Dice macro). `eps` evita divisioni per zero sulle classi assenti dal batch.

### Passo 5: la metrica IoU

```python
@torch.no_grad()
def iou_per_class(logits, targets, num_classes):
    preds = logits.argmax(dim=1)
    ious = torch.zeros(num_classes)
    for c in range(num_classes):
        pred_c = (preds == c)
        true_c = (targets == c)
        inter = (pred_c & true_c).sum().float()
        union = (pred_c | true_c).sum().float()
        ious[c] = (inter / union) if union > 0 else torch.tensor(float("nan"))
    return ious
```

Restituisce un vettore di lunghezza C. `nan` indica le classi assenti dal batch: non includerle nella media quando calcoli la mIoU.

### Passo 6: dataset sintetico per la verifica end-to-end

Genera forme su sfondi colorati, così la rete deve imparare la forma e non il colore dei pixel.

```python
import numpy as np
from torch.utils.data import Dataset, DataLoader

def synthetic_segmentation(num_samples=200, size=64, seed=0):
    rng = np.random.default_rng(seed)
    images = np.zeros((num_samples, size, size, 3), dtype=np.float32)
    masks = np.zeros((num_samples, size, size), dtype=np.int64)
    for i in range(num_samples):
        bg = rng.uniform(0, 1, (3,))
        images[i] = bg
        masks[i] = 0
        num_shapes = rng.integers(1, 4)
        for _ in range(num_shapes):
            cls = int(rng.integers(1, 3))
            color = rng.uniform(0, 1, (3,))
            cx, cy = rng.integers(10, size - 10, size=2)
            r = int(rng.integers(4, 12))
            yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
            if cls == 1:
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
            else:
                mask = (np.abs(xx - cx) < r) & (np.abs(yy - cy) < r)
            images[i][mask] = color
            masks[i][mask] = cls
        images[i] += rng.normal(0, 0.02, images[i].shape)
        images[i] = np.clip(images[i], 0, 1)
    return images, masks


class SegDataset(Dataset):
    def __init__(self, images, masks):
        self.images = images
        self.masks = masks

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = torch.from_numpy(self.images[i]).permute(2, 0, 1).float()
        mask = torch.from_numpy(self.masks[i]).long()
        return img, mask
```

Tre classi: sfondo (0), cerchi (1), quadrati (2). La rete deve imparare a distinguere le forme.

### Passo 7: ciclo di addestramento

```python
def train_one_epoch(model, loader, optimizer, device, num_classes):
    model.train()
    loss_sum, total = 0.0, 0
    iou_sum = torch.zeros(num_classes)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss, _ = combined_loss(logits, y, num_classes)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * x.size(0)
        total += x.size(0)
        iou_sum += iou_per_class(logits, y, num_classes).nan_to_num(0)
    return loss_sum / total, iou_sum / len(loader)
```

Eseguilo per 10-30 epoch sul dataset sintetico e guarda la mIoU salire oltre 0.9 per le classi di forme. Nota che `nan_to_num(0)` tratta come zero le classi assenti da un batch; per una IoU per classe accurata, in fase di valutazione maschera in base alla presenza e usa `torch.nanmean` tra i batch invece di fare la media qui.

## Usalo

In produzione, `segmentation_models_pytorch` ("smp") incapsula ogni architettura di segmentazione standard con qualunque backbone di torchvision o timm. Tre righe:

```python
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=3,
)
```

Vale la pena conoscere anche questi, per il lavoro reale:
- **DeepLabV3+** sostituisce il downsampling basato su max-pool con conv dilatate, così il bottleneck mantiene la risoluzione; bordi più rapidi su dati satellitari e di guida.
- **SegFormer** sostituisce l'encoder convoluzionale con un transformer gerarchico; è lo stato dell'arte attuale su molti benchmark.
- **Mask2Former** / **OneFormer** unificano segmentazione semantica, di istanza e panottica in un'unica architettura.

Tutti e tre si sostituiscono direttamente in `smp` o `transformers`, con lo stesso data loader.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-segmentation-task-picker.md`: un prompt che sceglie tra segmentazione semantica, di istanza e panottica e indica l'architettura per un dato compito.
- `outputs/skill-segmentation-mask-inspector.md`: una skill che riporta la distribuzione delle classi, le statistiche delle maschere predette e le classi sotto-predette o con bordi sfocati.

## Esercizi

1. **(Facile)** Implementa `bce_dice_loss` per un compito di segmentazione binaria (primo piano contro sfondo). Verifica su un dataset sintetico a due classi che la loss combinata converge più in fretta della sola BCE quando il primo piano è il 5% dei pixel.
2. **(Medio)** Sostituisci il blocco up `nn.Upsample + conv` con un blocco up `nn.ConvTranspose2d`. Addestra entrambi sul dataset sintetico e confronta la mIoU. Osserva dove compaiono gli artefatti a scacchiera nella versione con conv trasposta.
3. **(Difficile)** Prendi un dataset di segmentazione reale (Oxford-IIIT Pets, lo split mini di Cityscapes o un sottoinsieme medico) e addestra la U-Net fino a stare entro 2 punti di IoU dal riferimento `smp.Unet`. Riporta la IoU per classe e individua quali classi traggono più beneficio dall'aggiunta della Dice alla loss.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Segmentazione semantica | "Etichetta ogni pixel" | Classificazione per pixel in C classi; le istanze della stessa classe si fondono |
| Segmentazione di istanza | "Etichetta ogni oggetto" | Separa istanze distinte della stessa classe; solo primo piano |
| Segmentazione panottica | "Semantica + istanza" | Ogni pixel riceve una classe; ogni istanza di "thing" riceve anche un id univoco |
| Skip connection | "Il ponte della U-Net" | Concatenazione delle feature dell'encoder nelle feature del decoder alla stessa risoluzione; preserva il dettaglio ad alta frequenza |
| Conv trasposta | "Deconvoluzione" | Upsampling apprendibile; può produrre artefatti a scacchiera |
| Dice loss | "Loss di sovrapposizione" | 1 - 2|A ∩ B| / (|A| + |B|); ottimizza direttamente la sovrapposizione delle maschere ed è robusta allo sbilanciamento delle classi |
| mIoU | "Mean intersection over union" | IoU media sulle classi; la metrica standard della comunità per la segmentazione |
| Boundary F1 | "Precisione sui bordi" | F1 score calcolato solo sui pixel di bordo; conta nei compiti in cui la precisione è critica |

## Letture consigliate

- [U-Net: Convolutional Networks for Biomedical Image Segmentation (Ronneberger et al., 2015)](https://arxiv.org/abs/1505.04597): il paper originale; la figura che tutti copiano è a pagina 2
- [Fully Convolutional Networks (Long et al., 2015)](https://arxiv.org/abs/1411.4038): il paper che per primo ha reso la segmentazione un problema convoluzionale end-to-end
- [segmentation_models_pytorch](https://github.com/qubvel/segmentation_models.pytorch): il riferimento per la segmentazione in produzione; ogni architettura standard più ogni loss standard
- [iafoss, Unet34 submission with TTA (notebook Kaggle)](https://www.kaggle.com/code/iafoss/unet34-submission-tta-0-699-new-public-lb): test-time augmentation per una U-Net in una vera competizione di segmentazione
