# Segmentazione di istanza — Mask R-CNN

> Aggiungi un piccolo ramo per le maschere a un detector Faster R-CNN e ottieni la segmentazione di istanza. La parte difficile è RoIAlign, ed è più difficile di quanto sembri.

**Type:** Build + Learn
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 06 (YOLO), Phase 4 Lesson 07 (U-Net)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Seguire l'architettura di Mask R-CNN dall'inizio alla fine: backbone, FPN, RPN, RoIAlign, head per i box, head per le maschere
- Implementare RoIAlign da zero e spiegare perché RoIPool non si usa più
- Usare il modello preaddestrato `maskrcnn_resnet50_fpn_v2` di torchvision per ottenere maschere di istanza di qualità da produzione e leggerne correttamente il formato di output
- Fare il fine-tuning di Mask R-CNN su un piccolo dataset personalizzato sostituendo gli head per box e maschere e mantenendo congelato il backbone

## Il problema

La segmentazione semantica ti dà una maschera per classe. La segmentazione di istanza ti dà una maschera per oggetto, anche quando due oggetti condividono la classe. Contare individui, seguirli tra i frame e misurare cose (il bounding box di ogni mattone in un muro, di ogni cellula in un'immagine al microscopio) richiedono tutti la segmentazione di istanza.

Mask R-CNN (He et al., 2017) ha risolto il problema riformulando la segmentazione di istanza come rilevamento più una maschera. Il design era così pulito che per i cinque anni successivi quasi ogni paper sulla segmentazione di istanza è stato una variante di Mask R-CNN, e l'implementazione di torchvision è ancora la scelta predefinita in produzione per dataset piccoli e medi.

Il problema ingegneristico difficile è il campionamento: come ritagli una regione di feature di dimensione fissa da un box proposto i cui angoli non sono allineati ai bordi dei pixel? Sbagliare costa decimi di punto di mAP ovunque. La risposta è RoIAlign.

## Il concetto

### L'architettura

```mermaid
flowchart LR
    IMG["Input"] --> BB["ResNet<br/>backbone"]
    BB --> FPN["Feature<br/>Pyramid Network"]
    FPN --> RPN["Region<br/>Proposal<br/>Network"]
    FPN --> RA["RoIAlign"]
    RPN -->|"top-K proposals"| RA
    RA --> BH["Box head<br/>(class + refine)"]
    RA --> MH["Mask head<br/>(14x14 conv)"]
    BH --> NMS["NMS"]
    MH --> NMS
    NMS --> OUT["boxes +<br/>classes + masks"]

    style BB fill:#dbeafe,stroke:#2563eb
    style FPN fill:#fef3c7,stroke:#d97706
    style RPN fill:#fecaca,stroke:#dc2626
    style OUT fill:#dcfce7,stroke:#16a34a
```

Cinque pezzi da capire:

1. **Backbone**: ResNet-50 o ResNet-101 addestrata su ImageNet. Produce una gerarchia di feature map a stride 4, 8, 16, 32.
2. **FPN (Feature Pyramid Network)**: connessioni top-down e laterali che danno a ogni livello C canali di feature ricche di semantica. Il rilevamento interroga il livello della FPN adatto alla dimensione dell'oggetto.
3. **RPN (Region Proposal Network)**: un piccolo head convoluzionale che, in ogni posizione delle anchor, predice "c'è un oggetto qui?" e "come raffino il box?". Produce circa 1000 proposte per immagine.
4. **RoIAlign**: campiona una patch di feature di dimensione fissa (per esempio 7x7) da qualunque box su qualunque livello della FPN. Campionamento bilineare, nessuna quantizzazione.
5. **Head**: un head per i box a due layer, che raffina il box e sceglie una classe, più un piccolo head convoluzionale che produce una maschera binaria `28x28` per ogni proposta.

### Perché RoIAlign e non RoIPool

Fast R-CNN originale usava RoIPool, che divide il box proposto in una griglia, prende la feature massima in ogni cella e arrotonda tutte le coordinate a interi. Quell'arrotondamento disallinea la feature map rispetto alle coordinate in pixel dell'input fino a un intero pixel della feature map: poco su un'immagine 224x224, catastrofico quando la feature map ha stride 32.

```
RoIPool:
  box (34.7, 51.3, 98.2, 142.9)
  round -> (34, 51, 98, 142)
  split grid -> round each cell boundary
  misalignment accumulates at every step

RoIAlign:
  box (34.7, 51.3, 98.2, 142.9)
  sample at exact float coordinates using bilinear interpolation
  no rounding anywhere
```

RoIAlign aumenta la mask AP di 3-4 punti su COCO, gratis. Ogni detector che tiene alla localizzazione oggi lo usa: YOLOv7 seg, RT-DETR, Mask2Former allo stesso modo.

### La RPN in un paragrafo

In ogni posizione di una feature map, piazza K anchor box di dimensioni e forme diverse. Predici uno score di objectness per ogni anchor e un offset di regressione che trasformi l'anchor in un box più aderente. Tieni i ~1.000 box migliori per score, applica la NMS con IoU 0.7 e passa i sopravvissuti agli head. La RPN si addestra con una sua mini-loss: la stessa struttura della loss di YOLO della Lezione 6, solo con due classi (oggetto / nessun oggetto).

### L'head per le maschere

Per ogni proposta (dopo RoIAlign), l'head per le maschere è una piccola FCN: quattro conv 3x3, una deconv 2x e una conv 1x1 finale che produce `num_classes` canali di output a risoluzione `28x28`. Si tiene solo il canale corrispondente alla classe predetta; gli altri vengono ignorati. Questo disaccoppia la predizione della maschera dalla classificazione.

Porta la maschera 28x28 alla dimensione originale in pixel della proposta per ottenere la maschera binaria finale.

### Le loss

Mask R-CNN somma cinque loss:

```math
L = L_{\text{rpn\_cls}} + L_{\text{rpn\_box}} + L_{\text{box\_cls}} + L_{\text{box\_reg}} + L_{\text{mask}}
```

- `L_rpn_cls`, `L_rpn_box`: objectness e regressione dei box per le proposte della RPN.
- `L_box_cls`: cross-entropy su (C+1) classi (sfondo compreso) per il classificatore dell'head.
- `L_box_reg`: smooth L1 sul raffinamento dei box dell'head.
- `L_mask`: binary cross-entropy per pixel sull'output della maschera 28x28.

Ogni loss ha un suo peso predefinito; l'implementazione di torchvision li espone come argomenti del costruttore.

### Formato dell'output

`torchvision.models.detection.maskrcnn_resnet50_fpn_v2` restituisce una lista di dict, uno per immagine:

```
{
    "boxes":  (N, 4) in (x1, y1, x2, y2) pixel coordinates,
    "labels": (N,) class IDs, 0 = background so indices are 1-based,
    "scores": (N,) confidence scores,
    "masks":  (N, 1, H, W) float masks in [0, 1] — threshold at 0.5 for binary,
}
```

La maschera è già a piena risoluzione dell'immagine. L'output 28x28 dell'head è stato portato alla risoluzione piena internamente.

```figure
cv3-roialign-sampling
```

## Costruiscilo

### Passo 1: RoIAlign da zero

È l'unico componente di Mask R-CNN più facile da capire come codice che come prosa.

```python
import torch
import torch.nn.functional as F

def roi_align_single(feature, box, output_size=7, spatial_scale=1 / 16.0):
    """
    feature: (C, H, W) single-image feature map
    box: (x1, y1, x2, y2) in original image pixel coordinates
    output_size: side of the output grid (7 for box head, 14 for mask head)
    spatial_scale: reciprocal of the feature map stride
    """
    C, H, W = feature.shape
    x1, y1, x2, y2 = [c * spatial_scale - 0.5 for c in box]
    bin_w = (x2 - x1) / output_size
    bin_h = (y2 - y1) / output_size

    grid_y = torch.linspace(y1 + bin_h / 2, y2 - bin_h / 2, output_size)
    grid_x = torch.linspace(x1 + bin_w / 2, x2 - bin_w / 2, output_size)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")

    gx = 2 * (xx + 0.5) / W - 1
    gy = 2 * (yy + 0.5) / H - 1
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    sampled = F.grid_sample(feature.unsqueeze(0), grid, mode="bilinear",
                            align_corners=False)
    return sampled.squeeze(0)
```

Ogni numero viene da una posizione campionata in modo bilineare. Nessun arrotondamento, nessuna quantizzazione, nessun gradiente perso.

### Passo 2: confronto con RoIAlign di torchvision

```python
from torchvision.ops import roi_align

feature = torch.randn(1, 16, 50, 50)
boxes = torch.tensor([[0, 10, 20, 100, 90]], dtype=torch.float32)  # (batch_idx, x1, y1, x2, y2)

ours = roi_align_single(feature[0], boxes[0, 1:].tolist(), output_size=7, spatial_scale=1/4)
theirs = roi_align(feature, boxes, output_size=(7, 7), spatial_scale=1/4, sampling_ratio=1, aligned=True)[0]

print(f"shape ours:   {tuple(ours.shape)}")
print(f"shape theirs: {tuple(theirs.shape)}")
print(f"max|diff|:    {(ours - theirs).abs().max().item():.3e}")
```

Con `sampling_ratio=1` e `aligned=True`, i due coincidono entro `1e-5`.

### Passo 3: carica una Mask R-CNN preaddestrata

```python
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights

model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
model.eval()
print(f"params: {sum(p.numel() for p in model.parameters()):,}")
print(f"classes (including background): {len(model.roi_heads.box_predictor.cls_score.out_features * [0])}")
```

46M di parametri, 91 classi (COCO). La prima classe (id 0) è lo sfondo; tutto ciò che il modello rileva davvero parte dall'id 1.

### Passo 4: esegui l'inferenza

```python
with torch.no_grad():
    x = torch.randn(3, 400, 600)
    predictions = model([x])
p = predictions[0]
print(f"boxes:  {tuple(p['boxes'].shape)}")
print(f"labels: {tuple(p['labels'].shape)}")
print(f"scores: {tuple(p['scores'].shape)}")
print(f"masks:  {tuple(p['masks'].shape)}")
```

Il tensor delle maschere ha forma `(N, 1, H, W)`. Applica una soglia a 0.5 per ottenere una maschera binaria per oggetto:

```python
binary_masks = (p['masks'] > 0.5).squeeze(1)  # (N, H, W) boolean
```

### Passo 5: sostituisci gli head per un numero di classi personalizzato

La ricetta di fine-tuning più comune: riusa backbone, FPN e RPN; sostituisci i due head classificatori.

```python
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

def build_custom_maskrcnn(num_classes):
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    return model

custom = build_custom_maskrcnn(num_classes=5)
print(f"custom cls_score.out_features: {custom.roi_heads.box_predictor.cls_score.out_features}")
```

`num_classes` deve includere la classe di sfondo, quindi un dataset con 4 classi di oggetti usa `num_classes=5`.

### Passo 6: congela ciò che non serve addestrare

Sui dataset piccoli, congela il backbone e la FPN. Imparano solo objectness e regressione della RPN e i due head.

```python
def freeze_backbone_and_fpn(model):
    # torchvision Mask R-CNN packs the FPN inside `model.backbone` (as
    # `model.backbone.fpn`), so iterating `model.backbone.parameters()` covers
    # both the ResNet feature layers and the FPN lateral/output convs.
    for p in model.backbone.parameters():
        p.requires_grad = False
    return model

custom = freeze_backbone_and_fpn(custom)
trainable = sum(p.numel() for p in custom.parameters() if p.requires_grad)
print(f"trainable after freeze: {trainable:,}")
```

Su dataset da 500 immagini, questa è la differenza tra convergenza e overfitting.

## Usalo

Il ciclo di addestramento completo di Mask R-CNN in torchvision è di 40 righe e non cambia in modo significativo da un compito all'altro: cambi dataset e parti.

```python
def train_step(model, images, targets, optimizer):
    model.train()
    loss_dict = model(images, targets)
    losses = sum(loss for loss in loss_dict.values())
    optimizer.zero_grad()
    losses.backward()
    optimizer.step()
    return {k: v.item() for k, v in loss_dict.items()}
```

La lista `targets` deve contenere un dict per immagine con `boxes`, `labels` e `masks` (come tensor binari `(num_instances, H, W)`). Durante l'addestramento il modello restituisce un dict con cinque loss; in eval restituisce una lista di predizioni, in base a `model.training`.

L'evaluator di `pycocotools` produce la mAP@IoU=0.5:0.95 sia per i box sia per le maschere; ti servono entrambi i numeri per capire se il collo di bottiglia è l'head dei box o quello delle maschere.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-instance-vs-semantic-router.md`: un prompt che fa tre domande e sceglie tra segmentazione di istanza, semantica o panottica, oltre al modello esatto da cui partire.
- `outputs/skill-mask-rcnn-head-swapper.md`: una skill che genera le 10 righe di codice per sostituire gli head di qualunque modello di rilevamento di torchvision, dato il nuovo `num_classes`.

## Esercizi

1. **(Facile)** Verifica il tuo RoIAlign contro `torchvision.ops.roi_align` su 100 box casuali. Riporta la massima differenza assoluta. Esegui anche RoIPool (il comportamento pre-2017) e mostra che diverge di circa 1-2 pixel della feature map sui box vicini al bordo.
2. **(Medio)** Fai il fine-tuning di `maskrcnn_resnet50_fpn_v2` su un dataset personalizzato di 50 immagini (due classi qualsiasi: palloncini, pesci, buche, loghi). Congela il backbone, addestra per 20 epoch e riporta la mask AP@0.5.
3. **(Difficile)** Sostituisci l'head per le maschere di Mask R-CNN con uno che predice a 56x56 invece che a 28x28. Misura la mAP@IoU=0.75 prima e dopo. Spiega perché il guadagno (o la sua assenza) corrisponde al compromesso atteso tra precisione dei bordi e memoria.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Mask R-CNN | "Rilevamento più maschere" | Faster R-CNN più un piccolo head FCN che predice una maschera 28x28 per proposta e per classe |
| FPN | "Piramide di feature" | Connessioni top-down e laterali che danno a ogni livello di stride C canali di feature ricche di semantica |
| RPN | "Generatore di regioni" | Un piccolo head convoluzionale che produce circa 1000 proposte oggetto/non-oggetto per immagine |
| RoIAlign | "Ritaglio senza arrotondamenti" | Campiona in modo bilineare una griglia di feature di dimensione fissa da qualunque box con coordinate float |
| RoIPool | "Il ritaglio pre-2017" | Stesso scopo di RoIAlign ma arrotonda le coordinate del box; obsoleto |
| Mask AP | "mAP di istanza" | Average precision calcolata con la IoU delle maschere invece di quella dei box; la metrica COCO per la segmentazione di istanza |
| Head per maschere binarie | "Maschera per classe" | Predice una maschera binaria per classe per ogni proposta; si tiene solo il canale della classe predetta |
| Classe di sfondo | "Classe 0" | La classe generica "nessun oggetto"; gli indici delle classi reali partono da 1 |

## Letture consigliate

- [Mask R-CNN (He et al., 2017)](https://arxiv.org/abs/1703.06870): il paper; la sezione 3 su RoIAlign è la lettura fondamentale
- [FPN: Feature Pyramid Networks (Lin et al., 2017)](https://arxiv.org/abs/1612.03144): il paper sulla FPN; ogni detector moderno la usa
- [torchvision Mask R-CNN tutorial](https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html): il riferimento per il ciclo di fine-tuning
- [Detectron2 model zoo](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md): implementazioni da produzione con pesi addestrati per quasi ogni variante di rilevamento e segmentazione
