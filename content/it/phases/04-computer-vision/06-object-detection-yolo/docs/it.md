# Object Detection — YOLO from Scratch

> Il rilevamento di oggetti è classificazione più regressione, eseguite in ogni posizione di una feature map e poi ripulite con la non-maximum suppression.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 03 (CNNs), Phase 4 Lesson 04 (Image Classification), Phase 4 Lesson 05 (Transfer Learning)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Spiegare il design a griglia e ad anchor che trasforma il rilevamento di oggetti in un problema di predizione densa e dire che cosa significa ogni numero del tensore di output
- Calcolare l'Intersection-over-Union tra bounding box e implementare da zero la non-maximum suppression
- Costruire una testa minimale in stile YOLO sopra un backbone preaddestrato, comprese le loss di classificazione, di objectness e di regressione dei box
- Leggere una riga di metriche di detection (precision@0.5, recall, mAP@0.5, mAP@0.5:0.95) e scegliere quale manopola girare per prima

## Il problema

La classificazione dice «questa immagine è un cane». Il rilevamento di oggetti dice «c'è un cane ai pixel (112, 40, 280, 210), c'è un gatto a (400, 180, 560, 310) e nient'altro nell'inquadratura». Quel singolo cambiamento strutturale, cioè predire un numero variabile di box etichettati invece di una sola etichetta per immagine, è ciò da cui dipende ogni sistema autonomo, ogni prodotto di sorveglianza, ogni parser di layout di documenti e ogni linea di visione in fabbrica.

Il rilevamento è anche il punto in cui ogni compromesso ingegneristico della visione emerge tutto insieme. Vuoi box accurati (testa di regressione), vuoi la classe giusta per ogni box (testa di classificazione), vuoi che il modello sappia quando non c'è nulla da rilevare (score di objectness) e vuoi esattamente una predizione per ogni oggetto reale (non-maximum suppression). Se manca una di queste cose, la pipeline o perde oggetti, o riporta box allucinati, o predice lo stesso oggetto quindici volte in posizioni leggermente diverse.

YOLO (You Only Look Once, Redmon et al. 2016) è il design che ha reso tutto questo eseguibile in tempo reale, facendolo con un unico forward pass di una rete convoluzionale, e le stesse scelte strutturali sono ancora la spina dorsale dei detector moderni (YOLOv8, YOLOv9, YOLO-NAS, RT-DETR). Impara il nucleo e ogni variante diventa un riarrangiamento delle stesse parti.

## Il concetto

### Il rilevamento come predizione densa

Un classificatore produce C numeri per immagine. Un detector in stile YOLO produce `(S x S x (5 + C))` numeri per immagine, dove S è la dimensione spaziale della griglia.

```mermaid
flowchart LR
    IMG["Input 416x416 RGB"] --> BB["Backbone<br/>(ResNet, DarkNet, ...)"]
    BB --> FM["Feature map<br/>(C_feat, 13, 13)"]
    FM --> HEAD["Detection head<br/>(1x1 convs)"]
    HEAD --> OUT["Output tensor<br/>(13, 13, B * (5 + C))"]
    OUT --> DEC["Decode<br/>(grid + sigmoid + exp)"]
    DEC --> NMS["Non-max suppression"]
    NMS --> RESULT["Final boxes"]

    style IMG fill:#dbeafe,stroke:#2563eb
    style HEAD fill:#fef3c7,stroke:#d97706
    style NMS fill:#fecaca,stroke:#dc2626
    style RESULT fill:#dcfce7,stroke:#16a34a
```

Ognuna delle `S * S` celle della griglia predice `B` box. Per ogni box:

- 4 numeri descrivono la geometria: `tx, ty, tw, th`.
- 1 numero è lo score di objectness: «c'è un oggetto centrato in questa cella?»
- C numeri sono le probabilità di classe.

Totale per cella: `B * (5 + C)`. Per VOC con `S=13, B=2, C=20`, sono 50 numeri per cella.

### Perché griglie e anchor

Una regressione semplice predirebbe `(x, y, w, h)` per ogni oggetto come coordinata assoluta. Per una rete convoluzionale è difficile, perché traslare l'immagine non dovrebbe traslare tutte le predizioni della stessa quantità: ogni oggetto è ancorato spazialmente. La griglia risolve il problema assegnando ogni box di ground truth alla cella in cui cade il suo centro; solo quella cella è responsabile di quell'oggetto.

Gli anchor affrontano un secondo problema. Una convoluzione 3x3 non riesce facilmente a regredire un box largo 500 pixel a partire da una cella di feature con receptive field di 16 pixel. Perciò definiamo in anticipo `B` forme di box a priori (gli anchor) per cella e predichiamo piccoli delta rispetto a ciascun anchor. Il modello impara a scegliere l'anchor giusto e a ritoccarlo, invece di regredire dal nulla.

```
Anchor box priors (example for 416x416 input):

  small:   (30,  60)
  medium:  (75,  170)
  large:   (200, 380)

At each grid cell, every anchor emits (tx, ty, tw, th, obj, c_1, ..., c_C).
```

I detector moderni usano spesso FPN con insiemi di anchor diversi per ogni risoluzione: anchor piccoli sulle mappe superficiali ad alta risoluzione, anchor grandi sulle mappe profonde a bassa risoluzione. Stessa idea, più scale.

### Decodifica delle predizioni

I valori grezzi `tx, ty, tw, th` non sono coordinate di box; sono target di regressione da trasformare prima di disegnarli:

```math
\begin{aligned}
\text{centre } x &= (\sigma(t_x) + \text{cell}_x) \cdot \text{stride} \\
\text{centre } y &= (\sigma(t_y) + \text{cell}_y) \cdot \text{stride} \\
\text{width} &= \text{anchor}_w \cdot \exp(t_w) \\
\text{height} &= \text{anchor}_h \cdot \exp(t_h)
\end{aligned}
```

`sigmoid` mantiene gli offset del centro dentro la cella. `exp` permette alla larghezza di scalare liberamente rispetto all'anchor senza inversioni di segno. `stride` riporta le coordinate della griglia in pixel. Questo passo di decodifica è identico in ogni versione di YOLO dalla v2 in poi.

### IoU

La metrica di similarità universale del rilevamento tra due box:

```math
\mathrm{IoU}(A, B) = \frac{\mathop{\mathrm{area}}(A \cap B)}{\mathop{\mathrm{area}}(A \cup B)}
```

$\mathrm{IoU} = 1$ significa box identici; $\mathrm{IoU} = 0$ significa nessuna sovrapposizione. L'IoU tra la predizione e il box di ground truth decide se una predizione conta come vero positivo (tipicamente $\mathrm{IoU} \ge 0.5$). L'IoU tra due predizioni è ciò che la NMS usa per eliminare i duplicati.

### Non-maximum suppression

Una rete convoluzionale addestrata su anchor adiacenti spesso predice box sovrapposti per lo stesso oggetto. La NMS tiene la predizione con la confidenza più alta ed elimina ogni altra predizione con IoU sopra una soglia.

```
NMS(boxes, scores, iou_threshold):
    sort boxes by score descending
    keep = []
    while boxes not empty:
        pick the top-scoring box, add to keep
        remove every box with IoU > iou_threshold to the picked box
    return keep
```

Soglia tipica: 0.45 per il rilevamento di oggetti. I detector recenti sostituiscono la NMS standard con `soft-NMS`, `DIoU-NMS`, oppure imparano direttamente la soppressione (RT-DETR), ma lo scopo strutturale è lo stesso.

### La loss

La loss di YOLO è la somma pesata di tre loss:

```math
\begin{aligned}
L = {} & \lambda_{\text{coord}} \cdot L_{\text{box}}(\text{pred}, \text{target}, \text{where obj}=1) \\
+ {} & \lambda_{\text{obj}} \cdot L_{\text{obj}}(\text{pred}, 1, \text{where obj}=1) \\
+ {} & \lambda_{\text{noobj}} \cdot L_{\text{obj}}(\text{pred}, 0, \text{where obj}=0) \\
+ {} & \lambda_{\text{cls}} \cdot L_{\text{cls}}(\text{pred}, \text{target}, \text{where obj}=1)
\end{aligned}
```

Solo le celle che contengono un oggetto contribuiscono alle loss di regressione dei box e di classificazione. Le celle senza oggetti contribuiscono solo alla loss di objectness (insegnano al modello a restare in silenzio). `lambda_noobj` di solito è piccolo (~0.5), perché la grande maggioranza delle celle è vuota e altrimenti dominerebbe la loss totale.

Le varianti moderne sostituiscono la loss MSE sui box con CIoU / DIoU (che ottimizzano direttamente l'IoU), usano la focal loss per lo sbilanciamento tra classi e bilanciano l'objectness con la quality focal loss. La struttura a tre componenti non cambia.

### Metriche di detection

L'accuratezza non si trasferisce al rilevamento. Quattro numeri che invece funzionano:

- **Precision@IoU=0.5**: tra le predizioni contate come positive, quante sono davvero corrette.
- **Recall@IoU=0.5**: tra gli oggetti reali, quanti ne abbiamo trovati.
- **AP@0.5**: area sotto la curva precision-recall con soglia IoU 0.5; un numero per classe.
- **mAP@0.5:0.95**: media dell'AP sulle soglie IoU 0.5, 0.55, ..., 0.95. È la metrica di COCO; la più severa e la più informativa.

Riportale tutte e quattro. Un detector forte su mAP@0.5 ma debole su mAP@0.5:0.95 localizza in modo approssimativo ma non preciso; si corregge con una loss di regressione dei box migliore. Un detector con precision alta e recall bassa è troppo conservativo; abbassa la soglia di confidenza o aumenta il peso dell'objectness.

```figure
object-detection-nms
```

## Costruiscilo

### Passo 1: IoU

Il cavallo di battaglia dell'intera lezione. Lavora su due array di box nel formato `(x1, y1, x2, y2)`.

```python
import numpy as np

def box_iou(boxes_a, boxes_b):
    ax1, ay1, ax2, ay2 = boxes_a[:, 0], boxes_a[:, 1], boxes_a[:, 2], boxes_a[:, 3]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_x1 = np.maximum(ax1[:, None], bx1[None, :])
    inter_y1 = np.maximum(ay1[:, None], by1[None, :])
    inter_x2 = np.minimum(ax2[:, None], bx2[None, :])
    inter_y2 = np.minimum(ay2[:, None], by2[None, :])

    inter_w = np.clip(inter_x2 - inter_x1, 0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0, None)
    inter = inter_w * inter_h

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-8, None)
```

Restituisce una matrice `(N_a, N_b)` di IoU a coppie. Per confrontare con un singolo box di ground truth, dai a uno dei due array la forma `(1, 4)`.

### Passo 2: Non-max suppression

```python
def nms(boxes, scores, iou_threshold=0.45):
    order = np.argsort(-scores)
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        ious = box_iou(boxes[[i]], boxes[rest])[0]
        order = rest[ious <= iou_threshold]
    return np.array(keep, dtype=np.int64)
```

Deterministica, `O(N log N)` per via dell'ordinamento, e si comporta come `torchvision.ops.nms` a parità di input.

### Passo 3: Codifica e decodifica dei box

Converti tra coordinate in pixel e i target `(tx, ty, tw, th)` che la rete regredisce davvero.

```python
def encode(box_xyxy, cell_x, cell_y, stride, anchor_wh):
    x1, y1, x2, y2 = box_xyxy
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    w = x2 - x1
    h = y2 - y1
    off_x = np.clip(cx / stride - cell_x, 1e-6, 1 - 1e-6)
    off_y = np.clip(cy / stride - cell_y, 1e-6, 1 - 1e-6)
    tx = np.log(off_x / (1 - off_x))
    ty = np.log(off_y / (1 - off_y))
    tw = np.log(w / anchor_wh[0] + 1e-8)
    th = np.log(h / anchor_wh[1] + 1e-8)
    return np.array([tx, ty, tw, th])


def decode(tx_ty_tw_th, cell_x, cell_y, stride, anchor_wh):
    tx, ty, tw, th = tx_ty_tw_th
    cx = (sigmoid(tx) + cell_x) * stride
    cy = (sigmoid(ty) + cell_y) * stride
    w = anchor_wh[0] * np.exp(tw)
    h = anchor_wh[1] * np.exp(th)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))
```

Test: codifica un box il cui centro sta rigorosamente dentro la cella, poi decodificalo: dovresti riottenere il box originale a meno dell'errore in virgola mobile. `encode` memorizza l'offset del centro come logit, l'inverso della `sigmoid` in `decode`. Il clip mantiene finito il logit; un centro esattamente sul bordo di una cella si sposta al massimo di `1e-6` celle. `assign_targets` qui sotto memorizza gli stessi logit, così la testa si addestra nello spazio che `decode` si aspetta.

### Passo 4: Una testa YOLO minimale

Una singola convoluzione 1x1 su una feature map, con reshape a `(B, S, S, num_anchors, 5 + C)`.

```python
import torch
import torch.nn as nn

class YOLOHead(nn.Module):
    def __init__(self, in_c, num_anchors, num_classes):
        super().__init__()
        self.num_anchors = num_anchors
        self.num_classes = num_classes
        self.conv = nn.Conv2d(in_c, num_anchors * (5 + num_classes), kernel_size=1)

    def forward(self, x):
        n, _, h, w = x.shape
        y = self.conv(x)
        y = y.view(n, self.num_anchors, 5 + self.num_classes, h, w)
        y = y.permute(0, 3, 4, 1, 2).contiguous()
        return y
```

Forma dell'output: `(N, H, W, num_anchors, 5 + C)`. L'ultima dimensione contiene `[tx, ty, tw, th, obj, cls_0, ..., cls_{C-1}]`.

### Passo 5: Assegnazione del ground truth

Per ogni box di ground truth, decidi quale `(cella, anchor)` ne è responsabile.

```python
def assign_targets(boxes_xyxy, classes, anchors, stride, grid_size, num_classes):
    num_anchors = len(anchors)
    target = np.zeros((grid_size, grid_size, num_anchors, 5 + num_classes), dtype=np.float32)
    has_obj = np.zeros((grid_size, grid_size, num_anchors), dtype=bool)

    for box, cls in zip(boxes_xyxy, classes):
        x1, y1, x2, y2 = box
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        gx, gy = int(cx / stride), int(cy / stride)
        bw, bh = x2 - x1, y2 - y1

        ious = np.array([
            (min(bw, aw) * min(bh, ah)) / (bw * bh + aw * ah - min(bw, aw) * min(bh, ah))
            for aw, ah in anchors
        ])
        best = int(np.argmax(ious))
        aw, ah = anchors[best]

        off_x = np.clip(cx / stride - gx, 1e-6, 1 - 1e-6)
        off_y = np.clip(cy / stride - gy, 1e-6, 1 - 1e-6)
        target[gy, gx, best, 0] = np.log(off_x / (1 - off_x))
        target[gy, gx, best, 1] = np.log(off_y / (1 - off_y))
        target[gy, gx, best, 2] = np.log(bw / aw + 1e-8)
        target[gy, gx, best, 3] = np.log(bh / ah + 1e-8)
        target[gy, gx, best, 4] = 1.0
        target[gy, gx, best, 5 + cls] = 1.0
        has_obj[gy, gx, best] = True
    return target, has_obj
```

La scelta dell'anchor è «migliore IoU di forma con il ground truth»: un proxy economico che corrisponde all'assegnazione di YOLOv2/v3. Dalla v5 in poi si usano strategie più sofisticate (task-aligned matching, dynamic k) che raffinano la stessa idea.

### Passo 6: Le tre loss

```python
def yolo_loss(pred, target, has_obj, lambda_coord=5.0, lambda_obj=1.0, lambda_noobj=0.5, lambda_cls=1.0):
    has_obj_t = torch.from_numpy(has_obj).bool()
    target_t = torch.from_numpy(target).float()

    # box-regression loss: only on cells with objects
    box_pred = pred[..., :4][has_obj_t]
    box_true = target_t[..., :4][has_obj_t]
    loss_box = torch.nn.functional.mse_loss(box_pred, box_true, reduction="sum")

    # objectness loss
    obj_pred = pred[..., 4]
    obj_true = target_t[..., 4]
    loss_obj_pos = torch.nn.functional.binary_cross_entropy_with_logits(
        obj_pred[has_obj_t], obj_true[has_obj_t], reduction="sum")
    loss_obj_neg = torch.nn.functional.binary_cross_entropy_with_logits(
        obj_pred[~has_obj_t], obj_true[~has_obj_t], reduction="sum")

    # classification loss on cells with objects
    cls_pred = pred[..., 5:][has_obj_t]
    cls_true = target_t[..., 5:][has_obj_t]
    loss_cls = torch.nn.functional.binary_cross_entropy_with_logits(
        cls_pred, cls_true, reduction="sum")

    total = (lambda_coord * loss_box
             + lambda_obj * loss_obj_pos
             + lambda_noobj * loss_obj_neg
             + lambda_cls * loss_cls)
    return total, {"box": loss_box.item(), "obj_pos": loss_obj_pos.item(),
                   "obj_neg": loss_obj_neg.item(), "cls": loss_cls.item()}
```

Quattro pesi di loss che ogni tutorial su YOLO o fissa nel codice o esplora con uno sweep. I rapporti contano: `lambda_coord=5, lambda_noobj=0.5` riprende il paper originale di YOLOv1 e funziona ancora come default ragionevole.

### Passo 7: Pipeline di inferenza

Decodifica l'output grezzo della testa, applica sigmoid/exp, applica la soglia sull'objectness e poi la NMS.

```python
def postprocess(pred_tensor, anchors, stride, img_size, conf_threshold=0.25, iou_threshold=0.45):
    pred = pred_tensor.detach().cpu().numpy()
    grid_h, grid_w = pred.shape[1], pred.shape[2]
    num_anchors = len(anchors)

    boxes, scores, classes = [], [], []
    for gy in range(grid_h):
        for gx in range(grid_w):
            for a in range(num_anchors):
                tx, ty, tw, th, obj, *cls = pred[0, gy, gx, a]
                score = sigmoid(obj) * sigmoid(np.array(cls)).max()
                if score < conf_threshold:
                    continue
                cls_idx = int(np.argmax(cls))
                cx = (sigmoid(tx) + gx) * stride
                cy = (sigmoid(ty) + gy) * stride
                w = anchors[a][0] * np.exp(tw)
                h = anchors[a][1] * np.exp(th)
                boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
                scores.append(float(score))
                classes.append(cls_idx)

    if not boxes:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)
    boxes = np.array(boxes)
    scores = np.array(scores)
    classes = np.array(classes)
    keep = nms(boxes, scores, iou_threshold)
    return boxes[keep], scores[keep], classes[keep]
```

Questo è l'intero percorso di valutazione: testa -> decodifica -> soglia -> NMS.

## Usalo

`torchvision.models.detection` include detector di livello produzione con la stessa struttura concettuale. Caricare un modello preaddestrato richiede tre righe.

```python
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
model.eval()
with torch.no_grad():
    predictions = model([torch.randn(3, 400, 600)])
print(predictions[0].keys())
print(f"boxes:  {predictions[0]['boxes'].shape}")
print(f"scores: {predictions[0]['scores'].shape}")
print(f"labels: {predictions[0]['labels'].shape}")
```

Per le pipeline di inferenza in tempo reale lo standard è `ultralytics` (YOLOv8/v9): `from ultralytics import YOLO; model = YOLO('yolov8n.pt'); model(img)`. Il modello gestisce internamente decodifica e NMS e restituisce la stessa tripla `boxes / scores / labels` che hai costruito sopra.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-detection-metric-reader.md`: un prompt che trasforma una riga `precision, recall, AP, mAP@0.5:0.95` in una diagnosi di una riga e nel singolo esperimento successivo più utile.
- `outputs/skill-anchor-designer.md`: una skill che, dato un dataset di box di ground truth, esegue k-means su `(w, h)` e restituisce gli insiemi di anchor per ogni livello FPN più le statistiche di copertura che servono per scegliere il numero giusto di anchor.

## Esercizi

1. **(Facile)** Implementa `box_iou` e confrontala con `torchvision.ops.box_iou` su 1.000 coppie di box casuali. Verifica che la differenza assoluta massima sia sotto `1e-6`.
2. **(Medio)** Porta `yolo_loss` a una versione che usa la loss `CIoU` sui box al posto di MSE. Mostra, su un dataset sintetico di 100 immagini, che CIoU converge a un mAP@0.5:0.95 finale migliore di MSE nello stesso numero di epoch.
3. **(Difficile)** Implementa l'inferenza multi-scala: passa la stessa immagine al modello a tre risoluzioni, unisci le predizioni dei box ed esegui una sola NMS alla fine. Misura il miglioramento di mAP rispetto all'inferenza a scala singola su un set di test escluso dall'addestramento.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Anchor | "Box a priori" | Una forma di box predefinita in ogni cella della griglia, rispetto alla quale la rete predice delta invece di coordinate assolute |
| IoU | "Sovrapposizione" | Intersection-over-union di due box; la misura di similarità universale nel rilevamento |
| NMS | "Deduplica" | Algoritmo greedy che tiene le predizioni con lo score più alto e rimuove quelle sovrapposte oltre una soglia |
| Objectness | "C'è qualcosa qui" | Scalare per anchor e per cella che predice se un oggetto è centrato in quella cella |
| Grid stride | "Fattore di downsampling" | Pixel per cella della griglia; un input di 416 px con una testa a griglia 13 ha stride 32 |
| mAP | "Mean average precision" | Media dell'area sotto la curva precision-recall, mediata sulle classi e (per COCO) sulle soglie IoU |
| AP@0.5 | "AP di PASCAL VOC" | Average precision con soglia IoU 0.5; la versione permissiva della metrica |
| mAP@0.5:0.95 | "AP di COCO" | Media sulle soglie IoU 0.5..0.95 con passo 0.05; la versione severa e l'attuale standard della comunità |

## Letture consigliate

- [YOLOv1: You Only Look Once (Redmon et al., 2016)](https://arxiv.org/abs/1506.02640): il paper fondativo; ogni YOLO successivo è un raffinamento di questa struttura
- [YOLOv3 (Redmon & Farhadi, 2018)](https://arxiv.org/abs/1804.02767): il paper che ha introdotto le teste multi-scala in stile FPN; ancora il diagramma più chiaro
- [Ultralytics YOLOv8 docs](https://docs.ultralytics.com): l'attuale riferimento di produzione; copre formati di dataset, augmentation e ricette di addestramento
- [The Illustrated Guide to Object Detection (Jonathan Hui)](https://jonathan-hui.medium.com/object-detection-series-24d03a12f904): il miglior tour in linguaggio semplice dell'intero zoo dei detector; impagabile per capire come DETR, RetinaNet, FCOS e YOLO siano collegati
