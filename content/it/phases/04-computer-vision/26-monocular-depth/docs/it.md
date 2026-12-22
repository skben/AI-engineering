# Stima della profondità monoculare e della geometria

> Una mappa di profondità è un'immagine a canale singolo in cui ogni pixel è una distanza dalla camera. Predirla da un singolo frame RGB era impossibile senza stereo o LiDAR. Nel 2026 un encoder ViT congelato più una head leggera arriva a pochi punti percentuali dal ground truth.

**Type:** Build + Use
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 14 (ViT), Phase 4 Lesson 17 (Self-Supervised Vision), Phase 4 Lesson 07 (U-Net)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Distinguere profondità relativa e metrica e dire quale delle due risolve ciascun modello di produzione (MiDaS, Marigold, Depth Anything V3, ZoeDepth)
- Usare Depth Anything V3 (backbone DINOv2) per predire la profondità di immagini singole arbitrarie senza calibrazione
- Spiegare perché la profondità monoculare funziona da una sola immagine (indizi di prospettiva, gradienti di texture, prior appresi) e che cosa non può recuperare (scala assoluta, geometria occlusa)
- Sollevare i rilevamenti 2D a punti 3D usando una mappa di profondità e i parametri intrinseci della camera pinhole

## Il problema

La profondità è l'asse mancante nella computer vision 2D. Dato un RGB, sai dove le cose appaiono sul piano immagine; non sai quanto sono lontane. I sensori di profondità (sistemi stereo, LiDAR, time-of-flight) risolvono il problema direttamente ma sono costosi, fragili e limitati nella portata.

La stima della profondità monoculare, cioè predire la profondità da un singolo frame RGB, produceva risultati sfocati e inaffidabili. Nel 2026 i grandi encoder preaddestrati hanno cambiato le cose: Depth Anything V3 usa un backbone DINOv2 congelato e produce mappe di profondità che generalizzano su domini indoor, outdoor, medicali e satellitari. Marigold riformula la profondità come problema di diffusione condizionata. ZoeDepth regredisce vere distanze metriche.

La profondità è anche il ponte tra rilevamento 2D e comprensione 3D: moltiplica i pixel di un box rilevato per la profondità e sollevi l'oggetto 2D in una point cloud 3D. È il nucleo di ogni sistema di occlusione AR, di ogni pipeline di evitamento ostacoli e di ogni robot "prendi la tazza".

## Il concetto

### Profondità relativa vs metrica

- **Profondità relativa** — valori `z` ordinati senza un'unità del mondo reale. "Il pixel A è più vicino del pixel B, ma il rapporto tra le distanze non è ancorato ai metri."
- **Profondità metrica** — distanza assoluta in metri dalla camera. Richiede che il modello abbia appreso la relazione statistica tra indizi dell'immagine e distanza reale.

MiDaS e Depth Anything V3 producono profondità relativa. Marigold produce profondità relativa. ZoeDepth, UniDepth e Metric3D producono profondità metrica. I modelli metrici sono sensibili ai parametri intrinseci della camera; quelli relativi no.

### Il pattern encoder-decoder

```mermaid
flowchart LR
    IMG["Image (H x W x 3)"] --> ENC["Frozen ViT encoder<br/>(DINOv2 / DINOv3)"]
    ENC --> FEATS["Dense features<br/>(H/14, W/14, d)"]
    FEATS --> DEC["Depth decoder<br/>(conv upsampler,<br/>DPT-style)"]
    DEC --> DEPTH["Depth map<br/>(H, W, 1)"]

    style ENC fill:#dbeafe,stroke:#2563eb
    style DEC fill:#fef3c7,stroke:#d97706
    style DEPTH fill:#dcfce7,stroke:#16a34a
```

Depth Anything V3 congela l'encoder e addestra solo il decoder in stile DPT. L'encoder fornisce feature ricche; il decoder le interpola fino alla risoluzione dell'immagine e regredisce la profondità.

### Perché una sola immagine produce profondità

Un'immagine 2D contiene molti indizi monoculari che correlano con la profondità:

- **Prospettiva** — le linee parallele in 3D convergono in 2D.
- **Gradiente di texture** — le superfici lontane hanno texture più piccola e più densa.
- **Ordine di occlusione** — gli oggetti più vicini occludono quelli più lontani.
- **Costanza della dimensione** — oggetti noti (auto, persone) danno una scala approssimativa.
- **Prospettiva atmosferica** — nelle scene all'aperto gli oggetti distanti appaiono più nebbiosi e più azzurri.

Un ViT addestrato su miliardi di immagini interiorizza questi indizi. Con abbastanza dati e un backbone forte, la profondità monoculare raggiunge un'accuratezza ragionevole senza alcuna supervisione 3D esplicita.

### Che cosa la profondità monoculare non può fare

- **Scala metrica assoluta** senza parametri intrinseci o un oggetto noto nella scena. La rete può predire "la tazza è lontana il doppio del cucchiaio" senza sapere se la tazza è a 1 m o a 10 m.
- **Geometria occlusa** — il retro di una sedia non si vede e non può essere dedotto in modo affidabile.
- **Superfici davvero prive di texture / riflettenti** — specchi, vetro, pareti uniformi. La rete riporta una profondità plausibile ma sbagliata.

### Depth Anything V3 nel 2026

- ViT-L/14 DINOv2 standard come encoder (congelato).
- Decoder DPT.
- Addestrato su coppie di immagini con posa da fonti diverse (non serve supervisione esplicita di profondità oltre alla consistenza fotometrica).
- Predice una geometria spazialmente coerente da **un numero arbitrario di input visivi, con o senza pose della camera note**.
- SOTA su profondità monoculare, geometria any-view, rendering visivo e stima della posa della camera.

È il modello drop-in da chiamare quando nel 2026 ti serve la profondità.

### Marigold — diffusione per la profondità

Marigold (Ke et al., CVPR 2024) riformula la stima della profondità come diffusione condizionata immagine-su-immagine. Condizionamento: RGB. Target: mappa di profondità. Usa come backbone una U-Net di Stable Diffusion 2 preaddestrata. Le mappe di profondità in output sono eccezionalmente nitide sui bordi degli oggetti. Compromesso: inferenza più lenta dei modelli feed-forward (10-50 passi di denoising).

### Parametri intrinseci e camera pinhole

Per sollevare un pixel `(u, v)` con profondità `d` a un punto 3D `(X, Y, Z)` nelle coordinate della camera:

```math
\begin{aligned}
f_x, f_y, c_x, c_y &= \text{camera intrinsics} \\
X &= (u - c_x) \cdot d / f_x \\
Y &= (v - c_y) \cdot d / f_y \\
Z &= d
\end{aligned}
```

I parametri intrinseci vengono dai metadati EXIF, da un pattern di calibrazione o da uno stimatore monoculare di intrinseci (Perspective Fields, UniDepth). Senza intrinseci puoi comunque renderizzare una point cloud assumendo un FOV di 60-70° e un punto principale al centro dell'immagine. Va bene per la visualizzazione, non per la misura.

### Valutazione

Due metriche standard:

- **AbsRel** (errore relativo assoluto): `mean(|d_pred - d_gt| / d_gt)`. Più basso è meglio. 0.05-0.1 per i modelli di produzione.
- **delta < 1.25** (accuratezza a soglia): frazione di pixel in cui `max(d_pred/d_gt, d_gt/d_pred) < 1.25`. Più alto è meglio. 0.9+ per lo stato dell'arte.

Per la profondità relativa (Depth Anything V3, MiDaS), la valutazione usa versioni di entrambe le metriche invarianti a scala e traslazione.

```figure
depth-sweep
```

## Costruiscilo

### Passo 1: metriche di profondità

```python
import torch

def abs_rel_error(pred, target, mask=None):
    if mask is not None:
        pred = pred[mask]
        target = target[mask]
    return (torch.abs(pred - target) / target.clamp(min=1e-6)).mean().item()


def delta_accuracy(pred, target, threshold=1.25, mask=None):
    if mask is not None:
        pred = pred[mask]
        target = target[mask]
    ratio = torch.maximum(pred / target.clamp(min=1e-6), target / pred.clamp(min=1e-6))
    return (ratio < threshold).float().mean().item()
```

Maschera sempre i pixel di profondità non validi (zero, NaN, saturi) prima della valutazione.

### Passo 2: allineamento di scala e traslazione

Per i modelli di profondità relativa, allinea la predizione al ground truth prima di calcolare le metriche. Fit ai minimi quadrati di `a * pred + b = target`:

```python
def align_scale_shift(pred, target, mask=None):
    if mask is not None:
        p = pred[mask]
        t = target[mask]
    else:
        p = pred.flatten()
        t = target.flatten()
    A = torch.stack([p, torch.ones_like(p)], dim=1)
    coeffs, *_ = torch.linalg.lstsq(A, t.unsqueeze(-1))
    a, b = coeffs[:2, 0]
    return a * pred + b
```

Esegui `align_scale_shift` prima di `abs_rel_error` quando valuti MiDaS / Depth Anything.

### Passo 3: solleva la profondità a una point cloud

```python
import numpy as np

def depth_to_point_cloud(depth, intrinsics):
    H, W = depth.shape
    fx, fy, cx, cy = intrinsics
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack([x, y, z], axis=-1)


depth = np.random.uniform(0.5, 4.0, (240, 320))
intr = (320.0, 320.0, 160.0, 120.0)
pc = depth_to_point_cloud(depth, intr)
print(f"point cloud shape: {pc.shape}  (H, W, 3)")
```

Una funzione, ogni applicazione con sollevamento 3D. Esporta la point cloud in `.ply` e aprila in MeshLab o CloudCompare.

### Passo 4: smoke test con una scena di profondità sintetica

```python
def synthetic_depth(size=96):
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    # Floor: linear gradient from near (top) to far (bottom)
    depth = 1.0 + (yy / size) * 4.0
    # Box in the middle: closer
    mask = (np.abs(xx - size / 2) < size / 6) & (np.abs(yy - size * 0.6) < size / 6)
    depth[mask] = 2.0
    return depth.astype(np.float32)


gt = torch.from_numpy(synthetic_depth(96))
pred = gt + 0.3 * torch.randn_like(gt)  # simulated prediction
aligned = align_scale_shift(pred, gt)
print(f"before align  absRel = {abs_rel_error(pred, gt):.3f}")
print(f"after align   absRel = {abs_rel_error(aligned, gt):.3f}")
```

### Passo 5: uso di Depth Anything V2 (riferimento)

```python
import numpy as np
from transformers import pipeline
from PIL import Image

pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Large-hf")

image = Image.open("street.jpg").convert("RGB")
out = pipe(image)
depth_np = np.array(out["depth"])
```

Tre righe. `out["depth"]` è una PIL in scala di grigi; convertila in numpy per fare i calcoli. Depth Anything 3 (novembre 2025) non si carica con questa pipeline. Ha un proprio pacchetto `depth_anything_3`: `DepthAnything3.from_pretrained("depth-anything/DA3MONO-LARGE")` carica il modello monoculare relativo, e `model.inference(images).depth` restituisce un array di profondità `[N, H, W]`.

## Usalo

- **Depth Anything V3** (Meta AI / ByteDance, 2024-2026) — il default per la profondità relativa. Il modello con backbone ViT-large più veloce in produzione.
- **Marigold** (ETH, 2024) — la più alta qualità visiva, inferenza lenta.
- **UniDepth** (ETH, 2024) — profondità metrica con stima dei parametri intrinseci della camera.
- **ZoeDepth** (Intel, 2023) — profondità metrica; più vecchio, ancora affidabile.
- **MiDaS v3.1** — legacy ma stabile; buona baseline per il confronto.

Pattern di integrazione tipico:

1. Arriva un frame RGB.
2. Il modello di profondità produce la mappa di profondità.
3. Il detector produce i box.
4. Solleva i centroidi dei box a 3D attraverso la profondità; fondili con la point cloud se disponibile.
5. A valle: occlusione AR, pianificazione del percorso, stima delle dimensioni degli oggetti, sostituzione dello stereo.

Per l'uso real-time, Depth Anything V2 Small (quantizzato INT8) raggiunge ~30 fps su una GPU consumer a 518x518.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-depth-model-picker.md` — sceglie tra Depth Anything V3, Marigold, UniDepth, MiDaS dati latenza, necessità di profondità metrica o relativa e tipo di scena.
- `outputs/skill-depth-to-pointcloud.md` — una skill che costruisce point cloud da mappe di profondità con una corretta gestione dei parametri intrinseci e l'esportazione in `.ply`.

## Esercizi

1. **(Facile)** Esegui Depth Anything V2 su 10 immagini qualsiasi della tua scrivania. Salva la profondità come PNG in scala di grigi e ispezionala. Individua un oggetto la cui profondità predetta sembra sbagliata e spiega perché gli indizi monoculari hanno fallito.
2. **(Media)** Dati RGB + profondità da Depth Anything V2, solleva a una point cloud e renderizza con `open3d`. Confronta due scene (indoor / outdoor) e annota quale appare più credibile.
3. **(Difficile)** Prendi cinque coppie di immagini che differiscono solo per la posizione di un oggetto noto (ad esempio una bottiglia spostata di 30 cm più vicina). Usa UniDepth per predire la profondità metrica su entrambe. Riporta la differenza di distanza predetta rispetto ai veri 30 cm.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Profondità monoculare | "Profondità da singola immagine" | Stima della profondità da un solo frame RGB, senza stereo né LiDAR |
| Profondità relativa | "Profondità ordinata" | Valori z ordinati senza unità del mondo reale |
| Profondità metrica | "Distanza assoluta" | Profondità in metri; richiede calibrazione o un modello addestrato con supervisione metrica |
| AbsRel | "Errore relativo assoluto" | Media di $\lvert d_{\text{pred}} - d_{\text{gt}} \rvert / d_{\text{gt}}$; metrica standard di profondità |
| Delta accuracy | "delta < 1.25" | Frazione di pixel con predizione entro il 25% del ground truth |
| Camera pinhole | "fx, fy, cx, cy" | Il modello di camera usato per sollevare (u, v, d) a (X, Y, Z) |
| DPT | "Dense Prediction Transformer" | Il decoder convoluzionale usato sopra encoder ViT congelati per la profondità |
| Backbone DINOv2 | "Il motivo per cui funziona" | Feature self-supervised che generalizzano tra domini senza etichette di profondità |

## Letture consigliate

- [Depth Anything V3 paper page](https://depth-anything.github.io/) — profondità monoculare SOTA con encoder DINOv2
- [Marigold (Ke et al., CVPR 2024)](https://marigoldmonodepth.github.io/) — stima della profondità basata su diffusione
- [UniDepth (Piccinelli et al., 2024)](https://arxiv.org/abs/2403.18913) — profondità metrica con parametri intrinseci
- [MiDaS v3.1 (Intel ISL)](https://github.com/isl-org/MiDaS) — la baseline canonica di profondità relativa
- [DINOv3 blog post (Meta)](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) — la famiglia di encoder che alza l'accuratezza della profondità
