# Rilevamento di keypoint e stima della posa

> Una posa è un insieme ordinato di keypoint. Un detector di keypoint è un regressore di heatmap. Tutto il resto è contabilità.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 06 (Detection), Phase 4 Lesson 07 (U-Net)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Distinguere la stima di posa top-down da quella bottom-up e dire quando si usa ciascuna
- Regredire heatmap per K keypoint con un target gaussiano per keypoint ed estrarre le coordinate dei keypoint in inferenza
- Spiegare i Part Affinity Fields (PAF) e come le pipeline bottom-up associano i keypoint in istanze
- Usare MediaPipe Pose o MMPose per la stima di keypoint in produzione e capirne il formato di output

## Il problema

I task sui keypoint si nascondono sotto molti nomi: posa umana (17 giunture del corpo), landmark del volto (68 o 478 punti), mano (21 punti), posa di animali, posa di oggetti per la robotica, landmark anatomici in medicina. Tutti condividono la stessa struttura: rilevare K punti discreti su un oggetto e produrre le loro coordinate (x, y).

La stima della posa è la base di motion capture, app di fitness, analisi sportiva, controllo gestuale, animazione, prova virtuale in AR e presa robotica. Il caso 2D è maturo; la posa 3D (stimare le posizioni delle giunture in coordinate del mondo da una sola telecamera) è l'attuale frontiera della ricerca.

La questione ingegneristica è la scala. La posa di una singola persona su una singola immagine è un problema da 20ms. La posa multi-persona in una folla a 30 fps è un problema diverso, con architetture diverse.

## Il concetto

### Top-down vs bottom-up

```mermaid
flowchart LR
    subgraph TD["Top-down pipeline"]
        A1["Detect person boxes"] --> A2["Crop each box"]
        A2 --> A3["Per-box keypoint model<br/>(HRNet, ViTPose)"]
    end
    subgraph BU["Bottom-up pipeline"]
        B1["One pass over image"] --> B2["All keypoint heatmaps<br/>+ association field"]
        B2 --> B3["Group keypoints into<br/>instances (greedy matching)"]
    end

    style TD fill:#dbeafe,stroke:#2563eb
    style BU fill:#fef3c7,stroke:#d97706
```

- **Top-down** — prima rileva le persone, poi esegui un modello di keypoint per persona su ogni crop. La massima accuratezza; scala linearmente con il numero di persone.
- **Bottom-up** — un solo forward pass predice tutti i keypoint più un campo di associazione; poi li raggruppi. Tempo costante indipendentemente dalla dimensione della folla.

Il top-down (HRNet, ViTPose) è il leader in accuratezza; il bottom-up (OpenPose, HigherHRNet) è il leader in throughput per le scene affollate.

### Regressione di heatmap

Invece di regredire `(x, y)` direttamente, predici una heatmap `H x W` per keypoint con una macchia gaussiana centrata nella posizione vera.

```math
\text{target}[k, y, x] = \exp\left(-\frac{(x - \mathit{cx}_k)^2 + (y - \mathit{cy}_k)^2}{2 \sigma^2}\right)
```

In inferenza, l'argmax di ciascuna heatmap è la posizione predetta del keypoint.

Perché le heatmap funzionano meglio della regressione diretta: la struttura spaziale della rete (la feature map convoluzionale) si allinea naturalmente con l'output spaziale. I target gaussiani inoltre regolarizzano: un piccolo errore di localizzazione produce una piccola loss, non zero.

### Localizzazione sub-pixel

L'argmax dà coordinate intere. Per una precisione sub-pixel, raffina adattando una parabola all'argmax e ai suoi vicini, oppure sposta l'argmax verso il vicino più alto con `dx = 0.25 * (heatmap[y, x+1] - heatmap[y, x-1])` e lo stesso per `dy`, come fa il codice.

### Part Affinity Fields (PAF)

Il trucco di OpenPose per l'associazione bottom-up. Per ogni coppia di keypoint connessi (ad esempio spalla sinistra e gomito sinistro), predici un campo a 2 canali che codifica il vettore unitario che punta dall'uno all'altro. Per associare una spalla al suo gomito, integra il PAF lungo la linea che collega le coppie candidate; viene abbinata la coppia con l'integrale più alto.

```
For each connection (limb):
  PAF channels: 2 (unit vector x, y)
  Line integral: sum over sample points of (PAF . line_direction)
  Higher integral = stronger match
```

Elegante e scala a folle di qualsiasi dimensione senza crop per persona.

### Keypoint COCO

Il dataset standard per la posa del corpo: 17 keypoint per persona, con PCK (Percentage of Correct Keypoints) e OKS (Object Keypoint Similarity) come metriche. L'OKS è l'analogo dell'IoU per i keypoint ed è ciò che riporta la mAP@OKS di COCO.

### 2D vs 3D

- **Posa 2D** — coordinate dell'immagine; risolta a qualità di produzione (MediaPipe, HRNet, ViTPose).
- **Posa 3D** — coordinate del mondo / della camera; ancora ricerca attiva. Approcci comuni:
  - Sollevare le predizioni 2D a 3D con un piccolo MLP (VideoPose3D).
  - Regressione 3D diretta dall'immagine (PyMAF, MHFormer).
  - Setup multi-vista (CMU Panoptic) per il ground truth.

```figure
cv3-pose-heatmap
```

## Costruiscilo

### Passo 1: target heatmap gaussiano

```python
import numpy as np
import torch

def gaussian_heatmap(size, cx, cy, sigma=2.0):
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)).astype(np.float32)

hm = gaussian_heatmap(64, 32, 32, sigma=2.0)
print(f"peak: {hm.max():.3f} at ({hm.argmax() % 64}, {hm.argmax() // 64})")
```

Le heatmap per keypoint impilate lungo un asse dei canali danno il tensore target completo.

### Passo 2: una piccola head per keypoint

Un modello in stile U-Net che produce K canali di heatmap.

```python
import torch.nn as nn
import torch.nn.functional as F

class TinyKeypointNet(nn.Module):
    def __init__(self, num_keypoints=4, base=16):
        super().__init__()
        self.down1 = nn.Sequential(nn.Conv2d(3, base, 3, 2, 1), nn.ReLU(inplace=True))
        self.down2 = nn.Sequential(nn.Conv2d(base, base * 2, 3, 2, 1), nn.ReLU(inplace=True))
        self.mid = nn.Sequential(nn.Conv2d(base * 2, base * 2, 3, 1, 1), nn.ReLU(inplace=True))
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.up2 = nn.ConvTranspose2d(base, num_keypoints, 2, 2)

    def forward(self, x):
        h1 = self.down1(x)
        h2 = self.down2(h1)
        h3 = self.mid(h2)
        u1 = self.up1(h3)
        return self.up2(u1)
```

Input `(N, 3, H, W)`, output `(N, K, H, W)`. La loss è l'MSE per pixel rispetto ai target gaussiani.

### Passo 3: inferenza — estrarre le coordinate dei keypoint

```python
def heatmap_to_coords(heatmaps):
    """
    heatmaps: (N, K, H, W)
    returns:  (N, K, 2) float coordinates in image pixels
    """
    N, K, H, W = heatmaps.shape
    hm = heatmaps.reshape(N, K, -1)
    idx = hm.argmax(dim=-1)
    ys = (idx // W).float()
    xs = (idx % W).float()
    return torch.stack([xs, ys], dim=-1)

coords = heatmap_to_coords(torch.randn(2, 4, 32, 32))
print(f"coords: {coords.shape}")  # (2, 4, 2)
```

Una riga in inferenza. Per il raffinamento sub-pixel, interpola attorno all'argmax.

### Passo 4: dataset sintetico di keypoint

Semplice: disegna quattro punti su una tela bianca e impara a predirli.

```python
def make_synthetic_sample(size=64):
    img = np.ones((3, size, size), dtype=np.float32)
    rng = np.random.default_rng()
    kps = rng.integers(8, size - 8, size=(4, 2))
    for cx, cy in kps:
        img[:, cy - 2:cy + 2, cx - 2:cx + 2] = 0.0
    hms = np.stack([gaussian_heatmap(size, cx, cy) for cx, cy in kps])
    return img, hms, kps
```

Abbastanza facile perché un piccolo modello lo impari in un minuto.

### Passo 5: addestramento

```python
model = TinyKeypointNet(num_keypoints=4)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)

for step in range(200):
    batch = [make_synthetic_sample() for _ in range(16)]
    imgs = torch.from_numpy(np.stack([b[0] for b in batch]))
    hms = torch.from_numpy(np.stack([b[1] for b in batch]))
    pred = model(imgs)
    # Upsample pred to full resolution
    pred = F.interpolate(pred, size=hms.shape[-2:], mode="bilinear", align_corners=False)
    loss = F.mse_loss(pred, hms)
    opt.zero_grad(); loss.backward(); opt.step()
```

## Usalo

- **MediaPipe Pose** — lo stimatore di posa di produzione di Google; include runtime WebGL + mobile con latenza sotto i 10ms.
- **MMPose** (OpenMMLab) — codebase di ricerca completo; ogni architettura SOTA con pesi preaddestrati.
- **YOLOv8-pose** — la posa multi-persona real-time più veloce, con un solo forward pass.
- **transformers HumanDPT / PoseAnything** — approcci vision-language più recenti per la posa a vocabolario aperto (qualsiasi oggetto, qualsiasi insieme di keypoint).

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-pose-stack-picker.md` — un prompt che sceglie MediaPipe / YOLOv8-pose / HRNet / ViTPose date latenza, dimensione della folla e necessità di 2D o 3D.
- `outputs/skill-heatmap-to-coords.md` — una skill che scrive la routine sub-pixel da heatmap a coordinate usata da ogni modello di posa di produzione.

## Esercizi

1. **(Facile)** Addestra il piccolo modello di keypoint sul dataset sintetico a 4 punti. Riporta l'errore L2 medio tra keypoint predetti e veri dopo 200 passi.
2. **(Media)** Aggiungi il raffinamento sub-pixel: data la posizione dell'argmax, adatta una parabola 1D lungo x e y a partire dai pixel vicini. Riporta il guadagno di accuratezza rispetto all'argmax intero.
3. **(Difficile)** Costruisci un dataset sintetico a 2 persone in cui ogni immagine mostra due istanze del pattern a 4 keypoint. Addestra una pipeline bottom-up con PAF che predicano quale keypoint appartiene a quale istanza, e valuta l'OKS.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Keypoint | "Un landmark" | Un punto specifico e ordinato su un oggetto (giuntura, angolo, caratteristica) |
| Posa | "Lo scheletro" | Un insieme ordinato di keypoint appartenenti a una sola istanza |
| Top-down | "Prima rileva, poi la posa" | Pipeline a due stadi: detector di persone + modello di keypoint per crop; la massima accuratezza |
| Bottom-up | "Prima la posa, poi raggruppa" | Predizione di tutti i keypoint in un solo passaggio + raggruppamento; tempo costante rispetto alla folla |
| Heatmap | "Target gaussiano" | Tensore H x W per keypoint con il picco nella posizione vera; il target di regressione preferito |
| PAF | "Part Affinity Field" | Campo di vettori unitari a 2 canali che codifica le direzioni degli arti; usato per raggruppare i keypoint in istanze |
| OKS | "IoU dei keypoint" | Object Keypoint Similarity; la metrica COCO per la posa |
| HRNet | "High-Resolution Net" | L'architettura di keypoint top-down dominante; mantiene feature ad alta risoluzione lungo tutta la rete |

## Letture consigliate

- [OpenPose (Cao et al., 2017)](https://arxiv.org/abs/1812.08008) — bottom-up con PAF; ancora la migliore trattazione dell'approccio
- [HRNet (Sun et al., 2019)](https://arxiv.org/abs/1902.09212) — l'architettura di riferimento top-down
- [ViTPose (Xu et al., 2022)](https://arxiv.org/abs/2204.12484) — un ViT semplice come backbone per la posa; attuale SOTA su molti benchmark
- [MediaPipe Pose](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker) — posa real-time di produzione; lo stack deployato più veloce nel 2026
