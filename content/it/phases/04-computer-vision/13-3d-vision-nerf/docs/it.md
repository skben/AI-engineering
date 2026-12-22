# 3D Vision — Point Clouds & NeRFs

> La visione 3D esiste in due varianti. Le point cloud sono l'output grezzo del sensore. Le NeRF sono il campo volumetrico appreso. Entrambe rispondono a «che cosa c'è dove nello spazio».

**Type:** Learn + Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 03 (CNNs), Phase 1 Lesson 12 (Tensor Operations)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Distinguere le rappresentazioni 3D esplicite (point cloud, mesh, voxel) e implicite (signed distance field, NeRF) e sapere quando si usa ciascuna
- Capire il trucco della funzione simmetrica di PointNet, che rende una rete neurale invariante alle permutazioni su un insieme non ordinato di punti
- Seguire un forward pass di NeRF: ray casting, volumetric rendering, positional encoding, testa MLP per densità+colore
- Usare `nerfstudio` o `instant-ngp` per la ricostruzione 3D preaddestrata a partire da un piccolo insieme di immagini con posa nota

## Il problema

Una fotocamera produce un'immagine 2D. Un LIDAR produce un insieme di punti 3D senza ordine. Una pipeline di structure-from-motion produce una nuvola sparsa di keypoint 3D. Una NeRF ricostruisce un'intera scena 3D da una manciata di immagini con posa nota. Tutte queste sono «visione», ma nessuna somiglia al tensore denso che una CNN si aspetta.

La visione 3D conta perché quasi ogni task robotico di alto valore avviene in 3D: afferrare oggetti, evitare ostacoli, navigare, occlusione in AR, acquisizione di contenuti 3D. Un ingegnere della visione che capisce solo le immagini 2D resta escluso dalla parte del settore che cresce più in fretta (contenuti AR/VR, robotica, stack per la guida autonoma, ricostruzione 3D basata su NeRF per immobiliare o edilizia).

Le due rappresentazioni dominano per ragioni diverse. Le point cloud sono ciò che i sensori ti danno gratis. Le NeRF e i loro successori (3D Gaussian splatting, neural SDF) sono ciò che ottieni quando chiedi a una rete neurale di imparare una scena.

## Il concetto

### Point cloud

Una point cloud è un insieme non ordinato di $N$ punti in $\mathbb{R}^3$, ciascuno eventualmente con feature (colore, intensità, normale).

```
cloud = [
  (x1, y1, z1, r1, g1, b1),
  (x2, y2, z2, r2, g2, b2),
  ...
  (xN, yN, zN, rN, gN, bN),
]
```

Nessuna griglia, nessuna connettività. Due proprietà rendono il problema difficile per le reti neurali:

- **Invarianza alle permutazioni**: l'output non deve dipendere dall'ordine dei punti.
- **N variabile**: un solo modello deve gestire nuvole di dimensioni diverse.

PointNet (Qi et al., 2017) ha risolto entrambi i problemi con un'unica idea: applicare un MLP condiviso a ogni punto, poi aggregare con una funzione simmetrica (max pool). Il risultato è un vettore di dimensione fissa che non dipende dall'ordine.

```math
f(P) = \max_{p \in P} \mathop{\mathrm{MLP}}(p)
```

Questo è l'intero nucleo di PointNet. Le varianti più profonde (PointNet++, Point Transformer) aggiungono campionamento gerarchico e aggregazione locale, ma il trucco della funzione simmetrica non cambia.

### L'architettura di PointNet

```mermaid
flowchart LR
    PTS["N points<br/>(x, y, z)"] --> MLP1["shared MLP<br/>(64, 64)"]
    MLP1 --> MLP2["shared MLP<br/>(64, 128, 1024)"]
    MLP2 --> MAX["max pool<br/>(symmetric)"]
    MAX --> FEAT["global feature<br/>(1024,)"]
    FEAT --> FC["MLP classifier"]
    FC --> CLS["class logits"]

    style MLP1 fill:#dbeafe,stroke:#2563eb
    style MAX fill:#fef3c7,stroke:#d97706
    style CLS fill:#dcfce7,stroke:#16a34a
```

«MLP condiviso» significa che lo stesso MLP viene eseguito su ogni punto in modo indipendente. Per efficienza è implementato come una convoluzione 1x1 sulla dimensione dei punti.

### Neural Radiance Fields (NeRF)

Le NeRF (Mildenhall et al., 2020) hanno preso la domanda «possiamo ricostruire una scena 3D da N foto?» e hanno risposto con una rete neurale che è la scena. La rete mappa `(x, y, z, viewing_direction)` in `(density, colour)`. Renderizzare una nuova vista è un ciclo di ray casting su questa rete.

```
NeRF MLP:  (x, y, z, theta, phi) -> (sigma, r, g, b)

To render a pixel (u, v) of a new view:
  1. Cast a ray from the camera through pixel (u, v)
  2. Sample points along the ray at distances t_1, t_2, ..., t_N
  3. Query the MLP at each point
  4. Composite the colours weighted by (1 - exp(-sigma * dt))
  5. The sum is the rendered pixel colour
```

Una loss confronta il pixel renderizzato con il pixel di ground truth nelle foto di addestramento. La backprop attraverso il passo di rendering aggiorna l'MLP. Nessun ground truth 3D, nessuna geometria esplicita: la scena è memorizzata nei pesi dell'MLP.

### Positional encoding in NeRF

Un MLP semplice su `(x, y, z)` non riesce a rappresentare i dettagli ad alta frequenza, perché gli MLP hanno un bias spettrale verso le basse frequenze. NeRF risolve il problema codificando ogni coordinata in un vettore di feature di Fourier prima dell'MLP:

```math
\gamma(p) = \left(\sin(2^0 \pi p), \cos(2^0 \pi p), \sin(2^1 \pi p), \cos(2^1 \pi p), \ldots\right)
```

Fino a $L=10$ livelli di frequenza. È lo stesso trucco che i transformer usano per le posizioni e ricompare nel condizionamento sul tempo della diffusione (Lezione 10). Senza di esso, le NeRF risultano sfocate.

### Volumetric rendering

```math
\begin{aligned}
C(r) &= \sum_i T_i \left(1 - \exp(-\sigma_i \delta_i)\right) c_i \\[4pt]
T_i &= \exp\left(-\sum_{j<i} \sigma_j \delta_j\right) \\
\delta_i &= t_{i+1} - t_i
\end{aligned}
```

`T_i` è la trasmittanza: quanta luce sopravvive fino al punto $i$. `(1 - exp(-sigma_i * delta_i))` è l'opacità nel punto $i$. `c_i` è il colore. Il pixel finale è una somma pesata lungo il raggio.

### Che cosa ha sostituito le NeRF

Le NeRF pure sono lente da addestrare (ore) e lente da renderizzare (secondi per immagine). La discendenza da allora:

- **Instant-NGP** (2022): una codifica a hash grid sostituisce l'input di posizione dell'MLP; si addestra in secondi.
- **Mip-NeRF 360**: gestisce scene illimitate e anti-aliasing.
- **3D Gaussian Splatting** (2023): sostituisce il campo volumetrico con milioni di gaussiane 3D; si addestra in minuti, renderizza in tempo reale. L'attuale default di produzione.

Quasi ogni vero prodotto NeRF nel 2026 è in realtà 3D Gaussian splatting. Il modello mentale resta quello della NeRF.

### Dataset e benchmark

- **ShapeNet**: classificazione e segmentazione di modelli CAD 3D come point cloud.
- **ScanNet**: scansioni reali di interni per la segmentazione.
- **KITTI**: point cloud LIDAR di esterni per la guida autonoma.
- **NeRF Synthetic** / **Blended MVS**: dataset di immagini con posa per la view synthesis.
- Dataset **Mip-NeRF 360**: scene reali illimitate.

```figure
nerf-rays
```

## Costruiscilo

### Passo 1: Classificatore PointNet

```python
import torch
import torch.nn as nn

class PointNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(3, 64, 1),    nn.BatchNorm1d(64),   nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, 1),   nn.BatchNorm1d(64),   nn.ReLU(inplace=True),
        )
        self.mlp2 = nn.Sequential(
            nn.Conv1d(64, 128, 1),  nn.BatchNorm1d(128),  nn.ReLU(inplace=True),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 512),   nn.BatchNorm1d(512),  nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.BatchNorm1d(256),  nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # x: (N, 3, num_points) — transposed for Conv1d
        x = self.mlp1(x)
        x = self.mlp2(x)
        x = torch.max(x, dim=-1)[0]       # (N, 1024)
        return self.head(x)

pts = torch.randn(4, 3, 1024)
net = PointNet(num_classes=10)
print(f"output: {net(pts).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
```

Circa 1.6M parametri. Lavora su 1.024 punti per nuvola.

### Passo 2: Positional encoding

```python
def positional_encoding(x, L=10):
    """
    x: (..., D) -> (..., D * 2 * L)
    """
    freqs = 2.0 ** torch.arange(L, dtype=x.dtype, device=x.device)
    args = x.unsqueeze(-1) * freqs * 3.141592653589793
    sinc = torch.cat([args.sin(), args.cos()], dim=-1)
    return sinc.reshape(*x.shape[:-1], -1)

x = torch.randn(5, 3)
y = positional_encoding(x, L=10)
print(f"input:  {x.shape}")
print(f"encoded: {y.shape}     # (5, 60)")
```

Moltiplicare per `2^l * pi` dà frequenze progressivamente più alte.

### Passo 3: Un MLP NeRF minuscolo

```python
class TinyNeRF(nn.Module):
    def __init__(self, L_pos=10, L_dir=4, hidden=128):
        super().__init__()
        self.L_pos = L_pos
        self.L_dir = L_dir
        pos_dim = 3 * 2 * L_pos
        dir_dim = 3 * 2 * L_dir
        self.trunk = nn.Sequential(
            nn.Linear(pos_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),  nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),  nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),  nn.ReLU(inplace=True),
        )
        self.sigma = nn.Linear(hidden, 1)
        self.color = nn.Sequential(
            nn.Linear(hidden + dir_dim, hidden // 2), nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, 3), nn.Sigmoid(),
        )

    def forward(self, x, d):
        x_enc = positional_encoding(x, self.L_pos)
        d_enc = positional_encoding(d, self.L_dir)
        h = self.trunk(x_enc)
        sigma = torch.relu(self.sigma(h)).squeeze(-1)
        rgb = self.color(torch.cat([h, d_enc], dim=-1))
        return sigma, rgb

nerf = TinyNeRF()
x = torch.randn(128, 3)
d = torch.randn(128, 3)
s, c = nerf(x, d)
print(f"sigma: {s.shape}   rgb: {c.shape}")
```

Minuscolo rispetto alla NeRF originale (che ha 2 tronchi MLP di profondità 8). Sufficiente per mostrare l'architettura.

### Passo 4: Volumetric rendering lungo un raggio

```python
def volumetric_render(sigma, rgb, t_vals):
    """
    sigma: (..., N_samples)
    rgb:   (..., N_samples, 3)
    t_vals: (N_samples,) distances along the ray
    """
    delta = torch.cat([t_vals[1:] - t_vals[:-1], torch.full_like(t_vals[:1], 1e10)])
    alpha = 1.0 - torch.exp(-sigma * delta)
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], dim=-1), dim=-1)[..., :-1]
    weights = alpha * trans
    rendered = (weights.unsqueeze(-1) * rgb).sum(dim=-2)
    depth = (weights * t_vals).sum(dim=-1)
    return rendered, depth, weights


N = 64
t_vals = torch.linspace(2.0, 6.0, N)
sigma = torch.rand(N) * 0.5
rgb = torch.rand(N, 3)
rendered, depth, weights = volumetric_render(sigma, rgb, t_vals)
print(f"rendered colour: {rendered.tolist()}")
print(f"depth:           {depth.item():.2f}")
```

Un raggio, 64 campioni, composti in un singolo pixel RGB e in una profondità.

## Usalo

Per il lavoro reale:

- `nerfstudio` (Tancik et al.): l'attuale libreria di riferimento per NeRF / Instant-NGP / Gaussian Splatting. Riga di comando più un viewer web.
- `pytorch3d` (Meta): rendering differenziabile, utility per point cloud, operazioni su mesh.
- `open3d`: elaborazione di point cloud, registrazione, visualizzazione.

Per il deploy, il 3D Gaussian splatting ha in gran parte sostituito le NeRF pure perché renderizza 100 volte più in fretta. La qualità della ricostruzione è comparabile.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-3d-task-router.md`: un prompt che indirizza verso la rappresentazione 3D giusta (point cloud, mesh, voxel, NeRF, Gaussian splat) in base al task e ai dati di input.
- `outputs/skill-point-cloud-loader.md`: una skill che scrive un `Dataset` PyTorch per file .ply / .pcd / .xyz con normalizzazione, centratura e campionamento dei punti corretti.

## Esercizi

1. **(Facile)** Mostra che PointNet è invariante alle permutazioni: passa la stessa nuvola due volte, una con i punti mescolati. Verifica che gli output siano identici a meno del rumore in virgola mobile.
2. **(Medio)** Implementa una funzione minimale di generazione dei raggi che, dati parametri intrinseci e posa della camera, produca origini e direzioni dei raggi per ogni pixel di un'immagine H x W.
3. **(Difficile)** Addestra una TinyNeRF su un dataset sintetico di viste renderizzate di un cubo colorato (generate con rendering differenziabile o un semplice ray tracer). Riporta la loss di rendering alle epoch 1, 10 e 100. A quale epoch il modello produce viste riconoscibili?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Point cloud | "Punti 3D da LIDAR" | Insieme non ordinato di (x, y, z) + feature opzionali per punto |
| PointNet | "La prima rete neurale sulle point cloud" | MLP condiviso per punto + pool simmetrico (max); invariante alle permutazioni per costruzione |
| NeRF | "L'MLP che è la scena" | Rete che mappa (x, y, z, dir) in (densità, colore); renderizzata tramite ray casting |
| Positional encoding | "Feature di Fourier" | Codificare ogni coordinata in sin/cos a più frequenze per superare il bias verso le basse frequenze dell'MLP |
| Volumetric rendering | "Integrazione lungo il raggio" | Comporre i campioni lungo un raggio in un singolo pixel usando trasmittanza e alpha |
| Instant-NGP | "NeRF con hash grid" | Sostituisce l'MLP delle coordinate di NeRF con una hash grid multirisoluzione; 100-1000x più veloce |
| 3D Gaussian splatting | "Milioni di gaussiane" | Scena = insieme di gaussiane 3D; renderizza in tempo reale, si addestra in minuti |
| SDF | "Signed distance field" | Funzione che restituisce la distanza con segno dalla superficie più vicina; un'altra rappresentazione implicita |

## Letture consigliate

- [PointNet (Qi et al., 2017)](https://arxiv.org/abs/1612.00593): il classificatore invariante alle permutazioni
- [NeRF (Mildenhall et al., 2020)](https://arxiv.org/abs/2003.08934): il paper che ha trasformato la ricostruzione 3D da foto in un problema di reti neurali
- [Instant-NGP (Müller et al., 2022)](https://arxiv.org/abs/2201.05989): hash grid, accelerazione di 1000x
- [3D Gaussian Splatting (Kerbl et al., 2023)](https://arxiv.org/abs/2308.04079): l'architettura che ha sostituito le NeRF in produzione
