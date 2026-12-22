# 3D Gaussian Splatting da zero

> Una scena è una nuvola di milioni di Gaussiane 3D. Ognuna ha una posizione, un orientamento, una scala, un'opacità e un colore che dipende dalla direzione di osservazione. Le rasterizzi, fai la backprop attraverso la rasterizzazione, fatto.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 13 (3D Vision & NeRF), Phase 1 Lesson 12 (Tensor Operations), Phase 4 Lesson 10 (Diffusion basics optional)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Spiegare perché il 3D Gaussian Splatting ha sostituito NeRF come default di produzione per la ricostruzione 3D fotorealistica nel 2026
- Indicare i sei parametri per Gaussiana (posizione, quaternione di rotazione, scala, opacità, colore in armoniche sferiche, feature opzionale) e quanti float contribuisce ciascuno
- Implementare da zero un rasterizzatore di 2D Gaussian splatting con l'alpha compositing, poi mostrare come il caso 3D si proietta nello stesso ciclo
- Usare `nerfstudio`, `gsplat` o `SuperSplat` per ricostruire una scena da 20-50 foto ed esportare verso l'estensione glTF `KHR_gaussian_splatting` o lo schema OpenUSD 26.03 `UsdVolParticleField3DGaussianSplat`

## Il problema

Un NeRF memorizza una scena come i pesi di un MLP. Ogni pixel renderizzato richiede centinaia di query all'MLP lungo un raggio. L'addestramento richiede ore, il rendering secondi, e i pesi non si possono modificare: se vuoi spostare una sedia in una scena, devi riaddestrare.

Il 3D Gaussian Splatting (Kerbl, Kopanas, Leimkühler, Drettakis, SIGGRAPH 2023) ha sostituito tutto questo. Una scena è un insieme esplicito di Gaussiane 3D. Il rendering è rasterizzazione su GPU a oltre 100 fps. L'addestramento richiede minuti. La modifica è diretta: trasla un sottoinsieme di Gaussiane e hai spostato la sedia. Nel 2026 il Khronos Group ha ratificato un'estensione glTF per i Gaussian splat, OpenUSD 26.03 include uno schema per i Gaussian splat, Zillow e Apartments.com rappresentano gli immobili con essi, e la maggior parte dei nuovi paper sulla ricostruzione 3D sono varianti dell'idea centrale del 3DGS.

Il modello mentale è semplice, ma la matematica ha abbastanza parti in movimento che la maggior parte delle introduzioni parte dalla rasterizzazione e salta le proiezioni e le armoniche sferiche. Questa lezione costruisce tutto: prima una versione 2D, poi l'estensione 3D.

## Il concetto

### Che cosa porta con sé una Gaussiana

Una Gaussiana 3D è una macchia parametrica nello spazio con questi attributi:

```
position         mu         (3,)    centre in world coordinates
rotation         q          (4,)    unit quaternion encoding orientation
scale            s          (3,)    log-scales per axis (exponentiated at render time)
opacity          alpha      (1,)    post-sigmoid opacity [0, 1]
SH coefficients  c_lm       (3 * (L+1)^2,)   view-dependent colour
```

Rotazione + scala costruiscono una covarianza 3x3: `Sigma = R S S^T R^T`. Quella è la forma della Gaussiana in 3D. Le armoniche sferiche permettono al colore di cambiare con la direzione di osservazione (riflessi speculari, lucentezza sottile, bagliore dipendente dalla vista) senza memorizzare texture per vista. Con SH di grado 3 ottieni 16 coefficienti per canale di colore, 48 float per Gaussiana solo per il colore.

Una scena ha tipicamente da 1 a 5 milioni di Gaussiane. Ognuna memorizza circa 60 float (3 + 4 + 3 + 1 + 48 + varie). Sono 240 MB per una scena da cinque milioni di Gaussiane: molto meno della point cloud equivalente con texture per punto, e un ordine di grandezza meno dei pesi dell'MLP di un NeRF renderizzato ad alta risoluzione.

### Rasterizzazione, non ray marching

```mermaid
flowchart LR
    SCENE["Millions of 3D Gaussians<br/>(position, rotation, scale,<br/>opacity, SH colour)"] --> PROJ["Project to 2D<br/>(camera extrinsics + intrinsics)"]
    PROJ --> TILES["Assign to tiles<br/>(16x16 screen-space)"]
    TILES --> SORT["Depth-sort<br/>per tile"]
    SORT --> ALPHA["Alpha-composite<br/>front-to-back"]
    ALPHA --> PIX["Pixel colour"]

    style SCENE fill:#dbeafe,stroke:#2563eb
    style ALPHA fill:#fef3c7,stroke:#d97706
    style PIX fill:#dcfce7,stroke:#16a34a
```

Cinque passi, tutti adatti alla GPU. Nessuna query all'MLP per pixel. Una singola RTX 3080 Ti renderizza 6 milioni di splat a 147 fps.

### Il passo di proiezione

La Gaussiana 3D in posizione mondo `mu` con covarianza 3D `Sigma` si proietta in una Gaussiana 2D in posizione schermo `mu'` con covarianza 2D `Sigma'`:

```math
\begin{aligned}
\mu' &= \mathop{\mathrm{project}}(\mu) \\
\Sigma' &= J W \Sigma W^T J^T \qquad (2 \times 2) \\[6pt]
W &= \text{viewing transform (rotation + translation of camera)} \\
J &= \text{Jacobian of the perspective projection at } \mu'
\end{aligned}
```

L'impronta della Gaussiana 2D è un'ellisse i cui assi sono gli autovettori di `Sigma'`. Ogni pixel dentro quell'ellisse riceve il contributo della Gaussiana, pesato da `exp(-0.5 * (p - mu')^T Sigma'^-1 (p - mu'))`.

### La regola di alpha compositing

Per un pixel, le Gaussiane che lo coprono sono ordinate da dietro a davanti (o, in modo equivalente, da davanti a dietro con la formula invertita). Il colore è composto con la stessa equazione di ogni rasterizzatore semi-trasparente dagli anni '80:

```math
\begin{aligned}
C_{\text{pixel}} &= \sum_i \alpha_i T_i c_i \\[6pt]
T_i &= \prod_{j < i} (1 - \alpha_j) && \text{transmittance up to } i \\
\alpha_i &= \text{opacity}_i \cdot \exp\left(-0.5 \, d^T \Sigma'^{-1} d\right) && \text{local contribution} \\
c_i &= \mathop{\mathrm{eval\_SH}}(\text{SH}_i, \text{view\_direction}) && \text{view-dependent colour}
\end{aligned}
```

Questa è **la stessa equazione del rendering volumetrico di NeRF**, solo su un insieme esplicito e sparso di Gaussiane invece che su campioni densi lungo un raggio. Questa identità spiega perché la qualità del rendering eguaglia quella di NeRF: entrambi integrano la stessa equazione del radiance field.

### Perché è differenziabile

Ogni passo (proiezione, assegnazione ai tile, alpha compositing, valutazione delle SH) è differenziabile rispetto ai parametri delle Gaussiane. Data un'immagine ground-truth, calcoli la loss sui pixel renderizzati, fai la backprop attraverso il rasterizzatore, aggiorni tutti i `(mu, q, s, alpha, c_lm)` con la discesa del gradiente. In circa 30.000 iterazioni le Gaussiane trovano le posizioni, le scale e i colori giusti.

### Densificazione e pruning

Un insieme fisso di Gaussiane non può coprire una scena complessa. L'addestramento include due meccanismi adattivi:

- **Clonare** una Gaussiana nella sua posizione attuale quando la magnitudine del gradiente è alta ma la scala è piccola: la ricostruzione ha bisogno di più dettaglio qui.
- **Dividere** (split) una Gaussiana di grande scala in due più piccole quando il suo gradiente è alto: una Gaussiana grande è troppo liscia per adattarsi alla regione.
- **Eliminare** (prune) le Gaussiane la cui opacità scende sotto una soglia: non contribuiscono.

La densificazione gira ogni $N$ iterazioni. Una scena in genere cresce da circa 100k Gaussiane iniziali (inizializzate dai punti SfM) a 1-5M alla fine dell'addestramento.

### Le armoniche sferiche in un paragrafo

Il colore dipendente dalla vista è una funzione `c(direction)` sulla sfera unitaria. Le armoniche sferiche sono la base di Fourier della sfera. Tronca al grado `L` e ottieni `(L+1)^2` funzioni di base per canale. Valutare il colore per una nuova vista è un prodotto scalare tra i coefficienti SH appresi e la base valutata nella direzione di osservazione. Grado 0 = un coefficiente = colore costante. Grado 3 = 16 coefficienti = abbastanza per catturare ombreggiatura lambertiana, riflessi speculari e riflessione lieve. I paper sul Gaussian Splatting usano di default il grado 3.

### Lo stack di produzione del 2026

```
1. Capture         smartphone / DJI drone / handheld scanner
2. SfM / MVS       COLMAP or GLOMAP derives camera poses + sparse points
3. Train 3DGS      nerfstudio / gsplat / inria official / PostShot (~10-30 min on RTX 4090)
4. Edit            SuperSplat / SplatForge (clean floaters, segment)
5. Export          .ply -> glTF KHR_gaussian_splatting or .usd (OpenUSD 26.03)
6. View            Cesium / Unreal / Babylon.js / Three.js / Vision Pro
```

### Varianti 4D e generative

- **4D Gaussian Splatting** — le Gaussiane sono funzioni del tempo; usato per il video volumetrico (Superman 2026, "Helicopter" di A$AP Rocky).
- **Splat generativi** — modelli text-to-splat (Marble di World Labs) che allucinano scene intere.
- **3D Gaussian Unscented Transform** — la variante di NVIDIA NuRec per la simulazione della guida autonoma.

```figure
cv3-gaussian-splat
```

## Costruiscilo

### Passo 1: una Gaussiana 2D

Costruiamo prima un rasterizzatore 2D. Il caso 3D si riduce a esso dopo la proiezione.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def eval_2d_gaussian(means, covs, points):
    """
    means:  (G, 2)      centres
    covs:   (G, 2, 2)   covariance matrices
    points: (H, W, 2)   pixel coordinates
    returns: (G, H, W)  density at every pixel for every Gaussian
    """
    G = means.size(0)
    H, W, _ = points.shape
    flat = points.view(-1, 2)
    inv = torch.linalg.inv(covs)
    diff = flat[None, :, :] - means[:, None, :]
    d = torch.einsum("gpi,gij,gpj->gp", diff, inv, diff)
    density = torch.exp(-0.5 * d)
    return density.view(G, H, W)
```

`einsum` calcola la forma quadratica `diff^T Sigma^-1 diff` per ogni coppia (Gaussiana, pixel).

### Passo 2: rasterizzatore di splatting 2D

Alpha compositing da davanti a dietro. In 2D la profondità non ha significato, quindi usiamo uno scalare appreso per Gaussiana per l'ordinamento.

```python
def rasterise_2d(means, covs, colours, opacities, depths, image_size):
    """
    means:     (G, 2)
    covs:      (G, 2, 2)
    colours:   (G, 3)
    opacities: (G,)     in [0, 1]
    depths:    (G,)     per-Gaussian scalar used for ordering
    image_size: (H, W)
    returns:   (H, W, 3) rendered image
    """
    H, W = image_size
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=means.device),
        torch.arange(W, dtype=torch.float32, device=means.device),
        indexing="ij",
    )
    points = torch.stack([xx, yy], dim=-1)

    densities = eval_2d_gaussian(means, covs, points)
    alphas = opacities[:, None, None] * densities
    alphas = alphas.clamp(0.0, 0.99)

    order = torch.argsort(depths)
    alphas = alphas[order]
    colours_sorted = colours[order]

    T = torch.ones(H, W, device=means.device)
    out = torch.zeros(H, W, 3, device=means.device)
    for i in range(means.size(0)):
        a = alphas[i]
        out += (T * a)[..., None] * colours_sorted[i][None, None, :]
        T = T * (1.0 - a)
    return out
```

Non è veloce (un'implementazione reale usa kernel CUDA a tile) ma la matematica è esattamente quella giusta ed è completamente differenziabile.

### Passo 3: una scena di splat 2D addestrabile

```python
class Splats2D(nn.Module):
    def __init__(self, num_splats=128, image_size=64, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        H, W = image_size, image_size
        self.means = nn.Parameter(torch.rand(num_splats, 2, generator=g) * torch.tensor([W, H]))
        self.log_scale = nn.Parameter(torch.ones(num_splats, 2) * math.log(2.0))
        self.rot = nn.Parameter(torch.zeros(num_splats))  # single angle in 2D
        self.colour_logits = nn.Parameter(torch.randn(num_splats, 3, generator=g) * 0.5)
        self.opacity_logit = nn.Parameter(torch.zeros(num_splats))
        self.depth = nn.Parameter(torch.rand(num_splats, generator=g))

    def covs(self):
        s = torch.exp(self.log_scale)
        c, si = torch.cos(self.rot), torch.sin(self.rot)
        R = torch.stack([
            torch.stack([c, -si], dim=-1),
            torch.stack([si, c], dim=-1),
        ], dim=-2)
        S = torch.diag_embed(s ** 2)
        return R @ S @ R.transpose(-1, -2)

    def forward(self, image_size):
        covs = self.covs()
        colours = torch.sigmoid(self.colour_logits)
        opacities = torch.sigmoid(self.opacity_logit)
        return rasterise_2d(self.means, covs, colours, opacities, self.depth, image_size)
```

`log_scale`, `opacity_logit` e `colour_logits` sono tutti parametri non vincolati, mappati con l'attivazione giusta al momento del rendering. È il pattern standard di ogni implementazione di 3DGS.

### Passo 4: adatta le Gaussiane 2D a un'immagine target

```python
import math
import numpy as np

def make_target(size=64):
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    img = np.zeros((size, size, 3), dtype=np.float32)
    # Red circle
    mask = (xx - 20) ** 2 + (yy - 20) ** 2 < 10 ** 2
    img[mask] = [1.0, 0.2, 0.2]
    # Blue square
    mask = (np.abs(xx - 45) < 8) & (np.abs(yy - 40) < 8)
    img[mask] = [0.2, 0.3, 1.0]
    return torch.from_numpy(img)


target = make_target(64)
model = Splats2D(num_splats=64, image_size=64)
opt = torch.optim.Adam(model.parameters(), lr=0.05)

for step in range(200):
    pred = model((64, 64))
    loss = F.mse_loss(pred, target)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 40 == 0:
        print(f"step {step:3d}  mse {loss.item():.4f}")
```

In 200 passi le 64 Gaussiane si assestano sulle due forme. Questa è l'idea intera: discesa del gradiente su primitive geometriche esplicite.

### Passo 5: da 2D a 3D

L'estensione 3D mantiene lo stesso ciclo. Le aggiunte:

1. La rotazione per Gaussiana è un quaternione invece di un singolo angolo.
2. La covarianza è `R S S^T R^T` con `R` costruita dal quaternione e `S = diag(exp(log_scale))`.
3. La proiezione `(mu, Sigma) -> (mu', Sigma')` usa i parametri estrinseci della camera e lo Jacobiano della proiezione prospettica in `mu`.
4. Il colore diventa un'espansione in armoniche sferiche; la valuti nella direzione di osservazione.
5. L'ordinamento in profondità usa la vera z nello spazio camera invece di uno scalare appreso.

Ogni implementazione di produzione (`gsplat`, `inria/gaussian-splatting`, `nerfstudio`) fa esattamente questo su GPU con kernel CUDA a tile.

### Passo 6: valutazione delle armoniche sferiche

La base SH fino al grado 3 ha 16 termini per canale. Valutazione:

```python
def eval_sh_degree_3(sh_coeffs, dirs):
    """
    sh_coeffs: (..., 16, 3)   last dim is RGB channels
    dirs:      (..., 3)       unit vectors
    returns:   (..., 3)
    """
    C0 = 0.282094791773878
    C1 = 0.488602511902920
    C2 = [1.092548430592079, 1.092548430592079,
          0.315391565252520, 1.092548430592079,
          0.546274215296039]
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    x2, y2, z2 = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z

    result = C0 * sh_coeffs[..., 0, :]
    result = result - C1 * y[..., None] * sh_coeffs[..., 1, :]
    result = result + C1 * z[..., None] * sh_coeffs[..., 2, :]
    result = result - C1 * x[..., None] * sh_coeffs[..., 3, :]

    result = result + C2[0] * xy[..., None] * sh_coeffs[..., 4, :]
    result = result + C2[1] * yz[..., None] * sh_coeffs[..., 5, :]
    result = result + C2[2] * (2.0 * z2 - x2 - y2)[..., None] * sh_coeffs[..., 6, :]
    result = result + C2[3] * xz[..., None] * sh_coeffs[..., 7, :]
    result = result + C2[4] * (x2 - y2)[..., None] * sh_coeffs[..., 8, :]

    # degree 3 terms omitted here for brevity; full 16-coefficient version in the code file
    return result
```

I `sh_coeffs` appresi memorizzano il "colore in ogni direzione" per quella Gaussiana. Al momento del rendering li valuti rispetto alla direzione di vista corrente e ottieni un vettore RGB a 3 componenti.

## Usalo

Per un vero lavoro sul 3DGS, usa `gsplat` (Meta) o `nerfstudio`:

```bash
pip install nerfstudio gsplat
ns-download-data example
ns-train splatfacto --data path/to/data
```

`splatfacto` è il trainer 3DGS di nerfstudio. L'esecuzione richiede 10-30 minuti su una RTX 4090 per una scena tipica.

Opzioni di esportazione che contano nel 2026:

- `.ply` — nuvola di Gaussiane grezza (portabile, il file più grande).
- `.splat` — formato quantizzato di PlayCanvas / SuperSplat.
- glTF `KHR_gaussian_splatting` — standard Khronos, portabile tra viewer (RC di febbraio 2026).
- OpenUSD `UsdVolParticleField3DGaussianSplat` — nativo USD, per le pipeline NVIDIA Omniverse e Vision Pro.

Per le scene 4D / dinamiche, `4DGS` e `Deformable-3DGS` estendono lo stesso meccanismo con medie e opacità variabili nel tempo.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-3dgs-capture-planner.md` — un prompt che pianifica una sessione di acquisizione (numero di foto, percorso della camera, illuminazione) per un dato tipo di scena.
- `outputs/skill-3dgs-export-router.md` — una skill che sceglie il formato di esportazione giusto (`.ply` / `.splat` / glTF / USD) dato il viewer o il motore a valle.

## Esercizi

1. **(Facile)** Esegui il trainer di splat 2D qui sopra su un'altra immagine sintetica. Varia `num_splats` in `[16, 64, 256]` e traccia l'MSE rispetto al passo per ciascuno. Individua il punto di rendimenti decrescenti.
2. **(Media)** Estendi il rasterizzatore 2D per supportare colori RGB per Gaussiana che dipendono da uno scalare "angolo di vista" tramite un'armonica di grado 2. Addestra su una coppia di immagini target e verifica che il modello ricostruisca entrambe.
3. **(Difficile)** Clona `nerfstudio` e addestra `splatfacto` su un'acquisizione di 20 foto di una scena che hai a disposizione (scrivania, pianta, volto, stanza). Esporta in glTF `KHR_gaussian_splatting` e aprilo in un viewer (Three.js `GaussianSplats3D`, SuperSplat, Babylon.js V9). Riporta tempo di addestramento, numero di Gaussiane e fps del rendering.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| 3DGS | "Gaussian splat" | Rappresentazione esplicita della scena come milioni di Gaussiane 3D con posizione, rotazione, scala, opacità e colore SH per Gaussiana |
| Covarianza | "La forma della Gaussiana" | `Sigma = R S S^T R^T`; orientamento e scala anisotropa di una Gaussiana |
| Alpha compositing | "Fusione da dietro a davanti" | Stessa equazione del rendering volumetrico di NeRF, ora su un insieme esplicito e sparso |
| Densificazione | "Clona e dividi" | Aggiunta adattiva di nuove Gaussiane dove la ricostruzione è in underfitting |
| Pruning | "Elimina a bassa opacità" | Rimuovere le Gaussiane collassate a opacità quasi nulla durante l'addestramento |
| Armoniche sferiche | "Colore dipendente dalla vista" | Base di Fourier sulla sfera; memorizza il colore come funzione della direzione di osservazione |
| Splatfacto | "Il 3DGS di nerfstudio" | La strada più semplice per addestrare il 3DGS nel 2026 |
| `KHR_gaussian_splatting` | "Lo standard glTF" | Estensione Khronos del 2026 che rende il 3DGS portabile tra viewer e motori |

## Letture consigliate

- [3D Gaussian Splatting for Real-Time Radiance Field Rendering (Kerbl et al., SIGGRAPH 2023)](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) — il paper originale
- [gsplat (Meta/nerfstudio)](https://github.com/nerfstudio-project/gsplat) — rasterizzatore CUDA di qualità da produzione
- [nerfstudio Splatfacto](https://docs.nerf.studio/nerfology/methods/splat.html) — ricetta di addestramento di riferimento
- [Khronos KHR_gaussian_splatting extension](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md) — il formato portabile del 2026
- [OpenUSD 26.03 release notes](https://openusd.org/release/) — schema `UsdVolParticleField3DGaussianSplat`
- [THE FUTURE 3D State of Gaussian Splatting 2026](https://www.thefuture3d.com/blog-0/2026/4/4/state-of-gaussian-splatting-2026) — panoramica del settore
