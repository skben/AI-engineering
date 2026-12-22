# Image Generation — Diffusion Models

> Un modello di diffusione impara a rimuovere il rumore. Addestralo a togliere un pochino di rumore da un'immagine rumorosa, ripeti l'operazione all'indietro mille volte e hai un generatore di immagini.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 07 (U-Net), Phase 1 Lesson 06 (Probability), Phase 3 Lesson 06 (Optimizers)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Derivare il processo di rumore in avanti `x_0 -> x_1 -> ... -> x_T` e spiegare perché la forma chiusa `q(x_t | x_0)` vale per qualsiasi t
- Implementare un obiettivo di addestramento in stile DDPM che regredisce il rumore aggiunto a ogni passo, e un sampler che torna dal rumore puro a un'immagine
- Costruire una U-Net condizionata dal tempo (abbastanza piccola da essere addestrata su CPU) che predice il rumore per qualsiasi timestep
- Spiegare la differenza tra il campionamento DDPM e DDIM, e quando ciascuno è appropriato (la Lezione 23 tratta in profondità flow matching e rectified flow)

## Il problema

Le GAN generano in un colpo solo: rumore in ingresso, immagine in uscita, un forward pass. Sono veloci e difficili da addestrare. I modelli di diffusione generano in modo iterativo: partono dal rumore puro, rimuovono il rumore a piccoli passi e l'immagine emerge. Sono lenti e facili da addestrare. Negli ultimi cinque anni è prevalsa la seconda proprietà: qualsiasi piccolo team può addestrare un modello di diffusione e ottenere campioni ragionevoli; addestrare una GAN è un mestiere che si impara in anni di esecuzioni fallite.

Oltre alla stabilità dell'addestramento, la struttura iterativa della diffusione è ciò che rende possibile tutto quello che fa la generazione moderna di immagini: condizionamento sul testo, inpainting, editing di immagini, super-risoluzione, stile controllabile. Ogni passo del ciclo di campionamento è un punto in cui iniettare un nuovo vincolo. Questo aggancio è il motivo per cui Stable Diffusion, Imagen, DALL-E 3, Midjourney e ogni modello di immagini controllabile che userai sono basati sulla diffusione.

Questa lezione costruisce il DDPM minimale: rumore in avanti, rimozione del rumore all'indietro, ciclo di addestramento. La lezione successiva (Stable Diffusion) lo inserisce in un sistema di produzione con un VAE, un text encoder e la classifier-free guidance.

## Il concetto

### Il processo in avanti

Prendi un'immagine `x_0`. Aggiungi una piccolissima quantità di rumore gaussiano per ottenere `x_1`. Aggiungine un altro po' per ottenere `x_2`. Continua per $T$ passi finché `x_T` è quasi indistinguibile da rumore gaussiano puro.

```math
q(x_t \mid x_{t-1}) = \mathcal{N}\left(x_t; \sqrt{1 - \beta_t} \, x_{t-1}, \; \beta_t I\right)
```

`beta_t` è una piccola schedule di varianza, tipicamente lineare da 0.0001 a 0.02 su $T=1000$ passi. Ogni passo riduce leggermente il segnale e inietta rumore fresco.

### Il salto in forma chiusa

Aggiungere rumore un passo alla volta è una catena di Markov, ma i conti si semplificano: puoi campionare `x_t` direttamente da `x_0` in un passo.

```math
\begin{aligned}
&\text{Define } \alpha_t = 1 - \beta_t \\
&\text{Define } \bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s \\[6pt]
&\text{Then: } q(x_t \mid x_0) = \mathcal{N}\left(x_t; \sqrt{\bar{\alpha}_t} \, x_0, \; (1 - \bar{\alpha}_t) I\right) \\[6pt]
&\text{Equivalently: } x_t = \sqrt{\bar{\alpha}_t} \, x_0 + \sqrt{1 - \bar{\alpha}_t} \, \epsilon \quad \text{where } \epsilon \sim \mathcal{N}(0, I)
\end{aligned}
```

Questa singola equazione è l'unico motivo per cui la diffusione è praticabile. Durante l'addestramento scegli un `t` casuale, campioni `x_t` direttamente da `x_0` e addestri in un solo passo, senza simulare l'intera catena di Markov.

### Il processo inverso

Il processo in avanti è fisso. Il processo inverso `p(x_{t-1} | x_t)` è ciò che la rete neurale impara. I modelli di diffusione non predicono direttamente `x_{t-1}`; predicono il rumore `epsilon` aggiunto al passo $t$, e la matematica ricava `x_{t-1}` da esso.

```mermaid
flowchart LR
    X0["x_0<br/>(clean image)"] --> Q1["q(x_t|x_0)<br/>add noise"]
    Q1 --> XT["x_t<br/>(noisy)"]
    XT --> MODEL["model(x_t, t)"]
    MODEL --> EPS["predicted epsilon"]
    EPS --> LOSS["MSE against<br/>true epsilon"]

    XT -.->|sampling| STEP["p(x_{t-1}|x_t)"]
    STEP -.-> XT1["x_{t-1}"]
    XT1 -.->|repeat 1000x| X0S["x_0 (sampled)"]

    style X0 fill:#dcfce7,stroke:#16a34a
    style MODEL fill:#fef3c7,stroke:#d97706
    style LOSS fill:#fecaca,stroke:#dc2626
    style X0S fill:#dbeafe,stroke:#2563eb
```

### La loss di addestramento

A ogni passo di addestramento:

1. Campiona un'immagine reale `x_0`.
2. Campiona un timestep `t` uniformemente in $[1, T]$.
3. Campiona rumore `epsilon ~ N(0, I)`.
4. Calcola `x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon`.
5. Predici `epsilon_theta(x_t, t)` con la rete.
6. Minimizza `|| epsilon - epsilon_theta(x_t, t) ||^2`.

Tutto qui. La rete neurale impara a predire il rumore a qualsiasi timestep. La loss è la MSE. Non c'è nessun gioco avversario, nessun collasso, nessuna oscillazione.

### Il sampler (DDPM)

Per generare: parti da `x_T ~ N(0, I)` e torna indietro un passo alla volta.

```
for t = T, T-1, ..., 1:
    eps = model(x_t, t)
    x_{t-1} = (1 / sqrt(alpha_t)) * (x_t - (beta_t / sqrt(1 - alpha_bar_t)) * eps) + sqrt(beta_t) * z
    where z ~ N(0, I) if t > 1, else 0
return x_0
```

Il punto chiave è che, anche se in generale la condizionata inversa non è nota in forma chiusa, per questo specifico processo in avanti gaussiano lo è. I coefficienti dall'aspetto brutto sono ciò che ti dà la regola di Bayes.

### Perché 1000 passi

La schedule del rumore in avanti è scelta in modo che ogni passo aggiunga giusto abbastanza rumore da rendere il passo inverso quasi gaussiano. Con troppo pochi passi il passo inverso è lontano dalla gaussiana e la rete non riesce a modellarlo bene. Con troppi passi il campionamento diventa costoso con benefici decrescenti. $T=1000$ con una schedule lineare è il default di DDPM.

### DDIM: campionamento 20 volte più veloce

L'addestramento è lo stesso. Cambia il campionamento. DDIM (Song et al., 2020) definisce un processo inverso deterministico che salta timestep senza bisogno di riaddestrare. Campionare in 50 passi con DDIM dà una qualità vicina a quella di DDPM a 1000 passi. Ogni sistema di produzione usa DDIM o una variante ancora più veloce (DPM-Solver, Euler ancestral).

### Condizionamento sul tempo

La rete `epsilon_theta(x_t, t)` deve sapere da quale timestep sta togliendo il rumore. I modelli di diffusione moderni iniettano `t` tramite embedding sinusoidali del tempo (la stessa idea della positional encoding nei transformer) che vengono sommati alle feature map a ogni livello della U-Net.

```
t_embedding = sinusoidal(t)
feature_map += MLP(t_embedding)
```

Senza condizionamento sul tempo la rete deve indovinare il livello di rumore dall'immagine stessa: funziona, ma è molto meno efficiente in termini di campioni.

```figure
cv-diffusion-image
```

## Costruiscilo

### Passo 1: Schedule del rumore

```python
import torch

def linear_beta_schedule(T=1000, beta_start=1e-4, beta_end=2e-2):
    return torch.linspace(beta_start, beta_end, T)


def precompute_schedule(betas):
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "sqrt_alphas_cumprod": torch.sqrt(alphas_cumprod),
        "sqrt_one_minus_alphas_cumprod": torch.sqrt(1.0 - alphas_cumprod),
        "sqrt_recip_alphas": torch.sqrt(1.0 / alphas),
    }

schedule = precompute_schedule(linear_beta_schedule(T=1000))
```

Precalcola una volta, poi recupera per indice durante addestramento e campionamento.

### Passo 2: Diffusione in avanti (q_sample)

```python
def q_sample(x0, t, noise, schedule):
    sqrt_a = schedule["sqrt_alphas_cumprod"][t].view(-1, 1, 1, 1)
    sqrt_one_minus_a = schedule["sqrt_one_minus_alphas_cumprod"][t].view(-1, 1, 1, 1)
    return sqrt_a * x0 + sqrt_one_minus_a * noise
```

Forma chiusa in una riga. `t` è un batch di timestep, uno per ogni immagine del batch.

### Passo 3: Una piccola U-Net condizionata dal tempo

```python
import torch.nn as nn
import torch.nn.functional as F
import math

def timestep_embedding(t, dim=64):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([args.sin(), args.cos()], dim=-1)
    return emb


class TinyUNet(nn.Module):
    def __init__(self, img_channels=3, base=32, t_dim=64):
        super().__init__()
        self.t_mlp = nn.Sequential(
            nn.Linear(t_dim, base * 4),
            nn.SiLU(),
            nn.Linear(base * 4, base * 4),
        )
        self.t_dim = t_dim
        self.enc1 = nn.Conv2d(img_channels, base, 3, padding=1)
        self.enc2 = nn.Conv2d(base, base * 2, 4, stride=2, padding=1)
        self.mid = nn.Conv2d(base * 2, base * 2, 3, padding=1)
        self.dec1 = nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1)
        self.dec2 = nn.Conv2d(base * 2, img_channels, 3, padding=1)
        self.time_proj = nn.Linear(base * 4, base * 2)

    def forward(self, x, t):
        t_emb = timestep_embedding(t, self.t_dim)
        t_emb = self.t_mlp(t_emb)
        t_proj = self.time_proj(t_emb)[:, :, None, None]

        h1 = F.silu(self.enc1(x))
        h2 = F.silu(self.enc2(h1)) + t_proj
        h3 = F.silu(self.mid(h2))
        d1 = F.silu(self.dec1(h3))
        d2 = torch.cat([d1, h1], dim=1)
        return self.dec2(d2)
```

U-Net a due livelli con il condizionamento sul tempo iniettato nel collo di bottiglia. Aumenta profondità e larghezza per immagini reali.

### Passo 4: Ciclo di addestramento

```python
def train_step(model, x0, schedule, optimizer, device, T=1000):
    model.train()
    x0 = x0.to(device)
    bs = x0.size(0)
    t = torch.randint(0, T, (bs,), device=device)
    noise = torch.randn_like(x0)
    x_t = q_sample(x0, t, noise, schedule)
    pred = model(x_t, t)
    loss = F.mse_loss(pred, noise)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

Questo è l'intero ciclo di addestramento. Nessun gioco GAN, nessuna loss specializzata, una sola chiamata a MSE.

### Passo 5: Sampler (DDPM)

```python
@torch.no_grad()
def sample(model, schedule, shape, T=1000, device="cpu"):
    model.eval()
    x = torch.randn(shape, device=device)
    betas = schedule["betas"].to(device)
    sqrt_one_minus_a = schedule["sqrt_one_minus_alphas_cumprod"].to(device)
    sqrt_recip_alphas = schedule["sqrt_recip_alphas"].to(device)

    for t in reversed(range(T)):
        t_batch = torch.full((shape[0],), t, dtype=torch.long, device=device)
        eps = model(x, t_batch)
        coef = betas[t] / sqrt_one_minus_a[t]
        mean = sqrt_recip_alphas[t] * (x - coef * eps)
        if t > 0:
            x = mean + torch.sqrt(betas[t]) * torch.randn_like(x)
        else:
            x = mean
    return x
```

1000 forward pass per produrre un batch di campioni. Nel codice reale lo sostituiresti con un sampler DDIM a 50 passi.

### Passo 6: Sampler DDIM (deterministico, ~20 volte più veloce)

```python
@torch.no_grad()
def sample_ddim(model, schedule, shape, steps=50, T=1000, device="cpu", eta=0.0):
    model.eval()
    x = torch.randn(shape, device=device)
    alphas_cumprod = schedule["alphas_cumprod"].to(device)

    ts = torch.linspace(T - 1, -1, steps + 1).round().long()
    for i in range(steps):
        t = ts[i]
        t_prev = ts[i + 1]
        t_batch = torch.full((shape[0],), t, dtype=torch.long, device=device)
        eps = model(x, t_batch)
        a_t = alphas_cumprod[t]
        a_prev = alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
        x0_pred = (x - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
        sigma = eta * torch.sqrt((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev))
        dir_xt = torch.sqrt(1 - a_prev - sigma ** 2) * eps
        noise = sigma * torch.randn_like(x) if eta > 0 else 0
        x = torch.sqrt(a_prev) * x0_pred + dir_xt + noise
    return x
```

La schedule termina con `t_prev = -1`, quindi l'ultimo passo usa `a_prev = 1.0` e restituisce `x0_pred` pulito, senza rumore residuo. `eta=0` è completamente deterministico (lo stesso rumore in ingresso produce sempre la stessa uscita). `eta=1` ricostruisce DDPM quando la schedule visita ogni timestep (`steps=T`).

## Usalo

Per il lavoro in produzione, usa `diffusers`:

```python
from diffusers import DDPMScheduler, UNet2DModel

unet = UNet2DModel(sample_size=32, in_channels=3, out_channels=3, layers_per_block=2)
scheduler = DDPMScheduler(num_train_timesteps=1000)
```

La libreria include scheduler pronti (DDPM, DDIM, DPM-Solver, Euler, Heun), U-Net configurabili, pipeline per text-to-image e image-to-image e helper per il fine-tuning con LoRA.

Per la ricerca, `k-diffusion` (Katherine Crowson) ha le implementazioni di riferimento più fedeli e le migliori varianti di campionamento.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-diffusion-sampler-picker.md`: un prompt che sceglie tra DDPM / DDIM / DPM-Solver / Euler in base all'obiettivo di qualità, al budget di latenza e al tipo di condizionamento.
- `outputs/skill-noise-schedule-designer.md`: una skill che produce una schedule beta lineare, coseno o sigmoide dati T e il livello di corruzione desiderato, più grafici diagnostici del rapporto segnale-rumore nel tempo.

## Esercizi

1. **(Facile)** Visualizza il processo in avanti: prendi un'immagine e traccia `x_t` per `t in [0, 100, 250, 500, 750, 1000]`. Verifica che `x_1000` sembri rumore gaussiano puro.
2. **(Medio)** Addestra la TinyUNet sul dataset sintetico di cerchi per 20 epoch e campiona 16 cerchi. Confronta il campionamento DDPM (1000 passi) e DDIM (50 passi): producono immagini simili partendo dallo stesso seed di rumore?
3. **(Difficile)** Implementa una schedule del rumore a coseno (Nichol & Dhariwal, 2021): `alpha_bar_t = cos^2((t/T + s) / (1 + s) * pi / 2)`. Addestra lo stesso modello con schedule lineare e a coseno e mostra che quella a coseno dà campioni migliori con pochi passi.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Processo in avanti | "Aggiungi rumore nel tempo" | Catena di Markov fissa che corrompe un'immagine in rumore gaussiano in $T$ passi |
| Processo inverso | "Togli il rumore passo dopo passo" | Distribuzione appresa che torna dal rumore all'immagine |
| Epsilon prediction | "Predici il rumore" | Il target di addestramento: `epsilon_theta(x_t, t)` predice il rumore aggiunto al passo $t$ |
| Schedule beta | "Quantità di rumore" | Sequenza di $T$ piccole varianze che definiscono quanto rumore entra a ogni passo |
| $\bar{\alpha}_t$ | "Fattore cumulativo di conservazione" | Prodotto di $(1 - \beta_s)$ fino al tempo $t$; $t$ più grande significa meno segnale rimasto |
| Sampler DDPM | "Ancestrale, stocastico" | Campiona ogni $x_{t-1}$ dalla sua gaussiana condizionata; 1000 passi |
| Sampler DDIM | "Deterministico, veloce" | Riscrive il campionamento come ODE deterministica; 20-100 passi con qualità simile |
| Condizionamento sul tempo | "Di' al modello quale t" | Embedding sinusoidale di $t$ iniettato nella U-Net perché conosca il livello di rumore |

## Letture consigliate

- [Denoising Diffusion Probabilistic Models (Ho et al., 2020)](https://arxiv.org/abs/2006.11239): il paper che ha reso pratica la diffusione e ha battuto le GAN su FID
- [Improved DDPM (Nichol & Dhariwal, 2021)](https://arxiv.org/abs/2102.09672): schedule a coseno e v-parameterisation
- [DDIM (Song, Meng, Ermon, 2020)](https://arxiv.org/abs/2010.02502): il sampler deterministico che ha reso possibile l'inferenza in tempo reale
- [Elucidating the Design Space of Diffusion (Karras et al., 2022)](https://arxiv.org/abs/2206.00364): una visione unificata di ogni scelta di design della diffusione; l'attuale miglior riferimento
