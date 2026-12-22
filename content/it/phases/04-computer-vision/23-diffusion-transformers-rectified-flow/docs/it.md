# Diffusion Transformer e Rectified Flow

> La U-Net non è il segreto della diffusione. Sostituiscila con un transformer, cambia lo schedule del rumore con un flusso in linea retta, e all'improvviso hai SD3, FLUX e ogni modello text-to-image del 2026.

**Type:** Learn + Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 10 (Diffusion DDPM), Phase 4 Lesson 14 (ViT), Phase 7 Lesson 02 (Self-Attention)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Ripercorrere l'evoluzione dalla DDPM con U-Net (Lezione 10) al Diffusion Transformer (DiT), a MMDiT (SD3) e al DiT a flusso singolo+doppio (FLUX)
- Spiegare il rectified flow: perché una traiettoria in linea retta tra rumore e dati permette ai modelli di campionare in 20 passi invece di 1000
- Implementare un piccolo blocco DiT e un ciclo di addestramento con rectified flow, entrambi sotto le 100 righe
- Distinguere le varianti di modello (SD3, FLUX.1-dev, FLUX.1-schnell, Z-Image, Qwen-Image) per architettura, numero di parametri e licenza

## Il problema

La Lezione 10 ha costruito una DDPM con un denoiser U-Net. Quella ricetta ha dominato il 2020-2023: U-Net + schedule beta + loss di predizione del rumore. Ha prodotto Stable Diffusion 1.5 e 2.1 e DALL-E 2.

Ogni modello text-to-image allo stato dell'arte del 2026 è andato oltre. Stable Diffusion 3, FLUX, SD4, Z-Image, Qwen-Image, Hunyuan-Image: nessuno usa una U-Net. Usano Diffusion Transformer (DiT). SD3 e FLUX sostituiscono anche lo schedule del rumore DDPM con il rectified flow, che raddrizza il percorso dal rumore ai dati e abilita l'inferenza in 1-4 passi con varianti consistency o distillate.

Il cambiamento conta perché è il motivo per cui la generazione di immagini basata su diffusione è diventata controllabile, precisa rispetto al prompt (SD3/SD4 hanno risolto il rendering del testo) e veloce in produzione. Capire DiT + rectified flow significa capire lo stack di generazione di immagini del 2026.

## Il concetto

### Dalla U-Net al transformer

```mermaid
flowchart LR
    subgraph UNET["DDPM U-Net (2020)"]
        U1["Conv encoder"] --> U2["Conv bottleneck"] --> U3["Conv decoder"]
    end
    subgraph DIT["DiT (2023)"]
        D1["Patch embed"] --> D2["Transformer blocks"] --> D3["Unpatchify"]
    end
    subgraph MMDIT["MMDiT (SD3, 2024)"]
        M1["Text stream"] --> M3["Joint attention<br/>(separate weights per modality)"]
        M2["Image stream"] --> M3
    end
    subgraph FLUX["FLUX (2024)"]
        F1["Double-stream blocks<br/>(text + image separate)"] --> F2["Single-stream blocks<br/>(concat + shared weights)"]
    end

    style UNET fill:#e5e7eb,stroke:#6b7280
    style DIT fill:#dbeafe,stroke:#2563eb
    style MMDIT fill:#fef3c7,stroke:#d97706
    style FLUX fill:#dcfce7,stroke:#16a34a
```

- **DiT** (Peebles & Xie, 2023) — sostituisce la U-Net con un transformer in stile ViT su patch latenti. Il condizionamento avviene tramite adaptive layer norm (AdaLN).
- **MMDiT** (SD3, Esser et al., 2024) — due flussi con pesi separati per i token di testo e di immagine, che condividono un'attenzione congiunta.
- **FLUX** (Black Forest Labs, 2024) — i primi N blocchi sono a doppio flusso come SD3; i blocchi successivi concatenano e condividono i pesi (flusso singolo) per efficienza a profondità maggiori.
- **Z-Image** (2025) — un DiT efficiente a flusso singolo da 6B parametri che sfida il "scala a tutti i costi".

### Il rectified flow in un paragrafo

La DDPM definisce il processo in avanti come una SDE rumorosa in cui `x_t` è sempre più corrotto. Il processo inverso appreso è una seconda SDE, risolta con 1000 piccoli passi.

Il rectified flow definisce un'interpolazione in **linea retta** tra dati puliti e rumore puro:

```math
x_t = (1 - t) \, x_0 + t \, \epsilon, \qquad t \in [0, 1]
```

Addestra una rete a predire la velocità `v_theta(x_t, t) = epsilon - x_0`, cioè la direzione in avanti lungo il percorso rettilineo dai dati puliti al rumore (`dx_t/dt`). Durante il campionamento integri questa velocità all'indietro per passare dal rumore ai dati. L'ODE risultante è molto più vicina a una linea retta, quindi servono molti meno passi di integrazione per campionare.

SD3 lo chiama **Rectified Flow Matching**. FLUX, Z-Image e la maggior parte dei modelli del 2026 usano lo stesso obiettivo. Inferenza tipica: 20-30 passi di Euler (deterministici) contro 50+ passi DDIM nel vecchio regime DDPM. Le varianti distillate / turbo / schnell / LCM lo portano a 1-4 passi.

### Condizionamento AdaLN

I DiT condizionano su timestep e classe/testo tramite **adaptive layer norm**: predicono `scale` e `shift` dal vettore di condizionamento e li applicano dopo la LayerNorm. Molto più pulito della modulazione in stile FiLM nelle U-Net e default in ogni DiT moderno.

```
cond -> MLP -> (scale, shift, gate)
norm(x) * (1 + scale) + shift, then residual add * gate
```

### Encoder di testo in SD3 e FLUX

- **SD3** usa tre encoder di testo: due modelli CLIP + T5-XXL. Gli embedding vengono concatenati e passati al flusso delle immagini come condizionamento testuale.
- **FLUX** usa un CLIP-L + T5-XXL.
- Le varianti **Qwen-Image / Z-Image** usano i propri encoder di testo interni, allineati ai loro LLM di base.

L'encoder di testo è in gran parte il motivo per cui SD3/FLUX ragionano sui prompt molto meglio di SD1.5. Il solo T5-XXL ha 4.7B parametri.

### Il classifier-free guidance vale ancora

Il rectified flow cambia il sampler, non il condizionamento. Il classifier-free guidance (scartare il testo con probabilità del 10% durante l'addestramento, mescolare predizioni condizionate e non condizionate in inferenza) funziona in modo identico con il rectified flow. La maggior parte dei modelli del 2026 usa una guidance scale di 3.5-5, più bassa del 7.5 di SD1.5 perché i modelli rectified-flow seguono i prompt più fedelmente di default.

### Consistency, Turbo, Schnell, LCM

Quattro nomi per la stessa idea: distillare un modello lento a molti passi in un modello veloce a pochi passi.

- **LCM (Latent Consistency Model)** — addestra uno student che predice l'`x_0` finale da qualsiasi `x_t` intermedio in un solo passo.
- **SDXL Turbo / FLUX schnell** — modelli a 1-4 passi addestrati con adversarial diffusion distillation.
- **SD Turbo** — Consistency Model in stile OpenAI adattati alla diffusione latente.

Il serving in produzione di ogni nuovo modello rilascia sia un checkpoint a "piena qualità" sia una variante "turbo / schnell". Schnell ("veloce" in tedesco, convenzione di Black Forest Labs) gira in 1-4 passi ed entra nelle pipeline real-time.

### Il panorama dei modelli nel 2026

| Modello | Dimensione | Architettura | Licenza |
|-------|------|--------------|---------|
| Stable Diffusion 3 Medium | 2B | MMDiT | SAI Community |
| Stable Diffusion 3.5 Large | 8B | MMDiT | SAI Community |
| FLUX.1-dev | 12B | DiT a flusso doppio + singolo | non commerciale |
| FLUX.1-schnell | 12B | uguale, distillato | Apache 2.0 |
| FLUX.2 | — | FLUX.1 iterato | mista |
| Z-Image | 6B | S3-DiT (Scalable Single-Stream) | permissiva |
| Qwen-Image | ~20B | DiT + torre di testo Qwen | Apache 2.0 |
| Hunyuan-Image-3.0 | ~80B | DiT | ricerca |
| SD4 Turbo | 3B | DiT + distillazione | SAI Commercial |

FLUX.1-schnell è il default open source del 2026. Z-Image è il leader di efficienza. FLUX.2 e SD4 sono le punte attuali di qualità.

### Perché questo cambio di fase conta

DDPM + U-Net funzionava. DiT + rectified flow funziona **meglio, più velocemente e scala in modo più pulito**. La transizione è parallela a quella da RNN a transformer nel NLP: entrambe le architetture risolvevano lo stesso problema, ma i transformer scalavano e ora dominano. Ogni paper del 2026 su generazione di immagini, video o 3D usa un denoiser a forma di DiT e di solito un obiettivo rectified flow. La DDPM con U-Net oggi è soprattutto didattica (Lezione 10).

```figure
cv3-rectified-flow
```

## Costruiscilo

### Passo 1: un blocco DiT con AdaLN

```python
import torch
import torch.nn as nn


class AdaLNZero(nn.Module):
    """
    Adaptive LayerNorm with a gate. Predicts (scale, shift, gate) from the conditioning.
    Init such that the whole block starts as identity ("zero init").
    """

    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Linear(cond_dim, dim * 3)
        nn.init.zeros_(self.mlp.weight)
        nn.init.zeros_(self.mlp.bias)

    def forward(self, x, cond):
        scale, shift, gate = self.mlp(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return h, gate.unsqueeze(1)


class DiTBlock(nn.Module):
    def __init__(self, dim=192, heads=3, mlp_ratio=4, cond_dim=192):
        super().__init__()
        self.adaln1 = AdaLNZero(dim, cond_dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.adaln2 = AdaLNZero(dim, cond_dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x, cond):
        h, gate1 = self.adaln1(x, cond)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate1 * a
        h, gate2 = self.adaln2(x, cond)
        x = x + gate2 * self.mlp(h)
        return x
```

`AdaLNZero` parte come mappatura identità perché i pesi del suo MLP sono inizializzati a zero. L'addestramento spinge il blocco lontano dall'identità; questo stabilizza enormemente i modelli di diffusione transformer profondi.

### Passo 2: un piccolo DiT

```python
def timestep_embedding(t, dim):
    import math
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class TinyDiT(nn.Module):
    def __init__(self, image_size=16, patch_size=2, in_channels=3, dim=96, depth=4, heads=3):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.pos = nn.Parameter(torch.zeros(1, self.num_patches, dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, cond_dim=dim) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.head = nn.Linear(dim, patch_size * patch_size * in_channels)

    def forward(self, x, t):
        n = x.size(0)
        x = self.patch(x)
        x = x.flatten(2).transpose(1, 2) + self.pos
        t_emb = self.time_mlp(timestep_embedding(t, self.pos.size(-1)))
        for blk in self.blocks:
            x = blk(x, t_emb)
        x = self.norm_out(x)
        x = self.head(x)
        return self._unpatchify(x, n)

    def _unpatchify(self, x, n):
        p = self.patch_size
        h = w = int(self.num_patches ** 0.5)
        x = x.view(n, h, w, p, p, -1).permute(0, 5, 1, 3, 2, 4).reshape(n, -1, h * p, w * p)
        return x
```

### Passo 3: addestramento con rectified flow

```python
import torch.nn.functional as F

def rectified_flow_train_step(model, x0, optimizer, device):
    model.train()
    x0 = x0.to(device)
    n = x0.size(0)
    t = torch.rand(n, device=device)
    epsilon = torch.randn_like(x0)
    x_t = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * epsilon

    target_velocity = epsilon - x0
    pred_velocity = model(x_t, t)

    loss = F.mse_loss(pred_velocity, target_velocity)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

Confrontala con la loss di predizione del rumore della DDPM (Lezione 10): stessa struttura, target diverso. Invece di predire il rumore `epsilon`, predicciamo la **velocità** `epsilon - x_0`, che punta dai dati al rumore lungo l'interpolazione in linea retta.

### Passo 4: sampler di Euler

Il rectified flow è un'ODE. Il metodo di Euler è il più semplice e, per un modello rectified-flow ben addestrato, accurato quasi quanto i solver di ordine superiore a 20+ passi.

```python
@torch.no_grad()
def rectified_flow_sample(model, shape, steps=20, device="cpu"):
    model.eval()
    x = torch.randn(shape, device=device)
    dt = 1.0 / steps
    t = torch.ones(shape[0], device=device)
    for _ in range(steps):
        v = model(x, t)
        x = x - dt * v
        t = t - dt
    return x
```

20 passi. Su un modello addestrato produce campioni paragonabili a quelli della DDPM a 1000 passi.

### Passo 5: smoke test end-to-end

```python
import numpy as np

def synthetic_blobs(num=200, size=16, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros((num, 3, size, size), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    for i in range(num):
        cx, cy = rng.uniform(4, size - 4, size=2)
        r = rng.uniform(2, 4)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
        colour = rng.uniform(-1, 1, size=3)
        for c in range(3):
            out[i, c][mask] = colour[c]
    return torch.from_numpy(out)
```

Addestra un `TinyDiT` su questi dati con il rectified flow. Dopo 500 passi, gli output campionati dovrebbero sembrare deboli macchie di colore.

## Usalo

Per la generazione di immagini reale con FLUX / SD3 / Z-Image, `diffusers` li include tutti con un'API unificata:

```python
from diffusers import FluxPipeline, StableDiffusion3Pipeline
import torch

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=torch.bfloat16,
).to("cuda")

out = pipe(
    prompt="a golden retriever surfing a tsunami, hyperrealistic, studio lighting",
    guidance_scale=0.0,           # schnell was trained without CFG
    num_inference_steps=4,
    max_sequence_length=256,
).images[0]
out.save("surf.png")
```

Tre righe. `FLUX.1-schnell` in quattro passi. Sostituisci l'id del modello con `black-forest-labs/FLUX.1-dev` per una qualità più alta a 20-30 passi con CFG.

Per SD3:

```python
pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.bfloat16,
).to("cuda")
out = pipe(prompt, guidance_scale=3.5, num_inference_steps=28).images[0]
```

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-dit-model-picker.md` — sceglie tra SD3, FLUX.1-dev, FLUX.1-schnell, Z-Image, SD4 Turbo dati i vincoli di qualità, latenza e licenza.
- `outputs/skill-rectified-flow-trainer.md` — scrive un ciclo di addestramento completo per il rectified flow con DiT AdaLN e campionamento di Euler.

## Esercizi

1. **(Facile)** Addestra il TinyDiT qui sopra sul dataset sintetico di macchie per 500 passi. Confronta i campioni prodotti con 10, 20 e 50 passi di Euler.
2. **(Media)** Aggiungi il condizionamento testuale concatenando un embedding di classe appreso all'embedding del tempo (10 "classi" di macchie per colore). Campiona con le classi 0, 5 e 9 e verifica che i colori corrispondano.
3. **(Difficile)** Calcola la distanza di Fréchet (proxy dell'FID) tra i campioni generati dalle versioni rectified-flow e DDPM di una rete della stessa dimensione addestrata sugli stessi dati per lo stesso numero di passi. Riporta quale converge più in fretta.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| DiT | "Diffusion transformer" | Transformer che sostituisce la U-Net come denoiser di diffusione; opera su latenti divisi in patch |
| AdaLN | "Adaptive layer norm" | Condizionamento su timestep/testo tramite scale, shift e gate appresi applicati dopo la LayerNorm; standard in ogni DiT moderno |
| MMDiT | "DiT multimodale (SD3)" | Flussi di pesi separati per i token di testo e di immagine che condividono una self-attention congiunta |
| Flusso singolo / doppio | "Il trucco di FLUX" | I primi $N$ blocchi a doppio flusso (pesi separati per modalità), i successivi a flusso singolo (concatenazione + pesi condivisi) per efficienza |
| Rectified flow | "Dal rumore ai dati in linea retta" | Interpolazione lineare tra dati e rumore; la rete predice la velocità; servono meno passi di ODE in inferenza |
| Target di velocità | "epsilon - x_0" | Il target di regressione nel rectified flow; punta dai dati puliti al rumore |
| CFG guidance | "classifier-free guidance" | Mescola predizioni condizionate e non condizionate; ancora usato nei modelli rectified-flow |
| Schnell / turbo / LCM | "Distillazione a 1-4 passi" | Varianti a pochi passi distillate da modelli a piena qualità; real-time in produzione |

## Letture consigliate

- [Scalable Diffusion Models with Transformers (Peebles & Xie, 2023)](https://arxiv.org/abs/2212.09748) — il paper DiT
- [Scaling Rectified Flow Transformers (Esser et al., SD3 paper)](https://arxiv.org/abs/2403.03206) — MMDiT e rectified flow su larga scala
- [FLUX.1 model card and technical report (Black Forest Labs)](https://huggingface.co/black-forest-labs/FLUX.1-dev) — dettagli sul flusso doppio + singolo
- [Z-Image: Efficient Image Generation Foundation Model (2025)](https://arxiv.org/html/2511.22699v1) — DiT a flusso singolo da 6B
- [Elucidating the Design Space of Diffusion (Karras et al., 2022)](https://arxiv.org/abs/2206.00364) — il riferimento per ogni compromesso di progettazione della diffusione
- [Latent Consistency Models (Luo et al., 2023)](https://arxiv.org/abs/2310.04378) — come LCM-LoRA dà l'inferenza a 4 passi
