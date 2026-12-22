# Stable Diffusion — Architecture & Fine-Tuning

> Stable Diffusion è un DDPM che gira nello spazio latente di un VAE preaddestrato, è condizionato dal testo tramite cross-attention, campiona con un risolutore ODE deterministico veloce ed è guidato dalla classifier-free guidance.

**Type:** Learn + Use
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 10 (Diffusion), Phase 7 Lesson 02 (Self-Attention)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Tracciare i cinque pezzi di una pipeline Stable Diffusion (VAE, text encoder, U-Net, scheduler, safety checker) e capire che cosa fa davvero ciascuno
- Spiegare la latent diffusion e perché addestrare in uno spazio latente 4x64x64 (invece che su un'immagine 3x512x512) riduce il calcolo di 48 volte senza perdita di qualità
- Usare `diffusers` per generare immagini, eseguire image-to-image, inpainting e generazione guidata da ControlNet
- Fare il fine-tuning di Stable Diffusion con LoRA su un piccolo dataset personalizzato e caricare l'adapter LoRA in inferenza

## Il problema

Addestrare un DDPM direttamente su immagini RGB 512x512 è costoso. Ogni passo di addestramento fa backprop attraverso una U-Net che vede 3x512x512 = 786.432 valori in ingresso, e il campionamento richiede più di 50 forward pass attraverso la stessa U-Net. Al livello di qualità di Stable Diffusion 1.5 (rilasciato nel 2022), la diffusione nello spazio dei pixel richiederebbe circa 256 GPU-mesi di addestramento e 10-30 secondi per immagine su una GPU consumer.

Il trucco che ha reso pratico il text-to-image con pesi aperti è stato la **latent diffusion** (Rombach et al., CVPR 2022). Addestra un VAE che mappa un'immagine 3x512x512 in un tensore latente 4x64x64 e viceversa, poi esegui la diffusione in quello spazio latente. Il calcolo cala di `(3*512*512)/(4*64*64) = 48x`. Il campionamento scende da decine di secondi a meno di due secondi sulla stessa GPU.

Quasi ogni modello moderno di generazione di immagini (SDXL, SD3, FLUX, HunyuanDiT, Wan-Video) è un modello di latent diffusion con variazioni sull'autoencoder, sul denoiser (U-Net o DiT) e sul condizionamento testuale. Impara Stable Diffusion e hai imparato il modello di riferimento.

## Il concetto

### La pipeline

```mermaid
flowchart LR
    TXT["Text prompt"] --> TE["Text encoder<br/>(CLIP-L or T5)"]
    TE --> CT["Text<br/>embedding"]

    NOISE["Noise<br/>4x64x64"] --> UNET["UNet<br/>(denoiser with<br/>cross-attention<br/>to text)"]
    CT --> UNET

    UNET --> SCHED["Scheduler<br/>(DPM-Solver++,<br/>Euler)"]
    SCHED --> LATENT["Clean latent<br/>4x64x64"]
    LATENT --> VAE["VAE decoder"]
    VAE --> IMG["512x512<br/>RGB image"]

    style TE fill:#dbeafe,stroke:#2563eb
    style UNET fill:#fef3c7,stroke:#d97706
    style SCHED fill:#fecaca,stroke:#dc2626
    style IMG fill:#dcfce7,stroke:#16a34a
```

- **VAE**: autoencoder congelato. L'encoder trasforma l'immagine in latenti (usato per img2img e addestramento). Il decoder riporta i latenti in un'immagine.
- **Text encoder**: l'encoder di testo di CLIP (SD 1.x/2.x), CLIP-L + CLIP-G (SDXL) o T5-XXL (SD3/FLUX). Produce una sequenza di embedding di token.
- **U-Net**: il denoiser. Ha layer di cross-attention che a ogni livello di risoluzione fanno attendere i latenti verso l'embedding del testo.
- **Scheduler**: l'algoritmo di campionamento (DDIM, Euler, DPM-Solver++). Sceglie i sigma e rimescola il rumore predetto nel latente.
- **Safety checker**: filtro opzionale per contenuti NSFW / illegali sull'immagine di output.

### Classifier-free guidance (CFG)

Il condizionamento testuale semplice impara `epsilon_theta(x_t, t, c)` per ogni prompt `c`. CFG addestra la stessa rete scartando `c` nel 10% dei casi (sostituito da un embedding vuoto), ottenendo un unico modello che predice sia il rumore condizionato sia quello non condizionato. In inferenza:

```math
\epsilon = \epsilon_{\text{uncond}} + w \cdot (\epsilon_{\text{cond}} - \epsilon_{\text{uncond}})
```

`w` è la guidance scale. `w=0` è non condizionato, `w=1` è il condizionamento semplice, `w>1` spinge l'output a essere «più condizionato dal prompt» a costo della diversità. Il default di SD è `w=7.5`.

CFG è il motivo per cui il text-to-image funziona a qualità di produzione. Senza, i prompt influenzano debolmente l'output; con CFG, i prompt dominano.

### Geometria dello spazio latente

Il latente a 4 canali del VAE non è solo un'immagine compressa. È una varietà in cui l'aritmetica corrisponde grosso modo a modifiche semantiche (prompt engineering e interpolazione vivono entrambi qui) e in cui la U-Net di diffusione è stata addestrata a spendere tutto il suo budget di modellazione. Decodificare un latente 4x64x64 casuale non produce un'immagine dall'aspetto casuale: produce spazzatura, perché solo una specifica sottovarietà di latenti si decodifica in immagini valide.

Due conseguenze:

1. **Img2img** = codifica l'immagine in un latente, aggiungi rumore parziale, esegui il denoiser, decodifica. La struttura dell'immagine sopravvive perché la codifica è quasi invertibile; il contenuto cambia in base al prompt.
2. **Inpainting** = come img2img, ma il denoiser aggiorna solo le regioni mascherate; le regioni non mascherate restano al latente codificato.

### L'architettura della U-Net

La U-Net di SD è una versione grande della TinyUNet della Lezione 10 con tre aggiunte:

- **Blocchi transformer** a ogni risoluzione spaziale, con self-attention + cross-attention verso l'embedding del testo.
- **Time embedding** tramite MLP su una codifica sinusoidale.
- **Skip connection** tra encoder e decoder alle risoluzioni corrispondenti.

Parametri totali in SD 1.5: ~860M. SDXL: ~2.6B. FLUX: ~12B. Il salto nei parametri è per lo più nei layer di attenzione.

### Fine-tuning con LoRA

Il fine-tuning completo di Stable Diffusion richiede 20+ GB di VRAM e aggiorna 860M parametri. LoRA (Low-Rank Adaptation) mantiene congelato il modello base e inietta piccole matrici di decomposizione a basso rango nei layer di attenzione. Un adapter LoRA per SD pesa tipicamente 10-50 MB, si addestra in 10-60 minuti su una singola GPU consumer e in inferenza si carica come modifica drop-in.

```
Original: W_q : (d_in, d_out)   frozen
LoRA:     W_q + alpha * (A @ B)   where A : (d_in, r), B : (r, d_out)

r is typically 4-32.
```

LoRA è il modo in cui viene distribuito quasi ogni fine-tune della community. CivitAI e Hugging Face ne ospitano milioni.

### Scheduler che incontrerai

- **DDIM**: deterministico, ~50 passi, semplice.
- **Euler ancestral**: stocastico, 30-50 passi, campioni leggermente più creativi.
- **DPM-Solver++ 2M Karras**: deterministico, 20-30 passi, default di produzione.
- **LCM / TCD / Turbo**: consistency model e varianti distillate; 1-4 passi a costo di un po' di qualità.

Cambiare scheduler è una modifica di una riga in `diffusers` e a volte risolve problemi dei campioni senza alcun riaddestramento.

```figure
cv3-latent-compression
```

## Costruiscilo

Questa lezione usa `diffusers` end-to-end invece di ricostruire Stable Diffusion da zero. I pezzi che dovresti ricostruire (VAE, text encoder, U-Net, scheduler) sono argomenti di lezioni a sé; qui l'obiettivo è la padronanza dell'API di produzione.

### Passo 1: Text-to-image

```python
import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
).to("cuda")

image = pipe(
    prompt="a dog riding a skateboard in tokyo, studio ghibli style",
    guidance_scale=7.5,
    num_inference_steps=25,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
image.save("dog.png")
```

`float16` dimezza la VRAM senza perdita di qualità visibile. `num_inference_steps=25` con il DPM-Solver++ predefinito equivale a `num_inference_steps=50` con DDIM.

### Passo 2: Cambia lo scheduler

```python
from diffusers import DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler

pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
```

Lo stato dello scheduler è disaccoppiato dai pesi della U-Net. Puoi addestrare con DDPM e campionare con qualsiasi scheduler.

### Passo 3: Image-to-image

```python
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

img2img = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
).to("cuda")

init_image = Image.open("dog.png").convert("RGB").resize((512, 512))
out = img2img(
    prompt="a dog riding a skateboard, oil painting",
    image=init_image,
    strength=0.6,
    guidance_scale=7.5,
).images[0]
```

`strength` è quanto rumore aggiungere prima di rimuoverlo (0.0 = invariato, 1.0 = rigenerazione completa). 0.5-0.7 è l'intervallo standard per lo style transfer.

### Passo 4: Inpainting

```python
from diffusers import StableDiffusionInpaintPipeline

inpaint = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    torch_dtype=torch.float16,
).to("cuda")

image = Image.open("dog.png").convert("RGB").resize((512, 512))
mask = Image.open("dog_mask.png").convert("L").resize((512, 512))

out = inpaint(
    prompt="a cat",
    image=image,
    mask_image=mask,
    guidance_scale=7.5,
).images[0]
```

I pixel bianchi della maschera sono l'area da rigenerare. I pixel neri vengono preservati.

### Passo 5: Caricamento di un LoRA

```python
pipe.load_lora_weights(
    "artificialguybr/studioghibli-redmond-1-5v-studio-ghibli-lora-for-liberteredmond-sd-1-5",
    weight_name="StudioGhibliRedmond-15V-LiberteRedmond-StdGBRedmAF-StudioGhibli.safetensors",
)
pipe.fuse_lora(lora_scale=0.8)

image = pipe(prompt="a village square, StdGBRedmAF, Studio Ghibli").images[0]
```

La frase trigger della model card (`StdGBRedmAF, Studio Ghibli`) attiva lo stile. `lora_scale` controlla l'intensità; 0.0 = nessun effetto, 1.0 = effetto pieno. `fuse_lora` incorpora l'adapter nei pesi sul posto per guadagnare velocità, ma impedisce di scambiarlo. Chiama `pipe.unfuse_lora()` prima di caricare un adapter diverso.

### Passo 6: Addestramento di un LoRA (schema)

Il vero addestramento LoRA vive in `peft` o `diffusers.training`. Lo schema:

```python
# Pseudocode
for step, batch in enumerate(dataloader):
    images, prompts = batch
    latents = vae.encode(images).latent_dist.sample() * 0.18215

    t = torch.randint(0, num_train_timesteps, (batch_size,))
    noise = torch.randn_like(latents)
    noisy_latents = scheduler.add_noise(latents, noise, t)

    text_emb = text_encoder(tokenizer(prompts))

    pred_noise = unet(noisy_latents, t, text_emb)  # LoRA weights injected here

    loss = F.mse_loss(pred_noise, noise)
    loss.backward()
    optimizer.step()
```

Solo le matrici LoRA ricevono il gradiente; la U-Net base, il VAE e il text encoder sono congelati. Con batch size 1 e gradient checkpointing entra in 8 GB di VRAM.

## Usalo

In produzione, le decisioni che prendi davvero:

- **Famiglia di modelli**: SD 1.5 per i fine-tune open-source della community, SDXL per maggiore fedeltà, SD3 / FLUX per lo stato dell'arte e per requisiti di licenza rigorosi.
- **Scheduler**: DPM-Solver++ 2M Karras per 20-30 passi, LCM-LoRA quando la latenza è sotto 1 s.
- **Precisione**: `float16` su 4080/4090, `bfloat16` su A100 e successive, `int8` (via `bitsandbytes`) quando la VRAM scarseggia.
- **Condizionamento**: il testo semplice funziona; per un controllo più forte, aggiungi ControlNet (canny, depth, pose) sopra la pipeline base.

Per la generazione in batch, `AUTO1111` / `ComfyUI` sono gli strumenti della community; per le API di produzione, `diffusers` + `accelerate` oppure `optimum-nvidia` con compilazione TensorRT.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-sd-pipeline-planner.md`: un prompt che sceglie SD 1.5 / SDXL / SD3 / FLUX più scheduler e precisione dati un budget di latenza, un obiettivo di fedeltà e un vincolo di licenza.
- `outputs/skill-lora-training-setup.md`: una skill che scrive una configurazione completa di addestramento LoRA per un dataset personalizzato, comprese didascalie, rank, batch size e learning rate.

## Esercizi

1. **(Facile)** Genera lo stesso prompt con `guidance_scale` in `[1, 3, 5, 7.5, 10, 15]`. Descrivi come cambia l'immagine. A quale valore di guidance compaiono gli artefatti?
2. **(Medio)** Prendi una fotografia reale e passala in `StableDiffusionImg2ImgPipeline` con `strength` in `[0.2, 0.4, 0.6, 0.8, 1.0]`. Quale strength preserva la composizione cambiando lo stile? Perché 1.0 ignora del tutto l'input?
3. **(Difficile)** Addestra un LoRA su 10-20 immagini di un singolo soggetto (un animale domestico, un logo, un personaggio) e genera scene nuove con quel soggetto. Riporta il rank del LoRA e i passi di addestramento che hanno dato la migliore conservazione dell'identità senza overfitting sulle immagini di input.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Latent diffusion | "Diffondi nei latenti" | Eseguire l'intero DDPM nello spazio latente del VAE (4x64x64) invece che nello spazio dei pixel (3x512x512); risparmio di calcolo di 48x |
| VAE scale factor | "0.18215" | Costante che riscala il latente grezzo del VAE a varianza circa unitaria; fissata nel codice di ogni pipeline SD |
| Classifier-free guidance | "CFG" | Mescolare le predizioni di rumore condizionata e non condizionata; la manopola di inferenza più incisiva |
| Scheduler | "Sampler" | L'algoritmo che trasforma rumore + predizioni del modello in una traiettoria di latenti ripuliti |
| LoRA | "Adapter a basso rango" | Piccole matrici di decomposizione a basso rango che fanno il fine-tuning dei layer di attenzione senza toccare i pesi base |
| Cross-attention | "Attenzione testo-immagine" | Attenzione dai token latenti ai token di testo; inietta l'informazione del prompt a ogni livello della U-Net |
| ControlNet | "Condizionamento sulla struttura" | Un adapter addestrato separatamente che guida SD con un input extra (canny, depth, pose, segmentazione) |
| DPM-Solver++ | "Lo scheduler predefinito" | Risolutore ODE deterministico del secondo ordine; la migliore qualità con pochi passi (20-30) nel 2026 |

## Letture consigliate

- [High-Resolution Image Synthesis with Latent Diffusion (Rombach et al., 2022)](https://arxiv.org/abs/2112.10752): il paper di Stable Diffusion; include ogni ablation che giustifica il design
- [Classifier-Free Diffusion Guidance (Ho & Salimans, 2022)](https://arxiv.org/abs/2207.12598): il paper su CFG
- [LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)](https://arxiv.org/abs/2106.09685): LoRA è nato per l'NLP; si è trasferito a SD quasi senza modifiche
- [diffusers documentation](https://huggingface.co/docs/diffusers): il riferimento per ogni pipeline SD / SDXL / SD3 / FLUX
