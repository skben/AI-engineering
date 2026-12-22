# Visione a vocabolario aperto — CLIP

> Addestra insieme un encoder di immagini e un encoder di testo in modo che le coppie corrispondenti (immagine, didascalia) finiscano nello stesso punto di uno spazio condiviso. Tutto il trucco è qui.

**Type:** Build + Use
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 14 (ViT), Phase 4 Lesson 17 (Self-Supervised)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Spiegare l'architettura a due torri di CLIP e il suo obiettivo di addestramento contrastivo
- Usare un CLIP (o SigLIP) preaddestrato per la classificazione zero-shot senza alcun addestramento specifico per il task
- Implementare da zero la classificazione zero-shot: codificare i prompt delle classi, calcolare la similarità coseno, prendere l'argmax
- Distinguere CLIP, SigLIP, OpenCLIP e i modelli LLaVA/LLaMA-vision: a cosa serve ciascuno nel 2026

## Il problema

I classificatori tradizionali sono a vocabolario chiuso: un modello ImageNet a 1000 classi può predire solo 1000 etichette. Ogni nuova categoria richiede dati etichettati e una head riaddestrata.

CLIP (Radford et al., OpenAI 2021) ha mostrato che addestrare su 400M di coppie (immagine, didascalia) raccolte dal web produce un modello capace di classificare, in fase di inferenza, in qualunque insieme di categorie descritte solo in linguaggio naturale. Gli dai una nuova classe scrivendo una frase.

Questa capacità — il trasferimento zero-shot — è il motivo per cui ogni sistema di visione moderno parte da un checkpoint della famiglia CLIP. Rilevamento (Grounding DINO, OWL-ViT), segmentazione (CLIPSeg, SAM), retrieval, moderazione dei contenuti, VLM e generazione text-to-image si basano tutti su embedding congiunti in stile CLIP.

## Il concetto

### Due torri

```mermaid
flowchart LR
    IMG["Image"] --> IENC["Image encoder<br/>(ViT-L/14)"] --> IEMB["Image embedding<br/>(1024,)"]
    TXT["Caption"] --> TENC["Text encoder<br/>(transformer)"] --> TEMB["Text embedding<br/>(1024,)"]
    IEMB --> SIM["Cosine similarity"]
    TEMB --> SIM

    style IENC fill:#dbeafe,stroke:#2563eb
    style TENC fill:#fef3c7,stroke:#d97706
    style SIM fill:#dcfce7,stroke:#16a34a
```

Entrambi gli encoder terminano con una proiezione lineare verso la stessa dimensione di embedding (512 per CLIP-B/32, 1024 per CLIP-L/14). Normalizza in L2 e calcola la similarità coseno.

### L'obiettivo

Dato un batch di $N$ coppie (immagine, didascalia), costruisci una matrice di similarità $N \times N$. Addestra entrambi gli encoder in modo che la diagonale (coppie corrispondenti) abbia similarità alta e gli elementi fuori diagonale (non corrispondenti) abbiano similarità bassa.

```
sim_matrix = image_embeddings @ text_embeddings.T / tau

loss_i2t = cross_entropy(sim_matrix,       targets=arange(N))
loss_t2i = cross_entropy(sim_matrix.T,     targets=arange(N))
loss = (loss_i2t + loss_t2i) / 2
```

È simmetrica perché devono funzionare sia il retrieval immagine-testo sia quello testo-immagine. `tau` (la temperatura) di solito viene appresa come parametro scalare, inizializzato a 0.07.

### SigLIP: una loss migliore

SigLIP (Zhai et al., 2023) ha sostituito il softmax con una sigmoide per coppia:

```math
\begin{aligned}
\text{loss} &= \mathop{\mathrm{mean}}\limits_{\text{pairs}} \log\left(1 + \exp(-y_{ij} \cdot \text{sim}_{ij})\right) \\
y_{ij} &= \begin{cases} +1 & \text{if matching} \\ -1 & \text{otherwise} \end{cases}
\end{aligned}
```

La loss per coppia elimina la normalizzazione a livello di batch che CLIP richiede. SigLIP si addestra meglio con batch piccoli e, a parità di dati, eguaglia o supera CLIP.

### Classificazione zero-shot

Dato un CLIP addestrato:

1. Per ogni classe, componi un prompt: "a photo of a {class}".
2. Codifica tutti i prompt delle classi con l'encoder di testo -> `T` di forma (C, d).
3. Codifica l'immagine di test -> `I` di forma (1, d).
4. Similarità = `I @ T.T` di forma (1, C).
5. Argmax -> classe predetta.

Il prompt engineering conta. OpenAI ha pubblicato 80 template di prompt per ImageNet ("a photo of a {}", "a blurry photo of a {}", "a sketch of a {}", ...). Fai la media degli embedding di tutti i template per ogni classe e guadagni un ulteriore 1-3% di accuratezza top-1.

### Dove si usano i modelli in stile CLIP nel 2026

- **Classificazione zero-shot** — uso diretto.
- **Image retrieval** — codifichi tutte le immagini una volta sola e fai l'embedding della query in fase di inferenza.
- **Rilevamento condizionato dal testo** — Grounding DINO e OWL-ViT avvolgono un detector con una torre di testo CLIP.
- **Segmentazione condizionata dal testo** — CLIPSeg; SAM usa input testuali come prompt tramite CLIP.
- **VLM** — LLaVA, Qwen-VL e InternVL collegano un encoder visivo della famiglia CLIP a un LLM.
- **Generazione text-to-image** — Stable Diffusion e DALL-E 3 si condizionano sugli embedding di testo di CLIP.

Una volta che hai uno spazio di embedding condiviso, ogni task visione+linguaggio diventa un calcolo di distanza.

```figure
clip-contrastive
```

## Costruiscilo

### Passo 1: un piccolo modello a due torri

Il CLIP reale è ViT + transformer. In questa lezione le torri sono piccoli MLP su feature preestratte, così il segnale di addestramento si vede anche su CPU.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoTower(nn.Module):
    def __init__(self, img_in=128, txt_in=64, emb=64):
        super().__init__()
        self.image_proj = nn.Sequential(nn.Linear(img_in, 128), nn.ReLU(), nn.Linear(128, emb))
        self.text_proj = nn.Sequential(nn.Linear(txt_in, 128), nn.ReLU(), nn.Linear(128, emb))
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)  # ln(1/0.07)

    def forward(self, img_feats, txt_feats):
        i = F.normalize(self.image_proj(img_feats), dim=-1)
        t = F.normalize(self.text_proj(txt_feats), dim=-1)
        return i, t, self.logit_scale.exp()
```

Due proiezioni, output con dimensione condivisa, temperatura appresa. La stessa forma dell'API del CLIP reale.

### Passo 2: loss contrastiva

```python
def clip_loss(image_emb, text_emb, logit_scale):
    N = image_emb.size(0)
    sim = logit_scale * image_emb @ text_emb.T
    targets = torch.arange(N, device=sim.device)
    l_i = F.cross_entropy(sim, targets)
    l_t = F.cross_entropy(sim.T, targets)
    return (l_i + l_t) / 2
```

Simmetrica. Un logit_scale più alto = softmax più netto = più sicurezza, ma con rischio di instabilità.

### Passo 3: classificatore zero-shot

```python
@torch.no_grad()
def zero_shot_classify(model, image_feats, class_text_feats, class_names):
    """
    image_feats:      (N, img_in)
    class_text_feats: (C, txt_in)   one averaged embedding per class
    """
    i = F.normalize(model.image_proj(image_feats), dim=-1)
    t = F.normalize(model.text_proj(class_text_feats), dim=-1)
    sim = i @ t.T
    pred = sim.argmax(dim=-1)
    return [class_names[p] for p in pred.tolist()]
```

Una riga per passo. È esattamente la procedura zero-shot usata con un checkpoint CLIP da produzione.

### Passo 4: verifica di coerenza

```python
torch.manual_seed(0)
model = TwoTower()

img = torch.randn(8, 128)
txt = torch.randn(8, 64)
i, t, scale = model(img, txt)
loss = clip_loss(i, t, scale)
print(f"batch size: {i.size(0)}   loss: {loss.item():.3f}")
```

La loss dovrebbe essere vicina a `log(N) = log(8) = 2.08` per un modello inizializzato a caso: è il valore della cross-entropy simmetrica quando non è stata ancora appresa alcuna struttura.

## Usalo

OpenCLIP è la scelta predefinita della community nel 2026:

```python
import open_clip
import torch
from PIL import Image

model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
tokenizer = open_clip.get_tokenizer("ViT-B-32")

image = preprocess(Image.open("dog.jpg")).unsqueeze(0)
text = tokenizer(["a photo of a dog", "a photo of a cat", "a photo of a car"])

with torch.no_grad():
    image_features = model.encode_image(image)
    text_features = model.encode_text(text)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)

print(probs)
```

SigLIP è più recente, si addestra meglio su piccola scala ed è preferibile per i nuovi progetti: `google/siglip-base-patch16-224`. Hugging Face li fornisce entrambi.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-zero-shot-class-picker.md` — un prompt che progetta i template delle classi per CLIP zero-shot, dati un elenco di classi e un dominio.
- `outputs/skill-image-text-retriever.md` — una skill che costruisce un indice di embedding di immagini con qualsiasi checkpoint CLIP e supporta query testuali e query per immagine.

## Esercizi

1. **(Facile)** Usa un OpenCLIP ViT-B/32 preaddestrato e fai classificazione zero-shot su CIFAR-10 con l'insieme di 80 template di prompt. Riporta l'accuratezza top-1; dovrebbe aggirarsi sull'85-90%.
2. **(Medio)** Confronta un singolo template ("a photo of a {}") con la media degli embedding di 80 template sullo stesso task CIFAR-10. Quantifica il divario e spiega perché i template aiutano.
3. **(Difficile)** Costruisci un indice di image retrieval zero-shot: calcola gli embedding di 1,000 immagini con CLIP, costruisci un indice FAISS e interrogalo con una descrizione in linguaggio naturale. Riporta il recall@5 per 20 query di test che scrivi a mano.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Two-tower | "Dual encoder" | Encoder separati per immagine e testo che terminano in una projection head con dimensione condivisa |
| Zero-shot | "Nessun addestramento specifico per il task" | Classificare, in fase di inferenza, in classi descritte solo da testo; nessuna etichetta usata |
| Temperature / logit_scale | "tau" | Scalare appreso che scala la matrice di similarità prima del softmax |
| Prompt template | "A photo of a {}" | Involucro in linguaggio naturale attorno ai nomi delle classi; fare la media di molti template aumenta l'accuratezza zero-shot |
| CLIP | "Modello immagine+testo" | Il modello OpenAI del 2021; il vocabolario di base del settore nel 2026 |
| SigLIP | "CLIP con sigmoide" | Sostituisce il softmax con una sigmoide per coppia; si addestra meglio con batch piccoli |
| OpenCLIP | "Riproduzione open" | Varianti di CLIP addestrate dalla community su LAION; scelta predefinita in produzione per le pipeline open source |
| VLM | "Vision-language model" | Un encoder della famiglia CLIP più un LLM, addestrati a rispondere a domande sulle immagini |

## Letture consigliate

- [CLIP: Learning Transferable Visual Models from Natural Language Supervision (Radford et al., 2021)](https://arxiv.org/abs/2103.00020)
- [SigLIP: Sigmoid Loss for Language-Image Pre-Training (Zhai et al., 2023)](https://arxiv.org/abs/2303.15343)
- [OpenCLIP](https://github.com/mlfoundations/open_clip) — la codebase della community
- [Oquab et al. (2023). DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193) — il paper, con benchmark delle feature a confronto con modelli in stile CLIP e in stile MAE
