# Vision Transformer (ViT)

> Un'immagine è una griglia di patch. Una frase è una griglia di token. Lo stesso transformer mangia entrambe.

**Type:** Build
**Languages:** Python, Rust
**Prerequisites:** Phase 7 · 05 (Full Transformer), Phase 4 · 03 (CNNs), Phase 4 · 14 (Vision Transformers intro)
**Time:** ~45 minutes

## Il problema

Prima del 2020, computer vision voleva dire convoluzioni. Ogni stato dell'arte su ImageNet, COCO e sui benchmark di rilevamento usava un backbone CNN. I transformer erano per il linguaggio.

Dosovitskiy et al. (2020), "An Image is Worth 16x16 Words", hanno mostrato che puoi eliminare del tutto le convoluzioni. Tagli l'immagine in patch di dimensione fissa, proietti linearmente ogni patch in un embedding e passi la sequenza a un normale transformer encoder. Su scala sufficiente (pre-addestramento su ImageNet-21k o più grande), ViT eguaglia o batte i modelli basati su ResNet.

ViT è stato l'inizio di uno schema più ampio nel 2026: un'architettura, molte modalità. Whisper tokenizza l'audio. ViT tokenizza le immagini. Token di azione per la robotica. Token di pixel per il video. Al transformer non importa: dagli una sequenza e impara.

Nel 2026 ViT e i suoi discendenti (DeiT, Swin, DINOv2, ViT-22B, SAM 3) dominano quasi tutta la visione. Le CNN vincono ancora sui dispositivi edge e nei compiti sensibili alla latenza. Tutto il resto ha un ViT da qualche parte nello stack.

## Il concetto

![Immagine → patch → token → transformer](../assets/vit.svg)

### Passo 1 — patchify

Dividi un'immagine `H × W × C` in una sequenza `N × (P·P·C)` di patch appiattite. Configurazione tipica: immagine `224 × 224`, patch `16 × 16` → 196 patch da 768 valori ciascuna.

```
image (224, 224, 3) → 14 × 14 grid of 16x16x3 patches → 196 vectors of length 768
```

La dimensione delle patch è la leva. Patch più piccole = più token, risoluzione migliore, costo quadratico dell'attenzione. Patch più grandi = più grossolane, più economiche.

### Passo 2 — embedding lineare

Un'unica matrice appresa proietta ogni patch appiattita in `d_model`. Equivale a una convoluzione con kernel di dimensione `P` e stride `P`. In PyTorch è letteralmente `nn.Conv2d(C, d_model, kernel_size=P, stride=P)`: un'implementazione di 2 righe.

### Passo 3 — anteponi il token `[CLS]`, aggiungi gli embedding posizionali

- Anteponi un token `[CLS]` apprendibile. Il suo hidden state finale è la rappresentazione dell'immagine usata per la classificazione.
- Aggiungi embedding posizionali apprendibili (ViT originale) o sinusoidali 2D (varianti successive).
- Dal 2024 in poi RoPE è stato esteso al 2D per la posizione, a volte senza embedding espliciti.

### Passo 4 — transformer encoder standard

Impila L blocchi di `LayerNorm → Self-Attention → + → LayerNorm → MLP → +`. Identico a BERT. Nessun layer specifico per la visione. È questa la lezione chiave del paper.

### Passo 5 — head

Per la classificazione: prendi l'hidden state di `[CLS]` → lineare → softmax. Per DINOv2 o SAM, scarta `[CLS]` e usa direttamente gli embedding delle patch.

### Le varianti che hanno contato

| Modello | Anno | Cambiamento |
|-------|------|--------|
| ViT | 2020 | L'originale. Dimensione delle patch fissa, attenzione globale completa. |
| DeiT | 2021 | Distillazione; addestrabile solo su ImageNet-1k. |
| Swin | 2021 | Gerarchico con finestre traslate. Costo sub-quadratico fisso. |
| DINOv2 | 2023 | Auto-supervisionato (senza etichette). Le migliori feature visive generali. |
| ViT-22B | 2023 | 22B parametri; valgono le scaling law. |
| SigLIP | 2023 | Coppia ViT + linguaggio, loss contrastiva sigmoidale. |
| SAM 3 | 2025 | Segment anything; ViT-Large + mask decoder guidabile da prompt. |

### Perché ci è voluto un po'

ViT ha bisogno di *molti* dati per eguagliare le CNN, perché non ha nessuno dei loro bias induttivi (invarianza per traslazione, località). Senza più di 100M di immagini etichettate o un forte pre-addestramento auto-supervisionato, a parità di calcolo le CNN vincono ancora. DeiT ha risolto il problema nel 2021 con trucchi di distillazione; DINOv2 lo ha risolto definitivamente nel 2023 con l'auto-supervisione.

```figure
n5-patch-stream
```

## Costruiscilo

Vedi `code/main.py`. Patchify + embedding lineare + controlli di sanità, solo con la libreria standard. Niente addestramento: ViT a qualsiasi scala realistica richiede PyTorch e ore di GPU.

### Passo 1: immagine finta

Un'immagine RGB 24 × 24 come lista di righe di tuple `(R, G, B)`. Usiamo patch 6×6 → 16 patch, ciascuna con un vettore di embedding a 108 dimensioni.

### Passo 2: patchify

```python
def patchify(image, P):
    H = len(image)
    W = len(image[0])
    patches = []
    for i in range(0, H, P):
        for j in range(0, W, P):
            patch = []
            for di in range(P):
                for dj in range(P):
                    patch.extend(image[i + di][j + dj])
            patches.append(patch)
    return patches
```

Ordine raster: per righe lungo la griglia. Ogni ViT usa questo ordinamento.

### Passo 3: embedding lineare

Moltiplica ogni patch appiattita per una matrice casuale `(patch_flat_size, d_model)`. Verifica che, dopo aver anteposto `[CLS]`, la forma dell'output sia `(N_patches + 1, d_model)`.

### Passo 4: conta i parametri di un ViT realistico

Stampa il numero di parametri di ViT-Base: 12 layer, 12 head, d=768, patch=16. Confrontalo con ResNet-50 (~25M). ViT-Base arriva a ~86M. ViT-Large ~307M. ViT-Huge ~632M.

## Usalo

```python
from transformers import ViTImageProcessor, ViTModel
import torch
from PIL import Image

processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
model = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")

img = Image.open("cat.jpg")
inputs = processor(img, return_tensors="pt")
out = model(**inputs).last_hidden_state   # (1, 197, 768): [CLS] + 196 patches
cls_emb = out[:, 0]                       # image representation
```

**Gli embedding di DINOv2 sono la scelta predefinita del 2026 per le feature delle immagini.** Congela il backbone, addestra una piccola head. Funziona per classificazione, retrieval, rilevamento, captioning. I checkpoint DINOv2 di Meta superano CLIP in ogni compito di visione che non coinvolga testo.

**Scegliere la dimensione delle patch.** I modelli piccoli usano 16×16 (ViT-B/16). La predizione densa (segmentazione) usa 8×8 o 14×14 (SAM, DINOv2). I modelli molto grandi usano 14×14.

## Mettilo in produzione

Vedi `outputs/skill-vit-configurator.md`. La skill sceglie una variante di ViT e una dimensione delle patch per un nuovo compito di visione, in base alla dimensione del dataset, alla risoluzione e al budget di calcolo.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Verifica che il numero di patch sia uguale a `(H/P) * (W/P)` e che la dimensione della patch appiattita sia uguale a `P*P*C`.
2. **Medio.** Implementa embedding posizionali sinusoidali 2D: due codici sinusoidali indipendenti per `row` e `col` di ogni patch, concatenati. Passali a un piccolo ViT in PyTorch e confronta l'accuratezza su CIFAR-10 con quella degli embedding posizionali apprendibili.
3. **Difficile.** Costruisci un ViT a 3 layer (PyTorch) e addestralo su 1,000 immagini MNIST con patch 4×4. Misura l'accuratezza sul test. Ora aggiungi un pre-addestramento in stile DINOv2 sulle stesse 1,000 immagini (versione semplificata: addestra solo l'encoder a predire gli embedding delle patch a partire da patch mascherate). L'accuratezza migliora?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Patch | "Il token del vision transformer" | Vettore piatto dei valori dei pixel di una regione `P × P × C` dell'immagine. |
| Patchify | "Taglia + appiattisci" | Divide l'immagine in patch non sovrapposte e appiattisce ciascuna in un vettore. |
| Token `[CLS]` | "Il riassunto dell'immagine" | Token apprendibile anteposto; il suo embedding finale è la rappresentazione dell'immagine. |
| Bias induttivo | "Cosa assume il modello" | ViT ha meno prior delle CNN; gli servono più dati per colmare il divario. |
| DINOv2 | "ViT auto-supervisionato" | Addestrato senza etichette usando data augmentation + un teacher a momentum. Le migliori feature generali per immagini nel 2026. |
| SigLIP | "Il successore di CLIP" | ViT + text encoder addestrati con loss contrastiva sigmoidale; meglio di CLIP a parità di calcolo. |
| Swin | "ViT a finestre" | ViT gerarchico con attenzione locale + finestre traslate; sub-quadratico. |
| Register token | "Trucco del 2023" | Alcuni token apprendibili in più che assorbono gli attention sink; migliorano le feature di DINOv2. |

## Letture consigliate

- [Dosovitskiy et al. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) — il paper di ViT.
- [Touvron et al. (2021). Training data-efficient image transformers & distillation through attention](https://arxiv.org/abs/2012.12877) — DeiT.
- [Liu et al. (2021). Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030) — Swin.
- [Oquab et al. (2023). DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193) — DINOv2.
- [Darcet et al. (2023). Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588) — la correzione dei register token per DINOv2.
