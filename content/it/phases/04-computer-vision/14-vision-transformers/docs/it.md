# Vision Transformers (ViT)

> Taglia l'immagine in patch, tratta ogni patch come una parola, esegui un transformer standard. Senza voltarti indietro.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 7 Lesson 02 (Self-Attention), Phase 4 Lesson 04 (Image Classification)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Implementare da zero patch embedding, positional embedding appreso, class token e blocchi encoder del transformer per costruire un ViT minimale
- Spiegare perché si pensava che ViT richiedesse enormi quantità di dati di preaddestramento, finché DeiT e MAE non hanno dimostrato il contrario
- Confrontare ViT, Swin e ConvNeXt in base ai loro prior architetturali (nessuno, attenzione a finestre locali, backbone convoluzionale)
- Fare il fine-tuning di un ViT preaddestrato su un piccolo dataset usando `timm` e la ricetta standard linear-probe / fine-tune

## Il problema

Per un decennio la convoluzione è stata sinonimo di visione artificiale. Le CNN avevano bias induttivi forti (località, equivarianza alla traslazione) che nessuno pensava si potessero sostituire. Poi Dosovitskiy et al. (2020) hanno mostrato che un transformer semplice applicato a patch di immagine appiattite, senza alcun meccanismo convoluzionale, poteva eguagliare o battere le migliori CNN su larga scala.

Il problema era «su larga scala». ViT su ImageNet-1k perdeva contro ResNet. ViT preaddestrato su ImageNet-21k o JFT-300M e poi sottoposto a fine-tuning su ImageNet-1k lo batteva. La conclusione era che i transformer non avessero prior utili ma potessero impararli da abbastanza dati. I lavori successivi (DeiT, MAE, DINO) hanno mostrato che, con le giuste ricette di addestramento (augmentation forte, preaddestramento auto-supervisionato, distillazione), anche i ViT si addestrano bene su pochi dati.

Nel 2026 le CNN pure sono ancora competitive sui dispositivi edge (ConvNeXt è la più forte), ma i transformer dominano tutto il resto: segmentazione (Mask2Former, SegFormer), rilevamento di oggetti (DETR, RT-DETR), multimodale (CLIP, SigLIP), video (VideoMAE, VJEPA). La struttura a blocchi del ViT è quella da conoscere.

## Il concetto

### La pipeline

```mermaid
flowchart LR
    IMG["Image<br/>(3, 224, 224)"] --> PATCH["Patch embedding<br/>conv 16x16 s=16<br/>-> (768, 14, 14)"]
    PATCH --> FLAT["Flatten to<br/>(196, 768) tokens"]
    FLAT --> CAT["Prepend<br/>[CLS] token"]
    CAT --> POS["Add learned<br/>positional embed"]
    POS --> ENC["N transformer<br/>encoder blocks"]
    ENC --> CLS["Take [CLS]<br/>token output"]
    CLS --> HEAD["MLP classifier"]

    style PATCH fill:#dbeafe,stroke:#2563eb
    style ENC fill:#fef3c7,stroke:#d97706
    style HEAD fill:#dcfce7,stroke:#16a34a
```

Sette passi. Patch -> token -> attenzione -> classificatore. Ogni variante (DeiT, Swin, ConvNeXt, preaddestramento MAE) cambia uno o due dei sette passi e lascia in pace il resto.

### Patch embedding

La prima convoluzione è il segreto. Kernel di dimensione 16, stride 16: un'immagine 224x224 diventa una griglia 14x14 di patch 16x16, ciascuna proiettata in un embedding a 768 dimensioni. Quell'unica convoluzione sia divide in patch sia proietta in modo lineare.

```
Input:  (3, 224, 224)
Conv (3 -> 768, k=16, s=16, no padding):
Output: (768, 14, 14)
Flatten spatial: (196, 768)
```

196 patch = 196 token. La dimensione di feature di ogni token è 768 (ViT-B), 1024 (ViT-L) o 1280 (ViT-H).

### Class token

Un singolo vettore appreso anteposto alla sequenza:

```
tokens = [CLS; patch_1; patch_2; ...; patch_196]   shape (197, 768)
```

Dopo N blocchi transformer, l'output di `[CLS]` è la rappresentazione globale dell'immagine. La testa di classificazione legge solo questo vettore.

### Positional embedding

I transformer non hanno una nozione integrata di posizione spaziale. Somma un vettore appreso a ogni token:

```
tokens = tokens + learned_pos_embedding   (also shape (197, 768))
```

L'embedding è un parametro del modello; l'addestramento basato sul gradiente lo adatta alla struttura 2D dell'immagine. Esistono alternative sinusoidali 2D, ma si usano raramente nella pratica.

### Blocco encoder del transformer

Standard. Self-attention multi-head, MLP, connessioni residue, pre-LayerNorm.

```
x = x + MSA(LN(x))
x = x + MLP(LN(x))

MLP is two-layer with GELU: Linear(d -> 4d) -> GELU -> Linear(4d -> d)
```

ViT-B/16 impila 12 di questi blocchi, ciascuno con 12 head di attenzione, per un totale di 86M parametri.

### Perché pre-LN

I primi transformer usavano post-LN (`x = LN(x + sublayer(x))`) e faticavano ad addestrarsi oltre 6-8 layer senza warmup. Pre-LN (`x = x + sublayer(LN(x))`) addestra reti più profonde in modo stabile, senza warmup. Ogni ViT e ogni LLM moderno usa pre-LN.

### Compromesso sulla dimensione delle patch

- Patch 16x16 -> 196 token, standard.
- Patch 32x32 -> 49 token, più veloce ma a risoluzione inferiore.
- Patch 8x8 -> 784 token, più fine, ma il costo $O(n^2)$ dell'attenzione scala male.

Patch più grandi = meno token = più veloce ma meno dettaglio spaziale. SwinV2 usa patch 4x4 in finestre gerarchiche.

### La ricetta di DeiT per addestrare ViT su ImageNet-1k

Il ViT originale richiedeva JFT-300M per battere le CNN. DeiT (Touvron et al., 2020) ha addestrato ViT-B all'81.8% di top-1 sul solo ImageNet-1k con quattro modifiche:

1. Augmentation pesante: RandAugment, Mixup, CutMix, Random Erasing.
2. Stochastic depth (scartare interi blocchi a caso durante l'addestramento).
3. Repeated augmentation (la stessa immagine campionata 3 volte per batch).
4. Distillazione da un teacher CNN (opzionale, alza ancora l'accuratezza).

Ogni ricetta moderna di addestramento dei ViT discende da DeiT.

### Swin vs ConvNeXt

- **Swin** (Liu et al., 2021): attenzione a finestre. Ogni blocco attende dentro una finestra locale; i blocchi alterni spostano la finestra per mescolare l'informazione tra finestre. Riporta un prior di località simile a quello delle CNN mantenendo l'operatore di attenzione.
- **ConvNeXt** (Liu et al., 2022): una CNN riprogettata che adotta le scelte architetturali di Swin (convoluzioni depthwise, LayerNorm, GELU, inverted bottleneck). Ha mostrato che il divario non è «attenzione vs convoluzione» ma «ricetta di addestramento moderna + architettura».

Nel 2026 ConvNeXt-V2 e Swin-V2 sono entrambi di livello produzione; la scelta giusta dipende dal tuo stack di inferenza (ConvNeXt si compila meglio per l'edge) e dal corpus di preaddestramento.

### Preaddestramento MAE

Masked Autoencoder (He et al., 2022): maschera il 75% delle patch a caso, addestra l'encoder a elaborare solo il 25% visibile, addestra un piccolo decoder a ricostruire le patch mascherate dall'output dell'encoder. Dopo il preaddestramento, scarta il decoder e fai il fine-tuning dell'encoder.

MAE rende ViT addestrabile sul solo ImageNet-1k, raggiunge lo stato dell'arte ed è l'attuale ricetta auto-supervisionata predefinita.

```figure
batchnorm-inference
```

## Costruiscilo

### Passo 1: Patch embedding

```python
import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=3, patch_size=16, dim=192, image_size=64):
        super().__init__()
        assert image_size % patch_size == 0
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (image_size // patch_size) ** 2
        self.num_patches = num_patches

    def forward(self, x):
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)
```

Una convoluzione, un flatten, una transpose. Questo è l'intero passaggio da immagine a token.

### Passo 2: Blocco transformer

Pre-LN, self-attention multi-head, MLP con GELU, connessioni residue.

```python
class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x
```

`nn.MultiheadAttention` gestisce la divisione in head, il prodotto scalare scalato e la proiezione di output. `batch_first=True` così le forme sono `(N, seq, dim)`.

### Passo 3: Il ViT

```python
class ViT(nn.Module):
    def __init__(self, image_size=64, patch_size=16, in_channels=3,
                 num_classes=10, dim=192, depth=6, num_heads=3, mlp_ratio=4):
        super().__init__()
        self.patch = PatchEmbedding(in_channels, patch_size, dim, image_size)
        num_patches = self.patch.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.blocks = nn.ModuleList([
            Block(dim, num_heads, mlp_ratio) for _ in range(depth)
        ])
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        x = self.patch(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x[:, 0])
        return self.head(x)

vit = ViT(image_size=64, patch_size=16, num_classes=10, dim=192, depth=6, num_heads=3)
x = torch.randn(2, 3, 64, 64)
print(f"output: {vit(x).shape}")
print(f"params: {sum(p.numel() for p in vit.parameters()):,}")
```

Circa 2.8M parametri: un ViT minuscolo trattabile su CPU. Il vero ViT-B ha 86M; stessa definizione di classe con `dim=768, depth=12, num_heads=12`.

### Passo 4: Verifica di sanità, inferenza su una singola immagine

```python
logits = vit(torch.randn(1, 3, 64, 64))
print(f"logits: {logits}")
print(f"probs:  {logits.softmax(-1)}")
```

Dovrebbe girare senza errori. Le probabilità sommano a 1.

## Usalo

`timm` include ogni variante di ViT con pesi preaddestrati su ImageNet. Una riga:

```python
import timm

model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=10)
```

`timm` è il default di produzione per i vision transformer nel 2026. Supporta ViT, DeiT, Swin, Swin-V2, ConvNeXt, ConvNeXt-V2, MaxViT, MViT, EfficientFormer e decine di altri con la stessa API.

Per il lavoro multimodale (immagine + testo), `transformers` include CLIP, SigLIP, BLIP-2, LLaVA. L'image encoder di tutti questi è una variante di ViT.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-vit-vs-cnn-picker.md`: un prompt che sceglie tra ViT, ConvNeXt o Swin in base a dimensione del dataset, calcolo disponibile e stack di inferenza.
- `outputs/skill-vit-patch-and-pos-embed-inspector.md`: una skill che verifica che le forme del patch embedding e del positional embedding di un ViT corrispondano alla lunghezza di sequenza attesa dal modello, individuando i bug di porting più comuni.

## Esercizi

1. **(Facile)** Stampa le forme di ogni tensore intermedio per un forward pass attraverso il piccolo ViT qui sopra. Conferma: input `(N, 3, 64, 64)` -> patch `(N, 16, 192)` -> con CLS `(N, 17, 192)` -> input del classificatore `(N, 192)` -> output `(N, num_classes)`.
2. **(Medio)** Fai il fine-tuning di un ViT-S/16 di `timm` preaddestrato sul dataset sintetico tipo CIFAR della Lezione 4. Confronta con il fine-tuning di ResNet-18 sugli stessi dati. Riporta tempo di addestramento e accuratezza finale.
3. **(Difficile)** Implementa il preaddestramento MAE per il piccolo ViT: maschera il 75% delle patch, addestra l'encoder + un piccolo decoder a ricostruire le patch mascherate. Valuta l'accuratezza linear-probe sui dati sintetici prima e dopo il preaddestramento.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Patch embedding | "La prima convoluzione" | Una convoluzione con dimensione del kernel = stride = dimensione della patch; trasforma l'immagine in una griglia di embedding di token |
| Class token | "[CLS]" | Un vettore appreso anteposto alla sequenza di token; il suo output finale è la rappresentazione globale dell'immagine |
| Positional embedding | "Pos appreso" | Un vettore appreso sommato a ogni token perché il transformer sappia da dove proviene ogni patch |
| Pre-LN | "LayerNorm prima del sublayer" | La variante stabile del transformer: `x + sublayer(LN(x))` invece di `LN(x + sublayer(x))` |
| Multi-head attention | "Attenzione parallela" | L'attenzione standard del transformer divisa in num_heads sottospazi indipendenti, concatenati alla fine |
| ViT-B/16 | "Base, patch 16" | La taglia canonica: dim=768, depth=12, heads=12, patch_size=16, immagine=224; ~86M parametri |
| DeiT | "ViT efficiente nei dati" | ViT addestrato sul solo ImageNet-1k con augmentation forte; ha dimostrato che i grandi dataset di preaddestramento non sono strettamente necessari |
| MAE | "Masked autoencoder" | Preaddestramento auto-supervisionato: maschera il 75% delle patch e ricostruiscile; la ricetta di preaddestramento dominante per ViT |

## Letture consigliate

- [An Image is Worth 16x16 Words (Dosovitskiy et al., 2020)](https://arxiv.org/abs/2010.11929): il paper di ViT
- [DeiT: Data-efficient Image Transformers (Touvron et al., 2020)](https://arxiv.org/abs/2012.12877): come addestrare ViT sul solo ImageNet-1k
- [Masked Autoencoders are Scalable Vision Learners (He et al., 2022)](https://arxiv.org/abs/2111.06377): il preaddestramento MAE
- [timm documentation](https://huggingface.co/docs/timm): il riferimento per ogni vision transformer che userai in produzione
