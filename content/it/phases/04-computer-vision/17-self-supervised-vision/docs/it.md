# Visione auto-supervisionata — SimCLR, DINO, MAE

> Le etichette sono il collo di bottiglia della visione supervisionata. Il preaddestramento auto-supervisionato le elimina: impari le feature visive da 100M di immagini non etichettate, poi fai fine-tuning su 10k immagini etichettate.

**Type:** Learn + Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 04 (Image Classification), Phase 4 Lesson 14 (ViT)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Ripercorrere le tre principali famiglie auto-supervisionate — contrastiva (SimCLR), teacher-student (DINO), ricostruzione mascherata (MAE) — e indicare cosa ottimizza ciascuna
- Implementare da zero una loss InfoNCE e spiegare perché un batch di 512 funziona mentre un batch di 32 fallisce
- Spiegare perché il rapporto di mascheramento del 75% di MAE non è arbitrario e in cosa differisce dal 15% di BERT per il testo
- Usare i checkpoint ImageNet di DINOv2 o MAE per il linear probing e il retrieval zero-shot

## Il problema

ImageNet supervisionato ha 1.3M di immagini etichettate, la cui annotazione è costata circa 10M di dollari. I dataset medici e industriali sono più piccoli e ancora più costosi da etichettare. Ogni team di visione si chiede: possiamo preaddestrare su dati non etichettati ed economici — frame di YouTube, crawl del web, riprese di webcam, scansioni satellitari — e poi fare fine-tuning su un piccolo insieme etichettato?

L'apprendimento auto-supervisionato è la risposta. Un ViT auto-supervisionato moderno addestrato su LAION o JFT raggiunge o supera l'accuratezza di ImageNet supervisionato dopo il fine-tuning. Inoltre si trasferisce meglio ai task a valle (rilevamento, segmentazione, profondità) rispetto al preaddestramento supervisionato. DINOv2 (Meta, 2023) e MAE (Meta, 2022) sono oggi le scelte predefinite in produzione per feature visive trasferibili.

Il cambio concettuale è che il pretext task — ciò che il modello viene addestrato a fare — non deve per forza coincidere con il task a valle. Conta che costringa il modello a imparare feature utili. Predire il colore di immagini in scala di grigi, ruotare le immagini e chiedere al modello di classificare la rotazione, mascherare patch e ricostruirle: hanno funzionato tutti. I tre approcci che scalano sono l'apprendimento contrastivo, la distillazione teacher-student e la ricostruzione mascherata.

## Il concetto

### Tre famiglie

```mermaid
flowchart LR
    A["Contrastive<br/>SimCLR, MoCo, CLIP"] --> AT["positive pairs<br/>(same image, 2 augs)<br/>pulled together,<br/>negatives pushed apart"]
    B["Teacher-student<br/>DINO, BYOL, iBOT"] --> BT["student predicts<br/>teacher's output;<br/>teacher is EMA of student"]
    C["Masked reconstruction<br/>MAE, BEiT, SimMIM"] --> CT["mask 75% of patches;<br/>reconstruct pixel or<br/>token targets"]

    style A fill:#dbeafe,stroke:#2563eb
    style B fill:#fef3c7,stroke:#d97706
    style C fill:#dcfce7,stroke:#16a34a
```

### Apprendimento contrastivo (SimCLR)

Prendi un'immagine, applica due augmentation casuali e ottieni due viste. Passale entrambe nello stesso encoder più una projection head. Minimizza una loss che dice "questi due embedding devono essere vicini" e "questo embedding deve essere lontano dagli embedding di ogni altra immagine nel batch."

```
Loss for positive pair (z_i, z_j) among 2N views per batch:

   L_ij = -log( exp(sim(z_i, z_j) / tau) / sum_k in batch \ {i} exp(sim(z_i, z_k) / tau) )

sim = cosine similarity
tau = temperature (0.1 standard)
```

Questa è la loss InfoNCE. Richiede molti negativi per ogni positivo, quindi la dimensione del batch conta: SimCLR ha bisogno di 512-8192. MoCo ha introdotto una coda con momentum dei batch passati per svincolare il numero di negativi dalla dimensione del batch.

### Teacher-student (DINO)

Due reti con la stessa architettura: student e teacher. Il teacher è una media mobile esponenziale (EMA) dei pesi dello student. Entrambi vedono viste aumentate dell'immagine. L'output dello student viene addestrato a coincidere con quello del teacher, senza negativi espliciti.

```
loss = CE( student_output(view_1),  teacher_output(view_2) )
     + CE( student_output(view_2),  teacher_output(view_1) )

teacher_weights = m * teacher_weights + (1 - m) * student_weights   (m ≈ 0.996)
```

Perché non collassa su "predici una costante": l'output del teacher viene centrato (si sottrae la media per dimensione) e reso più netto (sharpening: si divide per una temperatura piccola). Il centraggio impedisce a una dimensione di dominare; lo sharpening impedisce che l'output collassi su una distribuzione uniforme.

DINO è ciò che DINOv2 porta in scala, su 142M di immagini curate. Le feature risultanti sono l'attuale SOTA per il retrieval visivo zero-shot e la predizione densa.

### Ricostruzione mascherata (MAE)

Maschera il 75% delle patch dell'input di un ViT. Passa nell'encoder solo il 25% visibile. Un piccolo decoder riceve l'output dell'encoder più dei mask token nelle posizioni mascherate, e viene addestrato a ricostruire i pixel delle patch mascherate.

```
Encoder:  visible 25% of patches -> features
Decoder:  features + mask tokens at masked positions -> reconstructed pixels
Loss:     MSE between reconstructed and original pixels on masked patches only
```

Le scelte di progetto chiave che fanno funzionare MAE:

- **Rapporto di mascheramento del 75%** — alto. Costringe l'encoder a imparare feature semantiche; ricostruire il 25% sarebbe quasi banale (i pixel vicini sono così correlati che una CNN ci riuscirebbe senza fatica).
- **Encoder/decoder asimmetrici** — il grande encoder ViT vede solo le patch visibili; un piccolo decoder (8 layer, 512 dimensioni) si occupa della ricostruzione. Preaddestramento 3x più veloce rispetto a un BEiT ingenuo.
- **Target di ricostruzione nello spazio dei pixel** — più semplice del target tokenizzato di BEiT e funziona meglio sui ViT.

Dopo il preaddestramento, scarta il decoder. L'encoder è l'estrattore di feature.

### Perché 75% e non 15%

BERT maschera il 15% dei token. MAE maschera il 75%. La differenza sta nella densità di informazione.

- Il linguaggio naturale ha un'entropia per token alta. Predire il 15% dei token resta difficile perché ogni posizione mascherata ha molti completamenti plausibili.
- Le patch di immagine hanno un'entropia bassa: un intorno non mascherato spesso determina quasi esattamente i pixel della patch mascherata. Perché la predizione richieda comprensione semantica, devi mascherare in modo aggressivo.

Il 75% è abbastanza alto da impedire che una semplice estrapolazione spaziale risolva il task; l'encoder deve rappresentare il contenuto dell'immagine.

### Valutazione con linear probe

Dopo il preaddestramento auto-supervisionato, la valutazione standard è un **linear probe**: congeli l'encoder e addestri sopra un singolo classificatore lineare sulle etichette di ImageNet. Si riporta l'accuratezza top-1.

- SimCLR ResNet-50: ~71% (2020)
- DINO ViT-S/16: ~77% (2021)
- MAE ViT-L/16: ~76% (2022)
- DINOv2 ViT-g/14: ~86% (2023)

Il linear probe è una misura pura della qualità delle feature; il fine-tuning in genere aggiunge 2-5 punti, ma mescola anche l'effetto del riaddestramento della head.

```figure
data-augmentation
```

## Costruiscilo

### Passo 1: pipeline di augmentation a due viste

```python
import torch
import torchvision.transforms as T

two_view_train = lambda: T.Compose([
    T.RandomResizedCrop(96, scale=(0.2, 1.0)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.4, 0.4, 0.4, 0.1),
    T.RandomGrayscale(p=0.2),
    T.ToTensor(),
])


class TwoViewDataset(torch.utils.data.Dataset):
    def __init__(self, base):
        self.base = base
        self.aug = two_view_train()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, _ = self.base[i]
        v1 = self.aug(img)
        v2 = self.aug(img)
        return v1, v2
```

Ogni __getitem__ restituisce due viste aumentate della stessa immagine; le etichette non servono.

### Passo 2: loss InfoNCE

```python
import torch.nn.functional as F

def info_nce(z1, z2, tau=0.1):
    """
    z1, z2: (N, D) L2-normalised embeddings of paired views
    """
    N, D = z1.shape
    z = torch.cat([z1, z2], dim=0)  # (2N, D)
    sim = z @ z.T / tau              # (2N, 2N)

    mask = torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, float("-inf"))

    targets = torch.cat([torch.arange(N, 2 * N), torch.arange(0, N)]).to(z.device)
    return F.cross_entropy(sim, targets)
```

Normalizza in L2 gli embedding prima della chiamata. `tau=0.1` è il default di SimCLR; valori più bassi rendono la loss più netta e richiedono più negativi.

### Passo 3: verifica di coerenza di InfoNCE

```python
z1 = F.normalize(torch.randn(16, 32), dim=-1)
z2 = z1.clone()
loss_same = info_nce(z1, z2, tau=0.1).item()
z2_random = F.normalize(torch.randn(16, 32), dim=-1)
loss_random = info_nce(z1, z2_random, tau=0.1).item()
print(f"InfoNCE with identical pairs:  {loss_same:.3f}")
print(f"InfoNCE with random pairs:     {loss_random:.3f}")
```

Le coppie identiche dovrebbero dare una loss bassa (vicina a 0 con un batch grande e una temperatura bassa). Le coppie casuali dovrebbero dare $\log(2N-1) \approx \log(31) \approx 3.4$ con un batch di 16 coppie.

### Passo 4: mascheramento in stile MAE

```python
def random_mask_indices(num_patches, mask_ratio=0.75, seed=0):
    g = torch.Generator().manual_seed(seed)
    n_keep = int(num_patches * (1 - mask_ratio))
    perm = torch.randperm(num_patches, generator=g)
    visible = perm[:n_keep]
    masked = perm[n_keep:]
    return visible.sort().values, masked.sort().values


num_patches = 196
visible, masked = random_mask_indices(num_patches, mask_ratio=0.75)
print(f"visible: {len(visible)} / {num_patches}")
print(f"masked:  {len(masked)} / {num_patches}")
```

Semplice, veloce e deterministico per un dato seed. Le implementazioni reali di MAE lo fanno a batch e mantengono maschere per campione.

## Usalo

DINOv2 è lo standard di produzione nel 2026:

```python
import torch
from transformers import AutoImageProcessor, AutoModel

processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
model = AutoModel.from_pretrained("facebook/dinov2-base")
model.eval()

# Per-image embeddings for zero-shot retrieval
with torch.no_grad():
    inputs = processor(images=[pil_image], return_tensors="pt")
    outputs = model(**inputs)
    embedding = outputs.last_hidden_state[:, 0]  # CLS token
```

L'embedding a 768 dimensioni risultante è la base delle moderne pipeline di image retrieval, corrispondenza densa e trasferimento zero-shot. Il fine-tuning su un task a valle raramente richiede più di una head lineare.

Per gli embedding immagine-testo l'equivalente è SigLIP o OpenCLIP; per il fine-tuning in stile MAE, il repo `timm` fornisce tutti i checkpoint MAE.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-ssl-pretraining-picker.md` — un prompt che sceglie tra SimCLR / MAE / DINOv2 in base a dimensione del dataset, compute e task a valle.
- `outputs/skill-linear-probe-runner.md` — una skill che scrive la valutazione con linear probe per qualsiasi encoder congelato + dataset etichettato.

## Esercizi

1. **(Facile)** Verifica che la loss InfoNCE scenda quando abbassi la temperatura con embedding ben allineati e salga quando abbassi la temperatura con embedding casuali. Produci un grafico `tau in [0.05, 0.1, 0.2, 0.5]` contro la loss.
2. **(Medio)** Implementa un buffer di centraggio in stile DINO. Mostra che senza il centraggio lo student collassa su un vettore costante in poche epoch.
3. **(Difficile)** Addestra MAE su CIFAR-100 usando come backbone la TinyUNet della Lezione 10. Riporta l'accuratezza del linear probe a 10, 50 e 200 epoch. Mostra che un linear probe preaddestrato con MAE batte un linear probe supervisionato addestrato da zero sullo stesso sottoinsieme di 1,000 immagini.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Self-supervised | "Senza etichette" | Un pretext task che produce rappresentazioni utili da dati non etichettati |
| Pretext task | "Il task finto" | L'obiettivo usato durante l'SSL (ricostruire patch, far coincidere viste); viene scartato dopo il preaddestramento |
| Linear probe | "Encoder congelato + head lineare" | Valutazione SSL standard: si addestra solo un classificatore lineare sopra feature congelate |
| InfoNCE | "Loss contrastiva" | softmax sulle similarità coseno; la coppia positiva è la classe target, tutte le altre sono negativi |
| EMA teacher | "Teacher a media mobile" | Teacher i cui pesi sono una media mobile esponenziale di quelli dello student; usato da BYOL, MoCo, DINO |
| Mask ratio | "% di patch nascoste" | Frazione di patch mascherate in MAE; 75% per la visione, 15% per il testo |
| Representation collapse | "Output costante" | Fallimento dell'SSL in cui l'encoder produce un vettore costante per tutti gli input; si previene con centraggio, sharpening o negativi |
| DINOv2 | "Backbone SSL da produzione" | Il ViT auto-supervisionato di Meta del 2023; le feature d'immagine general-purpose più forti nel 2026 |

## Letture consigliate

- [SimCLR (Chen et al., 2020)](https://arxiv.org/abs/2002.05709) — riferimento per l'apprendimento contrastivo
- [DINO (Caron et al., 2021)](https://arxiv.org/abs/2104.14294) — teacher-student con momentum, centraggio, sharpening
- [MAE (He et al., 2022)](https://arxiv.org/abs/2111.06377) — preaddestramento con masked autoencoder per ViT
- [DINOv2 (Oquab et al., 2023)](https://arxiv.org/abs/2304.07193) — portare in scala i ViT auto-supervisionati fino a feature da produzione
