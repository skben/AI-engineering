# Video Understanding — Temporal Modeling

> Un video è una sequenza di immagini più la fisica che le collega. Ogni modello video tratta il tempo come un asse in più (convoluzione 3D), come una sequenza su cui applicare l'attenzione (transformer) oppure come una feature da estrarre una volta e aggregare (2D+pool).

**Type:** Learn + Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 03 (CNNs), Phase 4 Lesson 04 (Image Classification)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Distinguere i tre principali approcci di modellazione video (2D+pool, convoluzione 3D, transformer spazio-temporale) e prevedere i loro compromessi di costo e accuratezza
- Implementare in PyTorch il campionamento dei frame, il temporal pooling e un classificatore baseline 2D+pool
- Spiegare perché i kernel 3D «inflated» di I3D si trasferiscono bene dai pesi ImageNet e che cosa fa di diverso una convoluzione fattorizzata (2+1)D
- Leggere i dataset e le metriche standard per il riconoscimento di azioni: Kinetics-400/600, UCF101, Something-Something V2; accuratezza top-1 a livello di clip e di video

## Il problema

Un video di 30 secondi a 30 fps sono 900 immagini. In modo ingenuo, la classificazione di video è classificazione di immagini eseguita 900 volte seguita da una qualche forma di aggregazione. Funziona quando l'azione è visibile in quasi ogni frame (sport, cucina, video di esercizi) e fallisce malamente quando l'azione è definita dal movimento stesso: «spingere qualcosa da sinistra a destra» sembra due oggetti fermi in ogni singolo frame.

La domanda centrale per ogni architettura video è: quando viene modellata la struttura temporale, e come? La risposta guida tutto il resto: costo di calcolo, strategia di preaddestramento, possibilità di riusare i pesi ImageNet, dataset su cui si addestra il modello.

Questa lezione è volutamente più breve di quelle sulle immagini statiche. Il meccanismo di base sulle immagini c'è già e la comprensione video riguarda soprattutto la storia temporale: campionare, modellare e aggregare.

## Il concetto

### Le tre famiglie architetturali

```mermaid
flowchart LR
    V["Video clip<br/>(T frames)"] --> A1["2D + pool<br/>run 2D CNN per frame,<br/>average over time"]
    V --> A2["3D conv<br/>convolve over<br/>T x H x W"]
    V --> A3["Spatio-temporal<br/>transformer<br/>attention over<br/>(t, h, w) tokens"]

    A1 --> C["Logits"]
    A2 --> C
    A3 --> C

    style A1 fill:#dbeafe,stroke:#2563eb
    style A2 fill:#fef3c7,stroke:#d97706
    style A3 fill:#dcfce7,stroke:#16a34a
```

### 2D + pool

Prendi una CNN 2D (ResNet, EfficientNet, ViT). Eseguila in modo indipendente su ogni frame campionato. Fai la media (o il max-pool, o l'attention-pool) degli embedding per frame. Passa il vettore aggregato a un classificatore.

Pro:
- Il preaddestramento su ImageNet si trasferisce direttamente.
- La più semplice da implementare.
- Economica: T frame * costo di inferenza di una singola immagine.

Contro:
- Non può modellare il movimento. Azione = aggregato di aspetti.
- Il temporal pooling è invariante all'ordine; «aprire la porta» e «chiudere la porta» sembrano uguali.

Quando usarla: task basati sull'aspetto, transfer learning su piccoli dataset video, baseline iniziali.

### Convoluzioni 3D

Sostituisci i kernel 2D (H, W) con kernel 3D (T, H, W). La rete convolve sia nello spazio sia nel tempo. Prima famiglia: C3D, I3D, SlowFast.

Il trucco di I3D: prendi un modello 2D preaddestrato su ImageNet e «gonfia» (inflate) ogni kernel 2D copiandolo lungo un nuovo asse temporale. Una convoluzione 2D 3x3 diventa una convoluzione 3D 3x3x3. Così il modello 3D parte da pesi preaddestrati solidi invece di addestrarsi da zero.

Pro:
- Modella direttamente il movimento.
- L'inflation di I3D offre transfer learning gratis.

Contro:
- Circa 3 volte i FLOP della rete 2D eseguita frame per frame, perché ogni kernel 3x3 diventa 3x3x3.
- I kernel temporali sono piccoli; il movimento a lungo raggio richiede una piramide o un approccio a doppio flusso.

Quando usarle: riconoscimento di azioni in cui il movimento è il segnale (Something-Something V2, Kinetics con classi ricche di movimento).

### Transformer spazio-temporali

Tokenizza il video in una griglia di patch spazio-temporali e applica l'attenzione su tutte. TimeSformer, ViViT, Video Swin, VideoMAE.

Pattern di attenzione che contano:
- **Joint**: un'unica grande attenzione su (t, h, w). Quadratica in `T*H*W`; costosa.
- **Divided**: due attenzioni per blocco, una sul tempo e una sullo spazio. Scalabilità quasi lineare.
- **Factorised**: l'attenzione sul tempo si alterna a quella sullo spazio tra un blocco e l'altro.

Pro:
- Accuratezza allo stato dell'arte su ogni benchmark importante.
- Si trasferisce dai transformer per immagini (ViT) tramite patch inflation.
- Supporta video a contesto lungo con attenzione sparsa.

Contro:
- Richiedono molto calcolo.
- Richiedono una scelta accurata del pattern di attenzione, altrimenti il runtime esplode.

Quando usarli: grandi dataset, comprensione video ad alta fedeltà, task multimodali video+testo.

### Campionamento dei frame

Una clip di 10 secondi a 30 fps sono 300 frame; darli tutti e 300 a un modello è uno spreco. Strategie standard:

- **Uniform sampling**: scegli T frame distribuiti in modo uniforme lungo la clip. Default per 2D+pool.
- **Dense sampling**: una finestra contigua casuale di T frame. Comune per le convoluzioni 3D perché il movimento richiede frame vicini.
- **Multi-clip**: campiona più finestre di T frame dallo stesso video, classifica ciascuna e fai la media delle predizioni in fase di test.

T di solito vale 8, 16, 32 o 64. T più alto = più segnale temporale a costo di più calcolo.

### Valutazione

Due livelli:
- **Accuratezza a livello di clip**: il modello vede una clip di T frame e riporta il top-k.
- **Accuratezza a livello di video**: media delle predizioni a livello di clip su più clip per video; più alta e più stabile.

Riportale sempre entrambe. Un modello che ottiene 78% clip / 82% video si affida molto alla media in fase di test; uno che ottiene 80% / 81% è più robusto per singola clip.

### Dataset che incontrerai

- **Kinetics-400 / 600 / 700**: il dataset di azioni generico. 400k clip; URL di YouTube (molti ora morti).
- **Something-Something V2**: azioni definite dal movimento («spostare X da sinistra a destra»). Non risolvibile con 2D+pool.
- **UCF-101**, **HMDB-51**: più vecchi e più piccoli, ancora riportati.
- **AVA**: *localizzazione* di azioni nello spazio e nel tempo; più difficile della classificazione.

```figure
v4-video-temporal
```

## Costruiscilo

### Passo 1: Campionatore di frame

Campionatori uniforme e denso che lavorano su una lista di frame (o su un tensore video).

```python
import numpy as np

def sample_uniform(num_frames_total, T):
    if num_frames_total <= T:
        return list(range(num_frames_total)) + [num_frames_total - 1] * (T - num_frames_total)
    step = num_frames_total / T
    return [int(i * step) for i in range(T)]


def sample_dense(num_frames_total, T, rng=None):
    rng = rng or np.random.default_rng()
    if num_frames_total <= T:
        return list(range(num_frames_total)) + [num_frames_total - 1] * (T - num_frames_total)
    start = int(rng.integers(0, num_frames_total - T + 1))
    return list(range(start, start + T))
```

Entrambi restituiscono `T` indici che usi per fare lo slicing del tensore video.

### Passo 2: Una baseline 2D+pool

Esegui una ResNet-18 2D su ogni frame, fai l'average-pool delle feature e classifica.

```python
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class FramePool(nn.Module):
    def __init__(self, num_classes=400, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        self.features = nn.Sequential(*(list(backbone.children())[:-1]))  # global avg pool kept
        self.head = nn.Linear(512, num_classes)

    def forward(self, x):
        # x: (N, T, 3, H, W)
        N, T = x.shape[:2]
        x = x.view(N * T, *x.shape[2:])
        feats = self.features(x).view(N, T, -1)
        pooled = feats.mean(dim=1)
        return self.head(pooled)

model = FramePool(num_classes=10)
x = torch.randn(2, 8, 3, 224, 224)
print(f"output: {model(x).shape}")
print(f"params: {sum(p.numel() for p in model.parameters()):,}")
```

Undici milioni di parametri, preaddestrata su ImageNet, esegue per frame, fa la media e classifica. Questa baseline spesso sta entro 5-10 punti dai veri modelli 3D nei task basati sull'aspetto, e a volte li batte, perché riusa un backbone ImageNet più forte.

### Passo 3: Una convoluzione 3D inflated in stile I3D

Trasforma una singola convoluzione 2D in una 3D ripetendo i pesi lungo un nuovo asse temporale.

```python
def inflate_2d_to_3d(conv2d, time_kernel=3):
    out_c, in_c, kh, kw = conv2d.weight.shape
    weight_3d = conv2d.weight.data.unsqueeze(2)  # (out, in, 1, kh, kw)
    weight_3d = weight_3d.repeat(1, 1, time_kernel, 1, 1) / time_kernel
    conv3d = nn.Conv3d(in_c, out_c, kernel_size=(time_kernel, kh, kw),
                        padding=(time_kernel // 2, conv2d.padding[0], conv2d.padding[1]),
                        stride=(1, conv2d.stride[0], conv2d.stride[1]),
                        bias=False)
    conv3d.weight.data = weight_3d
    return conv3d

conv2d = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False)
conv3d = inflate_2d_to_3d(conv2d, time_kernel=3)
print(f"2D weight shape:  {tuple(conv2d.weight.shape)}")
print(f"3D weight shape:  {tuple(conv3d.weight.shape)}")
x = torch.randn(1, 3, 8, 56, 56)
print(f"3D output shape:  {tuple(conv3d(x).shape)}")
```

La divisione per `time_kernel` mantiene all'incirca costanti le magnitudini delle attivazioni, importante per non rompere le statistiche di batch-norm al primo passaggio.

### Passo 4: Convoluzione fattorizzata (2+1)D

Dividi una convoluzione 3D in una 2D (spaziale) e una 1D (temporale). Stesso receptive field, meno parametri, accuratezza migliore su alcuni benchmark.

```python
class Conv2Plus1D(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3):
        super().__init__()
        mid_c = (in_c * out_c * kernel_size * kernel_size * kernel_size) \
                // (in_c * kernel_size * kernel_size + out_c * kernel_size)
        self.spatial = nn.Conv3d(in_c, mid_c, kernel_size=(1, kernel_size, kernel_size),
                                 padding=(0, kernel_size // 2, kernel_size // 2), bias=False)
        self.bn = nn.BatchNorm3d(mid_c)
        self.act = nn.ReLU(inplace=True)
        self.temporal = nn.Conv3d(mid_c, out_c, kernel_size=(kernel_size, 1, 1),
                                  padding=(kernel_size // 2, 0, 0), bias=False)

    def forward(self, x):
        return self.temporal(self.act(self.bn(self.spatial(x))))

c = Conv2Plus1D(3, 64)
x = torch.randn(1, 3, 8, 56, 56)
print(f"(2+1)D output: {tuple(c(x).shape)}")
```

Una rete R(2+1)D completa è una ResNet-18 con ogni convoluzione 3x3 sostituita da `Conv2Plus1D`.

## Usalo

Due librerie coprono il lavoro di produzione sui video:

- `torchvision.models.video`: R(2+1)D, MViT, Swin3D con pesi Kinetics preaddestrati. Stessa API dei modelli per immagini.
- `pytorchvideo` (Meta): model zoo, data loader per Kinetics / SSv2 / AVA, trasformazioni standard.

Per i modelli video visione-linguaggio (video captioning, video QA), usa `transformers` (`VideoMAE`, `VideoLLaMA`, `InternVideo`).

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-video-architecture-picker.md`: un prompt che sceglie tra 2D+pool / I3D / (2+1)D / transformer in base a aspetto-vs-movimento, dimensione del dataset e budget di calcolo.
- `outputs/skill-frame-sampler-auditor.md`: una skill che ispeziona il campionatore di una pipeline video e segnala i bug comuni: errore di indice off-by-one, campionamento non uniforme quando `num_frames < T`, assenza di crop che preservi il rapporto d'aspetto, ecc.

## Esercizi

1. **(Facile)** Calcola i FLOP (approssimati) di FramePool con T=8 rispetto a una ResNet 3D in stile I3D con T=8. Giustifica perché 2D+pool costa 3-5 volte meno.
2. **(Medio)** Genera un dataset video sintetico: palline casuali che si muovono in direzioni casuali, etichettate secondo la direzione del movimento («sinistra-destra», «destra-sinistra», «diagonale-su»). Addestra FramePool su di esso. Mostra che raggiunge un'accuratezza vicina al caso, dimostrando che il solo aspetto non basta per i task di movimento.
3. **(Difficile)** Costruisci una R(2+1)D-18 sostituendo ogni Conv2d di una ResNet-18 con `Conv2Plus1D`. Gonfia (inflate) i pesi della prima convoluzione da una ResNet-18 preaddestrata su ImageNet. Addestrala sul dataset di movimento dell'esercizio 2 e batti FramePool.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| 2D + pool | "Classificatore per frame" | Esegui una CNN 2D su ogni frame campionato, fai l'average-pool delle feature nel tempo, classifica |
| Convoluzione 3D | "Kernel spazio-temporale" | Kernel che convolve su (T, H, W); può modellare il movimento in modo nativo |
| Inflation | "Solleva i pesi 2D in 3D" | Inizializzare i pesi di una convoluzione 3D ripetendo quelli di una 2D lungo il nuovo asse temporale, poi dividere per kernel_T per preservare la scala delle attivazioni |
| (2+1)D | "Convoluzione fattorizzata" | Dividere la 3D in 2D spaziale + 1D temporale; meno parametri, una non-linearità in più nel mezzo |
| Divided attention | "Prima il tempo, poi lo spazio" | Blocco transformer con due attenzioni per layer: una sui token dello stesso frame, una sui token nella stessa posizione |
| Clip | "Finestra di T frame" | Una sottosequenza campionata di T frame; l'unità che un modello video consuma |
| Accuratezza clip vs video | "Due impostazioni di valutazione" | Clip = un campione per video, video = media su più clip campionate |
| Kinetics | "L'ImageNet dei video" | 400-700 classi di azioni, 300k+ clip di YouTube, il corpus standard di preaddestramento video |

## Letture consigliate

- [I3D: Quo Vadis, Action Recognition (Carreira & Zisserman, 2017)](https://arxiv.org/abs/1705.07750): introduce l'inflation e il dataset Kinetics
- [R(2+1)D: A Closer Look at Spatiotemporal Convolutions (Tran et al., 2018)](https://arxiv.org/abs/1711.11248): convoluzione fattorizzata, ancora una baseline solida
- [TimeSformer: Is Space-Time Attention All You Need? (Bertasius et al., 2021)](https://arxiv.org/abs/2102.05095): il primo video transformer solido
- [VideoMAE (Tong et al., 2022)](https://arxiv.org/abs/2203.12602): preaddestramento con masked autoencoder per video; l'attuale ricetta di preaddestramento dominante
