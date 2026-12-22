# Image Generation — GANs

> Una GAN è composta da due reti neurali in un gioco a regole fisse. Una disegna, l'altra critica. Migliorano insieme finché i disegni ingannano il critico.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 03 (CNNs), Phase 3 Lesson 06 (Optimizers), Phase 3 Lesson 07 (Regularization)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Spiegare il gioco minimax tra generatore e discriminatore e perché l'equilibrio corrisponde a $p_{\text{model}} = p_{\text{data}}$
- Implementare una DCGAN in PyTorch e farle generare immagini sintetiche 32x32 coerenti in meno di 60 righe
- Stabilizzare l'addestramento di una GAN con i tre trucchi standard: loss non-saturating, spectral norm, TTUR (two-timescale update rule)
- Leggere le curve di addestramento che distinguono una convergenza sana da mode collapse, oscillazione e discriminatore che vince completamente

## Il problema

La classificazione insegna a una rete a mappare immagini su etichette. La generazione inverte il problema: campiona nuove immagini che sembrino provenire dalla stessa distribuzione. Non c'è un output «corretto» con cui confrontarsi; c'è solo una distribuzione da imitare.

Le funzioni di loss standard (MSE, cross-entropy) non riescono a misurare «questo campione viene dalla distribuzione reale?». Minimizzare l'errore per pixel produce medie sfocate, non campioni realistici. La svolta è stata imparare la loss: addestrare una seconda rete con il compito di distinguere il reale dal falso e usare il suo giudizio per spingere il generatore.

Le GAN (Goodfellow et al., 2014) hanno definito quel framework. Nel 2018 StyleGAN produceva volti 1024x1024 indistinguibili da fotografie. Da allora i modelli di diffusione hanno preso il trono per qualità e controllabilità, ma ogni trucco che rende pratica la diffusione (scelte di normalizzazione, spazi latenti, loss sulle feature) è stato capito per la prima volta sulle GAN.

## Il concetto

### Le due reti

```mermaid
flowchart LR
    Z["z ~ N(0, I)<br/>noise"] --> G["Generator<br/>transposed convs"]
    G --> FAKE["Fake image"]
    REAL["Real image"] --> D["Discriminator<br/>conv classifier"]
    FAKE --> D
    D --> OUT["P(real)"]

    style G fill:#dbeafe,stroke:#2563eb
    style D fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

Il **generatore** G prende un vettore di rumore `z` e produce un'immagine. Il **discriminatore** D prende un'immagine e produce un singolo scalare: la probabilità che l'immagine sia reale.

### Il gioco

G vuole che D sbagli. D vuole avere ragione. In modo formale:

```math
\min_G \max_D \; \mathbb{E}_x[\log D(x)] + \mathbb{E}_z[\log(1 - D(G(z)))]
```

Leggi da destra a sinistra: D massimizza l'accuratezza sulle immagini reali (`log D(real)`) e false (`log (1 - D(fake))`). G minimizza l'accuratezza di D sui falsi: vuole che `D(G(z))` sia alto.

Goodfellow ha dimostrato che questo minimax ha un equilibrio globale in cui `p_G = p_data`, D produce 0.5 ovunque e la divergenza di Jensen-Shannon tra la distribuzione generata e quella reale è zero. La parte difficile è arrivarci.

### Loss non-saturating

La forma qui sopra è numericamente instabile. All'inizio dell'addestramento `D(G(z))` è vicino a zero per ogni falso, quindi `log(1 - D(G(z)))` ha gradienti che svaniscono rispetto a G. La soluzione: capovolgere la loss di G.

```math
\begin{aligned}
L_D &= -\mathbb{E}_x[\log D(x)] - \mathbb{E}_z[\log(1 - D(G(z)))] \\
L_G &= -\mathbb{E}_z[\log D(G(z))] \qquad \text{(non-saturating)}
\end{aligned}
```

Ora, quando `D(G(z))` è vicino a zero, la loss di G è grande e il suo gradiente è informativo. Ogni GAN moderna si addestra con questa variante.

### Le regole architetturali della DCGAN

Radford, Metz, Chintala (2015) hanno condensato anni di esperimenti falliti in cinque regole che rendono stabile l'addestramento delle GAN:

1. Sostituisci il pooling con convoluzioni strided (in entrambe le reti).
2. Usa la batch norm sia nel generatore sia nel discriminatore, tranne all'output di G e all'input di D.
3. Rimuovi i layer fully connected nelle architetture più profonde.
4. G usa ReLU in tutti i layer tranne l'output (tanh all'output, in [-1, 1]).
5. D usa LeakyReLU (negative_slope=0.2) in tutti i layer.

Ogni GAN moderna basata su convoluzioni (StyleGAN, BigGAN, GigaGAN) parte ancora da queste regole e sostituisce i pezzi uno alla volta.

### Modalità di fallimento e le loro firme

```mermaid
flowchart LR
    M1["Mode collapse<br/>G produces a narrow<br/>set of outputs"] --> S1["D loss low,<br/>G loss oscillating,<br/>sample variety drops"]
    M2["Vanishing gradients<br/>D wins completely"] --> S2["D accuracy ~100%,<br/>G loss huge and static"]
    M3["Oscillation<br/>G and D keep trading<br/>wins forever"] --> S3["Both losses swing<br/>wildly with no downward trend"]

    style M1 fill:#fecaca,stroke:#dc2626
    style M2 fill:#fecaca,stroke:#dc2626
    style M3 fill:#fecaca,stroke:#dc2626
```

- **Mode collapse**: G trova un'immagine che inganna D e produce solo quella. Soluzione: aggiungere minibatch discrimination, spectral norm o condizionamento sulle etichette.
- **Il discriminatore vince**: D diventa troppo forte troppo in fretta e i gradienti di G svaniscono. Soluzione: un D più piccolo, un learning rate più basso per D, oppure label smoothing sulle etichette reali.
- **Oscillazione**: le due reti si scambiano le vittorie senza mai avvicinarsi all'equilibrio. Soluzione: TTUR (D impara più in fretta di G di un fattore 2-4), oppure passare alla loss di Wasserstein.

### Valutazione

Le GAN non hanno un ground truth, quindi come fai a sapere che funzionano?

- **Ispezione dei campioni**: guarda 64 campioni alla fine di ogni epoch. Non negoziabile.
- **FID (Fréchet Inception Distance)**: distanza tra le distribuzioni delle feature di Inception-v3 sull'insieme reale e su quello generato. Più basso è meglio. Standard della comunità.
- **Inception Score**: più vecchio e più fragile; preferisci FID.
- **Precision/Recall per i modelli generativi**: misura qualità (precision) e copertura (recall) separatamente. Più informativo del solo FID.

Per una piccola esecuzione su dati sintetici basta l'ispezione dei campioni.

```figure
cv-gan-image
```

## Costruiscilo

### Passo 1: Generatore

Un piccolo generatore DCGAN che prende rumore a 64 dimensioni e produce un'immagine 32x32.

```python
import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, z_dim=64, img_channels=3, feat=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, feat * 4, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(feat * 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat * 4, feat * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat * 2, feat, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat, img_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z.view(z.size(0), -1, 1, 1))
```

Quattro convoluzioni trasposte, ciascuna con `kernel_size=4, stride=2, padding=1`, così raddoppiano in modo pulito la dimensione spaziale. Le attivazioni di output sono in [-1, 1] grazie a tanh.

### Passo 2: Discriminatore

Specchio del generatore. LeakyReLU, convoluzioni strided, termina con un logit scalare.

```python
class Discriminator(nn.Module):
    def __init__(self, img_channels=3, feat=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(img_channels, feat, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat, feat * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat * 2, feat * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat * 4, 1, kernel_size=4, stride=1, padding=0),
        )

    def forward(self, x):
        return self.net(x).view(-1)
```

L'ultima convoluzione riduce una feature map `4x4` a `1x1`. L'output è un singolo scalare per immagine; applica la sigmoid solo durante il calcolo della loss.

### Passo 3: Passo di addestramento

Alterna: aggiorna D una volta, poi G una volta, a ogni batch.

```python
import torch.nn.functional as F

def train_step(G, D, real, z, opt_g, opt_d, device):
    real = real.to(device)
    bs = real.size(0)

    # D step
    opt_d.zero_grad()
    d_real = D(real)
    d_fake = D(G(z).detach())
    loss_d = (F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real))
              + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))
    loss_d.backward()
    opt_d.step()

    # G step
    opt_g.zero_grad()
    d_fake = D(G(z))
    loss_g = F.binary_cross_entropy_with_logits(d_fake, torch.ones_like(d_fake))
    loss_g.backward()
    opt_g.step()

    return loss_d.item(), loss_g.item()
```

`G(z).detach()` nel passo di D è fondamentale: non vogliamo che i gradienti fluiscano in G durante il suo aggiornamento. Dimenticarlo è il classico bug da principianti.

### Passo 4: Ciclo di addestramento completo su forme sintetiche

```python
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

def synthetic_images(num=2000, size=32, seed=0):
    rng = np.random.default_rng(seed)
    imgs = np.zeros((num, 3, size, size), dtype=np.float32) - 1.0
    for i in range(num):
        r = rng.uniform(6, 12)
        cx, cy = rng.uniform(r, size - r, size=2)
        yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
        color = rng.uniform(-0.5, 1.0, size=3)
        for c in range(3):
            imgs[i, c][mask] = color[c]
    return torch.from_numpy(imgs)

device = "cuda" if torch.cuda.is_available() else "cpu"
data = synthetic_images()
loader = DataLoader(TensorDataset(data), batch_size=64, shuffle=True)

G = Generator(z_dim=64, img_channels=3, feat=32).to(device)
D = Discriminator(img_channels=3, feat=32).to(device)
opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

for epoch in range(10):
    for (batch,) in loader:
        z = torch.randn(batch.size(0), 64, device=device)
        ld, lg = train_step(G, D, batch, z, opt_g, opt_d, device)
    print(f"epoch {epoch}  D {ld:.3f}  G {lg:.3f}")
```

`Adam(lr=2e-4, betas=(0.5, 0.999))` è il default della DCGAN: un beta1 basso evita che il termine di momentum stabilizzi troppo il gioco avversario.

### Passo 5: Campionamento

```python
@torch.no_grad()
def sample(G, n=16, z_dim=64, device="cpu"):
    G.eval()
    z = torch.randn(n, z_dim, device=device)
    imgs = G(z)
    imgs = (imgs + 1) / 2
    return imgs.clamp(0, 1)
```

Passa sempre in modalità eval prima di campionare. Per la DCGAN conta perché si usano le statistiche correnti della batch norm invece di quelle del batch.

### Passo 6: Spectral normalisation

Un sostituto diretto della BN nel discriminatore che garantisce che la rete sia 1-Lipschitz. Risolve la maggior parte dei fallimenti del tipo «D vince troppo».

```python
from torch.nn.utils import spectral_norm

def build_sn_discriminator(img_channels=3, feat=64):
    return nn.Sequential(
        spectral_norm(nn.Conv2d(img_channels, feat, 4, 2, 1)),
        nn.LeakyReLU(0.2, inplace=True),
        spectral_norm(nn.Conv2d(feat, feat * 2, 4, 2, 1)),
        nn.LeakyReLU(0.2, inplace=True),
        spectral_norm(nn.Conv2d(feat * 2, feat * 4, 4, 2, 1)),
        nn.LeakyReLU(0.2, inplace=True),
        spectral_norm(nn.Conv2d(feat * 4, 1, 4, 1, 0)),
    )
```

Sostituisci `Discriminator` con `build_sn_discriminator()` e spesso non ti serve il trucco TTUR. La spectral norm è il singolo miglioramento di robustezza più facile da applicare.

## Usalo

Per una generazione seria, usa pesi preaddestrati o passa alla diffusione. Due librerie standard:

- `torch_fidelity` calcola FID / IS sul tuo generatore senza che tu debba scrivere codice di valutazione.
- `pytorch-gan-zoo` (legacy) e `StudioGAN` includono implementazioni testate di DCGAN, WGAN-GP, SN-GAN, StyleGAN e BigGAN.

Nel 2026 le GAN sono ancora la scelta migliore per: generazione di immagini in tempo reale (latenza <10 ms), style transfer, traduzione immagine-immagine con controllo preciso (Pix2Pix, CycleGAN). La diffusione vince su fotorealismo e condizionamento sul testo.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-gan-training-triage.md`: un prompt che legge la descrizione di una curva di addestramento e individua la modalità di fallimento (mode collapse, D vince, oscillazione) più l'unica correzione consigliata.
- `outputs/skill-dcgan-scaffold.md`: una skill che scrive uno scaffold DCGAN a partire da `z_dim`, `image_size` di destinazione e `num_channels`, compresi ciclo di addestramento e salvataggio dei campioni.

## Esercizi

1. **(Facile)** Addestra la DCGAN qui sopra sul dataset sintetico di cerchi e salva una griglia di 16 campioni alla fine di ogni epoch. Da quale epoch i cerchi generati diventano chiaramente circolari?
2. **(Medio)** Sostituisci la batch norm del discriminatore con la spectral norm. Addestra le due versioni affiancate. Quale converge più in fretta? Quale ha varianza più bassa su tre seed?
3. **(Difficile)** Implementa una DCGAN condizionale: passa l'etichetta di classe sia a G sia a D (concatena il one-hot al rumore in G, concatena un canale di embedding di classe in D). Addestrala sul dataset sintetico «cerchi vs quadrati» della lezione 7 e mostra che il condizionamento sulla classe funziona campionando con etichette specifiche.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Generator (G) | "La rete che disegna" | Mappa il rumore in immagini; addestrata a ingannare il discriminatore |
| Discriminator (D) | "Il critico" | Classificatore binario; addestrato a distinguere le immagini reali da quelle generate |
| Minimax | "Il gioco" | min su G, max su D di una loss avversaria; l'equilibrio è $p_G = p_{\text{data}}$ |
| Loss non-saturating | "La versione numericamente sana" | La loss di G è $-\log(D(G(z)))$ invece di $\log(1 - D(G(z)))$, per evitare gradienti che svaniscono all'inizio dell'addestramento |
| Mode collapse | "Il generatore fa una cosa sola" | G produce solo un piccolo sottoinsieme della distribuzione dei dati; si corregge con SN, minibatch discrimination o un batch più grande |
| TTUR | "Due learning rate" | D impara più in fretta di G, tipicamente di un fattore 2-4; stabilizza l'addestramento |
| Spectral norm | "Layer 1-Lipschitz" | Una normalizzazione dei pesi che limita la costante di Lipschitz di ogni layer; impedisce a D di diventare arbitrariamente ripido |
| FID | "Fréchet Inception Distance" | Distanza tra le distribuzioni delle feature di Inception-v3 sull'insieme reale e su quello generato; la metrica di valutazione standard |

## Letture consigliate

- [Generative Adversarial Networks (Goodfellow et al., 2014)](https://arxiv.org/abs/1406.2661): il paper da cui tutto è partito
- [DCGAN (Radford, Metz, Chintala, 2015)](https://arxiv.org/abs/1511.06434): le regole architetturali che hanno reso addestrabili le GAN
- [Spectral Normalization for GANs (Miyato et al., 2018)](https://arxiv.org/abs/1802.05957): il singolo trucco di stabilizzazione più utile
- [StyleGAN3 (Karras et al., 2021)](https://arxiv.org/abs/2106.12423): la GAN allo stato dell'arte; si legge come un greatest hits di ogni trucco dell'ultimo decennio
