# Fondamenti delle immagini — pixel, canali, spazi colore

> Un'immagine è un tensor di campioni di luce. Ogni modello di visione che userai parte da questo fatto.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 1 Lesson 12 (Tensor Operations), Phase 3 Lesson 11 (Intro to PyTorch)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Spiegare come una scena continua viene discretizzata in pixel e perché le scelte di campionamento e quantizzazione fissano il limite massimo di ogni modello a valle
- Leggere, affettare e ispezionare immagini come array NumPy e passare con disinvoltura tra i layout HWC e CHW
- Convertire tra RGB, scala di grigi, HSV e YCbCr e motivare l'esistenza di ciascuno spazio colore
- Applicare il preprocessing a livello di pixel (normalizzazione, standardizzazione, ridimensionamento, canali in testa) esattamente come se lo aspettano i modelli di visione PyTorch preaddestrati

## Il problema

Ogni paper che leggerai, ogni set di pesi preaddestrati che scaricherai, ogni API di visione che chiamerai presuppone una codifica specifica dell'input. Passa un'immagine `uint8` dove il modello vuole `float32` e girerà comunque, producendo in silenzio spazzatura. Dai in pasto BGR a una rete addestrata su RGB e l'accuratezza crolla di dieci punti. Passa a un modello un input channels-last quando si aspetta channels-first e il primo layer convoluzionale tratterà l'altezza come un canale di feature. Niente di tutto questo lancia un errore. Rovina solo le tue metriche, e passi una settimana a cercare un bug che sta nel modo in cui hai caricato il file.

Una convoluzione non è complicata, una volta che sai su cosa sta scorrendo. Il difficile è che "un'immagine" significa cose diverse per una fotocamera, un decoder JPEG, PIL, OpenCV, torchvision e un kernel CUDA. Ogni stack ha il proprio ordine degli assi, il proprio intervallo di byte e la propria convenzione sui canali. Un ingegnere di visione che non riesce a tenerli distinti mette in produzione pipeline rotte.

Questa lezione sistema le fondamenta, così il resto della fase può costruirci sopra. Alla fine saprai cos'è un pixel, perché ci sono tre numeri per pixel invece di uno, cosa fa davvero "normalizzare con le statistiche di ImageNet" e come passare tra i due o tre layout che ogni altra lezione di questa fase darà per scontati.

## Il concetto

### L'intera pipeline di preprocessing a colpo d'occhio

Ogni sistema di visione in produzione è la stessa sequenza di trasformazioni reversibili. Sbaglia un passaggio e il modello vede un input diverso da quello su cui è stato addestrato.

```mermaid
flowchart LR
    A["Image file<br/>(JPEG/PNG)"] --> B["Decode<br/>uint8 HWC"]
    B --> C["Convert<br/>colorspace<br/>(RGB/BGR/YCbCr)"]
    C --> D["Resize<br/>shorter side"]
    D --> E["Center crop<br/>model size"]
    E --> F["Divide by 255<br/>float32 [0,1]"]
    F --> G["Subtract mean<br/>Divide by std"]
    G --> H["Transpose<br/>HWC → CHW"]
    H --> I["Batch<br/>CHW → NCHW"]
    I --> J["Model"]

    style A fill:#fef3c7,stroke:#d97706
    style J fill:#ddd6fe,stroke:#7c3aed
    style G fill:#fecaca,stroke:#dc2626
    style H fill:#bfdbfe,stroke:#2563eb
```

I due riquadri rosso e blu sono dove si nasconde l'80% dei guasti silenziosi: standardizzazione mancante e layout sbagliato.

### Un pixel è un campione, non un quadrato

Il sensore di una fotocamera conta i fotoni che cadono su una griglia di minuscoli rilevatori. Ogni rilevatore integra la luce per una frazione di secondo ed emette una tensione proporzionale al numero di fotoni che lo hanno colpito. Il sensore poi discretizza quella tensione in un intero. Un rilevatore diventa un pixel.

```
Continuous scene                 Sensor grid                     Digital image
(infinite detail)                (H x W detectors)               (H x W integers)

    ~~~~~                        +--+--+--+--+--+                 210 198 180 155 120
   ~   ~   ~                     |  |  |  |  |  |                 205 195 178 152 118
  ~ light ~      ---->           +--+--+--+--+--+     ---->       200 190 175 150 115
   ~~~~~                         |  |  |  |  |  |                 195 185 170 148 112
                                 +--+--+--+--+--+                 188 180 165 145 108
```

In questo passaggio si fanno due scelte, e fissano il limite massimo di tutto ciò che sta a valle:

- **Il campionamento spaziale** decide quanti rilevatori ci sono per grado di scena. Troppo pochi, e i bordi diventano seghettati (aliasing). Troppi, e storage e calcolo esplodono.
- **La quantizzazione dell'intensità** decide con quale finezza la tensione viene suddivisa in livelli. 8 bit danno 256 livelli e sono lo standard per la visualizzazione. 10, 12 o 16 bit danno sfumature più morbide e contano per l'imaging medico, l'HDR e le pipeline che lavorano sui dati grezzi del sensore.

Un pixel non è un quadratino colorato con un'area. È una singola misura. Quando ridimensioni o ruoti, stai ricampionando quella griglia di misure.

### Perché tre canali

Un rilevatore conta i fotoni su tutto lo spettro visibile: questa è la scala di grigi. Per ottenere il colore, il sensore copre la griglia con un mosaico di filtri rossi, verdi e blu. Dopo il demosaicing, ogni posizione spaziale ha tre interi: la risposta del rilevatore vicino con filtro rosso, di quello con filtro verde e di quello con filtro blu. Quei tre interi sono la tripletta RGB del pixel.

```
One pixel in memory:

    (R, G, B) = (210, 140, 30)   <- reddish-orange

An H x W RGB image:

    shape (H, W, 3)     stored as   H rows of W pixels of 3 values
                                    each in [0, 255] for uint8
```

Il tre non ha niente di magico. Le telecamere di profondità aggiungono un canale Z. I satelliti aggiungono bande infrarosse e ultraviolette. Le immagini mediche hanno spesso un solo canale (raggi X, TAC) oppure molti (iperspettrali). Il numero di canali è l'ultimo asse; i layer convoluzionali imparano a mescolarli.

### Due convenzioni di layout: HWC e CHW

Stesso tensor, due ordinamenti. Ogni libreria ne sceglie uno.

```
HWC (height, width, channels)           CHW (channels, height, width)

   W ->                                    H ->
  +-----+-----+-----+                     +-----+-----+
H |R G B|R G B|R G B|                   C |R R R R R R|
| +-----+-----+-----+                   | +-----+-----+
v |R G B|R G B|R G B|                   v |G G G G G G|
  +-----+-----+-----+                     +-----+-----+
                                          |B B B B B B|
                                          +-----+-----+

   PIL, OpenCV, matplotlib,              PyTorch, most deep learning
   almost every image file on disk       frameworks, cuDNN kernels
```

CHW esiste perché i kernel di convoluzione scorrono lungo H e W. Tenere l'asse dei canali per primo significa che ogni kernel vede un piano 2D contiguo per canale, che si vettorizza in modo pulito. I formati su disco mantengono HWC perché corrisponde al modo in cui le righe di scansione escono dal sensore.

La conversione di una riga che scriverai mille volte:

```
img_chw = img_hwc.transpose(2, 0, 1)      # NumPy
img_chw = img_hwc.permute(2, 0, 1)        # PyTorch tensor
```

Il layout in memoria, visualizzato:

```mermaid
flowchart TB
    subgraph HWC["HWC — pixels stored interleaved (PIL, OpenCV, JPEG)"]
        H1["row 0: R G B | R G B | R G B ..."]
        H2["row 1: R G B | R G B | R G B ..."]
        H3["row 2: R G B | R G B | R G B ..."]
    end
    subgraph CHW["CHW — channels stored as stacked planes (PyTorch, cuDNN)"]
        C1["plane R: entire H x W of red values"]
        C2["plane G: entire H x W of green values"]
        C3["plane B: entire H x W of blue values"]
    end
    HWC -->|"transpose(2, 0, 1)"| CHW
    CHW -->|"transpose(1, 2, 0)"| HWC
```

### Intervalli di byte e dtype

Dominano tre convenzioni:

| Convenzione | dtype | Intervallo | Dove la incontri |
|------------|-------|-------|------------------|
| Grezza | `uint8` | [0, 255] | File su disco, output di PIL e OpenCV |
| Normalizzata | `float32` | [0.0, 1.0] | Dopo `img.astype('float32') / 255` |
| Standardizzata | `float32` | circa [-2, +2] | Dopo aver sottratto la media e diviso per la std |

Le reti convoluzionali sono state addestrate su input standardizzati. Le statistiche di ImageNet `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` sono la media aritmetica e la deviazione standard dei tre canali sull'intero training set di ImageNet, calcolate su pixel normalizzati in [0, 1]. Passare `uint8` grezzi a un modello che si aspetta float standardizzati è in assoluto il guasto silenzioso più comune nella visione applicata.

### Gli spazi colore e perché esistono

RGB è il formato di acquisizione, ma non sempre è la rappresentazione più utile per un modello.

```
 RGB               HSV                       YCbCr / YUV

 R red             H hue (angle 0-360)       Y luminance (brightness)
 G green           S saturation (0-1)        Cb chroma blue-yellow
 B blue            V value/brightness (0-1)  Cr chroma red-green

 Linear to         Separates color from      Separates brightness from
 sensor output     brightness. Useful for    color. JPEG and most video
                   color thresholding, UI    codecs compress the chroma
                   sliders, simple filters   channels harder because the
                                             human eye is less sensitive
                                             to chroma detail than to Y.
```

Alla maggior parte delle CNN moderne passi RGB. Gli altri spazi li incontri quando:

- **HSV** — codice di computer vision classica, segmentazione basata sul colore, bilanciamento del bianco.
- **YCbCr** — lettura degli interni del JPEG, pipeline video, modelli di super-risoluzione che lavorano solo su Y.
- **Scala di grigi** — OCR, modelli per documenti, qualsiasi caso in cui il colore è una variabile di disturbo invece che un segnale.

La scala di grigi da RGB è una somma pesata, non una media, perché l'occhio umano è più sensibile al verde che al rosso o al blu:

```math
Y = 0.299 R + 0.587 G + 0.114 B \qquad \text{(ITU-R BT.601, the classic weights)}
```

### Proporzioni, ridimensionamento e interpolazione

Ogni modello ha una dimensione di input fissa (224x224 per la maggior parte dei classificatori ImageNet, 384x384 o 512x512 per i detector moderni). Le tue immagini raramente corrispondono. Le tre scelte di ridimensionamento che contano:

- **Ridimensiona il lato corto, poi ritaglia al centro** — la ricetta standard di ImageNet. Preserva le proporzioni, butta via una striscia di pixel ai bordi.
- **Ridimensiona e aggiungi padding** — preserva le proporzioni e ogni pixel, aggiunge bande nere. Standard per il rilevamento e l'OCR.
- **Ridimensiona direttamente alla dimensione target** — stira l'immagine. Economico, distorce la geometria, va bene per molti compiti di classificazione.

Il metodo di interpolazione decide come si calcolano i pixel intermedi quando la nuova griglia non si allinea con quella vecchia:

```
Nearest neighbour     fastest, blocky, only choice for masks/labels
Bilinear              fast, smooth, default for most image resizing
Bicubic               slower, sharper on upscaling
Lanczos               slowest, best quality, used for final display
```

Regola pratica: bilineare per l'addestramento, bicubica o lanczos per le immagini che guarderai, nearest per tutto ciò che contiene ID di classe interi.

```figure
conv-output-size
```

## Costruiscilo

### Passo 1: costruisci un tensor immagine e ispezionane la shape

Parti da un'immagine sintetica deterministica, così il primo laboratorio gira offline con il solo NumPy. La decodifica dei file è un confine separato: una volta che un decoder JPEG o PNG restituisce byte RGB, ogni operazione sui tensor qui sotto è identica.

```python
import numpy as np

def synthetic_rgb(h=128, w=192, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    r = (np.sin(xx * 6) * 0.5 + 0.5) * 255
    g = yy * 255
    b = (1 - yy) * xx * 255
    rgb = np.stack([r, g, b], axis=-1) + rng.normal(0, 6, (h, w, 3))
    return np.clip(rgb, 0, 255).astype(np.uint8)

arr = synthetic_rgb()

print(f"type:   {type(arr).__name__}")
print(f"dtype:  {arr.dtype}")
print(f"shape:  {arr.shape}     # (H, W, C)")
print(f"min:    {arr.min()}")
print(f"max:    {arr.max()}")
print(f"pixel at (0, 0): {arr[0, 0]}")
```

Output atteso: `shape: (H, W, 3)`, `dtype: uint8`, intervallo `[0, 255]`. Questa è la rappresentazione decodificata canonica, che i byte arrivino da una fotocamera, da un decoder di immagini o da questo generatore sintetico.

### Passo 2: separa i canali e riordina il layout

Estrai R, G e B separatamente, poi converti da HWC a CHW per PyTorch.

```python
R = arr[:, :, 0]
G = arr[:, :, 1]
B = arr[:, :, 2]
print(f"R shape: {R.shape}, mean: {R.mean():.1f}")
print(f"G shape: {G.shape}, mean: {G.mean():.1f}")
print(f"B shape: {B.shape}, mean: {B.mean():.1f}")

arr_chw = arr.transpose(2, 0, 1)
print(f"\nHWC shape: {arr.shape}")
print(f"CHW shape: {arr_chw.shape}")
```

Tre piani in scala di grigi, uno per canale. CHW riordina solo gli assi; nessuna copia dei dati è strettamente necessaria quando il layout in memoria lo consente.

### Passo 3: conversioni in scala di grigi e HSV

Scala di grigi come somma pesata, poi una conversione manuale da RGB a HSV.

```python
def rgb_to_grayscale(rgb):
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return (rgb.astype(np.float32) @ weights).astype(np.uint8)

def rgb_to_hsv(rgb):
    rgb_f = rgb.astype(np.float32) / 255.0
    r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    cmax = np.max(rgb_f, axis=-1)
    cmin = np.min(rgb_f, axis=-1)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 0
    argmax = np.argmax(rgb_f, axis=-1)
    rmax = mask & (argmax == 0)
    gmax = mask & (argmax == 1)
    bmax = mask & (argmax == 2)
    h[rmax] = ((g[rmax] - b[rmax]) / delta[rmax]) % 6
    h[gmax] = ((b[gmax] - r[gmax]) / delta[gmax]) + 2
    h[bmax] = ((r[bmax] - g[bmax]) / delta[bmax]) + 4
    h = h * 60.0

    s = np.divide(delta, cmax, out=np.zeros_like(delta), where=cmax > 0)
    v = cmax
    return np.stack([h, s, v], axis=-1)

gray = rgb_to_grayscale(arr)
hsv = rgb_to_hsv(arr)
print(f"gray shape: {gray.shape}, range: [{gray.min()}, {gray.max()}]")
print(f"hsv   shape: {hsv.shape}")
print(f"hue range: [{hsv[..., 0].min():.1f}, {hsv[..., 0].max():.1f}] degrees")
print(f"sat range: [{hsv[..., 1].min():.2f}, {hsv[..., 1].max():.2f}]")
print(f"val range: [{hsv[..., 2].min():.2f}, {hsv[..., 2].max():.2f}]")
```

La tinta esce in gradi, saturazione e valore in [0, 1]. Corrisponde alla convenzione `hsv_full` di OpenCV.

### Passo 4: normalizza, standardizza e torna indietro

Passa dai byte grezzi esattamente al tensor che si aspetta un modello ImageNet preaddestrato, poi torna indietro.

```python
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess_imagenet(rgb_uint8):
    x = rgb_uint8.astype(np.float32) / 255.0
    x = (x - mean) / std
    x = x.transpose(2, 0, 1)
    return x

def deprocess_imagenet(chw_float32):
    x = chw_float32.transpose(1, 2, 0)
    x = x * std + mean
    x = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    return x

x = preprocess_imagenet(arr)
print(f"preprocessed shape: {x.shape}     # (C, H, W)")
print(f"preprocessed dtype: {x.dtype}")
print(f"preprocessed mean per channel:  {x.mean(axis=(1, 2)).round(3)}")
print(f"preprocessed std  per channel:  {x.std(axis=(1, 2)).round(3)}")

roundtrip = deprocess_imagenet(x)
max_diff = np.abs(roundtrip.astype(int) - arr.astype(int)).max()
print(f"roundtrip max pixel diff: {max_diff}    # should be 0 or 1")
```

La media per canale dovrebbe essere vicina a zero, la std vicina a uno. La coppia preprocess/deprocess è esattamente ciò che fa dietro le quinte ogni chiamata a `transforms.Normalize` di torchvision.

### Passo 5: ridimensionamento da zero

Il nearest neighbor arrotonda ogni coordinata di output a un solo pixel sorgente. L'interpolazione bilineare trova i quattro pixel circostanti e li mescola in base alla distanza. Entrambe le implementazioni qui sotto usano coordinate allineate agli estremi, così il primo e l'ultimo pixel sorgente restano fissi.

```python
def resize_coordinates(source_length, target_length):
    if target_length == 1:
        return np.zeros(1, dtype=np.float32)
    return np.linspace(0, source_length - 1, target_length, dtype=np.float32)

def nearest_resize(image, target_height, target_width):
    y = np.rint(resize_coordinates(image.shape[0], target_height)).astype(int)
    x = np.rint(resize_coordinates(image.shape[1], target_width)).astype(int)
    return image[y[:, None], x[None, :]]

def bilinear_resize(image, target_height, target_width):
    y = resize_coordinates(image.shape[0], target_height)
    x = resize_coordinates(image.shape[1], target_width)
    y0 = np.floor(y).astype(int)
    x0 = np.floor(x).astype(int)
    y1 = np.minimum(y0 + 1, image.shape[0] - 1)
    x1 = np.minimum(x0 + 1, image.shape[1] - 1)
    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]

    source = image.astype(np.float32)
    top = source[y0[:, None], x0[None, :]] * (1 - wx)
    top += source[y0[:, None], x1[None, :]] * wx
    bottom = source[y1[:, None], x0[None, :]] * (1 - wx)
    bottom += source[y1[:, None], x1[None, :]] * wx
    result = top * (1 - wy) + bottom * wy
    return np.clip(np.rint(result), 0, 255).astype(image.dtype)

target_height = arr.shape[0] * 3
target_width = arr.shape[1] * 3
nearest = nearest_resize(arr, target_height, target_width)
bilinear = bilinear_resize(arr, target_height, target_width)

def local_roughness(x):
    gy = np.diff(x.astype(float), axis=0)
    gx = np.diff(x.astype(float), axis=1)
    return float(np.abs(gy).mean() + np.abs(gx).mean())

for name, out in [("nearest", nearest), ("bilinear", bilinear)]:
    print(f"{name:>8}  shape={out.shape}  roughness={local_roughness(out):6.2f}")
```

Nearest ottiene la rugosità più alta perché mantiene i bordi netti. Bilineare è più liscio perché ogni nuovo pixel mescola due posizioni su ciascun asse. Il codice eseguibile di accompagnamento estende la stessa idea separabile a quattro vicini per asse con un kernel cubico Catmull-Rom, poi stampa tutti e tre i risultati senza alcuna libreria di immagini.

## Usalo

PyTorch esegue le stesse operazioni su tensor in batch e consapevoli del device. Il codice qui sotto ridimensiona il lato corto, prende un ritaglio centrale, standardizza ogni canale e produce il tensor NCHW che si aspetta un modello preaddestrato.

```python
import torch
import torch.nn.functional as F

image_hwc = torch.from_numpy(synthetic_rgb(256, 320))
batch = image_hwc.permute(2, 0, 1).unsqueeze(0).float() / 255.0

height, width = batch.shape[-2:]
scale = 256 / min(height, width)
resized_height = round(height * scale)
resized_width = round(width * scale)
batch = F.interpolate(
    batch,
    size=(resized_height, resized_width),
    mode="bilinear",
    align_corners=False,
    antialias=True,
)

top = (resized_height - 224) // 2
left = (resized_width - 224) // 2
batch = batch[:, :, top:top + 224, left:left + 224]

mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
batch = (batch - mean) / std

print(f"tensor dtype: {batch.dtype}")
print(f"batched shape: {tuple(batch.shape)}")
print(f"per-channel mean: {batch.mean(dim=(0, 2, 3)).tolist()}")
print(f"per-channel std:  {batch.std(dim=(0, 2, 3)).tolist()}")
```

Quattro passaggi, in quest'ordine esatto: converti i byte in float e passa da HWC a NCHW, ridimensiona il lato corto a 256, prendi un ritaglio centrale 224x224, poi sottrai la media di ImageNet e dividi per la sua deviazione standard. Invertire quest'ordine cambia in silenzio ciò che arriva al modello.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-vision-preprocessing-audit.md` — un prompt che trasforma qualsiasi model card o dataset card in una checklist degli invarianti di preprocessing esatti che un team deve rispettare.
- `outputs/skill-image-tensor-inspector.md` — una skill che, dato un qualsiasi tensor o array con forma di immagine, riporta dtype, layout, intervallo e se sembra grezzo, normalizzato o standardizzato.

## Esercizi

1. **(Facile)** Crea un array RGB `uint8` 2x2 con quattro colori distinti. Converti da HWC a CHW e ritorno, stampa entrambe le shape e dimostra che il viaggio di andata e ritorno preserva ogni valore.
2. **(Medio)** Scrivi `standardize(img, mean, std)` e la sua inversa in modo che insieme superino un test `roundtrip_max_diff <= 1` su qualsiasi immagine uint8. Le tue funzioni devono funzionare con la stessa chiamata sia su una singola immagine in HWC sia su un batch in NCHW.
3. **(Difficile)** Prendi un tensor a 3 canali standardizzato con ImageNet e passalo attraverso una convoluzione 1x1 che impara una miscela pesata di RGB in un unico canale in scala di grigi. Inizializza i pesi a `[0.299, 0.587, 0.114]`, congelali e verifica che l'output coincida con il tuo `rgb_to_grayscale` manuale entro l'errore in virgola mobile. Quali altre trasformazioni classiche di spazio colore si possono scrivere come convoluzioni 1x1?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Pixel | "Un quadratino colorato" | Un campione di intensità luminosa in una posizione della griglia — tre numeri per il colore, uno per la scala di grigi |
| Canale | "Il colore" | Una delle griglie spaziali parallele impilate in un tensor immagine; ultimo asse in HWC, primo in CHW |
| HWC / CHW | "La shape" | Ordinamenti degli assi di un tensor immagine; il disco e PIL usano HWC, PyTorch e cuDNN usano CHW |
| Normalizzare | "Scalare l'immagine" | Dividere per 255 così i pixel stanno in [0, 1] — necessario ma non sufficiente |
| Standardizzare | "Centrare sullo zero" | Sottrarre la media e dividere per la std per canale, così la distribuzione dell'input corrisponde a quella su cui è stato addestrato il modello |
| Conversione in scala di grigi | "Fare la media dei canali" | Una somma pesata con coefficienti 0.299/0.587/0.114 che riflette la percezione umana della luminanza |
| Interpolazione | "Come il resize sceglie i pixel" | La regola che decide i valori di output quando la nuova griglia non si allinea con quella vecchia — nearest per le etichette, bilineare per l'addestramento, bicubica per la visualizzazione |
| Proporzioni (aspect ratio) | "Larghezza su altezza" | Il rapporto che distingue "ridimensiona e aggiungi padding" da "ridimensiona e stira" |

## Letture consigliate

- [Charles Poynton — A Guided Tour of Color Space](https://web.archive.org/web/20251220000525/https://poynton.ca/PDFs/Guided_tour.pdf) — la trattazione tecnica più chiara sul perché esistono così tanti spazi colore e su quando ciascuno conta
- [Documentazione delle trasformazioni di PyTorch Vision](https://pytorch.org/vision/stable/transforms.html) — l'intera pipeline di trasformazioni che comporrai davvero in produzione
- [How JPEG Works (Colt McAnlis)](https://www.youtube.com/watch?v=F1kYBnY6mwg) — un tour visivo e incisivo del sottocampionamento della crominanza, della DCT e del perché il JPEG codifica in YCbCr invece che in RGB
- [Convenzioni di preprocessing di ImageNet (modelli torchvision)](https://pytorch.org/vision/stable/models.html) — la fonte di verità per `mean=[0.485, 0.456, 0.406]` e per il motivo per cui ogni modello dello zoo se lo aspetta
