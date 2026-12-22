# Convoluzioni da zero

> Una convoluzione è un piccolo layer denso che fai scorrere su un'immagine, condividendo gli stessi pesi in ogni posizione.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 3 (Deep Learning Core), Phase 4 Lesson 01 (Image Fundamentals)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Implementare da zero la convoluzione 2D usando solo NumPy, sia nella versione a cicli annidati sia in una versione vettorizzata con `im2col`
- Calcolare la dimensione spaziale dell'output per qualsiasi combinazione di dimensione dell'input, dimensione del kernel, padding e stride, e giustificare la formula `(H - K + 2P) / S + 1`
- Progettare a mano dei kernel (edge, blur, sharpen, Sobel) e spiegare perché ognuno produce il suo schema di attivazioni
- Impilare convoluzioni in un estrattore di feature e collegare la profondità della pila alla dimensione del campo recettivo

## Il problema

Un layer completamente connesso su un'immagine RGB 224x224 richiederebbe 224 * 224 * 3 = 150,528 pesi in ingresso per neurone. Un singolo layer nascosto con 1,000 unità sono già 150 milioni di parametri, prima ancora di aver imparato qualcosa di utile. Peggio, quel layer non ha alcuna nozione che un cane in alto a sinistra e un cane in basso a destra siano lo stesso pattern. Tratta ogni posizione dei pixel come indipendente, che per le immagini è esattamente sbagliato: traslare un gatto di tre pixel non dovrebbe costringere la rete a reimparare il concetto.

Le due proprietà di cui ha bisogno un modello per immagini sono l'**equivarianza alla traslazione** (l'output si sposta quando si sposta l'input) e la **condivisione dei parametri** (lo stesso rilevatore di feature viene eseguito ovunque). I layer densi non ti danno nessuna delle due. La convoluzione te le dà entrambe gratis.

La convoluzione non è stata inventata per il deep learning. È la stessa operazione che alimenta la compressione JPEG, la sfocatura gaussiana di Photoshop, il rilevamento dei bordi nella visione industriale e ogni filtro audio mai distribuito. Le CNN hanno dominato ImageNet dal 2012 al 2020 perché la convoluzione è il prior corretto per dati in cui i valori vicini sono correlati e lo stesso pattern può comparire ovunque.

## Il concetto

### Un kernel che scorre

Una convoluzione 2D prende una piccola matrice di pesi chiamata kernel (o filtro), la fa scorrere sull'input e in ogni posizione calcola la somma dei prodotti elemento per elemento. Quella somma diventa un pixel di output.

```mermaid
flowchart LR
    subgraph IN["Input (H x W)"]
        direction LR
        I1["5 x 5 image"]
    end
    subgraph K["Kernel (3 x 3)"]
        K1["learned<br/>weights"]
    end
    subgraph OUT["Output (H-2 x W-2)"]
        O1["3 x 3 map"]
    end
    I1 --> |"slide kernel<br/>compute dot product<br/>at each position"| O1
    K1 --> O1

    style IN fill:#dbeafe,stroke:#2563eb
    style K fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

Un esempio concreto 3x3 su un input 5x5 (senza padding, stride 1):

```
Input X (5 x 5):                Kernel W (3 x 3):

  1  2  0  1  2                   1  0 -1
  0  1  3  1  0                   2  0 -2
  2  1  0  2  1                   1  0 -1
  1  0  2  1  3
  2  1  1  0  1

The kernel slides across every valid 3 x 3 window. Output Y is 3 x 3:

 Y[0,0] = sum( W * X[0:3, 0:3] )
 Y[0,1] = sum( W * X[0:3, 1:4] )
 Y[0,2] = sum( W * X[0:3, 2:5] )
 Y[1,0] = sum( W * X[1:4, 0:3] )
 ... and so on
```

Quell'unica formula, cioè **pesi condivisi, località, finestra scorrevole**, è l'idea intera. Tutto il resto è contabilità.

### Formula della dimensione dell'output

Data la dimensione spaziale dell'input `H`, la dimensione del kernel `K`, il padding `P` e lo stride `S`:

```math
H_{\text{out}} = \left\lfloor \frac{H - K + 2P}{S} \right\rfloor + 1
```

Memorizzala. La calcolerai decine di volte per ogni architettura.

| Scenario | H | K | P | S | H_out |
|----------|---|---|---|---|-------|
| Convoluzione valid, senza padding | 32 | 3 | 0 | 1 | 30 |
| Convoluzione same (mantiene la dimensione) | 32 | 3 | 1 | 1 | 32 |
| Downsample di 2 | 32 | 3 | 1 | 2 | 16 |
| Pool 2x2 | 32 | 2 | 0 | 2 | 16 |
| Campo recettivo ampio | 32 | 7 | 3 | 2 | 16 |

"Same padding" significa scegliere $P$ in modo che $H_{\text{out}} = H$ quando $S = 1$. Per $K$ dispari, è $P = (K - 1) / 2$. Ecco perché dominano i kernel 3x3: sono il più piccolo kernel dispari che abbia ancora un centro.

### Padding

Senza padding, ogni convoluzione riduce la feature map. Impilane 20 e la tua immagine 224x224 diventa 184x184, il che spreca calcolo sul bordo e complica le connessioni residuali che richiedono shape corrispondenti.

```
Zero padding (P = 1) on a 5 x 5 input:

  0  0  0  0  0  0  0
  0  1  2  0  1  2  0
  0  0  1  3  1  0  0
  0  2  1  0  2  1  0       Now the kernel can centre on pixel
  0  1  0  2  1  3  0       (0, 0) and still have three rows and
  0  2  1  1  0  1  0       three columns of values to multiply.
  0  0  0  0  0  0  0
```

Le modalità che incontri in pratica: `zero` (la più comune), `reflect` (specchia il bordo, evita bordi netti nei modelli generativi), `replicate` (copia il bordo), `circular` (avvolge, usata nei problemi toroidali).

### Stride

Lo stride è la dimensione del passo dello scorrimento. `stride=1` è il default. `stride=2` dimezza le dimensioni spaziali ed è il modo classico di fare downsampling dentro una CNN senza un layer di pooling separato: ogni architettura moderna (ResNet, ConvNeXt, MobileNet) usa convoluzioni con stride al posto del max-pool in qualche punto.

```
Stride 1 on a 5 x 5 input, 3 x 3 kernel:

  starts: (0,0) (0,1) (0,2)        -> output row 0
          (1,0) (1,1) (1,2)        -> output row 1
          (2,0) (2,1) (2,2)        -> output row 2

  Output: 3 x 3

Stride 2 on the same input:

  starts: (0,0) (0,2)              -> output row 0
          (2,0) (2,2)              -> output row 1

  Output: 2 x 2
```

### Più canali in ingresso

Le immagini reali hanno tre canali. Una convoluzione 3x3 su un input RGB è in realtà un volume 3x3x3: una fetta 3x3 per ogni canale di ingresso. In ogni posizione spaziale moltiplichi e sommi su tutte e tre le fette e aggiungi un bias.

```
Input:   (C_in,  H,  W)        3 x 5 x 5
Kernel:  (C_in,  K,  K)        3 x 3 x 3 (one kernel)
Output:  (1,     H', W')       2D map

For a layer that produces C_out output channels, you stack C_out kernels:

Weight:  (C_out, C_in, K, K)   e.g. 64 x 3 x 3 x 3
Output:  (C_out, H', W')       64 x 3 x 3

Parameter count: C_out * C_in * K * K + C_out   (the + C_out is biases)
```

Quell'ultima riga è quella che calcolerai quando pianifichi un modello. Una convoluzione 3x3 a 64 canali su un input a 3 canali ha `64 * 3 * 3 * 3 + 64 = 1,792` parametri. Poca roba.

### Il trucco im2col

I cicli annidati sono facili da leggere ma lenti. Le GPU vogliono grandi moltiplicazioni di matrici. Il trucco: appiattisci ogni finestra del campo recettivo dell'input in una colonna di una grande matrice, appiattisci il kernel in una riga, e l'intera convoluzione diventa un'unica matmul.

```mermaid
flowchart LR
    X["Input<br/>(C_in, H, W)"] --> IM2COL["im2col<br/>(extract patches)"]
    IM2COL --> COLS["Cols matrix<br/>(C_in * K * K, H_out * W_out)"]
    W["Weight<br/>(C_out, C_in, K, K)"] --> FLAT["Flatten<br/>(C_out, C_in * K * K)"]
    FLAT --> MM["matmul"]
    COLS --> MM
    MM --> OUT["Output<br/>(C_out, H_out * W_out)<br/>reshape to (C_out, H_out, W_out)"]

    style X fill:#dbeafe,stroke:#2563eb
    style W fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

Ogni implementazione di convoluzione in produzione è una variante di questo, più trucchi di cache-tiling (convoluzione diretta, Winograd, convoluzione FFT per kernel grandi). Capisci im2col e capisci il nucleo.

### Campo recettivo

Una singola convoluzione 3x3 guarda 9 pixel di input. Impila due convoluzioni 3x3 e un neurone del secondo layer guarda 5x5 pixel di input. Tre convoluzioni 3x3 danno 7x7. In generale:

```
RF after L stacked K x K convs (stride 1) = 1 + L * (K - 1)

With strides:   RF grows multiplicatively with stride along each layer.
```

Tutta la ragione per cui "3x3 fino in fondo" funziona (VGG, ResNet, ConvNeXt) è che due convoluzioni 3x3 vedono la stessa area di input di una convoluzione 5x5, ma con meno parametri e una non-linearità in più nel mezzo.

```figure
convolution-kernel
```

## Costruiscilo

### Passo 1: applicare il padding a un array

Parti dalla primitiva più piccola: una funzione che aggiunge padding di zeri attorno a un array H x W.

```python
import numpy as np

def pad2d(x, p):
    if p == 0:
        return x
    h, w = x.shape[-2:]
    out = np.zeros(x.shape[:-2] + (h + 2 * p, w + 2 * p), dtype=x.dtype)
    out[..., p:p + h, p:p + w] = x
    return out

x = np.arange(9).reshape(3, 3)
print(x)
print()
print(pad2d(x, 1))
```

Il trucco degli assi finali `x.shape[:-2]` fa sì che la stessa funzione lavori su `(H, W)`, `(C, H, W)` o `(N, C, H, W)` senza modifiche.

### Passo 2: convoluzione 2D con cicli annidati

L'implementazione di riferimento: lenta, ma priva di ambiguità. In linea di principio è ciò che fa `torch.nn.functional.conv2d`.

```python
def conv2d_naive(x, w, b=None, stride=1, padding=0):
    c_in, h, w_in = x.shape
    c_out, c_in_w, kh, kw = w.shape
    assert c_in == c_in_w

    x_pad = pad2d(x, padding)
    h_out = (h + 2 * padding - kh) // stride + 1
    w_out = (w_in + 2 * padding - kw) // stride + 1

    out = np.zeros((c_out, h_out, w_out), dtype=np.float32)
    for oc in range(c_out):
        for i in range(h_out):
            for j in range(w_out):
                hs = i * stride
                ws = j * stride
                patch = x_pad[:, hs:hs + kh, ws:ws + kw]
                out[oc, i, j] = np.sum(patch * w[oc])
        if b is not None:
            out[oc] += b[oc]
    return out
```

Quattro cicli annidati (canale di output, riga, colonna, più la somma implicita su C_in, kh, kw). È la verità di riferimento con cui confronterai ogni implementazione più veloce.

### Passo 3: verificare con un kernel progettato a mano

Costruisci un kernel Sobel verticale, applicalo a un'immagine sintetica a gradino e guarda il bordo verticale accendersi.

```python
def synthetic_step_image():
    img = np.zeros((1, 16, 16), dtype=np.float32)
    img[:, :, 8:] = 1.0
    return img

sobel_x = np.array([
    [[-1, 0, 1],
     [-2, 0, 2],
     [-1, 0, 1]]
], dtype=np.float32)[None]

x = synthetic_step_image()
y = conv2d_naive(x, sobel_x, padding=1)
print(y[0].round(1))
```

Aspettati valori positivi grandi sulla colonna 7 (aumento di luminosità da sinistra a destra) e zeri ovunque altrove. Quell'unica stampa è il tuo controllo di sanità che la matematica sia giusta.

### Passo 4: im2col

Converti ogni finestra della dimensione del kernel nell'input in una colonna di una matrice. Per `C_in=3, K=3`, ogni colonna è di 27 numeri.

```python
def im2col(x, kh, kw, stride=1, padding=0):
    c_in, h, w = x.shape
    x_pad = pad2d(x, padding)
    h_out = (h + 2 * padding - kh) // stride + 1
    w_out = (w + 2 * padding - kw) // stride + 1

    cols = np.zeros((c_in * kh * kw, h_out * w_out), dtype=x.dtype)
    col = 0
    for i in range(h_out):
        for j in range(w_out):
            hs = i * stride
            ws = j * stride
            patch = x_pad[:, hs:hs + kh, ws:ws + kw]
            cols[:, col] = patch.reshape(-1)
            col += 1
    return cols, h_out, w_out
```

È ancora un ciclo Python, ma ora il lavoro pesante sarà una singola matmul vettorizzata.

### Passo 5: convoluzione veloce con im2col + matmul

Sostituisci il quadruplo ciclo con una sola moltiplicazione di matrici.

```python
def conv2d_im2col(x, w, b=None, stride=1, padding=0):
    c_out, c_in, kh, kw = w.shape
    cols, h_out, w_out = im2col(x, kh, kw, stride, padding)
    w_flat = w.reshape(c_out, -1)
    out = w_flat @ cols
    if b is not None:
        out += b[:, None]
    return out.reshape(c_out, h_out, w_out)
```

Controllo di correttezza: esegui entrambe le implementazioni e confrontale.

```python
rng = np.random.default_rng(0)
x = rng.normal(0, 1, (3, 16, 16)).astype(np.float32)
w = rng.normal(0, 1, (8, 3, 3, 3)).astype(np.float32)
b = rng.normal(0, 1, (8,)).astype(np.float32)

y_naive = conv2d_naive(x, w, b, padding=1)
y_im2col = conv2d_im2col(x, w, b, padding=1)

print(f"max abs diff: {np.max(np.abs(y_naive - y_im2col)):.2e}")
```

`max abs diff` dovrebbe essere intorno a `1e-5`: la differenza è l'ordine di accumulo in virgola mobile, non un bug.

### Passo 6: una raccolta di kernel progettati a mano

Cinque filtri che mostrano cosa può esprimere un singolo layer convoluzionale prima di qualsiasi addestramento.

```python
KERNELS = {
    "identity": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32),
    "blur_3x3": np.ones((3, 3), dtype=np.float32) / 9.0,
    "sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32),
    "sobel_x": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32),
    "sobel_y": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32),
}

def apply_kernel(img2d, kernel):
    x = img2d[None].astype(np.float32)
    w = kernel[None, None]
    return conv2d_im2col(x, w, padding=1)[0]
```

Applicati a qualsiasi immagine in scala di grigi, blur ammorbidisce, sharpen rende più nitidi i bordi, Sobel-x fa risaltare i bordi verticali, Sobel-y quelli orizzontali. Sono esattamente i pattern che il *primo* layer convoluzionale addestrato di AlexNet e VGG ha finito per imparare, perché un buon modello per immagini ha bisogno di rilevatori di bordi e blob qualunque sia il compito successivo.

## Usalo

`nn.Conv2d` di PyTorch avvolge la stessa operazione con autograd, kernel CUDA e ottimizzazione cuDNN. La semantica delle shape è identica.

```python
import torch
import torch.nn as nn

conv = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)
print(conv)
print(f"weight shape: {tuple(conv.weight.shape)}   # (C_out, C_in, K, K)")
print(f"bias shape:   {tuple(conv.bias.shape)}")
print(f"param count:  {sum(p.numel() for p in conv.parameters())}")

x = torch.randn(8, 3, 224, 224)
y = conv(x)
print(f"\ninput  shape: {tuple(x.shape)}")
print(f"output shape: {tuple(y.shape)}")
```

Sostituisci `padding=1` con `padding=0` e l'output scende a 222x222. Sostituisci `stride=1` con `stride=2` e scende a 112x112. È la stessa formula che hai memorizzato sopra.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-cnn-architect.md` — un prompt che, date la dimensione dell'input, il budget di parametri e il campo recettivo desiderato, progetta una pila di layer `Conv2d` con i giusti K/S/P a ogni passo.
- `outputs/skill-conv-shape-calculator.md` — una skill che percorre la specifica di una rete layer per layer e restituisce shape di output, campo recettivo e numero di parametri per ogni blocco.

## Esercizi

1. **(Facile)** Dato un input in scala di grigi 128x128 e una pila di `[Conv3x3(s=1,p=1), Conv3x3(s=2,p=1), Conv3x3(s=1,p=1), Conv3x3(s=2,p=1)]`, calcola a mano la dimensione spaziale dell'output e il campo recettivo a ogni layer. Verifica con un `nn.Sequential` di PyTorch fatto di convoluzioni fittizie.
2. **(Medio)** Estendi `conv2d_naive` e `conv2d_im2col` in modo che accettino un argomento `groups`. Mostra che `groups=C_in=C_out` riproduce una convoluzione depthwise e che il suo numero di parametri è `C * K * K` invece di `C * C * K * K`.
3. **(Difficile)** Implementa a mano il passaggio backward di `conv2d_im2col`: dato il gradiente dell'output, calcola il gradiente di `x` e di `w`. Verifica con `torch.autograd.grad` sugli stessi input e pesi. Il trucco: il gradiente di im2col è `col2im`, e deve accumulare le finestre sovrapposte.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Convolution | "Far scorrere un filtro" | Un prodotto scalare apprendibile applicato in ogni posizione spaziale con pesi condivisi; matematicamente è una cross-correlazione, ma tutti la chiamano convoluzione |
| Kernel / filter | "Il rilevatore di feature" | Un piccolo tensore di pesi di shape (C_in, K, K) il cui prodotto scalare con una finestra dell'input produce un pixel di output |
| Stride | "Quanto salti" | La dimensione del passo tra posizionamenti consecutivi del kernel; stride 2 dimezza ogni dimensione spaziale |
| Padding | "Zeri ai bordi" | Valori extra aggiunti attorno all'input perché il kernel possa centrarsi sui pixel di bordo; il padding `same` mantiene la dimensione dell'output uguale a quella dell'input |
| Receptive field | "Quanto vede il neurone" | La porzione dell'input originale da cui dipende una data attivazione di output, che cresce con la profondità e lo stride |
| im2col | "Il trucco GEMM" | Riorganizzare ogni finestra recettiva in colonne così che la convoluzione diventi un'unica grande moltiplicazione di matrici: il cuore di ogni kernel di convoluzione veloce |
| Depthwise conv | "Un kernel per canale" | Una convoluzione con `groups == C_in`, che calcola ogni canale di output solo dal canale di input corrispondente; l'ossatura di MobileNet e ConvNeXt |
| Translation equivariance | "Sposti l'input, si sposta l'output" | La proprietà per cui spostare l'input di k pixel sposta l'output di k pixel; arriva gratis con i pesi condivisi |

## Letture consigliate

- [A guide to convolution arithmetic for deep learning (Dumoulin & Visin, 2016)](https://arxiv.org/abs/1603.07285) — i diagrammi definitivi di padding/stride/dilation che ogni corso copia in silenzio
- [CS231n: Convolutional Neural Networks for Visual Recognition](https://cs231n.github.io/convolutional-networks/) — gli appunti di lezione canonici, inclusa la spiegazione originale di im2col
- [The Annotated ConvNet (fast.ai)](https://nbviewer.org/github/fastai/fastbook/blob/master/13_convolutions.ipynb) — un notebook che parte dalla convoluzione manuale e arriva a un classificatore di cifre addestrato
- [Receptive Field Arithmetic for CNNs (Dang Ha The Hien)](https://distill.pub/2019/computing-receptive-fields/) — la spiegazione interattiva, di qualità da paper, sul calcolo dei campi recettivi
