# OCR e comprensione dei documenti

> L'OCR è una pipeline in tre stadi: rileva i riquadri di testo, riconosce i caratteri, poi li impagina. Ogni sistema OCR moderno riordina questi stadi o li fonde.

**Type:** Learn + Use
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 06 (Detection), Phase 7 Lesson 02 (Self-Attention)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Ripercorrere la pipeline OCR classica (rileva -> riconosci -> layout) e le moderne alternative end-to-end (Donut, Qwen-VL-OCR)
- Implementare la loss CTC (Connectionist Temporal Classification) per l'addestramento OCR sequence-to-sequence
- Usare PaddleOCR o EasyOCR per il parsing di documenti in produzione senza addestramento
- Distinguere OCR, layout parsing e document understanding, e scegliere lo strumento giusto per ogni task

## Il problema

Le immagini piene di testo sono ovunque: scontrini, fatture, documenti d'identità, libri scansionati, moduli, lavagne, cartelli, screenshot. Estrarne dati strutturati — non solo i caratteri, ma "questo è l'importo totale" — è uno dei problemi di visione applicata con il valore più alto.

Il campo si divide in tre livelli di competenza:

1. **OCR vero e proprio**: trasformare pixel in testo.
2. **Layout parsing**: raggruppare l'output OCR in regioni (titolo, corpo, tabella, intestazione).
3. **Document understanding**: estrarre campi strutturati ("invoice_total = $42.50") dal layout.

Ogni livello ha approcci classici e moderni, e la distanza tra "voglio il testo da un'immagine" e "mi serve l'importo totale di questo scontrino" è più grande di quanto la maggior parte dei team immagini.

## Il concetto

### La pipeline classica

```mermaid
flowchart LR
    IMG["Image"] --> DET["Text detection<br/>(DB, EAST, CRAFT)"]
    DET --> BOX["Word/line<br/>bounding boxes"]
    BOX --> CROP["Crop each region"]
    CROP --> REC["Recognition<br/>(CRNN + CTC)"]
    REC --> TXT["Text strings"]
    TXT --> LAY["Layout<br/>ordering"]
    LAY --> OUT["Reading-order text"]

    style DET fill:#dbeafe,stroke:#2563eb
    style REC fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

- **Il rilevamento del testo** produce quadrilateri per riga o per parola.
- **Il riconoscimento** ritaglia ogni regione a un'altezza fissa ed esegue CNN + BiLSTM + CTC per produrre una sequenza di caratteri.
- **Il layout** ricostruisce l'ordine di lettura (dall'alto in basso e da sinistra a destra per l'alfabeto latino; diverso per arabo e giapponese).

### CTC in un paragrafo

Il riconoscimento OCR produce una sequenza di lunghezza variabile a partire da una feature map di lunghezza fissa. CTC (Graves et al., 2006) ti permette di addestrare tutto questo senza un allineamento a livello di carattere. Il modello produce a ogni passo temporale una distribuzione su (vocabolario + blank); la loss CTC marginalizza su tutti gli allineamenti che si riducono al testo target dopo aver fuso le ripetizioni e rimosso i blank.

```
raw output: "h h h _ _ e e l l _ l l o _ _"
after merge repeats and remove blanks: "hello"
```

CTC è il motivo per cui CRNN funzionava nel 2015, e addestra ancora la maggior parte dei modelli OCR in produzione nel 2026.

### Modelli end-to-end moderni

- **Donut** (Kim et al., 2022) — un encoder ViT + un decoder di testo; legge un'immagine ed emette direttamente JSON. Nessun detector di testo, nessun modulo di layout.
- **TrOCR** — ViT + decoder transformer per l'OCR a livello di riga.
- **Qwen-VL-OCR / InternVL** — vision-language model completi sottoposti a fine-tuning per task OCR; la migliore accuratezza nel 2026 sui documenti complessi.
- **PaddleOCR** — la classica pipeline DB + CRNN in un pacchetto maturo per la produzione; ancora il cavallo di battaglia open source.

I modelli end-to-end richiedono più dati e più compute, ma evitano l'accumulo di errori delle pipeline a più stadi.

### Layout parsing

Per i documenti strutturati, esegui un modello di layout (LayoutLMv3, o un detector addestrato sul dataset DocLayNet) che etichetta ogni regione: Title, Paragraph, Figure, Table, Footnote. L'ordine di lettura diventa allora "scorri le regioni nell'ordine del layout e concatena."

Per i moduli, usa modelli di **estrazione chiave-valore** (Donut per documenti visivamente ricchi, LayoutLMv3 per semplici scansioni). Prendono immagine + testo rilevato + posizioni e predicono coppie chiave-valore strutturate.

### Metriche di valutazione

- **Character Error Rate (CER)** — distanza di Levenshtein / lunghezza del riferimento. Più basso è meglio. Obiettivo in produzione: < 2% su scansioni pulite.
- **Word Error Rate (WER)** — lo stesso a livello di parola.
- **F1 sui campi strutturati** — per i task chiave-valore; misura se `{invoice_total: 42.50}` compare correttamente.
- **Edit distance sul JSON** — per il parsing di documenti end-to-end; il paper di Donut ha introdotto la tree edit distance normalizzata.

```figure
cv3-ctc-collapse
```

## Costruiscilo

### Passo 1: loss CTC + decoder greedy

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0):
    """
    log_probs:      (T, N, C) log-softmax over vocab including blank at index 0
    targets:        (N, S) int targets (no blanks)
    input_lengths:  (N,) per-sample time steps used
    target_lengths: (N,) per-sample target length
    """
    return F.ctc_loss(log_probs, targets, input_lengths, target_lengths,
                      blank=blank, reduction="mean", zero_infinity=True)


def greedy_ctc_decode(log_probs, blank=0):
    """
    log_probs: (T, N, C) log-softmax
    returns: list of index sequences (blanks removed, repeats merged)
    """
    preds = log_probs.argmax(dim=-1).transpose(0, 1).cpu().tolist()
    out = []
    for seq in preds:
        decoded = []
        prev = None
        for idx in seq:
            if idx != prev and idx != blank:
                decoded.append(idx)
            prev = idx
        out.append(decoded)
    return out
```

`F.ctc_loss` usa l'implementazione efficiente di CuDNN quando è disponibile. Il decoder greedy è più semplice di una beam search e di solito resta entro l'1% di CER da essa.

### Passo 2: un piccolo riconoscitore CRNN

CNN + BiLSTM minimale per l'OCR di righe.

```python
class TinyCRNN(nn.Module):
    def __init__(self, vocab_size=40, hidden=128, feat=32):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, feat, 3, 1, 1), nn.BatchNorm2d(feat), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(feat, feat * 2, 3, 1, 1), nn.BatchNorm2d(feat * 2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(feat * 2, feat * 4, 3, 1, 1), nn.BatchNorm2d(feat * 4), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(feat * 4, feat * 4, 3, 1, 1), nn.BatchNorm2d(feat * 4), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
        )
        self.rnn = nn.LSTM(feat * 4, hidden, bidirectional=True, batch_first=True)
        self.head = nn.Linear(hidden * 2, vocab_size)

    def forward(self, x):
        # x: (N, 1, H, W)
        f = self.cnn(x)                # (N, C, H', W')
        f = f.mean(dim=2).transpose(1, 2)  # (N, W', C)
        h, _ = self.rnn(f)
        return F.log_softmax(self.head(h).transpose(0, 1), dim=-1)  # (W', N, vocab)
```

Input ad altezza fissa (la CNN riduce l'altezza a 1 con il max-pooling). La larghezza è la dimensione temporale per CTC.

### Passo 3: OCR sintetico

Genera stringhe nere su sfondo bianco per uno smoke test end-to-end. Ogni carattere diventa una colonna di sei barre che codificano in binario il suo indice nel vocabolario. L'immagine deve portare con sé l'identità del carattere: se ogni carattere fosse lo stesso riquadro vuoto, il modello non potrebbe distinguere `a` da `x` e la loss si bloccherebbe.

```python
import numpy as np

GLYPHS = "0123456789abcdefghijklmnopqrstuvwxyz"

def synthetic_line(text, height=32, char_width=16):
    W = char_width * len(text)
    img = np.ones((height, W), dtype=np.float32)
    for i, c in enumerate(text):
        x = i * char_width
        code = GLYPHS.find(c) + 1
        for bit in range(6):
            if code >> bit & 1:
                y = 4 + 4 * bit
                img[y:y + 3, x + 2:x + char_width - 2] = 0.0
    return img


def build_batch(strings, vocab):
    H = 32
    W = 16 * max(len(s) for s in strings)
    imgs = np.ones((len(strings), 1, H, W), dtype=np.float32)
    target_lengths = []
    targets = []
    for i, s in enumerate(strings):
        imgs[i, 0, :, :16 * len(s)] = synthetic_line(s)
        ids = [vocab.index(c) for c in s]
        targets.extend(ids)
        target_lengths.append(len(ids))
    return torch.from_numpy(imgs), torch.tensor(targets), torch.tensor(target_lengths)


vocab = ["_"] + list("0123456789abcdefghijklmnopqrstuvwxyz")
imgs, targets, lengths = build_batch(["hello", "world"], vocab)
print(f"images: {imgs.shape}   targets: {targets.shape}   lengths: {lengths.tolist()}")
```

Un vero dataset OCR aggiunge font, rumore, rotazioni, sfocatura e colore. La pipeline qui sopra resta identica.

### Passo 4: abbozzo di addestramento

```python
model = TinyCRNN(vocab_size=len(vocab))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(400):
    strings = ["abc" + str(step % 10)] * 4 + ["xyz" + str((step + 1) % 10)] * 4
    imgs, targets, target_lens = build_batch(strings, vocab)
    log_probs = model(imgs)  # (W', 8, vocab)
    input_lens = torch.full((8,), log_probs.size(0), dtype=torch.long)
    loss = ctc_loss(log_probs, targets, input_lens, target_lens, blank=0)
    opt.zero_grad(); loss.backward(); opt.step()
```

Su questi dati sintetici banali la loss dovrebbe scendere da due cifre a circa 0.3 entro 400 passi. `code/main.py` esegue lo stesso ciclo sul proprio insieme di stringhe e poi decodifica tre stringhe di test.

## Usalo

Tre strade per la produzione:

- **PaddleOCR** — maturo, veloce, multilingue. Uso in una riga: `paddleocr.PaddleOCR(lang="en").ocr(image_path)`.
- **EasyOCR** — nativo Python, multilingue, backbone PyTorch.
- **Tesseract** — classico; ancora utile per vecchi documenti scansionati quando i modelli faticano.

Per il parsing di documenti end-to-end, usa Donut o un VLM:

```python
from transformers import DonutProcessor, VisionEncoderDecoderModel

processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
```

Per scontrini, fatture e moduli con una struttura ripetibile, fai fine-tuning di Donut. Per documenti arbitrari o OCR con ragionamento, un VLM come Qwen-VL-OCR è oggi la scelta predefinita.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-ocr-stack-picker.md` — un prompt che sceglie tra Tesseract / PaddleOCR / Donut / VLM-OCR in base a tipo di documento, lingua e struttura.
- `outputs/skill-ctc-decoder.md` — una skill che scrive da zero decoder CTC greedy e con beam search, inclusa la normalizzazione per lunghezza.

## Esercizi

1. **(Facile)** Addestra la TinyCRNN su stringhe numeriche casuali di 5 cifre per 500 passi. Riporta il CER su un insieme di test separato.
2. **(Medio)** Sostituisci la decodifica greedy con la beam search (beam_width=5). Riporta la variazione del CER. Su quali input vince la beam search?
3. **(Difficile)** Usa PaddleOCR su un insieme di 20 scontrini, estrai le voci e calcola l'F1 rispetto a una ground truth etichettata a mano per le coppie {item_name, price}.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| OCR | "Testo dai pixel" | Trasformare regioni di un'immagine in sequenze di caratteri |
| CTC | "Loss senza allineamento" | Loss che addestra un modello di sequenza senza etichette per ogni passo temporale; marginalizza sugli allineamenti |
| CRNN | "Il modello OCR classico" | Estrattore di feature convoluzionale + BiLSTM + CTC; la baseline del 2015 ancora usata in produzione |
| Donut | "OCR end-to-end" | Encoder ViT + decoder di testo; emette JSON direttamente dall'immagine |
| Layout parsing | "Trovare le regioni" | Rilevare ed etichettare le regioni Title/Table/Figure/Paragraph in un documento |
| Reading order | "Sequenza del testo" | Ordinamento delle regioni riconosciute in una frase; banale per l'alfabeto latino, non banale per layout misti |
| CER / WER | "Tassi di errore" | Distanza di Levenshtein / lunghezza del riferimento, a granularità di carattere o di parola |
| VLM-OCR | "Un LLM che legge" | Un vision-language model addestrato o istruito via prompt per task OCR; attuale SOTA sui documenti complessi |

## Letture consigliate

- [CRNN (Shi et al., 2015)](https://arxiv.org/abs/1507.05717) — l'architettura originale CNN+RNN+CTC
- [CTC (Graves et al., 2006)](https://www.cs.toronto.edu/~graves/icml_2006.pdf) — il paper originale di CTC; denso di idee algoritmiche
- [Donut (Kim et al., 2022)](https://arxiv.org/abs/2111.15664) — transformer per la comprensione dei documenti senza OCR
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) — lo stack OCR open source per la produzione
