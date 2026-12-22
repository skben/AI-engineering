# Classificazione audio — Da k-NN sugli MFCC ad AST e BEATs

> Tutto, da "cane che abbaia contro sirena" a "che lingua è questa", è classificazione audio. Le feature sono mel. L'architettura cambia a ogni decennio. La valutazione resta AUC, F1 e recall per classe.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 02 (Spectrograms & Mel), Phase 3 · 06 (CNNs), Phase 5 · 08 (CNNs & RNNs for Text)
**Time:** ~75 minutes

## Il problema

Ricevi una clip di 10 secondi. Vuoi sapere: "che cos'è?" Suono urbano (sirena, trapano, cane), comando vocale (yes/no/stop), identificazione della lingua (en/es/ar), emozione del parlante (arrabbiato/neutro) o suono ambientale (interno/esterno, brusio). Tutti questi sono *classificazione audio*, e nel 2026 l'architettura di base è matura: log-mel → CNN o Transformer → softmax.

La difficoltà principale non è la rete. Sono i dati. I dataset audio hanno uno squilibrio di classi brutale, un forte spostamento di dominio (pulito contro rumoroso) e rumore nelle etichette (chi ha deciso "brusio urbano" contro "rumore di ristorante"?). L'80% del problema è curatela, augmentation e valutazione, non sostituire la CNN con un Transformer.

## Il concetto

![Audio classification ladder: k-NN on MFCCs to AST to BEATs](../assets/audio-classification.svg)

**k-NN sugli MFCC (la baseline degli anni '90).** Appiattisci gli MFCC per clip, calcola la similarità coseno rispetto a un archivio etichettato, restituisci il voto di maggioranza dei primi K. Sorprendentemente forte su dataset piccoli e puliti (Speech Commands, ESC-50). Gira senza GPU.

**CNN 2D sui log-mel (2015-2019).** Tratta il log-mel `(T, n_mels)` come un'immagine. Applica una ResNet-18 o in stile VGG. Global mean pool sull'asse del tempo. Softmax sulle classi. Ancora la baseline nella maggior parte delle competizioni Kaggle del 2026.

**Audio Spectrogram Transformer, AST (2021-2024).** Dividi in patch il log-mel (es. patch 16×16), aggiungi embedding posizionali, dai in pasto a un ViT. Stato dell'arte su AudioSet (mAP 0.485) per l'apprendimento supervisionato.

**BEATs e WavLM-base (2024-2026).** Pre-addestramento auto-supervisionato su milioni di ore. Fai fine-tuning sul tuo compito con l'1-10% dei dati supervisionati che ti sarebbero serviti. Nel 2026 è il punto di partenza predefinito per l'audio non vocale. BEATs-iter3 batte AST di 1-2 mAP su AudioSet usando 1/4 del calcolo.

**Encoder di Whisper come backbone congelato (2024).** Prendi l'encoder di Whisper, elimina il decoder, collega un classificatore lineare. Quasi SOTA su identificazione della lingua e classificazione di eventi semplici, senza alcuna audio augmentation. La baseline del "pranzo gratis".

### Lo squilibrio di classi è la vera sfida

ESC-50: 50 classi, 40 clip ciascuna — bilanciato, facile. UrbanSound8K: 10 classi, sbilanciato 10:1. AudioSet: 632 classi con una coda lunga di 100,000:1. Tecniche che funzionano:

- Campionamento bilanciato durante l'addestramento (non nella valutazione).
- Mixup: interpola linearmente due clip (e le loro etichette) come augmentation.
- SpecAugment: maschera bande casuali di tempo e frequenza. Semplice; fondamentale.

### Valutazione

- Multiclasse esclusiva (Speech Commands): accuratezza top-1, accuratezza top-5.
- Multiclasse multi-etichetta (AudioSet, stile UrbanSound): mean average precision (mAP).
- Fortemente sbilanciata: recall per classe + F1 macro.

Numeri del 2026 che dovresti conoscere:

| Benchmark | Baseline | SOTA 2026 | Fonte |
|-----------|----------|-----------|--------|
| ESC-50 | 82% (AST) | 97.0% (BEATs-iter3) | Paper BEATs (2024) |
| AudioSet mAP | 0.485 (AST) | 0.548 (BEATs-iter3) | Classifica HEAR 2026 |
| Speech Commands v2 | 98% (CNN) | 99.0% (Audio-MAE) | Risultati HEAR v2 |

```figure
mfcc-pipeline
```

## Costruiscilo

### Passo 1: estrai le feature

```python
def featurize_mfcc(signal, sr, n_mfcc=13, n_mels=40, frame_len=400, hop=160):
    mag = stft_magnitude(signal, frame_len, hop)
    fb = mel_filterbank(n_mels, frame_len, sr)
    mels = apply_filterbank(mag, fb)
    log = log_transform(mels)
    return [dct_ii(frame, n_mfcc) for frame in log]
```

### Passo 2: riepilogo a lunghezza fissa

```python
def summarize(mfcc_frames):
    n = len(mfcc_frames[0])
    mean = [sum(f[i] for f in mfcc_frames) / len(mfcc_frames) for i in range(n)]
    var = [
        sum((f[i] - mean[i]) ** 2 for f in mfcc_frames) / len(mfcc_frames) for i in range(n)
    ]
    return mean + var
```

Semplice ma efficace: media + varianza nel tempo danno un embedding fisso a 26 dimensioni per un MFCC a 13 coefficienti. Gira all'istante. Ha battuto le baseline NN allo stato dell'arte su ESC-50 ancora nel 2017.

### Passo 3: k-NN

```python
def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-12
    nb = math.sqrt(sum(x * x for x in b)) or 1e-12
    return dot / (na * nb)

def knn_classify(q, bank, labels, k=5):
    sims = sorted(range(len(bank)), key=lambda i: -cosine(q, bank[i]))[:k]
    votes = Counter(labels[i] for i in sims)
    return votes.most_common(1)[0][0]
```

### Passo 4: passa a una CNN sui log-mel

In PyTorch:

```python
import torch.nn as nn

class AudioCNN(nn.Module):
    def __init__(self, n_mels=80, n_classes=50):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(128, n_classes)

    def forward(self, x):  # x: (B, 1, T, n_mels)
        return self.head(self.body(x).flatten(1))
```

3M di parametri. Si addestra in ~10 min su ESC-50 con una singola RTX 4090. Accuratezza oltre l'80%.

### Passo 5: fai fine-tuning di un transformer audio pre-addestrato (mostrato AST)

```python
from transformers import ASTFeatureExtractor, ASTForAudioClassification

ext = ASTFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
model = ASTForAudioClassification.from_pretrained(
    "MIT/ast-finetuned-audioset-10-10-0.4593",
    num_labels=50,
    ignore_mismatched_sizes=True,
)

inputs = ext(audio, sampling_rate=16000, return_tensors="pt")
logits = model(**inputs).logits
```

L'esempio fa fine-tuning di AST dall'Hub. BEATs, il default del 2026, non è sull'Hub di Hugging Face: scarica un checkpoint dalla [release BEATs in microsoft/unilm](https://github.com/microsoft/unilm/tree/master/beats) e caricalo con le classi `BEATs` e `BEATsConfig` di quel repo; il ciclo di fine-tuning mantiene la stessa forma.

## Usalo

Lo stack del 2026:

| Situazione | Parti da |
|-----------|-----------|
| Dataset minuscolo (<1000 clip) | k-NN sulle medie MFCC (la tua baseline) + audio augmentation |
| Dataset medio (1K–100K) | Fine-tuning di BEATs o AST |
| Dataset grande (>100K) | Addestra da zero o fai fine-tuning dell'encoder di Whisper |
| Tempo reale, edge | CNN a 40 MFCC, quantizzata a int8 (stile KWS) |
| Multi-etichetta (AudioSet) | BEATs-iter3 con loss BCE + mixup + SpecAugment |
| Identificazione della lingua | MMS-LID, baseline SpeechBrain VoxLingua107 |

Regola decisionale: **parti da un backbone congelato, non da un modello nuovo**. Fare fine-tuning della testa di BEATs ti porta al 95% dello SOTA in ore, non in settimane.

## Mettilo in produzione

Salva come `outputs/skill-classifier-designer.md`. Scegli architettura, augmentation, strategia di bilanciamento delle classi e metrica di valutazione per un dato compito di classificazione audio.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Addestra la baseline k-NN MFCC su un dataset sintetico a 4 classi (toni puri a diverse altezze). Riporta la matrice di confusione.
2. **Medio.** Sostituisci `summarize` con [media, var, skew, curtosi]. Il pooling a 4 momenti batte media+var sullo stesso dataset sintetico?
3. **Difficile.** Usando `torchaudio`, addestra una CNN 2D sul fold 1 di ESC-50. Riporta l'accuratezza in cross-validation a 5 fold. Aggiungi SpecAugment (time mask = 20, freq mask = 10) e riporta la differenza.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| AudioSet | L'ImageNet dell'audio | Dataset di Google da 2M di clip YouTube, 632 classi, con etichette deboli. |
| ESC-50 | Piccolo benchmark di classificazione | 50 classi × 40 clip di suoni ambientali. |
| AST | Audio Spectrogram Transformer | ViT su patch di log-mel; SOTA del 2021. |
| BEATs | Audio auto-supervisionato | Modello Microsoft, iter3 guida AudioSet al 2026. |
| Mixup | Augmentation a coppie | `x = λ·x1 + (1-λ)·x2; y = λ·y1 + (1-λ)·y2`. |
| SpecAugment | Augmentation basata su maschere | Azzera bande casuali di tempo e frequenza dello spettrogramma. |
| mAP | Metrica multi-etichetta principale | Mean average precision su classi e soglie. |

## Letture consigliate

- [Gong, Chung, Glass (2021). AST: Audio Spectrogram Transformer](https://arxiv.org/abs/2104.01778) — l'architettura di riferimento dal 2021 al 2024.
- [Chen et al. (2022, rev. 2024). BEATs: Audio Pre-Training with Acoustic Tokenizers](https://arxiv.org/abs/2212.09058) — il default dal 2024 in poi.
- [Park et al. (2019). SpecAugment](https://arxiv.org/abs/1904.08779) — la augmentation audio dominante.
- [Piczak (2015). ESC-50 dataset](https://github.com/karolpiczak/ESC-50) — benchmark a 50 classi che sopravvive.
- [Gemmeke et al. (2017). AudioSet](https://research.google.com/audioset/) — tassonomia YouTube a 632 classi; ancora il gold standard.
