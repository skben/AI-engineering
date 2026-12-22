# Spettrogrammi, scala mel e feature audio

> Uno spettrogramma mel è un'immagine del suono: il tempo su un asse, la frequenza sull'altro, con i bin di frequenza distribuiti sulla scala mel per rispecchiare come le persone percepiscono l'altezza dei suoni. Gli spettrogrammi log-mel sono il frontend fisso più comune per i modelli di voce e audio, anche se alcuni modelli imparano direttamente dalla forma d'onda grezza, quindi il frontend deve corrispondere al modello che alimenti. In questa lezione costruisci da zero la STFT, il filterbank mel, le feature log-mel e gli MFCC.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 01 (Audio Fundamentals)
**Time:** ~45 minutes

## Il problema

Prendi una clip di 10 secondi a 16 kHz. Sono 160,000 float, tutti in `[-1, 1]`, quasi perfettamente scorrelati dall'etichetta "cane che abbaia" o dalla parola "gatto". La forma d'onda grezza contiene l'informazione, ma in una forma che il modello non riesce a estrarre facilmente. Due fonemi identici pronunciati a 100 ms di distanza hanno campioni grezzi completamente diversi.

Uno spettrogramma risolve il problema. Comprime il dettaglio temporale dove la percezione umana lo ignora (jitter di microsecondi) e preserva la struttura dove la percezione presta attenzione (quali frequenze sono energetiche, su finestre temporali di ~10–25 ms).

Gli spettrogrammi mel vanno oltre. Gli esseri umani percepiscono l'altezza in modo logaritmico: 100 Hz contro 200 Hz suona "alla stessa distanza" di 1000 Hz contro 2000 Hz. La scala mel deforma l'asse delle frequenze per adeguarsi. Uno spettrogramma in scala mel è la singola feature più importante nel ML vocale dal 2010 al 2026.

## Il concetto

![Waveform to STFT to mel spectrogram to MFCC ladder](../assets/mel-features.svg)

**STFT (Short-Time Fourier Transform).** Taglia la forma d'onda in frame sovrapposti (tipico: finestra di 25 ms, hop di 10 ms = 400 campioni / 160 campioni a 16 kHz). Moltiplica ogni frame per una funzione finestra (Hann è il default; Hamming ha un compromesso leggermente diverso). Applica la FFT a ogni frame. Impila gli spettri di modulo in una matrice di forma `(n_frames, n_freq_bins)`. Quello è il tuo spettrogramma.

**Log-modulo.** I moduli grezzi coprono 5-6 ordini di grandezza. Prendi `log(|X| + 1e-6)` o `20 * log10(|X|)` per comprimere la gamma dinamica. Ogni pipeline di produzione usa il log-modulo, non il modulo grezzo.

**Scala mel.** La frequenza `f` in Hz corrisponde al mel `m` tramite $m = 2595 \cdot \log_{10}(1 + f / 700)$. La mappatura è approssimativamente lineare sotto 1 kHz e approssimativamente logaritmica sopra. 80 bin mel che coprono 0–8 kHz sono l'input standard per l'ASR.

**Filterbank mel.** Un insieme di filtri triangolari equispaziati sulla scala mel. Ogni filtro è una somma pesata di bin FFT adiacenti. Moltiplicando il modulo della STFT per la matrice del filterbank si ottiene lo spettrogramma mel con un solo matmul.

**Spettrogramma log-mel.** `log(mel_spec + 1e-10)`. L'input di Whisper. L'input di Parakeet. L'input di SeamlessM4T. Il frontend audio universale del 2026.

**MFCC.** Prendi lo spettrogramma log-mel, applica una DCT (tipo II), tieni i primi 13 coefficienti. Decorrela le feature e comprime ulteriormente. Feature dominante fino al 2015 circa, quando CNN/Transformer sui log-mel grezzi li hanno raggiunti. Ancora usati nel riconoscimento del parlante (x-vector, ECAPA).

**Compromesso di risoluzione.** FFT più grande = migliore risoluzione in frequenza ma peggiore risoluzione temporale. 25 ms / 10 ms è il default dell'audio ML; 50 ms / 12.5 ms per la musica; 5 ms / 2 ms per il rilevamento di transienti (colpi di batteria, plosive).

```figure
spectrogram-window
```

## Costruiscilo

### Passo 1: dividi in frame la forma d'onda

```python
def frame(signal, frame_len, hop):
    n = 1 + (len(signal) - frame_len) // hop
    return [signal[i * hop : i * hop + frame_len] for i in range(n)]
```

Una clip di 10 secondi a 16 kHz con `frame_len=400, hop=160` produce 998 frame.

### Passo 2: finestra di Hann

```python
import math

def hann(N):
    return [0.5 * (1 - math.cos(2 * math.pi * n / (N - 1))) for n in range(N)]
```

Moltiplica elemento per elemento prima della FFT. Elimina la dispersione spettrale causata dal troncamento a estremi non nulli.

### Passo 3: modulo della STFT

```python
def stft_magnitude(signal, frame_len=400, hop=160):
    win = hann(frame_len)
    frames = frame(signal, frame_len, hop)
    return [magnitudes(dft([w * s for w, s in zip(win, f)])) for f in frames]
```

In produzione si usa `torch.stft` o `librosa.stft` (basate su FFT, vettorizzate). Il ciclo qui è didattico; gira su clip brevi in `code/main.py`.

### Passo 4: filterbank mel

```python
def hz_to_mel(f):
    return 2595.0 * math.log10(1.0 + f / 700.0)

def mel_to_hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1)

def mel_filterbank(n_mels, n_fft, sr, fmin=0, fmax=None):
    fmax = fmax or sr / 2
    mels = [hz_to_mel(fmin) + (hz_to_mel(fmax) - hz_to_mel(fmin)) * i / (n_mels + 1)
            for i in range(n_mels + 2)]
    hzs = [mel_to_hz(m) for m in mels]
    bins = [int(h * n_fft / sr) for h in hzs]
    fb = [[0.0] * (n_fft // 2 + 1) for _ in range(n_mels)]
    for m in range(n_mels):
        for k in range(bins[m], bins[m + 1]):
            fb[m][k] = (k - bins[m]) / max(1, bins[m + 1] - bins[m])
        for k in range(bins[m + 1], bins[m + 2]):
            fb[m][k] = (bins[m + 2] - k) / max(1, bins[m + 2] - bins[m + 1])
    return fb
```

80 mel che coprono 0–8 kHz con `n_fft=400` danno una matrice `(80, 201)`. Moltiplica il modulo della STFT `(n_frames, 201)` per la trasposta per ottenere lo spettrogramma mel `(n_frames, 80)`.

### Passo 5: log-mel

```python
def log_mel(mel_spec, eps=1e-10):
    return [[math.log(max(v, eps)) for v in frame] for frame in mel_spec]
```

Alternative comuni: `librosa.power_to_db` (dB normalizzati rispetto a un riferimento), `10 * log10(power + eps)`. Whisper usa una routine più elaborata di clip + normalizzazione (vedi `log_mel_spectrogram` di Whisper).

### Passo 6: MFCC

```python
def dct_ii(x, n_coeffs):
    N = len(x)
    return [
        sum(x[n] * math.cos(math.pi * k * (2 * n + 1) / (2 * N)) for n in range(N))
        for k in range(n_coeffs)
    ]
```

Applica la DCT a ogni frame log-mel, tieni i primi 13 coefficienti. Quella è la tua matrice MFCC. Il primo coefficiente di solito viene scartato (codifica l'energia complessiva).

## Usalo

Lo stack del 2026:

| Compito | Feature |
|------|----------|
| ASR (Whisper, Parakeet, SeamlessM4T) | 80 log-mel, hop di 10 ms, finestra di 25 ms |
| Modello acustico TTS (VITS, F5-TTS, Kokoro) | 80 mel, hop di 5–12 ms per un controllo temporale fine |
| Classificazione audio (AST, PANNs, BEATs) | 128 log-mel, hop di 10 ms |
| Embedding del parlante (ECAPA-TDNN, WavLM) | 80 log-mel o SSL su forma d'onda grezza |
| Musica (MusicGen, Stable Audio 2) | Token discreti EnCodec (non mel) |
| Keyword spotting | 40 MFCC per dispositivi minuscoli |

Regola pratica: **se non lavori sulla musica, parti da 80 log-mel.** L'onere della prova spetta a qualsiasi deviazione.

## Insidie che ancora arrivano in produzione nel 2026

- **Numero di mel non corrispondente.** Addestramento con 80 mel, inferenza con 128 mel. Fallimento silenzioso. Registra la forma delle feature a entrambe le estremità.
- **Frequenza di campionamento non corrispondente a monte.** I mel calcolati a 22.05 kHz sono diversi da quelli a 16 kHz. Correggi la SR *prima* di estrarre le feature.
- **dB vs log.** Whisper si aspetta log-mel, non dB-mel. Alcune pipeline HF lo rilevano in automatico; il tuo codice personalizzato no.
- **Deriva della normalizzazione.** Normalizzazione per enunciato durante l'addestramento, normalizzazione globale durante l'inferenza. Bug di produzione che raddoppia il WER.
- **Perdite dal padding.** Aggiungere zeri alla fine di una clip produce uno spettro piatto nei frame finali. Fai il padding in modo simmetrico o per replica.

## Mettilo in produzione

Salva come `outputs/skill-feature-extractor.md`. La skill sceglie il tipo di feature, il numero di mel, frame/hop e la normalizzazione per un dato modello target.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Sintetizza un chirp (frequenza spazzata da 200 a 4000 Hz) e stampa il bin mel con argmax per ogni frame. Traccia il grafico (facoltativo) e verifica che corrisponda alla spazzata.
2. **Medio.** Riesegui con `n_mels` in `{40, 80, 128}` e `frame_len` in `{200, 400, 800}`. Misura la larghezza di banda del picco netto lungo l'asse del tempo. Quale combinazione risolve meglio il chirp?
3. **Difficile.** Implementa `power_to_db` e confronta l'accuratezza ASR di un piccolo classificatore CNN su AudioMNIST usando (a) log-mel grezzo, (b) dB-mel con `ref=max`, (c) MFCC-13 + delta + delta-delta. Riporta l'accuratezza top-1.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Frame | Una fetta | Blocco di 25 ms di forma d'onda dato in pasto a una FFT. |
| Hop | Passo | Campioni tra frame consecutivi; 10 ms è il default per l'ASR. |
| Finestra | La cosa Hann/Hamming | Moltiplicatore punto a punto che porta a zero i bordi del frame. |
| STFT | Generatore di spettrogrammi | FFT con frame e finestra; produce una matrice tempo × frequenza. |
| Mel | Frequenza deformata | Scala di percezione logaritmica; `m = 2595·log10(1 + f/700)`. |
| Filterbank | La matrice | Filtri triangolari che proiettano la STFT sui bin mel. |
| Log-mel | L'input di Whisper | `log(mel_spec + eps)`; standardizzato nel 2026. |
| MFCC | Feature della vecchia scuola | DCT del log-mel; 13 coefficienti, decorrelati. |

## Letture consigliate

- [Davis, Mermelstein (1980). Comparison of parametric representations for monosyllabic word recognition](https://ieeexplore.ieee.org/document/1163420) — il paper sugli MFCC.
- [Stevens, Volkmann, Newman (1937). A Scale for the Measurement of the Psychological Magnitude Pitch](https://pubs.aip.org/asa/jasa/article-abstract/8/3/185/735757/) — la scala mel originale.
- [OpenAI — Whisper source, log_mel_spectrogram](https://github.com/openai/whisper/blob/main/whisper/audio.py) — leggi l'implementazione di riferimento.
- [librosa feature extraction docs](https://librosa.org/doc/latest/api/feature.html) — riferimento per `mfcc`, `melspectrogram` e hop/finestra.
- [NVIDIA NeMo — audio preprocessing](https://docs.nvidia.com/deeplearning/nemo/user-guide/docs/en/main/asr/asr_all.html#featurizers) — pipeline su scala di produzione per i modelli Parakeet + Canary.
