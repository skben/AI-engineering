# Fondamenti dell'audio — Forme d'onda, campionamento, trasformata di Fourier

> Le forme d'onda sono il segnale grezzo. Gli spettrogrammi sono la rappresentazione. Le feature mel sono la forma adatta al ML. Ogni pipeline moderna di ASR e TTS percorre questa scala, e il primo gradino è capire campionamento e Fourier.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1 · 06 (Vectors & Matrices), Phase 1 · 14 (Probability Distributions)
**Time:** ~45 minutes

## Il problema

Un microfono produce un segnale di pressione in funzione del tempo. La tua rete neurale consuma tensori. Tra i due sta una pila di convenzioni che, se violate, producono bug silenziosi: il modello si addestra bene ma il WER raddoppia, oppure il TTS rilascia un sibilo, oppure un sistema di clonazione vocale memorizza il microfono invece del parlante.

Ogni bug nei sistemi vocali si riconduce a una di queste tre domande:

1. A quale frequenza di campionamento sono stati registrati i dati, e cosa si aspetta il modello?
2. Il segnale è soggetto ad aliasing?
3. Stai operando sui campioni grezzi o su una rappresentazione in frequenza?

Se le risolvi bene, il resto della Phase 6 diventa gestibile. Se le sbagli, anche Whisper-Large-v4 produce spazzatura.

## Il concetto

![Waveform, sampling, DFT, and frequency bins visualized](../assets/audio-fundamentals.svg)

**Forma d'onda.** Un array monodimensionale di float in `[-1.0, 1.0]`. Indicizzato per numero di campione. Per convertire in secondi, dividi per la frequenza di campionamento: `t = n / sr`. Una clip di 10 secondi a 16 kHz è un array di 160,000 float.

**Frequenza di campionamento (sr).** Quanti campioni al secondo. Frequenze comuni nel 2026:

| Frequenza | Uso |
|------|-----|
| 8 kHz | Telefonia, VOIP legacy. Nyquist a 4 kHz elimina le consonanti. Evitala per l'ASR. |
| 16 kHz | Standard per l'ASR. Whisper, Parakeet, SeamlessM4T v2 usano tutti 16 kHz. |
| 22.05 kHz | Addestramento di vocoder TTS per modelli più vecchi. |
| 24 kHz | TTS moderno (Kokoro, F5-TTS, xTTS v2). |
| 44.1 kHz | Audio CD, musica. |
| 48 kHz | Cinema, audio professionale, TTS ad alta fedeltà (VALL-E 2, NaturalSpeech 3). |

**Nyquist-Shannon.** Una frequenza di campionamento `sr` può rappresentare senza ambiguità le frequenze fino a `sr/2`. Il limite `sr/2` è la *frequenza di Nyquist*. L'energia oltre Nyquist subisce *aliasing*: viene ripiegata sulle frequenze più basse e corrompe il segnale. Applica sempre un filtro passa-basso prima del downsampling.

**Profondità in bit.** Il PCM a 16 bit (int16 con segno, intervallo ±32,767) è il formato di scambio universale. 24 bit per la musica, float a 32 bit per il DSP interno. Librerie come `soundfile` leggono int16 ma espongono array float32 in `[-1, 1]`.

**Trasformata di Fourier.** Ogni segnale finito è una somma di sinusoidi a frequenze diverse. La Discrete Fourier Transform (DFT) calcola, per `N` campioni, `N` coefficienti complessi, uno per ogni bin di frequenza. Il `bin k` corrisponde alla frequenza `k · sr / N` Hz. Il modulo è l'ampiezza a quella frequenza, l'angolo è la fase.

**FFT.** Fast Fourier Transform: un algoritmo `O(N log N)` per la DFT quando `N` è una potenza di 2. Ogni libreria audio usa la FFT sotto il cofano. Una FFT da 1024 campioni a 16 kHz dà 512 bin di frequenza utilizzabili che coprono 0–8 kHz con risoluzione di 15.6 Hz.

**Framing + finestra.** Non applichiamo la FFT a un'intera clip. La tagliamo in *frame* sovrapposti (tipicamente 25 ms con hop di 10 ms), moltiplichiamo ogni frame per una funzione finestra (Hann, Hamming) per eliminare le discontinuità ai bordi, poi applichiamo la FFT a ciascun frame. Questa è la Short-Time Fourier Transform (STFT). La lezione 02 riparte da qui.

```figure
mel-scale
```

## Costruiscilo

### Passo 1: leggi una clip e traccia la forma d'onda

`code/main.py` usa solo il modulo `wave` della stdlib per mantenere la demo senza dipendenze. In produzione userai `soundfile` o `torchaudio.load` (entrambi restituiscono tuple `(waveform, sr)`):

```python
import soundfile as sf
waveform, sr = sf.read("clip.wav", dtype="float32")  # shape (T,), sr=int
```

### Passo 2: sintetizza un'onda sinusoidale dai primi principi

```python
import math

def sine(freq_hz, sr, seconds, amp=0.5):
    n = int(sr * seconds)
    return [amp * math.sin(2 * math.pi * freq_hz * i / sr) for i in range(n)]
```

Una sinusoide a 440 Hz (il La di concerto) a 16 kHz per 1 secondo è fatta di 16,000 float. Scrivila con `wave.open(..., "wb")` usando la codifica PCM a 16 bit.

### Passo 3: calcola la DFT a mano

```python
def dft(x):
    N = len(x)
    out = []
    for k in range(N):
        re = sum(x[n] * math.cos(-2 * math.pi * k * n / N) for n in range(N))
        im = sum(x[n] * math.sin(-2 * math.pi * k * n / N) for n in range(N))
        out.append((re, im))
    return out
```

`O(N²)`: va bene per `N=256` per confermare la correttezza, inutile per l'audio reale. Il codice reale chiama `numpy.fft.rfft` o `torch.fft.rfft`.

### Passo 4: trova la frequenza dominante

L'indice del picco di modulo `k_star` corrisponde alla frequenza `k_star * sr / N`. Eseguendolo sulla sinusoide a 440 Hz dovresti ottenere un picco al bin `440 * N / sr`.

### Passo 5: mostra l'aliasing

Campiona una sinusoide a 7 kHz a 10 kHz (Nyquist = 5 kHz). Il tono a 7 kHz è sopra Nyquist e si ripiega a `10 − 7 = 3 kHz`. Il picco della FFT appare a 3 kHz. È la classica demo di aliasing e il motivo per cui ogni DAC/ADC include un filtro passa-basso brick-wall.

## Usalo

Lo stack che metterai davvero in produzione nel 2026:

| Compito | Libreria | Perché |
|------|---------|-----|
| Leggere/scrivere WAV/FLAC/OGG | `soundfile` (wrapper di libsndfile) | Il più veloce, stabile, restituisce float32. |
| Ricampionare | `torchaudio.transforms.Resample` o `librosa.resample` | Anti-aliasing corretto già integrato. |
| STFT / Mel | `torchaudio` o `librosa` | Adatte alla GPU; ecosistema PyTorch. |
| Streaming in tempo reale | `sounddevice` o `pyaudio` | Binding PortAudio multipiattaforma. |
| Ispezionare un file | `ffprobe` o `soxi` | CLI, veloce, riporta sr/canali/codec. |

Regola decisionale: **allinea la frequenza di campionamento prima di qualunque altra cosa**. Whisper si aspetta float32 mono a 16 kHz. Passagli stereo a 44.1 kHz e otterrai spazzatura che sembra un bug del modello.

## Mettilo in produzione

Salva come `outputs/skill-audio-loader.md`. La skill ti aiuta a verificare che l'input audio corrisponda alle aspettative del modello a valle e a ricampionare correttamente quando non è così.

## Esercizi

1. **Facile.** Sintetizza un mix di 1 secondo di 220 Hz + 440 Hz + 880 Hz a 16 kHz. Esegui la DFT. Conferma tre picchi nei bin attesi.
2. **Medio.** Registra un WAV di 3 secondi della tua voce a 48 kHz. Riduci a 16 kHz usando `torchaudio.transforms.Resample` (con anti-aliasing), poi a 16 kHz con decimazione ingenua (un campione ogni tre). Applica la FFT a entrambi. Dove compare l'aliasing?
3. **Difficile.** Costruisci la STFT da zero usando solo `math` e la DFT del Passo 3. Dimensione del frame 400, hop 160, finestra di Hann. Traccia i moduli con `matplotlib.pyplot.imshow`. Questo è lo spettrogramma della lezione 02.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Frequenza di campionamento | Quanti campioni al secondo | Frequenza in Hz con cui l'ADC misura il segnale. |
| Nyquist | La frequenza massima rappresentabile | `sr/2`; l'energia oltre questo limite subisce aliasing verso il basso. |
| Profondità in bit | Risoluzione di ogni campione | `int16` = 65,536 livelli; `float32` = precisione a 24 bit in `[-1, 1]`. |
| DFT | La trasformata di Fourier per sequenze | `N` campioni → `N` coefficienti di frequenza complessi. |
| FFT | La DFT veloce | Algoritmo `O(N log N)` che richiede `N` potenza di 2. |
| Bin | Colonna di frequenza | `k · sr / N` Hz; risoluzione = `sr / N`. |
| STFT | Lo spettrogramma sotto il cofano | FFT con frame e finestra nel tempo. |
| Aliasing | Strani fantasmi di frequenza | Energia oltre Nyquist che si specchia sui bin più bassi. |

## Letture consigliate

- [Shannon (1949). Communication in the Presence of Noise](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) — il paper dietro il teorema del campionamento.
- [Smith — The Scientist and Engineer's Guide to Digital Signal Processing](https://www.dspguide.com/ch8.htm) — testo gratuito e canonico di DSP.
- [librosa docs — audio primer](https://librosa.org/doc/latest/auto_tutorials/index.html) — guida pratica con codice.
- [Heinrich Kuttruff — Room Acoustics (6th ed.)](https://www.taylorfrancis.com/books/mono/10.1201/9781315372150/room-acoustics-heinrich-kuttruff) — riferimento sul perché l'audio reale non è una sinusoide pulita.
- [Steve Eddins — FFT Interpretation notebook](https://blogs.mathworks.com/steve/2020/03/30/fft-spectrum-and-spectral-densities/) — l'intuizione sui bin di frequenza chiarita in 10 minuti.
