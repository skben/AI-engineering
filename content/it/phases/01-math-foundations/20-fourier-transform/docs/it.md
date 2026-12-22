# La trasformata di Fourier

> Ogni segnale è una somma di onde sinusoidali. La trasformata di Fourier ti dice quali.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lessons 01-04, 19 (complex numbers)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare la DFT da zero e verificarla rispetto alla FFT di Cooley-Tukey, che costa $O(N \log N)$
- Interpretare i coefficienti di frequenza: estrarre ampiezza, fase e spettro di potenza da un segnale
- Applicare il teorema di convoluzione per eseguire la convoluzione tramite moltiplicazione nel dominio della FFT
- Collegare la scomposizione in frequenze di Fourier agli encoding posizionali dei transformer e ai layer di convoluzione delle CNN

## Il problema

Una registrazione audio è una sequenza di misure di pressione nel tempo. Il prezzo di un'azione è una sequenza di valori nell'arco dei giorni. Un'immagine è una griglia di intensità di pixel nello spazio. Tutti questi sono dati nel dominio del tempo (o nel dominio dello spazio). Vedi valori che cambiano lungo un qualche indice.

Ma molti schemi sono invisibili nel dominio del tempo. Questo segnale audio è un tono puro o un accordo? Questo prezzo ha un ciclo settimanale? Questa immagine ha una texture che si ripete? Sono domande sul contenuto in frequenza, e il dominio del tempo lo nasconde.

La trasformata di Fourier converte i dati dal dominio del tempo al dominio della frequenza. Prende un segnale e lo scompone in onde sinusoidali di frequenze diverse. Ogni onda ha un'ampiezza (quanto è forte) e una fase (da dove parte). La trasformata di Fourier ti dà entrambe.

Questo conta per il ML perché il pensiero nel dominio della frequenza compare ovunque. Le reti neurali convoluzionali eseguono la convoluzione, che nel dominio della frequenza è una moltiplicazione. Gli encoding posizionali dei transformer usano la scomposizione in frequenze per rappresentare la posizione. I modelli audio (riconoscimento vocale, generazione musicale) operano su spettrogrammi, cioè rappresentazioni in frequenza del suono. I modelli di serie temporali cercano schemi periodici. Capire la trasformata di Fourier ti dà il vocabolario per lavorare con tutto questo.

## Il concetto

### La definizione di DFT

Dati $N$ campioni $x[0], x[1], \ldots, x[N-1]$, la Trasformata di Fourier Discreta (DFT) produce $N$ coefficienti di frequenza $X[0], X[1], \ldots, X[N-1]$:

```math
X[k] = \sum_{n=0}^{N-1} x[n] \, e^{-2\pi i k n/N} \qquad \text{for } k = 0, 1, \ldots, N-1
```

Ogni $X[k]$ è un numero complesso. Il suo modulo $\lvert X[k] \rvert$ è proporzionale all'ampiezza della frequenza $k$. Senza normalizzazione, una sinusoide reale di ampiezza $A$ che cade esattamente sul bin $k$ dà $\lvert X[k] \rvert = AN/2$, quindi dividi per $N/2$ per leggere l'ampiezza. La sua fase $\angle X[k]$ ti dice lo sfasamento di quella frequenza.

L'idea chiave: $e^{-2\pi i k n/N}$ è un fasore rotante alla frequenza $k$. La DFT calcola la correlazione tra il segnale e ciascuna delle $N$ frequenze equispaziate. Se il segnale contiene energia alla frequenza $k$, la correlazione è grande. Altrimenti è vicina a zero.

### Cosa significa ogni coefficiente

**$X[0]$: la componente DC.** È la somma di tutti i campioni, proporzionale alla media. Rappresenta lo scostamento costante (a frequenza zero) del segnale.

```math
X[0] = \sum_{n=0}^{N-1} x[n] \, e^0 = \text{sum of all samples}
```

**$X[k]$ per $1 \le k \le N/2$: frequenze positive.** $X[k]$ rappresenta la frequenza di $k$ cicli ogni $N$ campioni. Un $k$ più alto significa una frequenza più alta (oscillazione più veloce).

**$X[N/2]$: la frequenza di Nyquist.** La frequenza più alta che puoi rappresentare con $N$ campioni. Oltre, si ha aliasing: le alte frequenze si spacciano per basse.

**$X[k]$ per $N/2 < k < N$: frequenze negative.** Per i segnali a valori reali, $X[N-k] = \overline{X[k]}$. Le frequenze negative sono immagini speculari di quelle positive. Per questo l'informazione utile sta nei primi $N/2 + 1$ coefficienti.

### DFT inversa

La DFT inversa ricostruisce il segnale originale a partire dai suoi coefficienti di frequenza:

```math
x[n] = \frac{1}{N} \sum_{k=0}^{N-1} X[k] \, e^{2\pi i k n/N} \qquad \text{for } n = 0, 1, \ldots, N-1
```

Le uniche differenze rispetto alla DFT diretta: il segno nell'esponente è positivo (non negativo) e c'è un fattore di normalizzazione $1/N$.

La DFT inversa è una ricostruzione perfetta. Non si perde alcuna informazione. Puoi passare dal dominio del tempo al dominio della frequenza e tornare indietro senza alcun errore. La DFT è un cambio di base: riesprime la stessa informazione in un diverso sistema di coordinate.

### La FFT: renderla veloce

La DFT così definita costa $O(N^2)$: per ciascuno degli $N$ coefficienti di output, sommi su $N$ campioni di input. Per $N$ = 1 milione sono $10^{12}$ operazioni.

La Fast Fourier Transform (FFT) calcola lo stesso risultato in $O(N \log N)$. Per $N$ = 1 milione sono circa 20 milioni di operazioni invece di mille miliardi. È ciò che rende pratica l'analisi in frequenza.

L'algoritmo di Cooley-Tukey (la FFT più comune) funziona con il divide et impera:

1. Dividi il segnale nei campioni con indice pari e in quelli con indice dispari.
2. Calcola ricorsivamente la DFT di ciascuna metà.
3. Combina le due DFT di dimensione dimezzata usando i "twiddle factor" $e^{-2\pi i k/N}$.

```math
\begin{aligned}
X[k] &= E[k] + e^{-2\pi i k/N} \, O[k] && \text{for } k = 0, \ldots, N/2 - 1 \\
X[k + N/2] &= E[k] - e^{-2\pi i k/N} \, O[k] && \text{for } k = 0, \ldots, N/2 - 1 \\[6pt]
\text{where } E &= \text{DFT of even-indexed samples} \\
O &= \text{DFT of odd-indexed samples}
\end{aligned}
```

Grazie alla simmetria, ogni livello di ricorsione fa un lavoro $O(N)$ e i livelli sono $\log_2(N)$. Totale: $O(N \log N)$.

```mermaid
graph TD
    subgraph "8-point FFT (Cooley-Tukey)"
        X["x[0..7]<br/>8 samples"] -->|"split even/odd"| E["Even: x[0,2,4,6]"]
        X -->|"split even/odd"| O["Odd: x[1,3,5,7]"]
        E -->|"4-pt FFT"| EK["E[0..3]"]
        O -->|"4-pt FFT"| OK["O[0..3]"]
        EK -->|"combine with twiddle factors"| XK["X[0..7]"]
        OK -->|"combine with twiddle factors"| XK
    end
    subgraph "Complexity"
        C1["DFT: O(N^2) = 64 multiplications"]
        C2["FFT: O(N log N) = 24 multiplications"]
    end
```

La FFT radix-2 costruita qui è più veloce quando la lunghezza del segnale è una potenza di 2. Ogni volta che un sottoproblema ha lunghezza dispari, ricade sulla semplice `dft`, quindi i segnali vengono spesso riempiti di zeri fino alla potenza di 2 successiva per velocità. Le FFT delle librerie, come `numpy.fft`, gestiscono qualsiasi lunghezza con algoritmi a radice mista, ma sono più veloci su lunghezze con fattori primi piccoli.

### Analisi spettrale

Lo **spettro di potenza** è $\lvert X[k] \rvert^2$, il modulo al quadrato di ciascun coefficiente di frequenza. Mostra quanta energia c'è a ogni frequenza.

Lo **spettro di fase** è $\angle X[k]$, lo sfasamento di ciascuna frequenza. Nella maggior parte dei compiti di analisi ti interessa lo spettro di potenza e ignori la fase.

```math
\begin{aligned}
\text{Power at frequency } k: \quad P[k] &= |X[k]|^2 = \mathop{\mathrm{Re}}(X[k])^2 + \mathop{\mathrm{Im}}(X[k])^2 \\
\text{Phase at frequency } k: \quad \phi[k] &= \mathop{\mathrm{atan2}}(\mathop{\mathrm{Im}}(X[k]), \mathop{\mathrm{Re}}(X[k]))
\end{aligned}
```

### Risoluzione in frequenza

La risoluzione in frequenza della DFT dipende dal numero di campioni $N$ e dalla frequenza di campionamento $f_s$.

```math
\begin{aligned}
\text{Frequency of bin } k: \quad & f_k = k \cdot f_s / N \\
\text{Frequency resolution:} \quad & \Delta f = f_s / N \\
\text{Maximum frequency:} \quad & f_{\max} = f_s / 2 \quad \text{(Nyquist)}
\end{aligned}
```

Per risolvere due frequenze vicine servono più campioni. Per catturare le alte frequenze serve una frequenza di campionamento più alta.

### Il teorema di convoluzione

È uno dei risultati più importanti dell'elaborazione dei segnali ed è direttamente rilevante per le CNN.

**La convoluzione nel dominio del tempo equivale alla moltiplicazione punto a punto nel dominio della frequenza.**

```math
\begin{aligned}
& x * h = \text{IFFT}(\text{FFT}(x) \cdot \text{FFT}(h)) \\[4pt]
& \text{where } * \text{ is convolution and } \cdot \text{ is element-wise multiplication}
\end{aligned}
```

Perché è importante:

- La convoluzione diretta di due segnali di lunghezza $N$ e $M$ richiede $O(NM)$ operazioni.
- La convoluzione basata su FFT richiede $O(N \log N)$: trasformi entrambi, moltiplichi, ritrasformi.
- Per kernel grandi, la convoluzione con FFT è molto più veloce.
- È esattamente ciò che avviene nei layer convoluzionali con campi recettivi ampi.

Nota: la DFT calcola la convoluzione circolare (il segnale si richiude su se stesso). Per la convoluzione lineare (senza richiusura), riempi di zeri entrambi i segnali fino alla lunghezza $N + M - 1$ prima del calcolo.

```mermaid
graph LR
    subgraph "Time Domain"
        TA["Signal x[n]"] -->|"convolve (slow: O(NM))"| TC["Output y[n]"]
        TB["Filter h[n]"] -->|"convolve"| TC
    end
    subgraph "Frequency Domain"
        FA["FFT(x)"] -->|"multiply (fast: O(N))"| FC["FFT(x) * FFT(h)"]
        FB["FFT(h)"] -->|"multiply"| FC
        FC -->|"IFFT"| FD["y[n]"]
    end
    TA -.->|"FFT"| FA
    TB -.->|"FFT"| FB
    FD -.->|"same result"| TC
```

### Windowing

La DFT presuppone che il segnale sia periodico: tratta gli $N$ campioni come un solo periodo di un segnale che si ripete all'infinito. Se il segnale non inizia e non finisce con lo stesso valore, si crea una discontinuità al confine, che compare come contenuto spurio ad alta frequenza. Si chiama spectral leakage (dispersione spettrale).

Il windowing riduce la dispersione portando il segnale a zero ai due estremi prima di calcolare la DFT.

Finestre comuni:

| Finestra | Forma | Larghezza del lobo principale | Livello dei lobi laterali | Caso d'uso |
|--------|-------|----------------|-----------------|----------|
| Rettangolare | Piatta (nessuna finestra) | La più stretta | Il più alto (-13 dB) | Quando il segnale è esattamente periodico in N campioni |
| Hann | Coseno rialzato | Moderata | Basso (-31 dB) | Analisi spettrale di uso generale |
| Hamming | Coseno modificato | Moderata | Più basso (-42 dB) | Elaborazione audio, analisi del parlato |
| Blackman | Triplo coseno | Ampia | Molto basso (-58 dB) | Quando la soppressione dei lobi laterali è critica |

```math
\begin{aligned}
\text{Hann window:} \quad & w[n] = 0.5 \left(1 - \cos\frac{2\pi n}{N-1}\right) \\
\text{Hamming window:} \quad & w[n] = 0.54 - 0.46 \cos\frac{2\pi n}{N-1}
\end{aligned}
```

Applica la finestra moltiplicandola elemento per elemento con il segnale prima della DFT: `X = DFT(x * w)`.

### Proprietà della DFT

| Proprietà | Dominio del tempo | Dominio della frequenza |
|----------|-------------|-----------------|
| Linearità | $ax + by$ | $aX + bY$ |
| Traslazione nel tempo | $x[n - k]$ | $X[f] e^{-2\pi i f k/N}$ |
| Traslazione in frequenza | $x[n] e^{2\pi i f_0 n/N}$ | $X[f - f_0]$ |
| Convoluzione | $x * h$ | $X \cdot H$ (punto a punto) |
| Moltiplicazione | $x \cdot h$ (punto a punto) | $X * H$ (convoluzione circolare, scalata di $1/N$) |
| Teorema di Parseval | $\sum \lvert x[n] \rvert^2$ | $\frac{1}{N} \sum \lvert X[k] \rvert^2$ |
| Simmetria coniugata (input reale) | $x[n]$ reale | $X[k] = \overline{X[N-k]}$ |

Il teorema di Parseval dice che l'energia totale è la stessa nei due domini. L'energia si conserva attraverso la trasformata.

### Collegamento con gli encoding posizionali

Il Transformer originale usa encoding posizionali sinusoidali:

```math
\begin{aligned}
PE(pos, 2i) &= \sin\left(pos / 10000^{2i/d_{\text{model}}}\right) \\
PE(pos, 2i+1) &= \cos\left(pos / 10000^{2i/d_{\text{model}}}\right)
\end{aligned}
```

Ogni coppia di dimensioni $(2i, 2i+1)$ oscilla a una frequenza diversa. Le frequenze sono spaziate geometricamente, dalle più alte (dimensioni 0,1) alle più basse (ultime dimensioni). Questo dà a ogni posizione uno schema unico attraverso tutte le bande di frequenza, in modo simile a come i coefficienti di Fourier identificano in modo univoco un segnale.

Le proprietà chiave che ne derivano:

- **Unicità:** Non esistono due posizioni con lo stesso encoding.
- **Valori limitati:** sin e cos stanno sempre in $[-1, 1]$.
- **Posizione relativa:** L'encoding della posizione $p+k$ si può esprimere come funzione lineare dell'encoding alla posizione $p$. Il modello può imparare a fare attenzione alle posizioni relative.

### Collegamento con le CNN

Un layer di convoluzione applica all'input un filtro appreso (kernel), facendolo scorrere sul segnale o sull'immagine. Matematicamente, questa è l'operazione di convoluzione.

Per il teorema di convoluzione, equivale a:
1. Fare la FFT dell'input
2. Fare la FFT del kernel
3. Moltiplicare nel dominio della frequenza
4. Fare la IFFT del risultato

Le implementazioni standard delle CNN usano la convoluzione diretta (più veloce per kernel piccoli 3x3). Ma per kernel grandi o convoluzione globale, gli approcci basati su FFT sono molto più veloci. Alcune architetture (come FNet) sostituiscono del tutto l'attenzione con la FFT, ottenendo un'accuratezza competitiva con complessità $O(N \log N)$ invece di $O(N^2)$.

### Spettrogrammi e Short-Time Fourier Transform

Una singola FFT ti dà il contenuto in frequenza dell'intero segnale, ma non dice nulla su quando quelle frequenze compaiono. Un chirp (un segnale la cui frequenza cresce nel tempo) e un accordo (tutte le frequenze presenti insieme) possono avere lo stesso spettro di modulo.

La Short-Time Fourier Transform (STFT) risolve il problema calcolando le FFT su finestre sovrapposte del segnale. Il risultato è uno spettrogramma: una rappresentazione 2D con il tempo su un asse e la frequenza sull'altro. L'intensità in ogni punto mostra l'energia a quella frequenza in quell'istante.

```
STFT procedure:
1. Choose a window size (e.g., 1024 samples)
2. Choose a hop size (e.g., 256 samples -- 75% overlap)
3. For each window position:
   a. Extract the windowed segment
   b. Apply a Hann/Hamming window
   c. Compute FFT
   d. Store the magnitude spectrum as one column of the spectrogram
```

Gli spettrogrammi sono la rappresentazione di input standard per i modelli di ML audio. I modelli di riconoscimento vocale (Whisper, DeepSpeech) operano su mel-spettrogrammi, cioè spettrogrammi con le frequenze mappate sulla scala mel, che corrisponde meglio alla percezione umana dell'altezza dei suoni.

### Aliasing

Se un segnale contiene frequenze sopra $f_s/2$ (la frequenza di Nyquist), il campionamento alla frequenza $f_s$ crea copie alias. Un segnale a 90 Hz campionato a 100 Hz appare identico a un segnale a 10 Hz. Dai soli campioni non c'è modo di distinguerli.

```
Example:
  True signal: 90 Hz sine wave
  Sampling rate: 100 Hz
  Apparent frequency: 100 - 90 = 10 Hz

  The samples from the 90 Hz signal at 100 Hz sampling rate
  are identical to the samples from a 10 Hz signal.
  No amount of math can recover the original 90 Hz.
```

Per questo i convertitori analogico-digitali includono filtri anti-aliasing che eliminano le frequenze sopra Nyquist prima del campionamento. Nel ML, l'aliasing compare quando si fa il downsampling delle feature map senza un adeguato filtraggio passa-basso: alcune architetture lo affrontano con layer di pooling anti-aliasing.

### Il zero-padding non aumenta la risoluzione

Un equivoco comune: riempire di zeri un segnale prima della FFT migliora la risoluzione in frequenza. Non è così. Il zero-padding interpola tra i bin di frequenza esistenti e ti dà uno spettro dall'aspetto più liscio. Ma non può rivelare dettagli in frequenza che non erano presenti nei campioni originali.

La vera risoluzione in frequenza dipende solo dal tempo di osservazione $T = N / f_s$. Per risolvere due frequenze separate da $\Delta f$ servono almeno $T = 1 / \Delta f$ secondi di dati. Nessuna quantità di zero-padding cambia questo limite fondamentale.

```figure
fourier-synthesis
```

## Costruiscilo

### Passo 1: DFT da zero

La DFT $O(N^2)$ segue direttamente dalla definizione.

```python
import math

class Complex:
    ...

def dft(x):
    N = len(x)
    result = []
    for k in range(N):
        total = Complex(0, 0)
        for n in range(N):
            angle = -2 * math.pi * k * n / N
            w = Complex(math.cos(angle), math.sin(angle))
            xn = x[n] if isinstance(x[n], Complex) else Complex(x[n])
            total = total + xn * w
        result.append(total)
    return result
```

### Passo 2: DFT inversa

Stessa struttura, esponente positivo, divisione per $N$.

```python
def idft(X):
    N = len(X)
    result = []
    for n in range(N):
        total = Complex(0, 0)
        for k in range(N):
            angle = 2 * math.pi * k * n / N
            w = Complex(math.cos(angle), math.sin(angle))
            total = total + X[k] * w
        result.append(Complex(total.real / N, total.imag / N))
    return result
```

### Passo 3: FFT (Cooley-Tukey)

La FFT ricorsiva richiede una lunghezza che sia una potenza di 2. Dividi in pari e dispari, ricorri, combina con i twiddle factor.

```python
def fft(x):
    N = len(x)
    if N <= 1:
        return [x[0] if isinstance(x[0], Complex) else Complex(x[0])]
    if N % 2 != 0:
        return dft(x)

    even = fft([x[i] for i in range(0, N, 2)])
    odd = fft([x[i] for i in range(1, N, 2)])

    result = [Complex(0)] * N
    for k in range(N // 2):
        angle = -2 * math.pi * k / N
        twiddle = Complex(math.cos(angle), math.sin(angle))
        t = twiddle * odd[k]
        result[k] = even[k] + t
        result[k + N // 2] = even[k] - t
    return result
```

### Passo 4: funzioni di supporto per l'analisi spettrale

```python
def power_spectrum(X):
    return [xk.real ** 2 + xk.imag ** 2 for xk in X]

def convolve_fft(x, h):
    N = len(x) + len(h) - 1
    padded_N = 1
    while padded_N < N:
        padded_N *= 2

    x_padded = x + [0.0] * (padded_N - len(x))
    h_padded = h + [0.0] * (padded_N - len(h))

    X = fft(x_padded)
    H = fft(h_padded)

    Y = [xk * hk for xk, hk in zip(X, H)]

    y = idft(Y)
    return [y[n].real for n in range(N)]
```

## Usalo

Per il lavoro vero, usa la FFT di numpy, che si appoggia a librerie C altamente ottimizzate.

```python
import numpy as np

signal = np.sin(2 * np.pi * 5 * np.arange(256) / 256)
spectrum = np.fft.fft(signal)
freqs = np.fft.fftfreq(256, d=1/256)

power = np.abs(spectrum) ** 2

positive_freqs = freqs[:len(freqs)//2]
positive_power = power[:len(power)//2]
```

Per il windowing e un'analisi spettrale più avanzata:

```python
from scipy.signal import windows, stft

window = windows.hann(256)
windowed = signal * window
spectrum = np.fft.fft(windowed)
```

Per la convoluzione:

```python
from scipy.signal import fftconvolve

result = fftconvolve(signal, kernel, mode='full')
```

Per gli spettrogrammi:

```python
from scipy.signal import stft

frequencies, times, Zxx = stft(signal, fs=sample_rate, nperseg=256)
spectrogram = np.abs(Zxx) ** 2
```

La matrice dello spettrogramma ha forma (n_frequencies, n_time_frames). Ogni colonna è lo spettro di potenza in una finestra temporale. È ciò che i modelli di ML audio ricevono in input.

## Mettilo in produzione

Esegui `code/fourier.py` per generare `outputs/prompt-spectral-analyzer.md`. La versione TypeScript, `code/fourier.ts`, scrive lo stesso file.

## Esercizi

1. **Identificazione di un tono puro.** Crea un segnale con una singola sinusoide a una frequenza sconosciuta (tra 1 e 50 Hz), campionato a 128 Hz per 1 secondo. Usa la tua DFT per identificare la frequenza. Verifica che la risposta corrisponda. Ora aggiungi rumore gaussiano con deviazione standard 0.5 e ripeti. Come influisce il rumore sullo spettro?

2. **Verifica FFT contro DFT.** Genera un segnale casuale di lunghezza 64. Calcola sia la DFT ($O(N^2){}$) sia la FFT. Verifica che tutti i coefficienti coincidano entro 1e-10. Misura i tempi delle due funzioni su segnali di lunghezza 256, 512, 1024 e 2048. Fai il grafico del rapporto tra il tempo della DFT e quello della FFT.

3. **Dimostrazione del teorema di convoluzione per esempio.** Crea il segnale x = [1, 2, 3, 4, 0, 0, 0, 0] e il filtro h = [1, 1, 1, 0, 0, 0, 0, 0]. Calcola la loro convoluzione circolare direttamente (ciclo annidato). Poi calcolala tramite FFT (trasforma, moltiplica, trasforma inversamente). Verifica che i risultati coincidano. Ora fai la convoluzione lineare con un opportuno zero-padding.

4. **Effetti del windowing.** Crea un segnale che sia la somma di due sinusoidi a 10 Hz e 12 Hz (molto vicine). Campiona a 128 Hz per 1 secondo. Calcola lo spettro di potenza senza finestra, con la finestra di Hann e con quella di Hamming. Quale finestra rende più facile distinguere i due picchi? Perché?

5. **Analisi dell'encoding posizionale.** Genera gli encoding posizionali sinusoidali per d_model = 128 e max_pos = 512. Per ogni coppia di posizioni $(p_1, p_2)$, calcola il prodotto scalare dei loro encoding. Mostra che il prodotto scalare dipende solo da $\lvert p_1 - p_2 \rvert$, non dalle posizioni assolute. Cosa succede al prodotto scalare al crescere della distanza?

### Suggerimenti

**Esercizio 1.** Con 128 campioni in 1 secondo, il bin $k$ corrisponde a $k$ Hz, quindi per una frequenza intera l'indice del valore massimo tra i bin da 1 a 63 è la frequenza. Scegli un numero intero di hertz. Una frequenza tra due bin si diffonde nei bin vicini e il picco ti dà solo il bin più vicino. Usa `generate_signal` e `magnitude_spectrum`. Dopo aver aggiunto il rumore, controlla che il picco sia ancora nello stesso bin mentre gli altri bin salgono.

**Esercizio 2.** Usa una lunghezza che sia una potenza di due, perché `fft` divide il segnale a metà. Controlla `max(abs(a - b))` su tutti i coefficienti. Il rapporto dei tempi dovrebbe crescere all'incirca come $N / \log_2 N$.

**Esercizio 3.** Per la convoluzione circolare, calcola a mano $y[n] = \sum_k h[k] x[(n-k) \bmod 8]$ per $n$ = 0, 1 e 2, e confronta i primi tre valori di `convolve_direct` e `convolve_fft`. La convoluzione lineare ha lunghezza 4 + 3 - 1 = 6, quindi controlla prima se la lunghezza 8 è già sufficiente.

**Esercizio 4.** Usa `hann_window`, `hamming_window`, `apply_window` e `power_spectrum`, e conta i picchi separati tra 9 e 13 Hz. Sia 10 Hz sia 12 Hz completano cicli interi in 1 secondo, quindi nessuna finestra potrebbe sembrare la migliore. Ripeti con 10.5 Hz e 12.5 Hz per vedere la dispersione che le finestre riducono.

**Esercizio 5.** Calcola ogni encoding con `positional_encoding(pos, 128)`. Confronta il prodotto scalare per le posizioni (0, 10) con quello per (100, 110): i due valori devono coincidere entro circa 1e-10. Poi fai il grafico del prodotto scalare in funzione di $\lvert p_1 - p_2 \rvert$ per un $p_1$ fisso.

## Termini chiave

| Termine | Cosa significa |
|------|---------------|
| DFT (Discrete Fourier Transform) | Converte $N$ campioni nel dominio del tempo in $N$ coefficienti nel dominio della frequenza. Ogni coefficiente è la correlazione con una sinusoide complessa a quella frequenza |
| FFT (Fast Fourier Transform) | Un algoritmo $O(N \log N)$ per calcolare la DFT. L'algoritmo di Cooley-Tukey divide ricorsivamente gli indici pari e dispari |
| DFT inversa | Ricostruisce il segnale nel dominio del tempo dai coefficienti di frequenza. Stessa formula della DFT con il segno dell'esponente invertito e scala $1/N$ |
| Bin di frequenza | Ogni indice $k$ nell'output della DFT rappresenta la frequenza $k f_s/N$ Hz. Il "bin" è lo slot di frequenza discreto |
| Componente DC | $X[0]$, il coefficiente a frequenza zero. Proporzionale alla media del segnale |
| Frequenza di Nyquist | $f_s/2$, la frequenza massima rappresentabile alla frequenza di campionamento $f_s$. Le frequenze oltre questo valore vanno in alias |
| Spettro di potenza | $\lvert X[k] \rvert^2$, il modulo al quadrato di ciascun coefficiente di frequenza. Mostra la distribuzione dell'energia tra le frequenze |
| Spettro di fase | $\angle X[k]$, lo sfasamento di ciascuna componente di frequenza. Spesso ignorato nell'analisi |
| Spectral leakage | Contenuto in frequenza spurio causato dal trattare un segnale non periodico come periodico. Ridotto dal windowing |
| Funzione finestra | Una funzione di rastremazione (Hann, Hamming, Blackman) applicata prima della DFT per ridurre lo spectral leakage |
| Twiddle factor | L'esponenziale complesso $e^{-2\pi i k/N}$ usato per combinare le sotto-DFT nel calcolo a farfalla (butterfly) della FFT |
| Teorema di convoluzione | La convoluzione nel dominio del tempo equivale alla moltiplicazione punto a punto nel dominio della frequenza. Fondamentale per l'elaborazione dei segnali e per le CNN |
| Convoluzione circolare | Convoluzione in cui il segnale si richiude su se stesso. È ciò che la DFT calcola in modo naturale |
| Convoluzione lineare | Convoluzione standard senza richiusura. Si ottiene con il zero-padding prima della DFT |
| Teorema di Parseval | L'energia totale si conserva attraverso la trasformata di Fourier. $\sum \lvert x[n] \rvert^2 = \frac{1}{N} \sum \lvert X[k] \rvert^2$ |
| Aliasing | Quando le frequenze sopra Nyquist compaiono come frequenze più basse per una frequenza di campionamento insufficiente |

## Letture consigliate

- [Cooley & Tukey: An Algorithm for the Machine Calculation of Complex Fourier Series (1965)](https://www.ams.org/journals/mcom/1965-19-090/S0025-5718-1965-0178586-1/) - il paper originale sulla FFT che ha cambiato l'informatica
- [3Blue1Brown: But what is the Fourier Transform?](https://www.youtube.com/watch?v=spUNpyF58BY) - la migliore introduzione visiva alle trasformate di Fourier
- [Lee-Thorp et al.: FNet: Mixing Tokens with Fourier Transforms (2021)](https://arxiv.org/abs/2105.03824) - sostituisce la self-attention con la FFT nei transformer
- [Smith: The Scientist and Engineer's Guide to Digital Signal Processing](http://www.dspguide.com/) - libro di testo gratuito online che copre in profondità FFT, windowing e analisi spettrale
- [Vaswani et al.: Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) - encoding posizionali sinusoidali derivati dalla scomposizione in frequenze di Fourier
- [Radford et al.: Whisper (2022)](https://arxiv.org/abs/2212.04356) - riconoscimento vocale che usa i mel-spettrogrammi come rappresentazione di input
