# Numeri complessi per l'AI

> La radice quadrata di -1 non è immaginaria. È la chiave per rotazioni, frequenze e metà dell'elaborazione dei segnali.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lessons 01-04 (linear algebra, calculus)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Eseguire l'aritmetica complessa (somma, prodotto, divisione, coniugato) sia in forma algebrica sia in forma polare
- Applicare la formula di Eulero per passare dagli esponenziali complessi alle funzioni trigonometriche e viceversa
- Implementare la trasformata discreta di Fourier usando le radici complesse dell'unità
- Spiegare come le rotazioni complesse stanno alla base di RoPE e delle codifiche posizionali sinusoidali nei transformer

## Il problema

Apri un paper sulle trasformate di Fourier e trovi `i` dappertutto. Guardi le codifiche posizionali dei transformer e vedi `sin` e `cos` a frequenze diverse: sono le parti reale e immaginaria di esponenziali complessi. Leggi qualcosa sul quantum computing e scopri che tutto è espresso in spazi vettoriali complessi.

I numeri complessi sembrano astratti. Un sistema numerico costruito sulla radice quadrata di -1 ha l'aria di un trucco matematico. Ma non è un trucco. È il linguaggio naturale delle rotazioni e delle oscillazioni. Ogni volta che qualcosa gira, vibra od oscilla, i numeri complessi sono lo strumento giusto.

Senza capire i numeri complessi non puoi capire la trasformata discreta di Fourier. Non puoi capire la FFT. Non puoi capire come funziona RoPE (Rotary Position Embedding) nei modelli linguistici moderni. Non puoi capire perché le codifiche posizionali sinusoidali del paper originale sul Transformer usano proprio quelle frequenze.

Questa lezione costruisce l'aritmetica complessa da zero, la collega alla geometria e ti mostra esattamente dove compaiono i numeri complessi nel machine learning.

## Il concetto

### Che cos'è un numero complesso?

Un numero complesso ha due parti: una parte reale e una parte immaginaria.

```
z = a + bi

where:
  a is the real part
  b is the imaginary part
  i is the imaginary unit, defined by i^2 = -1
```

Tutto qui. Estendi la retta dei numeri a un piano. I numeri reali stanno su un asse. I numeri immaginari stanno sull'altro. Ogni numero complesso è un punto di questo piano.

### Aritmetica complessa

**Somma.** Somma tra loro le parti reali e tra loro le parti immaginarie.

```math
\begin{aligned}
(a + bi) + (c + di) &= (a + c) + (b + d)i \\[4pt]
\text{Example: } (3 + 2i) + (1 + 4i) &= 4 + 6i
\end{aligned}
```

**Prodotto.** Usa la proprietà distributiva e ricorda che $i^2 = -1$.

```math
\begin{aligned}
(a + bi)(c + di) &= ac + adi + bci + bdi^2 \\
&= ac + adi + bci - bd \\
&= (ac - bd) + (ad + bc)i \\[8pt]
\text{Example: } (3 + 2i)(1 + 4i) &= 3 + 12i + 2i + 8i^2 \\
&= 3 + 14i - 8 \\
&= -5 + 14i
\end{aligned}
```

**Coniugato.** Cambia il segno della parte immaginaria.

```math
\text{conjugate of } (a + bi) = a - bi
```

Il prodotto di un numero complesso per il suo coniugato è sempre reale:

```math
(a + bi)(a - bi) = a^2 + b^2
```

**Divisione.** Moltiplica numeratore e denominatore per il coniugato del denominatore.

```math
\frac{a + bi}{c + di} = \frac{(a + bi)(c - di)}{c^2 + d^2}
```

Così elimini la parte immaginaria dal denominatore e ottieni un numero complesso pulito.

### Il piano complesso

Il piano complesso associa a ogni numero complesso un punto 2D. L'asse orizzontale è l'asse reale, quello verticale è l'asse immaginario.

```
z = 3 + 2i  corresponds to the point (3, 2)
z = -1 + 0i corresponds to the point (-1, 0) on the real axis
z = 0 + 4i  corresponds to the point (0, 4) on the imaginary axis
```

Un numero complesso è allo stesso tempo un punto e un vettore che parte dall'origine. È proprio questa doppia interpretazione a rendere i numeri complessi utili in geometria.

### Forma polare

Qualsiasi punto del piano si può descrivere con la sua distanza dall'origine e con il suo angolo rispetto al semiasse reale positivo.

```math
\begin{aligned}
z &= r (\cos\theta + i \sin\theta) \\[4pt]
\text{where: } r &= |z| = \sqrt{a^2 + b^2} \quad \text{(magnitude, or modulus)} \\
\theta &= \mathop{\mathrm{atan2}}(b, a) \quad \text{(phase, or argument)}
\end{aligned}
```

La forma algebrica $(a + bi)$ è comoda per la somma. La forma polare $(r, \theta)$ è comoda per il prodotto.

**Prodotto in forma polare.** Moltiplica i moduli, somma gli angoli.

```math
\begin{aligned}
z_1 &= r_1 e^{i\theta_1} \\
z_2 &= r_2 e^{i\theta_2} \\[4pt]
z_1 z_2 &= (r_1 r_2) \, e^{i(\theta_1 + \theta_2)}
\end{aligned}
```

Ecco perché i numeri complessi sono perfetti per le rotazioni. Moltiplicare per un numero complesso di modulo 1 è una rotazione pura.

### La formula di Eulero

Il ponte tra esponenziali complessi e trigonometria:

```math
e^{i\theta} = \cos\theta + i \sin\theta
```

È la formula più importante di questa lezione. Quando $\theta = \pi$:

```math
\begin{aligned}
e^{i\pi} &= \cos\pi + i \sin\pi = -1 + 0i = -1 \\[4pt]
\text{Therefore: } e^{i\pi} + 1 &= 0
\end{aligned}
```

Cinque costanti fondamentali ($e$, $i$, $\pi$, 1, 0) legate in un'unica equazione.

### Perché la formula di Eulero conta per il ML

La formula di Eulero dice che $e^{i\theta}$ percorre la circonferenza unitaria al variare di $\theta$. Con $\theta = 0$ sei in $(1, 0)$. Con $\theta = \pi/2$ sei in $(0, 1)$. Con $\theta = \pi$ sei in $(-1, 0)$. Con $\theta = 3\pi/2$ sei in $(0, -1)$. Un giro completo è $\theta = 2\pi$.

Questo significa che gli esponenziali complessi SONO rotazioni. E le rotazioni sono ovunque nell'elaborazione dei segnali e nel ML.

### Collegamento con le rotazioni 2D

Moltiplicare il numero complesso $(x + yi)$ per $e^{i\theta}$ ruota il punto $(x, y)$ di un angolo $\theta$ attorno all'origine.

```math
\begin{aligned}
&\text{Rotation via complex multiplication:} \\
&\quad (x + yi)(\cos\theta + i \sin\theta) = (x \cos\theta - y \sin\theta) + (x \sin\theta + y \cos\theta)i \\[8pt]
&\text{Rotation via matrix multiplication:} \\
&\quad \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} x \cos\theta - y \sin\theta \\ x \sin\theta + y \cos\theta \end{bmatrix}
\end{aligned}
```

I risultati sono identici. Il prodotto complesso È una rotazione 2D. La matrice di rotazione non è altro che il prodotto complesso scritto in notazione matriciale.

```mermaid
graph TD
    subgraph "Complex Multiplication = 2D Rotation"
        A["z = x + yi<br/>Point (x, y)"] -->|"multiply by e^(i*theta)"| B["z' = z * e^(i*theta)<br/>Point rotated by theta"]
    end
    subgraph "Equivalent Matrix Form"
        C["vector [x, y]"] -->|"multiply by rotation matrix"| D["[x cos theta - y sin theta,<br/> x sin theta + y cos theta]"]
    end
    B -.->|"same result"| D
```

### Fasori e segnali rotanti

Un esponenziale complesso $e^{i\omega t}$ è un punto che ruota sulla circonferenza unitaria con frequenza angolare $\omega$. Al crescere di $t$, il punto percorre la circonferenza.

La parte reale di questo punto rotante è $\cos(\omega t)$. La parte immaginaria è $\sin(\omega t)$. Un segnale sinusoidale è l'ombra di un numero complesso che ruota.

```math
\begin{aligned}
e^{i\omega t} &= \cos(\omega t) + i \sin(\omega t) \\[4pt]
\text{Real part: } & \cos(\omega t) \quad \text{-- a cosine wave} \\
\text{Imaginary part: } & \sin(\omega t) \quad \text{-- a sine wave}
\end{aligned}
```

Questa è la rappresentazione a fasori. Invece di seguire una sinusoide che ondeggia, segui una freccia che ruota in modo regolare. Gli sfasamenti diventano scostamenti di angolo. Le variazioni di ampiezza diventano variazioni di modulo. La somma di segnali diventa una somma di vettori.

### Radici dell'unità

Le radici $N$-esime dell'unità sono $N$ punti equidistanti sulla circonferenza unitaria:

```math
w_k = e^{2\pi i k/N} \quad \text{for } k = 0, 1, 2, \ldots, N-1
```

Per $N = 4$ le radici sono: $1, i, -1, -i$ (i quattro punti cardinali).
Per $N = 8$ ottieni i quattro punti cardinali più le quattro diagonali.

Le radici dell'unità sono il fondamento della trasformata discreta di Fourier. La DFT scompone un segnale in componenti a queste $N$ frequenze equidistanti.

### Collegamento con la DFT

La trasformata discreta di Fourier di un segnale $x[0], x[1], \ldots, x[N-1]$ è:

```math
X[k] = \sum_{n=0}^{N-1} x[n] \, e^{-2\pi i k n/N}
```

Ogni $X[k]$ misura quanto il segnale è correlato con la $k$-esima radice dell'unità, cioè con una sinusoide complessa di frequenza $k$. La DFT scompone un segnale in $N$ fasori rotanti e ti dice ampiezza e fase di ciascuno.

### Perché i non è immaginaria

La parola "immaginario" è un incidente storico. Cartesio la usava in tono sprezzante. Ma $i$ non è più immaginaria di quanto lo fossero i numeri negativi quando all'inizio venivano rifiutati. I numeri negativi rispondono alla domanda "che cosa ottieni sottraendo 5 da 3?". L'unità immaginaria risponde a "che cosa elevi al quadrato per ottenere -1?".

Più utilmente: $i$ è un operatore di rotazione di 90 gradi. Moltiplica un numero reale per $i$ una volta e ruoti di 90 gradi fino all'asse immaginario. Moltiplica di nuovo per $i$ ($i^2$) e ruoti di altri 90 gradi: ora punti nella direzione reale negativa. Ecco perché $i^2 = -1$. Non c'è nulla di misterioso. È mezzo giro fatto di due quarti di giro.

Per questo i numeri complessi sono ovunque in ingegneria. Tutto ciò che ruota (onde elettromagnetiche, stati quantistici, oscillazioni dei segnali, codifiche posizionali) si descrive in modo naturale con i numeri complessi.

### Esponenziali complessi e funzioni trigonometriche

Prima della formula di Eulero, gli ingegneri scrivevano i segnali come $A \cos(\omega t + \phi)$: ampiezza $A$, frequenza $\omega$, fase $\phi$. Funziona, ma rende l'aritmetica faticosa. Sommare due coseni con fasi diverse richiede le identità trigonometriche.

Con gli esponenziali complessi, lo stesso segnale è $A e^{i(\omega t + \phi)}$. Sommare due segnali significa semplicemente sommare due numeri complessi. Moltiplicarli (modularli) significa moltiplicare i moduli e sommare gli angoli. Gli sfasamenti diventano somme di angoli. Gli spostamenti di frequenza diventano prodotti per fasori.

L'intero campo dell'elaborazione dei segnali è passato alla notazione esponenziale complessa perché la matematica è più pulita. Il "segnale reale" è sempre solo la parte reale della rappresentazione complessa. La parte immaginaria viene portata dietro come contabilità e fa tornare tutta l'algebra in modo naturale.

### Collegamento con i transformer

**Codifiche posizionali sinusoidali** (paper originale sul Transformer):

```math
\begin{aligned}
PE(pos, 2i) &= \sin\left(pos / 10000^{2i/d}\right) \\
PE(pos, 2i+1) &= \cos\left(pos / 10000^{2i/d}\right)
\end{aligned}
```

Le coppie sin e cos sono le parti reale e immaginaria di esponenziali complessi a frequenze diverse. Ogni frequenza offre una "risoluzione" diversa per codificare la posizione. Le frequenze basse cambiano lentamente (posizione grossolana). Le frequenze alte cambiano in fretta (posizione fine). Insieme danno a ogni posizione un'impronta di frequenze unica.

**RoPE (Rotary Position Embedding)** si spinge oltre. Moltiplica esplicitamente i vettori query e key per matrici di rotazione complesse. La posizione relativa tra due token diventa un angolo di rotazione. L'attenzione si calcola con questi vettori ruotati, e così il modello diventa sensibile alla posizione relativa attraverso il prodotto complesso.

| Operazione | Forma algebrica | Significato geometrico |
|-----------|---------------|-------------------|
| Somma | $(a+c) + (b+d)i$ | Somma di vettori nel piano |
| Prodotto | $(ac-bd) + (ad+bc)i$ | Ruota e scala |
| Coniugato | $a - bi$ | Riflessione rispetto all'asse reale |
| Modulo | $\sqrt{a^2 + b^2}$ | Distanza dall'origine |
| Fase | $\mathop{\mathrm{atan2}}(b, a)$ | Angolo rispetto al semiasse reale positivo |
| Divisione | moltiplica per il coniugato | Rotazione inversa e riscalatura |
| Potenza | $r^n e^{in\theta}$ | Ruota $n$ volte, scala di $r^n$ |

```mermaid
graph LR
    subgraph "Unit Circle"
        direction TB
        U1["e^(i*0) = 1"] -.-> U2["e^(i*pi/2) = i"]
        U2 -.-> U3["e^(i*pi) = -1"]
        U3 -.-> U4["e^(i*3pi/2) = -i"]
        U4 -.-> U1
    end
    subgraph "Applications"
        A1["Euler's formula:<br/>e^(i*theta) = cos + i*sin"]
        A2["DFT uses roots of unity:<br/>e^(2*pi*i*k/N)"]
        A3["RoPE uses rotation:<br/>q * e^(i*m*theta)"]
    end
    U1 --> A1
    U1 --> A2
    U1 --> A3
```

```figure
roots-of-unity
```

## Costruiscilo

### Passo 1: la classe Complex

Costruisci una classe per i numeri complessi che supporti l'aritmetica, il modulo, la fase e la conversione tra forma algebrica e forma polare.

```python
import math

class Complex:
    def __init__(self, real, imag=0.0):
        self.real = real
        self.imag = imag

    def __add__(self, other):
        return Complex(self.real + other.real, self.imag + other.imag)

    def __mul__(self, other):
        r = self.real * other.real - self.imag * other.imag
        i = self.real * other.imag + self.imag * other.real
        return Complex(r, i)

    def __truediv__(self, other):
        denom = other.real ** 2 + other.imag ** 2
        r = (self.real * other.real + self.imag * other.imag) / denom
        i = (self.imag * other.real - self.real * other.imag) / denom
        return Complex(r, i)

    def magnitude(self):
        return math.sqrt(self.real ** 2 + self.imag ** 2)

    def phase(self):
        return math.atan2(self.imag, self.real)

    def conjugate(self):
        return Complex(self.real, -self.imag)
```

### Passo 2: conversione polare e formula di Eulero

```python
def to_polar(z):
    return z.magnitude(), z.phase()

def from_polar(r, theta):
    return Complex(r * math.cos(theta), r * math.sin(theta))

def euler(theta):
    return Complex(math.cos(theta), math.sin(theta))
```

Verifica: `euler(theta).magnitude()` deve valere sempre 1.0. `euler(0)` deve dare (1, 0). `euler(pi)` deve dare (-1, 0).

### Passo 3: rotazione

Ruotare un punto $(x, y)$ di un angolo $\theta$ richiede un solo prodotto complesso:

```python
point = Complex(3, 4)
rotated = point * euler(math.pi / 4)
```

Il modulo resta lo stesso. Cambia solo l'angolo.

### Passo 4: la DFT con l'aritmetica complessa

```python
def dft(signal):
    N = len(signal)
    result = []
    for k in range(N):
        total = Complex(0, 0)
        for n in range(N):
            angle = -2 * math.pi * k * n / N
            total = total + Complex(signal[n], 0) * euler(angle)
        result.append(total)
    return result
```

Questa è la DFT $O(N^2)$. Ogni uscita $X[k]$ è la somma dei campioni del segnale moltiplicati per le radici dell'unità.

### Passo 5: DFT inversa

La DFT inversa ricostruisce il segnale originale dal suo spettro. Le uniche differenze rispetto alla DFT diretta: cambi il segno nell'esponente e dividi per $N$.

```python
def idft(spectrum):
    N = len(spectrum)
    result = []
    for n in range(N):
        total = Complex(0, 0)
        for k in range(N):
            angle = 2 * math.pi * k * n / N
            total = total + spectrum[k] * euler(angle)
        result.append(Complex(total.real / N, total.imag / N))
    return result
```

Ottieni una ricostruzione perfetta. Applica la DFT, poi la IDFT, e ritrovi il segnale originale fino alla precisione di macchina. Non si perde alcuna informazione.

### Passo 6: radici dell'unità

```python
def roots_of_unity(N):
    return [euler(2 * math.pi * k / N) for k in range(N)]
```

Verifica due proprietà:
- Ogni radice ha modulo esattamente 1.
- La somma di tutte le $N$ radici è zero (si annullano per simmetria).

Sono queste proprietà a rendere invertibile la DFT. Le radici dell'unità formano una base ortogonale per il dominio delle frequenze.

## Usalo

Python supporta nativamente i numeri complessi. Il letterale `j` rappresenta l'unità immaginaria.

```python
z = 3 + 2j
w = 1 + 4j

print(z + w)
print(z * w)
print(abs(z))

import cmath
print(cmath.phase(z))
print(cmath.exp(1j * cmath.pi))
```

Per gli array, numpy gestisce nativamente i numeri complessi:

```python
import numpy as np

z = np.array([1+2j, 3+4j, 5+6j])
print(np.abs(z))
print(np.angle(z))
print(np.conj(z))
print(np.real(z))
print(np.imag(z))

signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 128))
spectrum = np.fft.fft(signal)
freqs = np.fft.fftfreq(128, d=1/128)
```

## Mettilo in produzione

Esegui `code/complex_numbers.py` oppure `npx tsx code/complex_numbers.ts` per generare `outputs/skill-complex-arithmetic.md`.

## Esercizi

1. **Aritmetica complessa a mano.** Calcola $(2 + 3i)(4 - i)$ e verifica con il codice. Poi calcola $(5 + 2i) / (1 - 3i)$. Disegna entrambi i risultati sul piano complesso e controlla che il prodotto abbia ruotato e scalato il primo numero.

2. **Sequenza di rotazioni.** Parti dal punto $(1, 0)$. Moltiplica per $e^{i\pi/6}$ dodici volte. Verifica che dopo 12 moltiplicazioni torni in $(1, 0)$. Stampa le coordinate a ogni passo e conferma che descrivono un dodecagono regolare.

3. **DFT di un segnale noto.** Crea un segnale che sia la somma di $\sin(2\pi \cdot 3t)$ e $0.5 \sin(2\pi \cdot 7t)$, campionato in 32 punti. Esegui la tua DFT. Verifica che lo spettro dei moduli abbia picchi alle frequenze 3 e 7, con il picco a 7 alto la metà di quello a 3.

4. **Visualizzare le radici dell'unità.** Calcola le radici ottave dell'unità. Verifica che la loro somma sia zero. Verifica che moltiplicando una radice qualsiasi per la radice primitiva $e^{2\pi i/8}$ si ottenga la radice successiva.

5. **Equivalenza con la matrice di rotazione.** Per 10 angoli casuali e 10 punti casuali, verifica che il prodotto complesso dia lo stesso risultato del prodotto matrice-vettore con la matrice di rotazione 2x2. Stampa la differenza numerica massima.

### Suggerimenti

**Esercizio 1.** Sviluppa il prodotto con $i^2 = -1$, poi esegui la divisione moltiplicando numeratore e denominatore per il coniugato $1 + 3i$. Controlla il prodotto con `Complex(2, 3) * Complex(4, -1)`: il suo `magnitude()` deve essere uguale al prodotto dei due moduli, e il suo `phase()` deve essere uguale alla somma delle due fasi.

**Esercizio 2.** Crea il passo con `euler(math.pi / 6)` e moltiplica 12 volte. A ogni passo verifica che il modulo resti 1 e che l'angolo cresca di 30 gradi. Il punto finale deve trovarsi entro circa 1e-12 da (1, 0).

**Esercizio 3.** Crea gli istanti di tempo con $t = n/32$ e chiama `dft`. Guarda solo i bin da 0 a 15, perché la metà superiore è un'immagine speculare. Il modulo nel bin $k$ per una sinusoide di ampiezza $A$ è $AN/2$, quindi aspettati circa 16 nel bin 3 e circa 8 nel bin 7.

**Esercizio 4.** Chiama `roots_of_unity(8)` e somma le radici: il modulo della somma deve essere vicino a 0. Dividi ogni radice per la precedente e verifica che ogni risultato sia uguale a `euler(2 * math.pi / 8)`.

**Esercizio 5.** La matrice di rotazione è [[cos t, -sin t], [sin t, cos t]]. Per ogni angolo e ogni punto calcola `euler(t) * Complex(x, y)` e il prodotto matriciale, poi registra la differenza assoluta più grande. Aspettati un valore vicino a $10^{-15}$.

## Termini chiave

| Termine | Cosa significa |
|------|---------------|
| Numero complesso | Un numero $a + bi$ in cui $a$ è la parte reale, $b$ è la parte immaginaria e $i^2 = -1$ |
| Unità immaginaria | Il numero $i$, definito da $i^2 = -1$. Non è immaginario in senso filosofico: è un operatore di rotazione |
| Piano complesso | Il piano 2D in cui l'asse x è reale e l'asse y è immaginario. Detto anche piano di Argand |
| Modulo | La distanza dall'origine: $\sqrt{a^2 + b^2}$. Si scrive $\lvert z \rvert$ |
| Fase (argomento) | L'angolo rispetto al semiasse reale positivo: $\mathop{\mathrm{atan2}}(b, a)$. Si scrive $\arg(z)$ |
| Coniugato | L'immagine speculare rispetto all'asse reale: il coniugato di $a + bi$ è $a - bi$ |
| Forma polare | Esprimere $z$ come $r e^{i\theta}$ invece che come $a + bi$. Rende facile il prodotto |
| Formula di Eulero | $e^{i\theta} = \cos\theta + i \sin\theta$. Collega gli esponenziali alla trigonometria |
| Fasore | Un numero complesso rotante $e^{i\omega t}$ che rappresenta un segnale sinusoidale |
| Radici dell'unità | Gli $N$ numeri complessi $e^{2\pi i k/N}$ per $k = 0$ fino a $N-1$. $N$ punti equidistanti sulla circonferenza unitaria |
| DFT | Discrete Fourier Transform (trasformata discreta di Fourier). Scompone un segnale in componenti sinusoidali complesse usando le radici dell'unità |
| RoPE | Rotary Position Embedding. Usa il prodotto complesso per codificare la posizione relativa nell'attenzione dei transformer |

## Letture consigliate

- [Visual Introduction to Euler's Formula](https://betterexplained.com/articles/intuitive-understanding-of-eulers-formula/) - costruisce l'intuizione geometrica senza notazione pesante
- [Su et al.: RoFormer (2021)](https://arxiv.org/abs/2104.09864) - il paper che introduce il Rotary Position Embedding usando rotazioni complesse
- [Vaswani et al.: Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) - il paper originale sul Transformer, con le codifiche posizionali sinusoidali
- [3Blue1Brown: Euler's formula with introductory group theory](https://www.youtube.com/watch?v=mvmuCPvRoWQ) - spiegazione visiva del perché $e^{i\pi} = -1$
- [Needham: Visual Complex Analysis](https://global.oup.com/academic/product/visual-complex-analysis-9780198534464) - la migliore trattazione visiva dei numeri complessi, ricca di intuizioni geometriche
- [Strang: Introduction to Linear Algebra, Ch. 10](https://math.mit.edu/~gs/linearalgebra/) - i numeri complessi nel contesto dell'algebra lineare e degli autovalori
