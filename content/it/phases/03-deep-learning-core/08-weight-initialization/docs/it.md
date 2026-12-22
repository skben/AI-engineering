# Inizializzazione dei pesi e stabilità dell'addestramento

> Inizializza male e l'addestramento non parte mai. Inizializza bene e 50 layer si addestrano con la stessa fluidità di 3.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Lesson 03.04 (Activation Functions), Lesson 03.07 (Regularization)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare le strategie di inizializzazione zero, casuale, Xavier/Glorot e Kaiming/He e misurare il loro effetto sull'ampiezza delle attivazioni attraverso 50 layer
- Derivare perché l'init Xavier usa Var(w) = 2/(fan_in + fan_out) e Kaiming usa Var(w) = 2/fan_in
- Dimostrare il problema della simmetria con l'inizializzazione a zero e spiegare perché la sola scala casuale non basta
- Abbinare la strategia di inizializzazione corretta alla funzione di attivazione: Xavier per sigmoid/tanh, Kaiming per ReLU/GELU

## Il problema

Inizializza tutti i pesi a zero. Nulla impara. Ogni neurone calcola la stessa funzione, riceve lo stesso gradiente e si aggiorna in modo identico. Dopo 10.000 epoch, il tuo layer nascosto da 512 neuroni è ancora 512 copie dello stesso neurone. Hai pagato 512 parametri e ne hai ottenuto 1.

Inizializzali troppo grandi. Le attivazioni esplodono attraverso la rete. Al layer 10 i valori toccano 1e15. Al layer 20 vanno in overflow fino all'infinito. I gradienti seguono la stessa traiettoria al contrario.

Inizializzali casualmente da una distribuzione normale standard. Funziona per 3 layer. A 50 layer, il segnale collassa a zero o detona all'infinito, a seconda che la scala casuale fosse leggermente troppo piccola o leggermente troppo grande. Il confine tra "funziona" e "rotto" è sottilissimo.

L'inizializzazione dei pesi è la decisione più sottovalutata del deep learning. L'architettura ottiene i paper. Gli ottimizzatori ottengono i post di blog. L'inizializzazione ottiene una nota a piè di pagina. Ma sbagliala e nient'altro conta: la tua rete è morta prima che l'addestramento cominci.

## Il concetto

### Il problema della simmetria

Ogni neurone di un layer ha la stessa struttura: moltiplica gli input per i pesi, aggiungi il bias, applica l'attivazione. Se tutti i pesi partono dallo stesso valore (lo zero è il caso estremo), ogni neurone calcola lo stesso output. Durante la backpropagation, ogni neurone riceve lo stesso gradiente. Durante il passo di aggiornamento, ogni neurone cambia della stessa quantità.

Sei bloccato. La rete ha centinaia di parametri, ma si muovono tutti all'unisono. Questo si chiama simmetria, e l'inizializzazione casuale è il modo brutale di romperla. Ogni neurone parte da un punto diverso dello spazio dei pesi, quindi ognuno impara una feature diversa.

Ma "casuale" non basta. È la *scala* della casualità a determinare se la rete si addestra.

### Propagazione della varianza attraverso i layer

Considera un singolo layer con fan_in input:

```math
z = w_1 x_1 + w_2 x_2 + \cdots + w_n x_n
```

Se ogni peso $w_i$ è estratto da una distribuzione con varianza $\mathrm{Var}(w)$ e ogni input $x_i$ ha varianza $\mathrm{Var}(x)$, la varianza dell'output è:

```math
\mathrm{Var}(z) = \text{fan}_{\text{in}} \cdot \mathrm{Var}(w) \cdot \mathrm{Var}(x)
```

Se $\mathrm{Var}(w) = 1$ e $\text{fan}_{\text{in}} = 512$, la varianza dell'output è 512 volte quella dell'input. Dopo 10 layer: $512^{10} = 1.2 \times 10^{27}$. Il tuo segnale è esploso.

Se $\mathrm{Var}(w) = 0.001$, la varianza dell'output si riduce di $0.001 \cdot 512 = 0.512$ per layer. Dopo 10 layer: $0.512^{10} = 0.00013$. Il tuo segnale è svanito.

L'obiettivo: scegliere $\mathrm{Var}(w)$ in modo che $\mathrm{Var}(z) = \mathrm{Var}(x)$. L'ampiezza del segnale resta costante attraverso i layer.

### Inizializzazione Xavier/Glorot

Glorot e Bengio (2010) hanno derivato la soluzione per le attivazioni sigmoid e tanh. Per mantenere costante la varianza sia nel forward sia nel backward pass:

```math
\mathrm{Var}(w) = \frac{2}{\text{fan}_{\text{in}} + \text{fan}_{\text{out}}}
```

In pratica, i pesi sono estratti da:

```math
w \sim \text{Uniform}(-\text{limit}, \text{limit}) \quad \text{where } \text{limit} = \sqrt{\frac{6}{\text{fan}_{\text{in}} + \text{fan}_{\text{out}}}}
```

oppure:

```math
w \sim \text{Normal}\left(0, \sqrt{\frac{2}{\text{fan}_{\text{in}} + \text{fan}_{\text{out}}}}\right)
```

Funziona perché sigmoid e tanh sono approssimativamente lineari vicino a zero, dove vivono le attivazioni inizializzate correttamente. La varianza resta stabile attraverso decine di layer.

### Inizializzazione Kaiming/He

ReLU uccide metà degli output (tutto ciò che è negativo diventa zero). Il fan_in effettivo si dimezza perché in media metà degli input viene azzerata. L'init Xavier non ne tiene conto: sottostima la varianza necessaria.

He et al. (2015) hanno corretto la formula:

```math
\mathrm{Var}(w) = \frac{2}{\text{fan}_{\text{in}}}
```

I pesi sono estratti da:

```math
w \sim \text{Normal}\left(0, \sqrt{\frac{2}{\text{fan}_{\text{in}}}}\right)
```

Il fattore 2 compensa il fatto che ReLU azzera metà delle attivazioni. Senza, il segnale si riduce di circa 0.5 volte per layer. Con 50 layer: $0.5^{50} = 8.8 \times 10^{-16}$. L'init Kaiming lo previene.

### Inizializzazione dei transformer

GPT-2 ha introdotto uno schema diverso. Le connessioni residue sommano l'output di ogni sotto-layer al suo input:

```math
x = x + \text{sublayer}(x)
```

Ogni somma aumenta la varianza. Con $N$ layer residui, la varianza cresce proporzionalmente a $N$. GPT-2 scala i pesi dei layer residui per $1/\sqrt{2N}$, dove $N$ è il numero di layer. Questo mantiene stabile l'ampiezza del segnale accumulato.

Llama 3 (405B parametri, 126 layer) usa uno schema simile. Senza questa scalatura, il flusso residuo crescerebbe senza limiti attraverso 126 layer di blocchi di attenzione e feedforward.

```mermaid
flowchart TD
    subgraph "Zero Init"
        Z1["Layer 1<br/>All weights = 0"] --> Z2["Layer 2<br/>All neurons identical"]
        Z2 --> Z3["Layer 3<br/>Still identical"]
        Z3 --> ZR["Result: 1 effective neuron<br/>regardless of width"]
    end

    subgraph "Xavier Init"
        X1["Layer 1<br/>Var = 2/(fan_in+fan_out)"] --> X2["Layer 2<br/>Signal stable"]
        X2 --> X3["Layer 50<br/>Signal stable"]
        X3 --> XR["Result: Trains with<br/>sigmoid/tanh"]
    end

    subgraph "Kaiming Init"
        K1["Layer 1<br/>Var = 2/fan_in"] --> K2["Layer 2<br/>Signal stable"]
        K2 --> K3["Layer 50<br/>Signal stable"]
        K3 --> KR["Result: Trains with<br/>ReLU/GELU"]
    end
```

### Ampiezza delle attivazioni attraverso 50 layer

```mermaid
graph LR
    subgraph "Mean Activation Magnitude"
        direction LR
        L1["Layer 1"] --> L10["Layer 10"] --> L25["Layer 25"] --> L50["Layer 50"]
    end

    subgraph "Results"
        R1["Random N(0,1): EXPLODES by layer 5"]
        R2["Random N(0,0.01): Vanishes by layer 10"]
        R3["Xavier + Sigmoid: ~1.0 at layer 50"]
        R4["Kaiming + ReLU: ~1.0 at layer 50"]
    end
```

### Scegliere l'init giusta

```mermaid
flowchart TD
    Start["What activation?"] --> Act{"Activation type?"}

    Act -->|"Sigmoid / Tanh"| Xavier["Xavier/Glorot<br/>Var = 2/(fan_in + fan_out)"]
    Act -->|"ReLU / Leaky ReLU"| Kaiming["Kaiming/He<br/>Var = 2/fan_in"]
    Act -->|"GELU / Swish"| Kaiming2["Kaiming/He<br/>(same as ReLU)"]
    Act -->|"Transformer residual"| GPT["Scale by 1/sqrt(2N)<br/>N = num layers"]

    Xavier --> Check["Verify: activation magnitudes<br/>stay between 0.5 and 2.0<br/>through all layers"]
    Kaiming --> Check
    Kaiming2 --> Check
    GPT --> Check
```

```figure
weight-init-variance
```

## Costruiscilo

### Passo 1: strategie di inizializzazione

Quattro modi di inizializzare una matrice di pesi. Ognuno restituisce una lista di liste (una matrice 2D) con fan_in colonne e fan_out righe.

```python
import math
import random


def zero_init(fan_in, fan_out):
    return [[0.0 for _ in range(fan_in)] for _ in range(fan_out)]


def random_init(fan_in, fan_out, scale=1.0):
    return [[random.gauss(0, scale) for _ in range(fan_in)] for _ in range(fan_out)]


def xavier_init(fan_in, fan_out):
    std = math.sqrt(2.0 / (fan_in + fan_out))
    return [[random.gauss(0, std) for _ in range(fan_in)] for _ in range(fan_out)]


def kaiming_init(fan_in, fan_out):
    std = math.sqrt(2.0 / fan_in)
    return [[random.gauss(0, std) for _ in range(fan_in)] for _ in range(fan_out)]
```

### Passo 2: funzioni di attivazione

Ci servono sigmoid, tanh e ReLU per testare ogni strategia di init con la sua attivazione prevista.

```python
def sigmoid(x):
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))


def tanh_act(x):
    return math.tanh(x)


def relu(x):
    return max(0.0, x)
```

### Passo 3: forward pass attraverso 50 layer

Fai passare dati casuali attraverso una rete profonda e misura l'ampiezza media delle attivazioni a ogni layer.

```python
def forward_deep(init_fn, activation_fn, n_layers=50, width=64, n_samples=100):
    random.seed(42)
    layer_magnitudes = []

    inputs = [[random.gauss(0, 1) for _ in range(width)] for _ in range(n_samples)]

    for layer_idx in range(n_layers):
        weights = init_fn(width, width)
        biases = [0.0] * width

        new_inputs = []
        for sample in inputs:
            output = []
            for neuron_idx in range(width):
                z = sum(weights[neuron_idx][j] * sample[j] for j in range(width)) + biases[neuron_idx]
                output.append(activation_fn(z))
            new_inputs.append(output)
        inputs = new_inputs

        magnitudes = []
        for sample in inputs:
            magnitudes.append(sum(abs(v) for v in sample) / width)
        mean_mag = sum(magnitudes) / len(magnitudes)
        layer_magnitudes.append(mean_mag)

    return layer_magnitudes
```

### Passo 4: l'esperimento

Esegui tutte le combinazioni: init a zero, casuale N(0,1), casuale N(0,0.01), Xavier con sigmoid, Xavier con tanh, Kaiming con ReLU. Stampa l'ampiezza nei layer chiave.

```python
def run_experiment():
    configs = [
        ("Zero init + Sigmoid", lambda fi, fo: zero_init(fi, fo), sigmoid),
        ("Random N(0,1) + ReLU", lambda fi, fo: random_init(fi, fo, 1.0), relu),
        ("Random N(0,0.01) + ReLU", lambda fi, fo: random_init(fi, fo, 0.01), relu),
        ("Xavier + Sigmoid", xavier_init, sigmoid),
        ("Xavier + Tanh", xavier_init, tanh_act),
        ("Kaiming + ReLU", kaiming_init, relu),
    ]

    print(f"{'Strategy':<30} {'L1':>10} {'L5':>10} {'L10':>10} {'L25':>10} {'L50':>10}")
    print("-" * 80)

    for name, init_fn, act_fn in configs:
        mags = forward_deep(init_fn, act_fn)
        row = f"{name:<30}"
        for idx in [0, 4, 9, 24, 49]:
            val = mags[idx]
            if val > 1e6:
                row += f" {'EXPLODED':>10}"
            elif val < 1e-6:
                row += f" {'VANISHED':>10}"
            else:
                row += f" {val:>10.4f}"
        print(row)
```

### Passo 5: dimostrazione della simmetria

Mostra che l'init a zero produce neuroni identici.

```python
def symmetry_demo():
    random.seed(42)
    weights = zero_init(2, 4)
    biases = [0.0] * 4

    inputs = [0.5, -0.3]
    outputs = []
    for neuron_idx in range(4):
        z = sum(weights[neuron_idx][j] * inputs[j] for j in range(2)) + biases[neuron_idx]
        outputs.append(sigmoid(z))

    print("\nSymmetry Demo (4 neurons, zero init):")
    for i, out in enumerate(outputs):
        print(f"  Neuron {i}: output = {out:.6f}")
    all_same = all(abs(outputs[i] - outputs[0]) < 1e-10 for i in range(len(outputs)))
    print(f"  All identical: {all_same}")
    print(f"  Effective parameters: 1 (not {len(weights) * len(weights[0])})")
```

### Passo 6: report dell'ampiezza layer per layer

Stampa un grafico a barre visivo delle ampiezze di attivazione attraverso i 50 layer.

```python
def magnitude_report(name, magnitudes):
    print(f"\n{name}:")
    for i, mag in enumerate(magnitudes):
        if i % 5 == 0 or i == len(magnitudes) - 1:
            if mag > 1e6:
                bar = "X" * 50 + " EXPLODED"
            elif mag < 1e-6:
                bar = "." + " VANISHED"
            else:
                bar_len = min(50, max(1, int(mag * 10)))
                bar = "#" * bar_len
            print(f"  Layer {i+1:3d}: {bar} ({mag:.6f})")
```

## Usalo

PyTorch le offre come funzioni integrate:

```python
import torch
import torch.nn as nn

layer = nn.Linear(512, 256)

nn.init.xavier_uniform_(layer.weight)
nn.init.xavier_normal_(layer.weight)

nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')

nn.init.zeros_(layer.bias)
```

Quando chiami `nn.Linear(512, 256)`, PyTorch usa per default l'inizializzazione Kaiming uniforme. Per questo la maggior parte delle reti semplici "funziona e basta": PyTorch ha già fatto la scelta giusta. Ma quando costruisci architetture personalizzate o vai oltre i 20 layer, devi capire che cosa succede ed eventualmente sovrascrivere il default.

Per i transformer, i modelli HuggingFace di solito gestiscono l'inizializzazione nel loro metodo `_init_weights`. L'implementazione di GPT-2 scala le proiezioni residue per $1/\sqrt{N}$. Se costruisci un transformer da zero, devi aggiungerlo tu.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-init-strategy.md` -- un prompt che diagnostica i problemi di inizializzazione dei pesi e consiglia la strategia giusta

## Esercizi

1. Aggiungi l'inizializzazione LeCun ($\mathrm{Var} = 1/\text{fan}_{\text{in}}$, pensata per l'attivazione SELU). Esegui l'esperimento a 50 layer con init LeCun + tanh e confrontalo con Xavier + tanh.

2. Implementa la scalatura residua di GPT-2: moltiplica l'output di ogni layer per $1/\sqrt{2N}$ prima di sommarlo al flusso residuo. Esegui 50 layer con e senza scalatura, misura quanto in fretta cresce l'ampiezza residua.

3. Crea una funzione di "controllo di salute dell'init" che prenda le dimensioni dei layer di una rete e il tipo di attivazione, poi consigli l'inizializzazione corretta e avvisi se l'init attuale causerà problemi.

4. Esegui l'esperimento con $\text{fan} _{\text{in}} = 16$ contro $\text{fan} _{\text{in}} = 1024$. Xavier e Kaiming si adattano a fan_in, l'init casuale no. Mostra come il divario tra "funziona" e "si rompe" si allarga con layer più grandi.

5. Implementa l'inizializzazione ortogonale (genera una matrice casuale, calcola la sua SVD, usa la matrice ortogonale U). Confrontala con Kaiming per reti ReLU a 50 layer.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Inizializzazione dei pesi | "Imposta i pesi iniziali a caso" | La strategia per scegliere i valori iniziali dei pesi, che determina se una rete può addestrarsi affatto |
| Rottura della simmetria | "Rendi diversi i neuroni" | Usare l'inizializzazione casuale per garantire che i neuroni imparino feature distinte invece di calcolare funzioni identiche |
| Fan-in | "Numero di input di un neurone" | Il numero di connessioni in ingresso, che determina come la varianza degli input si accumula nella somma pesata |
| Fan-out | "Numero di output di un neurone" | Il numero di connessioni in uscita, rilevante per mantenere la varianza del gradiente durante la backpropagation |
| Init Xavier/Glorot | "L'inizializzazione per sigmoid" | $\mathrm{Var}(w) = 2/(\text{fan} _{\text{in}} + \text{fan} _{\text{out}})$, pensata per preservare la varianza attraverso le attivazioni sigmoid e tanh |
| Init Kaiming/He | "L'inizializzazione per ReLU" | $\mathrm{Var}(w) = 2/\text{fan}_{\text{in}}$, tiene conto del fatto che ReLU azzera metà delle attivazioni |
| Propagazione della varianza | "Come i segnali crescono o si riducono attraverso i layer" | L'analisi matematica di come la varianza delle attivazioni cambia layer dopo layer in base alla scala dei pesi |
| Scalatura residua | "Il trucco di init di GPT-2" | Scalare i pesi delle connessioni residue per $1/\sqrt{2N}$ per evitare la crescita della varianza attraverso $N$ layer del transformer |
| Rete morta | "Niente si addestra" | Una rete in cui una cattiva inizializzazione fa sì che tutti i gradienti siano zero o tutte le attivazioni saturino |
| Attivazioni esplosive | "I valori vanno all'infinito" | Quando la varianza dei pesi è troppo alta, causando una crescita esponenziale delle ampiezze delle attivazioni attraverso i layer |

## Letture consigliate

- Glorot & Bengio, "Understanding the difficulty of training deep feedforward neural networks" (2010) -- il paper originale sull'inizializzazione Xavier con l'analisi della varianza
- He et al., "Delving Deep into Rectifiers" (2015) -- ha introdotto l'inizializzazione Kaiming per le reti ReLU
- Radford et al., "Language Models are Unsupervised Multitask Learners" (2019) -- il paper di GPT-2 con l'inizializzazione a scalatura residua
- Mishkin & Matas, "All You Need is a Good Init" (2016) -- inizializzazione a varianza unitaria layer-sequenziale, un'alternativa empirica alle formule analitiche
