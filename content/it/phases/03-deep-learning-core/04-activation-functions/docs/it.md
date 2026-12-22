# Funzioni di attivazione

> Senza non linearità, la tua rete a 100 layer è solo una moltiplicazione di matrici in abito elegante. Le attivazioni sono i cancelli che permettono alle reti neurali di ragionare per curve.

**Type:** Build
**Languages:** Python
**Prerequisites:** Lesson 03.03 (Backpropagation)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Implementare da zero sigmoid, tanh, ReLU, Leaky ReLU, GELU, Swish e softmax con le rispettive derivate
- Diagnosticare il problema del vanishing gradient misurando l'ampiezza delle attivazioni attraverso più di 10 layer con attivazioni diverse
- Individuare i neuroni morti in una rete ReLU e spiegare perché GELU evita questa modalità di fallimento
- Scegliere la funzione di attivazione giusta per una data architettura (transformer, CNN, RNN, layer di output)

## Il problema

Impila due trasformazioni lineari: $y = W_2(W_1 x + b_1) + b_2$. Sviluppala: $y = W_2 W_1 x + W_2 b_1 + b_2$. È solo $y = Ax + c$, cioè una singola trasformazione lineare. Non importa quanti layer lineari impili: il risultato collassa in un'unica moltiplicazione di matrici. La tua rete a 100 layer ha la stessa potenza rappresentativa di un solo layer.

Non è una curiosità teorica. Significa che una rete lineare profonda letteralmente non può imparare XOR, non può classificare un dataset a spirale, non può riconoscere un volto. Senza funzioni di attivazione, la profondità è un'illusione.

Le funzioni di attivazione rompono la linearità. Deformano l'output di ogni layer attraverso una funzione non lineare, dando alla rete la capacità di piegare i confini decisionali, approssimare funzioni arbitrarie e davvero imparare. Ma se scegli l'attivazione sbagliata, i gradienti svaniscono fino a zero (sigmoid nelle reti profonde), esplodono all'infinito (attivazioni illimitate senza un'inizializzazione accurata) oppure i tuoi neuroni muoiono per sempre (ReLU con bias molto negativi). La scelta della funzione di attivazione determina direttamente se la tua rete impara oppure no.

## Il concetto

### Perché la non linearità è necessaria

La moltiplicazione di matrici è componibile. Moltiplicare un vettore per la matrice $A$ e poi per la matrice $B$ equivale a moltiplicarlo per $AB$. Quindi impilare dieci layer lineari è matematicamente equivalente a un solo layer lineare con una grande matrice. Tutti quei parametri, tutta quella profondità: sprecati. Serve qualcosa che spezzi la catena. È ciò che fanno le funzioni di attivazione.

Ecco la dimostrazione. Un layer lineare calcola $f(x) = Wx + b$. Impilane due:

```math
\begin{aligned}
\text{Layer 1:} \quad h &= W_1 x + b_1 \\
\text{Layer 2:} \quad y &= W_2 h + b_2
\end{aligned}
```

Sostituisci:

```math
\begin{aligned}
y &= W_2 (W_1 x + b_1) + b_2 \\
y &= (W_2 W_1) x + (W_2 b_1 + b_2) \\
y &= A x + c
\end{aligned}
```

Un solo layer. Inserisci un'attivazione non lineare $g()$ tra i layer:

```math
\begin{aligned}
h &= g(W_1 x + b_1) \\
y &= W_2 h + b_2
\end{aligned}
```

Ora la sostituzione non funziona più. $W_2 g(W_1 x + b_1) + b_2$ non si può ridurre a una singola trasformazione lineare. La rete può rappresentare funzioni non lineari. Ogni layer aggiuntivo con un'attivazione aggiunge capacità rappresentativa.

### Sigmoid

La funzione di attivazione originale delle reti neurali.

```math
\text{sigmoid}(x) = \frac{1}{1 + e^{-x}}
```

Intervallo di output: (0, 1). Liscia, derivabile, mappa qualsiasi numero reale in un valore simile a una probabilità.

La derivata:

```math
\text{sigmoid}'(x) = \text{sigmoid}(x) \cdot (1 - \text{sigmoid}(x))
```

Il valore massimo di questa derivata è 0.25, raggiunto in $x = 0$. Nella backpropagation i gradienti si moltiplicano attraverso i layer. Dieci layer di sigmoid significano che il gradiente viene moltiplicato al più per 0.25 dieci volte:

```math
0.25^{10} = 0.000000953674
```

Meno di un milionesimo del segnale originale. Questo è il problema del vanishing gradient. I gradienti nei primi layer diventano così piccoli che i pesi si aggiornano a malapena. La rete sembra imparare, perché la loss diminuisce nei layer finali, ma i primi layer sono congelati. Le reti sigmoid profonde semplicemente non si addestrano.

Un ulteriore problema: gli output della sigmoid sono sempre positivi (da 0 a 1), quindi i gradienti sui pesi hanno sempre lo stesso segno. Questo causa un andamento a zig-zag durante la discesa del gradiente.

### Tanh

La versione centrata della sigmoid.

```math
\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
```

Intervallo di output: (-1, 1). Centrata sullo zero, il che elimina il problema dello zig-zag.

La derivata:

```math
\tanh'(x) = 1 - \tanh(x)^2
```

La derivata massima è 1.0 in $x = 0$, quattro volte meglio della sigmoid. Ma il problema del vanishing gradient esiste ancora. Per input molto positivi o molto negativi la derivata tende a zero. Dieci layer schiacciano comunque il gradiente, solo in modo meno aggressivo.

### ReLU: la svolta

Rectified Linear Unit. Resa popolare per il deep learning da Nair e Hinton nel 2010 (la funzione in sé risale al lavoro di Fukushima del 1969), ha cambiato tutto.

```math
\text{relu}(x) = \max(0, x)
```

Intervallo di output: $[0, \infty)$. La derivata è banalmente semplice:

```math
\text{relu}'(x) = \begin{cases} 1 & \text{if } x > 0 \\ 0 & \text{if } x \le 0 \end{cases}
```

Nessun vanishing gradient per gli input positivi. Il gradiente è esattamente 1, passato dritto. Per questo le reti profonde sono diventate addestrabili: ReLU preserva l'ampiezza del gradiente attraverso i layer.

Ma c'è una modalità di fallimento: il problema del neurone morto. Se l'input pesato di un neurone è sempre negativo (per un bias molto negativo o per un'inizializzazione dei pesi sfortunata), il suo output è sempre zero, il suo gradiente è sempre zero e non si aggiorna mai. È morto per sempre. In pratica, il 10-40% dei neuroni di una rete ReLU può morire durante l'addestramento.

### Leaky ReLU

La soluzione più semplice per i neuroni morti.

```math
\text{leaky\_relu}(x) = \begin{cases} x & \text{if } x > 0 \\ \alpha x & \text{if } x \le 0 \end{cases}
```

Dove $\alpha$ è una piccola costante, di solito 0.01. Il lato negativo ha una piccola pendenza invece di zero, così i neuroni morti ricevono comunque un segnale di gradiente e possono riprendersi.

### GELU: il default moderno

Gaussian Error Linear Unit. Introdotta da Hendrycks e Gimpel nel 2016. È l'attivazione di default in BERT, GPT e nella maggior parte dei transformer moderni.

```math
\text{gelu}(x) = x \cdot \Phi(x)
```

Dove $\Phi(x)$ è la funzione di distribuzione cumulativa della normale standard. L'approssimazione usata in pratica:

```math
\text{gelu}(x) \approx 0.5 \cdot x \cdot \left(1 + \tanh\left(\sqrt{2/\pi} \cdot (x + 0.044715 \cdot x^3)\right)\right)
```

GELU è liscia ovunque, ammette piccoli valori negativi (a differenza di ReLU, che taglia di netto a zero) e ha un'interpretazione probabilistica: pesa ogni input in base a quanto è probabile che sia positivo sotto una distribuzione gaussiana. Questo gating morbido supera ReLU nelle architetture transformer perché offre un flusso del gradiente migliore ed evita del tutto il problema dei neuroni morti.

### Swish / SiLU

Attivazione auto-gated scoperta da Ramachandran et al. nel 2017 tramite ricerca automatica.

```math
\text{swish}(x) = x \cdot \text{sigmoid}(x)
```

Swish è formalmente $x \cdot \text{sigmoid}(x)$. Google l'ha scoperta con una ricerca automatica nello spazio delle funzioni di attivazione: una rete neurale che progetta parti di reti neurali.

Come GELU, è liscia, non monotona e ammette piccoli valori negativi. La differenza è sottile: Swish usa la sigmoid per il gating, mentre GELU usa la CDF gaussiana. In pratica le prestazioni sono quasi identiche. Swish è usata in EfficientNet e in alcuni modelli di visione. GELU domina nei modelli linguistici.

### Softmax: l'attivazione di output

Non si usa nei layer nascosti. La softmax converte un vettore di punteggi grezzi (logit) in una distribuzione di probabilità.

```math
\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}
```

Ogni output è compreso tra 0 e 1. Tutti gli output sommano a 1. Questo ne fa l'attivazione finale standard per la classificazione multi-classe. Il logit più grande ottiene la probabilità più alta, ma a differenza di argmax la softmax è derivabile e conserva l'informazione sulla confidenza relativa.

### Confronto delle forme

```mermaid
graph LR
    subgraph "Activation Functions"
        S["Sigmoid<br/>Range: (0,1)<br/>Saturates both ends"]
        T["Tanh<br/>Range: (-1,1)<br/>Zero-centered"]
        R["ReLU<br/>Range: [0,inf)<br/>Dead neurons"]
        G["GELU<br/>Range: ~(-0.17,inf)<br/>Smooth gating"]
    end
    S -->|"Vanishing gradient"| Problem["Deep networks<br/>don't train"]
    T -->|"Less severe but<br/>still vanishes"| Problem
    R -->|"Gradient = 1<br/>for x > 0"| Solution["Deep networks<br/>train fast"]
    G -->|"Smooth gradient<br/>everywhere"| Solution
```

### Confronto del flusso del gradiente

```mermaid
graph TD
    Input["Input Signal"] --> L1["Layer 1"]
    L1 --> L5["Layer 5"]
    L5 --> L10["Layer 10"]
    L10 --> Output["Output"]

    subgraph "Gradient at Layer 1"
        SigGrad["Sigmoid: ~0.000001"]
        TanhGrad["Tanh: ~0.001"]
        ReluGrad["ReLU: ~1.0"]
        GeluGrad["GELU: ~0.8"]
    end
```

### Quale attivazione usare e quando

```mermaid
flowchart TD
    Start["What are you building?"] --> Hidden{"Hidden layers<br/>or output?"}

    Hidden -->|"Hidden layers"| Arch{"Architecture?"}
    Hidden -->|"Output layer"| Task{"Task type?"}

    Arch -->|"Transformer / NLP"| GELU["Use GELU"]
    Arch -->|"CNN / Vision"| ReLU["Use ReLU or Swish"]
    Arch -->|"RNN / LSTM"| Tanh["Use Tanh"]
    Arch -->|"Simple MLP"| ReLU2["Use ReLU"]

    Task -->|"Binary classification"| Sigmoid["Use Sigmoid"]
    Task -->|"Multi-class classification"| Softmax["Use Softmax"]
    Task -->|"Regression"| Linear["Use Linear (no activation)"]
```

```figure
softmax-temperature
```

## Costruiscilo

### Passo 1: implementare tutte le funzioni di attivazione con le derivate

Ogni funzione prende un singolo float e restituisce un float. Ogni funzione derivata prende lo stesso input e restituisce il gradiente.

```python
import math

def sigmoid(x):
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

def tanh_act(x):
    return math.tanh(x)

def tanh_derivative(x):
    t = math.tanh(x)
    return 1 - t * t

def relu(x):
    return max(0.0, x)

def relu_derivative(x):
    return 1.0 if x > 0 else 0.0

def leaky_relu(x, alpha=0.01):
    return x if x > 0 else alpha * x

def leaky_relu_derivative(x, alpha=0.01):
    return 1.0 if x > 0 else alpha

def gelu(x):
    return 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))

def gelu_derivative(x):
    phi = 0.5 * (1 + math.erf(x / math.sqrt(2)))
    pdf = math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    return phi + x * pdf

def swish(x):
    return x * sigmoid(x)

def swish_derivative(x):
    s = sigmoid(x)
    return s + x * s * (1 - s)

def softmax(xs):
    max_x = max(xs)
    exps = [math.exp(x - max_x) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]
```

### Passo 2: visualizzare dove i gradienti muoiono

Calcola il gradiente in 100 punti equidistanti da -5 a 5. Stampa un istogramma testuale che mostra dove il gradiente di ogni attivazione è quasi nullo.

```python
def gradient_scan(name, derivative_fn, start=-5, end=5, n=100):
    step = (end - start) / n
    near_zero = 0
    healthy = 0
    for i in range(n):
        x = start + i * step
        g = derivative_fn(x)
        if abs(g) < 0.01:
            near_zero += 1
        else:
            healthy += 1
    pct_dead = near_zero / n * 100
    print(f"{name:15s}: {healthy:3d} healthy, {near_zero:3d} near-zero ({pct_dead:.0f}% dead zone)")

gradient_scan("Sigmoid", sigmoid_derivative)
gradient_scan("Tanh", tanh_derivative)
gradient_scan("ReLU", relu_derivative)
gradient_scan("Leaky ReLU", leaky_relu_derivative)
gradient_scan("GELU", gelu_derivative)
gradient_scan("Swish", swish_derivative)
```

### Passo 3: esperimento sul vanishing gradient

Fai passare un segnale in avanti attraverso N layer usando sigmoid contro ReLU. Misura come cambia l'ampiezza dell'attivazione.

```python
import random

def vanishing_gradient_experiment(activation_fn, name, n_layers=10, n_inputs=5):
    random.seed(42)
    values = [random.gauss(0, 1) for _ in range(n_inputs)]

    print(f"\n{name} through {n_layers} layers:")
    for layer in range(n_layers):
        weights = [random.gauss(0, 1) for _ in range(n_inputs)]
        z = sum(w * v for w, v in zip(weights, values))
        activated = activation_fn(z)
        magnitude = abs(activated)
        bar = "#" * int(magnitude * 20)
        print(f"  Layer {layer+1:2d}: magnitude = {magnitude:.6f} {bar}")
        values = [activated] * n_inputs

vanishing_gradient_experiment(sigmoid, "Sigmoid")
vanishing_gradient_experiment(relu, "ReLU")
vanishing_gradient_experiment(gelu, "GELU")
```

### Passo 4: rilevatore di neuroni morti

Crea una rete ReLU, fai passare input casuali e conta quanti neuroni non si attivano mai.

```python
def dead_neuron_detector(n_inputs=5, hidden_size=20, n_samples=1000):
    random.seed(0)
    weights = [[random.gauss(0, 1) for _ in range(n_inputs)] for _ in range(hidden_size)]
    biases = [random.gauss(0, 1) for _ in range(hidden_size)]

    fire_counts = [0] * hidden_size

    for _ in range(n_samples):
        inputs = [random.gauss(0, 1) for _ in range(n_inputs)]
        for neuron_idx in range(hidden_size):
            z = sum(w * x for w, x in zip(weights[neuron_idx], inputs)) + biases[neuron_idx]
            if relu(z) > 0:
                fire_counts[neuron_idx] += 1

    dead = sum(1 for c in fire_counts if c == 0)
    rarely_fire = sum(1 for c in fire_counts if 0 < c < n_samples * 0.05)
    healthy = hidden_size - dead - rarely_fire

    print(f"\nDead Neuron Report ({hidden_size} neurons, {n_samples} samples):")
    print(f"  Dead (never fired):     {dead}")
    print(f"  Barely alive (<5%):     {rarely_fire}")
    print(f"  Healthy:                {healthy}")
    print(f"  Dead neuron rate:       {dead/hidden_size*100:.1f}%")

    for i, c in enumerate(fire_counts):
        status = "DEAD" if c == 0 else "WEAK" if c < n_samples * 0.05 else "OK"
        bar = "#" * (c * 40 // n_samples)
        print(f"  Neuron {i:2d}: {c:4d}/{n_samples} fires [{status:4s}] {bar}")

dead_neuron_detector()
```

### Passo 5: confronto dell'addestramento -- Sigmoid contro ReLU contro GELU

Addestra la stessa rete a due layer sul dataset del cerchio (punti dentro il cerchio = classe 1, fuori = classe 0) con tre attivazioni diverse. Confronta la velocità di convergenza.

```python
def make_circle_data(n=200, seed=42):
    random.seed(seed)
    data = []
    for _ in range(n):
        x = random.uniform(-2, 2)
        y = random.uniform(-2, 2)
        label = 1.0 if x * x + y * y < 1.5 else 0.0
        data.append(([x, y], label))
    return data


class ActivationNetwork:
    def __init__(self, activation_fn, activation_deriv, hidden_size=8, lr=0.1):
        random.seed(0)
        self.act = activation_fn
        self.act_d = activation_deriv
        self.lr = lr
        self.hidden_size = hidden_size

        self.w1 = [[random.gauss(0, 0.5) for _ in range(2)] for _ in range(hidden_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [random.gauss(0, 0.5) for _ in range(hidden_size)]
        self.b2 = 0.0

    def forward(self, x):
        self.x = x
        self.z1 = []
        self.h = []
        for i in range(self.hidden_size):
            z = self.w1[i][0] * x[0] + self.w1[i][1] * x[1] + self.b1[i]
            self.z1.append(z)
            self.h.append(self.act(z))

        self.z2 = sum(self.w2[i] * self.h[i] for i in range(self.hidden_size)) + self.b2
        self.out = sigmoid(self.z2)
        return self.out

    def backward(self, target):
        error = self.out - target
        d_out = error * self.out * (1 - self.out)

        for i in range(self.hidden_size):
            d_h = d_out * self.w2[i] * self.act_d(self.z1[i])
            self.w2[i] -= self.lr * d_out * self.h[i]
            for j in range(2):
                self.w1[i][j] -= self.lr * d_h * self.x[j]
            self.b1[i] -= self.lr * d_h
        self.b2 -= self.lr * d_out

    def train(self, data, epochs=200):
        losses = []
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            for x, y in data:
                pred = self.forward(x)
                self.backward(y)
                total_loss += (pred - y) ** 2
                if (pred >= 0.5) == (y >= 0.5):
                    correct += 1
            avg_loss = total_loss / len(data)
            accuracy = correct / len(data) * 100
            losses.append(avg_loss)
            if epoch % 50 == 0 or epoch == epochs - 1:
                print(f"    Epoch {epoch:3d}: loss={avg_loss:.4f}, accuracy={accuracy:.1f}%")
        return losses


data = make_circle_data()

configs = [
    ("Sigmoid", sigmoid, sigmoid_derivative),
    ("ReLU", relu, relu_derivative),
    ("GELU", gelu, gelu_derivative),
]

results = {}
for name, act_fn, act_d_fn in configs:
    print(f"\n=== Training with {name} ===")
    net = ActivationNetwork(act_fn, act_d_fn, hidden_size=8, lr=0.1)
    losses = net.train(data, epochs=200)
    results[name] = losses

print("\n=== Final Loss Comparison ===")
for name, losses in results.items():
    print(f"  {name:10s}: start={losses[0]:.4f} -> end={losses[-1]:.4f} (improvement: {(1 - losses[-1]/losses[0])*100:.1f}%)")
```

## Usalo

PyTorch offre tutte queste funzioni sia in forma funzionale sia come moduli:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

x = torch.randn(4, 10)

relu_out = F.relu(x)
gelu_out = F.gelu(x)
sigmoid_out = torch.sigmoid(x)
swish_out = F.silu(x)

logits = torch.randn(4, 5)
probs = F.softmax(logits, dim=1)

model = nn.Sequential(
    nn.Linear(10, 64),
    nn.GELU(),
    nn.Linear(64, 32),
    nn.GELU(),
    nn.Linear(32, 5),
)
```

Layer nascosti in un transformer: GELU. Layer nascosti in una CNN: ReLU. Layer di output per la classificazione: softmax. Layer di output per la regressione: nessuna (lineare). Layer di output per le probabilità: sigmoid. Tutto qui. Parti da questi default. Cambiali solo quando hai prove.

Le RNN e le LSTM usano tanh per lo stato nascosto e sigmoid per i gate, ma se oggi costruisci da zero, probabilmente non userai RNN. Se i neuroni muoiono nella tua rete ReLU, passa a GELU. Non ricorrere a Leaky ReLU senza un motivo specifico: GELU risolve il problema dei neuroni morti e dà un flusso del gradiente migliore.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-activation-selector.md` -- un prompt riutilizzabile che ti aiuta a scegliere la giusta funzione di attivazione per qualsiasi architettura

## Esercizi

1. Implementa la Parametric ReLU (PReLU), in cui la pendenza negativa $\alpha$ è un parametro apprendibile. Addestrala sul dataset del cerchio e confrontala con la Leaky ReLU fissa.

2. Esegui l'esperimento sul vanishing gradient con 50 layer invece di 10. Traccia l'ampiezza a ogni layer per sigmoid, tanh, ReLU e GELU. A quale layer il segnale di ciascuna attivazione arriva di fatto a zero?

3. Implementa la ELU (Exponential Linear Unit): $\text{elu}(x) = x$ se $x \gt 0$, $\alpha (e^x - 1)$ se $x \le 0$. Confronta il suo tasso di neuroni morti con quello di ReLU sulla stessa rete.

4. Costruisci un "monitor della salute dei gradienti" che gira durante l'addestramento: a ogni epoch, calcola l'ampiezza media del gradiente a ogni layer. Stampa un avviso quando il gradiente di un layer scende sotto 0.001 o supera 100.

5. Modifica il confronto dell'addestramento per usare il dataset XOR della Lesson 01 al posto dei cerchi. Quale attivazione converge più in fretta su XOR? Perché è diverso dai risultati sul cerchio?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Funzione di attivazione | "La parte non lineare" | Una funzione applicata all'output di ogni neurone che rompe la linearità, permettendo alla rete di imparare mappature non lineari |
| Vanishing gradient | "I gradienti spariscono nelle reti profonde" | I gradienti si riducono in modo esponenziale attraverso i layer quando la derivata dell'attivazione è minore di 1, rendendo i primi layer non addestrabili |
| Exploding gradient | "I gradienti esplodono" | I gradienti crescono in modo esponenziale attraverso i layer quando il moltiplicatore effettivo supera 1, causando un addestramento instabile |
| Neurone morto | "Un neurone che ha smesso di imparare" | Un neurone ReLU il cui input è permanentemente negativo, e che produce output zero e gradiente zero |
| Sigmoid | "Schiaccia i valori tra 0 e 1" | La funzione logistica $1/(1+e^{-x})$, storicamente importante ma causa vanishing gradient nelle reti profonde |
| ReLU | "Taglia i negativi a zero" | $\max(0, x)$ -- l'attivazione che ha reso pratico il deep learning preservando l'ampiezza del gradiente |
| GELU | "L'attivazione dei transformer" | Gaussian Error Linear Unit, un'attivazione liscia che pesa gli input in base alla probabilità che siano positivi |
| Swish/SiLU | "ReLU auto-gated" | $x \cdot \text{sigmoid}(x)$, scoperta tramite ricerca automatica, usata in EfficientNet |
| Softmax | "Trasforma i punteggi in probabilità" | Normalizza un vettore di logit in una distribuzione di probabilità in cui tutti i valori stanno in (0,1) e sommano a 1 |
| Leaky ReLU | "ReLU che non muore" | $\max(\alpha x, x)$ dove $\alpha$ è piccolo (0.01), previene i neuroni morti permettendo piccoli gradienti negativi |
| Saturazione | "La parte piatta della sigmoid" | Regioni in cui la derivata di un'attivazione tende a zero, bloccando il flusso del gradiente |
| Logit | "Il punteggio grezzo prima della softmax" | L'output non normalizzato del layer finale prima di applicare softmax o sigmoid |

## Letture consigliate

- Nair & Hinton, "Rectified Linear Units Improve Restricted Boltzmann Machines" (2010) -- il paper che ha introdotto ReLU e reso possibile l'addestramento di reti profonde
- Hendrycks & Gimpel, "Gaussian Error Linear Units (GELUs)" (2016) -- ha introdotto la funzione di attivazione diventata il default per i transformer
- Ramachandran et al., "Searching for Activation Functions" (2017) -- ha usato la ricerca automatica per scoprire Swish, mostrando che il design delle attivazioni si può automatizzare
- Glorot & Bengio, "Understanding the difficulty of training deep feedforward neural networks" (2010) -- il paper che ha diagnosticato i gradienti che svaniscono/esplodono e ha proposto l'inizializzazione Xavier
- Goodfellow, Bengio, Courville, "Deep Learning" Chapter 6.3 (https://www.deeplearningbook.org/) -- trattazione rigorosa delle unità nascoste e delle funzioni di attivazione
