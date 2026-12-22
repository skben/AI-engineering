# Backpropagation da zero

> La backpropagation è l'algoritmo che rende possibile l'apprendimento. Senza di essa, le reti neurali sarebbero solo costosi generatori di numeri casuali.

**Type:** Build
**Languages:** Python, Julia, Rust
**Prerequisites:** Lesson 03.02 (Multi-Layer Networks)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Implementare un motore di autograd basato su Value, che costruisce un grafo computazionale e calcola i gradienti tramite ordinamento topologico
- Derivare il passaggio all'indietro per addizione, moltiplicazione e sigmoid con la regola della catena
- Addestrare una rete multi-layer su XOR e sulla classificazione del cerchio usando solo il tuo motore di backpropagation scritto da zero
- Riconoscere il problema del vanishing gradient nelle reti sigmoid profonde e spiegare perché i gradienti si riducono in modo esponenziale

## Il problema

La tua rete ha un solo layer nascosto con 768 input e 3072 output. Sono 2.359.296 pesi. Ha fatto una previsione sbagliata. Quali pesi hanno causato l'errore? Provare ogni peso singolarmente significa 2,3 milioni di forward pass. La backpropagation calcola tutti i 2,3 milioni di gradienti in un solo passaggio all'indietro. Non è un'ottimizzazione. È la differenza tra addestrabile e impossibile.

L'approccio ingenuo: prendi un peso, spostalo di una quantità minuscola, esegui di nuovo il forward pass e misura se la loss è salita o scesa. Così ottieni il gradiente di quel peso. Ora ripeti per ogni peso della rete. Moltiplica per migliaia di passi di addestramento e milioni di dati. Ti servirebbero tempi geologici per addestrare qualcosa di utile.

La backpropagation risolve il problema. Un forward pass, un backward pass, tutti i gradienti calcolati. Il trucco è la regola della catena del calcolo differenziale, applicata in modo sistematico a un grafo computazionale. È l'algoritmo che ha reso pratico il deep learning. Senza, saremmo ancora fermi ai problemi giocattolo.

## Il concetto

### La regola della catena applicata alle reti

Hai visto la regola della catena nella Phase 01, Lesson 05. Un breve ripasso: se $y = f(g(x))$, allora $\frac{dy}{dx} = f'(g(x)) \cdot g'(x)$. Si moltiplicano le derivate lungo la catena.

In una rete neurale, la "catena" è la sequenza di operazioni dall'input alla loss. Ogni layer applica i pesi, somma i bias, passa attraverso un'attivazione. La funzione di loss confronta l'output finale con il target. La backpropagation ripercorre questa catena all'indietro, calcolando quanto ogni operazione ha contribuito all'errore.

### Grafi computazionali

Ogni forward pass costruisce un grafo. Ogni nodo è un'operazione (moltiplicazione, addizione, sigmoid). Ogni arco porta un valore in avanti e un gradiente all'indietro.

```mermaid
graph LR
    x["x"] --> mul["*"]
    w["w"] --> mul
    mul -- "z1 = w*x" --> add["+"]
    b["b"] --> add
    add -- "z2 = z1 + b" --> sig["sigmoid"]
    sig -- "a = sigmoid(z2)" --> loss["Loss"]
    y["target"] --> loss
```

Forward pass: i valori scorrono da sinistra a destra. $x$ e $w$ producono $z_1 = w x$. Aggiungi $b$ per ottenere $z_2$. La sigmoid dà l'attivazione $a$. Confronta $a$ con il target $y$ usando la funzione di loss.

Backward pass: i gradienti scorrono da destra a sinistra. Parti da $\partial L/\partial a$ (come cambia la loss al variare dell'attivazione). Moltiplica per $\partial a/\partial z_2$ (la derivata della sigmoid). Ottieni $\partial L/\partial z_2$. Dividilo in $\partial L/\partial b$ (che è uguale a $\partial L/\partial z_2$, poiché $z_2 = z_1 + b$) e $\partial L/\partial z_1$. Poi $\partial L/\partial w = \partial L/\partial z_1 \cdot x$ e $\partial L/\partial x = \partial L/\partial z_1 \cdot w$.

Ogni nodo del grafo ha un solo compito durante il backward pass: prendere il gradiente che arriva dall'alto, moltiplicarlo per la propria derivata locale e passarlo più in basso.

### Forward contro backward

```mermaid
graph TB
    subgraph Forward["Forward Pass"]
        direction LR
        f1["Input x"] --> f2["z = Wx + b"]
        f2 --> f3["a = sigmoid(z)"]
        f3 --> f4["Loss = (a - y)^2"]
    end
    subgraph Backward["Backward Pass"]
        direction RL
        b4["dL/dL = 1"] --> b3["dL/da = 2(a-y)"]
        b3 --> b2["dL/dz = dL/da * a(1-a)"]
        b2 --> b1["dL/dW = dL/dz * x\ndL/db = dL/dz"]
    end
    Forward --> Backward
```

Il forward pass memorizza ogni valore intermedio: z, a, gli input di ogni layer. Il backward pass ha bisogno di questi valori memorizzati per calcolare i gradienti. È il compromesso tra memoria e calcolo al cuore della backprop. Scambi memoria (conservare le attivazioni) con velocità (un solo passaggio invece di milioni).

### Il flusso dei gradienti in una rete

In una rete a 3 layer, i gradienti si concatenano attraverso ogni layer:

```mermaid
graph RL
    L["Loss"] -- "dL/da3" --> L3["Layer 3\na3 = sigmoid(z3)"]
    L3 -- "dL/dz3 = dL/da3 * sigmoid'(z3)" --> L2["Layer 2\na2 = sigmoid(z2)"]
    L2 -- "dL/dz2 = dL/da2 * sigmoid'(z2)" --> L1["Layer 1\na1 = sigmoid(z1)"]
    L1 -- "dL/dz1 = dL/da1 * sigmoid'(z1)" --> I["Input"]
```

A ogni layer il gradiente viene moltiplicato per la derivata della sigmoid. La derivata della sigmoid è $a(1 - a)$, che raggiunge al massimo 0.25 (quando $a = 0.5$). A tre layer di profondità, il gradiente è stato moltiplicato al più per $0.25^3 = 0.0156$. A dieci layer: $0.25^{10} = 0.000001$.

### Vanishing gradient

Questo è il problema del vanishing gradient. La sigmoid comprime il suo output tra 0 e 1. La sua derivata è sempre minore di 0.25. Impila abbastanza layer sigmoid e i gradienti si riducono a niente. I primi layer imparano a malapena, perché ricevono gradienti quasi nulli.

```
sigmoid(z):     Output range [0, 1]
sigmoid'(z):    Max value 0.25 (at z = 0)

After 5 layers:   gradient * 0.25^5 = 0.001x original
After 10 layers:  gradient * 0.25^10 = 0.000001x original
```

Per questo le reti sigmoid profonde sono quasi impossibili da addestrare. La soluzione, ReLU e le sue varianti, è l'argomento della Lesson 04. Per ora, tieni presente che la backprop funziona perfettamente. Il problema è il materiale attraverso cui lavora.

### Derivare i gradienti per una rete a 2 layer

Ecco i calcoli concreti per una rete con input $x$, layer nascosto con sigmoid, layer di output con sigmoid e loss MSE.

Forward pass:

```math
\begin{aligned}
z_1 &= W_1 x + b_1 \\
a_1 &= \text{sigmoid}(z_1) \\
z_2 &= W_2 a_1 + b_2 \\
a_2 &= \text{sigmoid}(z_2) \\
L &= (a_2 - y)^2
\end{aligned}
```

Backward pass (applicando la regola della catena passo per passo):

```math
\begin{aligned}
\frac{\partial L}{\partial a_2} &= 2(a_2 - y) \\
\frac{\partial a_2}{\partial z_2} &= a_2 (1 - a_2) \\
\frac{\partial L}{\partial z_2} &= \frac{\partial L}{\partial a_2} \cdot \frac{\partial a_2}{\partial z_2} = 2(a_2 - y) \cdot a_2 (1 - a_2) \\[6pt]
\frac{\partial L}{\partial W_2} &= \frac{\partial L}{\partial z_2} \cdot a_1 \\
\frac{\partial L}{\partial b_2} &= \frac{\partial L}{\partial z_2} \\[6pt]
\frac{\partial L}{\partial a_1} &= \frac{\partial L}{\partial z_2} \cdot W_2 \\
\frac{\partial a_1}{\partial z_1} &= a_1 (1 - a_1) \\
\frac{\partial L}{\partial z_1} &= \frac{\partial L}{\partial a_1} \cdot \frac{\partial a_1}{\partial z_1} \\[6pt]
\frac{\partial L}{\partial W_1} &= \frac{\partial L}{\partial z_1} \cdot x \\
\frac{\partial L}{\partial b_1} &= \frac{\partial L}{\partial z_1}
\end{aligned}
```

Ogni gradiente è un prodotto di derivate locali ripercorse a ritroso dalla loss. La backpropagation è tutta qui.

```figure
backprop-vanishing
```

## Costruiscilo

### Passo 1: il nodo Value

Ogni numero del nostro calcolo diventa un Value. Memorizza il proprio dato, il proprio gradiente e come è stato creato (così sa come calcolare i gradienti all'indietro).

```python
class Value:
    def __init__(self, data, children=(), op=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._children = set(children)
        self._op = op

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"
```

Ancora nessun gradiente (0.0). Ancora nessuna funzione backward (no-op). I `_children` tengono traccia di quali Value hanno prodotto questo, così più avanti possiamo ordinare topologicamente il grafo.

### Passo 2: operazioni con funzioni backward

Ogni operazione crea un nuovo Value e definisce come i gradienti ci fluiscono all'indietro.

```python
def __add__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data + other.data, (self, other), '+')

    def _backward():
        self.grad += out.grad
        other.grad += out.grad

    out._backward = _backward
    return out

def __mul__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other), '*')

    def _backward():
        self.grad += other.data * out.grad
        other.grad += self.data * out.grad

    out._backward = _backward
    return out
```

Per l'addizione: $\partial(a+b)/\partial a = 1$, $\partial(a+b)/\partial b = 1$. Quindi entrambi gli input ricevono direttamente il gradiente dell'output.

Per la moltiplicazione: $\partial(ab)/\partial a = b$, $\partial(ab)/\partial b = a$. Ogni input riceve il valore dell'altro moltiplicato per il gradiente dell'output.

Il `+=` è fondamentale. Un Value può essere usato in più operazioni. Il suo gradiente è la somma dei gradienti di tutti i percorsi.

### Passo 3: sigmoid e loss

```python
import math

def sigmoid(self):
    x = self.data
    x = max(-500, min(500, x))
    s = 1.0 / (1.0 + math.exp(-x))
    out = Value(s, (self,), 'sigmoid')

    def _backward():
        self.grad += (s * (1 - s)) * out.grad

    out._backward = _backward
    return out
```

Derivata della sigmoid: $\text{sigmoid}(x) \cdot (1 - \text{sigmoid}(x))$. Abbiamo già calcolato $\text{sigmoid}(x) = s$ durante il forward pass. Riutilizzalo. Nessun lavoro extra.

```python
def mse_loss(predicted, target):
    diff = predicted + Value(-target)
    return diff * diff
```

MSE per un singolo output: $(\text{predicted} - \text{target})^2$. Esprimiamo la sottrazione come addizione con un Value negato.

### Passo 4: il backward pass

L'ordinamento topologico garantisce che i nodi vengano elaborati nell'ordine giusto: il gradiente di un nodo è accumulato per intero prima di propagarlo.

```python
def backward(self):
    topo = []
    visited = set()

    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v._children:
                build_topo(child)
            topo.append(v)

    build_topo(self)
    self.grad = 1.0
    for v in reversed(topo):
        v._backward()
```

Si parte dalla loss (gradiente = 1.0, perché $dL/dL = 1$). Si percorre il grafo ordinato all'indietro. Il `_backward` di ogni nodo spinge i gradienti verso i suoi figli.

### Passo 5: layer e rete

```python
import random

class Neuron:
    def __init__(self, n_inputs):
        scale = (2.0 / n_inputs) ** 0.5
        self.weights = [Value(random.uniform(-scale, scale)) for _ in range(n_inputs)]
        self.bias = Value(0.0)

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.weights, x)), self.bias)
        return act.sigmoid()

    def parameters(self):
        return self.weights + [self.bias]


class Layer:
    def __init__(self, n_inputs, n_outputs):
        self.neurons = [Neuron(n_inputs) for _ in range(n_outputs)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        params = []
        for n in self.neurons:
            params.extend(n.parameters())
        return params


class Network:
    def __init__(self, sizes):
        self.layers = []
        for i in range(len(sizes) - 1):
            self.layers.append(Layer(sizes[i], sizes[i + 1]))

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
            if not isinstance(x, list):
                x = [x]
        return x[0] if len(x) == 1 else x

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0
```

Un Neuron prende gli input, calcola la somma pesata più il bias e applica la sigmoid. L'inizializzazione dei pesi scala di $\sqrt{2/n_{\text{inputs}}}$ per evitare la saturazione della sigmoid nelle reti più profonde. Un Layer è una lista di Neuron. Una Network è una lista di Layer. Il metodo `parameters()` raccoglie tutti i Value apprendibili, così possiamo aggiornarli.

### Passo 6: addestrare su XOR

```python
random.seed(42)
net = Network([2, 4, 1])

xor_data = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
]

learning_rate = 1.0

for epoch in range(1000):
    total_loss = Value(0.0)
    for inputs, target in xor_data:
        x = [Value(i) for i in inputs]
        pred = net(x)
        loss = mse_loss(pred, target)
        total_loss = total_loss + loss

    net.zero_grad()
    total_loss.backward()

    for p in net.parameters():
        p.data -= learning_rate * p.grad

    if epoch % 100 == 0:
        print(f"Epoch {epoch:4d} | Loss: {total_loss.data:.6f}")

print("\nXOR Results:")
for inputs, target in xor_data:
    x = [Value(i) for i in inputs]
    pred = net(x)
    print(f"  {inputs} -> {pred.data:.4f} (expected {target})")
```

Guarda la loss diminuire. Da previsioni casuali a output XOR corretti, guidati interamente dalla backpropagation che calcola i gradienti e sposta i pesi nella direzione giusta.

### Passo 7: classificazione del cerchio

Nella Lesson 02 hai regolato a mano i pesi per la classificazione del cerchio. Ora lascia che sia la rete a impararli.

```python
random.seed(7)

def generate_circle_data(n=100):
    data = []
    for _ in range(n):
        x1 = random.uniform(-1.5, 1.5)
        x2 = random.uniform(-1.5, 1.5)
        label = 1.0 if x1 * x1 + x2 * x2 < 1.0 else 0.0
        data.append(([x1, x2], label))
    return data

circle_data = generate_circle_data(80)

circle_net = Network([2, 8, 1])
learning_rate = 0.5

for epoch in range(2000):
    random.shuffle(circle_data)
    total_loss_val = 0.0
    for inputs, target in circle_data:
        x = [Value(i) for i in inputs]
        pred = circle_net(x)
        loss = mse_loss(pred, target)
        circle_net.zero_grad()
        loss.backward()
        for p in circle_net.parameters():
            p.data -= learning_rate * p.grad
        total_loss_val += loss.data

    if epoch % 200 == 0:
        correct = 0
        for inputs, target in circle_data:
            x = [Value(i) for i in inputs]
            pred = circle_net(x)
            predicted_class = 1.0 if pred.data > 0.5 else 0.0
            if predicted_class == target:
                correct += 1
        accuracy = correct / len(circle_data) * 100
        print(f"Epoch {epoch:4d} | Loss: {total_loss_val:.4f} | Accuracy: {accuracy:.1f}%")
```

Qui usiamo la SGD online: aggiorniamo i pesi dopo ogni campione invece di accumulare l'intero batch. Questo rompe la simmetria più in fretta ed evita la saturazione della sigmoid sull'intero paesaggio della loss. Mescolare i dati a ogni epoch impedisce alla rete di memorizzare l'ordine.

Nessuna regolazione a mano. La rete scopre da sola il confine decisionale circolare. Questo è il potere della backpropagation: tu definisci l'architettura, la funzione di loss e i dati. L'algoritmo trova i pesi.

## Usalo

PyTorch fa tutto quanto sopra in poche righe. L'idea di fondo è identica: l'autograd costruisce un grafo computazionale durante il forward pass e lo ripercorre all'indietro per calcolare i gradienti.

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(2, 4),
    nn.Sigmoid(),
    nn.Linear(4, 1),
    nn.Sigmoid(),
)
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
criterion = nn.MSELoss()

X = torch.tensor([[0,0],[0,1],[1,0],[1,1]], dtype=torch.float32)
y = torch.tensor([[0],[1],[1],[0]], dtype=torch.float32)

for epoch in range(1000):
    pred = model(X)
    loss = criterion(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("PyTorch XOR Results:")
with torch.no_grad():
    for i in range(4):
        pred = model(X[i])
        print(f"  {X[i].tolist()} -> {pred.item():.4f} (expected {y[i].item()})")
```

`loss.backward()` è il tuo `total_loss.backward()`. `optimizer.step()` è il tuo `p.data -= lr * p.grad` scritto a mano. `optimizer.zero_grad()` è il tuo `net.zero_grad()`. Stesso algoritmo, implementazione di livello industriale. PyTorch gestisce l'accelerazione GPU, la mixed precision, il gradient checkpointing e centinaia di tipi di layer. Ma il backward pass è la stessa regola della catena applicata allo stesso grafo computazionale.

L'addestramento esegue il forward pass, poi il backward pass, poi aggiorna i pesi. L'inferenza esegue solo il forward pass. Nessun gradiente, nessun aggiornamento. Questa distinzione conta perché l'inferenza è ciò che avviene in produzione. Quando chiami un'API come Claude o GPT, stai eseguendo inferenza: il tuo prompt scorre in avanti attraverso la rete e dall'altra parte escono i token. Nessun peso cambia. Capire la backprop conta perché ha dato forma a ogni peso di quella rete.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-gradient-debugger.md` -- un prompt riutilizzabile per diagnosticare problemi di gradiente (vanishing, exploding, NaN) in qualsiasi rete neurale

## Esercizi

1. Aggiungi un metodo `__sub__` alla classe Value $(a - b = a + (-1 \cdot b))$. Poi implementa un metodo `__neg__`. Verifica che i gradienti siano corretti confrontandoli con il calcolo manuale per una semplice espressione come $(a - b)^2$.

2. Aggiungi un metodo `relu` a Value (output $\max(0, x)$, la derivata è 1 se $x \gt 0$, altrimenti 0). Sostituisci la sigmoid con la relu nei layer nascosti e addestra di nuovo su XOR. Confronta la velocità di convergenza. Dovresti vedere un addestramento più rapido: è un'anticipazione della Lesson 04.

3. Implementa un metodo `__pow__` su Value per le potenze intere. Usalo per sostituire `mse_loss` con una vera espressione `(predicted - target) ** 2`. Verifica che i gradienti coincidano con quelli dell'implementazione originale.

4. Aggiungi il gradient clipping al ciclo di addestramento: dopo aver chiamato `backward()`, limita tutti i gradienti a [-1, 1]. Addestra una rete più profonda (4+ layer con sigmoid) e confronta le curve di loss con e senza clipping. È la tua prima difesa contro gli exploding gradient.

5. Costruisci una visualizzazione: dopo l'addestramento su XOR, stampa il gradiente di ogni parametro della rete. Individua quale layer ha i gradienti più piccoli. Questo mostra il problema del vanishing gradient di cui hai letto nella sezione Il concetto.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Backpropagation | "La rete impara" | Un algoritmo che calcola $\partial L/\partial w$ per ogni peso applicando la regola della catena all'indietro lungo il grafo computazionale |
| Grafo computazionale | "La struttura della rete" | Un grafo orientato aciclico in cui i nodi sono operazioni e gli archi portano valori (in avanti) e gradienti (all'indietro) |
| Regola della catena | "Moltiplica le derivate" | Se $y = f(g(x))$, allora $\frac{dy}{dx} = f'(g(x)) \cdot g'(x)$ -- il fondamento matematico della backpropagation |
| Gradiente | "La direzione della salita più ripida" | La derivata parziale della loss rispetto a un parametro -- ti dice come cambiare quel parametro per ridurre la loss |
| Vanishing gradient | "Le reti profonde non imparano" | I gradienti si riducono in modo esponenziale mentre si propagano attraverso layer con attivazioni saturanti come la sigmoid |
| Forward pass | "Eseguire la rete" | Calcolare l'output dagli input applicando in sequenza le operazioni di ogni layer e memorizzando i valori intermedi |
| Backward pass | "Calcolare i gradienti" | Percorrere il grafo computazionale in senso inverso, accumulando i gradienti a ogni nodo con la regola della catena |
| Learning rate | "Quanto velocemente impara" | Uno scalare che controlla la dimensione del passo nell'aggiornamento dei pesi: $w_{\text{new}} = w_{\text{old}} - \text{lr} \cdot \text{gradient}$ |
| Ordinamento topologico | "L'ordine giusto" | Un ordinamento dei nodi del grafo in cui ogni nodo compare dopo tutti i nodi da cui dipende -- garantisce che i gradienti siano accumulati per intero prima della propagazione |
| Autograd | "Differenziazione automatica" | Un sistema che costruisce grafi computazionali durante il calcolo in avanti e calcola automaticamente i gradienti -- ciò che fa il motore di PyTorch |

## Letture consigliate

- Rumelhart, Hinton & Williams, "Learning representations by back-propagating errors" (1986) -- il paper che ha reso la backpropagation mainstream e ha sbloccato l'addestramento delle reti multi-layer
- 3Blue1Brown, "Neural Networks" series (https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) -- la migliore spiegazione visiva della backpropagation e del flusso dei gradienti nelle reti
