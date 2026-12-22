# Costruisci il tuo mini framework

> Hai costruito neuroni, layer, reti, backprop, attivazioni, funzioni di loss, ottimizzatori, regolarizzazione, inizializzazione e schedule del learning rate. Tutti come pezzi separati. Ora collegali in un framework. Non PyTorch. Non TensorFlow. Il tuo.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** All of Phase 03 (Lessons 01-09)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Costruire un framework di deep learning completo (~500 righe) con Module, Linear, ReLU, Sigmoid, Dropout, BatchNorm, Sequential, funzioni di loss, ottimizzatori e DataLoader
- Spiegare l'astrazione Module (forward, backward, parameters) e perché è necessario alternare la modalità train/eval
- Collegare tutti i componenti in un training loop funzionante che addestra una rete a 4 layer sulla classificazione di cerchi
- Associare ogni componente del tuo framework al suo equivalente in PyTorch (nn.Module, nn.Sequential, optim.Adam, DataLoader)

## Il problema

Hai dieci lezioni di blocchi costruttivi sparsi in file separati. Una classe `Value` qui, un training loop là, l'inizializzazione dei pesi in un altro file, le schedule del learning rate in un altro ancora. Per addestrare una rete copi e incolli da cinque lezioni diverse e le colleghi a mano.

È ciò che risolvono i framework. PyTorch ti dà `nn.Module`, `nn.Sequential`, `optim.Adam`, `DataLoader` e un pattern di training loop che li tiene insieme. TensorFlow ti dà `keras.Layer`, `keras.Sequential`, `keras.optimizers.Adam`. Non c'è nessuna magia. Sono pattern organizzativi che permettono di definire, addestrare e valutare reti senza reinventare ogni volta l'impianto.

Costruirai la stessa cosa in ~500 righe di Python. Niente numpy. Nessuna dipendenza esterna. Un framework che può definire qualsiasi rete feedforward, addestrarla con SGD o Adam, suddividere i dati in batch, applicare dropout e batch normalization, usare qualsiasi attivazione e pianificare il learning rate.

Quando avrai finito, capirai esattamente cosa succede quando scrivi `model = nn.Sequential(...)` in PyTorch. Capirai perché esistono `model.train()` e `model.eval()`. Capirai perché `optimizer.zero_grad()` è una chiamata separata. Capirai tutto, perché hai costruito tutto.

## Il concetto

### L'astrazione Module

Ogni layer in PyTorch eredita da `nn.Module`. Un Module ha tre responsabilità:

1. **forward()** -- calcolare l'output dati gli input
2. **parameters()** -- restituire tutti i pesi addestrabili
3. **backward()** -- calcolare i gradienti (in PyTorch lo gestisce l'autograd, nel nostro caso è esplicito)

Un layer Linear è un Module. Un'attivazione ReLU è un Module. Un layer di dropout è un Module. Un layer di batch normalization è un Module. Hanno tutti la stessa interfaccia.

### Il container Sequential

`nn.Sequential` concatena i Module. Passaggio forward: fai passare i dati nel Module 1, poi nel Module 2, poi nel Module 3. Passaggio backward: percorri la catena al contrario. Il container stesso è un Module: ha forward(), parameters() e backward(). È il composite pattern: una sequenza di Module è a sua volta un Module.

### Modalità di addestramento e di valutazione

Il dropout azzera neuroni a caso durante l'addestramento, ma durante la valutazione lascia passare tutto. La batch normalization usa le statistiche del batch durante l'addestramento e le medie mobili durante la valutazione. I metodi `train()` e `eval()` alternano questo comportamento. Ogni Module ha un flag `training`.

### Ottimizzatore

L'ottimizzatore aggiorna i parametri usando i loro gradienti. SGD: `param -= lr * grad`. Adam: mantiene stime di momento e varianza, poi aggiorna. L'ottimizzatore non conosce l'architettura della rete: vede solo una lista piatta di parametri e dei loro gradienti.

### DataLoader

Il batching conta per due motivi. Primo, nei problemi grandi non puoi tenere in memoria l'intero dataset. Secondo, la discesa del gradiente a mini-batch introduce un rumore che aiuta a uscire dai minimi locali. Il DataLoader divide i dati in batch e, se vuoi, li rimescola a ogni epoch.

### Architettura del framework

```mermaid
graph TD
    subgraph "Modules"
        Linear["Linear<br/>W*x + b"]
        ReLU["ReLU<br/>max(0, x)"]
        Sigmoid["Sigmoid<br/>1/(1+e^-x)"]
        Dropout["Dropout<br/>random zero mask"]
        BatchNorm["BatchNorm<br/>normalize activations"]
    end

    subgraph "Containers"
        Sequential["Sequential<br/>chains modules"]
    end

    subgraph "Loss Functions"
        MSE["MSELoss<br/>(pred - target)^2"]
        BCE["BCELoss<br/>binary cross-entropy"]
    end

    subgraph "Optimizers"
        SGD["SGD<br/>param -= lr * grad"]
        Adam["Adam<br/>adaptive moments"]
    end

    subgraph "Data"
        DataLoader["DataLoader<br/>batching + shuffle"]
    end

    Sequential --> |"contains"| Linear
    Sequential --> |"contains"| ReLU
    Sequential --> |"forward/backward"| MSE
    SGD --> |"updates"| Sequential
    DataLoader --> |"feeds"| Sequential
```

### Training loop

```mermaid
sequenceDiagram
    participant DL as DataLoader
    participant M as Model
    participant L as Loss
    participant O as Optimizer

    loop Each Epoch
        DL->>M: batch of inputs
        M->>M: forward pass (layer by layer)
        M->>L: predictions
        L->>L: compute loss
        L->>M: backward pass (gradients)
        M->>O: parameters + gradients
        O->>M: updated parameters
        O->>O: zero gradients
    end
```

### Gerarchia dei Module

```mermaid
classDiagram
    class Module {
        +forward(x)
        +backward(grad)
        +parameters()
        +train()
        +eval()
    }

    class Linear {
        -weights
        -biases
        +forward(x)
        +backward(grad)
    }

    class ReLU {
        +forward(x)
        +backward(grad)
    }

    class Sequential {
        -modules[]
        +forward(x)
        +backward(grad)
        +parameters()
    }

    Module <|-- Linear
    Module <|-- ReLU
    Module <|-- Sequential
    Sequential *-- Module
```

```figure
gradient-clipping
```

## Costruiscilo

### Passo 1: classe base Module

L'interfaccia astratta che ogni layer implementa.

```python
class Module:
    def __init__(self):
        self.training = True

    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError

    def parameters(self):
        return []

    def train(self):
        self.training = True

    def eval(self):
        self.training = False
```

### Passo 2: layer Linear

Il blocco costruttivo fondamentale. Memorizza pesi e bias, calcola Wx + b in avanti e i gradienti di pesi e input all'indietro.

```python
import math
import random


class Linear(Module):
    def __init__(self, fan_in, fan_out):
        super().__init__()
        std = math.sqrt(2.0 / fan_in)
        self.weights = [[random.gauss(0, std) for _ in range(fan_in)] for _ in range(fan_out)]
        self.biases = [0.0] * fan_out
        self.weight_grads = [[0.0] * fan_in for _ in range(fan_out)]
        self.bias_grads = [0.0] * fan_out
        self.fan_in = fan_in
        self.fan_out = fan_out
        self.input = None

    def forward(self, x):
        self.input = x
        output = []
        for i in range(self.fan_out):
            val = self.biases[i]
            for j in range(self.fan_in):
                val += self.weights[i][j] * x[j]
            output.append(val)
        return output

    def backward(self, grad):
        input_grad = [0.0] * self.fan_in
        for i in range(self.fan_out):
            self.bias_grads[i] += grad[i]
            for j in range(self.fan_in):
                self.weight_grads[i][j] += grad[i] * self.input[j]
                input_grad[j] += grad[i] * self.weights[i][j]
        return input_grad

    def parameters(self):
        params = []
        for i in range(self.fan_out):
            for j in range(self.fan_in):
                params.append((self.weights, i, j, self.weight_grads))
            params.append((self.biases, i, None, self.bias_grads))
        return params
```

### Passo 3: Module di attivazione

ReLU, Sigmoid e Tanh come Module. Ognuno memorizza ciò che serve per il passaggio backward.

```python
class ReLU(Module):
    def __init__(self):
        super().__init__()
        self.mask = None

    def forward(self, x):
        self.mask = [1.0 if v > 0 else 0.0 for v in x]
        return [max(0.0, v) for v in x]

    def backward(self, grad):
        return [g * m for g, m in zip(grad, self.mask)]


class Sigmoid(Module):
    def __init__(self):
        super().__init__()
        self.output = None

    def forward(self, x):
        self.output = []
        for v in x:
            v = max(-500, min(500, v))
            self.output.append(1.0 / (1.0 + math.exp(-v)))
        return self.output

    def backward(self, grad):
        return [g * o * (1 - o) for g, o in zip(grad, self.output)]


class Tanh(Module):
    def __init__(self):
        super().__init__()
        self.output = None

    def forward(self, x):
        self.output = [math.tanh(v) for v in x]
        return self.output

    def backward(self, grad):
        return [g * (1 - o * o) for g, o in zip(grad, self.output)]
```

### Passo 4: Module Dropout

Azzera elementi a caso durante l'addestramento. Scala gli elementi rimanenti di 1/(1-p) in modo che i valori attesi restino invariati. Durante la valutazione non fa nulla.

```python
class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p
        self.mask = None

    def forward(self, x):
        if not self.training:
            return x
        self.mask = [0.0 if random.random() < self.p else 1.0 / (1 - self.p) for _ in x]
        return [v * m for v, m in zip(x, self.mask)]

    def backward(self, grad):
        if self.mask is None:
            return grad
        return [g * m for g, m in zip(grad, self.mask)]
```

### Passo 5: Module BatchNorm

Normalizza le attivazioni a media zero e varianza unitaria per ogni feature lungo il batch. Mantiene statistiche mobili per la modalità eval.

```python
class BatchNorm(Module):
    def __init__(self, size, momentum=0.1, eps=1e-5):
        super().__init__()
        self.size = size
        self.gamma = [1.0] * size
        self.beta = [0.0] * size
        self.gamma_grads = [0.0] * size
        self.beta_grads = [0.0] * size
        self.running_mean = [0.0] * size
        self.running_var = [1.0] * size
        self.momentum = momentum
        self.eps = eps
        self.x_norm = None
        self.std_inv = None
        self.batch_input = None

    def forward_batch(self, batch):
        batch_size = len(batch)
        output_batch = []

        if self.training:
            mean = [0.0] * self.size
            for sample in batch:
                for j in range(self.size):
                    mean[j] += sample[j]
            mean = [m / batch_size for m in mean]

            var = [0.0] * self.size
            for sample in batch:
                for j in range(self.size):
                    var[j] += (sample[j] - mean[j]) ** 2
            var = [v / batch_size for v in var]

            self.std_inv = [1.0 / math.sqrt(v + self.eps) for v in var]

            self.x_norm = []
            self.batch_input = batch
            for sample in batch:
                normed = [(sample[j] - mean[j]) * self.std_inv[j] for j in range(self.size)]
                self.x_norm.append(normed)
                output = [self.gamma[j] * normed[j] + self.beta[j] for j in range(self.size)]
                output_batch.append(output)

            for j in range(self.size):
                self.running_mean[j] = (1 - self.momentum) * self.running_mean[j] + self.momentum * mean[j]
                self.running_var[j] = (1 - self.momentum) * self.running_var[j] + self.momentum * var[j]
        else:
            std_inv = [1.0 / math.sqrt(v + self.eps) for v in self.running_var]
            for sample in batch:
                normed = [(sample[j] - self.running_mean[j]) * std_inv[j] for j in range(self.size)]
                output = [self.gamma[j] * normed[j] + self.beta[j] for j in range(self.size)]
                output_batch.append(output)

        return output_batch

    def forward(self, x):
        result = self.forward_batch([x])
        return result[0]

    def backward(self, grad):
        if self.x_norm is None:
            return grad
        for j in range(self.size):
            self.gamma_grads[j] += self.x_norm[0][j] * grad[j]
            self.beta_grads[j] += grad[j]
        return [grad[j] * self.gamma[j] * self.std_inv[j] for j in range(self.size)]

    def parameters(self):
        params = []
        for j in range(self.size):
            params.append((self.gamma, j, None, self.gamma_grads))
            params.append((self.beta, j, None, self.beta_grads))
        return params
```

### Passo 6: container Sequential

Concatena i module. Il forward va da sinistra a destra, il backward da destra a sinistra.

```python
class Sequential(Module):
    def __init__(self, *modules):
        super().__init__()
        self.modules = list(modules)

    def forward(self, x):
        for module in self.modules:
            x = module.forward(x)
        return x

    def backward(self, grad):
        for module in reversed(self.modules):
            grad = module.backward(grad)
        return grad

    def parameters(self):
        params = []
        for module in self.modules:
            params.extend(module.parameters())
        return params

    def train(self):
        self.training = True
        for module in self.modules:
            module.train()

    def eval(self):
        self.training = False
        for module in self.modules:
            module.eval()
```

### Passo 7: funzioni di loss

MSE e Binary Cross-Entropy. Ognuna restituisce il valore della loss e offre un backward() che restituisce il gradiente.

```python
class MSELoss:
    def __call__(self, predicted, target):
        self.predicted = predicted
        self.target = target
        n = len(predicted)
        self.loss = sum((p - t) ** 2 for p, t in zip(predicted, target)) / n
        return self.loss

    def backward(self):
        n = len(self.predicted)
        return [2 * (p - t) / n for p, t in zip(self.predicted, self.target)]


class BCELoss:
    def __call__(self, predicted, target):
        self.predicted = predicted
        self.target = target
        eps = 1e-7
        n = len(predicted)
        self.loss = 0
        for p, t in zip(predicted, target):
            p = max(eps, min(1 - eps, p))
            self.loss += -(t * math.log(p) + (1 - t) * math.log(1 - p))
        self.loss /= n
        return self.loss

    def backward(self):
        eps = 1e-7
        n = len(self.predicted)
        grads = []
        for p, t in zip(self.predicted, self.target):
            p = max(eps, min(1 - eps, p))
            grads.append((-t / p + (1 - t) / (1 - p)) / n)
        return grads
```

### Passo 8: ottimizzatori SGD e Adam

Entrambi prendono una lista di parametri e aggiornano i pesi usando i gradienti.

```python
class SGD:
    def __init__(self, parameters, lr=0.01):
        self.params = parameters
        self.lr = lr

    def step(self):
        for container, i, j, grad_container in self.params:
            if j is not None:
                container[i][j] -= self.lr * grad_container[i][j]
            else:
                container[i] -= self.lr * grad_container[i]

    def zero_grad(self):
        for container, i, j, grad_container in self.params:
            if j is not None:
                grad_container[i][j] = 0.0
            else:
                grad_container[i] = 0.0


class Adam:
    def __init__(self, parameters, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = parameters
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = [0.0] * len(parameters)
        self.v = [0.0] * len(parameters)

    def step(self):
        self.t += 1
        for idx, (container, i, j, grad_container) in enumerate(self.params):
            if j is not None:
                g = grad_container[i][j]
            else:
                g = grad_container[i]

            self.m[idx] = self.beta1 * self.m[idx] + (1 - self.beta1) * g
            self.v[idx] = self.beta2 * self.v[idx] + (1 - self.beta2) * g * g

            m_hat = self.m[idx] / (1 - self.beta1 ** self.t)
            v_hat = self.v[idx] / (1 - self.beta2 ** self.t)

            update = self.lr * m_hat / (math.sqrt(v_hat) + self.eps)

            if j is not None:
                container[i][j] -= update
            else:
                container[i] -= update

    def zero_grad(self):
        for container, i, j, grad_container in self.params:
            if j is not None:
                grad_container[i][j] = 0.0
            else:
                grad_container[i] = 0.0
```

### Passo 9: DataLoader

Divide i dati in batch e, se richiesto, li rimescola a ogni epoch.

```python
class DataLoader:
    def __init__(self, data, batch_size=32, shuffle=True):
        self.data = data
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        indices = list(range(len(self.data)))
        if self.shuffle:
            random.shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start:start + self.batch_size]
            batch = [self.data[i] for i in batch_indices]
            inputs = [item[0] for item in batch]
            targets = [item[1] for item in batch]
            yield inputs, targets

    def __len__(self):
        return (len(self.data) + self.batch_size - 1) // self.batch_size
```

### Passo 10: addestra una rete a 4 layer sulla classificazione di cerchi

Collega tutto insieme. Definisci un modello, scegli una loss, scegli un ottimizzatore, esegui il training loop.

```python
def make_circle_data(n=500, seed=42):
    random.seed(seed)
    data = []
    for _ in range(n):
        x = random.uniform(-2, 2)
        y = random.uniform(-2, 2)
        label = 1.0 if x * x + y * y < 1.5 else 0.0
        data.append(([x, y], [label]))
    return data


def train():
    random.seed(42)

    model = Sequential(
        Linear(2, 16),
        ReLU(),
        Linear(16, 16),
        ReLU(),
        Linear(16, 8),
        ReLU(),
        Linear(8, 1),
        Sigmoid(),
    )

    criterion = BCELoss()
    optimizer = Adam(model.parameters(), lr=0.01)

    data = make_circle_data(500)
    split = int(len(data) * 0.8)
    train_data = data[:split]
    test_data = data[split:]

    loader = DataLoader(train_data, batch_size=16, shuffle=True)

    model.train()

    for epoch in range(100):
        total_loss = 0
        total_correct = 0
        total_samples = 0

        for batch_inputs, batch_targets in loader:
            batch_loss = 0
            for x, t in zip(batch_inputs, batch_targets):
                pred = model.forward(x)
                loss = criterion(pred, t)
                batch_loss += loss

                optimizer.zero_grad()
                grad = criterion.backward()
                model.backward(grad)
                optimizer.step()

                predicted_class = 1.0 if pred[0] >= 0.5 else 0.0
                if predicted_class == t[0]:
                    total_correct += 1
                total_samples += 1

            total_loss += batch_loss

        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples * 100

        if epoch % 10 == 0 or epoch == 99:
            print(f"Epoch {epoch:3d} | Loss: {avg_loss:.6f} | Train Accuracy: {accuracy:.1f}%")

    model.eval()
    correct = 0
    for x, t in test_data:
        pred = model.forward(x)
        predicted_class = 1.0 if pred[0] >= 0.5 else 0.0
        if predicted_class == t[0]:
            correct += 1
    test_accuracy = correct / len(test_data) * 100
    print(f"\nTest Accuracy: {test_accuracy:.1f}% ({correct}/{len(test_data)})")

    return model, test_accuracy
```

## Usalo

Ecco l'equivalente in PyTorch di ciò che hai appena costruito:

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 16),
    nn.ReLU(),
    nn.Linear(16, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
    nn.Sigmoid(),
)

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(100):
    model.train()
    for inputs, targets in dataloader:
        optimizer.zero_grad()
        predictions = model(inputs)
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        test_predictions = model(test_inputs)
```

La struttura è identica. `Sequential`, `Linear`, `ReLU`, `Sigmoid`, `BCELoss`, `Adam`, `zero_grad`, `backward`, `step`, `train`, `eval`. Ogni concetto corrisponde uno a uno. La differenza è che PyTorch gestisce l'autograd in automatico (non devi implementare backward() in ogni module), gira su GPU ed è ottimizzato da anni. Ma lo scheletro è lo stesso.

Ora, quando leggi codice PyTorch, sai esattamente cosa succede a ogni riga. Questa comprensione è il vero obiettivo.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-framework-architect.md` -- un prompt per progettare architetture di reti neurali usando le astrazioni di un framework

## Esercizi

1. Aggiungi una classe `SoftmaxCrossEntropyLoss` per la classificazione multiclasse. Applica la softmax alle predizioni, calcola la loss di cross-entropy e gestisci il passaggio backward combinato. Provala su un dataset a spirale con 3 classi.

2. Implementa la schedule del learning rate nell'ottimizzatore: aggiungi un metodo `set_lr()` e collega la schedule a coseno della Lezione 09. Addestra il classificatore di cerchi con warmup + coseno e confrontalo con un LR costante.

3. Aggiungi a Sequential i metodi `save()` e `load()`, che serializzano tutti i pesi in un file JSON e li ricaricano. Verifica che un modello caricato produca le stesse predizioni dell'originale.

4. Implementa il weight decay (regolarizzazione L2) nell'ottimizzatore Adam. Aggiungi un parametro `weight_decay` che a ogni passo riduce i pesi verso zero. Confronta l'addestramento con decay=0 e decay=0.01.

5. Sostituisci il training loop per singolo campione con un vero accumulo di gradienti a mini-batch: accumula i gradienti su tutti i campioni di un batch, poi dividi per la dimensione del batch ed esegui un solo passo dell'ottimizzatore. Misura se cambia la velocità di convergenza.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Module | "Un layer" | L'astrazione di base di un framework: qualsiasi cosa con forward(), backward() e parameters() |
| Sequential | "Impila i layer in ordine" | Un container che concatena i module, applicandoli in sequenza nel forward e in ordine inverso nel backward |
| Forward pass | "Esegui la rete" | Calcolare l'output facendo passare l'input attraverso ogni module in ordine |
| Backward pass | "Calcola i gradienti" | Propagare il gradiente della loss attraverso ogni module in ordine inverso per calcolare i gradienti dei parametri |
| Parameters | "I pesi addestrabili" | Tutti i valori della rete che l'ottimizzatore può aggiornare: pesi e bias |
| Optimizer | "Quello che aggiorna i pesi" | Un algoritmo che usa i gradienti per aggiornare i parametri, implementando SGD, Adam o altre regole |
| DataLoader | "Quello che fornisce i dati" | Un iteratore che divide un dataset in batch, rimescolandoli se serve a ogni epoch |
| Training mode | "model.train()" | Un flag che abilita comportamenti stocastici come il dropout e la batch normalization con le statistiche del batch |
| Evaluation mode | "model.eval()" | Un flag che disabilita il dropout e usa le statistiche mobili per la batch normalization |
| Zero grad | "Azzera i gradienti" | Riportare a zero tutti i gradienti dei parametri prima di calcolare quelli del batch successivo |

## Letture consigliate

- Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library" (2019) -- il paper che descrive le scelte di progetto di PyTorch
- Chollet, "Deep Learning with Python, Second Edition" (2021) -- il capitolo 3 tratta gli interni di Keras con la stessa astrazione module/layer
- Johnson, "Tiny-DNN" (https://github.com/tiny-dnn/tiny-dnn) -- un framework di deep learning in C++ header-only per capire gli interni di un framework
