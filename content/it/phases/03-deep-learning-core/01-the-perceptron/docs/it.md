# Il perceptron

> Il perceptron è l'atomo delle reti neurali. Aprilo e ci trovi dei pesi, un bias e una decisione.

**Type:** Build
**Languages:** Python, Julia, Rust
**Prerequisites:** Phase 1 (Linear Algebra Intuition)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Implementare un perceptron da zero in Python, inclusa la regola di aggiornamento dei pesi e la funzione di attivazione a gradino
- Spiegare perché un singolo perceptron può risolvere solo problemi linearmente separabili e mostrare il caso di fallimento dello XOR
- Costruire un perceptron multistrato componendo le porte OR, NAND e AND per risolvere lo XOR
- Addestrare una rete a due layer con attivazione sigmoide e backpropagation per imparare lo XOR in modo automatico

## Il problema

Conosci i vettori e i prodotti scalari. Sai che una matrice trasforma input in output. Ma come fa una macchina a *imparare* quale trasformazione usare?

Il perceptron risponde a questa domanda. È la macchina che apprende più semplice possibile: prendi alcuni input, moltiplicali per dei pesi, aggiungi un bias e prendi una decisione binaria. Poi correggi. Tutto qui. Ogni rete neurale mai costruita è fatta di strati di questa idea impilati uno sull'altro.

Capire il perceptron significa capire cosa vuol dire davvero "imparare" nel codice: aggiustare numeri finché l'output non corrisponde alla realtà.

## Il concetto

### Un neurone, una decisione

Un perceptron prende $n$ input, moltiplica ciascuno per un peso, li somma, aggiunge un bias e passa il risultato attraverso una funzione di attivazione.

```mermaid
graph LR
    x1["x1"] -- "w1" --> sum["Σ(wi*xi) + b"]
    x2["x2"] -- "w2" --> sum
    x3["x3"] -- "w3" --> sum
    bias["bias"] --> sum
    sum --> step["step(z)"]
    step --> out["output (0 or 1)"]
```

La funzione a gradino è brutale: se la somma pesata più il bias è $\ge 0$, l'output è 1. Altrimenti, l'output è 0.

```math
\text{step}(z) = \begin{cases} 1 & \text{if } z \ge 0 \\ 0 & \text{if } z < 0 \end{cases}
```

Questo è un classificatore lineare. I pesi e il bias definiscono una retta (o un iperpiano in dimensioni maggiori) che divide lo spazio degli input in due regioni.

### Il confine di decisione

Con due input, il perceptron traccia una retta nello spazio 2D:

```
  x2
  ┤
  │  Class 1        /
  │    (0)          /
  │                /
  │               / w1·x1 + w2·x2 + b = 0
  │              /
  │             /     Class 2
  │            /        (1)
  ┼───────────/──────────── x1
```

Tutto ciò che sta da un lato della retta produce 0. Tutto ciò che sta dall'altro lato produce 1. L'addestramento sposta questa retta finché non separa correttamente le classi.

### La regola di apprendimento

La regola di apprendimento del perceptron è semplice:

```
For each training example (x, y_true):
    y_pred = predict(x)
    error = y_true - y_pred

    For each weight:
        w_i = w_i + learning_rate * error * x_i
    bias = bias + learning_rate * error
```

Se la previsione è corretta, $\text{error} = 0$ e non cambia nulla. Se prevede 0 ma dovrebbe essere 1, i pesi aumentano. Se prevede 1 ma dovrebbe essere 0, i pesi diminuiscono. Il learning rate controlla quanto è grande ogni correzione.

### Il problema dello XOR

Ecco dove si rompe. Guarda queste porte logiche:

```
AND gate:           OR gate:            XOR gate:
x1  x2  out         x1  x2  out         x1  x2  out
0   0   0           0   0   0           0   0   0
0   1   0           0   1   1           0   1   1
1   0   0           1   0   1           1   0   1
1   1   1           1   1   1           1   1   0
```

AND e OR sono linearmente separabili: puoi tracciare una sola retta che separa gli 0 dagli 1. XOR no. Nessuna retta singola può separare [0,1] e [1,0] da [0,0] e [1,1].

```
AND (separable):        XOR (not separable):

  x2                      x2
  1 ┤  0     1            1 ┤  1     0
    │     /                 │
  0 ┤  0 / 0              0 ┤  0     1
    ┼──/──────── x1         ┼──────────── x1
       line works!          no single line works!
```

Questo è un limite fondamentale. Un singolo perceptron può risolvere solo problemi linearmente separabili. Minsky e Papert lo dimostrarono nel 1969, e questo quasi uccise la ricerca sulle reti neurali per un decennio.

La soluzione: impilare i perceptron in layer. Un perceptron multistrato può risolvere lo XOR combinando due decisioni lineari in una non lineare.

```figure
perceptron-boundary
```

## Costruiscilo

### Passo 1: La classe Perceptron

```python
class Perceptron:
    def __init__(self, n_inputs, learning_rate=0.1):
        self.weights = [0.0] * n_inputs
        self.bias = 0.0
        self.lr = learning_rate

    def predict(self, inputs):
        total = sum(w * x for w, x in zip(self.weights, inputs))
        total += self.bias
        return 1 if total >= 0 else 0

    def train(self, training_data, epochs=100):
        for epoch in range(epochs):
            errors = 0
            for inputs, target in training_data:
                prediction = self.predict(inputs)
                error = target - prediction
                if error != 0:
                    errors += 1
                    for i in range(len(self.weights)):
                        self.weights[i] += self.lr * error * inputs[i]
                    self.bias += self.lr * error
            if errors == 0:
                print(f"Converged at epoch {epoch + 1}")
                return
        print(f"Did not converge after {epochs} epochs")
```

### Passo 2: Addestralo sulle porte logiche

```python
and_data = [
    ([0, 0], 0),
    ([0, 1], 0),
    ([1, 0], 0),
    ([1, 1], 1),
]

or_data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 1),
]

not_data = [
    ([0], 1),
    ([1], 0),
]

print("=== AND Gate ===")
p_and = Perceptron(2)
p_and.train(and_data)
for inputs, _ in and_data:
    print(f"  {inputs} -> {p_and.predict(inputs)}")

print("\n=== OR Gate ===")
p_or = Perceptron(2)
p_or.train(or_data)
for inputs, _ in or_data:
    print(f"  {inputs} -> {p_or.predict(inputs)}")

print("\n=== NOT Gate ===")
p_not = Perceptron(1)
p_not.train(not_data)
for inputs, _ in not_data:
    print(f"  {inputs} -> {p_not.predict(inputs)}")
```

### Passo 3: Guarda lo XOR fallire

```python
xor_data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0),
]

print("\n=== XOR Gate (single perceptron) ===")
p_xor = Perceptron(2)
p_xor.train(xor_data, epochs=1000)
for inputs, expected in xor_data:
    result = p_xor.predict(inputs)
    status = "OK" if result == expected else "WRONG"
    print(f"  {inputs} -> {result} (expected {expected}) {status}")
```

Non convergerà mai. Questa è la prova concreta che un singolo perceptron non può imparare lo XOR.

### Passo 4: Risolvi lo XOR con due layer

Il trucco: $\text{XOR} = (x_1 \text{ OR } x_2) \text{ AND NOT } (x_1 \text{ AND } x_2)$. Combina tre perceptron:

```mermaid
graph LR
    x1["x1"] --> OR["OR neuron"]
    x1 --> NAND["NAND neuron"]
    x2["x2"] --> OR
    x2 --> NAND
    OR --> AND["AND neuron"]
    NAND --> AND
    AND --> out["output"]
```

```python
def xor_network(x1, x2):
    or_neuron = Perceptron(2)
    or_neuron.weights = [1.0, 1.0]
    or_neuron.bias = -0.5

    nand_neuron = Perceptron(2)
    nand_neuron.weights = [-1.0, -1.0]
    nand_neuron.bias = 1.5

    and_neuron = Perceptron(2)
    and_neuron.weights = [1.0, 1.0]
    and_neuron.bias = -1.5

    hidden1 = or_neuron.predict([x1, x2])
    hidden2 = nand_neuron.predict([x1, x2])
    output = and_neuron.predict([hidden1, hidden2])
    return output


print("\n=== XOR Gate (multi-layer network) ===")
for inputs, expected in xor_data:
    result = xor_network(inputs[0], inputs[1])
    print(f"  {inputs} -> {result} (expected {expected})")
```

Tutti e quattro i casi sono corretti. Impilare i perceptron in layer crea confini di decisione che nessun perceptron singolo può produrre.

### Passo 5: Addestra una rete a due layer

Il passo 4 ha cablato i pesi a mano. Funziona per lo XOR, ma non per i problemi reali, dove non conosci in anticipo i pesi giusti. La soluzione: sostituisci la funzione a gradino con la sigmoide e impara i pesi in modo automatico con la backpropagation.

```python
class TwoLayerNetwork:
    def __init__(self, learning_rate=0.5):
        import random
        random.seed(0)
        self.w_hidden = [[random.uniform(-1, 1), random.uniform(-1, 1)] for _ in range(2)]
        self.b_hidden = [random.uniform(-1, 1), random.uniform(-1, 1)]
        self.w_output = [random.uniform(-1, 1), random.uniform(-1, 1)]
        self.b_output = random.uniform(-1, 1)
        self.lr = learning_rate

    def sigmoid(self, x):
        import math
        x = max(-500, min(500, x))
        return 1.0 / (1.0 + math.exp(-x))

    def forward(self, inputs):
        self.inputs = inputs
        self.hidden_outputs = []
        for i in range(2):
            z = sum(w * x for w, x in zip(self.w_hidden[i], inputs)) + self.b_hidden[i]
            self.hidden_outputs.append(self.sigmoid(z))
        z_out = sum(w * h for w, h in zip(self.w_output, self.hidden_outputs)) + self.b_output
        self.output = self.sigmoid(z_out)
        return self.output

    def train(self, training_data, epochs=10000):
        for epoch in range(epochs):
            total_error = 0
            for inputs, target in training_data:
                output = self.forward(inputs)
                error = target - output
                total_error += error ** 2

                d_output = error * output * (1 - output)

                saved_w_output = self.w_output[:]
                hidden_deltas = []
                for i in range(2):
                    h = self.hidden_outputs[i]
                    hd = d_output * saved_w_output[i] * h * (1 - h)
                    hidden_deltas.append(hd)

                for i in range(2):
                    self.w_output[i] += self.lr * d_output * self.hidden_outputs[i]
                self.b_output += self.lr * d_output

                for i in range(2):
                    for j in range(len(inputs)):
                        self.w_hidden[i][j] += self.lr * hidden_deltas[i] * inputs[j]
                    self.b_hidden[i] += self.lr * hidden_deltas[i]
```

```python
net = TwoLayerNetwork(learning_rate=2.0)
net.train(xor_data, epochs=10000)
for inputs, expected in xor_data:
    result = net.forward(inputs)
    predicted = 1 if result >= 0.5 else 0
    print(f"  {inputs} -> {result:.4f} (rounded: {predicted}, expected {expected})")
```

Due differenze chiave rispetto al passo 4. Primo, la sigmoide sostituisce la funzione a gradino: è liscia, quindi i gradienti esistono. Secondo, il metodo `train` propaga l'errore all'indietro dall'output al layer nascosto, correggendo ogni peso in proporzione al suo contributo all'errore. Questa è la backpropagation in 20 righe.

Questo è il ponte verso la lezione 03. La matematica dietro `d_output` e `hidden_deltas` è la regola della catena applicata al grafo della rete. La ricaveremo per bene lì.

## Usalo

Tutto ciò che hai appena costruito da zero esiste in un solo import:

```python
from sklearn.linear_model import Perceptron as SkPerceptron
import numpy as np

X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0, 0, 0, 1])

clf = SkPerceptron(max_iter=100, tol=1e-3)
clf.fit(X, y)
print([clf.predict([x])[0] for x in X])
```

Cinque righe. La tua classe `Perceptron` di 30 righe fa la stessa cosa. La versione di sklearn aggiunge controlli di convergenza, diverse funzioni di loss e il supporto per input sparsi, ma il ciclo centrale è identico: somma pesata, funzione a gradino, aggiornamento dei pesi in caso di errore.

Il vero divario si vede su larga scala. Cosa cambia nelle reti in produzione:

- La funzione a gradino diventa sigmoide, ReLU o altre attivazioni lisce
- I pesi vengono imparati in modo automatico con la backpropagation (lezione 03)
- I layer diventano più profondi: 3, 10, 100+ layer
- Il principio resta lo stesso: ogni layer crea nuove feature dagli output del layer precedente

Un singolo perceptron può tracciare solo linee rette. Impilali, e puoi disegnare qualsiasi forma.

## Mettilo in produzione

Questa lezione produce:
- `outputs/skill-perceptron.md` - una skill che spiega quando servono architetture a singolo layer e quando multistrato

## Esercizi

1. Addestra un perceptron su una porta NAND (la porta universale: qualsiasi circuito logico si può costruire con le NAND). Verifica che i suoi pesi e il suo bias formino un confine di decisione valido.
2. Modifica la classe Perceptron per tracciare il confine di decisione ($w_1 x_1 + w_2 x_2 + b = 0$) a ogni epoch. Stampa come si sposta la retta durante l'addestramento sulla porta AND.
3. Costruisci un perceptron a 3 input che produce 1 solo quando almeno 2 dei 3 input valgono 1 (una funzione di voto a maggioranza). È linearmente separabile? Perché?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Perceptron | "Un neurone finto" | Un classificatore lineare: prodotto scalare tra input e pesi, più il bias, passato in una funzione a gradino |
| Peso | "Quanto è importante un input" | Un moltiplicatore che scala il contributo di ciascun input alla decisione |
| Bias | "La soglia" | Una costante che sposta il confine di decisione e permette al perceptron di attivarsi anche con input tutti a zero |
| Funzione di attivazione | "La cosa che schiaccia i valori" | Una funzione applicata dopo la somma pesata: funzione a gradino per i perceptron, sigmoide/ReLU per le reti moderne |
| Linearmente separabile | "Puoi tracciare una linea tra loro" | Un dataset in cui un solo iperpiano può separare perfettamente le classi |
| Problema dello XOR | "La cosa che i perceptron non sanno fare" | La prova che le reti a singolo layer non possono imparare funzioni non linearmente separabili |
| Confine di decisione | "Dove il classificatore cambia idea" | L'iperpiano $w \cdot x + b = 0$ che divide lo spazio degli input in due classi |
| Perceptron multistrato | "Una vera rete neurale" | Perceptron impilati in layer, dove l'output di ogni layer alimenta l'input del layer successivo |

## Letture consigliate

- Frank Rosenblatt, "The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain" (1958) -- il paper originale da cui è partito tutto
- Minsky & Papert, "Perceptrons" (1969) -- il libro che dimostrò che lo XOR non era risolvibile da reti a singolo layer e uccise la ricerca sui perceptron per un decennio
- Michael Nielsen, "Neural Networks and Deep Learning", Chapter 1 (http://neuralnetworksanddeeplearning.com/) -- gratuito online, la migliore spiegazione visiva di come i perceptron si compongono in reti
