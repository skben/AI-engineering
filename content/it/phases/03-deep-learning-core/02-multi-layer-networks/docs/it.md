# Reti multistrato e forward pass

> Un neurone traccia una retta. Impilane tanti, e puoi disegnare qualsiasi cosa.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 01 (Math Foundations), Lesson 03.01 (The Perceptron)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Costruire da zero una rete multistrato con le classi Layer e Network che eseguono un forward pass completo
- Seguire le dimensioni delle matrici attraverso ogni layer di una rete e individuare le incompatibilità di forma
- Spiegare come impilare attivazioni non lineari permetta a una rete di imparare confini di decisione curvi
- Risolvere il problema dello XOR con un'architettura 2-2-1 e pesi sigmoide regolati a mano

## Il problema

Un singolo neurone traccia rette. Tutto qui. Una sola linea retta attraverso i tuoi dati. Ogni problema reale dell'AI (riconoscimento di immagini, comprensione del linguaggio, giocare a Go) richiede curve. Impilare i neuroni in layer è il modo per ottenere le curve.

Nel 1969 Minsky e Papert dimostrarono che questo limite era fatale: una rete a singolo layer non può imparare lo XOR. Non "fatica a imparare": matematicamente non può. La tabella di verità dello XOR mette [0,1] e [1,0] da una parte, [0,0] e [1,1] dall'altra. Nessuna retta singola li separa.

Questo prosciugò i finanziamenti alle reti neurali per oltre un decennio. Col senno di poi la soluzione era ovvia: smettere di usare un solo layer. Impilare i neuroni in layer. Lasciare che il primo layer ritagli lo spazio degli input in nuove feature, e che il secondo layer combini quelle feature in decisioni che nessuna retta singola potrebbe prendere.

Quella pila è la rete multistrato. È la base di ogni modello di deep learning in produzione oggi. Il forward pass (i dati che scorrono dall'input attraverso i layer nascosti fino all'output) è la prima cosa da costruire prima che qualsiasi altra cosa funzioni.

## Il concetto

### Layer: input, nascosti, output

Una rete multistrato ha tre tipi di layer:

**Layer di input**: non è davvero un layer. Contiene i dati grezzi. Due feature significano due nodi di input. Qui non avviene alcun calcolo.

**Layer nascosti**: qui avviene il lavoro. Ogni neurone prende tutti gli output del layer precedente, applica pesi e un bias, poi passa il risultato in una funzione di attivazione. Si chiamano "nascosti" perché non vedi mai questi valori direttamente nei dati di addestramento.

**Layer di output**: la risposta finale. Per la classificazione binaria, un neurone con sigmoide. Per la classificazione multiclasse, un neurone per classe.

```mermaid
graph LR
    subgraph Input["Input Layer"]
        x1["x1"]
        x2["x2"]
    end
    subgraph Hidden["Hidden Layer (3 neurons)"]
        h1["h1"]
        h2["h2"]
        h3["h3"]
    end
    subgraph Output["Output Layer"]
        y["y"]
    end
    x1 --> h1
    x1 --> h2
    x1 --> h3
    x2 --> h1
    x2 --> h2
    x2 --> h3
    h1 --> y
    h2 --> y
    h3 --> y
```

Questa è una rete 2-3-1. Due input, tre neuroni nascosti, un output. Ogni connessione porta un peso. Ogni neurone (tranne quelli di input) porta un bias.

Ogni layer produce un vettore di numeri chiamato stato nascosto (hidden state). Per il testo, gli stati nascosti aumentano la dimensionalità: codificano una parola come 768 numeri per catturarne il significato semantico. Per le immagini, la riducono: comprimono milioni di pixel in una rappresentazione gestibile. È nello stato nascosto che vive l'apprendimento.

### Neuroni e attivazioni

Ogni neurone fa tre cose:

1. Moltiplica ogni input per il peso corrispondente
2. Somma tutti i prodotti e aggiunge un bias
3. Passa la somma in una funzione di attivazione

Per ora l'attivazione è la sigmoide:

```math
\text{sigmoid}(z) = \frac{1}{1 + e^{-z}}
```

La sigmoide schiaccia qualsiasi numero nell'intervallo (0, 1). Input molto positivi spingono verso 1. Input molto negativi spingono verso 0. Lo zero va in 0.5. Questa curva liscia è ciò che rende possibile l'apprendimento: a differenza del gradino netto del perceptron, la sigmoide ha un gradiente ovunque.

### Forward pass: come scorrono i dati

Il forward pass spinge i dati di input attraverso la rete, layer dopo layer, finché non raggiungono l'output. Durante il forward pass non avviene alcun apprendimento. È puro calcolo: moltiplica, somma, attiva, ripeti.

```mermaid
graph TD
    X["Input: [x1, x2]"] --> WH["Multiply by Weight Matrix W1 (2x3)"]
    WH --> BH["Add Bias Vector b1 (3,)"]
    BH --> AH["Apply sigmoid to each element"]
    AH --> H["Hidden Output: [h1, h2, h3]"]
    H --> WO["Multiply by Weight Matrix W2 (3x1)"]
    WO --> BO["Add Bias Vector b2 (1,)"]
    BO --> AO["Apply sigmoid"]
    AO --> Y["Output: y"]
```

A ogni layer avvengono tre operazioni in sequenza:

```math
\begin{aligned}
z &= W \cdot \text{input} + b \quad \text{(linear transformation)} \\
a &= \text{sigmoid}(z) \quad \text{(activation)}
\end{aligned}
```

L'output di un layer diventa l'input del successivo. Questo è l'intero forward pass.

### Dimensioni delle matrici

Seguire le dimensioni è la singola abilità di debug più importante nel deep learning. Ecco la rete 2-3-1:

| Passo | Operazione | Dimensioni | Forma del risultato |
|------|-----------|------------|-------------|
| Input | $x$ | -- | (2,) |
| Lineare nascosto | $W_1 x + b_1$ | $W_1$: (3, 2), $b_1$: (3,) | (3,) |
| Attivazione nascosta | $\text{sigmoid}(z_1)$ | -- | (3,) |
| Lineare di output | $W_2 h + b_2$ | $W_2$: (1, 3), $b_2$: (1,) | (1,) |
| Attivazione di output | $\text{sigmoid}(z_2)$ | -- | (1,) |

La regola: la matrice dei pesi $W$ al layer $k$ ha forma (neurons_in_layer_k, neurons_in_layer_k_minus_1). Le righe corrispondono al layer corrente. Le colonne corrispondono al layer precedente. Se le forme non si allineano, hai un bug.

### Teorema di approssimazione universale

Nel 1989 George Cybenko dimostrò una cosa notevole: una rete neurale con un solo layer nascosto e abbastanza neuroni può approssimare qualsiasi funzione continua con qualsiasi precisione desiderata.

Questo non significa che un solo layer nascosto sia sempre la scelta migliore. Significa che l'architettura è teoricamente capace. In pratica, le reti più profonde (più layer, meno neuroni per layer) imparano le stesse funzioni con molti meno parametri totali rispetto alle reti poco profonde e larghe. È per questo che il deep learning funziona.

L'intuizione: ogni neurone del layer nascosto impara una "gobba", cioè una feature. Abbastanza gobbe messe nei punti giusti possono approssimare qualsiasi curva liscia. Più neuroni, più gobbe, approssimazione migliore.

```mermaid
graph LR
    subgraph FewNeurons["4 Hidden Neurons"]
        A["Rough approximation"]
    end
    subgraph MoreNeurons["16 Hidden Neurons"]
        B["Close approximation"]
    end
    subgraph ManyNeurons["64 Hidden Neurons"]
        C["Near-perfect fit"]
    end
    FewNeurons --> MoreNeurons --> ManyNeurons
```

### Componibilità

Le reti neurali sono componibili. Puoi impilarle, concatenarle, eseguirle in parallelo. Un modello Whisper usa una rete encoder per elaborare l'audio e una rete decoder separata per generare il testo. Gli LLM moderni sono solo decoder. BERT è solo encoder. T5 è encoder-decoder. La scelta dell'architettura definisce cosa può fare il modello.

```figure
mlp-forward
```

## Costruiscilo

Python puro. Niente numpy. Ogni operazione sulle matrici scritta da zero.

### Passo 1: Attivazione sigmoide

```python
import math

def sigmoid(x):
    x = max(-500.0, min(500.0, x))
    return 1.0 / (1.0 + math.exp(-x))
```

Il limite a [-500, 500] evita l'overflow. `math.exp(500)` è grande ma finito. `math.exp(1000)` è infinito.

### Passo 2: La classe Layer

L'operazione più importante di tutto il deep learning è la moltiplicazione tra matrici. Ogni layer, ogni attention head, ogni forward pass: sono matmul fino in fondo. Un layer lineare prende un vettore di input, lo moltiplica per una matrice dei pesi e aggiunge un vettore di bias: $y = Wx + b$. Quell'unica equazione è il 90% del calcolo in una rete neurale.

Un layer contiene una matrice dei pesi e un vettore di bias. Il suo metodo forward prende un vettore di input e restituisce l'output attivato.

```python
class Layer:
    def __init__(self, n_inputs, n_neurons, weights=None, biases=None):
        if weights is not None:
            self.weights = weights
        else:
            import random
            self.weights = [
                [random.uniform(-1, 1) for _ in range(n_inputs)]
                for _ in range(n_neurons)
            ]
        if biases is not None:
            self.biases = biases
        else:
            self.biases = [0.0] * n_neurons

    def forward(self, inputs):
        self.last_input = inputs
        self.last_output = []
        for neuron_idx in range(len(self.weights)):
            z = sum(
                w * x for w, x in zip(self.weights[neuron_idx], inputs)
            )
            z += self.biases[neuron_idx]
            self.last_output.append(sigmoid(z))
        return self.last_output
```

La matrice dei pesi ha forma (n_neurons, n_inputs). Ogni riga contiene i pesi di un neurone su tutti gli input. Il metodo forward scorre i neuroni, calcola la somma pesata più il bias, applica la sigmoide e raccoglie i risultati.

### Passo 3: La classe Network

Una rete è una lista di layer. Il forward pass li concatena: l'output del layer $k$ alimenta il layer $k+1$.

```python
class Network:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, inputs):
        current = inputs
        for layer in self.layers:
            current = layer.forward(current)
        return current
```

Questo è l'intero forward pass. Quattro righe di logica. I dati entrano, scorrono attraverso ogni layer ed escono dall'altra parte.

### Passo 4: XOR con pesi regolati a mano

Nella lezione 01 abbiamo risolto lo XOR combinando perceptron OR, NAND e AND. Ora fai la stessa cosa con le nostre classi Layer e Network. L'architettura 2-2-1: due input, due neuroni nascosti, un output.

```python
hidden = Layer(
    n_inputs=2,
    n_neurons=2,
    weights=[[20.0, 20.0], [-20.0, -20.0]],
    biases=[-10.0, 30.0],
)

output = Layer(
    n_inputs=2,
    n_neurons=1,
    weights=[[20.0, 20.0]],
    biases=[-30.0],
)

xor_net = Network([hidden, output])

xor_data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0),
]

for inputs, expected in xor_data:
    result = xor_net.forward(inputs)
    predicted = 1 if result[0] >= 0.5 else 0
    print(f"  {inputs} -> {result[0]:.6f} (rounded: {predicted}, expected: {expected})")
```

I pesi grandi (20, -20) fanno comportare la sigmoide come una funzione a gradino. Il primo neurone nascosto approssima l'OR. Il secondo approssima il NAND. Il neurone di output li combina in un AND, e il risultato è lo XOR.

### Passo 5: Classificazione di un cerchio

Un problema più difficile: classificare punti 2D come interni o esterni a un cerchio di raggio 0.5 centrato nell'origine. Serve un confine di decisione curvo, impossibile per un singolo perceptron.

```python
import random
import math

random.seed(42)

data = []
for _ in range(200):
    x = random.uniform(-1, 1)
    y = random.uniform(-1, 1)
    label = 1 if (x * x + y * y) < 0.25 else 0
    data.append(([x, y], label))

circle_net = Network([
    Layer(n_inputs=2, n_neurons=8),
    Layer(n_inputs=8, n_neurons=1),
])
```

Con pesi casuali, la rete non classificherà bene. Ma il forward pass gira comunque. È proprio questo il punto: il forward pass è solo calcolo. Imparare i pesi giusti è compito della backpropagation, che arriva nella lezione 03.

```python
correct = 0
for inputs, expected in data:
    result = circle_net.forward(inputs)
    predicted = 1 if result[0] >= 0.5 else 0
    if predicted == expected:
        correct += 1

print(f"Accuracy with random weights: {correct}/{len(data)} ({100*correct/len(data):.1f}%)")
```

I pesi casuali danno un'accuratezza scarsa, spesso peggiore che indovinare sempre la classe di maggioranza. Dopo l'addestramento (lezione 03), questa stessa architettura con 8 neuroni nascosti traccerà un confine curvo che separa l'interno dall'esterno.

## Usalo

PyTorch fa tutto quanto sopra in quattro righe:

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(2, 8),
    nn.Sigmoid(),
    nn.Linear(8, 1),
    nn.Sigmoid(),
)

x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
output = model(x)
print(output)
```

`nn.Linear(2, 8)` è la tua classe Layer: matrice dei pesi di forma (8, 2), vettore di bias di forma (8,). `nn.Sigmoid()` è la tua funzione sigmoide applicata elemento per elemento. `nn.Sequential` è la tua classe Network: concatena i layer in ordine.

La differenza sta nella velocità e nella scala. PyTorch gira su GPU, gestisce batch di milioni di campioni e calcola automaticamente i gradienti per la backpropagation. Ma la logica del forward pass è identica a quella che hai appena costruito da zero.

## Mettilo in produzione

Questa lezione produce un prompt riutilizzabile per progettare architetture di rete:

- `outputs/prompt-network-architect.md`

Usalo quando devi decidere quanti layer usare, quanti neuroni per layer e quali funzioni di attivazione scegliere per un dato problema.

## Esercizi

1. Costruisci una rete 2-4-2-1 (due layer nascosti) ed esegui il forward pass sui dati dello XOR con pesi casuali. Stampa gli output intermedi dei layer nascosti per vedere come si trasforma la rappresentazione a ogni layer.

2. Cambia la dimensione del layer nascosto nel classificatore del cerchio da 8 a 2, poi a 32. Esegui ogni volta il forward pass con pesi casuali. Il numero di neuroni nascosti cambia l'intervallo o la distribuzione dell'output? Perché?

3. Implementa un metodo `count_parameters` nella classe Network che restituisca il numero totale di pesi e bias addestrabili. Provalo su una rete 784-256-128-10 (l'architettura classica per MNIST). Quanti parametri ha?

4. Costruisci un forward pass per una rete 3-4-4-2. Dalle in input valori di colore RGB (normalizzati tra 0 e 1) e osserva i due output. È l'architettura di un semplice classificatore di colori con due classi.

5. Sostituisci la sigmoide con una funzione "leaky step": restituisci 0.01 * z se z < 0, altrimenti 1.0. Esegui il forward pass sullo XOR con gli stessi pesi regolati a mano del passo 4. Funziona ancora? Perché la sigmoide liscia è preferita ai tagli netti?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Forward pass | "Eseguire il modello" | Spingere l'input attraverso ogni layer (moltiplica per i pesi, aggiungi il bias, attiva) per produrre un output |
| Layer nascosto | "La parte in mezzo" | Qualsiasi layer tra input e output i cui valori non si osservano direttamente nei dati |
| Rete multistrato | "Una rete neurale profonda" | Layer di neuroni impilati in sequenza, dove l'output di ogni layer alimenta l'input del successivo |
| Funzione di attivazione | "La non linearità" | Una funzione applicata dopo la trasformazione lineare che introduce curve nel confine di decisione |
| Sigmoide | "La curva a S" | $\sigma(z) = 1/(1+e^{-z})$, schiaccia qualsiasi numero reale in (0,1), liscia e differenziabile ovunque |
| Matrice dei pesi | "I parametri" | Una matrice $W$ di forma (current_layer_neurons, previous_layer_neurons) che contiene le intensità di connessione apprendibili |
| Vettore di bias | "L'offset" | Un vettore aggiunto dopo la moltiplicazione matriciale che permette ai neuroni di attivarsi anche quando tutti gli input sono zero |
| Approssimazione universale | "Le reti neurali possono imparare tutto" | Un singolo layer nascosto con abbastanza neuroni può approssimare qualsiasi funzione continua, ma "abbastanza" può voler dire miliardi |
| Trasformazione lineare | "Il passo della moltiplicazione matriciale" | $z = W x + b$, il calcolo prima dell'attivazione, che mappa gli input in un nuovo spazio |
| Confine di decisione | "Dove il classificatore cambia idea" | La superficie nello spazio degli input dove l'output della rete attraversa la soglia di classificazione |

## Letture consigliate

- Michael Nielsen, "Neural Networks and Deep Learning", Chapter 1-2 (http://neuralnetworksanddeeplearning.com/) -- la spiegazione gratuita più chiara dei forward pass e della struttura delle reti, con visualizzazioni interattive
- Cybenko, "Approximation by Superpositions of a Sigmoidal Function" (1989) -- il paper originale sul teorema di approssimazione universale, sorprendentemente leggibile
- 3Blue1Brown, "But what is a neural network?" (https://www.youtube.com/watch?v=aircAruvnKk) -- una panoramica visiva di 20 minuti su layer, pesi e forward pass che costruisce il modello mentale giusto
- Goodfellow, Bengio, Courville, "Deep Learning", Chapter 6 (https://www.deeplearningbook.org/) -- il riferimento standard sulle reti multistrato, gratuito online
