# Regola della catena e differenziazione automatica

> La regola della catena è il motore di ogni rete neurale che impara.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lesson 04 (Derivatives & Gradients)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Costruire un motore di autograd minimale (classe Value) che registra le operazioni e calcola i gradienti con l'autodiff in modalità inversa
- Implementare forward e backward pass attraverso un grafo computazionale usando l'ordinamento topologico
- Costruire e addestrare un perceptron multistrato sul problema XOR usando solo il motore di autograd scritto da zero
- Verificare la correttezza dell'autodiff con il gradient checking contro le differenze finite numeriche

## Il problema

Sai calcolare le derivate di funzioni semplici. Ma una rete neurale non è una funzione semplice. È un insieme di centinaia di funzioni composte: moltiplicazione di matrici, somma del bias, applicazione dell'attivazione, di nuovo moltiplicazione di matrici, softmax, loss cross-entropy. L'output è una funzione di una funzione di una funzione.

Per addestrare la rete ti serve il gradiente della loss rispetto a ogni singolo peso. Farlo a mano è impossibile con milioni di parametri. Farlo numericamente (differenze finite) è troppo lento.

La regola della catena ti dà la matematica. La differenziazione automatica ti dà l'algoritmo. Insieme ti permettono di calcolare gradienti esatti attraverso composizioni arbitrarie di funzioni in un tempo proporzionale a un solo forward pass.

È così che funzionano PyTorch, TensorFlow e JAX. Ne costruirai una versione in miniatura da zero.

## Il concetto

### La regola della catena

Se $y = f(g(x))$, la derivata di $y$ rispetto a $x$ è:

```math
\frac{dy}{dx} = \frac{dy}{dg} \cdot \frac{dg}{dx} = f'(g(x)) \cdot g'(x)
```

Moltiplica le derivate lungo la catena. Ogni anello contribuisce con la sua derivata locale.

Esempio: $y = \sin(x^2)$

```math
\begin{aligned}
g(x) &= x^2 \qquad & g'(x) &= 2x \\
f(g) &= \sin(g) \qquad & f'(g) &= \cos(g) \\[4pt]
\frac{dy}{dx} &= \cos(x^2) \cdot 2x
\end{aligned}
```

Per composizioni più profonde la catena si estende:

```math
\begin{aligned}
y &= f(g(h(x))) \\[4pt]
\frac{dy}{dx} &= f'(g(h(x))) \cdot g'(h(x)) \cdot h'(x)
\end{aligned}
```

Ogni layer di una rete neurale è un anello di questa catena.

### Grafi computazionali

Un grafo computazionale rende visiva la regola della catena. Ogni operazione diventa un nodo. I dati scorrono in avanti nel grafo. I gradienti scorrono all'indietro.

**Forward pass (calcolo dei valori):**

```mermaid
graph TD
    x1["x1 = 2"] --> mul["* (multiply)"]
    x2["x2 = 3"] --> mul
    mul -->|"a = 6"| add["+ (add)"]
    b["b = 1"] --> add
    add -->|"c = 7"| relu["relu"]
    relu -->|"y = 7"| y["output y"]
```

**Backward pass (calcolo dei gradienti):**

```mermaid
graph TD
    dy["dy/dy = 1"] -->|"relu'(c)=1 since c>0"| dc["dy/dc = 1"]
    dc -->|"dc/da = 1"| da["dy/da = 1"]
    dc -->|"dc/db = 1"| db["dy/db = 1"]
    da -->|"da/dx1 = x2 = 3"| dx1["dy/dx1 = 3"]
    da -->|"da/dx2 = x1 = 2"| dx2["dy/dx2 = 2"]
```

Il backward pass applica la regola della catena a ogni nodo, propagando i gradienti dall'output agli input.

### Modalità forward vs modalità reverse

Ci sono due modi di applicare la regola della catena attraverso un grafo.

**La modalità forward** parte dagli input e spinge le derivate in avanti. Calcola $dx/dx = 1$ e propaga attraverso ogni operazione. È adatta quando hai pochi input e molti output.

```
Forward mode: seed dx/dx = 1, propagate forward

  x = 2       (dx/dx = 1)
  a = x^2     (da/dx = 2x = 4)
  y = sin(a)  (dy/dx = cos(a) * da/dx = cos(4) * 4 = -2.615)
```

**La modalità reverse** parte dall'output e tira indietro i gradienti. Calcola $dy/dy = 1$ e propaga attraverso ogni operazione in senso inverso. È adatta quando hai molti input e pochi output.

```
Reverse mode: seed dy/dy = 1, propagate backward

  y = sin(a)  (dy/dy = 1)
  a = x^2     (dy/da = cos(a) = cos(4) = -0.654)
  x = 2       (dy/dx = dy/da * da/dx = -0.654 * 4 = -2.615)
```

Le reti neurali hanno milioni di input (i pesi) e un solo output (la loss). La modalità reverse calcola tutti i gradienti in un solo backward pass. Per questo la backpropagation usa la modalità reverse.

| Modalità | Seme | Direzione | Ideale quando |
|------|------|-----------|-----------|
| Forward | $dx_i/dx_i = 1$ | Dall'input all'output | Pochi input, molti output |
| Reverse | $dy/dy = 1$ | Dall'output all'input | Molti input, pochi output (reti neurali) |

### Numeri duali per la modalità forward

La modalità forward si può implementare in modo elegante con i numeri duali. Un numero duale ha la forma $a + b\epsilon$ con $\epsilon^2 = 0$.

```
Dual number: (value, derivative)

(2, 1) means: value is 2, derivative w.r.t. x is 1

Arithmetic rules:
  (a, a') + (b, b') = (a+b, a'+b')
  (a, a') * (b, b') = (a*b, a'*b + a*b')
  sin(a, a')         = (sin(a), cos(a)*a')
```

Inizializza la variabile di input con derivata 1. La derivata si propaga automaticamente attraverso ogni operazione.

### Costruire un motore di autograd

Un motore di autograd ha bisogno di tre cose:

1. **Incapsulamento dei valori.** Avvolgi ogni numero in un oggetto che memorizza il suo valore e il suo gradiente.
2. **Registrazione del grafo.** Ogni operazione registra i suoi input e la funzione del gradiente locale.
3. **Backward pass.** Ordina topologicamente il grafo, poi percorrilo in senso inverso applicando la regola della catena a ogni nodo.

È esattamente ciò che fa l'`autograd` di PyTorch. La classe `torch.Tensor` incapsula i valori, registra le operazioni quando `requires_grad=True` e calcola i gradienti quando chiami `.backward()`.

### Come funziona l'autograd di PyTorch sotto il cofano

Quando scrivi codice PyTorch:

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2 + 3 * x + 1
y.backward()
print(x.grad)  # 7.0 = 2*x + 3 = 2*2 + 3
```

Internamente PyTorch:

1. Crea un nodo `Tensor` per `x` con `requires_grad=True`
2. Ogni operazione (`**`, `*`, `+`) crea un nuovo nodo e registra la funzione backward
3. `y.backward()` avvia l'autodiff in modalità reverse attraverso il grafo registrato
4. La `grad_fn` di ogni nodo calcola i gradienti locali e li passa ai nodi padre
5. I gradienti si accumulano negli attributi `.grad` tramite somma (non sostituzione)

Il grafo è dinamico (define-by-run). Un nuovo grafo viene costruito a ogni forward pass. Per questo PyTorch supporta il controllo di flusso (if/else, cicli) dentro i modelli.

```figure
chain-rule
```

## Costruiscilo

### Passo 1: la classe Value

```python
class Value:
    def __init__(self, data, children=(), op=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(children)
        self._op = op

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"
```

Ogni `Value` memorizza il suo dato numerico, il suo gradiente (inizialmente zero), una funzione backward e i puntatori ai nodi figli che l'hanno prodotto.

### Passo 2: operazioni aritmetiche con tracciamento del gradiente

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

    def relu(self):
        out = Value(max(0, self.data), (self,), 'relu')
        def _backward():
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out
```

Ogni operazione crea una closure che sa come calcolare i gradienti locali e moltiplicarli per il gradiente a monte (`out.grad`). Il `+=` gestisce il caso in cui un valore sia usato in più operazioni.

### Passo 3: il backward pass

```python
    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1.0
        for v in reversed(topo):
            v._backward()
```

L'ordinamento topologico garantisce che il gradiente di ogni nodo sia completamente calcolato prima di propagarsi ai suoi figli. Il gradiente seme è 1.0 ($dy/dy = 1$).

### Passo 4: più operazioni per un motore completo

La classe Value di base gestisce addizione, moltiplicazione e relu. Un vero motore di autograd ha bisogno di più operazioni. Ecco quelle che servono per costruire reti neurali:

```python
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return other + (-self)

    def __pow__(self, n):
        out = Value(self.data ** n, (self,), f'**{n}')
        def _backward():
            self.grad += n * (self.data ** (n - 1)) * out.grad
        out._backward = _backward
        return out

    def __truediv__(self, other):
        return self * (other ** -1) if isinstance(other, Value) else self * (Value(other) ** -1)

    def exp(self):
        import math
        e = math.exp(self.data)
        out = Value(e, (self,), 'exp')
        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def log(self):
        import math
        out = Value(math.log(self.data), (self,), 'log')
        def _backward():
            self.grad += (1.0 / self.data) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        import math
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')
        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out
```

**Perché ogni operazione conta:**

| Operazione | Regola backward | Usata in |
|-----------|--------------|---------|
| `__sub__` | Riusa add + neg | Calcolo della loss (pred - target) |
| `__pow__` | $n \cdot x^{n-1}$ | Attivazioni polinomiali, MSE ($\text{error}^2$) |
| `__truediv__` | Riusa mul + pow(-1) | Normalizzazione, scalatura del learning rate |
| `exp` | $\exp(x) \cdot \text{upstream}$ | Softmax, log-verosimiglianza |
| `log` | $(1/x) \cdot \text{upstream}$ | Loss cross-entropy, log-probabilità |
| `tanh` | $(1 - \tanh^2) \cdot \text{upstream}$ | Funzione di attivazione classica |

La parte geniale: `__sub__` e `__truediv__` sono definite in termini di operazioni già esistenti. Ottengono gradienti corretti gratis perché la regola della catena si compone attraverso le operazioni sottostanti add/mul/pow.

### Passo 5: un mini MLP da zero

Con una classe Value completa puoi costruire una rete neurale. Niente PyTorch. Niente NumPy. Solo Value e la regola della catena.

```python
import random

class Neuron:
    def __init__(self, n_inputs):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_inputs)]
        self.b = Value(0.0)

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, n_inputs, n_outputs):
        self.neurons = [Neuron(n_inputs) for _ in range(n_outputs)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

class MLP:
    def __init__(self, sizes):
        self.layers = [Layer(sizes[i], sizes[i+1]) for i in range(len(sizes)-1)]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
```

Un `Neuron` calcola `tanh(w1*x1 + w2*x2 + ... + b)`. Un `Layer` è una lista di neuroni. Un `MLP` impila i layer. Ogni peso è un `Value`, quindi chiamare `loss.backward()` propaga i gradienti a ogni parametro.

**Addestramento su XOR:**

```python
random.seed(42)
model = MLP([2, 4, 1])  # 2 inputs, 4 hidden neurons, 1 output

xs = [[0, 0], [0, 1], [1, 0], [1, 1]]
ys = [-1, 1, 1, -1]  # XOR pattern (using -1/1 for tanh)

for step in range(100):
    preds = [model(x) for x in xs]
    loss = sum((p - y) ** 2 for p, y in zip(preds, ys))

    for p in model.parameters():
        p.grad = 0.0
    loss.backward()

    lr = 0.05
    for p in model.parameters():
        p.data -= lr * p.grad

    if step % 20 == 0:
        print(f"step {step:3d}  loss = {loss.data:.4f}")

print("\nPredictions after training:")
for x, y in zip(xs, ys):
    print(f"  input={x}  target={y:2d}  pred={model(x).data:6.3f}")
```

Questo è micrograd. Un ciclo completo di addestramento di una rete neurale in Python puro con differenziazione automatica. Ogni framework commerciale di deep learning fa la stessa cosa su scala enorme.

### Passo 6: gradient checking

Come fai a sapere che la tua autodiff è corretta? La confronti con le derivate numeriche. Questo è il gradient checking.

```python
def gradient_check(build_expr, x_val, h=1e-7):
    x = Value(x_val)
    y = build_expr(x)
    y.backward()
    autodiff_grad = x.grad

    y_plus = build_expr(Value(x_val + h)).data
    y_minus = build_expr(Value(x_val - h)).data
    numerical_grad = (y_plus - y_minus) / (2 * h)

    diff = abs(autodiff_grad - numerical_grad)
    return autodiff_grad, numerical_grad, diff
```

Provalo su un'espressione complessa:

```python
def expr(x):
    return (x ** 3 + x * 2 + 1).tanh()

ad, num, diff = gradient_check(expr, 0.5)
print(f"Autodiff:  {ad:.8f}")
print(f"Numerical: {num:.8f}")
print(f"Difference: {diff:.2e}")
# Difference should be < 1e-5
```

Il gradient checking è essenziale quando implementi nuove operazioni. Se il tuo backward pass ha un bug, il controllo numerico lo individua. Ogni implementazione seria di deep learning esegue gradient check durante lo sviluppo.

**Quando usare il gradient checking:**

| Situazione | Fare il gradient check? |
|-----------|-------------------|
| Aggiungere una nuova operazione al tuo autograd | Sì, sempre |
| Fare debug di un ciclo di addestramento che non converge | Sì, controlla prima i gradienti |
| Addestramento in produzione | No, troppo lento (2 forward pass per parametro) |
| Unit test per il codice di autograd | Sì, automatizzalo |

### Passo 7: verifica con il calcolo manuale

```python
x1 = Value(2.0)
x2 = Value(3.0)
a = x1 * x2          # a = 6.0
b = a + Value(1.0)    # b = 7.0
y = b.relu()          # y = 7.0

y.backward()

print(f"y = {y.data}")          # 7.0
print(f"dy/dx1 = {x1.grad}")   # 3.0 (= x2)
print(f"dy/dx2 = {x2.grad}")   # 2.0 (= x1)
```

Controllo manuale: `y = relu(x1*x2 + 1)`. Poiché `x1*x2 + 1 = 7 > 0`, relu è l'identità.
`dy/dx1 = x2 = 3`. `dy/dx2 = x1 = 2`. Il motore coincide.

## Usalo

### Verifica con PyTorch

```python
import torch

x1 = torch.tensor(2.0, requires_grad=True)
x2 = torch.tensor(3.0, requires_grad=True)
a = x1 * x2
b = a + 1.0
y = torch.relu(b)
y.backward()

print(f"PyTorch dy/dx1 = {x1.grad.item()}")  # 3.0
print(f"PyTorch dy/dx2 = {x2.grad.item()}")  # 2.0
```

Stessi gradienti. Il tuo motore calcola lo stesso risultato di PyTorch perché la matematica è la stessa: autodiff in modalità reverse tramite la regola della catena.

### Un'espressione più complessa

```python
a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)
f = (a * b + c).relu()  # relu(2*(-3) + 10) = relu(4) = 4

f.backward()
print(f"df/da = {a.grad}")  # -3.0 (= b)
print(f"df/db = {b.grad}")  #  2.0 (= a)
print(f"df/dc = {c.grad}")  #  1.0
```

## Mettilo in produzione

Questa lezione produce:
- `outputs/skill-autodiff.md` -- una skill per costruire e fare il debug di sistemi di autograd
- `code/autodiff.py` -- un motore di autograd minimale che puoi estendere

La classe Value costruita qui è la base del ciclo di addestramento delle reti neurali nella Phase 3.

## Esercizi

1. Aggiungi `__pow__` alla classe Value in modo da poter calcolare `x ** n`. Verifica che $\frac{d}{dx}(x^3)$ in $x=2$ sia uguale a `12.0`.

2. Aggiungi `tanh` come funzione di attivazione. Verifica che $\tanh'(0) = 1$ e $\tanh'(2) = 0.0707$ (circa).

3. Costruisci un grafo computazionale per un singolo neurone: `y = relu(w1*x1 + w2*x2 + b)`. Calcola tutti e cinque i gradienti e verificali con PyTorch.

4. Implementa l'autodiff in modalità forward con i numeri duali. Crea una classe `Dual` e verifica che dia le stesse derivate del tuo motore in modalità reverse.

### Suggerimenti

**Esercizio 1.** `Value` definisce già `__pow__`. Leggi il suo `_backward` e conferma che applichi $n x^{n-1}$ al gradiente in ingresso. Esegui `x = Value(2.0)`, `y = x ** 3`, `y.backward()`; `x.grad` deve valere 12.0.

**Esercizio 2.** Usa $\tanh'(x) = 1 - \tanh(x)^2$ in `_backward`. Confronta con la tua differenza finita: $\frac{\tanh(x + h) - \tanh(x - h)}{2h}$ deve concordare in $x = 0$ e $x = 2$.

**Esercizio 3.** Costruisci `w1*x1 + w2*x2 + b` con oggetti `Value`, applica `relu` e chiama `backward`. Prima di confrontare con PyTorch, controlla a mano: se l'input di `relu` è positivo, il gradiente di `w1` è uguale a `x1`; se è negativo, tutti e cinque i gradienti sono 0.

**Esercizio 4.** Memorizza un valore e una derivata in ogni `Dual` e usa la regola del prodotto $(a, a')(b, b') = (ab, a'b + ab')$ per la moltiplicazione. Inizializza l'input con derivata 1 e confronta il risultato con `x.grad` del motore in modalità reverse per la stessa funzione.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Regola della catena | "Moltiplica le derivate" | La derivata di funzioni composte è uguale al prodotto della derivata locale di ciascuna funzione, valutata nel punto giusto |
| Grafo computazionale | "Il diagramma della rete" | Un grafo orientato aciclico in cui i nodi sono operazioni e gli archi trasportano valori (forward) o gradienti (backward) |
| Modalità forward | "Spingi le derivate in avanti" | Autodiff che propaga le derivate dagli input agli output. Un passaggio per ogni variabile di input. |
| Modalità reverse | "Backpropagation" | Autodiff che propaga i gradienti dagli output agli input. Un passaggio per ogni variabile di output. |
| Autograd | "Gradienti automatici" | Un sistema che registra le operazioni sui valori, costruisce un grafo e calcola gradienti esatti tramite la regola della catena |
| Numeri duali | "Valore più derivata" | Numeri della forma $a + b\epsilon$ ($\epsilon^2 = 0$) che trasportano l'informazione sulla derivata attraverso l'aritmetica |
| Ordinamento topologico | "Ordine di dipendenza" | Ordinare i nodi del grafo in modo che ogni nodo venga dopo tutte le sue dipendenze. Necessario per una corretta propagazione dei gradienti. |
| Accumulo del gradiente | "Somma, non sostituire" | Quando un valore alimenta più operazioni, il suo gradiente è la somma di tutti i contributi di gradiente in ingresso |
| Grafo dinamico | "Define by run" | Un grafo computazionale ricostruito a ogni forward pass, che consente il controllo di flusso Python dentro i modelli (stile PyTorch) |
| Gradient checking | "Verifica numerica" | Confrontare i gradienti dell'autodiff con i gradienti numerici alle differenze finite per verificarne la correttezza. Essenziale per il debug. |
| MLP | "Perceptron multistrato" | Una rete neurale con uno o più layer nascosti di neuroni. Ogni neurone calcola una somma pesata più il bias, poi applica una funzione di attivazione. |
| Neurone | "Somma pesata + attivazione" | L'unità di base: $\text{output} = \text{activation}(w_1 x_1 + w_2 x_2 + \cdots + b)$. Pesi e bias sono parametri apprendibili. |

## Letture consigliate

- [3Blue1Brown: Backpropagation calculus](https://www.youtube.com/watch?v=tIeHLnjs5U8) -- spiegazione visiva della regola della catena nelle reti neurali
- [PyTorch Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html) -- come funziona il sistema reale
- [Baydin et al., Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767) -- riferimento completo
