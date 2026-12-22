# Analisi matematica per il machine learning

> Le derivate ti dicono dove sta la discesa. È tutto ciò che serve a una rete neurale per imparare.

**Type:** Learn
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01-03
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Calcolare derivate numeriche e analitiche per le funzioni comuni del ML ($x^2$, sigmoide, cross-entropy)
- Implementare da zero la discesa del gradiente per minimizzare una funzione di loss in 1D e 2D
- Ricavare il gradiente di un modello di regressione lineare e addestrarlo con aggiornamenti manuali dei pesi
- Spiegare la matrice Hessiana, le approssimazioni con la serie di Taylor e il loro legame con i metodi di ottimizzazione

## Il problema

Hai una rete neurale con milioni di pesi. Ogni peso è una manopola. Devi capire in che direzione girare ogni singola manopola per rendere il modello un po' meno sbagliato. L'analisi matematica ti dà quella direzione.

Senza analisi matematica, addestrare una rete neurale significherebbe provare modifiche casuali e sperare per il meglio. Con le derivate sai esattamente come ogni peso influisce sull'errore. Giri ogni manopola nel verso giusto, ogni volta.

## Il concetto

### Cos'è una derivata?

Una derivata misura la velocità di variazione. Per una funzione $y = f(x)$, la derivata $f'(x)$ ti dice: se sposti $x$ di una quantità minuscola, di quanto cambia $y$?

Geometricamente, la derivata è la pendenza della retta tangente in un punto.

**$f(x) = x^2$:**

| $x$ | $f(x)$ | $f'(x)$ (pendenza) |
|---|------|---------------|
| 0 | 0    | 0 (piatta, sul fondo) |
| 1 | 1    | 2 |
| 2 | 4    | 4 (pendenza della tangente in questo punto) |
| 3 | 9    | 6 |

In $x=2$ la pendenza è 4. Se sposti $x$ un pochino a destra, $y$ aumenta di circa 4 volte quella quantità. In $x=0$ la pendenza è 0. Sei sul fondo della conca.

La definizione formale:

```math
f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
```

Nel codice si salta il limite e si usa semplicemente un $h$ molto piccolo. Questa è la derivata numerica.

### Derivate parziali: una variabile alla volta

Le funzioni reali hanno molti input. La loss di una rete neurale dipende da migliaia di pesi. Una derivata parziale tiene costanti tutte le variabili tranne una, poi deriva rispetto a quella.

```math
\begin{aligned}
f(x, y) &= x^2 + 3xy + y^2 \\[4pt]
\frac{\partial f}{\partial x} &= 2x + 3y \quad \text{(treat } y \text{ as a constant)} \\
\frac{\partial f}{\partial y} &= 3x + 2y \quad \text{(treat } x \text{ as a constant)}
\end{aligned}
```

Ogni derivata parziale risponde a una domanda: se sposto solo questo peso, come cambia la loss?

### Il gradiente: il vettore di tutte le derivate parziali

Il gradiente raccoglie tutte le derivate parziali in un unico vettore. Per una funzione $f(x, y, z)$, il gradiente è:

```math
\nabla f = \left[ \frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z} \right]
```

Il gradiente punta nella direzione di massima salita. Per minimizzare una funzione, vai nella direzione opposta.

**Grafico a curve di livello di $f(x,y) = x^2 + y^2$:**

La funzione forma una conca con cerchi concentrici come curve di livello. Il minimo è in (0, 0).

| Punto | $\nabla f$ | $-\nabla f$ (direzione di discesa) |
|-------|--------|----------------------------|
| (1, 1) | [2, 2] (punta in salita, lontano dal minimo) | [-2, -2] (punta in discesa, verso il minimo) |
| (0, 0) | [0, 0] (piatto, nel minimo) | [0, 0] |

Questa è la discesa del gradiente in un'immagine. Calcola il gradiente, cambialo di segno, fai un passo.

### Il legame con l'ottimizzazione

Addestrare una rete neurale è ottimizzazione. Hai una funzione di loss $L(w_1, w_2, \ldots, w_n)$ che misura quanto il modello sbaglia. Vuoi minimizzarla.

```
Gradient descent update rule:

  w_new = w_old - learning_rate * dL/dw

For every weight:
  1. Compute the partial derivative of loss with respect to that weight
  2. Subtract a small multiple of it from the weight
  3. Repeat
```

Il learning rate controlla la dimensione del passo. Troppo grande e superi il bersaglio. Troppo piccolo e avanzi a rilento.

**Paesaggio della loss (sezione 1D):**

La funzione di loss $L(w)$ forma una curva con picchi e valli al variare del peso $w$.

| Elemento | Descrizione |
|---------|-------------|
| Minimo globale | Il punto più basso dell'intera curva: la soluzione migliore |
| Minimo locale | Una valle più bassa di quelle vicine, ma non la più bassa in assoluto |
| Pendenza | La discesa del gradiente segue la pendenza in discesa da qualsiasi punto di partenza |

La discesa del gradiente segue la pendenza in discesa. Può restare bloccata nei minimi locali, ma negli spazi ad alta dimensionalità (milioni di pesi) raramente è un problema pratico.

### Derivate numeriche vs analitiche

Ci sono due modi per calcolare una derivata.

Analitico: si applicano a mano le regole di derivazione. Per $f(x) = x^2$ la derivata è $f'(x) = 2x$. Esatta. Veloce.

Numerico: si approssima usando la definizione. Si calcolano $f(x+h)$ e $f(x-h)$ per un $h$ minuscolo, poi si usa la differenza.

```
Numerical (central difference):

f'(x) ~= f(x + h) - f(x - h)
          -----------------------
                  2h

h = 0.0001 works well in practice
```

Le derivate numeriche sono più lente ma funzionano per qualsiasi funzione. Le derivate analitiche sono veloci ma richiedono di ricavare la formula. I framework per reti neurali usano un terzo approccio: la differenziazione automatica, che calcola derivate esatte in modo meccanico. La vedrai nella Phase 3.

### Derivate a mano per funzioni semplici

Queste sono le derivate che vedrai ripetutamente nel ML.

```
Function        Derivative       Used in
--------        ----------       -------
f(x) = x^2     f'(x) = 2x      Loss functions (MSE)
f(x) = wx + b  f'(w) = x        Linear layer (gradient w.r.t. weight)
                f'(b) = 1        Linear layer (gradient w.r.t. bias)
                f'(x) = w        Linear layer (gradient w.r.t. input)
f(x) = e^x     f'(x) = e^x     Softmax, attention
f(x) = ln(x)   f'(x) = 1/x     Cross-entropy loss
f(x) = 1/(1+e^-x)  f'(x) = f(x)(1-f(x))   Sigmoid activation
```

Per $f(x) = x^2$:

```
f(x) = x^2    f'(x) = 2x

  x    f(x)   f'(x)   meaning
  -2    4      -4      slope tilts left (decreasing)
  -1    1      -2      slope tilts left (decreasing)
   0    0       0      flat (minimum!)
   1    1       2      slope tilts right (increasing)
   2    4       4      slope tilts right (increasing)
```

Per $f(w) = wx + b$ con $x=3$, $b=1$:

```
f(w) = 3w + 1    f'(w) = 3

The derivative with respect to w is just x.
If x is big, a small change in w causes a big change in output.
```

### La regola della catena

Quando le funzioni sono composte, la regola della catena ti dice come derivare.

```
If y = f(g(x)), then dy/dx = f'(g(x)) * g'(x)

Example: y = (3x + 1)^2
  outer: f(u) = u^2       f'(u) = 2u
  inner: g(x) = 3x + 1    g'(x) = 3
  dy/dx = 2(3x + 1) * 3 = 6(3x + 1)
```

Le reti neurali sono catene di funzioni: input -> lineare -> attivazione -> lineare -> attivazione -> loss. La backpropagation è la regola della catena applicata ripetutamente dall'output all'input. Questo è l'intero algoritmo.

### La matrice Hessiana

Il gradiente ti dice la pendenza. L'Hessiana ti dice la curvatura.

L'Hessiana è la matrice delle derivate parziali del secondo ordine. Per una funzione $f(x_1, x_2, \ldots, x_n)$, l'elemento $(i, j)$ dell'Hessiana è:

```math
H_{ij} = \frac{\partial^2 f}{\partial x_i \, \partial x_j}
```

Per una funzione di 2 variabili $f(x, y)$:

```math
H = \begin{bmatrix} \dfrac{\partial^2 f}{\partial x^2} & \dfrac{\partial^2 f}{\partial x \, \partial y} \\[8pt] \dfrac{\partial^2 f}{\partial y \, \partial x} & \dfrac{\partial^2 f}{\partial y^2} \end{bmatrix}
```

**Cosa ti dice l'Hessiana in un punto critico (dove gradiente = 0):**

| Proprietà dell'Hessiana | Significato | Superficie di esempio |
|-----------------|---------|-----------------|
| Definita positiva (tutti gli autovalori > 0) | Minimo locale | Conca rivolta verso l'alto |
| Definita negativa (tutti gli autovalori < 0) | Massimo locale | Conca rivolta verso il basso |
| Indefinita (autovalori misti) | Punto di sella | Forma a sella di cavallo |

**Esempio:** $f(x, y) = x^2 - y^2$ (una funzione a sella)

```
df/dx = 2x       df/dy = -2y
d^2f/dx^2 = 2    d^2f/dy^2 = -2    d^2f/dxdy = 0

H = | 2   0 |
    | 0  -2 |

Eigenvalues: 2 and -2 (one positive, one negative)
--> Saddle point at (0, 0)
```

Confrontala con $f(x, y) = x^2 + y^2$ (una conca):

```
H = | 2  0 |
    | 0  2 |

Eigenvalues: 2 and 2 (both positive)
--> Local minimum at (0, 0)
```

**Perché l'Hessiana conta nel ML:**

Il metodo di Newton usa l'Hessiana per fare passi di ottimizzazione migliori della discesa del gradiente. Invece di seguire soltanto la pendenza, tiene conto della curvatura:

```math
\begin{aligned}
\text{Newton's update:} \quad & w_{\text{new}} = w_{\text{old}} - H^{-1} \cdot \text{gradient} \\
\text{Gradient descent:} \quad & w_{\text{new}} = w_{\text{old}} - \text{lr} \cdot \text{gradient}
\end{aligned}
```

Il metodo di Newton converge più in fretta perché l'Hessiana "riscala" il gradiente: le direzioni ripide ricevono passi più piccoli, quelle piatte passi più grandi.

Il problema: per una rete neurale con $N$ parametri, l'Hessiana è $N \times N$. Un modello con 1 milione di parametri richiederebbe una matrice con 1 trilione di elementi. Per questo si usano approssimazioni.

| Metodo | Cosa usa | Costo | Convergenza |
|--------|-------------|------|-------------|
| Discesa del gradiente | Solo derivate prime | $O(N)$ per passo | Lenta (lineare) |
| Metodo di Newton | Hessiana completa | $O(N^3)$ per passo | Veloce (quadratica) |
| L-BFGS | Hessiana approssimata dalla storia dei gradienti | $O(N)$ per passo | Media (superlineare) |
| Adam | Tassi adattivi per parametro (approssimazione diagonale dell'Hessiana) | $O(N)$ per passo | Media |
| Gradiente naturale | Matrice di informazione di Fisher (Hessiana statistica) | $O(N^2)$ per passo | Veloce |

Nella pratica, Adam è l'ottimizzatore predefinito per il deep learning. Approssima a basso costo l'informazione del secondo ordine tracciando media e varianza correnti dei gradienti per ogni parametro.

### Approssimazione con la serie di Taylor

Qualsiasi funzione liscia può essere approssimata localmente da un polinomio:

```math
f(x + h) = f(x) + f'(x)\,h + \frac{1}{2} f''(x)\,h^2 + \frac{1}{6} f'''(x)\,h^3 + \cdots
```

Più termini includi, migliore è l'approssimazione, ma solo vicino al punto $x$.

**Perché la serie di Taylor conta per il ML:**

- **Taylor del primo ordine = discesa del gradiente.** Quando usi $f(x + h) \approx f(x) + f'(x) h$, fai un'approssimazione lineare. La discesa del gradiente minimizza questo modello lineare scegliendo $h = -\text{lr} \cdot f'(x)$.

- **Taylor del secondo ordine = metodo di Newton.** Usando $f(x + h) \approx f(x) + f'(x) h + \frac{1}{2} f''(x) h^2$ ottieni un modello quadratico. Minimizzarlo dà $h = -f'(x)/f''(x)$, cioè il passo di Newton.

- **Progettazione della funzione di loss.** MSE e cross-entropy sono lisce, il che significa che i loro sviluppi di Taylor si comportano bene. Non è un caso. Le loss lisce rendono l'ottimizzazione prevedibile.

```
Approximation order    What it captures    Optimization method
-------------------    -----------------   -------------------
0th order (constant)   Just the value      Random search
1st order (linear)     Slope               Gradient descent
2nd order (quadratic)  Curvature           Newton's method
Higher orders          Finer structure     Rarely used in ML
```

L'idea chiave: tutta l'ottimizzazione basata sul gradiente consiste nell'approssimare localmente la funzione di loss e nel fare un passo verso il minimo di quell'approssimazione.

### Gli integrali nel ML

Le derivate ti dicono le velocità di variazione. Gli integrali calcolano accumuli: l'area sotto una curva.

Nel ML raramente calcoli integrali a mano, ma il concetto è ovunque:

**Probabilità.** Per una variabile casuale continua con densità $p(x)$:

```math
P(a < X < b) = \int_a^b p(x) \, dx
```

L'area sotto la curva di densità di probabilità tra $a$ e $b$ è la probabilità di cadere in quell'intervallo.

**Valore atteso.** L'esito medio pesato per la probabilità:

```math
\mathbb{E}[f(X)] = \int f(x) \, p(x) \, dx
```

La loss attesa su una distribuzione di dati è un integrale. L'addestramento ne minimizza un'approssimazione empirica.

**Divergenza KL.** Misura quanto due distribuzioni sono diverse:

```math
\mathrm{KL}(p \,\|\, q) = \int p(x) \log \frac{p(x)}{q(x)} \, dx
```

Usata nei VAE, nella distillazione della conoscenza e nell'inferenza bayesiana.

**Costanti di normalizzazione.** Nell'inferenza bayesiana:

```math
p(w \mid \text{data}) = \frac{p(\text{data} \mid w) \, p(w)}{\int p(\text{data} \mid w) \, p(w) \, dw}
```

Il denominatore è un integrale su tutti i possibili valori dei parametri. Spesso è intrattabile, ed è per questo che si usano approssimazioni come MCMC e l'inferenza variazionale.

| Concetto di integrale | Dove compare nel ML |
|-----------------|----------------------|
| Area sotto la curva | Probabilità dalle funzioni di densità |
| Valore atteso | Funzioni di loss, minimizzazione del rischio |
| Divergenza KL | VAE, ottimizzazione delle policy, distillazione |
| Normalizzazione | Posterior bayesiani, denominatore della softmax |
| Verosimiglianza marginale | Confronto tra modelli, evidence lower bound (ELBO) |

### Regola della catena multivariabile in un grafo computazionale

La regola della catena non si applica solo a funzioni scalari in fila. In una rete neurale le variabili si diramano e si fondono. Ecco come le derivate fluiscono in un semplice forward pass:

```mermaid
graph LR
    x["x (input)"] -->|"*w"| z1["z1 = w*x"]
    z1 -->|"+b"| z2["z2 = w*x + b"]
    z2 -->|"sigmoid"| a["a = sigmoid(z2)"]
    a -->|"loss fn"| L["L = -(y*log(a) + (1-y)*log(1-a))"]
```

Il backward pass calcola i gradienti da destra a sinistra:

```mermaid
graph RL
    dL["dL/dL = 1"] -->|"dL/da"| da["dL/da = -y/a + (1-y)/(1-a)"]
    da -->|"da/dz2 = a(1-a)"| dz2["dL/dz2 = dL/da * a(1-a)"]
    dz2 -->|"dz2/dw = x"| dw["dL/dw = dL/dz2 * x"]
    dz2 -->|"dz2/db = 1"| db["dL/db = dL/dz2 * 1"]
```

Ogni freccia moltiplica per la derivata locale. Il gradiente di qualsiasi parametro è il prodotto di tutte le derivate locali lungo il percorso dalla loss a quel parametro. Quando i percorsi si diramano e si fondono, si sommano i contributi (regola della catena multivariabile).

La backpropagation è tutta qui: la regola della catena applicata sistematicamente attraverso un grafo computazionale, dall'output agli input.

### La matrice Jacobiana

Quando una funzione mappa un vettore in un vettore (come un layer di rete neurale), la sua derivata è una matrice. La Jacobiana contiene ogni derivata parziale di ogni output rispetto a ogni input.

Per $f: \mathbb{R}^n \to \mathbb{R}^m$, la Jacobiana $J$ è una matrice $m \times n$:

| | $x_1$ | $x_2$ | ... | $x_n$ |
|---|---|---|---|---|
| $f_1$ | $\partial f_1/\partial x_1$ | $\partial f_1/\partial x_2$ | ... | $\partial f_1/\partial x_n$ |
| $f_2$ | $\partial f_2/\partial x_1$ | $\partial f_2/\partial x_2$ | ... | $\partial f_2/\partial x_n$ |
| ... | ... | ... | ... | ... |
| $f_m$ | $\partial f_m/\partial x_1$ | $\partial f_m/\partial x_2$ | ... | $\partial f_m/\partial x_n$ |

Non calcolerai le Jacobiane a mano per le reti neurali. Ci pensa PyTorch. Ma sapere che esistono ti aiuta a capire le shape nella backpropagation: se un layer mappa $\mathbb{R}^n$ in $\mathbb{R}^m$, la sua Jacobiana è $m \times n$. Il gradiente fluisce all'indietro attraverso la trasposta di questa matrice.

### Perché conta per le reti neurali

Ogni peso di una rete neurale riceve un gradiente. Il gradiente ti dice come aggiustare quel peso per ridurre la loss.

```mermaid
graph LR
    subgraph Forward["Forward Pass"]
        I["input"] --> W1["W1"] --> R["relu"] --> W2["W2"] --> S["softmax"] --> L["loss"]
    end
```

```mermaid
graph RL
    subgraph Backward["Backward Pass"]
        dL["dL/dloss"] --> dW2["dL/dW2"] --> d2["..."] --> dW1["dL/dW1"]
    end
```

Ogni aggiornamento dei pesi:
- `W1 = W1 - lr * dL/dW1`
- `W2 = W2 - lr * dL/dW2`

Il forward pass calcola la predizione e la loss. Il backward pass calcola il gradiente della loss rispetto a ogni peso. Poi ogni peso fa un piccolo passo in discesa. Ripeti per milioni di passi. Questo è il deep learning.

```figure
derivative-tangent
```

## Costruiscilo

### Passo 1: derivata numerica da zero

```python
def numerical_derivative(f, x, h=1e-7):
    return (f(x + h) - f(x - h)) / (2 * h)

def f(x):
    return x ** 2

for x in [-2, -1, 0, 1, 2]:
    numerical = numerical_derivative(f, x)
    analytical = 2 * x
    print(f"x={x:2d}  f'(x) numerical={numerical:.6f}  analytical={analytical:.1f}")
```

La derivata numerica coincide con quella analitica per molte cifre decimali.

### Passo 2: derivate parziali e gradienti

```python
def numerical_gradient(f, point, h=1e-7):
    gradient = []
    for i in range(len(point)):
        point_plus = list(point)
        point_minus = list(point)
        point_plus[i] += h
        point_minus[i] -= h
        partial = (f(point_plus) - f(point_minus)) / (2 * h)
        gradient.append(partial)
    return gradient

def f_multi(point):
    x, y = point
    return x**2 + 3*x*y + y**2

grad = numerical_gradient(f_multi, [1.0, 2.0])
print(f"Numerical gradient at (1,2): {[f'{g:.4f}' for g in grad]}")
print(f"Analytical gradient at (1,2): [2*1+3*2, 3*1+2*2] = [{2*1+3*2}, {3*1+2*2}]")
```

### Passo 3: discesa del gradiente per trovare il minimo di f(x) = x^2

```python
x = 5.0
lr = 0.1
for step in range(20):
    grad = 2 * x
    x = x - lr * grad
    print(f"step {step:2d}  x={x:8.4f}  f(x)={x**2:10.6f}")
```

Partendo da $x=5$, ogni passo si avvicina a $x=0$ (il minimo).

### Passo 4: discesa del gradiente su una funzione 2D

```python
def f_2d(point):
    x, y = point
    return x**2 + y**2

point = [4.0, 3.0]
lr = 0.1
for step in range(30):
    grad = numerical_gradient(f_2d, point)
    point = [p - lr * g for p, g in zip(point, grad)]
    loss = f_2d(point)
    if step % 5 == 0 or step == 29:
        print(f"step {step:2d}  point=({point[0]:7.4f}, {point[1]:7.4f})  f={loss:.6f}")
```

### Passo 5: confronto tra derivate numeriche e analitiche

```python
import math

test_functions = [
    ("x^2",      lambda x: x**2,          lambda x: 2*x),
    ("x^3",      lambda x: x**3,          lambda x: 3*x**2),
    ("sin(x)",   lambda x: math.sin(x),   lambda x: math.cos(x)),
    ("e^x",      lambda x: math.exp(x),   lambda x: math.exp(x)),
    ("1/x",      lambda x: 1/x,           lambda x: -1/x**2),
]

x = 2.0
print(f"{'Function':<12} {'Numerical':>12} {'Analytical':>12} {'Error':>12}")
print("-" * 50)
for name, f, df in test_functions:
    num = numerical_derivative(f, x)
    ana = df(x)
    err = abs(num - ana)
    print(f"{name:<12} {num:12.6f} {ana:12.6f} {err:12.2e}")
```

### Passo 6: calcolare numericamente l'Hessiana

```python
def hessian_2d(f, x, y, h=1e-5):
    fxx = (f(x + h, y) - 2 * f(x, y) + f(x - h, y)) / (h ** 2)
    fyy = (f(x, y + h) - 2 * f(x, y) + f(x, y - h)) / (h ** 2)
    fxy = (f(x + h, y + h) - f(x + h, y - h) - f(x - h, y + h) + f(x - h, y - h)) / (4 * h ** 2)
    return [[fxx, fxy], [fxy, fyy]]

def saddle(x, y):
    return x ** 2 - y ** 2

def bowl(x, y):
    return x ** 2 + y ** 2

H_saddle = hessian_2d(saddle, 0.0, 0.0)
H_bowl = hessian_2d(bowl, 0.0, 0.0)
print(f"Saddle Hessian: {H_saddle}")  # [[2, 0], [0, -2]] -- mixed signs
print(f"Bowl Hessian:   {H_bowl}")    # [[2, 0], [0, 2]]  -- both positive
```

L'Hessiana della funzione a sella ha autovalori 2 e -2 (segni misti, che confermano un punto di sella). La conca ha autovalori 2 e 2 (entrambi positivi, che confermano un minimo).

### Passo 7: l'approssimazione di Taylor in azione

```python
import math

def taylor_approx(f, f_prime, f_double_prime, x0, h, order=2):
    result = f(x0)
    if order >= 1:
        result += f_prime(x0) * h
    if order >= 2:
        result += 0.5 * f_double_prime(x0) * h ** 2
    return result

x0 = 0.0
for h in [0.1, 0.5, 1.0, 2.0]:
    true_val = math.sin(h)
    t1 = taylor_approx(math.sin, math.cos, lambda x: -math.sin(x), x0, h, order=1)
    t2 = taylor_approx(math.sin, math.cos, lambda x: -math.sin(x), x0, h, order=2)
    print(f"h={h:.1f}  sin(h)={true_val:.4f}  order1={t1:.4f}  order2={t2:.4f}")
```

Vicino a $x_0=0$, $\sin(x) \approx x$ (Taylor del primo ordine). L'approssimazione è eccellente per $h$ piccolo ma si degrada per $h$ grande. Per questo la discesa del gradiente funziona meglio con learning rate piccoli: ogni passo assume che l'approssimazione lineare sia accurata.

### Passo 8: perché conta per una rete neurale

```python
import random

random.seed(42)

w = random.gauss(0, 1)
b = random.gauss(0, 1)
lr = 0.01

xs = [1.0, 2.0, 3.0, 4.0, 5.0]
ys = [3.0, 5.0, 7.0, 9.0, 11.0]

for epoch in range(200):
    total_loss = 0
    dw = 0
    db = 0
    for x, y in zip(xs, ys):
        pred = w * x + b
        error = pred - y
        total_loss += error ** 2
        dw += 2 * error * x
        db += 2 * error
    dw /= len(xs)
    db /= len(xs)
    total_loss /= len(xs)
    w -= lr * dw
    b -= lr * db
    if epoch % 40 == 0 or epoch == 199:
        print(f"epoch {epoch:3d}  w={w:.4f}  b={b:.4f}  loss={total_loss:.6f}")

print(f"\nLearned: y = {w:.2f}x + {b:.2f}")
print(f"Actual:  y = 2x + 1")
```

Ogni ciclo di addestramento basato sul gradiente segue questo schema: predici, calcola la loss, calcola i gradienti, aggiorna i pesi.

## Usalo

Con NumPy le stesse operazioni sono più veloci e più concise:

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([3, 5, 7, 9, 11], dtype=float)

w, b = np.random.randn(), np.random.randn()
lr = 0.01

for epoch in range(200):
    pred = w * x + b
    error = pred - y
    loss = np.mean(error ** 2)
    dw = np.mean(2 * error * x)
    db = np.mean(2 * error)
    w -= lr * dw
    b -= lr * db

print(f"Learned: y = {w:.2f}x + {b:.2f}")
```

Hai appena costruito la discesa del gradiente da zero. PyTorch automatizza il calcolo del gradiente, ma il ciclo di aggiornamento è identico.

## Esercizi

1. Implementa `numerical_second_derivative(f, x)` chiamando due volte `numerical_derivative`. Verifica che la derivata seconda di $x^3$ in $x=2$ sia 12.
2. Usa la discesa del gradiente per trovare il minimo di $f(x, y) = (x - 3)^2 + (y + 1)^2$. Parti da $(0, 0)$. La risposta deve convergere a $(3, -1)$.
3. Aggiungi il momentum al ciclo di discesa del gradiente: mantieni un vettore velocità che accumula i gradienti passati. Confronta la velocità di convergenza con e senza momentum su $f(x) = x^4 - 3x^2$.

### Suggerimenti

**Esercizio 1.** Definisci una funzione di supporto che restituisce `numerical_derivative(f, x)` e passala di nuovo a `numerical_derivative`. Se il risultato è rumoroso, usa un passo più grande come `h=1e-4` per entrambe le chiamate; il valore in $x=2$ deve essere vicino a 12.

**Esercizio 2.** Scrivi il gradiente $(2(x - 3), 2(y + 1))$ oppure usa `numerical_gradient`, e chiama `gradient_descent_nd` partendo da $(0, 0)$. Stampa il punto ogni 10 passi; deve muoversi verso $(3, -1)$ e la loss deve scendere fino a quasi 0.

**Esercizio 3.** Tieni una velocità `v`, aggiornala come `v = momentum * v - lr * grad`, poi somma `v` a `x`. Conta i passi che ciascun metodo richiede per raggiungere un gradiente vicino a 0; il minimo è in $x = \pm\sqrt{1.5} \approx \pm 1.225$.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Derivata | "La pendenza" | La velocità di variazione di una funzione in un punto. Ti dice di quanto cambia l'output per ogni unità di variazione dell'input. |
| Derivata parziale | "Derivata di una variabile" | La derivata rispetto a una variabile mentre tutte le altre sono tenute costanti. |
| Gradiente | "Direzione di massima salita" | Un vettore di tutte le derivate parziali. Punta nella direzione in cui la funzione cresce più in fretta. |
| Discesa del gradiente | "Vai in discesa" | Sottrarre il gradiente (moltiplicato per un learning rate) dai parametri per ridurre la loss. Il cuore dell'addestramento delle reti neurali. |
| Learning rate | "Dimensione del passo" | Uno scalare che controlla quanto è grande ogni passo della discesa del gradiente. Troppo grande: diverge. Troppo piccolo: converge lentamente. |
| Regola della catena | "Moltiplica le derivate" | La regola per derivare funzioni composte: $\frac{df}{dx} = \frac{df}{dg} \cdot \frac{dg}{dx}$. La base matematica della backpropagation. |
| Jacobiana | "Matrice di derivate" | Quando una funzione mappa vettori in vettori, la Jacobiana è la matrice di tutte le derivate parziali degli output rispetto agli input. |
| Derivata numerica | "Differenze finite" | Approssimare una derivata valutando la funzione in due punti vicini e calcolando la pendenza tra di essi. |
| Backpropagation | "Autodiff in modalità inversa" | Calcolare i gradienti layer per layer dall'output all'input usando la regola della catena. Il modo in cui le reti neurali imparano. |
| Hessiana | "Matrice delle derivate seconde" | La matrice di tutte le derivate parziali del secondo ordine. Descrive la curvatura di una funzione. Un'Hessiana definita positiva in un punto critico significa minimo locale. |
| Serie di Taylor | "Approssimazione polinomiale" | Approssimare una funzione vicino a un punto usando le sue derivate: $f(x+h) \approx f(x) + f'(x)h + \frac{1}{2}f''(x)h^2 + \cdots$ La base per capire perché funzionano la discesa del gradiente e il metodo di Newton. |
| Integrale | "Area sotto la curva" | L'accumulo di una quantità su un intervallo. Nel ML gli integrali definiscono probabilità, valori attesi e divergenza KL. |

## Letture consigliate

- [3Blue1Brown: Essence of Calculus](https://www.3blue1brown.com/topics/calculus) - intuizione visiva per derivate, integrali e regola della catena
- [Stanford CS231n: Backpropagation](https://cs231n.github.io/optimization-2/) - come i gradienti fluiscono attraverso i layer di una rete neurale
