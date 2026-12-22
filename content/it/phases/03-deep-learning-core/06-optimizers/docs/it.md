# Ottimizzatori

> La discesa del gradiente ti dice in quale direzione muoverti. Non dice nulla su quanto lontano o quanto in fretta. SGD è una bussola. Adam è un GPS con i dati sul traffico.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Lesson 03.05 (Loss Functions)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Implementare da zero in Python gli ottimizzatori SGD, SGD con momentum, Adam e AdamW
- Spiegare come la correzione del bias di Adam compensa le stime dei momenti inizializzate a zero nei primi passi di addestramento
- Dimostrare perché AdamW generalizza meglio di Adam con regolarizzazione L2 sullo stesso compito
- Scegliere l'ottimizzatore e gli iperparametri di default adatti a transformer, CNN, GAN e fine-tuning

## Il problema

Hai calcolato i gradienti. Sai che il peso n. 4.721 dovrebbe diminuire di 0.003 per ridurre la loss. Ma 0.003 in quali unità? Scalato di quanto? E dovresti muoverti della stessa quantità al passo 1 e al passo 1.000?

La discesa del gradiente classica applica lo stesso learning rate a ogni parametro a ogni passo: $w = w - \text{lr} \cdot \text{gradient}$. Questo crea tre problemi che rendono l'addestramento delle reti neurali penoso nella pratica.

Primo, l'oscillazione. Il paesaggio della loss raramente ha la forma di una ciotola liscia. Somiglia più a una valle lunga e stretta. Il gradiente punta attraverso la valle (direzione ripida), non lungo di essa (direzione dolce). La discesa del gradiente rimbalza avanti e indietro sulla dimensione stretta, facendo progressi minuscoli su quella utile. L'hai visto: la loss scende in fretta e poi si stabilizza, non perché il modello sia arrivato a convergenza, ma perché sta oscillando.

Secondo, un solo learning rate per tutti i parametri è sbagliato. Alcuni pesi hanno bisogno di aggiornamenti grandi (sono nella fase iniziale di underfitting). Altri hanno bisogno di aggiornamenti minuscoli (sono vicini al loro valore ottimale). Un learning rate che funziona per i primi distrugge i secondi, e viceversa.

Terzo, i punti di sella. In alta dimensione, il paesaggio della loss ha vaste regioni piatte in cui il gradiente è quasi nullo. SGD puro le attraversa a passo di gradiente, cioè praticamente a velocità zero. Il modello sembra bloccato. Non lo è: si trova in una regione piatta con una discesa utile dall'altra parte. Ma SGD non ha alcun meccanismo per spingersi oltre.

Adam risolve tutti e tre i problemi. Mantiene due medie mobili per ogni parametro: il gradiente medio (momentum, gestisce l'oscillazione) e il gradiente quadratico medio (tasso adattivo, gestisce le scale diverse). Insieme alla correzione del bias per i primi passi, ti dà un unico ottimizzatore che funziona sull'80% dei problemi con gli iperparametri di default. Questa lezione lo costruisce da zero, così capisci esattamente quando e perché fallisce sull'altro 20%.

## Il concetto

### Stochastic Gradient Descent (SGD)

L'ottimizzatore più semplice. Calcola il gradiente su un mini-batch e fai un passo nella direzione opposta.

```math
w = w - \text{lr} \cdot \text{gradient}
```

"Stochastic" significa che usi un sottoinsieme casuale (mini-batch) dei dati per stimare il gradiente, invece dell'intero dataset. Questo rumore è in realtà utile: aiuta a uscire dai minimi locali acuti. Ma il rumore causa anche oscillazione.

Il learning rate è l'unica manopola. Troppo alto: la loss diverge. Troppo basso: l'addestramento dura un'eternità. Il valore ottimale dipende dall'architettura, dai dati, dalla dimensione del batch e dalla fase dell'addestramento. Per SGD puro sulle reti moderne, i valori tipici vanno da 0.01 a 0.1. Ma anche all'interno di una singola esecuzione di addestramento, il learning rate ideale cambia.

### Momentum

L'analogia della palla che rotola in discesa è abusata ma accurata. Invece di procedere solo col gradiente, mantieni una velocità che accumula i gradienti passati.

```math
\begin{aligned}
m_t &= \beta \, m_{t-1} + \text{gradient} \\
w &= w - \text{lr} \cdot m_t
\end{aligned}
```

Beta (tipicamente 0.9) controlla quanta storia conservare. Con $\beta = 0.9$, il momentum è circa la media degli ultimi 10 gradienti ($1 / (1 - 0.9) = 10$).

Perché questo risolve l'oscillazione: i gradienti che puntano nella stessa direzione si accumulano. I gradienti che invertono direzione si annullano. Nella valle stretta, la componente "trasversale" cambia segno a ogni passo e viene smorzata. La componente "longitudinale" resta coerente e viene amplificata. Il risultato è un'accelerazione fluida nella direzione utile.

Numeri reali: SGD da solo su un paesaggio della loss mal condizionato può richiedere 10.000 passi. SGD con momentum ($\beta = 0.9$) di solito ne richiede 3.000-5.000 sullo stesso problema. L'accelerazione non è marginale.

### RMSProp

Il primo metodo a learning rate adattivo per parametro che abbia davvero funzionato. Proposto da Hinton in una lezione su Coursera (mai pubblicato formalmente).

```math
\begin{aligned}
s_t &= \beta \, s_{t-1} + (1 - \beta) \cdot \text{gradient}^2 \\
w &= w - \text{lr} \cdot \frac{\text{gradient}}{\sqrt{s_t} + \epsilon}
\end{aligned}
```

$s_t$ tiene traccia della media mobile dei gradienti al quadrato. I parametri con gradienti costantemente grandi vengono divisi per un numero grande (learning rate effettivo più piccolo). I parametri con gradienti piccoli vengono divisi per un numero piccolo (learning rate effettivo più grande).

Questo risolve il problema di "un solo learning rate per tutti i parametri". Un peso che ha già ricevuto aggiornamenti grandi è probabilmente vicino al suo obiettivo: rallentalo. Un peso che ha ricevuto aggiornamenti minuscoli potrebbe essere poco addestrato: accelera.

Epsilon (tipicamente 1e-8) evita la divisione per zero quando un parametro non è stato aggiornato.

### Adam: momentum + RMSProp

Adam combina entrambe le idee. Mantiene due medie mobili esponenziali per parametro:

```math
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) \cdot \text{gradient} && \text{(first moment: mean)} \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) \cdot \text{gradient}^2 && \text{(second moment: variance)}
\end{aligned}
```

La **correzione del bias** è il dettaglio chiave che la maggior parte delle spiegazioni salta. Al passo 1, $m_1 = (1 - \beta_1) \cdot \text{gradient}$. Con $\beta_1 = 0.9$, è $0.1 \cdot \text{gradient}$: dieci volte troppo piccolo. La media mobile non si è ancora scaldata. La correzione del bias compensa:

```math
\begin{aligned}
\hat{m} &= \frac{m_t}{1 - \beta_1^t} \\
\hat{v} &= \frac{v_t}{1 - \beta_2^t}
\end{aligned}
```

Al passo 1 con $\beta_1 = 0.9$: $\hat{m} = m_1 / (1 - 0.9) = m_1 / 0.1 =$ il gradiente reale. Al passo 100: $(1 - 0.9^{100})$ è circa 1.0, quindi la correzione svanisce. La correzione del bias conta per i primi ~10 passi ed è irrilevante dopo ~50.

L'aggiornamento:

```math
w = w - \text{lr} \cdot \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}
```

Default di Adam: $\text{lr} = 0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$. Questi default funzionano per l'80% dei problemi. Quando non funzionano, cambia prima lr. Poi $\beta_2$. Quasi mai $\beta_1$ o $\epsilon$.

### AdamW: il weight decay fatto bene

La regolarizzazione L2 aggiunge $\lambda w^2$ alla loss. In SGD puro, questo equivale al weight decay (sottrarre $\lambda w$ dal peso a ogni passo). In Adam, questa equivalenza si rompe.

L'intuizione di Loshchilov & Hutter: quando aggiungi L2 alla loss e poi Adam elabora il gradiente, il learning rate adattivo scala anche il termine di regolarizzazione. I parametri con grande varianza del gradiente ricevono meno regolarizzazione. I parametri con piccola varianza ne ricevono di più. Non è ciò che vuoi: vuoi una regolarizzazione uniforme a prescindere dalle statistiche del gradiente.

AdamW risolve il problema applicando il weight decay direttamente ai pesi, dopo l'aggiornamento di Adam:

```math
w = w - \text{lr} \cdot \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon} - \text{lr} \cdot \lambda w
```

Il termine di weight decay ($\text{lr} \cdot \lambda w$) non viene scalato dal fattore adattivo di Adam. Ogni parametro riceve lo stesso restringimento proporzionale.

Sembra un dettaglio minore. Non lo è. AdamW converge a soluzioni migliori di Adam + regolarizzazione L2 su praticamente ogni compito. È l'ottimizzatore di default in PyTorch per addestrare transformer, modelli di diffusione e la maggior parte delle architetture moderne. BERT, GPT, LLaMA, Stable Diffusion: tutti addestrati con AdamW.

### Learning rate: l'iperparametro più importante

```mermaid
graph TD
    LR["Learning Rate"] --> TooHigh["Too high (lr > 0.01)"]
    LR --> JustRight["Just right"]
    LR --> TooLow["Too low (lr < 0.00001)"]

    TooHigh --> Diverge["Loss explodes<br/>NaN weights<br/>Training crashes"]
    JustRight --> Converge["Loss decreases steadily<br/>Reaches good minimum<br/>Generalizes well"]
    TooLow --> Stall["Loss decreases slowly<br/>Gets stuck in suboptimal minimum<br/>Wastes compute"]

    JustRight --> Schedule["Usually needs scheduling"]
    Schedule --> Warmup["Warmup: ramp from 0 to max<br/>First 1-10% of training"]
    Schedule --> Decay["Decay: reduce over time<br/>Cosine or linear"]
```

Se regoli un solo iperparametro, regola il learning rate. Un cambio di 10 volte nel learning rate conta più di qualsiasi decisione architetturale tu prenda. Default comuni:

- SGD: lr = 0.01 a 0.1
- Adam/AdamW: lr = 1e-4 a 3e-4
- Fine-tuning di modelli preaddestrati: lr = 1e-5 a 5e-5
- Warmup del learning rate: rampa lineare nel primo 1-10% dei passi

### Confronto tra ottimizzatori

```mermaid
flowchart LR
    subgraph "Optimization Path"
        SGD_P["SGD<br/>Oscillates across valley<br/>Slow but finds flat minima"]
        Mom_P["SGD + Momentum<br/>Smoother path<br/>3x faster than SGD"]
        Adam_P["Adam<br/>Adapts per-parameter<br/>Fast convergence"]
        AdamW_P["AdamW<br/>Adam + proper decay<br/>Best generalization"]
    end
    SGD_P --> Mom_P --> Adam_P --> AdamW_P
```

### Quando vince ciascun ottimizzatore

```mermaid
flowchart TD
    Task["What are you training?"] --> Type{"Model type?"}

    Type -->|"Transformer / LLM"| AdamW["AdamW<br/>lr=1e-4, wd=0.01-0.1"]
    Type -->|"CNN / ResNet"| SGD_M["SGD + Momentum<br/>lr=0.1, momentum=0.9"]
    Type -->|"GAN"| Adam2["Adam<br/>lr=2e-4, beta1=0.5"]
    Type -->|"Fine-tuning"| AdamW2["AdamW<br/>lr=2e-5, wd=0.01"]
    Type -->|"Don't know yet"| Default["Start with AdamW<br/>lr=3e-4, wd=0.01"]
```

```figure
optimizer-trajectory
```

## Costruiscilo

### Passo 1: SGD classico

```python
class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grads):
        for i in range(len(params)):
            params[i] -= self.lr * grads[i]
```

### Passo 2: SGD con momentum

```python
class SGDMomentum:
    def __init__(self, lr=0.01, beta=0.9):
        self.lr = lr
        self.beta = beta
        self.velocities = None

    def step(self, params, grads):
        if self.velocities is None:
            self.velocities = [0.0] * len(params)
        for i in range(len(params)):
            self.velocities[i] = self.beta * self.velocities[i] + grads[i]
            params[i] -= self.lr * self.velocities[i]
```

### Passo 3: Adam

```python
import math

class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [0.0] * len(params)
            self.v = [0.0] * len(params)

        self.t += 1

        for i in range(len(params)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grads[i]
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grads[i] ** 2

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            params[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.epsilon)
```

### Passo 4: AdamW

```python
class AdamW:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [0.0] * len(params)
            self.v = [0.0] * len(params)

        self.t += 1

        for i in range(len(params)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grads[i]
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grads[i] ** 2

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            params[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.epsilon)
            params[i] -= self.lr * self.weight_decay * params[i]
```

### Passo 5: confronto dell'addestramento

Addestra la stessa rete a due layer sul dataset del cerchio della lezione 05 con tutti e quattro gli ottimizzatori. Confronta la convergenza.

```python
import random

def sigmoid(x):
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))

def make_circle_data(n=200, seed=42):
    random.seed(seed)
    data = []
    for _ in range(n):
        x = random.uniform(-2, 2)
        y = random.uniform(-2, 2)
        label = 1.0 if x * x + y * y < 1.5 else 0.0
        data.append(([x, y], label))
    return data


class OptimizerTestNetwork:
    def __init__(self, optimizer, hidden_size=8):
        random.seed(0)
        self.hidden_size = hidden_size
        self.optimizer = optimizer

        self.w1 = [[random.gauss(0, 0.5) for _ in range(2)] for _ in range(hidden_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [random.gauss(0, 0.5) for _ in range(hidden_size)]
        self.b2 = 0.0

    def get_params(self):
        params = []
        for row in self.w1:
            params.extend(row)
        params.extend(self.b1)
        params.extend(self.w2)
        params.append(self.b2)
        return params

    def set_params(self, params):
        idx = 0
        for i in range(self.hidden_size):
            for j in range(2):
                self.w1[i][j] = params[idx]
                idx += 1
        for i in range(self.hidden_size):
            self.b1[i] = params[idx]
            idx += 1
        for i in range(self.hidden_size):
            self.w2[i] = params[idx]
            idx += 1
        self.b2 = params[idx]

    def forward(self, x):
        self.x = x
        self.z1 = []
        self.h = []
        for i in range(self.hidden_size):
            z = self.w1[i][0] * x[0] + self.w1[i][1] * x[1] + self.b1[i]
            self.z1.append(z)
            self.h.append(max(0.0, z))

        self.z2 = sum(self.w2[i] * self.h[i] for i in range(self.hidden_size)) + self.b2
        self.out = sigmoid(self.z2)
        return self.out

    def compute_grads(self, target):
        eps = 1e-15
        p = max(eps, min(1 - eps, self.out))
        d_loss = -(target / p) + (1 - target) / (1 - p)
        d_sigmoid = self.out * (1 - self.out)
        d_out = d_loss * d_sigmoid

        grads = [0.0] * (self.hidden_size * 2 + self.hidden_size + self.hidden_size + 1)
        idx = 0
        for i in range(self.hidden_size):
            d_relu = 1.0 if self.z1[i] > 0 else 0.0
            d_h = d_out * self.w2[i] * d_relu
            grads[idx] = d_h * self.x[0]
            grads[idx + 1] = d_h * self.x[1]
            idx += 2

        for i in range(self.hidden_size):
            d_relu = 1.0 if self.z1[i] > 0 else 0.0
            grads[idx] = d_out * self.w2[i] * d_relu
            idx += 1

        for i in range(self.hidden_size):
            grads[idx] = d_out * self.h[i]
            idx += 1

        grads[idx] = d_out
        return grads

    def train(self, data, epochs=300):
        losses = []
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            for x, y in data:
                pred = self.forward(x)
                grads = self.compute_grads(y)
                params = self.get_params()
                self.optimizer.step(params, grads)
                self.set_params(params)

                eps = 1e-15
                p = max(eps, min(1 - eps, pred))
                total_loss += -(y * math.log(p) + (1 - y) * math.log(1 - p))
                if (pred >= 0.5) == (y >= 0.5):
                    correct += 1
            avg_loss = total_loss / len(data)
            accuracy = correct / len(data) * 100
            losses.append((avg_loss, accuracy))
            if epoch % 75 == 0 or epoch == epochs - 1:
                print(f"    Epoch {epoch:3d}: loss={avg_loss:.4f}, accuracy={accuracy:.1f}%")
        return losses
```

## Usalo

Gli ottimizzatori di PyTorch gestiscono i gruppi di parametri, il gradient clipping e lo scheduling del learning rate:

```python
import torch
import torch.optim as optim

model = torch.nn.Sequential(
    torch.nn.Linear(784, 256),
    torch.nn.ReLU(),
    torch.nn.Linear(256, 10),
)

optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

for epoch in range(100):
    optimizer.zero_grad()
    output = model(torch.randn(32, 784))
    loss = torch.nn.functional.cross_entropy(output, torch.randint(0, 10, (32,)))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()
```

Lo schema è sempre: zero_grad, forward, loss, backward, (clip), step, (schedule). Memorizza quest'ordine. Sbagliarlo (per esempio chiamando scheduler.step() prima di optimizer.step()) è una fonte comune di bug subdoli.

Per le CNN, molti professionisti preferiscono ancora SGD + momentum (lr=0.1, momentum=0.9, weight_decay=1e-4) con uno schedule a gradini o a coseno. SGD trova minimi più piatti, che spesso generalizzano meglio. Per transformer e LLM, AdamW con warmup + decadimento a coseno è il default universale. Non combattere il consenso senza un motivo misurato.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-optimizer-selector.md` -- un prompt decisionale per scegliere l'ottimizzatore e il learning rate giusti per qualsiasi architettura

## Esercizi

1. Implementa il momentum di Nesterov, in cui calcoli il gradiente nella posizione "anticipata" ($w - \text{lr} \cdot \beta v$) invece che in quella corrente. Confronta la convergenza con il momentum standard sul dataset del cerchio.

2. Implementa uno schedule di warmup del learning rate: rampa lineare da 0 a max_lr nel primo 10% dei passi di addestramento, poi decadimento a coseno fino a 0. Addestra con Adam + warmup contro Adam senza warmup. Misura quante epoch servono per raggiungere il 90% di accuracy sul dataset del cerchio.

3. Traccia il learning rate effettivo di ogni parametro durante l'addestramento con Adam. Il tasso effettivo è $\text{lr} \cdot \hat{m} / (\sqrt{\hat{v}} + \epsilon)$. Traccia la distribuzione dei tassi effettivi dopo 10, 50 e 200 passi. Tutti i parametri vengono aggiornati alla stessa velocità?

4. Implementa il gradient clipping (clip sulla norma globale). Imposta la norma massima del gradiente a 1.0. Addestra con e senza clipping usando un learning rate alto (lr=0.01 per Adam). Conta quante esecuzioni divergono (la loss va a NaN) con e senza clipping su 10 seed casuali.

5. Confronta Adam e AdamW su una rete con pesi grandi. Inizializza tutti i pesi con valori casuali in [-5, 5] (molto più grandi del normale). Addestra per 200 epoch con weight_decay=0.1. Traccia la norma L2 dei pesi durante l'addestramento per entrambi gli ottimizzatori. AdamW dovrebbe mostrare un restringimento dei pesi più rapido.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Learning rate | "La dimensione del passo" | Il moltiplicatore scalare dell'aggiornamento del gradiente; l'iperparametro singolarmente più influente nell'addestramento |
| SGD | "La discesa del gradiente di base" | Stochastic gradient descent: aggiorna i pesi sottraendo $\text{lr} \cdot \text{gradient}$, calcolato su un mini-batch |
| Momentum | "L'analogia della palla che rotola" | Media mobile esponenziale dei gradienti passati; smorza l'oscillazione e accelera le direzioni coerenti |
| RMSProp | "Learning rate adattivo" | Divide il gradiente di ogni parametro per la RMS corrente dei suoi gradienti recenti; equalizza i learning rate |
| Adam | "L'ottimizzatore di default" | Combina momentum (primo momento) e RMSProp (secondo momento) con la correzione del bias per i passi iniziali |
| AdamW | "Adam fatto bene" | Adam con weight decay disaccoppiato; applica la regolarizzazione direttamente ai pesi invece che attraverso il gradiente |
| Correzione del bias | "Warmup per le medie mobili" | Dividere per $(1 - \beta^t)$ per compensare l'inizializzazione a zero delle stime dei momenti di Adam |
| Weight decay | "Restringere i pesi" | Sottrarre una frazione del valore del peso a ogni passo; un regolarizzatore che penalizza i pesi grandi |
| Schedule del learning rate | "Cambiare lr nel tempo" | Una funzione che regola il learning rate durante l'addestramento; warmup + decadimento a coseno è il default moderno |
| Gradient clipping | "Limitare la norma del gradiente" | Ridurre la scala del vettore gradiente quando la sua norma supera una soglia; previene aggiornamenti con gradienti esplosivi |

## Letture consigliate

- Kingma & Ba, "Adam: A Method for Stochastic Optimization" (2014) -- il paper originale di Adam con analisi di convergenza e derivazione della correzione del bias
- Loshchilov & Hutter, "Decoupled Weight Decay Regularization" (2017) -- ha dimostrato che regolarizzazione L2 e weight decay non sono equivalenti in Adam e ha proposto AdamW
- Smith, "Cyclical Learning Rates for Training Neural Networks" (2017) -- ha introdotto il test dell'intervallo di LR e gli schedule ciclici che eliminano la necessità di regolare un learning rate fisso
- Ruder, "An Overview of Gradient Descent Optimization Algorithms" (2016) -- la migliore rassegna unica di tutte le varianti degli ottimizzatori, con confronti e intuizioni chiari
