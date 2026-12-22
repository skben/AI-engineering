# Ottimizzazione

> Addestrare una rete neurale non è altro che trovare il fondo di una valle.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 04-05 (Derivatives, Gradients)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Implementare da zero la discesa del gradiente classica, SGD con momentum e Adam
- Confrontare la convergenza degli ottimizzatori sulla funzione di Rosenbrock e spiegare perché Adam adatta il learning rate di ogni peso
- Distinguere i paesaggi di loss convessi da quelli non convessi e spiegare il ruolo dei punti di sella in alta dimensionalità
- Configurare le schedule del learning rate (step decay, cosine annealing, warmup) per la stabilità dell'addestramento

## Il problema

Hai una funzione di loss. Ti dice quanto il tuo modello sbaglia. Hai i gradienti. Ti dicono in quale direzione la loss peggiora. Ora ti serve una strategia per scendere a valle.

L'approccio ingenuo è semplice: muoviti nella direzione opposta al gradiente. Scala il passo con un numero chiamato learning rate. Ripeti. Questa è la discesa del gradiente, e funziona. Ma "funziona" ha delle riserve. Con un learning rate troppo grande superi del tutto la valle, rimbalzando tra le pareti. Con uno troppo piccolo avanzi verso la risposta per migliaia di passi inutili. Se incontri un punto di sella smetti di muoverti anche se non hai trovato un minimo.

Ogni ottimizzatore del deep learning è una risposta alla stessa domanda: come arrivi al fondo della valle più in fretta e in modo più affidabile?

## Il concetto

### Cosa significa ottimizzazione

Ottimizzare significa trovare i valori di input che minimizzano (o massimizzano) una funzione. Nel machine learning la funzione è la loss. Gli input sono i pesi del modello. L'addestramento è ottimizzazione.

```
minimize L(w) where:
  L = loss function
  w = model weights (could be millions of parameters)
```

### Discesa del gradiente (classica)

L'ottimizzatore più semplice. Calcola il gradiente della loss rispetto a ogni peso. Sposta ogni peso nella direzione opposta al suo gradiente. Scala il passo con il learning rate.

```math
w = w - \text{lr} \cdot \text{gradient}
```

Questo è l'intero algoritmo. Una riga.

```mermaid
graph TD
    A["* Starting point (high loss)"] --> B["Moving downhill, against the gradient"]
    B --> C["Approaching minimum"]
    C --> D["o Minimum (low loss)"]
```

### Learning rate: l'iperparametro più importante

Il learning rate controlla la dimensione del passo. Determina tutto sulla convergenza.

```mermaid
graph LR
    subgraph TooLarge["Too Large (lr = 1.0)"]
        A1["Step 1"] -->|overshoot| A2["Step 2"]
        A2 -->|overshoot| A3["Step 3"]
        A3 -->|diverging| A4["..."]
    end
    subgraph TooSmall["Too Small (lr = 0.0001)"]
        B1["Step 1"] -->|tiny step| B2["Step 2"]
        B2 -->|tiny step| B3["Step 3"]
        B3 -->|10,000 steps later| B4["Minimum"]
    end
    subgraph JustRight["Just Right (lr = 0.01)"]
        C1["Start"] --> C2["..."] --> C3["Converged in ~100 steps"]
    end
```

Non esiste una formula per il learning rate giusto. Lo trovi per tentativi. Punti di partenza comuni: 0.001 per Adam, 0.01 per SGD con momentum.

### SGD vs batch vs mini-batch

La discesa del gradiente classica calcola il gradiente sull'intero dataset prima di fare un passo. Si chiama discesa del gradiente batch. È stabile ma lenta.

La discesa stocastica del gradiente (SGD) calcola il gradiente su un singolo campione casuale e fa subito il passo. È rumorosa ma veloce.

La discesa del gradiente a mini-batch sta nel mezzo. Calcola il gradiente su un piccolo batch (32, 64, 128, 256 campioni), poi fa il passo. È ciò che usano tutti nella pratica.

| Variante | Dimensione del batch | Qualità del gradiente | Velocità per passo | Rumore |
|---------|-----------|-----------------|---------------|-------|
| Batch GD | Intero dataset | Esatto | Lenta | Nessuno |
| SGD | 1 campione | Molto rumoroso | Veloce | Alto |
| Mini-batch | 32-256 | Buona stima | Bilanciata | Moderato |

Il rumore di SGD e del mini-batch non è un difetto. Aiuta a uscire dai minimi locali poco profondi e dai punti di sella.

### Momentum: la palla che rotola in discesa

La discesa del gradiente classica guarda solo il gradiente corrente. Se il gradiente fa zigzag (comune nelle valli strette), il progresso è lento. Il momentum risolve il problema accumulando i gradienti passati in un termine di velocità.

```math
\begin{aligned}
v &= \beta \cdot v + \text{gradient} \\
w &= w - \text{lr} \cdot v
\end{aligned}
```

L'analogia: una palla che rotola in discesa. Non si ferma e riparte a ogni dosso. Acquista velocità nelle direzioni costanti e smorza le oscillazioni.

```mermaid
graph TD
    subgraph Without["Without Momentum (zigzag, slow)"]
        W1["Start"] -->|left| W2[" "]
        W2 -->|right| W3[" "]
        W3 -->|left| W4[" "]
        W4 -->|right| W5[" "]
        W5 -->|left| W6[" "]
        W6 --> W7["Minimum"]
    end
    subgraph With["With Momentum (smooth, fast)"]
        M1["Start"] --> M2[" "] --> M3[" "] --> M4["Minimum"]
    end
```

`beta` (tipicamente 0.9) controlla quanta storia conservare. Un beta più alto significa più momentum, percorsi più fluidi, ma una risposta più lenta ai cambi di direzione.

### Adam: learning rate adattivi

Pesi diversi richiedono learning rate diversi. Un peso che raramente riceve gradienti grandi dovrebbe fare passi più grandi quando finalmente li riceve. Un peso che riceve costantemente gradienti enormi dovrebbe fare passi più piccoli.

Adam (Adaptive Moment Estimation) tiene traccia di due cose per ogni peso:

1. Primo momento ($m$): media mobile dei gradienti (come il momentum)
2. Secondo momento ($v$): media mobile dei gradienti al quadrato (l'ampiezza del gradiente)

```math
\begin{aligned}
m &= \beta_1 \cdot m + (1 - \beta_1) \cdot \text{gradient} \\
v &= \beta_2 \cdot v + (1 - \beta_2) \cdot \text{gradient}^2 \\[4pt]
\hat{m} &= m / (1 - \beta_1^t) \quad \text{bias correction} \\
\hat{v} &= v / (1 - \beta_2^t) \quad \text{bias correction} \\[4pt]
w &= w - \text{lr} \cdot \hat{m} / (\sqrt{\hat{v}} + \epsilon)
\end{aligned}
```

La divisione per `sqrt(v_hat)` è l'idea chiave. I pesi con gradienti grandi vengono divisi per un numero grande (passo effettivo piccolo). I pesi con gradienti piccoli vengono divisi per un numero piccolo (passo effettivo grande). Ogni peso ottiene il proprio learning rate adattivo.

Iperparametri predefiniti: `lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8`. Questi valori funzionano bene per la maggior parte dei problemi.

### Schedule del learning rate

Un learning rate fisso è un compromesso. All'inizio dell'addestramento vuoi passi grandi per progredire in fretta. Alla fine vuoi passi piccoli per rifinire vicino al minimo.

Schedule comuni:

| Schedule | Formula | Caso d'uso |
|----------|---------|----------|
| Step decay | $\text{lr} = \text{lr} \cdot \text{factor}$ ogni $N$ epoch | Semplice, controllo manuale |
| Exponential decay | $\text{lr} = \text{lr}_0 \cdot \text{decay}^t$ | Riduzione graduale |
| Cosine annealing | $\text{lr} = \text{lr} _{\min} + 0.5 \cdot (\text{lr} _{\max} - \text{lr} _{\min}) \cdot (1 + \cos(\pi t / T))$ | Transformer, addestramento moderno |
| Warmup + decay | Salita lineare, poi decadimento | Modelli grandi, previene l'instabilità iniziale |

### Convesso vs non convesso

Una funzione convessa non ha minimi locali cattivi: ogni minimo locale è un minimo globale. Per una funzione convessa liscia che ha un minimo, la discesa del gradiente con un learning rate abbastanza piccolo converge a esso. Una quadratica come $f(x) = x^2$ è convessa e il suo minimo è unico.

Le funzioni di loss delle reti neurali sono non convesse. Hanno molti minimi locali, punti di sella e regioni piatte.

```mermaid
graph LR
    subgraph Convex["Convex: One valley, one answer"]
        direction TB
        CV1["High loss"] --> CV2["Global minimum"]
    end
    subgraph NonConvex["Non-convex: Multiple valleys, saddle points"]
        direction TB
        NC1["Start"] --> NC2["Local minimum"]
        NC1 --> NC3["Saddle point"]
        NC1 --> NC4["Global minimum"]
    end
```

In pratica, i minimi locali nelle reti neurali ad alta dimensionalità raramente sono un problema. La maggior parte dei minimi locali ha valori di loss vicini al minimo globale. I punti di sella (piatti in alcune direzioni, curvi in altre) sono il vero ostacolo. Il momentum e il rumore dei mini-batch aiutano a uscirne.

### Visualizzazione del paesaggio della loss

La loss è una funzione di tutti i pesi. Per un modello con 1 milione di pesi, il paesaggio della loss vive in uno spazio a 1.000.001 dimensioni. Lo visualizziamo scegliendo due direzioni casuali nello spazio dei pesi e tracciando la loss lungo quelle direzioni, ottenendo una superficie 2D.

```mermaid
graph TD
    HL["High loss region"] --> SP["Saddle point"]
    HL --> LM["Local minimum"]
    SP --> LM
    SP --> GM["Global minimum"]
    LM -.->|"shallow barrier"| GM
    style HL fill:#ff6666,color:#000
    style SP fill:#ffcc66,color:#000
    style LM fill:#66ccff,color:#000
    style GM fill:#66ff66,color:#000
```

I minimi stretti generalizzano male. I minimi piatti generalizzano bene. È uno dei motivi per cui SGD con momentum spesso supera Adam nell'accuratezza finale sul test: il suo rumore impedisce di fermarsi in minimi stretti.

```figure
gradient-descent
```

## Costruiscilo

### Passo 1: definire una funzione di test

La funzione di Rosenbrock è un benchmark classico di ottimizzazione. Il suo minimo è in (1, 1), dentro una stretta valle curva facile da trovare ma difficile da seguire.

```math
f(x, y) = (1 - x)^2 + 100 \cdot (y - x^2)^2
```

```python
def rosenbrock(params):
    x, y = params
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def rosenbrock_gradient(params):
    x, y = params
    df_dx = -2 * (1 - x) + 200 * (y - x ** 2) * (-2 * x)
    df_dy = 200 * (y - x ** 2)
    return [df_dx, df_dy]
```

### Passo 2: discesa del gradiente classica

```python
class GradientDescent:
    def __init__(self, lr=0.001):
        self.lr = lr

    def step(self, params, grads):
        return [p - self.lr * g for p, g in zip(params, grads)]
```

### Passo 3: SGD con momentum

```python
class SGDMomentum:
    def __init__(self, lr=0.001, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocity = None

    def step(self, params, grads):
        if self.velocity is None:
            self.velocity = [0.0] * len(params)
        self.velocity = [
            self.momentum * v + g
            for v, g in zip(self.velocity, grads)
        ]
        return [p - self.lr * v for p, v in zip(params, self.velocity)]
```

### Passo 4: Adam

```python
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

        self.m = [
            self.beta1 * m + (1 - self.beta1) * g
            for m, g in zip(self.m, grads)
        ]
        self.v = [
            self.beta2 * v + (1 - self.beta2) * g ** 2
            for v, g in zip(self.v, grads)
        ]

        m_hat = [m / (1 - self.beta1 ** self.t) for m in self.m]
        v_hat = [v / (1 - self.beta2 ** self.t) for v in self.v]

        return [
            p - self.lr * mh / (vh ** 0.5 + self.epsilon)
            for p, mh, vh in zip(params, m_hat, v_hat)
        ]
```

### Passo 5: esegui e confronta

```python
def optimize(optimizer, func, grad_func, start, steps=5000):
    params = list(start)
    history = [params[:]]
    for _ in range(steps):
        grads = grad_func(params)
        params = optimizer.step(params, grads)
        history.append(params[:])
    return history

start = [-1.0, 1.0]

gd_history = optimize(GradientDescent(lr=0.0005), rosenbrock, rosenbrock_gradient, start)
sgd_history = optimize(SGDMomentum(lr=0.0001, momentum=0.9), rosenbrock, rosenbrock_gradient, start)
adam_history = optimize(Adam(lr=0.01), rosenbrock, rosenbrock_gradient, start)

for name, history in [("GD", gd_history), ("SGD+M", sgd_history), ("Adam", adam_history)]:
    final = history[-1]
    loss = rosenbrock(final)
    print(f"{name:6s} -> x={final[0]:.6f}, y={final[1]:.6f}, loss={loss:.8f}")
```

Output atteso: Adam converge più in fretta. SGD con momentum segue un percorso più fluido. La GD classica avanza lentamente lungo la stretta valle.

## Usalo

Nella pratica, usa gli ottimizzatori di PyTorch o JAX. Gestiscono gruppi di parametri, weight decay, gradient clipping e accelerazione GPU.

```python
import torch

model = torch.nn.Linear(784, 10)

sgd = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
adam = torch.optim.Adam(model.parameters(), lr=0.001)
adamw = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(adam, T_max=100)
```

Regole pratiche:

- Parti con Adam (lr=0.001). Funziona per la maggior parte dei problemi senza tuning.
- Passa a SGD con momentum (lr=0.01, momentum=0.9) quando ti serve la massima accuratezza finale e puoi permetterti più tuning.
- Usa AdamW (Adam con weight decay disaccoppiato) per i transformer.
- Usa sempre una schedule del learning rate per addestramenti più lunghi di qualche epoch.
- Se l'addestramento è instabile, riduci il learning rate. Se è troppo lento, aumentalo.

## Mettilo in produzione

Questa lezione produce un prompt per scegliere l'ottimizzatore giusto. Vedi `outputs/prompt-optimizer-guide.md`.

Le classi di ottimizzatori costruite qui ricompaiono nella Phase 3, quando addestriamo una rete neurale da zero.

## Esercizi

1. **Sweep del learning rate.** Esegui la discesa del gradiente classica sulla funzione di Rosenbrock con learning rate [0.0001, 0.0005, 0.001, 0.005, 0.01]. Traccia o stampa la loss finale dopo 5000 passi per ciascuno. Trova il learning rate più grande che converge ancora.

2. **Confronto del momentum.** Esegui SGD con valori di momentum [0.0, 0.5, 0.9, 0.99] sulla funzione di Rosenbrock. Traccia la loss a ogni passo. Quale valore di momentum converge più in fretta? Quale va in overshoot?

3. **Uscita da un punto di sella.** Definisci la funzione $f(x, y) = x^2 - y^2$ (un punto di sella nell'origine). Parti da (0.01, 0.01). Confronta come si comportano la GD classica, SGD con momentum e Adam. Quale esce dal punto di sella?

4. **Implementa il decadimento del learning rate.** Aggiungi una schedule a decadimento esponenziale alla classe GradientDescent: `lr = lr_0 * 0.999^step`. Confronta la convergenza con e senza decadimento sulla funzione di Rosenbrock.

### Suggerimenti

**Esercizio 1.** Cicla sui learning rate, crea un `GradientDescent(lr=...)` per ciascuno e passalo a `optimize` con `rosenbrock` e `rosenbrock_gradient`. Una run che diverge mostra una loss che cresce o diventa `nan`; il minimo è in $(1, 1)$ con loss 0.

**Esercizio 2.** Crea `SGDMomentum(momentum=m)` per ogni valore e registra la loss dopo ogni passo. Usa `find_convergence_step` per confrontare la velocità e cerca le loss che salgono e scendono per individuare l'overshoot.

**Esercizio 3.** Scrivi il gradiente $(2x, -2y)$ ed esegui i tre ottimizzatori da (0.01, 0.01). Stampa $y$ ogni 100 passi: l'ottimizzatore che esce è quello in cui $\lvert y \rvert$ diventa grande.

**Esercizio 4.** Memorizza `lr_0` e un contatore di passi in `GradientDescent` e calcola `lr = lr_0 * 0.999 ** step` dentro `step`. Stampa il learning rate al passo 0 e al passo 1000; deve scendere da `lr_0` a circa $0.37 \times \text{lr}_0$.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Discesa del gradiente | "Vai in discesa" | Aggiornare i pesi sottraendo il gradiente scalato dal learning rate. L'ottimizzatore più elementare. |
| Learning rate | "Dimensione del passo" | Uno scalare che controlla quanto ogni aggiornamento sposta i pesi. Troppo grande causa divergenza. Troppo piccolo spreca calcolo. |
| Momentum | "Continua a rotolare" | Accumulare i gradienti passati in un vettore velocità. Smorza le oscillazioni e accelera il movimento nelle direzioni costanti. |
| SGD | "Campionamento casuale" | Discesa stocastica del gradiente. Calcola il gradiente su un sottoinsieme casuale invece che sull'intero dataset. Nella pratica quasi sempre indica SGD a mini-batch. |
| Mini-batch | "Un pezzo di dati" | Un piccolo sottoinsieme dei dati di addestramento (32-256 campioni) usato per stimare il gradiente. Bilancia velocità e accuratezza del gradiente. |
| Adam | "L'ottimizzatore predefinito" | Adaptive Moment Estimation. Tiene medie mobili per peso dei gradienti e dei gradienti al quadrato per dare a ogni peso il proprio learning rate. |
| Correzione del bias | "Risolve l'avvio a freddo" | Il primo e il secondo momento di Adam sono inizializzati a zero. La correzione del bias divide per $(1 - \beta^t)$ per compensare nei primi passi. |
| Schedule del learning rate | "Cambia lr nel tempo" | Una funzione che regola il learning rate durante l'addestramento. Passi grandi all'inizio, piccoli alla fine. |
| Funzione convessa | "Una sola valle" | Una funzione in cui ogni minimo locale è il minimo globale. La discesa del gradiente lo trova sempre. Le loss delle reti neurali non sono convesse. |
| Punto di sella | "Piatto ma non un minimo" | Un punto in cui il gradiente è zero ma che è un minimo in alcune direzioni e un massimo in altre. Comune in alta dimensionalità. |
| Paesaggio della loss | "Il terreno" | La funzione di loss tracciata sullo spazio dei pesi. Si visualizza tagliando lungo due direzioni casuali. |
| Convergenza | "Arrivarci" | L'ottimizzatore ha raggiunto un punto in cui ulteriori passi non riducono in modo significativo la loss. |

## Letture consigliate

- [Sebastian Ruder: An overview of gradient descent optimization algorithms](https://ruder.io/optimizing-gradient-descent/) - rassegna completa di tutti i principali ottimizzatori
- [Why Momentum Really Works (Distill)](https://distill.pub/2017/momentum/) - visualizzazione interattiva delle dinamiche del momentum
- [Adam: A Method for Stochastic Optimization (Kingma & Ba, 2014)](https://arxiv.org/abs/1412.6980) - il paper originale di Adam, leggibile e breve
- [Visualizing the Loss Landscape of Neural Nets (Li et al., 2018)](https://arxiv.org/abs/1712.09913) - il paper che ha mostrato la differenza tra minimi stretti e piatti
