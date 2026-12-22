# Schedule del learning rate e warmup

> Il learning rate è l'iperparametro singolarmente più importante. Non l'architettura. Non la dimensione del dataset. Non la funzione di attivazione. Il learning rate. Se non regoli nient'altro, regola questo.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Lesson 03.06 (Optimizers), Lesson 03.08 (Weight Initialization)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare da zero gli schedule del learning rate costante, step decay, cosine annealing, warmup + coseno e 1cycle
- Dimostrare le tre modalità di fallimento nella scelta del learning rate: divergenza (troppo alto), stallo (troppo basso) e oscillazione (nessun decadimento)
- Spiegare perché il warmup è necessario per gli ottimizzatori basati su Adam e come stabilizza le prime fasi dell'addestramento
- Confrontare la velocità di convergenza di tutti e cinque gli schedule sullo stesso compito e scegliere quello adatto a un dato budget di addestramento

## Il problema

Imposta il learning rate a 0.1. L'addestramento diverge: la loss schizza all'infinito in 3 passi. Impostalo a 0.0001. L'addestramento arranca: dopo 100 epoch, il modello si è appena mosso dalla condizione casuale. Impostalo a 0.01. L'addestramento funziona per 50 epoch, poi la loss oscilla attorno a un minimo che non potrà mai raggiungere perché i passi sono troppo grandi.

Il learning rate ottimale non è una costante. Cambia durante l'addestramento. All'inizio vuoi passi grandi per coprire terreno in fretta. Alla fine vuoi passi minuscoli per assestarti in un minimo acuto. La differenza tra un modello accurato al 90% e uno accurato al 95% è spesso solo lo schedule.

Ogni modello importante pubblicato negli ultimi tre anni usa uno schedule del learning rate. Llama 3 ha usato un lr di picco di 3e-4 con 2000 passi di warmup e decadimento a coseno fino a 3e-5. GPT-3 ha usato lr=6e-4 con warmup su 375 milioni di token. Non sono scelte arbitrarie. Sono il risultato di estese ricerche sugli iperparametri che sono costate milioni di dollari.

Devi capire gli schedule perché i default non funzioneranno per il tuo problema. Quando fai il fine-tuning di un modello preaddestrato, lo schedule giusto è diverso da quello per l'addestramento da zero. Quando aumenti la dimensione del batch, il periodo di warmup deve cambiare. Quando l'addestramento si rompe al passo 10.000, devi sapere se è un problema di schedule o qualcos'altro.

## Il concetto

### Learning rate costante

L'approccio più semplice. Scegli un numero, usalo a ogni passo.

```math
\text{lr}(t) = \text{lr}_0
```

Raramente ottimale. È o troppo alto per la fine dell'addestramento (oscillazione attorno al minimo) o troppo basso per l'inizio (calcolo sprecato in passi minuscoli). Va bene per modelli piccoli e per il debug. Una pessima scelta per qualsiasi cosa si addestri per più di un'ora.

### Step decay

L'approccio old-school dell'era ResNet. Riduci il learning rate di un fattore (di solito 10 volte) a epoch fisse.

```math
\text{lr}(t) = \text{lr}_0 \cdot \gamma^{\lfloor \text{epoch} / \text{step\_size} \rfloor}
```

Dove $\gamma = 0.1$ e step_size = 30 significa: lr scende di 10 volte ogni 30 epoch. ResNet-50 usava questo: lr=0.1, riduzione di 10 volte alle epoch 30, 60 e 90.

Il problema: i punti ottimali di decadimento dipendono dal dataset e dall'architettura. Cambia problema e devi ritarare quando ridurre. Le transizioni sono brusche: la loss può avere picchi quando il tasso cambia all'improvviso.

### Cosine annealing

Decadimento fluido dal learning rate massimo a un minimo, seguendo una curva a coseno:

```math
\text{lr}(t) = \text{lr}_{\min} + 0.5 \cdot (\text{lr}_{\max} - \text{lr}_{\min}) \cdot \left(1 + \cos\left(\frac{\pi t}{T}\right)\right)
```

Dove $t$ è il passo corrente e $T$ è il numero totale di passi.

A $t=0$, il termine coseno è 1, quindi $\text{lr} = \text{lr} _{\max}$. A $t=T$, il termine coseno è -1, quindi $\text{lr} = \text{lr} _{\min}$. Il decadimento è dolce all'inizio, accelera a metà e torna dolce vicino alla fine.

È il default per la maggior parte delle esecuzioni di addestramento moderne. Nessun iperparametro da regolare oltre a $\text{lr} _{\max}$ e $\text{lr} _{\min}$. La forma a coseno corrisponde all'osservazione empirica che la maggior parte dell'apprendimento avviene a metà dell'addestramento: in quel periodo critico vuoi passi di dimensione ragionevole.

### Warmup: perché si parte piano

Adam e gli altri ottimizzatori adattivi mantengono stime correnti della media e della varianza del gradiente. Al passo 0 queste stime sono inizializzate a zero. I primi aggiornamenti del gradiente si basano su statistiche spazzatura. Se in questo periodo il learning rate è grande, il modello fa passi enormi e mal diretti.

Il warmup risolve il problema. Parti con un learning rate minuscolo (spesso lr_max / warmup_steps o persino zero) e aumentalo linearmente fino a $\text{lr}_{\max}$ nei primi $N$ passi. Quando raggiungi il learning rate pieno, le statistiche di Adam si sono stabilizzate.

```math
\text{lr}(t) = \text{lr}_{\max} \cdot \frac{t}{\text{warmup\_steps}} \quad \text{for } t < \text{warmup\_steps}
```

Warmup tipico: 1-5% dei passi totali di addestramento. Llama 3 è stato addestrato su ~1.8 trilioni di token con 2000 passi di warmup. GPT-3 ha fatto il warmup su 375 milioni di token.

### Warmup lineare + decadimento a coseno

Il default moderno. Sali linearmente, poi decadi a coseno:

```
if t < warmup_steps:
    lr(t) = lr_max * (t / warmup_steps)
else:
    progress = (t - warmup_steps) / (total_steps - warmup_steps)
    lr(t) = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * progress))
```

È ciò che usano Llama, GPT, PaLM e la maggior parte dei transformer moderni. Il warmup previene l'instabilità iniziale. Il decadimento a coseno assesta il modello in un buon minimo.

### Politica 1cycle

La scoperta di Leslie Smith (2018): aumenta il learning rate da un valore basso a uno alto nella prima metà dell'addestramento, poi riportalo giù nella seconda metà. Controintuitivo: perché *aumentare* il learning rate a metà strada?

La teoria: un learning rate alto agisce da regolarizzazione aggiungendo rumore alla traiettoria di ottimizzazione. Durante la fase di salita il modello esplora più paesaggio della loss, trovando bacini migliori. La fase di discesa poi raffina all'interno del miglior bacino trovato.

```
Phase 1 (0 to T/2):    lr ramps from lr_max/25 to lr_max
Phase 2 (T/2 to T):    lr ramps from lr_max to lr_max/10000
```

1cycle spesso si addestra più in fretta del cosine annealing a parità di budget di calcolo. Il compromesso: devi conoscere in anticipo il numero totale di passi.

### Forme degli schedule

```mermaid
graph LR
    subgraph "Constant"
        C1["lr"] --- C2["lr"] --- C3["lr"]
    end

    subgraph "Step Decay"
        S1["0.1"] --- S2["0.1"] --- S3["0.01"] --- S4["0.001"]
    end

    subgraph "Cosine Annealing"
        CS1["lr_max"] --> CS2["gradual"] --> CS3["steep"] --> CS4["lr_min"]
    end

    subgraph "Warmup + Cosine"
        WC1["0"] --> WC2["lr_max"] --> WC3["cosine"] --> WC4["lr_min"]
    end
```

### Diagramma decisionale

```mermaid
flowchart TD
    Start["Choosing a LR schedule"] --> Know{"Know total<br/>training steps?"}

    Know -->|"Yes"| Budget{"Compute budget?"}
    Know -->|"No"| Constant["Use constant LR<br/>with manual decay"]

    Budget -->|"Large (days/weeks)"| WarmCos["Warmup + Cosine Decay<br/>(Llama/GPT default)"]
    Budget -->|"Small (hours)"| OneCycle["1cycle Policy<br/>(fastest convergence)"]
    Budget -->|"Moderate"| Cosine["Cosine Annealing<br/>(safe default)"]

    WarmCos --> Warmup["Warmup = 1-5% of steps"]
    OneCycle --> FindLR["Find lr_max with LR range test"]
    Cosine --> MinLR["Set lr_min = lr_max / 10"]
```

### Numeri reali dai modelli pubblicati

```mermaid
graph TD
    subgraph "Published LR Configs"
        L3["Llama 3 (405B)<br/>Peak: 3e-4<br/>Warmup: 2000 steps<br/>Schedule: Cosine to 3e-5"]
        G3["GPT-3 (175B)<br/>Peak: 6e-4<br/>Warmup: 375M tokens<br/>Schedule: Cosine to 0"]
        R50["ResNet-50<br/>Peak: 0.1<br/>Warmup: none<br/>Schedule: Step decay x0.1 at 30,60,90"]
        B["BERT (340M)<br/>Peak: 1e-4<br/>Warmup: 10K steps<br/>Schedule: Linear decay"]
    end
```

```figure
lr-schedule
```

## Costruiscilo

### Passo 1: funzioni di schedule

Ogni funzione prende il passo corrente e restituisce il learning rate a quel passo.

```python
import math


def constant_schedule(step, lr=0.01, **kwargs):
    return lr


def step_decay_schedule(step, lr=0.1, step_size=100, gamma=0.1, **kwargs):
    return lr * (gamma ** (step // step_size))


def cosine_schedule(step, lr=0.01, total_steps=1000, lr_min=1e-5, **kwargs):
    if step >= total_steps:
        return lr_min
    return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * step / total_steps))


def warmup_cosine_schedule(step, lr=0.01, total_steps=1000, warmup_steps=100, lr_min=1e-5, **kwargs):
    if total_steps <= warmup_steps:
        return lr * (step / max(warmup_steps, 1))
    if step < warmup_steps:
        return lr * step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * progress))


def one_cycle_schedule(step, lr=0.01, total_steps=1000, **kwargs):
    mid = max(total_steps // 2, 1)
    if step < mid:
        return (lr / 25) + (lr - lr / 25) * step / mid
    else:
        progress = (step - mid) / max(total_steps - mid, 1)
        return lr * (1 - progress) + (lr / 10000) * progress
```

### Passo 2: visualizzare tutti gli schedule

Stampa un grafico testuale che mostra come ogni schedule evolve durante l'addestramento.

```python
def visualize_schedule(name, schedule_fn, total_steps=500, **kwargs):
    steps = list(range(0, total_steps, total_steps // 20))
    if total_steps - 1 not in steps:
        steps.append(total_steps - 1)

    lrs = [schedule_fn(s, total_steps=total_steps, **kwargs) for s in steps]
    max_lr = max(lrs) if max(lrs) > 0 else 1.0

    print(f"\n{name}:")
    for s, lr_val in zip(steps, lrs):
        bar_len = int(lr_val / max_lr * 40)
        bar = "#" * bar_len
        print(f"  Step {s:4d}: lr={lr_val:.6f} {bar}")
```

### Passo 3: rete di addestramento

Una semplice rete a due layer sul dataset del cerchio, come nelle lezioni precedenti, ma ora facciamo variare lo schedule.

```python
import random


def sigmoid(x):
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))


def relu(x):
    return max(0.0, x)


def relu_deriv(x):
    return 1.0 if x > 0 else 0.0


def make_circle_data(n=200, seed=42):
    random.seed(seed)
    data = []
    for _ in range(n):
        x = random.uniform(-2, 2)
        y = random.uniform(-2, 2)
        label = 1.0 if x * x + y * y < 1.5 else 0.0
        data.append(([x, y], label))
    return data


def train_with_schedule(schedule_fn, schedule_name, data, epochs=300, base_lr=0.05, **kwargs):
    random.seed(0)
    hidden_size = 8
    total_steps = epochs * len(data)

    std = math.sqrt(2.0 / 2)
    w1 = [[random.gauss(0, std) for _ in range(2)] for _ in range(hidden_size)]
    b1 = [0.0] * hidden_size
    w2 = [random.gauss(0, std) for _ in range(hidden_size)]
    b2 = 0.0

    step = 0
    epoch_losses = []

    for epoch in range(epochs):
        total_loss = 0
        correct = 0

        for x, target in data:
            lr = schedule_fn(step, lr=base_lr, total_steps=total_steps, **kwargs)

            z1 = []
            h = []
            for i in range(hidden_size):
                z = w1[i][0] * x[0] + w1[i][1] * x[1] + b1[i]
                z1.append(z)
                h.append(relu(z))

            z2 = sum(w2[i] * h[i] for i in range(hidden_size)) + b2
            out = sigmoid(z2)

            error = out - target
            d_out = error * out * (1 - out)

            for i in range(hidden_size):
                d_h = d_out * w2[i] * relu_deriv(z1[i])
                w2[i] -= lr * d_out * h[i]
                for j in range(2):
                    w1[i][j] -= lr * d_h * x[j]
                b1[i] -= lr * d_h
            b2 -= lr * d_out

            total_loss += (out - target) ** 2
            if (out >= 0.5) == (target >= 0.5):
                correct += 1
            step += 1

        avg_loss = total_loss / len(data)
        accuracy = correct / len(data) * 100
        epoch_losses.append(avg_loss)

    return epoch_losses
```

### Passo 4: confrontare tutti gli schedule

Addestra la stessa rete con ogni schedule e confronta la loss finale e il comportamento di convergenza.

```python
def compare_schedules(data):
    configs = [
        ("Constant", constant_schedule, {}),
        ("Step Decay", step_decay_schedule, {"step_size": 15000, "gamma": 0.1}),
        ("Cosine", cosine_schedule, {"lr_min": 1e-5}),
        ("Warmup+Cosine", warmup_cosine_schedule, {"warmup_steps": 3000, "lr_min": 1e-5}),
        ("1cycle", one_cycle_schedule, {}),
    ]

    print(f"\n{'Schedule':<20} {'Start Loss':>12} {'Mid Loss':>12} {'End Loss':>12} {'Best Loss':>12}")
    print("-" * 70)

    for name, schedule_fn, extra_kwargs in configs:
        losses = train_with_schedule(schedule_fn, name, data, epochs=300, base_lr=0.05, **extra_kwargs)
        mid_idx = len(losses) // 2
        best = min(losses)
        print(f"{name:<20} {losses[0]:>12.6f} {losses[mid_idx]:>12.6f} {losses[-1]:>12.6f} {best:>12.6f}")
```

### Passo 5: LR troppo alto contro troppo basso

Dimostra le tre modalità di fallimento: troppo alto (divergenza), troppo basso (arrancare) e giusto.

```python
def lr_sensitivity(data):
    learning_rates = [1.0, 0.1, 0.01, 0.001, 0.0001]

    print("\nLR Sensitivity (constant schedule, 100 epochs):")
    print(f"  {'LR':>10} {'Start Loss':>12} {'End Loss':>12} {'Status':>15}")
    print("  " + "-" * 52)

    for lr in learning_rates:
        losses = train_with_schedule(constant_schedule, f"lr={lr}", data, epochs=100, base_lr=lr)
        start = losses[0]
        end = losses[-1]

        if end > start or math.isnan(end) or end > 1.0:
            status = "DIVERGED"
        elif end > start * 0.9:
            status = "BARELY MOVED"
        elif end < 0.15:
            status = "CONVERGED"
        else:
            status = "LEARNING"

        end_str = f"{end:.6f}" if not math.isnan(end) else "NaN"
        print(f"  {lr:>10.4f} {start:>12.6f} {end_str:>12} {status:>15}")
```

## Usalo

PyTorch fornisce gli scheduler in `torch.optim.lr_scheduler`:

```python
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR, StepLR

model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 1))
optimizer = optim.Adam(model.parameters(), lr=3e-4)

scheduler = CosineAnnealingLR(optimizer, T_max=1000, eta_min=1e-5)

for step in range(1000):
    loss = train_step(model, optimizer)
    scheduler.step()
```

Per warmup + coseno, usa uno scheduler lambda oppure `get_cosine_schedule_with_warmup` di HuggingFace:

```python
from transformers import get_cosine_schedule_with_warmup

scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=2000,
    num_training_steps=100000,
)
```

La funzione di HuggingFace è ciò che usano la maggior parte degli script di fine-tuning di Llama e GPT. Nel dubbio, usa warmup + coseno con warmup = 3-5% dei passi totali. Funziona per quasi tutto.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-lr-schedule-advisor.md` -- un prompt che consiglia lo schedule del learning rate e gli iperparametri giusti per la tua configurazione di addestramento

## Esercizi

1. Implementa il decadimento esponenziale: $\text{lr}(t) = \text{lr}_0 \cdot \gamma^t$ con $\gamma = 0.999$. Confrontalo con il cosine annealing sul dataset del cerchio.

2. Implementa il test dell'intervallo del learning rate (Leslie Smith): addestra per qualche centinaio di passi aumentando esponenzialmente l'LR da 1e-7 a 1. Traccia la loss in funzione dell'LR. L'LR massimo ottimale è appena prima che la loss inizi ad aumentare.

3. Addestra con warmup + coseno ma varia la lunghezza del warmup: 0%, 1%, 5%, 10%, 20% dei passi totali. Trova il punto ottimale in cui l'addestramento è più stabile.

4. Implementa il cosine annealing con riavvii a caldo (SGDR): riporta il learning rate a $\text{lr}_{\max}$ ogni $T$ passi e fallo decadere di nuovo. Confrontalo con il coseno standard su un addestramento più lungo.

5. Costruisci un "chirurgo dello schedule" che monitora la loss di addestramento e passa automaticamente dal warmup al coseno quando la loss si stabilizza, e riduce lr se la loss ristagna troppo a lungo.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Learning rate | "Quanto velocemente impara il modello" | Lo scalare che moltiplica il gradiente per determinare la dimensione dell'aggiornamento dei parametri |
| Schedule | "Cambiare l'LR nel tempo" | Una funzione che mappa il passo di addestramento sul learning rate, progettata per ottimizzare la convergenza |
| Warmup | "Partire con un LR piccolo" | Aumentare linearmente l'LR da quasi zero al valore target nei primi $N$ passi per stabilizzare le statistiche dell'ottimizzatore |
| Cosine annealing | "Decadimento fluido dell'LR" | Ridurre l'LR seguendo una curva a coseno da $\text{lr} _{\max}$ a $\text{lr} _{\min}$ durante l'addestramento |
| Step decay | "Ridurre l'LR alle pietre miliari" | Moltiplicare l'LR per un fattore (di solito 0.1) a intervalli fissi di epoch |
| Politica 1cycle | "Su e poi giù" | Il metodo di Leslie Smith che porta l'LR su e poi giù in un singolo ciclo per una convergenza più rapida |
| Test dell'intervallo dell'LR | "Trova il miglior learning rate" | Addestrare brevemente aumentando l'LR per trovare il valore in cui la loss inizia a divergere |
| Coseno con riavvii a caldo | "Resetta e ripeti" | Riportare periodicamente l'LR a $\text{lr} _{\max}$ e farlo decadere di nuovo (SGDR) |
| Eta min | "Il pavimento per l'LR" | Il learning rate minimo a cui decade lo schedule |
| Learning rate di picco | "L'LR massimo" | L'LR più alto raggiunto durante l'addestramento, tipicamente dopo il warmup |

## Letture consigliate

- Loshchilov & Hutter, "SGDR: Stochastic Gradient Descent with Warm Restarts" (2017) -- ha introdotto il cosine annealing e i riavvii a caldo
- Smith, "Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates" (2018) -- il paper sulla politica 1cycle
- Touvron et al., "Llama 2: Open Foundation and Fine-Tuned Chat Models" (2023) -- documenta lo schedule warmup + coseno usato su larga scala
- Goyal et al., "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour" (2017) -- regola di scalatura lineare e warmup per l'addestramento con batch grandi
