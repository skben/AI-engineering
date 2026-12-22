# Regolarizzazione

> Il tuo modello ottiene il 99% sui dati di addestramento e il 60% sui dati di test. Ha memorizzato invece di imparare. La regolarizzazione è la tassa che imponi sulla complessità per costringerlo a generalizzare.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Lesson 03.06 (Optimizers)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Implementare da zero il dropout con scaling invertito, il weight decay L2, la batch normalization, la layer normalization e RMSNorm
- Misurare il divario di accuratezza tra train e test e diagnosticare l'overfitting con esperimenti di regolarizzazione
- Spiegare perché i transformer usano LayerNorm invece di BatchNorm e perché i moderni LLM preferiscono RMSNorm
- Applicare la giusta combinazione di tecniche di regolarizzazione in base alla gravità dell'overfitting

## Il problema

Una rete neurale con abbastanza parametri può memorizzare qualsiasi dataset. Non è un'ipotesi: Zhang et al. (2017) l'hanno dimostrato addestrando reti standard su ImageNet con etichette casuali. Le reti hanno raggiunto una loss di addestramento quasi nulla su assegnazioni di etichette del tutto casuali. Hanno memorizzato un milione di coppie input-output casuali, senza alcun pattern da imparare. La loss di addestramento era perfetta. L'accuratezza sul test era zero.

Questo è il problema dell'overfitting, e peggiora man mano che i modelli crescono. GPT-3 ha 175 miliardi di parametri. Il training set contiene circa 500 miliardi di token. Con così tanti parametri, il modello ha la capacità di memorizzare alla lettera porzioni significative dei dati di addestramento. Senza regolarizzazione, si limiterebbe a rigurgitare esempi di addestramento invece di imparare pattern generalizzabili.

Il divario tra le prestazioni in addestramento e quelle sul test è il divario di overfitting. Ogni tecnica di questa lezione attacca quel divario da un'angolazione diversa. Il dropout costringe la rete a non dipendere da un singolo neurone. Il weight decay impedisce a un singolo peso di crescere troppo. La batch normalization rende più liscio il paesaggio della loss, così l'ottimizzatore trova minimi più piatti e più generalizzabili. La layer normalization fa la stessa cosa, ma funziona dove la batch normalization fallisce (batch piccoli, sequenze di lunghezza variabile). RMSNorm lo fa il 10% più velocemente, eliminando il calcolo della media. Ogni tecnica è semplice. Insieme, fanno la differenza tra un modello che memorizza e uno che generalizza.

## Il concetto

### Lo spettro dell'overfitting

Ogni modello si colloca da qualche parte su uno spettro che va dall'underfitting (troppo semplice per catturare il pattern) all'overfitting (così complesso da catturare il rumore). Il punto ideale sta nel mezzo, e la regolarizzazione spinge i modelli verso di esso partendo dal lato dell'overfitting.

```mermaid
graph LR
    Under["Underfitting<br/>Train: 60%<br/>Test: 58%<br/>Model too simple"] --> Good["Good Fit<br/>Train: 95%<br/>Test: 92%<br/>Generalizes well"]
    Good --> Over["Overfitting<br/>Train: 99.9%<br/>Test: 65%<br/>Memorized noise"]

    Dropout["Dropout"] -->|"Pushes left"| Over
    WD["Weight Decay"] -->|"Pushes left"| Over
    BN["BatchNorm"] -->|"Pushes left"| Over
    Aug["Data Augmentation"] -->|"Pushes left"| Over
```

### Dropout

La tecnica di regolarizzazione più semplice, con l'interpretazione più elegante. Durante l'addestramento, azzera a caso l'output di ogni neurone con probabilità $p$.

```math
\text{output} = \text{activation}(z) \cdot \text{mask} \quad \text{where }\text{mask}[i] \sim \text{Bernoulli}(1 - p)
```

Con $p = 0.5$, metà dei neuroni viene azzerata a ogni forward pass. La rete deve imparare rappresentazioni ridondanti, perché non può prevedere quali neuroni saranno disponibili. Questo impedisce il co-adattamento, cioè che i neuroni imparino a contare sulla presenza di altri neuroni specifici.

L'interpretazione come ensemble: una rete con $N$ neuroni e dropout crea $2^N$ possibili sottoreti (ogni combinazione di neuroni accesi o spenti). Addestrare con il dropout equivale, in modo approssimato, ad addestrare simultaneamente tutte le $2^N$ sottoreti, ciascuna su mini-batch diversi. Al momento del test usi tutti i neuroni (niente dropout) e scali gli output per $(1 - p)$, così da corrispondere al valore atteso durante l'addestramento. Questo equivale a fare la media delle predizioni di $2^N$ sottoreti: un ensemble enorme ricavato da un solo modello.

In pratica, lo scaling si applica durante l'addestramento invece che durante il test (inverted dropout):

```math
\begin{aligned}
\text{During training:} \quad & \text{output} = \text{activation}(z) \cdot \text{mask} / (1 - p) \\
\text{During testing:} \quad & \text{output} = \text{activation}(z) \quad \text{(no change needed)}
\end{aligned}
```

È più pulito, perché il codice di test non deve sapere nulla del dropout.

Valori predefiniti: p = 0.1 per i transformer, p = 0.5 per gli MLP, p = 0.2-0.3 per le CNN. Più dropout = regolarizzazione più forte = più rischio di underfitting.

### Weight decay (regolarizzazione L2)

Aggiungi alla loss il modulo al quadrato di tutti i pesi:

```math
\text{total\_loss} = \text{task\_loss} + \frac{\lambda}{2} \sum_i w_i^2
```

Il gradiente del termine di regolarizzazione è $\lambda w$. Significa che a ogni passo ogni peso viene ridotto verso zero di una frazione proporzionale alla sua grandezza. I pesi grandi sono penalizzati di più. Il modello viene spinto verso soluzioni in cui nessun peso domina sugli altri.

Perché questo aiuta la generalizzazione: i modelli in overfitting tendono ad avere pesi grandi che amplificano il rumore nei dati di addestramento. Il weight decay mantiene piccoli i pesi, il che limita la capacità effettiva del modello e lo costringe ad affidarsi a feature robuste e generalizzabili invece che a stranezze memorizzate.

L'iperparametro $\lambda$ controlla l'intensità. Valori tipici:

- 0.01 per AdamW sui transformer
- 1e-4 per SGD sulle CNN
- 0.1 per modelli in forte overfitting

Come visto nella lezione 06: weight decay e regolarizzazione L2 sono equivalenti con SGD ma non con Adam. Quando addestri con Adam, usa sempre AdamW (weight decay disaccoppiato).

### Batch normalization

Normalizza l'output di ogni layer lungo il mini-batch prima di passarlo al layer successivo.

Per un mini-batch di attivazioni in un certo layer:

```math
\begin{aligned}
\mu &= \frac{1}{B} \sum_i x_i && \text{(batch mean)} \\
\sigma^2 &= \frac{1}{B} \sum_i (x_i - \mu)^2 && \text{(batch variance)} \\
\hat{x} &= \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} && \text{(normalize)} \\
y &= \gamma \hat{x} + \beta && \text{(scale and shift)}
\end{aligned}
```

Gamma e beta sono parametri apprendibili che permettono alla rete di annullare la normalizzazione, se è la scelta ottimale. Senza di loro, costringeresti l'output di ogni layer ad avere media zero e varianza unitaria, che potrebbe non essere ciò che la rete vuole.

**Divisione tra addestramento e inferenza:** durante l'addestramento, $\mu$ e $\sigma$ vengono dal mini-batch corrente. Durante l'inferenza usi medie mobili accumulate durante l'addestramento (media mobile esponenziale con momentum = 0.1, cioè 90% vecchio + 10% nuovo).

Il motivo per cui BatchNorm funziona è ancora dibattuto. Il paper originale sosteneva che riduce l'"internal covariate shift" (la distribuzione degli input di un layer che cambia mentre i layer precedenti si aggiornano). Santurkar et al. (2018) hanno mostrato che questa spiegazione è sbagliata. Il vero motivo: BatchNorm rende più liscio il paesaggio della loss. I gradienti sono più predittivi, le costanti di Lipschitz sono più piccole e l'ottimizzatore può fare passi più grandi in sicurezza. Ecco perché BatchNorm ti permette di usare learning rate più alti e di convergere più in fretta.

BatchNorm ha un limite fondamentale: dipende dalle statistiche del batch. Con batch size 1, media e varianza non hanno senso. Con batch piccoli (< 32), le statistiche sono rumorose e peggiorano le prestazioni. Questo conta per compiti come il rilevamento di oggetti (dove la memoria limita la dimensione del batch) e il language modeling (dove le lunghezze delle sequenze variano).

### Layer normalization

Normalizza lungo le feature invece che lungo il batch. Per un singolo campione:

```math
\begin{aligned}
\mu &= \frac{1}{D} \sum_j x_j && \text{(feature mean)} \\
\sigma^2 &= \frac{1}{D} \sum_j (x_j - \mu)^2 && \text{(feature variance)} \\
\hat{x} &= \frac{x_j - \mu}{\sqrt{\sigma^2 + \epsilon}} \\
y &= \gamma \hat{x} + \beta
\end{aligned}
```

$D$ è la dimensione delle feature. Ogni campione viene normalizzato in modo indipendente: nessuna dipendenza dalla dimensione del batch. Ecco perché i transformer usano LayerNorm invece di BatchNorm. Le sequenze hanno lunghezze variabili, i batch sono spesso piccoli (o di dimensione 1 durante la generazione) e il calcolo è identico tra addestramento e inferenza.

Nei transformer, LayerNorm si applica dopo ogni blocco di self-attention e ogni blocco feed-forward (Post-LN), oppure prima di essi (Pre-LN, più stabile in addestramento).

### RMSNorm

LayerNorm senza la sottrazione della media. Proposta da Zhang & Sennrich (2019).

```math
\begin{aligned}
\text{rms} &= \sqrt{\frac{1}{D} \sum_j x_j^2} \\
y &= \gamma \cdot \frac{x}{\text{rms}}
\end{aligned}
```

Tutto qui. Nessun calcolo della media, nessun parametro beta. L'osservazione: il ricentramento (sottrazione della media) in LayerNorm contribuisce pochissimo alle prestazioni del modello, ma costa calcolo. Eliminarlo dà la stessa accuratezza con circa il 10% di overhead in meno.

LLaMA, LLaMA 2, LLaMA 3, Mistral e la maggior parte dei moderni LLM usano RMSNorm invece di LayerNorm. Alla scala di miliardi di parametri e migliaia di miliardi di token, quel 10% di risparmio è significativo.

### Confronto tra normalizzazioni

```mermaid
graph TD
    subgraph "Batch Normalization"
        BN_D["Normalize across BATCH<br/>for each feature"]
        BN_S["Batch: [x1, x2, x3, x4]<br/>Feature 1: normalize [x1f1, x2f1, x3f1, x4f1]"]
        BN_P["Needs batch > 32<br/>Different train vs eval<br/>Used in CNNs"]
    end
    subgraph "Layer Normalization"
        LN_D["Normalize across FEATURES<br/>for each sample"]
        LN_S["Sample x1: normalize [f1, f2, f3, f4]"]
        LN_P["Batch-independent<br/>Same train vs eval<br/>Used in Transformers"]
    end
    subgraph "RMS Normalization"
        RN_D["Like LayerNorm<br/>but skip mean subtraction"]
        RN_S["Just divide by RMS<br/>No centering"]
        RN_P["10% faster than LayerNorm<br/>Same accuracy<br/>Used in LLaMA, Mistral"]
    end
```

### Data augmentation come regolarizzazione

Non è una modifica del modello ma dei dati. Trasforma gli input di addestramento preservandone le etichette:

- Immagini: crop casuale, flip, rotazione, color jitter, cutout
- Testo: sostituzione di sinonimi, back-translation, cancellazione casuale
- Audio: time stretch, pitch shift, aggiunta di rumore

L'effetto è identico a quello della regolarizzazione: aumenta la dimensione effettiva del training set e rende più difficile per il modello memorizzare esempi specifici. Un modello che vede ogni immagine una sola volta, nella forma originale, può memorizzarla. Un modello che vede 50 versioni aumentate di ogni immagine è costretto a imparare la struttura invariante.

### Early stopping

Il regolarizzatore più semplice: interrompi l'addestramento quando la loss di validazione inizia a salire. A quel punto il modello non è ancora andato in overfitting. In pratica tieni traccia della loss di validazione a ogni epoch, salvi il modello migliore e continui ad addestrare per una finestra di "pazienza" (patience, tipicamente 5-20 epoch). Se la loss di validazione non migliora entro quella finestra, ti fermi e carichi il miglior modello salvato.

### Quando applicare cosa

```mermaid
flowchart TD
    Gap{"Train-test<br/>accuracy gap?"} -->|"> 10%"| Heavy["Heavy regularization"]
    Gap -->|"5-10%"| Medium["Moderate regularization"]
    Gap -->|"< 5%"| Light["Light regularization"]

    Heavy --> D5["Dropout p=0.3-0.5"]
    Heavy --> WD2["Weight decay 0.01-0.1"]
    Heavy --> Aug["Aggressive data augmentation"]
    Heavy --> ES["Early stopping"]

    Medium --> D3["Dropout p=0.1-0.2"]
    Medium --> WD1["Weight decay 0.001-0.01"]
    Medium --> Norm["BatchNorm or LayerNorm"]

    Light --> D1["Dropout p=0.05-0.1"]
    Light --> WD0["Weight decay 1e-4"]
```

```figure
l2-regularization
```

## Costruiscilo

### Passo 1: Dropout (modalità train ed eval)

```python
import random
import math


class Dropout:
    def __init__(self, p=0.5):
        self.p = p
        self.training = True
        self.mask = None

    def forward(self, x):
        if not self.training:
            return list(x)
        self.mask = []
        output = []
        for val in x:
            if random.random() < self.p:
                self.mask.append(0)
                output.append(0.0)
            else:
                self.mask.append(1)
                output.append(val / (1 - self.p))
        return output

    def backward(self, grad_output):
        grads = []
        for g, m in zip(grad_output, self.mask):
            if m == 0:
                grads.append(0.0)
            else:
                grads.append(g / (1 - self.p))
        return grads
```

### Passo 2: Weight decay L2

```python
def l2_regularization(weights, lambda_reg):
    penalty = 0.0
    for w in weights:
        penalty += w * w
    return lambda_reg * 0.5 * penalty

def l2_gradient(weights, lambda_reg):
    return [lambda_reg * w for w in weights]
```

### Passo 3: Batch normalization

```python
class BatchNorm:
    def __init__(self, num_features, momentum=0.1, eps=1e-5):
        self.gamma = [1.0] * num_features
        self.beta = [0.0] * num_features
        self.eps = eps
        self.momentum = momentum
        self.running_mean = [0.0] * num_features
        self.running_var = [1.0] * num_features
        self.training = True
        self.num_features = num_features

    def forward(self, batch):
        batch_size = len(batch)
        if self.training:
            mean = [0.0] * self.num_features
            for sample in batch:
                for j in range(self.num_features):
                    mean[j] += sample[j]
            mean = [m / batch_size for m in mean]

            var = [0.0] * self.num_features
            for sample in batch:
                for j in range(self.num_features):
                    var[j] += (sample[j] - mean[j]) ** 2
            var = [v / batch_size for v in var]

            for j in range(self.num_features):
                self.running_mean[j] = (1 - self.momentum) * self.running_mean[j] + self.momentum * mean[j]
                self.running_var[j] = (1 - self.momentum) * self.running_var[j] + self.momentum * var[j]
        else:
            mean = list(self.running_mean)
            var = list(self.running_var)

        self.x_hat = []
        output = []
        for sample in batch:
            normalized = []
            out_sample = []
            for j in range(self.num_features):
                x_h = (sample[j] - mean[j]) / math.sqrt(var[j] + self.eps)
                normalized.append(x_h)
                out_sample.append(self.gamma[j] * x_h + self.beta[j])
            self.x_hat.append(normalized)
            output.append(out_sample)
        return output
```

### Passo 4: Layer normalization

```python
class LayerNorm:
    def __init__(self, num_features, eps=1e-5):
        self.gamma = [1.0] * num_features
        self.beta = [0.0] * num_features
        self.eps = eps
        self.num_features = num_features

    def forward(self, x):
        mean = sum(x) / len(x)
        var = sum((xi - mean) ** 2 for xi in x) / len(x)

        self.x_hat = []
        output = []
        for j in range(self.num_features):
            x_h = (x[j] - mean) / math.sqrt(var + self.eps)
            self.x_hat.append(x_h)
            output.append(self.gamma[j] * x_h + self.beta[j])
        return output
```

### Passo 5: RMSNorm

```python
class RMSNorm:
    def __init__(self, num_features, eps=1e-6):
        self.gamma = [1.0] * num_features
        self.eps = eps
        self.num_features = num_features

    def forward(self, x):
        rms = math.sqrt(sum(xi * xi for xi in x) / len(x) + self.eps)
        output = []
        for j in range(self.num_features):
            output.append(self.gamma[j] * x[j] / rms)
        return output
```

### Passo 6: Addestramento con e senza regolarizzazione

```python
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


class RegularizedNetwork:
    def __init__(self, hidden_size=16, lr=0.05, dropout_p=0.0, weight_decay=0.0):
        random.seed(0)
        self.hidden_size = hidden_size
        self.lr = lr
        self.dropout_p = dropout_p
        self.weight_decay = weight_decay
        self.dropout = Dropout(p=dropout_p) if dropout_p > 0 else None

        self.w1 = [[random.gauss(0, 0.5) for _ in range(2)] for _ in range(hidden_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [random.gauss(0, 0.5) for _ in range(hidden_size)]
        self.b2 = 0.0

    def forward(self, x, training=True):
        self.x = x
        self.z1 = []
        self.h = []
        for i in range(self.hidden_size):
            z = self.w1[i][0] * x[0] + self.w1[i][1] * x[1] + self.b1[i]
            self.z1.append(z)
            self.h.append(max(0.0, z))

        if self.dropout and training:
            self.dropout.training = True
            self.h = self.dropout.forward(self.h)
        elif self.dropout:
            self.dropout.training = False
            self.h = self.dropout.forward(self.h)

        self.z2 = sum(self.w2[i] * self.h[i] for i in range(self.hidden_size)) + self.b2
        self.out = sigmoid(self.z2)
        return self.out

    def backward(self, target):
        eps = 1e-15
        p = max(eps, min(1 - eps, self.out))
        d_loss = -(target / p) + (1 - target) / (1 - p)
        d_sigmoid = self.out * (1 - self.out)
        d_out = d_loss * d_sigmoid

        for i in range(self.hidden_size):
            d_relu = 1.0 if self.z1[i] > 0 else 0.0
            d_h = d_out * self.w2[i] * d_relu
            self.w2[i] -= self.lr * (d_out * self.h[i] + self.weight_decay * self.w2[i])
            for j in range(2):
                self.w1[i][j] -= self.lr * (d_h * self.x[j] + self.weight_decay * self.w1[i][j])
            self.b1[i] -= self.lr * d_h
        self.b2 -= self.lr * d_out

    def evaluate(self, data):
        correct = 0
        total_loss = 0.0
        for x, y in data:
            pred = self.forward(x, training=False)
            eps = 1e-15
            p = max(eps, min(1 - eps, pred))
            total_loss += -(y * math.log(p) + (1 - y) * math.log(1 - p))
            if (pred >= 0.5) == (y >= 0.5):
                correct += 1
        return total_loss / len(data), correct / len(data) * 100

    def train_model(self, train_data, test_data, epochs=300):
        history = []
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            for x, y in train_data:
                pred = self.forward(x, training=True)
                self.backward(y)
                eps = 1e-15
                p = max(eps, min(1 - eps, pred))
                total_loss += -(y * math.log(p) + (1 - y) * math.log(1 - p))
                if (pred >= 0.5) == (y >= 0.5):
                    correct += 1
            train_loss = total_loss / len(train_data)
            train_acc = correct / len(train_data) * 100
            test_loss, test_acc = self.evaluate(test_data)
            history.append((train_loss, train_acc, test_loss, test_acc))
            if epoch % 75 == 0 or epoch == epochs - 1:
                gap = train_acc - test_acc
                print(f"    Epoch {epoch:3d}: train_acc={train_acc:.1f}%, test_acc={test_acc:.1f}%, gap={gap:.1f}%")
        return history
```

## Usalo

PyTorch fornisce tutte le normalizzazioni e le regolarizzazioni come moduli:

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 10),
)

model.train()
out_train = model(torch.randn(32, 784))

model.eval()
out_test = model(torch.randn(1, 784))
```

Il passaggio `model.train()` / `model.eval()` è fondamentale. Attiva o disattiva il dropout e dice a BatchNorm se usare le statistiche del batch o quelle mobili. Dimenticare `model.eval()` prima dell'inferenza è uno dei bug più comuni nel deep learning. L'accuratezza sul test fluttuerà in modo casuale, perché il dropout è ancora attivo e BatchNorm sta usando le statistiche del mini-batch.

Per i transformer lo schema è diverso:

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, nhead=8, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attended, _ = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attended))
        x = self.norm2(x + self.ff(x))
        return x
```

LayerNorm, non BatchNorm. Dropout p=0.1, non p=0.5. Questi sono i valori predefiniti dei transformer.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-regularization-advisor.md`: un prompt che diagnostica l'overfitting e consiglia la strategia di regolarizzazione giusta

## Esercizi

1. Implementa lo spatial dropout per dati 2D: invece di eliminare singoli neuroni, elimina interi canali di feature. Simulalo trattando gruppi di feature consecutive come canali ed eliminando gruppi interi. Confronta il divario train-test con quello del dropout standard sul dataset del cerchio con hidden_size=32.

2. Implementa il label smoothing della lezione 05 insieme al dropout di questa lezione. Addestra con quattro configurazioni: nessuno dei due, solo dropout, solo label smoothing, entrambi. Misura il divario finale di accuratezza train-test per ciascuna. Quale combinazione dà il divario più piccolo?

3. Aggiungi un layer BatchNorm tra il layer nascosto e l'attivazione nella tua rete per il dataset del cerchio. Addestra con e senza BatchNorm con learning rate 0.01, 0.05 e 0.1. BatchNorm dovrebbe consentire un addestramento stabile ai learning rate più alti, dove la rete semplice diverge.

4. Implementa l'early stopping: tieni traccia della loss di test a ogni epoch, salva i pesi migliori e fermati se la loss di test non migliora per 20 epoch. Esegui la rete regolarizzata per 1000 epoch. Riporta quale epoch ha avuto la migliore accuratezza sul test e quante epoch di calcolo hai risparmiato.

5. Confronta LayerNorm e RMSNorm su una rete a 4 layer (non solo 2). Inizializza entrambe con gli stessi pesi. Addestra per 200 epoch e confronta accuratezza finale, velocità di addestramento (tempo per epoch) e grandezza dei gradienti nel primo layer. Verifica che RMSNorm sia più veloce a parità di accuratezza.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Overfitting | "Il modello ha memorizzato i dati" | Quando le prestazioni di un modello in addestramento superano nettamente quelle sul test, segno che ha imparato il rumore anziché il segnale |
| Regolarizzazione | "Prevenire l'overfitting" | Qualsiasi tecnica che vincola la complessità del modello per migliorare la generalizzazione: dropout, weight decay, normalizzazione, augmentation |
| Dropout | "Cancellazione casuale di neuroni" | Azzerare neuroni casuali durante l'addestramento con probabilità $p$, imponendo rappresentazioni ridondanti; equivale ad addestrare un ensemble |
| Weight decay | "Penalità L2" | Ridurre tutti i pesi verso zero sottraendo $\lambda w$ a ogni passo; penalizza la complessità attraverso la grandezza dei pesi |
| Batch normalization | "Normalizzare per batch" | Normalizzare gli output dei layer lungo la dimensione del batch, usando le statistiche del batch in addestramento e le medie mobili in inferenza |
| Layer normalization | "Normalizzare per campione" | Normalizzare lungo le feature all'interno di ogni campione; indipendente dal batch, usata nei transformer dove la dimensione del batch varia |
| RMSNorm | "LayerNorm senza la media" | Normalizzazione con la radice della media dei quadrati (root mean square); elimina da LayerNorm la sottrazione della media, per un 10% di velocità in più a parità di accuratezza |
| Early stopping | "Fermarsi prima dell'overfitting" | Interrompere l'addestramento quando la loss di validazione smette di migliorare; il regolarizzatore più semplice, spesso usato insieme ad altri |
| Data augmentation | "Più dati da meno dati" | Trasformare gli input di addestramento (flip, crop, rumore) per aumentare la dimensione effettiva del dataset e forzare l'apprendimento delle invarianze |
| Divario di generalizzazione | "Split train-test" | La differenza tra prestazioni in addestramento e sul test; la regolarizzazione punta a ridurre al minimo questo divario |

## Letture consigliate

- Srivastava et al., "Dropout: A Simple Way to Prevent Neural Networks from Overfitting" (2014): il paper originale sul dropout, con l'interpretazione come ensemble e numerosi esperimenti
- Ioffe & Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift" (2015): ha introdotto BatchNorm e la sua procedura di addestramento; è tra i paper di deep learning più citati
- Zhang & Sennrich, "Root Mean Square Layer Normalization" (2019): ha mostrato che RMSNorm eguaglia l'accuratezza di LayerNorm con meno calcolo; adottata da LLaMA e Mistral
- Zhang et al., "Understanding Deep Learning Requires Rethinking Generalization" (2017): il paper di riferimento che mostra come le reti neurali possano memorizzare etichette casuali, mettendo in discussione le visioni tradizionali della generalizzazione
