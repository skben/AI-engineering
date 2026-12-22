# Funzioni di loss

> La tua rete fa una previsione. La ground truth dice altro. Quanto è sbagliata? Quel numero è la loss. Scegli la funzione di loss sbagliata e il tuo modello ottimizza tutt'altra cosa.

**Type:** Build
**Languages:** Python
**Prerequisites:** Lesson 03.04 (Activation Functions)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Implementare da zero MSE, binary cross-entropy, categorical cross-entropy e la loss contrastiva (InfoNCE) con i rispettivi gradienti
- Spiegare perché MSE fallisce nella classificazione mostrando la modalità di fallimento "prevedi 0.5 per tutto"
- Applicare il label smoothing alla cross-entropy e descrivere come previene le previsioni troppo sicure
- Scegliere la funzione di loss corretta per regressione, classificazione binaria, classificazione multi-classe e apprendimento di embedding

## Il problema

Un modello che minimizza MSE su un problema di classificazione prevederà con sicurezza 0.5 per tutto. Sta minimizzando la loss. Ed è anche inutile.

La funzione di loss è l'unica cosa che il tuo modello ottimizza davvero. Non l'accuracy. Non l'F1 score. Non qualunque metrica tu riferisca al tuo responsabile. L'ottimizzatore prende il gradiente della funzione di loss e regola i pesi per rendere quel numero più piccolo. Se la funzione di loss non cattura ciò che ti interessa, il modello troverà il modo matematicamente più economico di soddisfarla, e quel modo non è quasi mai quello che volevi.

Ecco un esempio concreto. Hai un compito di classificazione binaria. Due classi, divise 50/50. Usi MSE come loss. Il modello prevede 0.5 per ogni singolo input. L'MSE medio è 0.25, il minimo possibile senza imparare nulla. Il modello ha capacità discriminativa zero, ma ha tecnicamente minimizzato la tua funzione di loss. Passa alla cross-entropy e lo stesso modello è costretto a spingere le previsioni verso 0 o 1, perché -log(0.5) = 0.693 è una loss pessima, mentre -log(0.99) = 0.01 premia le previsioni corrette e sicure. La scelta della funzione di loss è la differenza tra un modello che impara e un modello che aggira la metrica.

Peggiora. Nell'apprendimento auto-supervisionato non hai nemmeno le etichette. La loss contrastiva definisce interamente il segnale di apprendimento: che cosa conta come simile, che cosa come diverso e quanto con forza il modello deve separarli. Sbaglia la loss contrastiva e i tuoi embedding collassano in un solo punto: ogni input viene mappato sullo stesso vettore. Loss tecnicamente zero. Completamente inutile.

## Il concetto

### Errore quadratico medio (MSE)

Il default per la regressione. Calcola la differenza al quadrato tra previsione e target, poi fai la media su tutti i campioni.

```math
\text{MSE} = \frac{1}{n} \sum (y_{\text{pred}} - y_{\text{true}})^2
```

Perché il quadrato conta: penalizza gli errori grandi in modo quadratico. Un errore di 2 costa 4 volte quanto un errore di 1. Un errore di 10 costa 100 volte. Questo rende MSE sensibile agli outlier: una sola previsione clamorosamente sbagliata domina la loss.

Numeri reali: se il tuo modello prevede i prezzi delle case e sbaglia di 10.000 $ sulla maggior parte, ma di 200.000 $ su una villa, MSE cercherà con aggressività di correggere quella villa, danneggiando potenzialmente le prestazioni sulle altre 99 case.

Il gradiente di MSE rispetto a una previsione è:

```math
\frac{\partial \text{MSE}}{\partial y_{\text{pred}}} = \frac{2}{n} (y_{\text{pred}} - y_{\text{true}})
```

Lineare nell'errore. Errori più grandi ottengono gradienti più grandi. Per la regressione è una caratteristica (gli errori grandi richiedono correzioni grandi), per la classificazione è un difetto (vuoi penalizzare le risposte sbagliate con alta confidenza in modo esponenziale, non lineare).

### Loss di cross-entropy

La funzione di loss per la classificazione. Ha radici nella teoria dell'informazione: misura la divergenza tra la distribuzione di probabilità prevista e quella vera.

**Binary Cross-Entropy (BCE):**

```math
\text{BCE} = -\left(y \log(p) + (1 - y) \log(1 - p)\right)
```

Dove $y$ è l'etichetta vera (0 o 1) e $p$ è la probabilità prevista.

Perché $-\log(p)$ funziona: quando l'etichetta vera è 1 e prevedi $p = 0.99$, la loss è $-\log(0.99) = 0.01$. Quando prevedi $p = 0.01$, la loss è $-\log(0.01) = 4.6$. Quella differenza di 460 volte è il motivo per cui la cross-entropy funziona. Punisce brutalmente le previsioni sbagliate con alta confidenza, penalizzando appena quelle corrette con alta confidenza.

Il gradiente racconta la stessa storia:

```math
\frac{\partial \text{BCE}}{\partial p} = -\frac{y}{p} + \frac{1-y}{1-p}
```

Quando $y = 1$ e $p$ è vicino a zero, il gradiente è $-1/p$, che tende a meno infinito. Il modello riceve un segnale enorme per correggere il suo errore. Quando $p$ è vicino a 1, il gradiente è minuscolo. Già corretto, niente da sistemare.

**Categorical Cross-Entropy:**

Per la classificazione multi-classe con target codificati one-hot.

```math
\text{CCE} = -\sum_i y_i \log(p_i)
```

Solo la classe vera contribuisce alla loss (perché tutti gli altri $y_i$ sono zero). Se ci sono 10 classi e la classe corretta riceve probabilità 0.1 (tirare a indovinare), la loss è $-\log(0.1) = 2.3$. Se la classe corretta riceve probabilità 0.9, la loss è $-\log(0.9) = 0.105$. Il modello impara a concentrare la massa di probabilità sulla risposta giusta.

### Perché MSE fallisce nella classificazione

```mermaid
graph TD
    subgraph "MSE on Classification"
        P1["Predict 0.5 for class 1<br/>MSE = 0.25"]
        P2["Predict 0.9 for class 1<br/>MSE = 0.01"]
        P3["Predict 0.1 for class 1<br/>MSE = 0.81"]
    end
    subgraph "Cross-Entropy on Classification"
        C1["Predict 0.5 for class 1<br/>CE = 0.693"]
        C2["Predict 0.9 for class 1<br/>CE = 0.105"]
        C3["Predict 0.1 for class 1<br/>CE = 2.303"]
    end
    P3 -->|"MSE gradient<br/>flattens near<br/>saturation"| Slow["Slow correction"]
    C3 -->|"CE gradient<br/>explodes near<br/>wrong answer"| Fast["Fast correction"]
```

I gradienti di MSE si appiattiscono quando le previsioni sono vicine a 0 o a 1 (per la saturazione della sigmoid). I gradienti della cross-entropy compensano: il $-\log$ cancella le zone piatte della sigmoid, dando gradienti forti proprio dove servono di più.

### Label smoothing

Le etichette one-hot standard dicono "questa è al 100% la classe 3 e allo 0% tutto il resto." È un'affermazione forte. Il label smoothing la addolcisce:

```math
\text{smooth\_label} = (1 - \alpha) \cdot \text{one\_hot} + \frac{\alpha}{\text{num\_classes}}
```

Con $\alpha = 0.1$ e 10 classi: invece di [0, 0, 1, 0, ...], il target diventa [0.01, 0.01, 0.91, 0.01, ...]. Il modello punta a 0.91 invece che a 1.0.

Perché funziona: un modello che prova a produrre esattamente 1.0 attraverso una softmax deve spingere i logit all'infinito. Questo causa eccesso di sicurezza, danneggia la generalizzazione e rende il modello fragile di fronte ai cambi di distribuzione. Il label smoothing limita il target a 0.9 (con $\alpha = 0.1$), mantenendo i logit in un intervallo ragionevole. GPT e la maggior parte dei modelli moderni usano il label smoothing o un suo equivalente.

### Loss contrastiva

Niente etichette. Niente classi. Solo coppie di input e la domanda: sono simili o diversi?

**Loss contrastiva in stile SimCLR (NT-Xent / InfoNCE):**

Prendi un'immagine. Creane due viste aumentate (ritaglio, rotazione, jitter del colore). Sono la "coppia positiva": dovrebbero avere embedding simili. Ogni altra immagine del batch forma una "coppia negativa": dovrebbe avere embedding diversi.

```math
L = -\log \frac{\exp(\text{sim}(z_i, z_j) / \tau)}{\sum_k \exp(\text{sim}(z_i, z_k) / \tau)}
```

Dove $\text{sim}()$ è la similarità del coseno, $z_i$ e $z_j$ sono la coppia positiva, la somma è su tutti i negativi e $\tau$ (temperatura) controlla quanto è netta la distribuzione. Temperatura più bassa = negativi più difficili = separazione più aggressiva.

Numeri reali: un batch di 256 significa 255 negativi per ogni coppia positiva. Temperatura $\tau = 0.07$ (default di SimCLR). La loss assomiglia a una softmax sulle similarità: vuole che la similarità della coppia positiva sia la più alta fra tutte le 256 opzioni.

**Triplet Loss:**

Prende tre input: ancora, positivo (stessa classe), negativo (classe diversa).

```math
L = \max\left(0, d(\text{anchor}, \text{positive}) - d(\text{anchor}, \text{negative}) + \text{margin}\right)
```

Il margine (tipicamente 0.2-1.0) impone una distanza minima tra le distanze positiva e negativa. Se il negativo è già abbastanza lontano, la loss è zero: nessun gradiente, nessun aggiornamento. Questo rende l'addestramento efficiente, ma richiede un'attenta selezione delle triplette (scegliere negativi difficili, vicini all'ancora).

### Focal loss

Per dataset sbilanciati. La cross-entropy standard tratta allo stesso modo tutti gli esempi classificati correttamente. La focal loss riduce il peso degli esempi facili:

```math
\text{FL} = -\alpha (1 - p_t)^\gamma \log(p_t)
```

Dove $p_t$ è la probabilità prevista della classe vera e $\gamma$ controlla la focalizzazione. Con $\gamma = 0$, è la cross-entropy standard. Con $\gamma = 2$ (il default):

- Esempio facile ($p_t = 0.9$): peso $= (0.1)^2 = 0.01$. Di fatto ignorato.
- Esempio difficile ($p_t = 0.1$): peso $= (0.9)^2 = 0.81$. Segnale di gradiente pieno.

La focal loss è stata introdotta da Lin et al. per il rilevamento di oggetti, dove il 99% delle regioni candidate è sfondo (negativi facili). Senza focal loss, il modello annega negli esempi facili di sfondo e non impara mai a rilevare gli oggetti. Con essa, il modello concentra la sua capacità sui casi difficili e ambigui che contano.

### Albero decisionale per la funzione di loss

```mermaid
flowchart TD
    Start["What is your task?"] --> Reg{"Regression?"}
    Start --> Cls{"Classification?"}
    Start --> Emb{"Learning embeddings?"}

    Reg -->|"Yes"| Outliers{"Outlier sensitive?"}
    Outliers -->|"Yes, penalize outliers"| MSE["Use MSE"]
    Outliers -->|"No, robust to outliers"| MAE["Use MAE / Huber"]

    Cls -->|"Binary"| BCE["Use Binary CE"]
    Cls -->|"Multi-class"| CCE["Use Categorical CE"]
    Cls -->|"Imbalanced"| FL["Use Focal Loss"]
    CCE -->|"Overconfident?"| LS["Add Label Smoothing"]

    Emb -->|"Paired data"| CL["Use Contrastive Loss"]
    Emb -->|"Triplets available"| TL["Use Triplet Loss"]
    Emb -->|"Large batch self-supervised"| NCE["Use InfoNCE"]
```

### Il paesaggio della loss

```mermaid
graph LR
    subgraph "Loss Surface Shape"
        MSE_S["MSE<br/>Smooth parabola<br/>Single minimum<br/>Easy to optimize"]
        CE_S["Cross-Entropy<br/>Steep near wrong answers<br/>Flat near correct answers<br/>Strong gradients where needed"]
        CL_S["Contrastive<br/>Many local minima<br/>Depends on batch composition<br/>Temperature controls sharpness"]
    end
    MSE_S -->|"Best for"| Reg2["Regression"]
    CE_S -->|"Best for"| Cls2["Classification"]
    CL_S -->|"Best for"| Emb2["Representation learning"]
```

```figure
cross-entropy-loss
```

## Costruiscilo

### Passo 1: MSE e il suo gradiente

```python
def mse(predictions, targets):
    n = len(predictions)
    total = 0.0
    for p, t in zip(predictions, targets):
        total += (p - t) ** 2
    return total / n

def mse_gradient(predictions, targets):
    n = len(predictions)
    grads = []
    for p, t in zip(predictions, targets):
        grads.append(2.0 * (p - t) / n)
    return grads
```

### Passo 2: Binary Cross-Entropy

Il problema del log(0) è reale. Se il modello prevede esattamente 0 per un esempio positivo, $\log(0) = -\infty$. Il clipping lo previene.

```python
import math

def binary_cross_entropy(predictions, targets, eps=1e-15):
    n = len(predictions)
    total = 0.0
    for p, t in zip(predictions, targets):
        p_clipped = max(eps, min(1 - eps, p))
        total += -(t * math.log(p_clipped) + (1 - t) * math.log(1 - p_clipped))
    return total / n

def bce_gradient(predictions, targets, eps=1e-15):
    grads = []
    for p, t in zip(predictions, targets):
        p_clipped = max(eps, min(1 - eps, p))
        grads.append(-(t / p_clipped) + (1 - t) / (1 - p_clipped))
    return grads
```

### Passo 3: Categorical Cross-Entropy con softmax

La softmax converte i logit grezzi in probabilità. Poi calcoliamo la cross-entropy rispetto ai target one-hot.

```python
def softmax(logits):
    max_val = max(logits)
    exps = [math.exp(x - max_val) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]

def categorical_cross_entropy(logits, target_index, eps=1e-15):
    probs = softmax(logits)
    p = max(eps, probs[target_index])
    return -math.log(p)

def cce_gradient(logits, target_index):
    probs = softmax(logits)
    grads = list(probs)
    grads[target_index] -= 1.0
    return grads
```

Il gradiente di softmax + cross-entropy si semplifica in modo bellissimo: è solo (probabilità prevista - 1) per la classe vera e (probabilità prevista) per tutte le altre classi. Questa elegante semplificazione non è un caso: è il motivo per cui softmax e cross-entropy vanno in coppia.

### Passo 4: Label smoothing

```python
def label_smoothed_cce(logits, target_index, num_classes, alpha=0.1, eps=1e-15):
    probs = softmax(logits)
    loss = 0.0
    for i in range(num_classes):
        if i == target_index:
            smooth_target = 1.0 - alpha + alpha / num_classes
        else:
            smooth_target = alpha / num_classes
        p = max(eps, probs[i])
        loss += -smooth_target * math.log(p)
    return loss
```

### Passo 5: Loss contrastiva (InfoNCE semplificata)

```python
def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    return dot / (norm_a * norm_b)

def contrastive_loss(anchor, positive, negatives, temperature=0.07):
    sim_pos = cosine_similarity(anchor, positive) / temperature
    sim_negs = [cosine_similarity(anchor, neg) / temperature for neg in negatives]

    max_sim = max(sim_pos, max(sim_negs)) if sim_negs else sim_pos
    exp_pos = math.exp(sim_pos - max_sim)
    exp_negs = [math.exp(s - max_sim) for s in sim_negs]
    total_exp = exp_pos + sum(exp_negs)

    return -math.log(max(1e-15, exp_pos / total_exp))
```

### Passo 6: MSE contro cross-entropy sulla classificazione

Addestra la stessa rete della lezione 04 (dataset del cerchio) con entrambe le funzioni di loss. Guarda la cross-entropy convergere più in fretta.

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


class LossComparisonNetwork:
    def __init__(self, loss_type="bce", hidden_size=8, lr=0.1):
        random.seed(0)
        self.loss_type = loss_type
        self.lr = lr
        self.hidden_size = hidden_size

        self.w1 = [[random.gauss(0, 0.5) for _ in range(2)] for _ in range(hidden_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [random.gauss(0, 0.5) for _ in range(hidden_size)]
        self.b2 = 0.0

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

    def backward(self, target):
        if self.loss_type == "mse":
            d_loss = 2.0 * (self.out - target)
        else:
            eps = 1e-15
            p = max(eps, min(1 - eps, self.out))
            d_loss = -(target / p) + (1 - target) / (1 - p)

        d_sigmoid = self.out * (1 - self.out)
        d_out = d_loss * d_sigmoid

        for i in range(self.hidden_size):
            d_relu = 1.0 if self.z1[i] > 0 else 0.0
            d_h = d_out * self.w2[i] * d_relu
            self.w2[i] -= self.lr * d_out * self.h[i]
            for j in range(2):
                self.w1[i][j] -= self.lr * d_h * self.x[j]
            self.b1[i] -= self.lr * d_h
        self.b2 -= self.lr * d_out

    def compute_loss(self, pred, target):
        if self.loss_type == "mse":
            return (pred - target) ** 2
        else:
            eps = 1e-15
            p = max(eps, min(1 - eps, pred))
            return -(target * math.log(p) + (1 - target) * math.log(1 - p))

    def train(self, data, epochs=200):
        losses = []
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            for x, y in data:
                pred = self.forward(x)
                self.backward(y)
                total_loss += self.compute_loss(pred, y)
                if (pred >= 0.5) == (y >= 0.5):
                    correct += 1
            avg_loss = total_loss / len(data)
            accuracy = correct / len(data) * 100
            losses.append((avg_loss, accuracy))
            if epoch % 50 == 0 or epoch == epochs - 1:
                print(f"    Epoch {epoch:3d}: loss={avg_loss:.4f}, accuracy={accuracy:.1f}%")
        return losses
```

## Usalo

PyTorch offre tutte le funzioni di loss standard con la stabilità numerica già integrata:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

predictions = torch.tensor([0.9, 0.1, 0.7], requires_grad=True)
targets = torch.tensor([1.0, 0.0, 1.0])

mse_loss = F.mse_loss(predictions, targets)
bce_loss = F.binary_cross_entropy(predictions, targets)

logits = torch.randn(4, 10)
labels = torch.tensor([3, 7, 1, 9])
ce_loss = F.cross_entropy(logits, labels)
ce_smooth = F.cross_entropy(logits, labels, label_smoothing=0.1)
```

Usa `F.cross_entropy` (non `F.nll_loss` più una softmax manuale). Combina log-softmax e negative log-likelihood in un'unica operazione numericamente stabile. Applicare la softmax a parte e poi il logaritmo è meno stabile: perdi precisione nella sottrazione di grandi esponenziali.

Per l'apprendimento contrastivo, la maggior parte dei team usa implementazioni personalizzate o librerie come `lightly` o `pytorch-metric-learning`. Il ciclo di base è sempre lo stesso: calcola le similarità a coppie, crea la softmax su positivi e negativi, fai la backpropagation.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-loss-function-selector.md` -- un prompt riutilizzabile per scegliere la funzione di loss giusta
- `outputs/prompt-loss-debugger.md` -- un prompt diagnostico per quando la tua curva di loss sembra sbagliata

## Esercizi

1. Implementa la Huber loss (smooth L1 loss), che è MSE per gli errori piccoli e MAE per quelli grandi. Addestra una rete di regressione che prevede $y = \sin(x)$ con MSE contro Huber quando al 5% dei target di addestramento viene aggiunto rumore casuale (outlier). Confronta l'errore finale sul test.

2. Aggiungi la focal loss al ciclo di addestramento della classificazione binaria. Crea un dataset sbilanciato (90% classe 0, 10% classe 1). Confronta la BCE standard con la focal loss ($\gamma = 2$) sul recall della classe minoritaria dopo 200 epoch.

3. Implementa la triplet loss con semi-hard negative mining. Genera dati di embedding 2D per 5 classi. Per ogni ancora, trova il negativo più difficile che sia comunque più lontano del positivo (semi-hard). Confronta la convergenza con la selezione casuale delle triplette.

4. Esegui il confronto MSE contro cross-entropy, ma traccia le ampiezze dei gradienti a ogni layer durante l'addestramento. Traccia la norma media del gradiente per epoch. Verifica che la cross-entropy produca gradienti più grandi nelle prime epoch, quando il modello è più incerto.

5. Implementa la loss di divergenza KL e verifica che minimizzare $\mathrm{KL}(\text{true} \Vert \text{predicted})$ dia gli stessi gradienti della cross-entropy quando la distribuzione vera è one-hot. Poi prova target morbidi (come nella knowledge distillation), dove la distribuzione "vera" proviene dall'output softmax di un modello teacher.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Funzione di loss | "Quanto è sbagliato il modello" | Una funzione derivabile che mappa previsioni e target in uno scalare che l'ottimizzatore minimizza |
| MSE | "Errore quadratico medio" | Media delle differenze al quadrato tra previsioni e target; penalizza gli errori grandi in modo quadratico |
| Cross-entropy | "La loss della classificazione" | Misura la divergenza tra la distribuzione di probabilità prevista e quella vera usando $-\log(p)$ |
| Binary cross-entropy | "BCE" | Cross-entropy per due classi: $-(y \log(p) + (1-y) \log(1-p))$ |
| Label smoothing | "Ammorbidire i target" | Sostituire i target rigidi 0/1 con valori morbidi (per esempio 0.1/0.9) per evitare l'eccesso di sicurezza e migliorare la generalizzazione |
| Loss contrastiva | "Avvicina e allontana" | Una loss che apprende rappresentazioni rendendo vicine le coppie simili e lontane quelle dissimili nello spazio degli embedding |
| InfoNCE | "La loss di CLIP/SimCLR" | Cross-entropy normalizzata e scalata dalla temperatura sui punteggi di similarità; tratta l'apprendimento contrastivo come classificazione |
| Focal loss | "La soluzione per i dati sbilanciati" | Cross-entropy pesata da $(1-p_t)^\gamma$ per ridurre il peso degli esempi facili e concentrarsi su quelli difficili |
| Triplet loss | "Ancora-positivo-negativo" | Spinge l'ancora più vicina al positivo che al negativo di almeno un margine nello spazio degli embedding |
| Temperatura | "La manopola della nitidezza" | Un divisore scalare su logit/similarità che controlla quanto è piccata la distribuzione risultante; più bassa = più netta |

## Letture consigliate

- Lin et al., "Focal Loss for Dense Object Detection" (2017) -- ha introdotto la focal loss per gestire lo sbilanciamento estremo delle classi nel rilevamento di oggetti (RetinaNet)
- Chen et al., "A Simple Framework for Contrastive Learning of Visual Representations" (SimCLR, 2020) -- ha definito la pipeline moderna di apprendimento contrastivo con la loss NT-Xent
- Szegedy et al., "Rethinking the Inception Architecture" (2016) -- ha introdotto il label smoothing come tecnica di regolarizzazione, oggi standard nella maggior parte dei modelli grandi
- Hinton et al., "Distilling the Knowledge in a Neural Network" (2015) -- distillazione della conoscenza con target morbidi e divergenza KL, fondamentale per la compressione dei modelli
