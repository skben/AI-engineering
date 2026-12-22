# CNN: da LeNet a ResNet

> Ogni grande CNN degli ultimi trent'anni è la stessa ricetta convoluzione–non linearità–downsampling con una sola idea nuova aggiunta. Impara le idee in ordine.

**Type:** Learn + Build
**Languages:** Python
**Prerequisites:** Phase 3 Lesson 11 (PyTorch), Phase 4 Lesson 01 (Image Fundamentals), Phase 4 Lesson 02 (Convolutions from Scratch)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Ripercorrere la linea architetturale LeNet-5 -> AlexNet -> VGG -> Inception -> ResNet e indicare l'unica idea nuova portata da ciascuna famiglia
- Implementare in PyTorch LeNet-5, un blocco in stile VGG e un BasicBlock di ResNet, ciascuno in meno di 40 righe
- Spiegare perché le connessioni residuali trasformano una rete da 1,000 layer da non addestrabile a stato dell'arte
- Leggere un backbone moderno (ResNet-18, ResNet-50) e prevederne shape di output, campo recettivo e numero di parametri prima di guardare il sorgente

## Il problema

Nel 2011 il miglior classificatore su ImageNet otteneva circa il 74% di accuratezza top-5. Nel 2012 AlexNet ha ottenuto l'85%. Nel 2015 ResNet ha ottenuto il 96%. Nessun nuovo dato. Nessuna nuova generazione di GPU. I miglioramenti sono venuti da idee architetturali. Un ingegnere della visione deve sapere quale idea viene da quale paper, perché ogni backbone che metterai in produzione nel 2026 è una ricombinazione di quegli stessi pezzi. E perché le idee continuano a migrare: le convoluzioni raggruppate sono passate dalle CNN ai transformer, le connessioni residuali sono passate da ResNet a ogni LLM esistente, la batch normalization vive nei modelli di diffusione.

Studiare queste reti in ordine ti immunizza anche da un errore comune: usare il modello più grande disponibile quando una rete della taglia di LeNet risolverebbe il problema. MNIST non ha bisogno di una ResNet. Conoscere la curva di scaling di ogni famiglia ti dice dove posizionarti su di essa.

## Il concetto

### Le quattro idee che hanno cambiato la visione

```mermaid
timeline
    title Four ideas, four families
    1998 : LeNet-5 : Conv + pool + FC for digits, trained on CPU, 60k params
    2012 : AlexNet : Deeper + ReLU + dropout + two GPUs, won ImageNet by 10 points
    2014 : VGG / Inception : 3x3 stacks (VGG), parallel filter sizes (Inception)
    2015 : ResNet : Identity skip connections unlock 100+ layer training
```

Nient'altro nella visione classica è contato quanto questi quattro salti.

### LeNet-5 (1998)

Il riconoscitore di cifre di Yann LeCun. 60,000 parametri. Due blocchi conv-pool, due layer completamente connessi, attivazioni tanh. Ha definito il modello che ogni CNN eredita:

```
input (1, 32, 32)
  conv 5x5 -> (6, 28, 28)
  avg pool 2x2 -> (6, 14, 14)
  conv 5x5 -> (16, 10, 10)
  avg pool 2x2 -> (16, 5, 5)
  flatten -> 400
  dense -> 120
  dense -> 84
  dense -> 10
```

Tutto ciò che il mondo moderno chiama CNN, cioè convoluzioni e downsampling alternati che alimentano una piccola testa di classificazione, è LeNet con più layer, canali più grandi e attivazioni migliori.

### AlexNet (2012)

Tre cambiamenti che insieme hanno sbaragliato ImageNet:

1. **ReLU** al posto di tanh. I gradienti smettono di svanire. L'addestramento è sei volte più veloce.
2. **Dropout** nella testa completamente connessa. La regolarizzazione diventa un layer, non un trucco.
3. **Profondità e larghezza**. Cinque layer convoluzionali, tre layer densi, 60M parametri, addestrati su due GPU con il modello diviso tra di esse.

La Figura 2 del paper mostra ancora la divisione sulle GPU come due flussi paralleli. Quel parallelismo era un ripiego hardware, non un'intuizione architetturale, ma le tre idee sopra sono ancora in ogni modello che usi.

### VGG (2014)

VGG si è chiesta: cosa succede se usi solo convoluzioni 3x3 e vai in profondità?

```
stack:   conv 3x3 -> conv 3x3 -> pool 2x2
repeat:  16 or 19 conv layers
```

Due convoluzioni 3x3 vedono la stessa area di input 5x5 di una convoluzione 5x5, ma con meno parametri ($2 \cdot 9 \cdot C^2 = 18C^2$ contro $25 \cdot C^2$) e una ReLU in più nel mezzo. VGG ha trasformato questa osservazione in un'intera architettura. La semplicità, un solo tipo di blocco ripetuto, l'ha resa il punto di riferimento per tutto ciò che è venuto dopo.

Costo: 138M parametri, lenta da addestrare, costosa in inferenza.

### Inception (2014, nello stesso anno)

La risposta di Google a "che dimensione di kernel dovrei usare?" è stata: tutte, in parallelo.

```mermaid
flowchart LR
    IN["Input feature map"] --> A["1x1 conv"]
    IN --> B["3x3 conv"]
    IN --> C["5x5 conv"]
    IN --> D["3x3 max pool"]
    A --> CAT["Concatenate<br/>along channel axis"]
    B --> CAT
    C --> CAT
    D --> CAT
    CAT --> OUT["Next block"]

    style IN fill:#dbeafe,stroke:#2563eb
    style CAT fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

Ogni ramo si specializza (1x1 per mescolare i canali, 3x3 per la texture locale, 5x5 per pattern più grandi, pooling per feature invarianti allo spostamento) e la concatenazione permette al layer successivo di scegliere il ramo utile. Inception v1 usava convoluzioni 1x1 dentro ogni ramo come collo di bottiglia per tenere sotto controllo il numero di parametri.

### Il problema della degradazione

Nel 2015 VGG-19 funzionava e VGG-32 no. La profondità avrebbe dovuto aiutare, ma oltre i ~20 layer sia la loss di addestramento sia quella di test peggioravano. Non è overfitting. È l'ottimizzatore che non riesce a trovare pesi utili perché i gradienti si riducono in modo moltiplicativo a ogni layer.

```
Plain deep network:
  y = f_L( f_{L-1}( ... f_1(x) ... ) )

Gradient wrt early layer:
  dL/dW_1 = dL/dy * df_L/df_{L-1} * ... * df_2/df_1 * df_1/dW_1

Each multiplicative term has magnitude roughly (weight magnitude) * (activation gain).
Stack 100 of them with gains < 1 and the gradient is effectively zero.
```

VGG funzionava a 19 layer perché la batch norm (pubblicata nello stesso periodo) manteneva le attivazioni ben scalate. Ma nemmeno la batch norm poteva salvare una profondità oltre i 30 layer circa.

### ResNet (2015)

He, Zhang, Ren e Sun hanno proposto un unico cambiamento che ha risolto tutto:

```math
\begin{aligned}
\text{standard block:} \quad & y = F(x) \\
\text{residual block:} \quad & y = F(x) + x
\end{aligned}
```

Il `+ x` significa che il layer può sempre scegliere di non fare nulla portando `F(x)` a zero. Una ResNet da 1,000 layer è ora al peggio tanto brava quanto una rete a 1 layer, perché ogni blocco in più ha una via di fuga banale. Con questa garanzia l'ottimizzatore è disposto a rendere ogni blocco *leggermente* utile, e "leggermente utile", impilato 100 volte, è stato dell'arte.

```mermaid
flowchart LR
    X["Input x"] --> F["F(x)<br/>conv + BN + ReLU<br/>conv + BN"]
    X -.->|identity skip| PLUS(["+"])
    F --> PLUS
    PLUS --> RELU["ReLU"]
    RELU --> OUT["y"]

    style X fill:#dbeafe,stroke:#2563eb
    style PLUS fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

Due varianti del blocco compaiono ovunque:

- **BasicBlock** (ResNet-18, ResNet-34): due convoluzioni 3x3, con skip attorno a entrambe.
- **Bottleneck** (ResNet-50, -101, -152): 1x1 in giù, 3x3 al centro, 1x1 in su, con skip attorno al trio. Più economico quando i canali sono tanti.

Quando lo skip deve attraversare un downsample (stride=2), il percorso identità viene sostituito da una convoluzione 1x1 con stride=2 per far combaciare le shape.

### Perché i residui contano oltre la visione

L'idea non riguardava davvero la classificazione di immagini. Serviva a trasformare le reti profonde da "incrocia le dita e spera che i gradienti sopravvivano" in uno strumento ingegneristico affidabile e scalabile. Ogni transformer di cui leggerai nella prossima fase ha esattamente la stessa connessione skip in ogni blocco. Senza ResNet non esisterebbe GPT.

```figure
pooling
```

## Costruiscilo

### Passo 1: LeNet-5

Una LeNet minimale e fedele. Attivazioni tanh, average pooling. L'unica concessione alla modernità è che a valle usiamo `nn.CrossEntropyLoss` invece delle connessioni gaussiane originali.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LeNet5(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool = nn.AvgPool2d(2)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(torch.tanh(self.conv1(x)))
        x = self.pool(torch.tanh(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)

net = LeNet5()
x = torch.randn(1, 1, 32, 32)
print(f"output: {net(x).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
```

Output atteso: `output: torch.Size([1, 10])`, `params: 61,706`. Questo è l'intero classificatore di cifre che ha dato inizio alla visione moderna.

### Passo 2: un blocco VGG

Un blocco riutilizzabile: due convoluzioni 3x3, ReLU, batch norm, max pool.

```python
class VGGBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return self.pool(x)

class MiniVGG(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stack = nn.Sequential(
            VGGBlock(3, 32),
            VGGBlock(32, 64),
            VGGBlock(64, 128),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.head(self.stack(x))

net = MiniVGG()
x = torch.randn(1, 3, 32, 32)
print(f"output: {net(x).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
```

Tre blocchi VGG su un input della taglia di CIFAR, un pooling adattivo, un layer lineare. ~290k parametri. Abbastanza per CIFAR-10.

### Passo 3: un BasicBlock di ResNet

Il blocco fondamentale di ResNet-18 e ResNet-34.

```python
class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)
```

`bias=False` sui layer convoluzionali è una convenzione legata alla batch norm: il parametro beta della BN gestisce già il bias, quindi portarsi dietro anche il bias della convoluzione è uno spreco. Lo `shortcut` ha bisogno di una vera convoluzione solo quando cambiano stride o numero di canali; altrimenti è un'identità che non fa nulla.

### Passo 4: una piccola ResNet

Impila quattro gruppi di BasicBlock per ottenere una ResNet funzionante per input della taglia di CIFAR.

```python
class TinyResNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_group(32, 32, num_blocks=2, stride=1)
        self.layer2 = self._make_group(32, 64, num_blocks=2, stride=2)
        self.layer3 = self._make_group(64, 128, num_blocks=2, stride=2)
        self.layer4 = self._make_group(128, 256, num_blocks=2, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )

    def _make_group(self, in_c, out_c, num_blocks, stride):
        blocks = [BasicBlock(in_c, out_c, stride=stride)]
        for _ in range(num_blocks - 1):
            blocks.append(BasicBlock(out_c, out_c, stride=1))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.head(x)

net = TinyResNet()
x = torch.randn(1, 3, 32, 32)
print(f"output: {net(x).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
```

Quattro gruppi da due blocchi ciascuno. Stride 2 all'inizio dei gruppi 2, 3, 4. Il numero di canali raddoppia a ogni downsample. Circa 2.8M parametri. È la ricetta standard che scala pulita fino a ResNet-152.

### Passo 5: confrontare l'efficienza parametri-feature

Fai passare lo stesso input in tutte e tre le reti e confronta il numero di parametri.

```python
def summary(name, net, x):
    y = net(x)
    params = sum(p.numel() for p in net.parameters())
    print(f"{name:12s}  input {tuple(x.shape)} -> output {tuple(y.shape)}  params {params:>10,}")

x = torch.randn(1, 3, 32, 32)
summary("LeNet5",     LeNet5(),       torch.randn(1, 1, 32, 32))
summary("MiniVGG",    MiniVGG(),      x)
summary("TinyResNet", TinyResNet(),   x)
```

Tre modelli, tre epoche, tre ordini di grandezza nel numero di parametri. Per l'accuratezza su CIFAR-10, dopo qualche epoch di addestramento ti serve all'incirca: LeNet 60%, MiniVGG 89%, TinyResNet 93%.

## Usalo

`torchvision.models` ti offre versioni preaddestrate di tutto quanto sopra. La firma di chiamata è identica tra le famiglie, ed è proprio questo il senso dell'astrazione di backbone.

```python
from torchvision.models import resnet18, ResNet18_Weights, vgg16, VGG16_Weights

r18 = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
r18.eval()

print(f"ResNet-18 params: {sum(p.numel() for p in r18.parameters()):,}")
print(r18.layer1[0])
print()

v16 = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
v16.eval()
print(f"VGG-16   params: {sum(p.numel() for p in v16.parameters()):,}")
```

ResNet-18 ha 11.7M parametri. VGG-16 ne ha 138M. Accuratezza top-1 su ImageNet simile (69.8% contro 71.6%). Le connessioni residuali ti fanno guadagnare un'efficienza nei parametri di 12 volte. Per questo le varianti di ResNet hanno dominato dal 2016 fino all'arrivo di ViT nel 2021, e dominano ancora nei deploy reali dove il vincolo è il calcolo.

Per il transfer learning la ricetta è sempre la stessa: carica il modello preaddestrato, congela il backbone, sostituisci la testa di classificazione.

```python
for p in r18.parameters():
    p.requires_grad = False
r18.fc = nn.Linear(r18.fc.in_features, 10)
```

Tre righe. Ora hai un classificatore CIFAR a 10 classi che eredita le rappresentazioni pagate da ImageNet.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-backbone-selector.md` — un prompt che sceglie la giusta famiglia di CNN (LeNet/VGG/ResNet/MobileNet/ConvNeXt) in base a compito, dimensione del dataset e budget di calcolo.
- `outputs/skill-residual-block-reviewer.md` — una skill che legge un module PyTorch e segnala errori nelle connessioni skip (shortcut mancante nel cambio di stride, ordine di attivazione dello shortcut, posizione della BN rispetto alla somma).

## Esercizi

1. **(Facile)** Conta a mano i parametri di `TinyResNet` layer per layer. Confronta con `sum(p.numel() for p in net.parameters())`. Dove va la maggior parte del budget di parametri: nelle convoluzioni, nella BN o nella testa di classificazione?
2. **(Medio)** Implementa il blocco Bottleneck (1x1 -> 3x3 -> 1x1 con skip) e usalo per costruire una rete in stile ResNet-50 per CIFAR. Confronta i parametri con `TinyResNet`.
3. **(Difficile)** Rimuovi la connessione skip da `BasicBlock`, addestra per 10 epoch ciascuna una rete "plain" da 34 blocchi e una ResNet da 34 blocchi su CIFAR-10. Traccia il grafico della loss di addestramento per epoch di entrambe. Riproduci il risultato della Figura 1 di He et al., in cui la rete profonda plain converge a una loss più alta della sua gemella meno profonda.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Backbone | "Il modello" | La pila di blocchi convoluzionali che produce la feature map data in pasto alla testa del compito |
| Residual connection | "Skip connection" | `y = F(x) + x`; permette all'ottimizzatore di imparare l'identità ponendo F a zero, il che rende addestrabile una profondità arbitraria |
| BasicBlock | "Due convoluzioni 3x3 con uno skip" | Il blocco di ResNet-18/34: conv-BN-ReLU-conv-BN-somma-ReLU |
| Bottleneck | "1x1 in giù, 3x3, 1x1 in su" | Il blocco di ResNet-50/101/152; economico con tanti canali perché la 3x3 lavora su una larghezza ridotta |
| Degradation problem | "Più profondo è peggio" | Oltre i ~20 layer convoluzionali plain, sia l'errore di addestramento sia quello di test aumentano; risolto dalle connessioni residuali, non da più dati |
| Stem | "Il primo layer" | La convoluzione iniziale che converte l'input a 3 canali nella larghezza di base delle feature; di solito 7x7 con stride 2 per ImageNet, 3x3 con stride 1 per CIFAR |
| Head | "Il classificatore" | I layer dopo l'ultimo blocco del backbone: pooling adattivo, flatten, uno o più lineari |
| Transfer learning | "Pesi preaddestrati" | Caricare un backbone addestrato su ImageNet e fare fine-tuning solo della testa sul tuo compito |

## Letture consigliate

- [Deep Residual Learning for Image Recognition (He et al., 2015)](https://arxiv.org/abs/1512.03385) — il paper di ResNet; ogni figura merita di essere studiata
- [Very Deep Convolutional Networks (Simonyan & Zisserman, 2014)](https://arxiv.org/abs/1409.1556) — il paper di VGG; ancora il miglior riferimento per capire "perché 3x3"
- [ImageNet Classification with Deep CNNs (Krizhevsky et al., 2012)](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) — AlexNet; il paper che ha chiuso l'era delle feature create a mano
- [Going Deeper with Convolutions (Szegedy et al., 2014)](https://arxiv.org/abs/1409.4842) — Inception v1; l'idea dei filtri paralleli che compare ancora nei vision transformer
