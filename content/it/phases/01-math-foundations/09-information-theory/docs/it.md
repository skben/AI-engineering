# Teoria dell'informazione

> La teoria dell'informazione misura la sorpresa. Le funzioni di loss sono costruite su di essa.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lesson 06 (Probability)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Calcolare da zero entropia, cross-entropy e divergenza KL e spiegare la loro relazione
- Ricavare perché minimizzare la loss cross-entropy equivale a massimizzare la log-verosimiglianza
- Calcolare l'informazione mutua tra feature e target per ordinare le feature per importanza
- Spiegare la perplexity come la dimensione effettiva del vocabolario tra cui sceglie un modello linguistico

## Il problema

Chiami `CrossEntropyLoss()` in ogni modello di classificazione che addestri. Vedi "perplexity" in ogni paper sui modelli linguistici. Leggi della divergenza KL nei VAE, nella distillazione e nel RLHF. Non sono concetti scollegati. Sono tutti la stessa idea con cappelli diversi.

La teoria dell'informazione ti dà il linguaggio per ragionare su incertezza, compressione e predizione. Claude Shannon la inventò nel 1948 per risolvere problemi di comunicazione. A quanto pare, addestrare una rete neurale è un problema di comunicazione: il modello cerca di trasmettere l'etichetta corretta attraverso un canale rumoroso di pesi appresi.

Questa lezione costruisce ogni formula da zero, così vedi da dove vengono e perché funzionano.

## Il concetto

### Contenuto informativo (sorpresa)

Quando accade qualcosa di improbabile, porta più informazione. Una moneta che esce testa? Non è sorprendente. Una vincita alla lotteria? Molto sorprendente.

Il contenuto informativo di un evento con probabilità $p$ è:

```math
I(x) = -\log(p(x))
```

Usare il logaritmo in base 2 dà i bit. Usare il logaritmo naturale dà i nat. Stessa idea, unità diverse.

```
Event              Probability    Surprise (bits)
Fair coin heads    0.5            1.0
Rolling a 6        0.167          2.58
1-in-1000 event    0.001          9.97
Certain event      1.0            0.0
```

Gli eventi certi portano informazione zero. Sapevi già che sarebbero accaduti.

### Entropia (sorpresa media)

L'entropia è la sorpresa attesa su tutti i possibili esiti di una distribuzione.

```math
H(P) = -\sum_{x} p(x) \log(p(x))
```

Una moneta equa ha l'entropia massima per una variabile binaria: 1 bit. Una moneta truccata (99% testa) ha entropia bassa: 0.08 bit. Sai già cosa succederà, quindi ogni lancio ti dice quasi nulla.

```math
\begin{aligned}
\text{Fair coin:} \quad & H = -(0.5 \log_2(0.5) + 0.5 \log_2(0.5)) = 1.0 \text{ bit} \\
\text{Biased coin:} \quad & H = -(0.99 \log_2(0.99) + 0.01 \log_2(0.01)) = 0.08 \text{ bits}
\end{aligned}
```

L'entropia misura l'incertezza irriducibile di una distribuzione. Non puoi comprimere al di sotto di essa.

### Cross-entropy (la funzione di loss che usi ogni giorno)

La cross-entropy misura la sorpresa media quando usi la distribuzione $Q$ per codificare eventi che in realtà provengono dalla distribuzione $P$.

```math
H(P, Q) = -\sum_{x} p(x) \log(q(x))
```

$P$ è la distribuzione vera (le etichette). $Q$ sono le predizioni del tuo modello. Se $Q$ coincide perfettamente con $P$, la cross-entropy è uguale all'entropia. Qualsiasi discrepanza la fa aumentare.

Nella classificazione, $P$ è un vettore one-hot (la classe vera ha probabilità 1, tutto il resto 0). Questo semplifica la cross-entropy in:

```math
H(P, Q) = -\log(q(\text{true\_class}))
```

Questa è l'intera formula della loss cross-entropy per la classificazione. Massimizza la probabilità predetta della classe corretta.

### Divergenza KL (distanza tra distribuzioni)

La divergenza KL misura quanta sorpresa in più ottieni usando $Q$ invece di $P$.

```math
\begin{aligned}
D_{KL}(P \,\|\, Q) &= \sum_{x} p(x) \log(p(x) / q(x)) \\
&= H(P, Q) - H(P)
\end{aligned}
```

La cross-entropy è l'entropia più la divergenza KL. Poiché l'entropia della distribuzione vera è costante durante l'addestramento, minimizzare la cross-entropy equivale a minimizzare la divergenza KL. Stai spingendo la distribuzione del tuo modello verso la distribuzione vera.

La divergenza KL non è simmetrica: $D_{KL}(P \Vert Q) \ne D_{KL}(Q \Vert P)$. Non è una vera metrica di distanza.

### Informazione mutua

L'informazione mutua misura quanto sapere una variabile ti dice su un'altra.

```math
\begin{aligned}
I(X; Y) &= H(X) - H(X \mid Y) \\
&= H(X) + H(Y) - H(X, Y)
\end{aligned}
```

Se $X$ e $Y$ sono indipendenti, l'informazione mutua è zero. Conoscere una non ti dice nulla sull'altra. Se sono perfettamente correlate, l'informazione mutua è uguale all'entropia di una delle due variabili.

Nella selezione delle feature, un'alta informazione mutua tra una feature e il target significa che la feature è utile. Una bassa informazione mutua significa che è rumore.

### Entropia condizionata

$H(Y \mid X)$ misura quanta incertezza resta su $Y$ dopo aver osservato $X$.

```math
H(Y \mid X) = H(X,Y) - H(X)
```

Due estremi:
- Se $X$ determina completamente $Y$, allora $H(Y \mid X) = 0$. Conoscere $X$ elimina ogni incertezza su $Y$. Esempio: $X$ = temperatura in gradi Celsius, $Y$ = temperatura in gradi Fahrenheit.
- Se $X$ non ti dice nulla su $Y$, allora $H(Y \mid X) = H(Y)$. Conoscere $X$ non riduce affatto la tua incertezza. Esempio: $X$ = lancio di una moneta, $Y$ = il meteo di domani.

L'entropia condizionata è sempre non negativa e non supera mai $H(Y)$:

```math
0 \le H(Y \mid X) \le H(Y)
```

Nel machine learning l'entropia condizionata compare negli alberi decisionali. A ogni divisione, l'algoritmo sceglie la feature $X$ che minimizza $H(Y \mid X)$, cioè la feature che rimuove più incertezza sull'etichetta $Y$.

### Entropia congiunta

$H(X,Y)$ è l'entropia della distribuzione congiunta di $X$ e $Y$ insieme.

```math
H(X,Y) = -\sum_{x} \sum_{y} p(x,y) \log(p(x,y))
```

Proprietà chiave:

```math
H(X,Y) \le H(X) + H(Y)
```

L'uguaglianza vale quando $X$ e $Y$ sono indipendenti. Se condividono informazione, l'entropia congiunta è minore della somma delle entropie individuali. L'entropia "mancante" è esattamente l'informazione mutua.

```mermaid
graph TD
    subgraph "Information Venn Diagram"
        direction LR
        HX["H(X)"]
        HY["H(Y)"]
        MI["I(X;Y)<br/>Mutual<br/>Information"]
        HXgY["H(X|Y)<br/>= H(X) - I(X;Y)"]
        HYgX["H(Y|X)<br/>= H(Y) - I(X;Y)"]
        HXY["H(X,Y) = H(X) + H(Y) - I(X;Y)"]
    end

    HXgY --- MI
    MI --- HYgX
    HX -.- HXgY
    HX -.- MI
    HY -.- MI
    HY -.- HYgX
    HXY -.- HXgY
    HXY -.- MI
    HXY -.- HYgX
```

Le relazioni:
- $H(X,Y) = H(X) + H(Y \mid X) = H(Y) + H(X \mid Y)$
- $I(X;Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X)$
- $H(X,Y) = H(X) + H(Y) - I(X;Y)$

### Informazione mutua (approfondimento)

L'informazione mutua $I(X;Y)$ quantifica quanto conoscere una variabile riduce l'incertezza sull'altra.

```math
\begin{aligned}
I(X;Y) &= H(X) - H(X \mid Y) \\
&= H(Y) - H(Y \mid X) \\
&= H(X) + H(Y) - H(X,Y) \\
&= \sum_{x} \sum_{y} p(x,y) \log\left(\frac{p(x,y)}{p(x) \, p(y)}\right)
\end{aligned}
```

Proprietà:
- $I(X;Y) \ge 0$ sempre. Osservare qualcosa non ti fa mai perdere informazione.
- $I(X;Y) = 0$ se e solo se $X$ e $Y$ sono indipendenti.
- $I(X;Y) = I(Y;X)$. È simmetrica, a differenza della divergenza KL.
- $I(X;X) = H(X)$. Una variabile condivide tutta la sua informazione con se stessa.

**Informazione mutua per la selezione delle feature.** Nel ML vuoi feature informative sul target. L'informazione mutua ti dà un modo fondato per ordinare le feature:

1. Per ogni feature $X_i$, calcola $I(X_i; Y)$ dove $Y$ è la variabile target.
2. Ordina le feature in base al punteggio di MI.
3. Tieni le prime $k$ feature.

Funziona per qualsiasi relazione tra feature e target: lineare, non lineare, monotona o no. La correlazione di Pearson coglie solo le relazioni lineari. La MI coglie qualsiasi dipendenza, ma con dati finiti la sua stima richiede abbastanza campioni e una discretizzazione sensata.

| Metodo | Rileva | Costo computazionale | Gestisce le categoriche? |
|--------|---------|-------------------|---------------------|
| Correlazione di Pearson | Relazioni lineari | $O(n)$ | No |
| Correlazione di Spearman | Relazioni monotone | $O(n \log n)$ | No |
| Informazione mutua | Qualsiasi dipendenza statistica | $O(n \log n)$ con discretizzazione | Sì |

### Label smoothing e cross-entropy

La classificazione standard usa target rigidi (hard): [0, 0, 1, 0]. La classe vera ottiene probabilità 1, tutto il resto 0. Il label smoothing li sostituisce con target morbidi (soft):

```math
\text{soft\_target} = (1 - \epsilon) \cdot \text{hard\_target} + \epsilon / \text{num\_classes}
```

Con $\epsilon = 0.1$ e 4 classi:
- Target rigido:  [0, 0, 1, 0]
- Target morbido:  [0.025, 0.025, 0.925, 0.025]

Dal punto di vista della teoria dell'informazione, il label smoothing aumenta l'entropia della distribuzione target. I target one-hot rigidi hanno entropia 0: non c'è incertezza. I target morbidi hanno entropia positiva.

Perché aiuta:
- Impedisce al modello di spingere i logit verso valori estremi (servirebbero logit infiniti per far coincidere perfettamente un target one-hot con la cross-entropy)
- Agisce come regolarizzazione: il modello non può essere sicuro al 100%
- Migliora la calibrazione: le probabilità predette riflettono meglio l'incertezza reale
- Riduce il divario tra il comportamento in addestramento e quello in inferenza

La loss cross-entropy con label smoothing diventa:

```math
L = (1 - \epsilon) \cdot \text{CE}(\text{hard\_target}, \text{prediction}) + \epsilon \cdot H_{\text{uniform}}(\text{prediction})
```

Il secondo termine penalizza le predizioni lontane dall'uniforme: una regolarizzazione diretta sulla confidenza.

### Perché la cross-entropy è LA loss per la classificazione

Tre prospettive, stessa conclusione.

**Punto di vista della teoria dell'informazione.** La cross-entropy misura quanti bit sprechi usando la distribuzione del tuo modello invece di quella vera. Minimizzarla rende il tuo modello il codificatore più efficiente della realtà.

**Punto di vista della massima verosimiglianza.** Per $N$ campioni di addestramento con classi vere $y_i$:

```math
\begin{aligned}
\text{Likelihood} &= \prod_i q(y_i) \\
\text{Log-likelihood} &= \sum_i \log(q(y_i)) \\
\text{Negative log-likelihood} &= -\sum_i \log(q(y_i))
\end{aligned}
```

L'ultima riga è la loss cross-entropy. Minimizzare la cross-entropy = massimizzare la verosimiglianza dei dati di addestramento sotto il tuo modello.

**Punto di vista del gradiente.** Il gradiente della cross-entropy rispetto ai logit è semplicemente (predetto - vero). Pulito, stabile e veloce da calcolare. Per questo si abbina perfettamente alla softmax.

### Bit vs nat

L'unica differenza è la base del logaritmo.

```
log base 2   -> bits      (information theory tradition)
log base e   -> nats      (machine learning convention)
log base 10  -> hartleys  (rarely used)
```

1 nat = $1/\ln(2)$ bit = 1.4427 bit. PyTorch e TensorFlow usano per impostazione predefinita il logaritmo naturale (nat).

### Perplexity

La perplexity è l'esponenziale della cross-entropy. Ti dice il numero effettivo di scelte equiprobabili tra cui il modello è incerto.

```math
\begin{aligned}
\text{Perplexity} &= 2^{H(P,Q)} \quad \text{(if using bits)} \\
\text{Perplexity} &= e^{H(P,Q)} \quad \text{(if using nats)}
\end{aligned}
```

Un modello linguistico con perplexity 50 è, in media, confuso come se dovesse scegliere in modo uniforme tra 50 possibili token successivi. Più basso è meglio.

GPT-2 ha raggiunto una perplexity di ~30 sui benchmark comuni. I modelli moderni sono a una sola cifra per i domini ben rappresentati.

```figure
entropy-kl
```

## Costruiscilo

### Passo 1: contenuto informativo ed entropia

```python
import math

def information_content(p, base=2):
    if p <= 0 or p > 1:
        return float('inf') if p <= 0 else 0.0
    return -math.log(p) / math.log(base)

def entropy(probs, base=2):
    return sum(
        p * information_content(p, base)
        for p in probs if p > 0
    )

fair_coin = [0.5, 0.5]
biased_coin = [0.99, 0.01]
fair_die = [1/6] * 6

print(f"Fair coin entropy:   {entropy(fair_coin):.4f} bits")
print(f"Biased coin entropy: {entropy(biased_coin):.4f} bits")
print(f"Fair die entropy:    {entropy(fair_die):.4f} bits")
```

### Passo 2: cross-entropy e divergenza KL

```python
def cross_entropy(p, q, base=2):
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0:
            if qi <= 0:
                return float('inf')
            total += pi * (-math.log(qi) / math.log(base))
    return total

def kl_divergence(p, q, base=2):
    return cross_entropy(p, q, base) - entropy(p, base)

true_dist = [0.7, 0.2, 0.1]
good_model = [0.6, 0.25, 0.15]
bad_model = [0.1, 0.1, 0.8]

print(f"Entropy of true dist:     {entropy(true_dist):.4f} bits")
print(f"CE (good model):          {cross_entropy(true_dist, good_model):.4f} bits")
print(f"CE (bad model):           {cross_entropy(true_dist, bad_model):.4f} bits")
print(f"KL divergence (good):     {kl_divergence(true_dist, good_model):.4f} bits")
print(f"KL divergence (bad):      {kl_divergence(true_dist, bad_model):.4f} bits")
```

### Passo 3: la cross-entropy come loss di classificazione

```python
def softmax(logits):
    max_logit = max(logits)
    exps = [math.exp(z - max_logit) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def cross_entropy_loss(true_class, logits):
    probs = softmax(logits)
    return -math.log(probs[true_class])

logits = [2.0, 1.0, 0.1]
true_class = 0

probs = softmax(logits)
loss = cross_entropy_loss(true_class, logits)

print(f"Logits:      {logits}")
print(f"Softmax:     {[f'{p:.4f}' for p in probs]}")
print(f"True class:  {true_class}")
print(f"Loss:        {loss:.4f} nats")
print(f"Perplexity:  {math.exp(loss):.2f}")
```

### Passo 4: la cross-entropy è uguale alla log-verosimiglianza negativa

```python
import random

random.seed(42)

n_samples = 1000
n_classes = 3
true_labels = [random.randint(0, n_classes - 1) for _ in range(n_samples)]
model_logits = [[random.gauss(0, 1) for _ in range(n_classes)] for _ in range(n_samples)]

ce_loss = sum(
    cross_entropy_loss(label, logits)
    for label, logits in zip(true_labels, model_logits)
) / n_samples

nll = -sum(
    math.log(softmax(logits)[label])
    for label, logits in zip(true_labels, model_logits)
) / n_samples

print(f"Cross-entropy loss:      {ce_loss:.6f}")
print(f"Negative log-likelihood: {nll:.6f}")
print(f"Difference:              {abs(ce_loss - nll):.2e}")
```

### Passo 5: informazione mutua

```python
def mutual_information(joint_probs, base=2):
    rows = len(joint_probs)
    cols = len(joint_probs[0])

    margin_x = [sum(joint_probs[i][j] for j in range(cols)) for i in range(rows)]
    margin_y = [sum(joint_probs[i][j] for i in range(rows)) for j in range(cols)]

    mi = 0.0
    for i in range(rows):
        for j in range(cols):
            pxy = joint_probs[i][j]
            if pxy > 0:
                mi += pxy * math.log(pxy / (margin_x[i] * margin_y[j])) / math.log(base)
    return mi

independent = [[0.25, 0.25], [0.25, 0.25]]
dependent = [[0.45, 0.05], [0.05, 0.45]]

print(f"MI (independent): {mutual_information(independent):.4f} bits")
print(f"MI (dependent):   {mutual_information(dependent):.4f} bits")
```

## Usalo

Gli stessi concetti con NumPy, nel modo in cui li userai nella pratica:

```python
import numpy as np

def np_entropy(p):
    p = np.asarray(p, dtype=float)
    mask = p > 0
    result = np.zeros_like(p)
    result[mask] = p[mask] * np.log(p[mask])
    return -result.sum()

def np_cross_entropy(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    mask = p > 0
    return -(p[mask] * np.log(q[mask])).sum()

def np_kl_divergence(p, q):
    return np_cross_entropy(p, q) - np_entropy(p)

true = np.array([0.7, 0.2, 0.1])
pred = np.array([0.6, 0.25, 0.15])
print(f"Entropy:    {np_entropy(true):.4f} nats")
print(f"Cross-ent:  {np_cross_entropy(true, pred):.4f} nats")
print(f"KL div:     {np_kl_divergence(true, pred):.4f} nats")
```

Hai costruito da zero ciò che `torch.nn.CrossEntropyLoss()` fa internamente. Ora sai perché la loss scende durante l'addestramento: la distribuzione predetta dal tuo modello si avvicina alla distribuzione vera, misurata in nat di informazione sprecata.

## Esercizi

1. Calcola l'entropia dell'alfabeto inglese assumendo una distribuzione uniforme (26 lettere). Poi stimala usando le frequenze reali delle lettere. Quale è più alta e perché?

2. Un modello produce i logit [5.0, 2.0, 0.5] per un campione con classe vera 1. Calcola a mano la loss cross-entropy, poi verificala con la tua funzione `cross_entropy_loss`. Quali logit darebbero loss zero?

3. Mostra che la divergenza KL non è simmetrica. Scegli due distribuzioni $P$ e $Q$ e calcola $D_{KL}(P \Vert Q)$ e $D_{KL}(Q \Vert P)$. Spiega perché differiscono.

4. Costruisci una funzione che calcola la perplexity per una sequenza di predizioni di token. Data una lista di coppie (true_token_index, predicted_logits), restituisci la perplexity della sequenza.

### Suggerimenti

**Esercizio 1.** Chiama `entropy` con 26 probabilità uguali; il risultato deve essere $\log_2 26 \approx 4.70$ bit. Le frequenze reali delle lettere non sono uniformi, quindi l'entropia con esse deve essere più bassa.

**Esercizio 2.** Calcola la `softmax` dei logit, poi $-\ln$ della probabilità all'indice 1, e confronta con `cross_entropy_loss(1, logits)`; entrambi devono essere vicini a 3.06. La loss si avvicina a 0 solo quando il logit della classe 1 è molto più grande degli altri due.

**Esercizio 3.** Usa due piccole distribuzioni con forme diverse, per esempio $P = [0.9, 0.1]$ e $Q = [0.5, 0.5]$, e chiama `kl_divergence` in entrambi gli ordini. I due valori devono differire, perché ogni direzione pesa il rapporto logaritmico con una distribuzione diversa.

**Esercizio 4.** Per ogni coppia calcola `cross_entropy_loss(true_token_index, predicted_logits)`, fai la media e passala a `perplexity`. Verifica con logit uniformi su $V$ token: la perplexity deve essere $V$.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Contenuto informativo | "Sorpresa" | Il numero di bit (o nat) necessari per codificare un evento: $-\log(p)$ |
| Entropia | "Casualità" | La sorpresa media su tutti gli esiti di una distribuzione. Misura l'incertezza irriducibile. |
| Cross-entropy | "La funzione di loss" | Sorpresa media quando si usa la distribuzione del modello $Q$ per codificare eventi della distribuzione vera $P$. |
| Divergenza KL | "Distanza tra distribuzioni" | Bit extra sprecati usando $Q$ invece di $P$. Uguale a cross-entropy meno entropia. Non simmetrica. |
| Informazione mutua | "Quanto sono legate X e Y" | Riduzione dell'incertezza su $X$ conoscendo $Y$. Zero significa indipendenti. |
| Softmax | "Trasforma i logit in probabilità" | Esponenzia e normalizza. Mappa qualsiasi vettore a valori reali in una distribuzione di probabilità valida. |
| Perplexity | "Quanto è confuso il modello" | Esponenziale della cross-entropy. La dimensione effettiva del vocabolario tra cui il modello sceglie a ogni passo. |
| Bit | "L'unità di Shannon" | Informazione misurata con il logaritmo in base 2. Un bit risolve il lancio di una moneta equa. |
| Nat | "L'unità del ML" | Informazione misurata con il logaritmo naturale. Usata di default da PyTorch e TensorFlow. |
| Log-verosimiglianza negativa | "Loss NLL" | Identica alla loss cross-entropy per etichette one-hot. Minimizzarla massimizza la probabilità delle predizioni corrette. |

## Letture consigliate

- [Shannon 1948: A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) - il paper originale, ancora leggibile
- [Visual Information Theory (Chris Olah)](https://colah.github.io/posts/2015-09-Visual-Information/) - la migliore spiegazione visiva di entropia e divergenza KL
- [PyTorch CrossEntropyLoss docs](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) - come il framework implementa ciò che hai appena costruito
