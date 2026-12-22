# Probabilità e distribuzioni

> La probabilità è il linguaggio con cui l'AI esprime l'incertezza.

**Type:** Learn
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01-04
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Implementare da zero PMF e PDF per le distribuzioni di Bernoulli, categorica, di Poisson, uniforme e normale
- Calcolare valore atteso e varianza, e usare il teorema del limite centrale per spiegare perché le gaussiane sono ovunque
- Costruire le funzioni softmax e log-softmax con il trucco per la stabilità numerica (sottrarre il logit massimo)
- Calcolare la loss di cross-entropy a partire dai logit e collegarla alla log-verosimiglianza negativa

## Il problema

Un classificatore restituisce `[0.03, 0.91, 0.06]`. Un modello linguistico sceglie la parola successiva tra 50.000 candidate. Un modello di diffusione genera immagini campionando da distribuzioni apprese. In tutti questi casi c'è la probabilità all'opera.

Ogni previsione di un modello è una distribuzione di probabilità. Ogni funzione di loss misura quanto la distribuzione prevista è lontana da quella vera. Ogni passo di addestramento regola i parametri per rendere una distribuzione più simile a un'altra. Senza la probabilità non puoi leggere un solo paper di ML, fare il debug di un solo modello o capire perché la loss di addestramento è NaN.

## Il concetto

### Eventi, spazi campionari e probabilità

Lo spazio campionario $S$ è l'insieme di tutti gli esiti possibili. Un evento è un sottoinsieme dello spazio campionario. La probabilità associa a ogni evento un numero tra 0 e 1.

```
Coin flip:
  S = {H, T}
  P(H) = 0.5,  P(T) = 0.5

Single die roll:
  S = {1, 2, 3, 4, 5, 6}
  P(even) = P({2, 4, 6}) = 3/6 = 0.5
```

Tre assiomi definiscono tutta la probabilità:
1. $P(A) \ge 0$ per ogni evento $A$
2. $P(S) = 1$ (qualcosa succede sempre)
3. $P(A \text{ or } B) = P(A) + P(B)$ quando $A$ e $B$ non possono verificarsi entrambi

Tutto il resto (teorema di Bayes, valori attesi, distribuzioni) discende da queste tre regole.

### Probabilità condizionata e indipendenza

$P(A \mid B)$ è la probabilità di $A$ sapendo che $B$ si è verificato.

```
P(A|B) = P(A and B) / P(B)

Example: deck of cards
  P(King | Face card) = P(King and Face card) / P(Face card)
                      = (4/52) / (12/52)
                      = 4/12 = 1/3
```

Due eventi sono indipendenti quando conoscere l'uno non ti dice nulla sull'altro:

```math
\begin{aligned}
\text{Independent:} \quad & P(A \mid B) = P(A) \\
\text{Equivalent to:} \quad & P(A \text{ and } B) = P(A) \cdot P(B)
\end{aligned}
```

I lanci di una moneta sono indipendenti. Pescare carte senza reinserimento non lo è.

### Funzioni di massa di probabilità e funzioni di densità di probabilità

Le variabili aleatorie discrete hanno una funzione di massa di probabilità (PMF, probability mass function). Ogni esito ha una probabilità precisa, che puoi leggere direttamente.

```
PMF: P(X = k)

Fair die:
  P(X = 1) = 1/6
  P(X = 2) = 1/6
  ...
  P(X = 6) = 1/6

  Sum of all probabilities = 1
```

Le variabili aleatorie continue hanno una funzione di densità di probabilità (PDF, probability density function). La densità in un singolo punto non è una probabilità. La probabilità si ottiene integrando la densità su un intervallo.

```
PDF: f(x)

P(a <= X <= b) = integral of f(x) from a to b

f(x) can be greater than 1 (density, not probability)
integral from -inf to +inf of f(x) dx = 1
```

Nel ML questa distinzione conta. Gli output di classificazione sono PMF (scelte discrete). Gli spazi latenti dei VAE usano PDF (continue).

### Distribuzioni comuni

**Bernoulli:** una prova, due esiti. Modella la classificazione binaria.

```math
\begin{aligned}
P(X = 1) &= p \\
P(X = 0) &= 1 - p \\
\text{Mean} = p, &\quad \text{Variance} = p(1-p)
\end{aligned}
```

**Categorica:** una prova, $k$ esiti. Modella la classificazione multiclasse (output della softmax).

```math
\begin{aligned}
& P(X = i) = p_i, \quad \text{where } \textstyle\sum_i p_i = 1 \\
& \text{Example: } P(\text{cat}) = 0.7, \quad P(\text{dog}) = 0.2, \quad P(\text{bird}) = 0.1
\end{aligned}
```

**Uniforme:** tutti gli esiti sono ugualmente probabili. Si usa per l'inizializzazione casuale.

```math
\begin{aligned}
\text{Discrete:} \quad & P(X = k) = 1/n \text{ for } k \in \lbrace 1, \ldots, n \rbrace \\
\text{Continuous:} \quad & f(x) = 1/(b-a) \text{ for } x \in [a, b]
\end{aligned}
```

**Normale (gaussiana):** la curva a campana. Ha come parametri la media ($\mu$) e la varianza ($\sigma^2$).

```
f(x) = (1 / sqrt(2*pi*sigma^2)) * exp(-(x - mu)^2 / (2*sigma^2))

Standard normal: mu = 0, sigma = 1
  68% of data within 1 sigma
  95% within 2 sigma
  99.7% within 3 sigma
```

**Poisson:** conta gli eventi rari in un intervallo fissato. Modella frequenze di eventi.

```math
\begin{aligned}
P(X = k) &= \frac{\lambda^k e^{-\lambda}}{k!} \\
\text{Mean} = \lambda, &\quad \text{Variance} = \lambda
\end{aligned}
```

### Valore atteso e varianza

Il valore atteso è l'esito medio pesato.

```math
\begin{aligned}
\text{Discrete:} \quad & \mathbb{E}[X] = \sum_i x_i \, P(X = x_i) \\
\text{Continuous:} \quad & \mathbb{E}[X] = \int x \, f(x) \, dx
\end{aligned}
```

La varianza misura la dispersione attorno alla media.

```math
\begin{aligned}
\mathrm{Var}(X) &= \mathbb{E}[(X - \mathbb{E}[X])^2] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2 \\
\text{Standard deviation} &= \sqrt{\mathrm{Var}(X)}
\end{aligned}
```

Nel ML il valore atteso compare come funzione di loss (la loss media sulla distribuzione dei dati). La varianza ti dice quanto è stabile il modello. Un'alta varianza nei gradienti significa un addestramento rumoroso.

### Distribuzioni congiunte e marginali

Una distribuzione congiunta $P(X, Y)$ descrive due variabili aleatorie insieme.

Esempio di PMF congiunta ($X$ = meteo, $Y$ = ombrello):

| | $Y=0$ (niente ombrello) | $Y=1$ (ombrello) | Marginale $P(X)$ |
|---|---|---|---|
| $X=0$ (sole) | 0.40 | 0.10 | $P(X=0) = 0.50$ |
| $X=1$ (pioggia) | 0.05 | 0.45 | $P(X=1) = 0.50$ |
| **Marginale $P(Y)$** | $P(Y=0) = 0.45$ | $P(Y=1) = 0.55$ | 1.00 |

La distribuzione marginale si ottiene sommando sull'altra variabile:

```math
P(X = x) = \sum_{y} P(X = x, Y = y)
```

I totali di riga e di colonna nella tabella qui sopra sono le marginali.

### Perché la distribuzione normale compare ovunque

Il teorema del limite centrale: la media di molte variabili aleatorie indipendenti con la stessa distribuzione, una volta centrata e scalata per $\sqrt{n}$, tende a una distribuzione normale, qualunque sia la forma della distribuzione originale, purché la sua varianza sia finita. Lo stesso vale per la somma centrata e scalata.

```
Roll 1 die:  uniform distribution (flat)
Average of 2 dice:  triangular (peaked)
Average of 30 dice: nearly perfect bell curve

This works for ANY starting distribution with finite variance.
```

Ecco perché:
- Gli errori di misura sono approssimativamente normali (molte piccole sorgenti indipendenti)
- Le inizializzazioni dei pesi nelle reti neurali usano distribuzioni normali
- Il rumore del gradiente in SGD è approssimativamente normale (somma di molti gradienti dei singoli campioni)
- La distribuzione normale è la distribuzione di massima entropia per una media e una varianza date

### Log-probabilità

Le probabilità grezze creano problemi numerici. Moltiplicare tante probabilità piccole porta presto a un underflow verso zero.

```math
\begin{aligned}
P(\text{sentence}) &= P(\text{word}_1) \cdot P(\text{word}_2) \cdot \ldots \cdot P(\text{word}_n) \\
&= 0.01 \cdot 0.003 \cdot 0.02 \cdot \ldots \\
&\to 0.0 \quad \text{(underflow after } \sim 30 \text{ terms)}
\end{aligned}
```

Le log-probabilità risolvono il problema. Le moltiplicazioni diventano addizioni.

```math
\begin{aligned}
\log P(\text{sentence}) &= \log P(\text{word}_1) + \log P(\text{word}_2) + \ldots + \log P(\text{word}_n) \\
&= -4.6 + -5.8 + -3.9 + \ldots \\
&\to \text{finite number (no underflow)}
\end{aligned}
```

Regole:
- $\log(a \cdot b) = \log(a) + \log(b)$
- le log-probabilità sono sempre $\le 0$ (perché $0 < P \le 1$)
- Più negativa = meno probabile
- La loss di cross-entropy è la log-probabilità negativa della classe corretta

### La softmax come distribuzione di probabilità

Le reti neurali restituiscono score grezzi (logit). La softmax li converte in una distribuzione di probabilità valida.

```
softmax(z_i) = exp(z_i) / sum(exp(z_j) for all j)

Properties:
  - All outputs are in (0, 1)
  - All outputs sum to 1
  - Preserves relative ordering of inputs
  - exp() amplifies differences between logits
```

Il trucco della softmax: sottrai il logit massimo prima dell'esponenziale per evitare l'overflow.

```
z = [100, 101, 102]
exp(102) = overflow

z_shifted = z - max(z) = [-2, -1, 0]
exp(0) = 1  (safe)

Same result, no overflow.
```

La log-softmax combina softmax e logaritmo per la stabilità numerica. PyTorch la usa internamente per la loss di cross-entropy.

### Campionamento

Campionare significa estrarre valori casuali da una distribuzione. Nel ML:
- Il dropout campiona a caso quali neuroni azzerare
- La data augmentation campiona trasformazioni casuali
- I modelli linguistici campionano il token successivo dalla distribuzione prevista
- I modelli di diffusione campionano rumore e lo rimuovono progressivamente

Campionare da distribuzioni arbitrarie richiede tecniche come l'inverse transform sampling, il rejection sampling o il reparameterization trick (usato nei VAE).

```figure
gaussian-pdf
```

## Costruiscilo

### Passo 1: basi della probabilità

```python
import math
import random

def factorial(n):
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result

def combinations(n, k):
    return factorial(n) // (factorial(k) * factorial(n - k))

def conditional_probability(p_a_and_b, p_b):
    return p_a_and_b / p_b

p_king_given_face = conditional_probability(4/52, 12/52)
print(f"P(King | Face card) = {p_king_given_face:.4f}")
```

### Passo 2: PMF e PDF da zero

```python
def bernoulli_pmf(k, p):
    return p if k == 1 else (1 - p)

def categorical_pmf(k, probs):
    return probs[k]

def poisson_pmf(k, lam):
    return (lam ** k) * math.exp(-lam) / factorial(k)

def uniform_pdf(x, a, b):
    if a <= x <= b:
        return 1.0 / (b - a)
    return 0.0

def normal_pdf(x, mu, sigma):
    coeff = 1.0 / (sigma * math.sqrt(2 * math.pi))
    exponent = -0.5 * ((x - mu) / sigma) ** 2
    return coeff * math.exp(exponent)
```

### Passo 3: valore atteso e varianza

```python
def expected_value(values, probabilities):
    return sum(v * p for v, p in zip(values, probabilities))

def variance(values, probabilities):
    mu = expected_value(values, probabilities)
    return sum(p * (v - mu) ** 2 for v, p in zip(values, probabilities))

die_values = [1, 2, 3, 4, 5, 6]
die_probs = [1/6] * 6
mu = expected_value(die_values, die_probs)
var = variance(die_values, die_probs)
print(f"Die: E[X] = {mu:.4f}, Var(X) = {var:.4f}, SD = {var**0.5:.4f}")
```

### Passo 4: campionare dalle distribuzioni

```python
def sample_bernoulli(p, n=1):
    return [1 if random.random() < p else 0 for _ in range(n)]

def sample_categorical(probs, n=1):
    cumulative = []
    total = 0
    for p in probs:
        total += p
        cumulative.append(total)
    samples = []
    for _ in range(n):
        r = random.random()
        for i, c in enumerate(cumulative):
            if r <= c:
                samples.append(i)
                break
    return samples

def sample_normal_box_muller(mu, sigma, n=1):
    samples = []
    for _ in range(n):
        u1 = random.random()
        u2 = random.random()
        z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
        samples.append(mu + sigma * z)
    return samples
```

### Passo 5: softmax e log-probabilità

```python
def softmax(logits):
    max_logit = max(logits)
    shifted = [z - max_logit for z in logits]
    exps = [math.exp(z) for z in shifted]
    total = sum(exps)
    return [e / total for e in exps]

def log_softmax(logits):
    max_logit = max(logits)
    shifted = [z - max_logit for z in logits]
    log_sum_exp = max_logit + math.log(sum(math.exp(z) for z in shifted))
    return [z - log_sum_exp for z in logits]

def cross_entropy_loss(logits, target_index):
    log_probs = log_softmax(logits)
    return -log_probs[target_index]
```

### Passo 6: dimostrazione del teorema del limite centrale

```python
def demonstrate_clt(dist_fn, n_samples, n_averages):
    averages = []
    for _ in range(n_averages):
        samples = [dist_fn() for _ in range(n_samples)]
        averages.append(sum(samples) / len(samples))
    return averages
```

### Passo 7: visualizzazione

```python
import matplotlib.pyplot as plt

xs = [mu + sigma * (i - 500) / 100 for i in range(1001)]
ys = [normal_pdf(x, mu, sigma) for x, mu, sigma in ...]
plt.plot(xs, ys)
```

Le implementazioni complete, con tutte le visualizzazioni, sono in `code/probability.py`.

## Usalo

Con NumPy e SciPy tutto quello che hai visto sopra si riduce a una riga:

```python
import numpy as np
from scipy import stats

normal = stats.norm(loc=0, scale=1)
samples = normal.rvs(size=10000)
print(f"Mean: {np.mean(samples):.4f}, Std: {np.std(samples):.4f}")
print(f"P(X < 1.96) = {normal.cdf(1.96):.4f}")

logits = np.array([2.0, 1.0, 0.1])
from scipy.special import softmax, log_softmax
probs = softmax(logits)
log_probs = log_softmax(logits)
print(f"Softmax: {probs}")
print(f"Log-softmax: {log_probs}")
```

Hai costruito tutto questo da zero. Ora sai cosa fanno le chiamate di libreria.

## Esercizi

1. Implementa l'inverse transform sampling per la distribuzione esponenziale. Verificalo campionando 10.000 valori e confrontando l'istogramma con la PDF vera.

2. Costruisci una tabella di distribuzione congiunta per due dadi truccati. Calcola le distribuzioni marginali e verifica se i dadi sono indipendenti.

3. Calcola la loss di cross-entropy per un classificatore a 5 classi che restituisce i logit `[2.0, 0.5, -1.0, 3.0, 0.1]` quando la classe corretta è l'indice 3. Poi verifica il risultato con `nn.CrossEntropyLoss` di PyTorch.

4. Scrivi una funzione che riceve una lista di log-probabilità e restituisce la sequenza più probabile, la log-probabilità totale e la probabilità grezza equivalente. Provala con una frase di 50 parole in cui ogni parola ha probabilità 0.01.

### Suggerimenti

**Esercizio 1.** Estrai `u` da una distribuzione uniforme e restituisci $-\ln(1 - u) / \lambda$. Controlla che la media campionaria sia vicina a $1/\lambda$ e che le barre dell'istogramma seguano $\lambda e^{-\lambda x}$.

**Esercizio 2.** Riempi una tabella 6x6 in cui ogni cella è una probabilità e la somma di tutte le celle è 1, poi chiama `joint_to_marginals`. Usa `check_independence`: i dadi sono indipendenti solo se ogni cella è uguale al prodotto delle sue due marginali.

**Esercizio 3.** Applica `softmax` ai logit e prendi $-\ln$ della probabilità all'indice 3. Il risultato deve essere vicino a 0.421, il valore che `nn.CrossEntropyLoss` dà per gli stessi logit e lo stesso target.

**Esercizio 4.** Somma le log-probabilità; non moltiplicare le probabilità grezze. Per 50 parole con probabilità 0.01 il totale deve essere $50 \ln(0.01) \approx -230.26$, e la probabilità grezza è $10^{-100}$.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Spazio campionario | "Tutte le possibilità" | L'insieme $S$ di tutti gli esiti possibili di un esperimento |
| PMF | "La funzione di probabilità" | Una funzione che dà la probabilità esatta di ogni esito discreto; la somma è 1 |
| PDF | "La curva di probabilità" | Una funzione di densità per variabili continue. La integri su un intervallo per ottenere una probabilità |
| Probabilità condizionata | "Probabilità dato qualcosa" | $P(A \mid B) = P(A \text{ and } B) / P(B)$. La base del ragionamento bayesiano e del teorema di Bayes |
| Indipendenza | "Non si influenzano" | $P(A \text{ and } B) = P(A) \cdot P(B)$. Conoscere un evento non ti dice nulla sull'altro |
| Valore atteso | "La media" | La somma di tutti gli esiti pesata per la probabilità. La funzione di loss è un valore atteso |
| Varianza | "Quanto è sparpagliato" | Lo scarto quadratico atteso dalla media. Alta varianza = stime rumorose e instabili |
| Distribuzione normale | "La curva a campana" | $f(x) = (1/\sqrt{2\pi\sigma^2}) \cdot \exp(-(x-\mu)^2/(2\sigma^2))$. Compare ovunque grazie al CLT |
| Teorema del limite centrale | "Le medie diventano normali" | La media centrata e scalata di molti campioni indipendenti converge a una distribuzione normale per qualsiasi sorgente con varianza finita |
| Distribuzione congiunta | "Due variabili insieme" | $P(X, Y)$ descrive la probabilità di ogni combinazione di esiti di $X$ e $Y$ |
| Distribuzione marginale | "Somma sull'altra variabile" | $P(X) = \sum_y P(X, Y)$. Recupera la distribuzione di una variabile dalla congiunta |
| Log-probabilità | "Il logaritmo della probabilità" | $\log P(x)$. Trasforma i prodotti in somme ed evita l'underflow numerico nelle sequenze lunghe |
| Softmax | "Trasforma gli score in probabilità" | $\text{softmax}(z_i) = \exp(z_i) / \sum_j \exp(z_j)$. Mappa logit reali in una distribuzione di probabilità valida |
| Cross-entropy | "La funzione di loss" | $-\sum p_{\text{true}} \cdot \log(p_{\text{predicted}})$. Misura quanto due distribuzioni sono diverse. Più bassa è meglio |
| Logit | "Output grezzi del modello" | Score non normalizzati prima della softmax. Il nome viene dalla funzione logistica |
| Campionamento | "Estrarre valori casuali" | Generare valori secondo una distribuzione di probabilità. È così che i modelli generano l'output |

## Letture consigliate

- [3Blue1Brown: But what is the Central Limit Theorem?](https://www.youtube.com/watch?v=zeJD6dqJ5lo) - una dimostrazione visiva del perché le medie diventano normali
- [Stanford CS229 Probability Review](https://cs229.stanford.edu/section/cs229-prob.pdf) - un riferimento conciso che copre tutto quello che c'è qui e di più
- [The Log-Sum-Exp Trick](https://gregorygundersen.com/blog/2020/02/09/log-sum-exp/) - perché la stabilità numerica conta e come ottenerla
