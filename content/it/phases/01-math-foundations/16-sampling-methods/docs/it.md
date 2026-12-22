# Metodi di campionamento

> Il campionamento è il modo in cui l'AI esplora lo spazio delle possibilità.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lessons 06-07 (Probability, Bayes' Theorem)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Implementare da zero il campionamento con CDF inversa, per rigetto e per importanza usando solo numeri casuali uniformi
- Costruire il campionamento con temperature, top-k e top-p (nucleus) per la generazione di token nei modelli linguistici
- Spiegare il reparameterization trick e perché permette la backpropagation attraverso il campionamento nei VAE
- Eseguire l'MCMC di Metropolis-Hastings per campionare da una distribuzione obiettivo non normalizzata

## Il problema

Un modello linguistico finisce di elaborare il tuo prompt e produce un vettore di 50,000 logit. Uno per ogni token del suo vocabolario. Ora deve sceglierne uno. Come?

Se sceglie sempre il token con la probabilità più alta, ogni risposta è identica. Deterministica. Noiosa. Se sceglie in modo uniformemente casuale, l'output è un guazzabuglio. La risposta sta da qualche parte tra questi estremi, e quel "da qualche parte" è controllato dal campionamento.

Il campionamento non si limita alla generazione di testo. L'apprendimento per rinforzo stima i gradienti della policy campionando traiettorie. I VAE imparano rappresentazioni latenti campionando da distribuzioni apprese e facendo la backpropagation attraverso la casualità. I modelli di diffusione generano immagini campionando rumore e rimuovendolo iterativamente. I metodi Monte Carlo stimano integrali che non hanno una soluzione in forma chiusa. Gli algoritmi MCMC esplorano distribuzioni a posteriori ad alta dimensionalità impossibili da enumerare.

Ogni sistema di AI generativa è un sistema di campionamento. La strategia di campionamento determina la qualità, la diversità e la controllabilità dell'output. Questa lezione costruisce da zero tutti i principali metodi di campionamento, partendo dai numeri casuali uniformi e arrivando alle tecniche che alimentano gli LLM e i modelli generativi moderni.

## Il concetto

### Perché il campionamento conta

Il campionamento compare in quattro ruoli fondamentali nell'AI e nel machine learning:

**Generazione.** Modelli linguistici, modelli di diffusione e GAN producono tutti output tramite campionamento. L'algoritmo di campionamento controlla direttamente creatività, coerenza e diversità. Temperature, top-k e nucleus sampling sono le manopole che gli ingegneri girano ogni giorno.

**Addestramento.** La discesa stocastica del gradiente campiona i mini-batch. Il dropout campiona i neuroni da disattivare. La data augmentation campiona trasformazioni casuali. Il campionamento per importanza riperde i campioni per ridurre la varianza del gradiente nell'apprendimento per rinforzo (PPO, TRPO).

**Stima.** Molte quantità nel ML non hanno una soluzione in forma chiusa. La loss attesa su una distribuzione di dati, la funzione di partizione di un modello basato sull'energia, l'evidenza nell'inferenza bayesiana. La stima Monte Carlo approssima tutte queste quantità facendo la media sui campioni.

**Esplorazione.** Gli algoritmi MCMC esplorano le distribuzioni a posteriori nell'inferenza bayesiana. Le strategie evolutive campionano perturbazioni dei parametri. Il Thompson sampling bilancia esplorazione e sfruttamento nei bandit.

La sfida di fondo: puoi campionare direttamente solo da distribuzioni semplici (uniforme, normale). Per tutto il resto ti serve un metodo per convertire campioni semplici in campioni dalla tua distribuzione obiettivo.

### Campionamento uniforme

Ogni metodo di campionamento parte da qui. Un generatore di numeri casuali uniformi produce valori in $[0, 1)$ in cui ogni sottointervallo di uguale lunghezza ha uguale probabilità.

```
U ~ Uniform(0, 1)

P(a <= U <= b) = b - a    for 0 <= a <= b <= 1

Properties:
  E[U] = 0.5
  Var(U) = 1/12
```

Per campionare uniformemente da un insieme discreto di $n$ elementi, genera $U$ e restituisci $\lfloor n U \rfloor$. Per campionare da un intervallo continuo $[a, b]$, calcola $a + (b - a) U$.

L'intuizione chiave: un singolo numero casuale uniforme contiene esattamente la quantità giusta di casualità per produrre un campione da qualsiasi distribuzione. Il trucco è trovare la trasformazione giusta.

### Metodo della CDF inversa (inverse transform sampling)

La funzione di distribuzione cumulativa (CDF) mappa i valori in probabilità:

```
F(x) = P(X <= x)

Properties:
  F is non-decreasing
  F(-inf) = 0
  F(+inf) = 1
  F maps the real line to [0, 1]
```

La CDF inversa mappa le probabilità di nuovo in valori. Se $U \sim \text{Uniform}(0, 1)$, allora $X = F^{-1}(U)$ segue la distribuzione obiettivo.

```
Algorithm:
  1. Generate u ~ Uniform(0, 1)
  2. Return F_inverse(u)

Why it works:
  P(X <= x) = P(F_inverse(U) <= x) = P(U <= F(x)) = F(x)
```

**Esempio con la distribuzione esponenziale:**

```
PDF: f(x) = lambda * exp(-lambda * x),   x >= 0
CDF: F(x) = 1 - exp(-lambda * x)

Solve F(x) = u for x:
  u = 1 - exp(-lambda * x)
  exp(-lambda * x) = 1 - u
  x = -ln(1 - u) / lambda

Since (1 - U) and U have the same distribution:
  x = -ln(u) / lambda
```

Funziona perfettamente quando puoi scrivere $F^{-1}$ in forma chiusa. Per la distribuzione normale non esiste una CDF inversa in forma chiusa, quindi si usano altri metodi (Box-Muller, o approssimazione numerica).

**Versione discreta:** per le distribuzioni discrete, costruisci la CDF come somma cumulativa, genera $U$ e trova il primo indice in cui la somma cumulativa supera $U$. È così che funziona `sample_categorical` nella Lezione 06.

### Campionamento per rigetto

Quando non puoi invertire la CDF ma puoi valutare la PDF obiettivo a meno di una costante, funziona il campionamento per rigetto.

```
Target distribution: p(x)  (can evaluate, possibly unnormalized)
Proposal distribution: q(x)  (can sample from)
Bound: M such that p(x) <= M * q(x) for all x

Algorithm:
  1. Sample x ~ q(x)
  2. Sample u ~ Uniform(0, 1)
  3. If u < p(x) / (M * q(x)), accept x
  4. Otherwise, reject and go to step 1

Acceptance rate = Z/M, where Z is the integral of p(x)
                (Z = 1, so the rate is 1/M, when p is normalized)
```

Più stretto è il limite $M$, più alto è il tasso di accettazione. In bassa dimensionalità (1-3) il campionamento per rigetto funziona bene. In alta dimensionalità il tasso di accettazione crolla in modo esponenziale perché la maggior parte del volume della proposta viene rigettata. È la maledizione della dimensionalità applicata al campionamento per rigetto.

**Esempio: campionare da una normale troncata.** Usa una proposta uniforme sull'intervallo troncato. L'inviluppo $M$ è il massimo della PDF normale in quell'intervallo.

**Esempio: campionare da un semicerchio.** Proponi uniformemente nel rettangolo che lo contiene. Accetta se il punto cade dentro il semicerchio. È così che il Monte Carlo calcola $\pi$: il tasso di accettazione è uguale al rapporto tra le aree $\pi/4$.

### Campionamento per importanza

A volte non ti servono campioni dalla distribuzione obiettivo $p(x)$. Ti serve stimare un valore atteso sotto $p(x)$, e hai campioni da una distribuzione diversa $q(x)$.

```
Goal: estimate E_p[f(x)] = integral of f(x) * p(x) dx

Rewrite:
  E_p[f(x)] = integral of f(x) * (p(x)/q(x)) * q(x) dx
            = E_q[f(x) * w(x)]

where w(x) = p(x) / q(x)  are the importance weights.

Estimator:
  E_p[f(x)] ~ (1/N) * sum(f(x_i) * w(x_i))    where x_i ~ q(x)
```

È fondamentale nell'apprendimento per rinforzo. In PPO (Proximal Policy Optimization) raccogli traiettorie con una vecchia policy $\pi_{\text{old}}$ ma vuoi ottimizzare una nuova policy $\pi_{\text{new}}$. Il peso di importanza è $\pi_{\text{new}}(a \mid s) / \pi_{\text{old}}(a \mid s)$. PPO limita (clip) questi pesi per evitare che la nuova policy si allontani troppo dalla vecchia.

La varianza dello stimatore a campionamento per importanza dipende da quanto $q$ somiglia a $p$. Se $q$ è molto diversa da $p$, pochi campioni ricevono pesi enormi e dominano la stima. Il campionamento per importanza autonormalizzato divide per la somma dei pesi per ridurre questo problema:

```math
\mathbb{E}_p[f(x)] \approx \frac{\sum_i w_i \, f(x_i)}{\sum_i w_i}
```

### Stima Monte Carlo

La stima Monte Carlo approssima gli integrali facendo la media di campioni casuali. La legge dei grandi numeri ne garantisce la convergenza.

```
Goal: estimate I = integral of g(x) dx over domain D

Method:
  1. Sample x_1, ..., x_N uniformly from D
  2. I ~ (Volume of D / N) * sum(g(x_i))

Error: O(1 / sqrt(N))   regardless of dimension
```

Il tasso di errore è indipendente dalla dimensione. Per questo i metodi Monte Carlo dominano in alta dimensionalità, dove l'integrazione su griglia è impossibile.

**Stimare pi:**

```
Sample (x, y) uniformly from [-1, 1] x [-1, 1]
Count how many fall inside the unit circle: x^2 + y^2 <= 1
pi ~ 4 * (count inside) / (total count)
```

**Stimare i valori attesi:**

```
E[f(X)] ~ (1/N) * sum(f(x_i))    where x_i ~ p(x)

The sample mean converges to the true expectation.
Variance of the estimator = Var(f(X)) / N
```

### Markov Chain Monte Carlo (MCMC): Metropolis-Hastings

L'MCMC costruisce una catena di Markov la cui distribuzione stazionaria è la distribuzione obiettivo $p(x)$. Dopo abbastanza passi, i campioni della catena sono (approssimativamente) campioni da $p(x)$.

```
Target: p(x)  (known up to a normalizing constant)
Proposal: q(x'|x)  (how to propose the next state given the current state)

Metropolis-Hastings algorithm:
  1. Start at some x_0
  2. For t = 1, 2, ..., T:
     a. Propose x' ~ q(x'|x_t)
     b. Compute acceptance ratio:
        alpha = [p(x') * q(x_t|x')] / [p(x_t) * q(x'|x_t)]
     c. Accept with probability min(1, alpha):
        - If u < alpha (u ~ Uniform(0,1)): x_{t+1} = x'
        - Otherwise: x_{t+1} = x_t
  3. Discard first B samples (burn-in)
  4. Return remaining samples
```

Per proposte simmetriche $(q(x' \mid x) = q(x \mid x'))$, il rapporto si semplifica in $p(x')/p(x)$. È l'algoritmo di Metropolis originale.

**Perché funziona.** La regola di accettazione garantisce il bilancio dettagliato (detailed balance): la probabilità di trovarsi in $x$ e passare a $x'$ è uguale alla probabilità di trovarsi in $x'$ e passare a $x$. Il bilancio dettagliato implica che $p(x)$ sia la distribuzione stazionaria della catena.

**Considerazioni pratiche:**
- Burn-in: scarta i primi campioni prima che la catena raggiunga l'equilibrio
- Thinning: tieni un campione ogni $k$ per ridurre l'autocorrelazione
- Scala della proposta: troppo piccola e la catena si muove lentamente (accettazione alta, esplorazione lenta); troppo grande e la maggior parte delle proposte viene rigettata (accettazione bassa, la catena resta ferma)
- Il tasso di accettazione ottimale per una proposta gaussiana in alta dimensionalità è circa 0.234

### Gibbs sampling

Il Gibbs sampling è un caso particolare di MCMC per distribuzioni multivariate. Invece di proporre un movimento in tutte le dimensioni contemporaneamente, aggiorna una variabile alla volta dalla sua distribuzione condizionata.

```
Target: p(x_1, x_2, ..., x_d)

Algorithm:
  For each iteration t:
    Sample x_1^{t+1} ~ p(x_1 | x_2^t, x_3^t, ..., x_d^t)
    Sample x_2^{t+1} ~ p(x_2 | x_1^{t+1}, x_3^t, ..., x_d^t)
    ...
    Sample x_d^{t+1} ~ p(x_d | x_1^{t+1}, x_2^{t+1}, ..., x_{d-1}^{t+1})
```

Il Gibbs sampling richiede di poter campionare da ciascuna distribuzione condizionata $p(x_i \mid x_{-i})$. Per molti modelli è semplice:
- Reti bayesiane: le condizionate derivano dalla struttura del grafo
- Misture gaussiane: le condizionate sono gaussiane
- Modelli di Ising: la condizionata di ogni spin dipende solo dai suoi vicini

Il tasso di accettazione è sempre 1 (ogni proposta è accettata) perché campionare dalla condizionata esatta soddisfa automaticamente il bilancio dettagliato.

**Limite.** Quando le variabili sono fortemente correlate, il Gibbs sampling si mescola lentamente perché aggiornare una variabile alla volta non permette grandi movimenti diagonali attraverso la distribuzione.

### Campionamento con temperature (usato negli LLM)

I modelli linguistici producono logit $z_1, \ldots, z_V$ per ogni token del vocabolario. La softmax li converte in probabilità. La temperature riscala i logit prima della softmax:

```
p_i = exp(z_i / T) / sum(exp(z_j / T))

T = 1.0: standard softmax (original distribution)
T -> 0:  argmax (deterministic, always picks highest logit)
T -> inf: uniform (all tokens equally likely)
T < 1.0: sharpens the distribution (more confident, less diverse)
T > 1.0: flattens the distribution (less confident, more diverse)
```

**Perché funziona.** Dividere i logit per $T < 1$ amplifica le differenze tra i logit. Se $z_1 = 2$ e $z_2 = 1$, dividere per $T = 0.5$ dà $z_1/T = 4$ e $z_2/T = 2$, rendendo il divario più grande. Dopo la softmax, il token con il logit più alto ottiene una quota molto maggiore.

**Nella pratica:**
- $T = 0.0$: decodifica greedy, la migliore per domande fattuali
- $T = 0.3\text{-}0.7$: leggermente creativa, buona per la generazione di codice
- $T = 0.7\text{-}1.0$: bilanciata, buona per la conversazione generale
- $T = 1.0\text{-}1.5$: scrittura creativa, brainstorming
- $T > 1.5$: sempre più casuale, raramente utile

La temperature non cambia quali token sono possibili. Cambia la massa di probabilità assegnata a ciascun token.

### Campionamento top-k

Il campionamento top-k restringe l'insieme dei candidati ai $k$ token con le probabilità più alte, poi rinormalizza e campiona da quell'insieme ristretto.

```
Algorithm:
  1. Compute softmax probabilities for all V tokens
  2. Sort tokens by probability (descending)
  3. Keep only the top k tokens
  4. Renormalize: p_i' = p_i / sum(p_j for j in top-k)
  5. Sample from the renormalized distribution

k = 1:  greedy decoding
k = V:  no filtering (standard sampling)
k = 40: typical setting, removes long tail of unlikely tokens
```

Il top-k impedisce al modello di scegliere token estremamente improbabili (refusi, nonsense) che esistono nella coda lunga della distribuzione sul vocabolario. Il problema: $k$ è fisso indipendentemente dal contesto. Quando il modello è sicuro (un token ha il 95% di probabilità), $k = 40$ consente comunque 39 alternative. Quando il modello è incerto (la probabilità è distribuita su 1000 token), $k = 40$ taglia fuori opzioni plausibili.

### Campionamento top-p (nucleus)

Il campionamento top-p adatta dinamicamente la dimensione dell'insieme dei candidati. Invece di tenere un numero fisso di token, tiene il più piccolo insieme di token la cui probabilità cumulativa supera $p$.

```
Algorithm:
  1. Compute softmax probabilities for all V tokens
  2. Sort tokens by probability (descending)
  3. Find smallest k such that sum of top-k probabilities >= p
  4. Keep only those k tokens
  5. Renormalize and sample

p = 0.9:  keeps tokens covering 90% of probability mass
p = 1.0:  no filtering
p = 0.1:  very restrictive, nearly greedy
```

Quando il modello è sicuro, il nucleus sampling tiene pochi token (magari 2-3). Quando è incerto, ne tiene molti (magari 200). Questo comportamento adattivo è il motivo per cui il nucleus sampling in genere produce testo migliore del top-k.

**Combinazioni comuni:**
- Temperature 0.7 + top-p 0.9: una buona impostazione generica
- Temperature 0.0 (greedy): la migliore per compiti deterministici
- Temperature 1.0 + top-k 50: impostazione del paper originale di Fan et al. (2018)

Top-k e top-p si possono combinare. Applica prima il top-k, poi il top-p sull'insieme rimasto.

### Reparameterization trick (usato nei VAE)

Gli autoencoder variazionali (VAE) imparano codificando gli input in una distribuzione nello spazio latente, campionando da quella distribuzione e decodificando il campione. Il problema: non puoi fare la backpropagation attraverso un'operazione di campionamento.

```
Standard sampling (not differentiable):
  z ~ N(mu, sigma^2)

  The randomness blocks gradient flow.
  d/d_mu [sample from N(mu, sigma^2)] = ???
```

Il reparameterization trick separa la casualità dai parametri:

```
Reparameterized sampling:
  epsilon ~ N(0, 1)          (fixed random noise, no parameters)
  z = mu + sigma * epsilon   (deterministic function of parameters)

  Now z is a deterministic, differentiable function of mu and sigma.
  d(z)/d(mu) = 1
  d(z)/d(sigma) = epsilon

  Gradients flow through mu and sigma.
```

Funziona perché $\mathcal{N}(\mu, \sigma^2)$ ha la stessa distribuzione di $\mu + \sigma \cdot \mathcal{N}(0, 1)$. L'intuizione chiave: sposta la casualità su una sorgente senza parametri ($\epsilon$), poi esprimi il campione come trasformazione differenziabile dei parametri.

**Nel ciclo di addestramento di un VAE:**
1. L'encoder produce $\mu$ e $\log(\sigma^2)$ per ogni input
2. Campiona $\epsilon \sim \mathcal{N}(0, 1)$
3. Calcola $z = \mu + \sigma \epsilon$
4. Decodifica $z$ per ricostruire l'input
5. Fai la backpropagation attraverso i passi 4, 3, 2, 1 (possibile perché il passo 3 è differenziabile)

Senza il reparameterization trick, i VAE non si possono addestrare con la backpropagation standard. Questa singola intuizione ha reso i VAE praticabili.

### Gumbel-Softmax (campionamento categorico differenziabile)

Il reparameterization trick funziona per le distribuzioni continue (gaussiana). Per le distribuzioni categoriche discrete serve un approccio diverso. Gumbel-Softmax fornisce un'approssimazione differenziabile del campionamento categorico.

**Il trucco Gumbel-Max (non differenziabile):**

```
To sample from a categorical distribution with log-probabilities log(p_1), ..., log(p_k):
  1. Sample g_i ~ Gumbel(0, 1) for each category
     (g = -log(-log(u)), where u ~ Uniform(0, 1))
  2. Return argmax(log(p_i) + g_i)

This produces exact categorical samples.
```

**Gumbel-Softmax (approssimazione differenziabile):**

```
Replace the hard argmax with a soft softmax:
  y_i = exp((log(p_i) + g_i) / tau) / sum(exp((log(p_j) + g_j) / tau))

tau (temperature) controls the approximation:
  tau -> 0:  approaches a one-hot vector (hard categorical)
  tau -> inf: approaches uniform (1/k, 1/k, ..., 1/k)
  tau = 1.0: soft approximation
```

Gumbel-Softmax produce un rilassamento continuo di un campione discreto. L'output è un vettore di probabilità (one-hot morbido) invece di un one-hot netto. I gradienti passano attraverso la softmax. Durante il forward pass in addestramento puoi usare lo stimatore "straight-through": usi l'argmax netto nel forward pass ma i gradienti morbidi di Gumbel-Softmax nel backward pass.

**Applicazioni:**
- Variabili latenti discrete nei VAE
- Neural architecture search (scelta di operazioni discrete)
- Meccanismi di hard attention
- Apprendimento per rinforzo con azioni discrete

### Campionamento stratificato

Il campionamento Monte Carlo standard può lasciare per caso dei vuoti nello spazio dei campioni. Il campionamento stratificato forza una copertura uniforme dividendo lo spazio in strati e campionando da ciascuno.

```
Standard Monte Carlo:
  Sample N points uniformly from [0, 1]
  Some regions may have clusters, others gaps

Stratified sampling:
  Divide [0, 1] into N equal strata: [0, 1/N), [1/N, 2/N), ..., [(N-1)/N, 1)
  Sample one point uniformly within each stratum
  x_i = (i + u_i) / N   where u_i ~ Uniform(0, 1),  i = 0, ..., N-1
```

Il campionamento stratificato ha sempre una varianza minore o uguale rispetto al Monte Carlo standard:

```
Var(stratified) <= Var(standard Monte Carlo)

The improvement is largest when f(x) varies smoothly.
For piecewise-constant functions, stratified sampling is exact.
```

**Applicazioni:**
- Integrazione numerica (quasi-Monte Carlo)
- Suddivisioni dei dati di addestramento (garantire il bilanciamento delle classi in ogni fold)
- Campionamento per importanza con stratificazione (combinando le due tecniche)
- NeRF (Neural Radiance Fields) usa il campionamento stratificato lungo i raggi della camera

### Il legame con i modelli di diffusione

I modelli di diffusione generano immagini attraverso un processo di campionamento. Il processo in avanti aggiunge rumore gaussiano a un'immagine per $T$ passi finché diventa rumore puro. Il processo inverso impara a rimuovere il rumore, recuperando l'immagine originale passo dopo passo.

```
Forward process (known):
  x_t = sqrt(alpha_t) * x_{t-1} + sqrt(1 - alpha_t) * epsilon
  where epsilon ~ N(0, I)

  After T steps: x_T ~ N(0, I)  (pure noise)

Reverse process (learned):
  x_{t-1} = (1/sqrt(alpha_t)) * (x_t - (1 - alpha_t)/sqrt(1 - alpha_bar_t) * epsilon_theta(x_t, t)) + sigma_t * z
  where z ~ N(0, I)

  Each denoising step is a sampling step.
```

Il legame con i metodi di questa lezione:
- Ogni passo di rimozione del rumore usa il reparameterization trick (campiona rumore, applica una trasformazione deterministica)
- Lo schedule del rumore $\lbrace \alpha_t \rbrace$ controlla una forma di annealing della temperature
- L'addestramento usa la stima Monte Carlo per approssimare l'ELBO (evidence lower bound)
- Il campionamento ancestrale nei modelli di diffusione è una catena di Markov (ogni passo dipende solo dallo stato corrente)

L'intero processo di generazione dell'immagine è campionamento iterativo: parti dal rumore e a ogni passo campioni una versione leggermente meno rumorosa, condizionata dal modello di denoising appreso.

```figure
monte-carlo-pi
```

## Costruiscilo

### Passo 1: Campionamento uniforme e con CDF inversa

```python
import math
import random

def sample_uniform(a, b):
    return a + (b - a) * random.random()

def sample_exponential_inverse_cdf(lam):
    u = random.random()
    return -math.log(u) / lam
```

Genera 10,000 campioni esponenziali e verifica che la media sia $1/\lambda$.

### Passo 2: Campionamento per rigetto

```python
def rejection_sample(target_pdf, proposal_sample, proposal_pdf, M):
    while True:
        x = proposal_sample()
        u = random.random()
        if u < target_pdf(x) / (M * proposal_pdf(x)):
            return x
```

Usa il campionamento per rigetto per estrarre da una distribuzione normale troncata. Verifica la forma facendo l'istogramma dei campioni.

### Passo 3: Campionamento per importanza

```python
def importance_sampling_estimate(f, target_pdf, proposal_pdf, proposal_sample, n):
    total = 0
    for _ in range(n):
        x = proposal_sample()
        w = target_pdf(x) / proposal_pdf(x)
        total += f(x) * w
    return total / n
```

Stima $\mathbb{E}[X^2]$ sotto una distribuzione normale usando una proposta uniforme. Confronta con la risposta nota ($\mu^2 + \sigma^2$).

### Passo 4: Stima Monte Carlo di pi

```python
def monte_carlo_pi(n):
    inside = 0
    for _ in range(n):
        x = random.uniform(-1, 1)
        y = random.uniform(-1, 1)
        if x*x + y*y <= 1:
            inside += 1
    return 4 * inside / n
```

### Passo 5: MCMC di Metropolis-Hastings

```python
def metropolis_hastings(target_log_pdf, proposal_sample, proposal_log_pdf, x0, n_samples, burn_in):
    samples = []
    x = x0
    for i in range(n_samples + burn_in):
        x_new = proposal_sample(x)
        log_alpha = (target_log_pdf(x_new) + proposal_log_pdf(x, x_new)
                     - target_log_pdf(x) - proposal_log_pdf(x_new, x))
        if math.log(random.random()) < log_alpha:
            x = x_new
        if i >= burn_in:
            samples.append(x)
    return samples
```

Campiona da una distribuzione bimodale (mistura di due gaussiane). Visualizza la traiettoria della catena.

### Passo 6: Gibbs sampling

```python
def gibbs_sampling_2d(conditional_x_given_y, conditional_y_given_x, x0, y0, n_samples, burn_in):
    x, y = x0, y0
    samples = []
    for i in range(n_samples + burn_in):
        x = conditional_x_given_y(y)
        y = conditional_y_given_x(x)
        if i >= burn_in:
            samples.append((x, y))
    return samples
```

### Passo 7: Campionamento con temperature

```python
def softmax(logits):
    max_l = max(logits)
    exps = [math.exp(z - max_l) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def temperature_sample(logits, temperature):
    scaled = [z / temperature for z in logits]
    probs = softmax(scaled)
    return sample_from_probs(probs)
```

Mostra come la temperature cambia la distribuzione di output per un insieme di logit di token.

### Passo 8: Campionamento top-k e top-p

```python
def top_k_sample(logits, k):
    indexed = sorted(enumerate(logits), key=lambda x: -x[1])
    top = indexed[:k]
    top_logits = [l for _, l in top]
    probs = softmax(top_logits)
    idx = sample_from_probs(probs)
    return top[idx][0]

def top_p_sample(logits, p):
    probs = softmax(logits)
    indexed = sorted(enumerate(probs), key=lambda x: -x[1])
    cumsum = 0
    selected = []
    for token_idx, prob in indexed:
        cumsum += prob
        selected.append((token_idx, prob))
        if cumsum >= p:
            break
    sel_probs = [pr for _, pr in selected]
    total = sum(sel_probs)
    sel_probs = [pr / total for pr in sel_probs]
    idx = sample_from_probs(sel_probs)
    return selected[idx][0]
```

### Passo 9: Reparameterization trick

```python
def reparam_sample(mu, sigma):
    epsilon = random.gauss(0, 1)
    return mu + sigma * epsilon

def reparam_gradient(mu, sigma, epsilon):
    dz_dmu = 1.0
    dz_dsigma = epsilon
    return dz_dmu, dz_dsigma
```

Dimostra che i gradienti passano attraverso il campione riparametrizzato ma non attraverso il campionamento diretto.

### Passo 10: Gumbel-Softmax

```python
def gumbel_sample():
    u = random.random()
    return -math.log(-math.log(u))

def gumbel_softmax(logits, temperature):
    gumbels = [math.log(p) + gumbel_sample() for p in logits]
    return softmax([g / temperature for g in gumbels])
```

Mostra come diminuire la temperature faccia avvicinare l'output a un vettore one-hot.

Le implementazioni complete con tutte le visualizzazioni sono in `code/sampling.py`.

Il port in TypeScript è in `code/sampling.ts`. Usa un proprio generatore casuale con seed, quindi i suoi numeri casuali differiscono dall'output di Python.

## Usalo

Con NumPy e SciPy, le versioni di produzione:

```python
import numpy as np

rng = np.random.default_rng(42)

exponential_samples = rng.exponential(scale=2.0, size=10000)
print(f"Exponential mean: {exponential_samples.mean():.4f} (expected 2.0)")

from scipy import stats
normal = stats.norm(loc=0, scale=1)
print(f"CDF at 1.96: {normal.cdf(1.96):.4f}")
print(f"Inverse CDF at 0.975: {normal.ppf(0.975):.4f}")

logits = np.array([2.0, 1.0, 0.5, 0.1, -1.0])
temperature = 0.7
scaled = logits / temperature
probs = np.exp(scaled - scaled.max()) / np.exp(scaled - scaled.max()).sum()
token = rng.choice(len(logits), p=probs)
print(f"Sampled token index: {token}")
```

Per l'MCMC su larga scala, usa librerie dedicate:
- PyMC: modellazione bayesiana completa con NUTS (HMC adattivo)
- emcee: campionatore MCMC a ensemble
- NumPyro/JAX: MCMC accelerato su GPU

Le hai costruite da zero. Ora sai cosa fanno le chiamate alle librerie.

## Esercizi

1. Implementa il campionamento con CDF inversa per la distribuzione di Cauchy. La CDF è $F(x) = 0.5 + \arctan(x)/\pi$. Genera 10,000 campioni e traccia l'istogramma contro la vera PDF. Nota le code pesanti (valori estremi lontani dal centro).

2. Usa il campionamento per rigetto per generare campioni da una distribuzione Beta(2, 5) con una proposta Uniform(0, 1). Traccia i campioni accettati contro la vera PDF della Beta. Qual è il tasso di accettazione teorico?

3. Stima l'integrale di $\sin(x)$ da 0 a $\pi$ usando il Monte Carlo con 1,000, 10,000 e 100,000 campioni. Confronta l'errore a ogni livello. Verifica che l'errore scali come $O(1/\sqrt{N})$.

4. Implementa Metropolis-Hastings per campionare da una distribuzione 2D $p(x, y)$ proporzionale a $\exp(-(x^2 y^2 + x^2 + y^2 - 8x - 8y) / 2)$. Traccia i campioni e la traiettoria della catena. Sperimenta con diverse deviazioni standard della proposta.

5. Costruisci una demo completa di generazione di testo: dato un vocabolario di 10 parole con i relativi logit, genera sequenze di 20 token usando (a) greedy, (b) temperature=0.7, (c) top-k=3, (d) top-p=0.9. Confronta la diversità degli output su 5 esecuzioni.

### Suggerimenti

**Esercizio 1.** Risolvi $u = F(x)$ per $x$, che dà $x = \tan(\pi(u - 0.5))$. Verifica che la mediana campionaria sia vicina a 0 e che circa il 6% dei campioni abbia $\lvert x \rvert > 10$, ovvero $1 - (2/\pi)\arctan(10)$.

**Esercizio 2.** La densità della Beta(2, 5) è $30x(1-x)^4$. Trova il suo valore massimo nella moda $x = 1/5$ e usalo come $M$ in `rejection_sample`. Il tasso di accettazione teorico è $1/M$, quindi confrontalo con la frazione di proposte che accetti.

**Esercizio 3.** Il valore esatto è 2. Chiama `monte_carlo_integral(math.sin, 0, math.pi, n)` per ogni $n$ e ripeti ogni esecuzione con più seed. Quando $n$ cresce di un fattore 10, l'errore medio dovrebbe scendere di circa $\sqrt{10} \approx 3.2$.

**Esercizio 4.** Scrivi il logaritmo dell'obiettivo, cioè $-(x^2 y^2 + x^2 + y^2 - 8x - 8y)/2$, e passalo a `metropolis_hastings_2d`. Registra il tasso di accettazione per ogni deviazione standard della proposta: un valore molto piccolo accetta quasi ogni passo ma si muove lentamente, e un valore molto grande rigetta quasi ogni passo.

**Esercizio 5.** La decodifica greedy prende a ogni passo l'indice del logit più grande. Usa `temperature_sample`, `top_k_sample` e `top_p_sample` per gli altri tre metodi. Il greedy deve dare la stessa sequenza in tutte e 5 le esecuzioni, quindi conta le sequenze distinte per ogni metodo per misurare la diversità.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Campionamento | "Estrarre valori casuali" | Generare valori secondo una distribuzione di probabilità. Il meccanismo alla base di tutta l'AI generativa |
| Distribuzione uniforme | "Tutti ugualmente probabili" | Ogni valore in $[a, b]$ ha la stessa densità di probabilità $1/(b-a)$. Il punto di partenza di tutti i metodi di campionamento |
| CDF inversa | "Trasformazione di probabilità" | $F^{-1}(U)$ converte un campione uniforme in un campione da qualsiasi distribuzione con CDF nota. Esatta ed efficiente |
| Campionamento per rigetto | "Proponi e accetta/rigetta" | Genera da una proposta semplice, accetta con probabilità proporzionale al rapporto obiettivo/proposta. Esatto ma spreca campioni |
| Campionamento per importanza | "Riperdere i campioni" | Stima i valori attesi sotto $p(x)$ usando campioni da $q(x)$, pesando ogni campione per $p(x)/q(x)$. Centrale in PPO nell'RL |
| Monte Carlo | "Media di campioni casuali" | Approssima gli integrali come medie campionarie. Errore $O(1/\sqrt{N})$ indipendentemente dalla dimensione |
| MCMC | "Passeggiata casuale che converge" | Costruisce una catena di Markov la cui distribuzione stazionaria è l'obiettivo. Metropolis-Hastings è l'algoritmo fondamentale |
| Metropolis-Hastings | "Accetta in salita, a volte in discesa" | Propone movimenti, accetta in base al rapporto di densità. Il bilancio dettagliato garantisce la convergenza alla distribuzione obiettivo |
| Gibbs sampling | "Una variabile alla volta" | Aggiorna ogni variabile dalla sua distribuzione condizionata tenendo ferme le altre. Tasso di accettazione del 100% |
| Temperature | "Manopola della sicurezza" | Divide i logit per $T$ prima della softmax. $T<1$ rende la distribuzione più netta (più sicura), $T>1$ la appiattisce (più diversa) |
| Campionamento top-k | "Tieni i k migliori" | Azzera tutti i token tranne i $k$ con probabilità più alta, rinormalizza, campiona. Dimensione fissa dell'insieme dei candidati |
| Nucleus sampling (top-p) | "Tieni quelli probabili" | Tieni il più piccolo insieme di token la cui probabilità cumulativa supera $p$. Dimensione adattiva dell'insieme dei candidati |
| Reparameterization trick | "Sposta la casualità all'esterno" | Scrivi $z = \mu + \sigma \epsilon$ con $\epsilon \sim \mathcal{N}(0,1)$. Rende il campionamento differenziabile. Essenziale per l'addestramento dei VAE |
| Gumbel-Softmax | "Campionamento categorico morbido" | Approssimazione differenziabile del campionamento categorico che usa rumore di Gumbel + softmax con temperature |
| Campionamento stratificato | "Copertura forzata" | Divide lo spazio dei campioni in strati e campiona da ciascuno. Sempre varianza minore del Monte Carlo ingenuo |
| Burn-in | "Periodo di riscaldamento" | Campioni MCMC iniziali scartati prima che la catena raggiunga la sua distribuzione stazionaria |
| Bilancio dettagliato | "Condizione di reversibilità" | $p(x) T(x \to y) = p(y) T(y \to x)$. Condizione sufficiente affinché $p$ sia la distribuzione stazionaria di una catena di Markov |
| Campionamento nella diffusione | "Denoising iterativo" | Genera dati partendo dal rumore e applicando passi di denoising appresi. Ogni passo è un'operazione di campionamento condizionato |

## Letture consigliate

- [Holbrook (2023): The Metropolis-Hastings Algorithm](https://arxiv.org/abs/2304.07010) - tutorial dettagliato sui fondamenti dell'MCMC
- [Jang, Gu, Poole (2017): Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144) - il paper originale su Gumbel-Softmax
- [Holtzman et al. (2020): The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) - il paper sul campionamento nucleus (top-p)
- [Kingma & Welling (2014): Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) - il paper sui VAE che introduce il reparameterization trick
- [Ho, Jain, Abbeel (2020): Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) - DDPM collega il campionamento alla generazione di immagini
