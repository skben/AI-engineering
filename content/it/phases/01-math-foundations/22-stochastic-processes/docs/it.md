# Processi stocastici

> Casualità con struttura. La matematica dietro passeggiate casuali, catene di Markov e modelli di diffusione.

**Type:** Learn
**Language:** Python
**Prerequisites:** Phase 1, Lessons 06-07 (probability, Bayes)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Simulare passeggiate casuali 1D e 2D e verificare la scala $\sqrt{n}$ dello spostamento
- Costruire un simulatore di catene di Markov e calcolarne la distribuzione stazionaria tramite decomposizione agli autovalori
- Implementare MCMC Metropolis-Hastings e la dinamica di Langevin per campionare da distribuzioni target
- Collegare il processo di diffusione diretto al moto browniano e spiegare come il processo inverso genera dati

## Il problema

Molti sistemi di AI coinvolgono una casualità che evolve nel tempo. Non una casualità statica, ma una casualità strutturata e sequenziale, in cui ogni passo dipende da ciò che è venuto prima.

I modelli linguistici generano token uno alla volta. Ogni token dipende dal contesto precedente. Il modello produce una distribuzione di probabilità, ne campiona un valore e va avanti. Questo è un processo stocastico.

I modelli di diffusione aggiungono rumore a un'immagine passo dopo passo finché diventa pura statica. Poi invertono il processo, eliminando il rumore passo dopo passo finché emerge una nuova immagine. Il processo diretto è una catena di Markov. Il processo inverso è una catena di Markov appresa che gira all'indietro.

Gli agent di apprendimento per rinforzo compiono azioni in un ambiente. Ogni azione porta a un nuovo stato con una certa probabilità. L'agent segue una policy casuale in un mondo casuale. Il tutto è un processo decisionale di Markov.

Il campionamento MCMC, spina dorsale dell'inferenza bayesiana, costruisce una catena di Markov la cui distribuzione stazionaria è la posterior da cui vuoi campionare.

Tutto questo poggia su quattro idee fondamentali:
1. Passeggiate casuali: il più semplice processo stocastico
2. Catene di Markov: casualità strutturata con una matrice di transizione
3. Dinamica di Langevin: discesa del gradiente con rumore
4. Metropolis-Hastings: campionare da qualsiasi distribuzione

## Il concetto

### Passeggiate casuali

Parti dalla posizione 0. A ogni passo lancia una moneta equa. Testa: muoviti a destra (+1). Croce: muoviti a sinistra (-1).

Dopo $n$ passi, la tua posizione è la somma di $n$ valori casuali $\pm 1$. La posizione attesa è 0 (la passeggiata è non polarizzata). Ma la distanza attesa dall'origine cresce come $\sqrt{n}$.

È controintuitivo. La passeggiata è equa, senza deriva in nessuna direzione. Eppure col tempo si allontana sempre di più dal punto di partenza. La deviazione standard dopo $n$ passi è $\sqrt{n}$.

```
Step 0:  Position = 0
Step 1:  Position = +1 or -1
Step 2:  Position = +2, 0, or -2
...
Step 100: Expected distance from origin ~ 10 (sqrt(100))
Step 10000: Expected distance from origin ~ 100 (sqrt(10000))
```

**In 2D**, la passeggiata si muove in alto, in basso, a sinistra o a destra con uguale probabilità. Vale la stessa scala $\sqrt{n}$ per la distanza dall'origine. Il percorso traccia uno schema di tipo frattale.

**Perché $\sqrt{n}$?** Ogni passo è +1 o -1 con uguale probabilità. Dopo $n$ passi, la posizione è $S_n = X_1 + X_2 + \cdots + X_n$, dove ogni $X_i$ è $\pm 1$. La varianza di ogni passo è 1 e i passi sono indipendenti, quindi $\mathop{\mathrm{Var}}(S_n) = n$. Deviazione standard = $\sqrt{n}$. Per il teorema del limite centrale, $S_n / \sqrt{n}$ converge a una distribuzione normale standard.

Questa scala $\sqrt{n}$ compare ovunque nel ML. Il rumore dell'SGD scala come 1/sqrt(batch_size). Le dimensioni degli embedding scalano come $\sqrt{d}$. La radice quadrata è la firma delle addizioni casuali indipendenti.

**Legame con il moto browniano.** Prendi una passeggiata casuale con passo $1/\sqrt{n}$ e $n$ passi per unità di tempo. Quando $n$ tende a infinito, la passeggiata converge al moto browniano $B(t)$, un processo a tempo continuo in cui $B(t)$ ha distribuzione normale con media 0 e varianza $t$.

Il moto browniano è il fondamento matematico della diffusione. Modella il tremolio casuale delle particelle in un fluido, le fluttuazioni dei prezzi azionari e, soprattutto, il processo di rumore nei modelli di diffusione.

**La rovina del giocatore.** Un camminatore casuale parte dalla posizione $k$, con barriere assorbenti in 0 e $N$. Qual è la probabilità di raggiungere $N$ prima di 0? Per una passeggiata equa: $P(\text{reach } N) = k/N$. Sorprendentemente semplice ed elegante. È legata alla teoria delle martingale: la passeggiata casuale equa è una martingala (valore futuro atteso = valore attuale).

### Catene di Markov

Una catena di Markov è un sistema che transita tra stati secondo probabilità fisse. La proprietà chiave: lo stato successivo dipende solo dallo stato corrente, non dalla storia.

```math
P(X_{t+1} = j \mid X_t = i, X_{t-1} = \ldots) = P(X_{t+1} = j \mid X_t = i)
```

Questa è la proprietà di Markov. Significa che puoi descrivere l'intera dinamica con una matrice di transizione $P$:

```math
P[i][j] = \text{probability of going from state } i \text{ to state } j
```

Ogni riga di $P$ somma a 1 (da qualche parte devi pur andare).

**Esempio: il meteo.**

```
States: Sunny (0), Rainy (1), Cloudy (2)

P = [[0.7, 0.1, 0.2],    (if sunny: 70% sunny, 10% rainy, 20% cloudy)
     [0.3, 0.4, 0.3],    (if rainy: 30% sunny, 40% rainy, 30% cloudy)
     [0.4, 0.2, 0.4]]    (if cloudy: 40% sunny, 20% rainy, 40% cloudy)
```

Parti da uno stato qualsiasi. Dopo molte transizioni, la distribuzione degli stati converge alla distribuzione stazionaria $\pi$, dove $\pi P = \pi$. È l'autovettore sinistro di $P$ con autovalore 1.

Per la catena del meteo, la distribuzione stazionaria è [0.55, 0.18, 0.27]: sul lungo periodo, c'è il sole il 55% delle volte, indipendentemente dallo stato di partenza.

```mermaid
graph LR
    S["Sunny"] -->|0.7| S
    S -->|0.1| R["Rainy"]
    S -->|0.2| C["Cloudy"]
    R -->|0.3| S
    R -->|0.4| R
    R -->|0.3| C
    C -->|0.4| S
    C -->|0.2| R
    C -->|0.4| C
```

**Calcolare la distribuzione stazionaria.** Ci sono due approcci:

1. **Metodo delle potenze**: moltiplica ripetutamente una qualsiasi distribuzione iniziale per $P$. Dopo abbastanza iterazioni, converge.
2. **Metodo degli autovalori**: trova l'autovettore sinistro di $P$ con autovalore 1. È l'autovettore di $P^T$ con autovalore 1.

Entrambi gli approcci richiedono che la catena soddisfi le condizioni di convergenza.

**Condizioni di convergenza.** Una catena di Markov converge a un'unica distribuzione stazionaria se è:
- **Irriducibile**: ogni stato è raggiungibile da ogni altro stato
- **Aperiodica**: la catena non cicla con un periodo fisso

La maggior parte delle catene che incontri nel ML soddisfa entrambe le condizioni.

**Stati assorbenti.** Uno stato è assorbente se, una volta entrato, non ne esci più ($P[i][i] = 1$). Le catene di Markov assorbenti modellano processi con stati terminali: una partita che finisce, un cliente che abbandona, una sequenza di token che incontra il token di fine testo.

**Tempo di mescolamento.** Quanti passi servono perché la catena sia "vicina" alla distribuzione stazionaria? Formalmente, il numero di passi prima che la distanza di variazione totale dalla stazionarietà scenda sotto una certa soglia. Mescolamento rapido = pochi passi necessari. Per una catena reversibile, lo spectral gap di $P$ (1 meno il più grande modulo di autovalore diverso dall'autovalore 1) controlla il tempo di mescolamento. Gap più grande = mescolamento più rapido.

### Collegamento con i modelli linguistici

La generazione di token in un modello linguistico è approssimativamente un processo di Markov. Dato il contesto corrente, il modello produce una distribuzione sul token successivo. La temperatura controlla quanto è piccata:

```math
P(\text{token}_i) = \frac{\exp(\text{logit}_i / \text{temperature})}{\sum_j \exp(\text{logit}_j / \text{temperature})}
```

- Temperatura = 1.0: distribuzione standard
- Temperatura < 1.0: più piccata (più deterministica)
- Temperatura > 1.0: più piatta (più casuale)
- Temperatura $\to 0$: argmax (greedy)

Il campionamento top-k tronca ai $k$ token con probabilità più alta. Il campionamento top-p (nucleus) tronca al più piccolo insieme di token la cui probabilità cumulata supera $p$. Entrambi modificano le probabilità di transizione di Markov.

### Moto browniano

Il limite a tempo continuo della passeggiata casuale. La posizione $B(t)$ ha tre proprietà:
1. $B(0) = 0$
2. $B(t) - B(s)$ ha distribuzione normale con media 0 e varianza $t - s$ (per $t > s$)
3. Gli incrementi su intervalli non sovrapposti sono indipendenti

Il moto browniano è continuo ma non derivabile in nessun punto: tremola a ogni scala. Il percorso ha dimensione frattale 2 nel piano.

In una simulazione discreta, approssimi il moto browniano con:

```math
B(t + dt) = B(t) + \sqrt{dt} \, z, \quad \text{where } z \sim \mathcal{N}(0, 1)
```

La scala $\sqrt{dt}$ è importante. Deriva dal teorema del limite centrale applicato alle passeggiate casuali.

### Dinamica di Langevin

La discesa del gradiente trova il minimo di una funzione. La dinamica di Langevin trova la distribuzione di probabilità proporzionale a $\exp(-U(x)/T)$, dove $U$ è una funzione di energia e $T$ è la temperatura.

```math
x_{t+1} = x_t - dt \, \nabla U(x_t) + \sqrt{2 T \, dt} \, z_t
```

Sulla particella agiscono due forze:
1. **Forza del gradiente** ($-dt \cdot \nabla U$): spinge verso l'energia bassa (come la discesa del gradiente)
2. **Forza casuale** ($\sqrt{2T dt} \cdot z$): spinge in direzioni casuali (esplorazione)

A temperatura $T = 0$, è pura discesa del gradiente. A temperatura alta, è quasi una passeggiata casuale. Alla temperatura giusta, la particella esplora il paesaggio energetico e passa più tempo nelle regioni a bassa energia.

**Legame con i modelli di diffusione.** Il processo diretto di un modello di diffusione è:

```math
x_t = \sqrt{\alpha_t} \, x_{t-1} + \sqrt{1 - \alpha_t} \cdot \text{noise}
```

È una catena di Markov che mescola gradualmente i dati con il rumore. Dopo abbastanza passi, $x_T$ è puro rumore gaussiano.

Anche il processo inverso, da rumore a dati, è una catena di Markov, ma le sue probabilità di transizione sono apprese da una rete neurale. La rete impara a prevedere il rumore aggiunto a ogni passo, poi lo sottrae.

```mermaid
graph LR
    subgraph "Forward Process (add noise)"
        X0["x_0 (data)"] -->|"+ noise"| X1["x_1"]
        X1 -->|"+ noise"| X2["x_2"]
        X2 -->|"..."| XT["x_T (pure noise)"]
    end
    subgraph "Reverse Process (denoise)"
        XT2["x_T (noise)"] -->|"neural net"| XR2["x_{T-1}"]
        XR2 -->|"neural net"| XR1["x_{T-2}"]
        XR1 -->|"..."| XR0["x_0 (generated data)"]
    end
```

### MCMC: Markov Chain Monte Carlo

A volte devi campionare da una distribuzione $p(x)$ che sai valutare (a meno di una costante) ma da cui non puoi campionare direttamente. Le posterior bayesiane sono l'esempio classico: conosci la verosimiglianza per la prior, ma la costante di normalizzazione è intrattabile.

**Metropolis-Hastings** costruisce una catena di Markov la cui distribuzione stazionaria è $p(x)$:

1. Parti da una posizione $x$
2. Proponi una nuova posizione $x'$ da una distribuzione di proposta $Q(x' \mid x)$
3. Calcola il rapporto di accettazione: $a = p(x') Q(x \mid x') / (p(x) Q(x' \mid x))$
4. Accetta $x'$ con probabilità $\min(1, a)$. Altrimenti resta in $x$.
5. Ripeti.

Se $Q$ è simmetrica (per esempio $Q(x' \mid x) = Q(x \mid x') = \mathcal{N}(x, \sigma^2){}$), il rapporto si semplifica in $a = p(x') / p(x)$. Ti serve solo il rapporto tra probabilità: la costante di normalizzazione si cancella.

La catena converge a $p(x)$ sotto condizioni miti. Ma la convergenza può essere lenta se la proposta è troppo piccola (passeggiata casuale) o troppo grande (molti rifiuti). Calibrare la proposta è l'arte dell'MCMC.

**Perché funziona.** Il rapporto di accettazione garantisce il bilancio dettagliato: la probabilità di essere in $x$ e spostarsi in $x'$ è uguale alla probabilità di essere in $x'$ e spostarsi in $x$. Il bilancio dettagliato implica che $p(x)$ è la distribuzione stazionaria della catena. Quindi, dopo abbastanza passi, i campioni provengono da $p(x)$.

**Considerazioni pratiche:**
- **Burn-in**: scarta i primi $N$ campioni. La catena ha bisogno di tempo per raggiungere la distribuzione stazionaria a partire dal punto iniziale.
- **Thinning**: tieni un campione ogni $k$ per ridurre l'autocorrelazione.
- **Catene multiple**: esegui più catene da punti di partenza diversi. Se convergono alla stessa distribuzione, hai un indizio di convergenza.
- **Tasso di accettazione**: per proposte gaussiane in $d$ dimensioni, il tasso di accettazione ottimale è circa il 23% (Roberts & Rosenthal, 2001). Troppo alto significa che la catena si muove appena. Troppo basso significa che rifiuta tutto.

### Processi stocastici nell'AI

| Processo | Applicazione AI |
|---------|---------------|
| Passeggiata casuale | Esplorazione nell'RL, embedding Node2Vec |
| Catena di Markov | Generazione di testo, campionamento MCMC |
| Moto browniano | Modelli di diffusione (processo diretto) |
| Dinamica di Langevin | Modelli generativi basati su score, SGLD |
| Processo decisionale di Markov | Apprendimento per rinforzo |
| Metropolis-Hastings | Inferenza bayesiana, campionamento della posterior |

```figure
random-walk-diffusion
```

## Costruiscilo

### Passo 1: simulatore di passeggiata casuale

```python
import numpy as np

def random_walk_1d(n_steps, seed=None):
    rng = np.random.RandomState(seed)
    steps = rng.choice([-1, 1], size=n_steps)
    positions = np.concatenate([[0], np.cumsum(steps)])
    return positions


def random_walk_2d(n_steps, seed=None):
    rng = np.random.RandomState(seed)
    directions = rng.choice(4, size=n_steps)
    dx = np.zeros(n_steps)
    dy = np.zeros(n_steps)
    dx[directions == 0] = 1   # right
    dx[directions == 1] = -1  # left
    dy[directions == 2] = 1   # up
    dy[directions == 3] = -1  # down
    x = np.concatenate([[0], np.cumsum(dx)])
    y = np.concatenate([[0], np.cumsum(dy)])
    return x, y
```

La passeggiata 1D memorizza le somme cumulative. Ogni passo è +1 o -1. Dopo $n$ passi, la posizione è la somma. La varianza cresce linearmente con $n$, quindi la deviazione standard cresce come $\sqrt{n}$.

### Passo 2: catena di Markov

```python
class MarkovChain:
    def __init__(self, transition_matrix, state_names=None):
        self.P = np.array(transition_matrix, dtype=float)
        self.n_states = len(self.P)
        self.state_names = state_names or [str(i) for i in range(self.n_states)]

    def step(self, current_state, rng=None):
        if rng is None:
            rng = np.random.RandomState()
        probs = self.P[current_state]
        return rng.choice(self.n_states, p=probs)

    def simulate(self, start_state, n_steps, seed=None):
        rng = np.random.RandomState(seed)
        states = [start_state]
        current = start_state
        for _ in range(n_steps):
            current = self.step(current, rng)
            states.append(current)
        return states

    def stationary_distribution(self):
        eigenvalues, eigenvectors = np.linalg.eig(self.P.T)
        idx = np.argmin(np.abs(eigenvalues - 1.0))
        stationary = np.real(eigenvectors[:, idx])
        stationary = stationary / stationary.sum()
        return np.abs(stationary)
```

La distribuzione stazionaria è l'autovettore sinistro di $P$ con autovalore 1. Lo troviamo calcolando gli autovettori di $P^T$ (la trasposizione trasforma gli autovettori sinistri in autovettori destri).

### Passo 3: dinamica di Langevin

```python
def langevin_dynamics(grad_U, x0, dt, temperature, n_steps, seed=None):
    rng = np.random.RandomState(seed)
    x = np.array(x0, dtype=float)
    trajectory = [x.copy()]
    for _ in range(n_steps):
        noise = rng.randn(*x.shape)
        x = x - dt * grad_U(x) + np.sqrt(2 * temperature * dt) * noise
        trajectory.append(x.copy())
    return np.array(trajectory)
```

Il gradiente spinge $x$ verso l'energia bassa. Il rumore gli impedisce di restare bloccato. All'equilibrio, la distribuzione dei campioni è proporzionale a $\exp(-U(x)/\text{temperature})$.

### Passo 4: Metropolis-Hastings

```python
def metropolis_hastings(target_log_prob, proposal_std, x0, n_samples, seed=None):
    rng = np.random.RandomState(seed)
    x = np.array(x0, dtype=float)
    samples = [x.copy()]
    accepted = 0
    for _ in range(n_samples - 1):
        x_proposed = x + rng.randn(*x.shape) * proposal_std
        log_ratio = target_log_prob(x_proposed) - target_log_prob(x)
        if np.log(rng.rand()) < log_ratio:
            x = x_proposed
            accepted += 1
        samples.append(x.copy())
    acceptance_rate = accepted / (n_samples - 1)
    return np.array(samples), acceptance_rate
```

L'algoritmo propone un nuovo punto, controlla se ha probabilità più alta (oppure lo accetta con probabilità proporzionale al rapporto) e ripete. Il tasso di accettazione dovrebbe essere intorno al 23-50% per un buon mescolamento.

## Usalo

In pratica si usano librerie consolidate per questi algoritmi. Ma capire i meccanismi conta per il debugging e la calibrazione.

```python
import numpy as np

rng = np.random.RandomState(42)
walk = np.cumsum(rng.choice([-1, 1], size=10000))
print(f"Final position: {walk[-1]}")
print(f"Expected distance: {np.sqrt(10000):.1f}")
print(f"Actual distance: {abs(walk[-1])}")
```

### numpy per le matrici di transizione

```python
import numpy as np

P = np.array([[0.7, 0.1, 0.2],
              [0.3, 0.4, 0.3],
              [0.4, 0.2, 0.4]])

distribution = np.array([1.0, 0.0, 0.0])
for _ in range(100):
    distribution = distribution @ P

print(f"Stationary distribution: {np.round(distribution, 4)}")
```

Moltiplica ripetutamente la distribuzione iniziale per $P$. Dopo abbastanza iterazioni, converge alla distribuzione stazionaria indipendentemente da dove hai iniziato. È il metodo delle potenze per trovare l'autovettore sinistro dominante.

### Collegamenti con i framework reali

- **PyTorch diffusion:** il `DDPMScheduler` di Hugging Face `diffusers` implementa le catene di Markov diretta e inversa
- **NumPyro / PyMC:** usano MCMC (il sampler NUTS, che migliora Metropolis-Hastings) per l'inferenza bayesiana
- **Gymnasium (RL):** la funzione di step dell'ambiente definisce un processo decisionale di Markov

### Verificare la convergenza di una catena di Markov

```python
import numpy as np

P = np.array([[0.9, 0.1], [0.3, 0.7]])

eigenvalues = np.linalg.eigvals(P)
spectral_gap = 1 - sorted(np.abs(eigenvalues))[-2]
print(f"Eigenvalues: {eigenvalues}")
print(f"Spectral gap: {spectral_gap:.4f}")
print(f"Approximate mixing time: {1/spectral_gap:.1f} steps")
```

Lo spectral gap ti dice quanto in fretta la catena dimentica lo stato iniziale. Un gap di 0.2 significa circa 5 passi per mescolare. Un gap di 0.01 significa circa 100 passi. Controllalo sempre prima di lanciare simulazioni lunghe: una catena che mescola lentamente spreca calcolo.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-stochastic-process-advisor.md` -- un prompt che aiuta a individuare quale framework di processi stocastici si applica a un dato problema

## Collegamenti

| Concetto | Dove compare |
|---------|------------------|
| Passeggiata casuale | Embedding su grafo Node2Vec, esplorazione nell'RL |
| Catena di Markov | Generazione di token negli LLM, campionamento MCMC |
| Moto browniano | Processo di diffusione diretto in DDPM, modelli basati su SDE |
| Dinamica di Langevin | Modelli generativi basati su score, stochastic gradient Langevin dynamics (SGLD) |
| Distribuzione stazionaria | Obiettivo di convergenza dell'MCMC, PageRank |
| Metropolis-Hastings | Campionamento della posterior bayesiana, simulated annealing |
| Temperatura | Campionamento negli LLM, esplorazione di Boltzmann nell'RL, simulated annealing |
| Tempo di mescolamento | Velocità di convergenza dell'MCMC, analisi dello spectral gap |
| Stato assorbente | Token di fine sequenza, stati terminali nell'RL |
| Bilancio dettagliato | Garanzia di correttezza dei sampler MCMC |

I modelli di diffusione meritano un'attenzione particolare. DDPM (Ho et al., 2020) definisce una catena di Markov diretta:

```math
q(x_t \mid x_{t-1}) = \mathcal{N}\left(x_t; \sqrt{1-\beta_t} \, x_{t-1}, \beta_t I\right)
```

dove $\beta_t$ è uno schedule del rumore. Dopo $T$ passi, $x_T$ è approssimativamente $\mathcal{N}(0, I)$. Il processo inverso è parametrizzato da una rete neurale che prevede il rumore:

```math
p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\left(x_{t-1}; \mu_\theta(x_t, t), \sigma_t^2 I\right)
```

Ogni passo di generazione è un passo in una catena di Markov appresa. Capire le catene di Markov significa capire come e perché i modelli di diffusione generano dati.

SGLD (Stochastic Gradient Langevin Dynamics) combina la discesa del gradiente su mini-batch con il rumore di Langevin. Invece di calcolare il gradiente completo, usi una stima stocastica e aggiungi rumore calibrato. Man mano che il learning rate decresce, SGLD passa dall'ottimizzazione al campionamento: ottieni campioni approssimati della posterior bayesiana senza costi aggiuntivi. È uno dei modi più semplici per ottenere stime di incertezza da una rete neurale.

L'idea chiave che attraversa tutti questi collegamenti: i processi stocastici non sono solo strumenti teorici. Sono i meccanismi di calcolo dentro i moderni sistemi di AI. Quando regoli la temperatura di un LLM, stai regolando una catena di Markov. Quando addestri un modello di diffusione, stai imparando a invertire un processo simile al moto browniano. Quando esegui l'inferenza bayesiana, stai costruendo una catena che converge alla posterior.

## Esercizi

1. **Simula 1000 passeggiate casuali di 10000 passi.** Fai il grafico della distribuzione delle posizioni finali. Verifica che sia approssimativamente gaussiana con media 0 e deviazione standard $\sqrt{10000} = 100$.

2. **Costruisci un generatore di testo con una catena di Markov.** Addestralo su un piccolo corpus: per ogni parola, conta le transizioni verso la parola successiva. Costruisci la matrice di transizione. Genera nuove frasi campionando dalla catena.

3. **Implementa il simulated annealing** con Metropolis-Hastings. Parti da temperatura alta (accetta quasi tutto) e raffredda gradualmente (accetta solo i miglioramenti). Usalo per trovare il minimo di una funzione con molti minimi locali.

4. **Confronta la dinamica di Langevin a temperature diverse.** Campiona da un potenziale a doppia buca $U(x) = (x^2 - 1)^2$. A bassa temperatura, i campioni si raggruppano in una buca. Ad alta temperatura, si distribuiscono su entrambe. Trova la temperatura critica a cui la catena mescola tra le buche.

5. **Implementa il processo di diffusione diretto.** Parti da un segnale 1D (per esempio un'onda sinusoidale). Aggiungi rumore progressivamente in 100 passi con uno schedule lineare del rumore. Mostra come il segnale degrada fino a diventare puro rumore. Poi implementa un semplice denoiser che inverte il processo (anche uno ingenuo che sottrae semplicemente il rumore stimato).

### Suggerimenti

**Esercizio 1.** Chiama `random_walk_1d(10000, seed=i)` per 1000 seed e conserva ogni posizione finale. Controlla che la media sia vicina a 0, la deviazione standard sia vicina a 100 e che circa il 68% delle posizioni finali stia tra -100 e 100.

**Esercizio 2.** Conta ogni coppia di parole, poi dividi ogni riga per il suo totale in modo che ogni riga sommi a 1. Passa la matrice a `MarkovChain(transition_matrix, state_names)` e chiama `simulate`. Controlla che ogni coppia di parole nel tuo output compaia anche nel corpus.

**Esercizio 3.** Accetta un punto peggiore con probabilità $\exp(-\Delta / T)$ e moltiplica $T$ per un fattore come 0.99 dopo ogni passo. Prova su una funzione di cui conosci il minimo e controlla la tua risposta con una ricerca a griglia fine.

**Esercizio 4.** Il gradiente è $4x(x^2 - 1)$, quindi passalo a `langevin_dynamics(grad_U, x0, dt, temperature, n_steps)`. La barriera in $x = 0$ ha altezza 1, quindi conta quante volte cambia il segno di $x$ per temperature da 0.05 a 1 e cerca la temperatura a cui il conteggio comincia a salire rapidamente.

**Esercizio 5.** Chiama `diffusion_forward(signal, 100)` e calcola $\bar{\alpha}$ all'ultimo passo come prodotto dei $(1 - \beta_t)$. Se $\bar{\alpha}$ è lontano da 0, il segnale non è ancora puro rumore, quindi aumenta `beta_end`. Prova prima il tuo denoiser con il vero rumore: allora $(x_t - \sqrt{1 - \bar{\alpha}_t} \epsilon)/\sqrt{\bar{\alpha}_t}$ deve restituire esattamente il segnale originale.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Passeggiata casuale | "Movimento a lancio di moneta" | Un processo in cui la posizione cambia con incrementi casuali a ogni passo |
| Proprietà di Markov | "Senza memoria" | Il futuro dipende solo dallo stato presente, non dalla storia |
| Matrice di transizione | "La tabella delle probabilità" | $P[i][j]$ = probabilità di passare dallo stato $i$ allo stato $j$ |
| Distribuzione stazionaria | "La media di lungo periodo" | La distribuzione $\pi$ per cui $\pi P = \pi$: l'equilibrio della catena |
| Moto browniano | "Tremolio casuale" | Il limite a tempo continuo di una passeggiata casuale, $B(t) \sim \mathcal{N}(0, t)$ |
| Dinamica di Langevin | "Discesa del gradiente con rumore" | Regola di aggiornamento che combina gradiente deterministico e perturbazione casuale |
| MCMC | "Camminare verso il target" | Costruire una catena di Markov la cui distribuzione stazionaria è quella che vuoi |
| Metropolis-Hastings | "Proponi e accetta/rifiuta" | Algoritmo MCMC che usa rapporti di accettazione per garantire la convergenza |
| Temperatura | "La manopola della casualità" | Parametro che controlla il compromesso tra esplorazione e sfruttamento |
| Processo di diffusione | "Rumore in entrata, rumore in uscita" | Diretto: aggiunge gradualmente rumore. Inverso: lo rimuove gradualmente. Genera dati. |

## Letture consigliate

- **Ho, Jain, Abbeel (2020)** -- "Denoising Diffusion Probabilistic Models." Il paper DDPM che ha lanciato la rivoluzione dei modelli di diffusione. Derivazione chiara delle catene di Markov diretta e inversa.
- **Song & Ermon (2019)** -- "Generative Modeling by Estimating Gradients of the Data Distribution." Approccio basato su score che usa la dinamica di Langevin per il campionamento.
- **Roberts & Rosenthal (2004)** -- "General state space Markov chains and MCMC algorithms." La teoria su quando e perché l'MCMC funziona.
- **Norris (1997)** -- "Markov Chains." Il libro di testo standard. Copre convergenza, distribuzioni stazionarie e tempi di raggiungimento.
- **Welling & Teh (2011)** -- "Bayesian Learning via Stochastic Gradient Langevin Dynamics." Combina l'SGD con la dinamica di Langevin per un'inferenza bayesiana scalabile.
