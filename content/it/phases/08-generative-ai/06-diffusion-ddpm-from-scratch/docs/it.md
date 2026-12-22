# Modelli di diffusione: DDPM da zero

> Ho, Jain e Abbeel (2020) hanno dato al settore una ricetta a cui non ha più rinunciato. Distruggi i dati con il rumore in mille piccoli passi. Addestra una sola rete neurale a predire il rumore. Inverti il processo in fase di inferenza. Oggi ogni modello mainstream per immagini, video, 3D e musica gira su questo ciclo, magari con flow matching o trucchi di consistency sopra.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 3 · 02 (Backprop), Phase 8 · 02 (VAE)
**Time:** ~75 minutes

## Il problema

Vuoi un campionatore per $p_{\text{data}}(x)$. Le GAN giocano un gioco minimax che spesso diverge. I VAE producono campioni sfocati a causa di un decoder gaussiano. Quello che vuoi davvero è un obiettivo di addestramento che sia (a) una sola loss stabile (niente punto di sella, niente minimax), (b) un limite inferiore di $\log p(x)$ (così hai le verosimiglianze) e (c) capace di produrre campioni di qualità allo stato dell'arte (SOTA).

Sohl-Dickstein et al. (2015) avevano una risposta teorica: definire una catena di Markov $q(x_t \mid x_{t-1})$ che aggiunge gradualmente rumore gaussiano e addestrare una catena inversa $p_\theta(x_{t-1} \mid x_t)$ a rimuoverlo. Ho, Jain e Abbeel (2020) hanno mostrato che la loss si poteva ridurre a una riga, cioè predire il rumore, e hanno ripulito la matematica. Nel 2020 era una curiosità. Nel 2021 produceva campioni allo stato dell'arte. Nel 2022 è diventato Stable Diffusion. Nel 2026 è il substrato di tutto.

## Il concetto

![DDPM: rumore in avanti, denoising all'indietro](../assets/ddpm.svg)

**Processo in avanti $q$.** Aggiungi rumore gaussiano in $T$ piccoli passi. La forma chiusa, cioè il motivo per cui la matematica è trattabile, è che anche il passo cumulativo è gaussiano:

```math
q(x_t \mid x_0) = \mathcal{N}\left( \sqrt{\bar{\alpha}_t} \cdot x_0, (1 - \bar{\alpha}_t) \cdot I \right)
```

dove $\bar\alpha_t = \prod_{s=1}^{t} (1 - \beta_s)$ per uno schedule di $\beta_t$. Scegli $\beta_t$ da 1e-4 a 0.02, in modo lineare su $T=1000$ passi, e $x_T$ sarà circa $\mathcal{N}(0, I)$.

**Processo inverso $p_\theta$.** Impara una rete neurale $\epsilon_\theta(x_t, t)$ che predice il rumore che è stato aggiunto. Dato $x_t$, rimuovi il rumore così:

```math
x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \cdot \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \cdot \epsilon_\theta(x_t, t) \right) + \sigma_t \cdot z
```

dove $\sigma_t$ è $\sqrt{\beta_t}$ oppure una varianza appresa. L'espressione è brutta, ma è solo algebra: si risolve per $x_{t-1}$ data la posterior $q(x_{t-1} \mid x_t, x_0)$ e si sostituisce $x_0$ con la sua stima ottenuta dal rumore predetto.

**Loss di addestramento.**

```math
L_{\text{simple}} = \mathbb{E}_{x_0, t, \epsilon} \left[ \left\lVert \epsilon - \epsilon_\theta\left( \sqrt{\bar{\alpha}_t} \cdot x_0 + \sqrt{1 - \bar{\alpha}_t} \cdot \epsilon, t \right) \right\rVert^2 \right]
```

Campiona $x_0$ dai dati, scegli un $t$ casuale, campiona $\epsilon \sim \mathcal{N}(0, I)$, calcola in un colpo solo la versione rumorosa $x_t$ con la forma chiusa e fai la regressione sul rumore. Una sola loss, niente minimax, niente KL, niente trucchi di riparametrizzazione.

**Campionamento.** Parti da $x_T \sim \mathcal{N}(0, I)$. Itera il passo inverso da $t = T$ fino a 1. Fatto.

## Perché funziona

Tre intuizioni:

1. **Rimuovere il rumore è facile; generare è difficile.** A $t=T$ i dati sono rumore puro: la rete deve risolvere un problema banale. A $t=0$ la rete deve solo ripulire qualche pixel. Ai $t$ intermedi il problema è difficile, ma la rete riceve molti gradienti che passano per gli stessi pesi da ogni livello di rumore.

2. **Score matching sotto mentite spoglie.** Vincent (2011) ha dimostrato che predire il rumore equivale a stimare $\nabla_x \log q(x_t \mid x_0)$, lo *score*. La SDE inversa usa questo score per risalire il gradiente della densità: una passeggiata casuale guidata verso le regioni ad alta probabilità.

3. **L'ELBO si riduce a un semplice MSE.** Il limite inferiore variazionale completo ha un termine KL per ogni timestep. Con la parametrizzazione di DDPM questi termini KL si semplificano in un MSE sulla predizione del rumore con coefficienti specifici; Ho ha eliminato i coefficienti (chiamandola loss "simple") e la qualità è *migliorata*.

```figure
diffusion-denoise
```

## Costruiscilo

`code/main.py` implementa un DDPM 1-D. I dati sono una miscela a due mode. La "rete" è un piccolo MLP che prende $(x_t, t)$ e restituisce il rumore predetto. L'addestramento è la loss di una riga. Il campionamento itera la catena inversa.

### Passo 1: lo schedule in avanti (forma chiusa)

```python
betas = [1e-4 + (0.02 - 1e-4) * t / (T - 1) for t in range(T)]
alphas = [1 - b for b in betas]
alpha_bars = []
cum = 1.0
for a in alphas:
    cum *= a
    alpha_bars.append(cum)
```

### Passo 2: campiona `x_t` in un colpo solo

```python
def forward_sample(x0, t, alpha_bars, rng):
    a_bar = alpha_bars[t]
    eps = rng.gauss(0, 1)
    x_t = math.sqrt(a_bar) * x0 + math.sqrt(1 - a_bar) * eps
    return x_t, eps
```

### Passo 3: un passo di addestramento

```python
def train_step(x0, model, alpha_bars, rng):
    t = rng.randrange(T)
    x_t, eps = forward_sample(x0, t, alpha_bars, rng)
    eps_hat = model_forward(model, x_t, t)
    loss = (eps - eps_hat) ** 2
    return loss, gradient_step(model, ...)
```

### Passo 4: campionamento inverso

```python
def sample(model, alpha_bars, T, rng):
    x = rng.gauss(0, 1)
    for t in range(T - 1, -1, -1):
        eps_hat = model_forward(model, x, t)
        beta_t = 1 - alphas[t]
        x = (x - beta_t / math.sqrt(1 - alpha_bars[t]) * eps_hat) / math.sqrt(alphas[t])
        if t > 0:
            x += math.sqrt(beta_t) * rng.gauss(0, 1)
    return x
```

Per un problema 1-D con 40 timestep e un MLP da 24 unità, questo codice impara la miscela a due mode in circa 200 epoch.

## Condizionamento sul tempo

La rete deve sapere a quale timestep sta rimuovendo il rumore. Ci sono due opzioni standard:

- **Embedding sinusoidale.** Come il positional encoding del Transformer. $\text{embed}(t) = [\sin(t/\omega_0), \cos(t/\omega_0), \sin(t/\omega_1), \ldots]$. Passalo in un MLP e propagalo (broadcast) dentro la rete.
- **Condizionamento FiLM / group-norm.** Proietta l'embedding in scale/bias per canale (FiLM) a ogni blocco.

Il nostro codice giocattolo usa sinusoidale → concatenazione. Le U-Net di produzione usano FiLM.

## Insidie

- **Lo schedule conta moltissimo.** Il $\beta$ lineare è il default di DDPM, ma lo schedule coseno (Nichol & Dhariwal, 2021) dà una FID migliore a parità di calcolo. Cambia schedule se la qualità smette di migliorare.
- **L'embedding del timestep è fragile.** Passare $t$ grezzo come float funziona per il giocattolo 1-D, ma fallisce sulle immagini; usa sempre un embedding vero e proprio.
- **V-prediction contro ε-prediction.** Nei regimi estremi (t molto piccolo o molto grande), $\epsilon$ ha un pessimo rapporto segnale/rumore. La V-prediction ($v = \alpha \cdot \epsilon - \sigma \cdot x$) è più stabile; SDXL, SD3 e Flux la usano.
- **Classifier-free guidance.** In inferenza calcola sia l'$\epsilon$ condizionato sia quello non condizionato, poi $\epsilon_{\text{cfg}} = (1 + w) \cdot \epsilon_{\text{cond}} - w \cdot \epsilon_{\text{uncond}}$ con $w \approx 3\text{-}7$. Ne parliamo nella Lezione 08.
- **1000 passi sono tanti.** In produzione si usa DDIM (20-50 passi), DPM-Solver (10-20 passi) oppure la distillazione (1-4 passi). Vedi la Lezione 12.

## Usalo

| Ruolo | Stack tipico nel 2026 |
|------|-----------------------|
| Diffusione nello spazio dei pixel (piccola, giocattolo) | DDPM + U-Net |
| Diffusione latente per immagini | Encoder VAE + U-Net o DiT (Lezione 07) |
| Diffusione latente per video | DiT spazio-temporale (Sora, Veo, WAN) |
| Diffusione latente per audio | Encodec + diffusion transformer |
| Scienza (molecole, proteine, fisica) | Diffusione equivariante (EDM, RFdiffusion, AlphaFold3) |

La diffusione è la spina dorsale generativa universale. Il flow matching (Lezione 13) è il concorrente del 2024-2026 che di solito vince sulla velocità di inferenza a parità di qualità.

## Mettilo in produzione

Salva `outputs/skill-diffusion-trainer.md`. La skill prende un dataset + un budget di calcolo e restituisce: schedule (lineare/coseno/sigmoide), target di predizione (ε/v/x), numero di passi, scala di guidance, famiglia di sampler e un protocollo di valutazione.

## Esercizi

1. **Facile.** Cambia T da 40 a 10 in `code/main.py`. Come peggiora la qualità dei campioni (istogramma visivo degli output)? A quale T crolla la struttura a due mode?
2. **Medio.** Passa dalla ε-prediction alla v-prediction. Ricava di nuovo il passo inverso. Confronta la qualità finale dei campioni.
3. **Difficile.** Aggiungi la classifier-free guidance. Condiziona su un'etichetta di classe $c \in \lbrace 0, 1 \rbrace$, eliminala il 10% delle volte durante l'addestramento e al momento del campionamento usa $\epsilon = (1+w) \cdot \epsilon_{\text{cond}} - w \cdot \epsilon_{\text{uncond}}$. Misura il tasso di centratura della moda condizionata con $w = 0, 1, 3, 7$.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Processo in avanti | "Aggiungere rumore" | Catena di Markov fissa $q(x_t \mid x_{t-1})$ che distrugge i dati. |
| Processo inverso | "Denoising" | Catena appresa $p_\theta(x_{t-1} \mid x_t)$ che ricostruisce i dati. |
| Schedule β | "La scala del rumore" | Varianza per passo; lineare, coseno o sigmoide. |
| α̅ | "Alpha bar" | Prodotto cumulativo $\prod (1 - \beta)$; dà $x_t$ in forma chiusa a partire da $x_0$. |
| Simple loss | "MSE sul rumore" | $\lVert \epsilon - \epsilon_\theta(x_t, t) \rVert^2$; tutte le derivazioni variazionali si riducono a questo. |
| ε-prediction | "Predire il rumore" | L'output è il rumore aggiunto; DDPM standard. |
| V-prediction | "Predire la velocità" | L'output è $\alpha \cdot \epsilon - \sigma \cdot x$; condizionamento migliore su tutti i t. |
| DDPM | "Il paper" | Ho et al. 2020; β lineare, 1000 passi, U-Net. |
| DDIM | "Sampler deterministico" | Sampler non markoviano, 20-50 passi, stesso obiettivo di addestramento. |
| Classifier-free guidance | "CFG" | Mescola le predizioni del rumore condizionate e non condizionate per amplificare il condizionamento. |

## Nota di produzione: l'inferenza della diffusione è un problema di numero di passi

Il paper DDPM esegue T=1000 passi inversi. Nessuno lo porta in produzione così. Ogni stack di inferenza reale sceglie una di tre strategie, e ognuna corrisponde in modo pulito alla domanda tipica della produzione: "da dove viene la latenza?":

1. **Sampler più veloce, stesso modello.** DDIM (20-50 passi), DPM-Solver++ (10-20), UniPC (8-16). Sostituisce direttamente il ciclo inverso; i pesi addestrati di $\epsilon_\theta$ restano intatti. Riduce la latenza di 20-50×.
2. **Distillazione.** Addestra uno studente a imitare l'insegnante in meno passi: Progressive Distillation (2 → 1), Consistency Models (arbitrario → 1-4), LCM, SDXL-Turbo, SD3-Turbo. Riduce la latenza di altri 5-10×, ma richiede un nuovo addestramento.
3. **Caching e compilazione.** `torch.compile(unet, mode="reduce-overhead")`, i backend di diffusione di TensorRT-LLM, l'attenzione `xformers`/SDPA, pesi bf16. Riduce la latenza per passo di circa 2×. Si somma a (1) e (2).

Per un server di diffusione in produzione il discorso sul budget è lo stesso che la letteratura di produzione descrive per gli LLM: la latenza è `num_steps × step_cost + VAE_decode`, il throughput è `batch_size × (num_steps × step_cost)^-1`. Il TTFT è piccolo (un passo); l'equivalente del TPOT è il tempo di risposta completo, perché dal punto di vista dell'utente la generazione di immagini avviene "tutta in una volta".

## Letture consigliate

- [Sohl-Dickstein et al. (2015). Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/abs/1503.03585): il paper sulla diffusione, in anticipo sui tempi.
- [Ho, Jain, Abbeel (2020). Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239): DDPM.
- [Song, Meng, Ermon (2021). Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502): DDIM, meno passi.
- [Nichol & Dhariwal (2021). Improved DDPM](https://arxiv.org/abs/2102.09672): schedule coseno, varianza appresa.
- [Dhariwal & Nichol (2021). Diffusion Models Beat GANs on Image Synthesis](https://arxiv.org/abs/2105.05233): classifier guidance.
- [Ho & Salimans (2022). Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598): CFG.
- [Karras et al. (2022). Elucidating the Design Space of Diffusion-Based Generative Models (EDM)](https://arxiv.org/abs/2206.00364): notazione unificata, la ricetta più pulita.
