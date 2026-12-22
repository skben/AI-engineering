# Flow matching e rectified flow

> I modelli di diffusione richiedono 20-50 passi di campionamento perché percorrono un cammino curvo dal rumore ai dati. Il flow matching (Lipman et al., 2023) e il rectified flow (Liu et al., 2022) hanno addestrato percorsi rettilinei. Percorsi più dritti significano meno passi, quindi un'inferenza più veloce. Stable Diffusion 3, Flux.1 e AudioCraft 2 sono passati tutti al flow matching nel 2024.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 8 · 06 (DDPM), Phase 1 · Calculus
**Time:** ~45 minutes

## Il problema

Il processo inverso di DDPM è una camminata stocastica di 1000 passi da $\mathcal{N}(0, I)$ fino alla distribuzione dei dati. DDIM l'ha ridotto a 20-50 passi deterministici. Vuoi meno passi, idealmente uno. L'ostacolo è che l'ODE che risolve il processo inverso è stiff; il percorso è curvo.

Se potessi addestrare il modello in modo che il percorso dal rumore ai dati fosse una *linea retta*, basterebbe un solo passo di Eulero da $t=1$ a $t=0$. Il flow matching lo costruisce direttamente: definisci un'interpolazione rettilinea da $x_1 \sim \mathcal{N}(0, I)$ a $x_0 \sim \text{data}$, addestri un campo vettoriale $v_\theta(x, t)$ a riprodurne la derivata temporale, e integri in inferenza.

Il rectified flow (Liu 2022) va oltre: raddrizza iterativamente i percorsi con una procedura di reflow che produce una ODE via via più vicina alla linearità. Dopo due iterazioni di reflow, un campionatore a 2 passi eguaglia la qualità di DDPM a 50 passi.

## Il concetto

![Flow matching: interpolazione rettilinea tra rumore e dati](../assets/flow-matching.svg)

### Flusso rettilineo

Definisci:

```math
x_t = t \cdot x_1 + (1 - t) \cdot x_0, \quad t \in [0, 1]
```

dove $x_0 \sim \text{data}$ e $x_1 \sim \mathcal{N}(0, I)$. La derivata temporale lungo questa retta è costante:

```math
\frac{dx_t}{dt} = x_1 - x_0
```

Definisci un campo vettoriale neurale $v_\theta(x_t, t)$ e addestralo a riprodurre questa derivata:

```math
L = \mathbb{E}_{x_0, x_1, t} \left\lVert v_\theta(x_t, t) - (x_1 - x_0) \right\rVert^2
```

Questa è la loss di **conditional flow matching** (Lipman 2023). L'addestramento è senza simulazione: non srotoli mai l'ODE. Basta campionare $(x_0, x_1, t)$ e fare regressione.

### Campionamento

In inferenza, integra il campo vettoriale appreso *all'indietro* nel tempo:

```math
x_{t-\Delta t} = x_t - \Delta t \cdot v_\theta(x_t, t)
```

Parti da $x_1 \sim \mathcal{N}(0, I)$, scendi con passi di Eulero fino a $t=0$.

### Rectified flow (Liu 2022)

Il flusso rettilineo funziona, ma i percorsi appresi *non sono davvero dritti*: si curvano perché molte $x_0$ possono mappare sulla stessa $x_1$. Il passo di reflow del rectified flow:

1. Addestra il modello di flusso $v_1$ con accoppiamenti casuali.
2. Campiona N coppie $(x_1, x_0)$ integrando $v_1$ da $x_1$ fino al suo punto di arrivo $x_0$.
3. Addestra $v_2$ su quegli esempi accoppiati. Poiché le coppie ora sono "abbinate dall'ODE", l'interpolante rettilinea tra di esse è davvero più piatta.
4. Ripeti.

In pratica 2 iterazioni di reflow ti portano a un comportamento quasi lineare, rendendo possibile l'inferenza a 2-4 passi. SDXL-Turbo, SD3-Turbo e LCM sono tutti modelli distillati a partire dal flow matching.

### Perché ha vinto sulle immagini nel 2024

Tre ragioni:

1. **Addestramento senza simulazione**: nessun srotolamento dell'ODE durante l'addestramento, banale da implementare.
2. **Geometria della loss migliore**: i percorsi rettilinei hanno un rapporto segnale-rumore coerente, mentre la ε-loss di DDPM ha un SNR pessimo ai bordi dello schedule.
3. **Inferenza più veloce**: 4-8 passi a qualità SDXL-Turbo; 1 passo con la distillazione per consistenza.

## Flow matching vs DDPM — la connessione esatta

Il flow matching con un percorso condizionale gaussiano è diffusione *con uno specifico schedule di rumore*. Scegli lo schedule $x_t = \alpha(t) x_0 + \sigma(t) x_1$ e il flow matching recupera la diffusione riformulata alla Stratonovich con $v = \alpha' \cdot x_0 - \sigma' \cdot x_1$. I due sono algebricamente equivalenti per i percorsi gaussiani.

Ciò che il flow matching ha aggiunto: la *chiarezza* del bersaglio (una semplice velocità), una loss più pulita e la libertà di sperimentare con interpolanti non gaussiani.

```figure
normalizing-flow
```

## Costruiscilo

`code/main.py` implementa il flow matching 1-D su una mistura gaussiana a due modi. Il campo vettoriale $v_\theta(x, t)$ è un piccolo MLP addestrato con il bersaglio rettilineo. In inferenza, integra 1, 2, 4 e 20 passi di Eulero e confronta la qualità dei campioni.

### Passo 1: loss di addestramento

```python
def train_step(x0, net, rng, lr):
    x1 = rng.gauss(0, 1)
    t = rng.random()
    x_t = t * x1 + (1 - t) * x0
    target = x1 - x0
    pred = net_forward(x_t, t)
    loss = (pred - target) ** 2
    # backprop + update
```

### Passo 2: inferenza multi-passo

```python
def sample(net, num_steps):
    x = rng.gauss(0, 1)
    for i in range(num_steps):
        t = 1.0 - i / num_steps
        dt = 1.0 / num_steps
        x -= dt * net_forward(x, t)
    return x
```

### Passo 3: confronta il numero di passi

Aspettati che il campionatore a 4 passi eguagli già la qualità di quello a 20 passi: una cosa importante per la latenza.

## Insidie

- **Parametrizzazione del tempo.** Il flow matching usa $t \in [0, 1]$ con $t=0$ sui dati, $t=1$ sul rumore. DDPM usa $t \in [0, T]$ con $t=0$ sui dati, $t=T$ sul rumore. Stessa direzione, scala diversa. I paper sbagliano continuamente.
- **Scelta dello schedule.** La retta del rectified flow è "lo" schedule del flow matching, ma puoi usare un campionamento di t coseno o logit-normale (lo fa SD3) per una migliore copertura della scala.
- **Costo del reflow.** Generare il dataset accoppiato per il reflow costa un'intera inferenza per campione. Fai il reflow solo quando ti serve davvero un'inferenza a 1-2 passi.
- **Il classifier-free guidance si applica ancora.** Basta sostituire $\epsilon$ con $v$ nella combinazione lineare: $v_{\text{cfg}} = (1+w) v_{\text{cond}} - w v_{\text{uncond}}$.

## Usalo

| Caso d'uso | Stack 2026 |
|----------|-----------|
| Text-to-image, massima qualità | Flow matching: SD3, Flux.1-dev |
| Text-to-image, 1-4 passi | Flow matching distillato: Flux.1-schnell, SD3-Turbo, SDXL-Turbo |
| Inferenza in tempo reale | Distillazione per consistenza da una base flow-matched (LCM, PCM) |
| Generazione audio | Flow matching: Stable Audio 2.5, AudioCraft 2 |
| Generazione video | Flow matching misto a diffusione (Sora, Veo, Stable Video) |
| Scienza / fisica (traiettorie di particelle, molecole) | Flow matching + campo vettoriale equivariante |

Ogni volta che un paper dice "più veloce della diffusione" nel 2025-2026, quasi sempre si tratta di flow matching + distillazione.

## Mettilo in produzione

Salva `outputs/skill-fm-tuner.md`. La skill prende la specifica di un modello in stile diffusione e la converte in una configurazione di addestramento per flow matching: scelta dello schedule, distribuzione di campionamento del tempo (uniforme / logit-normale), ottimizzatore, piano di reflow, numero di passi obiettivo, protocollo di valutazione.

## Esercizi

1. **Facile.** Esegui `code/main.py` e confronta l'MSE a 1 passo contro quello a 20 passi rispetto alla vera distribuzione dei dati.
2. **Medio.** Passa dal campionamento uniforme di $t$ a quello logit-normale (concentra il campionamento a metà di t). La qualità del modello migliora?
3. **Difficile.** Implementa un'iterazione di reflow: genera coppie $(x_0, x_1)$ integrando il primo modello, addestra un secondo modello sulle coppie e confronta la qualità dei campioni a 1 passo.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Flow matching | "Diffusione rettilinea" | Addestra $v_\theta(x, t)$ a riprodurre $x_1 - x_0$ lungo un'interpolante. |
| Rectified flow | "Reflow" | Procedura iterativa che raddrizza i flussi appresi. |
| Campo di velocità | "v_θ" | Output del modello: la direzione in cui muovere $x_t$. |
| Interpolante rettilinea | "Il percorso" | $x_t = (1-t) \cdot x_0 + t \cdot x_1$; derivata bersaglio banale. |
| Campionatore di Eulero | "Risolutore ODE del 1° ordine" | L'integratore più semplice; funziona bene quando i percorsi sono dritti. |
| t logit-normale | "Campionamento SD3" | Concentra il campionamento di $t$ verso i valori medi dove i gradienti sono più forti. |
| Distillazione per consistenza | "Campionatore a 1 passo" | Addestra uno studente a mappare qualsiasi $x_t$ direttamente su $x_0$. |
| CFG con velocità | "v-CFG" | $v_{\text{cfg}} = (1+w) v_{\text{cond}} - w v_{\text{uncond}}$; stesso trucco, nuova variabile. |

## Nota di produzione: Flux.1-schnell è il flow matching alla massima velocità

La vittoria del flow matching in produzione è Flux.1-schnell: un DiT flow-matched distillato a 1-4 passi di inferenza mantenendo una qualità da Flux-dev. Il notebook di Niels "Run Flux on an 8GB machine" è la ricetta di deployment di riferimento: codifica T5 + CLIP, denoising MMDiT quantizzato (in 4 passi per schnell contro 50 per dev), decodifica VAE. La contabilità dei costi:

| Variante | Passi | Latenza a 1024² su L4 | FLOP totali (relativi) |
|---------|-------|------------------------|------------------------|
| Flux.1-dev (grezzo) | 50 | ~15 s | 1.0× |
| Flux.1-schnell | 4 | ~1.2 s | 0.08× (12× più veloce) |
| SDXL-base | 30 | ~4 s | 0.25× |
| SDXL-Lightning 2 passi | 2 | ~0.3 s | 0.03× |

La regola di produzione: **base flow-matched + distillazione = il default del 2026 per il text-to-image veloce.** Ogni grande fornitore distribuisce questa combinazione: SD3-Turbo (SD3 + flow + distillazione), Flux-schnell (Flux-dev + raddrizzamento rectified-flow), CogView-4-Flash. Le basi di pura diffusione esistono solo per i checkpoint legacy.

## Letture consigliate

- [Liu, Gong, Liu (2022). Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003) — rectified flow.
- [Lipman et al. (2023). Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) — flow matching.
- [Esser et al. (2024). Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206) — SD3, rectified flow su larga scala.
- [Albergo, Vanden-Eijnden (2023). Stochastic Interpolants](https://arxiv.org/abs/2303.08797) — framework generale che copre FM + diffusione.
- [Song et al. (2023). Consistency Models](https://arxiv.org/abs/2303.01469) — distillazione a 1 passo di diffusione / flow.
- [Sauer et al. (2023). Adversarial Diffusion Distillation (SDXL-Turbo)](https://arxiv.org/abs/2311.17042) — variante turbo.
- [Black Forest Labs (2024). Flux.1 models](https://blackforestlabs.ai/announcing-black-forest-labs/) — flow matching in produzione.
