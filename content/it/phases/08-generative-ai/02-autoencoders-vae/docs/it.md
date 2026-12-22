# Autoencoder e Variational Autoencoder (VAE)

> Un autoencoder semplice comprime e poi ricostruisce. Memorizza. Non genera. Aggiungi un solo trucco — costringere il codice ad avere una forma gaussiana — e ottieni un campionatore. Quel singolo trucco, la riparametrizzazione $z = \mu + \sigma \cdot \epsilon$, è il motivo per cui ogni modello di immagini a diffusione latente e flow matching che usi nel 2026 ha un VAE in ingresso.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 3 · 02 (Backprop), Phase 3 · 07 (CNNs), Phase 8 · 01 (Taxonomy)
**Time:** ~75 minutes

## Il problema

Comprimi una cifra MNIST da 784 pixel in un codice di 16 numeri, poi ricostruiscila. Un autoencoder semplice otterrà un ottimo MSE di ricostruzione, ma lo spazio dei codici sarà un pasticcio grumoso. Scegli un punto a caso nello spazio dei codici, decodificalo e ottieni rumore. Non ha un campionatore. È un modello di compressione travestito.

Quello che vuoi davvero è: (a) lo spazio dei codici è una distribuzione pulita e liscia da cui puoi campionare — diciamo una gaussiana isotropa $\mathcal{N}(0, I)$, (b) decodificare qualsiasi campione produce una cifra plausibile e (c) encoder e decoder comprimono comunque bene. Tre obiettivi, un'architettura, una loss.

Il VAE di Kingma (2013) risolve il problema addestrando l'encoder a produrre una *distribuzione* $q(z \mid x) = \mathcal{N}(\mu(x), \sigma(x)^2)$, avvicinando quella distribuzione al prior $\mathcal{N}(0, I)$ con una penalità KL, e poi campionando $z$ da $q(z \mid x)$ prima di decodificare. In inferenza, scarta l'encoder, campiona $z \sim \mathcal{N}(0, I)$ e decodifica. È la penalità KL a costringere lo spazio dei codici a essere strutturato.

Nel 2026 i VAE raramente vengono distribuiti da soli — sono stati superati dalla diffusione per qualità grezza dell'immagine — ma sono l'encoder di scelta per ogni modello a diffusione latente (SD 1/2/XL/3, Flux, AudioCraft). Impara il VAE e imparerai il primo strato invisibile di ogni pipeline di immagini che usi.

## Il concetto

![Autoencoder vs VAE: il trucco della riparametrizzazione](../assets/vae.svg)

**Autoencoder.** $z = \text{encoder}(x)$, $\hat{x} = \text{decoder}(z)$, loss = $\lVert x - \hat{x} \rVert^2$. Spazio dei codici non strutturato.

**Encoder del VAE.** Produce due vettori: $\mu(x)$ e $\log \sigma^2(x)$. Questi definiscono $q(z \mid x) = \mathcal{N}(\mu, \mathop{\mathrm{diag}}(\sigma^2))$.

**Trucco della riparametrizzazione.** Campionare da $q(z \mid x)$ non è differenziabile. Riscrivi il campione come $z = \mu + \sigma \cdot \epsilon$ con $\epsilon \sim \mathcal{N}(0, I)$. Ora $z$ è una funzione deterministica di $(\mu, \sigma)$ più un rumore che non dipende dai parametri: i gradienti fluiscono attraverso `μ` e $\sigma$.

**Loss.** L'Evidence Lower BOund (ELBO), due termini:

```math
\begin{aligned}
\text{loss} &= \text{reconstruction} + \beta \cdot \mathrm{KL}[q(z \mid x) \,\Vert\, \mathcal{N}(0, I)] \\
&= \lVert x - \hat{x} \rVert^2 + \beta \cdot \sum_i \frac{\sigma_i^2 + \mu_i^2 - \log \sigma_i^2 - 1}{2}
\end{aligned}
```

La ricostruzione spinge $\hat{x}$ verso $x$. La KL spinge $q(z \mid x)$ verso il prior. I due termini si bilanciano a vicenda. $\beta$ piccolo ($<1$) = campioni più nitidi, spazio dei codici meno gaussiano. $\beta$ grande ($>1$) = spazio dei codici più pulito, campioni più sfocati. Il β-VAE (Higgins 2017) ha reso famosa questa manopola e ha dato il via alla ricerca sulla disentanglement.

**Campionamento.** In inferenza: estrai $z \sim \mathcal{N}(0, I)$ e passalo nel decoder. Un solo forward pass: niente campionamento iterativo come nella diffusione.

```figure
vae-latent-grid
```

## Costruiscilo

`code/main.py` implementa un piccolo VAE senza numpy né torch. L'input sono dati sintetici 8-dimensionali estratti da una mistura gaussiana a 2 componenti in 8-D. Encoder e decoder sono MLP con un solo strato nascosto. Implementiamo l'attivazione tanh, il forward pass, la loss e un backward pass scritto a mano. Non è codice di produzione: è didattica.

### Passo 1: forward dell'encoder

```python
def encode(x, enc):
    h = tanh(add(matmul(enc["W1"], x), enc["b1"]))
    mu = add(matmul(enc["W_mu"], h), enc["b_mu"])
    log_sigma2 = add(matmul(enc["W_sig"], h), enc["b_sig"])
    return mu, log_sigma2
```

$\log \sigma^2$ invece di $\sigma$, così l'output della rete non ha vincoli (la softplus di σ è una trappola: i gradienti muoiono per $\sigma \approx 0$).

### Passo 2: riparametrizza e decodifica

```python
def reparameterize(mu, log_sigma2, rng):
    eps = [rng.gauss(0, 1) for _ in mu]
    sigma = [math.exp(0.5 * lv) for lv in log_sigma2]
    return [m + s * e for m, s, e in zip(mu, sigma, eps)]

def decode(z, dec):
    h = tanh(add(matmul(dec["W1"], z), dec["b1"]))
    return add(matmul(dec["W_out"], h), dec["b_out"])
```

### Passo 3: l'ELBO

```python
def elbo(x, x_hat, mu, log_sigma2, beta=1.0):
    recon = sum((a - b) ** 2 for a, b in zip(x, x_hat))
    kl = 0.5 * sum(math.exp(lv) + m * m - lv - 1 for m, lv in zip(mu, log_sigma2))
    return recon + beta * kl, recon, kl
```

La KL ha una forma chiusa esatta perché entrambe le distribuzioni sono gaussiane. Non integrare numericamente. Nel 2026 c'è ancora chi distribuisce codice con stime Monte Carlo della KL: è 3 volte più lento senza alcun motivo.

### Passo 4: genera

```python
def sample(dec, z_dim, rng):
    z = [rng.gauss(0, 1) for _ in range(z_dim)]
    return decode(z, dec)
```

Questo è il modello generativo. Cinque righe.

## Insidie

- **Posterior collapse.** Il termine KL spinge $q(z \mid x) \to \mathcal{N}(0, I)$ in modo così aggressivo che $z$ non porta alcuna informazione su $x$. Soluzione: β-annealing (parti da $\beta=0$, sali fino a 1), free bits, oppure salta la KL sulle dimensioni inattive.
- **Campioni sfocati.** La verosimiglianza gaussiana del decoder implica una ricostruzione MSE, che è Bayes-ottimale per L2 (la media): la media di un insieme di cifre plausibili è una cifra sfocata. Soluzione: decoder discreto (VQ-VAE, NVAE), oppure usa il VAE solo come encoder e impila la diffusione sui latenti (è ciò che fa Stable Diffusion).
- **β troppo grande, troppo presto.** Vedi posterior collapse. Parti da $\beta \approx 0.01$ e fai salire gradualmente.
- **Dimensione latente troppo piccola.** 16-D funziona per MNIST, 256-D per ImageNet 256², 2048-D per ImageNet 1024². Il VAE di Stable Diffusion comprime 512×512×3 → 64×64×4 (sottocampionamento 8x per lato, 64x in area spaziale; i canali passano da 3 a 4, quindi circa 48x valori in meno in totale).

## Usalo

Lo stack VAE del 2026:

| Situazione | Scelta |
|-----------|------|
| Encoder di latenti d'immagine per la diffusione | Stable Diffusion VAE (`sd-vae-ft-ema`) o Flux VAE |
| Encoder di latenti audio | Encodec (Meta), SoundStream o DAC (Descript) |
| Latenti video | Patch spaziotemporali di Sora, Latte VAE, WAN VAE |
| Apprendimento di rappresentazioni disentangled | β-VAE, FactorVAE, TCVAE |
| Latenti discreti (per la modellazione con transformer) | VQ-VAE, RVQ (ResidualVQ) |
| Latenti continui per la generazione | VAE semplice, poi condiziona un modello flow/diffusione in quello spazio latente |

Un modello a diffusione latente è un VAE con un modello di diffusione che vive tra encoder e decoder. Il VAE fa la compressione grossolana, il modello di diffusione fa il lavoro pesante. Stesso schema per il video (VAE + DiT di video-diffusione) e per l'audio (Encodec + transformer MusicGen).

## Mettilo in produzione

Salva `outputs/skill-vae-trainer.md`.

La skill prende: profilo del dataset + dimensione latente obiettivo + uso a valle (ricostruzione, campionamento o input per la diffusione latente) e restituisce: scelta dell'architettura (plain/β/VQ/RVQ), schedule di β, dimensione latente, verosimiglianza del decoder (gaussiana vs categoriale) e piano di valutazione (MSE di ricostruzione, KL per dimensione, distanza di Fréchet tra $q(z \mid x)$ e $\mathcal{N}(0, I))$.

## Esercizi

1. **Facile.** Cambia $\beta$ in `code/main.py` in `0.01`, `0.1`, `1.0`, `5.0`. Registra l'MSE di ricostruzione finale e la KL. Quale $\beta$ è Pareto-ottimale per i tuoi dati sintetici?
2. **Medio.** Sostituisci la verosimiglianza gaussiana del decoder con una verosimiglianza di Bernoulli (loss di cross-entropy). Confronta la qualità dei campioni su una versione binarizzata degli stessi dati sintetici.
3. **Difficile.** Estendi `code/main.py` in un mini VQ-VAE: sostituisci $z$ continuo con una ricerca del vicino più prossimo in un codebook di K=32 voci. Confronta l'MSE di ricostruzione e riporta quante voci del codebook vengono usate (il codebook collapse è reale).

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Autoencoder | Rete encode-decode | $x \to z \to \hat{x}$, impara l'MSE. Non generativo. |
| VAE | AE con un campionatore | L'encoder produce una distribuzione, la penalità KL dà forma allo spazio dei codici. |
| ELBO | Evidence lower bound | $\log p(x) \ge \text{recon} - \mathrm{KL}[q(z \mid x) \Vert p(z)]$; stretto quando $q = p(z \mid x)$. |
| Riparametrizzazione | $z = \mu + \sigma \cdot \epsilon$ | Riscrive il nodo stocastico come deterministico + puro rumore. Permette la backprop attraverso il campionamento. |
| Prior | $p(z)$ | Distribuzione obiettivo per il latente, tipicamente $\mathcal{N}(0, I)$. |
| Posterior collapse | "Vince il termine KL" | L'encoder ignora $x$ e produce il prior; il decoder deve allucinare. |
| β-VAE | Peso della KL regolabile | $\text{loss} = \text{recon} + \beta \cdot \mathrm{KL}$. $\beta$ più alto = più disentangled ma più sfocato. |
| VQ-VAE | Latente discreto | Sostituisce $z$ continuo con il vettore del codebook più vicino; permette la modellazione con transformer. |

## Nota di produzione: il VAE è il percorso più caldo di un server di diffusione

In una pipeline Stable Diffusion / Flux / SD3 il VAE viene chiamato due volte per richiesta: una per codificare (se fai img2img / inpainting) e una per decodificare. A 1024² il passaggio del decoder è spesso il singolo picco più grande di memoria delle attivazioni in tutta la pipeline, perché riporta latenti `128×128×16` a `1024×1024×3`. Due conseguenze pratiche:

- **Fai slicing o tiling della decodifica.** `diffusers` espone `pipe.vae.enable_slicing()` e `pipe.vae.enable_tiling()`. Il tiling scambia un piccolo artefatto di giunzione con memoria $O(\text{tile}^2)$ invece di $O(H \cdot W)$. Essenziale per 1024²+ su GPU consumer.
- **Decoder in bf16, numerica fp32 per il resize finale.** Il VAE di SD 1.x è stato rilasciato in fp32 e *produce NaN in silenzio* se convertito in fp16 a 1024²+. SDXL distribuisce `madebyollin/sdxl-vae-fp16-fix`: preferisci sempre la variante fp16-fix oppure usa bf16.

## Letture consigliate

- [Kingma & Welling (2013). Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) — il paper sul VAE.
- [Higgins et al. (2017). β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework](https://openreview.net/forum?id=Sy2fzU9gl) — β-VAE disentangled.
- [van den Oord et al. (2017). Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937) — VQ-VAE.
- [Vahdat & Kautz (2021). NVAE: A Deep Hierarchical Variational Autoencoder](https://arxiv.org/abs/2007.03898) — VAE per immagini allo stato dell'arte.
- [Rombach et al. (2022). High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) — Stable Diffusion; il VAE come encoder.
- [Défossez et al. (2022). High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438) — Encodec, lo standard dei VAE audio.
