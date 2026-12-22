# GAN — Generatore contro discriminatore

> Il trucco di Goodfellow nel 2014 fu saltare del tutto la densità. Due reti. Una produce falsi. L'altra li smaschera. Combattono finché i falsi diventano indistinguibili dai veri. Non dovrebbe funzionare. Spesso non funziona. Quando funziona, i campioni restano i più nitidi della letteratura per i domini ristretti.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 3 · 02 (Backprop), Phase 3 · 08 (Optimizers), Phase 8 · 02 (VAE)
**Time:** ~75 minutes

## Il problema

I VAE producono campioni sfocati perché la loro loss MSE del decoder è Bayes-ottimale per l'immagine *media*, e la media di molte cifre plausibili è una cifra sfocata. Vuoi una loss che premi la *plausibilità*, non la vicinanza pixel per pixel a un singolo bersaglio. Non esiste una forma chiusa per la plausibilità. Devi impararla.

L'idea di Goodfellow: addestra un classificatore $D(x)$ a distinguere le immagini vere dai falsi. Addestra un generatore $G(z)$ a ingannare $D$. Il segnale di loss per $G$ è ciò che $D$ al momento ritiene faccia sembrare vera una cosa. Questo segnale si aggiorna man mano che $G$ migliora, inseguendo un bersaglio in movimento. Se entrambe le reti convergono, $G$ ha imparato la distribuzione dei dati senza mai scrivere `log p(x)`.

Questo è l'addestramento avversariale. La matematica è un gioco minimax:

```math
\min_G \max_D \; \mathbb{E}_{\text{real}}[\log D(x)] + \mathbb{E}_{\text{fake}}[\log(1 - D(G(z)))]
```

Nel 2026 le GAN non sono più il generatore SOTA (diffusione e flow matching si sono presi quella corona). Ma StyleGAN 2/3 restano i modelli di volti più nitidi mai distribuiti, i discriminatori GAN sono usati come *loss percettive* nell'addestramento della diffusione, e l'addestramento avversariale alimenta le distillazioni veloci a 1 passo (SDXL-Turbo, SD3-Turbo, LCM) che permettono di distribuire diffusione in tempo reale.

## Il concetto

![Addestramento GAN: generatore e discriminatore in minimax](../assets/gan.svg)

**Generatore $G(z)$.** Mappa un vettore di rumore $z \sim \mathcal{N}(0, I)$ in un campione $\hat{x}$. Una rete a forma di decoder (densa o con convoluzioni trasposte).

**Discriminatore $D(x)$.** Mappa un campione in una probabilità (o score) scalare. Vero → 1, falso → 0.

**Loss.** Due aggiornamenti alternati:

- **Addestra $D$:** $\text{loss}_D = -[ \log D(x) + \log(1 - D(G(z))) ]$. Cross-entropy binaria con vero=1, falso=0.
- **Addestra $G$:** $\text{loss}_G = -\log D(G(z))$. È la forma *non saturante* usata da Goodfellow (l'originale $\log(1 - D(G(z)))$ satura e uccide i gradienti quando $D$ è sicuro).

**Ciclo di addestramento.** Un passo di $D$, un passo di $G$. Ripeti.

**Perché funziona.** Se $G$ riproduce perfettamente $p_{\text{data}}$, allora $D$ non può fare meglio del caso e restituisce 0.5 ovunque; $G$ non riceve più gradiente. Equilibrio.

**Perché si rompe.** Mode collapse ($G$ trova un modo che $D$ non sa classificare e lo conia all'infinito), gradiente evanescente ($D$ impara troppo in fretta e $\log D$ satura), instabilità dell'addestramento (learning rate, dimensioni dei batch, qualsiasi cosa).

## Varianti che hanno fatto funzionare le GAN

| Anno | Innovazione | Correzione |
|------|------------|-----|
| 2015 | DCGAN | Conv/deconv, batch norm, LeakyReLU: la prima architettura stabile. |
| 2017 | WGAN, WGAN-GP | Sostituiscono la BCE con la distanza di Wasserstein + gradient penalty. Risolvono il gradiente evanescente. |
| 2017 | Spectral normalization | Limita la costante di Lipschitz del discriminatore. Ancora usata nei discriminatori del 2026. |
| 2018 | Progressive GAN | Addestra prima a bassa risoluzione, poi aggiunge layer. Primi risultati da un megapixel. |
| 2019 | StyleGAN / StyleGAN2 | Rete di mapping + adaptive instance norm. Stato dell'arte per il fotorealismo in domini fissi. |
| 2021 | StyleGAN3 | Senza aliasing, equivariante alla traslazione: ancora il riferimento per i volti nel 2026. |
| 2022 | StyleGAN-XL | Condizionale, consapevole delle classi, scala maggiore. |
| 2024 | R3GAN | Si rinnova con regolarizzazione più forte; funziona a 1024² senza trucchi. |

```figure
gan-minimax
```

## Costruiscilo

`code/main.py` addestra una piccola GAN su dati 1-D: una mistura di due gaussiane. Generatore e discriminatore sono MLP con un solo strato nascosto. Implementiamo a mano forward, backward e il ciclo minimax. L'obiettivo è vedere i due modi di fallimento principali (mode collapse + gradiente evanescente) mentre accadono.

### Passo 1: loss non saturante

La loss di Goodfellow originale $\log(1 - D(G(z)))$ va a 0 quando D classifica il falso di G come falso con alta confidenza. A quel punto il gradiente per G è praticamente zero: G non può migliorare. La forma non saturante $-\log D(G(z))$ ha l'asintoto opposto: esplode quando D è sicuro, dando a G un segnale forte.

```python
def g_loss(d_fake):
    # maximize log D(G(z))  <=>  minimize -log D(G(z))
    return -sum(math.log(max(p, 1e-8)) for p in d_fake) / len(d_fake)
```

### Passo 2: un passo del discriminatore per ogni passo del generatore

```python
for step in range(steps):
    # train D
    real_batch = sample_real(batch_size)
    fake_batch = [G(z) for z in sample_noise(batch_size)]
    update_D(real_batch, fake_batch)

    # train G
    fake_batch = [G(z) for z in sample_noise(batch_size)]  # fresh fakes
    update_G(fake_batch)
```

Falsi freschi per G, altrimenti i gradienti sono obsoleti.

### Passo 3: tieni d'occhio il mode collapse

```python
if step % 200 == 0:
    samples = [G(z) for z in sample_noise(500)]
    mode_a = sum(1 for s in samples if s < 0)
    mode_b = 500 - mode_a
    if min(mode_a, mode_b) < 50:
        print("  [!] mode collapse: one mode is starved")
```

Il sintomo canonico: uno dei due modi reali smette di essere generato. Il discriminatore smette di correggerlo perché non lo vede mai come falso.

## Insidie

- **Discriminatore troppo forte.** Riduci il learning rate di D di 2-5x, oppure aggiungi rumore instance/layer. Se D supera il 95% di accuratezza, G è morto.
- **Il generatore memorizza un modo.** Aggiungi rumore agli input di D, usa un layer di minibatch discrimination, oppure passa a WGAN-GP.
- **La batch norm fa trapelare statistiche.** Un batch reale + un batch falso che passano nello stesso layer BN mescolano le loro statistiche. Usa invece instance norm o spectral norm.
- **Imbrogliare l'Inception score.** FID e IS sono rumorosi con pochi campioni. Usa ≥10k campioni in valutazione.
- **Il campionamento in un colpo è una bugia per i compiti condizionali.** Servono comunque scale CFG, trucchi di troncamento e ricampionamento per ottenere output utilizzabili.

## Usalo

Lo stack GAN del 2026:

| Situazione | Scelta |
|-----------|------|
| Volti umani fotorealistici, posa fissa | StyleGAN3 (il più nitido, il più piccolo) |
| Volti anime / stilizzati | StyleGAN-XL o LoRA di Stable Diffusion |
| Traduzione immagine-immagine | Pix2Pix / CycleGAN (Phase 8 · 04) o ControlNet (Phase 8 · 08) |
| Text-to-image veloce a 1 passo | Distillazione avversariale della diffusione (SDXL-Turbo, SD3-Turbo) |
| Loss percettiva dentro un trainer di diffusione | Piccolo discriminatore GAN su ritagli d'immagine |
| Qualsiasi cosa multimodale, a dominio aperto | Non farlo: usa diffusione o flow matching |

Le GAN sono nitide ma ristrette. Quando il tuo dominio si apre — foto, prompt di testo arbitrari, video — passa alla diffusione. Il trucco avversariale sopravvive come componente (loss percettive, distillazione), non come generatore autonomo.

## Mettilo in produzione

Salva `outputs/skill-gan-debugger.md`. La skill prende l'esecuzione fallita di una GAN (curve di loss, griglia di campioni, dimensione del dataset) e restituisce un elenco ordinato di cause probabili, correzioni in una riga e un protocollo di riesecuzione.

## Esercizi

1. **Facile.** Esegui `code/main.py` con le impostazioni di default. Poi imposta `D_LR = 5 * G_LR` e riesegui. Quanto in fretta la loss di G collassa a una costante?
2. **Medio.** Sostituisci la loss BCE di Goodfellow con la loss WGAN: $\text{loss}_D = \mathbb{E}[D(\text{fake})] - \mathbb{E}[D(\text{real})]$, $\text{loss}_G = -\mathbb{E}[D(\text{fake})]$, e limita i pesi di D a `[-0.01, 0.01]`. L'addestramento è più stabile? Confronta la convergenza in tempo reale (wall-clock).
3. **Difficile.** Estendi l'esempio 1-D a dati 2-D (mistura di 8 gaussiane su un anello). Traccia quanti degli 8 modi il generatore cattura ai passi 1k, 5k, 10k. Implementa la minibatch discrimination e misura di nuovo.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Generatore | "G" | Rete da rumore a campione, `G: z → x̂`. |
| Discriminatore | "D" | Classificatore `D: x → [0, 1]`, vero vs falso. |
| Minimax | "Il gioco" | $\min_G \max_D$ di un obiettivo congiunto. |
| Loss non saturante | "La correzione" | Usa $-\log D(G(z))$ per G invece di $\log(1 - D(G(z)))$. |
| Mode collapse | "G ha memorizzato una cosa" | Il generatore produce pochi output distinti nonostante i dati siano vari. |
| WGAN | "Wasserstein" | Sostituisce la BCE con la distanza Earth-Mover + gradient penalty; gradiente più liscio. |
| Spectral norm | "Il trucco di Lipschitz" | Vincola le norme dei pesi di D per limitarne la pendenza; stabilizza l'addestramento. |
| StyleGAN | "Quella che funziona" | Rete di mapping + AdaIN; la migliore della categoria per i volti, ancora nel 2026. |

## Nota di produzione: l'inferenza in un colpo è il vantaggio duraturo delle GAN

Le GAN non vincono più sulla qualità dei campioni per la generazione a dominio aperto, ma vincono ancora sul costo di inferenza. Nel vocabolario della letteratura sull'inferenza in produzione una GAN ha:

- **Nessuna fase di prefill né di decode.** Un singolo forward pass $G(z)$. TTFT ≈ latenza totale.
- **Nessuna pressione sulla KV-cache.** L'unico stato sono i pesi. La dimensione del batch è limitata dalla memoria delle attivazioni, non dalla cache.
- **Continuous batching banale.** Dato che ogni richiesta costa gli stessi FLOP fissi, un batch statico all'occupazione obiettivo del server di solito è ottimale. Non serve uno scheduler in-flight.

Per questo la distillazione GAN (SDXL-Turbo, SD3-Turbo, ADD, LCM) è la tecnica dominante per il text-to-image veloce nel 2026: comprime una pipeline di diffusione da 20-50 passi in 1-4 forward pass in stile GAN, mantenendo la distribuzione di una base di diffusione. La loss avversariale sopravvive come manopola in fase di addestramento per trasformare generatori lenti in generatori veloci.

## Letture consigliate

- [Goodfellow et al. (2014). Generative Adversarial Nets](https://arxiv.org/abs/1406.2661) — il paper originale sulle GAN.
- [Radford et al. (2015). Unsupervised Representation Learning with DCGAN](https://arxiv.org/abs/1511.06434) — la prima architettura stabile.
- [Arjovsky, Chintala, Bottou (2017). Wasserstein GAN](https://arxiv.org/abs/1701.07875) — WGAN.
- [Miyato et al. (2018). Spectral Normalization for GANs](https://arxiv.org/abs/1802.05957) — SN.
- [Karras et al. (2020). Analyzing and Improving the Image Quality of StyleGAN](https://arxiv.org/abs/1912.04958) — StyleGAN2.
- [Karras et al. (2021). Alias-Free Generative Adversarial Networks](https://arxiv.org/abs/2106.12423) — StyleGAN3.
- [Sauer et al. (2023). Adversarial Diffusion Distillation](https://arxiv.org/abs/2311.17042) — SDXL-Turbo.
