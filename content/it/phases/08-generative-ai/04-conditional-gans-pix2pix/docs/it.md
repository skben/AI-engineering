# GAN condizionali e Pix2Pix

> Il primo grande passo avanti del 2014-2017 fu controllare ciò che una GAN produce. Associa un'etichetta, o un'immagine, o una frase. Pix2Pix ha realizzato la versione con immagini e ancora oggi batte ogni modello text-to-image generico nei compiti ristretti di immagine-a-immagine.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 8 · 03 (GANs), Phase 4 · 06 (U-Net), Phase 3 · 07 (CNNs)
**Time:** ~75 minutes

## Il problema

Una GAN non condizionale campiona volti arbitrari. Utile per una demo, inutile in produzione. Quello che vuoi è: *trasformare uno schizzo in una foto*, *trasformare una mappa in una foto aerea*, *trasformare una scena diurna in una notturna*, *colorare un'immagine in scala di grigi*. In tutti questi casi ti viene data un'immagine di input $x$ e devi produrre $y$ con una qualche corrispondenza semantica. Per ogni $x$ ci sono molte $y$ plausibili. L'errore quadratico medio le appiattisce in una poltiglia. Una loss avversariale no, perché "sembra reale" è nitido.

La GAN condizionale (Mirza & Osindero, 2014) aggiunge una condizione $c$ come input sia a $G$ sia a $D$. Pix2Pix (Isola et al., 2017) l'ha specializzata: la condizione è un'intera immagine di input, il generatore è una U-Net, il discriminatore è un classificatore *basato su patch* (PatchGAN) e la loss è avversariale + L1. Quella ricetta supera i modelli text-to-image addestrati da zero nei domini ristretti di immagine-a-immagine anche nel 2026, perché è addestrata su *dati accoppiati*: hai esattamente il segnale che ti serve.

## Il concetto

![Pix2Pix: generatore U-Net, discriminatore PatchGAN](../assets/pix2pix.svg)

**G condizionale.** $G(x, z) \to y$. In Pix2Pix, $z$ è il dropout dentro G (nessun rumore in input: Isola scoprì che il rumore esplicito veniva ignorato).

**D condizionale.** $D(x, y) \to [0, 1]$. L'input è la *coppia* (condizione, output). È questa la differenza chiave: D deve giudicare se $y$ è coerente con $x$, non solo se $y$ sembra reale.

**Generatore U-Net.** Encoder-decoder con skip connection attraverso il collo di bottiglia. Fondamentale nei compiti in cui input e output condividono struttura di basso livello (bordi, silhouette). Senza le skip, il dettaglio ad alta frequenza svanisce.

**Discriminatore PatchGAN.** Invece di produrre un singolo score vero/falso, D produce una griglia $N \times N$ in cui ogni cella giudica un campo recettivo di ~70×70 pixel. Poi si fa la media. È un'assunzione di campo aleatorio di Markov: il realismo è locale. Molto più veloce da addestrare, meno parametri, output più nitido.

**Loss.**

```math
\begin{aligned}
\text{loss}_G &= -\log D(x, G(x)) + \lambda \cdot \lVert y - G(x) \rVert_1 \\
\text{loss}_D &= -\log D(x, y) - \log(1 - D(x, G(x)))
\end{aligned}
```

Il termine L1 stabilizza l'addestramento e spinge G verso il bersaglio noto. L1 dà bordi più nitidi di L2 (mediane, non medie). $\lambda = 100$ era il valore di default di Pix2Pix.

## CycleGAN — quando non hai coppie

Pix2Pix richiede dati accoppiati $(x, y)$. CycleGAN (Zhu et al., 2017) elimina questo requisito al prezzo di una loss in più: la loss di *cycle consistency*. Due generatori $G: X \to Y$ e $F: Y \to X$. Li addestri in modo che $F(G(x)) \approx x$ e $G(F(y)) \approx y$. Questo permette di tradurre cavalli in zebre, estate in inverno, senza esempi accoppiati.

Nel 2026 l'immagine-a-immagine non accoppiata si fa per lo più con la diffusione (ControlNet, IP-Adapter) anziché con CycleGAN, ma l'idea della cycle consistency sopravvive in quasi tutti i paper di adattamento di dominio non accoppiato.

```figure
gx-patchgan
```

## Costruiscilo

`code/main.py` implementa una piccola GAN condizionale su dati 1-D. La condizione $c$ è un'etichetta di classe (0 o 1). Il compito: produrre un campione dalla distribuzione condizionale per la classe data.

### Passo 1: aggiungi la condizione agli input di G e di D

```python
def G(z, c, params):
    return mlp(concat([z, one_hot(c)]), params)

def D(x, c, params):
    return mlp(concat([x, one_hot(c)]), params)
```

La codifica one-hot è il modo più semplice. I modelli più grandi usano embedding appresi, modulazione FiLM o cross-attention.

### Passo 2: addestra in modo condizionale

```python
for step in range(steps):
    x, c = sample_real_conditional()
    noise = sample_noise()
    update_D(x_real=x, x_fake=G(noise, c), c=c)
    update_G(noise, c)
```

Il generatore deve riprodurre la distribuzione reale *per la condizione data*, non la marginale.

### Passo 3: verifica l'output per classe

```python
for c in [0, 1]:
    samples = [G(noise, c) for noise in batch]
    mean_c = mean(samples)
    assert_near(mean_c, real_mean_for_class_c)
```

## Insidie

- **Condizione ignorata.** G impara a marginalizzare, D non penalizza mai perché il segnale della condizione è debole. Soluzione: condiziona D in modo più aggressivo (in un layer iniziale, non solo in quelli finali), usa un projection discriminator (Miyato & Koyama 2018).
- **Peso di L1 troppo basso.** G deriva verso output arbitrari dall'aspetto reale, non fedeli. Parti da $\lambda \approx 100$ per compiti in stile Pix2Pix.
- **Peso di L1 troppo alto.** G produce output sfocati perché L1 è comunque una norma $L_p$. Riducilo gradualmente quando l'addestramento si è stabilizzato.
- **Fuga del ground truth in D.** Concatena $(x, y)$ come input di D, non solo $y$. Senza questo D non può verificare la coerenza.
- **Mode collapse per classe.** Ogni classe può collassare in modo indipendente. Esegui controlli di diversità condizionati per classe.

## Usalo

Stato del 2026 per i compiti di immagine-a-immagine:

| Compito | Approccio migliore |
|------|---------------|
| Schizzo → foto, stesso dominio, dati accoppiati | Pix2Pix / Pix2PixHD (ancora veloce, ancora nitido) |
| Schizzo → foto, non accoppiato | ControlNet con un modello di condizionamento Scribble |
| Segmentazione semantica → foto | SPADE / GauGAN2 o SD + ControlNet-Seg |
| Style transfer | Diffusione con IP-Adapter o LoRA; i metodi GAN sono legacy |
| Profondità → foto | ControlNet-Depth su Stable Diffusion |
| Super-risoluzione | Real-ESRGAN (GAN), ESRGAN-Plus o SD-Upscale (diffusione) |
| Colorizzazione | ColTran, colorizzatori basati su diffusione o Pix2Pix-color |
| Giorno → notte, stagioni, meteo | CycleGAN o basati su ControlNet |

Pix2Pix resta lo strumento giusto quando (a) hai migliaia di esempi accoppiati, (b) il compito è ristretto e ripetibile e (c) ti serve un'inferenza veloce. Nei compiti generici a dominio aperto vince la diffusione.

## Mettilo in produzione

Salva `outputs/skill-img2img-chooser.md`. La skill prende la descrizione di un compito, la disponibilità dei dati (accoppiati vs non accoppiati, N campioni) e il budget di latenza/qualità, poi restituisce: approccio (Pix2Pix, CycleGAN, variante ControlNet, SDXL + IP-Adapter), requisiti sui dati di addestramento, costo di inferenza e protocollo di valutazione (LPIPS, FID, specifico per il compito).

## Esercizi

1. **Facile.** Modifica `code/main.py` per aggiungere una terza classe. Conferma che G continua a mappare il rumore di ciascuna classe sul modo corretto.
2. **Medio.** Sostituisci L1 con una loss di tipo percettivo nel contesto 1-D (ad es. un piccolo D congelato che fa da estrattore di feature). Cambia la nitidezza della distribuzione condizionale?
3. **Difficile.** Abbozza una CycleGAN nel contesto 1-D: due distribuzioni, due generatori, loss ciclica. Mostra che impara a mappare dall'una all'altra senza dati accoppiati.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| GAN condizionale | "GAN con etichette" | G(z, c), D(x, c). Entrambe le reti vedono la condizione. |
| Pix2Pix | "GAN da immagine a immagine" | cGAN accoppiata con G U-Net e D PatchGAN + loss L1. |
| U-Net | "Encoder-decoder con skip" | Rete convoluzionale simmetrica; le skip preservano le alte frequenze. |
| PatchGAN | "Classificatore di realismo locale" | D produce uno score per patch invece di uno score globale. |
| CycleGAN | "Traduzione di immagini non accoppiata" | Due G + loss di cycle-consistency; nessun dato accoppiato. |
| SPADE | "GauGAN" | Normalizza le attivazioni intermedie con la mappa semantica; da segmentazione a immagine. |
| FiLM | "Feature-wise linear modulation" | Trasformazione affine per feature a partire dalla condizione; condizionamento economico. |

## Nota di produzione: Pix2Pix come baseline vincolata dalla latenza

Quando hai dati accoppiati e un compito ristretto (schizzo → render, mappa semantica → foto, giorno → notte), l'inferenza in un colpo di Pix2Pix batte la diffusione di un ordine di grandezza in latenza. Il confronto in produzione di solito è:

| Percorso | Passi | Latenza tipica a 512² su una singola L4 |
|------|-------|----------------------------------------|
| Pix2Pix (forward U-Net) | 1 | ~30 ms |
| SD-Inpaint o SD-Img2Img | 20 | ~1.2 s |
| SDXL-Turbo Img2Img | 1-4 | ~0.15-0.35 s |
| ControlNet + SDXL base | 20-30 | ~3-5 s |

Pix2Pix vince sul throughput nei batch statici (ogni richiesta ha gli stessi FLOP). La diffusione vince su qualità e generalizzazione. La mossa moderna è spesso distribuire un modello distillato in stile Pix2Pix per il compito ristretto e un fallback di diffusione per gli input di coda.

## Letture consigliate

- [Mirza & Osindero (2014). Conditional Generative Adversarial Nets](https://arxiv.org/abs/1411.1784) — il paper sulle cGAN.
- [Isola et al. (2017). Image-to-Image Translation with Conditional Adversarial Networks](https://arxiv.org/abs/1611.07004) — Pix2Pix.
- [Zhu et al. (2017). Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks](https://arxiv.org/abs/1703.10593) — CycleGAN.
- [Wang et al. (2018). High-Resolution Image Synthesis with Conditional GANs](https://arxiv.org/abs/1711.11585) — Pix2PixHD.
- [Park et al. (2019). Semantic Image Synthesis with Spatially-Adaptive Normalization](https://arxiv.org/abs/1903.07291) — SPADE / GauGAN.
- [Miyato & Koyama (2018). cGANs with Projection Discriminator](https://arxiv.org/abs/1802.05637) — il projection D.
