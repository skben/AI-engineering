# StyleGAN

> La maggior parte dei generatori mescola $z$ in ogni layer allo stesso tempo. StyleGAN lo ha separato: prima mappa $z$ in un intermedio $w$, poi *inietta* $w$ a ogni livello di risoluzione tramite AdaIN. Quel singolo cambiamento ha districato lo spazio latente e ha reso i volti fotorealistici un problema risolto per sette anni di fila.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 8 · 03 (GANs), Phase 4 · 08 (Normalization), Phase 3 · 07 (CNNs)
**Time:** ~45 minutes

## Il problema

Una DCGAN mappa $z$ in un'immagine attraverso una pila di convoluzioni trasposte. Il problema: $z$ controlla tutto — posa, illuminazione, identità, sfondo — in modo aggrovigliato. Muoviti lungo un asse di $z$ e cambiano tutti e quattro. Non puoi chiedere al modello "stessa persona, posa diversa" perché la rappresentazione non si fattorizza in quel modo.

Karras et al. (2019, NVIDIA) proposero: smetti di dare $z$ direttamente ai layer convoluzionali. Dai come input della rete un tensore costante `4×4×512`. Impara un MLP a 8 layer che mappa $z \in Z \to w \in W$. Inietta $w$ a ogni risoluzione tramite *adaptive instance normalization* (AdaIN): normalizza ogni feature map convoluzionale, poi scalala e traslala con proiezioni affini di $w$. Aggiungi rumore per layer per il dettaglio stocastico (pori della pelle, ciocche di capelli).

Il risultato: $W$ ha assi circa ortogonali per lo "stile di alto livello" (posa, identità) rispetto allo "stile fine" (illuminazione, colore). Puoi scambiare gli stili tra due immagini usando il $w$ dell'immagine A per i livelli a bassa risoluzione e il $w$ dell'immagine B per quelli ad alta risoluzione. Questo ha sbloccato l'editing, la stilizzazione cross-dominio e l'intero filone di ricerca sulla "StyleGAN-inversion".

## Il concetto

![StyleGAN: rete di mapping + AdaIN + rumore per layer](../assets/stylegan.svg)

**Rete di mapping.** $f: Z \to W$, un MLP a 8 layer. $Z = \mathcal{N}(0, I)^{512}$. $W$ non è costretto a essere gaussiano: impara una forma adattata ai dati.

**Rete di sintesi.** Parte da una costante appresa `4×4×512`. Ogni blocco di risoluzione: `upsample → conv → AdaIN(w_i) → noise → conv → AdaIN(w_i) → noise`. Le risoluzioni raddoppiano: 4, 8, 16, 32, 64, 128, 256, 512, 1024.

**AdaIN.**

```math
\mathop{\mathrm{AdaIN}}(x, y) = y_{\text{scale}} \cdot \frac{x - \mathop{\mathrm{mean}}(x)}{\mathop{\mathrm{std}}(x)} + y_{\text{bias}}
```

dove $y_{\text{scale}}$ e $y_{\text{bias}}$ derivano da proiezioni affini di $w$. Normalizza per feature map, poi ridai stile. Lo "stile" qui sono le statistiche del primo e secondo ordine della feature map.

**Rumore per layer.** Rumore gaussiano a canale singolo aggiunto a ogni feature map, scalato da un fattore appreso per canale. Controlla il dettaglio stocastico senza influenzare la struttura globale.

**Truncation trick.** In inferenza, campiona $z$, calcola $w = \text{mapping}(z)$, poi $w' = \hat{w} + \psi \cdot (w - \hat{w})$ dove $\hat{w}$ è la media di $w$ su molti campioni. $\psi < 1$ scambia diversità con qualità. Quasi ogni demo di StyleGAN usa $\psi \approx 0.7$.

## StyleGAN 1 → 2 → 3

| Versione | Anno | Innovazione |
|---------|------|------------|
| StyleGAN | 2019 | Rete di mapping + AdaIN + rumore + progressive growing. |
| StyleGAN2 | 2020 | La weight demodulation sostituisce AdaIN (risolve gli artefatti a goccia); architettura skip/residua; regolarizzazione path-length. |
| StyleGAN3 | 2021 | Convoluzione alias-free + kernel equivarianti; elimina la texture sticking alla griglia di pixel. |
| StyleGAN-XL | 2022 | Condizionale per classe, 1024², ImageNet. |
| R3GAN | 2024 | Si rinnova con regolarizzazione più forte; chiude il divario con la diffusione su FFHQ-1024 con 20x meno parametri. |

Nel 2026 StyleGAN3 resta la scelta predefinita per (a) fotorealismo in dominio ristretto ad alti FPS, (b) adattamento di dominio few-shot (addestra su un nuovo dataset con 100 immagini, congelando il mapping), (c) editing basato su inversione (trova il $w$ che ricostruisce una foto reale, poi modifica quel $w$). Per il text-to-image a dominio aperto non è lo strumento giusto: lo è la diffusione.

```figure
gx-stylegan-mapping
```

## Costruiscilo

`code/main.py` implementa un giocattolo "style-GAN lite" in 1-D: un MLP di mapping, una funzione di sintesi che prende un vettore costante appreso e lo modula con scale/bias derivati da $w$, e rumore per layer. Mostra che iniettare $w$ tramite modulazione affine eguaglia o batte la concatenazione di $z$ all'input del generatore.

### Passo 1: rete di mapping

```python
def mapping(z, M):
    h = z
    for i in range(num_layers):
        h = leaky_relu(add(matmul(M[f"W{i}"], h), M[f"b{i}"]))
    return h
```

### Passo 2: adaptive instance normalization

```python
def adain(x, w_scale, w_bias):
    mu = mean(x)
    sd = std(x)
    x_norm = [(xi - mu) / (sd + 1e-8) for xi in x]
    return [w_scale * xi + w_bias for xi in x_norm]
```

Scale e bias per feature map derivano da $w$ tramite proiezione lineare.

### Passo 3: rumore per layer

```python
def add_noise(x, sigma, rng):
    return [xi + sigma * rng.gauss(0, 1) for xi in x]
```

Sigma per canale è apprendibile.

## Insidie

- **Artefatti a goccia.** StyleGAN 1 produceva una macchia a goccia nelle feature map perché AdaIN azzerava la media. La weight demodulation di StyleGAN 2 lo risolve scalando invece i pesi della convoluzione.
- **Texture sticking.** Le texture di StyleGAN 1 e 2 seguivano le coordinate dei pixel, non quelle dell'oggetto (visibile durante l'interpolazione). Le convoluzioni alias-free di StyleGAN 3 lo risolvono con filtri sinc a finestra.
- **Copertura dei modi.** Un troncamento `ψ < 0.7` appare pulito ma campiona da un cono stretto; usa `ψ = 1.0` se ti serve diversità.
- **L'inversione è con perdita.** Invertire una foto reale in $W$ di solito si fa tramite ottimizzazione o un encoder (e4e, ReStyle, HyperStyle). I risultati derivano nel corso di molte iterazioni.

## Usalo

| Caso d'uso | Approccio |
|----------|----------|
| Volti umani fotorealistici (anime, prodotto, ristretti) | StyleGAN3 FFHQ / fine-tune personalizzato |
| Editing del volto da una foto | Inversione e4e + direzioni StyleSpace / InterFaceGAN |
| Face swap / reenactment | StyleGAN + encoder + blending |
| Pipeline per avatar | StyleGAN3 con ADA per fine-tune con pochi dati |
| Adattamento di dominio da poche immagini | Congela la rete di mapping, fai fine-tuning della sintesi |
| Generazione multimodale o condizionata dal testo | Non farlo: usa la diffusione |

Per demo di livello prodotto in cui la risposta è "foto del volto di una persona", StyleGAN batte la diffusione sul costo di inferenza (un solo forward pass, <10ms su una 4090) e sulla nitidezza a parità di qualità.

## Mettilo in produzione

Salva `outputs/skill-stylegan-inversion.md`. La skill prende una foto reale e restituisce: metodo di inversione (e4e / ReStyle / HyperStyle), loss latente attesa, budget di editing (quanto puoi spostarti in $W$ prima che compaiano artefatti) e un elenco di direzioni di editing note come valide (età, espressione, posa).

## Esercizi

1. **Facile.** Esegui `code/main.py` con `adain_on=True` e `adain_on=False`. Confronta la dispersione degli output per un vettore latente fisso rispetto a uno perturbato.
2. **Medio.** Implementa la mixing regularization: per un batch di addestramento, calcola $w_a$, $w_b$ e applica $w_a$ per la prima metà della sintesi e $w_b$ per la seconda metà. Il decoder impara stili disentangled?
3. **Difficile.** Prendi un modello StyleGAN3 FFHQ preaddestrato (ffhq-1024.pkl). Trova la direzione di $w$ che controlla il "sorriso" addestrando una SVM su campioni etichettati; riporta quanto puoi spingerti prima che l'identità derivi.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Rete di mapping | "L'MLP" | $f: Z \to W$, 8 layer, separa la geometria latente dalle statistiche dei dati. |
| Spazio W | "Lo spazio degli stili" | Output della rete di mapping; approssimativamente disentangled. |
| AdaIN | "Adaptive instance norm" | Normalizza la feature map, poi scala + trasla con la proiezione di $w$. |
| Truncation trick | "Psi" | $w = \text{mean} + \psi \cdot (w - \text{mean})$, $\psi<1$ scambia diversità con qualità. |
| Regolarizzazione path-length | "PL reg" | Penalizza grandi variazioni dell'immagine per unità di variazione di $w$; rende $W$ più liscio. |
| Weight demodulation | "La correzione di StyleGAN2" | Normalizza i pesi della conv invece delle attivazioni; elimina gli artefatti a goccia. |
| Alias-free | "Il trucco di StyleGAN3" | Filtri sinc a finestra; elimina la texture sticking alla griglia di pixel. |
| Inversione | "Trova w per un'immagine reale" | Ottimizza o codifica $x \to w$ in modo che $G(w) \approx x$. |

## Nota di produzione: perché StyleGAN è ancora in produzione nel 2026

StyleGAN3 su una 4090 genera un volto FFHQ 1024² in meno di 10 ms: `num_steps = 1`, nessuna decodifica VAE, nessun passaggio di cross-attention. In termini di produzione è la latenza minima per qualsiasi generatore di immagini. Una pipeline SDXL a 50 passi + decodifica VAE alla stessa risoluzione richiede ~3 secondi. È un **divario di 300×**, e per i prodotti a dominio ristretto (servizi di avatar, pipeline di documenti d'identità, generazione di volti stock) vince sul TCO.

Due conseguenze operative:

- **Nessuno scheduler, nessun batcher.** Un batch statico all'occupazione obiettivo è ottimale. Il continuous batching (essenziale per LLM e diffusione) non dà alcun beneficio perché ogni richiesta costa gli stessi FLOP.
- **Il troncamento `ψ` è la manopola di sicurezza.** `ψ < 0.7` campiona da un cono stretto dell'intervallo della rete di mapping. È l'unica leva che il livello di serving ha sulla varianza dei campioni. Abbassa `ψ` al picco di carico, alzalo per gli utenti premium.

## Letture consigliate

- [Karras et al. (2019). A Style-Based Generator Architecture for GANs](https://arxiv.org/abs/1812.04948) — StyleGAN.
- [Karras et al. (2020). Analyzing and Improving the Image Quality of StyleGAN](https://arxiv.org/abs/1912.04958) — StyleGAN2.
- [Karras et al. (2021). Alias-Free Generative Adversarial Networks](https://arxiv.org/abs/2106.12423) — StyleGAN3.
- [Tov et al. (2021). Designing an Encoder for StyleGAN Image Manipulation](https://arxiv.org/abs/2102.02766) — inversione e4e.
- [Sauer et al. (2022). StyleGAN-XL: Scaling StyleGAN to Large Diverse Datasets](https://arxiv.org/abs/2202.00273) — StyleGAN-XL.
- [Huang et al. (2024). R3GAN: The GAN is dead; long live the GAN!](https://arxiv.org/abs/2501.05441) — ricetta GAN minimale moderna.
