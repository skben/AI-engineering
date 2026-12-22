# Modelli generativi — Tassonomia e storia

> Ogni modello di immagini, testo, video e 3D rientra in una di cinque categorie. Scegli la categoria sbagliata e lotterai con la matematica per settimane. Scegli quella giusta e gli ultimi dodici anni di progressi del campo si impilano in modo ordinato nella tua testa.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 2 (ML Fundamentals), Phase 3 (Deep Learning Core), Phase 7 · 14 (Transformers)
**Time:** ~45 minutes

## Il problema

Un modello generativo ha un solo compito: dati dei campioni di addestramento estratti da una distribuzione sconosciuta $p_{\text{data}}(x)$, produrre nuovi campioni che sembrino provenire dalla stessa distribuzione. Volti, frasi, file MIDI, strutture proteiche: è sempre lo stesso problema, se strizzi gli occhi.

Il guaio è che $p_{\text{data}}$ vive in uno spazio con milioni di dimensioni (un'immagine RGB 512x512 ha circa 786k dimensioni), i campioni stanno su una sottile varietà (manifold) dentro quello spazio e hai a disposizione al massimo 10M di esempi. Stimare la densità a forza bruta è senza speranza. Ogni modello generativo è un compromesso che scambia un problema difficile con uno un po' meno difficile.

Cinque famiglie sono sopravvissute agli ultimi dodici anni. Sapere quale compromesso fa ciascuna famiglia ti dice perché vince in certi compiti e crolla in altri.

## Il concetto

![Cinque famiglie di modelli generativi — tassonomia in base a ciò che modellano](../assets/taxonomy.svg)

**1. Densità esplicita, trattabile.** Scrivi $\log p(x)$ come una somma che puoi davvero calcolare. I modelli autoregressivi (PixelCNN, WaveNet, GPT) fattorizzano $p(x) = \prod_i p(x_i \mid x_{<i})$. I normalizing flow (RealNVP, Glow) costruiscono $p(x)$ come trasformazione invertibile di una base semplice. Pro: verosimiglianza esatta, funzione di loss pulita. Contro: l'inferenza autoregressiva è sequenziale (lenta per sequenze lunghe), i flow richiedono architetture invertibili (restrittive dal punto di vista architetturale).

**2. Densità esplicita, approssimata.** Limita $\log p(x)$ dal basso (ELBO) e ottimizza il limite. I VAE (Kingma 2013) usano un encoder-decoder con una posterior variazionale. I modelli di diffusione (DDPM, Ho 2020) addestrano un denoiser che ottimizza implicitamente un ELBO pesato. La diffusione è la struttura portante dominante per immagini, video e 3D nel 2026.

**3. Densità implicita.** Salta del tutto la densità: impara un generatore $G(z)$ che produce campioni e un discriminatore $D(x)$ che distingue il vero dal falso. Sono le GAN (Goodfellow 2014). Veloci in inferenza (un solo forward pass) ma notoriamente instabili durante l'addestramento. StyleGAN 1/2/3 restano lo stato dell'arte per il fotorealismo in domini fissi (volti, camere da letto) anche nel 2026.

**4. Basati sullo score / a tempo continuo.** Impara direttamente il gradiente della log-densità $\nabla_x \log p(x)$ (lo score). Song & Ermon (2019) hanno mostrato che lo score matching generalizza la diffusione a una SDE. Il flow matching (Lipman 2023) è la novità del 2024-2026: addestramento senza simulazione, traiettorie più dritte, campionamento 4-10 volte più veloce di DDPM. Stable Diffusion 3, Flux e AudioCraft 2 usano tutti il flow matching.

**5. Autoregressivi basati su token su codici discreti.** Comprimi dati ad alta dimensionalità con un VQ-VAE o un quantizzatore residuo in una breve sequenza di token discreti, poi usa un Transformer per modellare la sequenza di token. Lo usano Parti, MuseNet, AudioLM, VALL-E e il tokenizer di patch di Sora. È la categoria 1 più un tokenizer appreso.

## Una breve storia

| Anno | Modello | Perché è stato importante |
|------|-------|-----------------|
| 2013 | VAE (Kingma) | Primo modello generativo profondo con una funzione di loss utilizzabile. |
| 2014 | GAN (Goodfellow) | Densità implicita, nessuna verosimiglianza: campioni sorprendentemente nitidi. |
| 2015 | DRAW, PixelCNN | Generazione sequenziale di immagini. |
| 2017 | Glow, RealNVP | Flow invertibili; verosimiglianza esatta con la profondità. |
| 2017 | Progressive GAN | Primi volti da un megapixel. |
| 2019 | StyleGAN / StyleGAN2 | Volti fotorealistici ancora difficili da battere in quel singolo dominio. |
| 2020 | DDPM (Ho) | La diffusione diventa pratica. |
| 2021 | CLIP, DALL-E 1, VQGAN | Il text-to-image diventa mainstream. |
| 2022 | Imagen, Stable Diffusion 1, DALL-E 2 | Diffusione latente + condizionamento sul testo = commodity. |
| 2022 | ControlNet, LoRA | Controllo fine sulla diffusione preaddestrata. |
| 2023 | SDXL, Midjourney v5, Flow matching | Scala + dinamiche di addestramento migliori. |
| 2024 | Sora, Stable Diffusion 3, Flux.1 | Diffusione video; vince il flow matching. |
| 2025 | Veo 2, Kling 1.5, Runway Gen-3, Nano Banana | Video di livello produzione. |
| 2026 | Consistency + Rectified Flow | Campionamento in un solo passo a partire da backbone di diffusione. |

## Il triage in cinque domande

Quando esce il paper di un nuovo modello generativo, rispondi a queste cinque domande prima di leggere la sezione sul metodo.

1. **Che cosa viene modellato?** Pixel, latenti, token discreti, gaussiane 3D, mesh, forme d'onda?
2. **La densità è esplicita o implicita?** Scrivono $\log p(x)$?
3. **Campionamento: in un colpo o iterativo?** Iterativo significa inferenza più lenta; in un colpo di solito significa avversariale o distillato.
4. **Condizionamento: nessuno, classe, testo, immagine, posa?** Determina la loss e l'impalcatura architetturale.
5. **Valutazione: FID, CLIP score, IS, preferenza umana, accuratezza sul compito?** Ognuna ha modalità di fallimento note (vedi Lezione 14).

Risponderai di nuovo a queste cinque domande per ogni lezione di questa fase. Alla fine, saranno un riflesso.

```figure
autoencoder-bottleneck
```

## Costruiscilo

Il codice di questa lezione è una visualizzazione leggera: adatta una mistura di gaussiane 1-D a partire da campioni con tre approcci giocattolo (kernel density, istogramma discreto e un generatore "alla GAN" basato sul campione più vicino), così puoi vedere la differenza tra densità esplicita e implicita su un problema che puoi stampare in una sola schermata.

Esegui `code/main.py`. Estrae 2000 campioni da una mistura gaussiana a due modi, poi stampa:

```
explicit density (histogram): p(x in [-0.5, 0.5]) ≈ 0.38
approximate density (KDE):     p(x in [-0.5, 0.5]) ≈ 0.41
implicit (nearest-sample gen): 20 new samples printed, no p(x)
```

Nota: i primi due ti permettono di chiedere "quanto è probabile questo punto?". Il terzo no. È la distinzione *esplicito vs implicito* che conterà in ogni lezione futura.

## Usalo

Quale famiglia, per quale compito, nel 2026?

| Compito | Famiglia migliore | Perché |
|------|-------------|-----|
| Volti fotorealistici, dominio ristretto | StyleGAN 2/3 | Ancora la più nitida, inferenza più veloce. |
| Text-to-image generale | Diffusione latente + flow matching | SD3, Flux.1, DALL-E 3. |
| Text-to-image veloce | Rectified flow + distillazione | SDXL-Turbo, SD3-Turbo, LCM. |
| Text-to-video | Diffusion Transformer + flow matching | Sora, Veo 2, Kling. |
| Voce + musica | AR basato su token (AudioLM, VALL-E, MusicGen) o flow matching (AudioCraft 2) | I token discreti scalano a basso costo. |
| Scene 3D | Fit con Gaussian Splatting, prior di diffusione | 3D-GS per la ricostruzione, diffusione per le nuove viste. |
| Stima della densità (senza campionamento) | Flow | Unica famiglia con $\log p(x)$ esatto. |
| Simulazione / fisica | Flow matching, score SDE | Traiettorie rettilinee, campi vettoriali lisci. |

## Mettilo in produzione

Salva come `outputs/skill-model-chooser.md`.

La skill prende la descrizione di un compito e restituisce: (1) quale famiglia usare, (2) un elenco ordinato di tre opzioni open e tre ospitate, (3) la probabile modalità di fallimento da tenere d'occhio e (4) un budget di calcolo/tempo.

## Esercizi

1. **Facile.** Per ciascuno di questi cinque prodotti, individua la famiglia e il backbone: ChatGPT image, Midjourney v7, Sora, Runway Gen-3, ElevenLabs. Le prove devono provenire da report tecnici pubblici.
2. **Medio.** Il paper che leggerai domani dichiara un campionamento 100 volte più veloce della diffusione. Scrivi tre domande per verificare se il guadagno di velocità regge con il condizionamento e l'alta risoluzione.
3. **Difficile.** Prendi un dominio che ti interessa (ad es. struttura proteica, CAD, molecole, traiettorie). Rispondi al triage in cinque domande per il modello SOTA attuale in quel dominio e abbozza che cosa cambierebbe un modello migliore.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Modello generativo | "Crea roba nuova" | Impara un campionatore per $p_{\text{data}}(x)$ ed eventualmente espone $\log p(x)$. |
| Densità esplicita | "Puoi valutarla" | Il modello fornisce un $\log p(x)$ in forma chiusa o trattabile. |
| Densità implicita | "Stile GAN" | Solo un campionatore: nessun modo di valutare $p(x)$ in un dato punto. |
| ELBO | "Evidence lower bound" | Un limite inferiore trattabile di $\log p(x)$; VAE e diffusione lo ottimizzano. |
| Score | "Gradiente della log-densità" | $\nabla_x \log p(x)$; i modelli di diffusione e SDE imparano questo campo. |
| Ipotesi della varietà (manifold hypothesis) | "I dati vivono su una superficie" | I dati ad alta dimensionalità si concentrano su una varietà a bassa dimensionalità; è il motivo per cui la riduzione della dimensionalità funziona. |
| Autoregressivo | "Predici il pezzo successivo" | Fattorizza la distribuzione congiunta come prodotto di condizionali. |
| Latente | "Codice compresso" | Rappresentazione a bassa dimensionalità da cui un decoder può ricostruire l'input. |

## Nota di produzione: cinque famiglie, cinque forme di inferenza

Ogni famiglia corrisponde a una diversa curva di costo del server di inferenza. La letteratura sull'inferenza in produzione inquadra l'inferenza degli LLM come prefill + decode; la stessa scomposizione vale qui:

- **Autoregressivi (categorie 1 e 5).** La decodifica sequenziale domina la latenza; KV-cache, continuous batching e speculative decoding si applicano direttamente.
- **VAE / diffusione / flow matching (categorie 2 e 4).** Non c'è decodifica nel senso degli LLM. Costo = `num_steps × step_cost`, e lo `step_cost` è un forward di transformer o U-Net alla piena risoluzione latente. Le manopole di produzione sono il numero di passi (DDIM / DPM-Solver / distillazione), la dimensione del batch e la precisione (bf16 / fp8 / int4).
- **GAN (categoria 3).** Un solo forward pass. Nessuno schedule, nessuna KV-cache. TTFT ≈ latenza totale. Per questo StyleGAN vince ancora sulla UX in domini ristretti.

Quando leggi "più veloce della diffusione" nell'abstract di un paper, traducilo in "meno passi × stesso costo per passo" oppure "stessi passi × costo per passo inferiore". Tutto il resto è marketing.

## Letture consigliate

- [Goodfellow et al. (2014). Generative Adversarial Nets](https://arxiv.org/abs/1406.2661) — il paper sulle GAN.
- [Kingma & Welling (2013). Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) — il paper sui VAE.
- [Ho, Jain, Abbeel (2020). Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) — il paper su DDPM.
- [Song et al. (2021). Score-Based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456) — la diffusione come SDE.
- [Lipman et al. (2023). Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) — il paper sul flow matching.
- [Esser et al. (2024). Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206) — Stable Diffusion 3.
