# Diffusione latente e Stable Diffusion

> La diffusione nello spazio dei pixel su immagini 512×512 è un crimine computazionale. Rombach et al. (2022) hanno notato che per generare un'immagine non ti servono tutte le 786k dimensioni: te ne bastano abbastanza da catturare la struttura semantica, più un decoder separato per il resto. Esegui la diffusione dentro lo spazio latente di un VAE. Quell'unica idea è Stable Diffusion.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 8 · 02 (VAE), Phase 8 · 06 (DDPM), Phase 7 · 09 (ViT)
**Time:** ~75 minutes

## Il problema

Diffusione nello spazio dei pixel a 512² significa che la U-Net lavora su tensor di forma `[B, 3, 512, 512]`. Ogni passo di campionamento costa circa 100 GFLOPS per una U-Net da 500M parametri. Cinquanta passi fanno 5 TFLOPS per immagine. Addestra su un miliardo di immagini e il conto del calcolo diventa assurdo.

La maggior parte di quei FLOP serve a far passare nella rete dettagli percettivamente irrilevanti: la texture ad alta frequenza che un VAE con perdita potrebbe comprimere via. L'idea di Rombach: addestra un VAE una volta sola (il *primo stadio*), congelalo ed esegui la diffusione interamente nello spazio latente 64×64 a 4 canali (il *secondo stadio*). Stessa U-Net. Un sedicesimo dei pixel. Circa 64x FLOP in meno per una qualità paragonabile.

Questa è la ricetta di Stable Diffusion. SD 1.x / 2.x usavano una U-Net da 860M su latenti `64×64×4`, SDXL una U-Net da 2.6B su `128×128×4`, SD3 ha sostituito la U-Net con un Diffusion Transformer (DiT) con flow matching. Flux.1-dev (Black Forest Labs, 2024) è un DiT-MMDiT da 12B parametri. Tutti girano sullo stesso substrato a due stadi.

## Il concetto

![Diffusione latente: compressione VAE + diffusione nello spazio latente](../assets/latent-diffusion.svg)

**Due stadi, addestrati separatamente.**

1. **Stadio 1: VAE.** Encoder $E(x) \to z$, decoder $D(z) \to x$. Compressione obiettivo: downsampling 8× su ogni asse spaziale + regolazione dei canali, così che la dimensione totale del latente sia circa 1/16 del numero di pixel. Loss = ricostruzione (L1 + percettiva LPIPS) + KL (con peso piccolo, così $z$ non è costretto a essere troppo gaussiano, perché non ci serve un campionamento esatto da $z$). Spesso si addestra con una loss avversariale, così le immagini decodificate sono nitide.

2. **Stadio 2: diffusione su $z$.** Tratta $z = E(x_{\text{real}})$ come i dati. Addestra una U-Net (o un DiT) a rimuovere il rumore da $z_t$. In inferenza: campiona $z_0$ con la diffusione, poi $x = D(z_0)$.

**Condizionamento sul testo.** Due componenti in più. Un text encoder congelato (CLIP-L per SD 1.x, CLIP-L+OpenCLIP-G per SD 2/XL, T5-XXL per SD3 e Flux). Un'iniezione tramite cross-attention: ogni blocco della U-Net prende `[Q = image features, K = V = text tokens]` e li mescola. I token sono l'unico modo in cui il testo influenza l'immagine.

**La funzione di loss è identica a quella della Lezione 06.** Lo stesso MSE sul rumore di DDPM / flow matching. Cambi solo il dominio dei dati.

## Varianti di architettura

| Modello | Anno | Backbone | Forma del latente | Text encoder | Parametri |
|-------|------|----------|--------------|--------------|--------|
| SD 1.5 | 2022 | U-Net | 64×64×4 | CLIP-L (77 token) | 860M |
| SD 2.1 | 2022 | U-Net | 64×64×4 | OpenCLIP-H | 865M |
| SDXL | 2023 | U-Net + refiner | 128×128×4 | CLIP-L + OpenCLIP-G | 2.6B + 6.6B |
| SDXL-Turbo | 2023 | Distillato | 128×128×4 | lo stesso | campionamento in 1-4 passi |
| SD3 | 2024 | MMDiT (DiT multimodale) | 128×128×16 | T5-XXL + CLIP-L + CLIP-G | 2B / 8B |
| Flux.1-dev | 2024 | MMDiT | 128×128×16 | T5-XXL + CLIP-L | 12B |
| Flux.1-schnell | 2024 | MMDiT distillato | 128×128×16 | T5-XXL + CLIP-L | 12B, 1-4 passi |

La tendenza: sostituire la U-Net con un DiT (transformer sulle patch latenti), scalare il text encoder (T5 batte CLIP nell'aderenza al prompt), aumentare i canali latenti (da 4 a 16 dà più margine per i dettagli).

```figure
noise-schedule
```

## Costruiscilo

`code/main.py` mette un "VAE" giocattolo 1-D (un encoder fisso che scala di 0.5 e la sua inversa esatta come decoder, a scopo dimostrativo; un VAE vero sarebbe una rete convoluzionale) sopra il DDPM della Lezione 06 e aggiunge il condizionamento di classe con classifier-free guidance. Mostra che la stessa loss di diffusione funziona sia sui valori 1-D grezzi sia su quelli codificati. Questa è l'intuizione chiave.

### Passo 1: encoder/decoder

```python
def encode(x):    return x * 0.5          # toy "compression" to smaller scale
def decode(z):    return z * 2.0
```

Un VAE vero ha pesi addestrati. A scopo didattico questa mappa lineare basta a mostrare che la diffusione opera su $z$ senza curarsi dello spazio dei dati originale.

### Passo 2: diffusione nello spazio di `z`

Lo stesso DDPM della Lezione 06. I dati che la rete vede sono $z = E(x)$. Dopo aver campionato $z_0$, decodifica con $D(z_0)$.

### Passo 3: classifier-free guidance

Durante l'addestramento elimina l'etichetta di classe il 10% delle volte (sostituendola con un token nullo). In inferenza calcola sia $\epsilon_{\text{cond}}$ sia $\epsilon_{\text{uncond}}$, poi:

```python
eps_cfg = (1 + w) * eps_cond - w * eps_uncond
```

$w = 0$ = nessuna guidance (massima diversità), $w = 3$ = default, $w = 7+$ = saturato / troppo nitido.

### Passo 4: condizionamento sul testo (concetto, non codice)

Sostituisci l'etichetta di classe con l'output di un text encoder congelato. Passa l'embedding del testo alla U-Net tramite cross-attention:

```python
h = h + CrossAttention(Q=h, K=text_embed, V=text_embed)
```

Questa è l'unica differenza sostanziale tra un modello di diffusione condizionato sulla classe e Stable Diffusion.

## Insidie

- **Scala del VAE sbagliata.** I VAE di SD 1.x hanno una costante di scala (`scaling_factor ≈ 0.18215`) applicata dopo la codifica. Se te ne dimentichi, la U-Net si addestra su latenti con una varianza completamente sbagliata. Ogni checkpoint ne include una.
- **Text encoder sbagliato senza che te ne accorga.** SD3 ha bisogno di T5-XXL con >=128 token, e il fallback al solo CLIP perde informazione. Controlla sempre `use_t5=True`, altrimenti la fedeltà al prompt crolla.
- **Spazi latenti mescolati.** SDXL, SD3 e Flux usano tutti VAE diversi. Una LoRA addestrata sui latenti di SDXL non funziona su SD3. Hugging Face diffusers 0.30+ si rifiuta di caricare checkpoint incompatibili.
- **CFG troppo alta.** `w > 10` produce immagini sature e "oleose" e segue il prompt in modo eccessivo a scapito della diversità. Il punto ideale è `w = 3-7`.
- **Prompt negativi che sfuggono.** Un prompt negativo vuoto diventa il token nullo; un prompt negativo compilato diventa $\epsilon_{\text{uncond}}$. Non sono la stessa cosa; alcune pipeline usano il token nullo come default senza dirtelo.

## Usalo

Stack di produzione nel 2026:

| Obiettivo | Backbone consigliato |
|--------|----------------------|
| Dominio ristretto, dati accoppiati, addestramento di un modello da zero | Fine-tuning di SDXL (LoRA / completo): il più rapido da mettere in produzione |
| Text-to-image a dominio aperto, pesi aperti | Flux.1-dev (12B, Apache / non commerciale) o SD3.5-Large |
| Inferenza più veloce, pesi aperti | Flux.1-schnell (1-4 passi, Apache) o SDXL-Lightning |
| Migliore aderenza al prompt, servizio ospitato | GPT-Image / DALL-E 3 (ancora), Midjourney v7, Imagen 4 |
| Flussi di editing | Flux.1-Kontext (dic 2024): accetta nativamente immagine + testo |
| Ricerca, baseline | SD 1.5: antico ma molto studiato |

## Mettilo in produzione

Salva `outputs/skill-sd-prompter.md`. La skill prende un prompt testuale + uno stile obiettivo e restituisce: modello + checkpoint, scala CFG, sampler, prompt negativo, risoluzione, una combinazione opzionale ControlNet/IP-Adapter e una checklist di QA passo per passo.

## Esercizi

1. **Facile.** Esegui `code/main.py` con guidance $w \in \lbrace 0, 1, 3, 7, 15 \rbrace$. Registra la media dei campioni per classe. A quale $w$ le medie di classe vanno oltre le medie dei dati reali?
2. **Medio.** Sostituisci l'encoder lineare giocattolo con una coppia encoder/decoder MLP con tanh e una loss di ricostruzione. Riaddestra la diffusione sui nuovi latenti. La qualità dei campioni cambia?
3. **Difficile.** Configura una vera inferenza di Stable Diffusion con diffusers: carica `sdxl-base`, esegui 30 passi Euler con CFG=7 e misura il tempo. Ora passa a `sdxl-turbo` con 4 passi e CFG=0. Stesso soggetto, qualità diversa: descrivi cosa è cambiato e perché.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Primo stadio | "Il VAE" | Coppia encoder/decoder addestrata; comprime 512² in 64². |
| Secondo stadio | "La U-Net" | Modello di diffusione sullo spazio latente. |
| CFG | "Scala di guidance" | $(1+w) \cdot \epsilon_{\text{cond}} - w \cdot \epsilon_{\text{uncond}}$; regola la forza del condizionamento. |
| Token nullo | "Embedding del prompt vuoto" | Embedding non condizionato usato per $\epsilon_{\text{uncond}}$. |
| Cross-attention | "Come entra il testo" | Ogni blocco della U-Net presta attenzione ai token di testo usati come K e V. |
| DiT | "Diffusion Transformer" | Sostituisce la U-Net con un transformer sulle patch latenti; scala meglio. |
| MMDiT | "DiT multimodale" | L'architettura di SD3: flussi di testo e immagine con attenzione congiunta. |
| Fattore di scala del VAE | "Numero magico" | Divide i latenti per circa 5.4 così che la diffusione operi in uno spazio a varianza unitaria. |

## Nota di produzione: eseguire Flux-12B su una GPU consumer da 8GB

L'integrazione di riferimento di Flux è la ricetta canonica per "ho una GPU consumer, posso metterlo in produzione?". Il trucco è la stessa ricetta a tre manopole che la letteratura sull'inferenza in produzione elenca, applicata a un DiT di diffusione:

1. **Caricamento scaglionato.** Flux ha quattro reti che non devono mai coesistere in VRAM: il text encoder T5-XXL (circa 10 GB in fp32), CLIP-L (piccolo), l'MMDiT da 12B e il VAE. Codifica prima il prompt, *elimina* gli encoder, carica il DiT, rimuovi il rumore, *elimina* il DiT, carica il VAE, decodifica. Le GPU consumer da 8GB contengono un solo stadio alla volta.
2. **Quantizzazione a 4 bit con bitsandbytes.** `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)` sia sull'encoder T5 sia sul DiT. Riduce la memoria di 8×, e il calo di qualità è impercettibile per il text-to-image secondo i benchmark di Aritra (linkati nel notebook).
3. **Offload sulla CPU.** `pipe.enable_model_cpu_offload()` sposta automaticamente i moduli tra CPU e GPU man mano che procede ogni forward pass. Aggiunge il 10-20% di latenza, ma permette alla pipeline di girare.

Il conto della memoria è: `10 GB T5 / 8 = 1.25 GB` quantizzato, `12 B params × 0.5 bytes = ~6 GB` per il DiT quantizzato, più le attivazioni. Nei termini di stas00 questo è l'estremo dell'inferenza con TP=1: nessun parallelismo di modello, quantizzazione massima. In produzione useresti TP=2 o TP=4 su H100; per un singolo laptop di sviluppo, la ricetta è questa.

## Letture consigliate

- [Rombach et al. (2022). High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752): Stable Diffusion.
- [Podell et al. (2023). SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis](https://arxiv.org/abs/2307.01952): SDXL.
- [Peebles & Xie (2023). Scalable Diffusion Models with Transformers (DiT)](https://arxiv.org/abs/2212.09748): DiT.
- [Esser et al. (2024). Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206): SD3, MMDiT.
- [Ho & Salimans (2022). Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598): CFG.
- [Labs (2024). Flux.1 — Black Forest Labs announcement](https://blackforestlabs.ai/announcing-black-forest-labs/): la famiglia Flux.1.
- [Documentazione di Hugging Face Diffusers](https://huggingface.co/docs/diffusers/index): implementazione di riferimento per ogni checkpoint qui sopra.
