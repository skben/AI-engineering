# Generazione di video

> Un'immagine è un tensore 2D. Un video è un tensore 3D. La teoria è la stessa; il calcolo è 10-100 volte più pesante. Sora di OpenAI (feb 2024) ha dimostrato che era possibile. Nel 2026 Veo 2, Kling 1.5, Runway Gen-3, Pika 2.0 e WAN 2.2 producono video da testo a 1080p in produzione, e lo stack open-weights (CogVideoX, HunyuanVideo, Mochi-1, WAN 2.2) è indietro di 12 mesi.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 8 · 07 (Latent Diffusion), Phase 7 · 09 (ViT), Phase 8 · 06 (DDPM)
**Time:** ~45 minutes

## Il problema

Un video di 10 secondi a 1080p e 24 fps è fatto di 240 frame da 1920×1080×3 pixel. Sono circa 1,5 GB di dati grezzi per clip. La diffusione nello spazio dei pixel non è praticabile. Ti servono:

1. **Compressione spazio-temporale.** Un VAE che codifica video, non singoli frame, in una sequenza di patch spazio-temporali.
2. **Coerenza temporale.** I frame devono condividere contenuto, illuminazione e identità degli oggetti per diversi secondi. La rete deve modellare il movimento.
3. **Budget di calcolo.** L'addestramento video costa 10-100 volte più di quello per le immagini, a parità di dimensione del modello.
4. **Condizionamento.** Testo, immagine (primo frame), audio o un altro video. La maggior parte dei modelli di produzione li accetta tutti e quattro.

L'architettura che ha risolto il problema è il **Diffusion Transformer (DiT)** applicato a patch spazio-temporali e addestrato su enormi dataset di coppie (prompt, didascalia, video). La funzione di loss della diffusione è la stessa della Lezione 06.

## Il concetto

![Diffusione video: patchify, DiT, decodifica](../assets/video-generation.svg)

### Patchify

Codifica il video con un VAE 3D (compressione spazio-temporale appresa). Il latente ha forma `[T_latent, H_latent, W_latent, C_latent]`. Dividilo in patch di dimensione `[t_p, h_p, w_p]`. Nei modelli in stile Sora, `t_p = 1` (patch per singolo frame) oppure `t_p = 2` (ogni due frame). Un video di 10 secondi a 1080p si comprime in circa 20.000-100.000 patch.

### DiT spazio-temporale

Un transformer elabora la sequenza piatta di patch. Ogni patch ha un positional embedding 3D (tempo + y + x). L'attenzione di solito è fattorizzata:

- **Attenzione spaziale** all'interno delle patch di ciascun frame.
- **Attenzione temporale** tra i frame, nella stessa posizione spaziale.
- **L'attenzione 3D completa** costa 16-100 volte di più; si usa solo a bassa risoluzione o nella ricerca.

### Condizionamento sul testo

Cross-attention con un grande encoder di testo (T5-XXL per Sora; anche CogVideoX-5B usa T5-XXL). I prompt lunghi contano: il training set di Sora conteneva ri-didascalie dense generate da GPT, con una media di 200 token per clip.

### Addestramento

Loss di diffusione standard (predizione di ε o v) sui latenti spazio-temporali. Dati: video dal web + circa 100M di clip curate + didascalie sintetiche. Calcolo: oltre 10.000 ore di GPU anche per un piccolo esperimento di ricerca; su scala Sora si superano le 100.000.

## Il panorama di produzione nel 2026

| Modello | Data | Durata max | Risoluzione max | Pesi aperti? | Note |
|-------|------|--------------|---------|---------------|---------|
| Sora (OpenAI) | 2024-02 | 60s | 1080p | No | Primo modello a mostrare proprietà di simulatore del mondo su larga scala |
| Sora Turbo | 2024-12 | 20s | 1080p | No | Sora di produzione con inferenza 5 volte più veloce |
| Veo 2 (Google) | 2024-12 | 8s | 4K | No | Massima qualità e fisica nel 2025 |
| Veo 3 | 2025 Q3 | 15s | 4K | No | Audio nativo e controllo della camera più solido |
| Kling 1.5 / 2.1 (Kuaishou) | 2024-2025 | 10s | 1080p | No | Miglior movimento umano nel 2025 Q1 |
| Runway Gen-3 Alpha | 2024-06 | 10s | 768p | No | Strumenti video professionali sopra il modello |
| Pika 2.0 | 2024-10 | 5s | 1080p | No | Coerenza dei personaggi più forte |
| CogVideoX (THUDM) | 2024 | 10s | 720p | Sì (2B, 5B) | Primo video aperto su scala 5B |
| HunyuanVideo (Tencent) | 2024-12 | 5s | 720p | Sì (13B) | SOTA aperto a fine 2024 |
| Mochi-1 (Genmo) | 2024-10 | 5.4s | 480p | Sì (10B) | Licenza più permissiva |
| WAN 2.2 (Alibaba) | 2025-07 | 5s | 720p | Sì | Miglior modello aperto a metà 2025 |

I pesi aperti stanno colmando il divario più in fretta che nel campo delle immagini: HunyuanVideo + i LoRA di WAN 2.2 alimentano già la maggior parte dei flussi di lavoro open source a metà 2026.

```figure
video-diffusion-denoise
```

## Costruiscilo

`code/main.py` simula l'idea centrale del DiT spazio-temporale: divide in patch un piccolo video sintetico, aggiunge un embedding di posizione a ogni patch e rimuove il rumore dall'intera sequenza con un'attenzione in stile transformer sulle patch. Niente numpy, solo Python puro. Mostriamo che la coerenza temporale emerge anche in 1-D quando le patch di frame adiacenti condividono un denoiser e gli embedding di posizione.

### Passo 1: patchify di un "video" sintetico 1-D

```python
def make_video(T_frames=8, rng=None):
    # a "video" is a sequence of 1-D values following a smooth trajectory
    base = rng.gauss(0, 1)
    return [base + 0.3 * t + rng.gauss(0, 0.1) for t in range(T_frames)]
```

### Passo 2: embedding di posizione per frame

```python
def pos_embed(t, dim):
    return sinusoidal(t, dim)
```

### Passo 3: il denoiser vede l'intera sequenza

Invece di eliminare il rumore da ogni frame in modo indipendente, la nostra piccola rete concatena i valori di tutti i frame con i rispettivi embedding di posizione e predice il rumore di tutti i frame congiuntamente.

### Passo 4: test di coerenza temporale

Dopo l'addestramento, campiona un video. Misura la differenza tra frame consecutivi. Se il modello ha appreso la struttura temporale, le differenze restano più piccole rispetto al campionare ogni frame in modo indipendente.

## Insidie

- **Campionamento indipendente per frame = flicker.** Se esegui la diffusione di immagini su ogni frame separatamente, l'output sfarfalla perché il rumore di ogni frame è indipendente. La diffusione video risolve il problema accoppiando i frame tramite attenzione o rumore condiviso.
- **Attenzione 3D ingenua = OOM.** L'attenzione 3D completa su un latente di 10 secondi a 1080p richiede centinaia di miliardi di operazioni. Fattorizzala in spaziale + temporale.
- **Le didascalie dei dati contano più della quantità.** Il principale miglioramento di Sora rispetto ai lavori precedenti è stato l'addestramento su didascalie circa 10 volte più dettagliate (clip rietichettate con GPT-4). Il rapporto tecnico di OpenAI lo dice in modo esplicito.
- **Condizionamento sul primo frame.** La maggior parte dei modelli di produzione accetta anche un'immagine come primo frame. È la modalità "image-to-video"; l'addestramento include questa variante.
- **Deriva fisica.** Le clip lunghe (>10s) accumulano piccole incoerenze. Aiutano la generazione a finestra scorrevole e l'ancoraggio ai keyframe.

## Usalo

| Caso d'uso | Scelta 2026 |
|----------|-----------|
| Text-to-video della massima qualità, ospitato | Veo 3 o Sora |
| Cinematografico con controllo della camera | Runway Gen-3 con motion brush |
| Coerenza dei personaggi tra le clip | Pika 2.0 o Kling 2.1 |
| Pesi aperti, fine-tuning rapido | WAN 2.2 + LoRA |
| Image-to-video | WAN 2.2-I2V, Kling 2.1 I2V o Runway |
| Sincronizzazione labiale audio-to-video | Veo 3 (audio nativo) o un modello dedicato al lip sync |
| Editing video | Runway Act-Two, Kling Motion Brush, Flux-Kontext (fotogramma singolo) |

A parità di qualità, il costo per secondo di video è sceso di 20 volte tra il 2024 e il 2026.

## Mettilo in produzione

Salva `outputs/skill-video-brief.md`. La skill riceve un brief video (durata, formato, stile, piano della camera, coerenza del soggetto, audio) e produce: modello + hosting, impalcatura del prompt (linguaggio di camera, descrizione del soggetto, descrittori di movimento), protocollo di seed + riproducibilità e una checklist di QA a livello di frame.

## Esercizi

1. **Facile.** In `code/main.py`, confronta la differenza tra frame consecutivi per (a) campionamento indipendente per frame, (b) campionamento congiunto della sequenza. Riporta media e varianza delle differenze.
2. **Medio.** Aggiungi una condizione sul primo frame: fissa il frame 0 a un valore dato e campiona il resto. Misura come il valore fissato si propaga.
3. **Difficile.** Usa HuggingFace diffusers per eseguire CogVideoX-2B su una GPU locale. Misura il tempo di 20 passi di inferenza a 720p per una clip di 6 secondi. Fai il profiling dell'attenzione spazio-temporale per individuare il collo di bottiglia.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Video VAE | "VAE 3D" | Encoder che comprime `(T, H, W, C)` → latente spazio-temporale. |
| Patch | "I token" | Blocchi 3D di dimensione fissa del latente; input del DiT. |
| Attenzione fattorizzata | "Spaziale + temporale" | Esegui l'attenzione sullo spazio, poi sul tempo; salta l'attenzione 3D completa. |
| Image-to-video (I2V) | "Anima questa foto" | Il modello riceve un'immagine + testo e produce un video che parte da essa. |
| Condizionamento sui keyframe | "Frame ancora" | Fissa frame specifici per controllare l'arco del video. |
| Motion brush | "Indizio direzionale" | Input dell'interfaccia in cui l'utente dipinge vettori di movimento sull'immagine. |
| Ri-didascalie | "Didascalie dense" | Usare un LLM per rietichettare le clip di addestramento con prompt dettagliati. |
| Flicker | "Artefatto temporale" | Incoerenza tra frame consecutivi; si corregge con il denoising accoppiato. |

## Nota di produzione: i latenti video sono un problema di banda di memoria

Una clip di 10 secondi a 1080p e 24 fps è 240 frame × 1920 × 1080 × 3 ≈ 1,5 GB di pixel grezzi. Dopo una compressione 4× del VAE video (`2 × spaziale × 2 × temporale`) il latente è di circa 100 MB per richiesta. Se lo fai passare in un DiT spazio-temporale per 30 passi con batch 1, sposti circa 3 GB/passo attraverso la HBM: il collo di bottiglia è la banda di memoria, non i FLOPs.

Tre leve di produzione, tutte tratte dal capitolo sull'inferenza della letteratura sull'inferenza in produzione:

- **TP sul DiT.** I modelli text-to-video hanno di norma almeno 10B di parametri. TP=4 su 4 H100 è lo standard; PP=2 × TP=2 per i modelli della classe 405B. La latenza per passo cala all'incirca in modo lineare con TP fino al muro dell'all-reduce.
- **Batching dei frame = continuous batching.** In fase di generazione, un video è concettualmente un batch di frame collegati dall'attenzione. Il continuous batching (scheduling in-flight) si applica: inizia a renderizzare il frame `t+1` mentre il frame `t-1` viene restituito, se l'architettura del modello consente la generazione a finestra scorrevole.
- **Cache di prefill a livello di clip.** Per l'image-to-video, il condizionamento sul primo frame è analogo al prefill del prompt di un LLM: calcolalo una volta e riusalo nei passaggi del decoder temporale. È di fatto una KV cache per il video.

## Letture consigliate

- [Brooks et al. (2024). Video generation models as world simulators](https://openai.com/index/video-generation-models-as-world-simulators/) — rapporto tecnico di Sora.
- [Yang et al. (2024). CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer](https://arxiv.org/abs/2408.06072) — CogVideoX.
- [Kong et al. (2024). HunyuanVideo: A Systematic Framework for Large Video Generative Models](https://arxiv.org/abs/2412.03603) — HunyuanVideo.
- [Genmo (2024). Mochi 1 preview model card](https://huggingface.co/genmo/mochi-1-preview) — Mochi-1.
- [Alibaba (2025). WAN 2.2](https://wanvideo.io/) — SOTA aperto a metà 2025.
- [Ho, Salimans, Gritsenko et al. (2022). Video Diffusion Models](https://arxiv.org/abs/2204.03458) — il paper fondativo sulla diffusione video.
- [Blattmann et al. (2023). Align your Latents (Video LDM)](https://arxiv.org/abs/2304.08818) — l'antenato di Stable Video Diffusion.
