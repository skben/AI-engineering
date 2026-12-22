# Inpainting, outpainting e editing di immagini

> Il text-to-image crea cose nuove. L'inpainting ripara quelle vecchie. In produzione, il 70% del lavoro fatturabile sulle immagini è editing: cambiare uno sfondo, rimuovere un logo, estendere la tela, rigenerare una mano. L'inpainting è il punto in cui la diffusione si guadagna il pane.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 8 · 07 (Latent Diffusion), Phase 8 · 08 (ControlNet & LoRA)
**Time:** ~75 minutes

## Il problema

Un cliente ti manda una foto di prodotto perfetta con un cartello fastidioso sullo sfondo. Vuoi cancellare il cartello e lasciare tutto il resto identico al pixel. Non puoi eseguire il text-to-image da zero: il risultato avrebbe un colore diverso, un'illuminazione diversa, un'angolazione del prodotto diversa. Vuoi rigenerare *solo* la regione mascherata, e vuoi che la rigenerazione rispetti il contesto circostante.

Questo è l'inpainting. Varianti:

- **Inpainting.** Rigenera dentro una maschera, mantieni i pixel fuori.
- **Outpainting.** Rigenera fuori da una maschera (o oltre la tela), mantieni l'interno.
- **Image editing.** Rigenera l'intera immagine ma mantieni la fedeltà semantica o strutturale all'originale (SDEdit, InstructPix2Pix).

Ogni pipeline di diffusione nel 2026 include una modalità di inpainting. Flux.1-Fill, Stable Diffusion Inpaint, SDXL-Inpaint, DALL-E 3 Edit. Funzionano tutte secondo lo stesso principio.

## Il concetto

![Inpainting: denoising consapevole della maschera con reiniezione che preserva il contesto](../assets/inpainting.svg)

### L'approccio ingenuo (e perché è sbagliato)

Esegui il text-to-image standard con una maschera. A ogni passo di campionamento, sostituisci la regione non mascherata del latente rumoroso con l'immagine pulita diffusa in avanti. Funziona... male. Gli artefatti di bordo trapelano perché il modello non ha alcuna informazione su cosa ci sia nella regione mascherata.

### Il modello di inpainting corretto

Addestra una U-Net modificata che prende 9 canali di input invece di 4:

```
input = concat([ noisy_latent (4ch), encoded_image (4ch), mask (1ch) ], dim=channel)
```

I canali extra sono una copia dell'immagine sorgente codificata dal VAE più una maschera a canale singolo. In fase di addestramento, mascheri a caso regioni dell'immagine e addestri il modello a fare il denoising solo della regione mascherata, mentre la regione non mascherata viene data come segnale di condizionamento pulito. In inferenza, il modello può "vedere" ciò che circonda la regione mascherata e produce completamenti coerenti.

SD-Inpaint, SDXL-Inpaint e Flux-Fill usano tutti questo input a 9 canali (o analogo). Diffusers `StableDiffusionInpaintPipeline`, `FluxFillPipeline`.

### SDEdit (Meng et al., 2022) — editing gratuito

Aggiungi rumore all'immagine sorgente fino a un `t` intermedio, poi esegui la catena inversa da `t` fino a 0 con un nuovo prompt. Nessun riaddestramento. La scelta del `t` di partenza scambia fedeltà con libertà creativa:

- `t/T = 0.3` → quasi identica alla sorgente, piccole modifiche stilistiche
- `t/T = 0.6` → modifiche moderate, preserva la struttura grossolana
- `t/T = 0.9` → generata da quasi-rumore, preservazione minima della sorgente

### InstructPix2Pix (Brooks et al., 2023)

Fai fine-tuning di un modello di diffusione su triple `(input_image, instruction, output_image)`. In inferenza, condiziona sia sull'immagine di input sia su un'istruzione testuale ("fallo tramonto", "aggiungi un drago"). Due scale CFG: scala dell'immagine e scala del testo.

### RePaint (Lugmayr et al., 2022)

Tieni un modello di diffusione non condizionale standard. A ogni passo inverso, ricampiona: salta ogni tanto indietro a uno stato più rumoroso e rigenera. Evita gli artefatti di bordo. Si usa quando non hai un modello di inpainting addestrato.

```figure
inpaint-mask-reinject
```

## Costruiscilo

`code/main.py` implementa uno schema giocattolo di inpainting 1-D su dati a 5 dimensioni. Addestriamo un DDPM su dati a mistura 5-D in cui ogni campione è composto da 5 float di uno di due cluster. In inferenza "mascheriamo" 2 delle 5 dimensioni, iniettiamo a ogni passo la versione rumorosa in avanti delle tre non mascherate e rigeneriamo solo le dimensioni mascherate.

### Passo 1: dati DDPM 5-D

```python
def sample_data(rng):
    cluster = rng.choice([0, 1])
    center = [-1.0] * 5 if cluster == 0 else [1.0] * 5
    return [c + rng.gauss(0, 0.2) for c in center], cluster
```

### Passo 2: addestra il denoiser su tutte e 5 le dimensioni

DDPM standard. La rete produce una predizione di rumore 5-D per un input rumoroso 5-D.

### Passo 3: in inferenza, inversione consapevole della maschera

```python
def inpaint_step(x_t, mask, clean_image, alpha_bars, t, rng):
    # replace unmasked dims with a freshly noised version of the clean source
    a_bar = alpha_bars[t]
    for i in range(len(x_t)):
        if not mask[i]:
            x_t[i] = math.sqrt(a_bar) * clean_image[i] + math.sqrt(1 - a_bar) * rng.gauss(0, 1)
    # ...then run the normal reverse step on x_t
```

Questo è l'approccio ingenuo e funziona su dati giocattolo 1-D. L'inpainting reale di immagini usa l'input a 9 canali perché la coerenza della texture conta di più.

### Passo 4: outpainting

L'outpainting è inpainting con la maschera invertita: maschera la nuova tela (prima inesistente), riempi il resto con l'originale. Obiettivo di addestramento identico.

## Insidie

- **Giunzioni.** L'approccio ingenuo lascia confini visibili perché l'informazione di gradiente non attraversa la maschera. Soluzione: dilata la maschera di 8-16 pixel, oppure usa un vero modello di inpainting.
- **Perdita della maschera.** Se la regione non mascherata dell'immagine di condizionamento è di bassa qualità o rumorosa, inquina la generazione dentro la maschera. Fai un denoising o una leggera sfocatura.
- **La CFG interagisce con la dimensione della maschera.** CFG alta su una maschera piccola = patch saturata. Riduci la CFG per le modifiche piccole.
- **Dirupo di fedeltà di SDEdit.** Passare da `t/T = 0.5` a `t/T = 0.6` può far perdere l'identità del soggetto. Fai uno sweep e salva checkpoint.
- **Prompt non coerente.** Il prompt dovrebbe descrivere l'*intera* immagine, non solo il nuovo contenuto. "A cat sitting on a chair" e non "a cat".

## Usalo

| Compito | Pipeline |
|------|----------|
| Rimuovere un oggetto, maschera piccola | SD-Inpaint o Flux-Fill, prompt standard |
| Sostituire il cielo | SD-Inpaint + "blue sky at sunset" |
| Estendere la tela | Modalità outpaint di SDXL (feather di 8px) o Flux-Fill con maschera di outpaint |
| Rigenerare mano / volto | SD-Inpaint con prompt che ridescrive il soggetto + ControlNet-Openpose |
| Cambiare lo stile di una regione | SDEdit a `t/T=0.5` sulla regione mascherata |
| "Make it sunset" | InstructPix2Pix o Flux-Kontext |
| Sostituzione dello sfondo | Maschera SAM → SD-Inpaint |
| Fedeltà ultra-alta | Flux-Fill o GPT-Image (ospitato) per i casi più difficili |

SAM (Segment Anything di Meta, 2023) + inpaint di diffusione è la pipeline di rimozione dello sfondo del 2026. SAM 2 (2024) funziona sul video.

## Mettilo in produzione

Salva `outputs/skill-editing-pipeline.md`. La skill prende un'immagine originale + descrizione della modifica + maschera opzionale (o prompt SAM) e restituisce: approccio di generazione della maschera, modello base, scale CFG (immagine + testo), SDEdit-t o modalità di inpainting e checklist di QA.

## Esercizi

1. **Facile.** In `code/main.py`, fai variare la frazione di dimensioni mascherate da 0.2 a 0.8. A quale frazione la qualità dell'inpaint (residuo nelle dimensioni mascherate) eguaglia la generazione non condizionale?
2. **Medio.** Implementa RePaint: a ogni 10° passo inverso, salta indietro di 5 passi (aggiungi rumore) e rifai il denoising. Misura se riduce il residuo di bordo al margine della maschera.
3. **Difficile.** Usa Hugging Face diffusers per confrontare: SD 1.5 Inpaint + ControlNet-Openpose contro Flux.1-Fill su 20 compiti di rigenerazione di volti. Valuta separatamente l'aderenza alla posa e la preservazione dell'identità.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Inpainting | "Riempi il buco" | Rigenera dentro una maschera; mantieni i pixel fuori. |
| Outpainting | "Estendi la tela" | Rigenera fuori dalla tela; mantieni l'interno. |
| U-Net a 9 canali | "Il vero modello di inpainting" | U-Net con `noisy \| encoded-source \| mask` come input. |
| SDEdit | "Img2img con livello di rumore" | Aggiungi rumore fino al tempo `t`, fai il denoising con un nuovo prompt. |
| InstructPix2Pix | "Modifiche solo testuali" | Diffusione con fine-tuning su triple (immagine, istruzione, output). |
| RePaint | "Nessun riaddestramento" | Riaggiunge rumore periodicamente durante l'inversione per ridurre le giunzioni. |
| SAM | "Segment Anything" | Generatore di maschere tramite clic o riquadri; si abbina all'inpaint. |
| Flux-Kontext | "Edit con contesto" | Variante di Flux che accetta un'immagine di riferimento + istruzione per le modifiche. |

## Nota di produzione: le pipeline di editing sono sensibili alla latenza

Gli utenti che modificano un'immagine si aspettano round trip sotto i 5 secondi. Un SDXL-Inpaint a 30 passi a 1024² richiede 3-4 s su una L4, più la generazione della maschera SAM (~200 ms) e codifica/decodifica VAE (~500 ms combinati). In termini di produzione, è vincolato dal TTFT più che dal throughput: batch 1, bassa concorrenza, minimizza ogni fase:

- **SAM-H è il più lento.** SAM-H a 1024² richiede ~200 ms; SAM-ViT-B ~40 ms con una piccola perdita di qualità. SAM 2 (video) aggiunge overhead temporale; non usarlo per modifiche su una singola immagine.
- **Salta la codifica quando possibile.** `pipe.image_processor.preprocess(img)` codifica in latenti. Se hai i latenti della generazione precedente (tipico nelle UI di editing iterativo), passali direttamente con `latents=...` per saltare una codifica VAE.
- **La dilatazione della maschera conta anche per il throughput.** Una maschera piccola significa che gran parte del forward pass della U-Net è sprecata (i pixel non mascherati vengono comunque fissati). `StableDiffusionInpaintPipeline` di `diffusers` esegue comunque l'intera U-Net; solo le varianti proper-inpaint a 9 canali sfruttano il calcolo mascherato.
- **Flux-Kontext è la risposta del 2025.** Un singolo forward pass su `(source_image, instruction)`: nessuna maschera separata, nessuno sweep del rumore SDEdit. Su una H100 produce una modifica in ~1.5 s. La lezione architetturale: comprimere le fasi.

## Letture consigliate

- [Lugmayr et al. (2022). RePaint: Inpainting using Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2201.09865) — inpainting senza addestramento.
- [Meng et al. (2022). SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations](https://arxiv.org/abs/2108.01073) — SDEdit.
- [Brooks, Holynski, Efros (2023). InstructPix2Pix](https://arxiv.org/abs/2211.09800) — editing con istruzioni testuali.
- [Kirillov et al. (2023). Segment Anything](https://arxiv.org/abs/2304.02643) — SAM, la fonte delle maschere.
- [Ravi et al. (2024). SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714) — SAM per il video.
- [Hertz et al. (2022). Prompt-to-Prompt Image Editing with Cross-Attention Control](https://arxiv.org/abs/2208.01626) — editing a livello di attenzione.
- [Black Forest Labs (2024). Flux.1-Fill and Flux.1-Kontext](https://blackforestlabs.ai/flux-1-tools/) — strumenti del 2024.
