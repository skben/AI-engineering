# ControlNet, LoRA e condizionamento

> Il solo testo è un segnale di controllo goffo. ControlNet ti permette di clonare un modello di diffusione preaddestrato e di guidarlo con una mappa di profondità, uno scheletro di posa, uno scarabocchio o un'immagine dei bordi. LoRA ti permette di fare il fine-tuning di un modello da 2B parametri addestrandone 10 milioni. Insieme hanno trasformato Stable Diffusion da giocattolo nella pipeline di immagini del 2026 che ogni agenzia usa in produzione.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 8 · 07 (Latent Diffusion), Phase 10 (LLMs from Scratch — for LoRA foundation)
**Time:** ~75 minutes

## Il problema

Un prompt come "una donna con un vestito rosso che porta a spasso un cane in una strada trafficata" non dà al modello alcuna informazione su *dove* si trova il cane, *in che posa* è la donna o *qual è la prospettiva* della strada. Il testo fissa circa il 10% di ciò che ti serve per specificare un'immagine. Il resto è visivo e non si descrive in modo efficiente a parole.

Addestrare da zero un nuovo modello condizionato per ogni segnale (posa, profondità, canny, segmentazione) è proibitivo. Vuoi tenere congelato il backbone SDXL da 2.6B parametri, attaccarci una piccola rete laterale che legge il condizionamento e lasciare che questa spinga leggermente le feature intermedie del backbone. Questo è ControlNet.

Vuoi anche insegnare al modello concetti nuovi (il tuo volto, il tuo prodotto, il tuo stile) senza riaddestrare il modello completo. Vuoi un delta 100x più piccolo. Questo è LoRA: adattatori a basso rango che si innestano sui pesi di attenzione esistenti.

ControlNet + LoRA + testo = la cassetta degli attrezzi del professionista nel 2026. La maggior parte delle pipeline di immagini in produzione sovrappone 2-5 LoRA, 1-3 ControlNet e un IP-Adapter sopra una base SDXL / SD3 / Flux.

## Il concetto

![ControlNet clona l'encoder; LoRA aggiunge delta a basso rango](../assets/controlnet-lora.svg)

### ControlNet (Zhang et al., 2023)

Prendi un SD preaddestrato. *Clona* la metà encoder della U-Net. Congela l'originale. Addestra il clone ad accettare un input di condizionamento in più (bordi, profondità, posa). Ricollega il clone alla metà decoder dell'originale con skip connection a *convoluzione zero* (convoluzioni 1×1 inizializzate a zero: partono come no-op e imparano un delta).

```
SD U-Net decoder:   ... ← orig_enc_features + zero_conv(controlnet_enc(condition))
```

L'inizializzazione a zero significa che ControlNet parte come identità: nessun danno, anche prima dell'addestramento. Si addestra su 1M di triple (prompt, condizione, immagine) con la loss di diffusione standard.

I ControlNet per ciascuna modalità vengono distribuiti come piccoli modelli laterali (circa 360M per SDXL, circa 70M per SD 1.5). Puoi comporli in inferenza:

```
features += weight_a * control_a(depth) + weight_b * control_b(pose)
```

### LoRA (Hu et al., 2021)

Per qualsiasi layer lineare $W \in \mathbb{R}^{d \times d}$ del modello, congela $W$ e aggiungi un delta a basso rango:

```math
W' = W + \Delta W, \quad \Delta W = B A, \quad A \in \mathbb{R}^{r \times d}, \quad B \in \mathbb{R}^{d \times r}
```

con $r \ll d$. Rango 4-16 è lo standard per l'attenzione, rango 64-128 per fine-tuning pesanti. Numero di nuovi parametri: $2 \cdot d \cdot r$ invece di $d^2$. Per l'attenzione di SDXL con $d=640$, $r=16$: 20k parametri per adattatore invece di 410k, una riduzione di 20x. Su tutto il modello, una LoRA pesa di solito 20-200MB contro i 5GB della base.

In inferenza puoi scalare la LoRA: $W' = W + \alpha \cdot B A$. Un $\alpha = 0.5\text{-}1.5$ è normale. Più LoRA si sommano in modo additivo (con la solita avvertenza che interagiscono in modo non lineare).

### IP-Adapter (Ye et al., 2023)

Un adattatore minuscolo che accetta un'*immagine* come condizionamento (insieme al testo). Usa l'image encoder di CLIP per produrre token di immagine e li inietta nella cross-attention accanto ai token di testo. Circa 20MB per modello base. Ti permette di fare "genera un'immagine nello stile di questo riferimento" senza una LoRA.

## Matrice di componibilità

| Strumento | Cosa controlla | Dimensione | Quando usarlo |
|------|------------------|------|-------------|
| ControlNet | Struttura spaziale (posa, profondità, bordi) | 70-360MB | Layout esatto, composizione |
| LoRA | Stile, soggetto, concetto | 20-200MB | Personalizzazione, stile |
| IP-Adapter | Stile o soggetto da un'immagine di riferimento | 20MB | Nessun testo riesce a descrivere l'aspetto |
| Textual Inversion | Un singolo concetto come nuovo token | 10KB | Legacy, in gran parte sostituito da LoRA |
| DreamBooth | Fine-tuning completo su un soggetto | 2-5GB | Identità forte, calcolo elevato |
| T2I-Adapter | Alternativa più leggera a ControlNet | 70MB | Dispositivi edge, budget di inferenza |

ControlNet ≈ spaziale. LoRA ≈ semantico. Usali entrambi.

```figure
v4-controlnet-zero
```

## Costruiscilo

`code/main.py` simula i due meccanismi in 1-D:

1. **LoRA.** Un layer lineare preaddestrato $W$. Congelalo. Addestra un $BA$ a basso rango tale che $W + BA$ coincida con un layer lineare obiettivo. Mostra che $r = 1$ basta per imparare perfettamente una correzione di rango 1.

2. **ControlNet-lite.** Un predittore "base congelato" e una "rete laterale" che legge un segnale in più. L'output della rete laterale passa per un gate, uno scalare apprendibile inizializzato a zero (la nostra versione della convoluzione zero). Addestra e guarda il gate crescere.

### Passo 1: la matematica di LoRA

```python
def lora(W, A, B, x, alpha=1.0):
    # W is frozen; A, B are the trainable low-rank factors.
    return [W[i][j] * x[j] for i, j in ...] + alpha * (B @ (A @ x))
```

### Passo 2: rete laterale inizializzata a zero

```python
side_out = control_net(x, condition)
gated = gate * side_out  # gate initialized to 0
h = base(x) + gated
```

Al passo 0 l'output è identico alla base. All'inizio dell'addestramento `gate` si aggiorna lentamente: nessuna deriva catastrofica.

## Insidie

- **LoRA scalate troppo.** $\alpha = 2$ o $\alpha = 3$ è un trucco comune per "renderla più forte" che produce output troppo stilizzati o rotti. Tieni $\alpha \le 1.5$.
- **Conflitto tra pesi dei ControlNet.** Usare un ControlNet Pose con peso 1.0 e un ControlNet Depth con peso 1.0 di solito esagera. Una somma dei pesi ≈ 1.0 è un default sicuro.
- **LoRA sulla base sbagliata.** Le LoRA per SDXL non hanno alcun effetto su SD 1.5, senza avvisarti, perché le dimensioni dell'attenzione non coincidono. Diffusers dà un avviso dalla 0.30+.
- **Deriva della Textual Inversion.** I token addestrati su un checkpoint degradano molto su un altro. LoRA è più portabile.
- **Fusione dei pesi LoRA e archiviazione.** Puoi incorporare una LoRA nei pesi del modello base per un'inferenza più veloce (nessuna addizione a runtime), ma perdi la possibilità di scalare $\alpha$ a runtime. Conserva entrambe le versioni.

## Usalo

| Obiettivo | Pipeline nel 2026 |
|------|---------------|
| Riprodurre lo stile artistico di un brand | LoRA addestrata su circa 30 immagini selezionate, rango 32 |
| Mettere il mio volto in un'immagine generata | DreamBooth o LoRA + IP-Adapter-FaceID |
| Posa specifica + prompt | ControlNet-Openpose + SDXL + testo |
| Composizione consapevole della profondità | ControlNet-Depth + SD3 |
| Riferimento + prompt | IP-Adapter + testo |
| Layout esatto | ControlNet-Scribble o ControlNet-Canny |
| Sostituzione dello sfondo | ControlNet-Seg + Inpainting (Lezione 09) |
| Stile veloce in 1 passo | LCM-LoRA su SDXL-Turbo |

## Mettilo in produzione

Salva `outputs/skill-sd-toolkit-composer.md`. La skill prende un compito (asset in input: prompt, immagine di riferimento opzionale, posa opzionale, profondità opzionale, scarabocchio opzionale) e restituisce lo stack di strumenti, i pesi e un protocollo di seed riproducibile.

## Esercizi

1. **Facile.** In `code/main.py`, fai variare il rango `r` della LoRA da 1 a 4. A quale rango la LoRA coincide esattamente con un delta obiettivo di rango 2?
2. **Medio.** Addestra due LoRA separate su due trasformazioni obiettivo. Caricale insieme e mostra la loro interazione additiva. Quando l'interazione smette di essere lineare?
3. **Difficile.** Usa diffusers per impilare: SDXL-base + Canny-ControlNet (peso 0.8) + una LoRA di stile ($\alpha$ 0.8) + IP-Adapter (peso 0.6). Misura il compromesso tra FID e aderenza al prompt al variare dei pesi dello stack.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| ControlNet | "Controllo spaziale" | Encoder clonato + skip a convoluzione zero; legge un'immagine di condizionamento. |
| Convoluzione zero | "Parte come identità" | Convoluzione 1×1 inizializzata a zero; ControlNet parte come no-op. |
| LoRA | "Adattatore a basso rango" | $W + BA$, $r \ll d$; 100x parametri in meno di un fine-tuning completo. |
| rango r | "La manopola" | Compressione della LoRA; tipicamente 4-16, 64+ per personalizzazioni pesanti. |
| $\alpha$ | "Forza della LoRA" | Scala a runtime del delta della LoRA. |
| IP-Adapter | "Immagine di riferimento" | Piccolo adattatore di condizionamento su immagine tramite token immagine di CLIP. |
| DreamBooth | "Fine-tuning completo sul soggetto" | Addestra il modello completo su circa 30 immagini di un soggetto. |
| Textual Inversion | "Nuovo token" | Impara solo un nuovo embedding di parola; legacy, in gran parte sostituito. |

## Nota di produzione: swap di LoRA, corsie ControlNet, serving multi-tenant

Un vero SaaS text-to-image serve centinaia di LoRA e una dozzina di ControlNet sopra lo stesso checkpoint base. Il problema di serving somiglia molto alla multi-tenancy degli LLM (la letteratura di produzione tratta il caso LLM sotto continuous batching e LoRAX / S-LoRA):

- **Fai hot-swap delle LoRA, non fonderle.** Fondere $W' = W + \alpha \cdot B \cdot A$ nella base dà un'inferenza per passo più veloce di circa il 3-5%, ma congela $\alpha$ e la base. Tieni le LoRA calde in VRAM come delta di rango r; diffusers espone `pipe.load_lora_weights()` + `pipe.set_adapters([...], adapter_weights=[...])` per l'attivazione per singola richiesta. Il costo dello swap sono i pesi `2 · d · r · num_layers`: ordine dei MB, meno di un secondo.
- **ControlNet come seconda corsia di attenzione.** L'encoder clonato gira in parallelo alla base. Due ControlNet con peso 1.0 ciascuno = due forward pass in più per passo, non un unico passaggio fuso. Il margine sulla dimensione del batch cala in modo quadratico. Metti in conto circa 1.5× di costo per passo per ogni ControlNet attivo.
- **Anche le LoRA quantizzate.** Se hai quantizzato la base (vedi Lezione 07, Flux su 8GB), anche il delta della LoRA si quantizza senza problemi a 8 o 4 bit. Un caricamento in stile QLoRA ti permette di impilare 5-10 LoRA sopra una base Flux a 4 bit senza far esplodere la memoria.

Specifico per Flux: il notebook Flux-su-8GB di Niels quantizza la base a 4 bit; impilare una LoRA di stile (`pipe.load_lora_weights("user/style-lora")`) su quella base quantizzata con `weight_name="pytorch_lora_weights.safetensors"` funziona comunque. È la ricetta che la maggior parte delle agenzie SaaS mette in produzione nel 2026.

## Letture consigliate

- [Zhang, Rao, Agrawala (2023). Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543): ControlNet.
- [Hu et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): LoRA (nata per gli LLM; si porta sulla diffusione).
- [Ye et al. (2023). IP-Adapter: Text Compatible Image Prompt Adapter](https://arxiv.org/abs/2308.06721): IP-Adapter.
- [Mou et al. (2023). T2I-Adapter: Learning Adapters to Dig Out More Controllable Ability](https://arxiv.org/abs/2302.08453): alternativa più leggera a ControlNet.
- [Ruiz et al. (2023). DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation](https://arxiv.org/abs/2208.12242): DreamBooth.
- [HuggingFace Diffusers: documentazione di ControlNet / LoRA / IP-Adapter](https://huggingface.co/docs/diffusers/training/controlnet): pipeline di riferimento.
