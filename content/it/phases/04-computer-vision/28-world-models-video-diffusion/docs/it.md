# World model e video diffusion

> Un modello video che predice i prossimi secondi di una scena è un simulatore del mondo. Condiziona quella predizione sulle azioni e ottieni un motore di gioco appreso.

**Type:** Learn + Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 10 (Diffusion), Phase 4 Lesson 12 (Video Understanding), Phase 4 Lesson 23 (DiT + Rectified Flow)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Spiegare la differenza tra un modello di pura generazione video (Sora 2) e un world model condizionato sulle azioni (Genie 3, DreamerV3)
- Descrivere un video DiT: patch spazio-temporali, codifica posizionale 3D, attenzione congiunta sui token (T, H, W)
- Seguire come un world model si inserisce nella robotica: il VLM pianifica → il modello video simula → la dinamica inversa emette le azioni
- Scegliere tra Sora 2, Genie 3, Runway GWM-1 Worlds, Wan-Video e HunyuanVideo per un dato caso d'uso (video creativo, simulazione interattiva, sintesi per la guida autonoma)

## Il problema

Nel 2026 generazione video e world modelling sono convergiti. Un modello capace di generare un minuto coerente di video ha, in un certo senso, imparato come si muove il mondo: permanenza degli oggetti, gravità, causalità, stile. Se condizioni quella predizione sulle azioni (cammina a sinistra, apri la porta), il modello video diventa un simulatore apprendibile. Può sostituire un motore di gioco, un simulatore di guida o un ambiente di robotica.

La posta in gioco è concreta. Genie 3 genera ambienti giocabili a partire da una singola immagine. Runway GWM-1 Worlds sintetizza scene esplorabili all'infinito. Sora 2 produce video di un minuto con audio sincronizzato e fisica modellata. NVIDIA Cosmos-Drive, Wayve Gaia-2 e Tesla DrivingWorld generano video di guida realistici come dati di addestramento per i veicoli autonomi. Il paradigma dei world model sta silenziosamente prendendo il controllo del sim-to-real nella robotica.

Questa è la lezione "quadro d'insieme" della Fase 4. Collega generazione di immagini, comprensione video e ragionamento agentico nel pattern architetturale verso cui si sta muovendo la ricerca dominante.

## Il concetto

### Tre famiglie di world modelling

```mermaid
flowchart LR
    subgraph GEN["Pure video generation"]
        G1["Text / image prompt"] --> G2["Video DiT"] --> G3["Video frames"]
    end
    subgraph ACTION["Action-conditioned world model"]
        A1["Past frames + action"] --> A2["Latent-action video DiT"] --> A3["Next frames"]
        A3 --> A1
    end
    subgraph RL["World models for RL (DreamerV3)"]
        R1["State + action"] --> R2["Latent transition model"] --> R3["Next latent + reward"]
        R3 --> R1
    end

    style GEN fill:#dbeafe,stroke:#2563eb
    style ACTION fill:#fef3c7,stroke:#d97706
    style RL fill:#dcfce7,stroke:#16a34a
```

- **Sora 2** è pura generazione video condizionata sui prompt. Nessuna interfaccia per le azioni. Non puoi "guidarlo" a metà del rollout.
- **Genie 3**, **GWM-1 Worlds** e **Mirage / Magica** sono world model condizionati sulle azioni. Inferiscono azioni latenti dal video osservato, poi condizionano sulle azioni le predizioni dei frame futuri. Sono interattivi: premi dei tasti o muovi una telecamera e la scena risponde.
- **DreamerV3** e la classica famiglia di world model per l'RL predicono in uno spazio latente con un condizionamento esplicito sulle azioni, addestrati su un segnale di ricompensa (reward). Meno visivi; più utili per un RL efficiente in termini di campioni.

### Architettura del video DiT

```
Video latent:          (C, T, H, W)
Patchify (spatial):    grid of P_h x P_w patches per frame
Patchify (temporal):   group P_t frames into a temporal patch
Resulting tokens:      (T / P_t) * (H / P_h) * (W / P_w) tokens
```

La codifica posizionale è 3D: un embedding rotary o appreso per ogni coordinata (t, h, w). L'attenzione può essere:

- **Congiunta completa**: tutti i token prestano attenzione a tutti i token. $O(N^2)$ con $N$ token. Proibitiva per i video lunghi.
- **Divisa**: alterna attenzione temporale (stessa posizione spaziale, attraverso il tempo: `(H*W) * T^2`) e attenzione spaziale (stesso timestep, attraverso lo spazio: `T * (H*W)^2`). Usata da TimeSformer e dalla maggior parte dei video DiT.
- **A finestra**: finestre locali in (t, h, w). Usata da Video Swin.

Ogni modello di video diffusion del 2026 usa uno di questi tre pattern, più il condizionamento AdaLN (Lezione 23) e il rectified flow.

### Condizionare sulle azioni: modelli ad azione latente

Genie apprende un'**azione latente** per ogni frame, predicendo in modo discriminativo l'azione tra una coppia di frame consecutivi. Il decoder del modello si condiziona poi sull'azione latente inferita, non su tasti espliciti della tastiera. In inferenza, un utente può specificare un'azione latente (o campionarne una da un prior nuovo) e il modello genera il frame successivo coerente con quell'azione.

Sora salta del tutto l'interfaccia per le azioni. Il suo decoder predice i token spazio-temporali successivi da quelli passati. Il prompt condiziona l'inizio; nulla lo guida a metà generazione.

### Plausibilità fisica

Il rilascio di Sora 2 nel 2026 ha pubblicizzato esplicitamente la **plausibilità fisica**: peso, equilibrio, permanenza degli oggetti, causa ed effetto. Il team l'ha misurata con punteggi di plausibilità valutati a mano. Rispetto a Sora 1, il modello migliora in modo visibile su oggetti che cadono, personaggi che si scontrano e fallimenti voluti (un salto mancato).

La plausibilità resta la modalità di fallimento dominante. I video del 2024-2025 di persone che mangiano spaghetti o bevono da un bicchiere hanno rivelato che al modello manca una rappresentazione persistente degli oggetti. I modelli del 2026 (Sora 2, Runway Gen-5, HunyuanVideo) riducono questi problemi, ma non li eliminano.

### World model per la guida autonoma

I world model di guida generano scene stradali realistiche condizionate su traiettorie, bounding box o mappe di navigazione. Utilizzi:

- **Cosmos-Drive-Dreams** (NVIDIA): genera minuti di video di guida per l'addestramento RL.
- **Gaia-2** (Wayve): sintesi di scene condizionata sulla traiettoria per valutare le policy.
- **DrivingWorld** (Tesla): simula meteo, ora del giorno e condizioni di traffico diverse.
- **Vista** (ByteDance): sintesi reattiva di scene di guida.

Sostituiscono la costosa raccolta di dati reali per i casi limite (pedoni che attraversano fuori dalle strisce di notte, incroci ghiacciati, tipi di veicolo insoliti) che altrimenti richiederebbero milioni di miglia di guida.

### Stack per la robotica: VLM + modello video + dinamica inversa

Il ciclo robotico emergente a tre componenti:

1. Il **VLM** interpreta l'obiettivo ("raccogli la tazza rossa") e pianifica una sequenza di azioni ad alto livello.
2. Il **modello di generazione video** simula come apparirebbe l'esecuzione di ogni azione: predice le osservazioni N frame più avanti.
3. Il **modello di dinamica inversa** estrae i comandi motori concreti che produrrebbero quelle osservazioni.

Questo sostituisce il reward shaping e l'RL affamato di campioni. Il world model fa l'immaginazione; la dinamica inversa chiude il ciclo sull'attuazione. Genie Envisioner è un'istanza di questo schema; molti gruppi di ricerca stanno convergendo su questa struttura.

### Valutazione

- **Qualità visiva**: FVD (Fréchet Video Distance), studi con utenti.
- **Allineamento al prompt**: CLIPScore per frame, valutazione in stile VQA.
- **Plausibilità fisica**: valutata a mano su una suite di benchmark (il benchmark interno di Sora 2, VBench).
- **Controllabilità** (per i world model interattivi): coerenza azione → osservazione; puoi tornare a uno stato precedente?

### Il panorama dei modelli nel 2026

| Modello | Uso | Parametri | Output | Licenza |
|-------|-----|------------|--------|---------|
| Sora 2 | text-to-video, audio | — | 1 min 1080p + audio | solo API |
| Runway Gen-5 | text/image-to-video | — | clip da 10s | API |
| Runway GWM-1 Worlds | mondo interattivo | — | rollout 3D infinito | API |
| Genie 3 | mondo interattivo da immagine | 11B+ | frame giocabili | anteprima di ricerca |
| Wan-Video 2.1 | text-to-video open | 14B | clip di alta qualità | non commerciale |
| HunyuanVideo | text-to-video open | 13B | clip da 10s | permissiva |
| Cosmos / Cosmos-Drive | simulazione di guida autonoma | 7-14B | scene di guida | NVIDIA open |
| Magica / Mirage 2 | motore di gioco AI-native | — | mondi modificabili | prodotto |

```figure
v4-world-rollout
```

## Costruiscilo

### Passo 1: patchify 3D per il video

```python
import torch
import torch.nn as nn


class VideoPatch3D(nn.Module):
    def __init__(self, in_channels=4, dim=64, patch_t=2, patch_h=2, patch_w=2):
        super().__init__()
        self.proj = nn.Conv3d(
            in_channels, dim,
            kernel_size=(patch_t, patch_h, patch_w),
            stride=(patch_t, patch_h, patch_w),
        )
        self.patch_t = patch_t
        self.patch_h = patch_h
        self.patch_w = patch_w

    def forward(self, x):
        # x: (N, C, T, H, W)
        x = self.proj(x)
        n, c, t, h, w = x.shape
        tokens = x.reshape(n, c, t * h * w).transpose(1, 2)
        return tokens, (t, h, w)
```

Una convoluzione 3D con stride uguale al kernel fa da patchifier spazio-temporale. `(T, H, W) -> (T/2, H/2, W/2)` griglia di token.

### Passo 2: codifica posizionale rotary 3D

Rotary Position Embeddings (RoPE) applicati separatamente lungo gli assi `t`, `h`, `w`:

```python
def rope_3d(tokens, t_dim, h_dim, w_dim, grid):
    """
    tokens: (N, T*H*W, D)
    grid: (T, H, W) sizes
    t_dim + h_dim + w_dim == D
    """
    T, H, W = grid
    n, seq, d = tokens.shape
    if t_dim + h_dim + w_dim != d:
        raise ValueError(f"t_dim+h_dim+w_dim ({t_dim}+{h_dim}+{w_dim}) must equal D={d}")
    assert seq == T * H * W
    t_idx = torch.arange(T, device=tokens.device).repeat_interleave(H * W)
    h_idx = torch.arange(H, device=tokens.device).repeat_interleave(W).repeat(T)
    w_idx = torch.arange(W, device=tokens.device).repeat(T * H)
    # Simplified: just scale channels by frequencies. Real RoPE rotates pairs.
    freqs_t = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(t_dim // 2, device=tokens.device) / (t_dim // 2))
    freqs_h = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(h_dim // 2, device=tokens.device) / (h_dim // 2))
    freqs_w = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(w_dim // 2, device=tokens.device) / (w_dim // 2))
    emb_t = torch.cat([torch.sin(t_idx[:, None] * freqs_t), torch.cos(t_idx[:, None] * freqs_t)], dim=-1)
    emb_h = torch.cat([torch.sin(h_idx[:, None] * freqs_h), torch.cos(h_idx[:, None] * freqs_h)], dim=-1)
    emb_w = torch.cat([torch.sin(w_idx[:, None] * freqs_w), torch.cos(w_idx[:, None] * freqs_w)], dim=-1)
    return tokens + torch.cat([emb_t, emb_h, emb_w], dim=-1)
```

Forma additiva semplificata. Il vero RoPE ruota coppie di canali a diverse frequenze; l'informazione posizionale è la stessa.

### Passo 3: blocco di attenzione divisa

```python
class DividedAttentionBlock(nn.Module):
    def __init__(self, dim=64, heads=2):
        super().__init__()
        self.time_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.space_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ln3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, grid):
        T, H, W = grid
        n, seq, d = x.shape
        # time attention: same (h, w), across t
        xt = x.view(n, T, H * W, d).permute(0, 2, 1, 3).reshape(n * H * W, T, d)
        a, _ = self.time_attn(self.ln1(xt), self.ln1(xt), self.ln1(xt), need_weights=False)
        xt = (xt + a).reshape(n, H * W, T, d).permute(0, 2, 1, 3).reshape(n, seq, d)
        # space attention: same t, across (h, w)
        xs = xt.view(n, T, H * W, d).reshape(n * T, H * W, d)
        a, _ = self.space_attn(self.ln2(xs), self.ln2(xs), self.ln2(xs), need_weights=False)
        xs = (xs + a).reshape(n, T, H * W, d).reshape(n, seq, d)
        xs = xs + self.mlp(self.ln3(xs))
        return xs
```

L'attenzione temporale opera all'interno di ogni posizione spaziale attraverso il tempo; l'attenzione spaziale opera all'interno di ogni frame attraverso le posizioni. Due operazioni $O(T^2 + (HW)^2)$ invece di una $O((THW)^2)$. Questo è il cuore di TimeSformer e di ogni video DiT moderno.

### Passo 4: comporre un piccolo video DiT

```python
class TinyVideoDiT(nn.Module):
    def __init__(self, in_channels=4, dim=64, depth=2, heads=2):
        super().__init__()
        self.patch = VideoPatch3D(in_channels=in_channels, dim=dim, patch_t=2, patch_h=2, patch_w=2)
        self.blocks = nn.ModuleList([DividedAttentionBlock(dim, heads) for _ in range(depth)])
        self.out = nn.Linear(dim, in_channels * 2 * 2 * 2)

    def forward(self, x):
        tokens, grid = self.patch(x)
        for blk in self.blocks:
            tokens = blk(tokens, grid)
        return self.out(tokens), grid
```

Non è un generatore video funzionante; è una demo strutturale che mostra che ogni pezzo ha le forme corrette.

### Passo 5: verificare le forme

```python
vid = torch.randn(1, 4, 8, 16, 16)  # (N, C, T, H, W)
model = TinyVideoDiT()
out, grid = model(vid)
print(f"input  {tuple(vid.shape)}")
print(f"tokens grid {grid}")
print(f"output {tuple(out.shape)}")
```

Aspettati `grid = (4, 8, 8)` e `out = (1, 256, 32)` dopo il patching; la head proietta poi su patch spazio-temporali per token, pronte per essere ricomposte (un-patchify) in un video.

## Usalo

Modalità di accesso in produzione nel 2026:

- **Sora 2 API** (OpenAI): text-to-video, audio sincronizzato. Prezzi premium.
- **Runway Gen-5 / GWM-1** (Runway): image-to-video, mondi interattivi.
- **Wan-Video 2.1 / HunyuanVideo**: open source, self-hosting.
- **Cosmos / Cosmos-Drive** (NVIDIA): simulazione di guida con pesi aperti.
- **Genie 3**: anteprima di ricerca, accesso su richiesta.

Per costruire una demo interattiva di world model: parti da Wan-Video per la qualità, poi aggiungi un adapter ad azione latente per l'interattività. Per la simulazione di guida autonoma: Cosmos-Drive è il riferimento open del 2026.

Per la robotica, lo stack usato sul campo:

1. Obiettivo in linguaggio naturale -> VLM (Qwen3-VL) -> piano ad alto livello.
2. Piano -> modello video ad azione latente -> rollout immaginato.
3. Rollout -> modello di dinamica inversa -> azioni a basso livello.
4. Azioni eseguite -> osservazione reimmessa nel passo 1.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-video-model-picker.md`: sceglie tra Sora 2 / Runway / Wan / HunyuanVideo / Cosmos in base a task, licenza e latenza.
- `outputs/skill-physical-plausibility-checks.md`: una skill che definisce controlli automatici (permanenza degli oggetti, gravità, continuità) da eseguire su qualsiasi video generato prima di pubblicarlo.

## Esercizi

1. **(Facile)** Calcola il numero di token per un video 360p di 5 secondi con patch-t=2, patch-h=8, patch-w=8. Ragiona sulla memoria necessaria per l'attenzione a questa dimensione.
2. **(Medio)** Sostituisci il blocco di attenzione divisa qui sopra con un blocco di attenzione congiunta completa e misura forma e numero di parametri. Spiega perché l'attenzione divisa è necessaria nei modelli video reali.
3. **(Difficile)** Costruisci un modello video minimo ad azione latente: prendi un dataset di triple (frame_t, action_t, frame_{t+1}) (va bene un qualsiasi gioco 2D semplice), addestra un piccolo video DiT condizionato sugli embedding delle azioni e mostra che azioni diverse producono frame successivi diversi.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| World model | "Simulatore appreso" | Un modello che predice le osservazioni future dati stato e azione |
| Video DiT | "Transformer spazio-temporale" | Diffusion transformer con patchificazione 3D e attenzione divisa |
| Azione latente | "Controllo inferito" | Latente d'azione discreto o continuo inferito da coppie di frame; usato per condizionare la generazione del frame successivo |
| Attenzione divisa | "Prima il tempo, poi lo spazio" | Due operazioni di attenzione per blocco (attraverso il tempo, poi attraverso lo spazio) per mantenere gestibile $O(N^2)$ |
| Permanenza degli oggetti | "Le cose restano reali" | Proprietà della scena che i modelli video devono imparare; tipica modalità di fallimento con cibo e oggetti in vetro |
| FVD | "Fréchet Video Distance" | L'equivalente video della FID; metrica principale di qualità visiva |
| Modello di dinamica inversa | "Dalle osservazioni alle azioni" | Dati (stato, stato successivo), restituisce l'azione che li collega; chiude il ciclo robotico |
| Cosmos-Drive | "Il simulatore di guida di NVIDIA" | World model per la guida autonoma con pesi aperti, per RL e valutazione |

## Letture consigliate

- [Report tecnico di Sora (OpenAI)](https://openai.com/index/video-generation-models-as-world-simulators/)
- [Genie: Generative Interactive Environments (Bruce et al., 2024)](https://arxiv.org/abs/2402.15391): world model ad azione latente
- [TimeSformer (Bertasius et al., 2021)](https://arxiv.org/abs/2102.05095): attenzione divisa per i video transformer
- [DreamerV3 (Hafner et al., 2023)](https://arxiv.org/abs/2301.04104): world model per l'RL
- [Cosmos-Drive-Dreams (NVIDIA, 2025)](https://research.nvidia.com/labs/toronto-ai/cosmos-drive-dreams/): world model di guida
- [Top 10 Video Generation Models 2026 (DataCamp)](https://www.datacamp.com/blog/top-video-generation-models)
- [From Video Generation to World Model: repository di survey](https://github.com/ziqihuangg/Awesome-From-Video-Generation-to-World-Model/)
