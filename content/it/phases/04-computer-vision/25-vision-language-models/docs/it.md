# Vision-Language Model — Il pattern ViT-MLP-LLM

> Un vision encoder converte un'immagine in token. Un projector MLP mappa quei token nello spazio degli embedding dell'LLM. Un modello linguistico fa il resto. Quel pattern, ViT-MLP-LLM, è ogni VLM di produzione nel 2026.

**Type:** Learn + Use
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 14 (ViT), Phase 4 Lesson 18 (CLIP), Phase 7 Lesson 02 (Self-Attention)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Enunciare l'architettura ViT-MLP-LLM e spiegare che cosa contribuisce ciascuno dei tre componenti
- Confrontare Qwen3-VL, InternVL3.5, LLaVA-Next e GLM-4.6V per numero di parametri, lunghezza del contesto e prestazioni sui benchmark
- Spiegare DeepStack: perché le feature ViT multilivello stringono l'allineamento visione-linguaggio meglio di una sola feature dell'ultimo layer
- Misurare l'allucinazione dei VLM in produzione con il Cross-Modal Error Rate (CMER) e agire sul segnale

## Il problema

CLIP (Phase 4 Lesson 18) ti dà uno spazio di embedding condiviso per immagini e testo, sufficiente per la classificazione zero-shot e il retrieval. Non può rispondere a "quante auto rosse ci sono in questa immagine?" perché CLIP non genera testo: calcola solo punteggi di similarità.

I Vision-Language Model (VLM), cioè Qwen3-VL, InternVL3.5, LLaVA-Next, GLM-4.6V, agganciano un image encoder della famiglia CLIP a un modello linguistico completo. Il modello vede un'immagine più una domanda e genera una risposta. Nel 2026 i VLM open source rivaleggiano con GPT-5 e Gemini-2.5-Pro sui benchmark multimodali (MMMU, MMBench, DocVQA, ChartQA, MathVista, OSWorld), o li battono.

Il trio di pezzi (ViT, projector, LLM) è lo standard. Le differenze tra modelli stanno in quale ViT, quale projector, quale LLM, nei dati di addestramento e nella ricetta di allineamento. Una volta capito il pattern, sostituire un componente è meccanico.

## Il concetto

### L'architettura ViT-MLP-LLM

```mermaid
flowchart LR
    IMG["Image<br/>(H x W x 3)"] --> ViT["Vision encoder<br/>(ViT, CLIP-L,<br/>SigLIP, DINOv3)"]
    ViT --> FEATS["Image tokens<br/>(N, d_vit)"]
    FEATS --> PROJ["Projector<br/>(2-4 layer MLP<br/>or Q-former)"]
    PROJ --> VTOK["Image tokens<br/>in LLM space<br/>(N, d_llm)"]
    TXT["Text prompt"] --> TOK["LLM tokenizer"]
    TOK --> TTOK["Text tokens<br/>(M, d_llm)"]
    VTOK --> CONCAT["Interleave<br/>or concat"]
    TTOK --> CONCAT
    CONCAT --> LLM["Decoder LLM<br/>(Qwen3, LLaMA, etc.)"]
    LLM --> OUT["Text answer"]

    style ViT fill:#dbeafe,stroke:#2563eb
    style PROJ fill:#fef3c7,stroke:#d97706
    style LLM fill:#dcfce7,stroke:#16a34a
```

1. **Vision encoder** — un ViT preaddestrato (CLIP-L/14, SigLIP, DINOv3 o una variante con fine-tuning). Produce token di patch.
2. **Projector** — un piccolo modulo (MLP a 2-4 layer, o un Q-former) che mappa i token di visione nella dimensione di embedding dell'LLM. È qui che avviene la maggior parte del fine-tuning.
3. **LLM** — un modello linguistico solo decoder (Qwen3, Llama, Mistral, GLM, InternLM). Legge in sequenza i token di visione + testo e genera testo.

Tutti e tre i pezzi sono addestrabili in linea di principio. In pratica, vision encoder e LLM restano per lo più congelati mentre il projector si addestra: qualche miliardo di parametri di segnale a basso costo.

### DeepStack

La proiezione standard usa solo l'ultimo layer del ViT. DeepStack (Qwen3-VL) campiona feature da più profondità del ViT e le impila. I layer più profondi portano semantica di alto livello; quelli più superficiali portano informazione spaziale e di texture a grana fine. Dare entrambi all'LLM colma il divario tra "che cosa contiene l'immagine" (semantica) e "dove esattamente" (grounding spaziale).

### Tre fasi di addestramento

I VLM moderni si addestrano a fasi:

1. **Allineamento** — congela ViT e LLM. Addestra solo il projector su coppie immagine-didascalia. Insegna al projector a mappare lo spazio visivo nello spazio linguistico.
2. **Pre-addestramento** — scongela tutto. Addestra su dati immagine-testo interleaved su larga scala (500M+ coppie). Costruisce la conoscenza visiva del modello.
3. **Instruction tuning** — fine-tuning su triple (immagine, domanda, risposta) curate. Insegna il comportamento conversazionale e i formati dei task. È ciò che trasforma un "LM consapevole della visione" in un assistente utilizzabile.

La maggior parte dei fine-tuning LoRA punta alla fase 3 con un piccolo dataset etichettato.

### Confronto tra famiglie di modelli (inizio 2026)

| Modello | Parametri | Vision encoder | LLM | Contesto | Punti di forza |
|-------|--------|----------------|-----|---------|-----------|
| Qwen3-VL-235B-A22B (MoE) | 235B (22B attivi) | ViT custom + DeepStack | Qwen3 | 256K | SOTA generale, agent per GUI |
| Qwen3-VL-30B-A3B (MoE) | 30B (3B attivi) | ViT custom + DeepStack | Qwen3 | 256K | Alternativa MoE più piccola |
| Qwen3-VL-8B (denso) | 8B | ViT custom | Qwen3 | 128K | Default denso per la produzione |
| InternVL3.5-38B | 38B | InternViT-6B | Qwen3 + GPT-OSS | 128K | Forte su MMBench / MMVet |
| InternVL3.5-241B-A28B | 241B (28B attivi) | InternViT-6B | Qwen3 | 128K | Competitivo con GPT-4o |
| LLaVA-Next 72B | 72B | SigLIP | Llama-3 | 32K | Aperto, facile da fare fine-tuning |
| GLM-4.6V | ~70B | custom | GLM | 64K | Open source, OCR forte |
| MiniCPM-V-2.6 | 8B | SigLIP | MiniCPM | 32K | Adatto all'edge |

### Agent visivi

Qwen3-VL-235B raggiunge le massime prestazioni globali su OSWorld, un benchmark per gli **agent visivi** che operano su GUI (desktop, mobile, web). Il modello vede uno screenshot, capisce l'interfaccia ed emette azioni (click, digitazione, scroll). Combinato con gli strumenti, chiude il ciclo sui compiti desktop comuni. È ciò che gira sotto il cofano della maggior parte delle demo "AI PC" del 2026.

### Capacità agentiche + varianti di RoPE

I VLM devono sapere **quando** si trova un frame in un video. Qwen3-VL è passato da T-RoPE (rotary position embedding temporali) all'**allineamento temporale basato su testo**: token di testo con timestamp espliciti intercalati ai frame del video. Il modello vede "`<timestamp 00:32>` frame, prompt" e può ragionare sulle relazioni temporali.

### Il problema dell'allineamento

Il 12% delle coppie immagine-testo in un dataset crawlato contiene descrizioni non del tutto ancorate all'immagine. Un VLM addestrato su questi dati impara in silenzio ad allucinare: inventa oggetti, legge male i numeri, inventa relazioni. In produzione è la modalità di fallimento dominante.

Skywork.ai ha introdotto il **Cross-Modal Error Rate (CMER)** per monitorarla:

```
CMER = fraction of outputs where the text confidence is high but the image-text similarity (via a CLIP-family checker) is low
```

Un CMER alto significa che il modello dice con sicurezza cose non ancorate all'immagine. Monitorare il CMER e trattarlo come KPI di produzione ha ridotto il tasso di allucinazioni di circa il 35% nel loro deploy. Il trucco non è "correggere il modello" ma "instradare gli output con CMER alto alla revisione umana."

### Fine-tuning con LoRA / QLoRA

Il fine-tuning completo di un VLM da 70B è fuori portata per la maggior parte dei team. LoRA (rank 16-64) sui layer di attenzione + projector, o QLoRA con pesi base a 4 bit, entra su una singola A100 / H100. Costo: 5.000-50.000 esempi, 100-5.000 $ di calcolo, 2-10 ore di addestramento.

### Il ragionamento spaziale è ancora debole

I VLM attuali ottengono il 50-60% sui benchmark di ragionamento spaziale (sopra-sotto, sinistra-destra, conteggio, distanza). Se il tuo caso d'uso dipende da "quale oggetto sta sopra quale", valida con cura: le prestazioni dei VLM generici sono sotto quelle umane. Alternative migliori dei VLM per compiti puramente spaziali: uno stimatore specializzato di keypoint / posa, un modello di profondità, o un modello di rilevamento con geometria dei box post-elaborata.

```figure
v4-vlm-projector
```

## Costruiscilo

### Passo 1: il projector

La parte che addestrerai più spesso. MLP a 2-4 layer con GELU.

```python
import torch
import torch.nn as nn


class Projector(nn.Module):
    def __init__(self, vit_dim=768, llm_dim=4096, hidden=4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vit_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, llm_dim),
        )

    def forward(self, x):
        return self.net(x)
```

L'input è un tensore di token `(N_patches, d_vit)`. L'output è `(N_patches, d_llm)`. L'LLM tratta ogni riga di output come un token qualsiasi.

### Passo 2: assembla ViT-MLP-LLM end-to-end

Scheletro del forward pass per un VLM minimale. Il codice reale usa `transformers`; questo è lo schema concettuale.

```python
class MinimalVLM(nn.Module):
    def __init__(self, vit, projector, llm, image_token_id):
        super().__init__()
        self.vit = vit
        self.projector = projector
        self.llm = llm
        self.image_token_id = image_token_id  # placeholder token in text prompt

    def forward(self, image, input_ids, attention_mask):
        # 1. vision features
        vision_tokens = self.vit(image)                     # (B, N_patches, d_vit)
        vision_embeds = self.projector(vision_tokens)       # (B, N_patches, d_llm)

        # 2. text embeddings
        text_embeds = self.llm.get_input_embeddings()(input_ids)  # (B, M, d_llm)

        # 3. replace image placeholder tokens with vision embeds
        merged = self._merge(text_embeds, vision_embeds, input_ids)

        # 4. run LLM
        return self.llm(inputs_embeds=merged, attention_mask=attention_mask)

    def _merge(self, text_embeds, vision_embeds, input_ids):
        out = text_embeds.clone()
        expected = vision_embeds.size(1)
        for b in range(input_ids.size(0)):
            positions = (input_ids[b] == self.image_token_id).nonzero(as_tuple=True)[0]
            if len(positions) != expected:
                raise ValueError(
                    f"batch item {b} has {len(positions)} image tokens but vision_embeds has {expected} patches."
                    " Every sample in the batch must be pre-padded to the same number of image placeholder tokens.")
            out[b, positions] = vision_embeds[b]
        return out
```

Il token segnaposto `<image>` nel testo viene sostituito con veri embedding di immagine: lo stesso pattern che usano LLaVA, Qwen-VL e InternVL.

### Passo 3: calcolo del CMER

Un controllo leggero a runtime.

```python
import torch.nn.functional as F


def cross_modal_error_rate(image_emb, text_emb, text_confidence, sim_threshold=0.25, conf_threshold=0.8):
    """
    image_emb, text_emb: embeddings of image and generated text (normalised internally)
    text_confidence:     mean per-token probability in [0, 1]
    Returns:             fraction of high-confidence outputs with low image-text alignment
    """
    image_emb = F.normalize(image_emb, dim=-1)
    text_emb = F.normalize(text_emb, dim=-1)
    sim = (image_emb * text_emb).sum(dim=-1)        # cosine similarity
    high_conf_low_sim = (text_confidence > conf_threshold) & (sim < sim_threshold)
    return high_conf_low_sim.float().mean().item()
```

Tratta il CMER come un KPI di produzione. Monitoralo per endpoint, per tipo di prompt, per cliente. Un CMER in aumento indica che il modello sta iniziando ad allucinare su qualche distribuzione di input.

### Passo 4: classificatore VLM giocattolo (eseguibile)

Dimostra che il projector si addestra. Entrano finte "feature del ViT"; un piccolo token in stile LLM predice una classe.

```python
class ToyVLM(nn.Module):
    def __init__(self, vit_dim=32, llm_dim=64, num_classes=5):
        super().__init__()
        self.projector = Projector(vit_dim, llm_dim, hidden=64)
        self.head = nn.Linear(llm_dim, num_classes)

    def forward(self, vision_tokens):
        projected = self.projector(vision_tokens)
        pooled = projected.mean(dim=1)
        return self.head(pooled)
```

Lo si può addestrare su coppie sintetiche (feature, classe) in meno di 200 passi: abbastanza per mostrare che il pattern del projector funziona.

## Usalo

Tre modi in cui i team di produzione usano i VLM nel 2026:

- **API ospitata** — OpenAI Vision, Anthropic Claude Vision, Google Gemini Vision. Zero infrastruttura, rischio di dipendenza dal fornitore.
- **Self-host open source** — Qwen3-VL o InternVL3.5 tramite `transformers` e `vllm`. Controllo totale, più sforzo iniziale.
- **Fine-tuning sul dominio** — carica Qwen2.5-VL-7B o LLaVA-1.6-7B, LoRA su 5k-50k esempi personalizzati, servi con `vllm` o `TGI`.

```python
from transformers import AutoProcessor, AutoModelForVision2Seq
import torch
from PIL import Image

model_id = "Qwen/Qwen3-VL-8B-Instruct"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForVision2Seq.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": Image.open("plot.png")},
        {"type": "text", "text": "What does this chart show?"},
    ],
}]
inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
generated = model.generate(**inputs, max_new_tokens=256)
answer = processor.decode(generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
```

`apply_chat_template` nasconde la tokenizzazione del segnaposto `<image>`; il modello gestisce internamente la fusione.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-vlm-selector.md` — sceglie Qwen3-VL / InternVL3.5 / LLaVA-Next / API dati accuratezza, latenza, lunghezza del contesto e budget.
- `outputs/skill-cmer-monitor.md` — emette il codice per strumentare un endpoint VLM di produzione con il cross-modal error rate, dashboard per endpoint e soglie di allerta.

## Esercizi

1. **(Facile)** Fai passare tre prompt ("che cos'è questo?", "conta gli oggetti", "descrivi la scena") in un VLM aperto qualsiasi su cinque immagini. Valuta a mano ogni risposta come corretta / parzialmente corretta / allucinata. Calcola un primo tasso simile al CMER.
2. **(Media)** Fai il fine-tuning di Qwen2.5-VL-3B o LLaVA-1.6-7B con LoRA (rank 16) su 500 immagini di un dominio target con didascalie. Confronta l'accuratezza in stile MMBench zero-shot e dopo il fine-tuning.
3. **(Difficile)** Sostituisci l'image encoder del VLM con DINOv3 invece del suo SigLIP/CLIP predefinito. Riaddestra solo il projector (LLM congelato + DINOv3 congelato). Misura se i task di predizione densa (conteggio, ragionamento spaziale) migliorano.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| ViT-MLP-LLM | "Il pattern dei VLM" | Vision encoder + projector + modello linguistico; ogni VLM del 2026 |
| Projector | "Il ponte" | MLP a 2-4 layer (o Q-former) che mappa i token di visione nello spazio di embedding dell'LLM |
| DeepStack | "Il trucco delle feature di Qwen3-VL" | Feature ViT multilivello impilate invece del solo ultimo layer |
| Image token | "Segnaposto <image>" | Token speciale nel flusso di testo sostituito dagli embedding di visione proiettati |
| CMER | "KPI delle allucinazioni" | Cross-Modal Error Rate; alto quando la confidenza del testo è alta ma la similarità immagine-testo è bassa |
| Agent visivo | "VLM che clicca" | VLM che opera su GUI (OSWorld, mobile, web) con chiamate a strumenti |
| Q-former | "Ponte a numero fisso di token" | Projector in stile BLIP-2 che produce un numero fisso di token di query visivi |
| Allineamento / pre-addestramento / instruction tuning | "Tre fasi" | Pipeline di addestramento standard dei VLM |

## Letture consigliate

- [Qwen3-VL Technical Report (arXiv 2511.21631)](https://arxiv.org/abs/2511.21631)
- [InternVL3.5 Advancing Open-Source Multimodal Models (arXiv 2508.18265)](https://arxiv.org/html/2508.18265v1)
- [LLaVA-Next series](https://llava-vl.github.io/blog/2024-05-10-llava-next-stronger-llms/)
- [BentoML: Best Open-Source VLMs 2026](https://www.bentoml.com/blog/multimodal-ai-a-guide-to-open-source-vision-language-models)
- [MMMU: Multi-discipline Multimodal Understanding benchmark](https://mmmu-benchmark.github.io/)
- [VLMs in manufacturing (Robotics Tomorrow, March 2026)](https://www.roboticstomorrow.com/story/2026/03/when-machines-learn-to-see-like-experts-the-rise-of-vision-language-models-in-manufacturing/26335/)
