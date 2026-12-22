# SAM 3 e segmentazione a vocabolario aperto

> Dai a un modello un prompt di testo e un'immagine e ottieni le maschere di ogni oggetto corrispondente. SAM 3 l'ha ridotto a un singolo forward pass.

**Type:** Use + Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 07 (U-Net), Phase 4 Lesson 08 (Mask R-CNN), Phase 4 Lesson 18 (CLIP)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Distinguere SAM (solo prompt visivi), Grounded SAM / SAM 2 (detector + SAM) e SAM 3 (prompt di testo nativi tramite Promptable Concept Segmentation)
- Spiegare l'architettura di SAM 3: backbone condiviso + detector di immagini + tracker video basato su memoria + presence head + design con detector e tracker disaccoppiati
- Usare l'integrazione SAM 3 di Hugging Face `transformers` per rilevamento, segmentazione e tracking video guidati da testo
- Scegliere tra SAM 3, Grounded SAM 2, YOLO-World e SAM-MI in base a latenza, complessità del concetto e target di deploy

## Il problema

Il SAM del 2023 era un modello solo a prompt visivi: clicchi un punto o disegni un box e restituisce una maschera. Per "dammi tutte le arance in questa foto" serviva un detector (Grounding DINO) che producesse i box, poi SAM per segmentare ciascuno. Grounded SAM ha trasformato questo in una pipeline, ma era una cascata di due modelli congelati con un inevitabile accumulo di errori.

SAM 3 (Meta, nov 2025, ICLR 2026) ha collassato la cascata. Accetta come prompt una breve frase nominale o un esemplare di immagine e restituisce tutte le maschere corrispondenti e gli ID di istanza in un solo forward pass. Questa è la **Promptable Concept Segmentation (PCS)**. Combinata con l'aggiornamento Object Multiplex di marzo 2026 (SAM 3.1), traccia in modo efficiente nel video più istanze dello stesso concetto.

Questa lezione parla del cambiamento strutturale che ciò rappresenta. Segmentazione 2D, rilevamento e grounding testo-immagine si sono fusi in un solo modello. La domanda di produzione non è più "quale pipeline concateno" ma "quale modello promptable gestisce il mio caso d'uso end-to-end".

## Il concetto

### Le tre generazioni

```mermaid
flowchart LR
    subgraph SAM1["SAM (2023)"]
        A1["Image + point/box prompt"] --> A2["ViT encoder"] --> A3["Mask decoder"]
        A3 --> A4["Mask for that prompt"]
    end
    subgraph GSAM2["Grounded SAM 2 (2024)"]
        B1["Text"] --> B2["Grounding DINO"] --> B3["Boxes"] --> B4["SAM 2"] --> B5["Masks + tracking"]
        B6["Image"] --> B2
        B6 --> B4
    end
    subgraph SAM3["SAM 3 (2025)"]
        C1["Text OR image exemplar"] --> C2["Shared backbone"]
        C3["Image"] --> C2
        C2 --> C4["Image detector + memory tracker<br/>+ presence head"]
        C4 --> C5["All matching masks<br/>+ instance IDs"]
    end

    style SAM1 fill:#e5e7eb,stroke:#6b7280
    style GSAM2 fill:#fef3c7,stroke:#d97706
    style SAM3 fill:#dcfce7,stroke:#16a34a
```

### Promptable Concept Segmentation

Un "prompt di concetto" è una breve frase nominale (`"yellow school bus"`, `"striped red umbrella"`, `"hand holding a mug"`) oppure un esemplare di immagine. Il modello restituisce le maschere di segmentazione per ogni istanza nell'immagine che corrisponde al concetto, più un ID di istanza univoco per ogni corrispondenza.

Questo differisce dal SAM classico a prompt visivo in tre modi:

1. Non serve un prompt per istanza: un solo prompt di testo restituisce tutte le corrispondenze.
2. Vocabolario aperto: il concetto può essere qualsiasi cosa descrivibile in linguaggio naturale.
3. Restituisce più istanze insieme invece di una maschera per prompt.

### Componenti architetturali chiave

- **Backbone condiviso** — un singolo ViT elabora l'immagine. Sia la head del detector sia il tracker basato su memoria leggono da esso.
- **Presence head** — predice se il concetto è presente nell'immagine. Separa "è qui?" da "dov'è?". Riduce i falsi positivi sui concetti assenti.
- **Detector e tracker disaccoppiati** — il rilevamento a livello di immagine e il tracking a livello di video hanno head separate, così non interferiscono.
- **Memory bank** — memorizza le feature per istanza lungo i frame per il tracking video (lo stesso meccanismo usato da SAM 2).

### Addestramento su larga scala

SAM 3 è stato addestrato su **4 milioni di concetti unici** generati da un data engine che annota e corregge in modo iterativo con IA + revisione umana. Il nuovo **benchmark SA-CO** contiene 270K concetti unici, 50x più grande dei benchmark precedenti. SAM 3 raggiunge il 75-80% delle prestazioni umane su SA-CO e raddoppia i sistemi esistenti nella PCS su immagini + video.

### SAM 3.1 Object Multiplex

Aggiornamento di marzo 2026: **Object Multiplex** introduce un meccanismo di memoria condivisa per il tracking congiunto di molte istanze dello stesso concetto in una volta. Prima, tracciare N istanze significava N memory bank separati. Multiplex li collassa in una sola memoria condivisa con query per istanza. Risultato: tracking multi-oggetto sostanzialmente più veloce senza sacrificare l'accuratezza.

### Dove Grounded SAM conta ancora nel 2026

- Quando ti serve sostituire uno specifico detector a vocabolario aperto (DINO-X, Florence-2).
- Quando la licenza di SAM 3 (con accesso controllato su HF) è un blocco.
- Quando ti serve più controllo sulla soglia del detector di quanto SAM 3 esponga.
- Per lavoro di ricerca / ablation sul componente detector.

Le pipeline modulari hanno ancora un posto. Per la maggior parte del lavoro in produzione, SAM 3 è la risposta più semplice.

### YOLO-World vs SAM 3

- **YOLO-World** — solo detector a vocabolario aperto (nessuna maschera). Real-time. Il migliore quando servono box ad alti fps.
- **SAM 3** — segmentazione completa + tracking. Più lento ma con output più ricco.

Divisione in produzione: YOLO-World per le pipeline veloci di solo rilevamento (navigazione robotica, dashboard rapide), SAM 3 per tutto ciò che richiede maschere o tracking.

### Efficienza di SAM-MI

SAM-MI (2025-2026) affronta il collo di bottiglia del decoder di SAM. Idee chiave:

- **Prompt a punti sparsi** — usa pochi punti ben scelti invece di prompt densi; riduce del 96% le chiamate al decoder.
- **Aggregazione superficiale delle maschere** — fonde predizioni grezze di maschera in una maschera più nitida.
- **Iniezione disaccoppiata di maschere** — il decoder riceve feature di maschera precalcolate invece di rieseguire il calcolo.

Risultato: speedup di circa 1.6× rispetto a Grounded-SAM sui benchmark a vocabolario aperto.

### Formato di output dei tre modelli

Tutti restituiscono la stessa struttura generale (box + etichette + score + maschere + ID), il che è utile: la tua pipeline a valle non deve ramificarsi in base al modello eseguito.

```figure
cv3-open-vocab
```

## Costruiscilo

### Passo 1: costruzione del prompt

Costruisci un helper che trasforma una frase dell'utente in una lista di prompt di concetto per SAM 3. È il confine in cui "ciò che l'utente ha digitato" incontra "ciò che il modello consuma".

```python
def split_concepts(sentence):
    """
    Heuristic splitter for multi-concept prompts.
    Returns list of short noun phrases.
    """
    for sep in [",", ";", "and", "or", "&"]:
        if sep in sentence:
            parts = [p.strip() for p in sentence.replace("and ", ",").split(",")]
            return [p for p in parts if p]
    return [sentence.strip()]

print(split_concepts("cats, dogs and balloons"))
```

SAM 3 accetta un concetto per forward pass; per le query multi-concetto, itera o raggruppa in batch.

### Passo 2: helper di post-processing

Trasforma gli output grezzi di SAM 3 in una lista pulita di rilevamenti che rispetta il contratto della pipeline della Phase 4 Lesson 16.

```python
from dataclasses import dataclass
from typing import List

@dataclass
class ConceptDetection:
    concept: str
    instance_id: int
    box: tuple          # (x1, y1, x2, y2)
    score: float
    mask_rle: str       # run-length encoded


def rle_encode(binary_mask):
    flat = binary_mask.flatten().astype("uint8")
    runs = []
    prev, count = flat[0], 0
    for v in flat:
        if v == prev:
            count += 1
        else:
            runs.append((int(prev), count))
            prev, count = v, 1
    runs.append((int(prev), count))
    return ";".join(f"{v}x{c}" for v, c in runs)
```

L'RLE mantiene piccoli i payload delle risposte anche con molte maschere ad alta risoluzione. Lo stesso formato funziona con SAM 2, SAM 3 e Grounded SAM 2.

### Passo 3: un'interfaccia unificata di segmentazione a vocabolario aperto

Avvolgi qualunque backend tu abbia (SAM 3, Grounded SAM 2, YOLO-World + SAM 2) dietro un unico metodo. Il codice a valle non cambia quando cambia il backend.

```python
from abc import ABC, abstractmethod
import numpy as np

class OpenVocabSeg(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray, concept: str) -> List[ConceptDetection]:
        ...


class StubOpenVocabSeg(OpenVocabSeg):
    """
    Deterministic stub used for pipeline testing when real models are not loaded.
    """
    def detect(self, image, concept):
        h, w = image.shape[:2]
        return [
            ConceptDetection(
                concept=concept,
                instance_id=0,
                box=(w * 0.2, h * 0.3, w * 0.5, h * 0.8),
                score=0.89,
                mask_rle="0x100;1x50;0x200",
            ),
            ConceptDetection(
                concept=concept,
                instance_id=1,
                box=(w * 0.55, h * 0.25, w * 0.85, h * 0.75),
                score=0.74,
                mask_rle="0x80;1x40;0x220",
            ),
        ]
```

La vera sottoclasse `SAM3OpenVocabSeg` avvolgerebbe `transformers.Sam3Model` e `Sam3Processor`.

### Passo 4: uso di SAM 3 con Hugging Face (riferimento)

Per il modello reale, l'integrazione `transformers`:

```python
from transformers import Sam3Processor, Sam3Model
import torch

processor = Sam3Processor.from_pretrained("facebook/sam3")
model = Sam3Model.from_pretrained("facebook/sam3").eval()

inputs = processor(images=pil_image, return_tensors="pt")
inputs = processor.set_text_prompt(inputs, "yellow school bus")

with torch.no_grad():
    outputs = model(**inputs)

masks = processor.post_process_masks(
    outputs.masks, inputs.original_sizes, inputs.reshaped_input_sizes
)
boxes = outputs.boxes
scores = outputs.scores
```

Un prompt, tutte le corrispondenze restituite in una sola chiamata.

### Passo 5: misura ciò che Grounded SAM 2 ti dava gratis

Un benchmark onesto: che cosa succede quando sostituisci Grounded SAM 2 con SAM 3 in una pipeline reale?

- Latenza: SAM 3 risparmia un forward pass (nessun detector separato) ma il modello stesso è più pesante; di solito il risultato netto è neutro o un leggero speedup.
- Accuratezza: SAM 3 è sostanzialmente migliore sui concetti rari o composizionali ("striped red umbrella"). Simile sui concetti comuni di una sola parola.
- Flessibilità: Grounded SAM 2 permette di sostituire i detector (DINO-X, Florence-2, Grounding DINO 1.5); SAM 3 è monolitico.

Conclusione: SAM 3 è il default per la segmentazione a vocabolario aperto nel 2026. Grounded SAM 2 è ancora la risposta giusta quando ti serve flessibilità sul detector o condizioni di licenza diverse.

## Usalo

Pattern di deploy in produzione:

- **Annotazione in tempo reale** — SAM 3 + la funzione di CVAT che usa l'etichetta come prompt di testo. Gli annotatori selezionano il nome di un'etichetta; SAM 3 pre-etichetta ogni istanza corrispondente. Rivedi e correggi.
- **Analisi video** — SAM 3.1 Object Multiplex per il tracking multi-oggetto; passa i frame al tracker basato su memoria.
- **Robotica** — SAM 3 per la manipolazione a vocabolario aperto ("prendi la tazza rossa"); gira come primitiva di pianificazione.
- **Imaging medicale** — SAM 3 con fine-tuning su concetti medici; richiede una richiesta di accesso su HF.

Ultralytics avvolge SAM 3 nel suo pacchetto Python:

```python
from ultralytics import SAM

model = SAM("sam3.pt")
results = model(image_path, prompts="yellow school bus")
```

Stessa interfaccia di YOLO e SAM 2.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-open-vocab-stack-picker.md` — un prompt che sceglie SAM 3 / Grounded SAM 2 / YOLO-World / SAM-MI in base a latenza, complessità del concetto e licenza.
- `outputs/skill-concept-prompt-designer.md` — una skill che trasforma le frasi dell'utente in prompt di concetto SAM 3 ben formati (suddivisione, disambiguazione, fallback).

## Esercizi

1. **(Facile)** Esegui SAM 3 su 10 immagini con prompt di concetto a tua scelta. Confrontalo con SAM 2 + Grounding DINO 1.5 sulle stesse immagini. Riporta quali concetti ha mancato ciascun modello.
2. **(Media)** Costruisci un'interfaccia "clicca per includere / clicca per escludere" sopra SAM 3: un prompt di testo restituisce istanze candidate; i clic dell'utente decidono quali contano come positive. Produci in output l'insieme finale di concetti come JSON.
3. **(Difficile)** Fai il fine-tuning di SAM 3 su un insieme di concetti personalizzato (ad esempio 5 tipi di componenti elettronici) con 20 immagini etichettate ciascuno. Confrontalo con SAM 3 zero-shot sullo stesso test set; misura il miglioramento dell'IoU delle maschere.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Segmentazione a vocabolario aperto | "Segmenta con il testo" | Produrre maschere per oggetti descritti in linguaggio naturale, non per un insieme fisso di etichette |
| PCS | "Promptable Concept Segmentation" | Il task centrale di SAM 3: data una frase nominale o un esemplare di immagine, segmentare tutte le istanze corrispondenti |
| Prompt di concetto | "L'input di testo" | Breve frase nominale o esemplare di immagine; non una frase completa |
| Presence head | "C'è qui?" | Modulo di SAM 3 che decide se il concetto esiste nell'immagine prima della localizzazione |
| SA-CO | "Benchmark di SAM 3" | Benchmark di segmentazione a vocabolario aperto con 270K concetti; 50x più grande dei precedenti benchmark a vocabolario aperto |
| Object Multiplex | "Aggiornamento SAM 3.1" | Tracking multi-oggetto con memoria condivisa; tracking congiunto veloce di molte istanze |
| Grounded SAM 2 | "Pipeline modulare" | Cascata detector + SAM 2; ancora rilevante quando conta poter sostituire il detector |
| SAM-MI | "Variante efficiente di SAM" | Mask Injection per uno speedup di 1.6x rispetto a Grounded-SAM |

## Letture consigliate

- [SAM 3: Segment Anything with Concepts (arXiv 2511.16719)](https://arxiv.org/abs/2511.16719)
- [SAM 3.1 Object Multiplex (Meta AI, March 2026)](https://ai.meta.com/blog/segment-anything-model-3/)
- [SAM 3 model page on Hugging Face](https://huggingface.co/facebook/sam3)
- [Grounded SAM 2 tutorial (PyImageSearch)](https://pyimagesearch.com/2026/01/19/grounded-sam-2-from-open-set-detection-to-segmentation-and-tracking/)
- [Ultralytics SAM 3 docs](https://docs.ultralytics.com/models/sam-3/)
- [SAM3-I: Instruction-aware SAM (arXiv 2512.04585)](https://arxiv.org/abs/2512.04585)
