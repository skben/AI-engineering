# Costruire una pipeline di visione completa — Progetto finale

> Un sistema di visione in produzione è una catena di modelli e regole cucita insieme da contratti sui dati. I pezzi sono già in questa fase; il progetto finale li collega da un capo all'altro.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 4 Lessons 01-15
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Progettare una pipeline di visione di produzione che rileva oggetti, li classifica ed emette JSON strutturato, con ogni percorso di errore gestito
- Collegare un detector (Mask R-CNN o YOLO), un classificatore (ConvNeXt-Tiny) e un contratto sui dati (Pydantic) in un unico servizio
- Fare il benchmark della pipeline end-to-end e individuare il primo collo di bottiglia (di solito il preprocessing, poi il detector)
- Mettere in produzione un servizio FastAPI minimale che accetta l'upload di un'immagine, esegue la pipeline e restituisce rilevamenti con classificazioni

## Il problema

I singoli modelli di visione sono utili; i prodotti di visione sono catene di modelli. Un audit di scaffale nel retail è un detector più un classificatore di prodotti più una pipeline di OCR dei prezzi. La guida autonoma è un detector 2D più un detector 3D più un segmentatore più un tracker più un planner. Un pre-screening medico è un segmentatore più un classificatore di regioni più un'interfaccia per il clinico.

Collegare queste catene è la parte che separa un prototipo ML da un prodotto. Ogni interfaccia tra modelli è un nuovo posto dove possono nascondersi bug. Ogni trasformazione di coordinate, ogni normalizzazione, ogni ridimensionamento di maschera è un candidato a fallire in silenzio. Una pipeline è forte quanto la sua interfaccia più debole.

Questo progetto finale imposta la pipeline minima funzionante: rilevamento + classificazione + output strutturato + un livello di serving. Tutto il resto della Phase 4 si innesta su questo scheletro: sostituisci Mask R-CNN con YOLOv8, aggiungi una head di OCR, aggiungi un ramo di segmentazione, aggiungi un tracker. L'architettura è stabile; i pezzi sono intercambiabili.

## Il concetto

### La pipeline

```mermaid
flowchart LR
    REQ["HTTP request<br/>+ image bytes"] --> LOAD["Decode<br/>+ preprocess"]
    LOAD --> DET["Detector<br/>(YOLO / Mask R-CNN)"]
    DET --> CROP["Crop + resize<br/>each detection"]
    CROP --> CLS["Classifier<br/>(ConvNeXt-Tiny)"]
    CLS --> AGG["Aggregate<br/>detections + classes"]
    AGG --> SCHEMA["Pydantic<br/>validation"]
    SCHEMA --> RESP["JSON response"]

    REQ -.->|error| RESP

    style DET fill:#fef3c7,stroke:#d97706
    style CLS fill:#dbeafe,stroke:#2563eb
    style SCHEMA fill:#dcfce7,stroke:#16a34a
```

Sette fasi. Le due fasi con i modelli sono costose; le altre cinque sono dove vivono i bug.

### Contratti sui dati con Pydantic

Ogni confine tra modelli diventa un oggetto tipizzato. Questo trasforma i fallimenti silenziosi in fallimenti rumorosi.

```
Detection(
    box: tuple[float, float, float, float],   # (x1, y1, x2, y2), absolute pixels
    score: float,                              # [0, 1]
    class_id: int,                             # from detector's label map
    mask_rle: Optional[str],                   # RLE string if present
)

PipelineResult(
    image_id: str,
    detections: list[Detection],
    classifications: list[Classification],
    inference_ms: float,
)
```

Quando un detector restituisce box in `(cx, cy, w, h)` invece di `(x1, y1, x2, y2)`, la validazione di Pydantic fallisce al confine e te ne accorgi subito, invece di fare debug su un crop a valle che restituisce in silenzio regioni vuote.

### Dove va la latenza

Tre verità valgono in quasi ogni pipeline di visione:

1. **Il preprocessing è spesso il singolo blocco più grande.** Decodificare JPEG, convertire spazi colore, ridimensionare: sono operazioni legate alla CPU e facili da dimenticare.
2. **Il detector domina il tempo GPU.** Il 70-90% del tempo GPU sta nel forward pass di rilevamento.
3. **Il postprocessing (NMS, codifica/decodifica RLE) è economico su GPU, costoso su CPU.** Fai sempre il profiling sul target reale.

Conoscere la distribuzione è ciò che trasforma l'ottimizzazione in una lista di priorità.

### Modalità di fallimento

- **Nessun rilevamento** — restituisci una lista vuota, non andare in crash. Fai il log.
- **Box fuori dai limiti** — fai il clamp alla dimensione dell'immagine prima di ritagliare.
- **Crop minuscoli** — salta la classificazione per box più piccoli dell'input minimo del classificatore.
- **Upload corrotto** — risposta 400 con un codice di errore specifico, non 500.
- **Caricamento del modello fallito** — fallisci all'avvio del servizio, non alla prima richiesta.

Una pipeline di produzione gestisce ciascuno di questi casi senza scrivere `try/except` generici che nascondono il fallimento. Ogni fallimento ha un codice con nome e una risposta.

### Batching

Un servizio di produzione serve più client. Raggruppare in batch rilevamenti e classificazioni tra richieste moltiplica il throughput. Il compromesso: latenza extra per aspettare che il batch si riempia. Configurazione tipica: raccogli richieste per un massimo di 20ms, raggruppale, elaborale, distribuisci le risposte. `torchserve` e `triton` lo fanno in modo nativo; i piccoli servizi con carico prevedibile si scrivono il proprio micro-batcher.

```figure
v4-vision-pipeline
```

## Costruiscilo

### Passo 1: contratti sui dati

```python
from pydantic import BaseModel, Field
from typing import List, Optional, Tuple

class Detection(BaseModel):
    box: Tuple[float, float, float, float]
    score: float = Field(ge=0, le=1)
    class_id: int = Field(ge=0)
    mask_rle: Optional[str] = None


class Classification(BaseModel):
    detection_index: int
    class_id: int
    class_name: str
    score: float = Field(ge=0, le=1)


class PipelineResult(BaseModel):
    image_id: str
    detections: List[Detection]
    classifications: List[Classification]
    inference_ms: float
```

Cinque secondi di codice fanno risparmiare un'ora di debug su qualsiasi pipeline seria.

### Passo 2: una classe Pipeline minimale

```python
import time
import numpy as np
import torch
from PIL import Image

class VisionPipeline:
    def __init__(self, detector, classifier, class_names,
                 device="cpu", min_crop=32):
        self.detector = detector.to(device).eval()
        self.classifier = classifier.to(device).eval()
        self.class_names = class_names
        self.device = device
        self.min_crop = min_crop

    def preprocess(self, image):
        """
        image: PIL.Image or np.ndarray (H, W, 3) uint8
        returns: CHW float tensor on device
        """
        if isinstance(image, Image.Image):
            image = np.asarray(image.convert("RGB"))
        tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return tensor.to(self.device)

    @torch.no_grad()
    def detect(self, image_tensor):
        return self.detector([image_tensor])[0]

    @torch.no_grad()
    def classify(self, crops):
        if len(crops) == 0:
            return []
        batch = torch.stack(crops).to(self.device)
        logits = self.classifier(batch)
        probs = logits.softmax(-1)
        scores, cls = probs.max(-1)
        return list(zip(cls.tolist(), scores.tolist()))

    def run(self, image, image_id="anonymous"):
        t0 = time.perf_counter()
        tensor = self.preprocess(image)
        det = self.detect(tensor)

        crops = []
        detections = []
        valid_indices = []
        for i, (box, score, cls) in enumerate(zip(det["boxes"], det["scores"], det["labels"])):
            x1, y1, x2, y2 = [max(0, int(b)) for b in box.tolist()]
            x2 = min(x2, tensor.shape[-1])
            y2 = min(y2, tensor.shape[-2])
            detections.append(Detection(
                box=(x1, y1, x2, y2),
                score=float(score),
                class_id=int(cls),
            ))
            if (x2 - x1) < self.min_crop or (y2 - y1) < self.min_crop:
                continue
            crop = tensor[:, y1:y2, x1:x2]
            crop = torch.nn.functional.interpolate(
                crop.unsqueeze(0),
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
            )[0]
            crops.append(crop)
            valid_indices.append(i)

        class_preds = self.classify(crops)

        classifications = []
        for valid_idx, (cls_id, cls_score) in zip(valid_indices, class_preds):
            classifications.append(Classification(
                detection_index=valid_idx,
                class_id=int(cls_id),
                class_name=self.class_names[cls_id],
                score=float(cls_score),
            ))

        return PipelineResult(
            image_id=image_id,
            detections=detections,
            classifications=classifications,
            inference_ms=(time.perf_counter() - t0) * 1000,
        )
```

Ogni interfaccia è tipizzata. Ogni percorso di errore ha una decisione di gestione specifica.

### Passo 3: collega un detector e un classificatore

```python
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.models import convnext_tiny

# Use ImageNet-pretrained weights for a realistic pipeline without training
detector = maskrcnn_resnet50_fpn_v2(weights="DEFAULT")
classifier = convnext_tiny(weights="DEFAULT")
class_names = [f"imagenet_class_{i}" for i in range(1000)]

pipe = VisionPipeline(detector, classifier, class_names)

# Smoke test with a synthetic image
test_image = (np.random.rand(400, 600, 3) * 255).astype(np.uint8)
result = pipe.run(test_image, image_id="demo")
print(result.model_dump_json(indent=2)[:500])
```

### Passo 4: servizio FastAPI

```python
from fastapi import FastAPI, UploadFile, HTTPException
from io import BytesIO

app = FastAPI()
pipe = None  # initialised on startup

@app.on_event("startup")
def load():
    global pipe
    detector = maskrcnn_resnet50_fpn_v2(weights="DEFAULT").eval()
    classifier = convnext_tiny(weights="DEFAULT").eval()
    pipe = VisionPipeline(detector, classifier, class_names=[f"c{i}" for i in range(1000)])

@app.post("/detect")
async def detect_endpoint(file: UploadFile):
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=400, detail="unsupported image type")
    data = await file.read()
    try:
        img = Image.open(BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="cannot decode image")
    result = pipe.run(img, image_id=file.filename or "upload")
    return result.model_dump()
```

Avvialo con `uvicorn main:app --host 0.0.0.0 --port 8000`. Testalo con `curl -F 'file=@dog.jpg' http://localhost:8000/detect`.

### Passo 5: benchmark della pipeline

```python
import time

def benchmark(pipe, num_runs=20, image_size=(400, 600)):
    img = (np.random.rand(*image_size, 3) * 255).astype(np.uint8)
    pipe.run(img)  # warm up

    stages = {"preprocess": [], "detect": [], "classify": [], "total": []}
    for _ in range(num_runs):
        t0 = time.perf_counter()
        tensor = pipe.preprocess(img)
        t1 = time.perf_counter()
        det = pipe.detect(tensor)
        t2 = time.perf_counter()
        crops = []
        for box in det["boxes"]:
            x1, y1, x2, y2 = [max(0, int(b)) for b in box.tolist()]
            x2 = min(x2, tensor.shape[-1])
            y2 = min(y2, tensor.shape[-2])
            if (x2 - x1) >= pipe.min_crop and (y2 - y1) >= pipe.min_crop:
                crop = tensor[:, y1:y2, x1:x2]
                crop = torch.nn.functional.interpolate(
                    crop.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False
                )[0]
                crops.append(crop)
        pipe.classify(crops)
        t3 = time.perf_counter()
        stages["preprocess"].append((t1 - t0) * 1000)
        stages["detect"].append((t2 - t1) * 1000)
        stages["classify"].append((t3 - t2) * 1000)
        stages["total"].append((t3 - t0) * 1000)

    for stage, times in stages.items():
        times.sort()
        print(f"{stage:12s}  p50={times[len(times)//2]:7.1f} ms  p95={times[int(len(times)*0.95)]:7.1f} ms")
```

Output tipico su CPU: preprocess ~3 ms, detect 300-500 ms, classify 20-40 ms, totale 350-550 ms. Su GPU, detect richiede 20-40 ms e preprocess + classify iniziano a pesare di più in termini relativi.

## Usalo

I template di produzione convergono sulla stessa struttura, più:

- **Versionamento dei modelli** — registra sempre nella risposta il nome del modello e l'hash dei pesi.
- **Trace ID per richiesta** — fai il log dei tempi di ogni fase per ogni richiesta, così puoi correlare le risposte lente con le fasi.
- **Percorso di fallback** — se il classificatore va in timeout, restituisci i rilevamenti senza classificazioni invece di far fallire l'intera richiesta.
- **Filtri di sicurezza** — i filtri NSFW / PII girano dopo la classificazione, prima che la risposta lasci il servizio.
- **Endpoint batch** — un `/detect_batch` che accetta una lista di URL di immagini per l'elaborazione in blocco.

Per il serving in produzione, `torchserve`, `Triton Inference Server` e `BentoML` gestiscono batching, versionamento, metriche e health check già pronti. Usare `FastAPI` direttamente va bene per prototipi e prodotti su piccola scala.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-vision-service-shape-reviewer.md` — un prompt che rivede il codice di un servizio di visione alla ricerca di violazioni del contratto o della forma della risposta e indica il primo bug bloccante.
- `outputs/skill-pipeline-budget-planner.md` — una skill che, dati latenza e throughput target, assegna un budget di tempo a ogni fase della pipeline e segnala quale fase mancherà per prima il proprio budget.

## Esercizi

1. **(Facile)** Esegui la pipeline su 10 immagini di un qualsiasi dataset aperto. Riporta il tempo medio per fase e la distribuzione del numero di rilevamenti per immagine.
2. **(Media)** Aggiungi a `Detection` un campo per l'output della maschera e codificalo come RLE. Verifica che il JSON resti sotto 1MB anche per un'immagine con 10 oggetti.
3. **(Difficile)** Aggiungi un micro-batcher davanti al classificatore: raccogli i crop per un massimo di 10 ms, classificali tutti in una sola chiamata GPU, restituisci i risultati per richiesta. Misura il guadagno di throughput a 5 richieste concorrenti al secondo e la latenza aggiunta.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Pipeline | "Il sistema" | Una catena ordinata di passi di preprocessing, inferenza e postprocessing, con un'interfaccia tipizzata tra ogni coppia |
| Contratto sui dati | "Lo schema" | Definizioni Pydantic / dataclass a cui si conformano input e output di ogni fase; intercetta i bug di integrazione al confine |
| Preprocessing | "Prima del modello" | Decodifica, conversione del colore, ridimensionamento, normalizzazione; di solito il maggior consumo di tempo CPU |
| Postprocessing | "Dopo il modello" | NMS, ridimensionamento delle maschere, soglia, codifica RLE; economico su GPU, costoso su CPU |
| Microbatcher | "Raccogli e poi forward" | Aggregatore che attende una finestra fissa per più richieste ed esegue un unico forward pass in batch |
| Trace ID | "Id della richiesta" | Identificatore per richiesta registrato a ogni fase, così le richieste lente si tracciano end-to-end |
| Codice di errore | "Errore con nome" | Codice specifico per ogni classe di fallimento invece di un generico 500; abilita la logica di retry del client |
| Health check | "Readiness probe" | Endpoint economico che indica se il servizio è in grado di rispondere; i load balancer ci fanno affidamento |

## Letture consigliate

- [Full Stack Deep Learning — Deploying Models](https://fullstackdeeplearning.com/course/2022/lecture-5-deployment/) — la panoramica di riferimento sul deploy di ML in produzione
- [BentoML docs](https://docs.bentoml.com) — framework di serving con batching, versionamento e metriche
- [torchserve docs](https://pytorch.org/serve/) — la libreria di serving ufficiale di PyTorch
- [NVIDIA Triton Inference Server](https://developer.nvidia.com/triton-inference-server) — serving ad alto throughput con batching e supporto multi-modello
