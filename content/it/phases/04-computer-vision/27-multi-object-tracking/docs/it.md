# Multi-Object Tracking e memoria video

> Il tracking è rilevamento più associazione. Rileva in ogni frame. Abbina le detection di questo frame alle track del frame precedente tramite ID.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 06 (YOLO Detection), Phase 4 Lesson 08 (Mask R-CNN), Phase 4 Lesson 24 (SAM 3)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Distinguere il tracking-by-detection dal tracking basato su query e nominare le famiglie di algoritmi (SORT, DeepSORT, ByteTrack, BoT-SORT, il memory tracker di SAM 2, SAM 3.1 Object Multiplex)
- Implementare da zero l'assegnazione IoU + Hungarian per il classico tracking-by-detection
- Spiegare il memory bank di SAM 2 e perché gestisce le occlusioni meglio dell'associazione basata su IoU
- Leggere le tre metriche di tracking (MOTA, IDF1, HOTA) e scegliere quella che conta per un dato caso d'uso

## Il problema

Un detector ti dice dove sono gli oggetti in un singolo frame. Un tracker ti dice quale detection nel frame `t` è lo stesso oggetto di una detection nel frame `t-1`. Senza questo non puoi contare gli oggetti che attraversano una linea, seguire una palla durante un'occlusione, né sapere che "l'auto n. 4 è nella corsia da 8 secondi."

Il tracking è essenziale per ogni prodotto che lavora sui video: analisi sportiva, sorveglianza, guida autonoma, analisi di video medicali, monitoraggio della fauna, conteggio di wordmark. I blocchi fondamentali sono condivisi: un detector per ogni frame, un modello di movimento (filtro di Kalman o qualcosa di più ricco), un passo di associazione (algoritmo ungherese su IoU / coseno / feature apprese) e un ciclo di vita della track (nascita, aggiornamento, morte).

Il 2026 ha portato due nuovi schemi: il **tracking basato sulla memoria di SAM 2** (memoria di feature al posto dell'associazione tramite modello di movimento) e **SAM 3.1 Object Multiplex** (memoria condivisa per molte istanze dello stesso concetto). Questa lezione percorre prima lo stack classico, poi l'approccio basato sulla memoria.

## Il concetto

### Tracking-by-detection

```mermaid
flowchart LR
    F1["Frame t"] --> DET["Detector"] --> D1["Detections at t"]
    PREV["Tracks up to t-1"] --> PREDICT["Motion predict<br/>(Kalman)"]
    PREDICT --> PRED["Predicted tracks at t"]
    D1 --> ASSOC["Hungarian assignment<br/>(IoU / cosine / motion)"]
    PRED --> ASSOC
    ASSOC --> UPDATE["Update matched tracks"]
    ASSOC --> NEW["Birth new tracks"]
    ASSOC --> DEAD["Age unmatched tracks; delete after N"]
    UPDATE --> NEXT["Tracks at t"]
    NEW --> NEXT
    DEAD --> NEXT

    style DET fill:#dbeafe,stroke:#2563eb
    style ASSOC fill:#fef3c7,stroke:#d97706
    style NEXT fill:#dcfce7,stroke:#16a34a
```

Ogni tracker che incontrerai nel 2026 è una variazione di questo ciclo. Le differenze:

- **SORT** (2016): filtro di Kalman + Hungarian su IoU. Semplice, veloce, senza modello di aspetto.
- **DeepSORT** (2017): SORT + una feature di aspetto per ogni track estratta da una CNN (embedding ReID). Gestisce meglio gli incroci.
- **ByteTrack** (2021): associa le detection a bassa confidenza in un secondo stadio; non servono feature di aspetto, ma è il migliore su MOT17.
- **BoT-SORT** (2022): Byte + compensazione del movimento della camera + ReID.
- **StrongSORT / OC-SORT** — discendenti di ByteTrack con movimento e aspetto migliori.

### Filtro di Kalman in un paragrafo

Un filtro di Kalman mantiene per ogni track uno stato `(x, y, w, h, dx, dy, dw, dh)` con una covarianza. A ogni frame **predice** lo stato con un modello a velocità costante, poi lo **aggiorna** con la detection abbinata. L'aggiornamento si fida di più della detection quando l'incertezza della predizione è alta. Questo dà traiettorie fluide e la capacità di proseguire una track attraverso una breve occlusione (1-5 frame).

Ogni tracker classico usa un filtro di Kalman nel passo di predizione del movimento.

### L'algoritmo ungherese

Data una matrice dei costi `M x N` (track x detection), trova l'assegnazione uno-a-uno che minimizza il costo totale. Il costo è di solito `1 - IoU(track_bbox, detection_bbox)` oppure la similarità coseno negativa delle feature di aspetto. Il tempo di esecuzione è $O((M+N)^3)$; per $M, N$ fino a circa 1000 è abbastanza veloce in Python con `scipy.optimize.linear_sum_assignment`.

### L'idea chiave di ByteTrack

I tracker standard scartano le detection a bassa confidenza (< 0.5). ByteTrack le tiene da parte come **candidate di secondo stadio**: dopo aver abbinato le track alle detection ad alta confidenza, le track non abbinate provano ad abbinarsi alle detection a bassa confidenza con una soglia IoU leggermente più permissiva. Recupera le occlusioni brevi e gli scambi di ID vicino alla folla.

### Tracking basato sulla memoria di SAM 2

SAM 2 gestisce il video mantenendo un **memory bank** di feature spazio-temporali per ogni istanza. Dato un prompt (click, box o maschera) su un frame, codifica l'istanza in memoria. Nei frame successivi la memoria viene usata in cross-attention con le feature del nuovo frame, e il decoder produce una maschera per la stessa istanza nel nuovo frame.

Niente filtro di Kalman, niente assegnazione ungherese. L'associazione è implicita nell'operazione di attenzione sulla memoria.

Pro:
- Robusto alle occlusioni ampie (la memoria porta l'identità dell'istanza attraverso molti frame).
- Open-vocabulary se combinato con i prompt testuali di SAM 3.
- Funziona senza un modello di movimento separato.

Contro:
- Più lento di ByteTrack nel tracking di molti oggetti.
- Il memory bank cresce; questo limita la finestra di contesto.

### SAM 3.1 Object Multiplex

Il tracking di SAM 2 / SAM 3 mantiene un memory bank separato per ogni istanza. Per 50 oggetti, 50 memory bank. Object Multiplex (marzo 2026) li riunisce in un'unica memoria condivisa con **query token per istanza**. Il costo cresce in modo sub-lineare rispetto al numero di istanze.

Multiplex è il nuovo default per il tracking di folle nel 2026: folle ai concerti, operai in magazzino, incroci stradali.

### Tre metriche da conoscere

- **MOTA (Multi-Object Tracking Accuracy)** — 1 - (FN + FP + scambi di ID) / GT. Pesata per tipo di errore; una metrica unica che mescola i fallimenti di rilevamento e di associazione.
- **IDF1 (ID F1)** — media armonica di precisione e recall degli ID. Si concentra su quanto bene ogni track di ground truth mantiene il proprio ID nel tempo. Meglio di MOTA per i compiti sensibili agli scambi di ID.
- **HOTA (Higher Order Tracking Accuracy)** — si scompone in accuratezza di rilevamento (DetA) e accuratezza di associazione (AssA). Standard della comunità dal 2020; la più completa.

Per la sorveglianza (chi è chi): IDF1 è quella da riportare. Per l'analisi sportiva (contare i passaggi): HOTA. Per il confronto accademico generale: HOTA.

```figure
cv3-track-assoc
```

## Costruiscilo

### Passo 1: matrice dei costi basata su IoU

```python
import numpy as np


def bbox_iou(a, b):
    """
    a, b: (N, 4) arrays of [x1, y1, x2, y2].
    Returns (N_a, N_b) IoU matrix.
    """
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    inter_x1 = np.maximum(ax1[:, None], bx1[None, :])
    inter_y1 = np.maximum(ay1[:, None], by1[None, :])
    inter_x2 = np.minimum(ax2[:, None], bx2[None, :])
    inter_y2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.clip(inter_x2 - inter_x1, 0, None) * np.clip(inter_y2 - inter_y1, 0, None)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-8, None)
```

### Passo 2: tracker minimale in stile SORT

Il Kalman a velocità costante è omesso per brevità: qui usiamo una semplice associazione IoU; in produzione il passo di predizione di Kalman è essenziale. Il pacchetto Python `sort` fornisce la versione completa.

```python
from scipy.optimize import linear_sum_assignment


class Track:
    def __init__(self, tid, bbox, frame):
        self.id = tid
        self.bbox = bbox
        self.last_frame = frame
        self.hits = 1

    def update(self, bbox, frame):
        self.bbox = bbox
        self.last_frame = frame
        self.hits += 1


class SimpleTracker:
    def __init__(self, iou_threshold=0.3, max_age=5):
        self.tracks = []
        self.next_id = 1
        self.iou_threshold = iou_threshold
        self.max_age = max_age

    def step(self, detections, frame):
        if not self.tracks:
            for d in detections:
                self.tracks.append(Track(self.next_id, d, frame))
                self.next_id += 1
            return [(t.id, t.bbox) for t in self.tracks]

        track_boxes = np.array([t.bbox for t in self.tracks])
        det_boxes = np.array(detections) if len(detections) else np.empty((0, 4))

        iou = bbox_iou(track_boxes, det_boxes) if len(det_boxes) else np.zeros((len(track_boxes), 0))
        cost = 1 - iou
        cost[iou < self.iou_threshold] = 1e6

        matched_track = set()
        matched_det = set()
        if cost.size > 0:
            row, col = linear_sum_assignment(cost)
            for r, c in zip(row, col):
                if cost[r, c] < 1.0:
                    self.tracks[r].update(det_boxes[c], frame)
                    matched_track.add(r); matched_det.add(c)

        for i, d in enumerate(det_boxes):
            if i not in matched_det:
                self.tracks.append(Track(self.next_id, d, frame))
                self.next_id += 1

        self.tracks = [t for t in self.tracks if frame - t.last_frame <= self.max_age]
        return [(t.id, t.bbox) for t in self.tracks]
```

60 righe. Prende le detection di ogni frame e restituisce gli ID delle track per frame. I sistemi reali aggiungono la predizione di Kalman, il re-match di secondo stadio di ByteTrack e le feature di aspetto.

### Passo 3: test con traiettorie sintetiche

```python
def synthetic_frames(num_frames=20, num_objects=3, H=240, W=320, seed=0):
    rng = np.random.default_rng(seed)
    starts = rng.uniform(20, 200, size=(num_objects, 2))
    velocities = rng.uniform(-5, 5, size=(num_objects, 2))
    frames = []
    for f in range(num_frames):
        dets = []
        for i in range(num_objects):
            cx, cy = starts[i] + f * velocities[i]
            dets.append([cx - 10, cy - 10, cx + 10, cy + 10])
        frames.append(dets)
    return frames


tracker = SimpleTracker()
for f, dets in enumerate(synthetic_frames()):
    tracks = tracker.step(dets, f)
```

Tre oggetti che si muovono in linea retta dovrebbero mantenere i loro ID per tutti i 20 frame.

### Passo 4: metrica degli scambi di ID

```python
def count_id_switches(tracks_per_frame, gt_per_frame):
    """
    tracks_per_frame:  list of list of (track_id, bbox)
    gt_per_frame:      list of list of (gt_id, bbox)
    Returns number of ID switches.
    """
    prev_assignment = {}
    switches = 0
    for tracks, gts in zip(tracks_per_frame, gt_per_frame):
        if not tracks or not gts:
            continue
        t_boxes = np.array([b for _, b in tracks])
        g_boxes = np.array([b for _, b in gts])
        iou = bbox_iou(g_boxes, t_boxes)
        for g_idx, (gt_id, _) in enumerate(gts):
            j = iou[g_idx].argmax()
            if iou[g_idx, j] > 0.5:
                t_id = tracks[j][0]
                if gt_id in prev_assignment and prev_assignment[gt_id] != t_id:
                    switches += 1
                prev_assignment[gt_id] = t_id
    return switches
```

È una metrica semplificata vicina a IDF1: conta quante volte un oggetto di ground truth cambia l'ID della track predetta a lui assegnata. Gli strumenti reali per MOTA / IDF1 / HOTA si trovano in `py-motmetrics` e `TrackEval`.

## Usalo

Tracker di produzione nel 2026:

- `ultralytics` — YOLOv8 + ByteTrack / BoT-SORT integrati. `results = model.track(source, tracker="bytetrack.yaml")`. Il default.
- `supervision` (Roboflow) — wrapper di ByteTrack più utilità di annotazione.
- SAM 2 / SAM 3.1 — tracking basato sulla memoria tramite `processor.track()`.
- Stack personalizzato: detector (YOLOv8 / RT-DETR) + `sort-tracker` / `OC-SORT` / `StrongSORT`.

Come scegliere:

- Pedoni / auto / scatole a 30+ fps: **ByteTrack con ultralytics**.
- Molte istanze di una classe in una folla: **SAM 3.1 Object Multiplex**.
- Occlusioni pesanti con aspetto identificabile: **DeepSORT / StrongSORT** (feature ReID).
- Sport / interazioni complesse: **BoT-SORT** o tracker appresi (MOTRv3).

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-tracker-picker.md` — sceglie tra SORT / ByteTrack / BoT-SORT / SAM 2 / SAM 3.1 in base al tipo di scena, ai pattern di occlusione e al budget di latenza.
- `outputs/skill-mot-evaluator.md` — scrive un harness di valutazione completo per MOTA / IDF1 / HOTA rispetto alle track di ground truth.

## Esercizi

1. **(Facile)** Esegui il tracker sintetico qui sopra con 3, 10 e 30 oggetti. Riporta il numero di scambi di ID in ogni caso. Individua il punto in cui la semplice associazione basata solo su IoU inizia a fallire.
2. **(Medio)** Aggiungi un passo di predizione di Kalman a velocità costante prima dell'associazione. Mostra che le occlusioni brevi (2-3 frame) non causano più scambi di ID.
3. **(Difficile)** Integra il tracker basato sulla memoria di SAM 2 (tramite `transformers`) come backend alternativo. Esegui sia SimpleTracker sia SAM 2 su una clip di 30 secondi con una folla e confronta il numero di scambi di ID, etichettando a mano gli ID di ground truth per 5 persone ben visibili.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Tracking-by-detection | "Rileva e poi associa" | Detector per frame + assegnazione ungherese su IoU / aspetto |
| Filtro di Kalman | "Predizione del movimento" | Dinamica lineare + covarianza per predizioni fluide delle track e gestione delle occlusioni |
| Algoritmo ungherese | "Assegnazione ottimale" | Risolve il problema di matching bipartito a costo minimo; `scipy.optimize.linear_sum_assignment` |
| ByteTrack | "Secondo passaggio a bassa confidenza" | Riabbina le track non abbinate alle detection a bassa confidenza per recuperare le occlusioni brevi |
| DeepSORT | "SORT + aspetto" | Aggiunge una feature ReID per l'abbinamento tra frame; migliore nel preservare gli ID |
| Memory bank | "Il trucco di SAM 2" | Feature spazio-temporali per istanza conservate tra i frame; la cross-attention sostituisce l'associazione esplicita |
| Object Multiplex | "Memoria condivisa di SAM 3.1" | Un'unica memoria condivisa con query per istanza per un tracking veloce di molti oggetti |
| HOTA | "La metrica moderna di tracking" | Si scompone in accuratezza di rilevamento e di associazione; standard della comunità |

## Letture consigliate

- [SORT (Bewley et al., 2016)](https://arxiv.org/abs/1602.00763) — il paper minimale sul tracking-by-detection
- [DeepSORT (Wojke et al., 2017)](https://arxiv.org/abs/1703.07402) — aggiunge la feature di aspetto
- [ByteTrack (Zhang et al., 2022)](https://arxiv.org/abs/2110.06864) — secondo passaggio a bassa confidenza
- [BoT-SORT (Aharon et al., 2022)](https://arxiv.org/abs/2206.14651) — compensazione del movimento della camera
- [HOTA (Luiten et al., 2020)](https://arxiv.org/abs/2009.07736) — metrica di tracking scomposta
- [SAM 2 video segmentation (Meta, 2024)](https://ai.meta.com/sam2/) — tracker basato sulla memoria
- [SAM 3.1 Object Multiplex (Meta, March 2026)](https://ai.meta.com/blog/segment-anything-model-3/)
