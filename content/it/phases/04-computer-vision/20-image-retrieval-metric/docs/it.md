# Image Retrieval e Metric Learning

> Un sistema di retrieval ordina i candidati in base a una distanza nello spazio degli embedding. Il metric learning è la disciplina che dà forma a quello spazio, in modo che le distanze significhino ciò che vuoi.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 4 Lesson 14 (ViT), Phase 4 Lesson 18 (CLIP)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Spiegare le loss di metric learning triplet, contrastive e proxy-based e scegliere quella giusta per un dato dataset
- Implementare correttamente la normalizzazione L2 e la similarità coseno e verificare la differenza tra retrieval "stesso oggetto" e "stessa classe"
- Costruire un indice FAISS, interrogarlo con testo e con immagini e riportare recall@K su un insieme di query escluso dall'addestramento
- Usare DINOv2, CLIP e SigLIP come backbone di embedding pronti all'uso e sapere quando vince ciascuno

## Il problema

Il retrieval è ovunque nella visione in produzione: rilevamento di duplicati, ricerca inversa di immagini, ricerca visiva ("trova prodotti simili"), riconoscimento di volti, re-identificazione di persone per la sorveglianza, matching a livello di istanza per l'e-commerce. La domanda di prodotto è sempre la stessa: "data questa immagine di query, ordina il mio catalogo."

Due decisioni di progetto danno forma all'intero sistema. L'embedding: quale modello produce i vettori. L'indice: come trovare i vicini più prossimi su larga scala. Nel 2026 entrambi sono commodity (DINOv2 per l'embedding, FAISS per l'indice), il che alza l'asticella: la parte difficile è definire *che cosa conta come simile* per la tua applicazione, poi dare forma allo spazio degli embedding in modo che le distanze corrispondano.

Quel modellare è il metric learning. È una disciplina piccola ma ad alta leva.

## Il concetto

### Il retrieval a colpo d'occhio

```mermaid
flowchart LR
    Q["Query image<br/>or text"] --> ENC["Encoder"]
    ENC --> EMB["Query embedding"]
    EMB --> IDX["FAISS index"]
    CAT["Catalogue images"] --> ENC2["Encoder (same)"] --> IDX_BUILD["Build index"]
    IDX_BUILD --> IDX
    IDX --> RANK["Top-k nearest<br/>by cosine / L2"]
    RANK --> OUT["Ranked results"]

    style ENC fill:#dbeafe,stroke:#2563eb
    style IDX fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

### Le quattro famiglie di loss

| Loss | Richiede | Pro | Contro |
|------|----------|------|------|
| **Contrastive** | (anchor, positive) + negativi | Semplice, funziona con qualsiasi etichetta di coppia | Lenta a convergere senza molti negativi |
| **Triplet** | (anchor, positive, negative) | Intuitiva; controllo diretto del margine | Il mining dei triplet difficili è costoso |
| **NT-Xent / InfoNCE** | Coppie + negativi estratti dal batch | Scala a batch grandi | Servono un batch grande o una coda con momentum |
| **Proxy-based (ProxyNCA)** | Solo etichette di classe | Veloce, stabile, senza mining | Può andare in overfitting sui proxy con dataset piccoli |

Per la maggior parte dei casi d'uso in produzione, parti da un backbone preaddestrato e aggiungi un fine-tuning di metric learning solo se gli embedding pronti all'uso rendono poco sul tuo test set.

### La triplet loss in forma matematica

```math
L = \max\left(0, \lVert f(a) - f(p) \rVert^2 - \lVert f(a) - f(n) \rVert^2 + \text{margin}\right)
```

Avvicina l'anchor `a` al positive `p`, allontanalo dal negative `n`, con un `margin` che garantisce uno scarto. La struttura a tre immagini si generalizza a qualsiasi ordinamento di similarità.

Il mining conta: i triplet facili (`n` già lontano da `a`) contribuiscono con loss zero; solo i triplet difficili insegnano qualcosa alla rete. Il semi-hard mining (`n` più lontano di `p` ma dentro il margine) è la ricetta FaceNet del 2016 e domina ancora.

### Similarità coseno vs L2

Due metriche, due convenzioni:

- **Coseno**: angolo tra i vettori. Richiede embedding normalizzati L2.
- **L2**: distanza euclidea. Funziona su embedding grezzi o normalizzati, ma di solito si abbina a embedding normalizzati L2 + L2 al quadrato.

Per la maggior parte delle reti moderne le due sono equivalenti: `||a - b||^2 = 2 - 2 cos(a, b)` quando `||a|| = ||b|| = 1`. Scegli la convenzione che corrisponde all'addestramento dei tuoi embedding; mescolarle cambia in silenzio il significato di "più vicino".

### Recall@K

La metrica standard del retrieval:

```
recall@K = fraction of queries where at least one correct match is in the top K results
```

Riporta recall@1, @5, @10 affiancati. Un recall@10 sopra 0.95 con recall@1 sotto 0.5 significa che lo spazio degli embedding ha la struttura giusta ma l'ordinamento è rumoroso: prova fine-tuning più lunghi o un passo di re-ranking.

Per il rilevamento di duplicati conta di più la precision@K, perché ogni falso positivo è un errore visibile all'utente. Per la ricerca visiva, il recall@K è il segnale di prodotto.

### FAISS in un paragrafo

Facebook AI Similarity Search. La libreria de facto per la ricerca dei vicini più prossimi. Tre scelte di indice:

- `IndexFlatIP` / `IndexFlatL2` — forza bruta, esatto, senza addestramento. Usalo fino a ~1M di vettori.
- `IndexIVFFlat` — partiziona in K celle, cerca solo nelle poche celle più vicine. Approssimato, veloce, richiede dati di addestramento.
- `IndexHNSW` — basato su grafo, il più veloce per molte query, indice di grandi dimensioni.

Per 100k vettori probabilmente ti serve `IndexFlatIP` sulla similarità coseno. Per 10M ti serve `IndexIVFFlat`. Per 100M+ combinato con la product quantization (`IndexIVFPQ`).

### Retrieval a livello di istanza vs di categoria

Due problemi molto diversi con lo stesso nome:

- **A livello di categoria** — "trova i gatti nel mio catalogo." Similarità condizionata dalla classe; gli embedding pronti all'uso di CLIP / DINOv2 funzionano bene.
- **A livello di istanza** — "trova *esattamente questo prodotto* nel mio catalogo." Richiede una discriminazione fine tra oggetti visivamente simili della stessa classe; gli embedding pronti all'uso rendono poco; conta il fine-tuning con metric learning.

Chiediti sempre quale dei due stai risolvendo prima di scegliere un modello.

```figure
metric-embedding
```

## Costruiscilo

### Passo 1: triplet loss

```python
import torch
import torch.nn.functional as F

def triplet_loss(anchor, positive, negative, margin=0.2):
    d_ap = F.pairwise_distance(anchor, positive, p=2)
    d_an = F.pairwise_distance(anchor, negative, p=2)
    return F.relu(d_ap - d_an + margin).mean()
```

Una riga. Funziona su embedding normalizzati L2 o grezzi.

### Passo 2: semi-hard mining

Dato un batch di embedding ed etichette, trova per ogni anchor il negativo semi-hard più difficile.

```python
def semi_hard_negatives(emb, labels, margin=0.2):
    dist = torch.cdist(emb, emb)
    same_class = labels[:, None] == labels[None, :]
    diff_class = ~same_class
    N = emb.size(0)

    positives = dist.clone()
    positives[~same_class] = float("-inf")
    positives.fill_diagonal_(float("-inf"))
    pos_idx = positives.argmax(dim=1)

    semi_hard = dist.clone()
    semi_hard[same_class] = float("inf")
    d_ap = dist[torch.arange(N), pos_idx].unsqueeze(1)
    semi_hard[dist <= d_ap] = float("inf")
    neg_idx = semi_hard.argmin(dim=1)

    fallback_mask = semi_hard[torch.arange(N), neg_idx] == float("inf")
    if fallback_mask.any():
        hardest = dist.clone()
        hardest[same_class] = float("inf")
        neg_idx = torch.where(fallback_mask, hardest.argmin(dim=1), neg_idx)
    return pos_idx, neg_idx
```

Ogni anchor riceve il positive più difficile della stessa classe e un negativo semi-hard più lontano del positive ma dentro il margine.

### Passo 3: Recall@K

```python
def recall_at_k(query_emb, gallery_emb, query_labels, gallery_labels, k=1):
    sim = query_emb @ gallery_emb.T
    _, top_k = sim.topk(k, dim=-1)
    matches = (gallery_labels[top_k] == query_labels[:, None]).any(dim=-1)
    return matches.float().mean().item()
```

Il top-k per prodotto scalare su embedding normalizzati L2 equivale al top-k per coseno. Riporta la proporzione media di query con almeno un vicino corretto.

### Passo 4: mettere tutto insieme

```python
import torch
import torch.nn as nn
from torch.optim import Adam

class Encoder(nn.Module):
    def __init__(self, in_dim=128, emb_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, emb_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)

torch.manual_seed(0)
num_classes = 6
protos = F.normalize(torch.randn(num_classes, 128), dim=-1)

def sample_batch(bs=32):
    labels = torch.randint(0, num_classes, (bs,))
    x = protos[labels] + 0.15 * torch.randn(bs, 128)
    return x, labels

enc = Encoder()
opt = Adam(enc.parameters(), lr=3e-3)

for step in range(200):
    x, y = sample_batch(32)
    emb = enc(x)
    pos_idx, neg_idx = semi_hard_negatives(emb, y)
    loss = triplet_loss(emb, emb[pos_idx], emb[neg_idx])
    opt.zero_grad(); loss.backward(); opt.step()
```

Dopo qualche centinaio di passi i cluster degli embedding formano un cluster per classe.

## Usalo

Stack di produzione nel 2026:

- **DINOv2 + FAISS** — retrieval visivo generico. Funziona subito.
- **CLIP + FAISS** — quando le query sono testo.
- **DINOv2 con fine-tuning + FAISS** — retrieval a livello di istanza, re-ID di volti, moda, e-commerce.
- **Milvus / Weaviate / Qdrant** — database vettoriali gestiti che avvolgono FAISS o HNSW.

Per il retrieval di istanza allo stato dell'arte, la ricetta è: backbone DINOv2, aggiungi una head di embedding, fai il fine-tuning con una loss triplet o InfoNCE su coppie etichettate per istanza, indicizza in FAISS.

## Mettilo in produzione

Questa lezione produce:

- `outputs/prompt-retrieval-loss-picker.md` — un prompt che sceglie triplet / InfoNCE / ProxyNCA per un dato problema di retrieval.
- `outputs/skill-recall-at-k-runner.md` — una skill che scrive un harness di valutazione pulito per recall@K con split train/val/gallery e un corretto contratto sui dati.

## Esercizi

1. **(Facile)** Esegui l'esempio giocattolo qui sopra. Traccia gli embedding con la PCA prima e dopo l'addestramento per vedere formarsi i sei cluster.
2. **(Media)** Aggiungi un'implementazione della loss ProxyNCA: un "proxy" appreso per classe, cross-entropy standard sulla similarità coseno. Confronta la velocità di convergenza con la triplet loss sui dati giocattolo.
3. **(Difficile)** Prendi 1.000 immagini di validazione di ImageNet, calcola gli embedding con DINOv2 tramite HuggingFace, costruisci un indice FAISS flat e riporta recall@{1, 5, 10} usando le stesse immagini come query (dovrebbe essere 1.0) e su uno split escluso dall'addestramento con le etichette ImageNet come ground truth.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Metric learning | "Dare forma allo spazio" | Addestrare un encoder in modo che le distanze nel suo spazio di output riflettano una similarità desiderata |
| Triplet loss | "Tira e spingi" | $L = \max(0, d(a, p) - d(a, n) + \text{margin})$; la loss canonica del metric learning |
| Semi-hard mining | "Negativi utili" | Negativi più lontani dall'anchor del positive ma dentro il margine; empiricamente i più informativi |
| Proxy-based loss | "Prototipi di classe" | Un proxy appreso per classe; cross-entropy sulla similarità con i proxy; nessun mining di coppie |
| Recall@K | "Tasso di successo Top-K" | Frazione di query con almeno un risultato corretto nei primi K |
| Instance retrieval | "Trova proprio questa cosa" | Matching a grana fine; le feature pronte all'uso di solito rendono poco |
| FAISS | "La libreria NN" | Libreria di Facebook per i vicini più prossimi; supporta indici esatti e approssimati |
| HNSW | "Indice a grafo" | Hierarchical navigable small world; NN approssimato veloce con poco overhead di memoria |

## Letture consigliate

- [FaceNet: A Unified Embedding for Face Recognition (Schroff et al., 2015)](https://arxiv.org/abs/1503.03832) — il paper sulla triplet loss e sul semi-hard mining
- [In Defense of the Triplet Loss for Person Re-Identification (Hermans et al., 2017)](https://arxiv.org/abs/1703.07737) — guida pratica al fine-tuning con triplet
- [FAISS documentation](https://github.com/facebookresearch/faiss/wiki) — ogni indice, ogni compromesso
- [SMoT: Metric Learning Taxonomy (Kim et al., 2021)](https://arxiv.org/abs/2010.06927) — rassegna delle loss moderne e delle loro connessioni
