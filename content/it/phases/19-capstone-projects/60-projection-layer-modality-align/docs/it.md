# Projection Layer for Modality Alignment

> Un encoder di visione produce token di immagine. Un decoder di testo consuma token di testo. I due vivono in spazi vettoriali diversi. Una piccola MLP a due layer proietta i token di immagine nello spazio degli embedding di testo, e una loss di allineamento coseno contro una didascalia associata porta i due spazi ad accordarsi. Quella proiezione è il pezzo più piccolo di un modello vision-language e quello che conta di più per il transfer.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 30-37 (Track B foundations)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Costruire una proiezione MLP a due layer che mappa le feature dell'immagine nello spazio degli embedding di testo.
- Costruire una tabella di embedding di testo mock (nessun tokenizer pre-addestrato, nessun corpus reale).
- Calcolare una loss di allineamento coseno tra i token di immagine proiettati e l'embedding di una didascalia associata.
- Addestrare la sola proiezione con un encoder di visione congelato e una tabella di testo congelata.

## Il problema

Hai un encoder di visione (lezioni 58-59) che produce token di dimensione `vision_hidden = 768`. Hai un decoder di testo che vuoi agganciare sopra, con dimensione di embedding `text_hidden = 512` (qualsiasi altro numero sarebbe altrettanto plausibile). Il decoder si aspetta token a forma di testo. I token di immagine non hanno forma di testo: vivono in una base che l'encoder ha appreso durante il pre-addestramento solo visivo, senza alcuna relazione con i vettori di parola del decoder.

Una proiezione MLP a due layer (linear, GELU, linear) colma il divario. È abbastanza piccola (circa `768 * 1024 + 1024 * 512 = 1.3M` parametri) da addestrarsi in minuti su una singola GPU, ed è l'unico pezzo che deve imparare durante la fase di allineamento. L'encoder di visione resta congelato. La tabella di embedding di testo resta congelata. Si muove solo la proiezione. Questa è la ricetta che LLaVA ha pubblicato nel 2023, che BLIP-2 ha riformulato come Q-Former e che ogni VLM open-weight da allora ha adottato in qualche forma.

## Il concetto

```mermaid
flowchart LR
  Image[image fixture] --> Enc[frozen ViT encoder]
  Enc --> Tok[image tokens B x N x 768]
  Tok --> Pool[CLS pool]
  Pool --> Proj[2-layer MLP projection]
  Proj --> Img[image embedding B x 512]
  Caption[paired caption ids] --> Tab[frozen text table]
  Tab --> Txt[text embedding B x 512]
  Img --> Loss[cosine alignment loss]
  Txt --> Loss
```

### Pooling prima della proiezione

L'encoder di visione emette 197 token. Il lato testo ha un singolo embedding a livello di didascalia. Per allinearli serve un vettore a livello di immagine per campione. Il pooling CLS è il più semplice: prendi il primo token dall'encoder e lo proietti. Il mean pooling su tutti i 197 token è un'altra opzione ed è quello che usa SigLIP. In entrambi i casi 197 vettori vengono ridotti a uno.

### Perché due layer e non uno

Una singola proiezione lineare può ruotare e riscalare, ma non può correggere la base se i due spazi hanno curvature diverse. Una GELU tra due layer lineari dà alla proiezione una curvatura non lineare, che empiricamente basta ad allineare feature in stile CLIP agli embedding di un language model. Proiezioni più profonde (LLaVA-NeXT ha usato GLU; Qwen-VL ha usato una pila di layer di attenzione) sono estensioni; la MLP a due layer è la baseline canonica ed è ciò con cui, sotto il cofano, viene fornita la testa di proiezione del Q-Former di BLIP-2.

| Layer | Forma | Parametri |
|-------|-------|------------|
| fc1 | `(vision_hidden, projection_hidden)` | `768 * 1024 + 1024` |
| attivazione | GELU | 0 |
| fc2 | `(projection_hidden, text_hidden)` | `1024 * 512 + 512` |

Circa 1.3M parametri per una testa `768 -> 1024 -> 512`.

### Loss di allineamento coseno

Allineare non significa `image_emb == text_emb`. Allineare significa che `image_emb` punta nella stessa direzione di `text_emb` nello spazio congiunto. La loss coseno è `1 - cos_sim(image, text)`, con valori da 0 (perfettamente allineati) a 2 (opposti). L'addestramento la spinge verso zero per ogni coppia. La lezione 62 generalizza a un batch contrastivo (InfoNCE), dove ogni immagine deve essere più vicina alla propria didascalia che a qualsiasi altra didascalia del batch; questa lezione usa la versione per coppia così le dinamiche sono visibili.

### L'encoder congelato è il trucco

L'encoder di visione ha 86M parametri. La tabella di testo ne ha altri pochi milioni. Addestrarli tutti da un corpus mock è impensabile. Congelare entrambi significa che i 1.3M parametri della proiezione sono l'unica cosa che cambia, e poche centinaia di step su coppie sintetiche bastano a far scendere la loss. Questa è esattamente la forma operativa di ogni VLM basato su adapter: le parti pesanti restano congelate, il ponte leggero si addestra.

```figure
ch-projection-bridge
```

## Costruiscilo

`code/main.py` implementa:

- `MLPProjector(in_dim, hidden_dim, out_dim)`, MLP lineare a due layer con attivazione GELU.
- `MockTextEmbedding(vocab_size, dim)`, una tabella di embedding congelata con inizializzazione deterministica da un seed.
- `make_pair(seed, vocab_size)`, che sintetizza un campione associato (immagine, didascalia). Le didascalie sono brevi sequenze di id; l'embedding della didascalia è la media (mean pooling) degli embedding dei token.
- `cosine_alignment_loss(image_emb, text_emb)`, l'obiettivo `1 - cos_sim` per coppia.
- Un ciclo di addestramento che esegue la proiezione per 200 step su 32 coppie sintetiche (in ciclo), con encoder di visione e tabella di testo congelati, e stampa la loss ogni 25 step.

Eseguila:

```bash
python3 code/main.py
```

Output: i report di addestramento scendono da una loss iniziale intorno a 1.07 fino a circa 0.80 entro 200 step, dimostrando che la sola proiezione può avvicinare i token di immagine allo spazio del testo. Viene stampata anche la similarità coseno finale per coppia.

## Usalo

Lo stesso schema compare in ogni VLM open-weight:

- **LLaVA 1.5.** Proiezione MLP GELU a due layer dallo stato nascosto di CLIP-ViT-L alla dimensione di embedding di LLaMA. Encoder di visione congelato, LLM congelato, si addestra solo la proiezione (poi nella seconda fase si scongela l'LLM).
- **BLIP-2.** Il Q-Former porta 32 token di query appresi attraverso la cross-attention contro i token di immagine, poi proietta alla dimensione di embedding dell'LLM. La testa di proiezione alla fine del Q-Former è l'analogo della MLP di questa lezione.
- **MiniGPT-4.** Singola proiezione lineare dall'output del Q-Former di BLIP-2 alla dimensione di embedding di Vicuna.
- **Qwen-VL.** Adapter di cross-attention con più layer, ma il pezzo finale è ancora una proiezione alla dimensione di embedding dell'LM.

La forma varia ma il ruolo è identico: fare il pooling dei token di immagine, proiettare alla dimensione di embedding del testo, addestrare da soli.

## Test

`code/test_main.py` copre:

- la forma dell'output del projector coincide con `out_dim` configurato
- la tabella di embedding di testo congelata ha zero parametri con `requires_grad`
- la loss coseno è zero su vettori identici e vale 2 su vettori antiparalleli
- il gradiente del projector fluisce dopo un backward pass
- il ciclo di addestramento riduce la loss tra lo step 0 e lo step 200

Eseguili:

```bash
python3 -m unittest code/test_main.py
```

## Esercizi

1. Sostituisci il pooling CLS con il mean pooling sui 196 token di patch e confronta la loss finale dopo 200 step. Il mean pooling di solito si addestra più in fretta su dati sintetici; il CLS è più efficiente in campioni su immagini naturali.

2. Aggiungi una temperatura scalare appresa alla loss coseno (`cos / tau`) e osserva cosa succede quando `tau` è troppo piccola (rumore nel gradiente) o troppo grande (la loss si assesta su un plateau alto).

3. Sostituisci la MLP a due layer con un singolo layer lineare e quantifica il divario di loss. La non linearità conta di più sulle feature di immagini naturali e meno su quelle sintetiche.

4. Aggiungi una piccola penalità L2 sui pesi del projector e osserva come interagisce con l'allineamento coseno (il coseno è invariante alla scala, quindi la penalità riduce soprattutto le direzioni inutilizzate).

5. Salva i pesi del projector, poi ricaricali accanto all'encoder di visione congelato ed esegui l'inferenza senza backward pass. Verifica che il projector sia l'unico nuovo artefatto da consegnare; l'encoder esegue comunque il suo forward pass al momento del deploy.

## Termini chiave

| Termine | Cosa significa |
|------|---------------|
| Allineamento di modalità | L'atto di rendere confrontabili in un unico spazio condiviso gli embedding di immagine e di testo |
| Testa di proiezione | Il piccolo modulo che mappa uno spazio in un altro, di solito una MLP a 2 layer |
| Similarità coseno | Prodotto scalare diviso per il prodotto delle norme L2 |
| Encoder congelato | Il modello di visione (o di testo) ha tutti i parametri con `requires_grad=False` |
| Corpus mock | Coppie sintetiche usate perché l'addestramento non dipenda dal download di un dataset |

## Letture consigliate

- Il paper LLaVA per l'addestramento in due fasi (proiettare, poi scongelare l'LM).
- Il paper BLIP-2 per il Q-Former come alternativa apprendibile alla proiezione.
- Il technical report di Qwen-VL per gli adapter di cross-attention come teste di proiezione più profonde.
