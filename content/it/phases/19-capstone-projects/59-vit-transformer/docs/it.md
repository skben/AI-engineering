# Vision Transformer Encoder

> I patch da soli non vedono. Un transformer pre-LN a 12 layer con 12 head di attenzione trasforma la sequenza di token di patch in una sequenza di token contestuali, con il token CLS che raccoglie le feature dell'intera immagine nel suo stato nascosto finale. Questa lezione è la sala macchine di ogni modello vision-language moderno.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 30-37 (Track B foundations)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare un blocco transformer pre-LN con self-attention multi-head e un sotto-layer feed-forward.
- Impilare 12 blocchi con 12 head per formare un encoder ViT-Base.
- Collegare il front end dei patch della lezione 58 all'encoder ed eseguire un forward pass.
- Verificare che il token CLS aggreghi informazioni da ogni patch.

## Il problema

Il patch embedding produce una sequenza di 197 token, ciascuno un vettore ignaro di tutti gli altri patch. L'immagine di un gatto richiede che ogni patch sappia quali patch contengono i baffi, quali lo sfondo e quali l'occhio. Il transformer è il meccanismo che costruisce questa consapevolezza, un layer di attenzione alla volta. Senza di esso, il front end dei patch è un tokenizer ingegnoso senza alcuna comprensione.

La ricetta standard è profonda dodici blocchi, larga dodici head, con LayerNorm in posizione pre, attivazione GELU e un'espansione feed-forward di 4x. Questa ricetta è la spina dorsale di CLIP ViT-L, SigLIP, DINOv2, la famiglia Qwen-VL, InternVL e di ogni altro encoder di visione open-weight del 2025-2026. La ricetta è abbastanza stabile da poter leggere uno qualsiasi di quei paper e assumere questa forma di blocco, salvo diversa indicazione esplicita.

## Il concetto

```mermaid
flowchart TB
  Input[token sequence B x 197 x 768] --> B1[Block 1]
  B1 --> B2[Block 2]
  B2 --> Dots[...]
  Dots --> B12[Block 12]
  B12 --> LN[Final LayerNorm]
  LN --> Out[contextual tokens B x 197 x 768]
```

```mermaid
flowchart LR
  Token[token x] --> N1[LayerNorm]
  N1 --> Attn[multi-head self-attention]
  Attn --> R1[+ residual]
  R1 --> N2[LayerNorm]
  N2 --> MLP[FFN: linear -> GELU -> linear]
  MLP --> R2[+ residual]
  R2 --> Out[token x']
```

### Pre-LN vs post-LN

Il Transformer originale metteva il LayerNorm dopo il residuo. Pre-LN (LayerNorm prima di ogni sotto-layer) è la versione usata da ogni modello vision-language moderno, perché si addestra in modo stabile senza trucchi di warm-up del learning rate. La differenza è una riga nel forward pass, e il flusso del gradiente a profondità 12+ cambia radicalmente.

### Self-attention multi-head

Ogni head proietta il vettore del token in una propria tripla `(query, key, value)` di dimensione `head_dim = hidden / num_heads`. Con `hidden = 768` e `heads = 12`, ogni head ha `dim = 64`. I 12 head fanno attenzione in parallelo, poi i loro output vengono concatenati di nuovo a dimensione 768 e passano per una proiezione di output. Il senso del multi-head è che un head può imparare "guarda l'occhio del gatto" mentre un altro impara "guarda il gradiente dello sfondo" senza interferenze.

### Perché l'espansione feed-forward 4x

La FFN va `hidden -> 4 * hidden -> hidden` con GELU nel mezzo. Il fattore 4 è empirico e regge in transformer di linguaggio e visione dal 2017. Più piccolo (2x) va in underfitting; più grande (8x) va in overfitting a budget di dati fisso. La MLP è dove il modello conserva la maggior parte dei fatti appresi, e il centro più largo è dove risiedono.

| Componente | Parametri a scala ViT-Base |
|-----------|------------------------------|
| proiezione qkv per blocco | `3 * 768 * 768 = 1.77M` |
| proiezione di output per blocco | `768 * 768 = 590K` |
| FFN per blocco (espansione 4x) | `2 * 768 * 4 * 768 = 4.72M` |
| LayerNorm per blocco | `4 * 768 = 3K` |
| Totale per blocco | circa 7.1M |
| 12 blocchi | circa 85M |
| Più il front end | circa 86M in totale |

ViT-Base è un encoder da 86M parametri. È piccolo per gli standard del 2026 (SigLIP-So400M ha 400M, il ViT di Qwen-VL ha 675M), ma l'architettura è identica a meno di larghezza e profondità.

### Maschera causale o no?

I Vision Transformer sono solo-encoder e bidirezionali: il token `i` può fare attenzione al token `j` per qualsiasi coppia. Nessuna maschera. La self-attention sul testo del decoder della lezione 61 userà una maschera causale (la sua cross-attention sui patch dell'immagine no), ma dentro l'encoder di visione l'attenzione è completamente connessa.

### Cosa impara il token CLS

Il token CLS parte come parametro appreso, non ha contenuto di patch proprio e accumula informazione tramite l'attenzione in ogni blocco. All'ultimo layer, la riga CLS è un riassunto vettoriale dell'intera immagine; le head a valle proiettano questo singolo vettore in logit di classe, embedding contrastivi o chiavi di cross-attention per un decoder di testo.

```figure
ch-cls-funnel
```

## Costruiscilo

`code/main.py` implementa:

- `MultiHeadSelfAttention`, con proiezioni `qkv` e di output, la matematica della scaled-dot-product attention e asserzioni sulle forme.
- `FeedForward`, la MLP GELU con espansione 4x.
- `Block`, un blocco pre-LN che compone sotto-layer di attenzione e feed-forward con i residui.
- `ViT`, una pila di 12 blocchi con un LayerNorm finale.
- `VisionEncoder`, che collega il `VisionFrontEnd` della lezione 58 alla pila `ViT` ed espone un `forward()` che restituisce la sequenza contestuale e il vettore CLS aggregato.
- Una demo che fa passare un'immagine fixture sintetizzata 224x224 nell'encoder completo e stampa la forma dell'input, la forma dell'output, il numero di parametri e la norma del CLS a ogni layer alterno.

Eseguila:

```bash
python3 code/main.py
```

Output: la fixture viene codificata in un tensore `(1, 197, 768)`. La norma del CLS sale man mano che i layer si compongono, poi si stabilizza al LayerNorm finale. I parametri totali sono circa 86M.

## Usalo

L'encoder definito qui è, a meno di larghezza e profondità, la stessa pila di blocchi presente in ogni VLM open-weight del 2025-2026. Le differenze stanno in:

- **Larghezza e profondità.** ViT-Large è `hidden=1024, depth=24, heads=16`; SigLIP So400M è `hidden=1152, depth=27, heads=16`. Stesso blocco.
- **Testa di pooling.** Pooling CLS (questa lezione) vs average pooling (SigLIP) vs attention pooling (VLM più recenti).
- **Gestione della posizione.** Sinusoidale fissa (lezione 58) vs 1D appresa vs ALiBi vs RoPE 2D. La matematica del blocco non cambia.
- **Register token.** DINOv2 antepone 4 token appresi extra. Una riga di codice.

Questa pila di blocchi è il substrato. Le lezioni successive (60-63) poggiano su di essa.

## Test

`code/test_main.py` copre:

- un singolo blocco preserva la forma ed è invariante alla dimensione del batch di input
- gli score di attenzione sommano a uno lungo l'asse delle key (controllo di sanità del softmax)
- i percorsi residui sono collegati (un input nullo produce comunque un output non nullo tramite il token CLS)
- un forward pass impilato a 4 layer produce la forma giusta
- i gradienti fluiscono alla proiezione dei patch dall'output CLS

Eseguili:

```bash
python3 -m unittest code/test_main.py
```

## Esercizi

1. Aggiungi register token (4 vettori appresi anteposti dopo il CLS) ed esegui di nuovo. Confronta la levigatezza della mappa di attenzione tramite l'entropia della distribuzione softmax sull'ultimo layer.

2. Sostituisci pre-LN con post-LN e addestra per una epoch su un classificatore sintetico di forme. Osserva quale dei due si addestra in modo stabile senza warm-up dell'LR.

3. Implementa la maschera causale come argomento `attn_mask`, così lo stesso blocco può essere riusato come blocco di decoder. La forma della maschera è `(seq, seq)`, triangolare inferiore.

4. Fai il profiling di un forward pass con batch size 1, 8, 64 usando `torch.profiler`. A dominare il tempo di wall è il layer MLP, non l'attenzione.

5. Sostituisci le proiezioni q-k-v di un head di attenzione con un adapter LoRA a basso rango, congela il resto e verifica che il gradiente fluisca solo dove ti aspetti.

## Termini chiave

| Termine | Cosa significa |
|------|---------------|
| Pre-LN | LayerNorm applicato prima di ogni sotto-layer invece che dopo |
| Self-attention | Ogni token fa attenzione a ogni altro token della stessa sequenza |
| Multi-head | La dimensione nascosta è divisa tra `H` head di attenzione indipendenti |
| Espansione FFN | Il layer feed-forward si allarga a `4 * hidden` prima di contrarsi |
| Pooling CLS | Usare lo stato nascosto finale del primo token come riassunto dell'immagine |

## Letture consigliate

- An Image is Worth 16x16 Words (ViT, 2021) per la ricetta dell'encoder.
- DINOv2 (2023) per i register token e l'obiettivo di pre-addestramento auto-supervisionato.
- SigLIP (2023) per la variante con average pooling e la loss contrastiva sigmoide usata nella lezione 62.
