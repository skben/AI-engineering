# Cross-Attention Fusion

> Il layer di proiezione allinea un vettore di immagine con un vettore di didascalia. Un vero decoder vision-language ha bisogno che ogni token di testo faccia attenzione a ogni token di patch, così il modello può ancorare ogni parola a una regione. La cross-attention è il modo in cui avviene questo ancoraggio. Il testo pone le query; chiavi e valori della visione rispondono. Questa lezione costruisce il blocco di cross-attention, la self-attention causale sul testo e le forme delle maschere che mantengono legali entrambe.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 30-37 (Track B foundations)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare una cross-attention multi-head in cui il flusso delle query è testo e il flusso key/value è visione.
- Comporre un blocco di decoder: self-attention causale + cross-attention + feed-forward.
- Ottenere le forme giuste delle maschere: maschera causale per la self-attention, nessuna maschera per la cross-attention.
- Eseguire un forward pass con token di testo in batch e un pool fisso di token di immagine.

## Il problema

Concatenare token di immagine e token di testo in un'unica sequenza è un'opzione di fusione (early fusion, la strada di Chameleon ed Emu3). La cross-attention è l'altra (late fusion, la strada introdotta da Flamingo e copiata da ogni decoder a forma di Flamingo da allora). Nella late fusion, il decoder di testo lavora solo su token di testo e raggiunge il flusso delle immagini tramite cross-attention a ogni layer.

La late fusion ha due vantaggi. Primo, il flusso del testo resta pulito e il modello conserva le capacità solo-testo. Secondo, il flusso delle immagini viene calcolato una volta per immagine e riusato a ogni passo di decodifica, quindi la generazione è economica anche per didascalie lunghe. Il costo è un sotto-layer di attenzione in più per blocco.

## Il concetto

```mermaid
flowchart TB
  Image[image tokens B x Nv x D] --> Vis[frozen vision encoder]
  Vis --> Mem[memory tokens B x Nv x D]
  Text[text token ids] --> Emb[text embedding]
  Emb --> Self[masked self-attention]
  Self --> Cross[cross-attention queries=text keys/values=memory]
  Cross --> FFN[feed-forward]
  FFN --> Out[next-token logits]
  Mem --> Cross
```

```mermaid
flowchart LR
  Q[text Q B x H x Nt x d] --> Scores[Q K^T / sqrt d]
  K[image K B x H x Nv x d] --> Scores
  Scores --> Soft[softmax over Nv]
  V[image V B x H x Nv x d] --> Out
  Soft --> Out[output B x H x Nt x d]
```

### Forme delle maschere

Le due attenzioni dentro un blocco di decoder richiedono maschere diverse:

| Attenzione | Lunghezza query | Lunghezza key | Maschera | Perché |
|-----------|--------------|------------|------|-----|
| Self-attention | `Nt` (testo) | `Nt` (testo) | Causale: triangolare inferiore `(Nt, Nt)` | I token di testo non possono guardare avanti durante l'autoregressione |
| Cross-attention | `Nt` (testo) | `Nv` (visione) | Nessuna maschera | L'intera immagine è visibile a ogni posizione del testo |

La lezione include una funzione di validazione delle forme, così l'errore di scambiarle emerge come un `ValueError` invece che come una curva di loss silenziosamente rotta.

### Perché nessuna maschera sulla cross-attention

L'immagine è osservata per intero prima che venga generato qualsiasi testo. Il token `t` della didascalia può fare attenzione a qualsiasi patch dell'immagine; non esiste un ordine temporale sui patch. Alcune varianti di Flamingo aggiungono uno schema di mascheramento per campione quando intrecciano più immagini e segmenti di testo, ma per una sola immagine più una didascalia la cross-attention vede tutto.

### Caching di key/value

Le key e i value dell'immagine vengono calcolati una volta all'inizio della decodifica e conservati in una cache. Ogni nuovo token di testo usa la cache senza ricalcolare. È questo che rende veloce la didascalia in inferenza: il ViT pesante gira una volta; la cross-attention riusa le sue key e i suoi value a ogni passo. La lezione espone la cache e testa il percorso di cache hit.

### Composizione del blocco

Un blocco di decoder esegue: pre-LN -> self-attention -> residuo -> pre-LN -> cross-attention -> residuo -> pre-LN -> feed-forward -> residuo. Tre sotto-layer, ciascuno con il proprio LayerNorm. Il paper Flamingo ha aggiunto un gate tanh appreso sulla cross-attention, inizializzato a zero, così il language model congelato parte invariato e l'addestramento resta stabile; la baseline canonica (usata qui) non ha il gate.

```python
class DecoderBlock:
  def forward(self, text_tokens, image_tokens, text_mask, cross_mask):
      text_tokens = text_tokens + self.self_attn(self.ln1(text_tokens),
                                                 mask=text_mask)
      text_tokens = text_tokens + self.cross_attn(self.ln2(text_tokens),
                                                  image_tokens,
                                                  mask=cross_mask)
      text_tokens = text_tokens + self.ffn(self.ln3(text_tokens))
      return text_tokens
```

```figure
ch-crossattn-fan
```

## Costruiscilo

`code/main.py` implementa:

- `CrossAttention(hidden, heads)`, cross-attention multi-head con proiezioni `q` e `kv` separate.
- `CausalSelfAttention(hidden, heads)`, la self-attention mascherata di un decoder standard.
- `DecoderBlock`, che compone i tre sotto-layer con residui pre-LN.
- `VisionLanguageDecoder`, decoder a quattro layer alimentato da un output mock dell'encoder di visione e da una piccola tabella di embedding di testo.
- `causal_mask(length)` che restituisce un tensore booleano triangolare inferiore `(length, length)`.
- Una demo che alimenta un batch di due sequenze di testo di lunghezza 10 con memoria di immagine di lunghezza 197 e stampa la forma dell'output, la forma della maschera di self-attention e la norma dell'output di cross-attention per posizione.

Eseguila:

```bash
python3 code/main.py
```

Output: il decoder produce un tensore di logit `(2, 10, text_vocab)`. La forma della maschera è `(10, 10)`. Il controllo del riuso della KV cache conferma logit identici tra il percorso con cache e quello senza.

## Usalo

La cross-attention compare in due famiglie di produzione:

- **Flamingo e IDEFICS.** Inseriscono un sotto-layer di cross-attention ogni K blocchi del language model, con un LM congelato. L'adapter vision-language è il blocco di cross-attention più il suo gate.
- **BLIP-2.** Il Q-Former usa la cross-attention da un insieme fisso di 32 token di query verso le feature dell'immagine, poi proietta le query nello spazio di embedding dell'LM.

La forma del blocco in questa lezione si mappa direttamente su entrambe. La disciplina delle maschere (causale sulla self, nessuna sulla cross) è la stessa.

## Test

`code/test_main.py` copre:

- la maschera causale è triangolare inferiore e coincide con la forma booleana attesa
- la forma dell'output della cross-attention è `(B, Nt, hidden)` indipendentemente dalla lunghezza delle key
- il percorso con KV cache coincide con quello senza cache entro la tolleranza float
- una discrepanza di forma tra il flusso di testo e quello di immagine solleva un `ValueError` chiaro
- un forward pass completo del decoder produce la giusta forma di batch e sequenza

Eseguili:

```bash
python3 -m unittest code/test_main.py
```

## Esercizi

1. Aggiungi un gate tanh appreso al residuo della cross-attention (il trucco di Flamingo) e verifica che l'addestramento converga partendo da un gate iniziale vicino a zero. Il gate parte da 0; il modello recupera il comportamento solo-testo prima di mescolare il flusso delle immagini.

2. Implementa un'attenzione intrecciata in cui lo stesso decoder consuma più immagini e più segmenti di testo. Costruisci la maschera di cross-attention per campione che impedisce al segmento di testo 2 di fare attenzione all'immagine 1.

3. Fai il profiling della cross-attention rispetto al layer di self-attention con `Nt=64, Nv=576` (una griglia 24x24 a risoluzione più alta). Il costo della cross-attention è `Nt * Nv` e domina ad alta risoluzione dell'immagine.

4. Aggiungi un dropout lato query sulla mappa di cross-attention e misura la diversità delle didascalie sulla demo (la varianza dei campioni di didascalia aumenta con il dropout nella mappa cross).

5. Sostituisci il layer di cross-attention con un blocco di attenzione in stile Q-Former in cui un pool fisso di 32 token di query fa attenzione alle feature dell'immagine una volta per layer.

## Termini chiave

| Termine | Cosa significa |
|------|---------------|
| Late fusion | Testo e visione restano in flussi separati; la cross-attention li collega a ogni blocco |
| Cross-attention | Q viene da un flusso, K e V da un altro |
| Maschera causale | Maschera booleana triangolare inferiore che impedisce di guardare avanti durante l'autoregressione |
| KV cache | Key e value dell'immagine conservati una volta e riusati a ogni passo di decodifica |
| Memory token | I token di immagine congelati a cui il decoder attinge |

## Letture consigliate

- Flamingo (2022) per il design canonico di late fusion con cross-attention a gate.
- BLIP-2 (2023) per il Q-Former, che è un blocco di cross-attention travestito da pool di query apprese.
- IDEFICS (2023) per una riproduzione open-weight della ricetta Flamingo.
