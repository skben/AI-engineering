# Meccanismo di attenzione — La svolta

> Il decoder smette di strizzare gli occhi su un riassunto compresso e comincia a guardare l'intera sorgente. Tutto ciò che viene dopo è attenzione più ingegneria.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 09 (Sequence-to-Sequence Models)
**Time:** ~45 minutes

## Il problema

La lezione 09 si è chiusa con un fallimento misurato. Un encoder-decoder GRU addestrato su un compito giocattolo di copia passa dall'89% di accuratezza a lunghezza 5 a un livello quasi casuale a lunghezza 80. Il motivo è strutturale, non un bug di addestramento: ogni bit di informazione raccolto dall'encoder deve stare in un unico stato nascosto di dimensione fissa, e il decoder non vede nient'altro.

Bahdanau, Cho e Bengio hanno pubblicato nel 2014 una correzione in tre righe. Invece di dare al decoder solo lo stato finale dell'encoder, tieni ogni stato dell'encoder. A ogni passo del decoder, calcola una media pesata degli stati dell'encoder in cui i pesi dicono "quanto deve guardare il decoder la posizione `i` dell'encoder in questo momento?" Quella media pesata è il contesto, e cambia a ogni passo del decoder.

Questa è l'idea intera. I transformer l'hanno estesa. La self-attention l'ha applicata a una singola sequenza. La multi-head attention l'ha eseguita in parallelo. Ma la versione del 2014 aveva già rotto il collo di bottiglia, e una volta che lo hai, il passaggio ai transformer è ingegneria, non concetto.

## Il concetto

![Attenzione di Bahdanau: il decoder interroga tutti gli stati dell'encoder](../assets/attention.svg)

A ogni passo `t` del decoder:

1. Usa lo stato nascosto precedente del decoder `s_{t-1}` come **query**.
2. Calcola il punteggio rispetto a ogni stato nascosto dell'encoder `h_1, ..., h_T`. Uno scalare per posizione dell'encoder.
3. Applica la softmax ai punteggi per ottenere i pesi di attenzione `α_{t,1}, ..., α_{t,T}` che sommano a 1.
4. Vettore di contesto `c_t = Σ α_{t,i} * h_i`. Media pesata degli stati dell'encoder.
5. Il decoder prende `c_t` più il token di output precedente e produce il token successivo.

La media pesata è il punto. Quando il decoder deve tradurre "Je" in "I", dà un peso alto allo stato dell'encoder su "Je" e bassi agli altri. Quando gli serve "not", dà peso alto a "pas". Il vettore di contesto si rimodella a ogni passo.

## Le shape (la cosa che frega tutti)

È qui che ogni implementazione dell'attenzione sbaglia la prima volta. Leggi lentamente.

| Thing | Shape | Notes |
|-------|-------|-------|
| Stati nascosti dell'encoder `H` | `(T_enc, d_h)` | Se BiLSTM, `d_h = 2 * d_hidden` |
| Stato nascosto del decoder `s_{t-1}` | `(d_s,)` | Un solo vettore |
| Punteggio di attenzione `e_{t,i}` | scalar | Uno per posizione dell'encoder |
| Peso di attenzione `α_{t,i}` | scalar | Dopo la softmax su tutte le `i` |
| Vettore di contesto `c_t` | `(d_h,)` | Stessa shape di uno stato dell'encoder |

**Punteggio di Bahdanau (additivo).** `e_{t,i} = v_α^T * tanh(W_a * s_{t-1} + U_a * h_i)`.

- `s_{t-1}` ha shape `(d_s,)`, `h_i` ha shape `(d_h,)`.
- `W_a` ha shape `(d_attn, d_s)`. `U_a` ha shape `(d_attn, d_h)`.
- La loro somma dentro la tanh ha shape `(d_attn,)`.
- `v_α` ha shape `(d_attn,)`. Il prodotto interno con `v_α` collassa a uno scalare. **Ecco cosa fa `v_α`.** Non è magia. È la proiezione che trasforma un vettore di dimensione d_attn in un punteggio scalare.

**Punteggio di Luong (moltiplicativo).** Tre varianti:

- `dot`: `e_{t,i} = s_t^T * h_i`. Richiede `d_s == d_h`. Vincolo rigido. Salta se il tuo encoder è bidirezionale.
- `general`: `e_{t,i} = s_t^T * W * h_i` con `W` di shape `(d_s, d_h)`. Elimina il vincolo di dimensioni uguali.
- `concat`: sostanzialmente la forma di Bahdanau. Raramente usata perché le prime due costano meno.

**Un tranello Bahdanau / Luong da nominare.** Bahdanau usa `s_{t-1}` (lo stato del decoder *prima* di generare la parola corrente). Luong usa `s_t` (lo stato *dopo*). Confonderli produce gradienti sottilmente sbagliati, estremamente difficili da debuggare. Scegli un paper e attieniti alla sua convenzione.

```figure
attention-heatmap
```

## Costruiscilo

### Passo 1: attenzione additiva (Bahdanau)

```python
import numpy as np


def additive_attention(decoder_state, encoder_states, W_a, U_a, v_a):
    projected_dec = W_a @ decoder_state
    projected_enc = encoder_states @ U_a.T
    combined = np.tanh(projected_enc + projected_dec)
    scores = combined @ v_a
    weights = softmax(scores)
    context = weights @ encoder_states
    return context, weights


def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()
```

Controlla le tue shape rispetto alla tabella qui sopra. `encoder_states` ha shape `(T_enc, d_h)`. `projected_enc` ha shape `(T_enc, d_attn)`. `projected_dec` ha shape `(d_attn,)` e fa broadcasting. `combined` ha shape `(T_enc, d_attn)`. `scores` ha shape `(T_enc,)`. `weights` ha shape `(T_enc,)`. `context` ha shape `(d_h,)`. Consegnalo.

### Passo 2: Luong dot e general

```python
def dot_attention(decoder_state, encoder_states):
    scores = encoder_states @ decoder_state
    weights = softmax(scores)
    return weights @ encoder_states, weights


def general_attention(decoder_state, encoder_states, W):
    projected = W.T @ decoder_state
    scores = encoder_states @ projected
    weights = softmax(scores)
    return weights @ encoder_states, weights
```

Tre righe ciascuna. Ecco perché il paper di Luong ha fatto centro. Stessa accuratezza sulla maggior parte dei compiti, molto meno codice.

### Passo 3: un esempio numerico svolto

Dati tre stati dell'encoder (più o meno "cat", "sat", "mat") e uno stato del decoder che si allinea soprattutto con il primo, la distribuzione di attenzione si concentra sulla posizione 0. Se lo stato del decoder si sposta per allinearsi con l'ultimo, l'attenzione passa alla posizione 2. Il vettore di contesto la segue.

```python
H = np.array([
    [1.0, 0.0, 0.2],
    [0.5, 0.5, 0.1],
    [0.1, 0.9, 0.3],
])

s_close_to_cat = np.array([0.9, 0.1, 0.2])
ctx, w = dot_attention(s_close_to_cat, H)
print("weights:", w.round(3))
```

```
weights: [0.464 0.305 0.231]
```

Vince la prima riga. Poi avvicina lo stato del decoder al terzo stato dell'encoder e guarda i pesi spostarsi. Tutto qui. L'attenzione è allineamento esplicito.

### Passo 4: perché questo è il ponte verso i transformer

Traduci il linguaggio qui sopra in Q/K/V:

- **Query** = stato del decoder `s_{t-1}`
- **Key** = stati dell'encoder (ciò rispetto a cui calcoliamo il punteggio)
- **Value** = stati dell'encoder (ciò che pesiamo e sommiamo)

Nell'attenzione classica, key e value sono la stessa cosa. La self-attention li separa: puoi interrogare una sequenza rispetto a se stessa, con proiezioni apprese diverse per K e V. La multi-head attention la esegue in parallelo con proiezioni apprese diverse. I transformer impilano molte volte l'intero stadio e abbandonano le RNN.

La matematica è la stessa. Le shape sono le stesse. Il salto didattico dall'attenzione di Bahdanau alla scaled dot-product attention è soprattutto di notazione.

## Usalo

PyTorch e TensorFlow forniscono direttamente l'attenzione.

```python
import torch
import torch.nn as nn

mha = nn.MultiheadAttention(embed_dim=128, num_heads=8, batch_first=True)
query = torch.randn(2, 5, 128)
key = torch.randn(2, 10, 128)
value = torch.randn(2, 10, 128)

output, weights = mha(query, key, value)
print(output.shape, weights.shape)
```

```
torch.Size([2, 5, 128]) torch.Size([2, 5, 10])
```

Questo è un layer di attenzione di transformer. Batch di query con 5 posizioni, batch di key/value con 10 posizioni, 128 dimensioni ciascuno, 8 head. `output` sono le nuove query arricchite dal contesto. `weights` è la matrice di allineamento 5x10 che puoi visualizzare.

### Quando l'attenzione classica conta ancora

- Didattica. La versione a singola head, singolo layer, basata su RNN rende visibile ogni concetto.
- Compiti su sequenze on-device in cui i transformer non ci stanno.
- Qualsiasi paper del 2014-2017. Lo fraintenderai senza conoscere la convenzione di Bahdanau.
- Analisi di allineamento a grana fine nella MT. I pesi di attenzione grezzi sono uno strumento di interpretabilità anche sui modelli transformer, e leggerli richiede di sapere cosa sono.

### La trappola dei pesi di attenzione come spiegazione

I pesi di attenzione sembrano interpretabili. Sono pesi che sommano a uno sulle posizioni; li puoi tracciare in un grafico; alto significa "ha guardato qui." I revisori li adorano.

Non sono interpretabili quanto sembrano. Jain e Wallace (2019) hanno mostrato che le distribuzioni di attenzione possono essere permutate e sostituite con alternative arbitrarie senza cambiare le predizioni del modello in alcuni compiti. Non riportare mai i pesi di attenzione come prova di ragionamento senza un'ablazione o un controllo controfattuale.

## Mettilo in produzione

Salva come `outputs/prompt-attention-shapes.md`:

```markdown
---
name: attention-shapes
description: Debug shape bugs in attention implementations.
phase: 5
lesson: 10
---

Given a broken attention implementation, you identify the shape mismatch. Output:

1. Which matrix has the wrong shape. Name the tensor.
2. What its shape should be, derived from (d_s, d_h, d_attn, T_enc, T_dec, batch_size).
3. One-line fix. Transpose, reshape, or project.
4. A test to catch regressions. Typically: assert `output.shape == (batch, T_dec, d_h)` and `weights.shape == (batch, T_dec, T_enc)` and `weights.sum(dim=-1) close to 1`.

Refuse to recommend fixes that silently broadcast. Broadcast-hiding bugs surface later as silent accuracy degradation, the worst kind of attention bug.

For Bahdanau confusion, insist the decoder input is `s_{t-1}` (pre-step state). For Luong, `s_t` (post-step state). For dot-product, flag dimension mismatch between query and key as the most common first-time error.
```

## Esercizi

1. **Facile.** Implementa il masking della `softmax` in modo che i token di padding nell'encoder ricevano peso di attenzione zero. Testa su un batch con sequenze di lunghezza variabile.
2. **Medio.** Aggiungi la multi-head attention alla forma `general` di Luong. Dividi `d_h` in `n_heads` gruppi, esegui l'attenzione per ogni head, concatena. Verifica che il caso a singola head coincida con la tua implementazione precedente.
3. **Difficile.** Addestra un encoder-decoder GRU con attenzione di Bahdanau sul compito giocattolo di copia della lezione 09. Disegna il grafico dell'accuratezza in funzione della lunghezza della sequenza. Confrontalo con la baseline senza attenzione. Dovresti vedere il divario allargarsi al crescere della lunghezza, a conferma che l'attenzione rimuove il collo di bottiglia.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Attention | Guardare le cose | Media pesata di una sequenza di value, con pesi calcolati da una similarità query-key. |
| Query, Key, Value | QKV | Tre proiezioni: Q chiede, K è ciò con cui fare match, V è ciò che viene restituito. |
| Additive attention | Bahdanau | Punteggio feed-forward: `v^T tanh(W q + U k)`. |
| Multiplicative attention | Luong dot / general | Il punteggio è `q^T k` o `q^T W k`. Più economico, stessa accuratezza sulla maggior parte dei compiti. |
| Alignment matrix | L'immagine carina | I pesi di attenzione come griglia `(T_dec, T_enc)`. Leggila per vedere a cosa ha prestato attenzione il modello. |

## Letture consigliate

- [Bahdanau, Cho, Bengio (2014). Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) — il paper.
- [Luong, Pham, Manning (2015). Effective Approaches to Attention-based Neural Machine Translation](https://arxiv.org/abs/1508.04025) — le tre varianti di punteggio e il loro confronto.
- [Jain and Wallace (2019). Attention is not Explanation](https://arxiv.org/abs/1902.10186) — l'avvertenza sull'interpretabilità.
- [Dive into Deep Learning — Bahdanau Attention](https://d2l.ai/chapter_attention-mechanisms-and-transformers/bahdanau-attention.html) — guida eseguibile con PyTorch.
