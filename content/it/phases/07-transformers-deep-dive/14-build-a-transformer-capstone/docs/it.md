# Build a Transformer from Scratch — The Capstone

> Tredici lezioni. Un solo modello. Nessuna scorciatoia.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 7 · 01 through 13. Don't skip.
**Time:** ~120 minutes

## Il problema

Hai letto ogni paper. Hai implementato l'attenzione, la suddivisione multi-head, le codifiche posizionali, i blocchi encoder e decoder, le loss di BERT e GPT, MoE, la KV cache. Ora falli lavorare insieme su un compito reale.

Il progetto finale: addestrare end-to-end un piccolo transformer decoder-only su un compito di language modeling a livello di carattere. Legge Shakespeare. Genera nuovo Shakespeare. È abbastanza piccolo da essere addestrato su un laptop in meno di 10 minuti. È abbastanza corretto che, sostituendo il dataset con uno più grande e addestrando più a lungo, ottieni un vero LM.

Questo è il "nanoGPT" del corso. Non è originale: il tutorial nanoGPT di Karpathy del 2023 è l'implementazione di riferimento che ogni studente scrive almeno una volta. Ne prendiamo la struttura e la riadattiamo a ciò che abbiamo trattato.

## Il concetto

![Schema a blocchi del transformer da zero](../assets/capstone.svg)

L'architettura, annotata:

```
input tokens (B, N)
   │
   ▼
token embedding + positional embedding  ◀── Lesson 04 (RoPE option)
   │
   ▼
┌──── block × L ────────────────────┐
│  RMSNorm                          │  ◀── Lesson 05
│  MultiHeadAttention (causal)      │  ◀── Lesson 03 + 07 (causal mask)
│  residual                         │
│  RMSNorm                          │
│  SwiGLU FFN                       │  ◀── Lesson 05
│  residual                         │
└────────────────────────────────── ┘
   │
   ▼
final RMSNorm
   │
   ▼
lm_head (tied to token embedding)
   │
   ▼
logits (B, N, V)
   │
   ▼
shift-by-one cross-entropy            ◀── Lesson 07
```

### Cosa consegniamo

- `GPTConfig`: un unico punto in cui configurare tutti gli iperparametri.
- `MultiHeadAttention`: causale, in batch, con un percorso opzionale in stile Flash (la `scaled_dot_product_attention` di PyTorch).
- `SwiGLUFFN`: la FFN moderna.
- `Block`: attenzione + FFN con pre-norm e connessioni residue.
- `GPT`: embedding, blocchi impilati, LM head, generate().
- Ciclo di addestramento con AdamW, learning rate a coseno, gradient clipping.
- Tokenizer a livello di carattere sul testo di Shakespeare.

### Cosa non consegniamo

- RoPE: implementata a livello concettuale nella Lezione 04. Qui usiamo embedding posizionali appresi per semplicità. Gli esercizi ti chiedono di sostituirli con RoPE.
- KV cache durante la generazione: a ogni passo di generazione l'attenzione viene ricalcolata sull'intero prefisso. Più lento, ma più semplice. Gli esercizi ti chiedono di aggiungere una KV cache.
- Flash Attention: PyTorch 2.0+ la attiva automaticamente se gli input lo permettono; noi usiamo `F.scaled_dot_product_attention`.
- MoE: una sola FFN per blocco. Hai visto MoE nella Lezione 11.

### Metriche obiettivo

Su un laptop Mac M2, una GPT a 4 layer, 4 testine, d_model=128 addestrata per 2.000 passi su `tinyshakespeare.txt`:

- La loss di addestramento converge da ~4.2 (casuale) a ~1.5 in circa 6 minuti.
- L'output campionato ha la forma di Shakespeare: parole arcaiche, a capo, nomi propri come "ROMEO:" che emergono.
- La val loss (l'ultimo 10% del testo, escluso dall'addestramento) segue da vicino la loss di addestramento; nessun overfitting a questa dimensione e a questo budget.

```figure
n5-block-stack
```

## Costruiscilo

Questa lezione usa PyTorch. Installa `torch` (va bene la build per CPU). Vedi `code/main.py`. Lo script gestisce:

- Il download di `tinyshakespeare.txt` se manca (oppure la lettura di una copia locale).
- Un tokenizer di caratteri a livello di byte.
- La divisione train/val 90/10.
- Il ciclo di addestramento con autocast bf16 sull'hardware che lo supporta.
- Il campionamento al termine dell'addestramento.

### Passo 1: i dati

```python
text = open("tinyshakespeare.txt").read()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda xs: "".join(itos[x] for x in xs)
```

65 caratteri unici. Vocabolario minuscolo. Sta in un vocab_size da 4 byte. Niente BPE, niente drammi con il tokenizer.

### Passo 2: il modello

Vedi `code/main.py`. Il blocco è quello da manuale della Lezione 05: pre-norm, RMSNorm, SwiGLU, MHA causale. Numero di parametri per 4/4/128: ~800K.

### Passo 3: il ciclo di addestramento

Prendi un batch casuale di finestre di token di lunghezza 256. Forward. Cross-entropy con shift di uno. Backward. Passo di AdamW. Log. Ripeti.

```python
for step in range(max_steps):
    x, y = get_batch("train")
    logits = model(x)
    loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()
```

### Passo 4: campionamento

Dato un prompt, esegui ripetutamente il forward, campiona dai logit con top-p, aggiungi il token e continua. Fermati dopo 500 token.

### Passo 5: leggi l'output

Dopo 2.000 passi:

```
ROMEO:
Away and mild will not thy friend, that thou shalt wit:
The chief that well shame and hath been his friends,
...
```

Non è Shakespeare. Ma ha la forma di Shakespeare. Una vittoria netta per ~800K parametri e 6 minuti su un laptop.

## Usalo

Questo progetto finale è un'architettura di riferimento. Tre estensioni per portarla verso qualcosa di reale:

1. **Cambia il tokenizer.** Usa BPE (es. `tiktoken.get_encoding("cl100k_base")`). La dimensione del vocabolario salta da 65 a ~50.000. La capacità del modello deve crescere per compensare.
2. **Addestra su un corpus più grande.** Usa `OpenWebText` o `fineweb-edu` (HuggingFace). 10B token su una singola A100 richiedono ~24 ore per una GPT da 125M parametri.
3. **Aggiungi RoPE + KV cache + Flash Attention.** Gli esercizi qui sotto ti guidano in ciascuna.

Ne esce una GPT da 125M parametri che genera inglese fluente. Non è un modello di frontiera. Ma lo stesso percorso di codice, solo più grande, è quello che Karpathy, EleutherAI e l'Allen Institute usano nel 2026 per addestrare checkpoint di ricerca.

## Mettilo in produzione

Vedi `outputs/skill-transformer-review.md`. La skill rivede un'implementazione di transformer da zero, verificandone la correttezza su tutte le 13 lezioni precedenti.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Verifica che la loss di validazione dell'ultimo passo del tuo modello addestrato sia sotto 2.0. Porta `max_steps` da 2.000 a 5.000: la val loss continua a migliorare?
2. **Medio.** Sostituisci gli embedding posizionali appresi con RoPE. Applica la rotazione a Q e K dentro `MultiHeadAttention`. Addestra e verifica che la val loss sia almeno altrettanto bassa.
3. **Medio.** Implementa una KV cache nel ciclo di campionamento. Genera 500 token con e senza cache. Il tempo reale dovrebbe migliorare di 5–20× su un laptop.
4. **Difficile.** Aggiungi al modello una seconda testina che predice il token successivo-più-uno (MTP, Multi-Token Prediction da DeepSeek-V3). Addestra in modo congiunto. Aiuta?
5. **Difficile.** Sostituisci la singola FFN di ogni blocco con una MoE a 4 esperti. Router + routing top-2. Osserva come cambia la val loss a parità di parametri attivi.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| nanoGPT | "Il repo tutorial di Karpathy" | Codice minimale di addestramento di un transformer decoder-only, ~300 righe; il riferimento canonico. |
| tinyshakespeare | "Il corpus giocattolo standard" | ~1.1 MB di testo; lo usa ogni tutorial di LM a livello di carattere dal 2015. |
| Tied embeddings | "Condividi la matrice di input/output" | Peso della LM head = trasposta della matrice di embedding dei token; risparmia parametri, migliora la qualità. |
| bf16 autocast | "Trucco di precisione per l'addestramento" | Esegui forward/backward in bf16, tieni lo stato dell'ottimizzatore in fp32; standard dal 2021. |
| Gradient clipping | "Evita i picchi" | Limita la norma globale del gradiente a 1.0; previene le esplosioni durante l'addestramento. |
| Cosine LR schedule | "Il default dal 2020" | Il learning rate sale linearmente (warmup), poi decade a coseno fino al 10% del picco. |
| MFU | "Model FLOP Utilization" | FLOP ottenuti / picco teorico; nel 2026 il 40% per i modelli densi e il 30% per MoE sono ottimi risultati. |
| Val loss | "Loss sul set escluso" | Cross-entropy su dati che il modello non ha mai visto; rivelatore di overfitting. |

## Letture consigliate

- [The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/annotated-transformer/) — la classica implementazione annotata.
