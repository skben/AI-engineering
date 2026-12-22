# Il transformer completo — Encoder + Decoder

> L'attenzione è la protagonista. Tutto il resto — residui, normalizzazione, feed-forward, cross-attention — è l'impalcatura che ti permette di impilarla in profondità.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 7 · 02 (Self-Attention), Phase 7 · 03 (Multi-Head Attention), Phase 7 · 04 (Positional Encoding)
**Time:** ~75 minutes

## Il problema

Un singolo layer di attenzione è un estrattore di feature, non un modello. Una matmul per layer non ha capacità sufficiente per il linguaggio. Serve profondità, e la profondità si rompe senza l'impianto giusto.

L'articolo di Vaswani del 2017 ha impacchettato sei decisioni di design che hanno trasformato un layer di attenzione in un blocco impilabile. Ogni transformer da allora — solo encoder (BERT), solo decoder (GPT), encoder-decoder (T5) — eredita lo stesso scheletro. Nel 2026 i blocchi sono stati rifiniti (RMSNorm, SwiGLU, pre-norm, RoPE), ma lo scheletro è identico.

Questa lezione è lo scheletro. Le prossime lezioni lo specializzano: la 06 per gli encoder, la 07 per i decoder, la 08 per l'encoder-decoder.

## Il concetto

![Interni dei blocchi encoder e decoder, collegati](../assets/full-transformer.svg)

### I sei pezzi

1. **Embedding + segnale posizionale.** Token → vettori. La posizione è iniettata tramite RoPE (moderna) o sinusoidale (classica).
2. **Self-attention.** Ogni posizione presta attenzione a ogni altra. Mascherata nei decoder.
3. **Feed-forward network (FFN).** MLP a due layer applicata posizione per posizione: `W_2 · activation(W_1 · x)`. Rapporto di espansione 4× di default.
4. **Connessione residua.** `x + sublayer(x)`. Senza questa, i gradienti svaniscono oltre ~6 layer.
5. **Layer normalization.** `LayerNorm` o `RMSNorm` (moderna). Stabilizza il flusso residuo.
6. **Cross-attention (solo decoder).** Le query vengono dal decoder, key e value dall'output dell'encoder.

Osserva un vettore attraversare un blocco: l'attenzione mescola tra le posizioni, il residuo lo porta avanti, la FFN lo trasforma e la normalizzazione mantiene stabile il flusso.

```figure
transformer-block
```

### Blocco encoder (usato da BERT, encoder di T5)

```
x → LN → MHA(self) → + → LN → FFN → + → out
                     ^              ^
                     |              |
                     └── residual ──┘
```

L'encoder è bidirezionale. Nessuna mascheratura. Tutte le posizioni vedono tutte le posizioni.

### Blocco decoder (usato da GPT, decoder di T5)

```
x → LN → MHA(masked self) → + → LN → MHA(cross to encoder) → + → LN → FFN → + → out
```

Il decoder ha tre sottolayer per blocco. Quello centrale — la cross-attention — è l'unico punto in cui l'informazione fluisce dall'encoder al decoder. In un'architettura puramente solo decoder (GPT) la cross-attention è omessa e restano solo la self-attention mascherata + la FFN.

### Pre-norm contro post-norm

Articolo originale: `x + sublayer(LN(x))` contro `LN(x + sublayer(x))`. La post-norm ha perso favore intorno al 2019: è più difficile da addestrare in profondità senza un warmup accurato. La pre-norm (`LN` *prima* del sublayer) è il default del 2026: la usano Llama, Qwen, GPT-3+, Mistral.

### Il blocco modernizzato del 2026

Vaswani 2017 usava LayerNorm + ReLU. Gli stack moderni hanno sostituito entrambe. Come sono fatti davvero i blocchi di produzione:

| Componente | 2017 | 2026 |
|-----------|------|------|
| Normalizzazione | LayerNorm | RMSNorm |
| Attivazione della FFN | ReLU | SwiGLU |
| Espansione della FFN | 4× | 2.6× (SwiGLU usa tre matrici, i parametri totali tornano) |
| Posizione | Sinusoidale assoluta | RoPE |
| Attenzione | MHA completa | GQA (o MLA) |
| Termini di bias | Sì | No |

RMSNorm elimina la centratura sulla media di LayerNorm (una sottrazione in meno), il che fa risparmiare calcolo ed è empiricamente stabile almeno quanto lei. SwiGLU (`Swish(W1 x) ⊙ W3 x`) supera in modo costante la FFN con ReLU/GELU di circa 0.5 punti di ppl negli articoli di Llama, PaLM e Qwen.

### Conteggio dei parametri

Per un blocco con `d_model = d` ed espansione della FFN `r`:

- MHA: `4 · d²` (proiezioni Q, K, V, O)
- FFN (SwiGLU): `3 · d · (r · d)` ≈ `3rd²`
- Normalizzazioni: trascurabili

Con `d = 4096, r = 2.6, layers = 32` (all'incirca Llama 3 8B), totale: `32 · (4·4096² + 3·2.6·4096²) ≈ 32 · (67M + 131M) ≈ 32 · 198M ≈ 6.3B` di parametri nei blocchi, più circa 1B per gli embedding e la testa di output (vocabolario da 128K × 4096, non condivisi). Si arriva vicino agli 8B pubblicati. Il modello reale usa GQA (proiezioni K e V più piccole) e una FFN più larga (`r = 3.5`), il che sposta parametri dall'attenzione alla FFN ma mantiene il totale vicino a 8B.

## Costruiscilo

### Passo 1: i mattoni

Usando la piccola classe `Matrix` della Lezione 03 (copiata in questo file per indipendenza):

- `layer_norm(x, eps=1e-5)` — sottrai la media, dividi per la deviazione standard.
- `rms_norm(x, eps=1e-6)` — dividi per l'RMS. Nessuna sottrazione della media.
- `gelu(x)` e `silu(x) * W3 x` (SwiGLU).
- `ffn_swiglu(x, W1, W2, W3)`.
- `encoder_block(x, params)` e `decoder_block(x, enc_out, params)`.

Vedi `code/main.py` per il collegamento completo.

### Passo 2: collega un encoder a 2 layer e un decoder a 2 layer

Impilali. Passa l'output dell'encoder a ogni cross-attention del decoder. Aggiungi una LN finale prima della proiezione di output.

```python
def encode(tokens, params):
    x = embed(tokens, params.emb) + sinusoidal(len(tokens), params.d)
    for block in params.encoder_blocks:
        x = encoder_block(x, block)
    return x

def decode(target_tokens, encoder_out, params):
    x = embed(target_tokens, params.emb) + sinusoidal(len(target_tokens), params.d)
    for block in params.decoder_blocks:
        x = decoder_block(x, encoder_out, block)
    return x
```

### Passo 3: esegui il forward su un esempio giocattolo

Passa una sorgente di 6 token e un target di 5 token. Verifica che la forma dell'output sia `(5, vocab)`. Nessun addestramento: questa lezione riguarda l'architettura, non la loss.

### Passo 4: sostituisci con RMSNorm + SwiGLU

Sostituisci LayerNorm e la FFN con ReLU con RMSNorm e SwiGLU. Conferma che le forme continuino a combaciare. È la modernizzazione del 2026 con la sostituzione di una sola funzione.

## Usalo

Le implementazioni di riferimento di PyTorch/TF: `nn.TransformerEncoderLayer`, `nn.TransformerDecoderLayer`. Ma la maggior parte del codice di produzione del 2026 scrive il proprio blocco perché:

- Flash Attention viene chiamata dentro l'attenzione, non tramite `nn.MultiheadAttention`.
- GQA / MLA non sono nell'implementazione di riferimento della libreria standard.
- RoPE, RMSNorm, SwiGLU non sono i default di PyTorch.

`transformers` di HF ha blocchi di riferimento puliti che dovresti leggere: `modeling_llama.py` è il blocco solo decoder canonico del 2026. Sono ~500 righe e vale la pena percorrerle una volta.

**Encoder, decoder o encoder-decoder — quando scegliere:**

| Esigenza | Scelta | Esempio |
|------|------|---------|
| Classificazione, embedding, QA sul testo | Solo encoder | BERT, DeBERTa, ModernBERT |
| Generazione di testo, chat, codice, ragionamento | Solo decoder | GPT, Llama, Claude, Qwen |
| Input strutturato → output strutturato (traduzione, riassunto) | Encoder-decoder | T5, BART, Whisper |

Il solo decoder ha vinto sul linguaggio perché scala nel modo più pulito e gestisce sia la comprensione sia la generazione. L'encoder-decoder resta il migliore quando l'input ha una chiara identità di "sequenza sorgente" (traduzione, riconoscimento vocale, task strutturati).

## Mettilo in produzione

Vedi `outputs/skill-transformer-block-reviewer.md`. La skill rivede l'implementazione di un nuovo blocco transformer rispetto ai default del 2026 e segnala i pezzi mancanti (pre-norm, RoPE, RMSNorm, GQA, rapporto di espansione della FFN).

## Esercizi

1. **Facile.** Conta i parametri del tuo encoder_block con `d_model=512, n_heads=8, ffn_expansion=4, swiglu=True`. Verifica implementando il blocco e usando `sum(p.numel() for p in block.parameters())`.
2. **Medio.** Passa dalla post-norm alla pre-norm. Inizializza entrambe e misura la norma delle attivazioni dopo 12 layer impilati su un input casuale. Le attivazioni della post-norm dovrebbero esplodere; quelle della pre-norm dovrebbero restare limitate.
3. **Difficile.** Implementa un encoder-decoder a 4 layer su un task di copia giocattolo (copia `x` rovesciato). Addestra per 100 step. Riporta la loss. Sostituisci con RMSNorm + SwiGLU + RoPE: la loss scende?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Block (blocco) | "Un layer di transformer" | Pila di norm + attenzione + norm + FFN, avvolta in connessioni residue. |
| Residual (residuo) | "Skip connection" | Output `x + f(x)`; permette il flusso del gradiente attraverso pile profonde. |
| Pre-norm | "Normalizza prima, non dopo" | Moderna: `x + sublayer(LN(x))`. Si addestra più in profondità senza acrobazie di warmup. |
| RMSNorm | "LayerNorm senza la media" | Divide per l'RMS; un'operazione in meno, stessa stabilità empirica. |
| SwiGLU | "La FFN a cui tutti sono passati" | `Swish(W1 x) ⊙ W3 x → W2`. Batte ReLU/GELU sulla ppl del LM. |
| Cross-attention | "Come il decoder vede l'encoder" | MHA con Q dal decoder, K/V dagli output dell'encoder. |
| FFN expansion (espansione della FFN) | "Quanto è larga la MLP centrale" | Rapporto tra dimensione nascosta e d_model, di solito 4 (LayerNorm) o 2.6 (SwiGLU). |
| Bias-free | "Elimina i termini +b" | Gli stack moderni omettono i bias nei layer lineari; lieve miglioramento di ppl, modello più piccolo. |

## Letture consigliate

- [Vaswani et al. (2017). Attention Is All You Need](https://arxiv.org/abs/1706.03762) — la specifica originale del blocco.
- [Xiong et al. (2020). On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) — perché la pre-norm batte la post-norm in profondità.
- [Zhang, Sennrich (2019). Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) — RMSNorm.
- [Shazeer (2020). GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) — l'articolo su SwiGLU.
- [HuggingFace `modeling_llama.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py) — il blocco solo decoder canonico del 2026.
