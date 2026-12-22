# GPT — Causal Language Modeling

> BERT vede entrambi i lati. GPT vede solo il passato. La maschera triangolare è la singola riga di codice più importante dell'AI moderna.

**Type:** Build
**Languages:** Python, Rust
**Prerequisites:** Phase 7 · 02 (Self-Attention), Phase 7 · 05 (Full Transformer), Phase 7 · 06 (BERT)
**Time:** ~75 minutes

## Il problema

Un language model risponde a una sola domanda: dati i primi `t-1` token, qual è la distribuzione di probabilità sul token `t`? Addestra il modello su questo segnale, la predizione del token successivo, e ottieni un modello capace di generare testo arbitrario un token alla volta.

Per addestrarlo end-to-end su un'intera sequenza in parallelo, la predizione di ogni posizione deve dipendere solo dalle posizioni precedenti. Altrimenti il modello bara in modo banale, guardando la risposta.

La maschera causale fa proprio questo. È una singola matrice triangolare superiore di valori `-inf` sommata agli score di attenzione prima della softmax. Dopo la softmax, quelle posizioni diventano 0. Ogni posizione può attendere solo a se stessa e alle posizioni precedenti. E poiché la applichi una sola volta all'intera sequenza, ottieni N predizioni parallele del token successivo in un solo forward pass.

GPT-1 (2018), GPT-2 (2019), GPT-3 (2020), GPT-4 (2023), GPT-5 (2025), Claude, Llama, Qwen, Mistral, DeepSeek, Kimi: sono tutti transformer causali decoder-only con lo stesso ciclo di base. Ciò che li distingue è la qualità dei dati, la scala, i raffinamenti architetturali e il post-training (SFT, RLHF, DPO e i loro successori).

## Il concetto

![La maschera causale crea una matrice di attenzione triangolare](../assets/causal-attention.svg)

### La maschera

Data una sequenza di lunghezza $N$, costruisci una matrice $N \times N$:

```math
M_{ij} = \begin{cases} 0 & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases}
```

Somma `M` agli score di attenzione grezzi prima della softmax. Poiché $\exp(-\infty) = 0$, le posizioni mascherate contribuiscono con peso zero. Ogni riga della matrice di attenzione è una distribuzione di probabilità solo sulle posizioni precedenti.

Costo di implementazione: una chiamata a `torch.tril()`. Tempo di calcolo: nanosecondi. Impatto sul campo: tutto.

### Da dove viene il triangolo

La maschera viene di solito presentata come una toppa applicata all'attenzione. Se percorri la derivazione nel verso opposto, smette di essere misteriosa: l'attenzione è il terzo raffinamento di una media sui prefissi, e il triangolo è l'insieme dei limiti del ciclo di quella media, scritto come matrice.

**Stadio 1: media sui prefissi.** Il riassunto causale più ingenuo di una sequenza: la posizione $i$ diventa la media delle posizioni $0 \ldots i$. Come ciclo, è `out[i] = X[:i+1].mean(0)`. Lo stesso calcolo è una singola moltiplicazione di matrici. Prendi una matrice triangolare inferiore di uni, dividi ogni riga per il suo conteggio, moltiplica:

```python
import numpy as np

A = np.tril(np.ones((n, n)))
A = A / A.sum(axis=1, keepdims=True)
out = A @ X
```

La riga $i$ di $A$ è $[1/(i+1), \ldots, 1/(i+1), 0, \ldots, 0]$. Gli zeri sopra la diagonale sono la causalità. Nulla del futuro è stato mascherato: il futuro non è mai entrato nella somma.

**Stadio 2: pesi appresi.** Una media uniforme tratta ogni token passato come ugualmente rilevante. Sostituisci gli uni con una matrice di score appresa `S`. Ora le righe non sommano più a uno per costruzione, quindi normalizza ogni riga con la softmax invece di dividere per il conteggio. La softmax non restituisce mai uno zero esatto, e questo rompe la causalità, a meno che gli score futuri entrino come `-inf`, perché `exp(-inf) = 0`:

```python
def softmax(x, axis):
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)

S = S + np.triu(np.full((n, n), -np.inf), k=1)
A = softmax(S, axis=1)
out = A @ X
```

Stesso triangolo, stessa matrice stocastica per righe, stessa singola matmul. La maschera `-inf` non è un meccanismo nuovo. Sono gli zeri dello stadio 1, tradotti nel dominio di input della softmax.

**Stadio 3: pesi dipendenti dal contenuto.** Nello stadio 2, `S` è fissa dopo l'addestramento: la posizione 7 pesa sempre allo stesso modo la posizione 3, qualunque cosa dicano i token. Fai dipendere gli score dai token stessi: `S = Q @ K.T / sqrt(d_k)`. Nient'altro cambia. Maschera, softmax, matmul: identiche.

Tre stadi, un solo invariante: una matrice triangolare inferiore stocastica per righe moltiplicata per la sequenza. Media uniforme, pesi statici appresi, pesi dipendenti dal contenuto. La maschera non è mai stata aggiunta all'attenzione. È sopravvissuta dalla media.

```figure
mask-derivation
```

### Addestramento parallelo, inferenza seriale

Addestramento: fai passare l'intera sequenza `(N, d_model)` in un solo forward pass, calcola N loss di cross-entropy (una per posizione), sommale ed esegui la backpropagation. Tutto parallelo lungo la sequenza. È per questo che l'addestramento di GPT scala: elabori 1M di token in un batch con un solo passaggio sulla GPU.

Inferenza: generi token per token. Dai in input `[t1, t2, t3]`, ottieni `t4`. Dai `[t1, t2, t3, t4]`, ottieni `t5`. Dai `[t1, t2, t3, t4, t5]`, ottieni `t6`. La KV cache (Lezione 12) salva gli stati nascosti di `t1…tn` così non li ricalcoli a ogni passo. Ma la profondità seriale in inferenza è pari alla lunghezza dell'output. Questa è la tassa dell'autoregressione, ed è il motivo per cui la decodifica è il collo di bottiglia di latenza di ogni LLM.

### La loss: shift di uno

Dati i token `[t1, t2, t3, t4]`:

- Input: `[t1, t2, t3]`
- Target: `[t2, t3, t4]`

Per ogni posizione `i`, calcola `-log P(target_i | inputs[:i+1])`. Somma. È la cross-entropy dell'intera sequenza.

Ogni transformer LM di cui hai sentito parlare viene addestrato con questa loss. Pre-training, fine-tuning, SFT: stessa loss, dati diversi.

### Strategie di decodifica

Dopo l'addestramento, le scelte di campionamento contano più di quanto si pensi.

| Metodo | Cosa fa | Quando usarlo |
|--------|---------|---------------|
| Greedy | Argmax a ogni passo | Compiti deterministici, completamento di codice |
| Temperature | Dividi i logit per T, poi campiona | Compiti creativi, T più alta = più diversità |
| Top-k | Campiona solo dai top-k token | Elimina le code a bassa probabilità |
| Top-p (nucleus) | Campiona dal più piccolo insieme con probabilità cumulativa ≥ p | Default dal 2020; si adatta alla forma della distribuzione |
| Min-p | Tieni i token con `p > min_p * max_p` | Dal 2024; scarta le code lunghe meglio di top-p |
| Speculative decoding | Un modello draft propone N token, il modello grande li verifica | Latenza ridotta di 2–3× a pari qualità |

Nel 2026, min-p con temperature 0.7 è un default ragionevole per i modelli open-weights. Lo speculative decoding è il minimo indispensabile per qualsiasi stack di inferenza in produzione.

### Cosa ha fatto funzionare la "ricetta GPT"

1. **Decoder-only.** Nessun overhead dell'encoder. Un solo passaggio di attenzione + FFN per layer.
2. **Scaling.** 124M → 1.5B → 175B → migliaia di miliardi. Le scaling law di Chinchilla (Lezione 13) ti dicono come spendere il calcolo.
3. **In-context learning.** È emerso intorno ai 6B–13B. Il modello sa seguire esempi few-shot senza fine-tuning.
4. **RLHF.** Il post-training sulle preferenze umane ha trasformato il testo grezzo del pretraining in assistenti di chat.
5. **Pre-norm + RoPE + SwiGLU.** Addestramento stabile su larga scala.

L'architettura di base non è cambiata molto dai tempi di GPT-2. Tutto ciò che c'è di interessante è successo nei dati, nella scala e nel post-training.

```figure
causal-mask
```

## Costruiscilo

### Passo 1: la maschera causale

Vedi `code/main.py`. Una riga sola:

```python
def causal_mask(n):
    return [[0.0 if j <= i else float("-inf") for j in range(n)] for i in range(n)]
```

Sommala agli score di attenzione prima della softmax. Questo è l'intero meccanismo.

### Passo 2: un modello GPT-like a 2 layer

Impila due blocchi decoder (self-attention mascherata + FFN, senza cross-attention). Aggiungi un embedding dei token, una codifica posizionale e un unembedding (legato alla matrice di embedding dei token, un trucco standard dai tempi di GPT-2).

### Passo 3: predizione del token successivo, end-to-end

Su un vocabolario giocattolo di 20 token, produci i logit a ogni posizione. Calcola la loss di cross-entropy rispetto al target con shift di uno. Nessun gradiente: è un controllo di coerenza sul forward pass.

### Passo 4: campionamento

Implementa greedy, temperature, top-k, top-p, min-p. Esegui ciascuno su un prompt fisso e confronta gli output. Una funzione di campionamento sono 10 righe.

## Usalo

PyTorch, idioma del 2026:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")

prompt = "Attention is all you need because"
inputs = tok(prompt, return_tensors="pt")
out = model.generate(
    **inputs,
    max_new_tokens=64,
    temperature=0.7,
    top_p=0.9,
    do_sample=True,
)
print(tok.decode(out[0]))
```

Sotto il cofano, `generate()` esegue il forward pass, estrae i logit dell'ultima posizione, campiona il token successivo, lo aggiunge in coda e ripete. Ogni stack di inferenza LLM in produzione (vLLM, TensorRT-LLM, llama.cpp, Ollama, MLX) implementa lo stesso ciclo con forti ottimizzazioni: prefill in batch, continuous batching, paging della KV cache, speculative decoding.

**GPT contro BERT, una riga ciascuno:** GPT predice $P(x_t \mid x_{<t})$. BERT predice $P(x_{\text{masked}} \mid x_{\text{unmasked}})$. È la loss a determinare se il modello sa generare.

## Mettilo in produzione

Vedi `outputs/skill-sampling-tuner.md`. La skill sceglie i parametri di campionamento per un nuovo compito di generazione e segnala quando è necessaria una decodifica deterministica.

## Esercizi

1. **Facile.** Esegui `code/main.py` e verifica che la matrice di attenzione causale sia triangolare inferiore dopo la softmax. Controllo a campione: la riga 3 deve avere pesi solo nelle colonne 0–3.
2. **Medio.** Implementa la beam search con ampiezza 4. Confronta la perplexity di beam-4 e di greedy su 10 prompt brevi. Beam vince sempre? (Suggerimento: di solito sì per la traduzione, non per la chat aperta.)
3. **Difficile.** Implementa lo speculative decoding: usa un piccolo modello a 2 layer come draft e un modello a 6 layer come verificatore. Misura lo speedup in tempo reale su 100 completamenti di lunghezza 64. Conferma che gli output coincidano con quelli del greedy del verificatore.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| Causal mask | "Il triangolo" | Matrice triangolare superiore di `-inf` sommata agli score di attenzione, così la posizione `i` vede solo le posizioni `≤ i`. |
| Next-token prediction | "La loss" | Cross-entropy tra la distribuzione del modello e il vero token successivo, a ogni posizione. |
| Autoregressive | "Genera uno alla volta" | Rimetti l'output in input; il parallelismo c'è solo in addestramento, non in generazione. |
| Logits | "Score pre-softmax" | Output grezzo della LM head prima della softmax; il campionamento avviene su questi. |
| Temperature | "Manopola della creatività" | Dividi i logit per $T$; $T \to 0$ = greedy, $T \to \infty$ = uniforme. |
| Top-p | "Nucleus sampling" | Tronca la distribuzione al più piccolo insieme con somma $\ge p$; campiona da ciò che resta. |
| Min-p | "Meglio di top-p" | Tieni i token con `p ≥ min_p × max_p`; adatta la soglia alla nitidezza della distribuzione. |
| Speculative decoding | "Draft + verifica" | Un modello economico propone N token; il modello grande li verifica in parallelo. |
| Teacher forcing | "Trucco di addestramento" | In addestramento, dai in input il vero token precedente, non la predizione del modello. Standard per ogni LM seq2seq. |

## Letture consigliate

- [Radford et al. (2018). Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) — GPT-1.
- [Radford et al. (2019). Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — GPT-2.
- [Brown et al. (2020). Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) — GPT-3 e in-context learning.
- [Leviathan, Kalman, Matias (2023). Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — il paper sullo speculative decoding.
- [HuggingFace `modeling_llama.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py) — codice di riferimento canonico per i causal LM.
