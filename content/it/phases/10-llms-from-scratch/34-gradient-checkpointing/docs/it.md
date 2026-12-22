# Gradient Checkpointing e ricalcolo delle attivazioni

> Il gradient checkpointing è una tecnica di addestramento che risparmia memoria tenendo solo alcune attivazioni intermedie durante il forward pass e ricalcolando le altre durante la backpropagation. In questa lezione lo costruisci in NumPy, con un modello di costo e uno stimatore di memoria, e capisci quali segmenti vale la pena ricalcolare. La backprop conserva ogni attivazione intermedia. A 70B parametri e 128K di contesto sono 3 TB di attivazioni per rank. Il checkpointing scambia FLOP con memoria: ricalcola invece di salvare. La domanda è quali segmenti scartare, e la risposta non è "tutti".

**Type:** Build
**Languages:** Python (with numpy, optional torch)
**Prerequisites:** Phase 10 Lesson 04 (Pre-Training Mini-GPT), Phase 10 Lesson 05 (Scaling & Distributed)
**Time:** ~70 minutes

## Il problema

Addestrare un transformer significa memorizzare, per ogni layer, gli input di ogni operazione che viene derivata nel backward: gli input dell'attenzione, le proiezioni Q/K/V, l'output del softmax, gli input della FFN, gli output delle norm e il residual stream. Per un layer con dimensione nascosta `d`, lunghezza di sequenza `L`, batch `B`, sono dell'ordine di `12 * B * L * d` float per layer.

Per `d=8192, L=8192, B=1`, sono circa 805M di valori, ovvero 1.6 GB/layer in BF16. Un modello a 64 layer ha circa 103 GB di attivazioni, e questo prima di moltiplicare per la dimensione del microbatch, prima di aggiungere gli intermedi del softmax dell'attenzione (`L^2` per head) e prima di considerare le copie parziali del tensor-parallel.

Il conto a due facce: pesi in BF16 più stato dell'ottimizzatore possono stare in 80GB, ma le attivazioni ti fanno sforare. Il gradient checkpointing (detto anche activation recomputation) è la soluzione standard. Scarta la maggior parte delle attivazioni; rifai il forward durante il backward per riaverle. Costo: FLOP extra. Beneficio: la memoria scende nel rapporto tra segmenti di checkpoint e layer totali.

Fatto in modo ingenuo, il checkpointing costa circa il 33% di FLOP del forward pass in più per ogni passo. Fatto bene, con il checkpointing selettivo secondo la "selezione intelligente" di Korthikanti et al., risparmi 5x di memoria con meno del 5% di overhead di FLOP. E con matmul FP8, offload FSDP e MoE con expert parallelism la cosa conta davvero: non puoi permetterti né la memoria né il calcolo sprecato.

## Il concetto

### Di cosa ha davvero bisogno il backward

`output = layer(input)`. Il backward vuole `grad_input` e `grad_params`. Per calcolarli gli servono:

- `input` (per calcolare `grad_params = input.T @ grad_output` nei layer lineari)
- alcuni intermedi per le derivate delle attivazioni (la derivata di ReLU/GELU/softmax dipende dal valore dell'attivazione)

Il forward pass li memorizza automaticamente nel grafo autograd. Ogni `tensor.retain_grad()` e ogni operazione che ha bisogno del proprio input trattiene un riferimento.

### Checkpointing completo ingenuo

Dividi la rete in `N` segmenti. Durante il forward, memorizza solo l'*input* di ogni segmento. Quando il backward ha bisogno degli intermedi, riesegui il forward pass del segmento per materializzarli, poi deriva.

Esempio: transformer a 32 layer diviso in 32 segmenti da 1 layer ciascuno.

- Memoria: 32 input di layer (piccoli) contro 32 * (volume di attivazioni per layer) (enorme).
- Calcolo extra: 1 forward extra per segmento, cioè ~33% di FLOP del forward in più in totale (dato che il backward costa 2x il forward, il passo completo passa a 1 + 1 + 2 = 4 unità invece di 1 + 2 = 3).

È la ricetta originale di Chen et al. 2016: un checkpoint ogni `sqrt(L)` layer per bilanciare memoria e calcolo. Per $L=64$, sono 8 checkpoint.

### Checkpointing selettivo (Korthikanti 2022)

Non tutte le attivazioni costano uguale. L'output del softmax dell'attenzione è `B*L*L*heads` e cresce *quadraticamente* con la lunghezza della sequenza. L'attivazione nascosta della FFN è `B*L*4d` e cresce linearmente. Per sequenze lunghe domina il softmax.

Il checkpointing selettivo tiene le attivazioni economiche da memorizzare (proiezioni lineari, residui) e ricalcola solo quelle costose (attenzione). Paghi pochissimi FLOP per ricalcolare, ma risparmi la memoria $O(L^2)$.

Megatron-Core lo implementa come ricalcolo delle attivazioni "selective". Usato nella maggior parte delle esecuzioni di addestramento di frontiera dal 2024 in poi.

### Offload

Alternativa al ricalcolo: spedire le attivazioni alla RAM della CPU tra forward e backward. Richiede banda PCIe; è vantaggioso quando la banda inutilizzata supera il costo della rematerializzazione. Le strategie miste sono comuni: checkpoint su alcuni layer, offload su altri.

FSDP2 offre l'offload come opzione di prima classe. L'offload dà il meglio quando la GPU è limitata dalla memoria ma il trasferimento CPU-GPU ha margine.

### Modello del costo di ricalcolo

FLOP per passo con checkpointing ingenuo ogni `k` layer su `L`:

```
flops_fwd_normal = L * f_layer
flops_bwd_normal = 2 * L * f_layer
flops_total_normal = 3 * L * f_layer

flops_fwd_ckpt = L * f_layer
flops_recompute = L * f_layer  # one extra forward per layer in the segment
flops_bwd_ckpt = 2 * L * f_layer
flops_total_ckpt = 4 * L * f_layer
overhead = 4 / 3 - 1 = 0.33 = 33%
```

Con il checkpointing selettivo ricalcoli solo il kernel di attenzione, non l'intero layer:

```
flops_recompute_selective = L * f_attention ~= L * f_layer * 0.15
overhead_selective = (3 + 0.15) / 3 - 1 = 0.05 = 5%
```

### Modello del risparmio di memoria

Volume di attivazioni per layer: `A`. Per `L` layer, memoria totale delle attivazioni: `L * A`.

Checkpoint completo (segmento di dimensione 1): memorizza solo `L * input_volume` (~`L * 1/10 A` per un transformer standard). Risparmia ~`9 * L * A * 1/10`.

Checkpoint ogni `k` layer: memorizza `L/k * A` più il contenuto di `k-1` layer all'interno del segmento attivo.

A `k = sqrt(L)`, sia la memoria sia il costo di ricalcolo scalano con `sqrt(L)`: il compromesso ottimale per layer a costo uniforme.

### Quando non fare checkpointing

- I layer più interni di uno stadio di pipeline già in corso. Devono comunque finire.
- Il primo e l'ultimo layer, se dominano il calcolo dello stadio (raro nei transformer).
- I kernel di attenzione che già usano FlashAttention: Flash ricalcola già il softmax rapidamente, quindi un ulteriore checkpointing a livello di layer aggiunge poco.

### Pattern di implementazione

1. **Function wrapper:** avvolgi un segmento in `torch.utils.checkpoint.checkpoint(fn, input)`. PyTorch memorizza solo `input` e ricalcola tutto il resto nel backward.

2. **Basato su decorator:** etichetta i layer come checkpointabili; il trainer decide al momento della config quali segmenti avvolgere.

3. **Ricalcolo esplicito manuale:** scrivi tu stesso il backward, chiamando un `recompute_forward` personalizzato che duplica il forward con l'input memorizzato.

Tutti e tre danno lo stesso risultato funzionale. I wrapper sono l'idioma standard.

### Interazione con TP / PP / FP8

- **Tensor parallel:** gli input dei checkpoint devono essere raccolti (gather) o ridistribuiti (rescatter) durante il ricalcolo; gestisci il costo di comunicazione.
- **Pipeline parallel:** il pattern tipico è fare checkpoint del forward di ogni stadio di pipeline, così i microbatch in ordine inverso possono riusare la memoria delle attivazioni.
- **Ricalcolo FP8:** le storie di amax aggiornate durante il ricalcolo devono coincidere con quelle del forward originale, altrimenti la scala FP8 deriva. La maggior parte dei framework fa uno snapshot della scala.

```figure
activation-recompute
```

## Costruiscilo

### Passo 1: un modello giocattolo con segmenti

```python
import numpy as np


def linear_forward(x, w, b):
    return x @ w + b


def relu(x):
    return np.maximum(x, 0)


def layer_forward(x, w1, b1, w2, b2):
    h = relu(linear_forward(x, w1, b1))
    return linear_forward(h, w2, b2)


def model_forward(x, params):
    activations = [x]
    h = x
    for w1, b1, w2, b2 in params:
        h = layer_forward(h, w1, b1, w2, b2)
        activations.append(h)
    return h, activations
```

### Passo 2: backward ingenuo che richiede tutte le attivazioni

```python
def model_backward(grad_output, activations, params):
    grads = [None] * len(params)
    g = grad_output
    for i in range(len(params) - 1, -1, -1):
        w1, b1, w2, b2 = params[i]
        x_in = activations[i]
        h_pre = linear_forward(x_in, w1, b1)
        h = relu(h_pre)
        gh = g @ w2.T
        gw2 = h.T @ g
        gb2 = g.sum(axis=0)
        g_pre = gh * (h_pre > 0)
        gx = g_pre @ w1.T
        gw1 = x_in.T @ g_pre
        gb1 = g_pre.sum(axis=0)
        grads[i] = (gw1, gb1, gw2, gb2)
        g = gx
    return g, grads
```

### Passo 3: memoria con checkpoint ogni k

```python
def model_forward_checkpointed(x, params, k=4):
    saved_inputs = [x]
    h = x
    for i, (w1, b1, w2, b2) in enumerate(params):
        h = layer_forward(h, w1, b1, w2, b2)
        if (i + 1) % k == 0:
            saved_inputs.append(h)
    return h, saved_inputs


def model_backward_checkpointed(grad_output, saved_inputs, params, k=4):
    grads = [None] * len(params)
    g = grad_output
    segments = [(j * k, min((j + 1) * k, len(params))) for j in range(len(saved_inputs))]
    for seg_idx in range(len(saved_inputs) - 1, -1, -1):
        start, end = segments[seg_idx]
        if start >= end:
            continue
        x_in = saved_inputs[seg_idx]
        _, seg_acts = model_forward(x_in, params[start:end])
        g, seg_grads = model_backward(g, seg_acts, params[start:end])
        for j, gr in enumerate(seg_grads):
            grads[start + j] = gr
    return g, grads
```

### Passo 4: modello di costo

```python
def checkpoint_cost(n_layers, segment_size, flops_per_layer=1.0):
    fwd = n_layers * flops_per_layer
    recompute = n_layers * flops_per_layer
    bwd = 2 * n_layers * flops_per_layer
    return {
        "fwd": fwd,
        "recompute": recompute,
        "bwd": bwd,
        "total": fwd + recompute + bwd,
        "overhead_vs_no_ckpt": (fwd + recompute + bwd) / (fwd + bwd) - 1.0,
    }


def selective_checkpoint_cost(n_layers, attention_fraction=0.15,
                              flops_per_layer=1.0):
    fwd = n_layers * flops_per_layer
    recompute = n_layers * attention_fraction * flops_per_layer
    bwd = 2 * n_layers * flops_per_layer
    return {
        "fwd": fwd,
        "recompute": recompute,
        "bwd": bwd,
        "total": fwd + recompute + bwd,
        "overhead_vs_no_ckpt": (fwd + recompute + bwd) / (fwd + bwd) - 1.0,
    }
```

### Passo 5: stimatore di memoria

```python
def activation_memory_mb(n_layers, hidden=8192, seq=8192,
                        batch=1, bytes_per_value=2):
    per_layer = 12 * batch * seq * hidden * bytes_per_value
    return n_layers * per_layer / 1e6


def memory_after_checkpoint(n_layers, segment_size, hidden=8192,
                           seq=8192, batch=1, bytes_per_value=2):
    n_seg = max(1, n_layers // segment_size)
    saved = (n_seg + segment_size) * 1 * batch * seq * hidden * bytes_per_value
    return saved / 1e6
```

### Passo 6: dimensione ottimale del segmento

```python
def optimal_segment(n_layers):
    return int(round(np.sqrt(n_layers)))
```

### Passo 7: decisione di checkpoint selettivo

```python
def should_recompute(layer_type, activation_bytes, recompute_flops_ratio):
    if layer_type == "attention" and activation_bytes > 100 * 1e6:
        return True
    if layer_type == "ffn" and activation_bytes > 500 * 1e6:
        return recompute_flops_ratio < 0.1
    return False
```

## Usalo

- **torch.utils.checkpoint**: `from torch.utils.checkpoint import checkpoint` — il wrapper canonico in PyTorch. Avvolge una funzione; memorizza solo gli input, ricalcola nel backward.
- **Ricalcolo delle attivazioni di Megatron-Core**: supporta le modalità `selective`, `full` e `block`. Standard nell'addestramento di frontiera dal 2024 in poi.
- **Offload FSDP2**: `module.to_empty(device="cpu")` con `offload_policy` in FSDP2 sposta le attivazioni sulla CPU invece di ricalcolarle.
- **DeepSpeed ZeRO-Offload**: offload su CPU di stati dell'ottimizzatore e attivazioni, a complemento del checkpointing.

## Mettilo in produzione

Questa lezione produce `outputs/prompt-activation-recompute-policy.md`: un prompt che prende la config del tuo modello (layer, hidden, seq, batch) e la memoria GPU disponibile ed emette una policy di ricalcolo per layer (none / selective / full / offload).

## Esercizi

1. Verifica la correttezza. Esegui `model_forward` + `model_backward` (attivazioni complete) contro `model_forward_checkpointed` + `model_backward_checkpointed` (segmenti). I gradienti dei parametri devono essere identici alla precisione di macchina.

2. Fai variare la dimensione del segmento `k` da 1 a `L`. Traccia l'overhead di FLOP e la memoria. Trova il ginocchio della curva.

3. Implementa il checkpointing selettivo: memorizza l'input del modulo di attenzione ma non i suoi intermedi. Misura l'overhead di FLOP rispetto al checkpointing a layer intero per un modello a 32 layer con seq=8192.

4. Aggiungi l'offload. Salva gli input dei segmenti in un "buffer CPU" simulato (una lista separata). Misura la "banda PCIe" come byte/tempo e trova il punto di pareggio tra offload e ricalcolo.

5. Fai il benchmark di un vero transformer PyTorch con e senza `torch.utils.checkpoint`. Misura la memoria (tramite `torch.cuda.max_memory_allocated`) e il tempo per passo.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Gradient checkpointing | "Risparmia memoria rifacendo il forward" | Memorizza solo gli input dei segmenti; ricalcola gli intermedi durante il backward per ottenere i tensori di supporto del gradiente |
| Activation recomputation | "Uguale al checkpointing" | Il nome in stile HPC per la stessa tecnica |
| Dimensione del segmento (k) | "Quanti layer per checkpoint" | Numero di layer i cui intermedi vengono scartati e rimaterializzati insieme |
| Checkpointing selettivo | "Il trucco di Korthikanti" | Ricalcola solo le attivazioni costose da memorizzare (softmax dell'attenzione); tiene quelle economiche |
| Checkpointing completo | "La versione ingenua" | Ricalcola gli intermedi di ogni layer in ogni segmento |
| Block checkpointing | "A grana grossa" | Checkpoint di interi blocchi transformer; la granularità più grande |
| Overhead di FLOP | "La tassa sul calcolo" | FLOP extra per passo = (FLOP di ricalcolo) / (FLOP di fwd + bwd); 33% ingenuo, 5% selettivo |
| Activation offload | "Spediscile alla CPU" | Sposta le attivazioni nella RAM della CPU tra forward e backward; alternativa al ricalcolo |
| Regola sqrt-L | "L'ottimo classico" | Per layer a costo uniforme, la spaziatura ottimale dei checkpoint è di $\sqrt{L}$ layer |
| Volume del softmax dell'attenzione | "Il problema O(L^2)" | $L^2 \cdot \text{heads} \cdot \text{batch}$ float; domina la memoria delle attivazioni a contesti lunghi |

## Letture consigliate

- [Chen et al., 2016 -- "Training Deep Nets with Sublinear Memory Cost"](https://arxiv.org/abs/1604.06174) -- il paper originale che ha formalizzato il gradient checkpointing
- [Korthikanti et al., 2022 -- "Reducing Activation Recomputation in Large Transformer Models"](https://arxiv.org/abs/2205.05198) -- ricalcolo selettivo delle attivazioni e analisi formale dei costi
- [Pudipeddi et al., 2020 -- "Training Large Neural Networks with Constant Memory using a New Execution Algorithm"](https://arxiv.org/abs/2002.05645) -- approccio alternativo a memoria costante tramite rematerializzazione in reverse-mode
- [Ren et al., 2021 -- "ZeRO-Offload: Democratizing Billion-Scale Model Training"](https://arxiv.org/abs/2101.06840) -- offload delle attivazioni su larga scala
- [PyTorch torch.utils.checkpoint docs](https://pytorch.org/docs/stable/checkpoint.html) -- l'API standard
- [Megatron Bridge activation recomputation documentation](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/activation-recomputation.html) -- modalità selective, full e block
