# Scaling: addestramento distribuito, FSDP, DeepSpeed

> Il tuo modello da 124M è stato addestrato su una sola GPU. Ora prova con 7 miliardi di parametri. Il modello non entra in memoria. I dati richiedono settimane su una singola macchina. L'addestramento distribuito non è facoltativo su questa scala. È l'unica strada.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 10, Lesson 04 (Pre-Training a Mini GPT)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Spiegare i tre tipi di parallelismo (dati, tensori, pipeline) e quando ciascuno è necessario in base alla dimensione del modello e del cluster
- Implementare l'addestramento data-parallel con PyTorch DDP, sincronizzando i gradienti su più GPU
- Calcolare il budget di memoria per una data dimensione del modello (pesi + stati dell'optimizer + gradienti + attivazioni) per determinare l'hardware minimo
- Configurare gli stadi FSDP o DeepSpeed ZeRO per suddividere gli stati del modello tra le GPU e far stare modelli che superano la memoria di una singola GPU

## Il problema

Un modello da 7B parametri in FP16 richiede 14GB solo per i pesi. L'optimizer Adam conserva altre due copie di ogni parametro (le stime del primo e del secondo momento). Sono altri 28GB. I gradienti durante la backpropagation ne aggiungono altri 14GB. Sei a 56GB prima ancora di salvare una singola attivazione.

Una NVIDIA A100 ha 80GB di memoria.

56GB su 80GB sono occupati. Restano 24GB per le attivazioni, cioè i valori intermedi calcolati durante il forward pass che devono restare in memoria per la backpropagation. Per una sequenza di 2048 token con un modello a 4096 dimensioni, le attivazioni di un singolo layer usano circa 64MB. Con 32 layer servono 2GB per campione. Un batch size di 8 richiede 16GB. Ne hai 24GB. Un batch size di 12 fa esplodere la memoria.

Ora prova con 70B parametri. I soli pesi: 140GB in FP16. Non entrano in una GPU. Servono almeno 2 A100 (2 x 80GB = 160GB) solo per contenere i pesi. Aggiungi stati dell'optimizer e gradienti e ne servono molte di più: almeno 3 GPU, e in pratica 8-16 a seconda della strategia di sharding.

Llama 3 405B è stato addestrato su 16,384 GPU NVIDIA H100. L'addestramento è costato circa 100 milioni di dollari di calcolo. DeepSeek V3 ha addestrato un modello paragonabile per circa 5.6 milioni di dollari, grazie a scelte intelligenti sull'architettura (il Mixture of Experts fa sì che per ogni token si attivi solo una frazione dei parametri) e sull'efficienza dell'addestramento.

Questa lezione presenta le quattro strategie che rendono possibile l'addestramento su larga scala: parallelismo dei dati, parallelismo dei tensori, parallelismo di pipeline e parallelismo dei dati completamente suddiviso (fully sharded). Simulerai ognuna in Python puro per capirne i meccanismi prima ancora di toccare un framework di addestramento distribuito.

## Il concetto

### Perché serve la distribuzione

Ecco il calcolo della memoria per modelli reali. Ogni numero è calcolato, non stimato.

| Modello | Parametri | Pesi (FP16) | Stati di Adam | Gradienti (FP16) | Totale (senza attivazioni) |
|-------|--------|----------------|-------------|------------------|----------------------|
| GPT-2 Small | 124M | 248 MB | 992 MB | 248 MB | 1.5 GB |
| Llama 3 8B | 8B | 16 GB | 64 GB | 16 GB | 96 GB |
| Llama 3 70B | 70B | 140 GB | 560 GB | 140 GB | 840 GB |
| Llama 3 405B | 405B | 810 GB | 3,240 GB | 810 GB | 4,860 GB |

La colonna "Stati di Adam" è quella che pesa di più. Adam conserva una media mobile (m) e una varianza mobile (v) per ogni parametro, entrambe in FP32. Per un modello da 70B sono 70B x 4 byte x 2 = 560GB. Il solo optimizer richiede sette A100.

Una singola H100 ha 80GB. Llama 3 405B richiede almeno 61 H100 per contenere pesi, optimizer e gradienti. Aggiungi le attivazioni e il numero cresce ancora. Meta ha usato 16,384 GPU non perché volesse, ma perché doveva.

### Parallelismo dei dati

La strategia distribuita più semplice. Copia l'intero modello su N GPU. Dividi ogni batch di addestramento in N parti uguali. Ogni GPU esegue un forward e un backward pass sulla sua porzione di dati. Dopo il backward pass, fai la media dei gradienti su tutte le GPU. Ogni GPU aggiorna la propria copia dei pesi con gli stessi gradienti mediati, mantenendo tutte le copie sincronizzate.

**Il lato buono:** scalabilità lineare del throughput. N GPU elaborano N volte più dati per passo. La comunicazione si limita alla media dei gradienti, che si sovrappone al calcolo.

**Il lato cattivo:** ogni GPU conserva una copia completa del modello, degli stati dell'optimizer e dei gradienti. Per un modello da 70B, ogni GPU ha bisogno di 840GB. Il parallelismo dei dati non riduce in alcun modo la memoria per GPU. Riduce solo il tempo di addestramento.

**La matematica:** batch size effettivo = per_gpu_batch_size x N. Con N=64 GPU e un batch per GPU di 16, il batch effettivo è 1,024. Llama 3 ha usato un batch size effettivo di 16 milioni di token per passo.

```mermaid
graph TD
    subgraph DataParallel["Data Parallelism (N=4 GPUs)"]
        B["Full Batch\n(1024 samples)"] --> S["Split"]
        S --> G1["GPU 1\nFull Model Copy\n256 samples"]
        S --> G2["GPU 2\nFull Model Copy\n256 samples"]
        S --> G3["GPU 3\nFull Model Copy\n256 samples"]
        S --> G4["GPU 4\nFull Model Copy\n256 samples"]
        G1 --> AR["AllReduce\nAverage Gradients"]
        G2 --> AR
        G3 --> AR
        G4 --> AR
        AR --> U["Update\n(identical on all GPUs)"]
    end

    style B fill:#1a1a2e,stroke:#e94560,color:#fff
    style G1 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style G2 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style G3 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style G4 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style AR fill:#1a1a2e,stroke:#51cf66,color:#fff
    style U fill:#1a1a2e,stroke:#51cf66,color:#fff
```

### Parallelismo dei tensori

Dividi i singoli layer tra le GPU. Una singola moltiplicazione di matrici viene ripartita tra le GPU, e ciascuna calcola una parte del risultato.

Considera una matrice di pesi di forma (8192, 8192) in un layer feedforward. Con parallelismo dei tensori a 4 vie, ogni GPU conserva una porzione (shard) di forma (8192, 2048). Ogni GPU moltiplica l'input per il proprio shard e produce un risultato parziale. I risultati parziali vengono combinati (tramite all-reduce o all-gather) per ottenere l'output completo.

**Il lato buono:** riduce la memoria per GPU dei pesi del modello. Un modello da 70B diviso su 8 GPU significa che ogni GPU conserva pesi per circa 8.75B parametri.

**Il lato cattivo:** richiede una comunicazione veloce tra le GPU dopo ogni layer. L'all-reduce dopo ogni matmul aggiunge latenza. Funziona bene con NVLink (900 GB/s tra GPU dello stesso nodo) ma male tra nodi collegati con InfiniBand (400 Gb/s, circa 50 GB/s). Il parallelismo dei tensori è quasi sempre limitato a un singolo nodo (8 GPU).

**Uso reale:** Megatron-LM è stato il pioniere del parallelismo dei tensori. Llama 3 405B usa un parallelismo dei tensori a 8 vie all'interno di ogni nodo.

### Parallelismo di pipeline

Dividi il modello per layer. La GPU 1 esegue i layer 1-8. La GPU 2 esegue i layer 9-16. La GPU 3 esegue i layer 17-24. La GPU 4 esegue i layer 25-32. I dati attraversano la pipeline: la GPU 1 calcola i suoi layer e invia le attivazioni alla GPU 2, che calcola i suoi layer e invia alla GPU 3, e così via.

**Il lato buono:** comunicazione minima tra le GPU: solo le attivazioni ai confini tra i layer, che sono piccole rispetto a gradienti o pesi. Funziona anche tra nodi diversi perché i requisiti di banda sono bassi.

**Il lato cattivo:** le bolle della pipeline (pipeline bubble). Mentre la GPU 4 calcola il forward pass sul micro-batch 1, le GPU 1, 2 e 3 sono ferme (hanno già inoltrato la loro parte). Durante il backward pass lo schema si inverte. Con una pipeline ingenua, l'utilizzo delle GPU è solo 1/N per N stadi di pipeline.

**GPipe e PipeDream** risolvono il problema delle bolle dividendo il batch in micro-batch. La GPU 1 inizia il micro-batch 2 appena finisce di inoltrare il micro-batch 1. Così il calcolo si sovrappone tra gli stadi della pipeline. Con M micro-batch e N stadi, la frazione di bolla scende a (N-1)/M. Con M=16 micro-batch e N=4 stadi la bolla è 3/16 = 18.75% di tempo inattivo.

### FSDP: Fully Sharded Data Parallel

FSDP combina la scalabilità del parallelismo dei dati con l'efficienza di memoria dello sharding. Invece di avere in ogni GPU una copia completa del modello, ogni GPU conserva solo 1/N dei parametri, dei gradienti e degli stati dell'optimizer.

Prima del forward pass di un layer, FSDP esegue un **all-gather** per raccogliere i parametri completi da tutte le GPU nella memoria di ciascuna GPU. Dopo il forward pass, ogni GPU scarta i parametri non locali. Durante il backward, l'all-gather viene eseguito di nuovo per ricostruire i parametri necessari al calcolo del gradiente. Dopo il backward pass, un **reduce-scatter** distribuisce gli shard dei gradienti, così ogni GPU conserva solo 1/N dei gradienti.

**Il calcolo per un modello da 70B su 8 GPU:**

| Componente | Senza FSDP | Con FSDP |
|-----------|-------------|-----------|
| Pesi (FP16) | 140 GB per GPU | 17.5 GB per GPU |
| Stati di Adam (FP32) | 560 GB per GPU | 70 GB per GPU |
| Gradienti (FP16) | 140 GB per GPU | 17.5 GB per GPU |
| **Totale** | **840 GB per GPU** | **105 GB per GPU** |

Senza FSDP, non puoi far stare un modello da 70B su una singola GPU da 80GB. Con FSDP su 8 GPU, ogni GPU usa 105GB: aspetta, anche così non entra. Servono almeno 16 GPU per scendere sotto gli 80GB per GPU, oppure si combina FSDP con l'activation checkpointing (ricalcolare le attivazioni durante il backward invece di conservarle).

Il costo di comunicazione è più alto del semplice parallelismo dei dati, a causa dell'all-gather prima di ogni layer. Ma il risparmio di memoria rende possibili addestramenti prima impossibili.

```mermaid
graph TD
    subgraph FSDP["FSDP: Fully Sharded Data Parallel (4 GPUs)"]
        direction TB
        S["Model: 4 layers, sharded"]

        subgraph GPU1["GPU 1"]
            G1S["Shard: 1/4 params\n1/4 optimizer\n1/4 gradients"]
        end
        subgraph GPU2["GPU 2"]
            G2S["Shard: 1/4 params\n1/4 optimizer\n1/4 gradients"]
        end
        subgraph GPU3["GPU 3"]
            G3S["Shard: 1/4 params\n1/4 optimizer\n1/4 gradients"]
        end
        subgraph GPU4["GPU 4"]
            G4S["Shard: 1/4 params\n1/4 optimizer\n1/4 gradients"]
        end

        AG["All-Gather\n(reconstruct full params\nbefore each layer)"]
        FW["Forward Pass\n(full params temporarily)"]
        RS["Reduce-Scatter\n(distribute gradient shards\nafter backward)"]

        S --> GPU1
        S --> GPU2
        S --> GPU3
        S --> GPU4
        GPU1 --> AG
        GPU2 --> AG
        GPU3 --> AG
        GPU4 --> AG
        AG --> FW
        FW --> RS
    end

    style G1S fill:#1a1a2e,stroke:#0f3460,color:#fff
    style G2S fill:#1a1a2e,stroke:#0f3460,color:#fff
    style G3S fill:#1a1a2e,stroke:#0f3460,color:#fff
    style G4S fill:#1a1a2e,stroke:#0f3460,color:#fff
    style AG fill:#1a1a2e,stroke:#e94560,color:#fff
    style FW fill:#1a1a2e,stroke:#51cf66,color:#fff
    style RS fill:#1a1a2e,stroke:#e94560,color:#fff
```

### DeepSpeed ZeRO

ZeRO (Zero Redundancy Optimizer) di DeepSpeed è concettualmente identico a FSDP, ma è stato sviluppato in modo indipendente da Microsoft. Definisce tre stadi, ciascuno con uno sharding più aggressivo:

| Stadio | Cosa suddivide | Risparmio di memoria | Comunicazione |
|-------|--------|---------------|---------------|
| ZeRO-1 | Solo gli stati dell'optimizer | riduzione di ~4x | Come il data parallel |
| ZeRO-2 | + Gradienti | riduzione di ~8x | Leggermente maggiore |
| ZeRO-3 | + Parametri | riduzione di ~Nx (N GPU) | All-gather per layer |

ZeRO-3 equivale a FSDP. Il nome è diverso, il meccanismo è lo stesso. PyTorch ha aggiunto FSDP come implementazione nativa dopo che DeepSpeed aveva dimostrato il concetto.

DeepSpeed ha introdotto anche ZeRO-Offload (spostare gli stati dell'optimizer nella RAM della CPU, che costa meno ed è più ampia) e ZeRO-Infinity (spostarli su SSD NVMe). Questi approcci scambiano velocità di calcolo con capacità di memoria: le operazioni spostate sono più lente, ma liberano memoria sulla GPU.

### Addestramento a precisione mista

L'addestramento moderno usa più formati in virgola mobile contemporaneamente:

- **Forward pass**: FP16 o BF16 (16 bit). Metà della memoria di FP32. I matmul sono 2x più veloci sui tensor core.
- **Pesi master**: FP32 (32 bit). Mantenuti dall'optimizer per la precisione numerica durante gli aggiornamenti dei pesi.
- **Loss scaling**: moltiplica la loss per una costante grande prima del backward pass, per evitare che i gradienti FP16 vadano in underflow fino a zero. Dividi per la stessa costante prima del passo dell'optimizer.

BF16 (Brain Float 16) ha lo stesso intervallo di esponente di FP32 (8 bit di esponente) ma una precisione ridotta (7 bit di mantissa contro i 23 di FP32). Raramente richiede il loss scaling, perché può rappresentare lo stesso intervallo di valori. FP16 ha 5 bit di esponente e 10 di mantissa: può rappresentare valori più fini, ma va in overflow/underflow alle grandezze estreme.

Le TPU di Google usano BF16 in modo nativo. Le A100 e H100 di NVIDIA supportano sia FP16 sia BF16. L'industria è passata in gran parte a BF16 perché elimina i problemi del loss scaling.

**Confronto di memoria per un modello da 7B:**

| Precisione | Pesi | Optimizer | Gradienti | Totale |
|-----------|---------|-----------|-----------|-------|
| FP32 ovunque | 28 GB | 56 GB | 28 GB | 112 GB |
| Mista (BF16 + master FP32) | 14 GB | 56 GB | 14 GB | 84 GB |

La precisione mista fa risparmiare 28GB su questo modello. Gli stati dell'optimizer restano in FP32 in ogni caso: è lì che finisce la maggior parte della memoria.

### Megatron-LM e parallelismo 3D

Il vero addestramento su larga scala combina tutti e tre i parallelismi:

- **Parallelismo dei dati** tra gruppi di nodi (scala il batch size)
- **Parallelismo dei tensori** all'interno di un nodo (divide i layer su 8 GPU)
- **Parallelismo di pipeline** tra nodi (divide gruppi di layer tra le macchine)

Llama 3 405B su 16,384 H100:
- parallelismo dei tensori a 8 vie all'interno di ogni nodo (8 GPU per nodo)
- parallelismo di pipeline a 16 vie tra i nodi (16 stadi di pipeline)
- parallelismo dei dati a 128 vie sulla dimensione restante (16,384 / 8 / 16 = 128)

Questa scomposizione 3D (8 x 16 x 128 = 16,384) è il modo per scalare a migliaia di GPU. Ogni GPU vede uno shard di dati diverso (data parallel), conserva una fetta di ogni layer (tensor parallel) e calcola un insieme diverso di layer (pipeline parallel).

DeepSeek V3 ha seguito un approccio diverso. La sua architettura Mixture of Experts attiva solo 37B parametri su 671B per ogni token. Questo significa che ogni GPU deve calcolare (e conservare le attivazioni) solo per i parametri attivi. L'addestramento è avvenuto su 2,048 GPU H800, meno di 1/8 del numero di GPU di Meta, per 5.6M$ contro i circa 100M$ stimati per Meta.

```mermaid
graph TD
    subgraph ThreeD["3D Parallelism (Llama 3 405B)"]
        direction TB
        subgraph DP["Data Parallel (128-way)\nSplit batch across 128 groups"]
            subgraph PP["Pipeline Parallel (16-way)\nSplit layers across 16 stages"]
                subgraph TP["Tensor Parallel (8-way)\nSplit each layer across 8 GPUs"]
                    G1["GPU 1\nSlice of layers 1-N"]
                    G2["GPU 2\nSlice of layers 1-N"]
                    G8["GPU 8\nSlice of layers 1-N"]
                end
            end
        end
    end

    N1["Total: 8 x 16 x 128 = 16,384 GPUs"]

    style G1 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style G2 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style G8 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style N1 fill:#1a1a2e,stroke:#e94560,color:#fff
```

```figure
paged-kv-cache
```

## Costruiscilo

### Passo 1: simula il parallelismo dei dati

Dividi un batch tra GPU simulate. Ogni GPU calcola un forward pass sul proprio shard. Fai la media dei "gradienti" (li simuliamo con i valori di loss).

```python
import numpy as np

def simulate_data_parallelism(data, num_gpus, model_fn):
    batch_size = len(data)
    shard_size = batch_size // num_gpus
    remainder = batch_size % num_gpus

    gpu_losses = []
    gpu_gradients = []

    offset = 0
    for gpu_id in range(num_gpus):
        extra = 1 if gpu_id < remainder else 0
        shard = data[offset:offset + shard_size + extra]
        offset += shard_size + extra

        loss, grad = model_fn(shard)
        gpu_losses.append(loss)
        gpu_gradients.append(grad)

    avg_loss = np.mean(gpu_losses)
    avg_gradient = np.mean(gpu_gradients, axis=0)

    return avg_loss, avg_gradient
```

L'operazione di all-reduce (la media dei gradienti) è l'unica comunicazione nel parallelismo dei dati. In pratica usa la libreria NCCL sulle GPU NVIDIA, che implementa il ring all-reduce: ogni GPU invia 1/N dei suoi gradienti al vicino, riceve 1/N dall'altro vicino e, dopo N-1 passi, ogni GPU ha la media completa. Volume totale di comunicazione: 2 x gradient_size x (N-1)/N, che per N grande si avvicina a 2 volte la dimensione dei gradienti.

### Passo 2: simula il parallelismo dei tensori

Dividi una matrice di pesi tra le GPU. Ogni GPU calcola una moltiplicazione di matrici parziale. Combina i risultati.

```python
def simulate_tensor_parallelism(input_data, weight_matrix, num_gpus):
    d_in, d_out = weight_matrix.shape
    assert d_out % num_gpus == 0, f"d_out {d_out} not divisible by num_gpus {num_gpus}"
    shard_size = d_out // num_gpus

    partial_results = []
    for gpu_id in range(num_gpus):
        start = gpu_id * shard_size
        end = start + shard_size
        weight_shard = weight_matrix[:, start:end]

        partial = input_data @ weight_shard
        partial_results.append(partial)

    full_output = np.concatenate(partial_results, axis=-1)

    direct_output = input_data @ weight_matrix
    error = np.abs(full_output - direct_output).max()

    return full_output, error
```

L'errore dovrebbe essere esattamente zero (o l'epsilon di macchina). Il parallelismo dei tensori è matematicamente esatto: produce lo stesso risultato del calcolo del matmul completo su una sola GPU. La divisione avviene lungo la dimensione di output, quindi ogni GPU produce un blocco diverso di colonne e la concatenazione ricostruisce il risultato completo.

Per i layer lineari column-parallel (che dividono la dimensione di output) si concatena. Per quelli row-parallel (che dividono la dimensione di input) si somma. In una FFN di un transformer, il primo lineare (espansione) usa column-parallel e il secondo (contrazione) usa row-parallel. Così si evita un all-reduce tra i due layer.

### Passo 3: simula il parallelismo di pipeline

Dividi i layer di un modello tra GPU virtuali. Mostra il problema delle bolle, in cui gli stadi iniziali restano fermi mentre quelli successivi calcolano.

```python
def simulate_pipeline_parallelism(num_layers, num_stages, num_microbatches):
    layers_per_stage = num_layers // num_stages

    timeline = {}
    clock = 0

    for mb in range(num_microbatches):
        for stage in range(num_stages):
            start_time = max(
                timeline.get((stage, mb - 1, "fwd"), (0, 0))[1] if mb > 0 else 0,
                timeline.get((stage - 1, mb, "fwd"), (0, 0))[1] if stage > 0 else 0,
            )
            end_time = start_time + layers_per_stage
            timeline[(stage, mb, "fwd")] = (start_time, end_time)

    last_fwd_end = max(v[1] for v in timeline.values())

    for mb in range(num_microbatches - 1, -1, -1):
        for stage in range(num_stages - 1, -1, -1):
            deps = [last_fwd_end]
            if mb < num_microbatches - 1 and (stage, mb + 1, "bwd") in timeline:
                deps.append(timeline[(stage, mb + 1, "bwd")][1])
            if stage < num_stages - 1 and (stage + 1, mb, "bwd") in timeline:
                deps.append(timeline[(stage + 1, mb, "bwd")][1])
            start_time = max(deps)
            end_time = start_time + layers_per_stage
            timeline[(stage, mb, "bwd")] = (start_time, end_time)

    total_time = max(v[1] for v in timeline.values())
    compute_time = num_microbatches * num_stages * layers_per_stage * 2
    bubble_fraction = 1.0 - compute_time / (total_time * num_stages)

    return timeline, total_time, bubble_fraction
```

Con 4 stadi e 1 micro-batch, la frazione di bolla è 75%: tre GPU su quattro sono ferme in ogni momento. Con 16 micro-batch scende a circa 19%. Il prezzo per eliminare le bolle è la memoria: devi conservare contemporaneamente le attivazioni di tutti i micro-batch in volo.

### Passo 4: calcolatore di memoria

Calcola l'esatto fabbisogno di memoria per addestrare un modello di qualsiasi dimensione.

```python
def memory_calculator(
    params_billions,
    precision_bytes=2,
    optimizer="adam",
    num_gpus=1,
    sharding="none",
    sequence_length=2048,
    batch_size_per_gpu=1,
    hidden_dim=None,
    num_layers=None,
):
    params = params_billions * 1e9

    weight_memory = params * precision_bytes

    if optimizer == "adam":
        optimizer_memory = params * 4 * 2
    elif optimizer == "sgd":
        optimizer_memory = params * 4
    else:
        optimizer_memory = 0

    gradient_memory = params * precision_bytes

    total_no_activation = weight_memory + optimizer_memory + gradient_memory

    if hidden_dim and num_layers:
        activation_per_layer = (
            sequence_length * batch_size_per_gpu * hidden_dim * precision_bytes * 4
        )
        activation_memory = activation_per_layer * num_layers
    else:
        activation_memory = params * precision_bytes * 0.5

    if sharding == "fsdp" or sharding == "zero3":
        weight_memory /= num_gpus
        optimizer_memory /= num_gpus
        gradient_memory /= num_gpus
    elif sharding == "zero2":
        optimizer_memory /= num_gpus
        gradient_memory /= num_gpus
    elif sharding == "zero1":
        optimizer_memory /= num_gpus

    per_gpu_total = weight_memory + optimizer_memory + gradient_memory + activation_memory

    return {
        "params_billions": params_billions,
        "weights_gb": weight_memory / 1e9,
        "optimizer_gb": optimizer_memory / 1e9,
        "gradients_gb": gradient_memory / 1e9,
        "activations_gb": activation_memory / 1e9,
        "per_gpu_total_gb": per_gpu_total / 1e9,
        "total_across_gpus_gb": per_gpu_total * num_gpus / 1e9,
        "fits_on_80gb": per_gpu_total / 1e9 <= 80,
        "num_gpus": num_gpus,
        "sharding": sharding,
    }
```

Questo calcolatore risponde alla domanda che ogni ML engineer si pone: "Quante GPU mi servono?" Dagli la dimensione del modello e guarda se entra. Regola la strategia di sharding finché il totale per GPU scende sotto gli 80GB.

### Passo 5: simulazione della precisione mista

Confronta l'uso di memoria tra addestramento in FP32, FP16 e a precisione mista.

```python
def mixed_precision_comparison(params_billions):
    params = params_billions * 1e9

    fp32_weights = params * 4
    fp32_optimizer = params * 4 * 2
    fp32_gradients = params * 4
    fp32_total = fp32_weights + fp32_optimizer + fp32_gradients

    fp16_weights = params * 2
    fp16_master = params * 4
    fp16_optimizer = params * 4 * 2
    fp16_gradients = params * 2
    fp16_total = fp16_weights + fp16_master + fp16_optimizer + fp16_gradients

    mixed_weights = params * 2
    mixed_optimizer = params * 4 * 2
    mixed_gradients = params * 2
    mixed_total = mixed_weights + mixed_optimizer + mixed_gradients

    return {
        "fp32_total_gb": fp32_total / 1e9,
        "fp16_with_master_gb": fp16_total / 1e9,
        "mixed_bf16_gb": mixed_total / 1e9,
        "savings_vs_fp32": 1 - mixed_total / fp32_total,
    }
```

La sorpresa più grande per molti: la precisione mista non dimezza la memoria. Gli stati dell'optimizer (m e v di Adam) restano in FP32 qualunque sia la precisione. Per un modello da 7B, l'addestramento in FP32 usa 112GB. La precisione mista ne usa 84GB. È una riduzione del 25%, non del 50%. A dominare è l'optimizer.

## Usalo

### Esegui tutte le simulazioni

```python
def run_all_demos():
    print("=" * 70)
    print("DATA PARALLELISM SIMULATION")
    print("=" * 70)

    np.random.seed(42)
    data = np.random.randn(64, 32)
    weight = np.random.randn(32, 16)

    def model_fn(batch):
        output = batch @ weight
        loss = np.mean(output ** 2)
        grad = 2 * batch.T @ (batch @ weight) / len(batch)
        return loss, grad

    for n_gpus in [1, 2, 4, 8]:
        loss, grad = simulate_data_parallelism(data, n_gpus, model_fn)
        print(f"  {n_gpus} GPUs: loss={loss:.4f}, grad_norm={np.linalg.norm(grad):.4f}")

    print()
    print("=" * 70)
    print("TENSOR PARALLELISM SIMULATION")
    print("=" * 70)

    x = np.random.randn(4, 8192)
    W = np.random.randn(8192, 8192)

    for n_gpus in [1, 2, 4, 8]:
        output, error = simulate_tensor_parallelism(x, W, n_gpus)
        print(f"  {n_gpus} GPUs: output_shape={output.shape}, max_error={error:.2e}")

    print()
    print("=" * 70)
    print("PIPELINE PARALLELISM SIMULATION")
    print("=" * 70)

    for n_mb in [1, 4, 8, 16, 32]:
        _, total_t, bubble = simulate_pipeline_parallelism(32, 4, n_mb)
        print(f"  {n_mb:2d} micro-batches: total_time={total_t:4d}, bubble={bubble:.1%}")

    print()
    print("=" * 70)
    print("MEMORY CALCULATOR")
    print("=" * 70)

    configs = [
        (7, "none", 1),
        (7, "fsdp", 8),
        (70, "none", 1),
        (70, "fsdp", 8),
        (70, "fsdp", 16),
        (405, "fsdp", 64),
        (405, "fsdp", 128),
    ]

    print(f"  {'Model':>8} {'Sharding':>8} {'GPUs':>5} {'Per-GPU':>10} {'Fits 80GB':>10}")
    print("  " + "-" * 50)
    for params, shard, gpus in configs:
        result = memory_calculator(params, num_gpus=gpus, sharding=shard)
        fits = "Yes" if result["fits_on_80gb"] else "No"
        print(f"  {params:>6}B {shard:>8} {gpus:>5} {result['per_gpu_total_gb']:>8.1f}GB {fits:>10}")

    print()
    print("=" * 70)
    print("MIXED PRECISION COMPARISON")
    print("=" * 70)

    for params_b in [7, 13, 70, 405]:
        result = mixed_precision_comparison(params_b)
        print(f"  {params_b}B: FP32={result['fp32_total_gb']:.0f}GB, "
              f"Mixed BF16={result['mixed_bf16_gb']:.0f}GB, "
              f"Savings={result['savings_vs_fp32']:.0%}")
```

## Mettilo in produzione

Questa lezione produce `outputs/prompt-distributed-training-planner.md`: un prompt che prende la dimensione di un modello e l'hardware disponibile, e produce un piano completo di addestramento distribuito: strategia di parallelismo, budget di memoria, overhead di comunicazione e throughput atteso.

## Esercizi

1. Modifica il calcolatore di memoria per includere l'activation checkpointing. Con il checkpointing, conservi le attivazioni solo ogni K-esimo layer (il valore tipico è K=1, cioè ricalcola tutto). Mostra il compromesso memoria-calcolo: quanta memoria fa risparmiare il checkpointing e quanto rallenta l'addestramento (circa il 33% di calcolo in più per il checkpointing completo)?

2. Estendi la simulazione del parallelismo di pipeline per implementare la schedule 1F1B (one forward, one backward) usata da PipeDream. Confronta la frazione di bolla con la schedule ingenua per 4 stadi e 8 micro-batch. La schedule 1F1B dovrebbe avere un picco di memoria più basso perché avvia prima i backward pass.

3. Implementa un simulatore di accumulo dei gradienti. Invece di fare l'all-reduce dopo ogni micro-batch, accumula i gradienti localmente per K passi, poi fai l'all-reduce. Mostra come questo riduca la comunicazione di K volte ma produca gradienti finali identici (e quindi un addestramento identico).

4. Costruisci uno stimatore dei costi. Dati la dimensione del modello, il numero di token obiettivo, il tipo di GPU (A100 a $2/ora, H100 a $3.50/ora) e la strategia di parallelismo, stima il costo totale dell'addestramento in dollari. Verifica il risultato con costi noti: Llama 3 405B è costato a quanto si dice ~$100M, DeepSeek V3 ~$5.6M.

5. Aggiungi ZeRO-Offload al calcolatore di memoria. Supponi che la RAM della CPU sia 512GB per nodo e NVMe 2TB. Mostra come lo spostamento degli stati dell'optimizer sulla CPU permetta di addestrare un modello da 70B su 4 GPU invece di 16, al prezzo di passi dell'optimizer più lenti del 30-50%.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Parallelismo dei dati | "Copia il modello su ogni GPU" | Ogni GPU elabora uno shard di dati diverso; i gradienti vengono mediati con un all-reduce dopo ogni passo |
| Parallelismo dei tensori | "Dividi un layer tra le GPU" | Partiziona le matrici di pesi in modo che ogni GPU calcoli una parte del matmul; richiede un'interconnessione NVLink veloce |
| Parallelismo di pipeline | "Dividi i layer tra le GPU" | Ogni GPU esegue un gruppo diverso di layer; i dati attraversano la pipeline con i micro-batch per ridurre le bolle |
| FSDP | "Suddividi tutto" | Fully Sharded Data Parallel: ogni GPU conserva 1/N di pesi, gradienti e stati dell'optimizer; all-gather prima del calcolo |
| ZeRO | "La versione di FSDP di DeepSpeed" | Zero Redundancy Optimizer con 3 stadi: suddivide l'optimizer (Stadio 1), + i gradienti (Stadio 2), + i parametri (Stadio 3) |
| All-reduce | "Media tra le GPU" | Operazione collettiva in cui ogni GPU ottiene alla fine la somma (o la media) degli input di tutte le GPU, di solito implementata come ring all-reduce |
| All-gather | "Raccogli da tutte le GPU" | Operazione collettiva in cui ogni GPU ottiene alla fine la concatenazione dei dati di tutte le GPU; usata in FSDP per ricostruire i parametri completi |
| Reduce-scatter | "Somma e distribuisci" | Operazione collettiva che riduce (somma) i dati e ne distribuisce blocchi diversi a GPU diverse; usata in FSDP per lo sharding dei gradienti |
| Precisione mista | "Addestra in mezza precisione" | Usa FP16/BF16 per forward/backward e FP32 per gli stati dell'optimizer: fa risparmiare ~25% di memoria, non 50%, perché l'optimizer domina |
| Pipeline bubble | "Tempo inattivo nella pipeline" | Frazione di tempo in cui le GPU restano ferme in attesa dei dati dello stadio precedente; si riduce usando più micro-batch |

## Letture consigliate

- [Rajbhandari et al., 2020 -- "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models"](https://arxiv.org/abs/1910.02054) -- il paper di DeepSpeed ZeRO che ha definito i tre stadi di sharding
- [Shoeybi et al., 2020 -- "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"](https://arxiv.org/abs/1909.08053) -- il parallelismo dei tensori di NVIDIA per i transformer
- [Narayanan et al., 2021 -- "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM"](https://arxiv.org/abs/2104.04473) -- parallelismo 3D che combina dati, tensori e pipeline
- [Zhao et al., 2023 -- "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel"](https://arxiv.org/abs/2304.11277) -- l'implementazione nativa di FSDP in PyTorch
- [Llama 3 Technical Report](https://arxiv.org/abs/2407.21783) -- addestramento su 16,384 GPU con i dettagli del parallelismo 3D
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) -- come l'architettura MoE riduce il costo di addestramento di un ordine di grandezza
