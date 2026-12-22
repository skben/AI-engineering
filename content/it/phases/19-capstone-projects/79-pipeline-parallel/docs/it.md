# Pipeline parallel e analisi della bolla

> Il tensor parallelism divide la moltiplicazione di matrici tra i rank. Il pipeline parallelism divide il modello tra i rank, uno stadio per rank. I microbatch scorrono lungo la pipeline. Il tempo vuoto all'inizio e alla fine è la bolla; minimizzarla è tutto il mestiere.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 Track C lessons 42-49
**Time:** ~90 min

## Obiettivi di apprendimento

- Dividere un modello sequenziale in N stadi e simulare una pipeline di forward su N rank.
- Schedulare M microbatch nella pipeline con lo schedule GPipe (riempimento solo forward, poi backward) e calcolare la frazione di bolla.
- Confrontare la bolla con lo schedule interleaved 1F1B usato in Megatron-LM e PipeDream.
- Difendere l'assegnazione degli stadi: calcolo uguale per stadio conta più di un numero uguale di parametri per stadio.

## Il problema

Un modello da 70B parametri in fp16 richiede 140 GB solo di parametri. Nessuna GPU consumer lo contiene. ZeRO-3 fa lo sharding dei parametri tra i rank ma richiede comunque che ogni rank faccia allgather del layer completo a ogni passo di forward, pagando $\log(N)$ salti per layer. Il pipeline parallel prende un'altra strada: taglia il modello in N stadi e mette uno stadio su ogni rank. Il forward del layer 1 finisce sul rank 0 e passa il tensore di attivazione al rank 1; il rank 1 esegue il layer 2 e passa al rank 2; e così via. Il backward scorre al contrario. La memoria scende linearmente perché ogni rank tiene un solo stadio; il calcolo è sequenziale, ed è questo il problema della bolla.

La bolla è il tempo inattivo all'inizio della pipeline (in attesa che il primo microbatch raggiunga l'ultimo stadio) e alla fine (in attesa che l'ultimo microbatch rifluisca indietro). Con M microbatch e N stadi la frazione di bolla per stadio è (N-1)/(M+N-1). Con M=8, N=4 è il 27%. Con M=64, N=4 è il 4.5%. La bolla si riduce quando hai molti microbatch per step, il che significa batch size piccole per microbatch, ed è il vincolo che guida la progettazione dei microbatch.

## Il concetto

```mermaid
flowchart LR
  R0[rank 0: stage 0 / layer 0] --> R1[rank 1: stage 1 / layer 1]
  R1 --> R2[rank 2: stage 2 / layer 2]
  R2 --> R3[rank 3: stage 3 / loss]
  R3 -.backward.-> R2
  R2 -.backward.-> R1
  R1 -.backward.-> R0
```

### Schedule GPipe

Riempi la pipeline in avanti con tutti gli M microbatch prima di iniziare un qualsiasi backward; poi svuota all'indietro in ordine inverso. Le attivazioni di ogni microbatch vanno tenute fino al suo backward, quindi la memoria cresce linearmente con M. Il forward richiede M+N-1 cicli, il backward altri M+N-1 cicli. Il lavoro utile per stadio è 2M cicli; la bolla per stadio è 2(N-1) cicli. La frazione di bolla è (N-1)/(M+N-1) quando ogni forward e backward richiede un'unità di tempo. Scegliere M molto maggiore di N nasconde la bolla.

### Schedule 1F1B

Interleaving: appena il forward di un microbatch raggiunge l'ultimo stadio, parte il suo backward e lo si lascia scorrere indietro. Lo schedule alterna un forward e un backward per stadio. La bolla è ancora N-1 ma la memoria delle attivazioni è limitata dalla profondità della pipeline, non dal numero di microbatch. Le pipeline di produzione usano 1F1B (Megatron, PipeDream). La lezione implementa prima GPipe perché è più semplice, e 1F1B come esercizio.

### Perché conta il calcolo uguale per stadio

Se lo stadio 0 richiede 50 ms e lo stadio 1 richiede 100 ms, ogni ciclo è vincolato allo stadio 1. Gli altri stadi restano inattivi 50 ms per ciclo in attesa che lo stadio 1 si liberi. Il numero uguale di parametri è l'asse sbagliato: il calcolo di un transformer è dominato da attenzione più MLP per layer, e i layer di embedding hanno molti parametri ma poco calcolo. L'assegnazione degli stadi dovrebbe equalizzare i FLOP per stadio, non i pesi per stadio.

### Microbatch contro batch

Una pipeline esegue M microbatch di dimensione B ciascuno. La batch size effettiva è M*B. Il gradiente alla fine di uno step di pipeline è il gradiente sugli M*B esempi combinati. La frazione di bolla dipende da M; l'ottimizzatore vede M*B. Regolare M significa scambiare bolla (più bassa con M alto) contro memoria per microbatch (memoria delle attivazioni più alta con M alto per GPipe).

```figure
cd-pipeline-bubble
```

## Costruiscilo

`code/main.py` implementa:

- `PipelineStage`: un piccolo `nn.Module` che tiene i parametri di uno stadio ed espone `forward(activation)`.
- `Pipeline(stages, num_microbatches)`: orchestra lo schedule GPipe su stadi simulati usando un tempo reale simulato per stadio.
- `bubble_fraction(num_stages, num_microbatches)`: forma chiusa (N-1)/(M+N-1).
- Una demo a 4 stadi che stampa la traccia per microbatch e la frazione di bolla misurata.

Eseguilo:

```bash
python3 code/main.py
```

Output: un diagramma di Gantt stadio-per-microbatch e la percentuale di bolla a confronto con la previsione in forma chiusa.

## Pattern di produzione sul campo

Tre pattern rendono il pipeline parallel abbastanza robusto da essere messo in produzione.

**L'activation checkpointing si abbina alla pipeline.** Con M microbatch in volo su GPipe, la memoria delle attivazioni è M volte quella di un microbatch. L'activation checkpointing ricalcola il forward al momento del backward, scambiando calcolo con memoria; la combinazione è ciò che rende trattabile la pipeline per sequenze lunghe.

**L'equilibrio degli stadi si misura, non si presume.** I team di produzione eseguono un passaggio di profilazione che misura il calcolo effettivo per layer (FLOP e tempo reale) sull'hardware di destinazione, poi partizionano in base a quella misura. Il flag `--num-layers-per-stage` di Megatron-LM accetta una lista per consentire numeri di layer diseguali quando gli stadi hanno un costo per layer diverso.

**Lo schedule send-recv deve evitare il deadlock.** Una pipeline in cui ogni stadio invia prima di ricevere va in deadlock sul filo. La correzione standard è l'interleaving: gli stadi dei rank pari inviano prima e poi ricevono, quelli dei rank dispari ricevono prima e poi inviano. La lezione schedula i rank in modo esplicito così il pattern è visibile.

## Usalo

Pattern di produzione:

- **Megatron-LM.** Il riferimento per il pipeline parallel su larga scala. Usa 1F1B e supporta tensor + pipeline + data parallel combinati.
- **DeepSpeed Pipeline.** Si integra con ZeRO; ZeRO-1 + pipeline è una combinazione comune per i più grandi modelli aperti.
- **PyTorch Pipe.** Il wrapper di pipeline nativo di PyTorch, costruito su `torch.distributed.pipeline.sync.Pipe`.

## Mettilo in produzione

La lezione 80 memorizza gli shard di parametri per stadio nel checkpoint con sharding. La lezione 81 compone DDP + ZeRO + pipeline nella demo end-to-end (nello spirito; la demo tiene la pipeline simulata per ridurre il tempo di esecuzione).

## Esercizi

1. Implementa 1F1B e verifica che la frazione di bolla coincida con GPipe ma che la memoria delle attivazioni sia limitata.
2. Profila il tempo reale per stadio su un modello più profondo e riequilibra gli stadi in base al tempo misurato.
3. Aggiungi l'accumulo dei gradienti tra i microbatch della pipeline e verifica che il gradiente sia uguale a quello del forward equivalente a batch completo.
4. Abbina la pipeline all'activation checkpointing e misura il calo di memoria contro il costo di calcolo.
5. Combina la pipeline con DDP (ogni rank della pipeline è replicato in un gruppo data-parallel) e ragiona sullo schedule 2D.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| Pipeline | "Model parallel lungo la profondità" | Uno stadio per rank, le attivazioni scorrono da stadio a stadio |
| Bolla | "Tempo inattivo della pipeline" | (N-1) passi all'inizio e alla fine in cui alcuni stadi non hanno lavoro |
| Microbatch | "Fetta del batch" | Un'unità di forward/backward; la bolla si riduce al crescere di M |
| GPipe | "Riempi poi svuota" | Tutti gli M forward prima di qualsiasi backward; memoria di attivazione alta |
| 1F1B | "Schedule interleaved" | Un forward e un backward per stadio; memoria di attivazione limitata |

## Letture consigliate

- [Huang et al, GPipe: Efficient Training of Giant Neural Networks](https://arxiv.org/abs/1811.06965)
- [Narayanan et al, PipeDream: Generalized Pipeline Parallelism for DNN Training](https://arxiv.org/abs/1806.03377)
- [Megatron-LM pipeline parallel docs](https://github.com/NVIDIA/Megatron-LM)
- Phase 19 Lesson 76 - the send/recv primitives the schedule uses
- Phase 19 Lesson 78 - ZeRO is orthogonal to pipeline and often combined
