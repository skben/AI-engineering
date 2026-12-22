# Distributed Data Parallel e FSDP da zero

> L'addestramento multi-rank si riduce a due collettive e una regola. Fai il broadcast dei parametri all'avvio, fai la media dei gradienti dopo il backward e non lasciare mai che i rank non siano d'accordo su quale step stanno eseguendo.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 42 to 45
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Avviare un process group su N rank con il backend `gloo`, senza hardware speciale.
- Implementare un wrapper DDP minimale che fa il broadcast dei parametri alla costruzione e l'all-reduce dei gradienti dopo il backward.
- Dimostrare che l'all-reduce dei gradienti per rank coincide con il gradiente di un singolo processo sull'input concatenato.
- Abbozzare lo sharding dei parametri di FSDP: ogni rank tiene una fetta, il tensore completo viene raccolto per il forward pass e scartato dopo.

## Il problema

Il modello sta su un solo dispositivo. Il dataset no. Il budget di ottimizzazione dice che vuoi vedere N volte gli esempi per secondo di tempo reale. La prima leva è il data parallel: ogni rank esegue lo stesso modello su una fetta diversa del batch, poi fa la media dei gradienti prima dello step dell'optimizer. La seconda leva è FSDP: il modello non sta nemmeno su un singolo dispositivo, quindi ogni rank tiene una frazione di ogni parametro e ricostruisce i tensori completi layer per layer durante il forward pass.

Il dolore è la contabilità. Se i parametri divergono tra i rank, la run è corrotta in silenzio. Se fai la media dei gradienti ma non della loss, la dashboard mente. Se il backend collettivo non riesce a concordare una topologia, la run si blocca per sempre. La soluzione è scrivere le collettive a mano una volta e non fidarsi mai di un wrapper che non sai riprodurre.

Questa lezione gira su CPU. CUDA non è dato per scontato. Il backend `gloo` è incluso in ogni build di PyTorch e accetta worker `torch.multiprocessing`; lo stesso codice passa a `nccl` su un nodo multi-GPU senza cambiare struttura.

## Il concetto

```mermaid
flowchart TB
  init[rank 0 process] --> seed[seed model on rank 0]
  init --> spawn[spawn ranks 1..N-1]
  spawn --> pg[init_process_group: backend, world_size, master_addr, master_port]
  pg --> bcast[broadcast model parameters from rank 0]
  bcast --> loop[training loop per rank]
  loop --> shard[each rank: own slice of the batch]
  shard --> fwd[forward + backward locally]
  fwd --> ar[all_reduce gradients, divide by world_size]
  ar --> step[optimizer.step on every rank with the same gradient]
  step --> loop
```

### Le due collettive che contano

| Collettiva | Cosa fa | Quando |
|------------|--------------|------|
| `broadcast` | Copia un tensore da un rank a tutti gli altri | Inizializzazione dei parametri, stato dello scheduler, qualsiasi sincronizzazione uno-a-tutti |
| `all_reduce` | Somma (o media, o massimo) un tensore su tutti i rank, ogni rank riceve il risultato | Media dei gradienti dopo il backward |
| `all_gather` | Ogni rank contribuisce con un tensore, ogni rank riceve la concatenazione | Raccolta dei logit, unshard dei parametri in FSDP |

Il contratto di DDP è `broadcast` alla costruzione e `all_reduce` dopo il backward. L'abbozzo di FSDP aggiunge `all_gather` prima del forward pass di ogni layer.

### La media dei gradienti coincide con il gradiente di un singolo processo

Un modello addestrato su un batch di B esempi distribuiti su N rank deve produrre lo stesso gradiente di un singolo processo che si addestra su un batch di N*B. Il trucco è che sommare i gradienti per rank e dividere per N dà il gradiente della loss media, che è ciò che produrrebbe la cross entropy con riduzione a media sull'intero batch. Il codice della lezione verifica questo con un `max-abs-diff < 1e-3` tra il gradiente dell'all-reduce manuale e il gradiente di riferimento del singolo processo.

### Abbozzo di FSDP

```mermaid
flowchart LR
  param[full parameter] --> split[split into N equal flat shards]
  split --> r0[rank 0 holds shard 0]
  split --> r1[rank 1 holds shard 1]
  split --> rN[rank N-1 holds shard N-1]
  r0 --> gather[all_gather before forward]
  r1 --> gather
  rN --> gather
  gather --> full[full tensor on every rank]
  full --> fwd[forward through this layer]
  fwd --> drop[drop full tensor, keep only the shard]
```

Il guadagno di memoria è esatto: la memoria per rank occupata dai parametri scende a 1/N. Il costo è il gather, che si paga a ogni forward pass. FSDP in produzione sovrappone il gather al calcolo del layer precedente, così il costo in tempo reale è molto più piccolo di quanto preveda il conto ingenuo. La lezione fa il giro completo su ogni parametro e verifica che la ricostruzione sia uguale bit per bit all'originale.

### CPU e backend gloo

CUDA è il target di produzione, ma gli stessi percorsi di codice esistono su CPU. `gloo` è il backend collettivo per CPU. È più lento di `nccl` sulle GPU di ordini di grandezza, ma la superficie dell'API è identica. Il process group della lezione viene inizializzato con `backend="gloo"` e i rank vengono avviati con `torch.multiprocessing` anziché con `torchrun`; entrambi finiscono nelle stesse chiamate di `torch.distributed`. Su un nodo multi-GPU, le uniche modifiche sono `backend="nccl"`, i tensori sul dispositivo e `torchrun` per l'avvio.

```figure
cg-allreduce-ring
```

## Costruiscilo

`code/main.py` è l'artefatto eseguibile.

### Passo 1: avvia il process group

```python
os.environ["MASTER_ADDR"] = "127.0.0.1"
os.environ["MASTER_PORT"] = str(port)
dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
```

`MASTER_ADDR` e `MASTER_PORT` sono il punto di incontro: ogni rank chiama la stessa porta sullo stesso host. La lezione sceglie una porta libera con il trucco bind-and-close, per evitare collisioni quando più run condividono una macchina.

### Passo 2: broadcast alla costruzione

`MinimalDDP.__init__` percorre ogni parametro e buffer e chiama `dist.broadcast(tensor, src=0)`. I valori del rank 0 diventano l'inizializzazione canonica. Senza questo, ogni rank si inizializza con il proprio seed e i rank divergono fin dal primo step.

### Passo 3: all-reduce dei gradienti dopo il backward

```python
def all_reduce_grads_(module, world_size):
    for p in module.parameters():
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM)
        p.grad.data.div_(world_size)
```

Ogni rank finisce con lo stesso gradiente medio. Lo step dell'optimizer diventa quindi una funzione dello stesso input su ogni rank, ed è per questo che i parametri restano sincronizzati per tutta la run.

### Passo 4: dimostra l'equivalenza

`manual_all_reduce_matches_single_process` costruisce lo stesso modello sul rank 0 e confronta il gradiente dopo l'all-reduce con il gradiente che un singolo processo calcolerebbe sull'input concatenato. Il max-abs-diff è intorno a 1e-8.

### Passo 5: giro completo di FSDP

`fsdp_round_trip_sketch` appiattisce ogni parametro, aggiunge padding fino a un multiplo di `world_size`, lo divide in fette, fa l'all-gather e toglie il padding. La ricostruzione di ogni rank è uguale all'originale. Questo è il passo di unshard; l'inverso (ri-shard dopo il forward) è una sola fetta ritagliata dal tensore raccolto.

Eseguilo:

```bash
python3 code/main.py
```

Il world size di default è 2. Due processi CPU partono, comunicano tra loro tramite `gloo` ed escono con zero. L'output `outputs/ddp-demo.json` registra le somme dei parametri per rank, la norma del gradiente dopo l'all-reduce, il risultato del giro completo di FSDP e la differenza tra gradiente manuale e di riferimento.

## Usalo

Gli stack di addestramento in produzione chiamano le stesse primitive. Il `DistributedDataParallel` di PyTorch aggiunge: hook sul gradiente dopo il backward che sovrappongono l'all-reduce al backward, all-reduce a bucket che combina diversi piccoli gradienti in un'unica collettiva e il contesto `no_sync` usato dalla lezione 46.

L'FSDP di PyTorch aggiunge: una vista piatta dei parametri per layer, così ogni rank tiene un solo buffer contiguo, la sovrapposizione dell'unshard del layer successivo con il calcolo del layer corrente e un offload opzionale su CPU per le fette.

La forma resta la stessa: broadcast all'avvio, reduce dopo il backward, sharding dei parametri quando non ci stanno più.

## Mettilo in produzione

`outputs/skill-distributed-fsdp-ddp.md` contiene la ricetta per un nuovo script di addestramento: avvia il process group con `gloo` per CPU e `nccl` per GPU, avvolgi il modello in un guscio DDP che fa il broadcast alla costruzione e la reduce dopo il backward e, se vuoi, fai lo sharding dei parametri con il pattern all_gather dell'abbozzo di FSDP.

## Esercizi

1. Esegui con `--world-size 4` e conferma che la dispersione dei parametri resti sotto 1e-3 per tutta la run.
2. Sostituisci la media manuale con `dist.all_reduce(op=dist.ReduceOp.AVG)` e misura la differenza di tempo.
3. Aggiungi al wrapper DDP un hook dopo il backward in modo che l'all-reduce si sovrapponga al resto del backward; misura il miglioramento in tempo reale.
4. Implementa il passo di ri-shard di FSDP: dopo il forward pass, sostituisci di nuovo il tensore completo con la fetta locale. Conferma che la memoria per rank scenda.
5. Cambia il backend in `nccl` su una macchina CUDA. Annota quali variabili d'ambiente cambiano e quali restano uguali.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Backend | "gloo o nccl" | La libreria che implementa le operazioni collettive; gloo è per CPU, nccl per GPU |
| World size | "Rank totali" | Numero di processi nel gruppo; il gruppo è l'unità su cui operano le collettive |
| Rank | "ID del worker" | Identificatore del processo all'interno del gruppo, indicizzato da zero |
| All-reduce | "Somma i gradienti" | Somma un tensore su tutti i rank; ogni rank termina con lo stesso risultato |
| Unshard | "Raccogli i parametri" | Ricostruire il tensore completo dalle fette per rank tramite all_gather |

## Letture consigliate

- La documentazione di `torch.distributed` di PyTorch per la semantica delle collettive su cui si basa questa lezione.
- L'elenco delle collettive della libreria `gloo`, identico per forma alle primitive `nccl` basate su CUDA.
- Phase 19 lesson 46 per il pattern di gradient accumulation che avvolge l'all-reduce di DDP in `no_sync`.
- Phase 19 lesson 47 per il layout dei checkpoint che sopravvive alle run con DDP e FSDP.
- La documentazione FSDP di PyTorch per l'implementazione di produzione dello sharding dei parametri abbozzato qui.
