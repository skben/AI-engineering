# Data Parallel DDP da zero

> DistributedDataParallel è un hook sopra l'allreduce. Avvolgi un modello, trasmetti i parametri iniziali dal rank 0 così che ogni rank parta identico, installa su ogni parametro un hook di backward che emette un allreduce del gradiente, e il resto è discesa del gradiente. L'intero pattern sono 200 righe.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 Track C lessons 42-49
**Time:** ~90 min

## Obiettivi di apprendimento

- Collegare un wrapper a forma di `DistributedDataParallel` che trasmette i parametri iniziali e fa l'allreduce dei gradienti dopo il backward.
- Avviare N rank CPU con `torch.multiprocessing.spawn` sul backend gloo con rendezvous basato su file.
- Dimostrare la correttezza della sincronizzazione dei gradienti addestrando lo stesso modello sugli stessi dati in modo sequenziale e mostrando l'equivalenza dei parametri a ogni passo.
- Difendere l'uso di bucket (fusione dei gradienti) e overlap (comunicazione durante il backward) come i due cambiamenti che trasformano un DDP funzionante in un DDP di produzione.

## Il problema

Un modello da 1 miliardo di parametri con 12 GB di attivazioni non sta su una GPU consumer. Anche quando ci sta, l'addestramento richiede settimane. Il data parallel divide il batch tra N rank; ogni rank calcola forward e backward sul proprio shard e a ogni passo i gradienti di tutti i rank vengono sommati, così che tutte le N copie restino identiche. Il gradiente sommato è ciò su cui l'ottimizzatore fa il passo.

Senza sincronizzazione dei gradienti, le N repliche divergono già al passo 2. Il modello non è più "un modello addestrato su più dati", sono N modelli separati che per caso condividono i pesi iniziali. Con una sincronizzazione fatta male (un allreduce per parametro, nessun overlap, nessun bucketing) il collo di bottiglia è la rete e le GPU restano inattive ad aspettare il filo. L'arte del DDP è rendere la sincronizzazione dei gradienti quasi gratuita rispetto al calcolo. Il DDP canonico di PyTorch ci riesce raggruppando i gradienti in bucket, sovrapponendo l'allreduce al backward del layer successivo e usando NCCL su NVLink. Possiamo fare tutte e tre le cose su CPU con gloo e imparare le stesse lezioni.

## Il concetto

```mermaid
sequenceDiagram
  participant R0 as rank 0
  participant R1 as rank 1
  participant R2 as rank 2
  participant R3 as rank 3
  R0->>R1: broadcast params
  R0->>R2: broadcast params
  R0->>R3: broadcast params
  Note over R0,R3: forward + backward on own shard
  R0->>R1: allreduce grad bucket
  R1->>R2: allreduce grad bucket
  R2->>R3: allreduce grad bucket
  R3->>R0: allreduce grad bucket
  Note over R0,R3: optimizer.step on identical grads
```

### Le tre operazioni che servono a DDP

| Fase | Collettiva | Perché |
|------|-----------|--------|
| Init | broadcast dal rank 0 | Ogni rank parte con gli stessi parametri |
| Dopo il backward | allreduce di ogni gradiente | Il gradiente medio è ciò su cui l'ottimizzatore fa il passo |
| A volte | broadcast dei buffer | Le statistiche mobili di batchnorm restano sincronizzate |

### Perché la media e non la somma

L'allreduce-SUM diviso per world_size dà il gradiente medio. La media è invariante rispetto a world_size: un learning rate tarato su un rank funziona su quattro rank perché la grandezza del gradiente per passo non cambia. L'allreduce-SUM senza la divisione ti costringe a ritarare il learning rate ogni volta che cambi la dimensione del cluster. DDP avvolge la SUM e divide; fai lo stesso nella lezione.

### Perché raggruppare i gradienti in bucket

Un transformer ha migliaia di tensori di parametri. Un allreduce per tensore paga migliaia di volte il limite inferiore di latenza di gloo. DDP raggruppa i gradienti in bucket da ~25 MB ed emette un allreduce per bucket. Gli stessi byte totali attraversano il filo ma la latenza viene ammortizzata sul bucket. Per il modello minuscolo della lezione raggruppiamo tutto in un solo bucket; è la struttura che si porta altrove.

### Perché fissare il seed

Ogni rank deve chiamare `torch.manual_seed(seed + rank)` per il mescolamento ma `torch.manual_seed(seed)` per l'init dei parametri. Un unico seed condiviso per il mescolamento significa che ogni rank vede lo stesso ordine dei batch (vanificando il data parallel). Per i parametri, il broadcast dal rank 0 alla costruzione è ciò che rende identiche le repliche, e sovrascrive qualsiasi cosa ogni rank avesse inizializzato. Il seed di init condiviso è la riserva: se il broadcast viene saltato o è rotto, un'init specifica per rank dà a ogni replica pesi iniziali diversi, e la sola sincronizzazione dei gradienti non li riavvicina mai. Sbaglia il pattern dei seed e il test di equivalenza dei parametri fallisce al passo 1.

```figure
ci-ddp-grad-sync
```

## Costruiscilo

`code/main.py` implementa:

- `MiniMLP`: un MLP a 3 layer abbastanza piccolo da convergere in pochi secondi, abbastanza grande da mostrare il cablaggio.
- `DistributedDataParallel(model, world_size)`: trasmette i parametri in fase di costruzione, restituisce un wrapper il cui `sync_grads` divide per world_size i gradienti accumulati sommati con allreduce.
- `worker(rank, world_size, ...)`: ciclo di addestramento completo con init di `torch.distributed` su gloo, forward, backward, sync, step.
- `_reference_single_process_loop(...)`: addestra lo stesso modello sugli stessi dati in modo sequenziale su un solo rank, usato dal test per l'equivalenza byte per byte dei parametri dopo ogni passo.

Eseguilo:

```bash
python3 code/main.py
```

Output: una tabella di addestramento per passo che confronta loss e checksum dei parametri del processo singolo con l'esecuzione DDP su 4 rank. I due percorsi producono curve di loss identiche entro l'epsilon dei float, a dimostrazione che la sincronizzazione dei gradienti è corretta.

## Pattern di produzione sul campo

Tre pattern rendono DDP abbastanza robusto da essere messo in produzione.

**Trova i parametri non usati.** Alcuni percorsi di forward saltano parametri in modo condizionale (uscita anticipata, router di mixture-of-experts). I parametri saltati non hanno gradiente, ma l'hook di bucket pronto di DDP continua ad aspettarli e l'allreduce va in deadlock. `find_unused_parameters=True` dice a DDP di guardare quali parametri hanno ricevuto gradienti prima di ridurre. Il costo è una visita del grafo per passo, quindi lascialo spento a meno che il tuo forward abbia ramificazioni.

**Ottimizzazione a grafo statico.** Quando il forward è stabile tra i passi, `static_graph=True` permette a DDP di precalcolare lo schedule dei bucket. L'ottimizzazione conta su larga scala: precalcolare fa risparmiare qualche ms per passo, che si accumulano su 10000 passi.

**L'accumulo dei gradienti richiede cura.** Accumulare i gradienti su K microbatch senza sincronizzare ogni microbatch è un guadagno di throughput di 10x. DDP espone `no_sync()` come context manager che sospende l'allreduce post-backward. Dimentica il manager e fai l'allreduce K volte per niente; il throughput crolla al minimo.

## Usalo

Pattern di produzione:

- **PyTorch DDP.** L'implementazione canonica. `torch.nn.parallel.DistributedDataParallel(model)` collega bucketing, overlap e il contesto no_sync.
- **HuggingFace Accelerate.** Aggiunge un launcher che gestisce le variabili d'ambiente di `torchrun` e l'avvolgimento del modello. Stesso DDP sotto il cofano.
- **Megatron-LM data parallel.** Combina DDP con il tensor parallel per i modelli grandi; la parte data-parallel è lo stesso pattern di allreduce dopo il backward.

## Mettilo in produzione

La lezione 78 (sharding ZeRO) sostituisce l'allreduce per parametro con reduce_scatter, così ogni rank memorizza solo il proprio shard dello stato dell'ottimizzatore. La lezione 81 compone DDP con ZeRO nella demo end-to-end.

## Esercizi

1. Aggiungi bucket di gradienti di dimensione configurabile e misura il guadagno rispetto a un allreduce per parametro su un modello più profondo.
2. Implementa `no_sync()` come context manager e verifica che l'accumulo dei gradienti coincida con una baseline a processo singolo su K microbatch.
3. Aggiungi una modalità `find_unused_parameters` in cui il forward a volte salta uno dei layer dell'MLP; senza il flag l'esecuzione dovrebbe andare in deadlock.
4. Sostituisci gloo con una sincronizzazione basata solo su `torch.distributed.barrier()` per sentire la differenza tra sync basata su allreduce e sync basata su barrier.
5. Misura l'overhead della sincronizzazione dei gradienti come frazione del tempo di step per batch size 1, 16, 256 e spiega la scalabilità.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| DDP | "Data parallel" | Wrapper che trasmette i parametri e fa l'allreduce dei gradienti a ogni passo |
| Bucket | "Fondi i gradienti" | Raggruppa N piccoli allreduce in uno grande |
| Overlap | "Nascondi la comunicazione" | Emetti l'allreduce mentre i layer successivi calcolano ancora il backward |
| no_sync | "Accumula" | Salta l'allreduce post-backward per l'accumulo dei gradienti |
| find_unused | "Forward ramificato" | Rileva i parametri senza gradiente prima di ridurre |

## Letture consigliate

- [PyTorch DistributedDataParallel docs](https://pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)
- [PyTorch DDP internals tutorial](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [Li et al, PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/abs/2006.15704)
- Phase 19 Lesson 76 - the collectives DDP is built on
- Phase 19 Lesson 78 - ZeRO sharding replaces the per-param allreduce with reduce_scatter
