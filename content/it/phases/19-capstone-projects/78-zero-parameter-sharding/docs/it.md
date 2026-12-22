# Sharding dello stato dell'ottimizzatore con ZeRO

> Adam memorizza due stime dei momenti per parametro, entrambe in float32. Un modello da 7B parametri porta con sé 56 GB di stato dell'ottimizzatore. ZeRO stage 1 lo distribuisce su N rank; ogni rank possiede 1/N dell'ottimizzatore. Dopo lo step locale, gli shard di parametri aggiornati vengono trasmessi indietro, ogni rank ricostruisce il modello completo e inizia il passo successivo. Il guadagno è un calo lineare di memoria sulla singola allocazione più grande dello stack di addestramento.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 Track C lessons 42-49
**Time:** ~90 min

## Obiettivi di apprendimento

- Fare lo sharding dello stato dell'ottimizzatore (primo momento, secondo momento, copia master fp32) su N rank in modo che ognuno ne possieda 1/N.
- Usare reduce_scatter per consegnare a ogni rank solo la somma dei gradienti del proprio shard, poi allgather per trasmettere indietro gli shard di parametri aggiornati.
- Calcolare la tabella dei risparmi di memoria per stage 1, stage 2, stage 3 rispetto al DDP puro.
- Difendere la scelta tra stage 1, stage 2 e stage 3 in base alla dimensione del modello e al budget di banda.

## Il problema

Il DDP puro replica tutto: parametri, gradienti e stato dell'ottimizzatore sono presenti per intero su ogni rank. Per un modello da 7B parametri in fp16 significa 14 GB di parametri, 14 GB di gradienti e 56 GB di stato dell'ottimizzatore (i due momenti di Adam in float32) per rank. L'addestramento a precisione mista aggiunge in cima una copia master dei pesi in float32 da 28 GB. Lo stato dell'ottimizzatore è il termine più grande e il più facile da distribuire, perché viene toccato solo durante lo step, non durante forward o backward.

ZeRO stage 1 fa lo sharding dello stato dell'ottimizzatore. Ogni rank tiene 1/N dei momenti di Adam. Dopo il backward, invece di fare l'allreduce del gradiente completo e fare lo step in locale, ZeRO fa reduce_scatter così che ogni rank riceva solo il gradiente sommato del proprio shard. Il rank applica lo step dell'ottimizzatore al proprio shard dei parametri master. Gli shard di parametri aggiornati vengono poi riuniti con allgather, così ogni rank ha il modello completo per il forward successivo. La memoria dell'ottimizzatore scende di N. Il traffico sul filo per step è lo stesso del DDP: un reduce_scatter più un allgather equivalgono a un allreduce in termini di banda. Vince la memoria, il throughput regge.

## Il concetto

```mermaid
flowchart TD
  A[forward + backward on full model] --> B[grads complete on every rank]
  B --> C[reduce_scatter grads]
  C --> D[rank r holds summed grad shard r]
  D --> E[Adam step on shard r using local optimiser state]
  E --> F[updated param shard r]
  F --> G[allgather param shards]
  G --> H[next forward sees full model again]
```

### Gli stage di ZeRO

| Stage | Cosa viene distribuito | Memoria per rank | Comunicazione per step |
|-------|------------------------|------------------|------------------------|
| DDP | niente | params + grads + optim | 1x allreduce |
| ZeRO-1 | stato dell'ottimizzatore | params + grads + optim/N | 1x reduce_scatter + 1x allgather |
| ZeRO-2 | optim + grads | params + grads/N + optim/N | 1x reduce_scatter + 1x allgather |
| ZeRO-3 | optim + grads + params | params/N + grads/N + optim/N | 1x allgather per layer + 1x reduce_scatter per layer |

Lo stage 1 è il guadagno più economico perché lo stato dell'ottimizzatore domina il budget. Lo stage 2 richiede logica di accumulo degli shard di gradiente ma la banda è la stessa. Lo stage 3 (FSDP) paga comunicazione per layer a ogni forward e backward, ottenendo il calo di memoria dello shard dei parametri. La lezione implementa lo stage 1 per intero.

### La matematica della memoria, con numeri reali

Per un modello con P parametri addestrato con Adam in precisione mista:

| Termine | Puro | ZeRO-1 | Perché |
|---------|------|--------|--------|
| parametri fp16 | 2P byte | 2P byte | servono per il forward |
| gradienti fp16 | 2P byte | 2P byte | servono per il backward |
| copia master fp32 | 4P byte | 4P/N byte | la usa solo l'ottimizzatore |
| primo momento fp32 | 4P byte | 4P/N byte | lo usa solo l'ottimizzatore |
| secondo momento fp32 | 4P byte | 4P/N byte | lo usa solo l'ottimizzatore |
| Totale | 16P byte | 4P + 12P/N byte |   |

Con N=8: puro 16P, ZeRO-1 5.5P, un calo del 65%. Con N=64: puro 16P, ZeRO-1 4.19P, un calo del 74%.

### Perché reduce_scatter batte allreduce-poi-shard

L'allreduce dà a ogni rank il gradiente sommato completo. Se ti serve solo lo shard r, la parte (N-1)/N del gradiente che è stata ridotta è sprecata sul rank r. Il reduce_scatter consegna esattamente lo shard che ogni rank possiede; i byte per rank sono gli stessi dell'allreduce (dato che l'allreduce è reduce_scatter + allgather) ma la seconda metà è sostituita più tardi dall'allgather degli shard di parametri. Il traffico netto sul filo è identico al DDP, la memoria è divisa.

```figure
cd-zero-shard
```

## Costruiscilo

`code/main.py` implementa:

- `flatten_params(module)` e `unflatten_into(module, flat)` che impacchettano i parametri di un modello in un unico tensore contiguo e li spacchettano indietro. Il layout piatto è ciò che rende lo sharding per rank una semplice slice.
- `ZeroOptimizer(model, world_size, rank, lr)` che possiede lo shard del rank della copia master e dei momenti di Adam.
- `step()` che esegue reduce_scatter sul gradiente piatto, applica Adam allo shard del rank e fa allgather dei parametri aggiornati.
- Una demo che addestra un MLP a 3 layer per 20 passi e stampa il budget di memoria per passo accanto a una baseline DDP pura.

Eseguilo:

```bash
python3 code/main.py
```

Output: loss per passo e la tabella di memoria che mostra come ZeRO-1 tenga 1/N dello stato dell'ottimizzatore su ogni rank contro la copia completa del DDP.

## Pattern di produzione sul campo

Tre pattern rendono ZeRO abbastanza robusto da essere messo in produzione.

**Il checkpointing con sharding conta.** Lo stato dell'ottimizzatore di ZeRO-1 è diviso tra i rank; il checkpoint deve registrare quale rank possiede cosa. La lezione 80 costruisce il manifest di checkpoint con sharding che riprende un'esecuzione ZeRO con la stessa dimensione del mondo. Senza di esso lo stato salvato è illeggibile al riavvio.

**La precisione mista è il punto.** ZeRO è una tecnica di precisione mista; ciò che viene distribuito è la copia master fp32. Eseguire ZeRO senza precisione mista paga la tassa di memoria sulla master fp32 senza il corrispondente guadagno del forward in fp16. Le esecuzioni di produzione abbinano sempre ZeRO ad autocast o a pesi bf16.

**Lo stage 1 è un guadagno quasi gratuito.** La comunicazione è identica al DDP in termini di banda. I risparmi di memoria sono lineari in N. L'unico costo è la contabilità per lo shard dell'ottimizzatore. Gli stack di produzione usano lo stage 1 per default, a meno che anche la memoria dei gradienti o dei parametri sia un problema. Lo stage 2 fa lo sharding dei gradienti senza banda aggiuntiva; solo lo stage 3 fa lo sharding dei parametri stessi, e per quella memoria scambia comunicazione per layer.

## Usalo

Pattern di produzione:

- **DeepSpeed ZeRO.** L'implementazione di riferimento. `deepspeed_config.json` seleziona lo stage 1/2/3 e le dimensioni delle partizioni.
- **PyTorch FSDP.** L'equivalente nativo di PyTorch. `ShardingStrategy.SHARD_GRAD_OP` è ZeRO-2; `FULL_SHARD` è ZeRO-3.
- **HuggingFace Accelerate.** Avvolge sia DeepSpeed sia FSDP sotto una configurazione uniforme.

## Mettilo in produzione

La lezione 79 (pipeline parallel) è l'asse di sharding ortogonale: invece di distribuire lo stato dell'ottimizzatore dello stesso modello, la pipeline distribuisce i layer tra i rank. La lezione 81 compone DDP + ZeRO nella demo end-to-end.

## Esercizi

1. Estendi a ZeRO-2 con lo sharding dei gradienti: ogni rank memorizza solo il gradiente del proprio shard, ottenuto azzerando la porzione fuori dallo shard dopo il backward.
2. Aggiungi un profiler di memoria che stampi l'uso effettivo di byte fp32 sul rank 0 rispetto alla previsione della formula.
3. Misura il tempo reale per passo del DDP puro contro ZeRO-1 e scomponilo in forward, backward, comunicazione.
4. Implementa il gradient clipping sotto ZeRO-1: la norma L2 va calcolata su tutti gli shard con un allreduce del quadrato della norma locale.
5. Implementa uno "ZeRO ingenuo" con allreduce invece di reduce_scatter, misura la differenza di tempo sul filo. Difendi la scelta di reduce_scatter con i numeri.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| ZeRO-1 | "Distribuisci l'ottimizzatore" | Ogni rank tiene 1/N della master fp32 + momenti di Adam |
| ZeRO-2 | "Distribuisci anche i gradienti" | Ogni rank scarta anche i gradienti fuori dal proprio shard dopo il reduce_scatter |
| ZeRO-3 | "Distribuisci i parametri" | Ogni rank tiene 1/N dei parametri fp16; allgather per layer nel forward |
| Copia master | "Pesi fp32" | La copia dei parametri ad alta precisione che l'ottimizzatore aggiorna |
| Reduce_scatter | "Dividi la somma" | Consegna a ogni rank solo il gradiente sommato del proprio shard |

## Letture consigliate

- [Rajbhandari et al, ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- [DeepSpeed ZeRO documentation](https://www.deepspeed.ai/tutorials/zero/)
- [PyTorch FSDP documentation](https://pytorch.org/docs/stable/fsdp.html)
- Phase 19 Lesson 76 - the reduce_scatter and allgather this lesson stands on
- Phase 19 Lesson 80 - sharded checkpointing the ZeRO state must use
