# Operazioni collettive da zero

> Le quattro operazioni collettive che tengono insieme l'addestramento distribuito sono allreduce, broadcast, allgather e reduce_scatter. Ogni altra primitiva offerta da un framework di addestramento è un wrapper attorno a queste. Costruiscile una volta su una mesh di `multiprocessing.Queue`, verificale contro un'implementazione di riferimento e il resto del percorso diventa impianto.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 Track C lessons 42-49
**Time:** ~90 min

## Obiettivi di apprendimento

- Implementare il ring allreduce in due passate (reduce-scatter poi allgather) e dimostrare che il volume di comunicazione per rank è 2(N-1)/N byte per elemento.
- Costruire broadcast, allgather e reduce_scatter sopra invii punto-a-punto su `multiprocessing.Queue`.
- Verificare ogni primitiva contro un riferimento `torch.distributed` gloo per lo stesso input.
- Difendere la scelta tra ring e tree in base alla forma del cluster, al limite inferiore di latenza e al tetto di banda.

## Il problema

Un allreduce ingenuo su N rank invia N volte il tensore a una radice e lo trasmette N volte indietro. La banda cresce come $O(N)$ per rank, la radice diventa un collo di bottiglia e il limite inferiore del tempo reale è il collegamento più lento per N. Il ring allreduce lo appiattisce in $2(N-1)$ chunk di dimensione $T/N$, quindi i byte per rank scendono a $2T(N-1)/N$, che si avvicina a $2T$ al crescere di N e non lo supera mai, qualunque sia la dimensione del cluster. Il tree allreduce vince con N piccolo e collegamenti ad alta latenza perché la profondità è di $\log_2(N)$ salti invece di $2(N-1)$. Scegli la topologia sbagliata per la forma del cluster e la GPU più lenta detta il tempo di step.

Ogni framework di addestramento distribuito che leggerai in questo percorso dipende da queste quattro primitive. PyTorch DDP sincronizza i gradienti con un allreduce per ogni bucket di parametri. ZeRO fa lo sharding dello stato dell'ottimizzatore con reduce_scatter e trasmette i parametri aggiornati con allgather. FSDP trasforma l'intero forward in allgather più reduce_scatter. Il pipeline parallel ha bisogno del broadcast per le attivazioni tra gruppi di stadi. Se non sai implementare le quattro collettive, non puoi ragionare sul perché l'addestramento si blocca, sul perché la discrepanza dei gradienti compare al rank 3 o sul perché la bolla della pipeline raddoppia quando cambi topologia.

## Il concetto

```mermaid
flowchart LR
  R0[rank 0] --> Q01[(queue 0 to 1)]
  Q01 --> R1[rank 1]
  R1 --> Q12[(queue 1 to 2)]
  Q12 --> R2[rank 2]
  R2 --> Q23[(queue 2 to 3)]
  Q23 --> R3[rank 3]
  R3 --> Q30[(queue 3 to 0)]
  Q30 --> R0
```

### Ring allreduce in due passate

Dividi il tensore in N chunk uguali indicizzati da 0 a N-1. Ogni rank possiede il chunk con indice uguale al proprio rank. La passata 1, reduce-scatter, esegue N-1 passi. Al passo s, il rank r invia il chunk (r - s) mod N al rank (r + 1) mod N e riceve il chunk (r - s - 1) mod N dal rank (r - 1) mod N, accumulando il chunk ricevuto nella propria copia locale. Dopo N-1 passi, il rank r possiede la somma completa per il chunk r. La passata 2, allgather, esegue altri N-1 passi e fa ruotare i chunk completati lungo l'anello finché ogni rank detiene la somma completa di ogni chunk.

| Primitiva | Byte per rank | Passi | Quando usarla |
|-----------|---------------|-------|---------------|
| Ring allreduce | 2T(N-1)/N | 2(N-1) | T grande, cluster omogeneo con banda ampia |
| Tree allreduce | T log2(N) | 2 log2(N) | T piccolo o collegamenti ad alta latenza |
| Broadcast | T | log2(N) albero | Inizializzazione dei parametri, configurazione scalare |
| Allgather | T(N-1)/N | N-1 | Forward con sharding, unshard di ZeRO |
| Reduce_scatter | T(N-1)/N | N-1 | Sharding dei gradienti di ZeRO |

### Mesh di code al posto di NCCL

NCCL gira su PCIe e NVLink con riduzioni delegate all'hardware. Su CPU non hai questo. Una `multiprocessing.Queue` per ogni arco dell'anello ti dà una consegna punto-a-punto ordinata con un solo produttore e un solo consumatore. La riduzione avviene in user space, quindi paghi l'overhead di Python, ma il pattern sul filo è identico al ring allreduce di NCCL. Ragiona sulla correttezza della versione a code e il comportamento sul cluster ne discende.

### Verifica contro gloo

Ogni primitiva arriva con un test unitario che confronta il suo output con `torch.distributed` inizializzato con il backend gloo sullo stesso tensore e con la stessa dimensione del mondo. Se il tuo ring allreduce diverge da gloo più dell'epsilon di float32, il test fallisce. La verifica contro un'implementazione di riferimento non è negoziabile; senza di essa la primitiva sembra corretta fino al passo 10000 di un vero addestramento.

```figure
ci-ring-allreduce
```

## Costruiscilo

`code/main.py` implementa:

- La classe `Mesh` che collega N istanze di `multiprocessing.Queue` in un anello ed espone `send(dst, tensor)` e `recv(src)` per rank.
- `ring_allreduce(mesh, rank, world_size, tensor)` che esegue l'algoritmo a due passate.
- `broadcast(mesh, rank, world_size, tensor, src)` su un albero logaritmico.
- `allgather(mesh, rank, world_size, tensor)` con N-1 rotazioni.
- `reduce_scatter(mesh, rank, world_size, tensor)` come prima metà dell'allreduce.
- `_gloo_reference(op, world_size, tensor)` che fa passare lo stesso input da `torch.distributed` con gloo per un confronto byte per byte.

Eseguilo:

```bash
python3 code/main.py
```

Output: una tabella di verifica per primitiva che confronta gli output della mesh di code e di gloo, seguita da un contatore di byte per rank che dimostra la scalabilità 2T(N-1)/N.

## Pattern di produzione sul campo

Tre pattern rendono le primitive abbastanza robuste da essere messe in produzione.

**Raggruppa i gradienti in bucket prima dell'allreduce.** Un modello da 1B parametri ha decine di migliaia di tensori di gradiente. Un allreduce per tensore paga N volte il limite inferiore di latenza. DDP raggruppa i gradienti in chunk da ~25 MB ed emette un allreduce per bucket; i tensori piccoli viaggiano a rimorchio di quelli grandi. Senza bucketing l'overhead di latenza domina lo step.

**Sovrapponi comunicazione e calcolo.** Il backward calcola i gradienti layer per layer in ordine inverso. Nel momento in cui il gradiente dell'ultimo layer è pronto, avvia il suo allreduce mentre il layer successivo continua a calcolare. PyTorch DDP lo realizza con hook di bucket pronto. La sovrapposizione dimezza il tempo di comunicazione visibile quando la rete ha margine.

**Scegli ring o tree in base alla dimensione del messaggio, non per fede.** NCCL include un rilevatore di topologia che sceglie ring per messaggi sopra ~1 MB e tree sotto. Il punto di incrocio è banda contro latenza: sopra 1 MB domina il termine di banda 2T(N-1)/N e vince il ring; sotto 1 MB vince il numero di salti log2(N). Fissare una sola topologia costa throughput sulla dimensione di messaggio sbagliata.

## Usalo

Pattern di produzione:

- **PyTorch DDP.** Chiama `dist.all_reduce` sui gradienti raggruppati in bucket dopo il backward. La dimensione del bucket è regolabile; il default di 25 MB è ragionevole per Ethernet a 100Gbit.
- **DeepSpeed ZeRO.** Emette reduce_scatter per fare sharding dei gradienti e allgather per ricostruire i parametri completi prima del forward. Le primitive della lezione sono esattamente le chiamate che fa ZeRO.
- **FSDP.** Il forward comincia con allgather per fare l'unshard del layer, calcola, poi riduce con reduce_scatter e scarta l'unshard. Stesse primitive, schedule diverso.

## Mettilo in produzione

Usa le primitive della mesh di code nelle lezioni 77-81. La lezione 77 collega l'allreduce a DDP. La lezione 78 collega reduce_scatter a ZeRO. La lezione 79 sposta le attivazioni della pipeline con send e recv punto-a-punto, non con una collettiva. La lezione 81 compone tutte e quattro nella demo end-to-end.

## Esercizi

1. Aggiungi una variante tree allreduce e passa tra ring e tree in base alla dimensione del messaggio. Misura il punto di incrocio.
2. Aggiungi un `recv_timeout_ms` così che un rank bloccato faccia emergere un errore di scadenza invece di restare appeso per sempre.
3. Sostituisci `multiprocessing.Queue` con socket TCP per le quattro primitive. Stessi test, filo vero.
4. Aggiungi un hook di strumentazione della banda così che il contatore di byte per rank scriva su JSONL.
5. Confronta il tempo reale di ring contro tree su 4 rank per tensori da 1KB, 1MB, 16MB. Difendi il punto di incrocio in modo empirico.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| Allreduce | "Somma tra i rank" | Dopo la chiamata ogni rank detiene lo stesso tensore ridotto |
| Ring | "La topologia veloce" | N-1 chunk di dimensione T/N percorrono il ciclo due volte |
| Tree | "La topologia logaritmica" | La riduzione segue un albero binario; la profondità è di log2(N) salti |
| Allgather | "Concatena gli shard" | Ogni rank finisce con lo shard di ogni altro rank |
| Reduce_scatter | "Dividi la somma" | Ogni rank finisce con la somma di un solo chunk |
| Bucket | "Fondi i tensori piccoli" | Unisci N piccoli allreduce in uno grande |

## Letture consigliate

- [PyTorch Distributed: NCCL collectives](https://pytorch.org/docs/stable/distributed.html#collective-functions)
- [Horovod ring allreduce paper](https://arxiv.org/abs/1802.05799)
- [NCCL topology and algorithm selection](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html)
- [Patarasuk and Yuan, Bandwidth optimal allreduce algorithms](https://www.cs.fsu.edu/~xyuan/paper/09jpdc.pdf)
- Phase 10 Lesson 05 - distributed training overview
- Phase 19 Lesson 77 - DDP wired on top of these primitives
