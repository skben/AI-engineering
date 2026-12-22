# Checkpoint con sharding e ripresa atomica

> Un job di addestramento da 70B parametri viene fermato da un guasto di nodo ogni poche ore. Il formato del checkpoint decide se perdi 30 minuti o 30 ore. Un checkpoint con sharding scrive in parallelo lo shard di ogni rank e registra la proprietà in un manifest. La ripresa carica lo shard di ogni rank dal suo file, ricostruisce lo stato con la stessa dimensione del mondo e l'ottimizzatore procede come se nulla fosse successo. La scrittura atomica impedisce che un checkpoint a metà avveleni la ripresa successiva.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 Track C lessons 42-49
**Time:** ~90 min

## Obiettivi di apprendimento

- Salvare un checkpoint multi-rank come file di shard per rank più un manifest che registra quale rank possiede cosa.
- Usare il pattern di scrittura atomica (scrivi su un percorso temporaneo poi rinomina) così che un crash a metà scrittura non produca mai un checkpoint a metà.
- Riprendere dal manifest, verificando lo stato byte per byte sia per i parametri fp16 sia per lo stato dell'ottimizzatore ZeRO su ogni rank.
- Difendere lo schema del manifest dai tre modi di fallimento: cambio della dimensione del mondo, mancata corrispondenza del numero di shard e scrittura parziale.

## Il problema

Un checkpoint puro legge tutti i parametri e lo stato dell'ottimizzatore sul rank 0, raccoglie e scrive un unico file. Per un modello da 70B sono 1.1 TB di stato attraverso la porta di rete di un solo rank. La scrittura blocca ogni altro rank, che resta inattivo in attesa della raccolta. La banda di IO è quella del collegamento di rete della singola GPU più lenta, non quella aggregata. Su un cluster reale il passaggio raccogli-poi-scrivi può durare più dell'ora di addestramento precedente, il che significa che il job produce meno di un checkpoint per giorno di addestramento.

I checkpoint con sharding ribaltano il pattern: ogni rank scrive in parallelo il proprio shard nel proprio file. Il manifest registra quale rank possedeva quale shard, così la ripresa può rimettere ogni shard dove stava. La banda di scrittura aggregata scala con il cluster. Un checkpoint da 1 TB che richiedeva 4 ore attraverso un rank ne richiede 4 minuti attraverso 64 rank. Inoltre il manifest ti dà un contratto per le riprese incompatibili: un cambio di dimensione del mondo è rilevabile, le scritture parziali sono rilevabili e il percorso di caricamento può fallire rumorosamente invece di usare in silenzio dati vecchi.

## Il concetto

```mermaid
flowchart TD
  S0[rank 0 state] --> W0[write rank0.bin.tmp]
  S1[rank 1 state] --> W1[write rank1.bin.tmp]
  S2[rank 2 state] --> W2[write rank2.bin.tmp]
  S3[rank 3 state] --> W3[write rank3.bin.tmp]
  W0 & W1 & W2 & W3 --> M[write manifest.json.tmp]
  M --> R[rename all .tmp to final names]
  R --> Done[checkpoint complete]
```

### Schema del manifest

```json
{
  "world_size": 4,
  "step": 1234,
  "wall_clock_seconds": 4521,
  "shards": [
    {"rank": 0, "path": "rank0.bin", "sha256": "...", "param_shard_offset": 0, "param_shard_numel": 65536},
    {"rank": 1, "path": "rank1.bin", "sha256": "...", "param_shard_offset": 65536, "param_shard_numel": 65536}
  ],
  "schema_version": 1
}
```

Tre campi sono portanti. `world_size` fa fallire rumorosamente una ripresa con dimensione diversa invece di corrompere in silenzio. `sha256` per shard intercetta scritture parziali o corrotte. `param_shard_offset` e `param_shard_numel` per shard permettono al loader di ricostruire il tensore piatto dei parametri nella posizione corretta.

### Scrittura atomica

Il pattern standard: scrivi ogni shard su `<name>.tmp`, scrivi il manifest su `manifest.json.tmp`, fai fsync di ciascuno, rinomina gli shard e rinomina il manifest per ultimo. Un singolo rename POSIX all'interno dello stesso filesystem è atomico: o il nuovo file è presente per intero o lo è il vecchio. Un insieme di rename non è una transazione, quindi il rename del manifest è il punto di commit, e il loader controlla ogni shard contro gli hash del manifest. Scrivi ogni checkpoint nella propria directory di step; così un crash prima del rename del manifest lascia il checkpoint precedente come quello attivo. Riusare un'unica directory rompe questa garanzia, perché i rename degli shard sostituiscono i vecchi shard prima che arrivi il nuovo manifest. Senza scrittura atomica un crash può lasciare uno shard parziale con un manifest presente che punta a esso, e il caricamento corrompe lo stato dell'ottimizzatore alla ripresa.

### Tre modi di fallimento da cui lo schema deve difendersi

| Fallimento | Sintomo | Difesa |
|------------|---------|--------|
| Cambio della dimensione del mondo | ripresa con N=8 con un manifest di N=4 | mancata corrispondenza di world_size nel manifest, fallisci rumorosamente |
| Mancata corrispondenza del numero di shard | la ripresa vede meno file rank*.bin degli shard nel manifest | enumera gli shard, verifica che ognuno esista |
| Scrittura parziale | file di shard troncato a metà flush | verifica sha256 al caricamento |

Ogni difesa rifiuta presto il caricamento sbagliato; l'alternativa è una corruzione silenziosa che emerge 100 passi dopo, quando la loss va a NaN.

### Perché file per rank e non un unico grande file

La scrittura concorrente su un file via `O_APPEND` funziona su POSIX per scritture allineate al byte, ma in pratica gli offset dentro uno shard coprono regioni di dimensione MB e a dominare è il locking. I file per rank non hanno contesa e beneficiano dello striping quando il filesystem sottostante è parallelo (Lustre, GPFS). Gli stack di produzione (DeepSpeed, FSDP, NeMo) usano tutti file per rank per questo motivo.

```figure
ci-sharded-checkpoint
```

## Costruiscilo

`code/main.py` implementa:

- La dataclass `ShardManifest` con lo schema sopra più `to_json`/`from_json`.
- `save_sharded(state_dict_per_rank, dir, step)` che scrive lo stato binario di ogni rank nel proprio file con il pattern atomico temp-poi-rename, poi scrive il manifest.
- `load_sharded(dir, expected_world_size)` che legge il manifest, verifica lo sha256 di ogni shard e restituisce gli state dict per rank.
- Un test di andata e ritorno: costruisci lo stato per rank, salva, carica, verifica l'uguaglianza byte per byte.

Eseguilo:

```bash
python3 code/main.py
```

Output: 4 file di shard più il manifest scritti, poi ricaricati con verifica byte per byte.

## Pattern di produzione sul campo

Tre pattern rendono il checkpoint abbastanza robusto da essere messo in produzione.

**Scrittura asincrona.** Gli stack di produzione emettono la scrittura del checkpoint su un thread o processo separato, così l'addestramento continua. La barriera è al checkpoint successivo: non iniziare il salvataggio seguente finché il precedente non è completo. Il flag `async_io` di DeepSpeed fa esattamente questo. La lezione tiene la scrittura sincrona così che i passaggi siano visibili.

**Prima disco locale veloce, poi upload asincrono.** Scrivi su NVMe locale (veloce) poi fai l'upload asincrono su S3 o GCS. Il pattern a due livelli mantiene veloce il checkpoint dentro il cluster per la ripresa e intanto spedisce fuori dal cluster una copia durevole per l'archivio. Il manifest porta il percorso locale; un manifest di upload porta il percorso remoto.

**La rotazione conta.** Le esecuzioni di produzione tengono gli ultimi K checkpoint (tipicamente 3-5) e ruotano il più vecchio. Senza rotazione il disco si riempie a metà esecuzione e il checkpoint successivo fallisce. Con la rotazione il salvataggio successivo elimina prima il più vecchio, liberando il budget.

## Usalo

Pattern di produzione:

- **Checkpointing di DeepSpeed.** `deepspeed.save_checkpoint(tag=step)` scrive file per rank e un file `latest` che punta al tag attivo.
- **Checkpointing di PyTorch FSDP.** `torch.distributed.checkpoint` salva lo stato con sharding con un `Planner` che decide il layout per rank.
- **NeMo.** Avvolge DeepSpeed e FSDP con un'API uniforme `save_to_checkpoint` che aggiunge metadati.

## Mettilo in produzione

La lezione 81 salva un checkpoint con sharding dell'esecuzione end-to-end DDP+ZeRO e lo ricarica con la stessa dimensione del mondo per dimostrare che il contratto di ripresa regge.

## Esercizi

1. Aggiungi la scrittura asincrona: avvia il salvataggio in un thread e lascia continuare l'addestramento. Blocca il salvataggio successivo finché il precedente non è completo.
2. Aggiungi una rotazione `last_5_steps`: tieni i 5 checkpoint più recenti, elimina il più vecchio prima di salvarne uno nuovo.
3. Aggiungi un percorso di verifica rapida solo-CRC per il ricaricamento nel ciclo interno (la rotazione promuove un checkpoint a nuovo attivo senza sha256 completo).
4. Aggiungi un caricamento con dimensione del mondo diversa: ribilanciamento degli shard da N=4 a N=8 leggendo il manifest, concatenando e rifacendo lo sharding.
5. Aggiungi un upload su un S3 finto (una seconda directory) e scrivi il manifest di upload. Difendi la politica di storage a due livelli.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| Checkpoint con sharding | "Salvataggio per rank" | Ogni rank scrive in parallelo il proprio file di shard |
| Manifest | "Indice" | File JSON che registra percorsi, offset e sha256 degli shard |
| Scrittura atomica | "tmp poi rename" | Scrivi su .tmp poi rename POSIX, così un crash lascia attivo il file precedente |
| Scrittura parziale | "Shard troncato" | Un crash durante la scrittura produce uno shard corrotto; lo sha256 lo intercetta |
| Rotazione | "Tieni gli ultimi K" | Elimina il checkpoint più vecchio prima di scriverne uno nuovo per limitare l'uso del disco |

## Letture consigliate

- [DeepSpeed checkpointing](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html)
- [PyTorch torch.distributed.checkpoint](https://pytorch.org/docs/stable/distributed.checkpoint.html)
- [POSIX rename atomicity](https://pubs.opengroup.org/onlinepubs/9699919799/functions/rename.html)
- Phase 19 Lesson 78 - the ZeRO state this checkpoint is shaped to save
- Phase 19 Lesson 81 - the end-to-end demo round-trips the saved state
