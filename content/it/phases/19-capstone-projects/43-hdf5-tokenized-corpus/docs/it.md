# Corpus tokenizzato in HDF5

> Il corpus scaricato deve finire in un layout da cui il trainer possa leggere in streaming alla massima velocità. JSONL su disco non sopravvive a 16 worker del dataloader. HDF5 con un dataset di interi ridimensionabile e a chunk, sì. Questa lezione costruisce la tokenizzazione in streaming in un dataset HDF5 ridimensionabile, la scrittura suddivisa su più file, le letture a chunk in fase di addestramento e un dataloader a finestra scorrevole che produce sequenze di lunghezza fissa con il giusto packing.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 30-37
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Trasmettere documenti in streaming in un dataset HDF5 di interi ridimensionabile, con chunking deterministico.
- Suddividere la scrittura su più file HDF5, in modo che i guasti siano circoscritti e il parallelismo sia possibile.
- Rileggere i token attraverso il layout a chunk di HDF5 appoggiato alla page cache, così il dataloader copia nei buffer del batch solo al momento del batch.
- Implementare un dataloader a finestra scorrevole che emette sequenze di addestramento di lunghezza fissa con regole di packing esplicite.

## Il problema

Un moderno addestramento di modelli linguistici legge token a centinaia di migliaia di campioni al secondo su decine di worker. JSONL su disco muore al primo page fault a cache fredda: il parser JSON è lento, i confini dei documenti non sono indirizzabili e raggiungere "il campione 4,217,884" richiede di scansionare il file. Anche Parquet, che comprime bene, è poco adatto perché il trainer non vuole colonne; vuole un flusso piatto di token con accesso casuale $O(1)$.

HDF5 va bene perché offre un dataset di soli interi, a chunk e ridimensionabile, i cui chunk sono adatti alla page cache in lettura. Il trainer chiede una fetta `tokens[3_200_000 : 3_208_192]` e HDF5 copia l'hyperslab richiesto dalla page cache in un array NumPy appena allocato. Il costo è un file handle aperto e un'impronta in page cache pari a un chunk per worker, trascurabile rispetto al costo di decodificare JSONL.

Il problema di costruzione è rendere onesto il lato scrittura. I dataset ridimensionabili si usano facilmente male: scrivi un documento alla volta e il file HDF5 si frammenta fino a diventare inutilizzabile. Scrivi tutti i documenti in un solo resize e la morte del processo fa perdere l'intero shard. La disciplina giusta è buffer-poi-estendi, con una dimensione di buffer pari a quella del chunk, e una scrittura suddivisa che ripartisce il carico su più file, così un crash perde al massimo uno shard.

## Il concetto

```mermaid
flowchart TD
  JSONL[JSONL documents] --> Tokenize[Tokenize incrementally]
  Tokenize --> Buffer[Append to in-memory buffer]
  Buffer --> Flush{buffer >= chunk?}
  Flush -- no --> Tokenize
  Flush -- yes --> Resize[Resize HDF5 dataset]
  Resize --> Write[Write buffer to new range]
  Write --> Buffer
  Buffer --> Close[Final flush + close]
  Close --> ShardDone[Shard file finalized]
  ShardDone --> MMapRead[Chunked read]
  MMapRead --> Window[Sliding-window dataloader]
  Window --> Train[Train batch]
```

### HDF5 ridimensionabile fatto bene

Il dataset dei token viene creato con `maxshape=(None,)` e un `chunks=(chunk_size,)` fisso. La scrittura procede mettendo i token in buffer in un array NumPy di lunghezza `chunk_size`. Quando il buffer si riempie, il dataset viene ridimensionato esattamente di `chunk_size` e il buffer viene scritto nel nuovo intervallo. A fine shard il buffer residuo viene scritto in un intervallo finale parziale. Ogni scrittura è contigua e allineata ai chunk, tranne l'ultima, che il lettore è istruito a troncare al `token_count` registrato negli attributi HDF5 dello shard.

### Scrittura suddivisa in shard

Un singolo file HDF5 è un singolo punto di fallimento. La pipeline scrive gli shard in parallelo: ogni shard in ingresso della lezione 42 della Phase 19 produce uno shard HDF5 in uscita. Un indice `shards.json` registra, per ogni shard, il percorso del file, il numero di token, il numero di documenti e uno sha256 sui token. Il trainer legge `shards.json` per calcolare gli offset globali e per validare il corpus.

### Lettura a chunk

In fase di addestramento ogni worker apre la sua quota di file HDF5 in modalità `swmr=True` e chiede `tokens[start:stop]`. Il layout a chunk di HDF5 rende questa una lettura economica quando il chunk è caldo: h5py non mappa il file in memoria, legge interi chunk attraverso la chunk cache di HDF5 e la page cache del sistema operativo, poi copia fuori l'hyperslab richiesto. Il worker non materializza mai l'intero file: la fetta viene copiata nel buffer del batch del dataloader, che a sua volta la copia in un tensore di addestramento in pinned memory al momento del batch. Il percorso caldo ha una syscall per transizione di chunk; tutto il resto è accesso alla RAM.

### Dataloader a finestra scorrevole

Il dataloader è l'unica fase che conosce la lunghezza delle sequenze di addestramento. Sceglie un indice di partenza casuale nel flusso globale di token, legge `window_size + 1` token e restituisce `(input, target) = (tokens[:-1], tokens[1:])`. I confini dei documenti non vengono imposti: una finestra può a cavallo di due documenti, con un `boundary_token_id` esplicito fra loro, così il modello impara a usare il separatore. È la regola di packing standard; è anche la regola che un principiante dimentica, finendo con un corpus fatto per l'8 percento di token di confine da addestrare e per il 92 percento di testo naturale.

```figure
cc-hdf5-corpus
```

## Costruiscilo

`code/main.py` implementa:

- `Tokenizer` - un tokenizer deterministico a livello di byte, abbastanza buono per la demo. L'interfaccia è `encode(text) -> list[int]` e `vocab_size`.
- `HDF5ShardWriter` - apre un dataset di interi ridimensionabile, mette i token in buffer fino alla dimensione del chunk, ridimensiona e scrive a passi di dimensione fissa, registra `token_count` e `sha256` come attributi HDF5 alla chiusura.
- `ShardedTokenizationPipeline` - itera sui documenti in ingresso, li instrada a un writer ed emette un indice `shards.json`.
- `MmapTokenStore` - apre i file shard per letture a chunk (il nome è una comodità; h5py legge chunk, non mappa il file in memoria), calcola gli offset globali, espone una sola API `get_slice(start, stop)`.
- `SlidingWindowDataloader` - sceglie finestre casuali dal flusso globale e produce array NumPy `(input_ids, target_ids)`.

Una demo in fondo al file costruisce un piccolo corpus in memoria, lo tokenizza in due shard, li apre per letture a chunk, esegue il dataloader per 10 batch e stampa la forma di ogni batch e un checksum.

Eseguilo:

```bash
python3 code/main.py
```

Lo script esce con zero e stampa i checksum dei batch.

## Pattern di produzione

Quattro pattern portano questa lezione a un vero addestramento.

**La dimensione del chunk è uguale alla lettura tipica.** Il trainer legge `window_size + 1` token per campione. Imposta il chunk HDF5 a un multiplo di `window_size` e le letture sono allineate alla page cache. Chunk non corrispondenti dimezzano il throughput perché ogni campione tocca due chunk.

**Il conteggio dei token negli attributi, non nel dataset.** La fetta finale del dataset può essere parzialmente piena perché la dimensione del chunk non divide il confine del documento. Salva il vero `token_count` come attributo HDF5 del dataset e fai troncare il lettore a quel valore. Senza questo il lettore esce dalla fine finendo su token azzerati di padding e il modello impara a predire zero.

**sha256 per shard con verifica parallela.** Ogni shard ha il proprio sha256 sui byte dei token. Il trainer può verificare tutti gli shard in parallelo prima che l'addestramento parta. Uno sha256 sbagliato fa fallire l'esecuzione subito, non all'epoch tre dopo sedici ore.

**`swmr=True` su entrambi i lati, con `libver="latest"` sul writer.** La modalità Single-Writer-Multiple-Reader richiede che il writer apra con `libver="latest"`, crei tutti i dataset in anticipo, poi imposti `file.swmr_mode = True`. Dopo di che il writer deve chiamare `dataset.flush()` dopo ogni resize, così i worker lettori (aperti con `swmr=True`) vedono dati consistenti. Saltare `libver="latest"` o abilitare SWMR dopo modifiche strutturali è una fonte comune di errori "file is locked".

## Usalo

Pattern di produzione:

- **Un HDF5 per shard sorgente.** Il downloader (lezione 42) emette uno shard per URL; la tokenizzazione (questa lezione) emette un HDF5 per shard sorgente. La mappatura 1:1 rende banali la ripresa e il recupero da guasti parziali.
- **Id del token di confine.** Il token di confine fa parte del vocabolario del tokenizer ed è l'unico token che il dataloader inietta. La loss di addestramento maschera il token di confine se il modello deve ignorarlo; altrimenti impara a usarlo come separatore di sequenza.
- **`shards.json` come fonte di verità.** Aggiungere uno shard significa scrivere l'HDF5, calcolarne lo sha256 e aggiungere una voce. Il trainer legge il file una volta all'avvio e non tocca mai l'elenco della directory.

## Mettilo in produzione

`outputs/skill-hdf5-tokenized-corpus.md` descriverebbe, in un progetto reale, quale tokenizer alimenta la pipeline, quale dimensione di chunk corrisponde alla finestra del trainer, dove vive `shards.json` nel controllo di versione e come i worker del dataloader vengono ripartiti sui file. Questa lezione fornisce il motore.

## Esercizi

1. Aggiungi un flag `--compression gzip` al writer HDF5 e misura il costo in throughput sul corpus della demo. Difendi il valore predefinito scelto.
2. Aggiungi un seed deterministico al dataloader a finestra scorrevole e verifica che due esecuzioni con lo stesso seed producano batch identici.
3. Aggiungi una modalità `--validate` che legge ogni shard, ricalcola lo sha256 sui suoi token e lo confronta con `shards.json`. La CI dovrebbe eseguirla prima dell'inizio dell'addestramento.
4. Confronta il throughput del dataloader con dimensioni di chunk pari a, metà di e il doppio della dimensione della finestra. Riporta l'effetto sulla page cache.
5. Aggiungi un flag `--max-document-tokens` che tronca i documenti molto lunghi in fase di scrittura. Difendi il compromesso rispetto al decidere in fase di lettura.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Resizable dataset | "Append-only" | Un dataset HDF5 con `maxshape=(None,)` che cresce tramite chiamate `resize` a passi della dimensione di un chunk |
| Chunked layout | "Come lo salva HDF5" | Blocchi su disco di dimensione fissa che HDF5 legge e mette in cache come un'unica unità, così il dataloader può leggere un intervallo contiguo a basso costo |
| `swmr` mode | "Lettura durante la scrittura" | Modalità Single-Writer-Multiple-Reader che permette ai worker del dataloader di condividere il file in sicurezza |
| Shard index | "shards.json" | L'indice durevole di tutti gli shard di token con offset e hash dei contenuti |
| Sliding window | "Campione di addestramento" | Una fetta di lunghezza fissa del flusso globale di token che il trainer accoppia con il suo target traslato di uno |

## Letture consigliate

- [HDF5 chunking documentation](https://support.hdfgroup.org/documentation/hdf5/latest/hdf5_chunking.html) - il layout a chunk e ridimensionabile del dataset usato in questa lezione
- [h5py user guide](https://docs.h5py.org/en/stable/) - binding Python per HDF5
- [h5py chunked storage](https://docs.h5py.org/en/stable/high/dataset.html#chunked-storage) - come h5py legge i dataset a chunk e dimensiona la chunk cache
- Phase 19 · 42 - il downloader di cui questa lezione tokenizza l'output
- Phase 19 · 44 - lo schedule coseno che consuma questo dataloader
- Phase 19 · 45 - il ciclo AMP che avvolge il passo di addestramento
