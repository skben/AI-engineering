# Downloader di corpus di grandi dimensioni

> L'addestramento di un modello linguistico comincia molto prima del primo forward pass. Il corpus deve arrivare su disco, decompresso, deduplicato e indirizzabile, con la strategia di ripresa già pensata prima che la rete cada al 4 percento. Questa lezione costruisce un downloader in streaming che scarica shard compressi, li decomprime al volo con Zstandard, calcola le impronte dei quasi-duplicati tramite MinHash più locality-sensitive hashing e scrive un manifest degli shard di cui il resto della pipeline può fidarsi.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 30-37
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Scaricare shard remoti in streaming con `urllib` e decomprimerli con `zstandard` senza tenere l'intero file in memoria.
- Riprendere i download parziali inviando richieste HTTP `Range` a partire da un offset di byte verificato.
- Costruire una firma MinHash per documento e inserirla in bucket con LSH, in modo che i quasi-duplicati collidano.
- Emettere un manifest degli shard con hash del contenuto, dimensione in byte, numero di documenti e verdetto di deduplicazione.

## Il problema

La prima volta che addestri su un corpus da 200 GB la rete cade al 41 percento e lo script termina con un'eccezione di `urllib`. La seconda volta cade al 78 percento. Al 99 percento hai riscritto il ciclo tre volte. I due fallimenti che devi prevedere fin dal primo minuto sono la ripresa del download parziale e la rimozione dei documenti duplicati. Entrambi hanno soluzioni ben note; entrambi vengono di solito saltati perché la pipeline nasce come una chiamata `requests.get` di una riga che poi ha messo i denti.

La ripresa è un problema HTTP. Il server deve rispettare `Range`, il client deve confrontare l'offset verificato con un record su disco, e l'offset verificato deve sopravvivere alla morte del processo. Se offset e file divergono anche di un solo byte, il download ripreso scrive spazzatura e il corpus risulta corrotto in un modo che emerge solo durante la tokenizzazione.

La deduplicazione è un problema di firme. La deduplicazione con hash esatto non vede i quasi-duplicati: lo stesso articolo di Wikipedia compare con tre diversi footer standard, lo stesso file di codice con un'intestazione di licenza diversa, lo stesso post di blog con un parametro di tracciamento su ogni link. MinHash più LSH li cattura a costo sublineare. Il costo è una firma per documento e una ricerca in bucket per firma.

## Il concetto

```mermaid
flowchart TD
  Source[Remote shard URLs] --> Plan[Plan manifest entries]
  Plan --> Download[Streaming GET with Range]
  Download --> Verify[Hash partial bytes]
  Verify -->|mismatch| Resume[Issue Range request]
  Verify -->|match| Decompress[Stream through zstd]
  Decompress --> Iterate[Iterate JSONL documents]
  Iterate --> Sig[MinHash signature]
  Sig --> Bucket[LSH bucket lookup]
  Bucket -->|new| Keep[Append to shard]
  Bucket -->|near-duplicate| Drop[Drop with verdict]
  Keep --> Manifest[Update manifest entry]
  Drop --> Manifest
  Manifest --> Done[Shard manifest emitted]
```

### Streaming con `urllib`

`urllib.request.urlopen` della libreria standard restituisce un oggetto simile a un file. Avvolgilo in uno `zstandard.ZstdDecompressor().stream_reader` e i byte fluiscono dalla rete attraverso il decompressore fino all'iteratore dei documenti, senza mai materializzare in memoria lo shard compresso o quello decompresso. L'unico costo di memoria è il buffer di riga, la firma MinHash del documento corrente e l'indice LSH.

### Ripresa con `Range`

Il downloader scrive due file per shard: lo shard stesso e un checkpoint `.partial.json`. Il checkpoint registra `verified_bytes`, `expected_size`, `sha256_prefix` (calcolato sui primi `verified_bytes` byte) e l'URL sorgente. All'avvio il downloader legge il checkpoint, ricalcola `sha256_prefix` sui byte presenti su disco e riprende solo se l'hash ricalcolato coincide. Se l'hash è sbagliato, il parziale viene scartato e il download riparte dal byte zero. La corruzione silenziosa è impossibile perché i byte verificati vengono controllati, non dati per scontati.

### MinHash più LSH

MinHash stima la similarità di Jaccard di due insiemi in spazio fisso. Per un documento l'insieme è formato dagli shingle (n-grammi sovrapposti) del suo testo. La firma è composta da `k` valori di hash minimi, uno per ciascuna funzione di hash indipendente. Due documenti con similarità di Jaccard `s` hanno probabilità `s` di coincidere su una qualsiasi componente della firma.

LSH poi raggruppa le `k` componenti in `b` bande di `r` righe ciascuna, dove `k = b * r`. Due documenti collidono in almeno una banda con probabilità `1 - (1 - s^r)^b`, che è una soglia netta intorno al valore di `s` su cui regoli `(b, r)`. La soglia tipica per la deduplicazione di un corpus è `s = 0.8`, che la letteratura di ricerca su LSH raggiunge con `k = 128`, `b = 32`, `r = 4`.

### Il manifest degli shard come contratto

L'unico output durevole del downloader è il manifest. Il manifest contiene, per ogni shard, l'URL, il numero di byte decompressi, il numero di documenti, il numero di documenti unici dopo la deduplicazione e lo sha256 del file shard finale. La tokenizzazione a valle legge il manifest, non l'elenco della directory. Se uno shard manca o il suo sha256 è sbagliato, il manifest dice alla fase successiva di rifiutarsi di partire. Il manifest è il confine decisivo tra "i dati sono scaricati" e "i dati sono scaricati e verificabili".

```figure
cap-corpus-downloader
```

## Costruiscilo

`code/main.py` implementa:

- `ShardPlanner` - legge un elenco di URL di shard e produce le voci pianificate del manifest.
- `StreamingDownloader` - apre uno stream `urllib` con `Range` opzionale, scrive su un file temporaneo, aggiorna il checkpoint `.partial.json` a ogni chunk e verifica il prefisso sha256 alla ripresa.
- `ZstdDocIterator` - avvolge lo stream simile a un file in `zstandard.ZstdDecompressor` e produce un documento per riga.
- `MinHasher` - produce una firma a `k` componenti per una stringa usando una famiglia fissa di seed di hash.
- `LSHIndex` - raggruppa le firme in bucket per banda e segnala le collisioni.
- `Dedup` - combina hasher e indice per etichettare ogni documento `keep` o `near_duplicate` insieme all'id dello shard corrispondente.
- `ManifestWriter` - raccoglie le statistiche per shard e scrive `manifest.json`.

Una demo in fondo al file costruisce su disco un piccolo corpus sintetico, lo comprime con `zstandard`, lo scarica tramite un URL `file://`, lo deduplica e stampa il manifest.

Eseguilo:

```bash
python3 code/main.py
```

Lo script esce con zero e stampa un riepilogo del manifest.

## Pattern di produzione

Quattro pattern portano questa lezione a corpus reali.

**Checkpoint prima della scrittura.** Il `.partial.json` deve essere `fsync`-ato prima che i byte vengano aggiunti allo shard. Altrimenti una perdita di corrente inverte l'ordine: byte dello shard su disco, checkpoint senza di essi, la ripresa successiva crede di avere meno byte verificati di quanti ne abbia, e i byte duplicati del suffisso corrompono il file. Prima il checkpoint, poi la scrittura. È la stessa disciplina di un write-ahead log.

**Indice LSH suddiviso in shard.** Un singolo indice LSH sull'intero corpus non sta in RAM alla scala di 200 GB. Partiziona l'indice LSH in base all'hash della prima banda, salva le partizioni su disco e consulta solo la partizione in cui finirebbe una nuova firma. Il costo è una lettura da disco in più per documento; il vantaggio è che l'indice LSH non è più un tetto rigido di memoria.

**Tombstone, non cancellazione.** I duplicati scartati vengono registrati nel manifest con verdetto `near_duplicate` e l'id dello shard del documento con cui sono collisi. Cancellarli perde il legame tra il duplicato e il suo originale. Il tombstone preserva la traccia di audit e permette a un passaggio a valle di cambiare idea sulla soglia.

**sha256 per shard nel manifest, più uno sha256 del manifest.** Anche il manifest stesso ha un hash del contenuto. Le fasi a valle verificano l'hash del manifest prima di fidarsi delle voci per shard. Senza questo il manifest è una superficie d'attacco silenziosa: chi riesce a modificare un singolo file può corrompere l'intera pipeline.

## Usalo

Pattern di produzione:

- **Ripresa a ogni esecuzione CI.** I runner CI sono effimeri. Il downloader deve presumere un disco nuovo a ogni esecuzione e recuperare dalla cache o dal remoto. `--cache-dir` è un flag di prima classe.
- **Deduplicazione prima della tokenizzazione.** La tokenizzazione è costosa. Eseguirla due volte sullo stesso documento costa il doppio per la stessa curva di loss. La deduplicazione sta a monte della tokenizzazione, non a valle.
- **Manifest come merge gate.** L'addestramento legge lo sha256 del manifest da un commit fissato. Una nuova versione del dataset richiede un nuovo commit del manifest. Il legame tra codice e dati è git, non il folklore.

## Mettilo in produzione

`outputs/skill-corpus-downloader.md` descriverebbe, in un progetto reale, quali URL alimentano il downloader, come è organizzata la directory dei checkpoint, quali larghezza di shingle e tripla `(k, b, r)` usa la deduplicazione e dove vive il manifest nel controllo di versione. Questa lezione fornisce il motore.

## Esercizi

1. Aggiungi un flag `--shingle-width` e misura come cambia il verdetto di deduplicazione con larghezze 3, 5, 9. Difendi il valore predefinito scelto.
2. Aggiungi il supporto gzip accanto a zstd riconoscendo i magic byte. Il downloader non dovrebbe richiedere al chiamante di specificare il codec.
3. Aggiungi una modalità `--resume-only` che rifiuta di avviare un download nuovo se non trova un checkpoint. Utile in CI per evitare che un'esecuzione riscarichi per sbaglio 200 GB.
4. Sposta l'indice LSH su un file shelf o sqlite e misura il throughput rispetto alla variante in memoria.
5. Aggiungi all'avvio un controllo dello sha256 del manifest. Il downloader deve fallire in modo sicuro (fail closed) se il manifest su disco non coincide con l'hash del manifest in `manifest.lock`.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Shard | "Un file" | Una porzione autonoma del corpus con il proprio sha256, usata come unità di ripresa e deduplicazione |
| MinHash signature | "Impronta" | Uno sketch a `k` componenti di un insieme, in cui ogni componente è il minimo di un hash indipendente sull'insieme |
| LSH band | "Bucket" | Un gruppo di `r` componenti della firma usato come singola chiave di bucket per rilevare le collisioni |
| Verified bytes | "Offset di ripresa" | Byte su disco il cui prefisso sha256 coincide con il checkpoint; l'unico offset sicuro da cui riprendere |
| Manifest | "L'indice" | L'unico record durevole di ciò che il downloader ha prodotto, inclusi gli hash dei contenuti |

## Letture consigliate

- [RFC 7233](https://datatracker.ietf.org/doc/html/rfc7233) - richieste HTTP Range, il protocollo di ripresa
- [Zstandard format specification](https://datatracker.ietf.org/doc/html/rfc8478) - il formato di frame che rende sicura la decompressione in streaming
- [MinHash](https://en.wikipedia.org/wiki/MinHash) - la famiglia di firme usata in questa lezione
- [Locality-sensitive hashing](https://en.wikipedia.org/wiki/Locality-sensitive_hashing) - lo schema a bande dietro la soglia di deduplicazione
- Phase 19 · 43 - il corpus tokenizzato in HDF5 che il downloader alimenta
- Phase 19 · 44 - lo schedule coseno che addestra sul corpus
- Phase 19 · 45 - il ciclo AMP che consuma lo schedule
