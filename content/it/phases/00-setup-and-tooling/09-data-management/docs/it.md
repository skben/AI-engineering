# Gestione dei dati

> I dati sono il carburante. Il modo in cui li gestisci determina quanto vai veloce.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 0, Lesson 01
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Caricare, trasmettere in streaming e mettere in cache dataset con la libreria `datasets` di Hugging Face
- Convertire tra i formati CSV, JSON, Parquet e Arrow e spiegarne i compromessi
- Creare suddivisioni train/validation/test riproducibili con seed casuali fissi
- Gestire file di modelli e dataset di grandi dimensioni con `.gitignore`, Git LFS o DVC

## Il problema

Ogni progetto di AI parte dai dati. Devi trovare i dataset, scaricarli, convertirli da un formato all'altro, suddividerli per l'addestramento e la valutazione, e versionarli perché gli esperimenti siano riproducibili. Farlo a mano ogni volta è lento e soggetto a errori. Ti serve un flusso di lavoro ripetibile.

## Il concetto

```mermaid
graph TD
    A["Hugging Face Hub"] --> B["datasets library"]
    B --> C["Load / Stream"]
    C --> D["Local Cache<br/>~/.cache/huggingface/"]
    B --> E["Format Conversion<br/>CSV, JSON, Parquet, Arrow"]
    E --> F["Data Splits<br/>train / val / test"]
    F --> G["Your Training Pipeline"]
```

La libreria `datasets` di Hugging Face è il modo standard di caricare i dati nel lavoro di AI. Gestisce già di suo download, caching, conversione di formato e streaming.

```figure
s0-data-pipeline
```

## Costruiscilo

### Passo 1: installa la libreria datasets

```bash
pip install datasets huggingface_hub
```

### Passo 2: carica un dataset

```python
from datasets import load_dataset

dataset = load_dataset("stanfordnlp/imdb")
print(dataset)
print(dataset["train"][0])
```

Questo scarica il dataset IMDB di recensioni di film. Dopo il primo download, viene caricato dalla cache in `~/.cache/huggingface/datasets/`.

### Passo 3: streaming di dataset di grandi dimensioni

Alcuni dataset sono troppo grandi per stare sul disco. Lo streaming li carica riga per riga senza scaricarli per intero.

```python
dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)

for i, example in enumerate(dataset):
    print(example["title"])
    if i >= 4:
        break
```

Lo streaming ti restituisce un `IterableDataset`. Elabori le righe man mano che arrivano. L'uso di memoria resta costante, qualunque sia la dimensione del dataset.

### Passo 4: formati dei dataset

La libreria `datasets` usa Apache Arrow dietro le quinte. Puoi convertire in altri formati a seconda di cosa serve alla tua pipeline.

```python
dataset = load_dataset("stanfordnlp/imdb", split="train")

dataset.to_csv("imdb_train.csv")
dataset.to_json("imdb_train.json")
dataset.to_parquet("imdb_train.parquet")
```

Confronto tra formati:

| Formato | Dimensione | Velocità di lettura | Ideale per |
|--------|------|-----------|----------|
| CSV | Grande | Lenta | Leggibilità umana, fogli di calcolo |
| JSON | Grande | Lenta | API, dati annidati |
| Parquet | Piccola | Veloce | Analisi, query per colonne |
| Arrow | Piccola | La più veloce | Elaborazione in memoria (quello che `datasets` usa internamente) |

Nel lavoro di AI, Parquet è il formato migliore per l'archiviazione. Arrow è quello con cui lavori in memoria. CSV e JSON servono per lo scambio di dati.

### Passo 5: suddivisioni dei dati

Ogni progetto di ML ha bisogno di tre suddivisioni (split):

- **Train**: il modello impara da questa (di solito l'80%)
- **Validation**: la usi per controllare i progressi durante l'addestramento (di solito il 10%)
- **Test**: valutazione finale ad addestramento concluso (di solito il 10%)

Alcuni dataset arrivano già suddivisi. Quando non è così, suddividili tu:

```python
dataset = load_dataset("stanfordnlp/imdb", split="train")

split = dataset.train_test_split(test_size=0.2, seed=42)
train_val = split["train"].train_test_split(test_size=0.125, seed=42)

train_ds = train_val["train"]
val_ds = train_val["test"]
test_ds = split["test"]

print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
```

Imposta sempre un seed per la riproducibilità. Lo stesso seed produce ogni volta la stessa suddivisione.

### Passo 6: scarica e metti in cache i modelli

I modelli sono file grandi. La libreria `huggingface_hub` gestisce download e caching.

```python
from huggingface_hub import hf_hub_download, snapshot_download

model_path = hf_hub_download(
    repo_id="sentence-transformers/all-MiniLM-L6-v2",
    filename="config.json"
)
print(f"Cached at: {model_path}")

model_dir = snapshot_download("sentence-transformers/all-MiniLM-L6-v2")
print(f"Full model at: {model_dir}")
```

I modelli vengono messi in cache in `~/.cache/huggingface/hub/`. Una volta scaricati, nelle esecuzioni successive si caricano all'istante.

### Passo 7: gestisci i file di grandi dimensioni

I pesi dei modelli e i dataset di grandi dimensioni non devono finire in git. Hai tre opzioni:

**Opzione A: .gitignore (la più semplice)**

```
*.bin
*.safetensors
*.pt
*.onnx
data/*.parquet
data/*.csv
models/
```

**Opzione B: Git LFS (traccia i file grandi in git)**

```bash
git lfs install
git lfs track "*.bin"
git lfs track "*.safetensors"
git add .gitattributes
```

Git LFS conserva dei puntatori nel tuo repo e i file veri e propri su un server separato. GitHub ti dà 1 GB gratuito.

**Opzione C: DVC (data version control)**

```bash
pip install dvc
dvc init
dvc add data/training_set.parquet
git add data/training_set.parquet.dvc data/.gitignore
git commit -m "Track training data with DVC"
```

DVC crea piccoli file `.dvc` che puntano ai tuoi dati. I dati veri e propri stanno su S3, GCS o un altro backend di storage remoto.

| Approccio | Complessità | Ideale per |
|----------|-----------|----------|
| .gitignore | Bassa | Progetti personali, dati scaricati che puoi recuperare di nuovo |
| Git LFS | Media | Team che condividono i pesi dei modelli tramite git |
| DVC | Alta | Esperimenti riproducibili, dataset grandi, team |

Per questo corso basta `.gitignore`. Usa DVC quando devi riprodurre esattamente gli esperimenti su macchine diverse.

### Passo 8: pattern di storage

Lo **storage locale** va bene per dataset sotto i ~10 GB. La cache di HF lo gestisce automaticamente.

Lo **storage nel cloud** serve per tutto ciò che è più grande o condiviso tra più macchine:

```python
import os

local_path = os.path.expanduser("~/.cache/huggingface/datasets/")

# s3_path = "s3://my-bucket/datasets/"
# gcs_path = "gs://my-bucket/datasets/"
```

DVC si integra direttamente con S3 e GCS:

```bash
dvc remote add -d myremote s3://my-bucket/dvc-store
dvc push
```

Per questo corso lo storage locale è sufficiente. Lo storage nel cloud diventa rilevante quando fai fine-tuning su istanze GPU remote.

## Dataset usati in questo corso

| Dataset | Lezioni | Dimensione | Cosa insegna |
|---------|---------|------|----------------|
| IMDB | Tokenizzazione, classificazione | 84 MB | Basi della classificazione del testo |
| WikiText | Modellazione del linguaggio | 181 MB | Predizione del token successivo |
| SQuAD | Sistemi di QA | 35 MB | Question answering, span |
| Common Crawl (sottoinsieme) | Embedding | Variabile | Elaborazione del testo su larga scala |
| MNIST | Basi della visione | 21 MB | Fondamenti della classificazione di immagini |
| COCO (sottoinsieme) | Multimodale | Variabile | Coppie immagine-testo |

Non devi scaricarli tutti adesso. Ogni lezione specifica cosa le serve.

## Usalo

Esegui lo script di utility per verificare che tutto funzioni:

```bash
python code/data_utils.py
```

Questo scarica un piccolo dataset, lo converte, lo suddivide e stampa un riepilogo.

## Mettilo in produzione

Questa lezione produce:
- `code/data_utils.py` - utility riutilizzabile per il caricamento e il caching dei dati
- `outputs/prompt-data-helper.md` - prompt per trovare il dataset giusto per un compito

## Esercizi

1. Carica il dataset `glue` con la configurazione `mrpc` e ispeziona i primi 5 esempi
2. Fai lo streaming del dataset `c4` e conta quanti esempi riesci a elaborare in 10 secondi
3. Converti un dataset in Parquet e confronta la dimensione del file con quella del CSV
4. Crea una suddivisione train/val/test 70/15/15 con un seed fisso e verifica le dimensioni

### Suggerimenti

**Esercizio 1.** Chiama `load_and_inspect("glue", "mrpc")` da `code/data_utils.py`, oppure direttamente `load_dataset("glue", "mrpc")`, e stampa `ds["train"][:5]`. Ogni esempio deve avere i campi `sentence1`, `sentence2` e `label`.

**Esercizio 2.** Carica il dataset con `streaming=True`, come fa `stream_dataset`, e leggi gli esempi in un ciclo che si ferma quando `time.time()` supera l'istante di partenza più 10 secondi. Stampa il conteggio; eseguilo due volte, perché la prima esecuzione include l'apertura della connessione.

**Esercizio 3.** Salva lo stesso dataset con `to_csv` e `to_parquet`, come fa `convert_format`, poi confronta le dimensioni con `ls -lh` o `os.path.getsize`. Ricarica il file Parquet con `load_from_parquet` e verifica che il numero di righe non sia cambiato.

**Esercizio 4.** Usa `train_test_split` due volte con un `seed` fisso: prima separa il 30 per cento, poi dividi quel 30 per cento a metà. Le tre lunghezze sommate devono dare la lunghezza originale, e una seconda esecuzione con lo stesso seed deve dare la stessa prima riga in ogni suddivisione.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Split del dataset | "I dati di addestramento" | Un sottoinsieme con un nome (train/val/test) usato in fasi diverse del ciclo di vita del ML |
| Streaming | "Caricarlo in modo pigro" | Elaborare i dati riga per riga da una sorgente remota senza scaricare l'intero dataset |
| Parquet | "Un CSV compresso" | Un formato di file a colonne ottimizzato per le query analitiche e l'efficienza di archiviazione |
| Arrow | "Un dataframe veloce" | Un formato a colonne in memoria, usato internamente dalla libreria datasets per letture senza copie (zero-copy) |
| Git LFS | "Git per i file grandi" | Un'estensione che conserva i file grandi fuori dal repo git mantenendo dei puntatori nel controllo di versione |
| DVC | "Git per i dati" | Un sistema di controllo di versione per dataset e modelli che si integra con lo storage nel cloud |
| Cache | "Già scaricato" | Una copia locale di dati recuperati in precedenza, conservata di default in ~/.cache/huggingface/ |
