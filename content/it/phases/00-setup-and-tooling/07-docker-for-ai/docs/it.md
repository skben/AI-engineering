# Docker per l'AI

> I container rendono "sulla mia macchina funziona" un ricordo del passato.

**Type:** Build
**Languages:** Docker
**Prerequisites:** Phase 0, Lessons 01 and 03
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Costruire da un Dockerfile un'immagine Docker con supporto GPU, con CUDA, PyTorch e librerie di AI
- Montare cartelle dell'host come volumi per conservare modelli, dataset e codice tra una ricostruzione del container e l'altra
- Configurare l'NVIDIA Container Toolkit per esporre le GPU all'interno dei container
- Orchestrare applicazioni di AI multi-servizio (server di inferenza + database vettoriale) con Docker Compose

## Il problema

Hai addestrato un modello sul tuo portatile con PyTorch 2.3, CUDA 12.4 e Python 3.12. Il tuo collega ha PyTorch 2.1, CUDA 11.8 e Python 3.10. Sulla sua macchina il tuo modello va in crash. Il tuo Dockerfile funziona su entrambe.

I progetti di AI sono un incubo di dipendenze. Uno stack tipico include Python, PyTorch, driver CUDA, cuDNN, librerie C di sistema e pacchetti specializzati come flash-attn, che richiedono versioni esatte del compilatore. Docker impacchetta tutto questo in un'unica immagine che gira in modo identico ovunque.

## Il concetto

Docker racchiude il tuo codice, il runtime, le librerie e gli strumenti di sistema in un'unità isolata chiamata container. Pensalo come una macchina virtuale leggera, con la differenza che condivide il kernel del sistema operativo dell'host invece di avere il proprio: per questo si avvia in pochi secondi invece che in minuti.

```mermaid
graph TD
    subgraph without["Without Docker"]
        A1["Your machine<br/>Python 3.12<br/>CUDA 12.4<br/>PyTorch 2.3"] -->|crashes| X1["???"]
        A2["Their machine<br/>Python 3.10<br/>CUDA 11.8<br/>PyTorch 2.1"] -->|crashes| X2["???"]
        A3["Server<br/>Python 3.11<br/>CUDA 12.1<br/>PyTorch 2.2"] -->|crashes| X3["???"]
    end

    subgraph with_docker["With Docker — Same image everywhere"]
        B1["Your machine<br/>Python 3.12 | CUDA 12.4<br/>PyTorch 2.3 | Your code"]
        B2["Their machine<br/>Python 3.12 | CUDA 12.4<br/>PyTorch 2.3 | Your code"]
        B3["Server<br/>Python 3.12 | CUDA 12.4<br/>PyTorch 2.3 | Your code"]
    end
```

### Perché i progetti di AI hanno bisogno di Docker più di altri

1. **I driver delle GPU sono fragili.** Il codice per CUDA 12.4 non gira su CUDA 11.8. Docker isola il toolkit CUDA dentro il container e allo stesso tempo condivide il driver GPU dell'host tramite l'NVIDIA Container Toolkit.

2. **I pesi dei modelli sono grandi.** Un modello da 7B parametri occupa 14 GB in fp16. Non vuoi riscaricarlo ogni volta che ricostruisci l'immagine. I volumi Docker ti permettono di montare una cartella di modelli dall'host.

3. **Le architetture multi-servizio sono comuni.** Una vera applicazione di AI non è solo uno script Python. È un server di inferenza, un database vettoriale per la RAG, magari un frontend web. Docker Compose li orchestra tutti con un solo comando.

### Vocabolario essenziale

| Termine | Cosa significa |
|------|---------------|
| Image | Un modello in sola lettura. La tua ricetta. Si costruisce da un Dockerfile. |
| Container | Un'istanza in esecuzione di un'immagine. La tua cucina. |
| Dockerfile | Le istruzioni per costruire un'immagine, layer dopo layer. |
| Volume | Uno storage persistente che sopravvive ai riavvii del container. |
| docker-compose | Uno strumento per definire in YAML applicazioni con più container. |

### Pattern di container comuni nell'AI

```
Dev Container
  Full toolkit. Editor support. Jupyter. Debugging tools.
  Used during development and experimentation.

Training Container
  Minimal. Just the training script and dependencies.
  Runs on GPU clusters. No editor, no Jupyter.

Inference Container
  Optimized for serving. Small image. Fast cold start.
  Runs behind a load balancer in production.
```

```figure
s0-image-layers
```

## Costruiscilo

### Passo 1: installa Docker

```bash
# macOS
brew install --cask docker
open /Applications/Docker.app

# Ubuntu
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
# Log out and back in for group change to take effect
```

Verifica:

```bash
docker --version
docker run hello-world
```

### Passo 2: installa l'NVIDIA Container Toolkit (Linux con GPU NVIDIA)

Questo permette ai container Docker di accedere alla tua GPU. Chi usa macOS e Windows (WSL2) può saltare questo passo: su quelle piattaforme Docker Desktop gestisce il passthrough della GPU in modo diverso.

```bash
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Prova l'accesso alla GPU dentro un container:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Se vedi le informazioni della tua GPU, il toolkit funziona.

### Passo 3: capire le immagini di base

Scegliere l'immagine di base giusta ti fa risparmiare ore di debug.

```
nvidia/cuda:12.4.1-devel-ubuntu22.04
  Full CUDA toolkit. Compilers included.
  Use for: building packages that need nvcc (flash-attn, bitsandbytes)
  Size: ~4 GB

nvidia/cuda:12.4.1-runtime-ubuntu22.04
  CUDA runtime only. No compilers.
  Use for: running pre-built code
  Size: ~1.5 GB

pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
  PyTorch pre-installed on top of CUDA.
  Use for: skipping the PyTorch install step
  Size: ~6 GB

python:3.12-slim
  No CUDA. CPU only.
  Use for: inference on CPU, lightweight tools
  Size: ~150 MB
```

### Passo 4: scrivi un Dockerfile per lo sviluppo di AI

Ecco il Dockerfile in `code/Dockerfile`. Esaminalo passo per passo:

```dockerfile
FROM --platform=linux/amd64 nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    git \
    curl \
    build-essential \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1

RUN curl -sSL https://raw.githubusercontent.com/pypa/get-pip/3b73145063be545b649ad9ca83ea8da5fc915a4f/public/get-pip.py -o /tmp/get-pip.py \
    && echo "a341e1a43e38001c551a1508a73ff23636a11970b61d901d9a1cad2a18f57055  /tmp/get-pip.py" | sha256sum -c - \
    && python /tmp/get-pip.py \
    && rm /tmp/get-pip.py \
    && update-alternatives --install /usr/bin/pip pip /usr/local/bin/pip3.12 1

RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel

RUN python -m pip install --no-cache-dir \
    torch==2.6.0+cu124 \
    torchvision==0.21.0+cu124 \
    torchaudio==2.6.0+cu124 \
    --index-url https://download.pytorch.org/whl/cu124

RUN python -m pip install --no-cache-dir \
    numpy \
    pandas \
    scikit-learn \
    matplotlib \
    jupyter \
    transformers \
    datasets \
    accelerate \
    safetensors

WORKDIR /workspace

VOLUME ["/workspace", "/models"]

EXPOSE 8888

CMD ["python"]
```

Costruiscilo:

```bash
docker build -t ai-dev -f phases/00-setup-and-tooling/07-docker-for-ai/code/Dockerfile .
```

La prima volta ci vuole un po' (bisogna scaricare l'immagine di base CUDA e PyTorch). Le build successive usano i layer in cache.

**macOS / Apple Silicon (M1/M2/M3/M4):** è il `--platform=linux/amd64` nella riga `FROM` a far riuscire questa build su un Mac. L'immagine di base CUDA esiste anche in variante arm64 e Docker Desktop la sceglie automaticamente su Apple Silicon, ma PyTorch pubblica le wheel `cu124` solo per x86_64, quindi il layer `pip install torch==2.6.0+cu124` fallisce con `No matching distribution found for torch==2.6.0+cu124`. Fissare la piattaforma scarica l'immagine x86_64 e la esegue in emulazione: la build è più lenta e il container non ha GPU (su un Mac CUDA non c'è comunque). Su un Mac togli `--gpus all` dai comandi `docker run` qui sotto. Per il lavoro su GPU con Apple Silicon, esegui le lezioni in modo nativo con la build MPS della lezione 01 e tieni questa immagine per gli host Linux x86_64 con una GPU NVIDIA.

Eseguilo:

```bash
docker run --rm -it --gpus all \
    -v $(pwd):/workspace \
    -v ~/models:/models \
    ai-dev python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

Esegui Jupyter dentro il container:

```bash
docker run --rm -it --gpus all \
    -v $(pwd):/workspace \
    -v ~/models:/models \
    -p 8888:8888 \
    ai-dev jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

### Passo 5: montare volumi per dati e modelli

Montare i volumi è fondamentale nel lavoro di AI. Senza volumi, i modelli da 14 GB che scarichi spariscono quando il container si ferma.

```bash
# Mount your code
-v $(pwd):/workspace

# Mount a shared models directory
-v ~/models:/models

# Mount datasets
-v ~/datasets:/data
```

Nel tuo script di addestramento, carica dal percorso montato:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("/models/llama-7b")
```

Il modello vive nel filesystem del tuo host. Puoi ricostruire il container tutte le volte che vuoi senza riscaricarlo.

### Passo 6: Docker Compose per app di AI multi-servizio

Una vera applicazione RAG ha bisogno di un server di inferenza e di un database vettoriale. Docker Compose li avvia entrambi con un solo comando.

Vedi `code/docker-compose.yml`:

```yaml
services:
  ai-dev:
    build:
      context: .
      dockerfile: Dockerfile
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    volumes:
      - ../../../:/workspace
      - ~/models:/models
      - ~/datasets:/data
    ports:
      - "8888:8888"
    stdin_open: true
    tty: true
    command: jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root

  qdrant:
    image: qdrant/qdrant:v1.12.5
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant_data:/qdrant/storage

volumes:
  qdrant_data:
```

Avvia tutto:

```bash
cd phases/00-setup-and-tooling/07-docker-for-ai/code
docker compose up -d
```

Ora il tuo container di sviluppo AI può raggiungere il database vettoriale su `http://qdrant:6333` tramite il nome del servizio. Docker Compose crea automaticamente una rete condivisa.

Prova la connessione dall'interno del container AI:

```python
from qdrant_client import QdrantClient

client = QdrantClient(host="qdrant", port=6333)
print(client.get_collections())
```

Ferma tutto:

```bash
docker compose down
```

Aggiungi `-v` per eliminare anche il volume di qdrant:

```bash
docker compose down -v
```

### Passo 7: comandi Docker utili per il lavoro di AI

```bash
# List running containers
docker ps

# List all images and their sizes
docker images

# Remove unused images (reclaim disk space)
docker system prune -a

# Check GPU usage inside a running container
docker exec -it <container_id> nvidia-smi

# Copy a file from container to host
docker cp <container_id>:/workspace/results.csv ./results.csv

# View container logs
docker logs -f <container_id>
```

## Usalo

Ora hai un ambiente di sviluppo AI riproducibile. Per il resto del corso:

- Usa `docker compose up` per avviare insieme l'ambiente di sviluppo e il database vettoriale
- Monta codice, modelli e dati come volumi, così non perdi niente tra una ricostruzione e l'altra
- Quando una lezione richiede un nuovo pacchetto Python, aggiungilo al Dockerfile e ricostruisci
- Condividi il Dockerfile con i tuoi colleghi. Otterranno esattamente lo stesso ambiente.

### Niente GPU?

Togli il flag `--gpus all` e il blocco deploy di NVIDIA. Il container funziona comunque per le lezioni basate su CPU. PyTorch rileva l'assenza di CUDA e ripiega automaticamente sulla CPU.

## Esercizi

1. Costruisci il Dockerfile ed esegui `python -c "import torch; print(torch.__version__)"` dentro il container
2. Avvia lo stack docker-compose e verifica che Qdrant sia raggiungibile dal container AI all'indirizzo `http://qdrant:6333/collections`
3. Aggiungi `flask` al Dockerfile, ricostruisci ed esegui un semplice server API sulla porta 5000. Mappa la porta con `-p 5000:5000`
4. Misura la dimensione dell'immagine con `docker images`. Prova a cambiare l'immagine di base da `devel` a `runtime` e confronta le dimensioni

### Suggerimenti

**Esercizio 1.** Costruisci con il comando `docker build -t ai-dev -f phases/00-setup-and-tooling/07-docker-for-ai/code/Dockerfile .` della lezione, poi esegui l'import dentro `docker run --rm ai-dev`. Su un Mac ometti `--gpus all`, come spiegato nella lezione. Il container deve stampare una versione che inizia con `2.6.0`.

**Esercizio 2.** Esegui `docker compose up -d` nella cartella `code/`, poi apri una shell nel servizio `ai-dev` con `docker compose exec ai-dev bash`. Lì dentro esegui `curl http://qdrant:6333/collections`: una risposta JSON significa che il nome del servizio viene risolto sulla rete di compose.

**Esercizio 3.** Aggiungi una riga `RUN pip install flask` al Dockerfile, ricostruisci e avvia il server con `host="0.0.0.0"`, perché un server legato a localhost dentro il container non è raggiungibile dall'esterno. Apri `http://localhost:5000` sulla tua macchina per confermare che la mappatura della porta funziona.

**Esercizio 4.** Esegui `docker images ai-dev` e annota la colonna SIZE. Cambia `devel` in `runtime` nella riga `FROM`, costruisci con un nuovo tag e confronta le due dimensioni: l'immagine runtime non include compilatori e header.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Container | "Una VM leggera" | Un processo isolato che usa il kernel dell'host, con un proprio filesystem e una propria rete |
| Layer dell'immagine | "Un passo in cache" | Ogni istruzione del Dockerfile crea un layer. I layer non modificati restano in cache, quindi le ricostruzioni sono veloci. |
| NVIDIA Container Toolkit | "La GPU in Docker" | Un hook del runtime che espone le GPU dell'host ai container tramite il flag `--gpus` |
| Volume montato | "Una cartella condivisa" | Una cartella dell'host mappata dentro il container. Le modifiche persistono anche dopo che il container si ferma. |
| Immagine di base | "Il punto di partenza" | L'immagine `FROM` su cui si basa il tuo Dockerfile. Determina cosa è già installato. |
