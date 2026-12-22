# Ambienti Python

> L'inferno delle dipendenze esiste davvero. Gli ambienti virtuali sono la cura.

**Type:** Build
**Languages:** Shell
**Prerequisites:** Phase 0, Lesson 01
**Time:** ~30 minutes

## Obiettivi di apprendimento

- Creare ambienti virtuali isolati usando `uv`, `venv` o `conda`
- Scrivere un `pyproject.toml` con gruppi di dipendenze opzionali e generare lockfile per la riproducibilità
- Diagnosticare e correggere gli errori più comuni: installazioni globali, mescolanza di pip e conda, versioni di CUDA incompatibili
- Applicare una strategia con un ambiente per fase nei progetti con dipendenze in conflitto

## Il problema

Installi PyTorch 2.4 per un progetto di fine-tuning. La settimana dopo, un altro progetto ha bisogno di PyTorch 2.1 perché la sua build CUDA è fissata a quella versione. Aggiorni a livello globale, e il primo progetto si rompe. Torni alla versione precedente, e si rompe il secondo.

Questo è l'inferno delle dipendenze (dependency hell). Nel lavoro di AI/ML capita di continuo perché:

- PyTorch, JAX e TensorFlow distribuiscono ciascuno i propri binding CUDA
- Le librerie di modelli fissano versioni specifiche del framework
- Un `pip install` globale sovrascrive quello che c'era prima
- Le build per CUDA 11.8 non funzionano con i driver CUDA 12.x (e viceversa)

La soluzione: ogni progetto ha il proprio ambiente isolato con i propri pacchetti.

## Il concetto

```mermaid
graph TD
    subgraph without["Without virtual environments"]
        SP[System Python] --> T24["torch 2.4.0 (CUDA 12.4)\nProject A needs this"]
        SP --> T21["torch 2.1.0 (CUDA 11.8)\nProject B needs this"]
        SP --> CONFLICT["CONFLICT: only one\ntorch version can exist"]
    end

    subgraph with["With virtual environments"]
        PA["Project A (.venv/)"] --> PA1["torch 2.4.0 (CUDA 12.4)"]
        PA --> PA2["transformers 4.44"]
        PB["Project B (.venv/)"] --> PB1["torch 2.1.0 (CUDA 11.8)"]
        PB --> PB2["diffusers 0.28"]
    end
```

```figure
s0-env-isolation
```

## Costruiscilo

### Opzione 1: uv venv (consigliata)

`uv` è il package manager Python più veloce (da 10 a 100 volte più di pip). Gestisce ambienti virtuali, versioni di Python e risoluzione delle dipendenze in un unico strumento.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

uv python install 3.12

cd your-project
uv venv
source .venv/bin/activate
```

Installa i pacchetti:

```bash
uv pip install torch numpy
```

Crea un progetto con `pyproject.toml` in un solo passo:

```bash
uv init my-ai-project
cd my-ai-project
uv add torch numpy matplotlib
```

### Opzione 2: venv (integrato)

Se non puoi installare `uv`, Python include già `venv`:

```bash
python3 -m venv .venv
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows

pip install torch numpy
```

È più lento di `uv`, ma funziona ovunque sia installato Python.

### Opzione 3: conda (quando ti serve)

Conda gestisce dipendenze non Python, come i toolkit CUDA, cuDNN e le librerie C. Usalo quando:

- Ti serve una versione specifica del toolkit CUDA senza installarla a livello di sistema
- Lavori su un cluster condiviso dove non puoi installare pacchetti di sistema
- Le istruzioni di installazione di una libreria dicono "usa conda"

```bash
# Install miniconda (not the full Anaconda)
curl -LsSf https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o miniconda.sh
bash miniconda.sh -b

conda create -n myproject python=3.12
conda activate myproject

conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia
```

Una regola: se usi conda per un ambiente, usa conda per tutti i pacchetti di quell'ambiente. Mescolare `pip install` in un ambiente conda causa conflitti di dipendenze difficili da diagnosticare.

### Per questo corso: un ambiente per fase

Potresti creare un solo ambiente per l'intero corso. Non farlo. Fasi diverse richiedono dipendenze diverse (a volte in conflitto tra loro).

Strategia:

```
ai-engineering-from-scratch/
├── .venv/                    <-- shared lightweight env for phases 0-3
├── phases/
│   ├── 04-neural-networks/
│   │   └── .venv/            <-- PyTorch env
│   ├── 05-cnns/
│   │   └── .venv/            <-- same PyTorch env (symlink or shared)
│   ├── 08-transformers/
│   │   └── .venv/            <-- might need different transformer versions
│   └── 11-llm-apis/
│       └── .venv/            <-- API SDKs, no torch needed
```

Lo script in `code/env_setup.sh` crea l'ambiente di base per questo corso.

## Nozioni di base su pyproject.toml

Ogni progetto Python dovrebbe avere un `pyproject.toml`. Sostituisce `setup.py`, `setup.cfg` e `requirements.txt` con un solo file.

```toml
[project]
name = "ai-engineering-from-scratch"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.26",
    "matplotlib>=3.8",
    "jupyter>=1.0",
    "scikit-learn>=1.4",
]

[project.optional-dependencies]
torch = ["torch>=2.3", "torchvision>=0.18"]
llm = ["anthropic>=0.39", "openai>=1.50"]
```

Poi installa:

```bash
uv pip install -e ".[torch]"    # base + PyTorch
uv pip install -e ".[llm]"     # base + LLM SDKs
uv pip install -e ".[torch,llm]" # everything
```

## Lockfile

Un lockfile fissa ogni dipendenza (comprese quelle transitive) a una versione esatta. Questo garantisce la riproducibilità: chiunque installi dal lockfile ottiene esattamente gli stessi pacchetti.

```bash
# uv generates uv.lock automatically when using uv add
uv add numpy

# pip-tools approach
uv pip compile pyproject.toml -o requirements.lock
uv pip install -r requirements.lock
```

Fai il commit del lockfile in git. Quando qualcuno clona il repo, installa dal lockfile e ottiene versioni identiche.

## Errori comuni

### 1. Installare a livello globale

```bash
pip install torch  # BAD: installs to system Python

source .venv/bin/activate
pip install torch  # GOOD: installs to virtual environment
```

Controlla dove finiscono i tuoi pacchetti:

```bash
which python       # should show .venv/bin/python, not /usr/bin/python
which pip           # should show .venv/bin/pip
```

### 2. Mescolare pip e conda

```bash
conda create -n myenv python=3.12
conda activate myenv
conda install pytorch -c pytorch
pip install some-other-package   # BAD: can break conda's dependency tracking
conda install some-other-package # GOOD: let conda manage everything
```

Se devi per forza usare pip dentro conda (alcuni pacchetti esistono solo per pip), installa prima tutti i pacchetti conda e solo alla fine quelli pip.

### 3. Dimenticare di attivare l'ambiente

```bash
python train.py           # uses system Python, missing packages
source .venv/bin/activate
python train.py           # uses project Python, packages found
```

Il prompt della shell dovrebbe mostrare il nome dell'ambiente:

```
(.venv) $ python train.py
```

### 4. Fare il commit di .venv in git

```bash
echo ".venv/" >> .gitignore
```

Gli ambienti virtuali pesano da 200MB a 2GB. Sono locali e non si possono portare da una macchina all'altra. Fai invece il commit di `pyproject.toml` e del lockfile.

### 5. Versioni di CUDA incompatibili

```bash
nvidia-smi                # shows driver CUDA version (e.g., 12.4)
python -c "import torch; print(torch.version.cuda)"  # shows PyTorch CUDA version

# These must be compatible.
# PyTorch CUDA version must be <= driver CUDA version.
```

## Usalo

Esegui lo script di configurazione per creare l'ambiente del corso:

```bash
bash phases/00-setup-and-tooling/06-python-environments/code/env_setup.sh
```

Questo crea un `.venv` nella radice del repo, con le dipendenze principali installate e verificate.

## Esercizi

1. Esegui `env_setup.sh` e verifica che tutti i controlli passino
2. Crea un secondo ambiente virtuale, installaci una versione diversa di numpy e conferma che i due ambienti sono isolati
3. Scrivi un `pyproject.toml` per un progetto che ha bisogno sia di PyTorch sia dell'SDK di Anthropic
4. Installa di proposito un pacchetto a livello globale (senza attivare un venv), osserva dove finisce, poi disinstallalo

### Suggerimenti

**Esercizio 1.** Esegui `bash phases/00-setup-and-tooling/06-python-environments/code/env_setup.sh` dalla radice del repository. Leggi ogni riga dell'output; quando un controllo fallisce, correggi quel singolo elemento ed esegui di nuovo lo script, finché nessun controllo fallisce più.

**Esercizio 2.** Crea il secondo ambiente in una nuova cartella con `uv venv`, attivalo e installa una versione più vecchia di numpy fissandola, per esempio `numpy==1.26.4`. Esegui `python -c "import numpy; print(numpy.__version__)"` in ciascun ambiente: le due versioni devono essere diverse.

**Esercizio 3.** Parti dall'esempio in Nozioni di base su pyproject.toml ed elenca `torch` e `anthropic` sotto `dependencies`. Esegui `uv pip install -e .` oppure `uv sync` in un nuovo ambiente: il file è corretto quando entrambi i pacchetti si importano senza errori.

**Esercizio 4.** Disattiva tutti gli ambienti, esegui `pip install --user <small package>`, poi esegui `pip show <package>` e leggi la riga `Location`. Disinstallalo con `pip uninstall <package>` ed esegui di nuovo `pip show` per confermare che non c'è più.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Ambiente virtuale | "Un venv" | Una cartella isolata che contiene un interprete Python e dei pacchetti, separata dal Python di sistema |
| Lockfile | "Dipendenze fissate" | Un file che elenca ogni pacchetto con la sua versione esatta e garantisce installazioni identiche su macchine diverse |
| pyproject.toml | "Il nuovo setup.py" | Il file standard di configurazione dei progetti Python, che sostituisce setup.py/setup.cfg/requirements.txt |
| Dipendenza transitiva | "La dipendenza di una dipendenza" | Il pacchetto B dipende da C; se installi A, che dipende da B, allora C è una dipendenza transitiva di A |
| Incompatibilità CUDA | "La mia GPU non funziona" | PyTorch è stato compilato per una versione di CUDA diversa da quella supportata dal driver della tua GPU |
