# Ambiente di sviluppo

> I tuoi strumenti plasmano il tuo modo di pensare. Configurali una volta, e configurali bene.

**Type:** Build
**Languages:** Python, Node.js, Rust
**Prerequisites:** None
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Configurare da zero le toolchain di Python 3.11+, Node.js 20+ e Rust
- Configurare ambienti virtuali e package manager per build riproducibili
- Verificare l'accesso alla GPU con CUDA/MPS ed eseguire un'operazione di prova su un tensor
- Capire lo stack a quattro livelli: sistema, pacchetti, runtime, librerie di AI

## Il problema

Stai per imparare l'AI engineering in oltre 500 lezioni, usando Python, TypeScript, Rust e Julia. Se il tuo ambiente è rotto, ogni singola lezione diventa una lotta contro gli strumenti invece che un momento di apprendimento.

Quasi tutti saltano la configurazione dell'ambiente. Poi passano ore a fare debug di errori di import, conflitti di versione e driver CUDA mancanti. Noi lo faremo una volta sola, e bene.

## Il concetto

Un ambiente di AI engineering ha quattro livelli:

```mermaid
graph TD
    A["4. AI/ML Libraries\nPyTorch, JAX, transformers, etc."] --> B["3. Language Runtimes\nPython 3.11+, Node 20+, Rust, Julia"]
    B --> C["2. Package Managers\nuv, pnpm, cargo, juliaup"]
    C --> D["1. System Foundation\nOS, shell, git, editor, GPU drivers"]
```

Installiamo dal basso verso l'alto. Ogni livello dipende da quello sottostante.

```figure
s0-env-stack
```

## Costruiscilo

### Passo 1: le fondamenta del sistema

Controlla il tuo sistema e installa gli strumenti di base.

```bash
# macOS
xcode-select --install
brew install git curl wget

# Ubuntu/Debian
sudo apt update && sudo apt install -y build-essential git curl wget unzip

# Windows (use WSL2)
wsl --install -d Ubuntu-24.04
```

### Passo 2: Python con uv

Usiamo `uv`: è da 10 a 100 volte più veloce di pip e gestisce automaticamente gli ambienti virtuali.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

uv python install 3.12

uv venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

uv pip install numpy matplotlib jupyter
```

Verifica:

```python
import sys
print(f"Python {sys.version}")

import numpy as np
print(f"NumPy {np.__version__}")
a = np.array([1, 2, 3])
print(f"Vector: {a}, dot product with itself: {np.dot(a, a)}")
```

### Passo 3: Node.js con pnpm

Per le lezioni in TypeScript (agent, server MCP, web app).

```bash
curl -fsSL https://fnm.vercel.app/install | bash
fnm install 22
fnm use 22

npm install -g pnpm

node -e "console.log('Node', process.version)"
```

L'installer di fnm controlla per prima cosa la presenza di `unzip` e, se manca, termina con `Not installing fnm due to missing dependencies.`: su Linux scompatta un archivio zip, su macOS installa tramite Homebrew. macOS include già `unzip`; Ubuntu, Debian e WSL2 lo ottengono dalla riga apt del Passo 1 (`sudo apt install -y unzip` se hai saltato quel passo).

**macOS / Apple Silicon (M1/M2/M3/M4):** se l'installer si ferma con `Error: Cannot install under Rosetta 2 in ARM default prefix (/opt/homebrew)`, il tuo terminale sta girando sotto Rosetta 2 (`arch` stampa `i386`) mentre Homebrew è una build nativa arm64. Installa fnm forzando arm64, collegalo alla tua shell e poi riesegui i comandi qui sopra a partire da `fnm install 22`:

```bash
arch -arm64 brew install fnm
echo 'eval "$(fnm env --use-on-cd)"' >> ~/.zshrc
source ~/.zshrc
```

### Passo 4: Rust

Per le lezioni in cui le prestazioni sono critiche (inferenza, sistemi).

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

rustc --version
cargo --version
```

### Passo 5: Julia (opzionale)

Per le lezioni con tanta matematica, dove Julia dà il meglio di sé.

```bash
curl -fsSL https://install.julialang.org | sh

julia -e 'println("Julia ", VERSION)'
```

### Passo 6: configurazione della GPU (se ne hai una)

**NVIDIA (Linux / Windows):**

```bash
nvidia-smi

# Install PyTorch with CUDA
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

**macOS / Apple Silicon (M1/M2/M3/M4):** su un Mac CUDA non c'è: è previsto, non è un errore. **Non** passare `--index-url .../cuXXX` (quelle wheel sono solo per Linux/Windows, quindi l'installazione fallisce). Installa la build standard, che include il backend GPU MPS (Metal) di Apple:

```bash
uv pip install torch torchvision torchaudio
```

Verifica (funziona su qualsiasi piattaforma):

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")           # False on macOS — expected
print(f"MPS available:  {torch.backends.mps.is_available()}")   # True on Apple Silicon
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

Niente GPU? Nessun problema. La maggior parte delle lezioni funziona su CPU. Per le lezioni con un addestramento pesante, usa Google Colab o GPU nel cloud.

### Passo 7: verifica il percorso da cui vuoi partire

Esegui ogni comando di questa lezione dalla radice del repository, cioè la cartella
che contiene `README.md` e `phases/`. Il controllo preliminare (preflight) verifica solo
ciò che ti serve per iniziare il percorso scelto. Di default salta gli strumenti che
serviranno più avanti, così chi inizia vede una risposta chiara invece di un muro di avvisi.

Avvia la sequenza completa per principianti:

```bash
python3 phases/00-setup-and-tooling/01-dev-environment/code/verify.py --route beginner
```

Oppure controlla solo il percorso che ti interessa:

```bash
python3 phases/00-setup-and-tooling/01-dev-environment/code/verify.py --route ml-foundations
python3 phases/00-setup-and-tooling/01-dev-environment/code/verify.py --route llm-engineering
python3 phases/00-setup-and-tooling/01-dev-environment/code/verify.py --route agents
python3 phases/00-setup-and-tooling/01-dev-environment/code/verify.py --route mcp
python3 phases/00-setup-and-tooling/01-dev-environment/code/verify.py --route agent-skills
python3 phases/00-setup-and-tooling/01-dev-environment/code/verify.py --route certification
```

Aggiungi `--show-later` quando vuoi che lo stesso preflight ispezioni anche gli strumenti
opzionali e le dipendenze usate nelle lezioni successive. Uno strumento futuro mancante
non blocca mai il percorso scelto.

Ogni controllo obbligatorio fallito riporta il percorso rilevato o l'errore di import e un
comando esatto per correggerlo. I percorsi Agent Skills e certificazione mostrano anche
dei controlli manuali sull'host, perché uno script Python non può dimostrare che un host
di AI abbia individuato una skill o che l'ambito scelto per la skill sia scrivibile.

Quando il preflight per principianti passa, stampa la prima lezione eseguibile esatta:

```text
Ready to start Beginner course.
Next: python3 phases/01-math-foundations/01-linear-algebra-intuition/code/vectors.py
```

## Usalo

Il tuo ambiente è pronto per iniziare il percorso che hai controllato. Installa gli strumenti
successivi quando una lezione li richiede, invece di bloccare la tua prima lezione sull'intero
stack. Ecco cosa userai nel corso del programma:

| Linguaggio | Usato in | Package manager |
|----------|---------|-----------------|
| Python | Fasi 1-12 (ML, DL, NLP, visione, audio, LLM) | uv |
| TypeScript | Fasi 13-17 (strumenti, agent, swarm, infrastruttura) | pnpm |
| Rust | Fasi 12, 15-17 (sistemi in cui le prestazioni sono critiche) | cargo |
| Julia | Fase 1 (fondamenti di matematica) | Pkg |

## Mettilo in produzione

Questa lezione produce uno script di verifica che chiunque può eseguire per controllare la propria configurazione.

Vedi `outputs/prompt-env-check.md` per un prompt che aiuta gli assistenti AI a diagnosticare i problemi dell'ambiente.

## Esercizi

1. Esegui lo script di verifica e correggi eventuali errori
2. Crea un ambiente virtuale Python per questo corso e installa PyTorch
3. Scrivi un "hello world" in tutti e quattro i linguaggi ed eseguili uno per uno

### Suggerimenti

**Esercizio 1.** Esegui `python3 phases/00-setup-and-tooling/01-dev-environment/code/verify.py --route beginner` dalla radice del repository e correggi la prima riga fallita prima di guardare la successiva. Il controllo è concluso quando riesegui lo script e tutte le verifiche obbligatorie passano.

**Esercizio 2.** Crea l'ambiente con `uv venv` nella radice del repository, attivalo, poi installa PyTorch con il comando del Passo 6 adatto al tuo hardware. Esegui `python -c "import torch; print(torch.__version__)"` dentro l'ambiente: se vedi un numero di versione, l'installazione ha funzionato.

**Esercizio 3.** Usa i quattro runtime dello stack descritto in Il concetto: Python, TypeScript su Node.js, Rust e Julia. Scrivi un piccolo file per ciascuno ed eseguilo con `python3`, `npx tsx` (Node.js non può eseguire direttamente un file `.ts`), `cargo run` o `rustc`, e `julia`. Ogni esecuzione deve stampare il tuo messaggio e terminare con codice 0.
