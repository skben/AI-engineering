# Configurazione dell'editor

> Il tuo editor è il tuo copilota. Configuralo una volta, così non ti intralcia e inizia a fare la sua parte.

**Type:** Build
**Languages:** --
**Prerequisites:** Phase 0, Lesson 01
**Time:** ~20 minutes

## Obiettivi di apprendimento

- Installare VS Code con le estensioni essenziali per Python, Jupyter, linting e Remote SSH
- Configurare la formattazione al salvataggio, il controllo dei tipi e lo scorrimento dell'output dei notebook per i flussi di lavoro di AI
- Configurare Remote SSH per modificare e fare debug del codice su macchine GPU remote come se fossero locali
- Valutare le alternative (Cursor, Windsurf, Neovim) e i loro compromessi per il lavoro di AI

## Il problema

Passerai migliaia di ore dentro il tuo editor a scrivere Python, eseguire notebook, fare debug di cicli di addestramento e collegarti via SSH a macchine con GPU. Un editor configurato male rende ogni sessione faticosa: niente autocompletamento, niente suggerimenti sui tipi, niente errori in linea, formattazione manuale e un flusso di lavoro scomodo nel terminale.

La configurazione giusta richiede 20 minuti. Saltarla ti costa 20 minuti ogni giorno.

## Il concetto

Una configurazione dell'editor per l'AI engineering ha bisogno di cinque cose:

```mermaid
graph TD
    L5["5. Remote Development<br/>SSH into GPU boxes, cloud VMs"] --> L4
    L4["4. Terminal Integration<br/>Run scripts, debug, monitor GPU"] --> L3
    L3["3. AI-Specific Settings<br/>Auto-format, type checking, rulers"] --> L2
    L2["2. Extensions<br/>Python, Jupyter, Pylance, GitLens"] --> L1
    L1["1. Base Editor<br/>VS Code — free, extensible, universal"]
```

```figure
s0-lsp-roundtrip
```

## Costruiscilo

### Passo 1: installa VS Code

VS Code è l'editor consigliato. È gratuito, gira su qualsiasi sistema operativo, ha un supporto di prima classe per i notebook Jupyter e il suo ecosistema di estensioni copre tutto ciò che ti serve per il lavoro di AI.

Scaricalo da [code.visualstudio.com](https://code.visualstudio.com/).

Verifica dal terminale:

```bash
code --version
```

Se su macOS il comando `code` non viene trovato, apri VS Code, premi `Cmd+Shift+P`, digita "Shell Command" e seleziona "Install 'code' command in PATH".

### Passo 2: installa le estensioni essenziali

Apri il terminale integrato di VS Code (`` Ctrl+` `` su tutte le piattaforme) e installa le estensioni che contano per il lavoro di AI:

```bash
code --install-extension ms-python.python
code --install-extension ms-python.vscode-pylance
code --install-extension ms-toolsai.jupyter
code --install-extension eamodio.gitlens
code --install-extension ms-vscode-remote.remote-ssh
code --install-extension ms-python.debugpy
code --install-extension ms-python.black-formatter
code --install-extension charliermarsh.ruff
```

Cosa fa ciascuna:

| Estensione | Perché |
|-----------|-----|
| Python | Supporto al linguaggio, rilevamento degli ambienti virtuali, esecuzione/debug |
| Pylance | Controllo dei tipi veloce, autocompletamento, risoluzione degli import |
| Jupyter | Esegue i notebook dentro VS Code, esplora le variabili |
| GitLens | Mostra chi ha cambiato cosa, git blame in linea |
| Remote SSH | Apre una cartella su una macchina GPU remota come se fosse locale |
| Debugpy | Debug passo passo per Python |
| Black Formatter | Formattazione automatica al salvataggio, stile coerente |
| Ruff | Linting veloce, intercetta gli errori comuni |

Il file `code/vscode/extensions.json` di questa lezione contiene l'elenco completo delle estensioni consigliate. Copialo in `.vscode/extensions.json` nella cartella del tuo progetto e VS Code ti proporrà di installarle quando apri quella cartella.

### Passo 3: configura le impostazioni

Copia le impostazioni da `code/vscode/settings.json` di questa lezione, oppure applicale a mano da `Settings > Open Settings (JSON)`.

Le impostazioni chiave per il lavoro di AI:

```jsonc
{
    "python.analysis.typeCheckingMode": "basic",
    "editor.formatOnSave": true,
    "editor.rulers": [88, 120],
    "notebook.output.scrolling": true,
    "files.autoSave": "afterDelay"
}
```

Perché contano:

- **Controllo dei tipi su basic**: intercetta i tipi di argomento sbagliati prima dell'esecuzione. Ti fa risparmiare tempo di debug su shape dei tensor incompatibili e parametri API sbagliati.
- **Formattazione al salvataggio**: non dovrai più pensare alla formattazione. Ci pensa Black.
- **Righelli a 88 e 120**: Black va a capo a 88. Il segno a 120 ti mostra quando docstring e commenti stanno diventando troppo lunghi.
- **Scorrimento dell'output dei notebook**: i cicli di addestramento stampano migliaia di righe. Senza scorrimento, il pannello di output esplode.
- **Salvataggio automatico**: ti dimenticherai di salvare. Il tuo script di addestramento eseguirà codice vecchio. Il salvataggio automatico lo evita.

### Passo 4: integrazione con il terminale

Il terminale integrato di VS Code è dove esegui gli script di addestramento, monitori le GPU e gestisci gli ambienti.

Configuralo bene:

```jsonc
{
    "terminal.integrated.defaultProfile.osx": "zsh",
    "terminal.integrated.defaultProfile.linux": "bash",
    "terminal.integrated.fontSize": 13,
    "terminal.integrated.scrollback": 10000
}
```

Scorciatoie utili:

| Azione | macOS | Linux/Windows |
|--------|-------|---------------|
| Mostra/nascondi il terminale | `` Ctrl+` `` | `` Ctrl+` `` |
| Nuovo terminale | `` Ctrl+Shift+` `` | `` Ctrl+Shift+` `` |
| Dividi il terminale | `Cmd+\` | `Ctrl+Shift+5` |

I terminali divisi sono comodi: uno per eseguire lo script, uno per monitorare la GPU con `nvidia-smi -l 1` o `watch -n 1 nvidia-smi`.

### Passo 5: sviluppo remoto (SSH sulle macchine con GPU)

Questa è l'estensione più importante per il lavoro di AI. Eseguirai l'addestramento su macchine remote (VM nel cloud, server di laboratorio, Lambda, Vast.ai). Remote SSH ti permette di aprire il filesystem remoto, modificare file, usare terminali e fare debug come se tutto fosse locale.

Configurazione:

1. Installa l'estensione Remote SSH (fatto nel Passo 2).
2. Premi `Ctrl+Shift+P` (o `Cmd+Shift+P`) e digita "Remote-SSH: Connect to Host".
3. Inserisci `user@your-gpu-box-ip`.
4. VS Code installa automaticamente la sua componente server sulla macchina remota.

Per accedere senza password, configura le chiavi SSH:

```bash
ssh-keygen -t ed25519 -C "your-email@example.com"
ssh-copy-id user@your-gpu-box-ip
```

Per comodità, aggiungi l'host a `~/.ssh/config`:

```
Host gpu-box
    HostName 203.0.113.50
    User ubuntu
    IdentityFile ~/.ssh/id_ed25519
    ForwardAgent yes
```

Ora `Remote-SSH: Connect to Host > gpu-box` si collega all'istante.

## Alternative

### Cursor

[cursor.com](https://cursor.com) è un fork di VS Code con generazione di codice tramite AI integrata. Usa lo stesso ecosistema di estensioni e lo stesso formato delle impostazioni. Se usi Cursor, tutto ciò che c'è in questa lezione vale comunque. Importa gli stessi `settings.json` ed `extensions.json`.

### Windsurf

[windsurf.com](https://windsurf.com) è un altro fork di VS Code pensato prima di tutto per l'AI. Vale lo stesso discorso: stesse estensioni, stesso formato delle impostazioni, stesso supporto a Remote SSH.

### Vim/Neovim

Se usi già Vim o Neovim e ci sei produttivo, resta lì. La configurazione minima per il lavoro di AI in Python:

- **pyright** o **pylsp** per il controllo dei tipi (tramite Mason o con installazione manuale)
- **nvim-lspconfig** per l'integrazione con il language server
- **jupyter-vim** o **molten-nvim** per un'esecuzione simile a quella dei notebook
- **telescope.nvim** per la ricerca di file e simboli
- **none-ls.nvim** con black e ruff per formattazione e linting

Se non usi già Vim, non iniziare adesso. La curva di apprendimento entrerebbe in competizione con lo studio dell'AI engineering. Usa VS Code.

## Usalo

Con questa configurazione, il tuo flusso di lavoro quotidiano è questo:

1. Apri la cartella del progetto in VS Code (o collegati via Remote SSH a una macchina con GPU).
2. Scrivi Python nell'editor con autocompletamento, suggerimenti sui tipi ed errori in linea.
3. Esegui i notebook Jupyter direttamente nell'editor con l'estensione Jupyter.
4. Usa il terminale integrato per gli script di addestramento, `uv pip install` e il monitoraggio della GPU.
5. Rivedi le modifiche con GitLens prima di fare il commit.

## Esercizi

1. Installa VS Code e tutte le estensioni elencate nel Passo 2
2. Copia il `settings.json` di questa lezione nella configurazione di VS Code
3. Apri un file Python e verifica che Pylance mostri i suggerimenti sui tipi e che Black formatti al salvataggio
4. Se hai accesso a una macchina remota, configura Remote SSH e apri una cartella su di essa

### Suggerimenti

**Esercizio 1.** Installa le estensioni della tabella del Passo 2, oppure installa ogni ID presente in `code/vscode/extensions.json` con `code --install-extension <id>`. Esegui `code --list-extensions` e confronta ogni ID con il file.

**Esercizio 2.** Apri Settings > Open Settings (JSON) e copiaci dentro il contenuto di `code/vscode/settings.json`. Se il file contiene già delle impostazioni, unisci le chiavi e mantieni un JSON valido: VS Code segnala un file rotto con una linea rossa.

**Esercizio 3.** Scrivi una funzione con un'annotazione di tipo, poi passa il mouse sopra una sua chiamata: Pylance mostra il tipo dedotto. Aggiungi degli spazi in più in una riga e salva il file: Black deve riformattare la riga al salvataggio.

**Esercizio 4.** Prima aggiungi il server a `~/.ssh/config` e verifica che `ssh <host>` funzioni in un terminale. Poi usa il comando di Remote SSH per collegarti: la barra di stato mostra il nome dell'host quando VS Code gira sulla macchina remota.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| LSP | "Il motore dell'autocompletamento" | Language Server Protocol: uno standard con cui gli editor ottengono informazioni sui tipi, completamenti e diagnostica da un server specifico per il linguaggio |
| Pylance | "Il plugin di Python" | Il language server Python di Microsoft, che usa Pyright per il controllo dei tipi e IntelliSense |
| Remote SSH | "Lavorare sul server" | Un'estensione di VS Code che esegue un server leggero su una macchina remota e trasmette l'interfaccia al tuo editor locale |
| Format on save | "Prettier automatico" | L'editor esegue un formattatore (Black, Ruff) ogni volta che salvi, così lo stile del codice è sempre coerente |
