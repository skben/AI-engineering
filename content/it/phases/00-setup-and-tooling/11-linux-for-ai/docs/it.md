# Linux per l'AI

> La maggior parte dell'AI gira su Linux. Devi saperne abbastanza da non restare bloccato.

**Type:** Learn
**Languages:** --
**Prerequisites:** Phase 0, Lesson 01
**Time:** ~30 minutes

## Obiettivi di apprendimento

- Navigare il file system di Linux ed eseguire le operazioni essenziali sui file dalla riga di comando
- Gestire i permessi dei file con `chmod` e `chown` per risolvere gli errori "Permission denied"
- Installare pacchetti di sistema con `apt` e preparare da zero una macchina con GPU per il lavoro di AI
- Riconoscere le differenze tra macOS e Linux che mettono spesso in difficoltà chi lavora su macchine remote

## Il problema

Sviluppi su macOS o Windows. Ma nel momento in cui ti colleghi via SSH a una macchina GPU nel cloud, noleggi un'istanza Lambda o avvii una macchina EC2, ti ritrovi su Ubuntu. Il terminale è la tua unica interfaccia. Non c'è Finder, non c'è Esplora risorse, non c'è interfaccia grafica. Se non sai navigare il file system, installare pacchetti e gestire i processi dalla riga di comando, finisci per pagare ore di GPU inattiva mentre cerchi su Google "come si decomprime un file su Linux".

Questa è una guida di sopravvivenza. Copre esattamente ciò che ti serve per lavorare su una macchina Linux remota per l'AI. Niente di più.

## Struttura del file system

Linux organizza tutto sotto un'unica radice `/`. Non esistono `C:\` o `/Volumes`. Le cartelle che toccherai davvero:

```mermaid
graph TD
    root["/"] --> home["home/your-username/<br/>Your files — clone repos, run training"]
    root --> tmp["tmp/<br/>Temporary files, cleared on reboot"]
    root --> usr["usr/<br/>System programs and libraries"]
    root --> etc["etc/<br/>Config files"]
    root --> varlog["var/log/<br/>Logs — check when something breaks"]
    root --> mnt["mnt/ or /media/<br/>External drives and volumes"]
    root --> proc["proc/ and /sys/<br/>Virtual files — kernel and hardware info"]
```

La tua home è `~` oppure `/home/your-username`. Quasi tutto quello che fai succede qui.

## Comandi essenziali

Questi sono i 13 comandi che coprono la maggior parte di ciò che farai su una macchina GPU remota.

### Spostarsi

```bash
pwd                         # Where am I?
ls                          # What's here?
ls -la                      # What's here, including hidden files with details?
cd /path/to/dir             # Go there
cd ~                        # Go home
cd ..                       # Go up one level
```

### File e cartelle

```bash
mkdir my-project            # Create a directory
mkdir -p a/b/c              # Create nested directories in one shot

cp file.txt backup.txt      # Copy a file
cp -r src/ src-backup/      # Copy a directory (recursive)

mv old.txt new.txt          # Rename a file
mv file.txt /tmp/           # Move a file

rm file.txt                 # Delete a file (no trash, it's gone)
rm -rf my-dir/              # Delete a directory and everything inside
```

`rm -rf` è definitivo. Non si può annullare. Controlla due volte il percorso prima di premere Invio.

### Leggere i file

```bash
cat file.txt                # Print entire file
head -20 file.txt           # First 20 lines
tail -20 file.txt           # Last 20 lines
tail -f log.txt             # Follow a log file in real time (Ctrl+C to stop)
less file.txt               # Scroll through a file (q to quit)
```

### Cercare

```bash
grep "error" training.log           # Find lines containing "error"
grep -r "learning_rate" .           # Search all files in current directory
grep -i "cuda" config.yaml          # Case-insensitive search

find . -name "*.py"                 # Find all Python files under current dir
find . -name "*.ckpt" -size +1G     # Find checkpoint files larger than 1GB
```

## Permessi

Su Linux ogni file ha un proprietario e dei bit di permesso. Ci andrai a sbattere quando uno script non si esegue o quando non riesci a scrivere in una cartella.

```bash
ls -l train.py
# -rwxr-xr-- 1 user group 2048 Mar 19 10:00 train.py
#  ^^^             owner permissions: read, write, execute
#     ^^^          group permissions: read, execute
#        ^^        everyone else: read only
```

Correzioni comuni:

```bash
chmod +x train.sh           # Make a script executable
chmod 755 deploy.sh         # Owner: full, others: read+execute
chmod 644 config.yaml       # Owner: read+write, others: read only

chown user:group file.txt   # Change who owns a file (needs sudo)
```

Quando qualcosa dice "Permission denied", quasi sempre è un problema di permessi. `chmod +x` o `sudo` risolvono la maggior parte dei casi.

## Gestione dei pacchetti (apt)

Ubuntu usa `apt`. È così che installi il software a livello di sistema.

```bash
sudo apt update             # Refresh the package list (always do this first)
sudo apt install -y htop    # Install a package (-y skips confirmation)
sudo apt install -y build-essential  # C compiler, make, etc. Needed by many Python packages
sudo apt install -y tmux    # Terminal multiplexer (keep sessions alive after disconnect)

apt list --installed        # What's installed?
sudo apt remove htop        # Uninstall
```

I pacchetti più comuni da installare su una macchina GPU appena creata:

```bash
sudo apt update && sudo apt install -y \
    build-essential \
    git \
    curl \
    wget \
    tmux \
    htop \
    unzip \
    python3-venv
```

## Utenti e sudo

Di solito sei collegato come utente normale. Alcune operazioni richiedono l'accesso root (amministratore).

```bash
whoami                      # What user am I?
sudo command                # Run a single command as root
sudo su                     # Become root (exit to go back, use sparingly)
```

Sulle istanze GPU nel cloud di solito sei l'unico utente e hai già l'accesso sudo. Non eseguire tutto come root. Usa sudo solo quando serve.

## Processi e systemd

Quando il tuo addestramento si blocca, o devi controllare cosa sta girando:

```bash
htop                        # Interactive process viewer (q to quit)
ps aux | grep python        # Find running Python processes
kill 12345                  # Gracefully stop process with PID 12345
kill -9 12345               # Force kill (use when graceful doesn't work)
nvidia-smi                  # GPU processes and memory usage
```

systemd gestisce i servizi (demoni in background). Lo userai se esegui server di inferenza:

```bash
sudo systemctl start nginx          # Start a service
sudo systemctl stop nginx           # Stop it
sudo systemctl restart nginx        # Restart it
sudo systemctl status nginx         # Check if it's running
sudo systemctl enable nginx         # Start automatically on boot
```

## Spazio su disco

Le macchine con GPU hanno spesso poco spazio su disco. Modelli e dataset lo riempiono in fretta.

```bash
df -h                       # Disk usage for all mounted drives
df -h /home                 # Disk usage for /home specifically

du -sh *                    # Size of each item in current directory
du -sh ~/.cache             # Size of your cache (pip, huggingface models land here)
du -sh /data/checkpoints/   # Check how big your checkpoints are

# Find the biggest space hogs
du -h --max-depth=1 / 2>/dev/null | sort -hr | head -20
```

Modi comuni per recuperare spazio:

```bash
# Clear pip cache
pip cache purge

# Clear apt cache
sudo apt clean

# Remove old checkpoints you don't need
rm -rf checkpoints/epoch_01/ checkpoints/epoch_02/
```

## Rete

Dalla riga di comando scaricherai modelli, trasferirai file e chiamerai API.

```bash
# Download files
wget https://example.com/model.bin                   # Download a file
curl -O https://example.com/data.tar.gz              # Same thing with curl
curl -s https://api.example.com/health | python3 -m json.tool  # Hit an API, pretty-print JSON

# Transfer files between machines
scp model.bin user@remote:/data/                     # Copy file to remote machine
scp user@remote:/data/results.csv .                  # Copy file from remote to local
scp -r user@remote:/data/checkpoints/ ./local-dir/   # Copy directory

# Sync directories (faster than scp for large transfers, resumes on failure)
rsync -avz --progress ./data/ user@remote:/data/
rsync -avz --progress user@remote:/results/ ./results/
```

Per qualsiasi cosa di grandi dimensioni usa `rsync` invece di `scp`. Trasferisce solo i byte modificati e gestisce le connessioni interrotte.

## tmux: mantieni vive le sessioni

Quando sei collegato via SSH a una macchina remota, chiudere il portatile uccide il tuo addestramento. tmux lo impedisce.

```bash
tmux new -s train           # Start a new session named "train"
# ... start your training, then:
# Ctrl+B, then D            # Detach (training keeps running)

tmux ls                     # List sessions
tmux attach -t train        # Reattach to session

# Inside tmux:
# Ctrl+B, then %            # Split pane vertically
# Ctrl+B, then "            # Split pane horizontally
# Ctrl+B, then arrow keys   # Switch between panes
```

Esegui sempre i lavori di addestramento lunghi dentro tmux. Sempre.

## WSL2 per chi usa Windows

Se sei su Windows, WSL2 ti dà un vero ambiente Linux senza bisogno del dual boot.

```bash
# In PowerShell (admin)
wsl --install -d Ubuntu-24.04

# After restart, open Ubuntu from Start menu
sudo apt update && sudo apt upgrade -y
```

WSL2 esegue un vero kernel Linux. Tutto ciò che c'è in questa lezione funziona al suo interno. Da dentro WSL, i tuoi file di Windows si trovano in `/mnt/c/Users/YourName/`.

Il passthrough della GPU funziona con i driver NVIDIA installati sul lato Windows. Installa il driver NVIDIA per Windows (non quello per Linux) e CUDA sarà disponibile dentro WSL2.

## Insidie: da macOS a Linux

Le cose che ti faranno inciampare se arrivi da macOS:

| macOS | Linux | Note |
|-------|-------|-------|
| `brew install` | `sudo apt install` | A volte i nomi dei pacchetti sono diversi. `brew install htop` e `sudo apt install htop` funzionano allo stesso modo, ma `brew install readline` e `sudo apt install libreadline-dev` no. |
| `open file.txt` | `xdg-open file.txt` | Ma su una macchina remota non avrai un'interfaccia grafica. Usa `cat` o `less`. |
| `pbcopy` / `pbpaste` | Non disponibili | Via SSH non esiste una pipe da/verso gli appunti. |
| `~/.zshrc` | `~/.bashrc` | macOS usa zsh di default. La maggior parte dei server Linux usa bash. |
| `/opt/homebrew/` | `/usr/bin/`, `/usr/local/bin/` | I binari si trovano in posti diversi. |
| `sed -i '' 's/a/b/' file` | `sed -i 's/a/b/' file` | Il sed di macOS richiede una stringa vuota dopo `-i`. Quello di Linux no. |
| File system non sensibile alle maiuscole | File system sensibile alle maiuscole | Su Linux `Model.py` e `model.py` sono due file diversi. |
| Fine riga `\n` | Fine riga `\n` | Uguale. Ma Windows usa `\r\n`, che rompe gli script bash. Esegui `dos2unix` per correggere. |

## Scheda di riferimento rapido

```
Navigation:     pwd, ls, cd, find
Files:          cp, mv, rm, mkdir, cat, head, tail, less
Search:         grep, find
Permissions:    chmod, chown, sudo
Packages:       apt update, apt install
Processes:      htop, ps, kill, nvidia-smi
Services:       systemctl start/stop/restart/status
Disk:           df -h, du -sh
Network:        curl, wget, scp, rsync
Sessions:       tmux new/attach/detach
```

```figure
s0-process-fork
```

## Esercizi

1. Collegati via SSH a una qualsiasi macchina Linux (oppure apri WSL2) e spostati nella tua home. Crea una cartella di progetto, crea al suo interno tre file vuoti con `touch`, poi elencali con `ls -la`.
2. Installa `htop` con apt, eseguilo e individua il processo che usa più memoria.
3. Avvia una sessione tmux, esegui `sleep 300` al suo interno, staccati, elenca le sessioni e riagganciati.
4. Usa `df -h` per controllare lo spazio su disco disponibile, poi usa `du -sh ~/.cache/*` per scoprire cosa occupa spazio nella tua cache.
5. Trasferisci un file dalla tua macchina locale a una remota con `scp`, poi fai lo stesso trasferimento con `rsync` e confronta l'esperienza.

### Suggerimenti

**Esercizio 1.** Usa `cd ~`, `mkdir` e `cd` per entrare nella nuova cartella, poi esegui `touch` con tre nomi di file. Nell'output di `ls -la`, controlla che i tre file abbiano dimensione 0 e il tuo nome utente come proprietario.

**Esercizio 2.** Installa con `sudo apt install -y htop`, avvialo e premi `F6` (o clicca sul nome della colonna) per ordinare per `MEM%`. Il processo in cima all'elenco è quello che usa più memoria.

**Esercizio 3.** Usa `tmux new -s train` come nella lezione, esegui `sleep 300` e staccati con `Ctrl+B` e poi `d`. Esegui `tmux ls` per vedere la sessione, poi `tmux attach -t train`: `sleep` deve essere ancora in esecuzione.

**Esercizio 4.** Esegui `df -h` e leggi la colonna `Avail` per il file system che contiene la tua home. Poi esegui `du -sh ~/.cache/* | sort -h`, così la cartella più grande compare nell'ultima riga.

**Esercizio 5.** Copia un file con `scp file.txt user@host:~/`, poi esegui `rsync -avP file.txt user@host:~/` per lo stesso file. Esegui il comando `rsync` una seconda volta: non invia quasi nulla, perché il file sul lato remoto non è cambiato.
