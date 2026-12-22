# Terminale e shell

> Il terminale è dove vivono gli AI engineer. Mettiti comodo.

**Type:** Learn
**Languages:** --
**Prerequisites:** Phase 0, Lesson 01
**Time:** ~35 minutes

## Obiettivi di apprendimento

- Usare pipe, redirezioni e `grep` per filtrare ed elaborare i log di addestramento dalla riga di comando
- Creare sessioni tmux persistenti con più pannelli per seguire contemporaneamente l'addestramento e il monitoraggio della GPU
- Monitorare le risorse di sistema e della GPU con `htop`, `nvtop` e `nvidia-smi`
- Trasferire file tra macchine locali e remote usando SSH, `scp` e `rsync`

## Il problema

Passerai più tempo nel terminale che in qualsiasi editor. Cicli di addestramento, monitoraggio della GPU, lettura dei log in coda, sessioni SSH remote, gestione degli ambienti. Ogni flusso di lavoro di AI passa per la shell. Se qui sei lento, sei lento ovunque.

Questa lezione copre le competenze da terminale che contano per il lavoro di AI. Niente storia di Unix. Nessun approfondimento sullo scripting Bash. Solo ciò che ti serve.

## Il concetto

```mermaid
graph TD
    subgraph tmux["tmux session: training"]
        subgraph top["Top row"]
            P1["Pane 1: Training run<br/>python train.py<br/>Epoch 12/100 ..."]
            P2["Pane 2: GPU monitor<br/>watch -n1 nvidia-smi<br/>GPU: 78% | Mem: 14/24G"]
        end
        P3["Pane 3: Logs + experiments<br/>tail -f logs/train.log | grep loss"]
    end
```

Tre cose in esecuzione contemporaneamente. Un solo terminale. Puoi staccarti (detach), andare a casa, ricollegarti via SSH e riagganciarti (reattach). L'addestramento continua a girare.

```figure
s0-shell-pipeline
```

## Costruiscilo

### Passo 1: conosci la tua shell

Controlla quale shell stai usando:

```bash
echo $SHELL
```

La maggior parte dei sistemi usa `bash` o `zsh`. Vanno bene entrambe. I comandi di questo corso funzionano in tutte e due.

Le cose fondamentali da sapere:

```bash
# Move around
cd ~/projects/ai-engineering-from-scratch
pwd
ls -la

# History search (most useful shortcut you'll learn)
# Ctrl+R then type part of a previous command
# Press Ctrl+R again to cycle through matches

# Clear terminal
clear   # or Ctrl+L

# Cancel a running command
# Ctrl+C

# Suspend a running command (resume with fg)
# Ctrl+Z
```

### Passo 2: pipe e redirezioni

Le pipe collegano i comandi tra loro. È così che elabori i log, filtri l'output e concateni gli strumenti. Le userai di continuo.

```bash
# Count how many times "loss" appears in a log
cat train.log | grep "loss" | wc -l

# Extract just the loss values from training output
grep "loss:" train.log | awk '{print $NF}' > losses.txt

# Watch a log file update in real time, filtering for errors
tail -f train.log | grep --line-buffered "ERROR"

# Sort experiments by final accuracy
grep "final_accuracy" results/*.log | sort -t= -k2 -n -r

# Redirect stdout and stderr to separate files
python train.py > output.log 2> errors.log

# Redirect both to the same file
python train.py > train_full.log 2>&1
```

Le quattro redirezioni e la pipe che ti servono:

| Simbolo | Cosa fa |
|--------|-------------|
| `>` | Scrive stdout su file (sovrascrivendo) |
| `>>` | Aggiunge stdout in fondo al file |
| `2>` | Scrive stderr su file |
| `2>&1` | Manda stderr nello stesso posto di stdout |
| `\|` | Passa lo stdout di un comando come stdin al successivo |

### Passo 3: processi in background

I cicli di addestramento durano ore. Non vuoi tenere il terminale aperto per tutto il tempo.

```bash
# Run in background (output still goes to terminal)
python train.py &

# Run in background, immune to hangup (closing terminal won't kill it)
nohup python train.py > train.log 2>&1 &

# Check what's running in background
jobs
ps aux | grep train.py

# Bring a background job to foreground
fg %1

# Kill a background process
kill %1
# or find its PID and kill that
kill $(pgrep -f "train.py")
```

La differenza tra `&`, `nohup` e `screen`/`tmux`:

| Metodo | Sopravvive alla chiusura del terminale? | Ci si può riagganciare? |
|--------|-------------------------|---------------|
| `command &` | No | No |
| `nohup command &` | Sì | No (controlla il file di log) |
| `screen` / `tmux` | Sì | Sì |

Per tutto ciò che dura più di qualche minuto, usa tmux.

### Passo 4: tmux

tmux ti permette di creare sessioni di terminale persistenti con più pannelli. È in assoluto lo strumento più utile per gestire i cicli di addestramento.

```bash
# Install
# macOS
brew install tmux
# Ubuntu
sudo apt install tmux

# Start a named session
tmux new -s training

# Split horizontally
# Ctrl+B then "

# Split vertically
# Ctrl+B then %

# Navigate between panes
# Ctrl+B then arrow keys

# Detach (session keeps running)
# Ctrl+B then d

# Reattach
tmux attach -t training

# List sessions
tmux ls

# Kill a session
tmux kill-session -t training
```

Una tipica sessione di lavoro di AI:

```bash
tmux new -s train

# Pane 1: start training
python train.py --epochs 100 --lr 1e-4

# Ctrl+B, " to split, then run GPU monitor
watch -n1 nvidia-smi

# Ctrl+B, % to split vertically, tail the logs
tail -f logs/experiment.log

# Now detach with Ctrl+B, d
# SSH out, go get coffee, come back
# tmux attach -t train
```

### Passo 5: monitoraggio con htop e nvtop

```bash
# System processes (better than top)
htop

# GPU processes (if you have NVIDIA GPU)
# Install: sudo apt install nvtop (Ubuntu) or brew install nvtop (macOS)
nvtop

# Quick GPU check without nvtop
nvidia-smi

# Watch GPU usage update every second
watch -n1 nvidia-smi

# See which processes are using the GPU
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
```

I tasti di `htop` che userai:
- `F6` o `>` per ordinare per colonna (ordina per memoria per trovare i memory leak)
- `F5` per attivare/disattivare la vista ad albero (mostra i processi figli)
- `F9` per terminare un processo
- `/` per cercare il nome di un processo

### Passo 6: SSH per le macchine GPU remote

Quando noleggi una GPU nel cloud (Lambda, RunPod, Vast.ai), ti colleghi via SSH.

```bash
# Basic connection
ssh user@gpu-box-ip

# With a specific key
ssh -i ~/.ssh/my_gpu_key user@gpu-box-ip

# Copy files to remote
scp model.pt user@gpu-box-ip:~/models/

# Copy files from remote
scp user@gpu-box-ip:~/results/metrics.json ./

# Sync a whole directory (faster for many files)
rsync -avz ./data/ user@gpu-box-ip:~/data/

# Port forward (access remote Jupyter/TensorBoard locally)
ssh -L 8888:localhost:8888 user@gpu-box-ip
# Now open localhost:8888 in your browser

# SSH config for convenience
# Add to ~/.ssh/config:
# Host gpu
#     HostName 192.168.1.100
#     User ubuntu
#     IdentityFile ~/.ssh/gpu_key
#
# Then just:
# ssh gpu
```

### Passo 7: alias utili per il lavoro di AI

Aggiungi questi al tuo `~/.bashrc` o `~/.zshrc`:

```bash
source phases/00-setup-and-tooling/10-terminal-and-shell/code/shell_aliases.sh
```

Oppure copia solo quelli che ti interessano. Gli alias principali:

```bash
# GPU status at a glance
alias gpu='nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader'

# Kill all Python training processes
alias killtraining='pkill -f "python.*train"'

# Quick virtual environment activate
alias ae='source .venv/bin/activate'

# Watch training loss
alias watchloss='tail -f logs/*.log | grep --line-buffered "loss"'
```

Vedi `code/shell_aliases.sh` per l'elenco completo.

### Passo 8: pattern comuni da terminale nel lavoro di AI

Questi ricorrono di continuo nella pratica:

```bash
# Run training, log everything, notify when done
python train.py 2>&1 | tee train.log; echo "DONE" | mail -s "Training complete" you@email.com

# Compare two experiment logs side by side
diff <(grep "accuracy" exp1.log) <(grep "accuracy" exp2.log)

# Find the largest model files (clean up disk space)
find . -name "*.pt" -o -name "*.safetensors" | xargs du -h | sort -rh | head -20

# Download a model from Hugging Face
wget https://huggingface.co/model/resolve/main/model.safetensors

# Untar a dataset
tar xzf dataset.tar.gz -C ./data/

# Count lines in all Python files (see how big your project is)
find . -name "*.py" | xargs wc -l | tail -1

# Check disk space (training data fills disks fast)
df -h
du -sh ./data/*

# Environment variable check before training
env | grep -i cuda
env | grep -i torch
```

## Usalo

Ecco quando entra in gioco ciascuno strumento durante questo corso:

| Strumento | Quando lo usi |
|------|----------------|
| tmux | In ogni ciclo di addestramento (dalla fase 3 in poi) |
| `tail -f` + `grep` | Per monitorare i log di addestramento |
| `nohup` / `&` | Per attività veloci in background |
| `htop` / `nvtop` | Per fare debug di addestramenti lenti ed errori OOM |
| SSH + `rsync` | Per lavorare su GPU nel cloud |
| Pipe + redirezioni | Per elaborare i risultati degli esperimenti |
| Alias | Per risparmiare tempo sui comandi ripetitivi |

## Esercizi

1. Installa tmux, crea una sessione con tre pannelli ed esegui `htop` in uno, `watch -n1 date` in un altro e uno script Python nel terzo. Staccati e riagganciati.
2. Aggiungi gli alias di `code/shell_aliases.sh` alla configurazione della tua shell e ricaricala con `source ~/.zshrc` (o `~/.bashrc`).
3. Crea un log di addestramento finto con `for i in $(seq 1 100); do echo "epoch $i loss: $(echo "scale=4; 1/$i" | bc)"; sleep 0.1; done > fake_train.log` e poi usa `grep`, `tail` e `awk` per estrarre solo i valori di loss.
4. Configura una voce di SSH config per un server a cui hai accesso (oppure usa `localhost` per esercitarti con la sintassi).

### Suggerimenti

**Esercizio 1.** Inizia con `tmux new -s practice`, poi dividi i pannelli con il prefisso `Ctrl+B` seguito da `"` e `%`, e spostati tra i pannelli con `Ctrl+B` e un tasto freccia. Staccati con `Ctrl+B` poi `d`, esegui `tmux ls` e riagganciati con `tmux attach -t practice`: tutti e tre i programmi devono essere ancora in esecuzione.

**Esercizio 2.** Copia le righe di `code/shell_aliases.sh` alla fine di `~/.zshrc` o `~/.bashrc`, poi esegui `source` su quel file. Esegui `alias` o `type <name>` su uno dei nuovi alias per confermare che la shell lo conosce.

**Esercizio 3.** Prima esegui `tail -5 fake_train.log` per vedere il formato delle righe. Poi filtra con `grep loss` e stampa solo l'ultimo campo con `awk '{print $NF}'`: l'output deve essere composto da 100 numeri sempre più piccoli.

**Esercizio 4.** Copia il blocco `Host gpu` della lezione in `~/.ssh/config` e cambia `HostName` e `User` con quelli del tuo server, oppure con `localhost` e il tuo nome utente. Esegui `ssh -G gpu` per stampare le impostazioni che SSH userà. Se hai un server SSH raggiungibile che accetta la tua chiave, esegui `ssh gpu` per collegarti.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Shell | "Il terminale" | Il programma che interpreta i tuoi comandi (bash, zsh, fish) |
| tmux | "Multiplexer di terminale" | Un programma che ti permette di eseguire più sessioni di terminale dentro una sola finestra, e di staccarti e riagganciarti |
| Pipe | "Quella barretta" | L'operatore `\|` che passa l'output di un comando come input a un altro |
| PID | "ID del processo" | Un numero univoco assegnato a ogni processo in esecuzione, usato per monitorarlo o terminarlo |
| nohup | "No hangup" | Esegue un comando immune al segnale di hangup, così chiudere il terminale non lo termina |
| SSH | "Collegarsi al server" | Secure Shell, un protocollo cifrato per eseguire comandi su una macchina remota |
