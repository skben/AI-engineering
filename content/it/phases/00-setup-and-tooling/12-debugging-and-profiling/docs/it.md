# Debug e profilazione

> I bug peggiori nell'AI non mandano in crash niente. Addestrano in silenzio sulla spazzatura e mostrano una bellissima curva di loss.

**Type:** Build
**Language:** Python
**Prerequisites:** Lesson 1 (Dev Environment), basic PyTorch familiarity
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Usare `breakpoint()` condizionali e `debug_print` per ispezionare shape, dtype e valori NaN dei tensor a metà addestramento
- Profilare i cicli di addestramento con `cProfile`, `line_profiler` e `tracemalloc` per trovare i colli di bottiglia
- Individuare i bug più comuni nell'AI: shape incompatibili, loss NaN, data leakage e tensor sul dispositivo sbagliato
- Configurare TensorBoard per visualizzare curve di loss, istogrammi dei pesi e distribuzioni dei gradienti

## Il problema

Il codice di AI fallisce in modo diverso dal codice normale. Una web app va in crash con uno stack trace. Un ciclo di addestramento configurato male gira per 8 ore, brucia $200 di tempo GPU e produce un modello che predice la media di ogni input. Il codice non ha mai dato errore. Il bug era un tensor sul dispositivo sbagliato, un `.detach()` dimenticato o delle etichette che finivano tra le feature.

Ti servono strumenti di debug che intercettino questi fallimenti silenziosi prima che ti facciano sprecare tempo e calcolo.

## Il concetto

Il debug nell'AI opera su tre livelli:

```mermaid
graph TD
    L3["3. Training Dynamics<br/>Loss curves, gradient norms, activations"] --> L2
    L2["2. Tensor Operations<br/>Shapes, dtypes, devices, NaN/Inf values"] --> L1
    L1["1. Standard Python<br/>Breakpoints, logging, profiling, memory"]
```

Quasi tutti saltano direttamente al livello 3 (fissare TensorBoard). Ma l'80% dei bug nell'AI vive ai livelli 1 e 2.

```figure
s0-flame-hot
```

## Costruiscilo

### Parte 1: debug con le print (sì, funziona)

Il debug con le print viene spesso liquidato con sufficienza. Non dovrebbe. Con il codice che manipola tensor, una print mirata batte l'esecuzione passo passo in un debugger, perché ti serve vedere shape, dtype e intervalli di valori tutti insieme.

```python
def debug_print(name, tensor):
    print(f"{name}: shape={tensor.shape}, dtype={tensor.dtype}, "
          f"device={tensor.device}, "
          f"min={tensor.min().item():.4f}, max={tensor.max().item():.4f}, "
          f"mean={tensor.mean().item():.4f}, "
          f"has_nan={tensor.isnan().any().item()}")
```

Chiamala dopo ogni operazione sospetta. Quando hai trovato il bug, togli le print. Semplice.

### Parte 2: il debugger di Python (pdb e breakpoint)

Il debugger integrato è sottovalutato nel lavoro di AI. Inserisci `breakpoint()` nel tuo ciclo di addestramento e ispeziona i tensor in modo interattivo.

```python
def training_step(model, batch, criterion, optimizer):
    inputs, labels = batch
    outputs = model(inputs)
    loss = criterion(outputs, labels)

    if loss.item() > 100 or torch.isnan(loss):
        breakpoint()

    loss.backward()
    optimizer.step()
```

Quando il debugger si ferma, ecco i comandi utili:

- `p outputs.shape` per controllare le shape
- `p loss.item()` per vedere il valore della loss
- `p torch.isnan(outputs).sum()` per contare i NaN
- `p model.fc1.weight.grad` per controllare i gradienti
- `c` per continuare, `q` per uscire

Questo è debug condizionale. Ti fermi solo quando qualcosa sembra sbagliato. In un addestramento da 10,000 step, fa la differenza.

### Parte 3: il logging di Python

Sostituisci le print con il logging quando il debug va oltre un controllo veloce.

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

logger.info("Starting training: lr=%.4f, batch_size=%d", lr, batch_size)
logger.warning("Loss spike detected: %.4f at step %d", loss.item(), step)
logger.error("NaN loss at step %d, stopping", step)
```

Il logging ti dà timestamp, livelli di gravità e output su file. Quando un addestramento fallisce alle 3 di notte, vuoi un file di log, non un output del terminale ormai scomparso dallo schermo.

### Parte 4: misurare il tempo delle sezioni di codice

Sapere dove se ne va il tempo è il primo passo per ottimizzare.

```python
import time

class Timer:
    def __init__(self, name=""):
        self.name = name

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        elapsed = time.perf_counter() - self.start
        print(f"[{self.name}] {elapsed:.4f}s")

with Timer("data loading"):
    batch = next(dataloader_iter)

with Timer("forward pass"):
    outputs = model(batch)

with Timer("backward pass"):
    loss.backward()
```

Una scoperta frequente: il caricamento dei dati occupa il 60% del tempo di addestramento. La soluzione è `num_workers > 0` nel tuo DataLoader, non una GPU più veloce.

### Parte 5: cProfile e line_profiler

Quando ti serve qualcosa di più dei timer manuali:

```bash
python -m cProfile -s cumtime train.py
```

Questo mostra ogni chiamata di funzione ordinata per tempo cumulativo. Per una profilazione riga per riga:

```bash
pip install line_profiler
```

```python
@profile
def train_step(model, data, target):
    output = model(data)
    loss = F.cross_entropy(output, target)
    loss.backward()
    return loss

# Run with: kernprof -l -v train.py
```

### Parte 6: profilazione della memoria

#### Memoria della CPU con tracemalloc

```python
import tracemalloc

tracemalloc.start()

# your code here
model = build_model()
data = load_dataset()

snapshot = tracemalloc.take_snapshot()
top_stats = snapshot.statistics("lineno")
for stat in top_stats[:10]:
    print(stat)
```

#### Memoria della CPU con memory_profiler

```bash
pip install memory_profiler
```

```python
from memory_profiler import profile

@profile
def load_data():
    raw = read_csv("data.csv")       # watch memory jump here
    processed = preprocess(raw)       # and here
    return processed
```

Eseguilo con `python -m memory_profiler your_script.py` per vedere l'uso di memoria riga per riga.

#### Memoria della GPU con PyTorch

```python
import torch

if torch.cuda.is_available():
    print(torch.cuda.memory_summary())

    print(f"Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"Cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
```

Quando finisci la memoria (OOM, Out of Memory):

1. Riduci la dimensione del batch (la prima cosa da provare, sempre)
2. Usa `torch.cuda.empty_cache()` per liberare la memoria in cache
3. Usa `del tensor` seguito da `torch.cuda.empty_cache()` per i risultati intermedi di grandi dimensioni
4. Usa la precisione mista (`torch.cuda.amp`) per dimezzare l'uso di memoria
5. Usa il gradient checkpointing per i modelli molto profondi

### Parte 7: bug comuni nell'AI e come intercettarli

#### Shape incompatibili

È il bug più frequente. Un tensor ha shape `[batch, features]` quando il modello si aspetta `[batch, channels, height, width]`.

```python
def check_shapes(model, sample_input):
    print(f"Input: {sample_input.shape}")
    hooks = []

    def make_hook(name):
        def hook(module, inp, out):
            in_shape = inp[0].shape if isinstance(inp, tuple) else inp.shape
            out_shape = out.shape if hasattr(out, "shape") else type(out)
            print(f"  {name}: {in_shape} -> {out_shape}")
        return hook

    for name, module in model.named_modules():
        hooks.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        model(sample_input)

    for h in hooks:
        h.remove()
```

Eseguila una volta con un batch di esempio. Mappa ogni trasformazione di shape nel tuo modello.

#### Loss NaN

Una loss NaN significa che qualcosa è esploso. Cause comuni:

- Learning rate troppo alto
- Divisione per zero in una loss personalizzata
- Logaritmo di zero o di un numero negativo
- Gradienti che esplodono nelle RNN

```python
def detect_nan(model, loss, step):
    if torch.isnan(loss):
        print(f"NaN loss at step {step}")
        for name, param in model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    print(f"  NaN gradient in {name}")
                if torch.isinf(param.grad).any():
                    print(f"  Inf gradient in {name}")
        return True
    return False
```

#### Data leakage

Il tuo modello ottiene il 99% di accuratezza sul test set. Sembra fantastico. È un bug.

```python
def check_data_leakage(train_set, test_set, id_column="id"):
    train_ids = set(train_set[id_column].tolist())
    test_ids = set(test_set[id_column].tolist())
    overlap = train_ids & test_ids
    if overlap:
        print(f"DATA LEAKAGE: {len(overlap)} samples in both train and test")
        return True
    return False
```

Controlla anche il leakage temporale: usare dati futuri per predire il passato. Ordina per timestamp prima di suddividere i dati.

#### Dispositivo sbagliato

Tensor su dispositivi diversi (CPU e GPU) causano errori a runtime. Ma a volte un tensor resta in silenzio sulla CPU mentre tutto il resto sta sulla GPU, e l'addestramento diventa semplicemente lento.

```python
def check_devices(model, *tensors):
    model_device = next(model.parameters()).device
    print(f"Model device: {model_device}")
    for i, t in enumerate(tensors):
        if t.device != model_device:
            print(f"  WARNING: tensor {i} on {t.device}, model on {model_device}")
```

### Parte 8: le basi di TensorBoard

TensorBoard ti mostra cosa succede dentro l'addestramento nel corso del tempo.

```bash
pip install tensorboard
```

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("runs/experiment_1")

for step in range(num_steps):
    loss = train_step(model, batch)

    writer.add_scalar("loss/train", loss.item(), step)
    writer.add_scalar("lr", optimizer.param_groups[0]["lr"], step)

    if step % 100 == 0:
        for name, param in model.named_parameters():
            writer.add_histogram(f"weights/{name}", param, step)
            if param.grad is not None:
                writer.add_histogram(f"grads/{name}", param.grad, step)

writer.close()
```

Avvialo:

```bash
tensorboard --logdir=runs
```

Cosa osservare:

- **La loss non scende**: learning rate troppo basso, oppure un problema nell'architettura del modello
- **La loss oscilla in modo violento**: learning rate troppo alto
- **La loss diventa NaN**: instabilità numerica (vedi la sezione sulla loss NaN qui sopra)
- **La loss di train scende, quella di validazione sale**: overfitting
- **Gli istogrammi dei pesi collassano verso zero**: vanishing gradient (gradienti che svaniscono)
- **Gli istogrammi dei gradienti esplodono**: serve il gradient clipping

### Parte 9: il debugger di VS Code

Per il debug interattivo, configura VS Code con un `launch.json`:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Debug Training",
            "type": "debugpy",
            "request": "launch",
            "program": "${file}",
            "console": "integratedTerminal",
            "justMyCode": false
        }
    ]
}
```

Imposta i breakpoint cliccando sul margine a sinistra. Usa il pannello Variables per ispezionare le proprietà dei tensor. La Debug Console ti permette di eseguire espressioni Python arbitrarie a metà esecuzione.

È utile per seguire passo passo le pipeline di preprocessing dei dati, quando vuoi vedere ogni trasformazione.

## Usalo

Ecco il flusso di debug che intercetta la maggior parte dei bug nell'AI:

1. **Prima dell'addestramento**: esegui `check_shapes` con un batch di esempio. Verifica che le dimensioni di input e output corrispondano a quelle attese.
2. **Primi 10 step**: usa `debug_print` su loss, output e gradienti. Conferma che non ci siano NaN e che i valori siano in intervalli ragionevoli.
3. **Durante l'addestramento**: registra nei log la loss, il learning rate e le norme dei gradienti. Usa TensorBoard per la visualizzazione.
4. **Quando qualcosa si rompe**: inserisci `breakpoint()` nel punto del fallimento. Ispeziona i tensor in modo interattivo.
5. **Per le prestazioni**: misura il tempo del caricamento dei dati rispetto al forward pass e al backward pass. Profila la memoria se sei vicino all'OOM.

## Mettilo in produzione

Esegui lo script con il toolkit di debug:

```bash
python phases/00-setup-and-tooling/12-debugging-and-profiling/code/debug_tools.py
```

Vedi `outputs/prompt-debug-ai-code.md` per un prompt che aiuta a diagnosticare i bug specifici dell'AI.

## Esercizi

1. Esegui `debug_tools.py` e leggi l'output di ogni sezione. Modifica il modello fittizio per introdurre un NaN (suggerimento: dividi per zero nel forward pass) e osserva il rilevatore che lo intercetta.
2. Profila un ciclo di addestramento con `cProfile` e individua la funzione più lenta.
3. Usa `tracemalloc` per scoprire quale riga della tua pipeline di caricamento dei dati alloca più memoria.
4. Configura TensorBoard per un semplice addestramento e stabilisci se il modello è in overfitting.
5. Usa `breakpoint()` dentro un ciclo di addestramento. Esercitati a ispezionare shape dei tensor, dispositivi e valori dei gradienti dal prompt del debugger.

### Suggerimenti

**Esercizio 1.** Esegui `python3 phases/00-setup-and-tooling/12-debugging-and-profiling/code/debug_tools.py` e leggi l'output di ogni funzione dimostrativa. Poi modifica il modello in `demo_nan_detection` in modo che il suo output divida per zero, ed esegui di nuovo: `detect_nan` deve stampare un avviso di NaN con il numero dello step.

**Esercizio 2.** Esegui il ciclo con `python -m cProfile -s cumtime your_script.py`, oppure racchiudilo in `cProfile.Profile()`. Leggi le prime righe della colonna `cumtime`: la funzione del tuo codice con il tempo più alto è la più lenta.

**Esercizio 3.** Chiama `tracemalloc.start()` prima del codice di caricamento dei dati e `tracemalloc.take_snapshot()` dopo, come in `demo_memory_tracking`. Stampa `snapshot.statistics("lineno")[:5]`: la prima riga mostra il file e il numero di riga con l'allocazione più grande.

**Esercizio 4.** Registra la loss di addestramento e la loss di validazione su un `SummaryWriter` a ogni epoch, poi esegui `tensorboard --logdir=runs`. Se la loss di addestramento continua a scendere mentre quella di validazione sale, il modello è in overfitting.

**Esercizio 5.** Metti `breakpoint()` dentro il ciclo dopo `loss.backward()` ed esegui lo script. Al prompt `(Pdb)`, stampa `x.shape`, `x.device` e `next(model.parameters()).grad`, poi digita `c` per continuare allo step successivo.
