# Salvataggio e ripresa dei checkpoint

> Le interruzioni dell'addestramento uccidono le esecuzioni; i checkpoint permettono di proseguirle. Salva modello, ottimizzatore, scheduler, storico della loss, contatore dei passi e stato dell'RNG, in modo atomico, così un kill in qualsiasi momento lascia su disco un file valido.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 42 to 45
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Catturare l'intero stato di addestramento in un unico payload che può essere ricaricato in un processo nuovo.
- Implementare il salvataggio atomico con scrittura su file temporaneo seguita da rename, così un crash non lascia mai un file scritto a metà.
- Ripristinare lo stato dell'RNG per Python, NumPy e PyTorch, in modo che la loss dopo la ripresa coincida con la baseline ininterrotta.
- Costruire un layout di checkpoint suddiviso in shard per modelli che non stanno più in un singolo file, con shard verificati tramite hash e un indice JSON.

## Il problema

Hai programmato un job di addestramento da 18 ore. Lo scheduler limita ogni allocazione a 4 ore, quindi l'esecuzione è già una catena di job ripresi. Poi il cluster si riavvia all'ora 11 perché qualcuno al di sopra del tuo livello ha approvato un aggiornamento del kernel. Senza checkpoint ricominci da capo. Senza ripresa perdi anche lo stato dell'ottimizzatore, che ha richiesto le prime 11 ore per essere appreso: anche se i pesi del modello sopravvivessero, i momenti di AdamW sono spariti e il passo successivo sbanda in una direzione che la traiettoria di addestramento aveva già superato.

L'artefatto giusto è un singolo file che contiene tutto il necessario per continuare: parametri del modello, stato dell'ottimizzatore, stato dello scheduler, storico della loss per i grafici, i contatori di passo, epoch e batch-nell'epoch correnti e lo stato dell'RNG per ogni fonte di casualità. Senza lo stato dell'RNG la curva di loss ripresa è una curva diversa. Stesso modello, stessi dati, shuffle diverso, maschera di dropout diversa, numero diverso sulla dashboard.

Il salvataggio atomico è l'altra metà del contratto. Scrivere direttamente nel nome di file finale significa che un crash a metà scrittura lascia un file corrotto; la ripresa legge spazzatura. Scrivere in un file temporaneo nella stessa directory e poi rinominare significa che un crash a metà scrittura lascia intatto il precedente file valido. Il rename è atomico sui file system POSIX.

## Il concetto

```mermaid
flowchart TD
  ckpt[checkpoint payload] --> m[model state_dict]
  ckpt --> o[optimizer state_dict]
  ckpt --> s[scheduler state_dict]
  ckpt --> tr[train state: step, epoch, batch_in_epoch, losses]
  ckpt --> rng[rng state: python, numpy, torch_cpu, torch_cuda]
  ckpt --> meta[wall_saved_at, schema]
  ckpt --> write[atomic write: tmp file then os.replace]
```

### I cinque contenitori di stato

| Contenitore | Perché conta |
|--------|----------------|
| Modello | Pesi e buffer; ciò che il modello è. |
| Ottimizzatore | Momento e momenti adattivi; senza di essi il passo successivo è un problema di ottimizzazione diverso. |
| Scheduler | Dove si trova il learning rate sulla sua curva; gli schedule coseno in particolare ci tengono. |
| Contatori di addestramento | Passo, epoch, batch-nell'epoch, più lo storico della loss che disegna la dashboard. |
| Stato dell'RNG | Determinismo per dropout, shuffling dei dati e qualsiasi campionamento dentro il modello. |

### Salvataggio atomico

```mermaid
flowchart LR
  payload[payload] --> tmpf[write to .ckpt.pt.XXXX.tmp]
  tmpf --> rename[os.replace to ckpt.pt]
  rename --> done[ckpt.pt is valid]
  crash1[crash before rename] --> orig[ckpt.pt unchanged]
  crash2[crash after rename] --> done
```

Due regole. Primo, il file temporaneo sta nella stessa directory del target, così il rename resta dentro lo stesso file system; i rename tra device diversi non sono atomici. Secondo, il nome temporaneo è unico per tentativo, così due writer non si pestano i piedi.

### Checkpoint suddivisi in shard

Quando il modello diventa grande, il payload in un singolo file diventa troppo grande da caricare in fretta, troppo grande da ispezionare e troppo scomodo quando una condivisione di rete ha un singhiozzo a metà lettura. La soluzione è suddividere lo stato dei parametri in shard e scrivere un piccolo indice che li lega.

```mermaid
flowchart LR
  state[state_dict] --> split[split keys round robin into N shards]
  split --> s0[model.shard-000.pt]
  split --> s1[model.shard-001.pt]
  split --> sN[model.shard-NNN.pt]
  s0 --> idx[index.json]
  s1 --> idx
  sN --> idx
  meta[meta.pt: optimizer + scheduler + train_state + rng] --> idx
```

L'indice registra il numero di shard, lo sha256 di ciascuno shard e lo sha256 del file meta. Il loader fallisce rumorosamente quando un hash non coincide. Gli shard possono finire su dischi fisici diversi; il meta è piccolo e si legge per primo.

### La ripresa continua a metà epoch

Una ripresa che riparte dall'inizio dell'epoch successiva spreca da minuti a un giorno. La soluzione è `(epoch, batch_in_epoch)` più lo stato dell'RNG. Dopo il caricamento, il ciclo di addestramento manda avanti il generatore di numeri casuali oltre i batch già consumati nell'epoch corrente e prosegue da `batch_in_epoch`. Il codice della lezione fa esattamente questo; l'asserzione è che la traiettoria della loss dopo la ripresa coincida con la baseline ininterrotta entro 1e-4.

```figure
cc-atomic-checkpoint
```

## Costruiscilo

`code/main.py` fornisce quattro primitive e un driver per la demo.

### Passo 1: catturare e ripristinare lo stato dell'RNG

`capture_rng_state` restituisce un dizionario con `random.getstate` di Python, `np.random.get_state` di NumPy e i byte dell'RNG di PyTorch su CPU e CUDA. Ogni parte è memorizzata come semplici numeri, tuple e liste Python (l'array di chiavi di NumPy passa per `tolist()`), così il loader del Passo 3 può rileggerlo senza fare unpickling di oggetti arbitrari. `restore_rng_state` fa l'inverso. Il tensore CPU è un buffer di byte uint8 che l'RNG di PyTorch sa consumare.

### Passo 2: salvataggio atomico

`atomic_save` scrive il payload in un file temporaneo nella directory di destinazione, poi `os.replace` lo scambia nel nome finale. `atomic_write_json` fa lo stesso per l'indice degli shard.

### Passo 3: andata e ritorno del checkpoint completo

`save_checkpoint` impacchetta modello, ottimizzatore, scheduler, stato di addestramento e RNG in un unico dizionario. `load_checkpoint` fa l'inverso e restituisce un `TrainState`. Il campo schema è l'aggancio per gli aggiornamenti: i futuri cambi di formato incrementano la stringa di versione e il loader smista di conseguenza.

`load_checkpoint` chiama `torch.load(..., weights_only=True)`. Un file `.pt` è un pickle, e fare unpickling di un file non fidato con `weights_only=False` esegue qualunque codice il file indichi. Il loader weights-only accetta tensori e contenitori primitivi e rifiuta tutto il resto, motivo per cui il Passo 1 tiene lo stato dell'RNG in semplici liste. I controlli di integrità sollevano `ValueError` invece di usare `assert`, perché `python -O` elimina gli assert. Usa torch 2.6 o successivo: prima di quella release `weights_only=True` aveva un bypass noto (CVE-2025-32434), quindi la garanzia su cui si basa questa lezione vale solo dalla 2.6 in poi.

### Passo 4: variante a shard

`save_sharded_checkpoint` distribuisce a rotazione (round-robin) le chiavi dei parametri su N shard, scrive ogni shard con il proprio salvataggio atomico, scrive un file meta con ottimizzatore, scheduler e stato di addestramento, e scrive l'indice JSON con gli sha256 degli shard. `load_sharded_checkpoint` verifica ogni shard prima di unirli e rifiuta qualsiasi percorso di shard che si risolva fuori dalla directory del checkpoint.

### Passo 5: demo di ripresa

`run_resume_demo` addestra un piccolo modello per `total_steps`, salva un checkpoint a `interrupt_at`, poi continua. Un secondo processo ripristina il checkpoint ed esegue i passi rimanenti. La funzione restituisce la differenza massima assoluta tra le due traiettorie di loss dopo il punto di interruzione. Con l'RNG ripristinato, la differenza è zero o rumore in virgola mobile.

Eseguilo:

```bash
python3 code/main.py
```

Le demo a file singolo e a shard asseriscono entrambe una differenza massima sotto 1e-4. Il riepilogo finisce in `outputs/resume-demo.json`.

## Usalo

Gli stack di addestramento in produzione includono il checkpointing come parte del trainer. La forma è la stessa: modello + ottimizzatore + scheduler + contatori + RNG, scritti in modo atomico, nominati per passo così l'ultimo è facile da trovare. I layout a shard abilitano il caricamento di modelli grandi con letture parallele; è index.json a farlo funzionare.

Quattro pattern da far rispettare:

- **Carica con `weights_only=True`.** Un checkpoint preso da un'unità condivisa o da un download è input non fidato. Il loader weights-only impedisce a un file malevolo di eseguire codice sulla macchina che riprende.
- **Lo schema è una stringa nel payload.** Le migrazioni si ramificano su di essa. Senza, non puoi far evolvere il formato senza rompere le vecchie esecuzioni.
- **Sha256 di ogni shard.** Un download troncato in silenzio è il peggior tipo di bug; il loader fallisce subito o fallisce tardi.
- **Mantieni onesta la cadenza dei checkpoint.** Salva ogni N passi e ogni minuto di tempo reale, qualunque sia più breve. Altrimenti il passo lungo che manda in crash spreca un'intera finestra di lavoro.

## Mettilo in produzione

`outputs/skill-checkpoint-save-resume.md` è la ricetta per qualsiasi nuovo script di addestramento: forma del payload, scrittura atomica, cattura dell'RNG, indice a shard. Porta la skill in un repository, collega `save_checkpoint` al punto di salvataggio periodico, collega `load_checkpoint` all'avvio, e l'esecuzione sopravvive ai kill.

## Esercizi

1. Sostituisci lo sharding round-robin con lo sharding per gruppo di parametri (layer che terminano in `.weight` contro `.bias`). Quando è preferibile ciascun layout?
2. Estendi il ciclo di salvataggio per conservare gli ultimi K checkpoint ed eliminare i più vecchi. Qual è il K giusto quando il disco è piccolo?
3. Aggiungi un flag `--ckpt-every-seconds` che attiva un salvataggio a intervalli di tempo reale, non solo in base al numero di passi.
4. Aggiungi un percorso di verifica dei checksum che gira all'avvio, scansiona ogni checkpoint nella directory e riporta quali sono corrotti.
5. Implementa una funzione `migrate_v1_to_v2` che aggiunge un nuovo campo al payload e incrementa la stringa di schema. Fai in modo che il caricamento tolleri entrambe le versioni.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Atomic save | "Scrivi e prega" | Scrivi su un file temporaneo nella stessa directory, poi os.replace nel nome di destinazione |
| State dict | "I pesi" | Parametri e buffer del modello, indicizzati per nome di parametro |
| Sharded checkpoint | "File di modello grande" | Più file, uno per shard, più un file meta e un indice JSON con gli sha256 |
| RNG state | "Il seed casuale" | Stato catturato per python random, numpy, torch CPU, torch CUDA; non solo il seed |
| Mid-epoch resume | "Riavvio" | Manda avanti l'RNG e continua dal batch successivo nella stessa epoch |

## Letture consigliate

- La semantica di `rename` in POSIX per l'affermazione di atomicità su cui si basa `os.replace`.
- La documentazione di PyTorch su `torch.save` e `torch.load`, inclusi `map_location` per i ripristini tra device e `weights_only` per caricare file non fidati.
- La lezione 46 della Phase 19 copre il gradient accumulation che il payload del checkpoint di questa lezione attraversa.
- La lezione 48 della Phase 19 copre i wrapper distribuiti il cui formato di state dict questo schema accoglie.
- La documentazione di `fsync` del kernel Linux per la garanzia di durabilità dietro il rename atomico.
