# Gradient Accumulation

> Addestra con un batch effettivo che non potresti permetterti, un micro-batch alla volta. Scala la loss, trattieni il passo dell'ottimizzatore e lascia che i gradienti si accumulino.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 42 to 45
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Ricavare l'identità del batch effettivo: `effective_batch = micro_batch * accum_steps * world_size`, che su un singolo device, come in questa lezione, diventa `micro_batch * accum_steps`.
- Implementare lo scaling della loss per micro-batch in modo che il gradiente accumulato coincida con un singolo backward sull'intero batch.
- Saltare la sincronizzazione dell'ottimizzatore fino all'ultimo micro-batch (sync-on-last-step).
- Leggere una curva di throughput rispetto al batch effettivo e spiegare il rendimento decrescente.

## Il problema

Vuoi addestrare con un batch effettivo di 512 perché la curva di loss è più liscia e il passo dell'ottimizzatore ha più senso a quella scala. L'acceleratore sulla scrivania contiene 32 esempi prima di esaurire la memoria. Raddoppiare il batch non è un'opzione. Dimezzare il modello non è un'opzione. Il trucco a cui il settore è arrivato nel 2017 e che non ha mai smesso di usare è eseguire 16 backward pass, lasciare che i gradienti si accumulino dentro i buffer dei parametri e fare il passo dell'ottimizzatore solo quando il conteggio raggiunge il target.

Il rischio è che la loss non sia più lo stesso numero che sarebbe con il batch più grande. La cross-entropy di 16 mini-batch sommata ingenuamente è 16 volte la loss di un batch intero. Senza scaling, la direzione del gradiente è corretta ma la magnitudine è sbagliata, e il passo dell'ottimizzatore è 16 volte troppo grande. La correzione è una divisione. È anche facile dimenticarla.

## Il concetto

```mermaid
flowchart LR
  start[start] --> zero[zero grads]
  zero --> mb1[micro batch 1: forward + scaled backward]
  mb1 --> mb2[micro batch 2: forward + scaled backward]
  mb2 --> dots[...]
  dots --> mbN[micro batch N: forward + scaled backward + sync]
  mbN --> step[optimizer step]
  step --> next[next effective step]
```

Il contratto è breve:

- La loss di ogni micro-batch viene divisa per `accum_steps` prima di `backward()`. PyTorch somma per default i gradienti in `param.grad`; la divisione riporta la somma corrente alla scala giusta.
- Il passo dell'ottimizzatore scatta una volta per batch effettivo, dopo il backward dell'ultimo micro-batch. Fare il passo a metà accumulo sbilancia ogni parametro da cui dipende il resto dell'esecuzione.
- Lo stato dell'ottimizzatore (buffer di momento, momenti di Adam) avanza una volta per passo effettivo, non una volta per micro-batch. Altrimenti le medie mobili esponenziali vedrebbero la frequenza sbagliata e brucerebbero lo schedule.
- Su un singolo device questa è contabilità. Su un cluster multi-rank lo stesso pattern avvolge i micro-batch non finali in un contesto `no_sync` che salta l'all-reduce dei gradienti; l'ultimo micro-batch riduce l'intero gradiente accumulato in un solo passaggio invece di pagare il costo di rete N volte.

### La prova di equivalenza nel codice

```python
loss = criterion(model(x_full), y_full)
loss.backward()
opt.step()
```

è equivalente a

```python
for x, y in chunks(x_full, y_full, n):
    scaled = criterion(model(x), y) / n
    scaled.backward()
opt.step()
```

a meno dell'ordine di somma in virgola mobile. Il buffer del gradiente accumulato alla fine del ciclo è lo stesso tensore che produrrebbe un singolo backward sull'intero batch. Il codice della lezione lo verifica con una differenza massima assoluta sotto 1e-4 in `equivalence_check`.

### Dove va il costo

Ogni micro-batch costa un forward e un backward. Con l'accumulo scambi memoria con tempo. La curva di throughput in `outputs/accum-curve.json` mostra cosa succede al crescere del batch effettivo con micro-batch fisso:

```mermaid
flowchart TD
  micro[fixed micro batch] --> small[small accum: low loss noise budget, high stepper churn]
  micro --> large[large accum: smooth loss, optimizer step rare]
  small --> sps1[samples per second saturates at hardware limit]
  large --> sps2[samples per second still hits hardware limit]
  sps1 --> note[total samples per optimizer step scales linearly with accum]
  sps2 --> note
```

Non esistono pasti gratis. Raddoppiare `accum_steps` raddoppia il tempo reale per passo dell'ottimizzatore. Quello che cambia è la varianza della stima del gradiente: a parità di budget di tempo hai fatto meno passi dell'ottimizzatore, ma ognuno è stato mediato su più campioni. La letteratura tratta il batch grande e il batch piccolo come problemi di ottimizzazione diversi; la lezione qui è meccanica, non statistica.

```figure
cc-grad-accumulation
```

## Costruiscilo

`code/main.py` è l'artefatto eseguibile. Fa tre cose.

### Passo 1: controllo di equivalenza

`equivalence_check()` costruisce due copie della stessa rete con lo stesso seed. Una vede un batch da 16 campioni in un solo forward pass. L'altra vede quattro blocchi da 4 campioni con la loss divisa per quattro. La funzione confronta i buffer dei gradienti prima del passo dell'ottimizzatore e i parametri dopo. L'asserzione è `max_abs_diff < 1e-4`.

### Passo 2: pattern sync-on-last-step

`train_one_optimizer_step` percorre i micro-batch. Per ogni micro-batch tranne l'ultimo entra in `no_sync_context(model)`. Su un singolo processo il contesto è un no-op; su DDP è qui che l'all-reduce dei gradienti viene saltato. La contabilità è la stessa in ogni caso. Un `sync_counter` registra quante volte siamo usciti dall'ambito no_sync; per N micro-batch il conteggio è uno per passo effettivo, non N.

### Passo 3: la curva di throughput

`sweep_effective_batches` esegue lo stesso modello con un micro-batch fisso e un elenco di passi di accumulo. Per ogni impostazione registra:

- `samples_per_sec`: campioni totali visti divisi per il tempo reale
- `median_step_ms`: 50° percentile per passo effettivo
- `sync_calls`: punti collettivi esercitati
- `avg_loss`: media sui passi dell'ottimizzatore dello sweep

L'output finisce in `outputs/accum-curve.json` ed è riutilizzabile da un notebook.

Eseguilo:

```bash
python3 code/main.py
```

Lo script stampa la differenza di equivalenza, poi la tabella dello sweep, poi il percorso del JSON. Codice di uscita zero.

## Usalo

Nell'addestramento in produzione, il gradient accumulation vive dietro una sola manopola. Il pattern di PyTorch è `accumulation_steps = effective_batch // (micro_batch * world_size)`. I framework che qui non ti è permesso usare avvolgono lo stesso ciclo, ma i passi sono gli stessi: scala la loss, salta la sincronizzazione sui micro non finali, accumula, fai il passo una volta.

Tre pattern in natura:

- La dimensione del micro-batch viene scelta per saturare la memoria del device. Qualsiasi valore più piccolo spreca cicli dell'acceleratore. Qualsiasi valore più grande manda in crash.
- Il batch effettivo viene scelto in base a uno schedule del learning rate. I batch effettivi grandi richiedono learning rate scalati e warmup; è la regola di scaling lineare di cui si parla dal 2017.
- Il conteggio di accumulo è il ponte tra i due e l'unica manopola che sei libero di regolare a runtime senza riscrivere il data loader.

## Mettilo in produzione

`outputs/skill-gradient-accumulation.md` cattura la ricetta in modo che un collega possa portarla in un nuovo repository: scala la loss per `accum_steps`, salta la sincronizzazione dell'ottimizzatore sui micro non finali, fai il passo dell'ottimizzatore una volta per batch effettivo, registra il throughput rispetto al batch effettivo come JSON così il compromesso è visibile.

## Esercizi

1. Riesegui lo sweep con `--num-steps 100` e disegna i campioni al secondo rispetto al batch effettivo. Dove si appiattisce la curva?
2. Aggiungi una variante con scaling sbagliato (nessuna divisione) e mostra la differenza dei parametri al passo 1 rispetto al riferimento.
3. Sostituisci SGD con AdamW e conferma che lo stato dell'ottimizzatore avanza una volta per passo effettivo, non una volta per micro-batch.
4. Introduci un vero wrapper `DistributedDataParallel` e instrada `no_sync_context` verso il suo metodo. Conferma che sync_calls cala di N-1 per batch effettivo.
5. Modifica il controllo di equivalenza per confrontare due diverse suddivisioni in micro (2 per 8 contro 4 per 4) e spiega ogni tolleranza che devi allentare.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Micro batch | Il batch che passi in forward | La porzione che sta in memoria in un singolo forward pass |
| Accum steps | Backward pass per passo | Numero di backward sommati prima di un passo dell'ottimizzatore |
| Effective batch | Il batch | Micro batch per accum steps per world size del data parallel |
| Loss scaling | Dividi per N | Divisione per micro-batch affinché i gradienti sommati coincidano con quelli del batch intero |
| Sync on last | Salta il resto | Esegui il collettivo dei gradienti solo sull'ultimo backward della finestra |

## Letture consigliate

- La documentazione PyTorch su `DistributedDataParallel.no_sync` per la versione di produzione del trucco sync-on-last-step.
- Goyal et al., 2017, sullo scaling lineare per l'addestramento con batch grande, il motivo canonico per cui interessarsi al batch effettivo.
- L'issue tracker di PyTorch sulle interazioni tra gradient accumulation e unscaling in mixed precision.
- Le lezioni da 42 a 45 della Phase 19 coprono modello, data loader, ottimizzatore e impalcatura del trainer che questa lezione presuppone.
- La lezione 47 della Phase 19 copre checkpoint e ripresa, così un'esecuzione lunga con accumulo sopravvive a un limite di tempo reale.
