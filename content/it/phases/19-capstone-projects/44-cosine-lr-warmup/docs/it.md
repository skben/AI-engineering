# Learning rate coseno con warmup lineare

> Lo schedule del learning rate è la seconda decisione più importante dopo la funzione di loss. AdamW con decadimento coseno e warmup lineare è il default moderno per l'addestramento di modelli linguistici perché permette al modello di vedere una dimensione di passo effettiva piccola durante le fragili prime mille iterazioni, sale fino a un picco configurato e decade dolcemente verso zero. Questa lezione costruisce quello schedule, disegna la curva sui passi di addestramento, registra le norme del gradiente accanto allo schedule e dimostra che lo schedule rispetta i confini di warmup, picco e decadimento.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 30-37
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare un ottimizzatore AdamW collegato a uno schedule del learning rate coseno con warmup lineare.
- Calcolare il valore esatto dello schedule a qualsiasi passo senza deriva in virgola mobile tra le esecuzioni.
- Registrare la norma L2 del gradiente accanto al learning rate, in modo che la salute dell'addestramento sia osservabile.
- Rappresentare lo schedule come un grafico testuale leggibile a occhio e come CSV consumabile da qualsiasi strumento.

## Il problema

Le prime mille iterazioni di addestramento sono le più rumorose. I pesi del modello sono ancora vicini all'inizializzazione. La stima del secondo momento dell'ottimizzatore non si è ancora stabilizzata. La norma del gradiente è grande e rumorosa. Se il learning rate è al picco durante queste iterazioni, il modello diverge del tutto oppure si ferma su un plateau di loss da cui non esce più. I due rimedi noti sono il gradient clipping, argomento della lezione 45 della Phase 19, e uno schedule del learning rate che parte piccolo e sale.

Lo schedule coseno con warmup ha tre regioni. Dal passo zero al passo `warmup_steps` il learning rate cresce linearmente da zero al picco configurato `lr_max`. Dal passo `warmup_steps` al passo `total_steps` il learning rate segue la metà superiore di una curva coseno, decadendo da `lr_max` a `lr_min`. Dopo `total_steps` il learning rate resta fissato a `lr_min`, così un trainer configurato male che va oltre non esce silenziosamente dallo schedule.

Il problema di costruzione è che è facile sbagliare di uno gli schedule. L'errore off-by-one compare sei ore dopo l'inizio dell'addestramento come un learning rate più alto o più basso dell'1 percento proprio quando il modello inizia a fare overfitting, cosa invisibile a meno che lo schedule non sia testato esaustivamente ai confini.

## Il concetto

```mermaid
flowchart TD
  Step[Training step] --> Branch{step state}
  Branch -- step <= warmup --> Linear[Linear ramp from 0 to lr_max]
  Branch -- warmup < step <= total --> Cosine[Cosine decay from lr_max to lr_min]
  Branch -- step > total --> Floor[Pin at lr_min]
  Linear --> Apply[AdamW.step]
  Cosine --> Apply
  Floor --> Apply
  Apply --> GradNorm[Compute gradient L2 norm]
  GradNorm --> Log[Step log row]
  Log --> Plot[Text plot + CSV]
```

### Formula del warmup

Per `step` in `[0, warmup_steps]` con `warmup_steps > 0`, il learning rate è `lr_max * step / warmup_steps`. Il caso degenere `warmup_steps = 0` è trattato come "nessun warmup": lo schedule parte direttamente da `lr_max` al passo zero ed entra subito nel decadimento coseno. Alcuni harness di test passano `warmup_steps = 0` per verificare che lo schedule produca comunque una curva utilizzabile.

### Formula del coseno

Per `step` in `(warmup_steps, total_steps]` il learning rate è `lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * progress))` dove `progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)`. A `step = warmup_steps` il coseno vale `cos(0) = 1`, che dà `lr_max`, coincidendo esattamente con l'estremo del warmup. A `step = total_steps` il coseno vale `cos(pi) = -1`, che dà `lr_min`, coincidendo esattamente con l'estremo del decadimento.

La continuità a entrambi gli estremi non è un caso. È il motivo per cui lo schedule è implementato come un'unica funzione di `step`, non come tre funzioni diverse incollate. Uno schedule incollato perde un confine la prima volta che si cambia `lr_max`.

### Pavimento dopo i passi totali

Per `step > total_steps` il learning rate resta a `lr_min`. Il contratto è esplicito: lo schedule non genera errori e non estrapola; si fissa al pavimento e lascia che il trainer registri un avviso. I trainer che devono prolungare l'addestramento cambiano il `total_steps` dello schedule, non il ciclo.

### Registrare la norma del gradiente accanto al rate

Lo schedule è metà della salute dell'addestramento. La norma del gradiente è l'altra metà. Il ciclo di addestramento registra entrambi a ogni passo. Un addestramento divergente mostra il picco della norma del gradiente prima della loss; un warmup ben calibrato mantiene la norma che sale linearmente con il rate; un picco troppo aggressivo si vede come una norma che resta alta dopo il warmup. Il dataset su disco è `step, lr, grad_l2_norm, loss`. Il CSV è l'unico record durevole.

```figure
cap-cosine-warmup
```

## Costruiscilo

`code/main.py` implementa:

- `CosineWithWarmup` - una funzione senza stato `lr(step) -> float` sullo schedule configurato.
- `TrainState` - avvolge un modello, un ottimizzatore `AdamW` e lo schedule in un'unica funzione di passo.
- `TrainState.step` - esegue un forward pass, un backward pass, registra la norma L2 del gradiente e applica `lr(step)` all'ottimizzatore.
- `plot_schedule_ascii` - rappresenta lo schedule come un grafico testuale leggibile a occhio.
- `write_schedule_csv` - emette una riga per passo con il learning rate.

Una demo in fondo al file costruisce un piccolo modello `nn.Linear`, addestra per 20 passi su un batch di input fisso e stampa learning rate, norma del gradiente e loss per passo. Lo schedule viene anche rappresentato come grafico testuale per un controllo visivo di coerenza.

Eseguilo:

```bash
python3 code/main.py
```

Lo script esce con zero e stampa un log di addestramento per passo più il grafico dello schedule.

## Pattern di produzione

Quattro pattern elevano lo schedule a artefatto di produzione.

**Lo schedule vive in una configurazione, non nel codice.** Il trainer legge `warmup_steps`, `total_steps`, `lr_max`, `lr_min` da una configurazione YAML o JSON committata in git. Lo schedule è riproducibile perché la configurazione è indirizzata per contenuto; è verificabile perché la configurazione fa parte del diff della PR.

**Il contatore dei passi è monotono e disaccoppiato dalle epoch.** Alcuni framework confondono passo ed epoch quando il dataset è suddiviso in shard o il dataloader riparte. Lo schedule legge `global_step` dal checkpoint del trainer, non da un contatore locale. Un'esecuzione ripresa continua alla giusta posizione dello schedule perché il contatore dei passi è l'asse durevole.

**Il grafico dello schedule nella directory dell'esecuzione.** Ogni esecuzione di addestramento scrive `outputs/lr_schedule.png` (o, in questa lezione, un grafico testuale) nella propria directory. Chi scorre la directory può controllare lo schedule senza rieseguire nulla. Questo intercetta già al momento della PR la classe di bug dello schedule configurato male.

**Lo schema delle righe di log è fisso.** `step, lr, grad_l2_norm, loss` in quest'ordine. Un notebook o una dashboard a valle legge lo schema; rinominare una colonna senza incrementare una versione invalida ogni dashboard esistente.

## Usalo

Pattern di produzione:

- **Fai lo sweep del picco prima di qualsiasi altra cosa.** `lr_max` è la manopola più sensibile. Fai lo sweep prima su un modello piccolo; il `lr_max` ottimale scala debolmente con la dimensione del modello, quindi lo sweep sul modello piccolo è un forte prior.
- **Il warmup è una frazione dei passi totali, non un conteggio assoluto.** Un'esecuzione da 200 milioni di passi con 2,000 passi di warmup parte quasi subito dal picco; un'esecuzione da 20,000 passi con lo stesso numero fa warmup per il 10 percento. Configura il warmup come frazione (tipico: 1-3 percento) così lo schedule scala con la durata dell'addestramento.
- **`lr_min` è diverso da zero di proposito.** Un pavimento pari al 10 percento di `lr_max` mantiene l'ottimizzatore in apprendimento durante la lunga coda. Uno schedule con `lr_min = 0` produce una curva di addestramento bellissima nel grafico e un modello che in realtà non ha finito di addestrarsi.

## Mettilo in produzione

`outputs/skill-cosine-warmup.md` descriverebbe, in un progetto reale, quale configurazione trasporta lo schedule, da quale passo del trainer si legge il contatore globale e quale sweep di `lr_max` ha prodotto il valore messo in produzione. Questa lezione fornisce il motore.

## Esercizi

1. Aggiungi una variante a radice quadrata inversa dello schedule e confrontala su un addestramento giocattolo da 200 passi. Quale curva produce la loss finale più bassa?
2. Aggiungi un flag `--restart` che aggiunge un secondo warmup a `total_steps / 2`. Difendi se i restart a caldo migliorano o peggiorano l'esito sull'esecuzione giocattolo.
3. Aggiungi un test unitario che verifichi la continuità dello schedule: con `warmup_steps > 0`, per ogni passo in `[0, total_steps]` la differenza `|lr(step+1) - lr(step)|` è limitata dal maggiore tra la pendenza del warmup `lr_max / warmup_steps` e la pendenza massima del coseno `pi * (lr_max - lr_min) / (2 * (total_steps - warmup_steps))`. Un breve segmento coseno può essere più ripido della rampa di warmup, quindi la sola pendenza del warmup non è un limite sicuro.
4. Collega lo schedule a un `torch.optim.lr_scheduler.LambdaLR` in modo che si componga con il codice del framework. La lezione usa una semplice funzione di passo; cosa cambia il wrapper?
5. Aggiungi un flag `--plot-png` che scrive un vero grafico tramite `matplotlib`. Difendi se il grafico testuale della lezione o il PNG sia il default migliore per le esecuzioni CI.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Warmup | "Partenza lenta" | Rampa lineare da zero a `lr_max` durante le prime `warmup_steps` iterazioni |
| Cosine decay | "Calo dolce" | Curva coseno della metà superiore da `lr_max` a `lr_min` sui passi rimanenti |
| Floor | "Dopo l'addestramento" | Il valore fisso `lr_min` a cui lo schedule si ferma oltre `total_steps` |
| Gradient norm | "L2 dei gradienti" | La norma euclidea del vettore gradiente concatenato, registrata a ogni passo |
| Global step | "Asse dello schedule" | Un contatore di passi monotono che sopravvive ai riavvii e guida lo schedule |

## Letture consigliate

- [Loshchilov and Hutter, SGDR: Stochastic Gradient Descent with Warm Restarts (arXiv 1608.03983)](https://arxiv.org/abs/1608.03983) - il paper di riferimento dello schedule coseno
- [Loshchilov and Hutter, Decoupled Weight Decay Regularization (arXiv 1711.05101)](https://arxiv.org/abs/1711.05101) - il paper di riferimento di AdamW
- [PyTorch torch.optim.lr_scheduler](https://docs.pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate) - come le funzioni di passo si compongono con gli scheduler del framework
- Phase 19 · 42 - il downloader il cui corpus questo schedule consuma
- Phase 19 · 43 - il dataloader con cui lo schedule co-evolve
- Phase 19 · 45 - gradient clipping e AMP, il livello successivo nel ciclo
