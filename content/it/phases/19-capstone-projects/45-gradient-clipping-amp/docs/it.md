# Gradient clipping e mixed precision

> L'ottimizzatore e lo schedule della lezione precedente presuppongono che i gradienti siano sani. Di solito non lo sono. Un singolo batch sbagliato può far salire la norma del gradiente di tre ordini di grandezza. L'addestramento in mixed precision amplifica il problema introducendo l'overflow FP16 sul lato della loss. Questa lezione costruisce le due cinture di sicurezza senza cui l'addestramento in produzione non può andare avanti: il gradient clipping a una norma L2 globale configurata e un ciclo in mixed precision con autocast e GradScaler che rileva NaN e Inf, salta il passo in modo pulito e registra il fattore di scala per l'analisi post-mortem.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 30-37
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Calcolare la norma L2 globale su tutti i gradienti dei parametri e applicare il clipping sul posto quando supera una soglia configurata.
- Avvolgere un passo di addestramento in autocast più un GradScaler, in modo che i forward e backward pass in FP16 sopravvivano all'overflow.
- Rilevare NaN e Inf nella loss o nel gradiente, saltare il passo dell'ottimizzatore e registrare il salto.
- Riportare a ogni passo il fattore di scala del GradScaler, così una lunga sequenza di salti è subito visibile.

## Il problema

Un addestramento che ieri girava pulito produce una curva di loss che va in verticale al passo 8,217. Il colpevole è un singolo batch la cui norma del gradiente è 4,200, venti volte il picco precedente. Senza clipping l'ottimizzatore applica un passo che azzera tutto ciò che il modello aveva imparato nell'ora precedente. Con un clip L2 globale a norma 1.0, lo stesso batch contribuisce con un aggiornamento di norma unitaria; la loss resta sulla sua linea di tendenza; l'esecuzione sopravvive.

L'addestramento in mixed precision aumenta il throughput di 2-3x calcolando il forward pass e gran parte del backward pass in FP16. Il costo è che FP16 ha un intervallo di esponenti stretto. Un gradiente tipico che va in overflow in FP16 vale Inf, che si propaga ai layer successivi come NaN, il quale imposta ogni peso a NaN al passo successivo dell'ottimizzatore. Il GradScaler di PyTorch risolve il problema moltiplicando la loss per un grande fattore di scala prima del backward pass e dividendo i gradienti per lo stesso fattore prima del passo dell'ottimizzatore. Se al momento dell'unscale un gradiente è Inf o NaN, lo scaler salta il passo e dimezza il fattore di scala; se gli N passi precedenti erano puliti, lo scaler raddoppia il fattore. Nel corso dell'addestramento il fattore trova il valore più alto che l'intervallo FP16 consente.

Il problema di costruzione è collegare bene le due cose. Se fai il clip prima dell'unscale, la soglia è sui gradienti scalati; se lo fai dopo l'unscale, l'ordine delle operazioni sul GradScaler conta. L'ordine giusto è: `scaler.scale(loss).backward()`, poi `scaler.unscale_(optimizer)`, poi `clip_grad_norm_`, poi `scaler.step(optimizer)`, poi `scaler.update()`. Qualsiasi altro ordine produce un ciclo silenziosamente rotto.

## Il concetto

```mermaid
flowchart TD
  Forward[Forward in autocast] --> Loss[Loss in FP32]
  Loss --> Scale[scaler.scale loss]
  Scale --> Backward[Backward pass FP16 grads]
  Backward --> Unscale[scaler.unscale optimizer]
  Unscale --> NormCheck[Compute global L2 norm]
  NormCheck --> Detect{NaN or Inf?}
  Detect -- yes --> Skip[Skip step + log + scaler.update halves]
  Detect -- no --> Clip[Clip grads to max_norm]
  Clip --> StepOpt[scaler.step optimizer]
  StepOpt --> Update[scaler.update doubles or halves]
  Update --> NextStep[Next step]
  Skip --> NextStep
```

### Norma L2 globale

La norma L2 globale è la norma euclidea del vettore gradiente concatenato, non la norma per singolo parametro. PyTorch la implementa come `torch.nn.utils.clip_grad_norm_(parameters, max_norm)`. La funzione restituisce la norma prima del clip, così la lezione può registrare sia il valore naturale sia quello dopo il clip, necessario per la diagnosi "stiamo facendo clipping a ogni passo".

### autocast e GradScaler

`torch.amp.autocast(device_type)` è il context manager che esegue selettivamente in FP16 le operazioni idonee (la maggior parte di quelle di classe matmul). `torch.amp.GradScaler(device_type)` è l'helper che scala la loss prima del backward e scala inversamente i gradienti prima del passo dell'ottimizzatore. I due sono progettati insieme; usarne uno senza l'altro è un errore di configurazione che il test dovrebbe intercettare.

La lezione usa l'autocast su CPU perché è ciò che gira in CI; lo stesso schema si trasferisce identico a CUDA cambiando `device_type="cpu"` in `device_type="cuda"`. Il GradScaler su CPU è uno stub (l'autocast su CPU opera già in BF16 per impostazione predefinita e non ha bisogno di loss scaling), ma la lezione include i punti di chiamata così il cablaggio è identico al ciclo su GPU.

### Rilevamento di NaN e Inf

Il rilevamento avviene in due punti. Primo, la loss stessa viene controllata con `torch.isfinite` prima del backward; una loss Inf o NaN non produce gradienti utili e viene saltata senza entrare nell'ottimizzatore. Secondo, dopo `scaler.unscale_(optimizer)` la lezione scansiona i gradienti non scalati con `has_non_finite_grad(...)` e tratta qualsiasi Inf o NaN come un salto. I due controlli insieme coprono sia le modalità di fallimento del forward pass sia quelle del backward pass.

### Diagnostica del fattore di scala

Il fattore di scala è lo stato interno del GradScaler. A ogni passo la lezione legge `scaler.get_scale()` e lo registra accanto al learning rate e alla norma del gradiente. Un'esecuzione sana mostra il fattore di scala che sale in potenze di due finché non satura vicino a `2^17` o `2^18`. Un'esecuzione anomala mostra il fattore che oscilla tra valori alti e bassi, segnale che i gradienti del modello sono a volte nell'intervallo e a volte no. La diagnostica è invisibile senza logging.

```figure
grad-clip-monitor
```

## Costruiscilo

`code/main.py` implementa:

- `clip_global_l2_norm` - un wrapper attorno a `torch.nn.utils.clip_grad_norm_` che restituisce sia la norma prima del clip sia quella dopo.
- `has_non_finite_grad` - un helper che scansiona i gradienti alla ricerca di NaN e Inf.
- `AmpTrainState` - avvolge un modello, un ottimizzatore `AdamW`, un GradScaler e un device di autocast. Espone uno `step(inputs, targets)` che esegue l'intera pipeline di clipping, scaling e salto su NaN.
- `StepLog` e `SkipLog` - record strutturati per passo.
- Una demo che addestra un piccolo modello `nn.Linear` per 20 passi, inietta un Inf nel gradiente al passo 5 per esercitare il percorso di salto e stampa il log risultante.

Eseguilo:

```bash
python3 code/main.py
```

Lo script esce con zero e stampa un log per passo con ogni riga etichettata `STEP` o `SKIP`; almeno una riga è `SKIP`.

## Pattern di produzione

Quattro pattern elevano il ciclo a un passo di addestramento di produzione.

**Il contatore di salti come allarme, non come riga di log.** Una manciata di passi saltati per esecuzione di addestramento è sana. Centinaia di salti per epoch sono un allarme serio: il modello è in un regime che FP16 non regge e il ciclo sta fallendo in silenzio. La lezione tiene traccia di un tasso di salti su finestra mobile di 1,000 passi e, in produzione, farebbe scattare un alert sopra il 5 percento.

**La soglia di clip vive nella configurazione.** `max_norm = 1.0` è il default moderno per l'addestramento di modelli linguistici. Fai lo sweep prima su un modello piccolo; soglie più grandi permettono al modello di riprendersi da batch davvero difficili; soglie più piccole limitano il caso peggiore al prezzo di una curva di loss più rumorosa. La soglia appartiene alla stessa configurazione YAML o JSON dello schedule della lezione 44.

**Il log delle norme va in un CSV insieme allo schedule.** Le colonne del CSV sono `step, lr, grad_l2_pre_clip, grad_l2_post_clip, loss, skipped, skip_reason, scaler_scale`. Chi apre il file vede in una riga lo schedule, la storia del gradiente, il fattore di scala e l'esito del salto (con il suo motivo). Dividere le colonne su più file è una ricetta per analisi disallineate.

**`scaler.update()` gira a ogni passo, anche in caso di salto.** In un passo pulito lo scaler legge il suo contatore di assenza di inf, lo incrementa e magari raddoppia il fattore. In un passo saltato lo scaler dimezza il fattore e azzera il contatore. Dimenticare `update()` nel percorso di salto è il bug che produce "il fattore di scala non è mai cambiato".

## Usalo

Pattern di produzione:

- **Il device di autocast coincide con il device dell'ottimizzatore.** `torch.amp.autocast(device_type="cuda")` per l'addestramento su GPU; `torch.amp.autocast(device_type="cpu")` per CPU. Mescolare i device produce un errore di tipo silenzioso che emerge come una curva di loss apparentemente a posto ma un modello che non impara.
- **Controllo della loss prima del backward.** `torch.isfinite(loss).all()` è una riduzione su tensore; il costo è trascurabile e il risparmio su una loss NaN è un intero passo di addestramento. Eseguilo sempre.
- **`set_to_none=True` in `zero_grad`.** Imposta i gradienti a `None` invece che a zero, il che permette all'ottimizzatore di saltare il calcolo per i gruppi di parametri non coinvolti. L'impostazione è un miglioramento gratuito del throughput e una leggera riduzione della superficie di bug.

## Mettilo in produzione

`outputs/skill-clip-amp.md` descriverebbe, in un progetto reale, quale soglia di clip e quale device di autocast usa il passo di addestramento, dove vive nel controllo di versione il CSV per passo e qual è la soglia di allarme del tasso di salti in produzione. Questa lezione fornisce il motore.

## Esercizi

1. Sostituisci l'iniezione sintetica di Inf con un vero picco di loss (moltiplica per 1e8 il target di un batch) e verifica che scatti il percorso di salto.
2. Aggiungi una modalità `--bf16` che porta l'autocast a BF16 invece che FP16. BF16 ha un intervallo di esponenti più ampio di FP16 e raramente richiede il loss scaling; verifica che il tasso di salti scenda a zero sulla stessa demo.
3. Aggiungi un test unitario che verifichi che il wrapper del gradient clip restituisca correttamente la norma prima e dopo il clip quando non avviene clipping.
4. Aggiungi il calcolo del tasso di salti su finestra mobile e un flag CLI che fa fallire l'esecuzione se il tasso supera una soglia configurata per 100 passi consecutivi.
5. Collega il ciclo in modo che scriva il CSV canonico (`step, lr, grad_l2_pre_clip, grad_l2_post_clip, loss, skipped, skip_reason, scaler_scale`) e conferma che il file sopravviva a un Ctrl-C facendo il flush dopo ogni riga.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Global L2 norm | "Target del clip" | Norma euclidea del vettore gradiente concatenato su tutti i parametri addestrabili |
| autocast | "Mixed precision" | Esecuzione selettiva in FP16 (o BF16) delle operazioni idonee dentro un blocco `with` |
| GradScaler | "Scaler della loss" | Helper che moltiplica la loss prima del backward e scala inversamente i gradienti prima del passo dell'ottimizzatore |
| Skip | "Passo sbagliato" | Un passo dell'ottimizzatore rifiutato perché gradiente o loss non erano finiti; lo scaler dimezza il fattore |
| Scaling factor | "Stato dello scaler" | Il moltiplicatore corrente del GradScaler; raddoppia dopo tratti puliti e si dimezza a ogni salto |

## Letture consigliate

- [Micikevicius et al., Mixed Precision Training (arXiv 1710.03740)](https://arxiv.org/abs/1710.03740) - la proposta originale di loss scaling
- [Pascanu, Mikolov, Bengio, On the difficulty of training recurrent neural networks (arXiv 1211.5063)](https://arxiv.org/abs/1211.5063) - il paper di riferimento del gradient clipping
- [PyTorch torch.amp.GradScaler](https://docs.pytorch.org/docs/stable/amp.html) - l'API dello scaler che questa lezione avvolge
- [PyTorch torch.nn.utils.clip_grad_norm_](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html) - la primitiva di clipping usata in questa lezione
- Phase 19 · 42 - il downloader il cui corpus alimenta il ciclo
- Phase 19 · 43 - il dataloader che il ciclo consuma
- Phase 19 · 44 - lo schedule con cui questo ciclo si compone
