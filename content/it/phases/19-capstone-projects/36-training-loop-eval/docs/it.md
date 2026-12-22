# Ciclo di addestramento e valutazione

> Un ciclo che non misura è un ciclo che mente. In questa lezione costruisci il ciclo di addestramento che guida il modello GPT: AdamW con weight decay separato per gruppi, una schedule del learning rate con warmup e coseno, un helper `calc_loss_batch`, un passaggio `evaluate_model` sui dati di validazione, una sonda qualitativa `generate_and_print_sample` ogni K step e un log JSONL delle loss che puoi disegnare dopo. Lo stesso scheletro addestra ogni LLM decoder che costruirai.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 30 to 35
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Costruire un ciclo di addestramento che calcola la loss di cross entropy con il corretto allineamento tra input e target per la predizione del token successivo.
- Configurare AdamW con weight decay applicato ai tensori dei pesi e non ai tensori di LayerNorm o di bias.
- Implementare una schedule del learning rate con warmup lineare e decadimento a coseno, e leggere l'LR risultante nel tempo.
- Valutare su uno split di validazione con `evaluate_model`, in modo che la eval loss sia confrontabile tra le esecuzioni.
- Generare un campione qualitativo ogni K step con `generate_and_print_sample` per accorgersi di una divergenza prima della curva della loss.
- Salvare la loss di ogni step in JSONL, così da poter ricaricare, disegnare e consegnare il log di addestramento come deliverable.

## Il problema

Uno script di addestramento che stampa la loss e basta fallisce in tre modi. Non ti dice se la loss scende per il motivo giusto (il modello potrebbe andare in overfitting sul training set senza imparare nulla). Non ti dice se sta iniziando una divergenza (la loss può avere un picco per uno step e riprendersi, oppure avere un picco e crollare). Non ti dice che cosa ha imparato il modello (la loss è uno scalare; un campione generato è un paragrafo). Tutti e tre i fallimenti restano nascosti se il ciclo non misura.

Il ciclo di questa lezione misura in tre modi. La loss sul batch di training a ogni step. La loss su un batch di validazione ogni K step. Una continuazione generata da un prompt fisso ogni K step. Il log di addestramento finisce in JSONL, così l'artefatto è la testimonianza del ciclo.

## Il concetto

```mermaid
flowchart TB
  D[(Token tensor<br/>train + val)] --> B[Make batches<br/>input + target shift by one]
  B --> F[Forward<br/>logits]
  F --> L[Cross entropy<br/>flatten over batch and time]
  L --> Bw[Backward]
  Bw --> Cg[Clip grad norm]
  Cg --> Step[AdamW step]
  Step --> Sched[Cosine LR schedule]
  Sched --> JL[Append step record<br/>to losses.jsonl]
  JL --> Probe{Step is a probe step?}
  Probe -- yes --> Eval[evaluate_model on val]
  Probe -- yes --> Sample[generate_and_print_sample]
  Probe -- no --> Next[Next step]
  Eval --> Next
  Sample --> Next
```

I due pezzi meno ovvi sono l'allineamento della loss e la separazione del decay in AdamW.

### Allineamento della loss

Il modello predice il token successivo a ogni posizione. Se il batch di input è composto dai token `[t0, t1, t2, t3]`, il batch di target deve essere `[t1, t2, t3, t4]`. La cross entropy si calcola sulla forma appiattita `(batch * seq, vocab)` rispetto al target appiattito `(batch * seq,)`. Se dimentichi lo shift, addestri il modello a predire se stesso: converge a loss zero senza imparare nulla di utile.

### Separazione del decay in AdamW

Il weight decay regolarizza i tensori dei pesi, ma non le scale di normalizzazione né i bias. Applicare il decay alla scala di LayerNorm la porta lentamente a zero e rompe la normalizzazione. Applicarlo a un bias è matematicamente innocuo ma spreca cicli. La separazione standard è questa: i tensori a forma di matrice (pesi lineari, tabelle di embedding) ricevono il decay, tutto ciò che somiglia a una scala o a uno shift no.

### Warmup più schedule a coseno

Il warmup fa salire il learning rate da zero al valore target in qualche centinaio di step, così lo stato dell'optimizer ha il tempo di popolarsi. Il decadimento a coseno riporta poi il learning rate verso zero negli step rimanenti, in modo che la fase finale rifinisca i pesi con un passo piccolo. La combinazione è la schedule più comune nell'addestramento degli LLM a pesi aperti, perché elimina gran parte dei momenti fragili nei primi mille step e negli ultimi mille.

### Valutazione su dati di validazione

`evaluate_model` esegue un numero fisso di batch dallo split di validazione, accumula la loss, divide per il numero di batch e restituisce il risultato. Nessun gradiente. Nessun dropout. Il numero è riproducibile tra le esecuzioni a parità di seed e di split. Riportare la loss di validazione accanto alla loss di training è il modo per accorgersi dell'overfitting.

### Campionamento qualitativo come segnale precoce

Un modello la cui loss di training scende bene ma i cui campioni generati sono tutti lo stesso token è rotto. Un modello la cui curva della loss sembra piatta ma i cui campioni si trasformano in parole coerenti sta imparando. La sonda qualitativa è più rapida che leggere l'intera curva e coglie modalità che lo scalare non vede.

```figure
cap-training-loop
```

## Costruiscilo

`code/main.py` implementa:

- `make_batches(token_ids, batch_size, context_length)`, che taglia un lungo tensore di token in coppie input e target.
- `calc_loss_batch(model, inputs, targets)`, che fa il forward, appiattisce e restituisce la cross entropy scalare.
- `evaluate_model(model, val_loader, max_batches)`, che itera un numero fisso di batch di validazione senza gradiente e restituisce la loss media.
- `generate_and_print_sample(model, prompt, max_new_tokens)`, che esegue la funzione di generazione della lezione 35 su un prompt fisso e stampa il risultato.
- `build_param_groups(model, weight_decay)`, che produce la lista di parametri di AdamW a due gruppi.
- `cosine_with_warmup(step, warmup_steps, total_steps, max_lr, min_lr)`, che restituisce l'LR a un dato step.
- `train(...)`, che esegue il ciclo, salva `outputs/losses.jsonl` e stampa la eval loss e un campione ogni `eval_every` step.
- Una demo che addestra un modello minuscolo su dati sintetici per pochi step, scrive un log JSONL e stampa la eval loss e un campione nei punti di sonda. La demo gira in ben meno di un minuto su CPU.

Eseguilo:

```bash
python3 code/main.py
```

Output: una riga di loss per ogni step, la eval loss a ogni step di sonda, un campione generato a ogni step di sonda e un `outputs/losses.jsonl` finale che puoi caricare con `json.loads` riga per riga.

## Stack

- `torch` per autograd, optimizer e moduli.
- `main.py` reimplementa localmente il `GPTModel` della lezione 35 e i moduli di supporto.

## Pattern di produzione sul campo

Tre pattern trasformano il ciclo da manuale in qualcosa che puoi lasciare in esecuzione tutta la notte.

**Il clipping della norma del gradiente non è negoziabile.** Un batch sbagliato (dati anomali, un picco di LR, un caso limite numerico) produce un gradiente enorme che cancella ore di addestramento. `torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)` dopo `backward` e prima di `step` tiene l'optimizer in un intervallo sicuro. Il valore di clipping è un parametro libero; uno è il default che regge nella maggior parte delle configurazioni.

**Logging JSONL riprendibile, non stato in pickle.** I record di loss per step come righe `{"step": int, "train_loss": float, "lr": float}` in JSONL sono durevoli: qualsiasi crash lascia un artefatto leggibile, puoi usare grep, puoi disegnare il grafico con trenta righe di Python e puoi riprendere l'addestramento leggendo l'ultimo step. Lo stato in pickle ti lega all'esatta struttura dei moduli che ha prodotto il file, ed è fragile ai refactoring.

**Batch di valutazione presi da una fetta fissa.** I token di validazione vengono divisi in batch all'avvio dello script, non al volo. La riproducibilità dipende dal fatto che i batch di valutazione siano identici da un'esecuzione all'altra; altrimenti confrontare la eval loss tra due esecuzioni misura il rimescolamento dei batch tanto quanto il modello.

## Usalo

- Il ciclo di questa lezione è lo stesso scheletro che addestra un modello da 124M su dati reali. Sostituisci il tensore di token sintetico con un loader in stile `datasets` e il ciclo funziona invariato.
- Il log JSONL è il deliverable che trasforma una run di addestramento in una prova. La prossima lezione ne usa uno per confrontare un checkpoint appena addestrato con uno preaddestrato.
- La sonda con campione qualitativo è la rete di sicurezza che la loss scalare non può sostituire.

## Esercizi

1. Aggiungi unit test per `weight_decay_groups()` che confermino che i parametri di scala e di bias finiscano nel gruppo senza decay e che i pesi lineari e di embedding finiscano nel gruppo con decay.
2. Sostituisci i token casuali sintetici con i byte di un piccolo file di testo, così la demo si addestra su qualcosa di leggibile. Verifica che il campione generato usi caratteri presenti nel file.
3. Aggiungi alla schedule a coseno un floor `min_lr` pari al 10 percento di `max_lr` e ridisegna il grafico.
4. Salva un checkpoint ogni `eval_every` step oltre al log JSONL. Aggiungi un flag `resume_from` che ricarica lo stato del modello e dell'optimizer.
5. Registra il throughput per step (token al secondo) accanto alla loss e conferma che resti in una banda stabile.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Allineamento della loss | "Shift di uno" | Token di input alle posizioni 0..T-1, token di target alle posizioni 1..T; la cross entropy si calcola sulle forme appiattite |
| Separazione del decay | "Due gruppi" | AdamW riceve i tensori a forma di matrice con weight decay e i tensori di scala o di bias senza decay |
| Warmup | "Rampa" | Il learning rate sale da zero al suo target in un numero fisso di step, così lo stato dell'optimizer può popolarsi |
| Batch di valutazione | "Batch di validazione" | Una fetta fissa del tensore di token di validazione, divisa una sola volta all'avvio dello script e usata in modo identico a ogni sonda |
| Sonda qualitativa | "Stampa del campione" | Una breve generazione da un prompt fisso stampata ogni K step per cogliere le modalità di fallimento che la sola loss nasconde |

## Letture consigliate

- Phase 19 lesson 35 per il modello che il ciclo guida.
- Phase 19 lesson 37 per caricare pesi preaddestrati nello stesso modello.
- Phase 10 lesson 04 (pre training mini GPT) per la procedura su dati reali.
- Phase 10 lesson 10 (evaluation) per la superficie di valutazione più ampia oltre la loss di cross entropy.
