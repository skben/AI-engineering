# Capstone Lesson 38: Fine-tuning di un classificatore sostituendo la testa

> Il primo capstone del Track B. Un modello linguistico preaddestrato è uno stack di blocchi di self-attention che termina con una testa di predizione dei token. Quando vuoi distinguere spam da ham, la testa è sbagliata ma il corpo è in gran parte giusto. In questa lezione stacchi la testa, incolli un livello lineare a due classi sulla rappresentazione aggregata e addestri il classificatore in due modi diversi: solo l'ultimo livello e fine-tuning completo. La valutazione è precision, recall e F1 su uno split di validazione. Scoprirai che cosa ti dà e che cosa ti costa ciascuna strategia.

**Type:** Build
**Languages:** Python (torch, numpy)
**Prerequisites:** Phase 19 lessons 30-37 (NLP LLM track: tokenizer, embedding table, attention block, transformer body, pre-training loop, checkpointing, generation, perplexity)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Sostituire la testa di un modello linguistico con una testa di classificazione senza reinizializzare il corpo.
- Implementare due regimi di addestramento, corpo congelato (solo testa) e fine-tuning completo, che condividono un unico ciclo di addestramento.
- Costruire una pipeline di dati consapevole del tokenizer, che applica padding, maschera il padding e aggrega l'output dell'attenzione.
- Calcolare precision, recall, F1 e una matrice di confusione a partire dai logit grezzi.
- Ragionare sul compromesso tra numero di parametri, tempo di addestramento e margine di miglioramento.

## Il problema

Hai preaddestrato un piccolo transformer su un corpus generico. La testa di output proietta l'ultimo stato nascosto su un vocabolario di 1000 token. Ora hai 800 messaggi SMS etichettati spam o ham e vuoi un classificatore binario. Esistono tre opzioni.

L'opzione sbagliata è addestrare da zero un classificatore nuovo su 800 esempi. Il corpo del modello preaddestrato codifica già una struttura utile: identità delle parole, posizione, semplici co-occorrenze. Buttarlo via spreca il calcolo che lo ha costruito.

Le due opzioni giuste sono la sostituzione della testa con corpo congelato e la sostituzione della testa con corpo addestrabile. L'addestramento della sola testa è veloce, quasi gratuito in memoria e raramente va in overfitting con così pochi dati. Il fine-tuning completo è più lento e può andare in overfitting su pochi dati, ma raggiunge un'accuratezza più alta quando il dominio a valle si discosta dal corpus di preaddestramento.

Questa lezione costruisce entrambi, così puoi confrontarli sulla stessa fixture.

## Il concetto

```mermaid
flowchart LR
  T[Tokens] --> E[Token + position<br/>embeddings]
  E --> B[Transformer body<br/>N blocks]
  B --> H1[Old: LM head<br/>vocab projection]
  B --> H2[New: classifier head<br/>linear to 2 logits]
  H2 --> L[Cross-entropy loss<br/>vs label]
```

Il modello è una funzione `f_theta(tokens) -> hidden_states`. La testa è una funzione `g_phi(hidden) -> logits`. Sostituire la testa significa tenere `theta` e rimpiazzare `g_phi`. I parametri del corpo sono la parte costosa. La testa è un singolo livello lineare.

Contano due insiemi di parametri addestrabili:

- `theta` (il corpo): decine di migliaia di pesi per ogni blocco di attenzione.
- `phi` (la testa): `hidden_dim * num_classes` pesi più un bias.

Nell'addestramento della sola testa calcoli i gradienti rispetto a `phi` e li azzeri rispetto a `theta`. PyTorch permette di farlo impostando `requires_grad=False` sui parametri del corpo. L'optimizer vede allora solo la testa e il corpo resta congelato.

Nel fine-tuning completo lasci che i gradienti fluiscano all'indietro attraverso l'intero stack. I pesi del corpo si spostano per adattarsi all'obiettivo di classificazione. Il rischio, con pochi dati, è il catastrophic forgetting: il preaddestramento del corpo viene cancellato dall'overfitting sul rumore.

## La questione del pooling

Un classificatore ha bisogno di un vettore per sequenza, non di un vettore per token. Tre scelte comuni:

- **Mean pool**: media degli stati nascosti lungo la sequenza, pesata dalla maschera di attenzione.
- **CLS pool**: antepone un token speciale e usa solo il suo output. È ciò che fa BERT.
- **Last-token pool**: usa l'ultimo token che non è padding. È ciò che fanno i classificatori in stile GPT.

Questa lezione usa il mean pooling con pesatura esplicita tramite maschera di attenzione. È il più semplice, dà un segnale stabile al variare della lunghezza delle sequenze e non richiede di preaddestrare un token CLS.

```mermaid
flowchart LR
  H[Hidden states<br/>B x T x D] --> M[Mask out pads]
  M --> S[Sum across T]
  S --> N[Divide by<br/>non-pad count]
  N --> P[Pooled<br/>B x D]
  P --> C[Classifier head<br/>D x 2]
```

## I dati

Ottocento messaggi SMS, bilanciati con 400 spam e 400 ham, vengono generati in modo deterministico in `code/main.py`. Il generatore usa un seed fisso, sceglie dei template e sostituisce i segnaposto, ed emette messaggi lunghi tra 5 e 25 token. I dataset reali hanno un rumore che questa fixture non ha. Lo scopo della fixture è la riproducibilità.

I dati vengono divisi 80/20: 640 per il training, 160 per il test. Gli split sono stratificati, così il test set mantiene il bilanciamento 50/50. Un insieme di validazione con un bilanciamento noto permette di leggere precision e recall come numeri onesti.

## Le metriche

Classificazione binaria con la classe 1 come classe positiva (spam). I conteggi sono:

- `TP`: predetto spam, era spam.
- `FP`: predetto spam, era ham.
- `FN`: predetto ham, era spam.
- `TN`: predetto ham, era ham.

Le tre metriche principali:

- `precision = TP / (TP + FP)`. Tra i messaggi segnalati come spam, quale frazione lo è davvero?
- `recall = TP / (TP + FN)`. Tra lo spam reale, quale frazione ha segnalato il modello?
- `F1 = 2 * P * R / (P + R)`. La media armonica delle due.

Una matrice di confusione stampa i quattro conteggi come una griglia 2x2. La demo la scrive su stdout per entrambi i regimi di addestramento.

```figure
cap-classifier-head-swap
```

## Architettura

```mermaid
flowchart TD
  Toks[(SMS fixture<br/>800 labelled)] --> Tok[ByteTokenizer<br/>vocab 260]
  Tok --> DS[ClassificationDataset<br/>pad + mask]
  DS --> DL[DataLoader<br/>batched]
  DL --> M[Classifier<br/>body + mean-pool + head]
  M --> L[Cross-entropy loss]
  L --> O[Adam optimiser]
  O -->|head-only| M
  O -->|full FT| M
  M --> E[Evaluator<br/>P / R / F1]
```

Il corpo è un transformer volutamente minuscolo: vocabolario 260, dimensione nascosta 64, 4 head, 2 blocchi, sequenza massima 32. È abbastanza piccolo da addestrare entrambi i regimi fino alla convergenza in novanta secondi su CPU. Nella lezione non è preaddestrato; l'helper `pretrain_quick` esegue invece cinque epoch di addestramento LM sul testo della stessa fixture per dare al corpo un punto di partenza non banale. Così la lezione resta autosufficiente.

## Cosa costruirai

L'implementazione è un `main.py` più un modulo di test (`code/tests/test_main.py`).

1. `ByteTokenizer`: mappa i byte in id e riserva un id di padding.
2. `Block`: un blocco transformer con multi-head attention e un livello feed-forward. Pre-norm.
3. `LMBody`: embedding dei token e di posizione più uno stack di blocchi. Restituisce gli stati nascosti.
4. `MeanPool`: media pesata dalla maschera lungo l'asse della sequenza.
5. `Classifier`: corpo, pool, testa lineare. Il corpo è la stessa istanza in tutti i regimi.
6. `freeze_body` e `unfreeze_body`: attivano e disattivano `requires_grad` sui parametri del corpo.
7. `train_classifier`: un solo ciclo condiviso. Accetta il modello e un optimizer configurato per il gruppo di parametri addestrabile.
8. `evaluate`: esegue il test set e restituisce `Metrics(precision, recall, f1, confusion)`.
9. `run_demo`: preaddestra brevemente il corpo, poi addestra e valuta la sola testa, poi il modello completo, stampa entrambi i report ed esce con zero.

## Perché il confronto conta

Il regime con la sola testa di solito si addestra più in fretta e va in underfitting in modo più graduale. Su questa fixture si ottiene tipicamente una precision vicina a 0.9 e una recall vicina a 0.85 dopo venti epoch di addestramento della sola testa. Il fine-tuning completo richiede circa tre volte il tempo e arriva entro un paio di punti, in più o in meno, a seconda del seed casuale.

La lezione non sceglie un vincitore. Ti insegna a leggere i numeri e il costo. Con 800 esempi e un corpo minuscolo, la sola testa è la scelta giusta. Con 80,000 esempi e un corpo più grande, il fine-tuning completo inizia a ripagare. Il contratto che porti via da questa lezione è l'API: la stessa funzione `train_classifier` gestisce entrambi e il passaggio dall'uno all'altro è una sola chiamata.

## Obiettivi extra

- Aggiungi un terzo regime che scongela solo l'ultimo blocco. A volte si chiama fine-tuning parziale. Costa meno del fine-tuning completo e impara più della sola testa.
- Aggiungi uno scheduler del learning rate. Una schedule a coseno sulla testa più un rate costante più piccolo sul corpo è una configurazione comune in produzione.
- Sostituisci il mean pooling con un attention pool appreso: un piccolo livello di attenzione con una sola query appresa. Spesso batte il mean pool su sequenze più lunghe.

L'implementazione ti dà gli agganci. I test fissano il contratto. I numeri sono tuoi da spingere.
