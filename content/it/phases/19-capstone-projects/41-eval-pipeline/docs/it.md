# Capstone Lesson 41: Pipeline di valutazione completa

> L'addestramento è la parte che puoi monitorare con le curve di loss. La valutazione è la parte che devi progettare. Questa lezione costruisce una pipeline di eval unificata che prende qualsiasi modello linguistico addestrato, esegue su di esso quattro eval eterogenee, aggrega i risultati in un report per compito e include un LLM-as-judge simulato in locale, così il ciclo gira senza rete. Le quattro eval coprono le dimensioni di cui ogni modello in produzione ha bisogno: modellazione del linguaggio (perplexity), correttezza a risposta breve (exact-match), similarità a risposta libera (F1 sui token) e punteggio qualitativo (judge).

**Type:** Build
**Languages:** Python (torch, numpy)
**Prerequisites:** Phase 19 lessons 30-37 (NLP LLM track: tokenizer, embedding table, attention block, transformer body, pre-training loop, checkpointing, generation, perplexity)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Calcolare la perplexity sul set di test con conteggio dei token mascherati su un piccolo transformer.
- Eseguire un'eval exact-match su prompt fattuali a risposta breve.
- Calcolare l'F1 a livello di token tra stringhe predette e di riferimento, con normalizzazione.
- Costruire un LLM-as-judge simulato in locale che assegna agli output del modello un punteggio da 1 a 5.
- Aggregare le quattro eval in un unico report pesato con dettaglio per compito.

## Il problema

Una sola metrica non descrive mai un modello linguistico. La perplexity dice quanto bene il modello si adatta alla distribuzione del linguaggio, ma non dice nulla sul fatto che risponda alle domande. L'exact-match dice se il modello produce la stringa corretta, ma punisce le parafrasi corrette. L'F1 sui token perdona la parafrasi, ma si fa ingannare dalla sovrapposizione lessicale con contenuto sbagliato. L'LLM-as-judge cattura dimensioni qualitative, ma è costoso e stocastico.

La pipeline che vuoi davvero le ha tutte e quattro. Ogni eval copre una dimensione che le altre non vedono. Ognuna gira su un diverso sottoinsieme di dati di test, costruito per quella metrica. Il report finale mostra i numeri per compito affiancati e un aggregato, così chi lo legge vede a colpo d'occhio quali compromessi sta facendo il modello.

Questa lezione costruisce quella pipeline, end-to-end, in un unico file.

## Il concetto

```mermaid
flowchart LR
  Model[trained model] --> PPL[perplexity eval<br/>held-out LM]
  Model --> EM[exact-match eval<br/>factual short-form]
  Model --> F1[token F1 eval<br/>open-ended]
  Model --> J[mock judge<br/>1-5 scoring]
  PPL --> R[Report]
  EM --> R
  F1 --> R
  J --> R
  R --> A[(aggregate score)]
```

Ogni eval è una funzione da `(model, dataset) -> EvalResult`. Il risultato contiene il valore della metrica, i dettagli per esempio da ispezionare e un nome per l'aggregato. La pipeline le compone con una configurazione che dice quali eval eseguire e come pesarle.

## Perplexity, contata correttamente

La perplexity è `exp(mean negative log-likelihood per token)`. L'implementazione ha due trappole:

- La media deve essere sulle posizioni dei token reali, non su batch * sequenza. I token di padding vanno esclusi dal denominatore, altrimenti la perplexity sembrerà migliore di quanto sia.
- Il modello predice il token successivo, quindi i logit alla posizione `i` predicono il token alla posizione `i+1`. Qui gli errori di off-by-one sono silenziosi: la loss continua ad addestrare, ma la metrica diventa priva di significato.

L'eval calcola per ogni batch la somma di `-log p(token)` sulle posizioni non di padding e il conteggio dei token del batch, poi divide alla fine. È numericamente più sicuro che mediare le perplexity dei singoli batch (il che dà a ogni batch lo stesso peso, quindi ogni token di un batch corto conta più di un token di un batch lungo) e corrisponde alla definizione da manuale.

## Exact-match, con normalizzazione

L'harness normalizza sia la predizione sia il riferimento prima del confronto:

- Minuscolo.
- Rimozione degli spazi ai bordi.
- Sequenze di spazi interni collassate in un solo spazio.
- Eliminazione della punteggiatura terminale finale (`.`, `!`, `?`) se le due parti differiscono solo per la punteggiatura.

La normalizzazione rende l'exact-match utile nella pratica. Un modello che dice `"Paris"` ha ragione; uno che dice `"Paris."` ha ragione; uno che dice `"  paris  "` ha ragione. La metrica richiede comunque che la risposta sia la stessa stringa dopo la normalizzazione.

## F1 sui token, nel modo giusto

L'F1 sui token è la media armonica di precisione e recall calcolata sul bag-of-tokens. Passi:

1. Normalizza predizione e riferimento (stesse regole dell'exact-match).
2. Dividi ciascuno in una lista di token (tokenizzazione per spazi).
3. Conta l'intersezione dei multiinsiemi.
4. Precisione = `intersection_count / len(pred_tokens)`. Recall = `intersection_count / len(ref_tokens)`. F1 = media armonica.

Se predizione e riferimento sono entrambi vuoti, l'F1 è 1 (corrispondenza vacua). Se solo uno è vuoto, l'F1 è 0. Questo schema corrisponde al riferimento di valutazione di SQuAD e produce numeri stabili sulle parafrasi.

## LLM-as-Judge simulato in locale

Un vero judge è un modello di frontiera dietro un'API. Per questa lezione il judge deve girare offline. Il judge simulato è uno scorer deterministico che prende un'istruzione, la predizione del modello e il riferimento, e restituisce un punteggio in `{1, 2, 3, 4, 5}` più una motivazione di una riga. Le regole di punteggio sono esplicite:

- 5 se la predizione normalizzata è uguale al riferimento normalizzato.
- 4 se l'F1 sui token tra predizione e riferimento è almeno 0.8.
- 3 se l'F1 sui token è in `[0.5, 0.8)`.
- 2 se l'F1 sui token è in `[0.2, 0.5)`.
- 1 altrimenti.

Non è un vero judge, ma ha l'interfaccia giusta. Più tardi puoi sostituirlo con un modello reale cambiando una sola funzione. La pipeline non se ne accorge.

```mermaid
flowchart LR
  Inst[instruction] --> Judge[mock judge]
  Pred[prediction] --> Judge
  Ref[reference] --> Judge
  Judge --> Score[1-5 score]
  Judge --> Why[rationale]
```

## Aggregazione

L'aggregato è una media pesata dei punteggi delle eval normalizzati. Ogni eval riporta il proprio numero in `[0, 1]`:

- Perplexity: normalizza come `1 / (1 + log(perplexity))`. Una perplexity di 1 diventa 1, l'infinito diventa 0.
- Exact-match: già in `[0, 1]`.
- F1 sui token: già in `[0, 1]`.
- Judge: dividi per 5.

I pesi sono configurabili. La miscela predefinita è 0.2 perplexity, 0.3 exact-match, 0.3 F1 sui token, 0.2 judge. La scelta dei pesi è una decisione di prodotto; la lezione espone la manopola così puoi sperimentare.

```figure
cg-eval-quadrant
```

## Architettura

```mermaid
flowchart TD
  Data[(held-out fixtures<br/>LM / EM / F1 / Judge)] --> Suite[EvalSuite]
  Model[trained model] --> Suite
  Suite --> PE[perplexity_eval]
  Suite --> EE[exact_match_eval]
  Suite --> FE[token_f1_eval]
  Suite --> JE[judge_eval]
  PE --> Agg[Aggregator]
  EE --> Agg
  FE --> Agg
  JE --> Agg
  Agg --> R[FinalReport<br/>per-task + aggregate]
  R --> JSON[(report.json)]
  R --> Pretty[stdout table]
```

`EvalSuite` è un orchestratore sottile. Ogni singola eval è una funzione libera che prende `(model, tokenizer, dataset, config)` e restituisce un `EvalResult`. L'`Aggregator` raccoglie i risultati e produce il report finale. La demo stampa la tabella e scrive una copia JSON che la CI a valle può ingerire.

## Cosa costruirai

L'implementazione è un `main.py` più i test.

1. `TinyGPT`: la stessa architettura solo decoder usata nelle lezioni 38-40, inclusa così la lezione sta in piedi da sola.
2. `InstructionTokenizer`: tokenizer a byte con token speciali INST / RESP / PAD.
3. Quattro fixture: un corpus LM, un set EM, un set F1 e un set per il judge. Venti esempi ciascuno, deterministici.
4. `perplexity_eval`: restituisce un `EvalResult` con il valore di perplexity e l'istogramma della loss per token.
5. `exact_match_eval`: restituisce l'EM medio e i record per esempio.
6. `token_f1_eval`: restituisce l'F1 sui token medio e i record per esempio.
7. `mock_judge` e `judge_eval`: punteggio e motivazione per esempio, punteggio medio sull'insieme.
8. `Aggregator.normalise`: regola di normalizzazione per eval.
9. `Aggregator.aggregate`: media pesata e report assemblato.
10. `run_demo`: addestra brevemente un piccolo modello, esegue tutte e quattro le eval, stampa la tabella del report e scrive il JSON, esce con zero in caso di successo.

## Leggere il report

Il report ha tre livelli. In alto c'è il punteggio aggregato. Sotto ci sono i quattro numeri per eval. Sotto ancora ci sono i dettagli per esempio, per la diagnostica. Un'esecuzione CI fallita di solito vuole l'aggregato, ma chi insegue una regressione vuole il dettaglio per esempio per vedere quali input il modello ha sbagliato.

Il dump JSON usa chiavi stabili, così una dashboard di CI può tracciare linee di tendenza tra le versioni. La tabella formattata è per le persone che fissano il terminale dopo un addestramento.

## Obiettivi extra

- Aggiungi un'eval di calibrazione: le probabilità softmax del modello corrispondono alla sua accuratezza? Raggruppa le predizioni per confidenza e riporta l'accuratezza empirica per gruppo.
- Aggiungi un'eval di robustezza: etichetta ogni esempio con una perturbazione (refuso, parafrasi, distrattore) e riporta il calo della metrica per perturbazione.
- Sostituisci il judge simulato con un modello reale dietro una chiamata HTTP. La firma della funzione non cambia.
- Aggiungi l'apprendimento dei pesi per compito: invece di pesi fissi, adatta i pesi a un ordine di preferenza target tra i modelli.

L'implementazione ti dà le quattro eval, l'aggregatore e il report. Le vere pipeline di valutazione aggiungono molte altre dimensioni; lo schema resta lo stesso: una funzione per eval, un aggregatore, un report.
