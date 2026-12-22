# Addestramento distribuito end-to-end

> Le lezioni dalla 76 alla 80 hanno costruito ciascuna un pezzo. Questa è l'assemblaggio: un GPT minuscolo addestrato su 4 rank simulati con DDP per la sincronizzazione dei gradienti, ZeRO-1 per lo sharding dello stato dell'ottimizzatore e un checkpoint con sharding a metà percorso. La demo esegue 20 passi, si autotermina, stampa una curva di loss più un profilo di memoria e scrive un checkpoint da cui si può riprendere.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 Track C lessons 42-49
**Time:** ~90 min

## Obiettivi di apprendimento

- Comporre DDP (lezione 77), ZeRO-1 (lezione 78) e checkpoint con sharding (lezione 80) in un unico ciclo di addestramento.
- Addestrare un language model transformer a 2 layer su un piccolo corpus sintetico per 20 passi su 4 rank simulati.
- Stampare una tabella di loss per passo, un profilo di memoria per rank e un manifest di checkpoint che riprende byte per byte con la stessa dimensione del mondo.
- Difendere la composizione: ogni pezzo è testabile in modo indipendente nelle lezioni precedenti e questa lezione dimostra che si compongono.

## Il problema

Un capstone è la prova che i pezzi si incastrano. La lezione 76 ha implementato le collettive. La lezione 77 le ha avvolte in DDP. La lezione 78 ha fatto lo sharding dello stato dell'ottimizzatore con reduce_scatter. La lezione 79 ha analizzato la pipeline. La lezione 80 ha salvato un checkpoint con sharding. Ogni lezione stava in piedi da sola con il proprio test. Un vero addestramento usa ogni primitiva insieme; se la composizione è sbagliata, la loss diverge, il checkpoint rifiuta di riprendere o la memoria per rank cresce quando dovrebbe ridursi.

Questa lezione esegue la demo end-to-end e verifica quattro invarianti: (a) la loss decresce in modo monotono sui 20 passi entro il rumore dei float, (b) ogni rank detiene la stessa norma dei parametri a ogni passo, (c) la memoria dell'ottimizzatore per rank è uguale alla formula ZeRO-1 12P/N byte e (d) il checkpoint al passo 10 si ricarica byte per byte al riavvio. La demo si autotermina: 20 passi, un solo comando, exit 0.

## Il concetto

```mermaid
flowchart TB
  A[spawn 4 ranks] --> B[broadcast initial GPT params]
  B --> C[for step in 20: forward + backward on rank-local batch]
  C --> D[ZeRO-1 step: reduce_scatter grads + Adam on shard + allgather params]
  D --> E[at step 10: save sharded checkpoint]
  E --> F[continue to step 20]
  F --> G[memory profile + resume verify + exit 0]
```

### Il mini GPT

Il modello è piccolo di proposito: 2 blocchi transformer, dimensione di embedding 32, 4 head di attenzione, vocabolario 64, lunghezza di sequenza 16, batch 4. Poche migliaia di parametri. Abbastanza grande da mettere alla prova ogni scelta di cablaggio (l'attenzione multi-head esegue il percorso standard con maschera; LayerNorm ha pesi da sincronizzare; la testa LM è una proiezione lineare separata verso il vocabolario). Abbastanza piccolo da far finire in pochi secondi 20 passi su 4 rank CPU.

### Le regole di composizione

| Pezzo della lezione | Cosa gestisce | Cosa lascia al ciclo |
|---------------------|---------------|----------------------|
| Broadcast di DDP | Sincronizzazione iniziale dei parametri | Una chiamata in fase di costruzione |
| Step ZeRO-1 | Sincronizzazione dei gradienti, aggiornamento della copia master, broadcast dei parametri | Una chiamata per passo al posto di optimiser.step |
| Checkpoint con sharding | Persistenza dello stato per rank, manifest con sha256 | Chiamato sul rank 0 con lo stato raccolto via allgather |
| Ciclo di addestramento | Forward, backward, logging della loss | Chiama i tre sopra in ordine |

Il ciclo non conosce reduce_scatter né i file di rendezvous. I moduli ZeRO e checkpoint espongono interfacce strette che il ciclo compone.

### Perché un GPT minuscolo e non solo un MLP

L'MLP della lezione 77 bastava per verificare la sincronizzazione dei gradienti. Un GPT minuscolo aggiunge tre cose: una testa LM separata sul vocabolario (in questa lezione non legata, per chiarezza; un GPT completo di solito lega la testa all'embedding dei token), softmax+cross-entropy come loss (più casi limite numerici dell'MSE) e un forward asimmetrico (embedding, poi attenzione, poi MLP per layer). Restare su un MLP per il capstone nasconderebbe se la composizione gestisce correttamente LayerNorm o la forma del gradiente del layer di embedding.

### Autoterminante significa exit 0

Il ciclo esegue 20 passi fissi ed esce. Nessun `while True`, nessun intervento umano, nessuna ripresa da stato esterno. Un capstone che puoi lasciare in esecuzione senza supervisione e trovare un log completo al termine è un capstone che dimostra che il sistema è cablato correttamente. Se un pezzo va in deadlock la demo non ritorna mai e il banco di test se ne accorge.

```figure
ci-distributed-assembly
```

## Costruiscilo

`code/main.py` implementa:

- `MiniGPT`: transformer a 2 layer con self-attention mascherata e una testa LM separata.
- `make_corpus(seed, total_tokens)`: dati deterministici di predizione del token successivo.
- `_train_worker`: avviato per rank; trasmette i parametri iniziali, esegue il ciclo, chiama lo step ZeRO, scrive il checkpoint con sharding al passo 10.
- `verify_resume`: dopo l'esecuzione principale, ricarica in-process il checkpoint del passo 10 e verifica che gli shard master salvati coincidano byte per byte con lo snapshot in memoria.
- `main`: orchestra l'intera demo, stampa la tabella di loss, il profilo di memoria e il risultato della verifica.

Eseguilo:

```bash
python3 code/main.py
```

Output: una tabella di loss da 20 righe, un profilo di memoria per rank da 4 righe, un manifest di checkpoint e una riga "RESUME VERIFIED" in caso di successo.

## Pattern di produzione sul campo

Tre pattern completano la composizione per esecuzioni reali.

**Checkpoint ogni K minuti, non ogni K passi.** Il tempo di passo varia con la lunghezza di sequenza e il numero di microbatch. Una cadenza di checkpoint di 10 minuti cattura lo stesso calcolo a prescindere dalla dimensione del modello. La lezione usa la cadenza a passi per semplicità; la produzione usa quella a tempo reale.

**Rileva presto la divergenza.** Le esecuzioni di produzione aggiungono una guardia NaN dopo il backward e un rilevatore di picchi di loss; se la loss salta di più di 2x in un passo, si torna al checkpoint precedente invece di lasciare che l'ottimizzatore marci verso uno stato degenere. La curva di loss della lezione è liscia quindi la guardia non scatta, ma l'hook resta.

**Aggrega il profilo di memoria tra i rank.** In esecuzioni reali la memoria per rank cambia da rank a rank (il rank con lo stadio di pipeline più grande tiene più attivazioni). La produzione registra il massimo tra i rank più la media; la lezione stampa per rank per mostrare che la formula coincide.

## Usalo

Pattern di produzione:

- **DeepSpeed.** Combina DDP + ZeRO + pipeline + activation checkpointing sotto un'unica configurazione. La composizione della lezione è la forma di DeepSpeed in miniatura.
- **PyTorch FSDP.** L'equivalente nativo. `FullyShardedDataParallel` con `ShardingStrategy.SHARD_GRAD_OP` è ZeRO-2.
- **NeMo e Megatron-LM.** Aggiungono il tensor parallel per i modelli più grandi in assoluto; per il resto la composizione ha la stessa forma.

## Mettilo in produzione

Il percorso completo finisce qui. Le 6 lezioni insieme sono il sottosistema di addestramento distribuito che un vero team costruirebbe prima di adottare DeepSpeed; l'astrazione è stata provata contro gloo e i modi di fallimento sono stati messi alla prova. La Phase 17 (infrastruttura e produzione) è il posto dove portare tutto questo su un cluster reale.

## Esercizi

1. Aggiungi una divisione tensor-parallel della head di attenzione e verifica che la loss coincida con la baseline a rank singolo. Due rank: metà delle head per rank, allreduce dell'output di attenzione.
2. Aggiungi l'accumulo dei gradienti su 4 microbatch e dimostra che il gradiente è uguale a quello di un unico grande batch.
3. Aggiungi un percorso di ripresa dal passo 10 che continui davvero l'addestramento fino al passo 20 e produca la stessa loss finale dell'esecuzione originale.
4. Aggiungi un'esportazione di metriche (loss, norma del gradiente, tempo di passo) su JSONL, così l'esecuzione può essere visualizzata a posteriori.
5. Aggiungi una guardia NaN che torna al checkpoint precedente su un picco di loss, e forza un picco con un moltiplicatore di LR a un passo per mettere alla prova il rollback.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| End-to-end | "Cabla tutto" | Un'esecuzione compone ogni pezzo, non un test unitario per pezzo |
| Profilo di memoria | "GB per rank" | Byte tenuti su ogni rank per parametri, gradienti, stato dell'ottimizzatore |
| Contratto di ripresa | "Salva e carica" | Stato per rank uguale byte per byte dopo un'andata e ritorno del checkpoint |
| Autoterminante | "Esecuzione limitata" | Numero di passi fisso, exit 0 al completamento, nessun umano nel ciclo |

## Letture consigliate

- [DeepSpeed end-to-end training tutorial](https://www.deepspeed.ai/getting-started/)
- [PyTorch FSDP advanced tutorial](https://pytorch.org/tutorials/intermediate/FSDP_advanced_tutorial.html)
- [Megatron-LM training script reference](https://github.com/NVIDIA/Megatron-LM)
- Phase 19 Lessons 76-80 - each piece this lesson composes
- Phase 17 - moving the composition to a real cluster
