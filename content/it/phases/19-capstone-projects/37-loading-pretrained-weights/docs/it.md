# Caricare pesi preaddestrati

> Addestrare da zero un modello da 124 milioni di parametri è una decisione di budget; caricare un checkpoint pubblicato è un martedì qualsiasi. In questa lezione carichi pesi preaddestrati in stile GPT-2 da un file safetensors nell'esatta architettura della lezione 35, percorri pezzo per pezzo la mappatura dei nomi dei parametri e generi una continuazione di controllo per dimostrare che il caricamento ha funzionato. Nessuna rete, nessun loader di terze parti, nessuna magia opaca.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 30 to 36
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Leggere un file safetensors con la libreria Python `safetensors` e ispezionare nomi e forme dei tensori.
- Mappare ogni nome di parametro preaddestrato su un parametro del modello GPT della lezione 35.
- Gestire le due convenzioni di nomi che differiscono tra i pesi GPT-2 pubblicati e il modello di questo percorso: `wte/wpe/h.N.attn.c_attn/c_proj` e `mlp.c_fc/c_proj` contro i nomi locali `tok_embed/pos_embed/blocks.N.attn.qkv/out_proj` e `mlp.fc1/fc2`.
- Rilevare e rifiutare una forma non corrispondente con un errore chiaro prima di qualsiasi assegnazione di pesi.
- Generare una breve continuazione con i pesi caricati e confermare che i token provengano dalla distribuzione caricata, non da quella inizializzata a caso.

## Il problema

I pesi pubblicati non sono confezionati per la tua architettura. Portano i nomi usati dall'implementazione originale. Il file preaddestrato ha `transformer.h.0.attn.c_attn.weight` di forma `(2304, 768)`; il tuo modello si aspetta `blocks.0.attn.qkv.weight` di forma `(2304, 768)` (che è la stessa matrice con una diversa convenzione di layout) oppure usa `nn.Linear`, che memorizza la matrice trasposta. Lo stesso parametro compare con tre identità sottilmente diverse (nome, forma, layout dei byte) e il loader deve riconciliarle tutte e tre.

Un loader che copia alla cieca mette il tensore giusto nel posto sbagliato e ottieni un modello che genera nonsense. Un loader che rifiuta di copiare quando la forma differisce ma non registra nulla ti lascia a indovinare quale tensore non è arrivato. Il loader di questa lezione è esplicito: ogni assegnazione viene registrata, ogni forma viene controllata e un `LoadReport` riassume riusciti, mancanti e forme non corrispondenti, così puoi leggere cosa è successo.

## Il concetto

```mermaid
flowchart LR
  SF[safetensors file<br/>gpt2-stub.safetensors] --> R[Reader<br/>safe_open]
  R --> N[Parameter name iterator]
  N --> M[Name mapper<br/>pretrained -> local]
  M --> S[Shape check]
  S -- match --> A[Assign tensor<br/>under torch.no_grad]
  S -- mismatch --> E[Log mismatch<br/>do not assign]
  A --> RP[LoadReport]
  E --> RP
  RP --> G[generate<br/>sanity sample]
```

Il mapper dei nomi è solo una funzione da stringa a stringa. Il controllo della forma è un singolo if. L'assegnazione avviene dentro `torch.no_grad()` così l'autograd non tiene traccia del caricamento. Il report contiene l'esito di ogni nome.

### La convenzione di nomi di GPT-2

I pesi GPT-2 pubblicati stanno sotto nomi come questi:

| Nome preaddestrato | Forma | Significato |
|-----------------|-------|---------|
| `wte.weight` | (50257, 768) | Embedding dei token |
| `wpe.weight` | (1024, 768) | Embedding di posizione |
| `h.N.ln_1.weight` | (768,) | Scala del LayerNorm 1 al blocco N |
| `h.N.ln_1.bias` | (768,) | Shift del LayerNorm 1 al blocco N |
| `h.N.attn.c_attn.weight` | (768, 2304) | Peso lineare QKV fuso |
| `h.N.attn.c_attn.bias` | (2304,) | Bias lineare QKV fuso |
| `h.N.attn.c_proj.weight` | (768, 768) | Proiezione di output dell'attenzione |
| `h.N.attn.c_proj.bias` | (768,) | Bias della proiezione di output dell'attenzione |
| `h.N.ln_2.weight` | (768,) | Scala del LayerNorm 2 |
| `h.N.ln_2.bias` | (768,) | Shift del LayerNorm 2 |
| `h.N.mlp.c_fc.weight` | (768, 3072) | Peso fc1 dell'MLP |
| `h.N.mlp.c_fc.bias` | (3072,) | Bias fc1 dell'MLP |
| `h.N.mlp.c_proj.weight` | (3072, 768) | Peso fc2 dell'MLP |
| `h.N.mlp.c_proj.bias` | (768,) | Bias fc2 dell'MLP |
| `ln_f.weight` | (768,) | Scala del LayerNorm finale |
| `ln_f.bias` | (768,) | Shift del LayerNorm finale |

Due sorprese da prevedere. I lineari `c_attn`, `c_proj`, `c_fc` sono memorizzati con la matrice trasposta rispetto a ciò che si aspetta `nn.Linear.weight`. Il loader traspone durante l'assegnazione. La testa LM non è affatto nel file; il modello si affida al weight tying con `wte`, quindi la testa viene impostata tramite alias una volta che `wte` è stato caricato.

### La convenzione di nomi locale

Il modello di questo percorso usa nomi descrittivi:

| Nome locale | Significato |
|------------|---------|
| `tok_embed.weight` | Embedding dei token |
| `pos_embed.weight` | Embedding di posizione |
| `blocks.N.ln1.scale` | Scala del LayerNorm 1 al blocco N |
| `blocks.N.ln1.shift` | Shift del LayerNorm 1 |
| `blocks.N.attn.qkv.weight` | QKV fuso |
| `blocks.N.attn.qkv.bias` | Bias del QKV fuso |
| `blocks.N.attn.out_proj.weight` | Proiezione di output dell'attenzione |
| `blocks.N.attn.out_proj.bias` | Bias della proiezione di output |
| `blocks.N.ln2.scale` | Scala del LayerNorm 2 |
| `blocks.N.ln2.shift` | Shift del LayerNorm 2 |
| `blocks.N.mlp.fc1.weight` | fc1 dell'MLP |
| `blocks.N.mlp.fc1.bias` | Bias fc1 dell'MLP |
| `blocks.N.mlp.fc2.weight` | fc2 dell'MLP |
| `blocks.N.mlp.fc2.bias` | Bias fc2 dell'MLP |
| `final_ln.scale` | Scala del LayerNorm finale |
| `final_ln.shift` | Shift del LayerNorm finale |

La mappatura è una funzione fissa. La lezione la fornisce come un dict che il loader itera.

### La fixture stub

I veri pesi GPT-2 pesano 0.5 GB. La demo non li scarica; alla prima esecuzione genera una piccola fixture safetensors, con l'esatta convenzione di nomi di GPT-2 e forme adatte a un modello da 12 blocchi con d_model 192 invece di 768. La fixture ha la struttura giusta per esercitare ogni percorso di codice del loader. Sostituisci la fixture con il file vero e il loader funziona senza modifiche.

```figure
cc-weight-remap
```

## Costruiscilo

`code/main.py` implementa:

- Una piccola replica del `GPTModel` della lezione 35, così questa lezione è autosufficiente.
- `make_pretrained_to_local(num_layers)`, che espande le voci per layer.
- `load_safetensors(model, path)`, che itera i nomi, li mappa, controlla la forma, traspone i pesi in stile conv1d e assegna sotto `torch.no_grad()`. Restituisce un `LoadReport`.
- `make_stub_safetensors(path, cfg)`, che genera un file fixture con l'esatta convenzione di nomi preaddestrata.
- Una demo che crea `outputs/gpt2-stub.safetensors` alla prima esecuzione, costruisce un modello nuovo, cattura una continuazione generata dall'inizializzazione casuale, carica lo stub, cattura un'altra continuazione, stampa entrambe e verifica che le due siano diverse (il caricamento ha davvero cambiato il modello).

Eseguilo:

```bash
python3 code/main.py
```

Output: il percorso della fixture, un log di caricamento per nome, un riepilogo `LoadReport`, una continuazione prima del caricamento, una continuazione dopo il caricamento e una forma non corrispondente su un singolo tensore volutamente sbagliato iniettato nella fixture, così da esercitare il percorso di fallimento.

## Stack

- `safetensors` per il formato su disco e un lettore in streaming.
- `torch` per il modello e la matematica dell'assegnazione.
- Niente `transformers`, niente `huggingface_hub`, nessuna chiamata di rete.

## Pattern di produzione sul campo

Tre pattern fanno sopravvivere il loader al contatto con pesi che non hai creato tu.

**Valida sempre il file prima di qualsiasi assegnazione.** Apri il file, elenca ogni nome di tensore con il suo dtype e la sua forma, esegui l'intera mappatura con i controlli di forma e solo in caso di successo inizia ad assegnare. I modelli caricati a metà sono macchine di fallimenti silenziosi.

**Registra ogni assegnazione con il nome di origine e il nome di destinazione.** Quando qualcosa non torna, il log ti dice quale tensore è finito dove; l'alternativa è leggere gli hexdump. Il dataclass `LoadReport` di questa lezione tiene traccia delle liste `loaded`, `missing`, `unexpected` e `shape_mismatch` e stampa un riepilogo alla fine.

**La testa LM è un alias di weight tying, non una copia separata.** Impostare `model.lm_head.weight = model.tok_embed.weight` dopo aver caricato `tok_embed` è il pattern canonico. Copiare la matrice di embedding in un nuovo parametro `lm_head.weight` rompe il tying e raddoppia silenziosamente il numero di parametri.

## Usalo

- Il loader funziona con qualsiasi file safetensors che usi la convenzione di nomi preaddestrata. I veri file GPT-2 (small / medium / large / xl) funzionano senza modifiche al codice; cambia solo la configurazione del modello.
- Lo stesso pattern si estende ai pesi di LLaMA, Mistral e Qwen una volta aggiornata la mappa dei nomi. I controlli di forma e il report restano identici.
- La generazione di controllo dopo un caricamento è un test rapido: se i campioni dopo il caricamento somigliano a quelli prima, il caricamento non ha cambiato il modello, il che significa che la mappatura ha mancato in silenzio ogni tensore.

## Esercizi

1. Aggiungi al loader un argomento `dtype` che converte ogni tensore in un dtype di destinazione (`bfloat16`, `float16`, `float32`) durante l'assegnazione. Conferma che un modello `float32` può essere convertito in `bfloat16` e generare ancora.
2. Aggiungi un argomento `expected_layers` che rifiuta di caricare un checkpoint i cui indici `h.N` non corrispondono al `num_layers` del modello.
3. Collega il loader alla funzione di generazione della lezione 35 e produci due campioni affiancati: uno dall'inizializzazione casuale, uno dalla fixture caricata.
4. Aggiungi un percorso di esportazione: scrivi lo stato corrente del modello in un nuovo file safetensors usando la convenzione di nomi preaddestrata. Fai il giro completo con il loader e conferma che il report abbia zero forme non corrispondenti.
5. Estendi `NAME_MAP` per gestire la convenzione di nomi di LLaMA (niente bias, RMSNorm, layout qkv fuso) e riesegui il loader su una fixture LLaMA stub che generi tu.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Mappa dei nomi | "Rimappatura delle chiavi" | La funzione dai nomi dei tensori preaddestrati ai nomi dei parametri locali; di solito un dict letterale con una voce per ogni indice di layer espansa in un ciclo |
| Forma non corrispondente | "Forma sbagliata" | Il tensore preaddestrato esiste con il nome mappato ma le sue dimensioni non coincidono con il parametro locale; il loader rifiuta di assegnare e registra la coppia |
| Trasposizione al caricamento | "Layout Conv1d" | GPT-2 pubblicato memorizza le proiezioni di attenzione e MLP nella trasposta di ciò che nn.Linear si aspetta; il loader traspone durante l'assegnazione |
| Alias di weight tying | "Testa LM condivisa" | Impostare model.lm_head.weight = model.tok_embed.weight in modo che testa ed embedding condividano lo storage; per questo la testa non è nel file |
| Load report | "Riepilogo di copertura" | Un piccolo dataclass che tiene traccia delle liste loaded, missing, unexpected e shape_mismatch; stamparlo è il modo per capire se il caricamento è riuscito |

## Letture consigliate

- Phase 19 lesson 35 per l'architettura che riceve i pesi.
- Phase 19 lesson 36 per il ciclo di addestramento che produce un checkpoint della stessa forma.
- Phase 10 lesson 11 (quantization) per cosa fare con i pesi caricati quando la memoria è poca.
- Phase 10 lesson 13 (building a complete LLM pipeline) per il ciclo di vita completo attorno a caricamento e inferenza.
