# Il blocco transformer da zero

> Un blocco è l'unità di ogni LLM decoder moderno. Layer norm, attenzione multi-head, residuo, MLP, residuo. La variante pre-LN si addestra in modo stabile senza warmup. La variante post-LN è quella che il paper originale ha adottato. Questa lezione costruisce entrambe, fianco a fianco, e mostra quale delle due sopravvive a uno stack di 12 layer con i learning rate più comuni.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 30 to 33 (tokenizer, embeddings, attention math, batched data loader)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Costruire in PyTorch un blocco transformer a partire dai quattro pezzi mobili: LayerNorm, attenzione causale multi-head, connessioni residue, MLP position-wise.
- Collocare le LayerNorm in due configurazioni (pre-LN e post-LN) e spiegare perché una si addestra in modo stabile senza warmup.
- Implementare il masking causale dentro l'attenzione multi-head, in modo che il token `i` non possa vedere i token `j > i`.
- Seguire il flusso dei gradienti in entrambe le varianti su uno stack di 12 layer e leggere il risultato senza approssimazioni vaghe.
- Riusare il blocco come unità drop-in quando la lezione successiva assembla un GPT da 124 milioni di parametri.

## Il problema

Un transformer è un blocco ripetuto. Sbaglia il blocco una volta, ripetilo dodici volte e consegni un modello che diverge nella prima epoch, oppure che richiede trucchi di warmup per tutto il resto del cammino. I due modi di fallire che vedrai in questa lezione non sono esotici. Compaiono la prima volta che chi impara impila i blocchi in modo ingenuo. Uno è il layer di attenzione che guarda il futuro. L'altro è la LayerNorm collocata dove non riesce a tenere a freno il segnale residuo in profondità.

La correzione è meccanica, una volta che la si vede. Il blocco ha esattamente due percorsi residui ed esattamente due posizioni di normalizzazione. Scegli le posizioni giuste e il resto dello stack è pura contabilità.

## Il concetto

Ogni blocco transformer solo decoder è una funzione che prende un tensore di forma `(batch, sequence, embedding)` e ne restituisce uno della stessa forma. Dentro, due sotto-layer fanno il lavoro.

```mermaid
flowchart TB
  X[Input embedding<br/>shape B, T, D] --> N1[LayerNorm 1]
  N1 --> MHA[Multi head causal attention]
  MHA --> R1[Add residual]
  X --> R1
  R1 --> N2[LayerNorm 2]
  N2 --> MLP[Position wise MLP<br/>D to 4D to D]
  MLP --> R2[Add residual]
  R1 --> R2
  R2 --> Y[Output, same shape]
```

Questa è la variante pre-LN. La LayerNorm sta dentro il ramo residuo, prima del sotto-layer. La connessione residua porta avanti il segnale non normalizzato.

La variante post-LN sposta la LayerNorm dopo la somma residua.

```mermaid
flowchart TB
  X[Input] --> MHA[Multi head causal attention]
  MHA --> R1[Add residual]
  X --> R1
  R1 --> N1[LayerNorm 1]
  N1 --> MLP[Position wise MLP]
  MLP --> R2[Add residual]
  N1 --> R2
  R2 --> N2[LayerNorm 2]
  N2 --> Y[Output]
```

La forma è identica. Il comportamento in addestramento no. Con la post-LN, il gradiente che torna indietro lungo il percorso residuo deve passare attraverso la LayerNorm. A profondità dodici e con learning rate `3e-4`, quel gradiente si riduce abbastanza in fretta da richiedere una schedule di warmup. La pre-LN lascia il percorso residuo non normalizzato, così i gradienti si propagano in modo pulito fino al layer di embedding. Per questo motivo la pre-LN è la configurazione adottata da GPT-2 in poi.

### Attenzione causale multi-head

Il sotto-layer di attenzione proietta l'input in tre modi, ottenendo i tensori query, key e value. Ciascuno viene rimodellato da `(B, T, D)` a `(B, H, T, D/H)`, dove `H` è il numero di head. La scaled dot product attention calcola `softmax(Q K^T / sqrt(d_k))` per ogni head, maschera il triangolo superiore a meno infinito, applica la maschera tramite la softmax, poi moltiplica per `V`. Le head vengono concatenate di nuovo in un unico tensore `(B, T, D)` e proiettate ancora una volta. La maschera è l'unico pezzo che rende il modello causale. Dimentica la maschera e addestri un modello che bara.

### L'MLP

L'MLP position-wise applica la stessa rete a due layer a ogni token in modo indipendente. La larghezza nascosta è quattro volte la larghezza dell'embedding, l'attivazione è GELU e un dropout segue il secondo lineare. Dentro l'MLP i token non si parlano tra loro. Tutto il mescolamento tra token avviene nell'attenzione.

### Le connessioni residue fanno due cose

Rendono il percorso del gradiente additivo lungo la profondità, il che mantiene la norma del gradiente in scala attraverso dodici layer. Lasciano inoltre che ogni blocco impari un aggiornamento additivo alla rappresentazione corrente, invece di una sostituzione completa. Entrambi gli effetti sono la ragione per cui il blocco scala.

```figure
cc-transformer-block
```

## Costruiscilo

`code/main.py` implementa:

- `class LayerNorm` con scala e shift apprendibili, eps con bias, applicata per ogni vettore di token.
- `class MultiHeadAttention` con `num_heads`, `head_dim = d_model // num_heads`, proiezione QKV fusa, maschera causale registrata, dropout sull'attenzione e sul residuo.
- `class FeedForward` con due layer lineari, attivazione GELU, dropout.
- `class TransformerBlock` con un flag `pre_ln` che alterna tra le due varianti.
- Una demo che costruisce uno stack pre-LN a 6 layer e uno post-LN a 6 layer con input identici e stampa (a) la forma dell'output, (b) la norma del gradiente sull'embedding dopo un backward pass.

Eseguilo:

```bash
python3 code/main.py
```

Output: verifica delle forme su entrambi gli stack, norme dei gradienti affiancate. Il gradiente sull'embedding dello stack pre-LN è di un ordine di grandezza maggiore di quello dello stack post-LN allo stesso learning rate, ed è il segnale empirico che la pre-LN si addestra senza warmup.

## Stack

- `torch` per la matematica dei tensori, l'autograd e l'impalcatura di `nn.Module`.
- Niente `transformers`, niente pesi preaddestrati. Il blocco è implementato a partire dalle primitive.

## Schemi di produzione sul campo

Tre schemi trasformano il blocco da manuale in qualcosa che puoi mettere in produzione.

**Proiezione QKV fusa.** Tre layer lineari separati costano tre lanci di kernel e tre matmul. Un solo layer lineare di larghezza `3 * d_model` fa lo stesso lavoro in un solo lancio, poi divide l'output lungo l'ultimo asse. Il percorso fuso è più veloce su ogni acceleratore e corrisponde a ciò che adottano tutte le implementazioni di riferimento di GPT-2, LLaMA e Mistral.

**Buffer registrato per la maschera causale.** La maschera dipende solo dalla lunghezza massima di contesto. Allocala una volta alla costruzione con `register_buffer`, ritaglia la finestra attiva a ogni forward pass e salta l'allocazione a ogni chiamata. Dimenticarlo trasforma la maschera in un punto caldo dell'allocatore a contesti lunghi.

**Dropout in due posti, non tre.** Il dropout va dopo la softmax dell'attenzione (dropout sull'attenzione) e dopo il secondo lineare dell'MLP (dropout sul residuo). Un dropout sul residuo stesso rompe l'identità additiva che permette al gradiente di fluire in profondità. Alcune delle prime implementazioni sbagliavano e ne pagavano il prezzo con un addestramento fragile.

## Usalo

- Il blocco di questa lezione si inserisce direttamente nell'assemblaggio del GPT nella lezione 35 senza modifiche.
- La variante pre-LN è quella usata da ogni LLM moderno a pesi aperti. La variante post-LN è quella usata dal paper originale sull'attenzione del 2017. Conoscerle entrambe basta per leggere qualsiasi architettura decoder in cui ti imbatterai.
- Sostituisci GELU con SiLU e ottieni l'attivazione della famiglia LLaMA. Sostituisci la LayerNorm con RMSNorm e ottieni la normalizzazione della famiglia LLaMA. Stesso scheletro.

## Esercizi

1. Aggiungi un flag `bias=False` a ogni lineare nel blocco. Gli LLM moderni a pesi aperti vengono distribuiti senza bias nei layer lineari. Misura quanti parametri risparmi in un modello a 12 layer con dimensione 768.
2. Sostituisci `nn.LayerNorm` con una RMSNorm scritta a mano e verifica che la forma dell'output non cambi.
3. Aggiungi un flag che restituisca i pesi di attenzione della prima head come tensore `(B, T, T)`. Traccia il triangolo superiore per confermare che sia zero dopo la softmax.
4. Costruisci un controllo di coerenza che passi un tensore `(2, 16, 384)` con `H=6` attraverso entrambe le varianti e verifichi che gli output del forward siano diversi (per esempio `not torch.allclose`) quando i pesi sono inizializzati in modo identico e il dropout è impostato a zero.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Pre-LN | "Pre norm" | LayerNorm dentro il ramo residuo, prima di ogni sotto-layer; il residuo porta il segnale non normalizzato |
| Post-LN | "Post norm" | LayerNorm dopo la somma residua; ciò che adottava il paper del 2017 e che richiede warmup |
| Maschera causale | "Maschera triangolare" | Il triangolo superiore dei logit di attenzione impostato a meno infinito, così il token i non può leggere il token j quando j è maggiore di i |
| QKV fuso | "Proiezione combinata" | Un lineare di larghezza 3D invece di tre lineari di larghezza D; un kernel, un matmul |
| Residual stream | "Skip connection" | Il tensore non normalizzato che scorre dall'alto al basso attraverso ogni blocco; ciò a cui ogni blocco aggiunge |

## Letture consigliate

- Phase 7 lezione 02 (self-attention da zero) per la matematica dell'attenzione che sta sotto questo blocco.
- Phase 7 lezione 05 (transformer completo) per la versione encoder-decoder dello stesso scheletro.
- Phase 10 lezione 04 (pre-addestramento di un mini GPT) per la procedura di addestramento in cui si inserisce questo blocco.
- Phase 19 lezione 35 (questo percorso), che impila dodici di questi blocchi in un modello GPT.
