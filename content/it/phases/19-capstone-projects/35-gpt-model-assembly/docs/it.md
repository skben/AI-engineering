# Assemblaggio del modello GPT

> Dodici blocchi impilati, un embedding dei token, un embedding di posizione appreso, un LayerNorm finale e una testa del modello linguistico con pesi condivisi. Questo è l'intero modello GPT da 124 milioni di parametri. In questa lezione assembli i pezzi in una classe funzionante, conti i parametri per confermare che il modello corrisponda alla forma di riferimento da 124M e generi testo con campionamento multinomiale, temperature e top-k.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 30 to 34
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Assemblare il blocco transformer della lezione 34 in un modello GPT completo: embedding dei token, embedding di posizione, N blocchi, LayerNorm finale, testa del modello linguistico.
- Riprodurre la configurazione da 124 milioni di parametri: vocabolario 50257, contesto 1024, embedding 768, dodici head, dodici layer.
- Legare i pesi della testa del modello linguistico all'embedding dei token e spiegare perché a questa scala si risparmiano ~38 milioni di parametri.
- Generare testo da un prompt con campionamento multinomiale, scaling della temperature e troncamento top-k, mantenendo la lunghezza del contesto con una finestra scorrevole.
- Misurare il numero di parametri e il costo del forward pass rispetto al target di 124M.

## Il problema

Un blocco transformer da solo non fa nulla. Devi trasformare gli id dei token in vettori, aggiungere l'informazione posizionale, farli passare attraverso lo stack e proiettare di nuovo sui logit del vocabolario. Se salti uno qualsiasi di questi quattro passaggi, il modello non riesce a fare il forward, perde l'informazione di posizione oppure non riesce a "parlare".

Conta anche la forma del modello. Il riferimento GPT-2 small ha 124 milioni di parametri esattamente con la configurazione qui sopra. I numeri non sono magia. Vocabolario 50257 per embedding 768 è la tabella dei token. Posizione 1024 per 768 è la tabella delle posizioni. Dodici blocchi da circa 7 milioni di parametri ciascuno fanno 84 milioni. La testa finale riusa la tabella dei token tramite weight tying. Somma i pezzi e arrivi a 124 milioni. Se costruisci un modello il cui numero di parametri non coincide con il riferimento, hai collegato qualcosa nel modo sbagliato.

## Il concetto

```mermaid
flowchart TB
  T[Token ids<br/>shape B, T] --> E[Token embedding<br/>50257, 768]
  T --> P[Position lookup<br/>0 to T-1]
  P --> PE[Position embedding<br/>1024, 768]
  E --> A[Add]
  PE --> A
  A --> D[Embedding dropout]
  D --> B1[Block 1]
  B1 --> B2[Block 2]
  B2 --> Bk[...]
  Bk --> B12[Block 12]
  B12 --> L[Final LayerNorm]
  L --> H[LM head<br/>tied to token embedding]
  H --> O[Logits<br/>shape B, T, 50257]
```

Gli id dei token diventano vettori di token. Gli id di posizione diventano vettori di posizione. I due vengono sommati e mandati nello stack. Il LayerNorm finale è l'unico pezzo fuori dai blocchi che sopravvive in ogni variante moderna. La testa LM riusa la matrice di embedding dei token: è questo che significa weight tying.

### Weight tying

L'embedding dei token ha forma `(vocab, d_model)`. La testa del modello linguistico deve proiettare da `d_model` di nuovo a `vocab`. Le due matrici sono una la trasposta dell'altra. Legarle significa letteralmente usare due volte lo stesso tensore di parametri. Con vocab 50257 e d_model 768, la matrice ha 38 milioni di parametri. Senza tying la paghi due volte. Con il tying la paghi una volta sola e ottieni anche un segnale di gradiente leggermente più pulito, perché embedding e testa si aggiornano insieme.

### L'embedding di posizione è appreso, non sinusoidale

GPT-2 usa un embedding di posizione appreso. La tabella delle posizioni è un unico tensore di parametri di forma `(1024, 768)`. A ogni forward il modello cerca le posizioni da 0 a T-1 e somma il risultato all'embedding dei token. È lo schema di posizione più semplice (RoPE, ALiBi e il relative bias di T5 sono le alternative) ed è quello usato dal riferimento 124M.

### Generazione: temperature, top-k, multinomiale

La generazione è autoregressiva. A ogni passo il modello restituisce i logit sull'intero vocabolario per ogni posizione. Prendi solo l'ultima posizione, dividi per la temperature, se vuoi mascheri a meno infinito tutti i logit tranne i primi k, applichi la softmax per ottenere le probabilità e campioni un token dalla distribuzione risultante.

```mermaid
flowchart LR
  P[Prompt tokens] --> M[Model forward]
  M --> Last[Take last position logits]
  Last --> T[Divide by temperature]
  T --> K[Mask to top k]
  K --> S[Softmax]
  S --> MN[Multinomial sample]
  MN --> A[Append to context]
  A --> Slide[Slide context if > ctx_len]
  Slide --> M
```

Tre manopole, tre comportamenti diversi. Una temperature vicina a zero collassa sul greedy. Una temperature pari a uno corrisponde alla distribuzione naturale del modello. Top-k uguale a uno è greedy. Top-k uguale a quaranta taglia la coda lunga. Le combinazioni contano: la prossima lezione sull'addestramento usa la generazione come segnale qualitativo di valutazione.

```figure
cc-gpt-assembly
```

## Costruiscilo

`code/main.py` implementa:

- `class GPTConfig`, un dataclass con i default da 124M: `vocab_size=50257`, `context_length=1024`, `d_model=768`, `num_heads=12`, `num_layers=12`, `mlp_expansion=4`, `dropout=0.1`, `use_bias=True`, `weight_tying=True`.
- `class GPTModel` con embedding dei token, embedding di posizione, dropout sull'embedding, dodici `TransformerBlock`, LayerNorm finale e un `lm_head` legato all'embedding dei token quando il flag è attivo.
- Un helper `count_parameters` che restituisce il numero di parametri unici (così il weight tying viene rispettato nel conteggio).
- Una funzione `generate` che gestisce temperature, top-k, campionamento multinomiale e contesto a finestra scorrevole.
- Una demo che costruisce il modello, stampa il numero di parametri accanto al riferimento da 124M e genera una breve sequenza da un prompt fisso per mostrare la pipeline end to end.

Eseguilo:

```bash
python3 code/main.py
```

Output: il numero di parametri accanto al riferimento da 124M, gli id dei token generati da un prompt fisso e la conferma che testa LM ed embedding dei token condividono lo storage quando il tying è attivo.

Per tenere veloce la demo, lo script esegue anche end to end una configurazione minuscola (`d_model=64`, `num_layers=2`) e stampa la sequenza di token generata. La configurazione da 124M viene costruita, ma di essa si esercitano solo il conteggio dei parametri e un forward pass.

## Stack

- `torch` per la matematica dei tensori, l'autograd e l'impianto dei moduli.
- `code/main.py` reimplementa localmente lo stesso schema di blocco della lezione 34.

## Pattern di produzione sul campo

Tre pattern fanno la differenza tra un modello che gira e un modello che va in produzione.

**Inizializza in piccolo le proiezioni residue.** La proiezione di output dell'attenzione e il secondo lineare dell'MLP alimentano direttamente una somma residua. Se li inizializzi con la stessa deviazione standard di tutti gli altri lineari, il residual stream cresce con la profondità e spinge il LayerNorm finale in un regime "caldo". Scala la std di queste due proiezioni per `1 / sqrt(2 * num_layers)`: il residual stream resta in un intervallo sensato lungo dodici layer.

**Metti in cache il tensore degli id di posizione, non ricalcolarlo.** `torch.arange(T)` alloca memoria nuova a ogni forward. Allocalo una volta in `__init__` per il contesto massimo, prendi le prime T voci a ogni chiamata e salta il giro dell'allocatore.

**Lega i pesi a livello di parametro, non copiandoli.** Impostare `lm_head.weight = token_embedding.weight` condivide il tensore; copiare no. L'optimizer deve aggiornare un solo parametro e il grafo di autograd deve fare una sola accumulazione. Se copi, la testa si allontana dall'embedding e il weight tying non ti dà nulla.

## Usalo

- La classe del modello in questa lezione ha la stessa forma di quella che la prossima lezione addestra.
- Sostituendo l'embedding di posizione appreso con RoPE ottieni la famiglia LLaMA senza toccare il blocco né la testa.
- Sostituendo GELU con SiLU e LayerNorm con RMSNorm ottieni le altre modifiche della famiglia LLaMA.
- La funzione di generazione funziona con qualsiasi sorgente di logit, non solo con questo modello. Puoi prendere i logit da un file GPT-2 preaddestrato nella lezione 37 e riusare lo stesso ciclo di generazione.

## Esercizi

1. Slega la testa LM dall'embedding dei token e ricontrolla i parametri. Verifica che la differenza sia 50257 per 768 = 38 milioni.
2. Sostituisci l'embedding di posizione appreso con una tabella sinusoidale calcolata alla costruzione. Conferma che il modello fa ancora il forward e che il numero di parametri scende di 786,432.
3. Aggiungi alla generazione un flag `greedy=True` che salta il campionamento e sceglie l'argmax. Conferma che la sequenza è deterministica tra un'esecuzione e l'altra.
4. Aggiungi una manopola `repetition_penalty` che divide per una costante il logit di ogni token presente nel prompt o nella cronologia generata, prima della softmax. Mostra su un prompt fisso che valori sopra uno riducono il numero di ripetizioni nell'output.
5. Aggiungi il campionamento `top_p` (nucleus) accanto a `top_k`. Un controllo di due righe: la somma delle probabilità dei token mantenuti deve superare `top_p`.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Weight tying | "Embedding legati" | La testa LM e l'embedding dei token condividono lo stesso tensore di parametri; fa risparmiare vocab per d_model parametri e corrisponde al riferimento GPT-2 |
| Embedding di posizione | "Posizioni apprese" | Una tabella separata di forma (lunghezza del contesto, d_model) sommata ai vettori dei token; appresa end to end |
| Contesto a finestra scorrevole | "Tetto del contesto" | Quando prompt più token generati superano la lunghezza del contesto, scarta i token più vecchi in modo che la finestra attiva ci stia |
| Campionamento top-k | "Troncamento a K" | Mantieni i K logit con i valori più alti, maschera il resto a meno infinito, applica la softmax sul resto |
| Temperature | "Temperatura di campionamento" | Dividi i logit per T prima della softmax; T minore di 1 rende la distribuzione più netta, T uguale a 1 mantiene la distribuzione naturale, T maggiore di 1 la appiattisce |

## Letture consigliate

- Phase 19 lesson 34 per il blocco che questo modello impila.
- Phase 19 lesson 36 per il ciclo di addestramento che guida questo modello con la loss di cross entropy.
- Phase 19 lesson 37 per caricare i pesi GPT-2 preaddestrati in questa esatta architettura.
- Phase 7 lesson 07 (GPT causal language modeling) per la matematica della predizione del token successivo.
- Phase 10 lesson 04 (pre training mini GPT) per la procedura di addestramento originale sulla stessa architettura.
