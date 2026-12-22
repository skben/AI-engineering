# CNN e RNN per il testo

> Le convoluzioni imparano gli n-grammi. Le ricorrenze ricordano. Entrambe sono state superate dall'attenzione. Entrambe contano ancora su hardware con risorse limitate.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 3 · 11 (PyTorch Intro), Phase 5 · 03 (Word Embeddings), Phase 4 · 02 (Convolutions from Scratch)
**Time:** ~75 minutes

## Il problema

TF-IDF e Word2Vec producevano vettori piatti che ignoravano l'ordine delle parole. Un classificatore costruito su di essi non sapeva distinguere `dog bites man` da `man bites dog`. A volte il segnale sta nell'ordine delle parole.

Due famiglie di architetture hanno colmato quel vuoto prima dell'arrivo dei transformer.

**Reti convoluzionali per il testo (TextCNN).** Applicano convoluzioni 1D su sequenze di word embedding. Un filtro di larghezza 3 è un rilevatore di trigrammi apprendibile: copre tre parole e produce un punteggio. Impila larghezze diverse (2, 3, 4, 5) per rilevare pattern a più scale. Max-pooling per ottenere una rappresentazione di dimensione fissa. Piatta, parallela, veloce.

**Reti ricorrenti (RNN, LSTM, GRU).** Elaborano i token uno alla volta, mantenendo uno stato nascosto che porta le informazioni in avanti. Sequenziali, dotate di memoria, con lunghezze di input flessibili. Hanno dominato la modellazione di sequenze dal 2014 al 2017, poi è arrivata l'attenzione.

Questa lezione costruisce entrambe, poi nomina il fallimento che ha motivato l'attenzione.

## Il concetto

**TextCNN** (Kim, 2014). I token vengono trasformati in embedding. Una convoluzione 1D di larghezza `k` fa scorrere un filtro su `k`-grammi consecutivi di embedding, producendo una feature map. Il global max-pooling su quella mappa sceglie l'attivazione più forte. Concatena gli output dopo max-pooling di più larghezze di filtro. Dai il risultato a una testa di classificazione.

Perché funziona. Un filtro è un n-gramma apprendibile. Il max-pooling è invariante alla posizione, quindi "not good" attiva la stessa feature all'inizio o a metà di una recensione. Tre larghezze di filtro con 100 filtri ciascuna ti danno 300 rilevatori di n-grammi appresi. L'addestramento è parallelo; nessuna dipendenza sequenziale.

**RNN.** A ogni passo temporale `t`, lo stato nascosto è `h_t = f(W * x_t + U * h_{t-1} + b)`. `W`, `U`, `b` sono condivisi nel tempo. Lo stato nascosto al tempo `T` è un riassunto dell'intero prefisso. Per la classificazione, fai pooling su `h_1 ... h_T` (max, media o ultimo).

Le RNN semplici soffrono di gradienti che svaniscono. L'**LSTM** aggiunge gate che decidono cosa dimenticare, cosa memorizzare e cosa emettere, stabilizzando i gradienti lungo sequenze lunghe. La **GRU** semplifica l'LSTM a due gate; rende in modo simile con meno parametri.

Le **RNN bidirezionali** eseguono una RNN in avanti e un'altra all'indietro, concatenando gli stati nascosti. La rappresentazione di ogni token vede sia il contesto a sinistra sia quello a destra. Essenziali per i compiti di tagging.

```figure
rnn-unroll
```

## Costruiscilo

### Passo 1: TextCNN in PyTorch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, n_classes, filter_widths=(2, 3, 4), n_filters=64, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, n_filters, kernel_size=k)
            for k in filter_widths
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(filter_widths), n_classes)

    def forward(self, token_ids):
        x = self.embed(token_ids).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(x))
            p = F.max_pool1d(c, c.size(2)).squeeze(2)
            pooled.append(p)
        h = torch.cat(pooled, dim=1)
        return self.fc(self.dropout(h))
```

`transpose(1, 2)` trasforma `[batch, seq_len, embed_dim]` in `[batch, embed_dim, seq_len]` perché `nn.Conv1d` tratta l'asse centrale come canali. L'output dopo il pooling ha dimensione fissa indipendentemente dalla lunghezza dell'input.

### Passo 2: classificatore LSTM

```python
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_classes, bidirectional=True, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        factor = 2 if bidirectional else 1
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * factor, n_classes)

    def forward(self, token_ids):
        x = self.embed(token_ids)
        out, _ = self.lstm(x)
        pooled = out.max(dim=1).values
        return self.fc(self.dropout(pooled))
```

Max-pool sulla sequenza, non pooling dell'ultimo stato. Per la classificazione, il max-pooling di solito batte l'uso dell'ultimo stato nascosto, perché le informazioni alla fine di una sequenza lunga tendono a dominare l'ultimo stato.

### Passo 3: la dimostrazione del gradiente che svanisce (intuizione)

Una RNN semplice senza gating non riesce a imparare dipendenze a lungo raggio. Considera un compito giocattolo: predire se il token `A` è comparso in un punto qualsiasi di una sequenza. Se `A` è in posizione 1 e la sequenza è lunga 100 token, il gradiente della loss deve rifluire attraverso 99 moltiplicazioni del peso ricorrente. Se il peso è minore di 1, il gradiente svanisce. Se è maggiore di 1, esplode.

```python
def vanishing_gradient_sim(seq_len, recurrent_weight=0.9):
    import math
    return math.pow(recurrent_weight, seq_len)


# At weight=0.9 over 100 steps:
#   0.9 ^ 100 ≈ 2.7e-5
# The gradient from step 100 to step 1 is effectively zero.
```

Le LSTM risolvono il problema con uno **stato della cella** che attraversa la rete con sole interazioni additive (il forget gate lo scala in modo moltiplicativo, ma i gradienti continuano a scorrere lungo l'"autostrada"). Le GRU fanno qualcosa di simile con meno parametri. Entrambe danno un addestramento stabile su sequenze di oltre 100 passi.

### Passo 4: perché comunque non bastava

Tre problemi sono rimasti anche con le LSTM.

1. **Collo di bottiglia sequenziale.** Addestrare una RNN su una sequenza di lunghezza 1000 richiede 1000 passi seriali di forward/backward. Non si può parallelizzare nel tempo.
2. **Vettore di contesto di dimensione fissa nelle configurazioni encoder-decoder.** Il decoder vede solo lo stato nascosto finale dell'encoder, compresso su tutto l'input. Gli input lunghi perdono dettaglio. La lezione 09 lo tratta direttamente.
3. **Tetto di accuratezza sulle dipendenze distanti.** Le LSTM battono le RNN semplici ma faticano ancora a propagare informazioni specifiche su più di 200 passi.

L'attenzione ha risolto tutti e tre. I transformer hanno abbandonato del tutto la ricorrenza. La lezione 10 è il punto di svolta.

## Usalo

`nn.LSTM`, `nn.GRU` e `nn.Conv1d` di PyTorch sono pronti per la produzione. Il codice di addestramento è standard.

Hugging Face fornisce embedding pre-addestrati che inserisci come layer di input:

```python
from transformers import AutoModel

encoder = AutoModel.from_pretrained("bert-base-uncased")
for param in encoder.parameters():
    param.requires_grad = False


class BertCNN(nn.Module):
    def __init__(self, n_classes, filter_widths=(2, 3, 4), n_filters=64):
        super().__init__()
        self.encoder = encoder
        self.convs = nn.ModuleList([nn.Conv1d(768, n_filters, kernel_size=k) for k in filter_widths])
        self.fc = nn.Linear(n_filters * len(filter_widths), n_classes)

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        x = out.transpose(1, 2)
        pooled = [F.max_pool1d(F.relu(conv(x)), kernel_size=conv(x).size(2)).squeeze(2) for conv in self.convs]
        return self.fc(torch.cat(pooled, dim=1))
```

Checklist "usalo quando si adatta al vincolo".

- **Inferenza edge / on-device.** Una TextCNN con embedding GloVe è 10-100 volte più piccola di un transformer. Se il tuo target di deploy è un telefono, questo è lo stack.
- **Classificazione in streaming / online.** La RNN elabora un token alla volta; i transformer hanno bisogno dell'intera sequenza. Per il testo in arrivo in tempo reale, le LSTM vincono ancora.
- **Modelli minuscoli per le baseline.** Iterazione veloce su un nuovo compito. Addestra una TextCNN in 5 minuti su una CPU.
- **Etichettatura di sequenze con pochi dati.** BiLSTM-CRF (lezione 06) è ancora un'architettura NER di livello produzione per 1k-10k frasi etichettate.

Tutto il resto va a un transformer.

## Mettilo in produzione

Salva come `outputs/prompt-text-encoder-picker.md`:

```markdown
---
name: text-encoder-picker
description: Pick a text encoder architecture for a given constraint set.
phase: 5
lesson: 08
---

Given constraints (task, data volume, latency budget, deploy target, compute budget), output:

1. Encoder architecture: TextCNN, BiLSTM, BiLSTM-CRF, transformer fine-tune, or "use a pretrained transformer as a frozen encoder + small head".
2. Embedding input: random init, GloVe / fastText frozen, or contextualized transformer embeddings.
3. Training recipe in 5 lines: optimizer, learning rate, batch size, epochs, regularization.
4. One monitoring signal. For RNN/CNN models: attention mechanism absence means they miss long-range deps; check per-length accuracy. For transformers: fine-tuning collapse if LR too high; check train loss.

Refuse to recommend fine-tuning a transformer when data is under ~500 labeled examples without showing that a TextCNN / BiLSTM baseline has plateaued. Flag edge deployment as needing architecture-before-everything.
```

## Esercizi

1. **Facile.** Addestra una TextCNN su un dataset giocattolo a 3 classi (i dati li inventi tu). Verifica che le larghezze di filtro (2, 3, 4) battano in media una larghezza singola (3) sull'F1.
2. **Medio.** Implementa max-pool, mean-pool e pooling dell'ultimo stato per il classificatore LSTM. Confrontali su un piccolo dataset; documenta quale pooling vince e formula un'ipotesi sul perché.
3. **Difficile.** Costruisci un tagger NER BiLSTM-CRF (combina la lezione 06 e questa). Addestralo su CoNLL-2003. Confrontalo con la baseline del solo CRF della lezione 06 e con un fine-tuning di BERT. Riporta tempo di addestramento, memoria e F1.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| TextCNN | CNN per il testo | Pila di convoluzioni 1D su word embedding con global max-pool. Kim (2014). |
| RNN | Rete ricorrente | Stato nascosto aggiornato a ogni passo temporale: `h_t = f(W x_t + U h_{t-1})`. |
| LSTM | RNN con gate | Aggiunge gate di input / forget / output + uno stato della cella. Si addestra in modo stabile su sequenze lunghe. |
| GRU | LSTM più semplice | Due gate invece di tre. Accuratezza simile, meno parametri. |
| Bidirectional | Entrambe le direzioni | RNN in avanti + all'indietro concatenate. Ogni token vede entrambi i lati del suo contesto. |
| Vanishing gradient | Il segnale di addestramento muore | La moltiplicazione ripetuta per pesi <1 nelle RNN semplici rende i gradienti dei primi passi di fatto zero. |

## Letture consigliate

- [Kim, Y. (2014). Convolutional Neural Networks for Sentence Classification](https://arxiv.org/abs/1408.5882) — il paper TextCNN. Otto pagine. Leggibile.
- [Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory](https://www.bioinf.jku.at/publications/older/2604.pdf) — il paper LSTM. Inaspettatamente lucido.
- [Olah, C. (2015). Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) — i diagrammi che hanno reso le LSTM accessibili a tutti.
