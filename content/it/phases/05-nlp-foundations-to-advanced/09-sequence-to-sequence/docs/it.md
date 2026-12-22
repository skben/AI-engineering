# Modelli sequence-to-sequence

> Due RNN che fingono di essere un traduttore. Il collo di bottiglia in cui sbattono è il motivo per cui esiste l'attenzione.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 08 (CNNs + RNNs for Text), Phase 3 · 11 (PyTorch Intro)
**Time:** ~75 minutes

## Il problema

La classificazione mappa una sequenza di lunghezza variabile su una singola etichetta. La traduzione mappa una sequenza di lunghezza variabile su un'altra sequenza di lunghezza variabile. Input e output vivono in vocabolari diversi, magari in lingue diverse, senza alcuna garanzia di parità di lunghezza.

L'architettura seq2seq (Sutskever, Vinyals, Le, 2014) ha risolto il problema con una ricetta volutamente semplice. Due RNN. Una legge la frase sorgente e produce un vettore di contesto di dimensione fissa. L'altra legge quel vettore e genera la frase di destinazione token per token. Lo stesso codice che hai scritto per la lezione 08, incollato in un altro modo.

Vale la pena studiarla per due ragioni. Primo, il collo di bottiglia del vettore di contesto è il fallimento più utile dal punto di vista didattico in tutto l'NLP. Motiva tutto ciò in cui attenzione e transformer sono bravi. Secondo, la ricetta di addestramento (teacher forcing, scheduled sampling, beam search in inferenza) vale ancora per ogni sistema di generazione moderno, LLM compresi.

## Il concetto

**Encoder.** Una RNN che legge la frase sorgente. Il suo stato nascosto finale è il **vettore di contesto** — un riassunto di dimensione fissa dell'intero input. Non si perde nulla tranne la sorgente, in teoria.

**Decoder.** Un'altra RNN inizializzata dal vettore di contesto. A ogni passo prende in input il token generato in precedenza e produce una distribuzione sul vocabolario di destinazione. Campiona o usa l'argmax per scegliere il token successivo. Reinseriscilo. Ripeti finché non viene prodotto un token `<EOS>` o si raggiunge la lunghezza massima.

**Addestramento:** loss di cross-entropy a ogni passo del decoder, sommata sulla sequenza. Backprop through time standard attraverso entrambe le reti.

**Teacher forcing.** Durante l'addestramento, l'input del decoder al passo `t` è il token *ground-truth* in posizione `t-1`, non la predizione precedente del decoder stesso. Questo stabilizza l'addestramento; senza, gli errori iniziali si propagano a cascata e il modello non impara mai. In inferenza devi usare le predizioni del modello, quindi c'è sempre un divario di distribuzione tra addestramento e inferenza. Questo divario si chiama **exposure bias**.

**Il collo di bottiglia.** Tutto ciò che l'encoder ha imparato sulla sorgente dev'essere compresso in quell'unico vettore di contesto. Le frasi lunghe perdono dettaglio. Le parole rare si sfocano. Il riordino (chat noir vs. black cat) dev'essere memorizzato, non calcolato.

L'attenzione (lezione 10) lo risolve lasciando che il decoder guardi *ogni* stato nascosto dell'encoder, non solo l'ultimo. È tutta lì la proposta.

```figure
lstm-gates
```

## Costruiscilo

### Passo 1: un encoder

```python
import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, src_vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embed = nn.Embedding(src_vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)

    def forward(self, src):
        e = self.embed(src)
        outputs, hidden = self.gru(e)
        return outputs, hidden
```

`outputs` ha forma `[batch, seq_len, hidden_dim]` — uno stato nascosto per ogni posizione dell'input. `hidden` ha forma `[1, batch, hidden_dim]` — l'ultimo passo. La lezione 08 diceva "fai pooling sugli output per la classificazione." Qui teniamo l'ultimo stato nascosto come vettore di contesto e ignoriamo gli output per passo.

### Passo 2: un decoder

```python
class Decoder(nn.Module):
    def __init__(self, tgt_vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embed = nn.Embedding(tgt_vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, tgt_vocab_size)

    def forward(self, token, hidden):
        e = self.embed(token)
        out, hidden = self.gru(e, hidden)
        logits = self.fc(out)
        return logits, hidden
```

Il decoder viene chiamato un passo alla volta. Input: un batch di singoli token e lo stato nascosto corrente. Output: i logit sul vocabolario per il token successivo e lo stato nascosto aggiornato.

### Passo 3: ciclo di addestramento con teacher forcing

```python
def train_batch(encoder, decoder, src, tgt, bos_id, optimizer, teacher_forcing_ratio=0.9):
    optimizer.zero_grad()
    _, hidden = encoder(src)
    batch_size, tgt_len = tgt.shape
    input_token = torch.full((batch_size, 1), bos_id, dtype=torch.long)
    loss = 0.0
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    for t in range(tgt_len):
        logits, hidden = decoder(input_token, hidden)
        step_loss = loss_fn(logits.squeeze(1), tgt[:, t])
        loss += step_loss
        use_teacher = torch.rand(1).item() < teacher_forcing_ratio
        if use_teacher:
            input_token = tgt[:, t].unsqueeze(1)
        else:
            input_token = logits.argmax(dim=-1)

    loss.backward()
    optimizer.step()
    return loss.item() / tgt_len
```

Due parametri da nominare. `ignore_index=0` salta la loss sui token di padding. `teacher_forcing_ratio` è la probabilità di usare il token vero invece della predizione del modello a ogni passo. Parti da 1.0 (teacher forcing completo) e riduci gradualmente fino a ~0.5 durante l'addestramento per chiudere il divario di exposure bias.

### Passo 4: ciclo di inferenza (greedy)

```python
@torch.no_grad()
def greedy_decode(encoder, decoder, src, bos_id, eos_id, max_len=50):
    _, hidden = encoder(src)
    batch_size = src.shape[0]
    input_token = torch.full((batch_size, 1), bos_id, dtype=torch.long)
    output_ids = []
    for _ in range(max_len):
        logits, hidden = decoder(input_token, hidden)
        next_token = logits.argmax(dim=-1)
        output_ids.append(next_token)
        input_token = next_token
        if (next_token == eos_id).all():
            break
    return torch.cat(output_ids, dim=1)
```

La decodifica greedy sceglie a ogni passo il token a probabilità più alta. Può andare fuori strada: una volta scelto un token, non puoi più rimangiartelo. La **beam search** tiene vive le prime `k` sequenze parziali e alla fine sceglie quella completa col punteggio più alto. Un'ampiezza del beam di 3-5 è lo standard.

### Passo 5: il collo di bottiglia, dimostrato

Addestra il modello su un compito giocattolo di copia: sorgente `[a, b, c, d, e]`, destinazione `[a, b, c, d, e]`. Aumenta la lunghezza della sequenza. Osserva l'accuratezza.

```
seq_len=5   copy accuracy: 98%
seq_len=10  copy accuracy: 91%
seq_len=20  copy accuracy: 62%
seq_len=40  copy accuracy: 23%
```

Un singolo stato nascosto di GRU non può memorizzare senza perdite un input di 40 token. L'informazione è presente a ogni passo dell'encoder, ma il decoder vede solo l'ultimo stato. L'attenzione lo risolve direttamente.

## Usalo

PyTorch ha `nn.Transformer` e template seq2seq basati su `nn.LSTM`. La libreria `transformers` di Hugging Face include modelli encoder-decoder completi (BART, T5, mBART, NLLB) addestrati su miliardi di token.

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tok = AutoTokenizer.from_pretrained("facebook/bart-base")
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-base")

src = tok("Translate this to French: Hello, how are you?", return_tensors="pt")
out = model.generate(**src, max_new_tokens=50, num_beams=4)
print(tok.decode(out[0], skip_special_tokens=True))
```

Gli encoder-decoder moderni hanno abbandonato le RNN a favore dei transformer. La forma generale (encoder, decoder, generazione token per token) è identica a quella del paper seq2seq del 2014. Il meccanismo dentro ogni blocco è diverso.

### Quando ricorrere ancora al seq2seq basato su RNN

Quasi mai, per i progetti nuovi. Eccezioni specifiche:

- Traduzione in streaming in cui consumi l'input un token alla volta con memoria limitata.
- Generazione di testo on-device in cui il costo di memoria del transformer è proibitivo.
- Didattica. Capire il collo di bottiglia dell'encoder-decoder è la via più rapida per capire perché hanno vinto i transformer.

### Exposure bias e le sue mitigazioni

- **Scheduled sampling.** Riduci gradualmente il rapporto di teacher forcing durante l'addestramento, così il modello impara a riprendersi dai propri errori.
- **Minimum risk training.** Addestra sul punteggio BLEU a livello di frase invece che sulla cross-entropy a livello di token. Più vicino a ciò che vuoi davvero.
- **Fine-tuning con apprendimento per rinforzo.** Premia il generatore di sequenze con una metrica. Usato nell'RLHF dei moderni LLM.

Tutte e tre valgono ancora per la generazione basata su transformer.

## Mettilo in produzione

Salva come `outputs/prompt-seq2seq-design.md`:

```markdown
---
name: seq2seq-design
description: Design a sequence-to-sequence pipeline for a given task.
phase: 5
lesson: 09
---

Given a task (translation, summarization, paraphrase, question rewrite), output:

1. Architecture. Pretrained transformer encoder-decoder (BART, T5, mBART, NLLB) is the default. RNN-based seq2seq only for specific constraints.
2. Starting checkpoint. Name it (`facebook/bart-base`, `google/flan-t5-base`, `facebook/nllb-200-distilled-600M`). Match the checkpoint to task and language coverage.
3. Decoding strategy. Greedy for deterministic output, beam search (width 4-5) for quality, sampling with temperature for diversity. One sentence justification.
4. One failure mode to verify before shipping. Exposure bias manifests as generation drift on longer outputs; sample 20 outputs at the 90th-percentile length and eyeball.

Refuse to recommend training a seq2seq from scratch for under a million parallel examples. Flag any pipeline that uses greedy decoding for user-facing content as fragile (greedy repeats and loops).
```

## Esercizi

1. **Facile.** Implementa il compito giocattolo di copia. Addestra un seq2seq GRU su coppie input-output in cui la destinazione è uguale alla sorgente. Misura l'accuratezza con lunghezze 5, 10, 20. Riproduci il collo di bottiglia.
2. **Medio.** Aggiungi la decodifica beam search con ampiezza 3. Misura il BLEU su un piccolo corpus parallelo rispetto alla greedy. Documenta dove la beam search vince (di solito negli ultimi token) e dove non fa differenza.
3. **Difficile.** Fai fine-tuning di `facebook/bart-base` su un dataset di parafrasi da 10k coppie. Confronta l'output beam-4 del modello sottoposto a fine-tuning con quello del modello base su input di test. Riporta il BLEU e scegli 10 esempi qualitativi.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Encoder | La RNN di input | Legge la sorgente. Produce stati nascosti per passo e un vettore di contesto finale. |
| Decoder | La RNN di output | Inizializzato dal vettore di contesto. Genera i token di destinazione uno alla volta. |
| Context vector | Il riassunto | Stato nascosto finale dell'encoder. Dimensione fissa. Il collo di bottiglia che l'attenzione risolve. |
| Teacher forcing | Usare i token veri | Fornisce il token precedente ground-truth in fase di addestramento. Stabilizza l'apprendimento. |
| Exposure bias | Divario addestramento/test | Un modello addestrato su token veri non si è mai esercitato a riprendersi dai propri errori. |
| Beam search | Decodifica migliore | Tiene vive le prime k sequenze parziali a ogni passo invece di scegliere in modo greedy. |

## Letture consigliate

- [Sutskever, Vinyals, Le (2014). Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215) — il paper seq2seq originale. Quattro pagine.
- [Cho et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078) — ha introdotto la GRU e l'impostazione encoder-decoder.
- [Bahdanau, Cho, Bengio (2014). Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) — il paper sull'attenzione. Da leggere subito dopo questa lezione.
- [PyTorch NLP from Scratch tutorial](https://pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html) — codice seq2seq + attenzione da costruire.
