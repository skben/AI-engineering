# Instruction Tuning (SFT)

> Un base model predice il token successivo. Tutto qui. Non segue istruzioni, non risponde a domande, non rifiuta richieste dannose. L'SFT è il ponte tra un predittore di token e un assistente utile. Ogni modello con cui hai mai parlato -- Claude, GPT, Llama Chat -- è passato da questo passaggio.

**Type:** Build
**Languages:** Python (with numpy)
**Prerequisites:** Phase 10, Lesson 04 (Pre-Training a Mini GPT)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare il supervised fine-tuning (SFT) che trasforma un base language model in un assistente che segue le istruzioni
- Formattare i dati di addestramento con chat template che usano i ruoli system, user e assistant, e mascherare la loss sui token che non appartengono all'assistant
- Spiegare perché l'SFT è necessario: i base model continuano il testo invece di rispondere alle domande
- Valutare la qualità dell'SFT confrontando le risposte del base model e del modello fine-tuned su un insieme di istruzioni tenuto da parte

## Il problema

Nella Lezione 04 hai addestrato un modello. Sa predire il token successivo data una sequenza. Dagli "The transformer architecture" e potrebbe continuare con "has revolutionized natural language processing." Per un predittore del token successivo è impressionante.

Ora prova questo: dagli "What is the capital of France?" Un base model non risponde "Paris." Continua il pattern. Potrebbe produrre "What is the capital of Germany? What is the capital of Spain?" perché ha imparato da documenti che contengono elenchi di domande. Oppure potrebbe produrre "is a question that many people ask" perché è una continuazione plausibile del token successivo. Il modello non ha il concetto di *rispondere*. Conosce solo il *continuare*.

Questo è il divario tra GPT-3 (base model, rilasciato a giugno 2020) e ChatGPT (instruction-tuned, rilasciato a novembre 2022). Stessa architettura. Stesso pre-training. La differenza sono da 20,000 a 100,000 coppie (istruzione, risposta) curate con cura, che hanno insegnato al modello a seguire il pattern della conversazione.

Stanford Alpaca ha dimostrato che non servono milioni di esempi. A marzo 2023 hanno fatto il fine-tuning di Llama 7B su sole 52,000 coppie istruzione-risposta generate da GPT-3.5. Costo totale: $600. Il risultato è stato un chatbot capace di seguire istruzioni, rispondere a domande e sostenere conversazioni. Non buono come ChatGPT, ma sorprendentemente vicino per $600 e poche ore di addestramento.

Llama 2 Chat di Meta ha usato solo ~27,000 esempi di alta qualità per la fase iniziale di SFT. L'intuizione chiave: la qualità conta più della quantità. 27,000 esempi scritti da annotatori esperti battono 1 milione di esempi rumorosi raccolti da internet.

## Il concetto

### Cosa fa davvero l'SFT

Il Supervised Fine-Tuning continua lo stesso ciclo di addestramento del pre-training -- forward pass, calcolo della loss, backward pass, aggiornamento dei pesi -- ma su un altro tipo di dati. Invece di testo grezzo, ti addestri su conversazioni strutturate:

```json
{
  "system": "You are a helpful assistant.",
  "user": "What is the capital of France?",
  "assistant": "The capital of France is Paris."
}
```

Il modello sa già che Parigi è la capitale della Francia. L'ha imparato durante il pre-training su Wikipedia, manuali e pagine web. L'SFT non insegna al modello nuovi fatti. Gli insegna un nuovo *comportamento*: quando vedi una domanda, produci una risposta. Quando vedi un'istruzione, produci un completamento. Quando vedi una richiesta dannosa, produci un rifiuto.

Pensala così. Il pre-training dà al modello la conoscenza. L'SFT gli dà le buone maniere.

### Formati dei dati

Tre formati dominano il settore. Ognuno codifica la stessa informazione -- chi ha detto cosa -- con delimitatori diversi.

**Formato Alpaca** (Stanford, marzo 2023):

```json
{
  "instruction": "Summarize the following article in 3 sentences.",
  "input": "The European Central Bank raised interest rates...",
  "output": "The ECB increased rates by 25 basis points..."
}
```

Semplice e molto diffuso. Il campo `input` è facoltativo -- molte istruzioni non hanno bisogno di contesto aggiuntivo. Stanford ha rilasciato 52,000 esempi in questo formato, generati da GPT-3.5 per $600. Questo ha dato il via al movimento open-source dell'instruction tuning.

**Formato ShareGPT** (community, 2023):

```json
{
  "conversations": [
    {"from": "system", "value": "You are a helpful assistant."},
    {"from": "human", "value": "What causes tides?"},
    {"from": "gpt", "value": "Tides are caused by the gravitational pull of the Moon..."},
    {"from": "human", "value": "How often do they occur?"},
    {"from": "gpt", "value": "Most coastal areas experience two high tides and two low tides per day..."}
  ]
}
```

Supporta conversazioni a più turni. Il campo "from" usa per convenzione "human" e "gpt", a prescindere dal modello reale. Vicuna è stato addestrato su 70,000 conversazioni ShareGPT, raccolte da trascrizioni di ChatGPT condivise dagli utenti.

**Formato ChatML** (OpenAI, usato da molti modelli open-source):

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
The capital of France is Paris.<|im_end|>
```

Usa token speciali (`<|im_start|>`, `<|im_end|>`) per delimitare i ruoli. Questi token vengono aggiunti al vocabolario del tokenizer durante il fine-tuning. Qwen, Yi e molti altri modelli usano ChatML.

Tutti e tre i formati ottengono lo stesso risultato: dicono al modello "questa è l'istruzione, questa è la risposta, impara questo pattern."

### Perché funziona

Il modello conosce già il linguaggio grazie al pre-training. Ha visto miliardi di esempi di domande seguite da risposte, di istruzioni seguite da completamenti e di conversazioni tra persone. I pattern sono già codificati nei pesi.

L'SFT concentra questa capacità latente. Invece di dover capire dal contesto se deve rispondere a una domanda o continuare un documento, il modello viene addestrato esplicitamente sul pattern della conversazione. Dopo poche migliaia di esempi il modello impara: quando vedi il marcatore del ruolo assistant, produci una risposta utile.

Per questo bastano 27,000 esempi. Non stai insegnando al modello l'inglese. Non gli stai insegnando fatti sul mondo. Gli stai insegnando un solo comportamento semplice: rispondere alle istruzioni. La conoscenza c'era già.

### La loss mascherata

Questo è il dettaglio tecnico più importante dell'SFT, e la maggior parte dei tutorial lo salta.

Durante il pre-training calcoli la loss su ogni token. Il modello impara a predire ogni token successivo della sequenza. Durante l'SFT calcoli la loss solo sui token della *risposta*. I token dell'istruzione sono lì per fare da contesto, ma il modello non viene penalizzato se li "predice" in modo sbagliato.

Perché? Perché non vuoi che il modello impari a *generare* istruzioni. Vuoi che impari a *rispondere alle* istruzioni. Se calcoli la loss sui token dell'istruzione, stai addestrando il modello a predire "What is the capital of France?" come se fosse lui a porre la domanda. Sprechi segnale del gradiente e puoi confondere il modello sul suo ruolo.

In pratica crei una loss mask: 1 per i token della risposta, 0 per i token dell'istruzione. Moltiplichi la loss per token per questa maschera prima di calcolare la media.

```
Tokens:    [SYS] You are helpful [USER] What is the capital? [ASST] Paris is the capital [EOS]
Loss mask:   0    0    0     0      0     0   0  0     0       1     1    1   1     1      1
```

Solo i token dopo `[ASST]` contribuiscono alla loss. Il modello vede l'intera conversazione durante il forward pass (gli serve l'istruzione per produrre la risposta giusta), ma aggiorna i pesi solo in base a quanto bene ha predetto la risposta.

### Iperparametri di addestramento

L'SFT usa iperparametri drasticamente diversi da quelli del pre-training. Non addestri da zero. Stai regolando un modello che già funziona.

| Parametro | Pre-Training (Llama 2 7B) | SFT (Llama 2 Chat) |
|-----------|---------------------------|---------------------|
| Learning rate | 3e-4 (picco) | 2e-5 |
| Epoch | 1 (un solo passaggio sui dati) | 2 |
| Dimensione del batch | 4M token | 64 esempi |
| Passi di warmup | 2,000 | 0-100 |
| Weight decay | 0.1 | 0.0-0.1 |
| Dimensione dei dati | 2T token | 27,000 esempi |

Il learning rate è 15 volte più basso per l'SFT. È fondamentale. Un learning rate alto durante il fine-tuning distrugge la conoscenza pre-addestrata. Il modello "dimentica" ciò che aveva imparato e va in overfitting sul piccolo dataset di fine-tuning. Questo è il catastrophic forgetting.

Due epoch significano che il modello vede ogni esempio di addestramento due volte. Più di 3 epoch su un dataset piccolo portano alla memorizzazione: il modello inizia a riprodurre gli esempi di addestramento parola per parola invece di generalizzare.

### Catastrophic forgetting

Il fine-tuning può distruggere le capacità generali. Se addestri troppo a lungo su dati di instruction-following, il modello perde la capacità di scrivere codice, fare calcoli o produrre testo creativo. Diventa molto bravo nel formato specifico dei suoi dati di addestramento e pessimo in tutto il resto.

Tre contromisure:

1. **Learning rate basso.** Da 1e-5 a 5e-5. Aggiornamenti più piccoli distruggono meno le feature pre-addestrate.

2. **Addestramento breve.** 1-3 epoch. Fermati prima che il modello vada in overfitting.

3. **Mescola dati di pre-training.** Llama 2 Chat ha mescolato una piccola percentuale (2-5%) di dati grezzi di pre-training nel dataset di SFT. Questo "ricorda" al modello le sue capacità generali mentre impara il nuovo comportamento di instruction-following.

### Numeri reali

Il fine-tuning di un modello da 7B su 10,000 coppie di istruzioni di alta qualità richiede circa 1 ora su una singola GPU NVIDIA A100 80GB. Ecco il conto:

- 10,000 esempi x 512 token in media = 5.12M token
- 2 epoch = 10.24M token in totale
- Throughput di una A100 per il fine-tuning di un modello da 7B: ~3,000 token/secondo
- 10.24M / 3,000 = ~3,400 secondi = ~57 minuti

Per il nostro mini GPT (4 layer, 128 dimensioni) l'addestramento è quasi istantaneo. Lo scopo è capire i meccanismi, non la scala.

```mermaid
graph TD
    subgraph SFT["Supervised Fine-Tuning Pipeline"]
        direction TB
        D["Instruction Dataset\n(10K-100K examples)"] --> F["Format into\n(instruction, response) pairs"]
        F --> T["Tokenize with\nchat template"]
        T --> M["Create loss mask\n(1 for response, 0 for instruction)"]
        M --> FW["Forward pass\n(full sequence)"]
        FW --> L["Compute masked loss\n(response tokens only)"]
        L --> BW["Backward pass"]
        BW --> U["Update weights\n(lr=2e-5, 1-3 epochs)"]
    end

    subgraph Base["Base Model\n(pre-trained)"]
        B1["Knows language"]
        B2["Knows facts"]
        B3["No conversation pattern"]
    end

    subgraph Chat["Chat Model\n(after SFT)"]
        C1["Knows language"]
        C2["Knows facts"]
        C3["Follows instructions"]
    end

    Base --> SFT --> Chat

    style D fill:#1a1a2e,stroke:#e94560,color:#fff
    style L fill:#1a1a2e,stroke:#e94560,color:#fff
    style B3 fill:#1a1a2e,stroke:#e94560,color:#fff
    style C3 fill:#1a1a2e,stroke:#51cf66,color:#fff
```

```figure
loss-masking
```

## Costruiscilo

### Passo 1: il dataset di istruzioni

Crea un dataset sintetico di istruzioni. In produzione, aziende come Scale AI e Anthropic impiegano annotatori umani per scriverle. Noi le creiamo in modo programmatico per mostrare il formato.

```python
import numpy as np

INSTRUCTION_DATA = [
    {
        "instruction": "What is the capital of France?",
        "response": "The capital of France is Paris."
    },
    {
        "instruction": "Explain gravity in one sentence.",
        "response": "Gravity is the force that attracts objects with mass toward each other."
    },
    {
        "instruction": "Write a haiku about the ocean.",
        "response": "Waves crash on the shore, salt and foam beneath the sun, endless blue expanse."
    },
    {
        "instruction": "What is 15 multiplied by 7?",
        "response": "15 multiplied by 7 is 105."
    },
    {
        "instruction": "Name three programming languages.",
        "response": "Three programming languages are Python, Rust, and TypeScript."
    },
    {
        "instruction": "Summarize photosynthesis.",
        "response": "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen."
    },
    {
        "instruction": "What year did World War II end?",
        "response": "World War II ended in 1945."
    },
    {
        "instruction": "Define machine learning.",
        "response": "Machine learning is a field where algorithms learn patterns from data to make predictions."
    },
]
```

Otto esempi sono pochissimi. Stanford Alpaca ne ha usati 52,000. Ma i meccanismi sono identici che tu ne abbia 8 o 52,000: tokenizzare, mascherare, calcolare la loss solo sulle risposte.

### Passo 2: tokenizzare con il chat template

Converti le coppie istruzione-risposta in sequenze di token con marcatori di ruolo speciali. I marcatori dicono al modello dove finisce l'istruzione e dove inizia la risposta.

```python
SPECIAL_TOKENS = {
    "INST_START": 253,
    "INST_END": 254,
    "RESP_START": 255,
}


def tokenize_instruction_pair(instruction, response, vocab_size=256):
    inst_tokens = list(instruction.encode("utf-8"))
    resp_tokens = list(response.encode("utf-8"))

    inst_tokens = [min(t, vocab_size - 4) for t in inst_tokens]
    resp_tokens = [min(t, vocab_size - 4) for t in resp_tokens]

    tokens = (
        [SPECIAL_TOKENS["INST_START"]]
        + inst_tokens
        + [SPECIAL_TOKENS["INST_END"]]
        + [SPECIAL_TOKENS["RESP_START"]]
        + resp_tokens
    )

    return tokens


def create_loss_mask(tokens):
    mask = np.zeros(len(tokens), dtype=np.float32)
    in_response = False

    for i, token in enumerate(tokens):
        if token == SPECIAL_TOKENS["RESP_START"]:
            in_response = True
            continue
        if in_response:
            mask[i] = 1.0

    return mask
```

La loss mask è tutta a zero per i token dell'istruzione e tutta a uno per i token della risposta. Il token `RESP_START` riceve a sua volta una maschera pari a 0, perché è un delimitatore e non fa parte del contenuto della risposta.

### Passo 3: cross-entropy mascherata

È la cross-entropy standard, ma moltiplicata per la loss mask. Solo i token della risposta contribuiscono al gradiente.

```python
def masked_cross_entropy_loss(logits, targets, loss_mask):
    batch, seq_len, vocab_size = logits.shape
    logits_flat = logits.reshape(-1, vocab_size)
    targets_flat = targets.reshape(-1)
    mask_flat = loss_mask.reshape(-1)

    max_logits = logits_flat.max(axis=-1, keepdims=True)
    log_softmax = logits_flat - max_logits - np.log(
        np.exp(logits_flat - max_logits).sum(axis=-1, keepdims=True)
    )

    per_token_loss = -log_softmax[np.arange(len(targets_flat)), targets_flat]

    masked_loss = per_token_loss * mask_flat
    num_response_tokens = mask_flat.sum()
    if num_response_tokens == 0:
        return 0.0
    loss = masked_loss.sum() / num_response_tokens

    return loss
```

Il denominatore è `num_response_tokens`, non `seq_len`. Se dividi per la lunghezza totale della sequenza, le istruzioni più lunghe diluiscono il segnale del gradiente. Dividere per il numero di token della risposta assicura lo stesso peso a ogni token della risposta, a prescindere dalla lunghezza dell'istruzione.

### Passo 4: il ciclo di addestramento SFT

Riusa il MiniGPT della Lezione 04. Il ciclo di addestramento è quasi identico a quello del pre-training, ma con la formattazione delle istruzioni e la loss mascherata.

```python
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "04-pre-training-mini-gpt", "code"))
from main import MiniGPT, LayerNorm, FeedForward, MultiHeadAttention, TransformerBlock, Embedding


def sft_train(model, dataset, num_epochs=2, lr=2e-5, seq_len=64):
    formatted_data = []
    for example in dataset:
        tokens = tokenize_instruction_pair(example["instruction"], example["response"])
        mask = create_loss_mask(tokens)
        formatted_data.append((tokens, mask))

    print(f"SFT Training: {len(formatted_data)} examples, {num_epochs} epochs, lr={lr}")
    print(f"Total tokens: {sum(len(t) for t, _ in formatted_data):,}")
    print()

    losses = []

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0

        indices = np.random.permutation(len(formatted_data))

        for idx in indices:
            tokens, mask = formatted_data[idx]

            if len(tokens) < 3:
                continue
            if len(tokens) > seq_len:
                tokens = tokens[:seq_len]
                mask = mask[:seq_len]

            input_ids = np.array(tokens[:-1]).reshape(1, -1)
            target_ids = np.array(tokens[1:]).reshape(1, -1)
            loss_mask = np.array(mask[1:]).reshape(1, -1)

            logits = model.forward(input_ids)
            loss = masked_cross_entropy_loss(logits, target_ids, loss_mask)

            batch_size, s_len, v_size = logits.shape
            probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs = probs / probs.sum(axis=-1, keepdims=True)
            dlogits = probs.copy()
            dlogits[np.arange(batch_size)[:, None], np.arange(s_len), target_ids] -= 1.0

            mask_expanded = loss_mask[:, :, np.newaxis]
            num_resp = loss_mask.sum()
            if num_resp > 0:
                dlogits = dlogits * mask_expanded / num_resp

            for block in model.blocks:
                block.ffn.W1 -= lr * np.random.randn(*block.ffn.W1.shape) * 0.01
                block.ffn.W2 -= lr * np.random.randn(*block.ffn.W2.shape) * 0.01
                block.ffn.b1 -= lr * np.random.randn(*block.ffn.b1.shape) * 0.01
                block.ffn.b2 -= lr * np.random.randn(*block.ffn.b2.shape) * 0.01

            epoch_loss += loss
            num_batches += 1
            losses.append(loss)

        avg_loss = epoch_loss / max(num_batches, 1)
        print(f"Epoch {epoch + 1}/{num_epochs} | Avg Loss: {avg_loss:.4f}")

    return model, losses
```

Il learning rate è 2e-5, come in Llama 2 Chat. Confrontalo con il 3e-4 usato nel pre-training -- 15 volte più piccolo. Il gradiente è mascherato: i token dell'istruzione producono gradiente zero. Solo i token della risposta spingono i pesi.

### Passo 5: confrontare il modello base e quello SFT

Lo scopo dell'SFT è il cambiamento di comportamento. Misuriamolo controllando come il modello risponde a input formattati come istruzioni rispetto alle continuazioni di testo grezzo.

```python
def generate_response(model, prompt_tokens, max_new_tokens=50, temperature=0.8):
    tokens = list(prompt_tokens)
    seq_len = model.embedding.pos_embed.shape[0]

    for _ in range(max_new_tokens):
        context = np.array(tokens[-seq_len:]).reshape(1, -1)
        logits = model.forward(context)
        next_logits = logits[0, -1, :]

        next_logits = next_logits / max(temperature, 1e-8)
        probs = np.exp(next_logits - next_logits.max())
        probs = probs / probs.sum()
        probs = np.clip(probs, 1e-10, 1.0)
        probs = probs / probs.sum()

        next_token = np.random.choice(len(probs), p=probs)
        tokens.append(int(next_token))

    return tokens


def evaluate_instruction_following(model, instructions):
    print("Evaluating instruction following:")
    print("-" * 50)

    for instruction in instructions:
        tokens = (
            [SPECIAL_TOKENS["INST_START"]]
            + [min(t, 252) for t in list(instruction.encode("utf-8"))]
            + [SPECIAL_TOKENS["INST_END"]]
            + [SPECIAL_TOKENS["RESP_START"]]
        )

        output = generate_response(model, tokens, max_new_tokens=30, temperature=0.6)
        response_start = len(tokens)
        response_tokens = output[response_start:]
        response_bytes = bytes([t for t in response_tokens if t < 128])
        response_text = response_bytes.decode("utf-8", errors="replace")

        print(f"  Q: {instruction}")
        print(f"  A: {response_text[:80]}")
        print()
```

Su un modello minuscolo con 8 esempi, le risposte non avranno senso. È normale. Quello che conta è la *struttura*: il modello impara a produrre output dopo il marcatore di risposta, invece di continuare a generare altre istruzioni.

### Passo 6: misurare il catastrophic forgetting

Confronta la capacità del modello di predire il token successivo prima e dopo l'SFT. Se l'SFT danneggia le capacità generali, la loss sul testo grezzo aumenterà.

```python
def measure_forgetting(model, test_text, seq_len=64):
    tokens = np.array(list(test_text.encode("utf-8")[:512]))

    total_loss = 0.0
    num_windows = 0

    for start in range(0, len(tokens) - seq_len - 1, seq_len):
        input_ids = tokens[start:start + seq_len].reshape(1, -1)
        target_ids = tokens[start + 1:start + seq_len + 1].reshape(1, -1)

        logits = model.forward(input_ids)

        batch, s_len, vocab_size = logits.shape
        logits_flat = logits.reshape(-1, vocab_size)
        targets_flat = target_ids.reshape(-1)

        max_logits = logits_flat.max(axis=-1, keepdims=True)
        log_softmax = logits_flat - max_logits - np.log(
            np.exp(logits_flat - max_logits).sum(axis=-1, keepdims=True)
        )

        loss = -log_softmax[np.arange(len(targets_flat)), targets_flat].mean()
        total_loss += loss
        num_windows += 1

    return total_loss / max(num_windows, 1)
```

Nel fine-tuning reale terresti traccia di questa metrica durante tutto l'addestramento. Se la loss sul testo grezzo aumenta di più del 10-15%, il tuo SFT è troppo aggressivo. Abbassa il learning rate o riduci il numero di epoch.

## Usalo

### Demo completa della pipeline SFT

```python
if __name__ == "__main__":
    np.random.seed(42)

    test_text = """The transformer architecture processes sequences through self-attention.
Each layer applies multi-head attention followed by a feedforward network.
Residual connections and layer normalization stabilize deep networks.
The model learns to predict the next token given all previous tokens."""

    print("=" * 70)
    print("INSTRUCTION TUNING (SFT) DEMO")
    print("=" * 70)
    print()

    model = MiniGPT(
        vocab_size=256, embed_dim=128, num_heads=4,
        num_layers=4, max_seq_len=128, ff_dim=512
    )
    print(f"Model: {model.count_parameters():,} parameters")
    print(f"Config: 4 layers, 4 heads, 128 dims (mini GPT from Lesson 04)")
    print()

    print("PRE-SFT: Measuring base model loss on raw text")
    base_loss = measure_forgetting(model, test_text)
    print(f"  Base model loss: {base_loss:.4f}")
    print()

    print("=" * 70)
    print("SFT TRAINING")
    print("=" * 70)

    model, losses = sft_train(
        model, INSTRUCTION_DATA, num_epochs=3, lr=2e-5, seq_len=128
    )

    print()
    print("POST-SFT: Measuring fine-tuned model loss on raw text")
    sft_loss = measure_forgetting(model, test_text)
    print(f"  SFT model loss: {sft_loss:.4f}")
    print(f"  Change: {((sft_loss - base_loss) / base_loss * 100):+.1f}%")
    if abs(sft_loss - base_loss) / base_loss < 0.15:
        print("  Minimal forgetting (< 15% change)")
    else:
        print("  Significant forgetting detected")
    print()

    print("=" * 70)
    print("INSTRUCTION FOLLOWING EVALUATION")
    print("=" * 70)
    print()

    test_instructions = [
        "What is the capital of France?",
        "Name a programming language.",
        "Define gravity.",
    ]
    evaluate_instruction_following(model, test_instructions)

    print("=" * 70)
    print("DATA FORMAT EXAMPLES")
    print("=" * 70)
    print()

    for i, example in enumerate(INSTRUCTION_DATA[:3]):
        tokens = tokenize_instruction_pair(example["instruction"], example["response"])
        mask = create_loss_mask(tokens)
        resp_count = int(mask.sum())
        total_count = len(tokens)
        print(f"  Example {i + 1}: {total_count} tokens, {resp_count} response tokens ({resp_count/total_count:.0%} of sequence)")
        print(f"    Instruction: {example['instruction']}")
        print(f"    Response: {example['response']}")
        print()

    print("=" * 70)
    print("TRAINING LOSS CURVE")
    print("=" * 70)
    print()

    if losses:
        window = max(1, len(losses) // 5)
        for i in range(0, len(losses), window):
            chunk = losses[i:i + window]
            avg = sum(chunk) / len(chunk)
            print(f"  Steps {i:3d}-{i + len(chunk) - 1:3d}: avg loss = {avg:.4f}")
```

## Mettilo in produzione

Questa lezione produce `outputs/prompt-sft-data-curator.md` -- un prompt che ti aiuta a progettare e curare dataset di istruzioni per l'SFT. Data una capacità target (generazione di codice, matematica, conversazione), produce un piano di raccolta dati con specifiche di formato, criteri di qualità e requisiti di diversità.

## Esercizi

1. Aggiungi il supporto al system prompt. Modifica `tokenize_instruction_pair` perché accetti un messaggio di sistema e lo anteponga all'istruzione. Crea 5 esempi con system prompt diversi ("You are a poet", "You are a math tutor") e verifica che il modello veda system prompt diversi durante l'addestramento.

2. Implementa il data mixing. Crea una funzione che prenda un dataset SFT e un corpus di testo grezzo, poi produca batch di addestramento in cui il 5% degli esempi è testo grezzo (senza maschera) e il 95% sono coppie di istruzioni (mascherate). Esegui 3 epoch e confronta le metriche di forgetting con quelle dell'addestramento SFT puro.

3. Costruisci uno scorer della qualità dei dati. Per ogni coppia istruzione-risposta calcola: (a) la lunghezza della risposta in token, (b) il rapporto istruzione-risposta, (c) la diversità del vocabolario (token unici / token totali). Filtra gli esempi con risposta più corta di 10 token o con diversità inferiore a 0.3. Mostra come il filtraggio influisce sulla loss finale.

4. Implementa l'addestramento su conversazioni a più turni. Estendi la tokenizzazione per gestire conversazioni di 3 turni (user-assistant-user-assistant-user-assistant). La loss mask deve coprire tutti e tre i turni dell'assistant. Verifica che la maschera sia corretta stampando l'allineamento token-maschera per un esempio.

5. Confronta i learning rate. Addestra lo stesso modello tre volte con lr=1e-4, lr=2e-5 e lr=1e-6. Traccia le curve di loss. La run con 1e-4 dovrebbe mostrare una discesa iniziale rapida ma una loss finale più alta (overfitting). La run con 1e-6 dovrebbe muoversi appena. La run con 2e-5 dovrebbe essere il punto ottimale.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| SFT | "Fine-tuning sulle conversazioni" | Supervised Fine-Tuning: proseguire l'addestramento su coppie (istruzione, risposta) con la loss calcolata solo sui token della risposta |
| Instruction tuning | "Insegnare al modello a seguire le istruzioni" | Addestrare su coppie istruzione-risposta esplicite perché il base model impari il pattern della conversazione, non nuova conoscenza |
| Loss masking | "Ignorare il prompt" | Azzerare la loss per i token dell'istruzione in modo che i gradienti arrivino solo dalle predizioni dei token della risposta |
| ChatML | "Chat Markup Language" | Un formato a token che usa i delimitatori `<\|im_start\|>` e `<\|im_end\|>` per marcare i ruoli di chi parla nei dati di conversazione |
| Formato Alpaca | "Il formato di Stanford" | Un formato JSON con i campi instruction/input/output, usato per 52K esempi generati da GPT-3.5 che sono costati $600 |
| Catastrophic forgetting | "Il modello diventa più stupido" | Il fine-tuning distrugge le capacità pre-addestrate perché gli aggiornamenti del gradiente sovrascrivono la conoscenza generale con pattern specifici del task |
| Weight tying | "Embedding condivisi" | Usare la stessa matrice per gli embedding dei token in input e per la testa di predizione in output, risparmiando parametri e migliorando la coerenza |
| Chat template | "Come formatti il prompt" | La specifica sequenza di token (marcatori di ruolo, delimitatori) che struttura una conversazione per il modello |

## Letture consigliate

- [Ouyang et al., 2022 -- "Training language models to follow instructions with human feedback" (InstructGPT)](https://arxiv.org/abs/2203.02155) -- il paper che ha introdotto in OpenAI l'instruction tuning + RLHF
- [Taori et al., 2023 -- "Stanford Alpaca: An Instruction-following LLaMA Model"](https://github.com/tatsu-lab/stanford_alpaca) -- 52K esempi di istruzioni per $600, a dimostrazione che l'SFT funziona su dataset piccoli
- [Touvron et al., 2023 -- "Llama 2: Open Foundation and Fine-Tuned Chat Models"](https://arxiv.org/abs/2307.09288) -- la pipeline SFT + RLHF di Meta con 27K esempi di alta qualità
- [Chiang et al., 2023 -- "Vicuna: An Open-Source Chatbot Impressing GPT-4"](https://lmsys.org/blog/2023-03-30-vicuna/) -- addestramento su 70K conversazioni ShareGPT
- [Zhou et al., 2023 -- "LIMA: Less Is More for Alignment"](https://arxiv.org/abs/2305.11206) -- dimostra che 1,000 esempi curati con cura possono eguagliare l'SFT su dataset molto più grandi
