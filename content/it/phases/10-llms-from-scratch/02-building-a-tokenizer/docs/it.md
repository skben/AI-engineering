# Costruire un tokenizer da zero

> La Lezione 01 ti ha dato un giocattolo. Questa lezione ti dà un'arma.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 10, Lesson 01 (Tokenizers: BPE, WordPiece, SentencePiece)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Costruire un tokenizer BPE di livello produzione che gestisce Unicode, normalizzazione degli spazi e token speciali
- Implementare il fallback a livello di byte, così il tokenizer può codificare qualsiasi input (emoji, CJK e codice compresi) senza token sconosciuti
- Aggiungere pattern regex di pre-tokenizzazione che dividono il testo ai confini delle parole prima di applicare le merge BPE
- Addestrare un tokenizer personalizzato su un corpus e valutarne il rapporto di compressione rispetto a tiktoken su testo multilingue

## Il problema

Il tuo tokenizer BPE della Lezione 01 funziona su testo inglese. Ora dagli in pasto del giapponese. O delle emoji. O codice Python con tab e spazi mescolati.

Si rompe.

Non perché BPE sia sbagliato, ma perché l'implementazione è incompleta. Un tokenizer di produzione gestisce byte grezzi in qualsiasi codifica, normalizza Unicode prima di dividere, gestisce token speciali che non vengono mai fusi, concatena la pre-tokenizzazione con la suddivisione in subword, e fa tutto questo abbastanza in fretta da non fare da collo di bottiglia a una pipeline di addestramento che elabora 15 trilioni di token.

Il tokenizer di GPT-2 ha 50,257 token. Llama 3 ne ha 128,256. GPT-4 ne ha circa 100,000. Non sono numeri da giocattolo. Le tabelle di merge dietro questi vocabolari sono state addestrate su centinaia di gigabyte di testo, e il meccanismo che le circonda (normalizzazione, pre-tokenizzazione, inserimento dei token speciali, formattazione del chat template) è ciò che separa un tokenizer che gestisce "hello world" da uno che gestisce l'intera internet.

Costruirai quel meccanismo.

## Il concetto

### La pipeline completa

Un tokenizer di produzione non è un singolo algoritmo. È una pipeline di cinque fasi, ognuna delle quali risolve un problema diverso.

```mermaid
graph LR
    A[Raw Text] --> B[Normalize]
    B --> C[Pre-Tokenize]
    C --> D[BPE Merge]
    D --> E[Special Tokens]
    E --> F[Token IDs]

    style A fill:#1a1a2e,stroke:#e94560,color:#fff
    style B fill:#1a1a2e,stroke:#e94560,color:#fff
    style C fill:#1a1a2e,stroke:#e94560,color:#fff
    style D fill:#1a1a2e,stroke:#e94560,color:#fff
    style E fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#1a1a2e,stroke:#e94560,color:#fff
```

Ogni fase ha un compito preciso:

| Fase | Cosa fa | Perché conta |
|-------|-------------|----------------|
| Normalizzazione | Unicode NFKC, minuscole opzionali, rimozione accenti opzionale | La legatura "fi" (U+FB01) diventa "fi" (due caratteri). Senza questo, la stessa parola riceve token diversi. |
| Pre-tokenizzazione | Divide il testo in chunk prima di BPE | Impedisce a BPE di fondere attraverso i confini delle parole. "the cat" non deve mai produrre un token "e c". |
| Merge BPE | Applica le regole di merge apprese alle sequenze di byte | La compressione vera e propria. Trasforma i byte grezzi in token subword. |
| Token speciali | Inserisce [BOS], [EOS], [PAD], marcatori del chat template | Questi token hanno ID fissi. Non partecipano mai alle merge BPE. Il modello ne ha bisogno per la struttura. |
| Mappatura in ID | Converte le stringhe dei token in ID interi | Il modello vede interi, non stringhe. |

### BPE a livello di byte

Il tokenizer della Lezione 01 lavorava sui byte UTF-8. Era la scelta giusta. Ma abbiamo saltato una cosa importante: cosa succede quando quei byte non sono UTF-8 valido?

Il BPE a livello di byte risolve il problema trattando ogni possibile valore di byte (0-255) come un token valido. Il vocabolario di base ha esattamente 256 voci. Qualsiasi file (testo, binario, corrotto) può essere tokenizzato senza produrre un token sconosciuto.

GPT-2 ha aggiunto un trucco: mappare ogni byte su un carattere Unicode stampabile, così il vocabolario resta leggibile. Il byte 0x20 (spazio) diventa il carattere "G" nella loro mappatura. È puramente estetico. All'algoritmo non importa.

La vera forza: il BPE a livello di byte gestisce ogni lingua del pianeta. I caratteri cinesi sono 3 byte UTF-8 ciascuno. Il giapponese può richiedere 3-4 byte. Arabo, devanagari, emoji: sono tutte solo sequenze di byte. L'algoritmo BPE trova pattern in queste sequenze esattamente come li trova nei byte ASCII dell'inglese.

### Pre-tokenizzazione

Prima che BPE tocchi il testo, devi dividerlo in chunk. Questo impedisce all'algoritmo di merge di creare token che attraversano i confini delle parole.

GPT-2 usa un pattern regex per dividere il testo:

```
'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
```

Questo pattern divide sulle contrazioni ("don't" diventa "don" + "'t"), sulle parole con uno spazio iniziale opzionale, sui numeri, sulla punteggiatura e sugli spazi. Lo spazio iniziale resta attaccato alla parola, quindi "the cat" diventa [" the", " cat"], non ["the", " ", "cat"].

Llama usa SentencePiece, che salta del tutto la regex. Tratta il flusso di byte grezzo come un'unica lunga sequenza e lascia che sia l'algoritmo BPE a capire i confini. È più semplice, ma dà a BPE più libertà di creare token a cavallo tra parole.

La scelta conta. La regex di GPT-2 impedisce al tokenizer di imparare che "the" alla fine di una parola e "the" all'inizio della successiva vanno fusi. SentencePiece lo permette, il che a volte produce una compressione più efficiente ma token meno interpretabili.

### Token speciali

Ogni tokenizer di produzione riserva degli ID di token per i marcatori strutturali:

| Token | Scopo | Usato da |
|-------|---------|---------|
| `[BOS]` / `<s>` | Inizio della sequenza | Llama 3, GPT |
| `[EOS]` / `</s>` | Fine della sequenza | Tutti i modelli |
| `[PAD]` | Padding per allineare il batch | BERT, T5 |
| `[UNK]` | Token sconosciuto (il BPE a livello di byte lo elimina) | BERT, WordPiece |
| `<\|im_start\|>` | Inizio del confine di un messaggio di chat | ChatGPT, Qwen |
| `<\|im_end\|>` | Fine del confine di un messaggio di chat | ChatGPT, Qwen |
| `<\|user\|>` | Marcatore del turno dell'utente | Llama 3 |
| `<\|assistant\|>` | Marcatore del turno dell'assistente | Llama 3 |

I token speciali non vengono mai divisi da BPE. Vengono riconosciuti esattamente prima che parta l'algoritmo di merge, sostituiti con il loro ID fisso, e il testo circostante viene tokenizzato normalmente.

### Chat template

È qui che la maggior parte delle persone si confonde e la maggior parte delle implementazioni si rompe.

Quando invii messaggi a un modello di chat, l'API accetta una lista di messaggi:

```
[
  {"role": "system", "content": "You are helpful."},
  {"role": "user", "content": "Hello"},
  {"role": "assistant", "content": "Hi there!"}
]
```

Il modello non vede JSON. Vede una sequenza piatta di token. Il chat template converte i messaggi in quella sequenza piatta usando i token speciali. Ogni modello lo fa in modo diverso:

```
Llama 3:
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are helpful.<|eot_id|><|start_header_id|>user<|end_header_id|>

Hello<|eot_id|><|start_header_id|>assistant<|end_header_id|>

Hi there!<|eot_id|>

ChatGPT:
<|im_start|>system
You are helpful.<|im_end|>
<|im_start|>user
Hello<|im_end|>
<|im_start|>assistant
Hi there!<|im_end|>
```

Sbaglia il template e il modello produce spazzatura. È stato addestrato su un formato esatto. Qualsiasi deviazione (un a capo mancante, un token scambiato, uno spazio in più) porta l'input fuori dalla distribuzione di addestramento.

### Velocità

Python è troppo lento per la tokenizzazione in produzione.

tiktoken (OpenAI) è scritto in Rust con binding Python. Anche HuggingFace tokenizers è in Rust. SentencePiece è in C++. Ottengono accelerazioni di 10-100x rispetto a Python puro.

Per dare un'idea: tokenizzare 15 trilioni di token per il pre-training di Llama 3 a 1 milione di token al secondo (Python veloce) richiederebbe 174 giorni. A 100 milioni di token al secondo (Rust), richiede 1.7 giorni.

Costruisci in Python per capire l'algoritmo. In produzione useresti un'implementazione compilata e toccheresti solo il wrapper Python.

```figure
weight-tying
```

## Costruiscilo

### Passo 1: codifica a livello di byte

Le fondamenta. Converti qualsiasi stringa in una sequenza di byte, mappa ogni byte su un carattere stampabile per la visualizzazione e inverti il processo.

```python
def bytes_to_tokens(text):
    return list(text.encode("utf-8"))

def tokens_to_text(token_bytes):
    return bytes(token_bytes).decode("utf-8", errors="replace")
```

Prova su testo multilingue per vedere il numero di byte:

```python
texts = [
    ("English", "hello"),
    ("Chinese", "你好"),
    ("Emoji", "🔥"),
    ("Mixed", "hello你好🔥"),
]

for label, text in texts:
    b = bytes_to_tokens(text)
    print(f"{label}: {len(text)} chars -> {len(b)} bytes -> {b}")
```

"hello" occupa 5 byte. "你好" occupa 6 byte (3 per carattere). L'emoji del fuoco occupa 4 byte. Al tokenizer a livello di byte non importa di che lingua si tratti. I byte sono byte.

### Passo 2: pre-tokenizer con regex

Dividi il testo in chunk usando il pattern regex di GPT-2. Ogni chunk viene tokenizzato da BPE in modo indipendente.

```python
import re

try:
    import regex
    GPT2_PATTERN = regex.compile(
        r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    )
except ImportError:
    GPT2_PATTERN = re.compile(
        r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
    )

def pre_tokenize(text):
    return [match.group() for match in GPT2_PATTERN.finditer(text)]
```

Il modulo `regex` supporta gli escape delle proprietà Unicode (`\p{L}` per le lettere, `\p{N}` per i numeri). Il modulo `re` della libreria standard no, quindi il fallback costruisce le stesse classi a partire da `\w`: `[^\W\d_]` corrisponde a qualsiasi lettera Unicode e `\d` a qualsiasi cifra Unicode. Per tokenizer multilingue di produzione, installa `regex`.

Provalo:

```python
print(pre_tokenize("Hello, world! Don't stop."))
# ['Hello', ',', ' world', '!', ' Don', "'t", ' stop', '.']
```

Lo spazio iniziale resta attaccato alla parola che lo segue. La prima parola non ha uno spazio davanti, quindi il suo chunk è `Hello`. Le contrazioni si dividono sull'apostrofo. La punteggiatura diventa un chunk a sé. BPE non fonderà mai token attraverso questi confini.

### Passo 3: BPE sulle sequenze di byte

L'algoritmo centrale della Lezione 01, che ora però opera in modo indipendente su chunk già pre-tokenizzati.

```python
from collections import Counter

def get_byte_pairs(chunks):
    pairs = Counter()
    for chunk in chunks:
        byte_seq = list(chunk.encode("utf-8"))
        for i in range(len(byte_seq) - 1):
            pairs[(byte_seq[i], byte_seq[i + 1])] += 1
    return pairs

def apply_merge(byte_seq, pair, new_id):
    merged = []
    i = 0
    while i < len(byte_seq):
        if i < len(byte_seq) - 1 and byte_seq[i] == pair[0] and byte_seq[i + 1] == pair[1]:
            merged.append(new_id)
            i += 2
        else:
            merged.append(byte_seq[i])
            i += 1
    return merged
```

### Passo 4: gestione dei token speciali

I token speciali richiedono un riconoscimento esatto e ID fissi. Saltano del tutto BPE.

```python
class SpecialTokenHandler:
    def __init__(self):
        self.special_tokens = {}
        self.pattern = None

    def add_token(self, token_str, token_id):
        self.special_tokens[token_str] = token_id
        escaped = [re.escape(t) for t in sorted(self.special_tokens.keys(), key=len, reverse=True)]
        self.pattern = re.compile("|".join(escaped))

    def split_with_specials(self, text):
        if not self.pattern:
            return [(text, False)]
        parts = []
        last_end = 0
        for match in self.pattern.finditer(text):
            if match.start() > last_end:
                parts.append((text[last_end:match.start()], False))
            parts.append((match.group(), True))
            last_end = match.end()
        if last_end < len(text):
            parts.append((text[last_end:], False))
        return parts
```

### Passo 5: la classe completa del tokenizer

Concatena tutto: normalizza, dividi sui token speciali, pre-tokenizza, applica le merge BPE, mappa sugli ID.

```python
import unicodedata

class ProductionTokenizer:
    def __init__(self):
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.special_handler = SpecialTokenHandler()
        self.next_id = 256

    def normalize(self, text):
        return unicodedata.normalize("NFKC", text)

    def train(self, text, num_merges):
        text = self.normalize(text)
        chunks = pre_tokenize(text)
        chunk_bytes = [list(chunk.encode("utf-8")) for chunk in chunks]

        for i in range(num_merges):
            pairs = Counter()
            for seq in chunk_bytes:
                for j in range(len(seq) - 1):
                    pairs[(seq[j], seq[j + 1])] += 1
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            new_id = self.next_id
            self.next_id += 1
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            chunk_bytes = [apply_merge(seq, best, new_id) for seq in chunk_bytes]

    def add_special_token(self, token_str):
        token_id = self.next_id
        self.next_id += 1
        self.special_handler.add_token(token_str, token_id)
        self.vocab[token_id] = token_str.encode("utf-8")
        return token_id

    def encode(self, text):
        text = self.normalize(text)
        parts = self.special_handler.split_with_specials(text)
        all_ids = []
        for part_text, is_special in parts:
            if is_special:
                all_ids.append(self.special_handler.special_tokens[part_text])
            else:
                for chunk in pre_tokenize(part_text):
                    byte_seq = list(chunk.encode("utf-8"))
                    for pair, new_id in self.merges.items():
                        byte_seq = apply_merge(byte_seq, pair, new_id)
                    all_ids.extend(byte_seq)
        return all_ids

    def decode(self, ids):
        byte_parts = []
        for token_id in ids:
            if token_id in self.vocab:
                byte_parts.append(self.vocab[token_id])
        return b"".join(byte_parts).decode("utf-8", errors="replace")

    def vocab_size(self):
        return len(self.vocab)
```

### Passo 6: test multilingue

Il vero test. Dagli in pasto inglese, cinese, emoji e codice.

```python
corpus = (
    "The quick brown fox jumps over the lazy dog. "
    "The quick brown fox runs through the forest. "
    "Machine learning models process natural language. "
    "Deep learning transforms how we build software. "
    "def train(model, data): return model.fit(data) "
    "def predict(model, x): return model(x) "
)

tok = ProductionTokenizer()
tok.train(corpus, num_merges=50)

bos = tok.add_special_token("<|begin|>")
eos = tok.add_special_token("<|end|>")

test_texts = [
    "The quick brown fox.",
    "你好世界",
    "Hello 🌍 World",
    "def foo(x): return x + 1",
    f"<|begin|>Hello<|end|>",
]

for text in test_texts:
    ids = tok.encode(text)
    decoded = tok.decode(ids)
    print(f"Input:   {text}")
    print(f"Tokens:  {len(ids)} ids")
    print(f"Decoded: {decoded}")
    print()
```

I caratteri cinesi producono 3 byte ciascuno. L'emoji produce 4 byte. Nessuno di questi manda in crash il tokenizer. Nessuno produce token sconosciuti. Questa è la forza del BPE a livello di byte.

## Usalo

### Confrontare tokenizer reali

Carica i tokenizer veri di Llama 3, GPT-4 e Mistral. Guarda come ognuno gestisce lo stesso paragrafo multilingue.

```python
import tiktoken

gpt4_enc = tiktoken.get_encoding("cl100k_base")

test_paragraph = "Machine learning is powerful. 机器学习很强大。 L'apprentissage automatique est puissant. 🤖💪"

tokens = gpt4_enc.encode(test_paragraph)
pieces = [gpt4_enc.decode([t]) for t in tokens]
print(f"GPT-4 ({len(tokens)} tokens): {pieces}")
```

```python
from transformers import AutoTokenizer

llama_tok = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")
mistral_tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")

for name, tok in [("Llama 3", llama_tok), ("Mistral", mistral_tok)]:
    tokens = tok.encode(test_paragraph)
    pieces = tok.convert_ids_to_tokens(tokens)
    print(f"{name} ({len(tokens)} tokens): {pieces[:20]}...")
```

Vedrai conteggi di token diversi per lo stesso testo. Llama 3, con un vocabolario da 128K, è più aggressivo nel fondere i pattern comuni. GPT-4, con 100K, sta nel mezzo. Mistral, con 32K, produce più token ma ha un layer di embedding più piccolo.

Il compromesso è sempre lo stesso: un vocabolario più grande significa sequenze più corte ma più parametri.

## Mettilo in produzione

Questa lezione produce un prompt per costruire e fare il debug di tokenizer di produzione. Vedi `outputs/prompt-tokenizer-builder.md`.

## Esercizi

1. **Facile:** aggiungi un metodo `get_token_bytes(id)` che mostra i byte grezzi di qualsiasi ID di token. Usalo per ispezionare cosa rappresentano davvero i token fusi più comuni.
2. **Medio:** implementa il pre-tokenizer in stile Llama, che divide su spazi e cifre ma mantiene gli spazi iniziali. Confronta il suo vocabolario con quello dell'approccio regex di GPT-2 sullo stesso corpus.
3. **Difficile:** aggiungi un metodo per il chat template che prende una lista di messaggi `{"role": ..., "content": ...}` e produce la sequenza di token corretta per il formato di chat di Llama 3. Confrontalo con l'implementazione di HuggingFace.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| BPE a livello di byte | "Tokenizer che lavora sui byte" | BPE con un vocabolario di base di 256 valori di byte: gestisce qualsiasi input senza token sconosciuti |
| Pre-tokenizzazione | "Dividere prima di BPE" | Suddivisione basata su regex o regole che impedisce a BPE di fondere attraverso i confini delle parole |
| Normalizzazione NFKC | "Pulizia Unicode" | Decomposizione canonica seguita da composizione di compatibilità: la legatura "fi" diventa "fi", la "A" a larghezza piena diventa "A" |
| Chat template | "Come i messaggi diventano token" | Il formato esatto per convertire una lista di messaggi role/content in una sequenza piatta di token: è specifico del modello e deve corrispondere al formato di addestramento |
| Token speciali | "Token di controllo" | ID di token riservati che saltano BPE ([BOS], [EOS], [PAD], marcatori di chat), riconosciuti esattamente prima delle merge |
| Fertilità | "Token per parola" | Rapporto tra token in uscita e parole in ingresso: 1.3 per l'inglese in GPT-4, 2-3 per il coreano; più è alto, più contesto si spreca |
| tiktoken | "Il tokenizer di OpenAI" | Implementazione BPE in Rust con binding Python: 10-100x più veloce di Python puro |
| Tabella di merge | "Il vocabolario" | Lista ordinata delle merge di coppie di byte apprese durante l'addestramento: è questa la conoscenza appresa dal tokenizer |

## Letture consigliate

- [Sorgente di OpenAI tiktoken](https://github.com/openai/tiktoken): implementazione BPE in Rust usata da GPT-3.5/4
- [HuggingFace tokenizers](https://github.com/huggingface/tokenizers): libreria di tokenizer in Rust che supporta BPE, WordPiece, Unigram
- [Paper di Llama 3 (Meta, 2024)](https://arxiv.org/abs/2407.21783): dettagli sul vocabolario da 128K e sull'addestramento del tokenizer
- [SentencePiece (Kudo & Richardson, 2018)](https://arxiv.org/abs/1808.06226): tokenizzazione indipendente dalla lingua
- [Sorgente del tokenizer di GPT-2](https://github.com/openai/gpt-2/blob/master/src/encoder.py): la mappatura originale da byte a Unicode
