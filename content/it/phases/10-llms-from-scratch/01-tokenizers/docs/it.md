# Tokenizer: BPE, WordPiece, SentencePiece

> Un tokenizer trasforma il testo negli interi che un modello linguistico legge, e decide se quegli interi portano significato o lo sprecano. Un tokenizer BPE parte da singoli caratteri o byte e unisce ripetutamente la coppia adiacente più frequente, finché il vocabolario raggiunge la dimensione obiettivo. In questa lezione implementi BPE da zero, scrivi come esercizio la regola di merge di WordPiece e scopri come la tokenizzazione Unigram pota un vocabolario invece di unirlo.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 05 (NLP Foundations)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare la tokenizzazione BPE da zero, scrivere come esercizio la regola di merge di WordPiece e confrontare entrambi con Unigram, che pota un vocabolario invece di unirlo
- Spiegare come la dimensione del vocabolario influisce sull'efficienza del modello: troppo piccolo crea sequenze lunghe, troppo grande spreca parametri di embedding
- Analizzare gli artefatti di tokenizzazione tra lingue e codice, individuando dove specifici tokenizer si rompono
- Usare le librerie tiktoken e sentencepiece per tokenizzare testo e ispezionare gli ID dei token risultanti

## Il problema

Il tuo LLM non legge l'inglese. Non legge nessuna lingua. Legge numeri.

Il divario fra "Hello, world!" e [15496, 11, 995, 0] è il tokenizer. Ogni parola, ogni spazio, ogni segno di punteggiatura deve essere convertito in un intero prima che un modello possa elaborarlo. Questa conversione non è neutra. Incorpora nel modello assunzioni che non si possono più disfare.

Se la sbagli, il tuo modello spreca capacità codificando parole comuni con più token. "unfortunately" diventa quattro token invece di uno. La tua finestra di contesto da 128K si è appena ridotta del 75% per un testo ricco di parole polisillabiche. Se la azzecchi, la stessa finestra di contesto contiene il doppio del significato. La differenza fra «questo modello gestisce bene il codice» e «questo modello si strozza su Python» spesso dipende da come è stato addestrato il tokenizer.

Ogni chiamata API a GPT-4 o Claude è tariffata per token. Ogni token generato dal modello costa calcolo. Meno token servono per rappresentare un output, più veloce è l'inferenza end-to-end. La tokenizzazione non è preprocessing. È architettura.

## Il concetto

### Tre approcci che hanno fallito (e uno che ha vinto)

Ci sono tre modi ovvi per convertire testo in numeri. Due non funzionano su larga scala.

**La tokenizzazione a livello di parola** divide su spazi e punteggiatura. "The cat sat" diventa ["The", "cat", "sat"]. Semplice. Ma che dire di "tokenization"? O di "GPT-4o"? O di una parola composta tedesca come "Geschwindigkeitsbegrenzung"? Il livello di parola richiede un vocabolario enorme per coprire ogni parola di ogni lingua. Se manca una parola, ottieni il temuto token `[UNK]` — il modo in cui il modello dice «non ho idea di cosa sia». Solo l'inglese ha oltre un milione di forme di parola. Aggiungi codice, URL, notazione scientifica e altre 100 lingue e ti serve un vocabolario infinito.

**La tokenizzazione a livello di carattere** va nella direzione opposta. "hello" diventa ["h", "e", "l", "l", "o"]. Il vocabolario è minuscolo (poche centinaia di caratteri). Mai token sconosciuti. Ma le sequenze diventano lunghissime. Una frase che a livello di parola sarebbe 10 token diventa 50 token a livello di carattere. Il modello deve imparare che "t", "h", "e" insieme significano "the" — bruciando capacità di attenzione su qualcosa che un essere umano impara a tre anni.

**La tokenizzazione a subword** trova il punto ideale. Le parole comuni restano intere: "the" è un token. Le parole rare si scompongono in pezzi significativi: "unhappiness" diventa ["un", "happi", "ness"]. Il vocabolario resta gestibile (da 30K a 128K token). Le sequenze restano corte. I token sconosciuti sostanzialmente spariscono, perché qualsiasi parola si può costruire con pezzi di subword.

Ogni LLM moderno usa la tokenizzazione a subword. GPT-2, GPT-4, BERT, Llama 3, Claude — tutti. La domanda è quale algoritmo.

```mermaid
graph TD
    A["Text: 'unhappiness'"] --> B{"Tokenization Strategy"}
    B -->|Word-level| C["['unhappiness']\n1 token if in vocab\n[UNK] if not"]
    B -->|Character-level| D["['u','n','h','a','p','p','i','n','e','s','s']\n11 tokens"]
    B -->|Subword BPE| E["['un','happi','ness']\n3 tokens"]

    style C fill:#ff6b6b,color:#fff
    style D fill:#ffa500,color:#fff
    style E fill:#51cf66,color:#fff
```

### BPE: Byte Pair Encoding

BPE è un algoritmo di compressione greedy riadattato alla tokenizzazione. L'idea è abbastanza semplice da stare su una scheda.

Parti dai singoli caratteri. Conta ogni coppia adiacente nel corpus di addestramento. Unisci la coppia più frequente in un nuovo token. Ripeti finché non raggiungi la dimensione di vocabolario obiettivo.

```figure
tokenizer-bpe
```

Ecco BPE in azione su un piccolo corpus con le parole "lower", "lowest" e "newest":

```
Corpus (with word frequencies):
  "lower"  x5
  "lowest" x2
  "newest" x6

Step 0 -- Start with characters:
  l o w e r       (x5)
  l o w e s t     (x2)
  n e w e s t     (x6)

Step 1 -- Count adjacent pairs:
  (e,s): 8    (s,t): 8    (l,o): 7    (o,w): 7
  (w,e): 13   (e,r): 5    (n,e): 6    ...

Step 2 -- Merge most frequent pair (w,e) -> "we":
  l o we r        (x5)
  l o we s t      (x2)
  n e we s t      (x6)

Step 3 -- Recount and merge (e,s) -> "es":
  l o we r        (x5)
  l o we s t      (x2)    <- 'es' only forms from 'e'+'s', not 'we'+'s'
  n e we s t      (x6)    <- wait, the 'e' before 'we' and 's' after 'we'

Actually tracking this precisely:
  After "we" merge, remaining pairs:
  (l,o): 7   (o,we): 7   (we,r): 5   (we,s): 8
  (s,t): 8   (n,e): 6    (e,we): 6

Step 3 -- Merge (we,s) -> "wes" or (s,t) -> "st" (tied at 8, pick first):
  Merge (we,s) -> "wes":
  l o we r        (x5)
  l o wes t       (x2)
  n e wes t       (x6)

Step 4 -- Merge (wes,t) -> "west":
  l o we r        (x5)
  l o west        (x2)
  n e west        (x6)

...continue until target vocab size reached.
```

La tabella dei merge è il tokenizer. Per codificare nuovo testo, applica i merge nell'ordine in cui sono stati appresi. Il corpus di addestramento determina quali merge esistono, e quella scelta plasma in modo permanente ciò che il modello vede.

```mermaid
graph LR
    subgraph Training["BPE Training Loop"]
        direction TB
        T1["Start: character vocabulary"] --> T2["Count all adjacent pairs"]
        T2 --> T3["Merge most frequent pair"]
        T3 --> T4["Add merged token to vocab"]
        T4 --> T5{"Reached target\nvocab size?"}
        T5 -->|No| T2
        T5 -->|Yes| T6["Done: save merge table"]
    end
```

### BPE a livello di byte (GPT-2, GPT-3, GPT-4)

Il BPE standard opera su caratteri Unicode. Il BPE a livello di byte opera su byte grezzi (0-255). Questo ti dà un vocabolario di base di esattamente 256 elementi, gestisce qualsiasi lingua o codifica e non produce mai un token sconosciuto.

GPT-2 ha introdotto questo approccio. Il vocabolario di base copre ogni possibile byte. I merge di BPE si costruiscono sopra. La libreria tiktoken di OpenAI implementa il BPE a livello di byte con queste dimensioni di vocabolario:

- GPT-2: 50,257 token
- GPT-3.5/GPT-4: ~100,256 token (codifica cl100k_base)
- GPT-4o: 200,019 token (codifica o200k_base)

### WordPiece (BERT)

WordPiece somiglia a BPE ma sceglie i merge in modo diverso. Invece della frequenza grezza, massimizza la verosimiglianza dei dati di addestramento:

```
BPE merge criterion:      count(A, B)
WordPiece merge criterion: count(AB) / (count(A) * count(B))
```

BPE chiede: «Quale coppia compare più spesso?» WordPiece chiede: «Quale coppia compare insieme più spesso di quanto ti aspetteresti per caso?» Questa differenza sottile produce vocabolari diversi. WordPiece favorisce i merge in cui la co-occorrenza è sorprendente, non solo frequente.

WordPiece usa anche un prefisso "##" per i subword di continuazione:

```
"unhappiness" -> ["un", "##happi", "##ness"]
"embedding"   -> ["em", "##bed", "##ding"]
```

Il prefisso "##" ti dice che questo pezzo continua un token precedente. BERT usa WordPiece con un vocabolario di 30,522 token. Ogni variante di BERT — DistilBERT; il tokenizer di RoBERTa è in realtà BPE, ma BERT stesso è WordPiece.

### SentencePiece (Llama, T5)

SentencePiece tratta l'input come un flusso grezzo di caratteri Unicode, spazi inclusi. Nessun passo di pre-tokenizzazione. Nessuna regola specifica della lingua sui confini delle parole. Questo lo rende davvero indipendente dalla lingua: funziona su cinese, giapponese, thai e altre lingue in cui gli spazi non separano le parole.

SentencePiece supporta due algoritmi:
- **Modalità BPE**: stessa logica di merge del BPE standard, applicata a sequenze di caratteri grezze
- **Modalità Unigram**: parte da un vocabolario ampio e rimuove iterativamente i token che influiscono meno sulla verosimiglianza complessiva. L'opposto di BPE: pota invece di unire.

Llama 2 usa SentencePiece BPE con un vocabolario di 32,000 token. T5 usa SentencePiece Unigram con 32,000 token. Nota: Llama 3 è passato a un tokenizer BPE a livello di byte basato su tiktoken con 128,256 token.

### Compromessi sulla dimensione del vocabolario

È una vera decisione ingegneristica con conseguenze misurabili.

```mermaid
graph LR
    subgraph Small["Small Vocab (32K)\ne.g., BERT, T5"]
        S1["More tokens per text"]
        S2["Longer sequences"]
        S3["Smaller embedding matrix"]
        S4["Better rare-word handling"]
    end
    subgraph Large["Large Vocab (128K+)\ne.g., Llama 3, GPT-4o"]
        L1["Fewer tokens per text"]
        L2["Shorter sequences"]
        L3["Larger embedding matrix"]
        L4["Faster inference"]
    end
```

Numeri concreti. Per un vocabolario da 128K con embedding a 4,096 dimensioni, la sola matrice di embedding è 128,000 x 4,096 = 524 milioni di parametri. Per un vocabolario da 32K sono 131 milioni di parametri. Una differenza di 400M di parametri dovuta alla sola scelta del tokenizer.

Ma i vocabolari più grandi comprimono il testo in modo più aggressivo. Lo stesso paragrafo inglese che richiede 100 token con un vocabolario da 32K potrebbe richiederne 70 con uno da 128K. Significa il 30% in meno di forward pass durante la generazione. Per un modello che serve milioni di richieste, è una riduzione diretta del costo di calcolo.

La tendenza è chiara: le dimensioni dei vocabolari crescono. GPT-2 usava 50,257. GPT-4 usa ~100K. Llama 3 usa 128K. GPT-4o usa 200K.

| Modello | Dimensione vocabolario | Tipo di tokenizer | Token medi per parola inglese |
|-------|-----------|----------------|---------------------------|
| BERT | 30,522 | WordPiece | ~1.4 |
| GPT-2 | 50,257 | BPE a livello di byte | ~1.3 |
| Llama 2 | 32,000 | SentencePiece BPE | ~1.4 |
| GPT-4 | ~100,256 | BPE a livello di byte | ~1.2 |
| Llama 3 | 128,256 | BPE a livello di byte (tiktoken) | ~1.1 |
| GPT-4o | 200,019 | BPE a livello di byte | ~1.0 |

### La tassa multilingue

I tokenizer addestrati soprattutto sull'inglese sono brutali con le altre lingue. Il testo coreano nel tokenizer di GPT-2 ha in media 2-3 token per parola. Il cinese può andare peggio. Significa che un utente coreano ha di fatto una finestra di contesto grande la metà di quella di un utente inglese — pagando lo stesso prezzo per una densità di informazione inferiore.

Per questo Llama 3 ha quadruplicato il vocabolario da 32K a 128K. Più token dedicati alle scritture non inglesi significa una compressione più equa fra le lingue.

```figure
tokenizer-tradeoff
```

## Costruiscilo

### Passo 1: tokenizer a livello di carattere

Parti dalle fondamenta. Un tokenizer a livello di carattere mappa ogni carattere sul suo code point Unicode. Nessun addestramento necessario. Nessun token sconosciuto. Solo una mappatura diretta.

```python
class CharTokenizer:
    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)
```

"hello" diventa [104, 101, 108, 108, 111]. Ogni carattere è un token a sé. È la baseline che miglioriamo.

### Passo 2: tokenizer BPE da zero

L'implementazione vera. Addestriamo su byte grezzi (come GPT-2), contiamo le coppie, uniamo la più frequente e registriamo ogni merge in ordine. La tabella dei merge è il tokenizer.

```python
from collections import Counter

class BPETokenizer:
    def __init__(self):
        self.merges = {}
        self.vocab = {}

    def _get_pairs(self, tokens):
        pairs = Counter()
        for i in range(len(tokens) - 1):
            pairs[(tokens[i], tokens[i + 1])] += 1
        return pairs

    def _merge_pair(self, tokens, pair, new_token):
        merged = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                merged.append(new_token)
                i += 2
            else:
                merged.append(tokens[i])
                i += 1
        return merged

    def train(self, text, num_merges):
        tokens = list(text.encode("utf-8"))
        self.vocab = {i: bytes([i]) for i in range(256)}

        for i in range(num_merges):
            pairs = self._get_pairs(tokens)
            if not pairs:
                break
            best_pair = max(pairs, key=pairs.get)
            new_token = 256 + i
            tokens = self._merge_pair(tokens, best_pair, new_token)
            self.merges[best_pair] = new_token
            self.vocab[new_token] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

        return self

    def encode(self, text):
        tokens = list(text.encode("utf-8"))
        for pair, new_token in self.merges.items():
            tokens = self._merge_pair(tokens, pair, new_token)
        return tokens

    def decode(self, tokens):
        byte_sequence = b"".join(self.vocab[t] for t in tokens)
        return byte_sequence.decode("utf-8", errors="replace")
```

Il ciclo di addestramento è il cuore di BPE: conta le coppie, unisci la vincitrice, ripeti. Ogni merge riduce il numero totale di token. Dopo `num_merges` round, il vocabolario passa da 256 (byte di base) a 256 + num_merges.

La codifica applica i merge nell'esatto ordine in cui sono stati appresi. Conta. Se il merge 1 ha creato "th" e il merge 5 ha creato "the", la codifica deve applicare prima il merge 1 in modo che "the" possa formarsi da "th" + "e" nel merge 5.

La decodifica è l'inverso: cerca ogni ID di token nel vocabolario, concatena i byte, decodifica in UTF-8.

### Passo 3: roundtrip di codifica e decodifica

```python
corpus = (
    "The cat sat on the mat. The cat ate the rat. "
    "The dog sat on the log. The dog ate the frog. "
    "Natural language processing is the study of how computers "
    "understand and generate human language. "
    "Tokenization is the first step in any NLP pipeline."
)

tokenizer = BPETokenizer()
tokenizer.train(corpus, num_merges=40)

test_sentences = [
    "The cat sat on the mat.",
    "Natural language processing",
    "tokenization pipeline",
    "unhappiness",
]

for sentence in test_sentences:
    encoded = tokenizer.encode(sentence)
    decoded = tokenizer.decode(encoded)
    raw_bytes = len(sentence.encode("utf-8"))
    ratio = len(encoded) / raw_bytes
    print(f"'{sentence}'")
    print(f"  Tokens: {len(encoded)} (from {raw_bytes} bytes) -- ratio: {ratio:.2f}")
    print(f"  Roundtrip: {'PASS' if decoded == sentence else 'FAIL'}")
```

Il rapporto di compressione ti dice quanto è efficace il tokenizer. Un rapporto di 0.50 significa che il tokenizer ha compresso il testo a metà dei token rispetto ai byte grezzi. Più basso è meglio. Sul corpus di addestramento il rapporto sarà buono. Su testo fuori distribuzione come "unhappiness" (che non compare nel corpus) sarà peggiore: il tokenizer ripiega sulla codifica a livello di carattere per i pattern mai visti.

### Passo 4: confronto con tiktoken

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

texts = [
    "The cat sat on the mat.",
    "unhappiness",
    "Hello, world!",
    "def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)",
    "Geschwindigkeitsbegrenzung",
]

for text in texts:
    our_tokens = tokenizer.encode(text)
    tiktoken_tokens = enc.encode(text)
    tiktoken_pieces = [enc.decode([t]) for t in tiktoken_tokens]
    print(f"'{text}'")
    print(f"  Our BPE:   {len(our_tokens)} tokens")
    print(f"  tiktoken:  {len(tiktoken_tokens)} tokens -> {tiktoken_pieces}")
```

tiktoken usa esattamente lo stesso algoritmo, ma addestrato su centinaia di gigabyte di testo con 100,000 merge. L'algoritmo è identico. Cambiano i dati di addestramento e il numero di merge. Il tuo tokenizer addestrato su un paragrafo con 40 merge non può competere con i 100K merge di tiktoken su un corpus enorme. Ma il meccanismo è lo stesso.

### Passo 5: analisi del vocabolario

```python
def analyze_vocabulary(tokenizer, test_texts):
    total_tokens = 0
    total_chars = 0
    token_usage = Counter()

    for text in test_texts:
        encoded = tokenizer.encode(text)
        total_tokens += len(encoded)
        total_chars += len(text)
        for t in encoded:
            token_usage[t] += 1

    print(f"Vocabulary size: {len(tokenizer.vocab)}")
    print(f"Total tokens across all texts: {total_tokens}")
    print(f"Total characters: {total_chars}")
    print(f"Avg tokens per character: {total_tokens / total_chars:.2f}")

    print(f"\nMost used tokens:")
    for token_id, count in token_usage.most_common(10):
        token_bytes = tokenizer.vocab[token_id]
        display = token_bytes.decode("utf-8", errors="replace")
        print(f"  Token {token_id:4d}: '{display}' (used {count} times)")

    unused = [t for t in tokenizer.vocab if t not in token_usage]
    print(f"\nUnused tokens: {len(unused)} out of {len(tokenizer.vocab)}")
```

Questo rivela la distribuzione di Zipf nel tuo vocabolario. Pochi token dominano (spazi, "the", "e"). La maggior parte dei token è usata di rado. I tokenizer di produzione ottimizzano per questa distribuzione: i pattern comuni ricevono ID di token corti, quelli rari rappresentazioni più lunghe.

## Usalo

Il tuo BPE da zero funziona. Ora guarda come sono gli strumenti di produzione.

### tiktoken (OpenAI)

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

text = "Tokenizers convert text to integers"
tokens = enc.encode(text)
print(f"Tokens: {tokens}")
print(f"Pieces: {[enc.decode([t]) for t in tokens]}")
print(f"Roundtrip: {enc.decode(tokens)}")
```

tiktoken è scritto in Rust con binding Python. Codifica milioni di token al secondo. Stesso algoritmo BPE, implementazione di livello industriale.

### Hugging Face tokenizers

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel

tokenizer = Tokenizer(BPE())
tokenizer.pre_tokenizer = ByteLevel()

trainer = BpeTrainer(vocab_size=1000, special_tokens=["<pad>", "<eos>", "<unk>"])
tokenizer.train(["corpus.txt"], trainer)

output = tokenizer.encode("The cat sat on the mat.")
print(f"Tokens: {output.tokens}")
print(f"IDs: {output.ids}")
```

Anche la libreria Hugging Face tokenizers è Rust sotto il cofano. Addestra BPE su corpus da gigabyte in pochi secondi. È ciò che usi quando addestri il tuo modello.

### Caricare il tokenizer di Llama

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")

text = "Tokenizers are the unsung heroes of LLMs"
tokens = tokenizer.encode(text)
print(f"Token IDs: {tokens}")
print(f"Tokens: {tokenizer.convert_ids_to_tokens(tokens)}")
print(f"Vocab size: {tokenizer.vocab_size}")

multilingual = ["Hello world", "Hola mundo", "Bonjour le monde"]
for text in multilingual:
    ids = tokenizer.encode(text)
    print(f"'{text}' -> {len(ids)} tokens")
```

Il vocabolario da 128K di Llama 3 comprime il testo non inglese molto meglio del vocabolario da 50K di GPT-2. Puoi verificarlo tu stesso: codifica la stessa frase in più lingue e conta i token.

## Mettilo in produzione

Questa lezione produce `outputs/prompt-tokenizer-analyzer.md` — un prompt riutilizzabile che analizza l'efficienza di tokenizzazione per qualsiasi combinazione di testo e modello. Dagli un campione di testo e ti dice quale tokenizer lo gestisce meglio.

## Esercizi

1. Modifica il tokenizer BPE perché stampi il vocabolario a ogni passo di merge. Osserva come "t" + "h" diventa "th", poi "th" + "e" diventa "the". Segui come le parole inglesi comuni vengono assemblate pezzo per pezzo.

2. Aggiungi token speciali (`<pad>`, `<eos>`, `<unk>`) al tokenizer BPE. Assegna loro gli ID 0, 1, 2 e sposta di conseguenza tutti gli altri token. Implementa un passo di pre-tokenizzazione che divide sugli spazi prima di eseguire BPE.

3. Implementa il criterio di merge di WordPiece (rapporto di verosimiglianza invece della frequenza). Addestra sia BPE sia WordPiece sullo stesso corpus con lo stesso numero di merge. Confronta i vocabolari risultanti: quale produce subword più sensate dal punto di vista linguistico?

4. Costruisci un benchmark di efficienza multilingue dei tokenizer. Prendi 10 frasi in inglese, spagnolo, cinese, coreano e arabo. Tokenizza ciascuna con tiktoken (cl100k_base) e misura la media di token per carattere. Quantifica la «tassa multilingue» per ogni lingua.

5. Addestra il tuo tokenizer BPE su un corpus più grande (scarica un articolo di Wikipedia). Regola il numero di merge per ottenere un rapporto di compressione entro il 10% di quello di tiktoken sullo stesso testo. Questo ti costringe a capire la relazione fra dimensione del corpus, numero di merge e qualità della compressione.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Token | «Una parola» | Un'unità nel vocabolario del modello: può essere un carattere, una subword, una parola o un chunk di più parole |
| BPE | «Una cosa di compressione» | Byte Pair Encoding: unisce iterativamente la coppia adiacente di token più frequente finché non si raggiunge la dimensione di vocabolario obiettivo |
| WordPiece | «Il tokenizer di BERT» | Come BPE, ma i merge massimizzano il rapporto di verosimiglianza count(AB)/(count(A)*count(B)) invece della frequenza grezza |
| SentencePiece | «Una libreria di tokenizer» | Un tokenizer indipendente dalla lingua che opera su Unicode grezzo senza pre-tokenizzazione, e supporta gli algoritmi BPE e Unigram |
| Dimensione del vocabolario | «Quante parole conosce» | Il numero totale di token unici: GPT-2 ne ha 50,257, BERT 30,522, Llama 3 128,256 |
| Fertility | «Non è un termine da tokenizer» | Numero medio di token per parola: misura l'efficienza del tokenizer fra le lingue (1.0 è perfetto, 3.0 significa che il modello lavora tre volte di più) |
| BPE a livello di byte | «Il tokenizer di GPT» | BPE che opera su byte grezzi (0-255) invece che su caratteri Unicode, garantendo nessun token sconosciuto per qualsiasi input |
| Tabella dei merge | «Il file del tokenizer» | Elenco ordinato dei merge di coppie appresi durante l'addestramento: QUESTO è il tokenizer, e l'ordine conta |
| Pre-tokenizzazione | «Dividere sugli spazi» | Regole applicate prima della tokenizzazione a subword: divisione sugli spazi, separazione delle cifre, gestione della punteggiatura |
| Rapporto di compressione | «Quanto è efficiente il tokenizer» | Token prodotti divisi per byte in input: più basso significa migliore compressione e inferenza più veloce |

## Letture consigliate

- [Sennrich et al., 2016 -- "Neural Machine Translation of Rare Words with Subword Units"](https://arxiv.org/abs/1508.07909) -- il paper che ha introdotto BPE per l'NLP, trasformando un algoritmo di compressione del 1994 nelle fondamenta della tokenizzazione moderna
- [Kudo & Richardson, 2018 -- "SentencePiece: A simple and language independent subword tokenizer"](https://arxiv.org/abs/1808.06226) -- tokenizzazione indipendente dalla lingua che ha reso pratici i modelli multilingue
- [OpenAI tiktoken repository](https://github.com/openai/tiktoken) -- implementazione BPE di produzione in Rust con binding Python, usata da GPT-3.5/4/4o
- [Hugging Face Tokenizers documentation](https://huggingface.co/docs/tokenizers) -- addestramento di tokenizer di livello produttivo con prestazioni Rust
