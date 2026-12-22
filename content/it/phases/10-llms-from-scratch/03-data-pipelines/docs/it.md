# Pipeline di dati per il pre-training

> Il modello è uno specchio. Riflette qualunque dato tu gli dia. Dagli spazzatura e rifletterà spazzatura con una fluidità perfetta.

**Type:** Build
**Languages:** Python, Rust
**Prerequisites:** Phase 10, Lessons 01-02 (Tokenizers, Building a Tokenizer)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Costruire una pipeline di dati in streaming che tokenizza, divide in chunk, mescola e raggruppa in batch terabyte di testo senza caricarli tutti in memoria
- Implementare i filtri di qualità dei dati (deduplicazione, rilevamento della lingua, filtraggio dei contenuti) usati nelle vere pipeline di pre-training
- Creare sequenze di addestramento a lunghezza fissa con attention mask corrette e una gestione adeguata dei confini tra documenti
- Misurare il throughput della pipeline per assicurarti che il dataloader tenga il passo con la velocità di addestramento sulla GPU

## Il problema

Hai un tokenizer. Ora ti servono i dati.

Non un dataset. Non un file CSV. Terabyte di testo: puliti, deduplicati, filtrati per qualità, tokenizzati in sequenze a lunghezza fissa e serviti in batch casuali abbastanza in fretta da non far mai aspettare il prossimo batch al tuo cluster da 8 GPU.

La maggior parte delle persone pensa che addestrare un LLM sia una questione di architettura del modello. Non lo è. Llama 3 ha usato 15.6 trilioni di token. GPT-3 ne ha usati 300 miliardi. DeepSeek-V2 ne ha usati 8.1 trilioni. L'architettura di tutti e tre è più o meno la stessa: blocchi transformer impilati con layer di attenzione e feedforward. La differenza nella qualità dell'output viene in modo schiacciante dai dati.

Il paper Chinchilla di DeepMind ha reso questo concetto preciso. Per un dato budget di calcolo esiste un rapporto ottimale tra parametri del modello e token di addestramento. Chinchilla ha mostrato che la maggior parte dei modelli del 2022 era drasticamente sotto-addestrata: aveva troppi parametri per la quantità di dati vista. Un modello da 70B parametri addestrato su 1.4 trilioni di token (ottimale secondo Chinchilla) ha superato un modello da 280B addestrato su 300 miliardi di token (Gopher).

La tua pipeline di dati determina se il modello impara il linguaggio o impara il rumore.

## Il concetto

### Da dove vengono i dati

Ogni large language model viene addestrato su un mix di fonti. La composizione esatta è un segreto gelosamente custodito dalla maggior parte dei laboratori, ma ne sappiamo abbastanza per capire le categorie.

| Fonte | Dimensione | Qualità | Usata da |
|--------|------|---------|---------|
| Common Crawl | ~250 TB grezzi | Bassa (richiede un filtraggio pesante) | GPT-3, Llama, la maggior parte dei modelli open |
| Wikipedia | ~20 GB | Alta | Ogni LLM importante |
| Codice da GitHub | ~1 TB+ | Media (molti duplicati, codice morto) | StarCoder, CodeLlama, DeepSeek-Coder |
| Libri (BookCorpus, Pile) | ~100 GB | Alta | GPT-2, GPT-3, i primi modelli |
| Paper accademici (arXiv, S2ORC) | ~100 GB | Alta per le materie STEM | Llama, Galactica |
| StackOverflow, Reddit | ~100 GB | Media | Llama, Falcon |
| Web curato (C4, RefinedWeb) | ~5 TB | Medio-alta (già filtrato) | T5, Falcon |

Llama 3 ha reso noto il proprio mix di dati: circa il 50% dati web, il 25% codice, il 13% libri e paper accademici, l'8% dati di matematica e il 4% dati web multilingue. Il totale era di 15.6 trilioni di token, da fonti che superavano i 5 TB di testo grezzo.

Il rapporto conta quanto la dimensione totale. Troppi dati web e il modello diventa un pappagallo di Reddit. Troppo poco codice e non sa programmare. Troppa poca matematica e fallisce nel ragionamento. Azzeccare questo mix è una delle parti più difficili dell'addestramento di un LLM, e non c'è una formula: servono sperimentazione e valutazione.

### Pulizia dei dati

I dati web grezzi sono sporchi. Un tipico dump di Common Crawl contiene:

- Tag HTML e JavaScript
- Intestazioni, piè di pagina e menu di navigazione ripetitivi
- Pagine duplicate (esatte e quasi duplicate)
- Spam generato automaticamente
- Informazioni personali identificabili (PII)
- Testo di bassa qualità (liste di parole chiave, spam SEO)
- Contenuto non testuale codificato come testo

Pulirli non è facoltativo. È la differenza tra un modello che genera paragrafi coerenti e uno che produce tag HTML mescolati a schede di prodotti.

```mermaid
graph TD
    A[Raw Text] --> B[HTML Strip]
    B --> C[Language Detection]
    C --> D[Quality Filter]
    D --> E[Deduplication]
    E --> F[PII Removal]
    F --> G[Clean Text]

    style A fill:#1a1a2e,stroke:#e94560,color:#fff
    style B fill:#1a1a2e,stroke:#e94560,color:#fff
    style C fill:#1a1a2e,stroke:#e94560,color:#fff
    style D fill:#1a1a2e,stroke:#e94560,color:#fff
    style E fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#1a1a2e,stroke:#e94560,color:#fff
    style G fill:#1a1a2e,stroke:#e94560,color:#fff
```

Ogni passaggio elimina una categoria di rumore:

**Rimozione dell'HTML:** elimina tutto il markup. Tieni solo il contenuto testuale visibile. Librerie come `trafilatura` o `readability` estraggono il contenuto dell'articolo scartando navigazione, pubblicità e testo ripetitivo.

**Rilevamento della lingua:** usa il modello di identificazione della lingua di fastText (lid.176.bin) per classificare ogni documento. Filtra sulle lingue che ti interessano. Un documento classificato come inglese con una confidenza inferiore a 0.8 probabilmente non è inglese pulito.

**Filtraggio di qualità:** qui la cosa si fa interessante. RefinedWeb (il dataset dietro Falcon) usa un filtro basato sulla perplexity: addestri un piccolo modello linguistico su Wikipedia, poi dai un punteggio a ogni documento. Una perplexity alta significa che il documento è diverso da Wikipedia: probabilmente spam, liste di parole chiave o contenuto generato automaticamente. I documenti con perplexity sopra una soglia vengono rimossi.

**Deduplicazione:** il singolo passaggio di pulizia con l'impatto maggiore. Common Crawl contiene un numero enorme di pagine duplicate: avvisi legali, banner dei cookie, termini di servizio. Addestrare sui duplicati spreca calcolo e può portare il modello a memorizzare e rigurgitare passaggi specifici parola per parola.

**Rimozione delle PII:** nomi, indirizzi email, numeri di telefono, numeri di previdenza sociale. Rilevamento basato su regex per le PII strutturate, modelli NER per i nomi nel contesto.

### Deduplicazione con MinHash

La deduplicazione esatta è facile: calcoli l'hash di ogni documento e rimuovi i duplicati. Ma il vero problema sono i quasi duplicati. Due copie dello stesso articolo di giornale con pubblicità leggermente diverse intorno sono quasi duplicati. Il contenuto è identico al 95%, ma byte per byte sono diversi.

MinHash + Locality-Sensitive Hashing (LSH) risolve il problema in modo efficiente.

```mermaid
graph LR
    A[Document] --> B[Shingling]
    B --> C[MinHash Signature]
    C --> D[LSH Buckets]
    D --> E[Candidate Pairs]
    E --> F[Jaccard Similarity]
    F --> G[Deduplicated Set]

    style A fill:#1a1a2e,stroke:#e94560,color:#fff
    style B fill:#1a1a2e,stroke:#e94560,color:#fff
    style C fill:#1a1a2e,stroke:#e94560,color:#fff
    style D fill:#1a1a2e,stroke:#e94560,color:#fff
    style E fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#1a1a2e,stroke:#e94560,color:#fff
    style G fill:#1a1a2e,stroke:#e94560,color:#fff
```

L'idea:

1. **Shingling:** converti ogni documento in un insieme di n-grammi (per esempio 5-grammi di parole o di caratteri). "the quick brown fox" con shingle da 3 parole diventa {"the quick brown", "quick brown fox"}.

2. **MinHash:** per l'insieme di shingle di ogni documento, calcola k valori di hash. Ogni valore è l'hash minimo su tutti gli shingle sotto una diversa funzione di hash. Questo crea una "firma" di dimensione fissa che approssima la similarità di Jaccard tra due documenti qualsiasi.

3. **LSH:** raggruppa i documenti in bucket in base a bande della loro firma MinHash. I documenti nello stesso bucket sono candidati quasi duplicati. Così eviti di confrontare ogni coppia: confronti solo i candidati.

4. **Verifica:** per ogni coppia candidata, calcola la similarità di Jaccard esatta. Rimuovi una copia se la similarità supera una soglia (di solito 0.8).

Il team di Llama ha dichiarato di aver rimosso circa il 38% dei propri dati web tramite la deduplicazione. Non è un numero piccolo. Più di un terzo di Common Crawl è contenuto duplicato o quasi duplicato.

### Sequence packing

Il tuo modello si aspetta sequenze di input a lunghezza fissa. I tuoi documenti hanno lunghezza variabile. Alcuni sono da 50 token. Altri da 50,000 token.

Approccio ingenuo: fare il padding di ogni documento fino alla lunghezza massima della sequenza. Questo spreca un'enorme quantità di calcolo su token di padding che non contribuiscono in nulla all'apprendimento.

Approccio migliore: impacchettare più documenti in una singola sequenza, separati da token di fine sequenza. Una sequenza da 2048 token può contenere tre documenti brevi concatenati con token [EOS] tra l'uno e l'altro.

```mermaid
graph TD
    subgraph Naive Packing
        A1["Doc A (200 tokens)"] --> P1["[PAD] x 1848"]
        A2["Doc B (500 tokens)"] --> P2["[PAD] x 1548"]
        A3["Doc C (100 tokens)"] --> P3["[PAD] x 1948"]
    end

    subgraph Efficient Packing
        B1["Doc A (200) | Doc B (500) | Doc C (100) | Doc D (400) | Doc E (848)"]
    end

    style A1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style A2 fill:#1a1a2e,stroke:#e94560,color:#fff
    style A3 fill:#1a1a2e,stroke:#e94560,color:#fff
    style P1 fill:#333,stroke:#666,color:#999
    style P2 fill:#333,stroke:#666,color:#999
    style P3 fill:#333,stroke:#666,color:#999
    style B1 fill:#1a1a2e,stroke:#16c784,color:#fff
```

L'attention mask deve essere impostata correttamente. I token del Documento A non devono prestare attenzione ai token del Documento B all'interno della stessa sequenza impacchettata. Questo richiede un'attention mask diagonale a blocchi.

I documenti lunghi vengono troncati o divisi in chunk ai confini delle sequenze. Il punto di divisione conta: dividere a metà frase costringe il modello a vedere pensieri incompleti. Alcune pipeline allineano le divisioni ai confini di paragrafo o di frase quando possibile.

### La legge di scaling di Chinchilla

Per un budget di calcolo fisso $C$ (misurato in FLOP), la dimensione ottimale del modello $N$ e quella del dataset $D$ seguono:

```math
\begin{aligned}
N_{\text{opt}} &\sim C^{0.5} \\
D_{\text{opt}} &\sim C^{0.5}
\end{aligned}
```

In pratica, questo significa che dovresti far crescere la dimensione del modello e quella del dataset più o meno in egual misura. Un modello con 10x parametri in più ha bisogno di circa 10x token di addestramento in più per raggiungere la stessa loss.

| Modello | Parametri | Token di addestramento | Ottimale secondo Chinchilla? |
|-------|-----------|----------------|-------------------|
| GPT-3 | 175B | 300B | No (sotto-addestrato di 3-4x) |
| Chinchilla | 70B | 1.4T | Sì (per costruzione) |
| Llama 2 | 70B | 2T | Sovra-addestrato (intenzionalmente) |
| Llama 3 | 70B | 15T | Fortemente sovra-addestrato |

Llama 3 viola deliberatamente la legge di Chinchilla. Meta ha scoperto che sovra-addestrare su più dati, ben oltre il rapporto ottimale per il calcolo, produce modelli migliori per l'inferenza. Il costo di addestramento extra si paga una volta sola, ma il modello più piccolo costa meno da servire per sempre. Questo approccio viene a volte chiamato scaling "ottimale per l'inferenza" ed è diventato lo standard del settore dal 2024.

```figure
l5-data-pipeline
```

## Costruiscilo

### Passo 1: pulizia del testo

Rimuovi l'HTML, normalizza gli spazi, elimina il contenuto non testuale. Useremo un testo di pubblico dominio (Project Gutenberg) come piccolo corpus.

```python
import re

def clean_text(text):
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^\x20-\x7E\n]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()

def quality_filter(text, min_words=50, max_ratio_caps=0.3, max_ratio_special=0.1):
    words = text.split()
    if len(words) < min_words:
        return False
    caps_ratio = sum(1 for w in words if w.isupper()) / len(words)
    if caps_ratio > max_ratio_caps:
        return False
    special_chars = sum(1 for c in text if not c.isalnum() and not c.isspace())
    if special_chars / max(len(text), 1) > max_ratio_special:
        return False
    return True
```

Il filtro di qualità intercetta lo spam SEO (TUTTO MAIUSCOLO), il rumore generato automaticamente (alta proporzione di caratteri speciali) e le pagine abbozzate (troppo corte). Questi tre controlli da soli rimuovono una quantità sorprendente di spazzatura dai crawl del web.

### Passo 2: deduplicazione con MinHash

Implementa MinHash da zero. Non servono librerie esterne: basta `hashlib`.

```python
import hashlib
from collections import defaultdict

def get_shingles(text, k=5):
    words = text.lower().split()
    if len(words) < k:
        return set()
    return {" ".join(words[i:i+k]) for i in range(len(words) - k + 1)}

def minhash_signature(shingles, num_hashes=128):
    signature = []
    for i in range(num_hashes):
        min_hash = float("inf")
        for shingle in shingles:
            h = int(hashlib.sha256(f"{i}:{shingle}".encode()).hexdigest(), 16)
            min_hash = min(min_hash, h)
        signature.append(min_hash)
    return signature

def lsh_buckets(signature, bands=16):
    rows_per_band = len(signature) // bands
    buckets = []
    for b in range(bands):
        start = b * rows_per_band
        band_data = tuple(signature[start:start + rows_per_band])
        bucket_hash = hashlib.md5(str(band_data).encode()).hexdigest()
        buckets.append((b, bucket_hash))
    return buckets

def deduplicate(documents, threshold=0.8, num_hashes=128, bands=16):
    signatures = []
    shingle_sets = []
    for doc in documents:
        shingles = get_shingles(doc)
        shingle_sets.append(shingles)
        signatures.append(minhash_signature(shingles, num_hashes))

    bucket_map = defaultdict(list)
    for doc_idx, sig in enumerate(signatures):
        for band_id, bucket_hash in lsh_buckets(sig, bands):
            bucket_map[(band_id, bucket_hash)].append(doc_idx)

    duplicate_pairs = set()
    for bucket_docs in bucket_map.values():
        if len(bucket_docs) < 2:
            continue
        for i in range(len(bucket_docs)):
            for j in range(i + 1, len(bucket_docs)):
                duplicate_pairs.add((bucket_docs[i], bucket_docs[j]))

    removed = set()
    for i, j in duplicate_pairs:
        if i in removed or j in removed:
            continue
        s1, s2 = shingle_sets[i], shingle_sets[j]
        if not s1 or not s2:
            continue
        jaccard = len(s1 & s2) / len(s1 | s2)
        if jaccard >= threshold:
            removed.add(j)

    return [doc for idx, doc in enumerate(documents) if idx not in removed], len(removed)
```

I parametri `num_hashes=128` e `bands=16` controllano il compromesso tra precisione e recall. Più hash danno stime di similarità più accurate. Più bande aumentano il recall (intercettano più duplicati) al prezzo di più falsi positivi. Questi valori funzionano bene per il tipico testo web.

### Passo 3: tokenizzare e impacchettare le sequenze

Prendi il testo pulito e deduplicato, tokenizzalo e impacchettalo in sequenze a lunghezza fissa per l'addestramento.

```python
def tokenize_corpus(documents, tokenizer):
    all_tokens = []
    for doc in documents:
        tokens = tokenizer.encode(doc)
        all_tokens.extend(tokens)
        all_tokens.append(tokenizer.eos_id)
    return all_tokens

def pack_sequences(token_ids, seq_length, pad_id=0):
    sequences = []
    attention_masks = []
    for i in range(0, len(token_ids), seq_length):
        seq = token_ids[i:i + seq_length]
        mask = [1] * len(seq)
        if len(seq) < seq_length:
            pad_count = seq_length - len(seq)
            seq = seq + [pad_id] * pad_count
            mask = mask + [0] * pad_count
        sequences.append(seq)
        attention_masks.append(mask)
    return sequences, attention_masks
```

### Passo 4: DataLoader per l'addestramento

Produci batch casuali di sequenze impacchettate. È ciò che consuma il ciclo di addestramento.

```python
import random

class PreTrainingDataLoader:
    def __init__(self, sequences, attention_masks, batch_size, shuffle=True):
        self.sequences = sequences
        self.attention_masks = attention_masks
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self):
        return (len(self.sequences) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        indices = list(range(len(self.sequences)))
        if self.shuffle:
            random.shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            batch_idx = indices[start:start + self.batch_size]
            batch_seqs = [self.sequences[i] for i in batch_idx]
            batch_masks = [self.attention_masks[i] for i in batch_idx]
            yield batch_seqs, batch_masks
```

### Passo 5: statistiche del dataset

Calcola i numeri che contano: token totali, token unici, rapporto di compressione, distribuzione della lunghezza dei documenti.

```python
from collections import Counter

def compute_statistics(documents, token_ids, sequences, tokenizer_vocab_size):
    total_chars = sum(len(d) for d in documents)
    total_tokens = len(token_ids)
    unique_tokens = len(set(token_ids))
    compression_ratio = total_chars / total_tokens

    doc_lengths = [len(d.split()) for d in documents]
    avg_doc_length = sum(doc_lengths) / max(len(doc_lengths), 1)
    max_doc_length = max(doc_lengths) if doc_lengths else 0
    min_doc_length = min(doc_lengths) if doc_lengths else 0

    token_counts = Counter(token_ids)
    top_tokens = token_counts.most_common(10)

    non_pad_tokens = sum(sum(1 for t in seq if t != 0) for seq in sequences)
    total_positions = sum(len(seq) for seq in sequences)
    utilization = non_pad_tokens / max(total_positions, 1)

    stats = {
        "total_documents": len(documents),
        "total_characters": total_chars,
        "total_tokens": total_tokens,
        "unique_tokens": unique_tokens,
        "vocab_utilization": unique_tokens / tokenizer_vocab_size,
        "compression_ratio": compression_ratio,
        "avg_doc_length_words": avg_doc_length,
        "max_doc_length_words": max_doc_length,
        "min_doc_length_words": min_doc_length,
        "num_sequences": len(sequences),
        "sequence_utilization": utilization,
        "top_10_tokens": top_tokens,
    }
    return stats
```

Il rapporto di compressione ti dice quanto è efficiente il tokenizer su questo corpus. Il testo inglese si comprime di solito a circa 3-4 caratteri per token. Se vedi 1.5 caratteri per token, il tokenizer sta dividendo in modo troppo aggressivo. Se vedi 8+, ha imparato merge molto specifiche del dominio.

L'utilizzo delle sequenze ti dice quanta parte delle sequenze impacchettate è costituita da dati reali e quanta da padding. Sotto il 90% significa che il packing è inefficiente: stai sprecando calcolo su token di padding.

## Usalo

### Confronto con HuggingFace Datasets

Carica lo stesso corpus tramite la libreria datasets di HuggingFace e confronta la velocità della pipeline.

```python
from datasets import load_dataset
from transformers import AutoTokenizer

ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")

import time

start = time.time()
tokenized = ds.map(
    lambda x: tokenizer(x["text"], truncation=True, max_length=2048),
    batched=True,
    num_proc=4,
)
hf_time = time.time() - start
total_tokens = sum(len(t) for t in tokenized["input_ids"])
print(f"HuggingFace: {total_tokens:,} tokens in {hf_time:.2f}s ({total_tokens/hf_time:,.0f} tokens/sec)")
```

La pipeline di HuggingFace usa dietro le quinte tokenizer in Rust ed elaborazione parallela su 4 core. La tua pipeline in Python puro sarà 10-50x più lenta. Quel divario è il motivo per cui i team di produzione usano tokenizer compilati. L'algoritmo è lo stesso. La differenza è il linguaggio dell'implementazione.

## Mettilo in produzione

Questa lezione produce un prompt per validare e fare il debug della qualità dei dati nelle pipeline di addestramento degli LLM. Vedi `outputs/prompt-data-quality-checker.md`.

## Esercizi

1. **Facile:** aggiungi il rilevamento della lingua alla pipeline di pulizia usando un'euristica semplice (analisi dell'insieme di caratteri). Filtra solo i documenti in inglese e misura quanti documenti vengono rimossi.
2. **Medio:** implementa la deduplicazione esatta con hash SHA-256 accanto alla quasi-deduplicazione con MinHash. Confronta il numero di duplicati intercettati da ciascun metodo su un corpus ricavato dal web.
3. **Difficile:** costruisci un filtro di qualità basato sulla perplexity. Addestra un piccolo modello linguistico a bigrammi su testo di Wikipedia, dai a ogni documento un punteggio di perplexity e rimuovi il 20% peggiore. Confronta la qualità dell'output del modello addestrato su dati filtrati e non filtrati.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Common Crawl | "Internet" | Un'organizzazione non profit che fa il crawl del web ogni mese: ~250TB grezzi, il punto di partenza per la maggior parte dei dati di addestramento degli LLM |
| MinHash | "Qualche trucco di hashing" | Una tecnica per stimare la similarità di Jaccard tra insiemi usando firme di dimensione fissa: rende possibile rilevare i quasi duplicati su larga scala |
| LSH | "Locality-Sensitive Hashing" | Un metodo per raggruppare elementi simili nello stesso bucket: riduce i confronti a coppie da $O(n^2)$ a quasi lineari |
| Sequence packing | "Concatenare documenti" | Inserire più documenti in sequenze a lunghezza fissa con attention mask corrette: elimina lo spreco del padding |
| Scaling di Chinchilla | "Addestra su più dati" | Per un budget di calcolo fisso, le prestazioni ottimali richiedono di far crescere dimensione del modello e token di addestramento più o meno in egual misura |
| Fertilità | "Token per parola" | Numero medio di token per parola: 1.3 per l'inglese in GPT-4, più alto per le scritture non latine |
| Data mixing | "Scegliere i dati di addestramento" | Il rapporto tra codice, testo, matematica e dati multilingue: non c'è una formula, serve sperimentare |
| Filtro di perplexity | "Punteggio di qualità" | Usare un piccolo modello linguistico per dare un punteggio ai documenti: una perplexity alta significa che il testo è diverso dai dati di riferimento puliti |
| Deduplicazione | "Rimuovere le copie" | Eliminare i documenti duplicati esatti e quasi duplicati: di solito rimuove il 30-40% dei dati web grezzi |
| Attention mask | "Quali token guardare" | Una maschera binaria che impedisce l'attenzione attraverso i confini tra documenti nelle sequenze impacchettate |

## Letture consigliate

- [Hoffmann et al., 2022 -- Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556): il paper che ha cambiato il modo in cui pensiamo alla scala dei dati
- [Penedo et al., 2023 -- The RefinedWeb Dataset for Falcon LLM](https://arxiv.org/abs/2306.01116): come filtrare Common Crawl per ottenere alta qualità
- [Touvron et al., 2023 -- Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288): dettagli sulla pipeline di dati di Llama 2
- [Lee et al., 2022 -- Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499): perché la deduplicazione conta più di quanto pensi
- [Broder, 1997 -- On the Resemblance and Containment of Documents](https://ieeexplore.ieee.org/document/666900): il paper originale di MinHash
- [Meta, 2024 -- Llama 3 Technical Report](https://arxiv.org/abs/2407.21783): 15.6T token, rapporti di data mixing, pipeline di filtraggio
