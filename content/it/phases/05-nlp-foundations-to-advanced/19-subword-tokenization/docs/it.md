# Tokenizzazione subword — BPE, WordPiece, Unigram, SentencePiece

> I tokenizer a livello di parola si bloccano sulle parole mai viste. I tokenizer a livello di carattere fanno esplodere la lunghezza delle sequenze. I tokenizer subword trovano il compromesso. Ogni LLM moderno ne usa uno.

**Type:** Learn
**Languages:** Python
**Prerequisites:** Phase 5 · 01 (Text Processing), Phase 5 · 04 (GloVe / FastText / Subword)
**Time:** ~60 minutes

## Il problema

Il tuo vocabolario ha 50.000 parole. Un utente scrive "untokenizable". Il tuo tokenizer restituisce `[UNK]`. Il modello non ha più alcun segnale su quella parola. Peggio: il documento al 90° percentile nel tuo corpus ha 40 parole rare, il che significa 40 bit di informazione persa per documento.

La tokenizzazione subword risolve il problema. Le parole comuni restano singoli token. Le parole rare si scompongono in pezzi significativi: `untokenizable` → `un`, `token`, `izable`. I dati di addestramento coprono tutto perché ogni stringa è, in ultima analisi, una sequenza di byte.

Ogni LLM di frontiera nel 2026 si basa su uno di tre algoritmi (BPE, Unigram, WordPiece), racchiuso in una di tre librerie (tiktoken, SentencePiece, HF Tokenizers). Non puoi mettere in produzione un modello linguistico senza sceglierne uno.

## Il concetto

![BPE contro Unigram contro WordPiece, carattere per carattere](../assets/subword-tokenization.svg)

**BPE (Byte-Pair Encoding).** Parti da un vocabolario a livello di carattere. Conta ogni coppia adiacente. Fondi la coppia più frequente in un nuovo token. Ripeti finché non raggiungi la dimensione di vocabolario desiderata. Algoritmo dominante: GPT-2/3/4, Llama, Gemma, Qwen2, Mistral.

**BPE a livello di byte.** Stesso algoritmo, ma sui byte grezzi (256 token di base) invece che sui caratteri Unicode. Garantisce zero token `[UNK]`: qualunque sequenza di byte si codifica. GPT-2 usa 50,257 token (256 byte + 50,000 merge + 1 speciale).

**Unigram.** Parti da un vocabolario enorme. Assegna a ogni token una probabilità unigramma. Pota iterativamente i token la cui rimozione aumenta di meno la log-verosimiglianza del corpus. Probabilistico in inferenza: può campionare le tokenizzazioni (utile per l'aumento dei dati tramite subword regularization). Usato da T5, mBART, ALBERT, XLNet, Gemma.

**WordPiece.** Fonde le coppie che massimizzano la verosimiglianza del corpus di addestramento invece della frequenza grezza. Usato da BERT, DistilBERT, ELECTRA.

**SentencePiece contro tiktoken.** SentencePiece è la libreria che *addestra* vocabolari (BPE o Unigram) direttamente su testo Unicode grezzo, codificando lo spazio come `▁`. tiktoken è l'*encoder* veloce di OpenAI per vocabolari già costruiti; non addestra.

Regola pratica:

- **Addestrare un nuovo vocabolario:** SentencePiece (multilingue, nessuna pre-tokenizzazione) oppure HF Tokenizers.
- **Inferenza veloce con il vocabolario GPT:** tiktoken (cl100k_base, o200k_base).
- **Entrambi:** HF Tokenizers — una sola libreria, addestramento + serving.

```figure
bpe-merge
```

## Costruiscilo

### Passo 1: BPE da zero

Vedi `code/main.py`. Il ciclo:

```python
def train_bpe(corpus, num_merges):
    vocab = {tuple(word) + ("</w>",): count for word, count in corpus.items()}
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for symbols, freq in vocab.items():
            for a, b in zip(symbols, symbols[1:]):
                pairs[(a, b)] += freq
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]
        merges.append(best)
        vocab = apply_merge(vocab, best)
    return merges
```

Tre fatti che l'algoritmo codifica. `</w>` marca la fine della parola, così "low" (suffisso) e "lower" (prefisso) restano distinti. La ponderazione per frequenza fa vincere presto le coppie più frequenti. La lista dei merge è ordinata: l'inferenza applica i merge nell'ordine di addestramento.

### Passo 2: codificare con i merge appresi

```python
def encode_bpe(word, merges):
    symbols = list(word) + ["</w>"]
    for a, b in merges:
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == a and symbols[i + 1] == b:
                symbols = symbols[:i] + [a + b] + symbols[i + 2:]
            else:
                i += 1
    return symbols
```

Ingenuo $O(n \cdot \lvert \text{merges} \rvert)$. Le implementazioni di produzione (tiktoken, HF Tokenizers) usano una ricerca per rango dei merge con code di priorità e girano in tempo quasi lineare.

### Passo 3: SentencePiece in pratica

```python
import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="corpus.txt",
    model_prefix="my_tokenizer",
    vocab_size=8000,
    model_type="bpe",          # or "unigram"
    character_coverage=0.9995, # lower for CJK (e.g. 0.9995 for English, 0.995 for Japanese)
    normalization_rule_name="nmt_nfkc",
)

sp = spm.SentencePieceProcessor(model_file="my_tokenizer.model")
print(sp.encode("untokenizable", out_type=str))
# ['▁un', 'token', 'izable']
```

Nota: nessuna pre-tokenizzazione richiesta, lo spazio è codificato come `▁`, `character_coverage` controlla con quanta decisione i caratteri rari vengono preservati invece di essere mappati su `<unk>`.

### Passo 4: tiktoken per vocabolari compatibili con OpenAI

```python
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
print(enc.encode("untokenizable"))        # [127340, 101028]
print(len(enc.encode("Hello, world!")))   # 4
```

Solo codifica. Veloce (backend Rust). Corrispondenza esatta con la tokenizzazione di GPT-4/5 per conteggio dei byte, stima dei costi e budget della finestra di contesto.

## Trappole che arrivano ancora in produzione nel 2026

- **Deriva del tokenizer.** Addestri sul vocabolario A, fai il deploy con il vocabolario B. Gli ID dei token differiscono; il modello produce spazzatura. Controlla l'hash di `tokenizer.json` nella CI.
- **Ambiguità degli spazi.** BPE "hello" contro " hello" produce token diversi. Specifica sempre in modo esplicito `add_special_tokens` e `add_prefix_space`.
- **Sotto-addestramento multilingue.** I corpus dominati dall'inglese producono vocabolari che spezzano gli alfabeti non latini in 5-10 volte più token. Lo stesso prompt costa 5-10 volte di più in giapponese/arabo su GPT-3.5. o200k_base ha risolto il problema in parte.
- **Spezzettamento delle emoji.** Una singola emoji può occupare 5 token. Verifica la gestione delle emoji quando fai il budget del contesto.

## Usalo

Lo stack del 2026:

| Situazione | Scelta |
|-----------|------|
| Addestrare da zero un modello monolingue | HF Tokenizers (BPE) |
| Addestrare un modello multilingue | SentencePiece (Unigram, `character_coverage=0.9995`) |
| Servire un'API compatibile con OpenAI | tiktoken (`o200k_base` per GPT-4+) |
| Vocabolario specifico di dominio (codice, matematica, proteine) | Addestra un BPE personalizzato sul corpus di dominio, uniscilo al vocabolario di base |
| Inferenza edge, modello piccolo | Unigram (i vocabolari più piccoli funzionano meglio) |

La dimensione del vocabolario è una decisione di scalabilità, non una costante. Euristica di massima: 32k per <1B parametri, 50-100k per 1-10B, 200k+ per multilingue/frontiera.

## Mettilo in produzione

Salva come `outputs/skill-bpe-vs-wordpiece.md`:

```markdown
---
name: tokenizer-picker
description: Pick tokenizer algorithm, vocab size, library for a given corpus and deployment target.
version: 1.0.0
phase: 5
lesson: 19
tags: [nlp, tokenization]
---

Given a corpus (size, languages, domain) and deployment target (training from scratch / fine-tuning / API-compatible inference), output:

1. Algorithm. BPE, Unigram, or WordPiece. One-sentence reason.
2. Library. SentencePiece, HF Tokenizers, or tiktoken. Reason.
3. Vocab size. Rounded to nearest 1k. Reason tied to model size and language coverage.
4. Coverage settings. `character_coverage`, `byte_fallback`, special-token list.
5. Validation plan. Average tokens-per-word on held-out set, OOV rate, compression ratio, round-trip decode equality.

Refuse to train a character-coverage <0.995 tokenizer on corpora with rare-script content. Refuse to ship a vocab without a frozen `tokenizer.json` hash check in CI. Flag any monolingual tokenizer under 16k vocab as likely under-spec.
```

## Esercizi

1. **Facile.** Addestra un BPE da 500 merge sul piccolo corpus di `code/main.py`. Codifica tre parole held-out. Quante hanno prodotto esattamente 1 token e quante più di 1?
2. **Medio.** Confronta il numero di token su 100 frasi di Wikipedia in inglese tra `cl100k_base`, `o200k_base` e un BPE SentencePiece che addestri tu con vocab=32k. Riporta il rapporto di compressione di ciascuno.
3. **Difficile.** Addestra lo stesso corpus con BPE, Unigram e WordPiece. Misura l'accuratezza a valle usando ciascuno su un piccolo classificatore di sentiment. La scelta sposta l'F1 di più di 1 punto?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| BPE | Byte-Pair Encoding | Fusione greedy delle coppie di caratteri più frequenti finché non si raggiunge la dimensione di vocabolario desiderata. |
| BPE a livello di byte | Mai token sconosciuti | BPE sui 256 byte grezzi; lo usano GPT-2 / Llama. |
| Unigram | Tokenizer probabilistico | Pota da un ampio insieme di candidati usando la log-verosimiglianza; usato da T5, Gemma. |
| SentencePiece | Quello degli spazi | Libreria che addestra BPE/Unigram su testo grezzo; lo spazio è codificato come `▁`. |
| tiktoken | Quello veloce | Encoder BPE di OpenAI con backend Rust per vocabolari già costruiti. Nessun addestramento. |
| Lista dei merge | I numeri magici | Lista ordinata di merge `(a, b) → ab`; l'inferenza li applica in ordine. |
| Copertura dei caratteri | Quanto è troppo raro? | Frazione dei caratteri del corpus di addestramento che il tokenizer deve coprire; tipicamente ~0.9995. |

## Letture consigliate

- [Sennrich, Haddow, Birch (2015). Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — il paper su BPE.
- [Kudo (2018). Subword Regularization with Unigram Language Model](https://arxiv.org/abs/1804.10959) — il paper su Unigram.
- [Kudo, Richardson (2018). SentencePiece: A simple and language independent subword tokenizer](https://arxiv.org/abs/1808.06226) — la libreria.
- [Hugging Face — Summary of the tokenizers](https://huggingface.co/docs/transformers/tokenizer_summary) — riferimento conciso.
- [OpenAI tiktoken repo](https://github.com/openai/tiktoken) — cookbook + elenco delle codifiche.
