# T5, BART — Modelli encoder-decoder

> Gli encoder capiscono. I decoder generano. Rimettili insieme e ottieni un modello costruito per compiti input → output: tradurre, riassumere, riscrivere, trascrivere.

**Type:** Learn
**Languages:** Python, Rust
**Prerequisites:** Phase 7 · 05 (Full Transformer), Phase 7 · 06 (BERT), Phase 7 · 07 (GPT)
**Time:** ~45 minutes

## Il problema

GPT, solo decoder, e BERT, solo encoder, riducono ciascuno l'architettura del 2017 per uno scopo diverso. Ma molti compiti sono per natura input-output:

- Traduzione: inglese → francese.
- Riassunto: articolo di 5,000 token → riassunto di 200 token.
- Riconoscimento vocale: token audio → token di testo.
- Estrazione strutturata: prosa → JSON.

Per questi compiti l'encoder-decoder è la soluzione più pulita. L'encoder produce una rappresentazione densa della sorgente. Il decoder genera l'output e, a ogni passo, fa cross-attention su quella rappresentazione. L'addestramento è uno shift-by-one sul lato dell'output. Stessa loss di GPT, solo condizionata sull'output dell'encoder.

Due paper hanno definito il metodo moderno:

1. **T5** (Raffel et al. 2019). "Text-to-Text Transfer Transformer." Ogni compito di NLP riformulato come testo in ingresso, testo in uscita. Un'unica architettura, un unico vocabolario, un'unica loss. Pre-addestrato sulla predizione di span mascherati (corrompi degli span nell'input, decodificali nell'output).
2. **BART** (Lewis et al. 2019). "Bidirectional and Auto-Regressive Transformer." Autoencoder di denoising: corrompi l'input in più modi (rimescola, maschera, cancella, ruota) e chiedi al decoder di ricostruire l'originale.

Nel 2026 il formato encoder-decoder sopravvive dove la struttura dell'input conta:

- Whisper (voce → testo).
- Lo stack di traduzione di Google.
- Alcuni modelli di completamento / riparazione del codice con strutture distinte di contesto e modifica.
- Flan-T5 e varianti per compiti di ragionamento strutturato.

Il decoder-only si è preso la scena, ma l'encoder-decoder non è mai sparito.

## Il concetto

![Encoder-decoder con cross-attention](../assets/encoder-decoder.svg)

### Il ciclo forward

```
source tokens ─▶ encoder ─▶ (N_src, d_model)  ──┐
                                                 │
target tokens ─▶ decoder block                   │
                 ├─▶ masked self-attention       │
                 ├─▶ cross-attention ◀───────────┘
                 └─▶ FFN
                ↓
              next-token logits
```

Il punto cruciale: l'encoder gira una volta per input. Il decoder gira in modo autoregressivo, ma a ogni passo fa cross-attention sullo *stesso* output dell'encoder. Mettere in cache l'output dell'encoder è uno speedup gratuito per input lunghi.

### Pre-addestramento di T5 — span corruption

Scegli span casuali dell'input (lunghezza media 3 token, 15% del totale). Sostituisci ogni span con una sentinella unica: `<extra_id_0>`, `<extra_id_1>`, ecc. Il decoder produce solo gli span corrotti, ciascuno preceduto dalla sua sentinella:

```
source: The quick <extra_id_0> fox jumps <extra_id_1> dog
target: <extra_id_0> brown <extra_id_1> over the lazy
```

È un segnale più economico che predire l'intera sequenza. Nell'ablation del paper di T5 è competitivo con MLM (BERT) e prefix-LM (UniLM).

### Pre-addestramento di BART — denoising con più tipi di rumore

BART prova cinque funzioni di rumore:

1. Mascheramento di token.
2. Cancellazione di token.
3. Text infilling (maschera uno span, il decoder inserisce la lunghezza giusta).
4. Permutazione delle frasi.
5. Rotazione del documento.

La combinazione di text infilling + permutazione delle frasi ha dato i migliori risultati downstream. Il decoder ricostruisce sempre l'originale. L'output di BART è la sequenza completa, non solo gli span corrotti: quindi il calcolo per il pre-addestramento è più alto che in T5.

### Inferenza

Stessa generazione autoregressiva di GPT. Valgono greedy / beam / campionamento top-p. La beam search (larghezza 4–5) è lo standard per traduzione e riassunto, perché la distribuzione dell'output è più stretta che in una chat.

### Quando scegliere ciascuna variante nel 2026

| Compito | Encoder-decoder? | Perché |
|------|------------------|-----|
| Traduzione | Sì, di solito | Sequenza sorgente chiara; distribuzione dell'output fissa; la beam search funziona |
| Speech-to-text | Sì (Whisper) | La modalità di input è diversa da quella di output; l'encoder dà forma alle feature audio |
| Chat / ragionamento | No, decoder-only | Nessun "input" persistente: la conversazione è la sequenza |
| Completamento del codice | Di solito no | Vince il decoder-only con contesto lungo; modelli di codice come Qwen 2.5 Coder sono decoder-only |
| Riassunto | Vanno bene entrambi | BART e PEGASUS battono i vecchi baseline decoder-only; i moderni LLM decoder-only li eguagliano |
| Estrazione strutturata | Entrambi | T5 è pulito perché "testo → testo" assorbe qualsiasi formato di output |

La tendenza dal ~2022: il decoder-only si prende compiti che prima erano dell'encoder-decoder perché (a) gli LLM decoder-only con instruction tuning generalizzano a tutto tramite prompting, (b) un'architettura scala più facilmente di due, (c) RLHF presuppone un decoder. L'encoder-decoder resiste dove la modalità di input è diversa (voce, immagini) o dove conta la qualità della beam search.

```figure
encoder-decoder
```

## Costruiscilo

Vedi `code/main.py`. Implementiamo la span corruption in stile T5 su un corpus giocattolo: è il pezzo singolo più utile di questa lezione, perché da allora compare in ogni ricetta di pre-addestramento encoder-decoder.

### Passo 1: span corruption

```python
def corrupt_spans(tokens, mask_rate=0.15, mean_span=3.0, rng=None):
    """Pick spans summing to ~mask_rate of tokens. Return (corrupted_input, target)."""
    n = len(tokens)
    n_mask = max(1, int(n * mask_rate))
    n_spans = max(1, int(round(n_mask / mean_span)))
    ...
```

Il formato del target è la convenzione di T5: `<sent0> span0 <sent1> span1 ...`. L'input corrotto alterna i token invariati con i token sentinella nelle posizioni degli span.

### Passo 2: verifica del round-trip

Dati l'input corrotto e il target, ricostruisci la frase originale. Se la corruzione è reversibile, il forward pass è ben definito. È un controllo di sanità: l'addestramento vero non lo fa mai, ma il test costa poco e scova bug off-by-one nella contabilità degli span.

### Passo 3: rumore di BART

Cinque funzioni: `token_mask`, `token_delete`, `text_infill`, `sentence_permute`, `document_rotate`. Componine due e mostra il risultato.

## Usalo

Riferimento con HuggingFace:

```python
from transformers import T5ForConditionalGeneration, T5Tokenizer
tok = T5Tokenizer.from_pretrained("google/flan-t5-base")
model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")

inputs = tok("translate English to French: Attention is all you need.", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=32)
print(tok.decode(out[0], skip_special_tokens=True))
```

Il trucco di T5: il nome del compito va nel testo di input. Lo stesso modello gestisce decine di compiti perché ognuno è testo in ingresso, testo in uscita. Nel 2026 questo schema è stato generalizzato dai modelli decoder-only con instruction tuning, ma T5 lo ha codificato per primo.

## Mettilo in produzione

Vedi `outputs/skill-seq2seq-picker.md`. La skill sceglie tra encoder-decoder e decoder-only per un nuovo compito, in base alla struttura input-output e agli obiettivi di latenza e qualità.

## Esercizi

1. **Facile.** Esegui `code/main.py`, applica la span corruption a una frase di 30 token e verifica che concatenando i token sorgente non sentinella con gli span del target decodificato si riottiene l'originale.
2. **Medio.** Implementa il rumore `text_infill` di BART: sostituisci span casuali con un singolo token `<mask>`; il decoder deve inferire la lunghezza corretta dello span e il suo contenuto. Mostra un esempio.
3. **Difficile.** Fai il fine-tuning di `flan-t5-small` su un piccolo corpus inglese → pig-Latin (200 coppie). Misura il BLEU su un set separato di 50 coppie. Confrontalo con il fine-tuning di `Llama-3.2-1B` sugli stessi dati con lo stesso calcolo.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Encoder-decoder | "Transformer seq2seq" | Due stack: encoder bidirezionale per l'input, decoder causale con cross-attention per l'output. |
| Cross-attention | "Dove la sorgente parla al target" | Q del decoder × K/V dell'encoder. L'unico punto in cui l'informazione dell'encoder entra nel decoder. |
| Span corruption | "Il trucco di pre-addestramento di T5" | Sostituisci span casuali con token sentinella; il decoder produce gli span. |
| Obiettivo di denoising | "Il gioco di BART" | Applica una funzione di rumore all'input, addestra il decoder a ricostruire la sequenza pulita. |
| Token sentinella | "Il segnaposto `<extra_id_N>`" | Token speciali che marcano gli span corrotti nella sorgente e li rimarcano nel target. |
| Flan | "T5 con instruction tuning" | T5 sottoposto a fine-tuning su più di 1,800 compiti; ha reso l'encoder-decoder competitivo nel seguire istruzioni. |
| Beam search | "Strategia di decodifica" | Mantiene le top-k sequenze parziali a ogni passo; standard per traduzione/riassunto. |
| Teacher forcing | "Input in fase di addestramento" | Durante l'addestramento dai al decoder il vero token di output precedente, non quello campionato. |

## Letture consigliate

- [Raffel et al. (2019). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683) — T5.
- [Lewis et al. (2019). BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension](https://arxiv.org/abs/1910.13461) — BART.
- [Chung et al. (2022). Scaling Instruction-Finetuned Language Models](https://arxiv.org/abs/2210.11416) — Flan-T5.
- [Radford et al. (2022). Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) — Whisper, l'encoder-decoder canonico del 2026.
- [HuggingFace `modeling_t5.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/t5/modeling_t5.py) — implementazione di riferimento.
