# BERT — Masked Language Modeling

> GPT prevede la parola successiva. BERT prevede una parola mancante. Una frase di differenza — e mezzo decennio di tutto ciò che ha la forma di un embedding.

**Type:** Build
**Languages:** Python, Rust
**Prerequisites:** Phase 7 · 05 (Full Transformer), Phase 5 · 02 (Text Representation)
**Time:** ~45 minutes

## Il problema

Nel 2018 ogni compito di NLP — sentiment, NER, QA, entailment — addestrava il proprio modello da zero sui propri dati etichettati. Non esisteva un checkpoint preaddestrato "capisci l'inglese" da cui fare fine-tuning. ELMo (2018) mostrò che si potevano preaddestrare embedding contestuali con una LSTM bidirezionale; aiutò ma non generalizzò.

BERT (Devlin et al. 2018) si chiese: e se prendessimo un encoder transformer, lo addestrassimo su ogni frase di internet e lo costringessimo a prevedere le parole mancanti dal contesto su entrambi i lati? Poi fai il fine-tuning di una sola testa sul tuo compito a valle. L'efficienza in termini di parametri fu una rivelazione.

Il risultato: nel giro di 18 mesi BERT e le sue varianti (RoBERTa, ALBERT, ELECTRA) dominarono ogni classifica di NLP esistente. Nel 2020 ogni motore di ricerca, pipeline di moderazione dei contenuti e sistema di ricerca semantica sulla Terra aveva un BERT dentro.

Nel 2026 i modelli solo-encoder sono ancora lo strumento giusto per classificazione, retrieval ed estrazione strutturata: girano 5–10× più veloci per token dei decoder e i loro embedding sono la spina dorsale di ogni stack di retrieval moderno. ModernBERT (dic 2024) ha spinto l'architettura a 8K di contesto con Flash Attention + RoPE + GeGLU.

## Il concetto

![Masked language modeling: scegli i token, mascherali, prevedi gli originali](../assets/bert-mlm.svg)

### Il segnale di addestramento

Prendi una frase: `the quick brown fox jumps over the lazy dog`.

Maschera il 15% dei token a caso:

```
input:  the [MASK] brown fox jumps [MASK] the lazy dog
target: the  quick brown fox jumps  over  the lazy dog
```

Addestra il modello a prevedere i token originali nelle posizioni mascherate. Poiché l'encoder è bidirezionale, prevedere `[MASK]` alla posizione 1 può usare `brown fox jumps` alle posizioni 2+. È la cosa che GPT non può fare.

### Le regole di mascheramento di BERT

Del 15% dei token selezionati per la predizione:

- L'80% viene sostituito con `[MASK]`.
- Il 10% viene sostituito con un token casuale.
- Il 10% viene lasciato invariato.

Perché non sempre `[MASK]`? Perché `[MASK]` non compare mai in inferenza. Addestrare il modello ad aspettarsi `[MASK]` nel 100% delle posizioni mascherate creerebbe uno shift di distribuzione tra preaddestramento e fine-tuning. Il 10% casuale + il 10% invariato mantiene il modello onesto.

### Next Sentence Prediction (NSP) — e perché è stata abbandonata

Il BERT originale si addestrava anche su NSP: date due frasi A e B, prevedere se B segue A. RoBERTa (2019) l'ha rimossa in un'ablazione e ha mostrato che NSP faceva male, non bene. Gli encoder moderni la saltano.

### Cosa è cambiato nel 2026: ModernBERT

Il paper ModernBERT del 2024 ha ricostruito il blocco con le primitive del 2026:

| Componente | BERT originale (2018) | ModernBERT (2024) |
|-----------|----------------------|-------------------|
| Posizionale | Assoluto appreso | RoPE |
| Attivazione | GELU | GeGLU |
| Normalizzazione | LayerNorm | RMSNorm pre-norm |
| Attenzione | Densa completa | Alternanza locale (128) + globale |
| Lunghezza del contesto | 512 | 8192 |
| Tokenizer | WordPiece | BPE |

E, a differenza dello stack del 2018, è nativo per Flash Attention. L'inferenza è 2–3× più veloce a lunghezza di sequenza 8K rispetto a DeBERTa-v3, con punteggi GLUE migliori.

### Casi d'uso che nel 2026 scelgono ancora un encoder

| Compito | Perché l'encoder batte il decoder |
|------|---------------------------|
| Retrieval / embedding per ricerca semantica | Contesto bidirezionale = migliore qualità dell'embedding per token |
| Classificazione (sentiment, intent, tossicità) | Un solo forward pass; nessun overhead di generazione |
| NER / etichettatura di token | Output per posizione, nativamente bidirezionale |
| Entailment zero-shot (NLI) | Testa di classificazione sopra l'encoder |
| Reranker per RAG | Punteggio cross-encoder, 10x più veloce dei reranker LLM |

```figure
transformer-residual
```

## Costruiscilo

### Passo 1: logica di mascheramento

Vedi `code/main.py`. La funzione `create_mlm_batch` riceve una lista di ID di token, la dimensione del vocabolario e una probabilità di mascheramento. Restituisce gli ID di input (con le maschere applicate) e le etichette (solo nelle posizioni mascherate, -100 altrove — la convenzione dell'ignore index di PyTorch).

```python
def create_mlm_batch(tokens, vocab_size, mask_prob=0.15, rng=None):
    input_ids = list(tokens)
    labels = [-100] * len(tokens)
    for i, t in enumerate(tokens):
        if rng.random() < mask_prob:
            labels[i] = t
            r = rng.random()
            if r < 0.8:
                input_ids[i] = MASK_ID
            elif r < 0.9:
                input_ids[i] = rng.randrange(vocab_size)
            # else: keep original
    return input_ids, labels
```

### Passo 2: eseguire la predizione MLM su un piccolo corpus

Addestra un encoder a 2 layer + testa MLM su un vocabolario di 20 parole, 200 frasi. Nessun gradiente: facciamo controlli di sanità con il forward pass. L'addestramento completo richiede PyTorch.

### Passo 3: confrontare i tipi di maschera

Mostra come la regola a tre vie mantenga il modello utilizzabile senza `[MASK]`. Prevedi su una frase non mascherata e su una frase mascherata. Entrambe dovrebbero produrre distribuzioni di token ragionevoli perché il modello ha visto entrambi i pattern in addestramento.

### Passo 4: testa di fine-tuning

Sostituisci la testa MLM con una testa di classificazione su un piccolo dataset di sentiment. Si addestra solo la testa; l'encoder è congelato. È lo schema che ogni applicazione di BERT segue.

## Usalo

```python
from transformers import AutoModel, AutoTokenizer

tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
model = AutoModel.from_pretrained("answerdotai/ModernBERT-base")

text = "Attention is all you need."
inputs = tok(text, return_tensors="pt")
out = model(**inputs).last_hidden_state   # (1, N, 768)
```

**I modelli di embedding sono BERT sottoposti a fine-tuning.** I modelli `sentence-transformers` come `all-MiniLM-L6-v2` sono BERT addestrati con loss contrastiva. L'encoder è lo stesso. È cambiata la loss.

**Anche i reranker cross-encoder sono BERT sottoposti a fine-tuning.** Classificazione di coppie su `[CLS] query [SEP] doc [SEP]`. L'attenzione bidirezionale tra query e documento è esattamente ciò che dà ai cross-encoder il loro vantaggio di qualità rispetto ai bi-encoder.

**Quando non scegliere BERT nel 2026.** Qualsiasi cosa generativa. L'encoder non ha un modo sensato di produrre token in modo autoregressivo. Inoltre: qualsiasi cosa sotto 1B di parametri in cui un piccolo decoder può eguagliare la qualità con più flessibilità (Phi-3-Mini, Qwen2-1.5B).

## Mettilo in produzione

Vedi `outputs/skill-bert-finetuner.md`. La skill delimita un fine-tuning di BERT (scelta del backbone, specifica della testa, dati, valutazione, criterio di arresto) per un nuovo compito di classificazione o estrazione.

## Esercizi

1. **Facile.** Esegui `code/main.py` e stampa la distribuzione delle maschere su 10,000 token. Conferma che ~15% sono selezionati e che, tra questi, ~80% diventano `[MASK]`.
2. **Medio.** Implementa il whole-word masking: se una parola è tokenizzata in subword, maschera tutte le subword insieme o nessuna. Misura se questo migliora l'accuratezza MLM su un corpus di 500 frasi.
3. **Difficile.** Addestra un piccolo BERT (2 layer, d=64) su 10,000 frasi di un dataset pubblico. Fai il fine-tuning del token `[CLS]` per il sentiment SST-2. Confronta con una baseline solo-decoder a parità di parametri — chi vince?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| MLM | "Masked language modeling" | Segnale di addestramento: sostituisci a caso il 15% dei token con `[MASK]`, prevedi gli originali. |
| Bidirezionale | "Guarda in entrambe le direzioni" | L'attenzione dell'encoder non ha maschera causale — ogni posizione vede ogni altra posizione. |
| `[CLS]` | "Il token del pooler" | Un token speciale anteposto a ogni sequenza; il suo embedding finale viene usato come rappresentazione a livello di frase. |
| `[SEP]` | "Separatore di segmento" | Separa sequenze accoppiate (es. query/doc, frase A/B). |
| NSP | "Next sentence prediction" | Il secondo compito di preaddestramento di BERT; mostrato inutile in RoBERTa, abbandonato dopo il 2019. |
| Fine-tuning | "Adattarsi a un compito" | Tieni l'encoder per lo più congelato; addestra una piccola testa sopra per il compito a valle. |
| Cross-encoder | "Un reranker" | Un BERT che riceve in ingresso sia la query sia il documento e produce un punteggio di rilevanza. |
| ModernBERT | "Il rinnovo del 2024" | Encoder ricostruito con RoPE, RMSNorm, GeGLU, attenzione alternata locale/globale, contesto 8K. |

## Letture consigliate

- [Devlin et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) — il paper originale.
- [Liu et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692) — come addestrare BERT nel modo giusto; elimina NSP.
- [Clark et al. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators](https://arxiv.org/abs/2003.10555) — il rilevamento dei token sostituiti batte MLM a parità di calcolo.
- [Warner et al. (2024). Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder](https://arxiv.org/abs/2412.13663) — il paper di ModernBERT.
- [HuggingFace `modeling_bert.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/bert/modeling_bert.py) — riferimento canonico dell'encoder.
