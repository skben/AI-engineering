# Modelli open: analisi delle architetture

> Nella Lezione 04 hai costruito da zero un GPT-2 Small. I modelli open di frontiera del 2026 sono la stessa famiglia con cinque o sei modifiche concrete. RMSNorm al posto di LayerNorm. SwiGLU al posto di GELU. RoPE al posto delle posizioni apprese. GQA o MLA al posto della MHA completa. Mixture-of-Experts su larga scala. La matematica che già conosci ne copre il 95%. Questa lezione legge fianco a fianco Llama 3, DeepSeek-V3, Mixtral, Qwen e Gemma e indica la riga esatta in cui ogni architettura diverge.

**Type:** Learn
**Languages:** Python (stdlib), Rust
**Prerequisites:** Phase 10, Lessons 04, 05, 12 (Pre-training, Scaling, Inference)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Leggere il config.json di Llama 3, Mistral, Mixtral, Gemma 2, Qwen 2.5 e DeepSeek-V3 e spiegare ogni campo
- Indicare la specifica modifica architetturale che ogni modello ha fatto rispetto a GPT-2 Small e giustificarla a partire dai principi primi
- Calcolare numero di parametri, dimensione della KV cache e memoria delle attivazioni di qualsiasi modello open a partire dalla sola configurazione
- Scegliere il modello open giusto per un target di deploy dati i vincoli di latenza, memoria e capacità

## Il problema

Nella Lezione 04 hai scritto 350 righe di numpy e hai ottenuto un modello in stile GPT-2. Llama 3 405B ha un rapporto tecnico di 200 pagine. Il tuo istinto dice che sono bestie diverse. Non lo sono. Le 200 pagine descrivono lo stesso oggetto con cinque o sei modifiche ben motivate, più mille dettagli implementativi sullo scaling. Lo scheletro (embedding, blocchi transformer, attenzione, MLP, norm, testa) è invariato.

Questa lezione è un diff. Per ogni grande famiglia di modelli open elenchiamo esattamente cosa è cambiato rispetto a GPT-2, perché e cosa è costato. Alla fine potrai leggere una model card nuova e ritradurla mentalmente nella baseline GPT-2.

Il vantaggio pratico: quando Meta rilascerà Llama 5 o DeepSeek rilascerà V4, non ti servirà un nuovo modello mentale. Guarderai la configurazione, vedrai quali delle manopole note si sono mosse e saprai quali sono le implicazioni a valle. Le architetture del 2026 sono una cassetta degli attrezzi finita. Ogni nuovo modello sceglie un sottoinsieme diverso.

## Il concetto

### Il nucleo invariante

Tutti i modelli open autoregressivi condividono:

- Matrice di embedding dei token (vocab_size x hidden_dim).
- Pila di N blocchi decoder: norm, self-attention, residuo, norm, MLP, residuo.
- Norm finale e testa lineare che proietta su vocab_size (spesso con pesi condivisi con gli embedding).
- Maschera causale, loss di cross-entropy sul token successivo.

Questa è la forma. Il resto sono manopole.

### Le sei manopole che si muovono davvero

In ogni modello open di frontiera del 2024-2026 vengono scelte, ancora e ancora, le stesse sei decisioni di progetto:

1. **Normalizzazione.** LayerNorm -> RMSNorm.
2. **Codifica posizionale.** Assoluta appresa -> RoPE (più varianti: YaRN, NTK).
3. **Attivazione.** GELU -> SwiGLU (o GeGLU).
4. **Condivisione delle head di attenzione.** MHA -> GQA -> MQA -> MLA.
5. **MLP denso o sparso.** Denso -> Mixture-of-Experts.
6. **Posizione della norm.** Resta la pre-norm. La post-norm è sparita.

Tutto il resto (schedule del learning rate, mix di dati, dimensione del batch, lunghezza del contesto) vive nella configurazione di addestramento, non nell'architettura. Sei manopole.

### Manopola 1: RMSNorm

LayerNorm sottrae la media, divide per la deviazione standard, scala e trasla. RMSNorm mantiene solo la scala:

```math
\mathop{\mathrm{RMSNorm}}(x) = \frac{x}{\sqrt{\mathop{\mathrm{mean}}(x^2) + \epsilon}} \cdot \gamma
```

Niente sottrazione della media. Niente bias. Una matmul in meno per token. Zhang e Sennrich (2019) hanno sostenuto che eguagliasse LayerNorm sulla traduzione automatica essendo più veloce del 10%. Ogni modello open moderno la usa.

Costo: nessuno. Beneficio: piccolo guadagno di throughput, codice più semplice.

### Manopola 2: RoPE

Gli embedding posizionali appresi erano in GPT-2 una tabella di lookup da 1024 slot. Il contesto 1025 è oltre la fine della tabella. I modelli non possono estrapolare oltre la lunghezza di addestramento.

Il Rotary Position Embedding (RoPE, Su et al. 2021) inietta la posizione ruotando a coppie ogni vettore Q e K prima del prodotto scalare dell'attenzione. L'angolo di rotazione è una funzione deterministica della posizione, quindi non c'è nulla da apprendere e nulla che si possa esaurire. Con trucchi di scaling (interpolazione NTK-aware, YaRN), un modello addestrato su contesto da 8k può estendersi a 128k in inferenza con una modesta perdita di accuratezza.

```
q_rotated = rotate(q, angle(pos))
k_rotated = rotate(k, angle(pos))
score = q_rotated . k_rotated
```

Ogni Llama, Mistral, Qwen, DeepSeek e Gemma usa RoPE. Gemma 2 usa un ibrido (RoPE sulla maggior parte dei layer, attenzione locale a finestra scorrevole sugli altri).

### Manopola 3: SwiGLU

L'MLP di GPT-2 è `x -> gelu(xW1 + b1) -> (...)W2 + b2`. SwiGLU (Shazeer 2020) sostituisce l'attivazione con un prodotto gated:

```math
\mathop{\mathrm{SwiGLU}}(x) = (xW_1) \cdot \mathop{\mathrm{sigmoid}}(xW_1) \cdot xV
```

Due proiezioni in parallelo invece di una, controllate dall'attivazione Swish. Empiricamente più forte in termini di perplexity per parametro. Llama 2 l'ha adottata e tutti l'hanno seguita. La dimensione nascosta dell'MLP si imposta di solito in modo che il numero totale di parametri coincida con quello dell'MLP denso originale: se GPT-2 usava `ff_dim = 4 * hidden`, SwiGLU usa `ff_dim = (2/3) * 4 * hidden = 8/3 * hidden`.

### Manopola 4: condivisione delle head di attenzione

GPT-2 usava la **Multi-Head Attention (MHA)**: ogni head ha le proprie proiezioni Q, K, V.

La **Multi-Query Attention (MQA, Shazeer 2019)** condivide un solo K e un solo V tra tutte le head. Riduce la KV cache di un fattore num_heads, cioè una riduzione da 12x a 32x su un modello tipico. L'accuratezza cala leggermente sui benchmark difficili.

La **Grouped-Query Attention (GQA, Ainslie et al. 2023)** è la via di mezzo: $G$ gruppi di head Q condividono un K e un V. Llama 3 8B usa GQA con 32 head Q e 8 head KV ($G=8$), quindi la KV cache si riduce di 4 volte rispetto alla MHA completa.

La **Multi-Head Latent Attention (MLA, DeepSeek 2024)** comprime K e V in un latente condiviso a basso rango, riproiettandoli verso l'alto per ogni head. Riduce ulteriormente la KV cache preservando l'espressività per head. DeepSeek-V2 e V3 ci si affidano per le prestazioni a contesto lungo.

| Schema | Head KV | KV cache | Accuratezza |
|--------|----------|----------|----------|
| MHA    | num_heads | completa | la migliore |
| GQA    | num_groups (G < num_heads) | riduzione di num_heads / G | quasi come MHA |
| MQA    | 1 | riduzione di num_heads | piccolo calo |
| MLA    | latente, decompressione per head | più piccola di MQA | quasi come MHA |

Per qualsiasi modello sopra i ~13B parametri, GQA o MLA è di fatto obbligatoria. La MHA completa su larga scala è un disastro per la KV cache.

### Manopola 5: Mixture of Experts

Un MLP denso attiva tutti i suoi parametri per ogni token. Un MLP MoE ha K esperti per blocco e un router che sceglie i top-k esperti per token (tipicamente top-2). Solo i pesi di quegli esperti vedono un forward pass per quel token.

```
router_logits = xW_r
indices, weights = top_k(router_logits, k=2)
output = sum_i weights[i] * expert[indices[i]](x)
```

Il vantaggio: puoi avere 64 esperti da 7B ciascuno (quindi un numero totale di parametri enorme) eseguendone solo 2 per token (quindi il calcolo per token eguaglia quello di un modello denso da 7B). Mixtral 8x7B ha 47B parametri totali ma ne attiva solo 13B per token. DeepSeek-V3 ha 671B parametri totali ma ne attiva solo 37B per token.

```mermaid
graph LR
    I["Token hidden state"] --> R["Router\n(linear -> softmax)"]
    R --> T["Top-k selection"]
    T --> E1["Expert 1\n(MLP)"]
    T --> E2["Expert 2\n(MLP)"]
    T --> EN["Expert 64\n(MLP, unused)"]
    E1 --> S["Weighted sum"]
    E2 --> S
    S --> O["Output"]

    style EN fill:#eeeeee,stroke:#999,color:#999
    style E1 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style E2 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style R fill:#1a1a2e,stroke:#e94560,color:#fff
```

Pro: stesso calcolo, più parametri, capacità maggiore. Contro: la memoria degli esperti deve comunque stare da qualche parte (quindi il serving richiede più VRAM di un equivalente denso), bilanciare il carico del router è difficile e il fine-tuning del router durante l'allineamento è un'area di ricerca a sé.

### Manopola 6: la pre-norm resta

Il transformer originale applicava la layer norm dopo ogni sottolayer. Ogni modello open da GPT-2 in poi la mette *prima* di ogni sottolayer. La pre-norm è decisamente più facile da addestrare in profondità. Non c'è nulla da discutere.

### Il diff modello per modello

Ecco la tabella che rende concreto tutto questo.

| Modello | Anno | Parametri totali | Parametri attivi | Norm | Attivazione | Posizione | Attenzione | MoE | Contesto |
|-------|------|-------------|---------------|------|-----------|----------|-----------|-----|---------|
| GPT-2 Small | 2019 | 124M | 124M | LayerNorm | GELU | Appresa | MHA (12 head) | no | 1k |
| Llama 3 8B | 2024 | 8B | 8B | RMSNorm | SwiGLU | RoPE | GQA (32/8) | no | 128k |
| Llama 3 70B | 2024 | 70B | 70B | RMSNorm | SwiGLU | RoPE | GQA (64/8) | no | 128k |
| Llama 3 405B | 2024 | 405B | 405B | RMSNorm | SwiGLU | RoPE | GQA (128/16) | no | 128k |
| Mistral 7B | 2023 | 7.2B | 7.2B | RMSNorm | SwiGLU | RoPE | GQA | no | 32k |
| Mixtral 8x7B | 2023 | 47B | 13B | RMSNorm | SwiGLU | RoPE | GQA | sì (8 esperti, top-2) | 32k |
| Gemma 2 9B | 2024 | 9B | 9B | RMSNorm (pre+post) | GeGLU | RoPE + finestra scorrevole | GQA | no | 8k |
| Qwen 2.5 72B | 2024 | 72B | 72B | RMSNorm | SwiGLU | RoPE (YaRN) | GQA (64/8) | no | 128k |
| DeepSeek V2 236B | 2024 | 236B | 21B | RMSNorm | SwiGLU | RoPE | MLA | sì (160 esperti, top-6) | 128k |
| DeepSeek V3 | 2024 | 671B | 37B | RMSNorm | SwiGLU | RoPE | MLA | sì (256 esperti, top-8) | 128k |
| Spark-X2.5 4B | 2026 | 4.1B | 4.1B | RMSNorm | GeGLU | RoPE + finestra scorrevole (3:1) | GQA (16/4), output con gate | no | 1M |

Scorri le colonne. RMSNorm è universale. SwiGLU o la sua cugina GeGLU è universale. RoPE è universale. GQA è universale sopra i 7B tranne quando è sostituita da MLA. La MoE è il fattore di differenziazione nella fascia alta.

### Leggere un config.json

Configurazione di Llama 3 8B:

```
{
  "hidden_size": 4096,
  "intermediate_size": 14336,
  "num_hidden_layers": 32,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "max_position_embeddings": 131072,
  "rope_theta": 500000.0,
  "rms_norm_eps": 1e-5,
  "vocab_size": 128256
}
```

Ogni campo corrisponde a qualcosa che hai già implementato.
Le configurazioni più recenti aggiungono alcuni campi che cambiano l'aritmetica, quindi il calcolatore
li legge quando sono presenti:

- `head_dim`: impostato esplicitamente quando non è `hidden_size / num_attention_heads`. Gemma 2 9B ha hidden 3584 e 16 head ma `head_dim` 256, quindi la sua proiezione Q è 3584 x 4096, non quadrata.
- `tie_word_embeddings`: se la testa LM riusa la matrice degli embedding. Llama 3 8B non li condivide, il che significa 525M parametri che ti sfuggono se conti l'embedding una sola volta.
- `layer_types` e `sliding_window`: quali layer prestano attenzione all'intero contesto e quali solo agli ultimi W token.

- `hidden_size`: dimensione dell'embedding.
- `intermediate_size`: dimensione nascosta dell'MLP (3.5x hidden, per via della matematica di SwiGLU).
- `num_hidden_layers`: profondità della pila.
- `num_attention_heads`: head Q.
- `num_key_value_heads`: head KV (GQA).
- `max_position_embeddings`: lunghezza del contesto di addestramento.
- `rope_theta`: frequenza base di RoPE. Meta l'ha portata dal valore predefinito di 10k a 500k per l'estrapolazione a contesto lungo.
- `rms_norm_eps`: stabilità numerica.
- `vocab_size`: token.

Da questi soli campi calcoli parametri totali, KV cache e memoria di picco delle attivazioni. Vedi `code/main.py` per le formule esatte.

### Budget di memoria delle attivazioni

Le attivazioni dominano la memoria di addestramento sopra qualche miliardo di parametri. La regola empirica per il pre-training (con gradient checkpointing):

```
activation_mem ~ batch_size * seq_len * hidden_size * num_layers * bytes_per_element
```

Per Llama 3 8B con batch 1, seq 8192, BF16, 32 layer, hidden 4096: circa 8 GB solo per le attivazioni con checkpointing, 40 GB senza. Per questo flash-attention e ring-attention contano: riscrivono il calcolo dell'attenzione in modo che le attivazioni entrino in memoria.

### Budget della KV cache

Per l'inferenza al contesto massimo:

```
kv_cache = 2 * num_layers * num_kv_heads * head_dim * max_seq_len * bytes_per_element
```

Llama 3 8B con contesto 128k, BF16, head_dim = hidden / num_heads = 128:
`2 * 32 * 8 * 128 * 131072 * 2 = 17.2 GB` per sequenza.

I pesi da 8B occupano 16 GB in BF16. La KV cache di una singola sequenza da 128k è più grande dei pesi. È questa la pressione sulla memoria che guida la ricerca su GQA, MLA e quantizzazione della KV cache.

La formula presuppone che ogni layer metta in cache l'intera sequenza. Un layer a finestra scorrevole ha bisogno solo degli ultimi W token, quindi per i modelli ibridi la somma va fatta layer per layer:

```
kv_cache = 2 * num_kv_heads * head_dim * bytes_per_element
           * (full_layers * max_seq_len + sliding_layers * min(W, max_seq_len))
```

Spark-X2.5 4B usa tre layer a finestra scorrevole ($W = 512$) per ogni layer di attenzione completa: 9 completi e 27 scorrevoli su 36. Al suo contesto da 1M di token sono circa 38.7 GB (36 GiB) per sequenza in BF16. Se tutti i 36 layer mettessero in cache l'intero contesto sarebbero 154.6 GB (144 GiB). I layer completi portano quasi tutto il costo, ed è per questo che il rapporto tra layer completi e scorrevoli è il numero da leggere per primo in un modello a contesto lungo.

### Quando vince ciascun modello

- **Singola GPU da 80GB, senza MoE**: Llama 3 8B, Mistral 7B, Gemma 2 9B. Facili da servire, tooling ampio.
- **Singolo nodo (8x80GB), grande capacità**: Llama 3 70B, Qwen 2.5 72B. La più alta capacità open di tipo denso.
- **La massima capacità open, accettando la complessità della MoE**: DeepSeek V3, Mixtral 8x22B. La migliore capacità per FLOP attivo.
- **Esigenze di contesto lungo**: Llama 3 (128k con scaling di RoPE), DeepSeek (vantaggio di MLA).
- **Serving a bassa latenza**: Gemma 2 9B (la finestra scorrevole riduce il calcolo a contesto lungo).
- **Contesto lungo con poca memoria**: modelli ibridi a finestra scorrevole come Spark-X2.5 4B, dove solo un quarto dei layer paga per il contesto completo.

```figure
rmsnorm-vs-layernorm
```

## Costruiscilo

Il codice della lezione è un calcolatore. Data una qualsiasi config.json, stampa il numero di parametri per componente, la KV cache al contesto massimo, il rapporto dell'MLP SwiGLU e un breve verdetto sull'architettura (densa / GQA / MLA / MoE).

```python
config = {
    "hidden_size": 4096, "intermediate_size": 14336,
    "num_hidden_layers": 32, "num_attention_heads": 32,
    "num_key_value_heads": 8, "vocab_size": 128256,
    "max_position_embeddings": 131072,
}
```

Lo script percorre l'architettura campo per campo, calcola il numero di parametri per embedding, attenzione (con la riduzione GQA e un `head_dim` esplicito quando la configurazione lo imposta), MLP (con espansione SwiGLU o GeGLU), layernorm e testa LM quando non è condivisa con l'embedding. Poi calcola la KV cache alla lunghezza di contesto indicata, layer per layer in modo che i layer a finestra scorrevole siano limitati alla loro finestra, e stampa un riepilogo.

Per i modelli densi i totali coincidono esattamente con i conteggi di parametri pubblicati: Llama 3 8B risulta 8,030,261,248, Gemma 2 9B 9,241,705,984 e Spark-X2.5 4B 4,112,079,360. Qwen 2.5 72B differisce di 819,200, che è l'Esercizio 1.

Vedi `code/main.py` per l'implementazione.

## Usalo

Esegui il calcolatore sulle configurazioni di Llama 3 8B, Mistral 7B, Mixtral 8x7B e DeepSeek V3 incluse nello script. Confronta le ripartizioni dei parametri. Nota che i modelli MoE hanno un numero totale di parametri che nasconde quello dei modelli densi ma un numero di parametri attivi spesso più piccolo. Nota che la KV cache di DeepSeek V3 è più piccola di quella di Llama 3 405B pur avendo più parametri totali: è MLA in azione.

Poi confronta Gemma 2 9B e Spark-X2.5 4B. Per entrambi, lo script stampa la KV cache che serve davvero e quella che servirebbe se ogni layer fosse ad attenzione completa. Gemma 2 alterna 1:1 a un contesto di 8k, quindi il risparmio è modesto. Spark-X2.5 va 3:1 con una finestra di 512 token a 1M, quindi il risparmio è di 4 volte.

Poi inserisci la configurazione di un qualsiasi modello che hai in locale, leggi il riepilogo e decidi se entra nella tua GPU.

## Mettilo in produzione

Questa lezione produce `outputs/skill-open-model-picker.md`. Dati un target di deploy (tipo di GPU, VRAM, lunghezza del contesto, budget di latenza) e un profilo di compito (chat, codice, ragionamento, contesto lungo), raccomanda un modello open, uno schema di quantizzazione dalla Lezione 11 e uno stack di inferenza dalla Lezione 12, con un ragionamento esplicito sulle sei manopole architetturali.

## Esercizi

1. Leggi la configurazione di Qwen 2.5 72B da HuggingFace. Calcola da zero i parametri totali. Confrontali con il valore riportato da HF e individua da dove viene l'eventuale differenza (arrotondamento di head dim, fattore di condivisione KV, ecc.).

2. DeepSeek V3 usa 256 esperti con routing top-8. Calcola il rapporto tra esperti attivati ed esperti totali e confrontalo con il top-2 su 8 di Mixtral 8x7B. Cosa implica il passaggio da sparso (25%) a sparso più denso (3%) in termini di capacità per FLOP?

3. Calcola la KV cache di Llama 3 405B con contesto 128k in FP8 e in BF16. In FP8 è la metà del valore BF16. Quante sequenze parallele puoi servire su un singolo nodo 8xH100 (80GB ciascuna = 640GB in totale, meno la memoria dei pesi)?

4. Gemma 2 alterna layer di attenzione completa e layer di attenzione a finestra scorrevole. Scrivi la matematica della KV cache quando metà dei layer usa una finestra scorrevole di 4096 token invece del contesto completo. Quanta memoria si risparmia a 8k di contesto totale?

5. Trova un modello open di frontiera recente, rilasciato dopo la stesura di questa lezione. Individua quali delle sei manopole ha scelto e se ha introdotto una settima manopola. Il corso sembrerà superato nel momento in cui esce una nuova architettura: l'obiettivo è aggiornare la tua tabella senza ricostruire il tuo modello mentale.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| RMSNorm | «LayerNorm senza la media» | Normalizza solo con la radice della media dei quadrati, con una scala appresa: più economica e paragonabile a LayerNorm |
| RoPE | «Posizioni rotatorie» | Ruota ogni vettore Q e K in coppie 2D di un angolo che dipende dalla posizione: estrapola oltre la lunghezza di addestramento con trucchi di scaling |
| SwiGLU | «La nuova attivazione dell'MLP» | Gated linear unit con Swish: `(xW1) * sigmoid(xW1) * xV`, standard in ogni modello open dal 2024 in poi |
| GQA | «Attenzione di compromesso» | Grouped-Query Attention: G gruppi di head Q condividono una head K e una V: riduce la KV cache senza il calo di accuratezza di MQA |
| MLA | «L'attenzione di DeepSeek» | Multi-Head Latent Attention: comprime K/V in un latente condiviso a basso rango e decomprime per head: la KV cache più piccola per i modelli grandi |
| MoE | «Esperti sparsi» | Mixture of Experts: N MLP per blocco, il router sceglie i top-k per token: parametri totali enormi, parametri attivi ridotti |
| Routing top-k | «Scegliere k esperti per token» | Il router calcola un punteggio per esperto e attiva i k più alti: k tipico va da 2 (Mixtral) a 8 (DeepSeek) |
| YaRN | «Allungare RoPE» | Yet another RoPE extension: interpola gli angoli rotatori per estendere il contesto da 8k a 128k+ in fase di inferenza |
| Attenzione a finestra scorrevole | «Non prestare attenzione a tutto» | Ogni token presta attenzione solo agli ultimi $W$ token: limita il costo dell'attenzione a $O(W)$ per token, usata in Gemma 2 e nel primo Mistral |
| Parametri attivi | «Quelli che girano per token» | Per i modelli MoE, il numero di parametri che vede un forward pass per token (molto più piccolo dei parametri totali): governa i FLOP per token |

## Letture consigliate

- [Dubey et al., 2024 -- "The Llama 3 Herd of Models"](https://arxiv.org/abs/2407.21783) -- il riferimento architetturale e di addestramento per la famiglia densa Llama 3
- [DeepSeek-AI, 2024 -- "DeepSeek-V3 Technical Report"](https://arxiv.org/abs/2412.19437) -- MLA più bilanciamento del carico senza loss ausiliaria più MoE da 671B
- [Jiang et al., 2024 -- "Mixtral of Experts"](https://arxiv.org/abs/2401.04088) -- il paper canonico sui modelli open MoE
- [Su et al., 2021 -- "RoFormer: Enhanced Transformer with Rotary Position Embedding"](https://arxiv.org/abs/2104.09864) -- il paper su RoPE
- [Shazeer, 2020 -- "GLU Variants Improve Transformer"](https://arxiv.org/abs/2002.05202) -- SwiGLU, GeGLU e simili
- [Ainslie et al., 2023 -- "GQA: Training Generalized Multi-Query Transformer Models"](https://arxiv.org/abs/2305.13245) -- il paper su GQA
- [Gemma 2 Team, 2024 -- "Gemma 2: Improving Open Language Models at a Practical Size"](https://arxiv.org/abs/2408.00118) -- attenzione ibrida completa + a finestra scorrevole, pre+post-norm
- [Qwen Team, 2024 -- "Qwen 2.5 Technical Report"](https://arxiv.org/abs/2412.15115) -- estensione del contesto con YaRN e ricette di addestramento a contesto lungo
