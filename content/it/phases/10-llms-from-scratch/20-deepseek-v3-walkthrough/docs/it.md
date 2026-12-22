# Guida all'architettura di DeepSeek-V3

> La Phase 10 · Lezione 14 ha nominato le sei manopole architetturali che ogni modello open ruota. DeepSeek-V3 (dicembre 2024, 671B parametri totali, 37B attivi) le ruota tutte e sei e ne aggiunge altre quattro: Multi-Head Latent Attention, bilanciamento del carico senza loss ausiliaria, Multi-Token Prediction e addestramento con DualPipe. Questa lezione legge l'architettura di DeepSeek-V3 dall'alto in basso e ricava ogni conteggio di parametri dalla config pubblicata. Alla fine saprai spiegare perché il rapporto 671B/37B è la scommessa giusta e perché MLA + MoE insieme battono ciascuno dei due da solo alla frontiera.

**Type:** Learn
**Languages:** Python (stdlib, parameter calculator), Rust
**Prerequisites:** Phase 10 · 14 (open-model walkthroughs), Phase 10 · 17 (NSA), Phase 10 · 18 (MTP), Phase 10 · 19 (DualPipe)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Leggere la config di DeepSeek-V3 dall'alto in basso e spiegare ogni campo in termini delle sei manopole di GPT-2 più le quattro aggiunte specifiche di DeepSeek.
- Ricavare il numero totale di parametri (671B), il numero di parametri attivi (37B) e i componenti che contribuiscono a ciascuno.
- Calcolare l'ingombro della KV cache di MLA a 128k di contesto e confrontarlo con quanto pagherebbe un modello denso con lo stesso numero di parametri attivi e GQA.
- Enunciare le quattro innovazioni specifiche di DeepSeek (MLA, MTP, routing senza loss ausiliaria, DualPipe) e indicare quale parte dello stack di architettura/addestramento ciascuna prende di mira.

## Il problema

DeepSeek-V3 è il primo modello open di frontiera la cui architettura è significativamente diversa dalla famiglia Llama. Llama 3 405B è "GPT-2 con sei manopole ruotate". DeepSeek-V3 è GPT-2 con tutte e sei le manopole più quattro in più. Leggere la config di Llama 3 è un riscaldamento per leggere quella di DeepSeek, ma la struttura profonda (la forma del blocco di attenzione, la logica di routing, l'obiettivo in fase di addestramento) è abbastanza diversa da richiedere una guida a parte.

Il vantaggio di impararla: il rilascio dei pesi aperti di DeepSeek-V3 ha spostato il significato di "capacità di frontiera" nei modelli open. L'architettura è il progetto che molte esecuzioni di addestramento del 2026 stanno copiando. Capirla è un requisito di base per qualsiasi ruolo che tocchi l'addestramento o l'inferenza di LLM di frontiera.

## Il concetto

### Il nucleo invariante, ancora una volta

DeepSeek-V3 è ancora autoregressivo. Impila ancora blocchi decoder. Ogni blocco ha ancora attenzione più MLP più due RMSNorm. Usa ancora SwiGLU nell'MLP. Usa ancora RoPE. Pre-norm. Embedding con pesi condivisi (weight-tied). Stessa baseline di ogni Llama o Mistral.

### La novità: MLA al posto di GQA

Dalla Phase 10 · 14 sai che GQA riduce la KV cache condividendo K e V tra gruppi di head Q. Multi-Head Latent Attention (MLA) va oltre: K e V sono compressi in una rappresentazione latente condivisa a basso rango (il `kv_lora_rank`), poi decompressi per head al volo. La KV cache memorizza solo il latente: tipicamente 512 float per token per layer, non 8 x 128 = 1024 float.

A 128k di contesto, DeepSeek-V3 con MLA (un latente condiviso `c^{KV}` per token per layer; K e V derivano entrambi da questo latente tramite up-projection che possono essere assorbite nel matmul successivo):

```
kv_cache = num_layers * kv_lora_rank * max_seq_len * bytes_per_element
         = 61 * 512 * 131072 * 2
         = 7.6 GB
```

Una baseline ipotetica con GQA (forma di Llama 3 70B, 8 head KV, dimensione head 128) pagherebbe:

```
kv_cache = 2 * 61 * 8 * 128 * 131072 * 2
         = 30.5 GB
```

MLA è 4x più piccola di una cache GQA in stile Llama-3-70B a 128k di contesto.

Il compromesso: MLA aggiunge un passo di decompressione per ogni calcolo di attenzione (per head). Il calcolo extra è piccolo rispetto alla banda risparmiata. Vantaggio netto per l'inferenza a contesto lungo.

### Il routing: bilanciamento del carico senza loss ausiliaria

I router MoE decidono quali top-k expert elaborano ogni token. Un router ingenuo concentra troppo lavoro su pochi expert, lasciandone altri inattivi. Soluzione standard: aggiungere un termine di loss ausiliaria che penalizzi lo squilibrio di carico. Funziona, ma degrada leggermente le prestazioni sul compito principale.

DeepSeek-V3 introduce uno schema senza loss ausiliaria. Termini di bias per expert vengono aggiunti ai logit del router e regolati durante l'addestramento con una regola semplice: se l'expert `e` è sovraccarico, diminuisci `bias_e`; se è sottoutilizzato, aumentalo. Nessun termine di loss extra. L'addestramento resta pulito. Il carico degli expert resta bilanciato.

Effetto sulla loss principale: nessuno misurabile. Effetto sull'architettura MoE: più pulita, nessun iperparametro di loss ausiliaria da regolare.

### L'MTP: addestramento più denso + draft gratuito

Dalla Phase 10 · 18 sai che DeepSeek-V3 aggiunge D=1 modulo MTP che prevede il token due posizioni più avanti. In inferenza, il modulo addestrato viene riutilizzato come draft per la speculative decoding con accettazione superiore all'80%. In addestramento, ogni stato nascosto è supervisionato su D+1 = 2 target, fornendo un segnale più denso.

Parametri: 14B sopra i 671B principali. Overhead: 2.1%.

### L'addestramento: DualPipe

Dalla Phase 10 · 19 sai che DualPipe è una pipeline bidirezionale che sovrappone i chunk forward e backward alle comunicazioni all-to-all tra nodi. Alla scala di 2.048 H800 di DeepSeek-V3, recupera circa 245k GPU-ore che 1F1B avrebbe perso in bolle di pipeline.

### La config, campo per campo

Ecco la config di DeepSeek-V3 (semplificata):

```
hidden_size: 7168
intermediate_size: 18432   (dense MLP hidden size, used on first few layers)
moe_intermediate_size: 2048 (expert MLP hidden size)
num_hidden_layers: 61
first_k_dense_layers: 3    (first 3 layers use dense MLP)
num_attention_heads: 128
num_key_value_heads: 128   (formally equal to num_heads under MLA, but
                           the real compression is in kv_lora_rank)
kv_lora_rank: 512          (MLA latent dimension)
num_experts: 256            (MoE expert count per block)
num_experts_per_tok: 8      (top-8 routing)
shared_experts: 1           (always-on shared expert per block)
max_position_embeddings: 163840
rope_theta: 10000.0
vocab_size: 129280
mtp_module: 1               (1 MTP module at depth 1)
```

Analizziamola:

- `hidden_size=7168`: dimensione dell'embedding.
- `num_hidden_layers=61`: profondità totale in blocchi.
- `first_k_dense_layers=3`: i primi 3 blocchi usano un MLP denso di dimensione 18432. I restanti 58 usano MoE.
- `num_attention_heads=128`: 128 head di query.
- `kv_lora_rank=512`: K e V sono compressi in questa dimensione latente e decompressi per head.
- `num_experts=256, num_experts_per_tok=8`: ogni blocco MoE ha 256 expert e instrada i top-8.
- `shared_experts=1`: oltre ai 256 expert instradati, 1 expert sempre attivo contribuisce a ogni token. Pensalo come un "pavimento denso" che garantisce a ogni token qualcosa di affidabile.
- `moe_intermediate_size=2048`: dimensione nascosta dell'MLP di ciascun expert. Più piccola dell'MLP denso perché ce ne sono 256.

### Conteggio dei parametri

Il calcolo completo sta in `code/main.py`. Il riepilogo:

- Embedding: `vocab * hidden = 129280 * 7168 = ~0.93B`.
- Primi 3 blocchi densi: attenzione con MLA (~84M per blocco nel conteggio semplificato del calcolatore) + MLP SwiGLU denso (`3 * 7168 * 18432 = ~396M` per blocco) + norm. Circa 1.4B in totale.
- 58 blocchi MoE: attenzione con MLA (~84M) + 256 expert instradati (`3 * 7168 * 2048 = ~44M` ciascuno) + 1 expert condiviso (~44M) + router + norm. Circa 11.4B per blocco, inclusi tutti gli expert. Circa 661B per i 58 blocchi MoE.
- Modulo MTP: il modulo pubblicato è di 14B. Il calcolatore usa un sostituto denso di ~0.8B.

Totale complessivo: il calcolatore arriva a ~664B contro i 671B pubblicati per il modello principale. Il checkpoint su Hugging Face è di 685B perché aggiunge il modulo MTP da 14B ai 671B. Il divario residuo di ~1% viene da semplificazioni: il calcolatore salta le dimensioni RoPE disaccoppiate in MLA, la head di output non condivisa e alcuni piccoli tensori.

Parametri attivi per forward:

- Attenzione: 84M per layer * 61 = ~5.1B (tutti i layer si attivano).
- MLP attivo: primi 3 layer densi (`3 * 396M = ~1.2B`), 58 layer MoE ciascuno attivo con 8 expert instradati + 1 condiviso (`9 * 44M = ~396M` per layer, ~23B in totale). Circa 24B in tutto.
- Embedding + norm: ~0.9B.
- Totale attivo: ~30B dal calcolatore contro i 37B pubblicati. Gran parte del divario sta nell'attenzione: l'MLA completa, con le sue dimensioni RoPE e head di query e key più larghe, è più grande del conteggio semplificato. Il modulo MTP non conta nei 37B.

### Il rapporto 671B / 37B

Rapporto di sparsità 18x (i parametri attivi sono il 5.5% del totale). DeepSeek-V3 è il modello MoE di frontiera più sparso che abbia rilasciato pesi aperti. Mixtral 8x7B con rapporto 13/47 (28%) è molto più denso. Llama 4 Maverick con rapporto 17B/400B (4.25%) è comparabile. La scommessa di DeepSeek: a scala di frontiera, più expert con un rapporto di attivazione più basso producono una qualità migliore per FLOP attivo.

### Dove si colloca DeepSeek-V3

| Modello | Totale | Attivi | Rapporto | Attenzione | Idee nuove |
|-------|------|-------|-------|-----------|-------------|
| Llama 3 70B | 70B | 70B | 100% | GQA 64/8 | — |
| Llama 4 Maverick | 400B | 17B | 4.25% | GQA | — |
| Mixtral 8x22B | 141B | 39B | 27% | GQA | — |
| DeepSeek V3 | 671B | 37B | 5.5% | MLA 512 | MLA + MTP + aux-free + DualPipe |
| Qwen 2.5 72B | 72B | 72B | 100% | GQA 64/8 | estensione YaRN |

### Il seguito: R1, V4

DeepSeek-R1 (2025) è un'esecuzione di addestramento al ragionamento sul backbone di V3. R1 usa la stessa architettura. Ciò che è cambiato è la ricetta di post-addestramento (RL su larga scala su compiti verificabili), non l'architettura di pre-addestramento.

DeepSeek-V4 (se uscirà) dovrebbe mantenere MLA + MoE + MTP e aggiungere DSA (DeepSeek Sparse Attention), il successore di NSA della Phase 10 · 17. La linea è stabile: le innovazioni a livello di architettura si accumulano; ogni versione ruota altre manopole.

```figure
moe-routing
```

## Usalo

`code/main.py` è il calcolatore di parametri specializzato sulla forma di DeepSeek-V3. Eseguilo, confronta il suo output con i numeri del paper e usalo su varianti ipotetiche (256 expert contro 512, top-8 contro top-16, rango MLA 512 contro 1024).

Cosa osservare:

- Numero totale di parametri rispetto ai 671B pubblicati.
- Numero di parametri attivi rispetto ai 37B pubblicati.
- KV cache a 128k di contesto: il confronto MLA contro GQA.
- Ripartizione per layer, per vedere dove va davvero il budget dei parametri.

## Mettilo in produzione

Questa lezione produce `outputs/skill-deepseek-v3-reader.md`. Dato un modello della famiglia DeepSeek (V3, R1 o qualsiasi variante futura), produce una lettura dell'architettura componente per componente che nomina ogni campo della config, ricava i conteggi di parametri per componente e identifica quali delle quattro innovazioni specifiche di DeepSeek il modello usa.

## Esercizi

1. Esegui `code/main.py`. Confronta la stima del numero totale di parametri del calcolatore con i 671B pubblicati e individua da dove viene il delta. La Sezione 2 del paper ha l'itemizzazione completa.

2. Modifica la config per usare un rango MLA di 256 invece di 512. Calcola la dimensione risultante della KV cache a 128k di contesto. Quale riduzione percentuale ottieni, e a quale costo in espressività per head?

3. Confronta il routing di DeepSeek-V3 (256 expert, top-8) con una variante ipotetica (512 expert, top-8). I parametri totali crescono; quelli attivi restano gli stessi. Cosa compra in teoria la capacità extra di expert, e cosa costa in inferenza?

4. Leggi la Sezione 2.1 del technical report di DeepSeek-V3 (arXiv:2412.19437) su MLA. Spiega in tre frasi perché le matrici di decompressione di K e V possono essere "assorbite" nel matmul successivo per l'efficienza in inferenza.

5. DeepSeek-V3 usa l'addestramento in FP8 per la maggior parte delle operazioni. Calcola il risparmio di memoria di FP8 rispetto a BF16 per memorizzare i 671B di pesi. Come si intreccia con il budget di addestramento di 14.8T token?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| MLA | "Multi-Head Latent Attention" | Comprime K e V in un latente condiviso a basso rango (kv_lora_rank, tipicamente 512), decompresso per head al volo; la KV cache memorizza solo il latente |
| kv_lora_rank | "Dimensione di compressione MLA" | La dimensione del latente condiviso per K e V; DeepSeek-V3 usa 512 |
| First k dense layers | "I primi layer restano densi" | I primi layer di un modello MoE saltano il router MoE e usano un MLP denso per stabilità |
| num_experts_per_tok | "Routing top-k" | Quanti expert instradati si attivano per token; DeepSeek-V3 ne usa 8 |
| Expert condivisi | "Expert sempre attivi" | Expert che elaborano ogni token indipendentemente dal routing; DeepSeek-V3 ne usa 1 |
| Routing senza loss ausiliaria | "Bilanciamento con bias regolato" | Termini di bias per expert regolati durante l'addestramento per mantenere bilanciato il carico degli expert senza aggiungere un termine di loss |
| Modulo MTP | "Head di previsione extra" | Blocco transformer che prevede $t+2$ da $h^{(1)}$ e $E(t+1)$; addestramento più denso, draft gratuito per la speculative decoding |
| DualPipe | "Pipeline bidirezionale" | Schedule di addestramento che sovrappone il calcolo forward/backward all'all-to-all tra nodi |
| Rapporto di parametri attivi | "Sparsità" | active_params / total_params; DeepSeek-V3 arriva al 5.5% |
| Addestramento FP8 | "Addestramento a 8 bit" | Memorizzazione e molte operazioni di calcolo dell'addestramento in FP8; dimezza circa la memoria rispetto a BF16 con una piccola perdita di qualità |

## Letture consigliate

- [DeepSeek-AI — DeepSeek-V3 Technical Report (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437) — il documento completo su architettura, addestramento e risultati
- [DeepSeek-V3 model card on Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V3) — file di config e note di deploy
- [DeepSeek-V2 paper (arXiv:2405.04434)](https://arxiv.org/abs/2405.04434) — il predecessore che ha introdotto MLA
- [DeepSeek-R1 paper (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948) — il successore per l'addestramento al ragionamento sull'architettura di V3
- [Native Sparse Attention (arXiv:2502.11089)](https://arxiv.org/abs/2502.11089) — la direzione futura per l'attenzione della famiglia DeepSeek
- [DualPipe repository](https://github.com/deepseek-ai/DualPipe) — il riferimento per lo schedule di addestramento
