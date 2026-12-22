# Multi-Token Prediction (MTP)

> Ogni LLM autoregressivo, da GPT-2 a Llama 3, si addestra con una loss per posizione: prevedere il token successivo. DeepSeek-V3 ha aggiunto una seconda loss per posizione: prevedere il token ancora dopo. I 14B di parametri extra (su un modello da 671B) sono stati distillati nel modello principale tramite il flusso del gradiente, e le head MTP addestrate sono state riutilizzate in inferenza come drafter per la speculative decoding, con un'accettazione superiore all'80%. Il throughput di generazione è aumentato di 1.8× senza costi aggiuntivi. Questa lezione costruisce il modulo MTP sequenziale del report tecnico di DeepSeek, calcola la loss e la disposizione dei parametri con head condivisa, e spiega perché l'MTP sequenziale mantiene la catena causale mentre l'MTP parallelo originale di Gloeckle et al. la spezzava.

**Type:** Build
**Languages:** Python (stdlib), Rust
**Prerequisites:** Phase 10 · 04 (pre-training a mini GPT), Phase 10 · 15 (speculative decoding)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Enunciare l'obiettivo di addestramento MTP e ricavare la loss congiunta sulle varie profondità di previsione.
- Spiegare la differenza tra le head MTP parallele di Gloeckle et al. (2024) e i moduli MTP sequenziali di DeepSeek-V3, e perché il design sequenziale preserva la catena causale.
- Calcolare l'overhead di parametri e memoria che i moduli MTP aggiungono a un'esecuzione di pre-addestramento.
- Implementare da zero un modulo MTP: l'embedding condiviso, il blocco transformer per ogni profondità, la proiezione e la head di output condivisa.

## Il problema

La previsione del token successivo è l'obiettivo di addestramento standard degli LLM. Ogni stato nascosto è supervisionato per prevedere una sola cosa: il token immediatamente seguente. È un segnale sorprendentemente debole. Gran parte dell'informazione in una sequenza va oltre un singolo token: struttura, coerenza, fattualità, flusso aritmetico. Il modello deve impararli accumulando molti segnali da un token su trilioni di token.

L'MTP si chiede: e se ogni stato nascosto fosse supervisionato per prevedere più token futuri insieme? Gloeckle et al. (Meta, 2024) hanno mostrato che aiuta. La loro implementazione metteva più head di output indipendenti sopra il backbone, ciascuna con un offset diverso da prevedere. Parallela e semplice, ma le head vedevano lo stesso stato nascosto senza alcun raffinamento gerarchico, e le previsioni non si concatenavano in modo causale, quindi non si potevano usare per la speculative decoding.

DeepSeek-V3 (dicembre 2024) ha riprogettato l'MTP come moduli sequenziali che mantengono la catena causale a ogni profondità di previsione. Il modello prevede `t+1` da `h_i^(0)`, poi prevede `t+2` da un nuovo stato nascosto `h_i^(1)` che combina `h_i^(0)` con l'embedding `E(t+1)`, e così via. Ogni profondità è un piccolo blocco transformer a sé. L'embedding condiviso e la head di output condivisa tengono contenuto l'overhead di parametri. Alla scala di DeepSeek-V3, sono 14B di parametri extra nei moduli MTP sopra i 671B di pesi del modello principale. Quel 2% di overhead ha comprato segnali di addestramento più densi E una bozza (draft) per la speculative decoding già pronta in inferenza.

Questa lezione costruisce da zero un singolo modulo MTP e la loss a D profondità. La matematica è ordinata. L'implementazione è di 150 righe.

## Il concetto

### La ricetta MTP sequenziale

DeepSeek-V3 aggiunge `D` moduli MTP sopra il modello principale. Il modello principale prevede `t_{i+1}`. Ogni modulo `k` (per `k = 1..D`) prevede il token `k` passi più avanti, `t_{i+k+1}`, dato un prefisso fino alla posizione `i`.

Il modulo `k` è composto da:

- Un blocco transformer `T_k` con la propria attenzione e il proprio MLP.
- Una matrice di proiezione `M_k` che combina lo stato nascosto della profondità precedente con l'embedding del token ground-truth della profondità successiva.
- L'embedding condiviso `E` (lo stesso del modello principale).
- La head di output condivisa `Out` (la stessa del modello principale).

In addestramento, per un prefisso fino alla posizione `i`, lo stato nascosto per ogni profondità è:

```math
\begin{aligned}
h_i^{(0)} &= \text{main model backbone at position } i \\
h_i^{(k)} &= T_k\Big( M_k \cdot \mathop{\mathrm{concat}}\big(\mathop{\mathrm{RMSNorm}}(h_i^{(k-1)}), \mathop{\mathrm{RMSNorm}}(E(t_{i+k}))\big) \Big) \quad \text{for } k \ge 1
\end{aligned}
```

La previsione per ogni profondità è:

```math
\text{logits}_{i+k+1} = \mathop{\mathrm{Out}}(h_i^{(k)}) \quad \text{for } k = 1, \ldots, D
```

La loss per ogni profondità è la cross-entropy rispetto al ground-truth `t_{i+k+1}`:

```math
L_k = \mathop{\mathrm{CE}}(\text{logits}_{i+k+1}, t_{i+k+1})
```

La loss congiunta sulle profondità:

```math
L_{\text{MTP}} = \frac{\lambda}{D} \sum_{k=1}^{D} L_k
```

`lambda` è un piccolo fattore di peso: DeepSeek-V3 usa 0.3 per il primo 10% dell'addestramento e 0.1 dopo. La loss totale di addestramento è `L_main + L_MTP`.

### Perché sequenziale e non parallelo

L'MTP parallelo originale di Gloeckle aveva D head di output, ciascuna applicata direttamente a `h_i^(0)`. Ogni head prevede `t_{i+k}` dallo stesso stato nascosto del backbone. Si addestra bene, ma le previsioni non sono condizionate l'una all'altra. Non puoi usare l'output di `head_1` per aiutare `head_2`: le head scattano in parallelo.

Il design sequenziale di DeepSeek-V3 costruisce `h_i^(k)` da `h_i^(k-1)` più l'embedding del token successivo reale `E(t_{i+k})`. Questo preserva la catena causale: per prevedere `t_{i+k+1}`, il modulo alla profondità `k` vede cosa c'era in `t_{i+k}`. È strutturalmente identico a come un decoder autoregressivo consuma il proprio output, e per questo i moduli MTP sono direttamente utilizzabili come drafter per la speculative decoding.

In inferenza: dai `h_i^(k-1)` e il `t_{i+k}` proposto al modulo `k`, e ottieni una previsione per `t_{i+k+1}`. Ripeti. È esattamente una bozza in stile EAGLE, con il modulo MTP addestrato come rete di draft. DeepSeek-V3 riporta un'accettazione superiore all'80% sul primo modulo MTP e uno speedup di ~1.8×.

### Conteggio dei parametri

Per un modello con dimensione nascosta `h` e vocabolario `V`:

- Modello principale: miliardi di parametri, più una head di output di dimensione `V * h`.
- Head di output condivisa: riusa quella del modello principale. Nessun parametro extra.
- Embedding condiviso: riusa quello del modello principale. Nessun parametro extra.
- Per ogni modulo MTP:
  - Proiezione `M_k`: `(2h) * h = 2h^2`.
  - Blocco transformer `T_k`: attenzione (`4h^2` per MHA) più MLP (tipicamente `8h^2` per SwiGLU con rapporto 8/3). Circa `12h^2` per blocco.

Extra totale per modulo: `~14h^2`. Per `h = 7168` di DeepSeek-V3, con D = 1 modulo: `~14 * 7168^2 = ~720M` parametri sulla carta. DeepSeek-V3 ne riporta 14B: la differenza è dovuta soprattutto al fatto che anche nel modulo MTP i layer expert sono MoE.

### Il vantaggio per la speculative decoding

Durante il pre-addestramento, i moduli MTP rallentano l'addestramento di circa il 10% (più calcolo in forward, loss extra). Il ritorno è doppio:

1. Segnale di addestramento più denso. Ogni stato nascosto vede D+1 target di supervisione. Effetto misurato su MMLU, GSM8K, MATH, HumanEval: miglioramenti costanti di qualche punto percentuale nelle ablation di DeepSeek-V3.

2. Draft per la speculative decoding gratuito in inferenza. Il modulo MTP è già addestrato a prevedere i token successivi. Riutilizzato come rete di draft, offre tassi di accettazione superiori all'80%. A quel livello, la spec decoding con N=3 o N=5 dà 1.8× di throughput. Il costo del 10% in tempo di addestramento si ripaga la prima volta che esegui l'inferenza.

### Relazione con EAGLE

EAGLE addestra un piccolo modello di draft SEPARATAMENTE dopo il pre-addestramento. L'MTP incorpora il draft nel pre-addestramento. I due approcci convergono su tassi di accettazione simili ma con pipeline diverse:

| Dimensione | EAGLE-3 | MTP (DeepSeek-V3) |
|-----------|---------|------------------|
| Quando si addestra | Dopo il pre-addestramento | Durante il pre-addestramento |
| Retrocompatibile con i pesi esistenti | Sì | No (serve riaddestrare) |
| Parametri del draft | 1-2 layer transformer | 1 blocco transformer + proiezione |
| Tasso di accettazione | 0.88-0.92 | 0.80+ a profondità 1 |
| Beneficio oltre lo speedup | Solo speculative decoding | Segnale di addestramento più denso + speedup |

```figure
multi-token-predict
```

## Costruiscilo

`code/main.py` costruisce da capo a fondo un singolo modulo MTP: embedding condiviso, proiezione, blocco transformer, head di output condivisa. Poi calcola la loss di cross-entropy per ogni profondità su una breve sequenza sintetica e stampa il numero di parametri per componente. Un vocabolario giocattolo di 32 token mantiene leggibili i numeri.

### Passo 1: tabella di embedding condivisa

Una singola tabella `vocab_size x hidden` è usata dal modello principale E da ogni modulo MTP a ogni profondità. Non una seconda copia: letteralmente lo stesso tensore.

### Passo 2: la combinazione per profondità

```python
def combine(prev_hidden, next_token_embed, M_k):
    # concat along feature dim, then project down to hidden
    concat = rms_norm(prev_hidden) + rms_norm(next_token_embed)  # vector addition stand-in
    projected = matvec(M_k, concat)
    return projected
```

Il vero DeepSeek-V3 concatena i due vettori normalizzati con RMSNorm in `[2h]` e li proietta con una matrice `h x 2h`. Il toy usa la somma di vettori per brevità con la sola stdlib.

### Passo 3: il blocco transformer alla profondità k

Self-attention più MLP. Nel toy, un blocco di attenzione lineare a un layer e un MLP SwiGLU mantengono visibile la struttura senza numpy.

### Passo 4: la head di output condivisa

Riusa la proiezione di output del modello principale. Logit sul vocabolario.

### Passo 5: loss per profondità

Cross-entropy di softmax(logits) rispetto al token ground-truth all'offset `k+1`. Aggrega sulle profondità con il fattore di scala `lambda / D`.

### Passo 6: conteggio dei parametri

Stampa il numero totale di parametri, il numero di quelli condivisi (embedding, head) e quello extra per modulo. Mostra il rapporto tra l'extra MTP e la dimensione del modello principale.

## Usalo

L'MTP è integrato in DeepSeek-V3 (dicembre 2024) e nella serie DeepSeek-R1. In inferenza:

- Lo stack di serving di DeepSeek consuma i moduli MTP come speculative decoder già di fabbrica.
- vLLM e SGLang hanno percorsi di integrazione per l'MTP di DeepSeek-V3 ad aprile 2026.
- Il tutorial ROCm SGLang di AMD mostra una configurazione specifica di speculative decoding con MTP, con uno speedup misurato di 1.8× sul checkpoint V3.

Quando usare l'MTP in una nuova esecuzione di pre-addestramento:

- Controlli l'intera pipeline di pre-addestramento e vuoi ottenere un segnale di addestramento più denso.
- Sai che servirai il modello su larga scala e vuoi la speculative decoding gratis.
- La tua dimensione nascosta è almeno 4096. Su scala 1B l'overhead pesa più di quanto il guadagno aiuti.

Quando non usarlo:

- Fine-tuning di un modello denso pre-addestrato esistente. Il modulo MTP non è addestrato.
- Modelli di ricerca in cui vuoi una baseline pulita con cui confrontarti. L'MTP cambia l'architettura.

## Mettilo in produzione

Questa lezione produce `outputs/skill-mtp-planner.md`. Data la specifica di un'esecuzione di pre-addestramento (dimensione del modello, dati, calcolo), restituisce un piano per integrare l'MTP: numero di profondità D, schedule di `lambda`, overhead di memoria e il collegamento della speculative decoding in inferenza.

## Esercizi

1. Esegui `code/main.py`. Mostra che la loss per profondità diminuisce in modo monotono man mano che il segnale sintetico si rafforza. Modifica il sintetico per usare uno schema fisso e verifica che le loss sia a profondità 1 sia a profondità 2 convergano.

2. Calcola l'overhead di parametri per un modello denso da 70B (hidden 8192, 80 layer) con D=1 modulo MTP. Confrontalo con l'overhead di 14B riportato da DeepSeek-V3. Spiega perché il numero di DeepSeek è più alto: il blocco transformer dell'MTP eredita la stessa struttura MoE, gonfiando il conteggio di parametri per modulo.

3. Implementa D=2 nel toy: aggiungi un secondo modulo MTP che prende $h^{(1)}$ e prevede `t_{i+3}`. Verifica che la loss congiunta e il conteggio dei parametri corrispondano alle equazioni 19-21 del paper DeepSeek.

4. Passa il toy all'MTP parallelo (stile Gloeckle): aggiungi D head di output sopra lo stato nascosto principale, ciascuna con un offset diverso da prevedere. Misura come si confrontano le loss per profondità con la versione sequenziale sullo stesso segnale sintetico. La versione sequenziale dovrebbe produrre una loss più bassa alla profondità k per k > 1, perché condiziona sulle previsioni intermedie.

5. Usa il modulo MTP addestrato come draft in stile EAGLE: chiama il modulo k per proporre `t_{i+k+1}` in inferenza. Misura il tasso di accettazione di questi token di draft rispetto alle previsioni del modello principale su una sequenza di test. Se raggiungi il 50%+ sul toy, hai riprodotto la proprietà empirica dell'MTP come draft.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Modulo MTP | "Blocco di loss extra" | Un piccolo blocco transformer più una proiezione che prevede un token `k` posizioni più avanti del modello principale |
| Profondità di previsione | "Quale offset" | L'intero `k` tale che il modulo `k` prevede `t_{i+k+1}` dal prefisso fino alla posizione `i` (il modello principale è la profondità 0 e prevede `t_{i+1}`) |
| MTP parallelo | "Stile Gloeckle" | D head indipendenti sullo stesso stato nascosto del backbone, senza catena condizionale |
| MTP sequenziale | "Stile DeepSeek-V3" | Ogni modulo condiziona sullo stato nascosto della profondità precedente più l'embedding del token successivo; preserva la catena causale |
| Head di output condivisa | "Riusa la head principale" | I moduli MTP chiamano la LM head del modello principale, non una proiezione di output separata |
| Embedding condiviso | "Riusa la tabella principale" | La stessa tabella di embedding del vocabolario è usata ovunque; nessun parametro duplicato |
| Matrice di proiezione $M_k$ | "Combina nascosto + token successivo" | Un layer lineare `h x 2h` che fonde lo stato nascosto precedente e l'embedding del token target nell'input della profondità successiva |
| Loss congiunta $L_{\text{MTP}}$ | "Loss extra mediate" | Media aritmetica delle loss di cross-entropy per profondità, scalata da `lambda` |
| Tasso di accettazione a profondità 1 | "Quanto spesso il draft MTP ha ragione" | La frequenza con cui la previsione top-1 del modulo MTP con D=1 coincide con la top-1 del modello principale; 80%+ su DeepSeek-V3 |
| Peso lambda | "Importanza della loss extra" | Fattore di scala per profondità; 0.3 a inizio addestramento, 0.1 in seguito su DeepSeek-V3 |

## Letture consigliate

- [DeepSeek-AI — DeepSeek-V3 Technical Report (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437) — la descrizione completa dell'MTP sequenziale (Sezione 2.2), incluse le equazioni della loss congiunta e lo speedup di 1.8× in inferenza
- [Gloeckle et al. — Better & Faster Large Language Models via Multi-token Prediction (arXiv:2404.19737)](https://arxiv.org/abs/2404.19737) — la baseline MTP parallela che il design di DeepSeek migliora
- [DeepSeek-V3 model card on Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V3) — 685B totali (671B principali + 14B MTP), note di deploy
- [Leviathan et al. — Fast Inference from Transformers via Speculative Decoding (arXiv:2211.17192)](https://arxiv.org/abs/2211.17192) — il framework di speculative decoding in cui si inserisce l'MTP
- [Li et al. — EAGLE-3 (arXiv:2503.01840)](https://arxiv.org/abs/2503.01840) — l'architettura di draft di EAGLE del 2025, la controparte con cui l'MTP compete
