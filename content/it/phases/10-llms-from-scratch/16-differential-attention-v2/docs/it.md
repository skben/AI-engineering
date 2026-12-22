# Differential Attention (V2)

> L'attenzione softmax distribuisce una piccola quantità di probabilità su ogni token che non corrisponde alla query. Su 100k token quel rumore si accumula e sommerge il segnale. Il Differential Transformer (Ye et al., ICLR 2025) risolve il problema calcolando l'attenzione come differenza di due softmax, sottraendo il rumore di fondo condiviso. DIFF V2 (Microsoft, gennaio 2026) è la riscrittura pensata per lo stack di produzione: latenza di decodifica pari a quella di un Transformer di base, nessun kernel personalizzato, compatibilità con FlashAttention. Questa lezione copre il passaggio da V1 a V2 dall'inizio alla fine, con un'implementazione giocattolo funzionante dell'operazione di differenza che puoi eseguire in Python con la sola libreria standard.

**Type:** Build
**Languages:** Python (stdlib), Rust
**Prerequisites:** Phase 7 · 02 (self-attention), Phase 7 · 15 (attention variants), Phase 10 · 14 (architecture walkthrough)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Spiegare con precisione perché l'attenzione softmax ha un rumore di fondo e perché cresce con la lunghezza del contesto.
- Ricavare la formula della differential attention e spiegare perché la sottrazione cancella la componente di rumore condivisa preservando il segnale.
- Percorrere le differenze tra V1 e V2: cosa è diventato più veloce, cosa più semplice, cosa più stabile, e perché ogni modifica era necessaria per il pre-addestramento in produzione.
- Implementare la differential attention da zero in Python puro e verificare empiricamente la proprietà di cancellazione del rumore su una query sintetica fatta di segnale più rumore.

## Il problema

L'attenzione softmax standard ha una proprietà matematica che, su larga scala, diventa un problema operativo. Per una query `q`, i pesi di attenzione sono `softmax(qK^T / sqrt(d))`. La softmax non può mai produrre zeri esatti: ogni token che non corrisponde riceve una massa positiva. Quella massa residua è rumore, e cresce con la lunghezza del contesto. A 128k token, anche se ogni token non corrispondente riceve solo lo 0.0001% della probabilità, i 127,999 token messi insieme contribuiscono per circa il 13% del totale. Il modello deve imparare ad aggirare un rumore di fondo che cresce con il contesto.

Empiricamente questo si manifesta come interferenza tra le head di attenzione: citazioni allucinate nel RAG a contesto lungo, fallimenti di tipo lost-in-the-middle nei task di retrieval su 100k token e un sottile calo di accuratezza nei benchmark needle-in-haystack oltre i 32k. Il paper sul Differential Transformer (arXiv:2410.05258, ICLR 2025) ha misurato il divario: i DIFF Transformer raggiungono una perplessità più bassa, un'accuratezza più alta sui contesti lunghi e meno allucinazioni rispetto a modelli di base della stessa dimensione.

DIFF V1 aveva tre problemi che lo tenevano fuori dalle pipeline di pre-addestramento dei modelli di frontiera. La sua value cache andava caricata due volte per ogni passo di decodifica, richiedeva kernel CUDA personalizzati che rompevano la compatibilità con FlashAttention, e la sua RMSNorm per head destabilizzava l'addestramento lungo su scala 70B e oltre. DIFF V2 (blog Microsoft unilm, 20 gennaio 2026) li ha risolti tutti e tre. Questa lezione percorre entrambe le versioni, costruisce l'operatore di differenza e misura la cancellazione del rumore su una query giocattolo.

## Il concetto

### Il rumore di fondo della softmax

Per una query `q` e le chiavi `K = [k_1, ..., k_N]`, i pesi di attenzione sono:

```math
w_i = \frac{\exp(q \cdot k_i / \sqrt{d})}{\sum_j \exp(q \cdot k_j / \sqrt{d})}
```

Nessun `w_i` è mai zero. Se `k_i` è del tutto scorrelato da `q`, lo score `q . k_i` non è 0: oscilla intorno allo zero con varianza `||q||^2 / d`. Dopo la normalizzazione softmax, ogni token scorrelato contribuisce comunque per `O(1/N)` alla somma pesata. Il contributo totale dei token scorrelati è `O((N-1)/N) = O(1)`: non è una quantità piccola.

Il modello vorrebbe qualcosa di simile a un top-k netto: peso alto sui token corrispondenti, peso quasi nullo ovunque altrove. La softmax è troppo morbida per farlo direttamente.

### L'idea differenziale

Dividi le proiezioni Q e K di ogni head in due: $Q = (Q_1, Q_2)$ e $K = (K_1, K_2)$. Calcola due mappe di attenzione:

```math
\begin{aligned}
A_1 &= \mathop{\mathrm{softmax}}(Q_1 K_1^T / \sqrt{d}) \\
A_2 &= \mathop{\mathrm{softmax}}(Q_2 K_2^T / \sqrt{d})
\end{aligned}
```

Output:

```math
\mathop{\mathrm{DiffAttn}} = (A_1 - \lambda \cdot A_2) V
```

La sottrazione cancella qualunque distribuzione di rumore le due mappe abbiano in comune. Se entrambe le mappe hanno un peso più o meno uniforme sui 127k token scorrelati (e all'inizializzazione casuale lo avranno), quei pesi si annullano. Il segnale, cioè il peso concentrato sui pochi token davvero rilevanti, si annulla solo se compare in entrambe le mappe con la stessa intensità, cosa che non accade più una volta che il modello è addestrato.

`lambda` è uno scalare apprendibile per ogni head, parametrizzato come `lambda = exp(lambda_q1 dot lambda_k1) - exp(lambda_q2 dot lambda_k2) + lambda_init`. Può essere negativo. `lambda_init` vale di default un piccolo numero positivo, come 0.8.

### Perché ricorda la cancellazione del rumore con le cuffie

Pensa a due microfoni rumorosi che registrano la stessa voce. Entrambi captano chi parla più un rumore di fondo correlato. Sottrai un segnale dall'altro e il rumore condiviso scompare. La voce sopravvive perché i due segnali differiscono in fase o in ampiezza quanto basta per evitare una cancellazione completa. Il `lambda` di ogni head impara esattamente questo equilibrio.

### V1 contro V2: le differenze

V1 manteneva il numero di parametri uguale a quello del Transformer di base. Per avere due query per head dimezzava la dimensione della head. Questo costava espressività alla head e, cosa più dolorosa, dimezzava la value cache per head. La decodifica doveva caricare la value cache due volte per passo (una per ogni ramo softmax). Risultato: decodifica più lenta del modello di base nonostante lo stesso numero di parametri.

V2 raddoppia il numero di query head e lascia invariate le KV head (prendendo in prestito parametri dalla up-projection). La dimensione della head resta quella del modello di base. Dopo la sottrazione, la dimensione in più viene riproiettata verso il basso per combaciare con la proiezione $O_W$ del Transformer di base. Succedono tre cose insieme:

1. La velocità di decodifica eguaglia quella di base (la KV cache viene caricata una volta sola).
2. FlashAttention funziona senza modifiche (nessun kernel personalizzato).
3. L'intensità aritmetica in decodifica aumenta (più calcolo per byte caricato dalla HBM).

V2 elimina anche la RMSNorm per head che V1 usava per stabilizzare la sottrazione. Su scale di pre-addestramento della classe 70B, quella RMSNorm destabilizzava le fasi finali dell'addestramento. V2 la sostituisce con uno schema di inizializzazione più semplice che mantiene stabile l'addestramento senza il modulo aggiuntivo.

### Quando usarla

| Carico di lavoro | Beneficio |
|----------|---------|
| RAG a contesto lungo (64k+) | Mappe di attenzione più pulite, meno citazioni allucinate |
| Benchmark needle-in-haystack | Aumento sostanziale di accuratezza oltre i 32k |
| QA su più documenti | Meno interferenza tra documenti |
| Completamento di codice a 8k | Marginale, non vale la modifica architetturale |
| Chat brevi (< 4k) | Praticamente indistinguibile dal modello di base |

Il valore cresce con la lunghezza del contesto. A 4k token il rumore di fondo è abbastanza piccolo da rendere adeguata l'attenzione standard. A 128k ti sta danneggiando.

### Come si combina con le altre leve del 2026

| Caratteristica | Compatibile con DIFF V2? |
|---------|------------------------|
| GQA | Sì (V2 aumenta le Q head, non le KV head) |
| MLA (DeepSeek) | Sì in linea di principio, nessun paper pubblicato le combina |
| MoE | Sì (l'attenzione è indipendente dal blocco MLP) |
| RoPE | Sì (invariata) |
| YaRN / scaling del contesto lungo | Sì (proprio dove DIFF aiuta di più) |
| FlashAttention | Sì in V2 (era no in V1) |
| Speculative decoding | Sì (la modifica all'attenzione è invisibile al ciclo di spec-decode) |

```figure
differential-attention
```

## Costruiscilo

`code/main.py` implementa la differential attention in Python puro. Una query giocattolo con una struttura nota di segnale più rumore ti permette di misurare direttamente il rapporto di cancellazione del rumore.

### Passo 1: attenzione softmax standard

Operazioni matriciali con la libreria standard: liste di liste, moltiplicazione matriciale manuale, softmax con sottrazione del massimo per la stabilità numerica.

```python
def softmax(row):
    m = max(row)
    exps = [math.exp(x - m) for x in row]
    s = sum(exps)
    return [e / s for e in exps]
```

### Passo 2: dividere Q e K in due metà

Stile V1: dimezza la dimensione della head. Stile V2: mantieni la dimensione della head e raddoppia il numero di head. L'implementazione giocattolo usa V1 per chiarezza didattica: la matematica è identica, cambia solo la contabilità.

### Passo 3: due rami softmax + sottrazione

```python
A1 = [softmax([dot(q1, k) / scale for k in K1]) for q1 in Q1]
A2 = [softmax([dot(q2, k) / scale for k in K2]) for q2 in Q2]
diff_weights = [[a1 - lam * a2 for a1, a2 in zip(r1, r2)] for r1, r2 in zip(A1, A2)]
out = [[sum(w * v[j] for w, v in zip(row, V)) for j in range(d_v)] for row in diff_weights]
```

Nota: i pesi di output possono essere negativi. Va bene così: la value cache gestisce comunque contributi con segno. La successiva proiezione V assorbe il segno.

### Passo 4: misurare la cancellazione del rumore

Costruisci una sequenza sintetica di lunghezza 1024. Metti il token di segnale in una posizione nota e riempi il resto di rumore. Calcola (a) il peso dell'attenzione softmax standard sulla posizione del segnale e (b) il peso della differential attention. Misura il rapporto segnale/rumore in ciascun caso. La DIFF attention produce in modo affidabile un rapporto segnale/rumore più alto di un fattore 3x-10x, a seconda di quanto i due rami sono stati addestrati a differire.

### Passo 5: conteggio dei parametri V1 contro V2

Data una configurazione (hidden=4096, heads=32, d_head=128), stampa:

- Transformer di base: Q, K, V ciascuna di dimensione `hidden * hidden`, MLP a 4 * hidden.
- DIFF V1: Q, K ciascuna di dimensione `hidden * hidden`, V di dimensione `hidden * hidden` (invariata), dimensione della head dimezzata internamente. Aggiunge parametri `lambda` per head $(O(\text{heads} \cdot d_{\text{head}}))$.
- DIFF V2: Q di dimensione `2 * hidden * hidden`, K di dimensione `hidden * hidden`, V di dimensione `hidden * hidden`. La dimensione in più viene riproiettata verso il basso prima di $O_W$. Aggiunge gli stessi parametri `lambda`.

Il programma giocattolo misura il costo in parametri aggiuntivi di V2 (circa `hidden * hidden` in più per blocco di attenzione) e lo stampa.

## Usalo

Ad aprile 2026 DIFF V2 non è ancora disponibile in tutti i server di inferenza di produzione, ma l'integrazione è in corso in vLLM e SGLang. Nel frattempo lo schema compare in:

- Modelli di produzione a contesto lungo interni a Microsoft.
- Repliche di ricerca in diversi run di addestramento di modelli aperti che puntano a contesti da 256k in su.
- Architetture ibride che combinano la DIFF attention con la sliding-window attention su layer alternati.

Quando la useresti nel 2026:

- Addestri un nuovo modello da zero puntando a un contesto effettivo da 64k in su. Aggiungi la differential attention fin dall'inizio: riaddestrare dopo costa caro.
- Fai fine-tuning di un modello a contesto lungo in cui i fallimenti lost-in-the-middle dominano la tua eval. Una LoRA sulle proiezioni Q può approssimare la struttura DIFF.

Quando non la useresti:

- Servi un modello denso pre-addestrato con prestazioni stabili sul contesto lungo. Il costo del riaddestramento raramente si ripaga sui pesi esistenti.
- Il tuo contesto è sempre sotto i 16k. Il rumore di fondo è trascurabile.

## Mettilo in produzione

Questa lezione produce `outputs/skill-diff-attention-integrator.md`. Dati un'architettura di modello, una lunghezza di contesto obiettivo, un profilo di allucinazioni e un budget di addestramento, produce un piano di integrazione per aggiungere la differential attention a un nuovo run di pre-addestramento o a un fine-tuning LoRA.

## Esercizi

1. Esegui `code/main.py`. Verifica che il rapporto segnale/rumore riportato per la differential attention sia più alto di quello dell'attenzione softmax standard sulla query sintetica. Fai variare l'ampiezza del rumore e mostra il punto di incrocio in cui l'attenzione standard diventa inutilizzabile.

2. Calcola la differenza nel numero di parametri tra il modello di base e DIFF V1 e tra il modello di base e DIFF V2 per un modello della classe 7B (hidden=4096, heads=32, d_head=128, 32 layer). Mostra quali componenti hanno guadagnato parametri e quali sono rimasti uguali.

3. Leggi la Sezione 3 del paper su DIFF V1 (arXiv:2410.05258) e la Sezione 2 del blog Hugging Face su DIFF V2. In due frasi, spiega perché la RMSNorm per head di V1 era necessaria e perché V2 ha potuto rimuoverla senza causare divergenza nell'addestramento.

4. Implementa un'ablazione: calcola la differential attention con `lambda = 0` (solo la prima softmax) e con `lambda = 1` (sottrazione completa). Sulla query sintetica, misura come cambia il rapporto segnale/rumore lungo l'intervallo. Individua il `lambda` che massimizza il rapporto segnale/rumore.

5. Estendi il programma giocattolo a GQA + DIFF V2. Scegli 8 KV head e 32 Q head. Mostra che la dimensione della KV cache coincide con quella di un modello GQA di base con la stessa configurazione (8, 32).

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Differential attention | "Due softmax sottratte l'una all'altra" | Dividi Q e K in due metà, calcola due mappe softmax, sottrai la seconda (scalata per $\lambda$) dalla prima, poi moltiplica per V |
| Rumore di fondo | "La coda non nulla della softmax" | Il peso $O(1/N)$ che la softmax assegna a ogni token scorrelato, che sui contesti lunghi somma a $O(1)$ |
| lambda | "La scala della sottrazione" | Scalare apprendibile per head parametrizzato come `exp(lq1.lk1) - exp(lq2.lk2) + lambda_init`; può essere negativo |
| DIFF V1 | "La versione di ICLR 2025" | Il Differential Transformer originale; dimezza la dimensione della head per conservare il numero di parametri, richiede un kernel personalizzato, decodifica più lenta |
| DIFF V2 | "La correzione di gennaio 2026" | Raddoppia le Q head mantenendo le KV head; eguaglia la velocità di decodifica di base e funziona con FlashAttention |
| RMSNorm per head | "Lo stabilizzatore di V1" | Normalizzazione aggiuntiva che V1 applicava dopo la differenza; V2 l'ha rimossa per evitare instabilità nelle fasi finali dell'addestramento |
| Rapporto segnale/rumore | "Quanta attenzione va sprecata" | Rapporto tra il peso sulla vera posizione del segnale e il peso medio sulle posizioni scorrelate |
| Lost in the middle | "Modalità di fallimento del contesto lungo" | Fenomeno empirico per cui l'accuratezza del retrieval cala per i documenti al centro di un contesto lungo; la DIFF attention lo riduce |
| Intensità aritmetica | "FLOP per byte caricato" | Rapporto che V2 ha aumentato in decodifica raddoppiando le query per ogni caricamento KV; importante per la decodifica limitata dalla memoria |

## Letture consigliate

- [Ye et al. — Differential Transformer (arXiv:2410.05258, ICLR 2025)](https://arxiv.org/abs/2410.05258) — il paper originale con la teoria della cancellazione del rumore e le ablazioni sul contesto lungo
- [Microsoft unilm — Differential Transformer V2 (blog Hugging Face, gennaio 2026)](https://huggingface.co/blog/microsoft/diff-attn-v2) — la riscrittura per lo stack di produzione, con decodifica pari al modello di base e compatibile con FlashAttention
- [Understanding Differential Transformer Unchains Pretrained Self-Attentions (arXiv:2505.16333)](https://arxiv.org/abs/2505.16333) — analisi teorica del perché la sottrazione recupera la struttura dell'attenzione pre-addestrata
- [Shared DIFF Transformer (arXiv:2501.17900)](https://arxiv.org/html/2501.17900) — variante con condivisione dei parametri
- [Vaswani et al. — Attention Is All You Need (arXiv:1706.03762)](https://arxiv.org/abs/1706.03762) — il Transformer di base da cui DIFF parte
- [Liu et al. — Lost in the Middle (arXiv:2307.03172)](https://arxiv.org/abs/2307.03172) — il benchmark sul contesto lungo a cui punta la DIFF attention
