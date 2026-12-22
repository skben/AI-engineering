# Native Sparse Attention (DeepSeek NSA)

> A 64k token, l'attenzione si mangia il 70-80% della latenza di decodifica. Ogni laboratorio di modelli aperti ha un piano per risolverlo. L'NSA di DeepSeek (miglior paper ad ACL 2025) è quello che si è affermato: tre rami di attenzione paralleli (token compressi a grana grossa, token a grana fine mantenuti in modo selettivo e finestre scorrevoli per il contesto locale) combinati tramite un gate appreso. È allineato all'hardware (adatto ai kernel), addestrabile in modo nativo (funziona nel pre-training, non è un'aggiunta in inferenza) e sulle decodifiche a 64k gira più veloce di FlashAttention eguagliando o superando la qualità dell'attenzione completa. Questa lezione costruisce i tre rami end-to-end e mostra perché la sparsità è differenziabile end-to-end.

**Type:** Build
**Languages:** Python (stdlib), Rust
**Prerequisites:** Phase 7 · 12 (KV cache, flash-attention), Phase 7 · 15 (attention variants), Phase 10 · 16 (differential attention)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Enunciare i tre rami di attenzione di NSA e cosa cattura ciascuno.
- Spiegare perché NSA è «addestrabile in modo nativo» mentre i precedenti metodi di attenzione sparsa lavoravano solo in inferenza.
- Calcolare il risparmio di calcolo di NSA rispetto all'attenzione completa a 64k di contesto in funzione della dimensione del blocco di compressione e del top-k di selezione.
- Implementare in Python stdlib la combinazione dei tre rami su una breve sequenza sintetica e verificare che i pesi del gate si comportino bene.

## Il problema

L'attenzione completa su una sequenza di lunghezza N costa tempo `O(N^2)` e KV cache `O(N)` per layer. A 64k token i numeri di calcolo e di banda di memoria sono catastrofici. Stima teorica misurata dal paper di NSA: l'attenzione pesa per il 70-80% della latenza totale di decodifica a 64k. Tutto ciò che sta a valle (TTFT, token/sec, costo per milione di token) è dominato dal costo dell'attenzione.

L'attenzione sparsa è la risposta ovvia. I tentativi precedenti si dividono in due categorie. La sparsità a schema fisso (finestra scorrevole, a passo, a blocchi locali) butta via informazione e fallisce nei task di recupero a lungo raggio. La sparsità in fase di inferenza (potatura della KV cache, H2O, StreamingLLM) viene applicata a un modello pre-addestrato con attenzione densa e recupera solo una frazione dello speedup potenziale, perché al modello non è mai stato chiesto di instradare l'informazione attraverso lo schema sparso.

Native Sparse Attention (Yuan et al., DeepSeek + PKU + UW, miglior paper ACL 2025, arXiv:2502.11089) fa entrambe le cose: uno schema di sparsità che il modello apprende durante il pre-training, implementato come algoritmo allineato al kernel che in inferenza consegna davvero il risparmio di calcolo. Tra due anni NSA, o un suo discendente diretto, sarà l'attenzione di default di ogni modello di frontiera a contesto lungo.

## Il concetto

### Tre rami paralleli

Per ogni query, NSA esegue l'attenzione tre volte, su tre viste diverse della KV cache:

1. **Ramo compresso.** I token sono raggruppati in blocchi di dimensione `l` (tipicamente 32 o 64). Ogni blocco viene compresso in un singolo token riassuntivo tramite un piccolo MLP appreso. La query presta attenzione a questi token compressi, ottenendo una vista a grana grossa dell'intera sequenza.

2. **Ramo selezionato.** Usando i punteggi di attenzione del ramo compresso, si individuano i top-k blocchi più rilevanti per la query corrente. I token a grana fine (non compressi) di quei blocchi vengono letti e la query presta attenzione a tutti. Pensa all'attenzione del ramo compresso come al segnale di instradamento per la selezione.

3. **Ramo a finestra scorrevole.** La query presta attenzione agli ultimi `W` token (tipicamente 512) per il contesto locale. Questo ramo cattura i pattern a corto raggio ricchi di struttura (sintassi, coreferenza locale) che gli altri due potrebbero perdere.

Le uscite dei tre rami sono combinate tramite un gate appreso per posizione:

```math
\text{out} = g_{\text{cmp}} \cdot \text{out}_{\text{cmp}} + g_{\text{sel}} \cdot \text{out}_{\text{sel}} + g_{\text{win}} \cdot \text{out}_{\text{win}}
```

`g_cmp, g_sel, g_win` sono pesi di gate prodotti da un piccolo MLP sulla query. Non devono sommare a 1: possono pesare i rami in modo indipendente.

### Perché è «addestrabile in modo nativo»

Il passo di selezione (top-k blocchi) è discreto. Le operazioni discrete interrompono il flusso del gradiente. I lavori precedenti sull'attenzione sparsa hanno o saltato la backprop attraverso la selezione (limitando l'addestramento) o usato rilassamenti continui che non davano vera sparsità in inferenza.

NSA aggira il problema: l'attenzione del ramo compresso È un'attenzione differenziabile a grana grossa sull'intera sequenza. L'operazione top-k si limita a riusare i punteggi di attenzione più alti del ramo compresso per scegliere quali blocchi a grana fine caricare. I gradienti raggiungono i punteggi del ramo compresso attraverso l'output del ramo compresso stesso, non attraverso la scelta dei blocchi. All'interno dei blocchi scelti, l'attenzione su chiavi e valori selezionati è attenzione ordinaria, quindi anche il loro contributo all'output finale è differenziabile. La scelta dell'indice `top_k` in sé non riceve gradiente: controlla soltanto quali blocchi vengono caricati dalla memoria.

Ecco perché NSA si può usare nel pre-training end to end. Il modello impara a instradare l'informazione attraverso i tre rami congiuntamente, producendo uno schema sparso che in inferenza consegna davvero lo speedup promesso.

### Kernel allineato all'hardware

Il kernel di NSA è progettato per le moderne gerarchie di memoria delle GPU. Il kernel carica le query per gruppi GQA (ciclo esterno), recupera i blocchi KV sparsi corrispondenti per ogni gruppo (ciclo interno) ed esegue l'attenzione in SRAM. Poiché ogni gruppo di query vede gli stessi blocchi selezionati (la selezione è per gruppo di query, non per head di query), i caricamenti KV sono ammortizzati sul gruppo. L'intensità aritmetica resta alta.

Il paper riporta kernel Triton che girano 9x più veloci di FlashAttention sulle decodifiche a 64k, con un rapporto di speedup che cresce con la lunghezza della sequenza. Sono forniti sia i kernel forward sia quelli backward.

### Il budget di calcolo

Sia `N` la lunghezza della sequenza, `l` la dimensione del blocco di compressione, `k` il numero di blocchi selezionati (top-k), `w` la finestra scorrevole, `b` la dimensione del blocco selezionato (tipicamente uguale a `l`).

- Ramo compresso: `O(N/l)` chiavi per query, quindi `O(N * N / l)` in totale.
- Ramo selezionato: `O(k * b)` chiavi per query, quindi `O(N * k * b)`.
- Ramo a finestra scorrevole: `O(w)` chiavi per query, quindi `O(N * w)`.

Totale: `O(N * (N/l + k*b + w))`.

Con `N = 64k, l = 64, k = 16, b = 64, w = 512`: il costo per query è `1000 + 1024 + 512 = 2536 chiavi`. L'attenzione completa è `64000 chiavi`. Riduzione di calcolo di 25x.

Con `N = 128k, l = 64, k = 16, b = 64, w = 512`: il costo per query è `2000 + 1024 + 512 = 3536 chiavi`. L'attenzione completa è `128000 chiavi`. Riduzione di 36x. Il beneficio cresce con la lunghezza della sequenza, ed è questo il punto.

### Come si confronta

| Metodo | Differenziabile | Speedup reale in inferenza | Recupero a lungo raggio |
|--------|---------------|----------------------|-------------------|
| Solo finestra scorrevole | sì | sì | fallisce |
| A passo / block-sparse | sì | sì | parziale |
| Potatura della KV (H2O, StreamingLLM) | N/A (in inferenza) | sì | parziale |
| MoBA (Moonshot) | parziale | sì | buono |
| NSA | sì (nativamente) | sì (9x a 64k) | eguaglia l'attenzione completa |

MoBA (Moonshot, arXiv:2502.13189) è stato pubblicato in contemporanea e segue un approccio simile del tipo «tre è meglio di uno», applicando il principio MoE ai blocchi di attenzione. NSA e MoBA sono le due architetture da conoscere per il pre-training a contesto lungo del 2026.

```figure
sliding-window-attention
```

## Costruiscilo

`code/main.py` implementa i tre rami su una breve sequenza sintetica e mostra:

- L'MLP di compressione (per chiarezza didattica si usa una semplice media come baseline; il vero NSA usa un MLP appreso).
- La selezione dei top-k blocchi guidata dai punteggi del ramo compresso.
- L'attenzione a finestra scorrevole sugli ultimi `w` token.
- La combinazione con gate.
- Una stampa del conteggio di calcolo a confronto con l'attenzione completa.

### Passo 1: comprimi i token in blocchi

```python
def compress(K, l):
    n = len(K)
    n_blocks = (n + l - 1) // l
    out = []
    for b in range(n_blocks):
        start, end = b * l, min((b + 1) * l, n)
        block = K[start:end]
        summary = [sum(row[d] for row in block) / len(block) for d in range(len(K[0]))]
        out.append(summary)
    return out
```

### Passo 2: attenzione del ramo compresso

Esegui l'attenzione softmax della query sulle chiavi compresse. I punteggi del ramo compresso fanno anche da segnale per la selezione top-k.

### Passo 3: selezione dei top-k blocchi

Scegli gli indici dei `k` blocchi compressi con il punteggio più alto. Carica i token originali non compressi di quei blocchi ed esegui l'attenzione su di essi.

### Passo 4: attenzione a finestra scorrevole

Prendi gli ultimi `w` token ed esegui su di essi l'attenzione standard.

### Passo 5: gate e combinazione

Un piccolo MLP sulla query produce tre pesi di gate. L'output finale è una somma pesata delle uscite dei tre rami.

### Passo 6: conteggio del calcolo

Stampa il numero di chiavi considerate per query per ciascun ramo e il totale. Confronta con `N` (attenzione completa). Su una sequenza sintetica di 1024 token con `l = 32, k = 4, w = 128`, NSA vede `32 + 128 + 128 = 288` chiavi per query contro 1024 dell'attenzione completa: 3.5x in meno.

## Usalo

NSA è in uso nella pipeline di pre-training a contesto lungo di DeepSeek. Stato di integrazione negli stack di inferenza pubblici ad aprile 2026:

- **DeepSeek interno**: nativo, i pesi pubblicati usano NSA o il suo successore DSA (Deepseek Sparse Attention).
- **vLLM**: supporto sperimentale a NSA in sviluppo per i pesi DeepSeek-V3.x.
- **SGLang**: benchmark NSA pubblicati; il percorso di produzione segue vLLM.
- **llama.cpp / CPU**: non supportato; l'overhead della scomposizione del kernel non vale la pena al throughput di una CPU.

Quando ricorrere a NSA:

- Un'esecuzione di pre-training o di addestramento continuativo con contesto da 64k in su e un budget di calcolo importante.
- Inferenza dei checkpoint a contesto lungo di DeepSeek. I pesi sono NSA-nativi.

Quando non usarlo:

- Servire un modello esistente pre-addestrato con attenzione densa. Non puoi adattare NSA a posteriori senza addestramento continuativo.
- Contesto sotto i 16k. L'overhead dei tre rami domina il risparmio.
- Chat interattiva a batch 1. La decodifica sensibile alla latenza ne beneficia, ma solo a contesti lunghi.

## Mettilo in produzione

Questa lezione produce `outputs/skill-nsa-integrator.md`. Data la specifica di un'esecuzione di pre-training a contesto lungo, produce un piano di integrazione di NSA: dimensione del blocco di compressione, top-k, finestra scorrevole, larghezza dell'MLP del gate, scelta del kernel e le specifiche eval a contesto lungo che giustificherebbero il cambio di architettura.

## Esercizi

1. Esegui `code/main.py` su una sequenza sintetica di 1024 token. Fai variare `(l, k, w)` su tre preset e stampa i conteggi di calcolo. Individua il preset che raggiunge il minor numero di chiavi per query mantenendo il 95% di recall rispetto all'attenzione completa su un test needle-in-haystack.

2. Sostituisci il compressore a media con un piccolo MLP appreso (2 layer, hidden 32). Addestralo su un task sintetico in cui il segnale è la media di un blocco. Misura il divario di perplexity rispetto alla baseline a media su dati held-out.

3. Implementa l'MLP del gate. Prende in input la query e produce tre scalari. Mostra che il gate si comporta in modo sensato: pesi quasi uniformi su query casuali, peso elevato sul ramo selezionato quando la query colpisce un blocco lontano.

4. Calcola il budget di memoria della KV cache per un modello 70B con NSA a 128k di contesto. Le head KV sono 8, la dimensione della head 128, BF16. Confronta con l'attenzione completa e con MLA (la Phase 10 · 14 ha mostrato i numeri di MLA). Individua la lunghezza di sequenza in cui la KV cache del ramo a grana fine di NSA eguaglia quella dell'attenzione completa.

5. Leggi la Sezione 4 del paper di NSA (arXiv:2502.11089) e spiega in tre frasi perché i punteggi di attenzione del ramo compresso vengono riusati per la selezione top-k invece di calcolare un punteggio di instradamento separato. Collega la risposta al flusso del gradiente.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Ramo compresso | «Vista a grana grossa» | Attenzione su chiavi mediate per blocco che fornisce contesto globale con $O(N/l)$ chiavi per query |
| Ramo selezionato | «I top-k blocchi» | Attenzione a grana fine sui `k` blocchi con i punteggi più alti del ramo compresso |
| Finestra scorrevole | «Contesto locale» | Attenzione sugli ultimi `W` token per i pattern a corto raggio |
| Addestrabilità nativa | «Pre-addestra con la sparsità attiva» | Lo schema di sparsità viene appreso durante il pre-training, non aggiunto in inferenza |
| Dimensione del blocco di compressione l | «Dimensione del gruppo per la vista grossolana» | Quanti token vengono fusi in un solo riassunto; tipicamente 32-64 |
| Top-k | «Blocchi da tenere» | Numero di blocchi compressi di cui vengono letti i token non compressi; tipicamente 16 |
| Finestra scorrevole W | «Raggio di attenzione locale» | Tipicamente 512; più corta danneggia la coerenza locale, più lunga spreca calcolo |
| Gate dei rami | «Come mescolare i tre» | Output di un MLP per posizione che pesa i contributi dei tre rami |
| Allineamento all'hardware | «Sparsità adatta ai kernel» | Schema sparso scelto in modo che il kernel GPU reale raggiunga lo speedup teorico |
| DSA | «Il successore di NSA» | Deepseek Sparse Attention, l'architettura che ha seguito NSA nella linea di DeepSeek |

## Letture consigliate

- [Yuan et al. — Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (arXiv:2502.11089, ACL 2025 Best Paper)](https://arxiv.org/abs/2502.11089) — il paper
- [DeepSeek-V3 Technical Report (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437) — la famiglia di architetture a cui NSA è destinato
- [Moonshot AI — MoBA: Mixture of Block Attention for Long-Context LLMs (arXiv:2502.13189)](https://arxiv.org/abs/2502.13189) — lavoro contemporaneo, attenzione su blocchi in stile MoE
- [Beltagy et al. — Longformer: The Long-Document Transformer (arXiv:2004.05150)](https://arxiv.org/abs/2004.05150) — le origini della finestra scorrevole
- [Xiao et al. — StreamingLLM: Efficient Streaming Language Models with Attention Sinks (arXiv:2309.17453)](https://arxiv.org/abs/2309.17453) — baseline di sparsità in inferenza che NSA migliora
- [Dao et al. — FlashAttention-2 (arXiv:2307.08691)](https://arxiv.org/abs/2307.08691) — la baseline di attenzione completa che i kernel NSA battono a 64k
