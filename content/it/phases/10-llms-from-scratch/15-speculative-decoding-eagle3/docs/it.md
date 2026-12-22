# Speculative Decoding ed EAGLE-3

> La Phase 7 · Lezione 16 ha dimostrato la matematica: la regola di rifiuto di Leviathan preserva esattamente la distribuzione del verifier. Questa lezione è la vista dello stack di addestramento sullo speculative decoding di produzione del 2026. EAGLE-3 ha trasformato il draft model da approssimazione economica a piccola rete costruita su misura, addestrata sugli stati nascosti del verifier stesso, e poi ha aggiunto un ciclo di test in fase di addestramento che allinea le distribuzioni di train e di inferenza. Risultato: speedup end-to-end da 3× a 6.5×, tassi di accettazione per token sopra 0.9 nella chat, nessun compromesso sulla distribuzione. Nel 2026 ogni stack di inferenza in produzione lo include di default.

**Type:** Build
**Languages:** Python (stdlib), Rust
**Prerequisites:** Phase 7 · 16 (speculative decoding math), Phase 10 · 12 (inference optimization)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Enunciare il teorema di Leviathan in una frase e dimostrare che il ciclo speculativo produce campioni identicamente distribuiti rispetto al verifier.
- Ripercorrere la progressione di due anni dallo spec-decoding classico (Leviathan 2023) a EAGLE, EAGLE-2 ed EAGLE-3, e indicare la limitazione esatta che ogni passo ha rimosso.
- Calcolare lo speedup atteso dal tasso di accettazione `α` e dal rapporto di costo draft-verifier `c`, e scegliere la lunghezza ottimale del draft `N` per ogni regime.
- Implementare da zero l'intero ciclo speculativo: draft, verifica, campionamento con rifiuto dal residuo, rollback della KV cache al rifiuto, emissione del bonus token in caso di accettazione completa.

## Il problema

La decodifica autoregressiva su un modello da 70B gira a circa 35 token al secondo su una H100. La GPU è ben lontana dalla saturazione. Il tetto è la banda di memoria: ogni token carica 70B di pesi dalla HBM, esegue un passo di aritmetica e produce un solo float. Le unità di calcolo restano per lo più inattive.

Lo speculative decoding trasforma questo problema in un problema di throughput che si può davvero risolvere. Un draft economico propone `N` token in `N` piccole forward pass. Il verifier gira una volta sul prefisso più tutti gli `N` draft. Se la distribuzione del verifier alla posizione `i` concorda con il draft (in un senso statistico che preciseremo), accettiamo; altrimenti rifiutiamo e campioniamo una correzione dalla distribuzione residua. Una sola forward del modello grande produce fino a `N+1` token accettati invece di uno.

Il teorema che conta è di Leviathan, Kalman, Matias (ICML 2023): la distribuzione di output è identica a quella che avrebbe prodotto il campionamento diretto dal verifier. Non approssimativamente. Identicamente. È l'intera ragione per cui lo speculative decoding è accettabile in produzione: è una pura ottimizzazione di latenza senza compromessi sulla qualità.

La Phase 7 · Lezione 16 ti ha dato la matematica. Questa lezione ti dà lo stack di addestramento. Un buon draft vale il doppio di speedup in più rispetto a un draft solo economico. EAGLE, EAGLE-2 ed EAGLE-3 (Li et al., 2024–2025) hanno trasformato «draft = versione più piccola dello stesso modello» in una disciplina ingegneristica precisa. I server di inferenza di produzione del 2026 usano EAGLE-3 di default.

## Il concetto

### L'invariante: il campionamento con rifiuto di Leviathan

Sia `p(t)` la distribuzione del draft per il token successivo dato un prefisso, e `q(t)` quella del verifier. Campiona un token di draft `d ~ p`. Accettalo con probabilità `min(1, q(d) / p(d))`. In caso di rifiuto, campiona dalla distribuzione residua `(q - p)_+ / ||(q - p)_+||_1`. I campioni risultanti sono distribuiti secondo `q`. Questo vale a prescindere da quanto sia scadente `p`: più è scadente, più spesso rifiuti, ma l'output resta esatto.

Impila `N` di queste chiamate una dopo l'altra usando una sola forward del verifier su `prefix + d_1 + ... + d_N`. Il verifier restituisce `q_1, q_2, ..., q_{N+1}` simultaneamente. Procedi da sinistra a destra. Al primo rifiuto in posizione `j`, campiona da `residual(q_j, p_j)` e fermati. In caso di accettazione completa, campiona un bonus token da `q_{N+1}`.

### Cosa determina lo speedup

Sia `α` il tasso di accettazione atteso per token di draft. Sia `c = cost(draft) / cost(verifier)` il rapporto di costo. Il numero atteso di token accettati per forward del verifier è:

```math
\mathbb{E}[\text{accepted}] = \frac{1 - \alpha^{N+1}}{1 - \alpha}
```

Il tempo totale atteso per token accettato è `(N * c + 1) / E[accepted]`. Minimizzalo rispetto a `N` e ottieni il punto ottimale. Per `α = 0.8, c = 0.05`: la `N` ottimale è circa 5–7, lo speedup è 3.2×. Per `α = 0.95, c = 0.02`: la `N` ottimale è circa 8–10, lo speedup arriva a 5×.

La singola leva più grande è `α`. Passare da `α = 0.6` (draft classico) a `α = 0.9` (EAGLE-3) a `N = 5` fisso porta da 2.2 token accettati attesi per forward del verifier a 4.1. Quasi il doppio del throughput con lo stesso verifier.

### La progressione di due anni

**Speculative classico (Leviathan, 2023).** Il draft model è un LLM più piccolo addestrato in modo indipendente, della stessa famiglia. Facile da collegare, `α ≈ 0.6`, speedup di circa 2× nel migliore dei casi.

**EAGLE-1 (Li et al., 2024).** Il draft è un piccolo transformer (di solito uno o due layer) che prende in input lo stato nascosto dell'ultimo layer del verifier e predice direttamente il token successivo. Poiché il draft vede la rappresentazione delle feature del verifier, la sua distribuzione è molto più vicina a quella del verifier. `α` sale a 0.7–0.8.

**EAGLE-2 (Li et al., 2024).** Aggiunge un albero di draft dinamico: invece di proporre un'unica sequenza di `N` token, propone un piccolo albero di candidati, valuta ciascuno con il verifier in una sola forward pass (tree attention) e percorre il cammino a probabilità più alta. La lunghezza del draft diventa adattiva a ogni passo. `α` per token del cammino accettato sale sopra 0.85.

**EAGLE-3 (Li et al., 2025, NeurIPS).** Due altre modifiche. Primo, elimina del tutto la loss di predizione delle feature: EAGLE-1/2 addestravano il draft a replicare gli stati nascosti del verifier, il che limita quanto i dati aiutino. EAGLE-3 si addestra direttamente sulla predizione del token. Secondo, il training-time test (TTT): durante l'addestramento del draft, rimette in input le predizioni precedenti del draft stesso su più passi, esattamente come avviene in inferenza. Questo allinea le distribuzioni di train e di test e ferma l'accumulo di errore. Speedup misurato: fino a 6.5× sulla chat, 38% di throughput in più a batch 64 in SGLang su H100.

### Rollback della KV cache

La verifica estende la KV cache del verifier di `N` voci in un solo passaggio. Se il rifiuto avviene in posizione `j`, il contenuto della cache oltre la posizione `j-1` è ora sbagliato. Due implementazioni comuni: scrivere in un buffer temporaneo e fare commit all'accettazione (vLLM, TensorRT-LLM), oppure tenere una KV cache fisica più una lunghezza logica e troncare al rifiuto. In entrambi i casi il costo del rollback è di byte per layer per head, trascurabile rispetto al costo della forward pass.

Per la ricerca ad albero di EAGLE-2, il verifier esegue l'attenzione con una maschera non causale che rispetta la topologia dell'albero. L'ingegneria è laboriosa, ma il calcolo è una normale chiamata a flash-attention con una maschera personalizzata.

### Architetture di draft nel 2026

| Strategia | Tipo di draft | `α` | Speedup | Costo di addestramento |
|----------|-----------|-----|---------|---------------|
| Classico | LLM piccolo separato | 0.55-0.70 | 1.8-2.3× | Nessuno (riusa un modello piccolo esistente) |
| Medusa | Head LM extra sul verifier | 0.65-0.75 | 2-3× | ~1B token di SFT |
| EAGLE-1 | Transformer a 1 layer sugli stati nascosti | 0.70-0.80 | 2.5-3× | ~60B token |
| EAGLE-2 | EAGLE-1 + albero di draft dinamico | 0.80-0.88 | 3-4× | ~60B token |
| EAGLE-3 | Fusione di feature multi-layer + TTT | 0.88-0.92 | 3.0-6.5× | ~60-200B token |
| Lookahead | Nessun draft (iterazione di Jacobi) | N/A | 1.3-1.6× | Nessuno |

La colonna `α` è il tasso di accettazione per token lungo il cammino accettato, su benchmark di chat, con un draft addestrato su dati di chat corrispondenti. È la fascia alta. La Phase 10 · 25 cita 0.82 per EAGLE-3 in un setup diverso, e la Phase 17 · 05 pianifica rollout di produzione con 0.6–0.8 sulla chat generica. Misura `α` sul tuo traffico prima di scegliere `N`.

Nella produzione del 2026: vLLM e SGLang usano EAGLE-3 di default quando disponibile, altrimenti EAGLE-2. TensorRT-LLM ha il percorso Medusa più veloce per i modelli pubblici di Meta e NVIDIA. llama.cpp include il draft classico per i deploy su CPU.

```figure
l5-spec-decode-eagle
```

## Costruiscilo

Vedi `code/main.py`. È il ciclo speculativo di Leviathan completo con tutti i pezzi: draft di N, passata parallela del verifier, rifiuto per posizione, campionamento dal residuo, bonus token, rollback della KV e verifica empirica che la distribuzione di output coincida con il campionamento diretto da `q`.

### Passo 1: la regola di rifiuto

```python
def accept(q_prob, p_prob, u):
    if p_prob <= 0:
        return True
    return u < min(1.0, q_prob / p_prob)
```

### Passo 2: la distribuzione residua

```python
def residual(q, p):
    raw = [max(0.0, qi - pi) for qi, pi in zip(q, p)]
    s = sum(raw)
    if s == 0:
        return list(q)
    return [r / s for r in raw]
```

### Passo 3: un passo speculativo completo

La funzione `spec_step` genera `N` token da `p`, poi li verifica tutti con un'unica valutazione parallela di `q`. Per ogni token di draft applica la regola di rifiuto e, al primo rifiuto, campiona la correzione dal residuo. Se tutto viene accettato, emette un bonus token da `q_{N+1}`.

### Passo 4: contabilità del rollback della KV

Il simulatore tiene traccia di un `kv_length` logico per worker. All'accettazione di `k` draft, `kv_length += k`. A un rifiuto in posizione `j`, la cache è già scritta oltre `j`, ma la lunghezza logica viene impostata a `prefix_length + j + 1`, cioè una posizione dopo il token di correzione. Le letture successive troncano alla lunghezza logica.

### Passo 5: il controllo di Leviathan

Esegui 50.000 passi speculativi. Conta la distribuzione empirica dei token accettati. Confrontala con 50.000 campioni diretti da `q`. La statistica chi-quadro dovrebbe stare ben sotto il valore critico. Il teorema regge anche in pratica.

### Passo 6: speedup in funzione di α

Fai variare la qualità del draft perturbando `p` rispetto a `q` con ampiezze diverse. Misura `α`, poi traccia i token attesi per chiamata al verifier in funzione di `α` e `N`. Il codice stampa una tabella che mostra come una qualità di draft da classe EAGLE-3 (`α ≈ 0.9`) sblocchi 4–5 token per chiamata al verifier.

## Usalo

`vllm serve` a livello di produzione con EAGLE-3:

```bash
vllm serve meta-llama/Llama-3.3-70B-Instruct \
  --speculative-config '{
    "model": "yuhuili/EAGLE3-LLaMA3.3-Instruct-70B",
    "num_speculative_tokens": 5,
    "method": "eagle3"
  }'
```

SGLang con EAGLE-3 a batch 64 su H100: circa 1.38× di throughput in più rispetto alla decodifica classica a batch 64, secondo il paper di EAGLE-3.

Quando ricorrere allo speculative decoding:

- Qualsiasi carico di chat interattiva in cui la latenza p50 conta più del throughput di picco.
- Generazione di codice e output strutturato (JSON, SQL). `α` è sopra 0.9 perché la distribuzione target è molto prevedibile.
- Generazione di testo lungo (migliaia di token). Lo speedup ammortizzato continua a rendere.

Quando non usarlo:

- Modelli molto piccoli (< 3B). Il draft non costa molto meno del verifier.
- Piccoli deploy su CPU a batch 1. L'overhead di memoria del draft model potrebbe non valerne la pena.
- Campionamento creativo a temperatura molto alta, dove `α` crolla.

## Mettilo in produzione

Questa lezione produce `outputs/skill-eagle3-tuner.md`. Dato un carico di inferenza (modello, batch size, latenza target, profilo del task), raccomanda una strategia di speculative decoding e i parametri di tuning (famiglia di draft, `N`, profondità dell'albero, passaggio dipendente dalla temperatura).

## Esercizi

1. Esegui `code/main.py`. Conferma che la statistica chi-quadro del controllo sulla distribuzione di Leviathan resti sotto il valore critico al 95% su 50.000 campioni.

2. Fai variare `N` da 1 a 10 con `α` fisso a 0.9 e `c` fisso a 0.04. Traccia i token attesi per chiamata al verifier e il tempo reale effettivo per token. Trova la `N` che minimizza il tempo reale. Spiega la forma della curva.

3. Modifica il codice per simulare la ricerca ad albero di EAGLE-2: a ogni passo il draft propone un albero di forma `[2, 2, 2]` (otto cammini candidati). Il verifier gira una volta e vince il cammino accettato a probabilità più alta. Calcola `α` per foglia e i token totali per chiamata al verifier. Confronta con lo spec-decoding a catena lineare a parità di calcolo.

4. Implementa un simulatore di rollback della KV in batch per due sequenze concorrenti. La sequenza A ha tutti i draft accettati; la sequenza B rifiuta in posizione 2. Mostra che il `kv_length` corretto viene aggiornato per ciascuna sequenza e che nessun lavoro va sprecato.

5. Leggi la Sezione 4 (Training-Time Test) del paper di EAGLE-3. Spiega in due frasi perché l'addestramento ingenuo del draft senza TTT soffre di exposure bias, e perché dare al draft le sue stesse predizioni durante l'addestramento lo risolve. Collega questo alla letteratura sullo scheduled sampling nel seq2seq.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Regola di Leviathan | «min(1, q su p)» | Accettazione/rifiuto di Bernoulli con probabilità `min(1, q(d)/p(d))`; preserva esattamente la distribuzione del verifier se al rifiuto campioni dal residuo |
| Distribuzione residua | «(q meno p) positivo, normalizzato» | `(q - p)_+` troncato a zero e rinormalizzato: la distribuzione corretta da cui campionare al rifiuto |
| Tasso di accettazione α | «quanto spesso il draft ha ragione» | Probabilità attesa di successo di Bernoulli per token sotto la regola di rifiuto; governa tutta la matematica dello speedup |
| EAGLE-1 | «draft sugli stati nascosti» | Draft a piccolo transformer condizionato sullo stato nascosto dell'ultimo layer del verifier (Li et al., 2024) |
| EAGLE-2 | «albero di draft dinamico» | EAGLE-1 più un albero di continuazioni candidate valutate con tree attention in una sola passata del verifier |
| EAGLE-3 | «training-time test» | Elimina la loss di predizione delle feature, si addestra sulla predizione diretta del token con il draft alimentato dai propri output durante l'addestramento |
| Training-time test (TTT) | «correzione dell'exposure bias» | Esegue il draft in modo autoregressivo durante l'addestramento così che le distribuzioni di input di train e test coincidano: l'analogo diretto dello scheduled sampling |
| Rollback della KV | «annulla i draft rifiutati» | Contabilità che riporta la KV cache del verifier alla lunghezza del prefisso accettato dopo un rifiuto |
| Bonus token | «quello gratis» | Quando tutti gli `N` draft sono accettati, campiona un token extra da `q_{N+1}` senza costo aggiuntivo del verifier |
| Tree attention | «verifica molti candidati insieme» | Attenzione con una maschera non causale che rispetta la topologia di un albero di draft; calcola `q_i` per ogni nodo dell'albero in una sola forward pass |

## Letture consigliate

- [Leviathan, Kalman, Matias — Fast Inference from Transformers via Speculative Decoding (arXiv:2211.17192, ICML 2023)](https://arxiv.org/abs/2211.17192) — il paper fondativo e il teorema di equivalenza
- [Chen et al. — Accelerating Large Language Model Decoding with Speculative Sampling (arXiv:2302.01318)](https://arxiv.org/abs/2302.01318) — introduzione indipendente e contemporanea, con una dimostrazione pulita
- [Li et al. — EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty (arXiv:2401.15077)](https://arxiv.org/abs/2401.15077) — EAGLE-1, draft condizionato sugli stati nascosti
- [Li et al. — EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees (arXiv:2406.16858)](https://arxiv.org/abs/2406.16858) — ricerca ad albero dinamica
- [Li et al. — EAGLE-3: Scaling up Inference Acceleration via Training-Time Test (arXiv:2503.01840, NeurIPS 2025)](https://arxiv.org/abs/2503.01840) — il default di produzione del 2026
- [Cai et al. — Medusa: Multiple Decoding Heads (arXiv:2401.10774)](https://arxiv.org/abs/2401.10774) — approccio alternativo senza draft
- [Documentazione di vLLM sullo Speculative Decoding](https://docs.vllm.ai/en/latest/features/spec_decode.html) — riferimento canonico di produzione con tutte le strategie collegate
