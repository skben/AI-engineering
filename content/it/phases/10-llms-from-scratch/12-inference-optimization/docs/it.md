# Ottimizzazione dell'inferenza

> Due fasi definiscono l'inferenza degli LLM. Il prefill elabora il tuo prompt in parallelo: è limitato dal calcolo (compute-bound). Il decode genera i token uno alla volta: è limitato dalla memoria (memory-bound). Ogni ottimizzazione punta a una delle due fasi, o a entrambe.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 10, Lessons 01-08 (Transformer architecture, attention)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Implementare la KV cache per eliminare il calcolo ridondante durante la generazione autoregressiva dei token
- Spiegare le fasi di prefill e decode dell'inferenza LLM e perché ciascuna ha un collo di bottiglia diverso (compute-bound contro memory-bound)
- Implementare i concetti di continuous batching e PagedAttention per massimizzare l'utilizzo della GPU con richieste concorrenti
- Confrontare le tecniche di ottimizzazione dell'inferenza (KV cache, speculative decoding, flash attention) e i loro compromessi tra throughput e latenza

## Il problema

Fai il deploy di Llama 3 70B su 4 GPU A100. Un singolo utente ottiene ~50 token al secondo. Sembra veloce. Poi 100 utenti colpiscono l'endpoint contemporaneamente. Il throughput scende a 3 token/secondo per utente. La tua bolletta GPU da 25.000$ al mese serve risposte più lente di quanto scriva un essere umano.

Il modello in sé non cambia tra 1 utente e 100 utenti. Stessi pesi, stessa architettura, stessa matematica. Cambia il modo in cui pianifichi il lavoro. L'inferenza ingenua spreca oltre il 90% del calcolo GPU disponibile. Un utente che aspetta il token 47 tiene occupato un intero slot del batch mentre il bus di memoria della GPU resta inattivo tra una matmul e l'altra. Nel frattempo, il prompt da 2.000 token di un nuovo utente potrebbe riempire quel tempo morto con calcolo utile.

Non è un problema di scalabilità. È un problema di scheduling. Le tecniche di questa lezione (KV caching, continuous batching, PagedAttention, speculative decoding, prefix caching) separano una bolletta di inferenza da 25k$/mese da una da 5k$/mese per lo stesso traffico.

vLLM che serve Llama 3 70B su 4 A100 da 80GB raggiunge ~50 token/secondo per utente con bassa concorrenza, e sostiene 15-25 TPS per utente con 100 richieste concorrenti grazie a continuous batching e PagedAttention. Senza queste ottimizzazioni, lo stesso hardware serve 5 TPS per utente a quella concorrenza. Stesse GPU, stesso modello, 4 volte il throughput.

## Il concetto

### Prefill contro decode

Ogni richiesta di inferenza LLM ha due fasi distinte.

Il **prefill** elabora l'intero prompt in input. Tutti i token sono noti, quindi l'attenzione può essere calcolata in parallelo sull'intera sequenza. È una grande moltiplicazione di matrici: i core della GPU restano occupati. Il collo di bottiglia è il calcolo: quanti FLOPS può fornire il tuo hardware al secondo. Una A100 fa 312 TFLOPS (BF16). Il prefill di un prompt da 4.096 token su un modello da 70B richiede ~400ms su una singola A100.

Il **decode** genera i token di output uno alla volta. Ogni nuovo token presta attenzione a tutti i token precedenti, ma a ogni forward pass viene prodotto un solo token. Le matrici dei pesi hanno la stessa dimensione del prefill, ma le moltiplichi per un singolo vettore invece che per una matrice. I core della GPU finiscono in microsecondi, poi aspettano che arrivi dalla memoria il blocco successivo di pesi. Il collo di bottiglia è la banda di memoria: quanto velocemente riesci a trasferire i pesi del modello dalla HBM alle unità di calcolo. Una A100 ha 2 TB/s di banda. Un modello da 70B in FP16 pesa 140 GB. Leggere l'intero modello una volta richiede 70ms: è il tuo limite inferiore per un singolo passo di decode.

```mermaid
graph LR
    subgraph "Prefill (compute-bound)"
        P1["All prompt tokens"] --> P2["Parallel attention"]
        P2 --> P3["Full matmul utilization"]
    end

    subgraph "Decode (memory-bound)"
        D1["One token at a time"] --> D2["Sequential generation"]
        D2 --> D3["Waiting on memory reads"]
    end

    P3 --> D1
```

Il **rapporto ops:byte** (detto anche intensità aritmetica) cattura questo compromesso. Misura quante operazioni esegui per ogni byte caricato dalla memoria.

```
ops:byte ratio = FLOPs per token / bytes read from memory
```

Durante il prefill con un batch di 4.096 token, esegui ~4.096 operazioni di moltiplicazione-accumulo per ogni peso caricato. Il rapporto è alto: sei compute-bound. Durante il decode con batch size 1, esegui ~1 operazione per peso caricato. Il rapporto è basso: sei memory-bound.

L'intuizione fondamentale: *il decode è memory-bound perché leggi l'intero modello per produrre un solo token*. Ogni ottimizzazione qui sotto riduce ciò che leggi, aumenta il batch di token elaborati per ogni lettura, oppure evita del tutto le letture.

### KV cache

Durante l'attenzione, la query di ogni token presta attenzione ai vettori key e value di ogni token precedente. Senza caching, generare il token N richiede di ricalcolare le proiezioni di key e value per tutti gli N-1 token precedenti. Il token 1 viene proiettato quando generi il token 2, poi di nuovo per il token 3, poi di nuovo per il token 4. Al token 1.000 hai proiettato il token 1 ben 999 volte.

La KV cache memorizza le proiezioni di key e value di tutti i token precedenti. Quando generi il token N, calcoli solo key e value del token N, poi li concateni con i K/V in cache dei token da 1 a N-1.

```mermaid
graph TD
    subgraph "Without KV Cache"
        A1["Token 5: recompute K,V for tokens 1-4"]
        A2["Token 6: recompute K,V for tokens 1-5"]
        A3["Token 7: recompute K,V for tokens 1-6"]
    end

    subgraph "With KV Cache"
        B1["Token 5: compute K5,V5, read K1-4,V1-4 from cache"]
        B2["Token 6: compute K6,V6, read K1-5,V1-5 from cache"]
        B3["Token 7: compute K7,V7, read K1-6,V1-6 from cache"]
    end
```

**Formula della memoria per la KV cache:**

```
KV cache size = 2 * num_layers * num_kv_heads * head_dim * seq_len * bytes_per_param
```

Per Llama 3 70B (80 layer, 8 KV head con GQA, head_dim=128, BF16):

```
per token: 2 * 80 * 8 * 128 * 2 bytes = 327,680 bytes = 320 KB
at 4,096 tokens: 320 KB * 4,096 = 1.28 GB
at 128K tokens: 320 KB * 131,072 = 40 GB
```

Una singola conversazione con contesto da 128K su Llama 3 70B consuma 40 GB di KV cache, metà della memoria di una A100. Con 100 utenti concorrenti da 4K token ciascuno, la sola KV cache richiede 128 GB. Per questo la gestione della KV cache è la sfida centrale dell'ottimizzazione dell'inferenza.

### Continuous batching

Lo static batching aspetta che arrivi un batch di N richieste, le elabora insieme e aspetta che *tutte* finiscano prima di accettarne di nuove. Se una richiesta ha bisogno di 500 token e un'altra di 10, la richiesta breve resta inattiva per 490 passi di decode dopo aver finito.

Il continuous batching (detto anche iteration-level batching) inserisce nuove richieste nel batch appena una qualsiasi richiesta termina. Il batch viene rivalutato a ogni passo di decode. Una richiesta che finisce dopo 10 token viene subito sostituita da una richiesta in attesa.

```mermaid
sequenceDiagram
    participant GPU
    participant R1 as Request 1 (50 tokens)
    participant R2 as Request 2 (10 tokens)
    participant R3 as Request 3 (30 tokens)
    participant R4 as Request 4 (waiting)

    Note over GPU: Static batching
    GPU->>R1: Process batch [R1, R2, R3]
    Note over R2: R2 done at step 10
    Note over R2: Wasting 40 steps...
    Note over R3: R3 done at step 30
    Note over R3: Wasting 20 steps...
    GPU->>R4: Finally start R4 at step 50

    Note over GPU: Continuous batching
    GPU->>R1: Process batch [R1, R2, R3]
    Note over R2: R2 done at step 10
    GPU->>R4: Insert R4 at step 11
    Note over R3: R3 done at step 30
```

Il miglioramento di throughput dipende da quanto variano le lunghezze degli output. Con lunghezze uniformi, il continuous batching eguaglia lo static batching. Con lunghezze variabili (il caso comune), il continuous batching può offrire un throughput 2-5 volte superiore perché gli slot della GPU non restano mai vuoti.

### PagedAttention

La KV cache di ogni richiesta è un blocco di memoria contiguo. Man mano che le richieste arrivano e se ne vanno, la memoria si frammenta, esattamente come la frammentazione della RAM nei sistemi operativi. Una richiesta da 4K token richiede 1.28 GB contigui. Anche se hai 2 GB liberi in totale, potresti non avere 1.28 GB *contigui*. O sprechi memoria o rifiuti la richiesta.

PagedAttention (da vLLM) applica alla KV cache la memoria virtuale in stile sistema operativo. Invece di allocare un blocco contiguo per richiesta, alloca «pagine» di dimensione fissa (tipicamente 16 token ciascuna). Le pagine possono stare ovunque nella memoria fisica della GPU. Una tabella delle pagine mappa le posizioni logiche della sequenza di ogni richiesta nelle posizioni fisiche delle pagine.

```mermaid
graph TD
    subgraph "Contiguous allocation"
        C1["Request A: 2GB block"]
        C2["[free: 0.5GB]"]
        C3["Request B: 1GB block"]
        C4["[free: 1.5GB -- but fragmented]"]
    end

    subgraph "PagedAttention"
        P1["Page pool: 256 pages of 16 tokens each"]
        P2["Request A: pages 3,7,12,45,88..."]
        P3["Request B: pages 1,4,9,22,67..."]
        P4["No fragmentation, no waste"]
    end
```

PagedAttention abilita anche il **copy-on-write** per i prefissi condivisi. Se 50 richieste condividono lo stesso system prompt, le pagine di KV cache di quel system prompt vengono memorizzate una sola volta e referenziate da tutte e 50 le richieste. Solo quando una richiesta diverge (messaggi utente diversi) ottiene pagine proprie. Questo riduce drasticamente l'uso di memoria nelle applicazioni con system prompt condivisi.

vLLM riporta uno spreco di memoria quasi nullo (~4% contro ~60-80% nell'allocazione ingenua) grazie a PagedAttention.

### Speculative decoding

Il decode è lento perché è sequenziale: generi un token, lo reimmetti, generi il successivo. Ma se potessi indovinare a basso costo i 5 token successivi e poi verificarli tutti insieme?

Lo speculative decoding usa un piccolo e veloce **modello draft** per generare K token candidati. Il grande **modello target** elabora poi tutti i K candidati in un singolo forward pass (che assomiglia a un prefill: parallelo, compute-bound, efficiente). Se il modello target concorda con le predizioni del modello draft, accetti tutti i K token nel tempo di un solo forward pass del target. Se è in disaccordo alla posizione j, accetti i token da 1 a j-1 e scarti il resto.

```mermaid
graph LR
    D["Draft model (1B)"] -->|"Generate 5 tokens<br/>~5ms"| C["Candidates: the cat sat on the"]
    C --> T["Target model (70B)"]
    T -->|"Verify all 5 in one pass<br/>~70ms"| V{"Match?"}
    V -->|"4 of 5 match"| A["Accept 4 tokens in 75ms<br/>vs 280ms sequential"]
    V -->|"Mismatch at pos 5"| R["Reject token 5<br/>Resample from target"]
```

Lo speedup dipende dal **tasso di accettazione**: quanto spesso le predizioni del modello draft coincidono con quelle del target. Per un Llama 3 8B che fa da draft per Llama 3 70B, tassi di accettazione del 70-85% sono tipici sul linguaggio naturale. Si traduce in un'accelerazione del decode di 2-3 volte.

Tre approcci allo speculative decoding:

| Metodo | Fonte del draft | Tasso di accettazione | Overhead |
|--------|-------------|-----------------|----------|
| Draft-target (Leviathan et al.) | Piccolo modello separato | 70-85% | Memoria del modello draft |
| EAGLE (Li et al.) | Testa leggera sul target | 75-90% | ~1% di parametri in più |
| Ricerca di n-grammi | Tabella di n-grammi di token | 40-60% | Trascurabile |

**EAGLE** addestra una piccola testa autoregressiva sopra gli hidden state del modello target. Predice l'embedding del token successivo usando le feature del penultimo layer del modello target. Poiché opera sulle rappresentazioni del modello target stesso (non su quelle di un modello separato), ottiene tassi di accettazione più alti con pochissima memoria extra. EAGLE-2 aggiunge un albero di draft dinamico che regola il numero di candidati in base al contesto.

Lo **speculative decoding con n-grammi** mantiene una tabella di continuazioni di n-grammi dal contesto corrente o da un corpus precostruito. Se il draft coincide con ciò che è comparso prima nella stessa conversazione (schemi ripetitivi, codice, output strutturato), scatta con zero overhead di rete neurale. I tassi di accettazione sono mediamente più bassi, ma il costo di ogni speculazione è praticamente nullo.

Lo speculative decoding è *matematicamente esatto*: la distribuzione dell'output è identica a quella del modello target. Non è un'approssimazione. Il passo di verifica garantisce che ogni token accettato abbia esattamente la probabilità che gli avrebbe assegnato il modello target.

### Prefix caching

Molte richieste condividono lo stesso prefisso. Il system prompt di un chatbot. Un blocco di contesto RAG. Un insieme di esempi few-shot. Senza prefix caching, ogni richiesta ricalcola da zero la KV cache di questi token condivisi.

Il prefix caching memorizza la KV cache dei prefissi comuni e la riusa tra le richieste. Quando arriva una nuova richiesta con un prefisso noto, il sistema copia (o referenzia) le voci di KV in cache e calcola il KV solo per il suffisso unico.

Per un system prompt da 2.000 token condiviso da tutte le richieste, il prefix caching elimina ~400ms di prefill per richiesta. A 100 richieste/secondo, risparmia 40 secondi di calcolo GPU al secondo, più del lavoro di una GPU intera.

La RadixAttention di SGLang implementa il prefix caching con un radix tree (trie) che indicizza i prefissi in base al contenuto dei token. Qualsiasi richiesta che corrisponde a un prefisso memorizzato ottiene gratis la sua KV cache. L'albero permette corrispondenze parziali del prefisso: se condividi 1.500 dei 2.000 token di prefisso con una voce in cache, riusi quei 1.500 e ricalcoli solo 500.

### Motori di inferenza

Tre motori dominano il serving LLM in produzione:

| Motore | Innovazione chiave | Ideale per |
|--------|---------------|----------|
| vLLM | PagedAttention, continuous batching | Serving generico, massima compatibilità |
| SGLang | RadixAttention (prefix caching), generazione strutturata | Chatbot multi-turno, decoding vincolato |
| TensorRT-LLM | Kernel fusion NVIDIA, quantizzazione FP8 | Massimo throughput su singola GPU con hardware NVIDIA |

**vLLM** è il punto di partenza predefinito. Supporta la più ampia gamma di modelli, gira su GPU di qualsiasi produttore (NVIDIA, AMD, Intel) e ottiene un forte throughput con PagedAttention + continuous batching. L'API compatibile con OpenAI significa che puoi usarlo in sostituzione di qualsiasi chiamata all'API OpenAI.

**SGLang** si basa sulle stesse fondamenta di vLLM ma aggiunge la RadixAttention per il prefix caching e un linguaggio specifico di dominio per programmi LLM strutturati. Se il tuo carico di lavoro comprende conversazioni multi-turno, uso degli strumenti o decoding vincolato (output JSON, generazione guidata da regex), SGLang spesso supera vLLM di 2-5 volte grazie al riuso dei prefissi.

**TensorRT-LLM** compila i modelli in kernel ottimizzati per GPU NVIDIA. Fonde le operazioni (attenzione + lineare + attivazione in un unico kernel), usa FP8 sulle GPU H100 e si integra con NVIDIA Triton Inference Server per il deploy in produzione. Ottiene il più alto throughput su singola GPU con hardware NVIDIA ma richiede più setup e funziona solo su GPU NVIDIA.

Numeri reali per Llama 3 70B (4 A100 da 80GB, BF16):

| Metrica | vLLM | SGLang | TensorRT-LLM |
|--------|------|--------|---------------|
| Throughput (1 utente) | ~50 TPS | ~55 TPS | ~65 TPS |
| Throughput (100 utenti) | ~2,500 TPS totali | ~3,200 TPS totali | ~3,000 TPS totali |
| Time to first token | ~400ms | ~300ms (prefix hit) | ~350ms |
| Contesto massimo | 128K | 128K | 128K |

### Il framework ops:byte

Non puoi ottimizzare ciò che non misuri. Il rapporto ops:byte ti dice se sei compute-bound o memory-bound, il che determina quali ottimizzazioni contano.

```
Compute roof: peak FLOPS of the GPU
Memory roof:  peak bandwidth * ops:byte ratio
```

Quando ops:byte è basso (decode, batch piccoli), raggiungi il tetto della banda di memoria. Aggiungere calcolo (clock più alto, più core) non aiuta. Devi ridurre le letture dalla memoria (quantizzazione, compressione della KV cache) o aumentare la dimensione del batch per ammortizzare le letture su più lavoro utile.

Quando ops:byte è alto (prefill, batch grandi), raggiungi il tetto del calcolo. Ottimizzare la banda di memoria non aiuta. Servono GPU più veloci, kernel fusion o precisione ridotta per spremere più FLOPS.

| Scenario | ops:byte | Limite | Ottimizza con |
|----------|----------|-------|---------------|
| Prefill, batch=1 | ~4,096 | Calcolo | Kernel fusion, FP8 |
| Decode, batch=1 | ~1 | Memoria | Quantizzazione, compressione KV |
| Decode, batch=32 | ~32 | Memoria | Batch più grande, continuous batching |
| Decode, batch=256 | ~256 | In transizione | Contano entrambi |
| Decode, batch=1024 | ~1,024 | Calcolo | Kernel fusion, tensor parallelism |

Il punto di incrocio su A100 è intorno a ops:byte = 156 (312 TFLOPS / 2 TB/s). Sotto 156 sei memory-bound. Sopra 156 sei compute-bound. Il continuous batching spinge il decode verso questo incrocio impacchettando più token per iterazione.

```figure
context-window-slide
```

## Costruiscilo

### Passo 1: KV cache da zero

Costruiamo una KV cache multi-head che memorizza le proiezioni di key e value per layer e per head, e mostra l'andamento della crescita di memoria.

```python
import numpy as np

class KVCache:
    def __init__(self, num_layers, num_heads, head_dim, max_seq_len, dtype=np.float16):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.dtype = dtype

        self.k_cache = np.zeros(
            (num_layers, num_heads, max_seq_len, head_dim), dtype=dtype
        )
        self.v_cache = np.zeros(
            (num_layers, num_heads, max_seq_len, head_dim), dtype=dtype
        )
        self.seq_len = 0

    def update(self, layer_idx, new_keys, new_values):
        num_new = new_keys.shape[1]
        end = self.seq_len + num_new
        self.k_cache[layer_idx, :, self.seq_len:end, :] = new_keys
        self.v_cache[layer_idx, :, self.seq_len:end, :] = new_values
        return (
            self.k_cache[layer_idx, :, :end, :],
            self.v_cache[layer_idx, :, :end, :]
        )

    def advance(self, num_tokens):
        self.seq_len += num_tokens

    def memory_bytes(self):
        return self.k_cache.nbytes + self.v_cache.nbytes

    def used_bytes(self):
        per_token = 2 * self.num_layers * self.num_heads * self.head_dim * np.dtype(self.dtype).itemsize
        return per_token * self.seq_len
```

### Passo 2: attenzione con KV cache

Un'attenzione multi-head semplificata che usa la KV cache per i passi di decode.

```python
def scaled_dot_product_attention(query, keys, values):
    head_dim = query.shape[-1]
    scores = np.matmul(query, keys.transpose(0, 1, 3, 2)) / np.sqrt(head_dim)
    seq_len_q = scores.shape[-2]
    seq_len_k = scores.shape[-1]
    if seq_len_q > 1:
        mask = np.triu(np.ones((seq_len_q, seq_len_k), dtype=np.float32), k=seq_len_k - seq_len_q + 1)
        scores = scores + mask * (-1e9)
    max_scores = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - max_scores)
    attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    return np.matmul(attn_weights, values)


class MultiHeadAttention:
    def __init__(self, d_model, num_heads):
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        scale = np.sqrt(2.0 / d_model)
        self.W_q = np.random.randn(d_model, d_model).astype(np.float32) * scale
        self.W_k = np.random.randn(d_model, d_model).astype(np.float32) * scale
        self.W_v = np.random.randn(d_model, d_model).astype(np.float32) * scale
        self.W_o = np.random.randn(d_model, d_model).astype(np.float32) * scale

    def forward(self, x, kv_cache=None, layer_idx=0):
        batch, seq_len, d_model = x.shape
        Q = np.matmul(x, self.W_q).reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        K = np.matmul(x, self.W_k).reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        V = np.matmul(x, self.W_v).reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        if kv_cache is not None:
            K_full, V_full = kv_cache.update(layer_idx, K[0], V[0])
            K = K_full[np.newaxis, :, :, :]
            V = V_full[np.newaxis, :, :, :]
            if seq_len == 1:
                kv_cache.advance(1)

        attn_out = scaled_dot_product_attention(Q, K, V)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch, -1, d_model)
        return np.matmul(attn_out, self.W_o)
```

### Passo 3: simulatore di continuous batching

Simula la differenza di scheduling tra static e continuous batching.

```python
import heapq

class Request:
    def __init__(self, request_id, prompt_tokens, output_tokens, arrival_step):
        self.request_id = request_id
        self.prompt_tokens = prompt_tokens
        self.output_tokens = output_tokens
        self.arrival_step = arrival_step
        self.tokens_generated = 0
        self.start_step = None
        self.end_step = None

    def is_done(self):
        return self.tokens_generated >= self.output_tokens


def simulate_static_batching(requests, batch_size):
    step = 0
    completed = []
    queue = list(requests)
    queue.sort(key=lambda r: r.arrival_step)

    while queue:
        batch = []
        while queue and len(batch) < batch_size:
            r = queue.pop(0)
            r.start_step = max(step, r.arrival_step)
            batch.append(r)

        if batch:
            step = max(step, max(r.start_step for r in batch))
            max_output = max(r.output_tokens for r in batch)
            for r in batch:
                r.tokens_generated = r.output_tokens
                r.end_step = step + max_output
            step += max_output
            completed.extend(batch)

    return completed


def simulate_continuous_batching(requests, batch_size):
    step = 0
    completed = []
    queue = sorted(requests, key=lambda r: r.arrival_step)
    queue_idx = 0
    active = []
    waiting = []

    while queue_idx < len(queue) or active or waiting:
        while queue_idx < len(queue) and queue[queue_idx].arrival_step <= step:
            waiting.append(queue[queue_idx])
            queue_idx += 1

        while waiting and len(active) < batch_size:
            r = waiting.pop(0)
            r.start_step = step
            active.append(r)

        if not active:
            if waiting:
                step += 1
                continue
            elif queue_idx < len(queue):
                step = queue[queue_idx].arrival_step
                continue
            else:
                break

        for r in active:
            r.tokens_generated += 1

        done = [r for r in active if r.is_done()]
        for r in done:
            r.end_step = step + 1
            completed.append(r)
        active = [r for r in active if not r.is_done()]

        step += 1

    return completed


def batching_stats(completed):
    latencies = [r.end_step - r.arrival_step for r in completed]
    total_time = max(r.end_step for r in completed) - min(r.arrival_step for r in completed)
    total_tokens = sum(r.output_tokens for r in completed)
    return {
        "avg_latency": np.mean(latencies),
        "p50_latency": np.median(latencies),
        "p99_latency": np.percentile(latencies, 99),
        "total_time": total_time,
        "throughput": total_tokens / total_time if total_time > 0 else 0,
    }
```

### Passo 4: prefix cache

Una prefix cache basata su trie che memorizza le voci KV dei prefissi condivisi.

```python
class TrieNode:
    def __init__(self):
        self.children = {}
        self.kv_data = None
        self.hit_count = 0


class PrefixCache:
    def __init__(self, max_entries=1000):
        self.root = TrieNode()
        self.max_entries = max_entries
        self.total_entries = 0
        self.hits = 0
        self.misses = 0

    def _walk(self, token_ids):
        node = self.root
        depth = 0
        for tid in token_ids:
            if tid not in node.children:
                break
            node = node.children[tid]
            depth += 1
        return node, depth

    def lookup(self, token_ids):
        node, depth = self._walk(token_ids)
        if depth > 0:
            self.hits += 1
            current = self.root
            for tid in token_ids[:depth]:
                current = current.children[tid]
                current.hit_count += 1
            kv_entries = []
            current = self.root
            for tid in token_ids[:depth]:
                current = current.children[tid]
                if current.kv_data is not None:
                    kv_entries.append(current.kv_data)
            return depth, kv_entries
        self.misses += 1
        return 0, []

    def insert(self, token_ids, kv_per_token):
        node = self.root
        for i, tid in enumerate(token_ids):
            if tid not in node.children:
                if self.total_entries >= self.max_entries:
                    return i
                node.children[tid] = TrieNode()
                self.total_entries += 1
            node = node.children[tid]
            if i < len(kv_per_token):
                node.kv_data = kv_per_token[i]
        return len(token_ids)

    def hit_rate(self):
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0
```

### Passo 5: simulatore di speculative decoding

Simuliamo lo speculative decoding draft-target con tassi di accettazione configurabili.

```python
class DraftModel:
    def __init__(self, vocab_size, acceptance_rate=0.8):
        self.vocab_size = vocab_size
        self.acceptance_rate = acceptance_rate

    def generate(self, context, num_tokens):
        tokens = np.random.randint(0, self.vocab_size, size=num_tokens)
        return tokens

    def get_probs(self, context, token):
        probs = np.random.dirichlet(np.ones(self.vocab_size))
        return probs


class TargetModel:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size

    def get_probs(self, context, tokens=None):
        if tokens is not None:
            return [np.random.dirichlet(np.ones(self.vocab_size)) for _ in tokens]
        return np.random.dirichlet(np.ones(self.vocab_size))


def speculative_decode(draft_model, target_model, context, num_speculative=5,
                       draft_cost=1.0, target_cost=10.0, verify_cost=12.0):
    total_tokens = 0
    total_cost = 0.0
    accepted_counts = []
    context = list(context)

    max_tokens = 100

    while total_tokens < max_tokens:
        draft_tokens = draft_model.generate(context, num_speculative)
        total_cost += draft_cost * num_speculative

        target_probs = target_model.get_probs(context, draft_tokens)
        total_cost += verify_cost

        accepted = 0
        for i, token in enumerate(draft_tokens):
            draft_p = draft_model.get_probs(context + list(draft_tokens[:i]), token)
            target_p = target_probs[i]

            r = np.random.random()
            acceptance_prob = min(1.0, target_p[token] / (draft_p[token] + 1e-10))

            if r < draft_model.acceptance_rate:
                accepted += 1
                context.append(token)
                total_tokens += 1
            else:
                new_token = np.random.choice(draft_model.vocab_size, p=target_p)
                context.append(new_token)
                total_tokens += 1
                break

        accepted_counts.append(accepted)

        if accepted == num_speculative:
            bonus_probs = target_model.get_probs(context)
            bonus_token = np.random.choice(draft_model.vocab_size, p=bonus_probs)
            context.append(bonus_token)
            total_tokens += 1

    sequential_cost = total_tokens * target_cost
    return {
        "total_tokens": total_tokens,
        "speculative_cost": total_cost,
        "sequential_cost": sequential_cost,
        "speedup": sequential_cost / total_cost if total_cost > 0 else 1.0,
        "avg_accepted": np.mean(accepted_counts),
        "acceptance_rate": np.mean(accepted_counts) / num_speculative,
    }


def compare_speculation_strategies(vocab_size=1000, num_trials=20):
    results = {}

    for name, acceptance_rate, spec_tokens in [
        ("Draft-target (8B->70B)", 0.78, 5),
        ("EAGLE", 0.85, 6),
        ("N-gram", 0.50, 4),
        ("No speculation", 0.0, 0),
    ]:
        if spec_tokens == 0:
            results[name] = {
                "speedup": 1.0,
                "acceptance_rate": 0.0,
                "avg_accepted": 0.0,
            }
            continue

        trial_results = []
        for _ in range(num_trials):
            draft = DraftModel(vocab_size, acceptance_rate=acceptance_rate)
            target = TargetModel(vocab_size)
            context = list(np.random.randint(0, vocab_size, size=10))
            result = speculative_decode(draft, target, context, num_speculative=spec_tokens)
            trial_results.append(result)

        results[name] = {
            "speedup": np.mean([r["speedup"] for r in trial_results]),
            "acceptance_rate": np.mean([r["acceptance_rate"] for r in trial_results]),
            "avg_accepted": np.mean([r["avg_accepted"] for r in trial_results]),
        }

    return results
```

### Passo 6: profiler della memoria della KV cache

Calcola i requisiti di memoria della KV cache per configurazioni di modelli reali.

```python
MODEL_CONFIGS = {
    "Llama-3-8B": {
        "num_layers": 32, "num_kv_heads": 8, "head_dim": 128,
        "model_params_b": 8, "gqa": True,
    },
    "Llama-3-70B": {
        "num_layers": 80, "num_kv_heads": 8, "head_dim": 128,
        "model_params_b": 70, "gqa": True,
    },
    "Llama-3-405B": {
        "num_layers": 126, "num_kv_heads": 8, "head_dim": 128,
        "model_params_b": 405, "gqa": True,
    },
    "Mistral-7B": {
        "num_layers": 32, "num_kv_heads": 8, "head_dim": 128,
        "model_params_b": 7, "gqa": True,
    },
    "GPT-4-est": {
        "num_layers": 120, "num_kv_heads": 96, "head_dim": 128,
        "model_params_b": 1800, "gqa": False,
    },
}


def kv_cache_memory(config, seq_len, dtype_bytes=2):
    per_token = 2 * config["num_layers"] * config["num_kv_heads"] * config["head_dim"] * dtype_bytes
    total = per_token * seq_len
    return {
        "per_token_bytes": per_token,
        "per_token_kb": per_token / 1024,
        "total_bytes": total,
        "total_mb": total / (1024 ** 2),
        "total_gb": total / (1024 ** 3),
    }


def memory_budget(config, gpu_memory_gb, model_dtype_bytes=2, kv_dtype_bytes=2):
    model_memory_gb = config["model_params_b"] * 1e9 * model_dtype_bytes / (1024 ** 3)
    overhead_gb = gpu_memory_gb * 0.1
    available_for_kv = gpu_memory_gb - model_memory_gb - overhead_gb

    if available_for_kv <= 0:
        return {"error": "Model does not fit in GPU memory", "model_memory_gb": model_memory_gb}

    per_token = 2 * config["num_layers"] * config["num_kv_heads"] * config["head_dim"] * kv_dtype_bytes
    max_tokens = int(available_for_kv * (1024 ** 3) / per_token)

    return {
        "gpu_memory_gb": gpu_memory_gb,
        "model_memory_gb": round(model_memory_gb, 1),
        "overhead_gb": round(overhead_gb, 1),
        "available_for_kv_gb": round(available_for_kv, 1),
        "max_total_tokens": max_tokens,
        "max_users_at_2k": max_tokens // 2048,
        "max_users_at_4k": max_tokens // 4096,
        "max_users_at_32k": max_tokens // 32768,
    }
```

## Usalo

Con vLLM:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Meta-Llama-3-70B-Instruct",
    tensor_parallel_size=4,
    enable_prefix_caching=True,
    max_model_len=8192,
    gpu_memory_utilization=0.9,
)

params = SamplingParams(temperature=0.7, max_tokens=256)
outputs = llm.generate(["Explain inference optimization in one paragraph."], params)
```

Con SGLang per prefix caching + output strutturato:

```python
import sglang as sgl

@sgl.function
def classify(s, text):
    s += sgl.system("You are a classifier. Output JSON only.")
    s += sgl.user(f"Classify this text: {text}")
    s += sgl.assistant(sgl.gen("result", regex=r'\{"label": "(positive|negative|neutral)"\}'))

runtime = sgl.Runtime(model_path="meta-llama/Meta-Llama-3-70B-Instruct", tp_size=4)
sgl.set_default_backend(runtime)

results = classify.run_batch([
    {"text": "This product is amazing!"},
    {"text": "Terrible experience."},
    {"text": "It was okay I guess."},
])
```

Con TensorRT-LLM:

```python
import tensorrt_llm
from tensorrt_llm.runtime import ModelRunner

runner = ModelRunner.from_dir("./llama-70b-trt-engine/", rank=0)

outputs = runner.generate(
    batch_input_ids=[tokenizer.encode("Explain KV caching.")],
    max_new_tokens=256,
    temperature=0.7,
)
```

## Mettilo in produzione

Questa lezione produce:
- `outputs/skill-inference-optimization.md` -- una skill per diagnosticare e ottimizzare il serving di inferenza LLM

## Esercizi

1. Modifica il profiler della KV cache per confrontare la quantizzazione della KV cache in FP16, FP8 e INT4. Per Llama 3 70B con contesto da 4K, calcola il massimo di utenti concorrenti per ciascuna su 4 A100 da 80GB. La quantizzazione KV a INT4 dovrebbe quadruplicare circa la capacità di utenti.

2. Estendi il simulatore di continuous batching per tracciare l'utilizzo della GPU (frazione di slot del batch riempiti a ogni passo). Traccia un grafico dell'utilizzo nel tempo sia per lo static sia per il continuous batching con 50 richieste le cui lunghezze di output seguono una distribuzione di Pareto (shape=1.5, scale=20). Il continuous batching dovrebbe mantenere un utilizzo >80%.

3. Implementa una versione grouped-query attention (GQA) della KV cache in cui `num_kv_heads < num_query_heads`. Llama 3 70B usa 64 query head ma solo 8 KV head. Calcola il risparmio di memoria rispetto alla multi-head attention completa (riduzione di 8 volte della dimensione della KV cache).

4. Costruisci una prefix cache che usa l'eviction LRU. Imposta max_entries a 500 e genera 1.000 richieste in cui il 60% condivide uno di 5 prefissi comuni. Misura l'hit rate e confrontalo con una cache illimitata. Con una buona eviction, l'hit rate dovrebbe restare sopra il 55%.

5. Estendi il simulatore di speculative decoding per implementare la speculazione ad albero (stile EAGLE-2). Invece di una singola catena di K token draft, genera un albero di candidati (per esempio 2 rami a ciascuno di 3 livelli = 8 candidati foglia). Confronta il totale di token accettati per round di verifica rispetto alla speculazione lineare.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Prefill | «Elaborare il prompt» | Calcolare l'attenzione su tutti i token di input in parallelo: è compute-bound perché la moltiplicazione di matrici completa tiene occupati i core della GPU |
| Decode | «Generare token» | Produrre un token per forward pass, leggendo ogni volta tutti i pesi del modello: è memory-bound perché il calcolo finisce prima che arrivino i pesi successivi |
| KV cache | «Mettere in cache gli stati di attenzione» | Memorizzare le proiezioni di key e value di tutti i token precedenti perché non vengano ricalcolate a ogni passo di decode: scambia memoria con calcolo |
| Continuous batching | «Batching dinamico» | Inserire nuove richieste nel batch in esecuzione appena una qualsiasi richiesta finisce, valutato a ogni iterazione di decode invece di aspettare l'intero batch |
| PagedAttention | «Memoria virtuale per la KV cache» | Allocare la KV cache in pagine di dimensione fissa invece che in blocchi contigui, eliminando la frammentazione e abilitando il copy-on-write per i prefissi condivisi |
| Speculative decoding | «Bozza e verifica» | Usare un modello draft veloce per proporre più token, poi verificarli tutti in un solo forward pass del modello target: matematicamente esatto, accelerazione 2-3x |
| EAGLE | «Speculative decoding autonomo» | Una variante dello speculative decoding che addestra una testa leggera sugli hidden state del modello target stesso, ottenendo tassi di accettazione più alti di un modello draft separato |
| Prefix caching | «Riusare il KV del system prompt» | Memorizzare le voci di KV cache calcolate per i prefissi comuni (system prompt, esempi few-shot) e riusarle tra le richieste per saltare prefill ridondanti |
| Rapporto ops:byte | «Intensità aritmetica» | Il rapporto tra operazioni di calcolo e byte letti dalla memoria: determina se un carico di lavoro è compute-bound (rapporto alto) o memory-bound (rapporto basso) |
| Time to first token | «TTFT» | Latenza dal ricevimento di una richiesta alla produzione del primo token di output: per prompt lunghi è dominata dal tempo di prefill |

## Letture consigliate

- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (2023) -- il paper di vLLM che ha introdotto la gestione paginata della KV cache, oggi lo standard del settore per il serving di inferenza
- Leviathan et al., "Fast Inference from Transformers via Speculative Decoding" (2023) -- il paper fondativo che dimostra come la speculazione draft-verify produca distribuzioni esatte del modello target con un'accelerazione di 2-3x
- Li et al., "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty" (2024) -- ottiene tassi di accettazione più alti addestrando una testa sulle feature del modello target invece di usare un modello draft separato
- Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs" (2024) -- introduce la RadixAttention per il prefix caching e un modello di programmazione per programmi LLM a chiamate multiple
- Williams et al., "Roofline: An Insightful Visual Performance Model for Multicore Architectures" (2009) -- il paper originale sul roofline che ha formalizzato il framework ops:byte per ragionare sui colli di bottiglia di calcolo e memoria
