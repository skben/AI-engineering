# Interni del motore di serving — PagedAttention, continuous batching, chunked prefill

> Il throughput dei moderni motori di serving poggia su tre default che si sommano, non su un singolo trucco. PagedAttention è sempre attivo. Il continuous batching inserisce nuove richieste nel batch attivo tra una iterazione di decode e l'altra. Il chunked prefill affetta i prompt lunghi in modo che i token di decode non restino mai a secco. Attiva tutti e tre e un Llama 3.3 70B FP8 su una H100 SXM5 arriva a 2.200-2.400 tok/s a 128 richieste concorrenti — circa il 25% sopra il default di vLLM stesso e 3-4x un ciclo PyTorch ingenuo. Questa lezione legge lo scheduler e il kernel di attenzione di vLLM — il motore di riferimento per tutte e tre le tecniche — a un livello che puoi disegnare, e finisce con un continuous batcher giocattolo in `code/main.py` che schedula prefill e decode come fa vLLM.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy continuous batching scheduler)
**Prerequisites:** Phase 17 · 01 (Model Serving), Phase 11 (LLM Engineering)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Spiega PagedAttention come allocatore di KV cache: blocchi, block table e perché la frammentazione resta sotto il 4% a carico di produzione.
- Disegna il continuous batching a livello di iterazione: come le sequenze terminate lasciano il batch e quelle nuove entrano senza svuotarlo.
- Descrivi il chunked prefill in una frase e nomina quale metrica di latenza protegge (suggerimento: è la coda dell'ITL dei decode concorrenti, non il throughput medio).
- Verifica una combinazione di funzionalità di vLLM rispetto alla matrice di compatibilità della tua versione prima di abilitare tutte le ottimizzazioni insieme.

## Il problema

Un ciclo di serving PyTorch ingenuo esegue una richiesta alla volta: tokenizza, prefill, decode fino a EOS, restituisce. Con un utente funziona. Con cento, è una coda di persone pazienti. La soluzione ovvia — lo static batching — riempie con padding ogni richiesta fino al prompt più lungo della finestra, riempie ogni decode fino all'output atteso più lungo e blocca l'intero batch sulla sequenza più lenta. Paghi un padding che non usi mai, e le richieste veloci aspettano quelle lente.

vLLM risolve tre problemi in un colpo. PagedAttention impedisce alla frammentazione della KV cache di mangiare il 60-80% della memoria GPU come fa la classica allocazione contigua. Il continuous batching permette alle richieste di entrare e uscire dal batch tra una iterazione di decode e l'altra, così il batch è sempre pieno di lavoro vero. Il chunked prefill spezza un prompt da 32k token in fette da ~512 token che si alternano al decode, così un prompt lungo non congela ogni token di decode sulla GPU.

Il default di produzione 2026 è tutti e tre attivi. Devi capire cosa fa ciascuno perché le modalità di fallimento stanno tutte nello scheduler, non nel modello.

## Il concetto

### PagedAttention come sistema di memoria virtuale

Una KV cache è `num_layers × 2 × num_heads × head_dim × seq_len × bytes_per_element` per sequenza. Per Llama 3.3 70B a 8192 token, sono circa 1.25 GB per sequenza in BF16. Se pre-riservi 8192 slot per ogni richiesta ma la richiesta media usa solo 1500 token, sprechi circa l'82% della HBM che hai riservato. Il batching classico paga questo spreco.

PagedAttention prende l'idea dalla memoria virtuale dei sistemi operativi. La KV cache non è contigua per sequenza. È allocata in blocchi di dimensione fissa (default 64 token in vLLM v0.34.0; 16 con il backend ROCm `ROCM_ATTN`). Ogni sequenza ha una block table che mappa le posizioni logiche dei token a ID di blocchi fisici. Quando una sequenza supera i blocchi allocati, viene aggiunto un altro blocco. Quando termina, i suoi blocchi tornano al pool.

La frammentazione scende dal 60-80% (classico) a meno del 4% (PagedAttention). Non abiliti PagedAttention con un flag — è l'unico allocatore che vLLM fornisce. La manopola è `--gpu-memory-utilization`, la frazione della HBM della GPU che una istanza vLLM può usare in totale: i blocchi KV ricevono ciò che resta di quella quota dopo pesi e attivazioni, quindi 0.5 limita l'intera istanza a metà scheda. In vLLM v0.34.0 il default è 1.0 con la KV cache estensibile, attiva di default su CUDA e ROCm e che dimensiona la cache dalla memoria libera misurata, e 0.92 con il dimensionamento precedente basato su stime. Lascialo non impostato nel caso normale della cache estensibile. Un'eccezione al limite: quando `--kv-cache-memory-bytes` è impostato, vLLM dimensiona la KV cache a quel numero di byte e ignora `--gpu-memory-utilization`, quindi 0.5 non limita più l'istanza a metà scheda.

### Continuous batching a livello di iterazione

Il vecchio «dynamic batching» aspettava una finestra (diciamo 10 ms) per riempire un batch, poi eseguiva prefill + decode + decode + decode finché ogni sequenza finiva. Le sequenze veloci uscivano presto e restavano inattive mentre la GPU finiva quelle lente.

Il continuous batching opera tra un passo di decode e l'altro. Chiama `RUNNING` la lista delle sequenze in esecuzione. A ogni iterazione:

1. Ogni sequenza in `RUNNING` che ha appena raggiunto EOS o max_tokens viene rimossa.
2. Lo scheduler guarda la coda d'attesa. Se ci sono blocchi KV liberi, ammette nuove sequenze (prefill o riprese).
3. Il forward pass viene eseguito su ciò che c'è ora in `RUNNING`, emettendo un nuovo token per sequenza.

La dimensione del batch non viene mai riempita con padding fino a un numero fisso. Sequenze a posizioni diverse del loro output condividono un unico forward fuso. Nel vLLM 2026 questo si chiama `V1 scheduler`. L'invariante chiave: lo scheduler gira una volta per iterazione di decode, non una volta per richiesta.

### Il chunked prefill protegge la coda dell'ITL

Il prefill è compute-bound. Un prompt da 32k token su Llama 3.3 70B richiede ~800 ms di puro prefill su una H100. Mentre il prefill gira, i token di decode di ogni altra sequenza nel batch aspettano. In un ciclo di serving, la latenza del primo token (TTFT) di un prompt lungo diventa il picco di latenza inter-token (ITL) per decine di altri utenti.

Il chunked prefill divide il prefill in chunk di dimensione fissa (default 512 token) e schedula ogni chunk come unità. Tra un chunk e l'altro lo scheduler può far avanzare di un token le sequenze in decode. Scambi un piccolo costo assoluto di latenza di prefill (qualche ms per chunk) con un jitter di decode molto più basso. L'ITL P99 sotto carico misto scende da ~50 ms a ~15 ms nei benchmark pubblicati.

### I tre default interagiscono

Tutte e tre le funzionalità si presuppongono a vicenda. PagedAttention dà allo scheduler una risorsa KV a grana fine con cui scambiare. Il continuous batching ha bisogno di quella risorsa a grana fine perché ammettere una nuova sequenza non forzi un rimescolamento globale. Il chunked prefill è una decisione che lo scheduler prende sulla stessa lista `RUNNING` — è una policy dello scheduler in più, non un sistema separato.

Non devi conoscere ogni flag. Devi sapere cosa ottimizza lo scheduler: il goodput entro il budget di blocchi KV, soggetto alla suddivisione del chunked prefill.

### Controlla la matrice di compatibilità

Controlla ogni combinazione di funzionalità rispetto alla matrice di compatibilità della tua esatta versione di vLLM prima di abilitarle tutte insieme, perché ciò che si compone cambia tra una release e l'altra. Nella v0.18.0 la matrice delle funzionalità segna lo speculative decoding come compatibile con chunked prefill e prefix caching, e la pagina dello speculative decoding elenca due incompatibilità note: il pipeline parallelism fino alla v0.15.0 e la speculazione con draft model fino alla v0.10.0. Per il metodo di draft in sé, il default 2026 è spesso EAGLE-3 (`"method": "eagle3"`), trattato nella Phase 17 · 05.

### Numeri da ricordare

- Llama 3.3 70B FP8, H100 SXM5, 128 concorrenti, tutti e tre attivi: 2.200-2.400 tok/s.
- Stesso modello, vLLM di default (senza chunked prefill): ~1.800 tok/s.
- Stesso modello, ciclo forward PyTorch ingenuo: ~600 tok/s.
- Spreco da frammentazione della KV con PagedAttention a carico di produzione: <4%.
- ITL P99 sotto carico misto: ~15 ms con chunked prefill, ~50 ms senza.

### Che aspetto ha lo scheduler

```
while True:
    finished = [s for s in RUNNING if s.is_done()]
    for s in finished: release_blocks(s); RUNNING.remove(s)

    while WAITING and have_free_blocks_for(WAITING[0]):
        s = WAITING.pop(0)
        allocate_initial_blocks(s)
        RUNNING.append(s)

    # schedule prefill chunks + decode in one batch
    batch = []
    for s in RUNNING:
        if s.in_prefill:
            batch.append(next_prefill_chunk(s))   # e.g. 512 tokens
        else:
            batch.append(decode_one_token(s))     # 1 token

    run_forward(batch)                            # one fused GPU call
```

`code/main.py` è esattamente questo ciclo in Python stdlib con conteggi di token e latenza del forward finti. Eseguirlo mostra come il chunked prefill tiene in vita le sequenze di decode durante un prefill lungo.

```figure
tensor-parallel
```

## Usalo

`code/main.py` simula uno scheduler in stile vLLM con funzionalità attivabili. Eseguilo per vedere:

- Modalità `NAIVE`: una richiesta alla volta, nessun batching.
- Modalità `STATIC`: padding e attesa, batching classico.
- Modalità `CONTINUOUS`: ammissione e rilascio a livello di iterazione.
- Modalità `CONTINUOUS + CHUNKED`: fette di prefill alternate al decode.

L'output mostra il throughput totale (token per secondo virtuale), il TTFT medio e l'ITL P99. La riga `CONTINUOUS + CHUNKED` dovrebbe dominare sul traffico misto.

## Mettilo in produzione

Questa lezione produce `outputs/skill-vllm-scheduler-reader.md`. Data una configurazione di serving (dimensione del batch, utilizzo della memoria KV, dimensione del chunked prefill, configurazione speculativa), produce una diagnosi dello scheduler che indica quale dei tre default fa da collo di bottiglia e cosa regolare.

## Esercizi

1. Esegui `code/main.py`. Confronta `STATIC` con `CONTINUOUS` su un carico con richieste miste corte e lunghe. Da dove viene il divario di throughput — efficienza del prefill, efficienza del decode o latenza di coda?
2. Modifica lo scheduler giocattolo aggiungendo `--max-num-batched-tokens`. Qual è il valore giusto per una H100 che esegue Llama 3.3 70B FP8? (Suggerimento: è funzione della dimensione dei blocchi KV e del numero di blocchi liberi, non della HBM grezza.)
3. Rileggi le note di rilascio di vLLM v0.18.0. Quali combinazioni di flag si escludono a vicenda? Elencale.
4. Calcola lo spreco da frammentazione della KV cache per una traccia di 1.000 richieste con media di 1.500 token di output e deviazione standard di 600 token, con (a) allocazione contigua per richiesta a 8192 massimi, (b) PagedAttention con blocchi da 16 token.
5. Spiega in un paragrafo perché il chunked prefill aiuta l'ITL P99 ma non il throughput preso da solo. Da dove viene in pratica il guadagno di throughput?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| PagedAttention | «il trucco della KV» | Allocatore a blocchi di dimensione fissa per la KV cache; frammentazione <4% |
| Block table | «la page table» | Mappa per sequenza dalla posizione logica del token al blocco KV fisico |
| Continuous batching | «dynamic batching, ma fatto bene» | Decisioni di ammissione/rilascio prese a ogni iterazione di decode |
| Chunked prefill | «suddivisione del prefill» | Spezza un prefill lungo in fette da 512 token alternate al decode |
| TTFT | «tempo del primo token» | Prefill + coda + rete; dominato dal prefill con prompt lunghi |
| ITL | «latenza inter-token» | Tempo tra token di decode consecutivi; dominato dalla dimensione del batch |
| Goodput | «throughput che rispetta lo SLO» | Richieste/sec che rispettano ancora gli obiettivi di TTFT e ITL (la Phase 17 · 08 lo riporta come quota di richieste) |
| V1 scheduler | «il nuovo scheduler» | Lo scheduler 2026 di vLLM; esegue continuous batching con chunked prefill |
| `--gpu-memory-utilization` | «la manopola della memoria» | Frazione della HBM che una istanza può usare in totale; i blocchi KV ricevono ciò che resta dopo pesi e attivazioni. Ignorato quando `--kv-cache-memory-bytes` è impostato |

## Letture consigliate

- [vLLM documentation — Speculative Decoding](https://docs.vllm.ai/en/latest/features/spec_decode/) — fonte ufficiale sulla compatibilità tra chunked prefill e speculative decoding.
- [vLLM Release Notes (NVIDIA)](https://docs.nvidia.com/deeplearning/frameworks/vllm-release-notes/index.html) — cadenza delle release 2026 e comportamento specifico per versione.
- [vLLM Blog — PagedAttention](https://blog.vllm.ai/2023/06/20/vllm.html) — l'articolo originale che ancora definisce come pensare all'allocatore.
- [PagedAttention paper (arXiv:2309.06180)](https://arxiv.org/abs/2309.06180) — analisi della frammentazione e design dello scheduler.
- [Aleksa Gordic — Inside vLLM](https://www.aleksagordic.com/blog/vllm) — walkthrough dettagliato dello scheduler V1 con flame graph.
