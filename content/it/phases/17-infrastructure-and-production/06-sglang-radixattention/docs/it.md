# Serving con prefix cache — RadixAttention e riuso della KV

> Tratta la KV cache come una risorsa di prima classe, riutilizzabile, memorizzata in un radix tree, e lo scheduling cambia di conseguenza: invece di FCFS (first-come, first-served), la policy di default di vLLM, uno scheduler cache-aware dà priorità alle richieste con prefissi condivisi più lunghi — di fatto una visita radix in profondità, così i rami caldi restano residenti in HBM. SGLang è il motore che ha costruito il serving attorno a questa idea, anche se la sua policy di default è `fcfs` e lo scheduling per prefisso più lungo richiede `--schedule-policy lpm` (verificato su SGLang v1.0.0, dicembre 2026). Il suo paper riporta un throughput fino a 6.4x più alto dei sistemi di riferimento del 2023 sui suoi task di benchmark, con tassi di cache hit dal 50% al 99%. La documentazione di SGLang dice che gira su oltre 400.000 GPU. Il problema è che il guadagno svanisce quando l'ordine dei prefissi è incoerente — l'ordine è la leva dell'ingegnere.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy radix-tree cache + cache-aware scheduler)
**Prerequisites:** Phase 17 · 04 (Serving Engine Internals), Phase 14 (Agentic RAG)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Disegna RadixAttention: come i prefissi sono memorizzati in un radix tree e come i blocchi KV sono condivisi tra sequenze radicate nello stesso ramo.
- Spiega lo scheduling cache-aware e perché FCFS è sbagliato per il traffico ricco di prefissi.
- Calcola lo speedup atteso per un carico dati il tasso di prefix-cache hit e la distribuzione delle lunghezze dei prompt.
- Nomina la disciplina di ordinamento dei prompt che rende reale il numero 6.4x invece di un vantaggio perso.

## Il problema

Un motore di serving senza prefix cache tratta il prompt di ogni richiesta come opaco. Anche quando 5.000 richieste RAG iniziano tutte con lo stesso system prompt da 2.000 token più lo stesso preambolo di retrieval, fa il prefill di quel prefisso da 2.000 token 5.000 volte. La GPU fa lo stesso lavoro all'infinito. Era lo stato del serving open-source quando SGLang è stato pubblicato nel 2023. vLLM ha l'Automatic Prefix Caching dalla v0.4.0 (marzo 2024), e il vLLM attuale lo attiva di default per i modelli che lo supportano.

L'osservazione: i prompt nei carichi agentici e RAG condividono quasi sempre prefissi lunghi. System prompt, schemi degli strumenti, esempi few-shot, intestazioni di retrieval, cronologia della conversazione — tutto si ripete tra le richieste. Se memorizzassi la KV cache di quel prefisso una volta sola e la riusassi, non faresti di nuovo il prefill.

RadixAttention fa esattamente questo. I token sono indicizzati in un radix tree; ogni nodo possiede i blocchi KV per la sequenza di token sul suo percorso dalla radice. Una nuova richiesta percorre l'albero: ogni nodo il cui token corrisponde riusa i blocchi KV di quel nodo. Il costo di prefill diventa proporzionale al suffisso «nuovo», non all'intero prompt.

La sfida è lo scheduling. Se due richieste condividono un prefisso da 2.000 token e una terza ne condivide solo 200 dello stesso prefisso, vuoi servire insieme le due richieste con prefisso lungo condiviso, così il prefisso lungo resta in HBM. FCFS fa l'opposto — serve chi è arrivato per primo, potenzialmente sfrattando il ramo caldo prima che arrivi la prossima richiesta a prefisso lungo.

## Il concetto

### Il radix tree come indice della KV

Un radix tree (trie compatto) memorizza sequenze di token. Ogni nodo possiede un intervallo di token e i blocchi KV calcolati per quell'intervallo. I figli estendono la sequenza di uno o più token.

```
root
 |- "You are a helpful assistant..."  (2,000 tokens, 124 KV blocks)
      |- "Context: <doc A>..."        (500 tokens, 31 blocks)
           |- "Question: Alice..."    (80 tokens, 5 blocks)
           |- "Question: Bob..."      (95 tokens, 6 blocks)
      |- "Context: <doc B>..."        (520 tokens, 33 blocks)
```

Arriva una nuova richiesta con system prompt + "Context: <doc A>" + "Question: Carol". Lo scheduler percorre l'albero: il prefisso di sistema corrisponde (124 blocchi riusati), il ramo doc-A corrisponde (31 blocchi riusati), poi alloca blocchi nuovi solo per "Question: Carol" (4 blocchi). Costo di prefill: 4 blocchi di token nuovi. Senza l'albero: 160 blocchi. Risparmio di ~40x sul prefill.

### Scheduling cache-aware

Il riuso basato su radix tree è inutile se la cache fa churn. Due policy chiave:

1. **Dispatch in profondità**. Quando scegli la prossima richiesta dalla coda, preferisci quelle radicate nello stesso ramo dell'insieme in esecuzione. Così il ramo caldo resta fissato.
2. **LRU a livello di ramo, non di blocco**. Sfratta interi rami (partendo dalle foglie meno usate) anziché singoli blocchi, in modo che la forma della cache corrisponda alla forma del radix.

FCFS viola entrambe. Una richiesta che condivide 2.000 token resta dietro una che ne condivide 50, poi il ramo da 2.000 token viene sfrattato per ammettere quella da 50.

### Numeri di benchmark da memorizzare

Tutti tranne l'ultimo provengono dal paper di SGLang (arXiv:2312.07104), che ha misurato rispetto ai sistemi di riferimento del 2023.

- Throughput fino a 6.4x più alto sui task del paper: controllo di agent, ragionamento logico, benchmark few-shot, decoding JSON, pipeline RAG e chat multi-turno.
- Tasso di cache hit su quei benchmark: dal 50% al 99%. Lo scheduling cache-aware raggiunge in media il 96% del tasso di hit ottimale.
- Un mese di serving su Chatbot Arena: 52.4% di hit rate per LLaVA-NeXT-34B e 74.1% per Vicuna-33B, che ha ridotto in media di 1.7x la latenza del primo token di Vicuna-33B.
- Rispetto al vLLM attuale non c'è una cifra da fonte primaria da memorizzare. Entrambi i motori ora mettono in cache i prefissi, quindi misura sul tuo traffico.
- Più di 400.000 GPU eseguono SGLang, secondo la sua documentazione (letta a dicembre 2026).

### Il problema dell'ordinamento

Un guadagno di questa entità si basa su un ordinamento coerente del template del prompt. Se il tuo client costruisce i prompt come `[system, tools, context, history, question]` in alcune richieste e `[system, context, tools, history, question]` in altre, l'albero non riesce a trovare il prefisso condiviso. Ciò che a un umano sembra un prefisso condiviso, per il radix tree sono due sequenze distinte.

Leva dell'ingegnere: il tuo template del prompt è una chiave di cache. Fissa l'ordine. Metti per primo tutto ciò che è immutabile (system, tools, schemi). Poi il contesto di retrieval. Per ultima la domanda dell'utente. Non intercalare contenuto dinamico nel prefisso.

L'ablazione del paper mostra perché conta: un tasso di cache hit più alto porta a un batch più grande, a un throughput più alto e a una latenza più bassa (Fig. 8).

Un caso di studio riportato: ProjectDiscovery ha scritto che spostare il contenuto dinamico fuori dal prefisso cacheable ha portato il suo deployment da un cache hit rate del 7% al 74% con una sola modifica. È la cifra dell'azienda per il proprio traffico, non una misura fatta in questo corso.

### Dove RadixAttention vince e dove perde

Vince:
- RAG (stesso preambolo di retrieval, domanda variabile).
- Agent (stessi schemi degli strumenti, query variabile).
- Chat con system prompt lungo.
- Carichi voce / visione con preamboli ripetuti.

Perde (nessun prefisso condiviso da riusare):
- Generazione single-shot con prompt unici (completamento di codice, chat aperta senza system prompt).
- Prompt dinamici in cui ogni richiesta intercala contenuto unico nel prefisso.

### Perché è un problema di scheduler, non solo di kernel

Puoi implementare il riuso della KV come trucco di kernel. L'intuizione di SGLang è che il riuso paga solo se lo scheduler mantiene residente il ramo caldo. Una policy ingenua «riusa se disponibile» farà churn della cache sotto carico misto. È lo scheduler indicizzato dal radix tree a trasformare il trucco di kernel in un guadagno di produzione.

### Interazione con vLLM

I due sistemi non sono concorrenti stretti, ed entrambi mettono in cache i prefissi. vLLM ha aggiunto l'Automatic Prefix Caching nella v0.4.0 (marzo 2024) dietro `--enable-prefix-caching`; nel vLLM attuale è attivo di default per i modelli che lo supportano (verificato su v0.34.0, novembre 2026; `--no-enable-prefix-caching` lo disattiva). I design differiscono. vLLM fa l'hash di ogni blocco KV insieme a tutto ciò che lo precede e riusa la sequenza più lunga di blocchi pieni all'inizio di un prompt; il suo scheduler di default è first-come, first-served. SGLang indicizza la cache come radix tree. Anche il suo `--schedule-policy` di default è `fcfs` (verificato su v1.0.0, dicembre 2026); `--schedule-policy lpm` schedula le richieste per prefisso condiviso più lungo. Per carichi dominati dal riuso dei prefissi, prova prima SGLang con `--schedule-policy lpm`. Per il serving generico senza forti pattern di prefisso, vLLM è il default abituale. Misura entrambi sul tuo traffico.

```figure
roofline
```

## Usalo

`code/main.py` implementa una KV cache radix-tree giocattolo più uno scheduler con due policy: FCFS e cache-aware. Esegue lo stesso carico con entrambe, riporta il tasso di prefix-cache hit e la differenza di throughput. Poi esegue un carico con «ordinamento rimescolato» per mostrare il crollo del guadagno.

La macchina [Inside an LLM Serving GPU](https://aiengineeringfromscratch.com/inside-an-llm-serving-gpu?workload=shared&shared=4096) mostra la radix cache su una vera esecuzione su L4. Quattro gruppi hanno ciascuno il proprio system prompt da 4.096 token. La prima richiesta di un gruppo calcola il suo prompt. Finché quel prompt resta in cache, le richieste successive del gruppo calcolano solo la domanda da 128 token. Disattiva la radix cache per vedere il primo token mediano passare da 479 ms a 14.706 ms.

## Mettilo in produzione

Questa lezione produce `outputs/skill-radix-scheduler-advisor.md`. Data la descrizione di un carico (forma del template del prompt, pattern di retrieval, numero di tenant concorrenti), produce una prescrizione di ordinamento dei prompt e un go/no-go per l'adozione di SGLang.

## Esercizi

1. Esegui `code/main.py`. Confronta FCFS e cache-aware sullo stesso carico. Da dove viene la differenza — risparmio sul prefill, sul decode o ritardo di coda?
2. Modifica il carico in modo che i prompt permutino a caso `[system, tools, context]`. Riesegui. Cosa succede al hit rate? Perché?
3. Calcola il costo in HBM di tenere residente un system prompt da 2.000 token come singolo ramo radix su Llama 3.1 8B. Confrontalo con il costo di un batch da 16 sequenze senza riuso dei prefissi.
4. Leggi il paper su SGLang RadixAttention. Spiega in tre frasi perché l'eviction LRU a forma di albero batte l'LRU a forma di blocco sotto carico ricco di prefissi.
5. Un cliente segnala solo l'8% di cache hit rate. Nomina tre cause probabili e la diagnostica che eseguiresti per ciascuna.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| RadixAttention | «la cosa di SGLang» | KV cache indicizzata come radix tree in modo che i prefissi condivisi riusino i blocchi |
| Radix tree | «trie compatto» | Albero in cui ogni nodo possiede un intervallo di token e i suoi blocchi KV |
| Cache-aware scheduler | «ramo caldo per primo» | Scheduler che preferisce le richieste che condividono il ramo residente |
| Prefix-cache hit rate | «quanto del prompt era gratis» | Frazione dei token del prompt serviti da blocchi KV riusati |
| FCFS | «first-come first-served» | Scheduling di default che rompe la località dei prefissi |
| Branch-level LRU | «sfratta la foglia» | Policy di eviction adattata alla forma del radix |
| Prompt template ordering | «la chiave di cache» | L'ordine dei componenti del prompt determina ciò che l'albero può condividere |
| System prompt pinning | «prefisso residente» | Tieni fissata la parte di sistema immutabile per evitare il thrash da eviction |

## Letture consigliate

- [SGLang GitHub](https://github.com/sgl-project/sglang) — sorgente e documentazione.
- [SGLang documentation](https://sgl-project.github.io/) — dettagli su RadixAttention e scheduling.
- [SGLang paper — Efficiently Programming Large Language Models (arXiv:2312.07104)](https://arxiv.org/abs/2312.07104) — il riferimento di design.
- [LMSYS blog — SGLang with RadixAttention](https://www.lmsys.org/blog/2024-01-17-sglang/) — numeri di benchmark e motivazioni dello scheduler.
- [vLLM — Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) — l'implementazione di vLLM basata su hash (un hash per blocco KV, concatenato al suo prefisso), per confronto.
