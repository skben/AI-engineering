# Metriche di inferenza — TTFT, TPOT, ITL, goodput, P99

> Cinque metriche decidono se un deploy di inferenza funziona. TTFT è prefill più coda più rete. TPOT (spesso riportato come ITL, anche se gli strumenti non concordano sul fatto che l'ITL conti il primo token) è il costo di decode memory-bound per token. La latenza end-to-end è TTFT più TPOT per la lunghezza dell'output. Il throughput sono i token al secondo aggregati sull'intera flotta. Ma quella che conta per il prodotto è il goodput — la frazione di richieste che hanno rispettato contemporaneamente ogni SLO. Un throughput alto con goodput basso significa che stai elaborando token che non arrivano agli utenti in tempo. Numeri di riferimento per Llama-3.1-8B-Instruct su TRT-LLM nel 2026: TTFT medio 162 ms, TPOT medio 7.33 ms, E2E medio 1.093 ms. Riporta sempre P50, P90, P99 — mai solo la media. E attento alla trappola di misura: GenAI-Perf esclude il TTFT dal calcolo dell'ITL, LLMPerf lo include; due strumenti non concordano sul TPOT della stessa esecuzione.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy percentile calculator and goodput reporter)
**Prerequisites:** Phase 17 · 04 (Serving Engine Internals)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Definisci con precisione TTFT, TPOT, ITL, E2E, throughput e goodput e nomina il componente che ciascuno misura.
- Spiega perché la media è la statistica sbagliata per il serving di LLM e come leggere P50/P90/P99.
- Costruisci un vincolo multiplo di SLO (es. TTFT<500 ms AND TPOT<15 ms AND E2E<2 s) e calcola il goodput rispetto ad esso.
- Nomina due strumenti di benchmark che non concordano sul TPOT della stessa esecuzione e spiega perché.

## Il problema

«Il nostro throughput è 15.000 token al secondo.» E quindi? Se il 40% delle richieste ha superato i 2 secondi end-to-end, gli utenti hanno abbandonato la sessione. Il throughput da solo non ti dice se il prodotto funziona.

L'inferenza ha più assi di latenza e ciascuno fallisce in modo diverso. Il prefill è compute-bound e cresce con la lunghezza del prompt. Il decode è memory-bound e cresce con la dimensione del batch. Il ritardo di coda è un problema operativo. La rete è un problema di distanza fisica. Ti servono metriche distinte per ciascuno, ti servono i percentili e ti serve un unico composito che dica «l'utente ha ottenuto ciò che si aspettava» — questo è il goodput.

## Il concetto

### TTFT — time to first token

`TTFT = queue_time + network_request + prefill_time`

Il prefill domina quando i prompt sono lunghi. Su Llama-3.3-70B FP8 su H100, un prompt da 32k richiede ~800 ms di puro prefill. Il tempo di coda è il comportamento dello scheduler sotto carico. La richiesta di rete è il tempo sul cavo, TLS incluso. Il TTFT è la latenza che l'utente vede prima che arrivi qualcosa in streaming.

### TPOT / ITL — latenza inter-token

Molti nomi per una sola quantità. `TPOT` (time per output token), `ITL` (inter-token latency), `decode latency per token` — sono tutti uguali. È il tempo tra token consecutivi in streaming dopo il primo.

`TPOT = (decode_forward_time + scheduler_overhead) / tokens_produced`

Sullo stesso stack Llama-3.3-70B H100 con chunked prefill, il TPOT medio è ~7 ms. Senza chunked prefill, durante un prefill lungo di una sequenza vicina, il TPOT può salire a 50 ms. Osserva il P99, non la media.

### Latenza E2E

`E2E = TTFT + TPOT * output_tokens + network_response`

Per output lunghi (>500 token), l'E2E è dominato dal TPOT. Per output brevi con prompt lunghi, l'E2E è dominato dal TTFT. Riporta l'E2E condizionato sulla lunghezza dell'output.

### Throughput

`throughput = total_output_tokens / elapsed_time`

Metrica aggregata. Ti dice l'efficienza della flotta. Non ti dice lo stato di salute delle singole richieste.

### Goodput — la metrica che ti interessa davvero

`goodput = fraction of requests meeting (TTFT <= a) AND (TPOT <= b) AND (E2E <= c)`

L'SLO è un vincolo multiplo. Una richiesta è «buona» solo se ogni vincolo è stato rispettato. Il goodput è la quota. Alcuni paper e dashboard riportano il goodput come tasso: richieste al secondo che rispettano ogni SLO. Moltiplica la quota per il tasso di richieste per convertire. Un throughput alto con goodput del 60% è un fallimento. Un throughput più basso con goodput del 99% è l'obiettivo.

Nel 2026 il goodput è la metrica usata nelle submission MLPerf Inference v6.0 e nel tracciamento interno degli SLA presso i provider di piattaforme AI.

### Perché la media è la statistica sbagliata

Le distribuzioni di latenza degli LLM sono asimmetriche a destra. Un batch di decode con un vicino in prefill lungo può emettere 500 token con TPOT ~7 ms e 20 token con TPOT ~60 ms. Il TPOT medio è 9 ms. Il TPOT P99 è 65 ms. Gli utenti colpiscono regolarmente il P99 — è per questo che se ne vanno.

Riporta sempre la terna (P50, P90, P99). Per l'esperienza utente, il P99 è quello che ottimizzi.

### Numeri di riferimento — Llama-3.1-8B-Instruct su TRT-LLM, 2026

- TTFT medio: 162 ms
- TPOT medio: 7.33 ms
- E2E medio: 1.093 ms
- TPOT P99: varia da 10 a 25 ms a seconda della configurazione del chunked prefill.

Sono i punti di riferimento pubblicati da NVIDIA. Cambiano con la dimensione del modello (il 70B mostrerebbe 3-5x), l'hardware (H100 vs B200 ~3x) e il carico.

### La trappola di misura

Due degli strumenti di benchmark più usati nel 2026 non concordano sul TPOT della stessa esecuzione:

- **NVIDIA GenAI-Perf**: esclude il TTFT dal calcolo dell'ITL. L'ITL parte dal token 2.
- **LLMPerf**: include il TTFT. L'ITL parte dal token 1.

Per una richiesta con TTFT 500 ms e 100 token di output in 700 ms totali di decode, GenAI-Perf riporta `ITL = 700/99 = 7.07 ms`, LLMPerf riporta `ITL = 1200/100 = 12.00 ms`. La scelta dello strumento cambia il numero.

Indica sempre quale strumento. Pubblica sempre la definizione.

### Costruire un SLO

Un SLO ragionevole rivolto ai consumatori per un modello di chat 70B nel 2026:

- TTFT P99 <= 800 ms.
- TPOT P99 <= 25 ms.
- E2E P99 <= 3 s per output di <300 token.
- Obiettivo di goodput >= 99%.

Gli SLO enterprise stringono il TTFT (200-400 ms) e allentano l'E2E. Il punto è metterli per iscritto, misurare tutti e tre e tracciare il goodput come unico composito.

### Come misurare

- Esegui traffico reale o sintetico realistico (LLMPerf con `--mean-input-tokens 800 --stddev-input-tokens 300 --mean-output-tokens 150`).
- Punta a 2x la concorrenza di picco per l'esecuzione del benchmark.
- Esegui 30-50 iterazioni, prendi i percentili del campione combinato.
- Pubblica con nome dello strumento, versione dello strumento, modello, hardware, concorrenza, distribuzione dei prompt.

```figure
throughput-latency
```

## Usalo

`code/main.py` è un calcolatore di goodput giocattolo. Genera una distribuzione di latenza sintetica, applica un SLO e calcola il goodput. Mostra anche la differenza di TPOT tra GenAI-Perf e LLMPerf sulla stessa traccia.

La macchina [Inside an LLM Serving GPU](https://aiengineeringfromscratch.com/inside-an-llm-serving-gpu?users=1) mostra da dove viene il tempo per token di output su una NVIDIA L4. Un passo di decode legge 16.41 GB di pesi, il che richiede almeno 54.7 ms a 300 GB/s, e il passo misurato ha richiesto 60.16 ms.

## Mettilo in produzione

Questa lezione produce `outputs/skill-slo-goodput-gate.md`. Dati un carico e un SLO, produce una ricetta di benchmark pronta per CI/CD che fa da gate sui deploy in base al goodput anziché al throughput.

## Esercizi

1. Esegui `code/main.py`. Genera una distribuzione con un picco di coda dell'1%. Come cambia il goodput quando stringi il TPOT P99 da 30 ms a 15 ms?
2. Un vendor dichiara «15.000 tok/s su Llama 3.3 70B H100». Nomina tre domande da porre prima di fidarti.
3. Perché il chunked prefill protegge il TPOT P99 ma non il TPOT medio?
4. Costruisci un SLO consumer per un assistente vocale (il primo token si ascolta, non si legge). Quale metrica è più visibile all'utente?
5. Leggi il README di LLMPerf e la documentazione di GenAI-Perf. Individua altre tre metriche su cui gli strumenti non concordano.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| TTFT | «tempo al primo token» | Coda + rete + prefill; dominato dal prefill con prompt lunghi |
| TPOT | «tempo per token di output» | Costo di decode memory-bound per token dopo il primo |
| ITL | «latenza inter-token» | Uguale al TPOT nella maggior parte degli strumenti (non tutti — vedi GenAI-Perf) |
| E2E | «end to end» | TTFT + TPOT * output_len; più la rete lato risposta |
| Throughput | «tok/s» | Efficienza della flotta; inutile senza percentili di latenza |
| Goodput | «tasso di SLO rispettati» | Frazione di richieste che rispettano contemporaneamente ogni vincolo dello SLO |
| P99 | «la coda» | Latenza nel caso peggiore 1 su 100; la metrica dell'esperienza utente |
| SLO multi-constraint | «il congiunto» | AND di tutti e tre i limiti di latenza; una richiesta fallisce se anche uno solo è violato |
| GenAI-Perf vs LLMPerf | «la trappola degli strumenti» | Gli strumenti non concordano sul fatto che l'ITL includa il TTFT |

## Letture consigliate

- [NVIDIA NIM — LLM Benchmarking Metrics](https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html) — definizione canonica di TTFT, ITL, TPOT.
- [Anyscale — LLM Serving Benchmarking Metrics](https://docs.anyscale.com/llm/serving/benchmarking/metrics) — definizioni alternative e ricetta di misura.
- [BentoML — LLM Inference Metrics](https://bentoml.com/llm/inference-optimization/llm-inference-metrics) — misura applicata su deploy reali.
- [LLMPerf](https://github.com/ray-project/llmperf) — benchmark open-source basato su Ray.
- [GenAI-Perf](https://github.com/triton-inference-server/perf_analyzer/blob/main/genai-perf/README.md) — lo strumento di benchmark di NVIDIA.
- [MLPerf Inference](https://mlcommons.org/benchmarks/inference-datacenter/) — il benchmark basato sul goodput accettato dal settore.
