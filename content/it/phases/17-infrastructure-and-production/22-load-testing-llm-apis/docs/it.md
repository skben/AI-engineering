# Load testing delle API LLM — perché k6 e Locust mentono

> I load tester tradizionali non sono stati progettati per risposte in streaming, lunghezze di output variabili, metriche a livello di token o saturazione della GPU. Due trappole colpiscono la maggior parte dei team. La trappola del GIL: la misurazione a livello di token di Locust esegue la tokenizzazione sotto il GIL di Python, che compete con la generazione delle richieste sotto forte concorrenza; l'arretrato di tokenizzazione gonfia poi la latenza inter-token riportata: il collo di bottiglia è il tuo client, non il server. La trappola dell'uniformità dei prompt: prompt identici in un ciclo testano un solo punto della distribuzione dei token; il traffico reale ha lunghezze variabili e corrispondenze di prefisso diverse. LLMPerf lo risolve con `--mean-input-tokens` + `--stddev-input-tokens`. Mappa degli strumenti nel 2026: quelli specializzati per LLM (GenAI-Perf, LLMPerf, LLM-Locust, guidellm) per l'accuratezza a livello di token; **k6 v2026.1.0** + **k6 Operator 1.0 GA (set 2025)** — consapevoli dello streaming, distribuiti nativamente su Kubernetes tramite i CRD TestRun/PrivateLoadZone, ideali per i gate CI/CD; Vegeta per la saturazione a frequenza costante in Go; Locust 2.43.3 solo con l'estensione LLM-Locust per lo streaming. Pattern di carico: steady-state, ramp, spike (test di autoscaling), soak (memory leak).

**Type:** Build
**Languages:** Python, TypeScript (stdlib, toy realistic-prompt generator + latency collector)
**Prerequisites:** Phase 17 · 08 (Inference Metrics), Phase 17 · 03 (GPU Autoscaling)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Spiegare i due anti-pattern (trappola del GIL, trappola dell'uniformità dei prompt) che fanno mentire i load tester generici sulle API LLM.
- Scegliere uno strumento per uno scopo dato: LLMPerf (esecuzione di benchmark), k6 + estensione streaming (gate CI), guidellm (sintetico su larga scala), GenAI-Perf (riferimento NVIDIA).
- Progettare quattro pattern di carico (steady, ramp, spike, soak) e indicare la modalità di fallimento che ciascuno intercetta.
- Costruire una distribuzione realistica dei prompt usando media + deviazione standard dei token di input anziché una lunghezza fissa.

## Il problema

Hai testato con k6 il tuo endpoint LLM a 500 utenti concorrenti. Ha retto. Hai rilasciato. In produzione, con 200 utenti reali, il servizio è crollato: il TTFT P99 è esploso, le GPU sono rimaste al massimo.

Sono successe due cose. Primo, k6 ha inviato 500 prompt identici: il tuo request coalescing e il prefix caching hanno fatto sembrare che gestissi 500 decode concorrenti, mentre in realtà ne gestivi uno. Secondo, k6 non tiene traccia della latenza inter-token nelle risposte in streaming come la percepisce l'occhio; vede una connessione HTTP, non 500 token che arrivano a intervalli variabili.

Il load testing per gli LLM è una disciplina a sé.

## Il concetto

### La trappola del GIL (Locust)

Locust usa Python ed esegue la tokenizzazione lato client sotto il GIL. Con alta concorrenza il tokenizer si accoda dietro la generazione delle richieste. La latenza inter-token riportata include l'arretrato di tokenizzazione lato client. Pensi che il server sia lento; è il test harness.

Soluzione: l'estensione LLM-Locust sposta la tokenizzazione in processi separati, oppure usa un harness in un linguaggio compilato (k6, LLMPerf con tokenizers.rs).

### La trappola dell'uniformità dei prompt

Tutti i load tester noti ti permettono di configurare un solo prompt. In un test a ciclo di 10,000 iterazioni viene inviato ogni volta esattamente lo stesso prompt. Il server vede sempre lo stesso prefisso: i prefix cache hit si avvicinano al 100% e il throughput sembra ottimo.

Soluzione: campiona da una distribuzione di prompt. LLMPerf usa `--mean-input-tokens 500 --stddev-input-tokens 150`: lunghezze diverse, contenuti diversi.

### Quattro pattern di carico

1. **Steady-state** — RPS costante per 30-60 min. Intercetta: regressioni delle prestazioni di base.
2. **Ramp** — aumenta linearmente gli RPS da 0 al target in 15 min. Intercetta: punto di rottura della capacità, anomalie di warm-up.
3. **Spike** — improvviso 3-10x di RPS per 2 min, poi si torna indietro. Intercetta: latenza dell'autoscaling, saturazione delle code, impatto del cold start.
4. **Soak** — steady-state per 4-8 ore. Intercetta: memory leak, deriva dei connection pool, overflow dell'osservabilità.

### Mappa degli strumenti 2026

**LLMPerf** (Anyscale) — Python ma con tokenizzazione basata su Rust. Prompt con media/deviazione standard. Consapevole dello streaming. Il miglior default per le esecuzioni di performance.

**NVIDIA GenAI-Perf** — il riferimento di NVIDIA. Usa il client Triton; copertura completa delle metriche. Nota che il suo ITL esclude il TTFT; quello di LLMPerf lo include. I due strumenti producono un TPOT diverso per lo stesso server.

**LLM-Locust** (TrueFoundry) — estensione di Locust che risolve la trappola del GIL. DSL Locust familiare + metriche di streaming.

**guidellm** — benchmarking sintetico su larga scala.

**k6 v2026.1.0** + **k6 Operator 1.0 GA (set 2025)**:
- k6 stesso (Go, compilato, niente GIL) ha aggiunto metriche consapevoli dello streaming.
- k6 Operator usa i CRD TestRun / PrivateLoadZone per test distribuiti nativi Kubernetes.
- Ideale per gate CI/CD e test degli SLA.

**Vegeta** — Go, più semplice di k6. Saturazione HTTP a frequenza costante. Non conosce gli LLM ma va bene per testare gateway / rate limit.

**Locust 2.43.3 stock** — ha la trappola del GIL per gli LLM. Solo con l'estensione LLM-Locust.

### Gate SLA nella CI

Esegui k6 sulla PR con:

- 30-50 iterazioni ciascuna agli RPS di base.
- Gate: TTFT P50/P95, 5xx < 5%, TPOT sotto soglia.
- Interrompi la build in caso di violazione.

### Distribuzione realistica dei prompt

Costruiscila da campioni di traffico reale (se li hai) o da distribuzioni pubblicate (ad es. prompt ShareGPT per la chat, HumanEval per il codice). Passa media + deviazione standard a LLMPerf. Evita a ogni costo il ciclo con un solo prompt.

### Numeri da ricordare

- k6 Operator 1.0 GA: settembre 2025.
- k6 v2026.1.0: metriche consapevoli dello streaming.
- Esecuzione tipica di LLMPerf: 100-1000 richieste a concorrenza X.
- Gate CI tipico: 30-50 iterazioni per PR.
- Quattro pattern: steady, ramp, spike, soak.

```figure
load-pattern-waves
```

## Usalo

`code/main.py` simula un load test con una distribuzione realistica dei prompt, misura il TPOT effettivo e dimostra la trappola del prompt uniforme.

## Mettilo in produzione

Questa lezione produce `outputs/skill-load-test-plan.md`. Dati carico di lavoro e SLA, sceglie lo strumento e progetta i quattro pattern di carico.

## Esercizi

1. Esegui `code/main.py`. Confronta la distribuzione uniforme con quella realistica: dov'è il divario?
2. Scrivi lo script k6 per un gate CI: TTFT P95 < 800 ms a 100 concorrenti, durata 5 minuti.
3. Il tuo soak test mostra la memoria che cresce di 50 MB/ora. Indica tre cause e la strumentazione per distinguerle.
4. Spike test da 10 RPS a 100 RPS. Qual è il tempo di recupero atteso se sono presenti Karpenter + il production-stack di vLLM (Phase 17 · 03 + 18)?
5. GenAI-Perf riporta TPOT=6ms; LLMPerf riporta TPOT=11ms sullo stesso server. Spiega.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| LLMPerf | "the LLM harness" | Strumento di benchmark di Anyscale, consapevole dello streaming |
| GenAI-Perf | "NVIDIA tool" | Harness di riferimento di NVIDIA |
| LLM-Locust | "Locust for LLMs" | Estensione di Locust che risolve la trappola del GIL |
| guidellm | "synthetic benchmark" | Strumento sintetico su larga scala |
| k6 Operator | "K8s k6" | k6 distribuito basato su CRD |
| GIL trap | "Python client overhead" | L'arretrato di tokenizzazione gonfia la latenza riportata |
| Prompt-uniformity trap | "single-prompt lie" | Il ciclo con lo stesso prompt colpisce la cache e gonfia il throughput |
| Steady-state | "constant load" | RPS piatti per N minuti |
| Ramp | "linear up" | Da 0 al target nell'arco della durata |
| Spike | "burst test" | Moltiplicatore improvviso, poi ritorno |
| Soak | "long test" | Ore, per rilevare i leak |

## Letture consigliate

- [TianPan — Load Testing LLM Applications](https://tianpan.co/blog/2026-03-19-load-testing-llm-applications)
- [PremAI — Load Testing LLMs 2026](https://blog.premai.io/load-testing-llms-tools-metrics-realistic-traffic-simulation-2026/)
- [NVIDIA NIM — Introduction to LLM Inference Benchmarking](https://docs.nvidia.com/nim/large-language-models/1.0.0/benchmarking.html)
- [TrueFoundry — LLM-Locust](https://www.truefoundry.com/blog/llm-locust-a-tool-for-benchmarking-llm-performance)
- [LLMPerf](https://github.com/ray-project/llmperf)
- [k6 Operator](https://github.com/grafana/k6-operator)
