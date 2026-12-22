# Capstone 14 — Server di inferenza con speculative decoding

> Lo speculative decoding (una bozza economica propone dei token e il modello target li verifica in un solo passaggio) è ormai un'ottimizzazione pronta per la produzione, non più un trucco da ricerca. EAGLE-3 in vLLM 0.7 offre un throughput di 2.5-3x sul traffico reale. P-EAGLE (AWS 2026) ha spinto ancora più in là la speculazione parallela. SpecForge di SGLang ha addestrato draft head su larga scala. Speculators di Red Hat ha pubblicato bozze allineate per i modelli aperti più comuni. TensorRT-LLM ha reso lo speculative decoding un cittadino di prima classe su NVIDIA. Lo stack di serving di produzione del 2026 è vLLM o SGLang con bozze della famiglia EAGLE, quantizzazione FP8 o INT4 e HPA sul tempo di attesa in coda. Questo capstone consiste nel servire due modelli aperti a un throughput almeno 2.5x la baseline, con un report completo sulla latenza di coda.

**Type:** Capstone
**Languages:** Python (serving), TypeScript, C++ / CUDA (kernel inspection), YAML (configs)
**Prerequisites:** Phase 3 (deep learning), Phase 7 (transformers), Phase 10 (LLMs from scratch), Phase 17 (infrastructure)
**Phases exercised:** P3 · P7 · P10 · P17
**Time:** 30 hours

## Problema

Nel 2026 lo speculative decoding è diventato una commodity. Le draft head EAGLE-3 si addestrano sugli stati nascosti del modello target e predicono N token in anticipo; il modello target verifica in un solo passaggio. Tassi di accettazione del 60-80% si traducono in un throughput end-to-end di 2-3x. vLLM 0.7 lo integra in modo nativo. SGLang + SpecForge ti dà la pipeline di addestramento. Speculators di Red Hat pubblica bozze allineate per Llama 3.3 70B, Qwen3-Coder-30B MoE e GPT-OSS-120B.

Il mestiere sta nelle operazioni di serving, non nel modello. Il tasso di accettazione cambia con la distribuzione del traffico (ShareGPT contro codice contro dati di dominio). La latenza di coda in caso di rifiuto è peggiore rispetto a quando non c'è speculazione: devi riportare il p99 a più dimensioni di batch, non solo i token/sec a regime. Il costo per 1M di token rispetto alle API di Anthropic / OpenAI è la leva di credibilità.

## Concetto

Lo speculative decoding ha due livelli. Un modello **draft** (una head EAGLE-3, un ngram o un modello più piccolo allineato al target) propone k token candidati per passo. Il modello **target** li verifica tutti e k in un solo passaggio; qualsiasi prefisso accettato sostituisce il percorso greedy. Il tasso di accettazione dipende dall'allineamento tra draft e target e dalla distribuzione dell'input.

EAGLE-3 batte le bozze ngram sulla maggior parte del traffico. P-EAGLE esegue una speculazione parallela per alberi di bozze più profondi. Il compromesso: la latenza P99 in caso di rifiuto è più alta, perché il passaggio di verifica è più grande. La configurazione di serving deve riportare la latenza suddivisa per fasce di dimensione del batch per far emergere questo effetto.

Il deployment è su Kubernetes. vLLM 0.7 esegue una replica per GPU o per shard in tensor parallelism. L'HPA scala in base al tempo di attesa in coda anziché alla CPU. Le quantizzazioni FP8 (Marlin) e INT4 (AWQ) mantengono la memoria GPU entro i limiti di una H100 / H200. Il report end-to-end contiene throughput, tasso di accettazione, p50/p99 a batch 1/8/32 e $/1M di token.

## Architettura

```
request ingress
    |
    v
vLLM server (0.7) or SGLang (0.4)
    |
    +-- draft: EAGLE-3 heads | P-EAGLE parallel | ngram fallback
    +-- target: Llama 3.3 70B | Qwen3-Coder-30B | GPT-OSS-120B
    |     quantized FP8-Marlin or INT4-AWQ
    |
    v
verify pass: batch k draft tokens through target
    |
    v (accept prefix; resample for rejected suffix)
    v
token stream back to client
    |
    v
Prometheus metrics: throughput, acceptance rate, queue wait, latency p50/p99
    |
    v
HPA on queue-wait metric
```

## Stack

- Serving: vLLM 0.7 o SGLang 0.4
- Metodi speculativi: draft head EAGLE-3, speculazione parallela P-EAGLE, ripiego su ngram
- Addestramento delle bozze: SpecForge (SGLang) o Red Hat Speculators
- Modelli target: Llama 3.3 70B, Qwen3-Coder-30B MoE, GPT-OSS-120B
- Quantizzazione: FP8 (Marlin), INT4 AWQ
- Deployment: Kubernetes + NVIDIA device plugin; HPA sulla metrica del tempo di attesa in coda
- Valutazione: ShareGPT, MT-Bench-v2, GSM8K, HumanEval per misurare l'accettazione su domini diversi
- Riferimento: speculative decoding di TensorRT-LLM come baseline del fornitore

```figure
cf-spec-decode
```

## Costruiscilo

1. **Preparazione del modello target.** Scegli Llama 3.3 70B. Quantizzalo in FP8 con Marlin. Distribuiscilo con vLLM 0.7 su 1xH100 (o 2x in tensor parallelism).

2. **Sorgente della bozza.** Scarica una draft head EAGLE-3 allineata da Red Hat Speculators (oppure addestrane una con SpecForge). Caricala nella configurazione di speculative decoding di vLLM.

3. **Numeri di baseline.** Prima della speculazione: token/s a batch 1/8/32, latenza p50/p99, utilizzo della GPU. Pubblicali.

4. **Abilita EAGLE-3.** Cambia la configurazione; riesegui lo stesso benchmark. Riporta lo speedup, il tasso di accettazione e la variazione della latenza di coda p99.

5. **P-EAGLE.** Abilita la speculazione parallela; misura l'albero di bozze più profondo rispetto a EAGLE-3 seriale. Riporta il punto di flesso in cui P-EAGLE aiuta e quello in cui peggiora le cose.

6. **Traffico di dominio.** Fai passare nello stesso server traffico ShareGPT, HumanEval e specifico di dominio. Misura il tasso di accettazione per ciascuna distribuzione. Individua quando le bozze vanno alla deriva.

7. **Secondo modello target.** Esegui la stessa pipeline su Qwen3-Coder-30B MoE. La bozza è più delicata (rumore del routing MoE). Riportalo.

8. **HPA su K8s.** Distribuisci su K8s con l'HPA che segue `queue_wait_ms`. Mostra lo scale-out quando il carico triplica.

9. **Confronto dei costi.** Calcola $/1M di token rispetto ad Anthropic Claude Sonnet 4.7 e OpenAI GPT-5.4 sulla stessa valutazione. Pubblicalo.

## Usalo

```
$ curl https://infer.example.com/v1/chat/completions -d '{"messages":[...]}'
[serve]     vLLM 0.7, Llama 3.3 70B FP8, EAGLE-3 active
[decode]    bs=8, accepted_tokens_per_step=3.2, acceptance_rate=0.76
[latency]   first-token 42ms, full-response 980ms (620 tokens)
[cost]      $0.34 per 1M output tokens at sustained throughput
```

## Mettilo in produzione

`outputs/skill-inference-server.md` descrive il deliverable: uno stack di serving misurato con speculative decoding, un report completo di benchmark e un deployment K8s.

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | Speedup misurato rispetto alla baseline | Throughput 2.5x+ a parità di qualità su due modelli |
| 20 | Tasso di accettazione su traffico realistico | Report del tasso di accettazione per distribuzione |
| 20 | Disciplina sulla latenza di coda P99 | p99 a batch 1/8/32 con e senza speculazione |
| 20 | Operations | Deploy su K8s, HPA sul tempo di attesa in coda, rollout fluido |
| 15 | Relazione e metodologia | Spiegazione chiara di che cosa è cambiato e perché |
| **100** | | |

## Esercizi

1. Misura il degrado del tasso di accettazione quando la bozza è indietro di una versione rispetto al target (per esempio la deriva Llama 3.3 -> 3.4). Costruisci un alert di monitoraggio.

2. Implementa il ripiego su ngram: se l'accettazione di EAGLE-3 scende sotto una soglia, passa alle bozze ngram. Riporta il miglioramento di affidabilità.

3. Esegui un esperimento MoE controllato: lo stesso Qwen3-Coder-30B con rumore di routing iniettato e senza. Misura la sensibilità dell'accettazione delle bozze.

4. Estendi a H200 (141 GB). Riporta il margine guadagnato in dimensione del modello per replica e se puoi servire un Llama 3.3 70B non quantizzato.

5. Esegui il benchmark dello speculative decoding di TensorRT-LLM sullo stesso hardware H100. Riporta dove vince rispetto a vLLM.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Modello draft | «Speculatore» | Piccolo modello che propone N token da far verificare al target |
| EAGLE-3 | «Architettura di bozza del 2026» | Draft head addestrata sugli stati nascosti del target; ~75% di accettazione |
| P-EAGLE | «Speculazione parallela» | Albero di rami di bozza verificati in un solo passaggio del target |
| Tasso di accettazione | «Hit rate» | Frazione dei token proposti accettati senza ricampionamento |
| Quantizzazione | «FP8 / INT4» | Pesi a precisione più bassa per far stare più modello nella memoria della GPU |
| Tempo di attesa in coda | «Metrica HPA» | Tempo che una richiesta attende nella coda in sospeso prima dell'inizio dell'inferenza |
| Speculators hub | «Bozze allineate» | Hub di Red Hat Neural Magic con bozze EAGLE per i modelli aperti più comuni |

## Letture consigliate

- [vLLM EAGLE and P-EAGLE documentation](https://docs.vllm.ai) — lo stack di serving di riferimento
- [P-EAGLE (AWS 2026)](https://aws.amazon.com/blogs/machine-learning/p-eagle-faster-llm-inference-with-parallel-speculative-decoding-in-vllm/) — paper e integrazione dello speculative decoding parallelo
- [SGLang SpecForge](https://github.com/sgl-project/SpecForge) — pipeline di addestramento delle draft head
- [Red Hat Speculators](https://github.com/neuralmagic/speculators) — hub di bozze allineate
- [TensorRT-LLM speculative decoding](https://nvidia.github.io/TensorRT-LLM/) — alternativa del fornitore
- [Fireworks.ai serving architecture](https://fireworks.ai/blog) — riferimento commerciale
- [EAGLE-3 paper (arXiv:2503.01840)](https://arxiv.org/abs/2503.01840) — il paper del metodo
- [vLLM repository](https://github.com/vllm-project/vllm) — codice e benchmark
