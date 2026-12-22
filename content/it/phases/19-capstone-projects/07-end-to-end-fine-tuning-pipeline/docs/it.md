# Capstone 07 — Pipeline di fine-tuning end to end (dai dati a SFT, DPO e serving)

> Un modello di classe 8B addestrato sui tuoi dati, allineato con DPO sulle tue preferenze, quantizzato, con speculative decoding e servito a un costo misurabile in $/1M token. Lo stack open del 2026 è Axolotl v0.8, TRL 0.15, Unsloth per iterare, GPTQ/AWQ/GGUF per la quantizzazione, vLLM 0.7 con EAGLE-3 per il serving. Il capstone consiste nell'eseguire l'intera pipeline in modo riproducibile (YAML in ingresso, endpoint servito in uscita) e nel pubblicare una model card secondo il Model Openness Framework 2026.

**Type:** Capstone
**Languages:** Python (pipeline), TypeScript, YAML (configs), Bash (scripts)
**Prerequisites:** Phase 2 (ML), Phase 3 (DL), Phase 7 (transformers), Phase 10 (LLMs from scratch), Phase 11 (LLM engineering), Phase 17 (infrastructure), Phase 18 (safety)
**Phases exercised:** P2 · P3 · P7 · P10 · P11 · P17 · P18
**Time:** 35 hours

## Problema

Nel 2026 ogni team AI serio tiene a disposizione una pipeline di fine-tuning. Non perché rilasci un modello base di frontiera, ma perché l'adattamento a valle (SFT di dominio, DPO su preferenze etichettate, draft distillati per lo speculative decoding, serving con EAGLE-3) è dove stanno i guadagni misurabili. Axolotl v0.8 gestisce le config SFT multi-GPU. TRL 0.15 gestisce DPO e GRPO. Unsloth ti dà un'iterazione veloce su singola GPU. vLLM 0.7 con EAGLE-3 spinge il throughput di decodifica di 2-3x senza perdita di qualità. Gli strumenti funzionano; l'arte sta negli YAML, nell'igiene dei dati e nella disciplina di valutazione.

Farai passare un modello base da 8B a 14B (Llama 3.1 8B, Qwen3 14B o Gemma 3 12B) per SFT e poi DPO su dati specifici del task, lo quantizzerai per il serving e misurerai i guadagni con lm-evaluation-harness, RewardBench-2, MT-Bench-v2 e MMLU-Pro. Produrrai una model card secondo il Model Openness Framework 2026. Il punto è la riproducibilità: un solo comando riesegue l'intera pipeline end to end.

## Concetto

La pipeline ha cinque stadi. **Dati**: deduplica (MinHash / Datatrove), filtro di qualità (classificatore in stile Nemotron-CC), pulizia dei PII, controllo dell'igiene degli split contro la contaminazione dei benchmark pubblici. **SFT**: YAML di Axolotl, ZeRO-3 su 8xH100, schedule coseno, sequenze impacchettate, 2-3 epoch. **DPO o GRPO**: config TRL, 1 epoch, coppie di preferenze etichettate da umani o giudicate da un modello, tuning di beta. **Quantizzazione**: GPTQ + AWQ + GGUF per flessibilità di deploy. **Serving**: vLLM 0.7 con head speculative EAGLE-3 (o SGLang con SpecForge), deployment K8s, HPA sul queue-wait.

Le ablazioni sono il deliverable: solo SFT vs SFT+DPO vs SFT+GRPO su tre benchmark specifici del task. Metriche di serving: token/s a batch 1 / 8 / 32, tasso di accettazione di EAGLE-3, $/1M token. Eval di sicurezza: tasso di superamento di Llama Guard 4. Model card: valutazioni dei bias, seed di riproducibilità, licenze dei dati.

## Architettura

```
raw data (HF datasets + internal)
    |
    v
Datatrove dedup + Nemotron-CC quality filter + PII scrub
    |
    v
split hygiene (MMLU-Pro contamination check)
    |
    v
Axolotl SFT config (YAML)  ---> 8xH100, ZeRO-3
    |
    v
TRL DPO / GRPO config       ---> 4xH100, 1 epoch
    |
    v
GPTQ + AWQ + GGUF quantize
    |
    v
vLLM 0.7 + EAGLE-3 speculative decoding
    |
    v
K8s deployment, HPA on queue-wait
    |
    v
lm-eval-harness + RewardBench-2 + MT-Bench-v2 + MMLU-Pro
    |
    v
model card (2026 MOF) + safety eval (Llama Guard 4)
```

## Stack

- Dati: Datatrove per la deduplica, classificatore Nemotron-CC per la qualità, Presidio per i PII
- Base: Llama 3.1 8B, Qwen3 14B o Gemma 3 12B
- SFT: Axolotl v0.8 con ZeRO-3, Flash Attention 3, sequenze impacchettate
- Preference tuning: TRL 0.15 per DPO o GRPO; Unsloth per l'iterazione su singola GPU
- Quantizzazione: GPTQ (Marlin), AWQ, GGUF tramite llama.cpp
- Serving: vLLM 0.7 con speculative decoding EAGLE-3 (o SGLang 0.4 + SpecForge)
- Eval: lm-evaluation-harness, RewardBench-2, MT-Bench-v2, MMLU-Pro
- Eval di sicurezza: Llama Guard 4, ShieldGemma-2
- Infrastruttura: Kubernetes + NVIDIA device plugin, HPA sulla metrica queue-wait
- Osservabilità: W&B per l'addestramento, Langfuse per l'inferenza

```figure
ce-finetune-stages
```

## Costruiscilo

1. **Pipeline dei dati.** Esegui la deduplica Datatrove sul corpus grezzo. Applica un classificatore di qualità in stile Nemotron-CC. Presidio rimuove i PII. Scrivi gli split train/val con un seed esplicito.

2. **Controllo della contaminazione.** Per ogni split di validazione, calcola MinHash contro i test set di MMLU-Pro, MT-Bench-v2, RewardBench-2. Rifiuta qualsiasi sovrapposizione.

3. **SFT con Axolotl.** YAML con ZeRO-3, FA3, packing delle sequenze. 2-3 epoch su 8xH100. Log su W&B.

4. **DPO / GRPO con TRL.** Prendi il checkpoint SFT, esegui un epoch di DPO su coppie di preferenze (o GRPO con una ricompensa verificabile su matematica/codice). Fai uno sweep su beta.

5. **Quantizza.** Produci tre quantizzazioni: GPTQ-INT4-Marlin, AWQ-INT4, GGUF-Q4_K_M per llama.cpp. Registra dimensione e throughput nominale.

6. **Serving con speculative decoding.** Config vLLM 0.7 con head di draft EAGLE-3 addestrate tramite Red Hat Speculators. Misura il tasso di accettazione e la latenza di coda a batch 1 / 8 / 32. Riporta i $/1M token rispetto ad Anthropic / OpenAI sulla stessa eval.

7. **Matrice di eval.** Esegui lm-eval-harness, RewardBench-2, MT-Bench-v2, MMLU-Pro su base, solo SFT, SFT+DPO, SFT+GRPO. Produci una tabella.

8. **Eval di sicurezza.** Tasso di superamento di Llama Guard 4 sul dev set. Filtro di output ShieldGemma-2.

9. **Model card.** Template MOF 2026: dati, addestramento, eval, sicurezza, licenza, sezione di riproducibilità con YAML e SHA dei commit.

## Usalo

```
$ ./pipeline.sh config/llama3.3-8b-domainX.yaml
[data]    300k deduped, 12k filtered, 280k accepted (seed=7)
[SFT]     3 epochs, 8xH100, 6h12m, val loss 1.42 -> 1.03
[DPO]     1 epoch, beta=0.08, 4xH100, 1h40m
[quant]   GPTQ-INT4 4.6 GB, AWQ-INT4 4.8 GB, GGUF-Q4_K_M 5.1 GB
[serve]   vLLM 0.7, EAGLE-3 acceptance 0.74, p99 126ms @ bs=8
[eval]    MMLU-Pro +3.2, MT-Bench-v2 +0.41, RewardBench-2 +0.08
[card]    model-card.md generated under 2026 MOF
```

## Mettilo in produzione

`outputs/skill-finetuning-pipeline.md` descrive il deliverable. Un solo comando fa passare i dati da SFT a DPO, poi a quantizzazione, serving ed eval, ed emette una model card + l'endpoint servito.

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | Delta di eval rispetto al base | Guadagno misurato sui task target (MMLU-Pro, MT-Bench-v2, specifici del task) |
| 20 | Riproducibilità della pipeline | Un comando riesegue tutto end to end con seed identici |
| 20 | Igiene dei dati | Tasso di deduplica, copertura della pulizia PII, controllo contaminazione verde |
| 20 | Efficienza del serving | token/s a bs=1/8/32, tasso di accettazione EAGLE-3, $/1M token |
| 15 | Model card + eval di sicurezza | Completezza MOF 2026 + tasso di superamento di Llama Guard 4 |
| **100** | | |

## Esercizi

1. Esegui solo SFT vs SFT+DPO vs SFT+GRPO sullo stesso benchmark specifico del task. Riporta quale metodo di preferenza vince e di quanto.

2. Sostituisci Llama 3.1 8B con Qwen3 14B. Misura i $/1M token a parità di qualità.

3. Misura il tasso di accettazione di EAGLE-3 su dati di dominio vs ShareGPT generico. Riporta il delta e cosa significa per i budget di latenza.

4. Inietta l'1% di contaminazione (fai trapelare le risposte di MMLU-Pro nei dati di addestramento) e riesegui l'eval. Osserva l'accuratezza su MMLU-Pro salire in modo irrealistico. Costruisci un gate CI di controllo della contaminazione che lo intercetti.

5. Aggiungi SFT con LoRA come alternativa al fine-tuning completo. Misura il divario di qualità con una memoria 10x inferiore.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Axolotl | "Trainer SFT" | Trainer unificato guidato da YAML per SFT, DPO e distillazione |
| TRL | "Preference tuner" | Libreria Hugging Face per DPO, GRPO, PPO sugli LLM |
| GRPO | "Group-relative policy optimization" | La ricetta RL di DeepSeek R1 con ricompense verificabili |
| EAGLE-3 | "Draft per speculative decoding" | Head di draft che predicono N token in avanti; vLLM verifica con il modello target |
| MOF | "Model Openness Framework" | Standard 2026 per valutare i rilasci di modelli su dati, codice, licenza |
| Contamination check | "Igiene degli split" | Rilevamento basato su MinHash della fuga del test set nell'addestramento |
| Acceptance rate | "Metrica EAGLE / MTP" | Frazione dei token di draft che il modello target accetta |

## Letture consigliate

- [Axolotl documentation](https://axolotl-ai-cloud.github.io/axolotl/) — il trainer SFT / DPO di riferimento
- [TRL documentation](https://huggingface.co/docs/trl) — implementazioni di riferimento di DPO e GRPO
- [Unsloth](https://github.com/unslothai/unsloth) — riferimento per l'iterazione su singola GPU
- [DeepSeek R1 paper (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948) — metodologia GRPO
- [vLLM + EAGLE-3 documentation](https://docs.vllm.ai) — stack di serving di riferimento
- [SGLang SpecForge](https://github.com/sgl-project/SpecForge) — trainer alternativo per lo speculative decoding
- [Model Openness Framework (arXiv:2403.13784)](https://arxiv.org/abs/2403.13784): lo standard di valutazione per i rilasci open
- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) — runner di eval canonico
