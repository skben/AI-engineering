# Selezione del serving self-hosted — Abbinare il motore all'hardware e alla scala

> La scelta del motore dipende da hardware, scala ed ecosistema, non dalla lettura di una classifica. Quattro motori dominano l'inferenza self-hosted nel 2026: llama.cpp, Ollama, vLLM, SGLang, con TGI in coda in modalità di manutenzione. **llama.cpp** è il più veloce su CPU: supporto più ampio ai modelli, controllo totale su quantizzazione e threading. **Ollama** è l'installazione con un solo comando per il laptop di sviluppo; confrontalo con llama.cpp e vLLM sul tuo hardware prima di metterlo sotto un carico simile alla produzione. **TGI è entrato in modalità di manutenzione l'11 dicembre 2025**: solo bug fix, throughput grezzo ~10% inferiore a vLLM, ma storicamente con la migliore observability e integrazione con l'ecosistema HF. Questo stato di manutenzione lo rende una scommessa rischiosa sul lungo periodo: SGLang o vLLM sono default più sicuri per i nuovi progetti. **vLLM** è il default generalista per la produzione e ha rilasci frequenti: v0.15.1 (febbraio 2026) era una patch release con fix per RTX Blackwell (SM120), seguita da v0.34.0 a novembre 2026. **SGLang** è lo specialista per l'agentico multi-turn e i carichi con molti prefissi: oltre 400.000 GPU in produzione (xAI, LinkedIn, Cursor, Oracle, GCP, Azure, AWS). Vincoli hardware: CPU-first → llama.cpp. AMD / non NVIDIA → vLLM è il percorso con il supporto più solido (TRT-LLM è legato a NVIDIA). Pattern di pipeline 2026: dev = Ollama, staging = llama.cpp, prod = vLLM o SGLang. I motori usano formati di pesi diversi — GGUF per la famiglia llama.cpp, safetensors di HF per i motori GPU — quindi tra una fase e l'altra può servire una conversione di formato.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, engine-decision tree walker)
**Prerequisites:** All Phase 17 lessons covering engines (04, 06, 07, 09, 18)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Scegli un motore in base all'hardware (CPU / AMD / NVIDIA Hopper / Blackwell), alla scala (1 utente / 100 / 10.000) e al carico di lavoro (chat generale / agent / contesto lungo).
- Indica lo stato di manutenzione di TGI nel 2026 (11 dicembre 2025) e perché orienta i nuovi progetti verso vLLM o SGLang.
- Descrivi la pipeline dev/staging/prod, compreso il punto in cui una conversione di formato da GGUF a safetensors si colloca tra le fasi.
- Spiega perché "CPU-first" porta a llama.cpp e "AMD" esclude TRT-LLM.

## Il problema

Il tuo team avvia un nuovo progetto LLM self-hosted. Un ingegnere dice Ollama, un altro dice vLLM, un terzo dice "TGI non funziona già out of the box?" Tutti e tre hanno ragione in contesti diversi. Nessuno ha ragione per tutti.

Nel 2026 l'albero delle scelte conta: prima l'hardware, poi la scala, poi il carico di lavoro. E un evento specifico del 2025 — TGI che entra in modalità di manutenzione l'11 dicembre — cambia il default per i nuovi progetti.

## Il concetto

### I cinque motori

| Motore | Ideale per | Note |
|--------|----------|-------|
| **llama.cpp** | CPU / edge / dipendenze minime / supporto più ampio ai modelli | Il più veloce su CPU, controllo totale |
| **Ollama** | Laptop di sviluppo, singolo utente, installazione con un comando | Pensato per una macchina; fai benchmark prima di un carico simile alla produzione |
| **TGI** | Ecosistema HF, settori regolamentati | **Modalità di manutenzione dall'11 dic 2025** |
| **vLLM** | Produzione generalista, 100+ utenti | Default di produzione ad ampio uso; v0.34.0 nov 2026 |
| **SGLang** | Agentico multi-turn, carichi con molti prefissi | 400.000+ GPU in produzione |

### Decisione che parte dall'hardware

**CPU-first** → llama.cpp. Anche Ollama funziona, ma è più lento. Nessun altro motore è competitivo su CPU.

**GPU AMD** → vLLM è il percorso con il supporto più solido (supporto AMD ROCm). Funziona anche SGLang. TRT-LLM è legato a NVIDIA, quindi è escluso.

**NVIDIA Hopper (H100 / H200)** → vLLM o SGLang o TRT-LLM. Tutti e tre di prima fascia.

**NVIDIA Blackwell (B200 / GB200)** → TRT-LLM è il leader di throughput (Phase 17 · 07). vLLM e SGLang seguono da vicino.

**Apple Silicon (serie M)** → llama.cpp (Metal). Ollama lo incapsula. Anche il quickstart di vLLM indica un percorso per macOS tramite vLLM-Metal.

### Decisione sulla scala, al secondo posto

**1 utente / dev locale** → Ollama. Un comando, primo token in pochi secondi.

**10-100 utenti / piccolo team** → vLLM su singola GPU.

**100-10k utenti / produzione** → vLLM production-stack (Phase 17 · 18) o SGLang.

**10k+ utenti / enterprise** → vLLM production-stack + disaggregato (Phase 17 · 17) + LMCache (Phase 17 · 18).

### Decisione sul carico di lavoro, al terzo posto

**Chat generale / Q&A** → vince vLLM come default generalista.

**Agentico multi-turn (tool, pianificazione, memoria)** → domina la RadixAttention di SGLang (Phase 17 · 06).

**RAG con forte riuso dei prefissi** → SGLang.

**Generazione di codice** → vLLM va bene; SGLang è leggermente migliore sulla cache.

**Contesto lungo (128K+)** → vLLM + chunked prefill; SGLang + KV a livelli.

### La trappola della manutenzione di TGI

Hugging Face TGI è entrato in modalità di manutenzione l'11 dicembre 2025: da qui in avanti solo bug fix. Storicamente: observability di prima fascia, integrazione con l'ecosistema HF tra le migliori (model card, strumenti di sicurezza), leggermente dietro vLLM sul throughput grezzo.

Per i nuovi progetti nel 2026: evita TGI come default. I deployment TGI esistenti possono continuare, ma prima o poi vanno migrati. SGLang e vLLM sono i default più sicuri.

### Il pattern di pipeline

Dev (Ollama) → staging (llama.cpp) → prod (vLLM). I motori usano formati di pesi diversi — GGUF per la famiglia llama.cpp, safetensors di HF per i motori GPU — quindi tra una fase e l'altra può servire una conversione di formato. Gli ingegneri iterano rapidamente sui laptop; lo staging rispecchia la quantizzazione della produzione; la prod è il target di serving.

### Avvertenza su Ollama

Ollama è ottimo per lo sviluppo. Non è ottimo per la produzione condivisa: la serializzazione HTTP di Go aggiunge overhead, la gestione della concorrenza è più semplice di quella di vLLM, il supporto a OpenTelemetry è in ritardo. Usa Ollama dove eccelle — un utente, un comando — e passa a vLLM per il serving condiviso.

### Self-hosted contro managed è una decisione separata

La Phase 17 · 01 (hyperscaler managed) e la · 02 (piattaforme di inferenza) trattano il managed. Questa lezione presume che tu abbia già deciso di fare self-hosting. Motivi per farlo: residenza dei dati, fine-tune personalizzato, costo totale di proprietà su larga scala, modello di dominio non disponibile in hosting.

### Numeri da ricordare

- Modalità di manutenzione di TGI: 11 dicembre 2025.
- vLLM v0.15.1: febbraio 2026, fix per RTX Blackwell (SM120). v0.34.0: novembre 2026.
- Impronta di produzione di SGLang: 400.000+ GPU.
- Throughput di Ollama rispetto a llama.cpp o vLLM: nessun dato da fonte primaria; misuralo sul tuo hardware.

```figure
data-parallel
```

## Usalo

`code/main.py` è un decision-tree walker: dati hardware + scala + carico di lavoro, sceglie un motore e spiega perché.

## Mettilo in produzione

Questa lezione produce `outputs/skill-engine-picker.md`. Dati i vincoli, sceglie un motore e scrive il piano di migrazione.

## Esercizi

1. Esegui `code/main.py` con il tuo hardware / scala / carico di lavoro. L'output corrisponde alla tua intuizione?
2. La tua infrastruttura ha 12 H100 e 8 AMD MI300X. Quale motore? Perché TRT-LLM è fuori questione?
3. Un team vuole usare TGI nel 2026 perché "è quello che conosciamo". Argomenta a favore della migrazione.
4. Da Ollama in dev a vLLM in prod: cosa cambia in quantizzazione, configurazione e observability?
5. Prodotto RAG con lunghezza di prefisso P99 di 8K e alto riuso tra i tenant. Scegli un motore e combinalo con Phase 17 · 11 + 18.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| llama.cpp | "quello per CPU" | Supporto più ampio ai modelli, il più veloce su CPU |
| Ollama | "quello da laptop" | Installazione con un comando, throughput da sviluppo |
| TGI | "il serving di HF" | In modalità di manutenzione da dic 2025 |
| vLLM | "il default" | Baseline di produzione ad ampio uso nel 2026 |
| SGLang | "quello agentico" | Molti prefissi, RadixAttention |
| TRT-LLM | "legato a NVIDIA" | Leader di throughput su Blackwell, solo NVIDIA |
| GGUF | "il formato di llama.cpp" | Varianti K-quant incluse nel pacchetto |
| Production-stack | "vLLM su K8s" | Deployment di riferimento della Phase 17 · 18 |
| Pattern di pipeline | "dev→stage→prod" | Ollama → llama.cpp → vLLM; i formati dei pesi cambiano per motore |

## Letture consigliate

- [AI Made Tools — vLLM vs Ollama vs llama.cpp vs TGI 2026](https://www.aimadetools.com/blog/vllm-vs-ollama-vs-llamacpp-vs-tgi/)
- [Morph — llama.cpp vs Ollama 2026](https://www.morphllm.com/comparisons/llama-cpp-vs-ollama)
- [n1n.ai — Comprehensive LLM Inference Engine Comparison](https://explore.n1n.ai/blog/llm-inference-engine-comparison-vllm-tgi-tensorrt-sglang-2026-03-13)
- [PremAI — 10 Best vLLM Alternatives 2026](https://blog.premai.io/10-best-vllm-alternatives-for-llm-inference-in-production-2026/)
- [TGI maintenance announcement](https://github.com/huggingface/text-generation-inference) — note di rilascio.
- [vLLM v0.15.1 release notes](https://github.com/vllm-project/vllm/releases)
