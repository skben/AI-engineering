# Economia delle piattaforme di inferenza — Fireworks, Together, Baseten, Modal, Replicate, Anyscale

> Nel 2026 il mercato dell'inferenza non è più il semplice noleggio di tempo GPU. Si biforca in silicio custom (Groq, Cerebras, SambaNova), piattaforme GPU (Baseten, Together, Fireworks, Modal) e marketplace API-first (Replicate, DeepInfra). Fireworks ha alzato il prezzo di $1/ora per GPU il 1° maggio 2026, e una valutazione di $4B con oltre 10T token/giorno ti dice che il modello guidato dai volumi funziona. Baseten ha chiuso una Series E da $300M a $5B a gennaio 2026. La regola di posizionamento competitivo è semplice: Fireworks ottimizza la latenza, Together la ampiezza del catalogo, Baseten la rifinitura enterprise, Modal la DX nativa Python, Replicate la copertura multimodale, Anyscale il Python distribuito. Questa lezione ti dà una matrice che puoi consegnare a un founder.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy per-call economics comparator)
**Prerequisites:** Phase 17 · 01 (Managed LLM Platforms), Phase 17 · 04 (Serving Engine Internals)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Nomina i tre segmenti di mercato (silicio custom, piattaforme GPU, API-first) e associa ogni vendor a un segmento.
- Spiega perché il modello di prezzo API «per token» tende a comprimersi verso la curva di costo del motore di serving, non quella dell'hardware.
- Calcola il costo effettivo per richiesta su almeno tre vendor e spiega quando il per-minuto (Baseten, Modal) batte il per-token.
- Individua quale piattaforma è il default giusto per un dato carico di lavoro (serverless a raffiche, throughput alto e costante, varianti fine-tuned, multimodale).

## Il problema

Hai valutato le piattaforme gestite degli hyperscaler. Hai deciso che ti serve un provider più specializzato e veloce — Fireworks per la latenza, Together per l'ampiezza, Baseten per un modello custom fine-tuned. Ora hai sei scelte reali e le pagine dei prezzi non sono allineate. Fireworks mostra $/M token; Baseten mostra $/minuto; Modal mostra $/secondo; Replicate mostra $/predizione. Non puoi confrontarli direttamente senza modellare il carico di lavoro.

Peggio ancora, il modello di business dietro ogni pagina dei prezzi è diverso. Fireworks esegue un proprio motore custom (FireAttention) su GPU condivise; la tariffa per token riflette la sua curva di utilizzo. Baseten ti dà Truss + GPU dedicate; il per-minuto riflette l'esclusività. Modal è vero serverless Python — fatturazione al secondo con cold start sotto il secondo. Stesso output (una risposta di un LLM), tre funzioni di costo diverse.

Questa lezione modella le sei e ti dice quando ciascuna vince.

## Il concetto

### I tre segmenti

**Silicio custom** — Groq (LPU), Cerebras (WSE), SambaNova (RDU). Tipicamente un decode 5-10x più veloce di un cluster basato su GPU sullo stesso modello. Prezzo per token più alto (Groq era ~$0.99/M su Llama-70B a fine 2025) ma imbattibile per i casi d'uso sensibili alla latenza. Groq è la scelta di produzione per voice agent e traduzione in tempo reale.

**Piattaforme GPU** — Baseten, Together, Fireworks, Modal, Anyscale. Girano su NVIDIA (H100, H200, B200 nel 2026) o a volte AMD. Lo strato economico tra il «noleggio GPU grezzo» (RunPod, Lambda) e il «servizio gestito di un hyperscaler» (Bedrock).

**Marketplace API-first** — Replicate, DeepInfra, OpenRouter, Fal. Catalogo ampio, pagamento per predizione o al secondo, con enfasi sul tempo alla prima chiamata.

### Fireworks — piattaforma GPU ottimizzata per la latenza

- Motore FireAttention (custom); pubblicizzato con una latenza 4x inferiore a vLLM su configurazioni equivalenti.
- Tier batch a ~50% della tariffa serverless per carichi non interattivi.
- Il modello fine-tuned è servito alla stessa tariffa del modello base — una vera differenza rispetto ai provider che applicano un sovrapprezzo al tuo LoRA.
- Metà 2026: noleggio GPU on-demand aumentato di $1/ora con effetto dal 1° maggio 2026. Prezzi a volume negoziabili su larga scala.
- Segnale finanziario: valutazione di $4B, oltre 10T token/giorno gestiti.

### Together — ottimizzata per l'ampiezza

- Oltre 200 modelli, inclusi i rilasci open-source entro pochi giorni dalla pubblicazione upstream.
- Il 50-70% più economica di Replicate su modelli LLM equivalenti — il posizionamento «AI Native Cloud» punta su volume e catalogo.
- Inferenza + fine-tuning + addestramento in un'unica API.

### Baseten — ottimizzata per la rifinitura enterprise

- Framework Truss: packaging del modello con dipendenze, segreti e configurazione di serving in un unico manifest.
- Gamma di GPU da T4 a B200. Fatturazione al minuto con una ragionevole mitigazione del cold start.
- SOC 2 Type II, pronta per HIPAA. Scelta comune nel fintech e nella sanità.
- Valutazione di $5B, Series E di gennaio 2026 ($300M da CapitalG, IVP, NVIDIA).

### Modal — ottimizzata per il Python nativo

- Infrastructure-as-code in puro Python. Decori una funzione con `@modal.function(gpu="A100")` e fai il deploy con un solo comando.
- Fatturazione al secondo. Cold start di 2-4 s con pre-warming; <1 s per i modelli piccoli.
- Series B da $87M a una valutazione di $1.1B (2025). Il miglior punteggio di developer experience nei sondaggi indipendenti.

### Replicate — ampiezza multimodale

- Pagamento per predizione. La piattaforma di default per modelli di immagini, video e audio.
- Ecosistema di integrazioni (Zapier, Vercel, plugin per CMS).
- Meno competitiva sulle tariffe LLM per token, ma vince sulla varietà multimodale.

### Anyscale — nativa Ray

- Costruita su Ray; RayTurbo è il motore di inferenza proprietario di Anyscale (concorre con vLLM).
- Ideale per carichi Python distribuiti in cui il passo di inferenza è un nodo di un grafo più grande.
- Cluster Ray gestiti; integrazione stretta con Ray AIR e Ray Serve.

### Per-token contro per-minuto — quando vince ciascuno

Il per-token ha senso quando il carico non è sensibile alla latenza ed è a raffiche — paghi solo ciò che usi. Il per-minuto ha senso quando l'utilizzo è alto e prevedibile — batti il per-token quando saturi la GPU.

Regola approssimativa: per carichi sopra un utilizzo sostenuto di ~30% di una GPU dedicata, il per-minuto (Baseten, Modal) inizia a battere il per-token (Fireworks, Together). Sotto quella soglia vince il per-token, perché eviti di pagare l'inattività.

### Il motore custom è il vero fossato

Ogni piattaforma sopra vLLM e SGLang dichiara un motore custom. FireAttention, RayTurbo, lo stack di inferenza di Baseten. Le dichiarazioni sui motori custom hanno un taglio di marketing — l'inquadramento onesto è che vLLM + SGLang rappresentano circa l'80% dell'inferenza open-source in produzione, e le differenze a livello di piattaforma sono DX, attribuzione e SLA.

### Numeri da ricordare

- Noleggio GPU Fireworks: aumento di $1/ora con effetto dal 1° maggio 2026.
- Dichiarazione di Fireworks: latenza 4x inferiore a vLLM su configurazioni equivalenti.
- Together: il 50-70% più economica di Replicate sugli LLM.
- Valutazione di Baseten: $5B (Series E, gen 2026, round da $300M).
- Valutazione di Modal: $1.1B (Series B, 2025).
- Il per-minuto batte il per-token sopra ~30% di utilizzo sostenuto.

```figure
cost-per-token
```

## Usalo

`code/main.py` confronta i sei vendor su un carico di lavoro sintetico attraverso i diversi modelli di prezzo. Riporta $/giorno e $/M token effettivi. Eseguilo per trovare il punto di pareggio tra per-token e per-minuto.

## Mettilo in produzione

Questa lezione produce `outputs/skill-inference-platform-picker.md`. Dati profilo del carico, SLA e budget, sceglie la piattaforma di inferenza primaria e indica la seconda scelta.

## Esercizi

1. Esegui `code/main.py`. A quale utilizzo sostenuto Baseten (per-minuto) batte Fireworks (per-token) per un modello 70B su una H100? Ricava tu stesso il punto di incrocio e confrontalo con la regola empirica.
2. Il tuo prodotto serve generazione di immagini, chat e speech-to-text. Scegli le piattaforme per ogni modalità e indica il pattern di gateway che le unifica.
3. Fireworks alza i prezzi di $1/ora sul tuo modello principale. Modella l'impatto sul costo misto se il 40% del traffico passa al tier batch (50% di sconto).
4. Un cliente regolamentato richiede SOC 2 Type II + HIPAA + GPU dedicate. Quali tre piattaforme sono praticabili e quale vince sul FinOps?
5. Confronta il costo per 1.000 predizioni di Llama 3.1 70B su Fireworks serverless, Together on-demand, Baseten dedicata e API di Replicate. Qual è la più economica a 10 predizioni/giorno? A 10.000?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Custom silicon | «chip non-GPU» | Groq LPU, Cerebras WSE, SambaNova RDU — ottimizzati per il decode |
| FireAttention | «il motore di Fireworks» | Kernel di attenzione custom; pubblicizzato con una latenza 4x inferiore a vLLM |
| Truss | «il formato di Baseten» | Manifest di packaging del modello; dipendenze + segreti + configurazione di serving |
| Per-token | «prezzo API» | Si addebitano i token consumati; non si paga l'inattività |
| Per-minute | «prezzo dedicato» | Si addebita il tempo GPU in tempo reale; vince ad alto utilizzo |
| Per-prediction | «prezzo Replicate» | Si addebita per invocazione del modello; comune per immagini/video |
| RayTurbo | «il motore di Anyscale» | Inferenza proprietaria su Ray; concorre con vLLM sui cluster Ray |
| Batch tier | «50% di sconto» | Coda non interattiva a tariffa ridotta; comune su Fireworks, OpenAI |
| Fine-tuned at base rate | «LoRA di Fireworks» | Le richieste servite con LoRA sono addebitate alla tariffa del modello base (differenziatore) |

## Letture consigliate

- [Fireworks Pricing](https://fireworks.ai/pricing) — tariffe per token, tier batch, noleggio GPU.
- [Baseten Pricing](https://www.baseten.co/pricing/) — tariffe al minuto, capacità impegnata, tier enterprise.
- [Modal Pricing](https://modal.com/pricing) — tariffe GPU al secondo e tier gratuito.
- [Together AI Pricing](https://www.together.ai/pricing) — catalogo dei modelli e tariffe per token.
- [Anyscale Pricing](https://www.anyscale.com/pricing) — prezzi di RayTurbo e Ray gestito.
- [Northflank — Fireworks AI Alternatives](https://northflank.com/blog/7-best-fireworks-ai-alternatives-for-inference) — valutazione comparativa.
- [Infrabase — AI Inference API Providers 2026](https://infrabase.ai/blog/ai-inference-api-providers-compared) — panorama dei vendor.
