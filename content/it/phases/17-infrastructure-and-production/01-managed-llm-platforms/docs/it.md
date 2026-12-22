# Piattaforme LLM gestite — Bedrock, Vertex AI, Azure OpenAI

> Tre hyperscaler, tre strategie distinte. AWS Bedrock è un marketplace di modelli — Claude, Llama, Titan, Stability, Cohere dietro un'unica API. Azure OpenAI è una partnership esclusiva con OpenAI più le Provisioned Throughput Units (PTU) per la capacità dedicata. Vertex AI è Gemini-first, con la migliore offerta per contesto lungo e multimodalità. Nel 2026 Artificial Analysis misura Azure OpenAI a ~50 ms di mediana e Bedrock a ~75 ms su equivalenti di Llama 3.1 405B — le PTU spiegano il divario, perché la capacità dedicata batte quella condivisa on-demand. La regola di decisione non è «qual è il più veloce», ma «quale catalogo di modelli e quale superficie FinOps si adattano al mio prodotto». Questa lezione ti insegna a scegliere con i compromessi messi per iscritto, non a sensazione.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy cost-and-latency comparator)
**Prerequisites:** Phase 11 (LLM Engineering), Phase 13 (Tools & Protocols)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Nomina le tre strategie di piattaforma (marketplace vs esclusiva vs Gemini-first) e associa ciascuna a un caso d'uso di prodotto.
- Spiega cosa ti garantiscono le Provisioned Throughput Units (PTU) in Azure OpenAI e perché Bedrock on-demand risulta tipicamente più lento di ~25 ms alla scala 405B.
- Disegna la superficie di attribuzione FinOps di ciascuna piattaforma (Bedrock Application Inference Profiles vs progetto-per-team su Vertex vs scope di Azure + prenotazioni PTU).
- Scrivi una policy «minimo due provider» e spiega perché il lock-in su un singolo vendor è l'errore costoso del 2026.

## Il problema

Hai scelto Claude 3.7 Sonnet per il tuo prodotto. Ora devi servirlo. Puoi chiamare direttamente l'API di Anthropic, oppure chiamarlo tramite AWS Bedrock, oppure passare da un gateway. L'API diretta è la più semplice; Bedrock aggiunge BAA, endpoint VPC, IAM e attribuzione con CloudWatch. Il gateway aggiunge failover, fatturazione unificata e rate limit tra provider.

La domanda più profonda riguarda il catalogo. Se ti servono Claude, Llama e Gemini nello stesso prodotto, non puoi comprarli tutti nello stesso posto, a meno che quel posto non sia Bedrock più Vertex più Azure OpenAI contemporaneamente. Gli hyperscaler non sono intercambiabili — ciascuno ha fatto una scommessa diversa su chi possiede il livello dei modelli.

Questa lezione mappa le tre scommesse, il divario di latenza, il divario FinOps e il rischio di lock-in.

## Il concetto

### Tre strategie

**AWS Bedrock** — il marketplace. Claude (Anthropic), Llama (Meta), Titan (prima parte AWS), Stability (immagini), Cohere (embedding), Mistral, più sotto-cataloghi di immagini ed embedding. Una API, una superficie IAM, un export CloudWatch. La scommessa di Bedrock è che i clienti vogliano più opzioni che un singolo modello.

**Azure OpenAI** — la partnership esclusiva. Ottieni GPT-4 / 4o / 5 / serie o, DALL·E, Whisper e il fine-tuning dei modelli OpenAI nei datacenter Azure. Nessun modello non-OpenAI nel catalogo «Azure OpenAI Service» — quelli vanno in Azure AI Foundry (prodotto separato). La scommessa di Azure è che OpenAI resti la frontiera e che i clienti vogliano controlli enterprise su quella specifica relazione.

**Vertex AI** — prima Gemini, tutto il resto dopo. Gemini 1.5 / 2.0 / 2.5 Flash e Pro, più Model Garden (terze parti). La scommessa di Vertex è il contesto lungo multimodale — il contesto Gemini da 1M token è l'elemento distintivo.

### Divario di latenza su larga scala

Artificial Analysis esegue benchmark continui. Su deploy equivalenti di Llama 3.1 405B, la latenza mediana del primo token su Azure è circa 50 ms con le PTU; Bedrock su on-demand condiviso è circa 75 ms. Il divario non è un fallimento di AWS — è una differenza di modello di capacità. Azure vende le PTU (Provisioned Throughput Units), che riservano capacità GPU al tuo tenant. L'equivalente di Bedrock (Provisioned Throughput) esiste ma parte da circa $21/ora per unità, e la maggior parte dei clienti resta sull'on-demand condiviso.

La capacità condivisa on-demand compete con il traffico di ogni altro cliente. La capacità dedicata no. Se lo SLA del tuo prodotto è TTFT < 100 ms al P99, o compri PTU su Azure, o compri il Provisioned Throughput di Bedrock, o accetti la varianza di default.

### Economia del Provisioned Throughput

PTU di Azure: un blocco riservato di calcolo per l'inferenza. Fino a ~70% di risparmio rispetto all'on-demand per carichi prevedibili. Costo fisso all'ora indipendentemente dal traffico — paghi la prenotazione anche quando è inattiva. Il punto di pareggio è di solito intorno al 40-60% di utilizzo sostenuto.

Provisioned Throughput di Bedrock: $21-$50 all'ora a seconda di modello e regione. Stesso ragionamento — il pareggio è intorno a metà dell'utilizzo di picco. È richiesto un impegno mensile.

La capacità provisioned di Vertex è venduta per SKU di Gemini; il prezzo varia per modello e regione ed è meno pubblicizzato.

### Superficie FinOps — la vera differenza

**Bedrock Application Inference Profiles** sono l'attribuzione più pulita del marketplace. Etichetti un profilo con `team`, `product`, `feature`; instradi tutte le invocazioni dei modelli attraverso di esso; CloudWatch separa il costo per profilo senza post-elaborazione. Aggiunti nel 2025, restano i più granulari tra i nativi degli hyperscaler.

L'attribuzione su **Vertex** è progetto-per-team più label ovunque. Modelli ogni team come un progetto GCP, metti label su ogni risorsa e usi BigQuery Billing Export + DataStudio per i riepiloghi. Più lavoro, ma BigQuery ti dà SQL arbitrario sui dati di costo.

**Azure** si affida agli scope di subscription/resource group più i tag, con le prenotazioni PTU come oggetto di costo di prima classe. I tag sono ereditati dai resource group, non dalle richieste, quindi l'attribuzione per singola richiesta richiede metriche personalizzate di Application Insights o un gateway che imposti header.

Lo schema: Bedrock è il nativo più pulito, Vertex è il più flessibile grazie a BigQuery, Azure è il più opaco a meno che tu non faccia instrumentation.

### Il lock-in è il rischio del 2026

L'impegno su un singolo hyperscaler andava bene quando dominava un solo modello. Nel 2026 la frontiera si sposta ogni mese — Claude 3.7 un trimestre, Gemini 2.5 il successivo, GPT-5 quello dopo ancora. Legarti a una piattaforma ti esclude da due terzi della frontiera.

Lo schema adottato dai team che funzionano: minimo due provider per ogni chiamata LLM critica per il prodotto. Bedrock più Azure OpenAI è la coppia comune — Claude da una, GPT dall'altra, failover tra le due, stesso gateway. L'aumento di costo è trascurabile perché il gateway instrada in modo ottimale; l'aumento di disponibilità durante i disservizi (come l'incidente di Azure OpenAI di gennaio 2025, il disservizio di AWS us-east-1) è decisivo.

### Data residency, BAA e settori regolamentati

Bedrock: BAA nella maggior parte delle regioni; endpoint VPC; guardrail. Default comune nel fintech.
Azure OpenAI: HIPAA, SOC 2, ISO 27001; data residency in UE; il default enterprise per i settori regolamentati.
Vertex: HIPAA, GDPR, data residency per regione; lo stack di compliance di Google Cloud.

Tutte e tre soddisfano la casella di base. Le differenze stanno nelle policy di retention dei dati, nella gestione dei log e nel fatto che l'abuse monitoring legga o meno il tuo traffico (opt-in di default sulla maggior parte; opt-out disponibile per l'enterprise).

### Numeri da ricordare

- TTFT mediano di Azure OpenAI su equivalenti di Llama 3.1 405B: ~50 ms (con PTU).
- TTFT mediano di Bedrock on-demand: ~75 ms.
- Provisioned Throughput di Bedrock: $21-$50/ora per unità.
- Pareggio delle PTU di Azure: ~40-60% di utilizzo sostenuto.
- Risparmio delle PTU rispetto all'on-demand ad alto utilizzo: fino al 70%.

```figure
i4-platform-lanes
```

## Usalo

`code/main.py` confronta le tre piattaforme su un carico di lavoro sintetico — modella l'economia on-demand vs PTU, la varianza del TTFT e la fedeltà dell'attribuzione dei costi. Eseguilo per vedere dove le PTU si ripagano e dove l'ampiezza di modelli del marketplace pesa più di un divario di TTFT.

## Mettilo in produzione

Questa lezione produce `outputs/skill-managed-platform-picker.md`. Dato un profilo di carico di lavoro (modelli necessari, SLA di TTFT, volume giornaliero, requisiti di compliance), raccomanda una piattaforma primaria, una di fallback e un piano di instrumentation FinOps.

## Esercizi

1. Esegui `code/main.py`. A quale utilizzo sostenuto le PTU di Azure battono l'on-demand per un modello di classe 70B? Calcola il pareggio e confrontalo con la fascia dichiarata del 40-60%.
2. Il tuo prodotto richiede Claude 3.7 Sonnet e GPT-4o. Progetta un deploy a due provider — quale va su quale hyperscaler, quale gateway sta davanti, qual è la policy di failover?
3. Un cliente sanitario regolamentato richiede BAA, data residency US-East e TTFT P99 sotto i 100 ms. Scegli una piattaforma e giustificala con tre funzionalità specifiche.
4. Scopri che la tua fattura Bedrock è salita di 4x questo mese senza variazioni di traffico. Senza Application Inference Profiles, come troveresti il responsabile? Con i profili, quanto ci metti?
5. Leggi le pagine dei prezzi di Anthropic API e Bedrock. Per un carico di lavoro Claude da 100M token/mese, qual è più conveniente — l'API diretta di Anthropic, Bedrock on-demand o il Provisioned Throughput di Bedrock?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Bedrock | «il servizio LLM di AWS» | Marketplace di modelli che comprende Claude, Llama, Titan, Mistral, Cohere |
| Azure OpenAI | «il ChatGPT di Azure» | Modelli OpenAI esclusivi nei datacenter Azure con controlli enterprise |
| Vertex AI | «l'LLM di Google» | Piattaforma Gemini-first con Model Garden per i modelli di terze parti |
| PTU | «capacità dedicata» | Provisioned Throughput Unit — GPU di inferenza riservate, prezzate all'ora |
| Application Inference Profile | «tagging di Bedrock» | Profilo di costo/utilizzo per prodotto con tag, nativo di CloudWatch |
| Model Garden | «catalogo Vertex» | La sezione di modelli di terze parti di Vertex AI, separata da Gemini |
| Two-provider minimum | «ridondanza LLM» | Policy di eseguire ogni percorso LLM critico su ≥2 hyperscaler |
| BAA | «scartoffie HIPAA» | Business Associate Agreement; richiesto per i PHI; fornito da tutti e tre |
| Abuse monitoring | «il controllore dei log» | Scansione di sicurezza lato provider su prompt/output; opt-out nell'enterprise |

## Letture consigliate

- [AWS Bedrock Pricing](https://aws.amazon.com/bedrock/pricing/) — listino autorevole e prezzi del Provisioned Throughput.
- [Azure OpenAI Service Pricing](https://azure.microsoft.com/en-us/pricing/details/azure-openai/) — economia delle PTU e listini.
- [Vertex AI Generative AI Pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing) — fasce di Gemini e sovrapprezzi di Model Garden.
- [Artificial Analysis LLM Leaderboard](https://artificialanalysis.ai/) — benchmark continui di latenza e throughput tra provider.
- [The AI Journal — AWS Bedrock vs Azure OpenAI CTO Guide 2026](https://theaijournal.co/2026/03/aws-bedrock-vs-azure-openai/) — framework decisionale per l'enterprise.
- [Finout — Bedrock vs Vertex vs Azure FinOps](https://www.finout.io/blog/bedrock-vs.-vertex-vs.-azure-cognitive-a-finops-comparison-for-ai-spend) — meccaniche di attribuzione a confronto.
