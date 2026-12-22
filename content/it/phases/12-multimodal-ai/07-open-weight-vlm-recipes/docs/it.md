# Ricette di VLM open-weight: che cosa conta davvero

> La letteratura sui VLM open-weight del 2024-2026 è una foresta di tabelle di ablation. MM1 di Apple ha testato 13 combinazioni di image encoder, connector e mix di dati. Molmo di Allen AI ha dimostrato che le didascalie umane dettagliate battono la distillazione da GPT-4V. Cambrian-1 ha confrontato oltre 20 encoder. Idefics2 ha formalizzato lo spazio di progetto a cinque assi. I Prismatic VLM hanno confrontato 27 ricette di addestramento su un benchmark controllato. Da tutto questo rumore emerge un piccolo insieme di risultati che regge tra i paper: l'image encoder conta più dell'architettura del connector, il mix di dati conta più di entrambi, e le didascalie umane dettagliate battono i dati sintetici distillati. Questa lezione legge quelle tabelle al posto tuo.

**Type:** Learn + lab
**Languages:** Python, TypeScript (stdlib, ablation table parser + recipe picker)
**Prerequisites:** Phase 12 · 05 (LLaVA baseline)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Nominare lo spazio di progetto dei VLM a cinque assi: image encoder, connector, LLM, mix di dati, schedule di risoluzione.
- Leggere una tabella di ablation di MM1 / Idefics2 / Cambrian-1 e prevedere quale manopola sposta un dato benchmark.
- Scegliere una ricetta (encoder, connector, dati, risoluzione) per un nuovo VLM dati un budget di calcolo e un mix di compiti.
- Spiegare perché le didascalie umane dettagliate battono la distillazione da GPT-4V a parità di token.

## Il problema

Esistono centinaia di VLM open-weight. Gran parte del divario tra "buono" e "stato dell'arte" non è architettura. È dati, schedule di risoluzione e scelta dell'encoder. Sapere quale manopola girare per prima quando il tuo modello va male ti evita un errore da 5 milioni di ore di GPU.

L'ondata del 2023 (LLaVA-1.5, InstructBLIP, MiniGPT-4) si basava su pretraining con coppie di didascalie + LLaVA-Instruct-150k. Una buona baseline. Arrivava al massimo a circa il 35% su MMMU.

L'ondata del 2024 (MM1, Idefics2, Molmo, Cambrian-1, Prismatic VLMs) ha eseguito ablation esaustive. I risultati sono stati sorprendenti e pratici.

## Il concetto

### Lo spazio di progetto a cinque assi

Idefics2 (Laurençon et al., 2024) ha dato un nome agli assi:

1. Image encoder. CLIP ViT-L/14, SigLIP SO400m/14, DINOv2 ViT-g/14, InternViT-6B. Gli encoder differiscono per dimensione di patch, risoluzione e obiettivo di pretraining.
2. Connector. MLP (2-4 layer), Q-Former (32 query + cross-attention), Perceiver Resampler (64 query), C-Abstractor (convoluzionale + pooling bilineare).
3. Modello linguistico. Llama-3 8B / 70B, Mistral 7B, Phi-3, Gemma-2, Qwen2.5. La dimensione dell'LLM è il costo dominante in parametri.
4. Dati di addestramento. Coppie di didascalie (CC3M, LAION), interleaved (OBELICS, MMC4), instruction (LLaVA-Instruct, ShareGPT4V, PixMo, Cauldron).
5. Schedule di risoluzione. Fissa 224/336/448, AnyRes, dinamica nativa. Incrementata durante l'addestramento o costante.

Ogni VLM di produzione compie una scelta su ciascun asse. Gran parte della varianza nei punteggi MMMU è spiegata dagli assi 1, 4 e 5, non da quale connector hai scelto.

### Asse 1: encoder > connector

MM1 Sezione 3.2 ha mostrato che passare da CLIP ViT-L/14 a SigLIP SO400m/14 aggiungeva oltre 3 punti su MMMU. Passare il connector da MLP a Perceiver Resampler ne aggiungeva meno di 1. Idefics2 ha replicato: SigLIP > CLIP, Q-Former ≈ MLP ≈ Perceiver a parità di numero di token.

"Cambrian Vision Encoders Match-Up" di Cambrian-1 (Tong et al., 2024) ha messo alla prova oltre 20 encoder su un benchmark centrato sulla visione (CV-Bench). La vetta della classifica è un misto di DINOv2 e SigLIP; CLIP è a metà classifica; ImageBind e ViT-MAE stanno più in basso. Il divario tra CLIP ViT-L e DINOv2 ViT-g/14 è di circa 5-7 punti su CV-Bench.

L'encoder predefinito del 2026 per i VLM open è SigLIP 2 SO400m/14 per feature semantiche e dense, a volte concatenato con le feature di DINOv2 ViT-g/14 (lo "Spatial Vision Aggregator" di Cambrian fa proprio questo).

### Asse 2: il design del connector è indifferente

MM1, Idefics2, Prismatic e MM-Interleaved sono arrivati tutti alla stessa conclusione: a numero fisso di token visivi, l'architettura del connector conta poco. Una MLP a 2 layer su patch mediate si comporta entro 1 punto da un Q-Former a 32 query, a parità di budget di token.

Ciò che conta è il numero di token. Più token visivi = più calcolo dell'LLM = prestazioni migliori fino a un certo punto, poi rendimenti decrescenti. 64 token per immagine sono troppo pochi per l'OCR. 576-1024 token sono il punto ottimale per la maggior parte dei VLM open. Oltre 2048 aiutano solo per documenti e grafici.

Q-Former contro MLP è una questione di costo, non di qualità: il Q-Former limita i token a 32-64 indipendentemente dalla risoluzione dell'immagine; la MLP emette tutti i token di patch. Per input ad alta risoluzione il Q-Former risparmia contesto dell'LLM; per bassa risoluzione la differenza è rumore.

### Asse 3: la dimensione dell'LLM fissa il tetto

Raddoppiare l'LLM da 7B a 13B aggiunge in modo affidabile 2-4 punti su MMMU in ogni paper sui VLM. A 70B si saturano la maggior parte dei benchmark. Il tetto di ragionamento multimodale di un VLM è il tetto di ragionamento testuale dell'LLM: l'encoder visivo può solo alimentarlo, non ragionare al suo posto.

Ecco perché Qwen2.5-VL-72B e Claude Opus 4.7 schiacciano MMMU-Pro e ScreenSpot-Pro: il cervello linguistico è enorme. Un VLM da 7B non può sostituire un VLM da 70B con un connector ingegnoso.

### Asse 4: dati, le didascalie umane dettagliate battono la distillazione

Molmo + PixMo (Deitke et al., 2024) è il risultato del 2024 che tutti dovrebbero leggere. Allen AI ha fatto descrivere le immagini ad annotatori umani in passaggi di speech-to-text densi di 1-3 minuti, ottenendo 712K immagini con didascalie dense. Nessuna distillazione da GPT-4V nei dati di addestramento.

Molmo-72B ha battuto Llama-3.2-90B-Vision su 11 benchmark su 11. La differenza non è l'architettura, è la qualità delle didascalie. Le didascalie umane dettagliate contengono 5-10x più informazione per immagine delle brevi didascalie web e restano fedeli ai fatti dove la distillazione da GPT-4V allucina.

ShareGPT4V (Chen et al., 2023) e Cauldron (Idefics2) hanno seguito lo stesso schema con didascalie miste umane + GPT-4V. La tendenza è chiara: per la frontiera del 2026, densità delle didascalie > quantità delle didascalie > comodità della distillazione.

### Asse 5: risoluzione e il suo schedule

Le ablation di Idefics2: da 384 a 448 si aggiungono 1-2 punti. Da 448 a 980 con suddivisione dell'immagine (AnyRes) se ne aggiungono altri 3-5 sui benchmark OCR. L'addestramento a risoluzione piatta si ferma a un'accuratezza media; incrementare la risoluzione (partire da 224, finire a 448 o nativa) addestra più in fretta e arriva più in alto.

Cambrian-1 ha esplorato il compromesso tra risoluzione e token: a calcolo fisso puoi avere più token a risoluzione più bassa o meno token a risoluzione più alta. La risoluzione più alta vince per l'OCR; più token a risoluzione più bassa vincono per la comprensione generale della scena.

La ricetta di produzione 2026: addestra lo Stage 1 a 384 fissi, lo Stage 2 con risoluzione dinamica fino a 1280 per i compiti ad alta intensità di OCR.

### Il confronto controllato di Prismatic

Prismatic VLMs (Karamcheti et al., 2024) è il paper che ha controllato tutti gli assi. Stesso LLM da 13B, stessi dati di instruction, stessa valutazione: varia un solo asse alla volta. Risultati:

- Il numero di token visivi per immagine spiega circa il 60% della varianza.
- La scelta dell'encoder ne spiega circa il 20%.
- L'architettura del connector ne spiega circa il 5%.
- Tutto il resto (mix di dati, scheduler, LR) il restante 15% circa.

È una scomposizione approssimativa, ma è la risposta più netta in letteratura a "che cosa dovrei sottoporre ad ablation per primo".

### Un selettore per il 2026

Date le evidenze, la ricetta open-VLM predefinita per un nuovo progetto nel 2026:

- Encoder: SigLIP 2 SO400m/14 a risoluzione nativa con NaFlex, concatenato con DINOv2 ViT-g/14 per le feature dense se ti servono segmentazione/grounding.
- Connector: MLP a 2 layer sui token di patch. Salta il Q-Former a meno che tu non abbia vincoli sui token.
- LLM: Qwen2.5 / Llama-3.1 / Gemma 2, 7B per il costo, 70B per la qualità, scelto in base alla latenza target.
- Dati: PixMo + ShareGPT4V + Cauldron, integrati con dati di instruction specifici del compito.
- Risoluzione: dinamica (minimo 256, massimo 1280 pixel per lato lungo).
- Schedule: Stage 1 di allineamento (solo proiettore), Stage 2 fine-tuning completo, Stage 3 fine-tuning specifico del compito.

Ognuno di questi default risale a un'ablation misurata nei paper citati alla fine della lezione.

```figure
l5-vlm-recipe-knobs
```

## Usalo

`code/main.py` è un parser di tabelle di ablation e un selettore di ricette. Codifica le tabelle di ablation di MM1 e Idefics2 (condensate) e ti permette di chiedere:

- "Dati il budget X e il compito Y, quale ricetta vince?"
- "Se sostituisco SigLIP con CLIP su un Llama 7B, qual è il delta atteso su MMMU?"
- "Quale asse dovrei sottoporre ad ablation per primo per una risposta con confidenza dell'80%?"

L'output è un elenco ordinato di ricette con i delta attesi sui benchmark e una raccomandazione "ablate first".

## Mettilo in produzione

Questa lezione produce `outputs/skill-vlm-recipe-picker.md`. Dati un mix di compiti target, un budget di calcolo e un obiettivo di latenza, emette una ricetta completa (encoder, connector, LLM, mix di dati, schedule di risoluzione) con citazioni all'ablation che giustifica ogni scelta. Evita agli ingegneri di reinventare la tabella di ablation di Idefics2 a ogni nuovo progetto VLM.

## Esercizi

1. Leggi MM1 Sezione 3.2. Per un LLM fisso da 2B con budget di 50M di immagini, quale encoder vince? La risposta cambierebbe con un LLM da 13B? Perché?

2. Cambrian-1 rileva che concatenare DINOv2 + SigLIP supera ciascuno dei due da solo sui benchmark centrati sulla visione, ma non aggiunge segnale su MMMU. Prevedi quali benchmark ci guadagnano e quali restano piatti.

3. Il tuo obiettivo è un agent per UI mobile su un LLM da 2B. Scegli encoder, connector, risoluzione e mix di dati. Giustifica ogni scelta con una specifica tabella di ablation.

4. Molmo rilascia modelli da 4B e 72B. Il 4B è competitivo con i VLM chiusi da 7B; il 72B batte Llama-3.2-90B-Vision su 11/11 benchmark. Che cosa ti dice questo sull'ipotesi del plateau della dimensione dell'LLM?

5. Progetta una tabella di ablation per isolare la qualità del mix di dati dalla qualità dell'encoder su un VLM da 7B. Quanti run di addestramento servono come minimo? Proponi le impostazioni dei quattro assi.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Ablation | "Girare una manopola" | Addestrare più run che differiscono in esattamente un asse dello spazio di progetto, tenendo fisso tutto il resto |
| Connector | "Ponte" / "proiettore" | Modulo addestrabile che mappa l'output dell'encoder visivo nello spazio dei token dell'LLM (MLP, Q-Former, Perceiver) |
| Didascalia umana dettagliata | "Didascalia densa" | Descrizione scritta da un umano di più frasi (tipicamente 80-300 token), più ricca di un testo alternativo web |
| Distillazione | "Didascalie GPT-4V" | Dati di addestramento generati da un VLM proprietario più forte; comodi ma soggetti a ereditare allucinazioni |
| AnyRes / risoluzione dinamica | "Percorso ad alta risoluzione" | Strategia per dare in input immagini più grandi della risoluzione nativa dell'encoder tramite tiling o M-RoPE |
| Rampa di risoluzione | "Curriculum" | Schedule di addestramento che parte da bassa risoluzione e aumenta, accelerando l'apprendimento dell'allineamento |
| Benchmark centrato sulla visione | "CV-Bench / BLINK" | Valutazione che mette alla prova la percezione visiva fine anziché il ragionamento ad alta intensità linguistica |
| PixMo | "I dati di Molmo" | Dataset di Allen AI da 712K immagini con didascalie dense; parlato umano trascritto in didascalie dense |

## Letture consigliate

- [McKinzie et al. — MM1 (arXiv:2403.09611)](https://arxiv.org/abs/2403.09611)
- [Laurençon et al. — Idefics2 / What matters building VLMs (arXiv:2405.02246)](https://arxiv.org/abs/2405.02246)
- [Deitke et al. — Molmo and PixMo (arXiv:2409.17146)](https://arxiv.org/abs/2409.17146)
- [Tong et al. — Cambrian-1 (arXiv:2406.16860)](https://arxiv.org/abs/2406.16860)
- [Karamcheti et al. — Prismatic VLMs (arXiv:2402.07865)](https://arxiv.org/abs/2402.07865)
