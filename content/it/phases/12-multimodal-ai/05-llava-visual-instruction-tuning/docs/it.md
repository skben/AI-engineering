# LLaVA e il visual instruction tuning

> LLaVA (aprile 2023) è l'architettura multimodale più copiata del pianeta. Ha sostituito il Q-Former di BLIP-2 con un MLP a 2 layer, ha sostituito la gated cross-attention di Flamingo con una semplice concatenazione di token e si è addestrata su 158k turni di istruzioni visive generati da GPT-4 a partire da didascalie di solo testo. Chiunque abbia costruito un VLM tra il 2023 e il 2026 ha costruito una qualche variante di LLaVA. LLaVA-1.5 ha introdotto un projector MLP e un encoder a 336px. LLaVA-NeXT ha aggiunto il tiling AnyRes per input ad alta risoluzione. LLaVA-OneVision ha unificato immagine singola, immagini multiple e video in un'unica ricetta. Questa lezione legge la ricetta, implementa il projector e spiega perché "il più semplice ha vinto".

**Type:** Build
**Languages:** Python, TypeScript (stdlib, projector + instruction-template builder)
**Prerequisites:** Phase 12 · 02 (CLIP), Phase 11 (LLM Engineering — instruction tuning)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Costruire un projector MLP a 2 layer che mappa gli embedding delle patch del ViT (dim 1024) nella dimensione di embedding di un LLM (dim 4096).
- Seguire la ricetta in due fasi di LLaVA: (1) allineamento del projector su 558k coppie di didascalie, (2) visual instruction tuning su 158k turni generati da GPT-4.
- Costruire un prompt in formato LLaVA con il placeholder del token immagine, il system prompt e i turni utente/assistente.
- Spiegare perché la comunità è passata dal Q-Former all'MLP nonostante il vantaggio del Q-Former sul budget di token.

## Il problema

Il Q-Former di BLIP-2 (Lezione 12.03) comprime un'immagine in 32 token. Pulito, efficiente, buono per i benchmark. Ma ha due problemi.

Primo, il Q-Former è addestrabile ma la sua loss non è il task finale. La fase 1 addestra ITC+ITM+ITG. La fase 2 addestra la loss di LM. Le query imparano una rappresentazione intermedia che poi l'LLM deve decodificare. Nel collo di bottiglia si perde informazione.

Secondo, il Q-Former ha 188M parametri, e alla scala di LLaVA nel 2023 dovevi progettarlo insieme all'LLM di destinazione. Cambi l'LLM, riaddestri il Q-Former. Cambi il vision encoder, riaddestri. Ogni combinazione era un progetto di R&D a sé.

La risposta di LLaVA era imbarazzante per quanto era semplice: prendi i 576 token di patch del ViT, passa ciascuno in un MLP a 2 layer (`1024 → 4096 → 4096`) e riversali tutti e 576 nella sequenza di input dell'LLM. Nessun collo di bottiglia. Nessun preaddestramento di fase 1 su obiettivi strani. Addestri solo l'MLP con una loss di LM diretta.

Da dove vengono i dati? La seconda intuizione di LLaVA: usare GPT-4 (solo testo) per generare dati di istruzione. Dai a GPT-4 la didascalia COCO e i dati delle bounding box di un'immagine e gli chiedi di produrre conversazioni, descrizioni e domande di ragionamento complesse. 158k turni istruzione-risposta gratis. Nessuna annotazione umana.

Il risultato: un VLM addestrato su 8 A100 per un giorno, che ha battuto Flamingo su MMMU e ha rilasciato un checkpoint open che la comunità poteva estendere. A fine 2023 aveva generato più di 50 fork.

## Il concetto

### L'architettura

LLaVA-1.5 a 7B:
- Vision encoder: CLIP ViT-L/14 @ 336 (congelato durante la fase 1, facoltativamente scongelato nella fase 2).
- Projector: MLP a 2 layer con attivazione GELU, `1024 → 4096 → 4096`.
- LLM: Vicuna-7B v1.5 (una variante da 13B usa Vicuna-13B; i fork successivi sono passati a Llama-3.1-8B).

Forward pass su un'immagine + un prompt testuale:

```
img -> ViT -> 576 patches of dim 1024
patches -> MLP -> 576 tokens of dim 4096
prompt: system + "<image>" placeholder + user question
replace <image> token with the 576 projected tokens
feed the full sequence to the LLM
decode response
```

L'immagine occupa 576 token del contesto dell'LLM. Con un contesto di 2048, restano 1472 token per il testo. Con un contesto di 32k, è un errore di arrotondamento.

### Fase 1: allineamento del projector

Congela il ViT. Congela l'LLM. Addestra solo l'MLP a 2 layer. Dataset: 558k coppie immagine-didascalia (LAION-CC-SBU). Loss: language modeling sulla didascalia, condizionato sui token immagine proiettati.

In una singola epoch con batch 128 si finisce in poche ore. Il projector impara a mappare lo spazio del ViT nello spazio dell'LLM. Nessuna supervisione specifica per un task.

### Fase 2: visual instruction tuning

Il projector resta scongelato (ancora addestrabile). Scongela l'LLM (di solito completamente, a volte con LoRA). Addestra su 158k turni di istruzioni visive.

Il trucco sono i dati di istruzione. Liu et al. li hanno generati così:
1. Prendi un'immagine COCO.
2. Estrai la descrizione testuale (5 didascalie umane + elenco di bounding box).
3. Inviala a GPT-4 con tre template di prompt:
   - Conversazione: "Generate a back-and-forth dialogue between a user and assistant about this image."
   - Descrizione dettagliata: "Give a rich, detailed description of the image."
   - Ragionamento complesso: "Ask a question that requires reasoning about the image, then answer it."
4. Trasforma l'output di GPT-4 in coppie (istruzione, risposta).

Niente di tutto questo tocca direttamente l'immagine: solo la descrizione testuale. GPT-4 si inventa contenuti plausibili dell'immagine. C'è un po' di rumore, ma ha funzionato: 158k turni sono bastati per sbloccare il dialogo.

### Perché la comunità l'ha copiato

- Nessuna loss specifica della fase 1 da calibrare. Loss di LM dall'inizio alla fine.
- Il projector si addestra in ore, non in giorni.
- L'LLM si può sostituire (LLaVA-Llama2, LLaVA-Mistral, LLaVA-Llama3) riaddestrando solo il projector.
- La pipeline di dati di istruzione visiva usa GPT-4 ed è economica da rigenerare per un nuovo dominio.

### LLaVA-1.5 e LLaVA-NeXT

LLaVA-1.5 (ottobre 2023) ha aggiunto:
- Dati di task accademici (VQA, OKVQA, RefCOCO) mescolati nell'instruction tuning.
- Un system prompt migliore.
- Un projector MLP a 2 layer al posto dell'unico layer lineare originale, e CLIP ViT-L/14 a 336px (576 token) al posto di 224px (256 token). Le sequenze di addestramento sono rimaste a 2048 token.
- Una variante HD a griglia descritta nel paper, che LLaVA-NeXT ha poi rilasciato come AnyRes.

LLaVA-NeXT (gennaio 2024) ha aggiunto:
- AnyRes: divide le immagini ad alta risoluzione in una griglia 2x2 o 1x3 di ritagli 336x336, più una miniatura globale a bassa risoluzione. Ogni ritaglio diventa 576 token. Una griglia 2x2 più la miniatura dà circa 2880 token visivi per immagine. Una griglia 1x3 ha meno ritagli, quindi costa meno token. I task di OCR e di grafici hanno fatto un balzo.
- Una miscela di dati di istruzione migliore con ShareGPT4V (didascalie GPT-4V di alta qualità).
- LLM di base più forti (Mistral-7B, Yi-34B).

### LLaVA-OneVision

La Lezione 12.08 tratta OneVision in profondità. In breve: stesso projector, ma addestrato con un curriculum che copre immagine singola, immagini multiple e video in un unico modello con un budget di token visivi condiviso.

### Il confronto con il Q-Former

| | Q-Former (BLIP-2) | MLP (LLaVA) |
|---|---|---|
| Token visivi per immagine | 32 | 576 (base) o circa 2880 (AnyRes, griglia 2x2) |
| Parametri addestrabili | 188M + LM | ~22M (7B) + LM |
| Loss della fase 1 | ITC+ITM+ITG | Solo LM |
| Sostituzione dell'LLM | Richiede riaddestramento | Sostituibile con un riaddestramento minimo |
| Immagini multiple | Scomodo | Naturale (concatenazione) |
| Video | Scomodo | Naturale (concatenazione per frame) |
| Budget di token | Piccolo | Grande |

L'MLP vince per semplicità e flessibilità sui token. Il Q-Former vince sul budget di token. A fine 2023 il budget di token non era più il vincolo decisivo (i contesti degli LLM erano cresciuti a 32k-128k+) e la semplicità ha prevalso.

### Il formato del prompt

```
A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions. USER: <image> Describe this image in detail. ASSISTANT: The image shows ...
```

`<image>` è un token placeholder. Prima della tokenizzazione viene sostituito con i 576 token visivi (o circa 2880 con una griglia AnyRes 2x2). Il tokenizer vede una sequenza un po' più lunga di quelle su cui è stato addestrato, ma l'LLM gestisce il nuovo input perché la fase 1 gliel'ha insegnato.

### Economia dei parametri

Ripartizione di LLaVA-1.5-7B:
- CLIP ViT-L/14 @ 336: 303M (congelato nella fase 1, spesso scongelato nella fase 2).
- Projector (2x lineare): ~22M addestrabili.
- Llama-7B: 7B.
- Totale: 7.3B parametri. Addestrabili durante la fase 2: tutti i 7B + 22M del projector.

Costo di addestramento della fase 2: ~20 ore su 8xA100. Questo è il numero chiave: un giorno, un nodo, riproducibile. Ecco perché LLaVA si è diffuso.

```figure
mm-llava-projector
```

## Usalo

`code/main.py` implementa:

1. Il projector MLP a 2 layer (dim 16 → 32 → 32 in scala ridotta) in Python puro.
2. La pipeline di costruzione del prompt: system prompt + `<image>` sostituito con N token proiettati + turno utente + placeholder per la generazione dell'assistente.
3. Un visualizzatore di come appare il blocco visivo da 576 token nel contesto dell'LLM (percentuale consumata di un contesto da 2k / 32k / 128k).

## Mettilo in produzione

Questa lezione produce `outputs/skill-llava-vibes-eval.md`. Dato un checkpoint della famiglia LLaVA, esegue una suite di vibes-eval da 10 prompt (3 di captioning, 3 di VQA, 2 di ragionamento, 2 di rifiuto) e produce una scheda di valutazione leggibile. Non è un benchmark: è uno smoke test per confermare che projector e LLM si collegano bene.

## Esercizi

1. Calcola il numero di parametri addestrabili del projector MLP a 2 layer `1024 → 4096 → 4096`. Con GELU e bias, che frazione di LLaVA-13B rappresenta?

2. Costruisci un prompt LLaVA per un caso di "rifiuto": l'immagine contiene una persona privata. Scrivi la risposta attesa dell'assistente. Perché LLaVA dovrebbe rifiutare in zero-shot e quali dati di addestramento servirebbero per rafforzare il rifiuto?

3. Leggi la sezione AnyRes del blog di LLaVA-NeXT. Calcola il numero di token visivi per un'immagine 1344x672 con AnyRes. Confrontalo con i 576 token base a 336x336.

4. Il projector della fase 1 di LLaVA è addestrato con loss di LM sulle didascalie. Cosa succede se salti la fase 1 e passi direttamente alla fase 2 (visual instruction tuning)? Cita l'ablazione di Prismatic VLMs (arXiv:2402.07865) per la risposta.

5. LLaVA-Instruct-150k usa GPT-4 con le didascalie COCO per generare istruzioni. Per un nuovo dominio (radiografie mediche, immagini satellitari), descrivi la pipeline di dati in quattro passi per generare istruzioni di dominio. Cosa potrebbe andare storto a ogni passo?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Projector | "Ponte MLP" | MLP a 2 layer con GELU che mappa la dimensione del ViT in quella dell'LLM |
| Token immagine | "Placeholder <image>" | Marcatore nel prompt sostituito da N token visivi proiettati prima dell'inferenza |
| Visual instruction tuning | "Fase 2 di LLaVA" | Addestramento su triplette (immagine, istruzione, risposta) generate da GPT-4 |
| Allineamento della fase 1 | "Preaddestramento del projector" | Congela ViT e LLM, addestra il projector con loss di LM sulle didascalie |
| AnyRes | "Tiling multi-ritaglio" | Divide un'immagine ad alta risoluzione in una griglia di tile e concatena i token visivi di ogni tile |
| LLaVA-Instruct | "Generato da GPT-4" | 158k coppie istruzione-risposta sintetizzate da didascalie COCO + GPT-4 |
| Congelamento del vision encoder | "Backbone bloccato" | I pesi di CLIP non si aggiornano nella fase 1, a volte nemmeno nella fase 2 |
| ShareGPT4V | "Didascalie migliori" | 1M di didascalie dense generate da GPT-4V, usate per un allineamento di qualità superiore |
| VQA | "Visual question answering" | Il task di rispondere a una domanda libera su un'immagine |
| Prismatic VLMs | "Paper sullo spazio di design" | Ablazione di Karamcheti 2024 che testa sistematicamente le scelte di projector e dati |

## Letture consigliate

- [Liu et al. — Visual Instruction Tuning (arXiv:2304.08485)](https://arxiv.org/abs/2304.08485) — il paper di LLaVA.
- [Liu et al. — Improved Baselines with Visual Instruction Tuning (arXiv:2310.03744)](https://arxiv.org/abs/2310.03744) — LLaVA-1.5.
- [Chen et al. — ShareGPT4V (arXiv:2311.12793)](https://arxiv.org/abs/2311.12793) — dataset di didascalie dense.
- [Karamcheti et al. — Prismatic VLMs (arXiv:2402.07865)](https://arxiv.org/abs/2402.07865) — ablazioni sullo spazio di design.
- [Li et al. — LLaVA-OneVision (arXiv:2408.03326)](https://arxiv.org/abs/2408.03326) — immagine singola, immagini multiple e video unificati.
