# Da CLIP a BLIP-2 — Il Q-Former come ponte tra modalità

> CLIP allinea immagine e testo, ma non sa generare didascalie, rispondere a domande o sostenere una conversazione. BLIP-2 (Salesforce, 2023) ha risolto il problema con un piccolo ponte addestrabile: 32 vettori di query apprendibili fanno cross-attention sulle feature di un ViT congelato e poi entrano direttamente nel flusso di input di un LLM congelato. 188M di parametri di ponte hanno collegato un ViT-g/14 a LLM congelati grandi fino a 11B, come Flan-T5-XXL. Ogni VLM basato su adapter fino al 2026 — MiniGPT-4, InstructBLIP, i cugini di LLaVA — ne è un discendente. In questa lezione leggi l'architettura del Q-Former, capisci il suo addestramento in due fasi e costruisci una versione giocattolo che passa token visivi a un decoder di testo congelato.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, cross-attention + learnable-query demo)
**Prerequisites:** Phase 12 · 02 (CLIP), Phase 7 (Transformers)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Spiegare perché un collo di bottiglia addestrabile tra un encoder visivo congelato e un LLM congelato batte il fine-tuning end-to-end per costo e stabilità.
- Implementare un blocco di cross-attention in cui un insieme fisso di query apprendibili fa attenzione a feature esterne dell'immagine.
- Percorrere il pretraining in due fasi di BLIP-2: rappresentazione (ITC + ITM + ITG) e poi generativa (loss di LM con decoder congelato).
- Confrontare il Q-Former con il più semplice proiettore MLP di LLaVA e sostenere quando vince l'uno o l'altro.

## Il problema

Hai un ViT congelato che produce 256 token di patch di dimensione 1408 per immagine. Hai un LLM da 7B congelato che si aspetta embedding di token di dimensione 4096. Il ponte più ovvio, un layer lineare da 1408 a 4096, funziona. Ma passare tutti i 256 token di patch nel contesto dell'LLM costa 256 token in più per immagine. Su un batch di 32 immagini sono 8192 token consumati solo dalla modalità visiva.

La domanda di BLIP-2: puoi comprimere la rappresentazione da 256 token dell'immagine in molti meno token (diciamo 32), conservando abbastanza informazione perché l'LLM descriva, risponda a domande e ragioni sull'immagine? E puoi addestrare questo ponte senza toccare i backbone congelati, tenendo il costo di addestramento ai soli parametri del ponte?

La risposta è il Q-Former: 32 vettori di "query" apprendibili che fanno cross-attention sui token di patch del ViT e producono un riassunto visivo di 32 token che l'LLM consuma. In tutto sono 188M di parametri. Il ponte viene addestrato con obiettivi contrastivo, di matching e generativo prima ancora di toccare l'LLM.

## Il concetto

### Query apprendibili

Il trucco centrale del Q-Former: invece di lasciare che siano i token di testo dell'LLM a fare attenzione alle patch dell'immagine, introduci un nuovo insieme di 32 vettori di query apprendibili `Q` e lasci che siano *loro* a fare attenzione alle patch. Le query sono parametri del modello: si apprendono durante l'addestramento e le stesse 32 query vengono usate per ogni immagine.

Dopo la cross-attention, ogni query contiene un riassunto compresso dell'immagine: "descrivi l'oggetto principale", "descrivi lo sfondo", "conta gli oggetti" e così via. Le query non si specializzano alla lettera su etichette semantiche: imparano la codifica che fa scendere le loss a valle.

### Architettura

Il Q-Former è un piccolo transformer (12 layer, ~100M di parametri) con due percorsi:

1. Percorso delle query: i 32 vettori di query passano per la self-attention (tra loro), poi per la cross-attention sui token di patch del ViT congelato, poi per la FFN.
2. Percorso del testo: un encoder di testo simile a BERT condivide i pesi di self-attention e FFN con il percorso delle query. Per il percorso del testo la cross-attention è disattivata.

In addestramento girano entrambi i percorsi. Query e testo interagiscono tramite la self-attention condivisa, quindi le query possono condizionarsi sul testo nei compiti che lo richiedono (ITM, ITG). In inferenza, per il passaggio al VLM, passano solo le query e si ottengono 32 token visivi.

### Addestramento in due fasi

BLIP-2 fa il pretraining in due fasi:

Fase 1: apprendimento della rappresentazione (senza LLM). Tre loss:
- ITC (image-text contrastive): contrastiva in stile CLIP tra i token di query aggregati e il token CLS del testo.
- ITM (image-text matching): classificatore binario che decide se la coppia immagine-testo corrisponde. Usa hard negative mining.
- ITG (image-grounded text generation): testa di LM causale sul testo, condizionata sulle query. Costringe le query a codificare contenuto da cui si può generare testo.

Si addestra solo il Q-Former. Il ViT è congelato. Nessun LLM coinvolto.

Fase 2: apprendimento generativo. Colleghi un LLM congelato (OPT-2.7B, Flan-T5-XL e così via). Proietti i 32 output delle query nella dimensione di embedding dell'LLM con un piccolo layer lineare. Li anteponi al prompt di testo. Addestri solo la proiezione lineare e il Q-Former con la loss di LM sulla sequenza concatenata prompt + immagine + didascalia.

Dopo la fase 2, Q-Former + proiezione sono l'adapter visivo completo. In inferenza: immagine → ViT → Q-Former → proiezione lineare → anteposta al testo → l'LLM congelato produce l'output.

### Economia dei parametri

BLIP-2 con ViT-g/14 (1.1B, congelato) + OPT-6.7B (6.7B, congelato) + Q-Former (188M, addestrato) = 8B in totale, 188M addestrati. Il solo Q-Former è circa il 2.4% dei parametri dell'intero stack. Il costo di addestramento lo riflette: giorni su una manciata di A100 contro settimane per l'addestramento end-to-end.

Qualità: BLIP-2 eguaglia o supera Flamingo-80B nella VQA zero-shot, pur essendo 50 volte più piccolo. Il ponte funziona.

### InstructBLIP e il Q-Former consapevole dell'istruzione

InstructBLIP (2023) estende il Q-Former con un input in più: il testo dell'istruzione stessa. Al momento della cross-attention, le query hanno accesso sia alle patch dell'immagine sia all'istruzione. Possono quindi specializzarsi per istruzione ("conta le auto", "descrivi l'atmosfera") invece di apprendere un unico riassunto fisso. Si ottengono miglioramenti sui benchmark di compiti non visti in addestramento.

### MiniGPT-4 e l'approccio con il solo proiettore

MiniGPT-4 ha tenuto il Q-Former, ma ha addestrato solo la proiezione lineare in uscita, congelando tutto il resto. È economico, ma si paga in qualità: le query erano quelle di BLIP-2, non le tue. Va bene per iterare in fretta, non è l'architettura migliore.

### Perché LLaVA ha scelto la semplicità

LLaVA (2023, Lezione 12.05) ha sostituito il Q-Former con un semplice MLP a 2 layer che proietta ogni token di patch del ViT nello spazio dell'LLM: 576 token per immagine per una griglia 24x24, tutti passati all'LLM. La compressione è peggiore, ma l'LLM può fare attenzione alle patch grezze. All'epoca la scelta fu controversa. Verso fine 2023 era diventata dominante, perché i dati di visual instruction (LLaVA-Instruct-150k) dimostrarono che l'MLP si poteva addestrare a conservare abbastanza segnale. Il compromesso: il contesto di LLaVA si riempie più in fretta, ma scala in modo naturale a più immagini e al video.

Nel 2026 il campo si è diviso: il Q-Former sopravvive dove conta il budget di token (video lunghi, molte immagini); il proiettore MLP domina dove la priorità è la qualità grezza per token.

### Cross-attention con gate: Flamingo, l'antenato

Flamingo (Lezione 12.04) ha preceduto BLIP-2 e usava la stessa idea di cross-attention, ma a ogni layer dell'LLM congelato, non come singolo ponte. BLIP-2 ha mostrato che si può comprimere al solo layer di input e funzionare comunque. Gemini e Idefics combinano entrambi gli approcci: token di input interleaved più cross-attention con gate opzionale per il few-shot in contesto.

### I discendenti nel 2026

- Q-Former: BLIP-2, InstructBLIP, MiniGPT-4 e la maggior parte dei modelli video-linguaggio, per ragioni di budget di token.
- Perceiver resampler: la variante di Flamingo (Lezione 12.04); famiglia Idefics, Eagle, OmniMAE.
- Proiettore MLP: LLaVA, LLaVA-NeXT, LLaVA-OneVision, Cambrian-1.
- Attention pool: VILA, PaliGemma.

Tutti e quattro sono validi. La domanda decisiva è se sei vincolato dal budget di token o dalla qualità per token.

```figure
modality-projection
```

## Usalo

`code/main.py` costruisce una cross-attention in stile Q-Former con la sola stdlib:

1. Simula 256 token di patch dell'immagine (dim 128).
2. Istanzia 32 query apprendibili (dim 128).
3. Esegue la cross-attention scaled dot-product (Q dalle query, K/V dalle patch).
4. Proietta nella dimensione dell'LLM (512) con un layer lineare.
5. Produce i 32 token visivi pronti per l'LLM.

Tutta la matematica è in Python puro (cicli annidati sui vettori). È un giocattolo, ma con le forme corrette. La matrice dei pesi di attenzione viene stampata, così vedi da quali patch ha attinto ogni query.

## Mettilo in produzione

Da questa lezione esce `outputs/skill-modality-bridge-picker.md`. Data la configurazione di un VLM (numero di token dell'encoder visivo, budget di contesto dell'LLM, vincoli di deploy, obiettivo di qualità), raccomanda Q-Former, MLP o Perceiver resampler con una breve motivazione e una stima del numero di parametri di ciascun ponte.

## Esercizi

1. Implementa il blocco di cross-attention in PyTorch. Verifica che con 32 query e 256 chiavi/valori la matrice dei pesi di attenzione sia 32 x 256 e che ogni riga sommi a 1 dopo la softmax.

2. Nella fase 1 di BLIP-2 il Q-Former esegue tre loss insieme: ITC, ITM, ITG. Scrivi in pseudocodice la firma del forward di ciascuna. Quale richiede che il percorso dell'encoder di testo sia attivo?

3. Confronta il numero di parametri: Q-Former (12 layer, 768 hidden) contro un proiettore MLP a 2 layer (1408 → 4096, due layer). A quale scala di LLM il costo del Q-Former da 188M si ripaga in efficienza di addestramento?

4. Leggi la Sezione 3.2 del paper di BLIP-2 (arXiv:2301.12597) su come viene inizializzato il Q-Former. Spiega perché inizializzarlo da BERT-base (non a caso) accelera la convergenza.

5. Per un video di 10 minuti a 1 FPS campionato a 60 frame, calcola il costo in token per frame con (Q-Former → 32 token/frame) contro (proiettore MLP → 576 token/frame). Quanti frame può contenere ciascun ponte in una finestra di contesto di 128k token prima che il testo del prompt resti senza spazio?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| Q-Former | "Querying transformer" | Piccolo transformer con 32 vettori di query apprendibili che fanno cross-attention sulle feature del ViT congelato |
| Query apprendibili | "Soft prompt per la visione" | Un insieme fisso di parametri che fa da lato query della cross-attention; appreso per modello, condiviso da tutti gli input |
| Cross-attention | "Q da qui, K/V da lì" | Attenzione in cui query, chiave e valore vengono da fonti diverse; è il modo in cui le query attingono dalle patch del ViT |
| ITC | "Image-text contrastive" | Loss in stile CLIP applicata alle query aggregate del Q-Former contro il CLS del testo |
| ITM | "Image-text matching" | Classificatore binario su coppie ottenute con hard negative mining; costringe le query a distinguere disallineamenti fini |
| ITG | "Image-grounded text generation" | Loss di LM causale in cui il testo è generato condizionato sulle query; costringe le query a codificare contenuto da cui si può decodificare testo |
| Pretraining in due fasi | "Prima rappresentazione, poi generativo" | La fase 1 addestra il solo Q-Former (ITC/ITM/ITG); la fase 2 collega l'LLM congelato e addestra solo la proiezione + il Q-Former |
| Backbone congelato | "Non fare fine-tuning" | I pesi dell'encoder visivo e dell'LLM sono fissi; si addestra solo il ponte |
| Testa di proiezione | "Lineare verso la dim dell'LLM" | Layer lineare finale che mappa l'output del Q-Former nella dimensione di embedding dell'LLM |
| Perceiver resampler | "La versione di Flamingo" | Cross-attention con query apprendibili simile; Flamingo la esegue una volta per immagine per ottenere latenti fissi, poi li legge con cross-attention con gate a ogni layer dell'LLM |

## Letture consigliate

- [Li et al. — BLIP-2 (arXiv:2301.12597)](https://arxiv.org/abs/2301.12597) — il paper principale.
- [Li et al. — BLIP (arXiv:2201.12086)](https://arxiv.org/abs/2201.12086) — il predecessore con il trio ITC/ITM/ITG.
- [Li et al. — ALBEF (arXiv:2107.07651)](https://arxiv.org/abs/2107.07651) — "align before fuse", l'antenato concettuale dell'addestramento di fase 1.
- [Dai et al. — InstructBLIP (arXiv:2305.06500)](https://arxiv.org/abs/2305.06500) — Q-Former consapevole dell'istruzione.
- [Zhu et al. — MiniGPT-4 (arXiv:2304.10592)](https://arxiv.org/abs/2304.10592) — approccio con il solo proiettore.
- [Jaegle et al. — Perceiver IO (arXiv:2107.14795)](https://arxiv.org/abs/2107.14795) — architettura generale per la cross-attention con query apprendibili.
