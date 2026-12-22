# Chameleon e i modelli multimodali early-fusion a soli token

> Ogni VLM visto finora tiene separati immagini e testo. I token visivi vengono da un encoder visivo, passano in un proiettore, poi incontrano il testo dentro l'LLM. I vocabolari di visione e testo non si sovrappongono mai. Chameleon (Meta, maggio 2024) si è chiesto: e se lo facessero? Si addestra un VQ-VAE che trasforma un'immagine in una sequenza di token discreti presi da un vocabolario condiviso. Ogni documento multimodale diventa una sola sequenza, con token di testo e token di immagine intercalati e un'unica loss autoregressiva. Effetto collaterale: il modello può generare output a modalità mista, alternando token di testo e di immagine in una sola chiamata di inferenza. Questa lezione legge la tesi dell'early fusion e costruisce da cima a fondo una versione giocattolo.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, VQ-VAE tokenizer + interleaved decoder)
**Prerequisites:** Phase 12 · 05, Phase 8 (Generative AI)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Spiegare perché un vocabolario condiviso + una singola loss cambia ciò che il modello può fare.
- Descrivere come un VQ-VAE tokenizza un'immagine in una sequenza discreta compatibile con l'obiettivo di next-token di un transformer.
- Nominare i trucchi di stabilità dell'addestramento di Chameleon: QK-Norm, posizionamento del dropout, ordinamento dei LayerNorm.
- Confrontare Chameleon con l'approccio Q-Former di BLIP-2 e descrivere quando ciascuno è la scelta giusta.

## Il problema

I VLM basati su adapter (LLaVA, BLIP-2, Qwen-VL) trattano testo e immagine come due cose diverse. Un token di testo passa da `embed(text_token)`; un'immagine passa da `visual_encoder(image) → projector → ... pseudo_tokens`. Il modello ha due percorsi di input che si fondono a metà strada.

Tre conseguenze:

1. L'LLM può solo consumare immagini, non emetterle. L'output è solo testo.
2. I documenti a modalità mista (paragrafi e immagini alternati, come in un articolo) sono scomodi: o analizzi l'input multimodale fuori dal modello o concateni le generazioni.
3. Disallineamento distribuzionale. I token visivi e i token di testo vivono in regioni diverse dello spazio nascosto, creando sottili problemi di allineamento.

Chameleon rifiuta la premessa: le immagini sono solo sequenze di token discreti da un vocabolario condiviso. Addestra il modello su documenti interleaved, una loss, un decoder autoregressivo, e ottieni gratis la generazione a modalità mista.

## Il concetto

### VQ-VAE come tokenizer di immagini

Il tokenizer è un autoencoder variazionale a quantizzazione vettoriale. L'architettura:

- Encoder: CNN + ViT che mappa l'immagine in una mappa di feature spaziale, diciamo 32x32 feature di dimensione 256.
- Codebook: un vocabolario appreso di K vettori (Chameleon usa 8192), anch'essi di dimensione 256.
- Quantizzazione: per ogni feature spaziale, si cerca la voce del codebook più vicina per distanza L2. La feature continua viene sostituita con l'indice intero.
- Decoder: CNN che riporta le feature quantizzate ai pixel.

Addestramento: loss di ricostruzione VAE + commitment loss + codebook loss. Gli indici del codebook formano un alfabeto discreto per le immagini.

Per Chameleon: un'immagine diventa 32*32 = 1024 token presi da un vocabolario di 8192. Si mettono quegli ID di immagine nello stesso spazio di ID dei token BPE del testo. L'unico tokenizer di Chameleon ha 65.536 voci, e quel conteggio include già gli 8192 codici di immagine e i token speciali come i separatori di immagine. Il transformer vede una sola sequenza, una sola loss.

### Il vocabolario condiviso

Il vocabolario di Chameleon combina token di testo, token di immagine e separatori di modalità. Ogni token ha un solo ID. Il layer di embedding in input mappa ogni ID in un vettore nascosto di dimensione D. La proiezione in output riporta il nascosto ai logit del vocabolario. Softmax sceglie il token successivo, di qualunque modalità.

I separatori contano: i tag `<image>` e `</image>` racchiudono la sequenza di token di immagine. In generazione, se il modello emette `<image>`, il software a valle sa che i successivi 1024 token sono indici VQ da inviare al decoder per il rendering dei pixel.

### Generazione a modalità mista

L'inferenza è la predizione del token successivo nel vocabolario condiviso. Prompt di esempio: "Draw a cat and describe it." Chameleon emette:

```
<image> 4821 1029 2891 ... (1024 image tokens) </image>
The cat is orange, sitting on a windowsill...
```

Il modello sceglie l'ordine in autonomia: può produrre prima l'immagine e poi il testo, prima il testo e poi l'immagine, oppure intercalare. Stesso decoder, stessa loss.

Confrontalo con i VLM a adapter, dove la generazione è solo testo. Chameleon riapre la questione delle modalità di output del modello.

### Stabilità dell'addestramento: QK-Norm, dropout, ordinamento dei LayerNorm

L'addestramento early-fusion è instabile su larga scala. Il paper di Chameleon documenta tre trucchi:

- QK-Norm. Si applica LayerNorm alle proiezioni di query e key dentro l'attenzione, prima del prodotto scalare. Previene l'esplosione della magnitudine dei logit in profondità. Usato da diversi grandi modelli successivi al 2024.
- Posizionamento del dropout. Dropout dopo ogni somma residua, non solo dopo attenzione e MLP. Serve più regolarizzazione quando i gradienti dei token di immagine possono dominare.
- Ordinamento dei LayerNorm. Pre-LN sul ramo residuo (standard), più un LN extra sulla skip connection dell'ultimo blocco. Stabilizza il flusso del gradiente dell'ultimo layer.

Senza questi trucchi, l'addestramento di Chameleon da 34B parametri divergeva a più checkpoint. Con essi, converge. La ricetta di addestramento è un contributo importante quanto l'architettura.

### Il tetto di ricostruzione del tokenizer

Il VQ-VAE è con perdita. Con 8192 voci di codebook e 1024 token per un'immagine 512x512, il PSNR di ricostruzione si ferma intorno a 26-28 dB. Basta per una generazione di immagini riconoscibile, ma è visibilmente peggio della diffusione nello spazio continuo (Stable Diffusion 3 raggiunge 32+ dB).

Il tokenizer è il collo di bottiglia. Tokenizer migliori (MAGVIT-v2, IBQ, SBER-MoVQGAN) alzano il tetto. Emu3 (Lezione 12.12) ottiene una generazione di qualità SDXL grazie a un tokenizer migliore e basta.

### Chameleon contro BLIP-2 / LLaVA

Chameleon (early fusion, vocabolario condiviso):
- Una loss, un decoder.
- Genera output a modalità mista.
- Il tokenizer è il tetto di qualità.
- Costoso: il decoder VQ-VAE per ogni immagine generata sul percorso di inferenza.

BLIP-2 / LLaVA (late fusion, torri separate):
- Visione in ingresso, solo testo in uscita.
- Riusa un LLM pre-addestrato.
- Nessun collo di bottiglia del tokenizer per la comprensione.
- Economico: un singolo forward pass.

Scegli in base al compito. Se ti serve la generazione di immagini, la famiglia Chameleon. Se ti serve solo la comprensione, un VLM a adapter è più semplice e riusa più calcolo pre-addestrato.

### Fuyu e AnyGPT

Fuyu (Adept, 2023) è un approccio affine: salta del tutto l'encoder visivo separato, passa le patch grezze dell'immagine nella proiezione di input dell'LLM come se fossero token, senza tokenizer. Più semplice di Chameleon, perde la generazione dell'output a vocabolario condiviso.

AnyGPT (Zhan et al., 2024) estende Chameleon a quattro modalità: testo, immagine, parlato, musica. Stesso trucco VQ-VAE per ciascuna, transformer condiviso. Generazione any-to-any. Approfondita meglio nella Lezione 12.16.

```figure
vq-codebook
```

## Usalo

`code/main.py` costruisce un modello early-fusion giocattolo end-to-end:

- Un piccolo quantizzatore in stile VQ-VAE che mappa patch 8x8 a indici di codebook (K=16).
- Un vocabolario condiviso di (id di testo 0..31) + (id di immagine 32..47) + (separatori 48, 49).
- Un decoder autoregressivo giocattolo (tabella di bigrammi) addestrato su didascalie sintetiche + sequenze di token di immagine.
- Un ciclo di campionamento che emette token alternati di testo + immagine dato un prompt.

Il codice tiene volutamente il transformer minuscolo (bigrammi) così puoi seguire il flusso del segnale da un capo all'altro.

## Mettilo in produzione

Questa lezione produce `outputs/skill-tokenizer-vs-adapter-picker.md`. Data una specifica di prodotto (solo comprensione contro comprensione + generazione, qualità d'immagine richiesta, budget di costo), sceglie tra la famiglia Chameleon (early fusion) e la famiglia LLaVA (late fusion) e giustifica con regole pratiche quantitative.

## Esercizi

1. Chameleon usa un codebook di K=8192 voci e 1024 token per un'immagine 512x512. Stima il rapporto di compressione rispetto a un'immagine RGB a 24 bit. È con perdita? Quanta?

2. Un'immagine 4K (3840x2160) alla stessa densità VQ-VAE produce quanti token di immagine? Un modello in stile Chameleon può generare un'immagine 4K in una sola chiamata di inferenza? Che cosa si rompe per primo: contesto, qualità del tokenizer o KV cache?

3. Implementa QK-Norm in Python puro. Dati una query e una key a 64 dimensioni, mostra il prodotto scalare prima e dopo LayerNorm. Perché il controllo della magnitudine è importante in profondità?

4. Leggi Chameleon Sezione 2.3 sulla stabilità dell'addestramento. Descrivi l'esatta modalità di fallimento osservata dal paper a 34B senza QK-Norm. Quale era la firma della "norm explosion"?

5. Estendi il decoder giocattolo per emettere una risposta a modalità mista dato un prompt solo testo. Misura quanto spesso il modello sceglie prima l'immagine o prima il testo, con una distribuzione dei dati di addestramento del 60% prima il testo / 40% prima l'immagine.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Early fusion | "Token unificati" | Immagini convertite in token discreti che condividono il vocabolario del transformer fin dallo step uno |
| VQ-VAE | "Tokenizer di immagini" | CNN + ViT + codebook che mappa le immagini in indici interi che il transformer può predire |
| Vocabolario condiviso | "Un solo dizionario" | Un unico spazio di ID di token che copre testo + immagine + separatori di modalità |
| QK-Norm | "Stabilizzatore dell'attenzione" | LayerNorm applicato a query e key prima del loro prodotto scalare, previene l'esplosione delle norme |
| Generazione a modalità mista | "Output testo + immagine" | Inferenza che produce in autonomia token di testo e di immagine intercalati in un solo passaggio |
| Dimensione del codebook | "K voci" | Numero di vettori discreti su cui il VQ-VAE può quantizzare; bilancia compressione e fedeltà |
| Tetto del tokenizer | "Limite di ricostruzione" | Miglior PSNR ottenibile decodificando i token VQ; limita la qualità d'immagine del modello |

## Letture consigliate

- [Chameleon Team — Chameleon: Mixed-Modal Early-Fusion Foundation Models (arXiv:2405.09818)](https://arxiv.org/abs/2405.09818)
- [Aghajanyan et al. — CM3 (arXiv:2201.07520)](https://arxiv.org/abs/2201.07520)
- [Yu et al. — CM3Leon (arXiv:2309.02591)](https://arxiv.org/abs/2309.02591)
- [Zhan et al. — AnyGPT (arXiv:2402.12226)](https://arxiv.org/abs/2402.12226)
- [Adept — Fuyu-8B blog (adept.ai)](https://www.adept.ai/blog/fuyu-8b)
