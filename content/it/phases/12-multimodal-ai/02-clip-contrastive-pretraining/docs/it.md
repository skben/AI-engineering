# CLIP e il pretraining contrastivo visione-linguaggio

> CLIP di OpenAI (2021) ha dimostrato un'unica idea abbastanza grande da alimentare i cinque anni successivi: allineare un encoder di immagini e un encoder di testo nello stesso spazio vettoriale usando solo coppie rumorose di immagini e didascalie prese dal web e una loss contrastiva. Zero etichette supervisionate. 400M di coppie. Lo spazio di embedding risultante fa classificazione zero-shot, retrieval immagine-testo, e si inserisce come vision tower in ogni VLM del 2026. SigLIP 2 (2025) ha sostituito la softmax con la sigmoide e ha superato CLIP in scala a un costo inferiore. Questa lezione percorre la matematica dalla InfoNCE alla loss sigmoide a coppie e costruisce il passo di addestramento in Python con la sola libreria standard.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, InfoNCE + sigmoid loss implementations)
**Prerequisites:** Phase 12 · 01 (ViT patches), Phase 7 (Transformers)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Derivare la loss InfoNCE dalla mutua informazione e implementarne una versione vettorizzata numericamente stabile.
- Spiegare perché la loss sigmoide a coppie (SigLIP) scala a batch da 32768+ senza l'overhead di all-gather richiesto dalla softmax.
- Eseguire la classificazione zero-shot su ImageNet costruendo template di testo (`a photo of a {class}`) e prendendo l'argmax della similarità coseno.
- Nominare le quattro leve che il pretraining CLIP / SigLIP ti mette a disposizione: dimensione del batch, temperatura, template del prompt, qualità dei dati.

## Il problema

La visione precedente a CLIP era supervisionata. Raccogli dataset etichettati (ImageNet: 1,2M di immagini, 1000 classi), addestri una CNN, la rilasci. Le etichette costano, tendono verso ciò su cui gli etichettatori concordano e non si trasferiscono a nuovi compiti senza fine-tuning.

Il web di immagini con didascalia offre gratis più di un miliardo di coppie etichettate in modo approssimativo. Una foto di un golden retriever con testo alternativo "my dog Max in the park" porta con sé un segnale di supervisione: il testo descrive l'immagine. La domanda: si può trasformare tutto questo in un addestramento utile?

La risposta di CLIP: trattare le coppie immagine-didascalia come un compito di abbinamento. Dato un batch di N immagini e N didascalie, impara ad abbinare ogni immagine alla propria didascalia contro N-1 distrattori. La supervisione è "queste due cose stanno insieme; queste N-1 no". Nessuna etichetta di classe. Nessuna annotazione umana. Solo una loss contrastiva.

Lo spazio di embedding risultante fa più di ciò per cui CLIP è stato addestrato. Lo zero-shot su ImageNet funziona perché "a photo of a cat" viene mappato vicino a immagini di gatti che non sono mai state etichettate esplicitamente come gatti. È la scommessa che ha dato origine a ogni VLM del 2026.

## Il concetto

### Il dual encoder

CLIP ha due torri:

- Encoder di immagini `f`: ViT o ResNet, produce un vettore a D dimensioni per immagine.
- Encoder di testo `g`: piccolo transformer, produce un vettore a D dimensioni per didascalia.

Entrambe le torri normalizzano i propri output a lunghezza unitaria. La similarità è `cos(f(x), g(y)) = f(x)^T g(y)` poiché entrambi sono a norma unitaria.

Per un batch di $N$ coppie (immagine, didascalia), costruisci la matrice di similarità `S` di forma `(N, N)`:

```math
S[i, j] = \cos(f(x_i), g(y_j)) / \tau
```

dove `tau` è una temperatura appresa (CLIP la inizializza a 0.07; appresa nello spazio logaritmico).

### Loss InfoNCE

CLIP usa una cross-entropy simmetrica su righe e colonne:

```
loss_i2t = CE(S, labels=identity)     # each image's positive is its own caption
loss_t2i = CE(S^T, labels=identity)   # each caption's positive is its own image
loss = (loss_i2t + loss_t2i) / 2
```

Questa è InfoNCE. La softmax nella CE obbliga ogni immagine ad abbinarsi alla propria didascalia più di quanto si abbini a qualsiasi altra didascalia del batch. I "negativi" sono tutti gli altri elementi del batch. Batch più grandi = più negativi = segnale più forte. CLIP è stato addestrato con batch da 32k; la scala conta.

### Temperatura

`tau` controlla la nitidezza della softmax. $\tau$ bassa → distribuzione netta, effetto di hard negative mining. $\tau$ alta → morbida, tutti i campioni contribuiscono. CLIP apprende $\log(1/\tau)$, con clipping per evitare il collasso. SigLIP 2 fissa $\tau$ iniziale e usa invece un bias appreso.

### Perché la sigmoide scala meglio (SigLIP)

La softmax richiede che l'intera matrice di similarità sia sincronizzata. Nell'addestramento distribuito devi fare l'all-gather di ogni embedding su ogni replica, e solo dopo la softmax. La comunicazione è quadratica nel numero di worker.

SigLIP sostituisce la softmax con una sigmoide elemento per elemento: per ogni coppia `(i, j)`, la loss è una classificazione binaria di "questa è la coppia corrispondente?". Le etichette della classe positiva sono la diagonale, tutto il resto è negativo. La loss è:

```math
L = -\frac{1}{N} \sum_{(i, j)} \Big[ y_{ij} \log \mathop{\mathrm{sigmoid}}(S[i,j]) + (1-y_{ij}) \log \mathop{\mathrm{sigmoid}}(-S[i,j]) \Big]
```

`y_ij = 1` se `i == j`, altrimenti 0. La loss di ogni coppia è indipendente. Nessun all-gather necessario. Ogni GPU calcola il proprio blocco locale e somma. SigLIP 2 scala a batch da 32k-512k a basso costo, dove CLIP richiederebbe una comunicazione proporzionalmente maggiore.

### Classificazione zero-shot

Dati N nomi di classe, per ogni classe costruisci un template di testo:

```
"a photo of a {class}"
```

Fai l'embedding di ogni template con l'encoder di testo. Fai l'embedding della tua immagine con l'encoder di immagini. L'argmax della similarità coseno = classe predetta. Nessun addestramento sulle classi target.

I template di prompt contano. Il paper originale di CLIP usava 80 template per classe (semplice, artistico, fotografia, dipinto, ecc.) e ne mediava gli embedding. +3 punti su ImageNet. Oggi di solito si scelgono uno o due template.

### Linear probe e fine-tuning

Lo zero-shot è una baseline. Un linear probe (addestrare un solo livello lineare sopra le feature CLIP congelate per le tue classi target) batte lo zero-shot sui compiti in-domain. Il fine-tuning completo batte il linear probe in-domain ma può danneggiare il trasferimento zero-shot. Tre regimi con tre compromessi.

### SigLIP 2: NaFlex e feature dense

SigLIP 2 (2025) aggiunge:
- NaFlex: un singolo modello gestisce rapporti d'aspetto e risoluzioni variabili.
- Feature dense migliori per segmentazione e stima della profondità, pensate per l'uso come backbone congelato nei VLM.
- Multilingue: addestrato su più di 100 lingue, mentre CLIP era solo inglese.
- Scala da 1B parametri, dove CLIP si fermava a 400M.

Nei VLM open del 2026, SigLIP 2 SO400m/14 è il vision tower di default. CLIP resta il default per il retrieval puro immagine-testo, dove la specifica distribuzione di addestramento LAION-2B coincide con il pattern delle tue query.

### ALIGN, BASIC, OpenCLIP, EVA-CLIP

ALIGN (Google, 2021): stessa idea di CLIP, scala di 1,8B coppie, 90% rumorose. Ha dimostrato che i dati rumorosi scalano. OpenCLIP (LAION): riproduzione aperta di CLIP su LAION-400M / 2B, più scale, il checkpoint open di riferimento. EVA-CLIP: parte da un'inizializzazione con masked image modeling; backbone solido per i VLM. BASIC: ibrido CLIP+ALIGN di Google. Tutti della stessa famiglia, con dati e messa a punto diversi.

### Il tetto dello zero-shot

I modelli di classe CLIP arrivano a circa il 76% di zero-shot su ImageNet (CLIP-G, OpenCLIP-G). Per andare oltre servono dati molto più grandi (SigLIP 2 supera l'80%) o cambiamenti di architettura (head supervisionate, più parametri). Il benchmark si sta saturando; il vero valore è lo spazio di embedding che i VLM a valle consumano.

```figure
multimodal-fusion
```

## Usalo

`code/main.py` implementa:

1. Un dual encoder giocattolo (feature di immagine basate su hash, feature di testo sui caratteri) così puoi vedere la forma di InfoNCE senza numpy.
2. La loss InfoNCE in Python puro (stabilità numerica tramite log-sum-exp).
3. La loss sigmoide a coppie per confronto.
4. Una routine di classificazione zero-shot: calcola la similarità coseno rispetto a un insieme di prompt di testo, argmax per la predizione.

Eseguilo e osserva la curva della loss. I valori assoluti sono da giocattolo; la forma corrisponde a quella che emette un vero trainer CLIP.

## Mettilo in produzione

Questa lezione produce `outputs/skill-clip-zero-shot.md`. Dato un insieme di immagini (tramite percorso) e un elenco di classi target, costruisce i prompt di testo con il template CLIP, fa l'embedding di entrambi i lati con un checkpoint dichiarato (ad es. `openai/clip-vit-large-patch14`) e restituisce le predizioni top-1 / top-5 con i punteggi di similarità. La skill si rifiuta di fare affermazioni su classi che non sono nell'elenco dei prompt.

## Esercizi

1. Implementa a mano InfoNCE per un batch di 4 coppie. Costruisci la matrice di similarità 4x4, applica la softmax, estrai la diagonale, calcola la cross-entropy. Verifica la tua implementazione Python con questo calcolo manuale.

2. SigLIP usa un parametro di bias `b` oltre alla temperatura: `S'[i,j] = S[i,j]/tau + b`. Che ruolo ha `b` quando il batch ha un forte sbilanciamento di classi (molti più negativi che positivi per riga)? Leggi la Sezione 3 di SigLIP (arXiv:2303.15343).

3. Costruisci un classificatore zero-shot per gatti contro cani. Prova due template di prompt: `a photo of a {class}` e `a picture of a {class}`. Misura l'accuratezza su 100 immagini di test. L'ensemble dei template batte il singolo?

4. Calcola il costo di comunicazione di InfoNCE con softmax rispetto alla loss sigmoide a coppie per una run con 512 GPU a batch 32k. Quale scala come $O(N)$ e quale come $O(N^2)$? Cita la Sezione 4 di SigLIP.

5. Leggi il paper sulle scaling law di OpenCLIP (arXiv:2212.07143, Cherti et al.). Riproduci la loro conclusione sullo scaling dei dati a partire dalle figure: a dimensione del modello fissa, qual è la relazione log-lineare tra l'accuratezza zero-shot su ImageNet e la quantità di dati di addestramento?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| InfoNCE | "Loss contrastiva" | Cross-entropy sulla matrice di similarità di un batch; il positivo di ogni elemento è il suo partner accoppiato, i negativi sono tutti gli altri |
| Loss sigmoide | "Loss di SigLIP" | Cross-entropy binaria per coppia; niente softmax, niente all-gather, scala a basso costo nell'addestramento distribuito |
| Temperatura | "tau" | Scalare che scala i logit prima di softmax/sigmoide; controlla la nitidezza della distribuzione |
| Zero-shot | "Classificazione senza fine-tuning" | Usare prompt di testo per costruire gli embedding delle classi e classificare per similarità coseno; nessun addestramento sulle classi target |
| Template di prompt | "a photo of a ..." | Impalcatura di testo attorno al nome di una classe; influisce sull'accuratezza zero-shot di 1-5 punti |
| Dual encoder | "Two-tower" | Un encoder di immagini + un encoder di testo, con output in uno spazio condiviso a D dimensioni |
| Hard negative | "Distrattore difficile" | Un negativo abbastanza simile al positivo da costringere il modello a faticare per separarli |
| Linear probe | "Congelato + un livello" | Addestrare solo un classificatore lineare sopra feature congelate; misura la qualità delle feature |
| NaFlex | "Risoluzione flessibile nativa" | Capacità di SigLIP 2 di ingerire immagini con qualsiasi rapporto d'aspetto e risoluzione senza ridimensionarle |
| Temperature scaling | "tau parametrizzata in log" | CLIP parametrizza `log(1/tau)` perché i gradienti si comportino bene; con clipping per evitare il collasso verso tau quasi nulla |

## Letture consigliate

- [Radford et al. — Learning Transferable Visual Models From Natural Language Supervision (arXiv:2103.00020)](https://arxiv.org/abs/2103.00020) — il paper di CLIP.
- [Zhai et al. — Sigmoid Loss for Language Image Pre-Training (arXiv:2303.15343)](https://arxiv.org/abs/2303.15343) — SigLIP.
- [Tschannen et al. — SigLIP 2 (arXiv:2502.14786)](https://arxiv.org/abs/2502.14786) — multilingue + NaFlex.
- [Jia et al. — ALIGN (arXiv:2102.05918)](https://arxiv.org/abs/2102.05918) — scala con dati web rumorosi.
- [Cherti et al. — Reproducible scaling laws for contrastive language-image learning (arXiv:2212.07143)](https://arxiv.org/abs/2212.07143) — scaling law di OpenCLIP.
