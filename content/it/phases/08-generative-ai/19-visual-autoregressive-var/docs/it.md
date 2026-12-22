# Visual Autoregressive Modeling (VAR): predizione della scala successiva

> I modelli di diffusione campionano in modo iterativo nel tempo (passi di denoising). VAR campiona in modo iterativo nella scala: predice un token 1x1, poi 2x2, poi 4x4, fino alla risoluzione finale, e ogni scala è condizionata dalla precedente. Il paper del 2024 ha mostrato che VAR segue leggi di scala in stile GPT per la generazione di immagini e batte DiT a parità di budget di calcolo. Questa lezione costruisce il meccanismo centrale.

**Type:** Build
**Languages:** Python (with PyTorch)
**Prerequisites:** Phase 7 Lesson 03 (Multi-Head Attention), Phase 8 Lesson 06 (DDPM)
**Time:** ~90 minutes

## Il problema

La generazione autoregressiva ha dominato la modellazione del linguaggio perché scala in modo prevedibile: più calcolo, più parametri, perplexity più bassa, output migliori. La generazione di immagini ha avuto due principali tentativi AR prima del 2024: PixelRNN/PixelCNN (pixel per pixel) e DALL-E 1 / Parti / MuseGAN (token per token su codici VQ-VAE).

Entrambi soffrivano di un problema di ordine di generazione. Pixel e token sono disposti su una griglia 2D, ma il modello AR deve visitarli in un ordine raster 1D. Un pixel d'angolo iniziale non ha idea di cosa diventerà alla fine l'immagine. La qualità della generazione scalava peggio di GPT sul testo e non ha mai raggiunto la qualità dei modelli di diffusione a parità di calcolo.

VAR risolve il problema dell'ordine di generazione cambiando ciò che viene generato. Invece di predire i token dell'immagine uno a uno nello spazio, VAR predice un'intera immagine a risoluzioni crescenti. Passo 1: predici un token 1x1 (il "riassunto" complessivo dell'immagine). Passo 2: predici una griglia 2x2 di token (feature più grossolane). Passo 3: predici una griglia 4x4. Passo K: predici la griglia finale (H/8)x(W/8).

Ogni scala presta attenzione a tutte le scale precedenti (in modo causale nell'"ordine di scala") ed è parallela al proprio interno. Il problema dell'ordine scompare: l'intera immagine alla scala k è prodotta in un solo passaggio del transformer.

## Il concetto

### Tokenizer VQ-VAE multi-scala

VAR ha bisogno di un **tokenizer discreto multi-scala**. Per un'immagine $x$, produce una sequenza di griglie di token a risoluzione via via più alta:

```
x -> encoder -> latent f
f -> tokenize at 1x1: token grid z_1 of shape (1, 1)
f -> tokenize at 2x2: token grid z_2 of shape (2, 2)
...
f -> tokenize at (H/p)x(W/p): token grid z_K of shape (H/p, W/p)
```

Ogni $z_k$ usa lo stesso codebook (dimensione tipica 4096-16384). La tokenizzazione a ciascuna scala non è indipendente: viene addestrata in modo che sommando i residui a ogni scala si ricostruisca $f$:

```math
f \approx \mathop{\mathrm{upsample}}(\mathop{\mathrm{embed}}(z_1), \text{target\_size}) + \cdots + \mathop{\mathrm{upsample}}(\mathop{\mathrm{embed}}(z_K), \text{target\_size})
```

È una variante di **VQ residuo**. La scala $k$ cattura ciò che le scale $1 \ldots k-1$ hanno mancato. Il decoder prende la somma di tutti gli embedding di scala e produce l'immagine.

Il tokenizer VQ multi-scala viene addestrato una sola volta (come VQGAN) e poi congelato. Tutto il lavoro generativo è svolto dal modello autoregressivo sopra di esso.

### Predizione della scala successiva

Il modello generativo è un transformer che vede i token di tutte le scale precedenti e predice i token della scala successiva.

Struttura della sequenza di input:
```
[START, z_1 tokens, z_2 tokens, z_3 tokens, ..., z_K tokens]
```

Gli embedding posizionali codificano sia l'indice di scala sia la posizione spaziale all'interno della scala. L'attenzione è causale nell'ordine di scala e a blocchi dentro una scala: il token alla scala $k$, posizione $(i, j)$, può prestare attenzione a tutti i token delle scale $1 \ldots k$, incluse tutte le posizioni della stessa scala $k$. Non c'è ordine intra-scala né causalità intra-scala, quindi tutte le posizioni all'interno di una scala sono predette in parallelo.

Loss di addestramento: a ogni scala $k$, predici i token $z_k$ dati tutti i token delle scale precedenti. Loss di cross-entropy sui codici VQ discreti. Stessa struttura di GPT, tranne che la "sequenza" ora è strutturata per scale.

### Generazione

In inferenza:
```
generate z_1 = sample from p(z_1)                    # 1 token
generate z_2 = sample from p(z_2 | z_1)              # 4 tokens in parallel
generate z_3 = sample from p(z_3 | z_1, z_2)         # 16 tokens in parallel
...
decode: f = sum of embed-and-upsample scales 1..K
image = VAE_decoder(f)
```

Per $K = 10$ scale, la generazione richiede 10 forward pass del transformer. Ogni passaggio produce la sua intera scala in parallelo: nessuna autoregressione per token dentro una scala. Per un'immagine 256x256 sono circa 10 passaggi contro i 28-50 di DiT.

### Perché la scala successiva batte il token successivo

Tre vantaggi strutturali:
1. **Dal grossolano al fine è in linea con le statistiche delle immagini naturali.** Sia la percezione visiva umana sia i dataset di immagini mostrano regolarità dipendenti dalla scala: la struttura a bassa frequenza è stabile e prevedibile; il dettaglio ad alta frequenza è condizionato dal contenuto a bassa frequenza. La predizione della scala successiva sfrutta questo fatto.
2. **Generazione parallela dentro la scala.** A differenza dell'AR a token in stile GPT, VAR produce tutti i token di una scala in un solo passo. La lunghezza effettiva di generazione è logaritmica invece che lineare.
3. **Nessun bias dell'ordine di generazione.** I token alla scala k vedono tutta la scala k-1; non c'è un bias "a sinistra di" o "sopra" che costringa i primi token a impegnarsi prima che il contesto successivo sia disponibile.

### Legge di scala

Tian et al. hanno dimostrato che VAR segue una curva di scala a legge di potenza per il FID su ImageNet, proprio come GPT per la perplexity. Raddoppiare i parametri o il calcolo dimezza in modo affidabile l'errore. È stato il primo modello generativo di immagini a mostrare questo tipo di comportamento di scala in modo così netto come i modelli linguistici. Il risultato è che le previsioni di scala di VAR diventano prevedibili a partire dal calcolo, non stime empiriche per ogni architettura.

### Relazione con la diffusione

VAR e la diffusione condividono la stessa storia di compressione dei dati: entrambi scompongono il problema della generazione in una sequenza di sottoproblemi più facili.

- Diffusione: aggiungi gradualmente rumore, impara a disfare un passo.
- VAR: aggiungi gradualmente risoluzione, impara a predire la scala successiva.

Sono assi diversi attraverso il problema. Entrambi producono distribuzioni condizionali trattabili. Empiricamente VAR è più veloce in inferenza (meno passaggi, tutti paralleli dentro una scala) ed eguaglia o batte DiT su ImageNet condizionale per classe. VAR condizionale al testo (VARclip, HART) è una direzione di ricerca attiva.

```figure
gx-var-next-scale
```

## Costruiscilo

In `code/main.py` farai quanto segue:
1. Costruisci un piccolo **tokenizer VQ multi-scala** su dati "immagine" sintetici (anelli gaussiani 2D).
2. Addestra un **transformer in stile VAR** alla predizione della scala successiva dei token.
3. Campiona chiamando il transformer 4 volte (4 scale) e decodificando.
4. Verifica che l'addestramento ordinato per scala renda la generazione parallela dentro una scala.

È un'implementazione giocattolo. Lo scopo è vedere all'opera la maschera di attenzione strutturata per scale e la generazione parallela dentro la scala.

## Mettilo in produzione

Questa lezione produce `outputs/skill-var-tokenizer-designer.md`: una skill per progettare un tokenizer multi-scala: numero di scale, rapporti di scala, dimensione del codebook, condivisione dei residui, architettura del decoder.

## Esercizi

1. **Ablazione sul numero di scale.** Addestra VAR con 4, 6, 8, 10 scale. Misura la qualità della ricostruzione rispetto al numero di passaggi autoregressivi. Più scale = residui più fini = qualità migliore ma più passaggi.

2. **Dimensione del codebook.** Addestra tokenizer con codebook di dimensione 512, 4096, 16384. Codebook più grandi danno una ricostruzione migliore ma una predizione più difficile. Trova il punto di svolta.

3. **Verifica del parallelismo dentro la scala.** Per un VAR addestrato, misura esplicitamente il pattern di attenzione. Dentro la scala k, il modello presta attenzione alle posizioni tra scale ma non intra-scala? Verifica l'implementazione della maschera.

4. **Scala di VAR vs DiT.** Per lo stesso compito ImageNet condizionale per classe, addestra VAR e DiT con budget di parametri equivalenti (ad es. 33M, 130M, 458M). Traccia il FID rispetto al calcolo. VAR dovrebbe superare DiT a ogni dimensione: riproduci il risultato del paper su piccola scala.

5. **Condizionamento sul testo.** Estendi VAR per accettare un embedding di testo (CLIP pooled) come input di condizionamento aggiuntivo tramite adaLN. È la ricetta di HART. Di quanto migliora il FID nel campionamento allineato al testo?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| VAR | "Visual AutoRegressive" | Generazione di immagini tramite predizione della scala successiva su una piramide di griglie di token VQ |
| Predizione della scala successiva | "Prima il grossolano, poi il fine" | Il modello predice token a scale di risoluzione crescente, condizionato su tutte le scale precedenti |
| Tokenizer VQ multi-scala | "VQ residuo" | VQ-VAE che produce K griglie di token a risoluzione crescente, con il decoder che somma tutte le scale |
| Scala k | "Livello k della piramide" | Uno dei K livelli di risoluzione, da 1x1 per k=1 fino a (H/p)x(W/p) per k=K |
| Parallelo dentro la scala | "Un forward per scala" | Tutti i token alla scala k sono predetti in un solo passaggio del transformer, non in modo autoregressivo |
| Causale tra scale | "Attenzione ordinata per scala" | Il token alla scala $k$ può prestare attenzione a tutte le scale $1 \ldots k$ ma non alle scale $k+1 \ldots K$ |
| VQ residuo | "Tokenizzazione additiva" | I token di ogni scala codificano il residuo lasciato dalle scale inferiori; il decoder somma tutti gli embedding di scala |
| Legge di scala di VAR | "Scaling di GPT per immagini" | Il FID segue una legge di potenza prevedibile nel calcolo, come la perplexity dei modelli linguistici |
| HART | "VAR ibrido + testo" | Variante di VAR condizionale al testo che combina la decodifica iterativa in stile MaskGIT con la struttura a scale di VAR |
| Embedding posizionale di scala | "Tripla (scala, riga, colonna)" | La codifica posizionale porta sia l'indice di scala sia le coordinate spaziali all'interno della scala |

## Letture consigliate

- [Tian et al., 2024 — "Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction"](https://arxiv.org/abs/2404.02905) — il paper su VAR, riferimento canonico
- [Peebles and Xie, 2022 — "Scalable Diffusion Models with Transformers"](https://arxiv.org/abs/2212.09748) — DiT, la baseline di diffusione per il confronto
- [Esser et al., 2021 — "Taming Transformers for High-Resolution Image Synthesis"](https://arxiv.org/abs/2012.09841) — VQGAN, la famiglia di tokenizer che il tokenizer multi-scala di VAR estende
- [van den Oord et al., 2017 — "Neural Discrete Representation Learning"](https://arxiv.org/abs/1711.00937) — VQ-VAE, il fondamento della tokenizzazione discreta delle immagini
- [Tang et al., 2024 — "HART: Efficient Visual Generation with Hybrid Autoregressive Transformer"](https://arxiv.org/abs/2410.10812) — VAR condizionale al testo
