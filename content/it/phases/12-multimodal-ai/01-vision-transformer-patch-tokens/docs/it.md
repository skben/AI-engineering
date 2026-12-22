# Vision Transformer e il primitivo dei patch token

> Prima di qualsiasi cosa multimodale, un'immagine deve diventare una sequenza di token che un transformer possa digerire. Il paper ViT del 2020 rispose con patch di 16x16 pixel, una proiezione lineare e un position embedding. Cinque anni dopo, ogni modello di frontiera del 2026 (Claude Opus 4.7 a 2576px nativi, Gemini 3.1 Pro, Qwen3.5-Omni) parte ancora così: l'encoder è passato da ViT a DINOv2 a SigLIP 2, sono stati aggiunti i register token, lo schema posizionale è diventato 2D-RoPE, ma il primitivo è rimasto. Questa lezione segue la pipeline dei patch token dall'inizio alla fine e la costruisce in Python con la sola libreria standard, così il resto della Phase 12 ha un modello mentale concreto di cosa siano i "token visivi".

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, patch tokenizer + geometry calculator)
**Prerequisites:** Phase 7 (Transformers), Phase 4 (Computer Vision)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Convertire un'immagine HxWx3 in una sequenza di patch token con la codifica posizionale corretta.
- Calcolare lunghezza della sequenza, numero di parametri e FLOP di un ViT dati (dimensione della patch, risoluzione, dimensione nascosta, profondità).
- Nominare i tre miglioramenti che hanno portato ViT dalla ricerca del 2020 alla produzione del 2026: pretraining auto-supervisionato (DINO / MAE), register token e packing a risoluzione nativa.
- Scegliere tra CLS pooling, mean pooling e register token per un compito a valle.

## Il problema

I transformer operano su sequenze di vettori. Il testo è già una sequenza (byte o token). Un'immagine è una griglia 2D di pixel con tre canali di colore, non una sequenza. Se appiattisci ogni pixel, un'immagine RGB 224x224 diventa 150.528 token, e la self-attention a quella lunghezza è impraticabile (quadratica nella lunghezza della sequenza).

Gli approcci precedenti al 2020 montavano davanti un estrattore di feature CNN: ResNet produce una feature map 7x7 di vettori a 2048 dimensioni, e quei 49 token vengono dati a un transformer. Funziona, ma eredita i bias della CNN (equivarianza alla traslazione, campi recettivi locali) e perde l'appetito del transformer per la scala.

Dosovitskiy et al. (2020) posero la domanda brutale: e se saltassimo la CNN? Dividi l'immagine in patch di dimensione fissa (diciamo 16x16 pixel), proietta linearmente ogni patch in un vettore, aggiungi un position embedding e dai la sequenza a un transformer standard. All'epoca era un'eresia: visione senza convoluzioni. Con abbastanza dati (JFT-300M, poi LAION) batté ResNet su ImageNet e continuò a migliorare.

Nel 2026 il primitivo ViT è la base indiscussa. Il vision tower di ogni VLM open-weights è un discendente (DINOv2, SigLIP 2, CLIP, EVA, InternViT). La domanda non è più "dobbiamo usare le patch?" ma "quale dimensione di patch, quale schedule di risoluzione, quale obiettivo di pretraining, quale codifica posizionale".

## Il concetto

### Le patch come token

Data un'immagine `x` di forma `(H, W, 3)` e una dimensione di patch `P`, ritagli l'immagine in una griglia di `(H/P) x (W/P)` patch non sovrapposte. Ogni patch è un cubo di pixel `P x P x 3`. Appiattisci ogni cubo in un vettore `3 P^2`. Applica una proiezione lineare condivisa `W_E` di forma `(3 P^2, D)` per mappare ogni patch nella dimensione nascosta `D` del modello.

Per la configurazione canonica ViT-B/16:
- Risoluzione 224, dimensione della patch 16 → griglia 14x14 → 196 patch token.
- Ogni patch è fatta di `16 x 16 x 3 = 768` valori di pixel, proiettati su `D = 768`.
- Aggiungi un token `[CLS]` apprendibile → lunghezza della sequenza 197.

La proiezione delle patch è matematicamente identica a una convoluzione 2D con kernel di dimensione `P`, stride `P` e `D` canali di output. È così che il codice di produzione la implementa davvero: `nn.Conv2d(3, D, kernel_size=P, stride=P)`. La formulazione come "proiezione lineare" è concettuale; quella con il kernel è efficiente.

### Position embedding

Le patch non hanno un ordine intrinseco: il transformer le vede come un insieme disordinato. I primi ViT aggiungevano un position embedding 1D apprendibile (un vettore a 768 dimensioni per posizione, 197 in tutto). Funziona, ma lega il modello alla risoluzione di addestramento: in inferenza devi interpolare la tabella delle posizioni se cambi la griglia.

I backbone visivi moderni usano 2D-RoPE (la M-RoPE di Qwen2-VL, il default di SigLIP 2) oppure posizioni 2D fattorizzate. 2D-RoPE ruota i vettori query e key in base all'indice (riga, colonna) della patch, così il modello ricava la posizione 2D relativa dall'angolo di rotazione. Nessuna tabella di posizioni. Il modello gestisce griglie di dimensione arbitraria in inferenza.

### Token CLS, output con pooling e register token

Qual è la rappresentazione a livello di immagine? Convivono tre scelte:

1. Token `[CLS]`. Anteponi un vettore apprendibile alla sequenza di patch. Dopo tutti i blocchi del transformer, lo stato nascosto del token CLS è la rappresentazione dell'immagine. Ereditato da BERT. Usato dal ViT originale e da CLIP.
2. Mean pool. Media degli stati nascosti di output dei patch token. Usato da SigLIP, DINOv2 e dalla maggior parte dei VLM moderni.
3. Register token. Darcet et al. (2023) hanno osservato che i ViT addestrati senza un token "sink" esplicito sviluppano patch "artefatto" ad alta norma che dirottano la self-attention. Aggiungere 4-16 register token apprendibili assorbe questo carico e migliora la qualità della predizione densa (segmentazione, profondità). Sia DINOv2 sia SigLIP 2 sono distribuiti con i register.

La scelta conta per i compiti a valle. CLS va bene per la classificazione. Per i VLM che passano i patch token a un LLM, il pooling si salta del tutto: ogni patch diventa un token di input dell'LLM. I register vengono scartati prima del passaggio (sono impalcatura, non contenuto).

### Pretraining: supervisionato, contrastivo, mascherato, auto-distillato

Il ViT del 2020 fu preaddestrato con classificazione supervisionata su JFT-300M. Presto sostituito da:

- CLIP (2021): contrastivo immagine-testo su 400M di coppie. Lezione 12.02.
- MAE (2021, He et al.): maschera il 75% delle patch e ricostruisce i pixel. Auto-supervisionato, funziona su sole immagini.
- DINO (2021) / DINOv2 (2023): auto-distillazione studente-insegnante, senza etichette né didascalie. Il DINOv2 ViT-g/14 del 2023 è il backbone puramente visivo più forte e il default per i casi d'uso di "dense features".
- SigLIP / SigLIP 2 (2023, 2025): CLIP con una loss sigmoide e NaFlex per il rapporto d'aspetto nativo. È il vision tower dominante nei VLM open del 2026 (Qwen, Idefics2, LLaVA-OneVision).

La scelta del pretraining determina in cosa il backbone è bravo: CLIP/SigLIP per l'abbinamento semantico con il testo, DINOv2 per le feature visive dense, MAE come punto di partenza per il fine-tuning a valle.

### Leggi di scala

Lo scaling dei ViT (Zhai et al. 2022) ha stabilito che la qualità di un ViT obbedisce a leggi prevedibili in funzione della dimensione del modello, dei dati e del calcolo. A parità di calcolo:
- Modello più grande + più dati → qualità migliore.
- La dimensione della patch è una leva tra lunghezza della sequenza e fedeltà. Patch 14 (tipica di DINOv2/SigLIP SO400m) dà più token per immagine di patch 16: meglio per OCR e compiti densi, peggio per la velocità.
- La risoluzione è l'altra grande leva. Passare da 224 a 384 a 512 quasi sempre aiuta, con un costo quadratico in FLOP.

ViT-g/14 (1B parametri, patch 14, risoluzione 224 → 256 token) e SigLIP SO400m/14 (400M parametri, patch 14) sono i due encoder di riferimento per i VLM open del 2026.

### Numero di parametri di un ViT

Il calcolo completo sta in `code/main.py`. Per ViT-B/16 a 224:

```
patch_embed = 3 * 16 * 16 * 768 + 768  =  591k
cls + pos    = 768 + 197 * 768          =  152k
block        = 4 * 768^2 (QKVO) + 2 * 4 * 768^2 (MLP) + 2 * 2*768 (LN)
             = 12 * 768^2 + 3k          =  7.1M
12 blocks    = 85M
final LN    = 1.5k
total       ≈ 86M
```

Stima a spanne ogni ViT in questo modo prima di caricare il checkpoint. La dimensione del backbone fissa il tuo minimo di VRAM in qualsiasi VLM a valle.

### Configurazione di produzione 2026

L'encoder con cui la maggior parte dei VLM open viene distribuita nel 2026 è SigLIP 2 SO400m/14 a risoluzione nativa (NaFlex). Ha:
- 400M parametri.
- Dimensione della patch 14, risoluzione di default 384 → 729 patch token per immagine.
- Mean pool per i compiti a livello di immagine; tutte le 729 patch fluiscono nell'LLM per il VQA.
- 4 register token, scartati prima del passaggio all'LLM.
- 2D-RoPE con scalatura a livello di immagine per il rapporto d'aspetto nativo.

Ogni decisione di quella configurazione risale a un paper che puoi leggere.

```figure
image-patch-tokens
```

## Usalo

`code/main.py` è un patch tokenizer e un calcolatore di geometria. Prende (H, W dell'immagine, patch P, dimensione nascosta D, profondità L) e riporta:

- Forma della griglia e lunghezza della sequenza dopo la suddivisione in patch.
- La sequenza di token per un'immagine giocattolo sintetica da 8x8 pixel (percorri passo passo il cammino di appiattimento + proiezione).
- Il numero di parametri suddiviso in patch embed, position embed, blocchi transformer e head.
- I FLOP per forward pass alla risoluzione target.
- Una tabella di confronto tra ViT-B/16 @ 224, ViT-L/14 @ 336, DINOv2 ViT-g/14 @ 224, SigLIP SO400m/14 @ 384.

Eseguilo. Confronta i numeri di parametri con quelli pubblicati. Gioca con dimensione della patch e risoluzione per sentire il costo in numero di token.

## Mettilo in produzione

Questa lezione produce `outputs/skill-patch-geometry-reader.md`. Data una configurazione ViT (dimensione della patch, risoluzione, dimensione nascosta, profondità), produce una stima del numero di token, del numero di parametri e della VRAM, con le relative giustificazioni. Usa questa skill ogni volta che scegli un backbone visivo per un VLM: evita le sorprese del tipo "i token sono esplosi e il contesto dell'LLM si è riempito".

## Esercizi

1. Calcola la lunghezza della sequenza di patch token per Qwen2.5-VL con input nativo 1280x720 e dimensione della patch 14. Come si confronta con una rappresentazione solo-CLS?

2. Un frame 1080p (1920x1080) con patch 14 produce quanti token? A 30 FPS su un video di 5 minuti, quanti token visivi in totale? Quale accorgimento fa risparmiare di più: pooling, campionamento dei frame o fusione dei token?

3. Implementa il mean pooling sui patch token in Python puro. Verifica che il mean-pool sui 196 token di un output DINOv2 coincida con ciò che il `forward` del modello restituisce quando chiedi un embedding con pooling.

4. Leggi la Sezione 3 di "Vision Transformers Need Registers" (arXiv:2309.16588). Descrivi in due frasi quale artefatto assorbono i register e perché conta per la predizione densa a valle.

5. Modifica `code/main.py` per supportare il patch-n'-pack: data una lista di immagini a risoluzioni diverse, produci un'unica sequenza impacchettata e la maschera di attenzione a blocchi diagonali. Verifica con la Lezione 12.06 quando ci arrivi.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Patch | "Quadrato di 16x16 pixel" | Una regione di dimensione fissa e non sovrapposta dell'immagine di input; diventa un token |
| Patch embedding | "Proiezione lineare" | Una matrice condivisa appresa (o Conv2d con stride=P) che mappa i pixel appiattiti di una patch in vettori a D dimensioni |
| Token CLS | "Token di classe" | Vettore apprendibile anteposto il cui stato nascosto finale rappresenta l'intera immagine; opzionale nel 2026 |
| Register token | "Token sink" | Token apprendibili extra che assorbono gli artefatti di attenzione ad alta norma che i ViT sviluppano durante il pretraining |
| Position embedding | "Informazione posizionale" | Vettore o rotazione per posizione che rende la sequenza consapevole dell'ordine; 2D-RoPE è il default moderno |
| Griglia | "Griglia di patch" | L'array 2D (H/P) x (W/P) di patch per una data risoluzione e dimensione della patch |
| NaFlex | "Risoluzione flessibile nativa" | Funzionalità di SigLIP 2: un singolo modello serve più rapporti d'aspetto e risoluzioni senza riaddestramento |
| Backbone | "Vision tower" | L'encoder di immagini preaddestrato i cui output di patch token alimentano l'LLM in un VLM |
| Pooling | "Riassunto a livello di immagine" | Strategia per trasformare i patch token in un unico vettore: CLS, media, attention pool o basata su register |
| Patch 14 vs 16 | "Griglia più fine o più grossolana" | Patch 14 produce più token per immagine, maggiore fedeltà per l'OCR, ma è più lenta; patch 16 è il default classico |

## Letture consigliate

- [Dosovitskiy et al. — An Image is Worth 16x16 Words (arXiv:2010.11929)](https://arxiv.org/abs/2010.11929) — il ViT originale.
- [He et al. — Masked Autoencoders Are Scalable Vision Learners (arXiv:2111.06377)](https://arxiv.org/abs/2111.06377) — MAE, pretraining auto-supervisionato.
- [Oquab et al. — DINOv2 (arXiv:2304.07193)](https://arxiv.org/abs/2304.07193) — auto-distillazione su larga scala, senza etichette.
- [Darcet et al. — Vision Transformers Need Registers (arXiv:2309.16588)](https://arxiv.org/abs/2309.16588) — register token e analisi degli artefatti.
- [Tschannen et al. — SigLIP 2 (arXiv:2502.14786)](https://arxiv.org/abs/2502.14786) — il vision tower di default del 2026.
- [Zhai et al. — Scaling Vision Transformers (arXiv:2106.04560)](https://arxiv.org/abs/2106.04560) — leggi di scala empiriche.
