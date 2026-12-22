# Visione a risoluzione arbitraria: Patch-n'-Pack e NaFlex

> Le immagini reali non sono quadrati 224x224. Uno scontrino è 1:3, un grafico è 16:9, una scansione medica può essere 4096x4096, lo screenshot di un telefono è 9:19.5. La risposta dei VLM prima del 2024, cioè ridimensionare tutto a un quadrato fisso, buttava via il segnale che fa funzionare OCR, comprensione dei documenti e analisi di scene ad alta risoluzione. NaViT (Google, 2023) ha mostrato che si possono impacchettare patch a risoluzione variabile in un unico batch di transformer con una maschera a blocchi diagonali. M-RoPE di Qwen2-VL (2024) ha eliminato del tutto le tabelle di posizione assoluta. AnyRes di LLaVA-NeXT suddivideva le immagini ad alta risoluzione in un'immagine base più sotto-immagini. La variante NaFlex di SigLIP 2 (2025) è oggi l'encoder predefinito per i VLM open che vogliono un solo checkpoint per ogni aspect ratio. Questa lezione implementa il patch-n'-pack da cima a fondo.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, patch packer + block-diagonal mask)
**Prerequisites:** Phase 12 · 01 (ViT patches), Phase 12 · 05 (LLaVA)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Impacchettare le patch di un batch di immagini a risoluzione variabile in un'unica sequenza e costruire la maschera di attenzione a blocchi diagonali.
- Scegliere tra tiling AnyRes (LLaVA-NeXT), NaFlex (SigLIP 2) e M-RoPE (Qwen2-VL) per un dato compito.
- Calcolare i budget di token per OCR, grafici e fotografie senza ridimensionare.
- Nominare le tre modalità di fallimento del ridimensionamento a quadrato: testo schiacciato, contenuto ritagliato, token sprecati sul padding.

## Il problema

I transformer si aspettano una sequenza. Un batch è una pila di sequenze della stessa lunghezza. Se le tue immagini sono 224x224, ottieni sempre 196 token di patch, nessun padding necessario, lavoro finito. Addestri a 224, fai inferenza a 224 e non pensi più alla risoluzione.

Il mondo non collabora. I documenti sono verticali (8.5x11 pollici, circa 2:3). Gli screenshot dei grafici sono orizzontali (16:9). Gli scontrini sono alti e stretti (1:3). L'imaging medico arriva a 2048x2048 o più. Gli screenshot dei dispositivi mobili sono 1170x2532 (0.46:1).

Tre opzioni precedenti al 2024 e perché ognuna fallisce:

1. Ridimensionare a un quadrato fisso (224x224 o 336x336). Lo schiacciamento distorce testo e volti. Il downscale distrugge le etichette dei grafici e il contenuto OCR. Era la pratica standard fino a LLaVA-1.5.
2. Ritagliare a un aspect ratio fisso. Butti via buona parte dell'immagine, e scegliere dove ritagliare è a sua volta un problema di visione.
3. Fare padding fino al lato più lungo. Risolve la distorsione, ma spreca oltre il 50% dei token in padding per le immagini verticali. Il costo dell'attenzione è quadratico su tutti quei token di padding.

La risposta 2024-2025: lascia che il transformer mangi le patch alla risoluzione nativa dell'immagine e scopri come impacchettare un batch eterogeneo in un'unica sequenza senza sprecare calcolo.

## Il concetto

### NaViT e patch-n'-pack

NaViT (Dehghani et al., 2023) è il paper che ha mostrato che questo funziona su larga scala. L'idea è meccanica:

1. Per ogni immagine del batch, calcola la sua griglia nativa di patch per una dimensione di patch scelta (per esempio 14).
2. Appiattisci le patch di ogni immagine in una sua sequenza a lunghezza variabile.
3. Concatena le patch di tutte le immagini in un'unica sequenza lunga per il batch.
4. Costruisci una maschera di attenzione a blocchi diagonali, così le patch dell'immagine A fanno attenzione solo all'interno dell'immagine A.
5. Porta con te l'informazione di posizione per ogni patch (RoPE 2D o embedding di posizione frazionari).

Un batch di tre immagini a 336x336 (576 token), 224x224 (256 token) e 448x336 (768 token) diventa un'unica sequenza di 1600 token con una maschera a blocchi diagonali 1600x1600. Nessun padding. Nessun calcolo sprecato. Il transformer gestisce aspect ratio arbitrari.

NaViT ha introdotto anche il patch dropping frazionario durante l'addestramento, cioè scartare a caso il 50% delle patch nel batch, che regolarizza e velocizza l'addestramento. SigLIP 2 lo ha ereditato.

### AnyRes (LLaVA-NeXT)

AnyRes di LLaVA-NeXT è l'alternativa pragmatica. Data un'immagine ad alta risoluzione e un encoder fisso (CLIP o SigLIP a 336), si suddivide l'immagine in tile:

1. Scegli un layout di griglia da un insieme predefinito, (1x1), (1x2), (2x1), (1x3), (3x1), (2x2) e così via, che si adatti meglio all'aspect ratio dell'immagine.
2. Dividi l'immagine intera nella griglia; ogni tile diventa un ritaglio 336x336.
3. Produci anche una miniatura: l'immagine intera ridimensionata a 336x336, come token di contesto globale.
4. Codifica ogni tile con l'encoder 336 congelato. Concatena i token dei tile e i token della miniatura.

Per un'immagine 672x672 con griglia 2x2 più miniatura: 4 * 576 + 576 = 2880 token visivi. Costoso ma efficace: l'LLM vede sia il dettaglio locale sia il contesto globale.

AnyRes è la strada da scegliere quando il tuo encoder è congelato e supporta una sola risoluzione. Fa esplodere il numero di token per le immagini grandi (un'immagine 1344x1344 con griglia 4x4 sono 9216 + 576 ≈ 9800 token, che sfonda un contesto LLM da 8k prima ancora che arrivi il testo).

### M-RoPE (Qwen2-VL)

Qwen2-VL ha introdotto il Multimodal Rotary Position Embedding. Invece delle posizioni frazionarie di NaViT o del tile-più-miniatura di AnyRes, ogni patch porta una posizione 3D (tempo, altezza, larghezza). Le rotazioni di query/key gestiscono H, W e lunghezza temporale arbitrari.

M-RoPE offre risoluzione dinamica nativa senza riaddestrare. In inferenza dai in input un'immagine HxW qualsiasi, il patch embedder produce H/14 x W/14 token, ogni token riceve la sua posizione (t=0, r=riga, c=colonna), RoPE ruota l'attenzione con le frequenze giuste, fatto. Qwen2.5-VL e Qwen3-VL proseguono su questa strada. V2PE di InternVL3 è la stessa idea con codifica variabile per modalità.

A differenza di AnyRes, M-RoPE produce $O(H \times W / P^2)$ token alla risoluzione nativa, senza overhead moltiplicativo di tile. A differenza di NaViT, si aspetta comunque una sola immagine per forward. Per fare batch tra risoluzioni diverse serve comunque il patch-n'-pack sopra.

### NaFlex (SigLIP 2)

NaFlex è la modalità native-flex del checkpoint SigLIP 2. Un singolo modello serve più lunghezze di sequenza (256, 729, 1024 token) in inferenza. Internamente usa il patch-n'-pack in stile NaViT durante l'addestramento e posizioni assolute frazionarie per ogni patch. Il punto di forza: un solo checkpoint, e scegli il budget di token in inferenza in base al compito.

Per un compito semantico (classificazione, retrieval), 256 token. Per OCR o comprensione di grafici, 1024 token. Nessun riaddestramento.

### La maschera di packing

La maschera a blocchi diagonali è il punto in cui inciampano la maggior parte delle implementazioni. Per una sequenza impacchettata di lunghezza `N_total` che copre le immagini `i=0..B-1` con lunghezze `n_i`, la maschera `M` di forma `(N_total, N_total)` vale 1 se entrambi gli indici cadono nel blocco della stessa immagine, 0 altrimenti. Puoi costruirla da una lista di lunghezze cumulative:

```
offsets = [0, n_0, n_0+n_1, ..., N_total]
M[i, j] = 1 iff there exists b where offsets[b] <= i < offsets[b+1] and offsets[b] <= j < offsets[b+1]
```

In PyTorch è una riga con `torch.block_diag` o con un gather esplicito. Il percorso a lunghezza variabile di FlashAttention (`cu_seqlens`) salta del tutto la maschera e fa attenzione dentro le sequenze usando direttamente il tensore delle lunghezze cumulative: circa 10x più veloce di una maschera densa per batch tipici.

### Budget di token

Scegli la strategia in base al compito:

- OCR / documenti: 1024-4096 token. SigLIP 2 NaFlex a 1024, oppure AnyRes 3x3 + miniatura.
- Grafici e UI: 729-1024 token a 384-448 nativi. Risoluzione dinamica di Qwen2.5-VL con un tetto di max pixel.
- Foto naturali: 256-576 token vanno bene. L'LLM a valle ne vede abbastanza. Spendi token dove la densità di contenuto è alta.
- Video: 64-128 token per frame dopo il pooling spaziale, 2-8 FPS. La lezione 12.17 lo tratta.

La regola di produzione 2026: scegli un tetto di max pixel per compito, codifica all'aspect ratio nativo fino a quel tetto, impacchetta il batch e salta il padding. Qwen2.5-VL espone `min_pixels` e `max_pixels` proprio per questa manopola.

```figure
mm-patch-n-pack
```

## Usalo

`code/main.py` implementa il patch-n'-pack per un batch eterogeneo di immagini con coordinate in pixel intere. Il codice:

- Prende una lista di dimensioni (H, W) delle immagini.
- Calcola la lunghezza della sequenza di patch di ogni immagine con patch size 14.
- Le impacchetta in un'unica sequenza di lunghezza totale `sum(n_i)`.
- Costruisce la maschera di attenzione a blocchi diagonali (densa, per chiarezza).
- Confronta il costo del packing con il ridimensionamento a quadrato e con il tiling AnyRes.
- Stampa una tabella del budget di token per un batch misto (scontrino, grafico, screenshot, foto).

Eseguilo. I numeri che ne escono sono il motivo per cui ogni VLM open del 2026 usa il patch-n'-pack.

## Mettilo in produzione

Questa lezione produce `outputs/skill-resolution-budget-planner.md`. Dato un carico di lavoro con aspect ratio misti (OCR, grafici, foto, frame video) e un budget totale di token, sceglie la strategia giusta (NaFlex, AnyRes, M-RoPE o quadrato fisso) ed emette una configurazione per richiesta. Usa questa skill quando dimensioni un VLM per un prodotto: evita l'esplosione silenziosa di 10x dei token che manda a pezzi i budget di latenza.

## Esercizi

1. Uno scontrino è 600x1500 (1:2.5). Con patch size 14, quanti token a risoluzione nativa? Quanti dopo il ridimensionamento a quadrato 336? Quale perde più accuratezza OCR in pratica?

2. Costruisci la maschera a blocchi diagonali per un batch di quattro immagini con lunghezze 256, 576, 729, 1024. Verifica che la matrice di attenzione sia 2585x2585 e abbia esattamente `256^2 + 576^2 + 729^2 + 1024^2` elementi non nulli.

3. Per un'immagine 1792x896 con patch 14, confronta: (a) ridimensionamento a quadrato 336 poi encoding, (b) AnyRes 2x1 + miniatura, (c) M-RoPE a risoluzione nativa. Quale usa meno token? Quale conserva più dettaglio?

4. Implementa il patch dropping frazionario: data una sequenza impacchettata, scarta il 50% dei token in modo uniforme a caso e aggiorna di conseguenza la maschera a blocchi diagonali. Misura il cambiamento di sparsità della maschera.

5. Leggi la Sezione 3.2 del paper di Qwen2-VL (arXiv:2409.12191). Descrivi in due frasi che cosa controllano `min_pixels` e `max_pixels` e perché servono entrambi i limiti.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Patch-n'-pack | "Packing in stile NaViT" | Concatenare in un'unica dimensione di batch sequenze di patch di lunghezza variabile provenienti da immagini diverse |
| Maschera a blocchi diagonali | "Maschera di packing" | Maschera di attenzione che confina le patch di ogni immagine a fare attenzione solo a se stesse, non ai vicini nel pack |
| AnyRes | "Tiling di LLaVA-NeXT" | Dividere un'immagine ad alta risoluzione in una griglia di tile di dimensione fissa più una miniatura globale; codificare ogni tile con un encoder fisso |
| NaFlex | "SigLIP 2 native-flex" | Singolo checkpoint SigLIP 2 che serve budget da 256/729/1024 token in inferenza senza riaddestramento |
| M-RoPE | "RoPE multimodale" | Codifica di posizione rotazionale 3D (tempo, riga, colonna) che gestisce H, W, T arbitrari senza tabelle di posizione |
| cu_seqlens | "Packing di FlashAttention" | Tensore di lunghezze cumulative che il percorso varlen di FlashAttention usa al posto di una maschera densa a blocchi diagonali |
| min_pixels / max_pixels | "Limiti di risoluzione" | Parametri per richiesta di Qwen2.5-VL che limitano il numero di token su input molto piccoli o molto grandi |
| Budget di token visivi | "Quanti token per immagine" | Conteggio approssimativo dei token di patch emessi per immagine; fissa il budget di prompt dell'LLM e il costo dell'attenzione |

## Letture consigliate

- [Dehghani et al. — Patch n' Pack: NaViT (arXiv:2307.06304)](https://arxiv.org/abs/2307.06304)
- [Wang et al. — Qwen2-VL (arXiv:2409.12191)](https://arxiv.org/abs/2409.12191)
- [Laurençon et al. — What matters when building vision-language models? (Idefics2, arXiv:2405.02246)](https://arxiv.org/abs/2405.02246)
- [Tschannen et al. — SigLIP 2 (arXiv:2502.14786)](https://arxiv.org/abs/2502.14786)
- [Qwen Team — Qwen2.5-VL Technical Report (arXiv:2502.13923)](https://arxiv.org/abs/2502.13923)
