# LLaVA-OneVision: immagine singola, multi-immagine e video in un solo modello

> LLaVA-OneVision è un modello visione-linguaggio open che gestisce immagini singole, immagini multiple e video in un solo modello. In questa lezione lavori sul suo budget di token visivi e sul suo curriculum di addestramento, e costruisci un solver del budget di token e un planner del curriculum per capire perché le abilità sulle immagini singole si trasferiscono al video. Prima di LLaVA-OneVision (Li et al., agosto 2024) il mondo dei VLM open aveva filoni separati: LLaVA-1.5 per le immagini singole, modelli multi-immagine come Mantis e VILA, modelli video come Video-LLaVA e Video-LLaMA. Ognuno vinceva il proprio benchmark e falliva negli altri. LLaVA-OneVision ha sostenuto che un unico curriculum potesse addestrare un solo modello a dominare tutti e tre gli scenari, e che gli effetti emergenti di trasferimento tra compiti (abilità da immagine singola esportate al video, ragionamento multi-immagine esportato all'immagine singola) battessero la somma degli specialisti. La ricetta è ingannevolmente semplice: un budget di token visivi bilanciato tra gli scenari, più un curriculum esplicito che va dall'immagine singola a OneVision (multi-immagine) al video. Questa lezione legge il budget, il curriculum e i comportamenti emergenti.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, token budget solver + curriculum planner)
**Prerequisites:** Phase 12 · 05 (LLaVA), Phase 12 · 06 (any-resolution)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Progettare un budget di token visivi che resti bilanciato tra input a immagine singola, multi-immagine e video.
- Ordinare un curriculum di addestramento che trasferisca le abilità dall'immagine singola al video senza dimenticanza catastrofica.
- Spiegare perché un unico modello batte gli specialisti a parità di parametri quando il curriculum è fatto bene.
- Nominare le tre capacità emergenti riportate da LLaVA-OneVision: ragionamento multi-camera, set-of-mark prompting, agent su screenshot di iPhone.

## Il problema

Immagine, multi-immagine e video sollecitano ciascuno il modello in modo diverso.

L'immagine singola vuole token ad alta risoluzione (AnyRes, ~2880 token visivi) per cogliere OCR e dettagli fini. Budget per campione: un'immagine, 2880 token.

Il multi-immagine vuole diverse immagini a risoluzione moderata (~576 token ciascuna) perché il ragionamento tra immagini stia nel contesto. Budget per campione: 4-8 immagini, 576 ciascuna, 2300-4600 token.

Il video vuole molti frame a bassa risoluzione (~196 token per frame dopo il pooling) per catturare le dinamiche temporali. Budget per campione: 8-32 frame, 196 ciascuno, 1600-6200 token.

Se addestri modelli separati, scegli un solo budget. Se addestri un unico modello, il budget deve scalare in modo sensato tra gli scenari senza far esplodere il contesto.

Prima di OneVision, la risposta predefinita era "addestra uno scenario, ignora gli altri". Video-LLaVA ha adattato il video a un modello per immagini con stage di addestramento aggiuntivi. LLaVA-NeXT ha aggiunto il supporto multi-immagine con il tiling. Nessuno gestiva tutti e tre in modo pulito.

## Il concetto

### Il budget di token di OneVision

LLaVA-OneVision non fissa un numero esatto di token. Bilancia il numero massimo di token visivi per campione in modo che i tre scenari cadano nello stesso intervallo, circa da 6.000 a 9.000 token, allocati in modo diverso per scenario:

- Immagine singola: AnyRes-Max-9 (fino a 9 tile + una vista base), con ogni vista 384x384 che dà 729 token da SigLIP SO400M. Massimo: 729 * (1 + 9) = 7290 token.
- Multi-immagine: ogni immagine a 384 senza tiling, 729 token senza pooling. Fino a 12 immagini → 8748 token.
- Video: fino a 32 frame a 384 con pooling bilineare 2x2 → 196 token per frame. Totale: 32 * 196 = 6272 token.

L'allocazione tiene i totali massimi nella stessa banda, così nessuno scenario domina il contesto o il gradiente. L'encoder produce una geometria diversa per scenario, ma l'LLM consuma un budget simile. Il planner in `code/main.py` qui sotto usa un budget giocattolo più piccolo, 4096, per mostrare la stessa logica di bilanciamento.

### Il curriculum a tre stage

LLaVA-OneVision si addestra in tre stage:

1. SFT su immagine singola (stage SI). Tutti i dati sono immagine singola più testo. Si addestra su input AnyRes ad alta risoluzione. Insegna percezione, OCR e comprensione fine. Usa i dati di LLaVA-NeXT più dati di immagine singola specifici di OneVision.
2. SFT OneVision (stage OV). Mix di immagine singola + multi-immagine + video (frame campionati uniformemente). Si addestra sul budget di token unificato. Insegna al modello a gestire forme di batch eterogenee. Nessun reset dei pesi: si continua dallo stage SI.
3. Trasferimento sul compito (stage TT). Si continua con un mix di compiti target, tipicamente più carico su multi-immagine o video a seconda del prodotto. Fine-tuning opzionale per il deploy.

Fondamentale: l'ordine del curriculum conta. Addestrare prima il video o prima il multi-immagine produce prestazioni peggiori sulle immagini rispetto a partire dall'immagine singola, anche a parità di dati. Il paper lo verifica esplicitamente con ablation.

### Perché il curriculum funziona

L'addestramento su immagine singola costruisce la base percettiva. I token di patch portano feature visive fini; l'LLM impara a integrarle con il testo. Multi-immagine e video introducono sfide strutturali (quale immagine è quale, che cosa è successo prima) difficili da imparare senza una base percettiva solida.

Se addestri tutti gli scenari insieme da zero, il modello va in underfitting sulla percezione (pochi dati di immagine singola per batch) e in overfitting sulla struttura (molti dati multi-immagine / video). Risultato: un modello che segue pattern di ragionamento tra immagini ma è visivamente superficiale.

L'ordinamento del curriculum ti dà la forza percettiva dallo stage SI, poi il ragionamento compositivo/temporale dallo stage OV, senza perdere nessuna delle due.

### Abilità emergenti tra scenari

Il paper di LLaVA-OneVision riporta tre capacità emergenti:

1. Ragionamento multi-camera. Addestrato separatamente su multi-immagine + video; in inferenza gli viene chiesto di ragionare su una scena di guida multi-camera. Il modello integra correttamente le viste pur non avendo mai visto quel formato esatto in addestramento.
2. Set-of-mark prompting. L'utente annota gli oggetti di un'immagine con marcatori numerati; il modello ragiona su "che cosa sta facendo il marcatore 3 rispetto al marcatore 7". Non addestrato né sui marcatori né sull'annotazione; appreso dalla combinazione di grounding spaziale + riferimento multi-immagine.
3. Agent su screenshot di iPhone. L'utente fornisce lo screenshot della schermata di un iPhone e chiede di pianificare il prossimo clic. Addestrato su screenshot di UI, video di flussi di lavoro degli utenti e coppie multi-immagine prima/dopo. Generalizza al caso d'uso dell'agent.

Questi non sono compiti addestrati; emergono dalla struttura compositiva del curriculum.

### Pooling dei token visivi

Il budget di token richiede il pooling. OneVision usa l'interpolazione bilineare sulla griglia 2D di patch: 24x24 = 576 patch diventano 12x12 = 144 (fattore 2x) oppure 8x8 = 64 (fattore 3x). Il pooling avviene nello spazio della griglia di patch, non nello spazio dei token, per preservare la località.

La scelta del fattore di pooling per scenario è essa stessa un iperparametro. Meno pooling = più token = rappresentazione più ricca. Più pooling = meno token = più frame / immagini ci stanno.

### LLaVA-OneVision-1.5

Il seguito del 2025 (LLaVA-OneVision-1.5, arXiv 2509.23661) è "completamente aperto" in dati di addestramento, pesi del modello e codice. Colma il divario con i modelli proprietari su alcuni benchmark e democratizza la ricetta. Stesso curriculum, più dati, LLM di base migliore. Nessun cambiamento di architettura.

### Confronto con Qwen2.5-VL

Qwen2.5-VL (Lezione 12.09) fa scelte diverse. Usa M-RoPE e FPS dinamico invece di un pooling fisso. Il suo budget scala con l'input: un video di 1 minuto usa più token di uno di 5 secondi. LLaVA-OneVision fissa il budget e fa scalare il pooling. Funzionano entrambi; scambiano configurabilità con prevedibilità.

```figure
l5-onevision-budget
```

## Usalo

`code/main.py` è un planner di curriculum e budget per un VLM in stile OneVision. Dati un budget di token per campione e un mix di scenari target (diciamo 40% immagine singola, 30% multi-immagine, 30% video), il codice:

- Alloca risoluzione, fattore di pooling e frame per scenario.
- Verifica che ogni scenario rientri nel budget condiviso.
- Riporta il numero atteso di token, i FLOP dell'LLM e quali scenari sono sotto-tokenizzati.
- Stampa uno schedule di addestramento stage per stage.

Usalo per pianificare un fine-tuning OneVision o per verificare il costo per richiesta del deploy di un VLM.

## Mettilo in produzione

Questa lezione produce `outputs/skill-onevision-budget-planner.md`. Dati una distribuzione di compiti target e un budget per campione, emette il fattore AnyRes, il pooling per frame, il numero di frame video e i pesi degli stage del curriculum. Usalo ogni volta che addestri o fai fine-tuning di un VLM a scenario unificato.

## Esercizi

1. Il tuo prodotto supporta 80% immagine singola, 10% multi-immagine (2-4 immagini), 10% video (8-16 frame). Progetta il budget di token. Dove metteresti il budget extra che risparmi non facendo multi-immagine pesante?

2. Leggi LLaVA-OneVision Sezione 4.3 (capacità emergenti). Proponi una quarta abilità emergente che il curriculum probabilmente sbloccherebbe ma che il paper non ha riportato.

3. Scambia l'ordine del curriculum: addestra prima il multi-immagine, poi l'immagine singola, poi il video. Prevedi quali benchmark peggiorano e perché.

4. Il paper riporta benchmark video addestrati su soli 8 frame per campione. Questo generalizza a video di 30 secondi in inferenza? Che cosa si rompe per primo, il budget di token o il ragionamento temporale?

5. Il pooling bilineare di patch 24x24 a 12x12 è una riduzione 2x per dimensione, quindi 4x meno token. Implementa il pooling in Python stdlib e verifica che la media su ogni blocco 2x2 coincida con l'output bilineare.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Scenario OneVision | "Immagine singola, multi-immagine o video" | Una delle tre forme di input che il VLM unificato gestisce; il budget resta bilanciato tra di esse |
| Budget di token | "Quanti token per campione" | Totale dei token visivi che l'LLM vede per campione di addestramento / inferenza, al massimo circa da 6k a 9k in LLaVA-OneVision |
| Curriculum | "Ordine di addestramento" | Ordinamento degli stage (immagine singola → multi-immagine → video) scelto per il trasferimento emergente |
| Pooling bilineare | "Riduzione dei token" | Applicare l'interpolazione bilineare alla griglia di patch (2D) per ridurre il numero di token preservando la località |
| Abilità emergente | "Non addestrata, funziona lo stesso" | Capacità che compare in inferenza senza dati di addestramento corrispondenti, per effetto della composizione del curriculum |
| AnyRes-k | "Configurazione a k tile" | k sotto-tile a risoluzione fissa più una miniatura, tipicamente $k \in \lbrace 4, 9 \rbrace$ |
| Trasferimento tra compiti | "Generalizzazione tra scenari" | Abilità apprese su immagine singola che si applicano al video (e viceversa) grazie al backbone condiviso |

## Letture consigliate

- [Li et al. — LLaVA-OneVision (arXiv:2408.03326)](https://arxiv.org/abs/2408.03326)
- [LLaVA-OneVision-1.5: Fully Open Framework (arXiv:2509.23661)](https://arxiv.org/abs/2509.23661)
- [Lin et al. — Video-LLaVA (arXiv:2311.10122)](https://arxiv.org/abs/2311.10122)
- [Lin et al. — VILA (arXiv:2312.07533)](https://arxiv.org/abs/2312.07533)
- [Wang et al. — Qwen2-VL (arXiv:2409.12191)](https://arxiv.org/abs/2409.12191)
