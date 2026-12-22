# Janus-Pro: encoder disaccoppiati per modelli multimodali unificati

> I modelli multimodali unificati hanno una tensione inevitabile. La comprensione vuole feature semantiche: vettori in uscita da SigLIP o DINOv2, ricchi di informazione a livello di concetto. La generazione vuole codici adatti alla ricostruzione: token VQ che si ricompongono in pixel nitidi. I due obiettivi non sono compatibili in un solo encoder. Janus (DeepSeek, ottobre 2024) e Janus-Pro (DeepSeek, gennaio 2025) sostengono che la soluzione sia smettere di provarci: disaccoppiare i due encoder. Il corpo del transformer è condiviso tra i task, ma la comprensione passa da SigLIP e la generazione da un tokenizer VQ. A 7B, Janus-Pro batte DALL-E 3 su GenEval pur eguagliando LLaVA su MMMU. Questa lezione spiega perché due encoder funzionano dove uno solo fallisce.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, dual-encoder routing + shared-body signal)
**Prerequisites:** Phase 12 · 13 (Transfusion), Phase 12 · 14 (Show-o)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Spiegare perché un singolo encoder condiviso compromette la qualità della comprensione o quella della generazione.
- Descrivere il routing di Janus-Pro: feature SigLIP lato input per la comprensione, token VQ sia in input sia in output per la generazione.
- Ripercorrere lo scaling del mix di dati che fa riuscire Janus-Pro dove Janus non c'era riuscito.
- Confrontare le architetture disaccoppiata (Janus-Pro), accoppiata-continua (Transfusion) e accoppiata-discreta (Show-o).

## Il problema

I modelli unificati condividono un corpo transformer tra comprensione e generazione. I tentativi precedenti (Chameleon, Show-o, Transfusion) usano tutti un unico tokenizer visivo per entrambe le direzioni. Il tokenizer è un compromesso:

- Ottimizzato per la ricostruzione (generazione): il VQ-VAE cattura il dettaglio fine dei pixel ma produce token con scarsa coerenza semantica.
- Ottimizzato per la semantica (comprensione): gli embedding SigLIP raggruppano le immagini di "gatto" vicino ai token "gatto" ma non permettono una buona ricostruzione.

Show-o e Transfusion pagano questo prezzo con un calo di qualità visibile in una delle due direzioni. Janus-Pro si chiede: perché imporre un solo tokenizer quando i task hanno esigenze diverse?

## Il concetto

### Codifica visiva disaccoppiata

L'architettura di Janus-Pro separa i due encoder:

- Percorso di comprensione. Immagine in ingresso → SigLIP-SO400m → MLP a 2 layer → corpo del transformer.
- Percorso di generazione. Immagine in ingresso (se si condiziona su un'immagine esistente) → tokenizer VQ → ID dei token → corpo del transformer.
- Generazione in uscita. Token di immagine predetti dal transformer → decoder VQ → pixel.

Il corpo del transformer è condiviso. Tutto ciò che sta a monte e a valle del corpo è specifico per il task.

Gli input si distinguono dal formato del prompt: un tag `<understand>` instrada attraverso SigLIP; `<generate>` instrada attraverso VQ. Oppure l'instradamento è implicito nel task.

### Perché funziona

La loss di comprensione riceve le feature SigLIP, che il pretraining in stile CLIP ha ottimizzato per la similarità semantica. I benchmark di percezione del modello migliorano rispetto a Show-o / Transfusion perché le feature in ingresso sono più adatte al task.

La loss di generazione riceve i token VQ, che un tokenizer ha ottimizzato per la ricostruzione. La qualità delle immagini migliora rispetto a Show-o perché i codici VQ si ricompongono in pixel in modo pulito.

Il corpo transformer condiviso vede due distribuzioni di input (SigLIP e VQ) e impara a lavorare con entrambe. La tesi: con abbastanza dati e abbastanza parametri, il corpo assorbe il cambio di modalità.

### Scaling dei dati: Janus contro Janus-Pro

Janus (originale, arXiv 2410.13848) ha introdotto il disaccoppiamento ma su piccola scala (1.3B parametri, dati limitati). Janus-Pro (arXiv 2501.17811) ha scalato:

- 7B parametri (contro 1.3B).
- 90M coppie immagine-testo per lo stadio 1 (allineamento), rispetto a 72M.
- 72M per lo stadio 2 (unificato), rispetto a 26M.
- Aggiunti 200k campioni di istruzioni per la generazione di immagini per lo stadio 3.

Il risultato: Janus-Pro-7B eguaglia LLaVA su MMMU (60.3 contro ~58) e batte DALL-E 3 su GenEval (0.80 contro 0.67). Un solo modello aperto, competitivo su entrambi i lati dello spettro unificato.

### JanusFlow: la variante con rectified flow

JanusFlow (arXiv 2411.07975) sostituisce il percorso di generazione VQ con uno a rectified flow (continuo). La divisione diventa SigLIP per la comprensione + rectified flow per la generazione. I limiti di qualità si alzano ancora. L'architettura resta a encoder disaccoppiati e corpo condiviso.

### Il compito del corpo condiviso

Il corpo del transformer elabora una sequenza unificata, ma con due distribuzioni di input. Il suo compito è:

- Per la comprensione: consumare feature SigLIP + token di testo → emettere testo in modo autoregressivo.
- Per la generazione: consumare token di testo + (facoltativamente) token VQ di immagine → emettere token VQ di immagine in modo autoregressivo.

Il corpo non ha pesi specifici per modalità in ogni blocco. È il transformer da testo che ti aspetteresti dentro Qwen o Llama, più i due adattatori di input.

Questo significa, ed è interessante, che il corpo di Janus-Pro può essere inizializzato da un LLM preaddestrato. Janus-Pro infatti si inizializza da DeepSeek-MoE-7B. La scelta conta: l'LLM porta capacità di ragionamento che i modelli unificati addestrati da zero faticano a raggiungere.

### Confronto con InternVL-U

InternVL-U (Lezione 12.10) è il seguito del 2026. Combina:

- Pretraining multimodale nativo (backbone InternVL3).
- Routing a encoder disaccoppiati (SigLIP in ingresso, head VQ + diffusione in uscita).
- Comprensione + generazione + editing unificati.

InternVL-U assorbe la scelta architetturale di Janus-Pro in un framework più ampio. L'idea degli encoder disaccoppiati è ormai lo standard per i modelli unificati su larga scala.

### Limiti

Gli encoder disaccoppiati aggiungono complessità architetturale. Due tokenizer da addestrare, due percorsi di input da mantenere, due insiemi di modalità di guasto. Per i prodotti che non hanno bisogno di generazione, Janus-Pro è sovradimensionato: scegli un modello di comprensione della famiglia LLaVA.

Per i prodotti che non hanno bisogno di comprensione, Janus-Pro è sovraqualificato: scegli un modello Stable Diffusion 3 / Flux.

Per i prodotti che hanno bisogno di entrambe, Janus-Pro è oggi l'architettura aperta di riferimento.

```figure
l5-janus-decouple
```

## Usalo

`code/main.py` simula il routing di Janus-Pro:

- Due encoder finti: uno in stile SigLIP (produce vettori semantici a 256 dimensioni) e uno in stile VQ (produce codici interi).
- Un router di prompt che sceglie l'encoder in base a un tag di task.
- Un corpo condiviso (segnaposto) che elabora sequenze di token indipendentemente da quale encoder le abbia prodotte.
- Un passaggio dallo stadio 1 (allineamento) allo stadio 3 (instruction tuning) con uno schedule di campionamento pesato.

Stampa i percorsi instradati per 3 esempi: QA su immagine, T2I, editing di immagini.

## Mettilo in produzione

Questa lezione produce `outputs/skill-decoupled-encoder-picker.md`. Dato un prodotto che vuole generazione + comprensione unificate a una qualità quasi di frontiera, sceglie tra Janus-Pro, JanusFlow o InternVL-U con una raccomandazione concreta sulla scala dei dati.

## Esercizi

1. Janus-Pro-7B batte DALL-E 3 su GenEval. Spiega perché un modello aperto da 7B può eguagliare un modello proprietario di frontiera sulla generazione ma non sulla comprensione.

2. Implementa una funzione di router: dato il testo di un prompt, classificalo come `understand` o `generate`. Come gestisci i prompt ambigui come "descrivi e poi disegna uno schizzo"?

3. JanusFlow sostituisce il percorso VQ con il rectified flow. Cosa produce ora in uscita il corpo del transformer e cosa cambia nella loss?

4. Proponi un quarto task che l'architettura di Janus-Pro potrebbe gestire con un ulteriore encoder disaccoppiato. Esempi: segmentazione di immagini (stile DINO), profondità (stile MiDaS).

5. Leggi la Sezione 4.2 di Janus-Pro sullo scaling dei dati. Quale stadio di dati contribuisce di più al miglioramento della qualità T2I rispetto a Janus?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Codifica disaccoppiata | "Due encoder visivi" | Un tokenizer o encoder separato per direzione: semantico per la comprensione, di ricostruzione per la generazione |
| Corpo condiviso | "Un solo transformer" | Un unico transformer elabora l'output di entrambi gli encoder; nessun peso specifico per modalità |
| SigLIP per la comprensione | "Feature semantiche" | Vision tower della famiglia CLIP che fornisce feature concettuali ricche ma una ricostruzione scarsa |
| VQ per la generazione | "Codici di ricostruzione" | Token quantizzati vettorialmente che si decodificano in pixel in modo pulito |
| JanusFlow | "Variante rectified flow" | Janus-Pro con una head di generazione a flow matching continuo al posto del VQ |
| Tag di routing | "Tag di task" | Marcatore nel prompt (`<understand>` / `<generate>`) che sceglie l'encoder di input |

## Letture consigliate

- [Wu et al. — Janus (arXiv:2410.13848)](https://arxiv.org/abs/2410.13848)
- [Chen et al. — Janus-Pro (arXiv:2501.17811)](https://arxiv.org/abs/2501.17811)
- [Ma et al. — JanusFlow (arXiv:2411.07975)](https://arxiv.org/abs/2411.07975)
- [InternVL-U (arXiv:2603.09877)](https://arxiv.org/abs/2603.09877)
- [Dong et al. — DreamLLM (arXiv:2309.11499)](https://arxiv.org/abs/2309.11499)
