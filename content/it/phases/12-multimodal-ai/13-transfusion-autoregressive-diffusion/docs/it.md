# Transfusion: testo autoregressivo + immagine a diffusione in un solo transformer

> Chameleon ed Emu3 hanno puntato tutto sui token discreti. Funzionano, ma il collo di bottiglia della quantizzazione si vede: la qualità delle immagini si ferma sotto quella dei modelli di diffusione nello spazio continuo. Transfusion (Meta, Zhou et al., agosto 2024) fa la scommessa opposta: tiene le immagini continue, elimina del tutto il VQ-VAE e addestra un solo transformer con due loss. I token di testo ricevono la predizione del token successivo. Le patch di immagine ricevono una loss di flow matching / diffusione. Entrambi gli obiettivi ottimizzano gli stessi pesi. L'architettura alla base di Stable Diffusion 3 (MMDiT) è un parente stretto. Questa lezione legge la tesi di Transfusion, costruisce un trainer giocattolo a due loss e segue la maschera di attenzione che permette a un solo transformer di fare entrambi i lavori.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, two-loss trainer on MNIST-scale toy)
**Prerequisites:** Phase 12 · 11 (Chameleon), Phase 8 (Generative AI)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Collegare un transformer che esegue due loss (NTP sui token di testo, MSE di diffusione sulle patch di immagine) su un unico backbone.
- Spiegare perché l'attenzione bidirezionale tra le patch di immagine più l'attenzione causale sui token di testo è la scelta giusta di maschera.
- Confrontare lo stile Transfusion (immagini continue, loss di diffusione) con lo stile Chameleon (immagini discrete, NTP) su calcolo, qualità e complessità del codice.
- Nominare il contributo di MMDiT: pesi specifici per modalità in ogni blocco, attenzione congiunta nel flusso residuo.

## Il problema

Il dibattito tra token di immagine discreti e continui è più vecchio degli LLM. Le rappresentazioni continue (pixel grezzi, latenti VAE) conservano il dettaglio. I token discreti (indici VQ) si adattano al vocabolario nativo del transformer ma perdono dettaglio nel passo di quantizzazione.

Chameleon / Emu3 hanno scelto il discreto: una loss, una architettura, ma fedeltà dell'immagine limitata dalla qualità del tokenizer.

I modelli di diffusione hanno scelto il continuo: qualità d'immagine eccezionale, ma un modello separato dall'LLM, ingegneria complessa dello schedule del rumore e nessuna integrazione pulita con la generazione di testo.

Transfusion si chiede: possiamo avere entrambe le cose? Tenere le immagini continue, addestrare comunque un solo modello, usare due loss cucite in un unico passo di gradiente.

## Il concetto

### L'architettura a due loss

Un singolo transformer decoder-only elabora una sequenza che contiene:

- Token di testo (discreti, dal vocabolario BPE).
- Patch di immagine (continue, blocchi di pixel 16x16 proiettati nella dimensione nascosta con un embedding lineare, come l'input di un encoder ViT).
- Tag `<image>` e `</image>` che segnano dove vivono le patch continue.

Il forward pass gira una volta. La loss sceglie una di due head per ogni token:

- Per i token di testo: cross-entropy standard sulla head dei logit del vocabolario.
- Per le patch di immagine: loss di diffusione sulle patch continue, cioè predire il rumore che è stato aggiunto a ogni patch.

Il gradiente fluisce attraverso il corpo condiviso del transformer. Entrambe le loss migliorano contemporaneamente i pesi condivisi.

### Maschera di attenzione: testo causale + immagine bidirezionale

I token di testo devono essere causali: non puoi lasciare che un token di testo faccia attenzione al testo futuro, altrimenti il teacher forcing si rompe. Le patch di immagine, invece, rappresentano un'istantanea; devono fare attenzione le une alle altre in modo bidirezionale all'interno dello stesso blocco di immagine.

La maschera:

```
M[i, j] = 1 if:
  (i is text and j is text and j <= i)   # causal for text
  OR (i is image and j is image and same_image_block(i, j))   # bidirectional within image
  OR (i is text and j is image and j < i)   # text attends to images that closed before it
  OR (i is image and j is text and j < i_image_start)   # image attends to preceding text
```

Implementata come maschera a blocchi triangolari in addestramento e in inferenza.

### Loss di diffusione dentro il transformer

La loss di diffusione è standard: si aggiunge rumore a una patch di immagine e si chiede al modello di predire il rumore (o, in modo equivalente, la patch pulita). La versione di Transfusion usa il flow matching: predire il campo di velocità dal rumoroso al pulito.

Durante l'addestramento:
1. Per ogni patch di immagine $x_0$, campiona un timestep casuale $t$.
2. Campiona il rumore $\epsilon$, calcola $x_t = (1-t) \cdot x_0 + t \cdot \epsilon$ (interpolazione lineare per il flow matching).
3. Il transformer predice $v_\theta(x_t, t)$; $\text{loss} = \mathop{\mathrm{MSE}}(v_\theta(x_t, t), \epsilon - x_0)$.
4. Backprop insieme alle loss NTP del testo della stessa sequenza.

In inferenza, la generazione è:
- Token di testo: campionamento autoregressivo standard.
- Patch di immagine: ciclo di campionamento a diffusione (10-30 step tipici) condizionato sui token di testo precedenti.

### MMDiT: la variante di Stable Diffusion 3

Stable Diffusion 3 (Esser et al., marzo 2024) ha rilasciato MMDiT (Multimodal Diffusion Transformer) più o meno nello stesso periodo di Transfusion. Le architetture sono sorelle.

Le differenze chiave di MMDiT:

- Pesi specifici per modalità in ogni blocco. Ogni blocco di transformer ha pesi Q, K, V e MLP separati per i token di testo e le patch di immagine. L'attenzione è congiunta (cross-modalità); tutto il resto è specifico per modalità.
- Addestramento a rectified flow. Una variante specifica di flow matching con campionamento noto e matematica più semplice del DDPM.
- Scala. MMDiT è il backbone di SD3 (varianti da 2B e 8B parametri). Il paper di Transfusion scala fino a 7B.

Entrambi convergono sulla stessa idea di fondo: un transformer esegue NTP sul testo e diffusione sulle rappresentazioni continue delle immagini.

### Perché batte lo stile Chameleon

Il divario di qualità tra diffusione continua e NTP discreto nella generazione di immagini è misurabile. Il paper di Transfusion riporta:

- A 7B parametri, batte un modello in stile Chameleon della stessa dimensione sul FID di 3-5 punti.
- Nessun addestramento del tokenizer richiesto: l'encoder di immagini è più semplice (proiezione lineare nella dimensione nascosta, come il layer di input di un ViT).
- L'inferenza può parallelizzare il denoising delle patch di immagine, a differenza dei token di immagine autoregressivi.

Svantaggio: Transfusion è un modello a doppia loss, e questo rende più delicata la dinamica di addestramento. I pesi delle loss richiedono taratura. Il disallineamento di schedule tra NTP e diffusione può far dominare una delle due head.

### Che cosa sta a valle

Janus-Pro (Lezione 12.15) raffina l'idea di Transfusion disaccoppiando l'encoder visivo per comprensione e generazione, SigLIP per una e VQ per l'altra, condividendo il corpo del transformer. Show-o (Lezione 12.14) sostituisce la diffusione con una diffusione discreta (predizione mascherata). La famiglia della generazione unificata si ramifica rapidamente dopo Transfusion.

I modelli di produzione chiusi che emettono immagini in modo nativo potrebbero usare qualche discendente di questa famiglia, ma le loro architetture non sono pubblicate, quindi considera ogni affermazione del genere una congettura.

```figure
cfg-guidance-scale
```

## Usalo

`code/main.py` costruisce un Transfusion giocattolo su un minuscolo problema in stile MNIST:

- Le didascalie di testo sono brevi sequenze di interi che descrivono una cifra (0-9).
- Le immagini sono griglie 4x4 di byte.
- Una coppia di proiezioni lineari a pesi condivisi fa da sostituto del transformer; loss NTP sul testo, loss MSE sulle patch rumorose.
- Il ciclo di addestramento alterna le due loss, la maschera di attenzione è esplicita.
- Una demo della maschera stampa il pattern di attenzione a blocchi triangolari per una sequenza testo, immagine, testo. La generazione non viene eseguita: un vero campionatore decodificherebbe il testo token per token, poi farebbe il denoising delle patch di immagine in molti step, come contano gli esercizi qui sotto.

Il transformer è un giocattolo. L'impianto a due loss, la costruzione della maschera di attenzione e il ciclo di inferenza sono gli artefatti reali.

## Mettilo in produzione

Questa lezione produce `outputs/skill-two-loss-trainer-designer.md`. Dato un nuovo compito di addestramento multimodale (testo + immagine, testo + audio, testo + video), progetta lo schedule a due loss (pesi delle loss, forma della maschera, blocchi condivisi o specifici per modalità) e segnala i rischi di implementazione.

## Esercizi

1. Un modello in stile Transfusion si addestra con il 70% di token di testo e il 30% di patch di immagine. La loss di diffusione dell'immagine è circa 10x la loss NTP del testo in magnitudine. Quali pesi delle loss le bilanciano?

2. Implementa la maschera a blocchi triangolari per la sequenza: `[T, T, <image>, P, P, P, P, </image>, T]`. Segna ogni voce con 0 o 1.

3. MMDiT ha pesi QKV specifici per modalità. Quale overhead di parametri aggiunge rispetto al transformer completamente condiviso di Transfusion? A 7B parametri, ne vale la pena?

4. Generazione: dato un prompt di testo, il modello esegue NTP per 50 token, poi incontra `<image>`, poi esegue la diffusione su 256 patch in 20 step di denoising. Quanti forward pass in totale?

5. Leggi la Sezione 3 del paper di SD3. Descrivi il rectified flow e perché converge in meno step di inferenza del DDPM.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Addestramento a due loss | "NTP + diffusione" | Un singolo transformer ottimizza sia la cross-entropy sui token di testo sia l'MSE sulle patch di immagine continue nello stesso passo di gradiente |
| Flow matching | "Rectified flow" | Variante della diffusione che predice un campo di velocità dal rumore ai dati puliti; matematica più semplice del DDPM |
| MMDiT | "DiT multimodale" | Architettura di Stable Diffusion 3: attenzione congiunta, MLP e norm specifici per modalità |
| Maschera a blocchi triangolari | "Testo causale + immagine bidirezionale" | Maschera di attenzione causale sul testo ma bidirezionale all'interno delle regioni di immagine |
| Rappresentazione continua dell'immagine | "Senza VQ" | Patch di immagine come vettori a valori reali, non indici interi di codebook |
| Predizione della velocità | "v-parameterization" | L'output della rete è il campo di velocità tra rumore e dati, non il rumore stesso |

## Letture consigliate

- [Zhou et al. — Transfusion (arXiv:2408.11039)](https://arxiv.org/abs/2408.11039)
- [Esser et al. — Stable Diffusion 3 / MMDiT (arXiv:2403.03206)](https://arxiv.org/abs/2403.03206)
- [Peebles & Xie — DiT (arXiv:2212.09748)](https://arxiv.org/abs/2212.09748)
- [Zhao et al. — MonoFormer (arXiv:2409.16280)](https://arxiv.org/abs/2409.16280)
- [Xie et al. — Show-o (arXiv:2408.12528)](https://arxiv.org/abs/2408.12528)
