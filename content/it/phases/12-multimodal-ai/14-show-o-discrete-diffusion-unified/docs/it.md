# Show-o e i modelli unificati a diffusione discreta

> Transfusion mescola rappresentazioni continue e discrete. Show-o (Xie et al., agosto 2024) fa il contrario: i token di testo usano la predizione causale del token successivo, i token di immagine usano la diffusione discreta mascherata nello spirito di MaskGIT. Entrambi convivono in un unico transformer con una maschera di attenzione ibrida. Il risultato unifica VQA, text-to-image, inpainting e generazione multimodale mista su un solo backbone, un tokenizer per modalità e una sola formulazione della loss (la predizione del token successivo estesa alla predizione mascherata). Questa lezione percorre il design di Show-o, spiega perché la diffusione discreta mascherata è un generatore di immagini parallelo e in pochi passi, e lo confronta con Transfusion ed Emu3.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, masked-discrete-diffusion sampler)
**Prerequisites:** Phase 12 · 13 (Transfusion)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Spiegare la diffusione discreta mascherata: lo schedule che maschera i token in modo uniforme e poi chiede al transformer di recuperarli.
- Confrontare la decodifica parallela delle immagini (Show-o, MaskGIT) con quella autoregressiva (Chameleon, Emu3) in termini di velocità e qualità.
- Nominare i quattro task che Show-o gestisce in un solo checkpoint: generazione di testo, VQA, T2I, inpainting di immagini.
- Scegliere uno schedule di mascheramento (cosine, lineare, troncato) e ragionare sul suo effetto sulla qualità dei campioni.

## Il problema

L'addestramento a due loss di Transfusion funziona, ma ha dinamiche più delicate: la loss di diffusione continua vive su una scala numerica diversa da quella della loss NTP discreta. Bilanciare i pesi delle loss richiede una ricerca di iperparametri. L'architettura è efficace ma complessa.

La risposta di Show-o: tenere discrete entrambe le modalità (come Chameleon), ma generare le immagini in parallelo tramite diffusione discreta mascherata invece che in sequenza. L'obiettivo di addestramento diventa una singola predizione di token mascherati, che generalizza in modo naturale la predizione del token successivo.

## Il concetto

### Diffusione discreta mascherata (MaskGIT)

Il trucco originale di Chang et al. (2022), MaskGIT, è elegante. Si parte da un'immagine completamente mascherata (ogni token è l'id speciale `<MASK>`). A ogni passo si predicono in parallelo tutti i token mascherati, poi si tengono le K predizioni più sicure e si rimascherano le altre. Dopo ~8-16 iterazioni tutti i token sono riempiti. Lo schedule che dice quanti token smascherare a ogni passo va calibrato: gli schedule cosine funzionano bene.

L'addestramento è semplice: campiona un rapporto di mascheramento uniformemente in [0, 1], applicalo ai token VQ dell'immagine e addestra il transformer a recuperare quelli mascherati. È esattamente ciò che BERT faceva per il testo, scalato alla generazione di immagini.

### Show-o: un transformer, maschera ibrida

Show-o inserisce MaskGIT dentro un transformer da modello linguistico causale. La maschera di attenzione è:

- Token di testo: causale (LLM standard).
- Token di immagine: completamente bidirezionale all'interno del blocco immagine (così i token mascherati possono vedere ogni altro token dell'immagine durante la predizione).
- Text-to-image: il testo attende alle immagini precedenti, l'immagine attende al testo precedente.

L'addestramento alterna:
1. NTP standard su sequenze di testo.
2. Campioni T2I: testo → immagine con token di immagine mascherati, loss di predizione dei token mascherati.
3. Campioni VQA: immagine → testo con token di testo mascherati (in pratica solo NTP).

La loss unificata è la cross-entropy sui token `<MASK>`, che copre sia l'NTP del testo (solo l'ultimo token è "mascherato") sia la diffusione mascherata delle immagini (è mascherato un sottoinsieme casuale).

### Campionamento parallelo

Show-o genera un'immagine in ~16 passi invece di ~1000 (autoregressivo per token) o ~20 (diffusione). A ogni passo predice tutti i token mascherati in parallelo, conferma i K più sicuri e ripete.

Confronto:
- Chameleon / Emu3 (autoregressivi sui token): N_tokens forward pass, tipicamente 1024-4096 per immagine.
- Transfusion (diffusione continua): ~20 passi, ognuno un pass completo del transformer.
- Show-o (diffusione discreta mascherata): ~16 passi, ognuno un pass completo del transformer.

Show-o è più veloce di Chameleon a parità di scala dei modelli e in pratica eguaglia il numero di passi di Transfusion con un costo per passo inferiore (logit su vocabolario discreto contro loss MSE continua).

### Task in un solo checkpoint

In inferenza Show-o supporta quattro task, selezionati dal formato del prompt:

- Generazione di testo: output testuale autoregressivo standard.
- VQA: immagine in ingresso, testo in uscita.
- T2I: testo in ingresso, immagine in uscita tramite diffusione discreta mascherata.
- Inpainting: immagine con alcuni token mascherati, da riempire.

La capacità di inpainting arriva gratis dall'addestramento a predizione mascherata. Maschera una regione della griglia di token VQ, fornisci il resto più un prompt di testo e predici i token mascherati.

### Schedule di mascheramento

Lo schedule che stabilisce quanti token smascherare a ogni passo determina la qualità. Show-o raccomanda il cosine:

```math
\text{mask\_ratio}(t) = \cos\left(\frac{\pi t}{2T}\right) \qquad t = 0, \ldots, T
```

Al passo 0 tutti i token sono mascherati (rapporto 1.0). Al passo $T$ nessuno lo è. Il cosine concentra la massa sui rapporti intermedi, dove la predizione è più informativa. Anche gli schedule lineari funzionano, ma raggiungono prima un plateau.

### Show-o2

Show-o2 (seguito del 2025, arXiv 2506.15564) fa scalare Show-o: base LLM più grande, tokenizer migliore, schedule di mascheramento migliorato. Stesso schema architetturale.

### Dove si colloca Show-o

Nella tassonomia del 2026:

- Token discreti + NTP: Chameleon, Emu3. Semplici ma con inferenza lenta.
- Token discreti + diffusione mascherata: Show-o, MaskGIT, LlamaGen, Muse. Campionamento parallelo, ancora con perdita dovuta al tokenizer.
- Continuo + diffusione: Transfusion, MMDiT, DiT. Qualità massima, addestramento più complesso.
- Continuo + flow matching in un VLM: JanusFlow, InternVL-U. I più recenti.

Scegli in base al task: Show-o quando vuoi T2I + inpainting + VQA in un unico modello aperto con velocità ragionevole; Transfusion quando la qualità è fondamentale e puoi permetterti l'impianto a due loss.

```figure
masked-diffusion-unmask
```

## Usalo

`code/main.py` simula il campionamento di Show-o:

- Una griglia giocattolo di 16 token VQ.
- Un "transformer" finto che predice i logit in base a un prompt e ai token attualmente smascherati.
- Campionamento mascherato parallelo su 8 passi con schedule cosine.
- Stampa gli stati intermedi (l'evoluzione del pattern di maschera) e i token finali.

Eseguilo e guarda la maschera dissolversi passo dopo passo.

## Mettilo in produzione

Questa lezione produce `outputs/skill-unified-gen-model-picker.md`. Dato un prodotto che richiede sia comprensione (VQA, captioning) sia generazione (T2I, inpainting) con il vincolo dei pesi aperti, sceglie tra la famiglia Show-o, la famiglia Transfusion/MMDiT e la famiglia Emu3 / Chameleon, con compromessi concreti.

## Esercizi

1. La diffusione discreta mascherata campiona in ~16 passi. Perché non in 1? Cosa si rompe se smascheri tutto al passo 0?

2. L'inpainting è gratis con la diffusione mascherata. Proponi un caso d'uso di prodotto (reale o ipotetico) in cui l'inpainting di Show-o batte un modello specialistico.

3. Schedule cosine contro schedule lineare: traccia il numero di token smascherati per passo con T=8. Quale è più bilanciato?

4. Un'immagine Show-o 512x512 è di 1024 token. Con vocabolario $K=16384$, il modello emette $1024 \cdot \log_2(16384) = 14{,}336$ bit (~1.75 KiB) di dati. Stable Diffusion produce 512*512*24 bit = 6,291,456 bit (~768 KiB) di pixel grezzi. Qual è il rapporto di compressione e quale qualità si compra?

5. Leggi LlamaGen (arXiv:2406.06525). In cosa il modello di immagini autoregressivo condizionato per classe di LlamaGen differisce dall'approccio mascherato di Show-o?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Diffusione discreta mascherata | "Stile MaskGIT" | Addestramento a predire token mascherati; in inferenza si smascherano iterativamente le predizioni più sicure |
| Schedule cosine | "Schedule di smascheramento" | Decadimento del rapporto di maschera lungo i passi di inferenza; concentra la crescita della confidenza nella fascia intermedia |
| Decodifica parallela | "Tutti i token insieme" | Ogni passo predice l'intera sequenza di token mascherati in un solo forward pass, poi conferma i top-K |
| Attenzione ibrida | "Causale + bidirezionale" | Maschera causale sui token di testo e bidirezionale dentro i blocchi di immagine |
| Inpainting | "Generazione per riempimento" | Condizionarsi su un'immagine con alcuni token mascherati e predire quelli mancanti; gratis dall'obiettivo di addestramento |
| Tasso di conferma | "Top-K per passo" | Quanti token vengono dichiarati "finiti" a ogni iterazione; controlla il compromesso tra costo di inferenza e qualità |

## Letture consigliate

- [Xie et al. — Show-o (arXiv:2408.12528)](https://arxiv.org/abs/2408.12528)
- [Show-o2 (arXiv:2506.15564)](https://arxiv.org/abs/2506.15564)
- [Chang et al. — MaskGIT (arXiv:2202.04200)](https://arxiv.org/abs/2202.04200)
- [Sun et al. — LlamaGen (arXiv:2406.06525)](https://arxiv.org/abs/2406.06525)
- [Chang et al. — Muse (arXiv:2301.00704)](https://arxiv.org/abs/2301.00704)
