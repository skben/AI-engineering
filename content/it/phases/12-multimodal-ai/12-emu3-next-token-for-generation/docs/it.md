# Emu3: predizione del token successivo per la generazione di immagini e video

> Emu3 di BAAI (Wang et al., settembre 2024) è il risultato del 2024 che avrebbe dovuto chiudere il dibattito tra diffusione e autoregressione. Un singolo transformer decoder-only in stile Llama, addestrato solo con l'obiettivo di predizione del token successivo, su un vocabolario unificato di testo + token di immagine VQ + token di video VQ 3D, batte SDXL nella generazione di immagini e LLaVA-1.6 nella percezione. Nessuna loss CLIP. Nessuno schedule di diffusione. Il classifier-free guidance si usa in inferenza per la qualità, ma l'obiettivo di addestramento di base è la predizione del token successivo con teacher forcing. Pubblicato su Nature. Questa lezione legge la tesi di Emu3, cioè che un tokenizer migliore più la scala è tutto ciò che serve, e la mette a confronto con gli approcci a diffusione.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, 3D video tokenizer math + autoregressive sampler skeleton)
**Prerequisites:** Phase 12 · 11 (Chameleon)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Spiegare perché l'obiettivo a singola loss di next-token di Emu3 funziona nonostante la convinzione di lunga data che la diffusione sia necessaria per la qualità delle immagini.
- Descrivere il tokenizer video 3D: com'è fatto un codebook VQ spazio-temporale, perché le patch coprono il tempo.
- Confrontare Emu3 con Stable Diffusion XL su (calcolo di addestramento, costo di inferenza, tetto di qualità).
- Nominare i tre ruoli che lo stesso modello Emu3 svolge: Emu3-Gen (generazione di immagini), Emu3-Chat (percezione), Emu3-Stage2 (generazione di video).

## Il problema

La saggezza convenzionale fino al 2024: la generazione di immagini richiede la diffusione. L'argomento: i token di immagine discreti perdono troppa informazione per ricostruire il dettaglio, e il campionamento autoregressivo accumula errore su migliaia di token. Stable Diffusion, DALL-E 3, Imagen, Midjourney usano tutti qualche forma di diffusione. Chameleon (Lezione 12.11) ha smentito in parte questo su piccola scala ma non ha eguagliato SDXL in qualità.

Emu3 ha attaccato l'argomento di petto. La tesi: tokenizer visivo migliore + scala sufficiente + loss di next-token = generazione di immagini che batte la diffusione, nello stesso modello che fa anche percezione.

La scommessa era controversa quando è stata pubblicata. Due anni dopo, la famiglia open-source della generazione unificata (Emu3, Show-o, Janus-Pro, Transfusion) è il percorso predefinito per la ricerca; i modelli di frontiera in produzione sembrano usarne qualche variante.

## Il concetto

### Il tokenizer di Emu3

L'ingrediente chiave è il tokenizer visivo. Emu3 addestra un tokenizer personalizzato di classe IBQ (Inverse Bottleneck Quantizer, famiglia SBER-MoVQGAN) con riduzione di risoluzione 8x8 per token. Un'immagine 512x512 diventa 64x64 = 4096 token con dimensione del codebook 32768.

È più grande dei 1024 token per 512x512 di Chameleon con K=8192 su entrambi gli assi: quattro volte i token e un codebook quattro volte più grande. La capacità in più compra qualità di ricostruzione. La metrica chiave: PSNR di ricostruzione a 30.5 dB, competitivo con lo spazio latente continuo di Stable Diffusion a 32 dB.

Per il video: un tokenizer VQ 3D codifica una patch spazio-temporale (4 frame x 8x8 pixel) in un solo intero. Una clip di 4 s a 8 FPS ha 32 frame; a 256x256 con riduzione spaziale 8x e temporale 4x, il numero di token è (256/8) * (256/8) * (32/4) = 32 * 32 * 8 = 8.192 token.

La qualità del tokenizer è il tetto. Il contributo di Emu3 è in parte "abbiamo addestrato un tokenizer molto buono".

### Addestramento a singola loss

Emu3 usa un solo obiettivo: predizione del token successivo su un vocabolario condiviso tra token di testo, token di immagine 2D e token di video 3D. Durante l'addestramento i pesi sono moltiplicati per fattori specifici della modalità per bilanciare il contributo, ma la funzione di loss è identica.

Si addestra su un mix di:
- Generazione di immagini: `<text caption> <image> image_tokens </image>`
- Percezione di immagini: `<image> image_tokens </image> <question> text_tokens`
- Generazione di video: `<text caption> <video> video_tokens </video>`
- Percezione di video: analoga.
- Solo testo: NTP standard.

Il modello impara quando emettere token di immagine o di testo dalla distribuzione dei dati. La generazione emerge dal modello che predice token di immagine dopo il tag `<image>`.

### Classifier-free guidance e temperatura

La generazione autoregressiva di immagini migliora molto con il classifier-free guidance (CFG) in inferenza. Emu3 lo usa: genera due volte, una con la didascalia completa, una con una didascalia vuota, e mescola i logit con un peso di guidance (tipico 3.0-7.0). È lo stesso trucco CFG che usa la diffusione, preso in prestito per il contesto autoregressivo.

La temperatura conta: troppo alta, artefatti; troppo bassa, mode collapse. La temperatura raccomandata da Emu3 è 1.0 per la percezione, 0.8 per la generazione di immagini.

### Tre ruoli, un solo modello

Emu3 viene rilasciato come tre API funzionalmente distinte ma un solo insieme di pesi:

- Emu3-Gen. Generazione di immagini. Input testo, output token di immagine.
- Emu3-Chat. VQA e captioning. Input immagine (token), output testo.
- Emu3-Stage2. Generazione di video e VQA su video. Input testo o video, output testo o video.

Nessuna head specifica per compito. Solo template di prompt diversi. Stesso checkpoint.

### Benchmark

Dal paper di Emu3 (settembre 2024):

- Generazione di immagini: batte SDXL su FID di MJHQ-30K (5.4 contro 5.6), su GenEval complessivo (0.54 contro 0.55, pareggio statistico) e il composito di Deep-Eval è alla pari.
- Percezione di immagini: resta dietro LLaVA-1.6 su VQAv2 (75.1 contro 81.8) e MMMU (31.6 contro 35.1), ma lo batte su SEED-Bench, OCRBench e ChartQA.
- Generazione di video: qualità di clip da 4 secondi con FVD competitivo rispetto ai modelli dell'era Sora valutati pubblicamente su benchmark.

I numeri non sono sempre vincenti: Emu3 cede un punto qui per guadagnarne uno là, ma l'affermazione "la predizione del token successivo è tutto ciò che serve" è difendibile tra le modalità.

### Costo di calcolo

Emu3 è un modello da 8B parametri. Il paper non pubblica un totale di ore di GPU; come ordine di grandezza, il pretraining di Llama-2-7B ha usato circa 184k ore di GPU A100, circa 21 anni di GPU. Modelli a diffusione come Stable Diffusion 3 si addestrano con budget simili ma richiedono encoder di testo separati e pipeline più complesse.

In inferenza, Emu3 è più lento di SDXL per immagine: 4096 token di immagine a 30 tok/s sono circa 2 minuti per un'immagine 512x512, contro 2-5 secondi per SDXL. Il decoding speculativo e l'ottimizzazione della KV cache restringono il divario ma non lo chiudono. La generazione autoregressiva di immagini è pesante in calcolo; è il compromesso duraturo.

### Perché conta

Il contributo profondo di Emu3 è concettuale. Se la predizione del token successivo scala fino a eguagliare la diffusione nella generazione di immagini, il percorso del modello unificato (una loss, un backbone, qualsiasi modalità) è percorribile. I modelli futuri non hanno bisogno di encoder di testo separati, scheduler di diffusione separati, VAE separati. Un transformer, un tokenizer per modalità, scala.

Show-o, Janus-Pro e InternVL-U costruiscono tutti su questa tesi o la sfidano. I laboratori cinesi (BAAI, DeepSeek) pubblicano in questa direzione in modo più aggressivo dei laboratori statunitensi fino al 2025.

```figure
l5-emu3-next-token
```

## Usalo

`code/main.py` costruisce due pezzi giocattolo:

- Un calcolatore del numero di token per tokenizer VQ 2D contro 3D: dati (risoluzione, patch, clip_length, FPS), calcola il numero di token per immagine contro video.
- Un campionatore autoregressivo di token di immagine con classifier-free guidance e temperatura.

L'implementazione del CFG corrisponde alla ricetta di Emu3: mescola logit condizionati e non condizionati con un peso di guidance.

## Mettilo in produzione

Questa lezione produce `outputs/skill-token-gen-cost-analyzer.md`. Data una specifica di prodotto di generazione (immagine o video, risoluzione target, livello di qualità, budget di latenza), calcola il numero di token, il costo di inferenza e sceglie tra la famiglia Emu3 e la diffusione.

## Esercizi

1. Emu3 produce 4096 token per immagine 512x512 con riduzione 8x8. Calcola l'equivalente per 1024x1024 e 2048x2048. Che cosa succede alla latenza di inferenza?

2. Leggi Emu3 Sezione 3.3 sul tokenizer video. Descrivi la forma della patch VQ 3D e perché copre 4 frame x 8x8 pixel invece di un singolo frame.

3. Peso del classifier-free guidance 5.0 contro 3.0: che effetto visivo? Segui la matematica in `code/main.py`.

4. Calcola i FLOP di addestramento di Emu3 (8B) ipotizzando 300B di token e confrontali con Stable Diffusion 3. Quale è stato più costoso da addestrare?

5. Emu3 batte SDXL su FID ma non su VQAv2 rispetto ai VLM specializzati. Spiega perché l'approccio a loss unificata mostra punti di forza diversi rispetto agli specialisti su benchmark diversi.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Predizione del token successivo | "NTP" | Loss autoregressiva standard: predire token[i+1] dato token[0..i]; funziona per ogni modalità una volta tokenizzata |
| Tokenizer IBQ | "Inverse bottleneck quantizer" | Classe di VQ-VAE con codebook più grandi (32768+) e ricostruzione migliore di quella di Chameleon |
| VQ 3D | "Quantizzatore spazio-temporale" | Codebook indicizzato da (tempo, riga, colonna); un token copre 4 frame x 8x8 pixel |
| Classifier-free guidance | "CFG" | Mescolare logit condizionati e non condizionati con peso gamma; aumenta la qualità dell'immagine in inferenza |
| Vocabolario unificato | "Token condivisi" | Testo + immagine + video attingono tutti dallo stesso spazio di interi; il modello predice qualunque modalità venga dopo |
| MJHQ-30K | "Benchmark di generazione di immagini" | Benchmark di qualità Midjourney con 30k prompt; Emu3 riporta qui il FID |

## Letture consigliate

- [Wang et al. — Emu3: Next-Token Prediction is All You Need (arXiv:2409.18869)](https://arxiv.org/abs/2409.18869)
- [Sun et al. — Emu: Generative Pretraining in Multimodality (arXiv:2307.05222)](https://arxiv.org/abs/2307.05222)
- [Liu et al. — LWM (arXiv:2402.08268)](https://arxiv.org/abs/2402.08268)
- [Yu et al. — MAGVIT-v2 (arXiv:2310.05737)](https://arxiv.org/abs/2310.05737)
- [Tian et al. — VAR (arXiv:2404.02905)](https://arxiv.org/abs/2404.02905)
