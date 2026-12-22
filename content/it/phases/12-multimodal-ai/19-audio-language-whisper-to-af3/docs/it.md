# Modelli audio-linguaggio: l'arco da Whisper ad Audio Flamingo 3

> Whisper (Radford et al., dicembre 2022) ha chiuso la partita del riconoscimento vocale: 680k ore di parlato multilingue con supervisione debole, un semplice transformer encoder-decoder, un benchmark che ogni successivo rilascio ASR ha dovuto citare. Ma riconoscere non è ragionare. Chiedere "quali strumenti ci sono in questa registrazione", "quale emozione esprime chi parla" o "cosa è successo al minuto 3" richiede comprensione dell'audio, non trascrizione. Qwen-Audio, SALMONN, LTU e Audio Flamingo 3 di NVIDIA (AF3, luglio 2025) hanno costruito questo stack un passo alla volta: mantenere encoder di classe Whisper, aggiungere Q-former, addestrare su dati di istruzioni audio-testo, aggiungere il ragionamento chain-of-thought. Questa lezione ripercorre l'arco.

**Type:** Build
**Languages:** Python (stdlib, log-Mel spectrogram + audio Q-former skeleton), TypeScript
**Prerequisites:** Phase 6 (Speech and Audio), Phase 12 · 03 (Q-Former)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Calcolare uno spettrogramma log-Mel da una forma d'onda: finestratura, FFT, banchi di filtri, trasformazione logaritmica.
- Confrontare le opzioni di encoder: encoder di Whisper, BEATs, ibrido AF-Whisper. Quando vince ciascuno.
- Costruire un audio Q-former: N query apprendibili che fanno cross-attention sulle patch dello spettrogramma.
- Spiegare l'addestramento a cascata (prima Whisper, poi LLM) rispetto a quello end-to-end degli audio-LLM: perché l'end-to-end scala meglio per il ragionamento.

## Il problema

Il riconoscimento vocale l'ha risolto Whisper. L'"OCR dell'audio" è ormai una commodity. Ma la commodity si ferma alla trascrizione. Se il modello non sa ragionare su ciò che ha sentito (tempi, parlanti, emozione, struttura musicale, suoni ambientali), la sola trascrizione non basta a sostenere le funzionalità di un prodotto.

Tre strade ovvie:

1. Cascata: Whisper trascrive, l'LLM ragiona sulla trascrizione. Funziona negli scenari di solo parlato. Fallisce con musica, audio ambientale, parlanti sovrapposti, emozione.

2. Audio-LLM end-to-end: un encoder audio passa i token audio direttamente a un LLM, saltando la trascrizione. Conserva l'informazione acustica (emozione, parlante, ambiente). Richiede nuovi dati di addestramento.

3. Ibrido: encoder audio + decoder testuale che sa sia trascrivere sia ragionare. Qwen-Audio e Audio Flamingo scelgono questa strada.

## Il concetto

### Spettrogramma log-Mel: la feature di input

Ogni encoder audio parte dalla stessa feature: uno spettrogramma log-Mel.

1. Ricampiona a 16 kHz.
2. Trasformata di Fourier a tempo breve (STFT) con finestre da 25ms e passo (hop) di 10ms.
3. Prendi il modulo del risultato della FFT.
4. Applica i banchi di filtri Mel (tipicamente 80 filtri distribuiti in scala logaritmica tra 0 e 8000 Hz) per deformare l'asse verso la frequenza percettiva.
5. Comprimi con il logaritmo $(\log(1 + x))$ per gestire la gamma dinamica.

Risultato: un array 2D di forma (T, 80), dove T è il numero di frame temporali. Per una clip di 30 secondi con frame rate di 100 Hz: (3000, 80).

### L'encoder di Whisper

L'encoder di Whisper è un transformer in stile ViT a 12 layer che elabora lo spettrogramma log-Mel come sequenza di frame temporali. Output: un vettore di stato nascosto per ogni frame temporale.

Per l'ASR, il decoder di Whisper è un transformer con cross-attention che genera token di testo condizionati sull'output dell'encoder. Un encoder-decoder standard.

Per gli ALM (audio-LLM) vuoi usare l'output dell'encoder come input di un LLM diverso. Lo schema: encoder di Whisper congelato, Q-former addestrabile, LLM congelato o sottoposto a tuning.

### BEATs e gli encoder specifici per l'audio

Whisper è stato addestrato su dati dominati dal parlato. È più debole con la musica e l'audio ambientale.

BEATs (Chen et al., 2022) è un transformer self-supervised addestrato su AudioSet. A parità di numero di parametri cattura musica e suoni ambientali meglio di Whisper.

AF-Whisper (l'encoder di Audio Flamingo 3): parte dall'encoder di Whisper-large-v3 e continua ad addestrarlo insieme su parlato, suoni e musica, così un solo encoder porta sia il segnale linguistico sia quello acustico. Sistemi precedenti come SALMONN ottenevano la stessa copertura concatenando le feature di Whisper e di BEATs.

### Audio Q-former

Stesso schema del Q-former visivo di BLIP-2. Un numero fisso di query apprendibili (spesso 32 o 64) fa cross-attention sui frame di output dell'encoder audio. Le query diventano i token audio consumati dall'LLM.

Fase di allineamento dell'addestramento: solo il Q-former, con loss contrastive + di captioning su coppie audio-testo (AudioCaps, Clotho). Fase di istruzioni: end-to-end, si scongela l'LLM e si addestra su dati di istruzioni.

### L'arco: SALMONN, Qwen-Audio, AF3

SALMONN (Tang et al., 2023): Whisper + BEATs + Q-former + LLaMA. Il primo audio-LLM open con una seria capacità di ragionamento. Su MMAU ottiene un punteggio composito di ~0.55.

Qwen-Audio (Chu et al., 2023): architettura simile, addestrata su un dataset più ricco, ottimizzata per il dialogo multi-turno. MMAU ~0.60.

LTU, Listen, Think, Understand (Gong et al., 2023): dati di ragionamento espliciti, focus sul chain-of-thought sulle clip audio. Più piccolo ma più mirato.

Audio Flamingo 3 (Goel et al., luglio 2025): l'attuale SOTA open. Backbone LLM da 7B (Qwen2.5-7B), un encoder audio AF-Whisper costruito da Whisper-large-v3, piccoli layer adattatori verso l'LLM, addestramento su oltre 1M di coppie di istruzioni audio-testo. MMAU 0.72, pari alla frontiera proprietaria su alcuni sotto-task.

AF3 introduce anche il chain-of-thought on-demand per l'audio: il modello può, a scelta, emettere token di ragionamento ("prima identifico gli strumenti: ...") prima della risposta finale. Sui task di ragionamento complessi l'accuratezza sale di 3-5 punti quando il ragionamento è attivo.

### Cascata vs end-to-end

Pipeline a cascata:

1. Whisper trascrive l'audio → testo.
2. L'LLM ragiona sul testo.

Funziona perfettamente per "riassumi questo podcast". Fallisce per:
- "Qual è l'atmosfera di questa canzone?": l'atmosfera sta nel suono, non nelle parole.
- "Chi sta parlando, Alice o Bob?": richiede l'identificazione del parlante.
- "A quale secondo avviene l'esplosione?": il riferimento temporale si perde nel testo.
- "Questo audio è reale o generato?": il rilevamento dei deepfake richiede feature acustiche.

L'end-to-end conserva il segnale acustico. Qwen-Audio e AF3 gestiscono nativamente musica, ambiente ed emozione.

### La ricetta di produzione del 2026

Per un nuovo prodotto di comprensione audio:

- Cascata se: l'obiettivo è la trascrizione, niente musica, niente inferenza delle emozioni.
- Famiglia AF3 / Qwen-Audio se: musica, emozione, più parlanti o ragionamento audio complesso.

La cascata è più economica e più semplice. L'end-to-end è più capace.

### MMAU: il benchmark di ragionamento audio

MMAU (Massive Multimodal Audio Understanding) è il benchmark di ragionamento audio del 2024-2025:

- 10,000 coppie domanda-risposta audio-testo tra parlato, musica e suoni ambientali.
- Copre classificazione, ragionamento temporale, ragionamento causale, QA a risposta aperta.
- Mette alla prova ciò che le pipeline a cascata mancano sistematicamente.

SOTA open (AF3) a 0.72; frontiera proprietaria ~0.78 (Gemini 2.5 Pro, Claude Opus 4.7). Il divario è più piccolo del delta open-vs-closed di VideoMME, segno che gli audio-LLM stanno maturando.

```figure
audio-text-ctc
```

## Usalo

`code/main.py`:

- Implementa il calcolo dello spettrogramma log-Mel con la sola stdlib: finestratura, DFT ingenua, banco di filtri Mel.
- Scheletro di audio Q-former: dati i frame di output dell'encoder, calcola Q, K, V, l'attenzione ed emette N token.
- Confronto cascata vs end-to-end su un task giocattolo.

## Mettilo in produzione

Questa lezione produce `outputs/skill-audio-llm-pipeline-picker.md`. Dato un task audio (trascrizione, tagging musicale, inferenza delle emozioni, diarizzazione con più parlanti, classificazione dell'ambiente), sceglie tra cascata, AF3 end-to-end o un ibrido.

## Esercizi

1. Calcola la dimensione dello spettrogramma log-Mel per una clip di 30 secondi a 16kHz, finestra da 25ms, hop da 10ms, 80 bin Mel. Come cambia a 48kHz?

2. Perché Whisper rende meno sulla musica? Quali feature audio cattura BEATs che Whisper non cattura?

3. Audio Q-former con 64 query vs 32: a quale complessità del task conviene 64? Per cosa 32 fa risparmiare calcolo?

4. Leggi la Sezione 4 di AF3 sul ragionamento on-demand. Proponi tre task audio in cui il chain-of-thought aiuta di più.

5. Implementa una pipeline minima di diarizzazione usando l'output di AF3. Come segnali i cambi di parlante?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Log-Mel spectrogram | "Feature Mel" | Array 2D (tempo, frequenza) di valori di log-modulo dopo i banchi di filtri Mel |
| Audio Q-former | "Audio Perceiver" | Collo di bottiglia a cross-attention dall'output dell'encoder audio a query di lunghezza fissa che alimentano l'LLM |
| Cascata | "ASR-poi-LLM" | Pipeline in cui Whisper trascrive e un LLM testuale ragiona; perde l'informazione acustica |
| End-to-end | "Audio-LLM" | Le feature audio entrano direttamente nell'LLM tramite il Q-former; conserva il segnale acustico |
| BEATs | "Encoder audio su AudioSet" | Transformer SSL addestrato su AudioSet; forte su musica + suoni ambientali |
| MMAU | "Benchmark di ragionamento audio" | 10k coppie QA tra parlato, musica, ambiente; standard di eval del 2024 |
| Ragionamento on-demand | "Audio CoT" | Il modello può, a scelta, emettere token di ragionamento prima della risposta finale; alza l'accuratezza di 3-5 punti |

## Letture consigliate

- [Radford et al. — Whisper (arXiv:2212.04356)](https://arxiv.org/abs/2212.04356)
- [Chu et al. — Qwen-Audio (arXiv:2311.07919)](https://arxiv.org/abs/2311.07919)
- [Goel et al. — Audio Flamingo 3 (arXiv:2507.08128)](https://arxiv.org/abs/2507.08128)
- [Tang et al. — SALMONN (arXiv:2310.13289)](https://arxiv.org/abs/2310.13289)
- [Gong et al. — LTU (arXiv:2305.10790)](https://arxiv.org/abs/2305.10790)
