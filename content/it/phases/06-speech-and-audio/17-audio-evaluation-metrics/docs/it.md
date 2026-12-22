# Valutazione audio — WER, MOS, UTMOS, MMAU, FAD e le leaderboard aperte

> Non puoi mettere in produzione ciò che non sai misurare. Questa lezione elenca le metriche del 2026 per ogni task audio: ASR (WER, CER, RTFx), TTS (MOS, UTMOS, SECS, WER sul round trip ASR), audio-language (MMAU, LongAudioBench), musica (FAD, CLAP) e speaker (EER). Più le leaderboard dove confrontarti.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 04, 06, 07, 09, 10; Phase 2 · 09 (Model Evaluation)
**Time:** ~60 minutes

## Il problema

Ogni task audio ha più metriche, e ciascuna misura un asse diverso. Usare la metrica sbagliata è il modo in cui metti in produzione un modello che sulla dashboard sembra ottimo e in produzione va malissimo. L'elenco canonico del 2026:

| Task | Primaria | Secondaria |
|------|---------|-----------|
| ASR | WER | CER · RTFx · latenza del primo token |
| TTS | MOS / UTMOS | SECS · WER sul round trip ASR · CER · TTFA |
| Clonazione vocale | SECS (coseno ECAPA) | MOS · CER |
| Verifica dello speaker | EER | minDCF · FAR / FRR al punto operativo |
| Diarizzazione | DER | JER · confusione tra speaker |
| Classificazione audio | top-1 · mAP | macro F1 · recall per classe |
| Generazione musicale | FAD | CLAP · MOS di un panel di ascolto |
| Audio language model | MMAU-Pro | LongAudioBench · AudioCaps FENSE |
| S2S in streaming | latenza P50/P95 | WER · MOS |

## Il concetto

![Matrice di valutazione audio — metriche, task e leaderboard 2026](../assets/eval-landscape.svg)

### Metriche ASR

**WER (Word Error Rate).** `(S + D + I) / N`. Prima di calcolare il punteggio, passa tutto in minuscolo, togli la punteggiatura e normalizza i numeri. Usa `jiwer` o il `whisper_normalizer` di OpenAI. &lt; 5% = parità con l'uomo sul parlato letto.

**CER (Character Error Rate).** Stessa formula, a livello di carattere. Si usa per le lingue tonali (mandarino, cantonese) dove la segmentazione in parole è ambigua.

**RTFx (inverse real-time factor).** Secondi di audio elaborati per secondo di orologio. Più alto è meglio. Parakeet-TDT arriva a 3380×. Whisper-large-v3 è ~30×.

**Latenza del primo token.** Tempo reale dall'ingresso dell'audio al primo token di trascrizione. Critica per lo streaming. Deepgram Nova-3: ~150 ms.

### Metriche TTS

**MOS (Mean Opinion Score).** Valutazione umana da 1 a 5. Standard di riferimento ma lento. Raccogli 20+ ascoltatori per campione, 100+ campioni per modello.

**UTMOS (2022-2026).** Predittore di MOS appreso. Correla ~0.9 con il MOS umano sui benchmark standard. F5-TTS: UTMOS 3.95; ground truth: 4.08.

**SECS (Speaker Encoder Cosine Similarity).** Per la clonazione vocale. Coseno tra gli embedding ECAPA di riferimento e output clonato. &gt; 0.75 = clone riconoscibile.

**WER sul round trip ASR.** Passa l'output del TTS in Whisper e calcola il WER rispetto al testo di input. Intercetta le regressioni di intelligibilità. SOTA 2026: &lt; 2% di WER sui test set inglesi (i set in mandarino riportano invece il CER).

**TTFA (time-to-first-audio).** Latenza reale. Kokoro-82M: ~100 ms; F5-TTS: ~1 s.

### Specifiche per la clonazione vocale

**SECS + MOS + CER** come terna. Una clonazione con SECS alto ma MOS basso ha il timbro giusto ma suona innaturale; il caso opposto indica una voce naturale ma dello speaker sbagliato.

### Verifica dello speaker

**EER (Equal Error Rate).** La soglia in cui il False Accept Rate è uguale al False Reject Rate. ECAPA su VoxCeleb1-O: 0.87%.

**minDCF (min Detection Cost).** Costo pesato a un punto operativo scelto (spesso FAR=0.01). Più rilevante per la produzione rispetto all'EER.

### Diarizzazione

**DER (Diarization Error Rate).** `(FA + Miss + Confusion) / total_speaker_time`. Parlato mancato + parlato in falso allarme + confusione tra speaker, ciascuno come frazione. Sulle riunioni AMI: un DER di ~10-20% è realistico. pyannote 3.1 + Precision-2 commerciale: &lt;10% di DER su audio ben registrato.

**JER (Jaccard Error Rate).** Alternativa al DER, robusta al bias dei segmenti brevi.

### Classificazione audio

Multi-label: **mAP (mean Average Precision)** su tutte le classi. AudioSet: 0.548 di mAP per BEATs-iter3.

Multi-classe esclusiva: **accuratezza top-1, top-5**. Speech Commands v2: 99.0% top-1 (Audio-MAE).

Dati sbilanciati: **macro F1** + **recall per classe**. Riporta i valori per classe: l'accuratezza aggregata nasconde quali classi falliscono.

### Generazione musicale

**FAD (Fréchet Audio Distance).** Distanza tra le distribuzioni degli embedding VGGish di audio reale e generato. MusicGen-small su MusicCaps: 4.5. MusicLM: 4.0. Più basso è meglio.

**CLAP Score.** Punteggio di allineamento testo-audio basato sugli embedding CLAP. &gt; 0.3 = allineamento ragionevole.

**MOS di un panel di ascolto.** Resta l'ultima parola per la musica di livello consumer. Suno v5 ha ottenuto ELO 1293 sul benchmark di preferenza a coppie di Suno stessa. È un numero del vendor; TTS Arena classifica il parlato, non la musica.

### Benchmark audio-language

**MMAU (Massive Multi-Audio Understanding).** 10k coppie audio-QA.

**MMAU-Pro.** 1800 item difficili, quattro categorie: parlato / suono / musica / multi-audio. Probabilità casuale 25% su 4 opzioni. Gemini 2.5 Pro ~60% complessivo; multi-audio ~22% per tutti i modelli.

**LongAudioBench.** Clip di più minuti con query semantiche. Audio Flamingo Next batte Gemini 2.5 Pro.

**AudioCaps / Clotho.** Benchmark di captioning. Metriche SPICE, CIDEr, FENSE.

### Speech-to-speech in streaming

**Latenza P50 / P95 / P99.** Tempo reale dalla fine del parlato dell'utente alla prima risposta udibile. Moshi: 200 ms; GPT-4o Realtime: 300 ms.

**WER / MOS** sull'output.

**Reattività al barge-in.** Tempo dall'interruzione dell'utente al silenziamento dell'assistente. Obiettivo &lt; 150 ms.

### Le leaderboard 2026

| Leaderboard | Track | URL |
|------------|--------|-----|
| Open ASR Leaderboard (HF) | Inglese + multilingue + long-form | `huggingface.co/spaces/hf-audio/open_asr_leaderboard` |
| TTS Arena (HF) | TTS inglese | `huggingface.co/spaces/TTS-AGI/TTS-Arena` |
| Artificial Analysis Speech | TTS + STT, ELO da voti a coppie | `artificialanalysis.ai/speech` |
| MMAU-Pro | Ragionamento dei LALM | `sonalkum.github.io/mmau-pro` |
| SpeakerBench / VoxSRC | Riconoscimento dello speaker | `voxsrc.github.io` |
| MMAU music subset | LALM per la musica | (dentro MMAU) |
| HEAR benchmark | Audio auto-supervisionato | `hearbenchmark.com` |

```figure
sp-wer-align
```

## Costruiscilo

### Passo 1: WER con normalizzazione

```python
from jiwer import wer, Compose, ToLowerCase, RemovePunctuation, Strip

transform = Compose([ToLowerCase(), RemovePunctuation(), Strip()])
score = wer(
    truth="Please turn on the lights.",
    hypothesis="please turn on the light",
    truth_transform=transform,
    hypothesis_transform=transform,
)
# ~0.17
```

### Passo 2: WER sul round trip del TTS

```python
def ttr_wer(tts_model, asr_model, texts):
    errors = []
    for txt in texts:
        audio = tts_model.synthesize(txt)
        recog = asr_model.transcribe(audio)
        errors.append(wer(truth=txt, hypothesis=recog))
    return sum(errors) / len(errors)
```

### Passo 3: SECS per la clonazione vocale

```python
from speechbrain.inference.speaker import EncoderClassifier
sv = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb")

emb_ref = sv.encode_batch(load_wav("reference.wav"))
emb_clone = sv.encode_batch(load_wav("cloned.wav"))
secs = torch.nn.functional.cosine_similarity(emb_ref, emb_clone, dim=-1).item()
```

### Passo 4: FAD per la generazione musicale

```python
from frechet_audio_distance import FrechetAudioDistance
fad = FrechetAudioDistance()
score = fad.get_fad_score("generated_folder/", "reference_folder/")
```

### Passo 5: EER per la verifica dello speaker (stesso codice della Lezione 6)

```python
def eer(same_scores, diff_scores):
    thresholds = sorted(set(same_scores + diff_scores))
    best = (1.0, 0.0)
    for t in thresholds:
        far = sum(1 for s in diff_scores if s >= t) / len(diff_scores)
        frr = sum(1 for s in same_scores if s < t) / len(same_scores)
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2)
    return best[1]
```

## Usalo

Abbina a ogni deploy un harness di valutazione fisso che giri a ogni aggiornamento del modello. Tre regole cardinali:

1. **Normalizza prima di calcolare il punteggio.** Minuscolo, senza punteggiatura, numeri espansi. Riporta la regola di normalizzazione.
2. **Riporta le distribuzioni, non le medie.** P50/P95/P99 per la latenza. Recall per classe per la classificazione. Per categoria per MMAU.
3. **Esegui un benchmark pubblico canonico.** Anche se i tuoi dati di produzione sono diversi, riportare i risultati su Open ASR / TTS Arena / MMAU permette ai revisori di confrontare cose omogenee.

## Insidie

- **Estrapolazione di UTMOS.** Addestrato su parlato pulito in stile VCTK; valuta male l'audio rumoroso / clonato / emotivo.
- **Bias del panel MOS.** 20 lavoratori di Amazon Mechanical Turk ≠ 20 utenti target. Se la posta in gioco è alta, paga un panel di dominio.
- **Il FAD dipende dal set di riferimento.** Confronta i modelli sempre rispetto alla stessa distribuzione di riferimento.
- **WER aggregato.** Un WER complessivo del 5% può nascondere un 30% di WER sul parlato con accento. Riporta i valori per fetta demografica.
- **Saturazione dei benchmark pubblici.** La maggior parte dei modelli di frontiera è vicina al tetto sui benchmark standard. Costruisci un set held-out interno che rifletta il tuo traffico.

## Mettilo in produzione

Salva come `outputs/skill-audio-evaluator.md`. Scegli metriche, benchmark e formato di reporting per qualsiasi rilascio di un modello audio.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Calcola WER / CER / EER / SECS / FAD-ish / MMAU-ish su input giocattolo.
2. **Medio.** Costruisci un harness per il WER sul round trip del TTS. Passa l'output di Kokoro o F5-TTS in Whisper. Calcola il WER su 50 prompt. Segnala i prompt con WER &gt; 10%.
3. **Difficile.** Valuta il LALM che hai scelto nella Lezione 10 sui sottoinsiemi speech + multi-audio di MMAU-Pro (50 item ciascuno). Riporta l'accuratezza per categoria e confrontala con il numero pubblicato.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| WER | Punteggio ASR | `(S+D+I)/N` a livello di parola dopo la normalizzazione. |
| CER | WER a caratteri | Per le lingue tonali o i sistemi a livello di carattere. |
| MOS | Opinione umana | Valutazione 1-5; 20+ ascoltatori × 100 campioni. |
| UTMOS | Predittore ML del MOS | Modello appreso; correla ~0.9 con il MOS umano. |
| SECS | Somiglianza del clone vocale | Coseno ECAPA tra riferimento e clone. |
| EER | Punteggio di verifica dello speaker | Soglia in cui FAR = FRR. |
| DER | Punteggio di diarizzazione | (FA + Miss + Confusion) / totale. |
| FAD | Qualità della generazione musicale | Distanza di Fréchet sugli embedding VGGish. |
| RTFx | Throughput | Secondi di audio per secondo di orologio. |

## Letture consigliate

- [jiwer](https://github.com/jitsi/jiwer) — libreria per WER/CER con utilità di normalizzazione.
- [UTMOS (Saeki et al. 2022)](https://arxiv.org/abs/2204.02152) — predittore di MOS appreso.
- [Fréchet Audio Distance (Kilgour et al. 2019)](https://arxiv.org/abs/1812.08466) — lo standard per la generazione musicale.
- [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) — classifiche dal vivo 2026.
- [TTS Arena](https://huggingface.co/spaces/TTS-AGI/TTS-Arena) — leaderboard TTS basata su voti umani.
- [MMAU-Pro benchmark](https://sonalkum.github.io/mmau-pro/) — leaderboard di ragionamento dei LALM.
- [HEAR benchmark](https://hearbenchmark.com/) — benchmark per SSL audio.
