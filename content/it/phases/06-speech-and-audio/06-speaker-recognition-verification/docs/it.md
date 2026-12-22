# Riconoscimento e verifica del parlante

> L'ASR chiede "cosa hanno detto?" Il riconoscimento del parlante chiede "chi l'ha detto?" La matematica è la stessa — embedding più coseno — ma ogni decisione di produzione dipende da un unico numero, l'EER.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 02 (Spectrograms & Mel), Phase 5 · 22 (Embedding Models)
**Time:** ~45 minutes

## Il problema

Un utente pronuncia una passphrase. Vuoi sapere: è la persona che dichiara di essere (*verifica*, 1:1), oppure è la prima persona del tuo archivio di registrazione (*identificazione*, 1:N)? O nessuna delle due: è un parlante sconosciuto (*open-set*)?

Prima del 2018: GMM-UBM + i-vector. EER ragionevole ma fragile rispetto al cambio di canale (telefono contro laptop) e all'emozione. 2018–2022: x-vector (backbone TDNN addestrato con margine angolare). Dal 2022: ECAPA-TDNN ed embedding WavLM-large. Nel 2026 il campo è dominato da tre modelli e una metrica.

La metrica è l'**EER**, Equal Error Rate. Imposta la soglia di decisione in modo che False Accept Rate = False Reject Rate. Il punto di incrocio è l'EER. Usato in ogni paper, ogni classifica, ogni gara d'appalto.

## Il concetto

![Enrollment + verification pipeline with embedding + cosine + EER](../assets/speaker-verification.svg)

**La pipeline.** Registrazione (enrollment): registra 5–30 secondi del parlante target; calcola un embedding a dimensione fissa (192-d per ECAPA-TDNN, 256-d per WavLM-large). Verifica: ottieni l'embedding dell'enunciato di test; calcola la similarità coseno; confrontala con una soglia.

**ECAPA-TDNN (2020, ancora dominante nel 2026).** Emphasized Channel Attention, Propagation and Aggregation - Time-Delay Neural Network. Blocchi conv 1D con squeeze-excitation, pooling con attenzione multi-head, seguiti da un layer lineare a 192-d. Addestrato su VoxCeleb 1+2 (2,700 parlanti, 1.1M enunciati) con la loss Additive Angular Margin (AAM-softmax).

**WavLM-SV (2022+).** Fai fine-tuning di un backbone SSL WavLM-large pre-addestrato con la loss AAM. Qualità più alta ma più lento: 300+ MB contro 15 MB.

**x-vector (baseline).** TDNN + statistics pooling. Classico; ancora utile su CPU / edge.

**AAM-softmax.** Softmax standard con un margine aggiuntivo `m` nello spazio angolare: `cos(θ + m)` per la classe corretta. Forza la separazione angolare tra le classi. Valori tipici `m=0.2`, scala `s=30`.

### Scoring

- **Coseno** tra gli embedding di registrazione e di test. Decisione basata su soglia.
- **PLDA (Probabilistic LDA).** Proietta gli embedding in uno spazio latente in cui stesso parlante contro parlanti diversi ha un rapporto di verosimiglianza in forma chiusa. Aggiunto sopra il coseno dà una riduzione dell'EER del 10–20%. Standard prima del 2020; oggi usato solo in setup closed-set.
- **Normalizzazione dei punteggi.** `S-norm` o `AS-norm`: normalizza ogni punteggio rispetto a una coorte di medie e deviazioni standard di impostori. Essenziale per la valutazione cross-domain.

### Numeri che dovresti conoscere (2026)

| Modello | EER VoxCeleb1-O | Parametri | Throughput (A100) |
|-------|-----------------|--------|-------------------|
| x-vector (classico) | 3.10% | 5 M | 400× RT |
| ECAPA-TDNN | 0.87% | 15 M | 200× RT |
| WavLM-SV large | 0.42% | 316 M | 20× RT |
| Pyannote 3.1 segmentation + embedding | 0.65% | 6 M | 100× RT |
| ReDimNet (2024) | 0.39% | 24 M | 100× RT |

### Diarizzazione

"Chi ha parlato quando" in una clip con più parlanti. Pipeline: VAD → segmentazione → embedding di ogni segmento → clustering (agglomerativo o spettrale) → smoothing dei confini. Stack moderno: `pyannote.audio` 3.1, che racchiude segmentazione dei parlanti + embedding + clustering dietro una sola chiamata. Il DER SOTA del 2026 su AMI è ~15% (da 23% nel 2022).

```figure
sp-eer-crossover
```

## Costruiscilo

### Passo 1: embedding giocattolo dalle statistiche MFCC

```python
def embed_mfcc_stats(signal, sr):
    frames = featurize_mfcc(signal, sr, n_mfcc=13)
    mean = [sum(f[i] for f in frames) / len(frames) for i in range(13)]
    std = [
        math.sqrt(sum((f[i] - mean[i]) ** 2 for f in frames) / len(frames))
        for i in range(13)
    ]
    return mean + std  # 26-d
```

Non è SOTA nemmeno lontanamente: solo a scopo didattico. `code/main.py` lo usa come proof-of-concept su dati sintetici di parlanti.

### Passo 2: similarità coseno + soglia

```python
def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0

def verify(enroll, test, threshold=0.75):
    return cosine(enroll, test) >= threshold
```

### Passo 3: EER da coppie di similarità

```python
def eer(same_scores, diff_scores):
    thresholds = sorted(set(same_scores + diff_scores))
    best = (1.0, 1.0, 0.0)  # (fa, fr, threshold)
    for t in thresholds:
        fr = sum(1 for s in same_scores if s < t) / len(same_scores)
        fa = sum(1 for s in diff_scores if s >= t) / len(diff_scores)
        if abs(fa - fr) < abs(best[0] - best[1]):
            best = (fa, fr, t)
    return (best[0] + best[1]) / 2, best[2]
```

Restituisce (eer, soglia_all_eer). Riporta entrambi.

### Passo 4: produzione con SpeechBrain

```python
from speechbrain.pretrained import EncoderClassifier

clf = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")

# enroll: average the embeddings of 3-5 clean samples
enroll = torch.stack([clf.encode_batch(load(x)) for x in enrollment_clips]).mean(0)
# verify
score = clf.similarity(enroll, clf.encode_batch(load("test.wav"))).item()
verdict = score > 0.25   # ECAPA typical threshold; tune on your data
```

### Passo 5: diarizza con pyannote

```python
from pyannote.audio import Pipeline

pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
diarization = pipe("meeting.wav", num_speakers=None)
for turn, _, speaker in diarization.itertracks(yield_label=True):
    print(f"{turn.start:.1f}–{turn.end:.1f}  {speaker}")
```

## Usalo

Lo stack del 2026:

| Situazione | Scelta |
|-----------|------|
| Verifica 1:1 closed-set, edge | ECAPA-TDNN + soglia sul coseno |
| Verifica open-set, cloud | WavLM-SV + AS-norm |
| Diarizzazione (riunioni, podcast) | `pyannote/speaker-diarization-3.1` |
| Anti-spoofing (replay / rilevamento deepfake) | AASIST o RawNet2 |
| Embedded minuscolo (KWS + registrazione) | Titanet-Small (NeMo) |

## Insidie

- **Disallineamento di canale.** Un modello addestrato su VoxCeleb (video web) ≠ audio di chiamate telefoniche. Valuta sempre sul canale target.
- **Enunciati brevi.** L'EER peggiora bruscamente sotto i 3 secondi di audio di test.
- **Registrazione con rumore.** Una sola registrazione rumorosa avvelena l'ancora. Usa ≥3 campioni puliti e fai la media.
- **Soglia fissa in condizioni diverse.** Calibra sempre la soglia su un set di sviluppo held-out del dominio target.
- **Coseno su embedding non normalizzati.** Normalizza prima in L2; altrimenti domina la magnitudine.

## Mettilo in produzione

Salva come `outputs/skill-speaker-verifier.md`. Scegli modello, protocollo di registrazione, piano di calibrazione della soglia e salvaguardie contro le frodi.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Costruisce "parlanti" sintetici (profili di tono diversi), li registra, calcola l'EER su una lista di 100 coppie di prova.
2. **Medio.** Usa SpeechBrain ECAPA su 30 enunciati di VoxCeleb1 (5 parlanti × 6 ciascuno). Calcola l'EER con coseno contro PLDA.
3. **Difficile.** Costruisci la pipeline completa registrazione → diarizzazione → verifica con `pyannote.audio`. Valuta il DER sul dev set di AMI.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| EER | La metrica principale | Soglia in cui False Accept = False Reject. |
| Verifica | 1:1 | "È Alice?" |
| Identificazione | 1:N | "Chi sta parlando?" |
| Open-set | Possibili sconosciuti | L'insieme di test può contenere parlanti non registrati. |
| Registrazione (enrollment) | Registrare | Calcolare l'embedding di riferimento di un parlante. |
| AAM-softmax | La loss | Softmax con margine angolare additivo; forza la separazione dei cluster. |
| PLDA | Scoring classico | Probabilistic LDA; scoring con rapporto di verosimiglianza sopra gli embedding. |
| DER | Metrica di diarizzazione | Diarization Error Rate — mancati + falsi allarmi + confusione. |

## Letture consigliate

- [Snyder et al. (2018). X-Vectors: Robust DNN Embeddings for Speaker Recognition](https://www.danielpovey.com/files/2018_icassp_xvectors.pdf) — il paper classico sugli embedding profondi.
- [Desplanques et al. (2020). ECAPA-TDNN](https://arxiv.org/abs/2005.07143) — architettura dominante 2020–2026.
- [Chen et al. (2022). WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing](https://arxiv.org/abs/2110.13900) — backbone SSL per SV e diarizzazione.
- [Bredin et al. (2023). pyannote.audio 3.1](https://github.com/pyannote/pyannote-audio) — stack di produzione per diarizzazione + embedding.
- [VoxCeleb leaderboard (updated 2026)](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/) — classifica EER attuale tra i modelli.
