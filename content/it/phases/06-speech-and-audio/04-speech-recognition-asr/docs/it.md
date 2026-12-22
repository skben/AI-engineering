# Riconoscimento vocale (ASR) — CTC, RNN-T, attenzione

> Il riconoscimento vocale è classificazione audio a ogni istante, tenuta insieme da un modello di sequenza che conosce l'inglese e il silenzio. CTC, RNN-T e attenzione sono i tre modi per farlo. Scegline uno e capisci perché.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 02 (Spectrograms & Mel), Phase 5 · 08 (CNNs & RNNs for Text), Phase 5 · 10 (Attention)
**Time:** ~45 minutes

## Il problema

Hai una clip di 10 secondi a 16 kHz. Vuoi una stringa: "turn on the kitchen lights". La sfida è strutturale: i frame audio non si allineano uno a uno con i caratteri. La parola "okay" può durare 200 ms o 1200 ms. Il silenzio punteggia l'enunciato. Alcuni fonemi sono più lunghi di altri. Il numero di token in output non è noto in anticipo.

Tre formulazioni risolvono il problema:

1. **CTC (Connectionist Temporal Classification).** Emette probabilità di token per frame, includendo uno speciale *blank*. Collassa ripetizioni e blank in fase di decodifica. Non autoregressivo, veloce. Usato da wav2vec 2.0, MMS.
2. **RNN-T (Recurrent Neural Network Transducer).** Una rete congiunta predice il token successivo dati il frame dell'encoder e i token precedenti. Adatto allo streaming. Usato dall'ASR on-device di Google, NVIDIA Parakeet.
3. **Encoder-decoder con attenzione.** L'encoder comprime l'audio in stati nascosti, il decoder fa cross-attention per generare token in modo autoregressivo. Usato da Whisper, SeamlessM4T.

Nel 2026, il WER SOTA su LibriSpeech test-clean è 1.4% (Parakeet-TDT-1.1B, NVIDIA) e 1.58% (Whisper-Large-v3-turbo). Le differenze sono minime; le differenze di deploy sono enormi.

## Il concetto

![Three ASR formulations: CTC, RNN-T, attention-encoder-decoder](../assets/asr-formulations.svg)

**Intuizione di CTC.** L'encoder emette `T` distribuzioni a livello di frame su `V+1` token (V caratteri + blank). Per una stringa target `y` di lunghezza `U < T`, vale qualunque allineamento di frame che collassa in `y`. La loss CTC somma su tutti questi allineamenti. Inferenza: argmax per frame, collassa le ripetizioni, rimuovi i blank.

Vantaggi: non autoregressivo, adatto allo streaming, nessun lookahead. Svantaggio: *assunzione di indipendenza condizionale*: la predizione di ogni frame è indipendente dalle altre, quindi non c'è un modello linguistico interno. Si rimedia con un LM esterno tramite beam search o shallow fusion.

**Intuizione di RNN-T.** Aggiunge una rete *predictor* che fa l'embedding della cronologia dei token e un *joiner* che combina lo stato del predictor con il frame dell'encoder in una distribuzione congiunta su `V+1` (il `+1` è un null / nessuna emissione). Modella esplicitamente la dipendenza condizionale che CTC ignorava. Adatto allo streaming perché ogni passo dipende solo dai frame passati e dai token passati.

Vantaggi: streaming + LM interno. Svantaggio: l'addestramento è più complesso e vorace di memoria (reticolo di loss 3D); i kernel della loss RNN-T sono di per sé un'intera categoria di librerie.

**Encoder-decoder con attenzione.** Encoder (6-32 layer transformer) sui frame log-mel. Decoder (6-32 layer transformer) che fa cross-attention sugli output dell'encoder per generare token in modo autoregressivo. Nessun vincolo di allineamento: l'attenzione può guardare ovunque nell'audio. Non adatto allo streaming a meno di limitare l'attenzione (Whisper-Streaming a chunk, 2024).

Vantaggi: la massima qualità nell'ASR offline, facile da addestrare con gli strumenti seq2seq standard. Svantaggio: la latenza autoregressiva è proporzionale alla lunghezza dell'output; non si può fare streaming senza lavoro ingegneristico.

### WER: il numero che conta

**Word Error Rate** = $(S + D + I) / N$, dove $S$=sostituzioni, $D$=cancellazioni, $I$=inserimenti, $N$=numero di parole del riferimento. Coincide con la distanza di edit di Levenshtein a livello di parola. Più basso è meglio. Un WER sopra il 20% è in genere inutilizzabile; sotto il 5% è parità con l'uomo per il parlato letto. Numeri del 2026 sui benchmark standard:

| Modello | LibriSpeech test-clean | LibriSpeech test-other | Dimensione |
|-------|------------------------|------------------------|------|
| Parakeet-TDT-1.1B | 1.40% | 2.78% | 1.1B parametri |
| Whisper-Large-v3-turbo | 1.58% | 3.03% | 809M |
| Canary-1B Flash | 1.48% | 2.87% | 1B |
| Seamless M4T v2 | 1.7% | 3.5% | 2.3B |

Tutti questi sono basati su encoder-decoder o RNN-T. I sistemi CTC puri (wav2vec 2.0) stanno intorno a 1.8–2.1% su test-clean.

```figure
ctc-collapse
```

## Costruiscilo

### Passo 1: decodifica CTC greedy

```python
def ctc_greedy(frame_logits, blank=0, vocab=None):
    # frame_logits: list of per-frame probability vectors
    preds = [max(range(len(p)), key=lambda i: p[i]) for p in frame_logits]
    out = []
    prev = -1
    for p in preds:
        if p != prev and p != blank:
            out.append(p)
        prev = p
    return "".join(vocab[i] for i in out) if vocab else out
```

Due regole: collassa le ripetizioni consecutive, scarta i blank. Esempio: `a a _ _ a b b _ c` → `a a b c`.

### Passo 2: beam search CTC

```python
def ctc_beam(frame_logits, beam=8, blank=0):
    import math
    beams = [([], 0.0)]  # (tokens, log_prob)
    for p in frame_logits:
        log_p = [math.log(max(pi, 1e-10)) for pi in p]
        candidates = []
        for seq, lp in beams:
            for t, lpt in enumerate(log_p):
                new = seq[:] if t == blank else (seq + [t] if not seq or seq[-1] != t else seq)
                candidates.append((new, lp + lpt))
        candidates.sort(key=lambda x: -x[1])
        beams = candidates[:beam]
    return beams[0][0]
```

In produzione si usa una beam search con albero dei prefissi e fusione con LM; questo è lo scheletro concettuale.

### Passo 3: WER

```python
def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[len(r)][len(h)] / max(1, len(r))
```

### Passo 4: inferenza con Whisper

```python
import whisper
model = whisper.load_model("large-v3-turbo")
result = model.transcribe("clip.wav")
print(result["text"])
```

Una riga per l'ASR generale più forte del 2026. Gira su una GPU da 24 GB a ~20× il tempo reale.

### Passo 5: streaming con Parakeet o wav2vec 2.0

```python
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="nvidia/parakeet-tdt-1.1b")
for chunk in streaming_audio():
    print(asr(chunk, return_timestamps=True))
```

L'ASR in streaming richiede attenzione dell'encoder a chunk e stato riportato; usa una libreria che lo supporti (NeMo per Parakeet, pipeline di `transformers` con `chunk_length_s`).

## Usalo

Lo stack del 2026:

| Situazione | Scelta |
|-----------|------|
| Inglese, offline, massima qualità | Whisper-large-v3-turbo |
| Multilingue, robusto | SeamlessM4T v2 |
| Streaming, bassa latenza | Parakeet-TDT-1.1B o Riva |
| Edge, mobile, latenza <500 ms | Whisper-Tiny quantizzato o Moonshine (2024) |
| Audio lunghi | Whisper con chunking basato su VAD (WhisperX) |
| Specifico di dominio (medico, legale) | Fine-tuning di wav2vec 2.0 + fusione con LM di dominio |

## Insidie che ancora arrivano in produzione nel 2026

- **Nessun VAD.** Far girare Whisper sul silenzio produce allucinazioni ("Thanks for watching!"). Filtra sempre con un VAD.
- **WER a livello di carattere, parola o subword.** Riporta il WER a livello di parola *dopo* la normalizzazione (minuscolo, punteggiatura rimossa).
- **Deriva dell'identificazione della lingua.** L'LID automatico di Whisper instrada male le clip rumorose verso giapponese o gallese; forza `language="en"` quando lo sai.
- **Clip lunghe senza chunking.** Whisper ha una finestra di 30 secondi. Usa `chunk_length_s=30, stride=5` per qualsiasi cosa più lunga.

## Mettilo in produzione

Salva come `outputs/skill-asr-picker.md`. Scegli modello, strategia di decodifica, chunking e fusione con LM per un dato target di deploy.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Decodifica in modo greedy un output CTC creato a mano e calcola il WER rispetto a un riferimento.
2. **Medio.** Implementa correttamente la beam search con albero dei prefissi del Passo 2 (tieni conto della regola di fusione dei blank). Confrontala con la greedy su un dataset sintetico di 10 esempi.
3. **Difficile.** Usa `whisper-large-v3-turbo` su [LibriSpeech test-clean](https://www.openslr.org/12). Calcola il WER sulle prime 100 frasi. Confrontalo con i numeri pubblicati.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| CTC | La loss con il token blank | Marginale su tutti gli allineamenti frame-token; non AR. |
| RNN-T | La loss per lo streaming | CTC + predittore del token successivo; gestisce l'ordine delle parole. |
| Attention enc-dec | Stile Whisper | Encoder + decoder con cross-attention; la migliore qualità offline. |
| WER | Il numero che riporti | `(S+D+I)/N` a livello di parola. |
| Blank | Il vuoto | Token speciale in CTC che segnala "nessuna emissione in questo frame". |
| Fusione con LM | Modello linguistico esterno | Aggiunge log-probabilità pesate dell'LM durante la beam search. |
| VAD | Il filtro del silenzio | Voice activity detector; elimina il non-parlato. |

## Letture consigliate

- [Graves et al. (2006). Connectionist Temporal Classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf) — il paper su CTC.
- [Graves (2012). Sequence Transduction with RNNs](https://arxiv.org/abs/1211.3711) — il paper su RNN-T.
- [Radford et al. / OpenAI (2022). Whisper: Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) — il paper canonico del 2022; estensione v3-turbo nel 2024.
- [NVIDIA NeMo — Parakeet-TDT card](https://huggingface.co/nvidia/parakeet-tdt-1.1b) — leader dell'Open ASR Leaderboard 2026.
- [Hugging Face — Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) — benchmark live su oltre 25 modelli.
