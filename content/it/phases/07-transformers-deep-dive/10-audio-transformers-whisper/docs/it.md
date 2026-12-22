# Transformer per l'audio — L'architettura di Whisper

> L'audio è un'immagine della frequenza nel tempo. Whisper è un ViT che mangia spettrogrammi mel e risponde a parole.

**Type:** Learn
**Languages:** Python, Rust
**Prerequisites:** Phase 7 · 05 (Full Transformer), Phase 7 · 08 (Encoder-Decoder), Phase 7 · 09 (ViT)
**Time:** ~45 minutes

## Il problema

Prima di Whisper (OpenAI, Radford et al. 2022), lo stato dell'arte del riconoscimento vocale automatico (ASR) voleva dire wav2vec 2.0 e HuBERT: estrattori di feature auto-supervisionati più una head sottoposta a fine-tuning. Alta qualità, pipeline di dati costose, fragilità al cambio di dominio. Il riconoscimento vocale multilingue richiedeva modelli separati per ogni famiglia di lingue.

Whisper ha fatto tre scommesse:

1. **Addestrare su tutto.** 680,000 ore di audio con etichette deboli raccolto da internet, in 97 lingue. Nessun corpus accademico pulito. Nessuna etichetta fonetica.
2. **Un unico modello multi-task.** Un solo decoder addestrato congiuntamente su trascrizione, traduzione, rilevamento dell'attività vocale, identificazione della lingua e timestamp, tramite token di compito.
3. **Transformer encoder-decoder standard.** L'encoder consuma spettrogrammi log-mel. Il decoder produce token di testo in modo autoregressivo. Niente vocoder, niente CTC, niente HMM.

Il risultato: Whisper large-v3 è robusto rispetto ad accenti, rumore e lingue che non hanno alcun dato etichettato pulito. Nel 2026 è il front-end vocale predefinito di ogni assistente vocale open source e della maggior parte di quelli commerciali.

## Il concetto

![Pipeline di Whisper: audio → mel → encoder → decoder → testo](../assets/whisper.svg)

### Passo 1 — ricampionamento + finestre

Audio a 16 kHz. Taglia/riempi a 30 secondi. Calcola lo spettrogramma log-mel: 80 bin mel, passo di 10 ms → ~3,000 frame × 80 feature. Questa è l'"immagine di input" che Whisper vede.

### Passo 2 — stem convoluzionale

Due layer Conv1D con kernel 3 e stride 2 riducono i 3,000 frame a 1,500. Dimezzano la lunghezza della sequenza senza aggiungere molti parametri.

### Passo 3 — encoder

Un transformer encoder a 24 layer (per il modello large) su 1,500 timestep. Encoding posizionale sinusoidale, self-attention, FFN con GELU. Produce 1,500 × 1,280 hidden state.

### Passo 4 — decoder

Un transformer decoder a 24 layer. Produce in modo autoregressivo token da un vocabolario BPE che è un sovrainsieme di quello di GPT-2, con alcuni token speciali specifici per l'audio.

### Passo 5 — token di compito

Il prompt del decoder inizia con token di controllo che dicono al modello cosa fare:

```
<|startoftranscript|>  <|en|>  <|transcribe|>  <|0.00|>
```

oppure

```
<|startoftranscript|>  <|fr|>  <|translate|>   <|0.00|>
```

Il modello è stato addestrato con questa convenzione. Controlli il compito con il prefisso. È l'equivalente 2026 dell'instruction tuning, ma applicato alla voce.

### Passo 6 — output

Beam search (larghezza 5) con una soglia sulla log-probabilità. Quando il token `<|notimestamps|>` è assente, i timestamp vengono predetti ogni 0.02 secondi di audio.

### Dimensioni di Whisper

| Modello | Parametri | Layer | d_model | Head | VRAM (fp16) |
|-------|--------|--------|---------|-------|-------------|
| Tiny | 39M | 4 | 384 | 6 | ~1 GB |
| Base | 74M | 6 | 512 | 8 | ~1 GB |
| Small | 244M | 12 | 768 | 12 | ~2 GB |
| Medium | 769M | 24 | 1024 | 16 | ~5 GB |
| Large | 1550M | 32 | 1280 | 20 | ~10 GB |
| Large-v3 | 1550M | 32 | 1280 | 20 | ~10 GB |
| Large-v3-turbo | 809M | 32 | 1280 | 20 | ~6 GB (decoder a 4 layer) |

Large-v3-turbo (2024) ha ridotto il decoder da 32 layer a 4. Decodifica 8× più veloce con un peggioramento inferiore a 1 punto di WER. È questo sblocco della velocità di decodifica il motivo per cui Whisper-turbo è la scelta predefinita per i voice agent in tempo reale nel 2026.

### Cosa Whisper non fa

- Niente diarizzazione (chi sta parlando). Per quella abbinalo a pyannote.
- Niente streaming in tempo reale nativo: la finestra di 30 secondi è fissa. I wrapper moderni (`faster-whisper`, `WhisperX`) aggiungono lo streaming tramite VAD + sovrapposizione.
- Niente contesto lungo oltre i 30 s senza chunking esterno. In pratica funziona bene, perché per trascrivere il parlato umano raramente serve un contesto a lungo raggio.

### Il panorama del 2026

| Compito | Modello | Note |
|------|-------|-------|
| ASR inglese | Whisper-turbo, Moonshine | Moonshine è 4× più veloce sull'edge |
| ASR multilingue | Whisper-large-v3 | 97 lingue |
| ASR in streaming | faster-whisper + VAD | Obiettivi di latenza di 150 ms raggiungibili |
| TTS | Piper, XTTS-v2, Kokoro | Schema encoder-decoder, ma con la forma di Whisper |
| Audio + linguaggio | AudioLM, SeamlessM4T | Token di testo + token audio in un unico transformer |

```figure
n5-mel-decode
```

## Costruiscilo

Vedi `code/main.py`. Non addestriamo Whisper: costruiamo la pipeline dello spettrogramma log-mel + il formattatore del prompt con i token di compito. Sono le parti che tocchi davvero in produzione.

### Passo 1: sintetizza l'audio

Genera un'onda sinusoidale di 1 secondo a 440 Hz campionata a 16 kHz. 16,000 campioni.

### Passo 2: spettrogramma log-mel (semplificato)

Lo spettrogramma mel completo richiede la FFT. Facciamo una versione semplificata con suddivisione in frame + energia per frame, che mostra la pipeline senza richiedere `librosa`:

```python
def frame_signal(x, frame_size=400, hop=160):
    frames = []
    for start in range(0, len(x) - frame_size + 1, hop):
        frames.append(x[start:start + frame_size])
    return frames
```

Frame = 25 ms, hop = 10 ms. Corrisponde alle finestre di Whisper. A scopo didattico, l'energia per frame sostituisce i bin mel.

### Passo 3: riempi fino a 30 s

Whisper elabora sempre chunk di 30 secondi. Riempi (o taglia) lo spettrogramma a 3,000 frame.

### Passo 4: costruisci i token del prompt

```python
def whisper_prompt(lang="en", task="transcribe", timestamps=True):
    tokens = ["<|startoftranscript|>", f"<|{lang}|>", f"<|{task}|>"]
    if not timestamps:
        tokens.append("<|notimestamps|>")
    return tokens
```

Questa è tutta la superficie di controllo del compito. Un prefisso di 4 token.

## Usalo

```python
import whisper
model = whisper.load_model("large-v3-turbo")
result = model.transcribe("meeting.wav", language="en", task="transcribe")
print(result["text"])
print(result["segments"][0]["start"], result["segments"][0]["end"])
```

Più veloce, compatibile con OpenAI:

```python
from faster_whisper import WhisperModel
model = WhisperModel("large-v3-turbo", compute_type="int8_float16")
segments, info = model.transcribe("meeting.wav", vad_filter=True)
for s in segments:
    print(f"{s.start:.2f} - {s.end:.2f}: {s.text}")
```

**Quando scegliere Whisper nel 2026:**

- ASR multilingue con un solo modello.
- Trascrizione robusta di audio rumoroso e vario.
- ASR per ricerca / prototipi: il punto di partenza più rapido.

**Quando scegliere altro:**

- Streaming a latenza ultra-bassa sull'edge: Moonshine batte Whisper a parità di qualità.
- AI conversazionale in tempo reale che richiede meno di 200 ms: un ASR dedicato allo streaming.
- Diarizzazione degli speaker: Whisper non la fa; aggiungi pyannote.

## Mettilo in produzione

Vedi `outputs/skill-asr-configurator.md`. La skill sceglie un modello ASR, i parametri di decodifica e la pipeline di pre-elaborazione per una nuova applicazione vocale.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Conferma che il numero di frame per un segnale di 1 secondo a 16 kHz con hop di 10 ms è ~100 frame. Per 30 secondi: ~3,000 frame.
2. **Medio.** Costruisci lo spettrogramma log-mel completo usando `numpy.fft`. Verifica che gli 80 bin mel coincidano con `librosa.feature.melspectrogram(n_mels=80)` a meno dell'errore numerico.
3. **Difficile.** Implementa l'inferenza in streaming: dividi l'audio in finestre di 10 s con 2 s di sovrapposizione, esegui Whisper su ogni chunk, unisci le trascrizioni. Misura il word-error rate rispetto a un passaggio singolo su un campione di podcast di 5 minuti.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Spettrogramma mel | "Immagine dell'audio" | Rappresentazione 2D: bin di frequenza su un asse, frame temporali sull'altro; energia in scala logaritmica per ogni cella. |
| Log-mel | "Quello che vede Whisper" | Spettrogramma mel passato attraverso un logaritmo; approssima la percezione umana del volume. |
| Frame | "Una fetta di tempo" | Una finestra di campioni di 25 ms; le finestre si sovrappongono con passo di 10 ms. |
| Token di compito | "Prefisso del prompt per la voce" | Token speciali come `<\|transcribe\|>` / `<\|translate\|>` nel prompt del decoder. |
| Voice activity detection (VAD) | "Trova il parlato" | Filtro che rimuove il silenzio prima dell'ASR; taglia i costi in modo enorme. |
| CTC | "Connectionist Temporal Classification" | Loss classica dell'ASR per addestrare senza allineamento; Whisper NON la usa. |
| Whisper-turbo | "Decoder piccolo, encoder completo" | Encoder di large-v3 + decoder a 4 layer; decodifica 8× più veloce. |
| Faster-whisper | "Il wrapper di produzione" | Reimplementazione in CTranslate2; quantizzazione int8; 4× più veloce del riferimento di OpenAI. |

## Letture consigliate

- [Radford et al. (2022). Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) — il paper di Whisper.
- [Repo OpenAI Whisper](https://github.com/openai/whisper) — codice di riferimento + pesi del modello. Leggi `whisper/model.py` per vedere lo stem Conv1D + encoder + decoder dall'inizio alla fine in ~400 righe.
- [OpenAI Whisper — `whisper/decoding.py`](https://github.com/openai/whisper/blob/main/whisper/decoding.py) — qui c'è la logica di beam search + token di compito descritta nei Passi 5–6; 500 righe, del tutto leggibili.
- [Baevski et al. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477) — il precursore; in alcuni contesti le sue feature sono ancora lo stato dell'arte.
- [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) — wrapper di produzione, 4× più veloce del riferimento.
- [Jia et al. (2024). Moonshine: Speech Recognition for Live Transcription and Voice Commands](https://arxiv.org/abs/2410.15608) — ASR del 2024 adatto all'edge, con la forma di Whisper ma più piccolo.
- [Blog di HuggingFace — "Fine-Tune Whisper For Multilingual ASR with 🤗 Transformers"](https://huggingface.co/blog/fine-tune-whisper) — la ricetta di fine-tuning canonica, compresi il preprocessore dello spettrogramma mel e la gestione dei timestamp a livello di token.
- [HuggingFace `modeling_whisper.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/modeling_whisper.py) — implementazione completa (encoder, decoder, cross-attention, generazione) che rispecchia il diagramma dell'architettura della lezione.
