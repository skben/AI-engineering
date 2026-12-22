# Voice Activity Detection e turn-taking — Silero, Cobra e il flush trick

> Ogni voice agent vive o muore su due decisioni: l'utente sta parlando adesso? Ha finito? La VAD risponde alla prima. Il rilevamento del turno (VAD + silence-hangover + modello semantico di endpoint) risponde alla seconda. Sbaglia una delle due e il tuo assistente o interrompe gli utenti o non smette più di parlare.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 11 (Real-Time Audio), Phase 6 · 12 (Voice Assistant)
**Time:** ~45 minutes

## Il problema

Un voice agent prende tre decisioni distinte a ogni chunk da 20 ms:

1. **Questo frame è parlato?** — VAD. Binaria, per frame.
2. **L'utente ha iniziato una nuova frase?** — rilevamento dell'onset.
3. **L'utente ha finito?** — end-pointing (fine del turno).

La risposta ingenua (soglia di energia) fallisce con qualsiasi rumore: traffico, tastiere, brusio di folla. La risposta del 2026: Silero VAD (aperta, basata su deep learning) + un modello di rilevamento del turno (endpointing semantico) + un silence hangover calibrato sulla VAD.

## Il concetto

![Cascata VAD: energia → Silero → turn-detector → flush trick](../assets/vad-turn-taking.svg)

### La cascata VAD a tre livelli

**Livello 1: energy gate.** Il più economico. Soglia RMS a -40 dBFS. Filtra il silenzio evidente, ma scatta con qualsiasi rumore sopra la soglia.

**Livello 2: Silero VAD** (2020-2026, MIT). 1M di parametri. Addestrata su più di 6000 lingue. Gira in ~1 ms per ogni chunk da 30 ms su un singolo thread CPU. 87.7% di TPR al 5% di FPR. Il default open-source.

**Livello 3: turn detector semantico.** Il modello di turn-detection di LiveKit (2024-2026) o un tuo piccolo classificatore. Distingue "pausa a metà frase" da "ho finito di parlare". Usa il contesto linguistico (intonazione + ultime parole), non solo il silenzio.

### Parametri chiave e relativi default

- **Soglia.** Silero produce una probabilità; classifica come parlato a &gt; 0.5 (default) o &gt; 0.3 (sensibile). Soglia più bassa = meno prime parole tagliate, più falsi positivi.
- **Durata minima del parlato.** Scarta il parlato più breve di 250 ms: di solito sono colpi di tosse o rumori della sedia.
- **Silence hangover (end-pointing).** Dopo che la VAD torna a 0, aspetta 500-800 ms prima di dichiarare la fine del turno. Troppo corto → interrompi l'utente. Troppo lungo → l'assistente sembra lento.
- **Buffer di pre-roll.** Conserva 300-500 ms di audio prima che la VAD scatti. Evita che "hey" venga tagliato.

### Il flush trick (Kyutai 2025)

I modelli STT in streaming hanno un ritardo di look-ahead (500 ms per Kyutai STT-1B, 2.5 s per STT-2.6B). Normalmente aspetteresti tutto quel tempo dopo la fine del parlato per avere la trascrizione. Il flush trick: quando la VAD segnala la fine del parlato, **invia un segnale di flush all'STT** che forza l'output immediato. L'STT elabora a ~4× il tempo reale, quindi il buffer da 500 ms si completa in ~125 ms.

End-to-end: 125 ms di VAD + flush dell'STT = latenza conversazionale.

### Confronto tra VAD nel 2026

| VAD | TPR @ 5% FPR | Latenza | Licenza |
|-----|--------------|---------|---------|
| WebRTC VAD (Google, 2013) | 50.0% | 30 ms | BSD |
| Silero VAD (2020-2026) | 87.7% | ~1 ms | MIT |
| Cobra VAD (Picovoice) | 98.9% | ~1 ms | commerciale |
| pyannote segmentation | 95% | ~10 ms | tipo MIT |

Silero è il default giusto. Cobra è l'upgrade per compliance e accuratezza. Una VAD basata solo sull'energia non ha posto nella produzione del 2026.

```figure
sp-vad-cascade
```

## Costruiscilo

### Passo 1: l'energy gate

```python
def energy_vad(chunk, threshold_dbfs=-40.0):
    rms = (sum(x * x for x in chunk) / len(chunk)) ** 0.5
    dbfs = 20.0 * math.log10(max(rms, 1e-10))
    return dbfs > threshold_dbfs
```

### Passo 2: Silero VAD in Python

```python
from silero_vad import load_silero_vad, get_speech_timestamps

vad = load_silero_vad()
audio = torch.tensor(waveform_16k, dtype=torch.float32)
segments = get_speech_timestamps(
    audio, vad, sampling_rate=16000,
    threshold=0.5,
    min_speech_duration_ms=250,
    min_silence_duration_ms=500,
    speech_pad_ms=300,
)
for s in segments:
    print(f"{s['start']/16000:.2f}s - {s['end']/16000:.2f}s")
```

### Passo 3: la state machine per la fine del turno

```python
class TurnDetector:
    def __init__(self, silence_hangover_ms=500, min_speech_ms=250):
        self.state = "idle"
        self.speech_ms = 0
        self.silence_ms = 0
        self.silence_hangover_ms = silence_hangover_ms
        self.min_speech_ms = min_speech_ms

    def update(self, is_speech, chunk_ms=20):
        if is_speech:
            self.speech_ms += chunk_ms
            self.silence_ms = 0
            if self.state == "idle" and self.speech_ms >= self.min_speech_ms:
                self.state = "speaking"
                return "START"
        else:
            self.silence_ms += chunk_ms
            if self.state == "speaking" and self.silence_ms >= self.silence_hangover_ms:
                self.state = "idle"
                self.speech_ms = 0
                return "END"
        return None
```

### Passo 4: lo scheletro del flush trick

```python
def flush_on_end(stt_client, audio_buffer):
    stt_client.send_audio(audio_buffer)
    stt_client.send_flush()
    return stt_client.recv_transcript(timeout_ms=150)
```

L'STT (Kyutai, Deepgram, AssemblyAI) deve supportare il flush perché funzioni. Whisper in streaming no: è basato su blocchi e aspetta sempre i chunk.

## Usalo

| Situazione | Scelta della VAD |
|-----------|-----------|
| Aperta, veloce, generale | Silero VAD |
| Call center commerciale | Cobra VAD |
| On-device (telefono) | Silero VAD ONNX |
| Ricerca / diarizzazione | pyannote segmentation |
| Fallback senza dipendenze | WebRTC VAD (legacy) |
| Serve qualità nella fine del turno | Silero + LiveKit turn-detector in cascata |

Regola pratica: non mettere mai in produzione una VAD basata solo sull'energia, a meno che tu non abbia davvero alternative.

## Insidie

- **Soglia fissa.** Funziona in ambienti silenziosi, fallisce in quelli rumorosi. Calibra sul dispositivo oppure passa a Silero.
- **Silence hangover troppo corto.** L'agent interrompe a metà frase. 500-800 ms è il punto ideale per il parlato conversazionale.
- **Hangover troppo lungo.** L'assistente sembra lento. Fai un A/B test con gli utenti target.
- **Nessun buffer di pre-roll.** Si perdono i primi 200-300 ms di audio dell'utente. Tieni sempre un pre-roll scorrevole.
- **Ignorare l'endpointing semantico.** "Hmm, fammi pensare..." contiene pause lunghe. Gli utenti odiano essere interrotti a metà pensiero. Usa il turn-detector di LiveKit o simili.

## Mettilo in produzione

Salva come `outputs/skill-vad-tuner.md`. Scegli modello VAD, soglia, hangover, pre-roll e strategia di rilevamento del turno per un carico di lavoro.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Simula una sequenza parlato + silenzio + parlato + colpi di tosse e mette alla prova tre livelli di VAD.
2. **Medio.** Installa `silero-vad`, elabora una registrazione di 5 minuti e regola la soglia per minimizzare sia le prime parole tagliate sia i falsi trigger. Riporta precision/recall.
3. **Difficile.** Costruisci un mini turn-detector: Silero VAD + un MLP a 3 layer sugli embedding delle ultime 10 parole (usa sentence-transformers). Addestralo su un dataset di fine turno etichettato a mano. Batti Silero da solo del 10% di F1.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| VAD | Rilevatore di voce | Binaria per frame: questo è parlato? |
| Turn detection | End-pointing | VAD + silence-hangover + endpoint semantico. |
| Silence hangover | Attesa dopo il parlato | Tempo da attendere prima di dichiarare la fine del turno; 500-800 ms. |
| Pre-roll | Buffer pre-parlato | Conserva 300-500 ms di audio prima che la VAD scatti. |
| Flush trick | Hack di Kyutai | VAD → flush dell'STT → 125 ms invece di 500 ms di ritardo. |
| Semantic endpoint | "Intendeva fermarsi?" | Classificatore ML che guarda le parole, non solo il silenzio. |
| TPR @ FPR 5% | Punto ROC | Benchmark standard per la VAD; 87.7% per Silero, 50% per WebRTC. |

## Letture consigliate

- [Silero VAD](https://github.com/snakers4/silero-vad) — la VAD open di riferimento.
- [Picovoice Cobra VAD](https://picovoice.ai/products/voice/voice-activity-detection/) — leader commerciale in accuratezza.
- [Kyutai — Unmute + flush trick](https://kyutai.org/stt) — il trucco ingegneristico sotto i 200 ms.
- [LiveKit — turn detection](https://docs.livekit.io/agents/logic/turns/) — endpointing semantico in produzione.
- [WebRTC VAD](https://webrtc.googlesource.com/src/) — la baseline legacy.
- [pyannote segmentation](https://github.com/pyannote/pyannote-audio) — segmentazione di livello diarizzazione.
