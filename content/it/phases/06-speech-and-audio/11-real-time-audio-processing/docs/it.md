# Elaborazione audio in tempo reale

> Le pipeline batch elaborano un file. Le pipeline in tempo reale elaborano i prossimi 20 millisecondi prima che arrivino i 20 successivi. Ogni AI conversazionale, studio di trasmissione e bot telefonico vive o muore di questo budget di latenza.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 6 · 02 (Spectrograms), Phase 6 · 04 (ASR), Phase 6 · 07 (TTS)
**Time:** ~75 minutes

## Il problema

Vuoi un assistente vocale che sembri vivo. La latenza umana nei turni di conversazione è di ~230 ms (dal silenzio alla risposta). Oltre i 500 ms sembra robotico; oltre i 1500 ms sembra rotto. Nel 2026 il budget per un ciclo completo **ascolta → capisci → rispondi → parla** è:

| Fase | Budget |
|-------|--------|
| Microfono → buffer | 20 ms |
| VAD | 10 ms |
| ASR (streaming) | 150 ms |
| LLM (primo token) | 100 ms |
| TTS (primo chunk) | 100 ms |
| Rendering → altoparlante | 20 ms |
| **Totale** | **~400 ms** |

Moshi (Kyutai, 2024) ha registrato 200 ms in full duplex. GPT-4o-realtime (2024) si attesta su ~320 ms. Le pipeline a cascata del 2022 andavano in produzione con 2500 ms. Il miglioramento di 10× è arrivato da tre tecniche: (1) streaming ovunque, (2) pipelining asincrono con risultati parziali, (3) generazione interrompibile.

## Il concetto

![Pipeline audio in streaming con ring buffer, gate VAD, interruzione](../assets/real-time.svg)

**Frame / chunk / finestra.** L'audio in tempo reale scorre in blocchi di dimensione fissa. Una scelta comune: 20 ms (320 campioni a 16 kHz). Tutto ciò che sta a valle deve tenere questo ritmo.

**Ring buffer.** Buffer circolare di dimensione fissa. Il thread produttore scrive nuovi frame, il thread consumatore li legge. Evita allocazioni nel percorso critico. Dimensione ≈ latenza massima × frequenza di campionamento; un ring da 2 secondi a 16 kHz = 32,000 campioni.

**VAD (Voice Activity Detection, rilevamento dell'attività vocale).** Blocca il lavoro a valle quando nessuno sta parlando. Silero VAD 4.0 (2024) gira in <1 ms per frame da 30 ms su CPU. `webrtcvad` è l'alternativa più vecchia.

**ASR in streaming.** Modelli che emettono trascrizioni parziali man mano che arriva l'audio. Parakeet-CTC-0.6B in modalità streaming (NeMo, 2024) ottiene il 2–5% di WER con 320 ms di latenza. Whisper-Streaming (Macháček et al., 2023) divide Whisper in chunk per un quasi-streaming con ~2 s di latenza.

**Interruzione.** Quando l'utente parla mentre l'assistente sta parlando, devi (a) rilevare l'intervento (barge-in), (b) fermare il TTS, (c) scartare il resto dell'output dell'LLM. Il tutto entro 100 ms, altrimenti l'utente percepisce un assistente sordo.

**Trasporto WebRTC Opus.** Frame da 20 ms, 48 kHz, bitrate adattivo 8–128 kbps. È lo standard per browser e mobile. LiveKit, Daily.co e Pion sono gli stack del 2026 per costruire app vocali.

**Jitter buffer.** I pacchetti di rete arrivano fuori ordine o in ritardo. Il jitter buffer li riordina e li uniforma; troppo piccolo → buchi udibili, troppo grande → latenza. Tipicamente 60–80 ms.

### Trappole comuni

- **Contesa tra thread.** Il GIL di Python + modelli pesanti possono affamare il thread audio. Usa una libreria audio con callback in C (sounddevice, PortAudio) e tieni Python fuori dal percorso critico.
- **Latenza della conversione di frequenza di campionamento.** Ricampionare dentro la pipeline aggiunge 5–20 ms. Ricampiona all'inizio oppure usa un resampler a latenza zero (PolyPhase, `soxr_hq`).
- **Riscaldamento del TTS.** Anche un TTS veloce come Kokoro ha un riscaldamento di 100–200 ms alla prima richiesta. Tieni il modello in cache e scaldalo con un'esecuzione fittizia prima del primo turno reale.
- **Cancellazione dell'eco.** Senza AEC, l'output del TTS rientra nel microfono e attiva l'ASR sulla voce stessa del bot. WebRTC AEC3 è il default open source.

```figure
nyquist-aliasing
```

## Costruiscilo

### Passo 1: ring buffer

```python
import collections

class RingBuffer:
    def __init__(self, capacity):
        self.buf = collections.deque(maxlen=capacity)
    def write(self, frame):
        self.buf.extend(frame)
    def read(self, n):
        return [self.buf.popleft() for _ in range(min(n, len(self.buf)))]
    def level(self):
        return len(self.buf)
```

La capacità determina la latenza massima di buffering. 32,000 campioni a 16 kHz = 2 s.

### Passo 2: gate VAD

```python
def simple_energy_vad(frame, threshold=0.01):
    return sum(x * x for x in frame) / len(frame) > threshold ** 2
```

In produzione sostituiscilo con Silero VAD:

```python
import torch
vad, _ = torch.hub.load("snakers4/silero-vad", "silero_vad")
is_speech = vad(torch.tensor(frame), 16000).item() > 0.5
```

### Passo 3: ASR in streaming

```python
# Parakeet-CTC-0.6B streaming via NeMo
from nemo.collections.asr.models import EncDecCTCModelBPE
asr = EncDecCTCModelBPE.from_pretrained("nvidia/parakeet-ctc-0.6b")
# chunk_ms=320 ms, look_ahead_ms=80 ms
for chunk in audio_stream():
    partial_text = asr.transcribe_streaming(chunk)
    print(partial_text, end="\r")
```

### Passo 4: gestore delle interruzioni

```python
class Dialog:
    def __init__(self):
        self.tts_task = None

    def on_user_speech(self, frame):
        if self.tts_task and not self.tts_task.done():
            self.tts_task.cancel()   # barge-in
        # then feed to streaming ASR

    def on_final_user_utterance(self, text):
        self.tts_task = asyncio.create_task(self.reply(text))

    async def reply(self, text):
        async for tts_chunk in llm_then_tts(text):
            speaker.write(tts_chunk)
```

Si regge su I/O asincrono e streaming TTS annullabile. peerconnection.stop() di WebRTC sulla traccia audio è il modo canonico.

## Usalo

Lo stack del 2026:

| Layer | Scelta |
|-------|------|
| Trasporto | LiveKit (WebRTC) o Pion (Go) |
| VAD | Silero VAD 4.0 |
| ASR in streaming | Parakeet-CTC-0.6B o Whisper-Streaming |
| Primo token LLM | Groq, Cerebras, vLLM-streaming |
| TTS in streaming | Kokoro o ElevenLabs Turbo v2.5 |
| Cancellazione dell'eco | WebRTC AEC3 |
| Nativo end-to-end | OpenAI Realtime API o Moshi |

## Insidie

- **Bufferizzare 500 ms per sicurezza.** Il buffer *è* il tuo pavimento di latenza. Riducilo.
- **Non fissare la priorità dei thread.** Callback audio su un thread con priorità più bassa della UI = glitch sotto carico.
- **Chunk TTS troppo piccoli.** Chunk sotto i 200 ms rendono udibili gli artefatti del vocoder. Chunk da 320 ms sono il punto ideale.
- **Nessun jitter buffer.** Le reti reali hanno jitter; senza uniformazione senti dei pop.
- **Gestione degli errori a colpo singolo.** Le pipeline audio devono essere a prova di crash. Una sola eccezione uccide la sessione.

## Mettilo in produzione

Salva come `outputs/skill-realtime-designer.md`. Progetta una pipeline audio in tempo reale con budget di latenza concreti per ogni fase.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Simula un ring buffer + VAD a energia; stampa le latenze delle fasi per uno stream finto di 10 secondi.
2. **Medio.** Usando `sounddevice`, costruisci un ciclo passthrough che elabora il tuo microfono in frame da 20 ms e stampa lo stato del VAD a ogni frame.
3. **Difficile.** Costruisci un test d'eco full duplex con `aiortc`: browser → WebRTC → Python → WebRTC → browser. Misura la latenza glass-to-glass con un impulso a 1 kHz.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Ring buffer | La coda circolare | FIFO di dimensione fissa, lock-free (o con lock SPSC), per frame audio. |
| VAD | Gate del silenzio | Modello o euristica che distingue parlato da non parlato. |
| ASR in streaming | STT in tempo reale | Emette testo parziale man mano che arriva l'audio; lookahead limitato. |
| Jitter buffer | Uniformatore di rete | Coda che riordina i pacchetti fuori ordine; tipicamente 60–80 ms. |
| AEC | Cancellazione dell'eco | Sottrae il percorso di ritorno dall'altoparlante al microfono. |
| Barge-in | Interruzione dell'utente | Il sistema rileva il parlato dell'utente durante il TTS; deve annullare la riproduzione. |
| Full duplex | Simultaneo in entrambe le direzioni | Utente e bot possono parlare nello stesso momento; Moshi è full duplex. |

## Letture consigliate

- [Macháček et al. (2023). Whisper-Streaming](https://arxiv.org/abs/2307.14743): Whisper quasi-streaming a chunk.
- [Kyutai (2024). Moshi](https://kyutai.org/Moshi.pdf): full duplex con 200 ms di latenza.
- [Framework LiveKit Agents (2024)](https://docs.livekit.io/agents/): orchestrazione di agent audio in produzione.
- [Repository di Silero VAD](https://github.com/snakers4/silero-vad): VAD sotto 1 ms, Apache 2.0.
- [Paper di WebRTC AEC3](https://webrtc.googlesource.com/src/+/main/modules/audio_processing/aec3/): cancellazione dell'eco open source.
