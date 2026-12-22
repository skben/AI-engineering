# Costruisci una pipeline per assistente vocale: il progetto finale della Fase 6

> Tutto quello che hai visto nelle lezioni 01-11, cucito insieme. Costruisci un assistente vocale che ascolta, ragiona e risponde a voce. Nel 2026 è un problema di ingegneria risolto, non un problema di ricerca, ma sono i dettagli di integrazione a decidere se arriva in produzione.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 04, 05, 06, 07, 11; Phase 11 · 09 (Function Calling); Phase 14 · 01 (Agent Loop)
**Time:** ~120 minutes

## Il problema

Costruisci un assistente end-to-end che:

1. Cattura l'input del microfono (16 kHz mono).
2. Rileva inizio e fine del parlato dell'utente.
3. Trascrive in streaming.
4. Passa la trascrizione a un LLM che può chiamare strumenti (timer, meteo, calendario).
5. Invia in streaming il testo dell'LLM a un TTS.
6. Riproduce l'audio all'utente.
7. Si ferma se l'utente interrompe a metà risposta.

Obiettivo di latenza: il primo byte audio del TTS entro 800 ms dalla fine dell'enunciato dell'utente, su una CPU da laptop. Obiettivo di qualità: nessuna parola persa, nessun sottotitolo allucinato sul silenzio, nessuna fuga di clonazione vocale, nessuna prompt injection riuscita.

## Il concetto

![Pipeline dell'assistente vocale: microfono → VAD → STT → LLM+strumenti → TTS → altoparlante](../assets/voice-assistant.svg)

### I sette componenti

1. **Cattura audio.** Microfono → 16 kHz mono → chunk da 20 ms. Di solito `sounddevice` in Python, oppure AudioUnit/ALSA/WASAPI nativi in produzione.
2. **VAD (Lezione 11).** Silero VAD con soglia 0.5, parlato minimo 250 ms, coda di silenzio 500 ms. Segnala "inizio" e "fine".
3. **STT in streaming (Lezioni 4-5).** Whisper-streaming, Parakeet-TDT o Deepgram Nova-3 (API). Trascrizioni parziali + finali.
4. **LLM con tool calling.** GPT-4o / Claude 3.5 / Gemini 2.5 Flash. Schema JSON per gli strumenti. Token in streaming.
5. **TTS in streaming (Lezione 7).** Kokoro-82M (il più veloce tra gli aperti) o Cartesia Sonic (commerciale). Avvia il TTS dopo 20 token dell'LLM.
6. **Riproduzione.** Uscita sull'altoparlante; codifica Opus per reti a bassa banda.
7. **Gestore delle interruzioni.** Se il VAD scatta durante la riproduzione del TTS, ferma la riproduzione, annulla l'LLM, riavvia l'STT.

### Le tre modalità di guasto che incontrerai

1. **Prima parola tagliata.** Il VAD parte un attimo troppo tardi. Il "hey" dell'utente manca. Usa una soglia di inizio a 0.3, non 0.5.
2. **Confusione da interruzione a metà risposta.** L'LLM continua a generare dopo l'interruzione dell'utente; l'assistente parla sopra l'utente. Collega VAD → annulla-LLM.
3. **Allucinazione sul silenzio.** Whisper produce "Thanks for watching" sui frame silenziosi di riscaldamento. Filtra sempre con il VAD.

### Stack di riferimento in produzione nel 2026

| Stack | Latenza | Licenza | Note |
|-------|---------|---------|-------|
| LiveKit + Deepgram + GPT-4o + Cartesia | 350-500 ms | API commerciale | Default del settore nel 2026 |
| Pipecat + Whisper-streaming + GPT-4o + Kokoro | 500-800 ms | per lo più aperto | Adatto al fai-da-te |
| Moshi (full duplex) | 200-300 ms | CC-BY 4.0 | Modello unico; architettura diversa, lezione 15 |
| Vapi / Retell (gestiti) | 300-500 ms | commerciale | Il più veloce da lanciare; personalizzazione limitata |
| Whisper.cpp + llama.cpp + Kokoro-ONNX | offline | aperto | Privacy / edge |

```figure
v4-voice-latency
```

## Costruiscilo

### Passo 1: cattura del microfono a chunk (pseudocodice)

```python
import sounddevice as sd

def mic_stream(chunk_ms=20, sr=16000):
    q = queue.Queue()
    def cb(indata, frames, time, status):
        q.put(indata.copy().flatten())
    with sd.InputStream(channels=1, samplerate=sr, blocksize=int(sr * chunk_ms/1000), callback=cb):
        while True:
            yield q.get()
```

### Passo 2: cattura del turno filtrata dal VAD

```python
def capture_turn(stream, vad, pre_roll_ms=300, silence_ms=500):
    buf, pre, triggered = [], collections.deque(maxlen=pre_roll_ms // 20), False
    silent = 0
    for chunk in stream:
        pre.append(chunk)
        if vad(chunk):
            if not triggered:
                buf = list(pre)
                triggered = True
            buf.append(chunk)
            silent = 0
        elif triggered:
            silent += 20
            buf.append(chunk)
            if silent >= silence_ms:
                return b"".join(buf)
```

### Passo 3: STT in streaming → LLM → TTS

```python
async def turn(audio_bytes):
    transcript = await stt.transcribe(audio_bytes)
    async for token in llm.stream(transcript):
        async for audio in tts.stream(token):
            await speaker.play(audio)
```

### Passo 4: tool calling dentro il ciclo dell'LLM

```python
tools = [
    {"name": "get_weather", "parameters": {"location": "string"}},
    {"name": "set_timer", "parameters": {"seconds": "int"}},
]

async for chunk in llm.stream(user_text, tools=tools):
    if chunk.type == "tool_call":
        result = dispatch(chunk.name, chunk.args)
        continue_streaming(result)
    if chunk.type == "text":
        await tts.stream(chunk.text)
```

### Passo 5: gestione delle interruzioni

```python
tts_task = asyncio.create_task(tts_loop())
while True:
    chunk = await mic.get()
    if vad(chunk):
        tts_task.cancel()
        await speaker.stop()
        await new_turn()
        break
```

## Usalo

Guarda `code/main.py` per una simulazione eseguibile che collega tutti e sette i componenti con modelli stub, così vedi la forma della pipeline anche senza hardware. Per un'implementazione reale, sostituisci gli stub con:

- `silero-vad` (`pip install silero-vad`)
- `deepgram-sdk` o `openai-whisper`
- `openai` (`gpt-4o`) o `anthropic`
- `kokoro` o `cartesia`
- `sounddevice` per l'I/O

## Insidie

- **Registrare dati personali per sempre.** L'audio completo dei turni è un dato personale (PII) nella maggior parte delle giurisdizioni. Conservazione di 30 giorni, cifrato a riposo.
- **Nessun barge-in.** Gli utenti interromperanno. Il tuo assistente deve smettere di parlare.
- **TTS bloccante.** Un TTS sincrono blocca l'event loop. Usa l'asincronia o un thread separato.
- **Nessuna gestione degli errori nelle chiamate agli strumenti.** Gli strumenti falliscono. L'LLM deve ricevere l'errore + riprovare una volta, poi degradare con eleganza.
- **Filtri anti-allucinazione troppo zelanti.** Filtra troppo e l'assistente ripete "Non posso aiutarti con questo." Filtra troppo poco e dice qualsiasi cosa. Calibra su un set di validazione separato.
- **Nessuna opzione di wake word.** L'ascolto continuo è un rischio per la privacy. Aggiungi un gate con wake word (Porcupine o openWakeWord).

## Mettilo in produzione

Salva come `outputs/skill-voice-assistant-architect.md`. Dati vincoli di budget, scala, lingua e conformità, produci la specifica di uno stack completo.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Simula un turno completo end-to-end con moduli stub e stampa la latenza di ogni fase.
2. **Medio.** Sostituisci lo stub STT con un vero modello Whisper su un `.wav` preregistrato. Misura il WER e la latenza end-to-end.
3. **Difficile.** Aggiungi il tool calling: implementa `get_weather` (qualsiasi API) e `set_timer`. Fai passare l'LLM attraverso gli strumenti e verifica che, quando l'utente dice "imposta un timer di 5 minuti", scatti la funzione giusta e la risposta vocale lo confermi.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Turno | Un giro utente + assistente | Un parlato dell'utente delimitato dal VAD + una risposta LLM-TTS. |
| Barge-in | Interruzione | L'utente parla mentre l'assistente parla; l'assistente si ferma. |
| Wake word | "Hey assistente" | Rilevatore di una parola chiave breve; Porcupine, Snowboy, openWakeWord. |
| End-pointing | Fine del turno | Decisione VAD + silenzio minimo che l'utente ha finito. |
| Pre-roll | Buffer pre-parlato | Conserva 200-400 ms di audio prima che scatti il VAD per non tagliare la prima parola. |
| Chiamata a strumento | Invocazione di funzione | L'LLM emette JSON; il runtime la smista; il risultato rientra nel ciclo. |

## Letture consigliate

- [LiveKit: quickstart per voice agent](https://docs.livekit.io/agents/): riferimento di livello produttivo.
- [Pipecat: esempi di voice agent](https://github.com/pipecat-ai/pipecat): framework adatto al fai-da-te.
- [OpenAI Realtime API](https://platform.openai.com/docs/guides/realtime): il percorso gestito nativo per la voce.
- [Kyutai Moshi](https://github.com/kyutai-labs/moshi): riferimento full duplex (Lezione 15).
- [Porcupine wake-word](https://picovoice.ai/products/porcupine/): gate con wake word.
- [Anthropic: guida all'uso degli strumenti](https://docs.anthropic.com/en/docs/build-with-claude/tool-use): function calling con gli LLM.
