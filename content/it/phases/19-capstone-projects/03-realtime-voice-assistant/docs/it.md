# Capstone 03 — Assistente vocale in tempo reale (da ASR a LLM a TTS)

> Un voice agent che dà la sensazione giusta ha una latenza end-to-end sotto gli 800ms, sa quando hai smesso di parlare, gestisce il barge-in e può chiamare uno strumento senza bloccarsi. Retell, Vapi, LiveKit Agents e Pipecat nel 2026 raggiungono tutti questo livello. Lo fanno con la stessa forma: un ASR in streaming, un turn-detector, un LLM in streaming e un TTS in streaming, tutti collegati via WebRTC con budget di latenza aggressivi a ogni passaggio. Costruiscine uno, misura WER, MOS e tasso di interruzioni sbagliate, ed eseguilo in presenza di perdita di pacchetti.

**Type:** Capstone
**Languages:** Python (agent + pipeline), TypeScript (web client, scheduler scaffold)
**Prerequisites:** Phase 6 (speech and audio), Phase 7 (transformers), Phase 11 (LLM engineering), Phase 13 (tools), Phase 14 (agents), Phase 17 (infrastructure)
**Phases exercised:** P6 · P7 · P11 · P13 · P14 · P17
**Time:** 30 hours

## Problema

La voce è stata la categoria di UX per l'AI che si è mossa più in fretta nel 2025-2026. Il tetto tecnico si è abbassato a ogni trimestre. OpenAI Realtime API, Gemini 2.5 Live, Cartesia Sonic-2, ElevenLabs Flash v3, LiveKit Agents 1.0 e Pipecat 0.0.70 rendono tutti raggiungibile un primo audio in uscita sotto gli 800ms. Il traguardo non è solo la latenza. È la sensazione dell'interazione: non interrompere l'utente, non farsi interrompere, riprendersi da un'interruzione a metà frase, chiamare uno strumento nel mezzo della conversazione senza bloccare l'audio, sopravvivere a reti mobili instabili.

Non ci arrivi mettendo insieme tre chiamate REST. L'architettura è uno streaming a pipeline da un capo all'altro. Costruiscila e i modi di guasto diventano visibili: un VAD tarato sull'audio telefonico che scatta sulla TV in sottofondo, un turn-detector che aspetta una punteggiatura che non arriva mai, un TTS che accumula 400ms di buffer prima di emettere. Il capstone consiste nel correggere questi problemi uno alla volta sotto carico e pubblicare un report di latenza e qualità.

## Concetto

La pipeline ha cinque stadi in streaming: **audio in ingresso** (WebRTC dal browser o dalla PSTN), **ASR** (trascrizioni parziali in streaming da Deepgram Nova-3 o faster-whisper), **rilevamento del turno** (VAD più un piccolo modello turn-detector che legge le trascrizioni parziali in cerca di indizi di completamento), **LLM** (token in streaming appena il turno è giudicato completo), **TTS** (audio in uscita in streaming entro ~200ms dal primo token dell'LLM).

Tre aspetti trasversali. **Barge-in**: quando l'utente inizia a parlare mentre l'agent sta parlando, il TTS si annulla e l'ASR riprende subito. **Uso degli strumenti**: le chiamate di funzione nel mezzo della conversazione (meteo, calendario) devono girare su un canale laterale senza bloccare l'audio; l'agent inserisce in anticipo un token di conferma («un attimo...») se la latenza supera i 300ms. **Backpressure**: con perdita di pacchetti, le trascrizioni parziali vengono trattenute, il VAD alza la soglia della speech-gate e l'agent evita di parlare sopra un messaggio non confermato.

Il traguardo di misura è quantitativo. WER sotto l'8% sul benchmark Hamming VAD a 15 dB di SNR. Primo audio in uscita con p50 sotto gli 800ms su 100 chiamate misurate. Tasso di interruzioni sbagliate sotto il 3%. MOS sopra 4.2 per il TTS. 50 chiamate concorrenti su una singola g5.xlarge. Questi numeri sono il deliverable.

## Architettura

```
browser / Twilio PSTN
        |
        v
   WebRTC / SIP edge
        |
        v
  LiveKit Agents 1.0  (or Pipecat 0.0.70)
        |
   +----+--------------+--------------+-----------------+
   |                   |              |                 |
   v                   v              v                 v
  ASR              VAD v5         turn-detector     side-channel
(Deepgram         (Silero)          (LiveKit)        tools
 Nova-3 /         speech-gate    completion score    (weather,
 Whisper-v3)      per 20ms        on partials        calendar)
   |                   |              |
   +--------+----------+--------------+
            v
        LLM (streaming)
     GPT-4o-realtime / Gemini 2.5 Flash /
     cascaded Claude Haiku 4.5
            |
            v
        TTS streaming
     Cartesia Sonic-2 / ElevenLabs Flash v3
            |
            v
     audio back to caller
            |
            v
   OpenTelemetry voice traces -> Langfuse
```

## Stack

- Trasporto: LiveKit Agents 1.0 (WebRTC) più gateway PSTN Twilio; Pipecat 0.0.70 come framework alternativo
- ASR: Deepgram Nova-3 (streaming, primo parziale sotto i 300ms) oppure faster-whisper Whisper-v3-turbo self-hosted
- VAD: Silero VAD v5 più il turn-detector di LiveKit (piccolo transformer che legge le trascrizioni parziali)
- LLM: OpenAI GPT-4o-realtime per un'integrazione stretta, Gemini 2.5 Flash Live, oppure Claude Haiku 4.5 in cascata (completamenti in streaming, percorso audio separato)
- TTS: Cartesia Sonic-2 (primo byte più rapido), ElevenLabs Flash v3, oppure Orpheus open source per il self-host
- Strumenti: canale laterale FastMCP per meteo/calendario/prenotazioni; l'agent emette in anticipo un filler se lo strumento impiega più di 300ms
- Osservabilità: span vocali OpenTelemetry, trace vocali Langfuse con riascolto dell'audio
- Deployment: una singola g5.xlarge (24GB di VRAM) per Whisper + Orpheus self-hosted; API hosted per la latenza più bassa

```figure
ce-voice-latency
```

## Costruiscilo

1. **Sessione WebRTC.** Avvia una room LiveKit e un client web che trasmette l'audio del microfono. Sul server, collega un worker dell'agent che entra nella room.

2. **ASR in streaming.** Invia frame PCM da 20ms a Deepgram Nova-3 (o faster-whisper su GPU). Sottoscrivi le trascrizioni parziali e finali. Registra la latenza di ogni parziale.

3. **VAD e turn detector.** Esegui Silero VAD v5 sul flusso di frame. All'evento di fine parlato, lancia il turn-detector di LiveKit sull'ultima trascrizione parziale. Dichiara «turno completo» solo quando il VAD rileva silenzio per 500ms e il turn-detector assegna un punteggio di completamento > 0.6.

4. **Stream dell'LLM.** A turno completo, avvia la chiamata all'LLM con la conversazione in corso più la trascrizione finale. Emetti i token in streaming. Al primo token, passa la mano al TTS.

5. **Stream del TTS.** Cartesia Sonic-2 restituisce chunk audio in streaming. Il primo chunk deve lasciare il server entro 200ms dal primo token dell'LLM. Emetti i chunk nella room LiveKit; il client li riproduce attraverso il jitter buffer WebRTC.

6. **Barge-in.** Quando il VAD rileva nuovo parlato dell'utente mentre il TTS sta riproducendo, annulla subito lo stream del TTS, scarta l'output rimanente dell'LLM e riarma l'ASR. Pubblica uno span `tts_canceled`.

7. **Canale laterale degli strumenti.** Registra meteo e calendario come strumenti di function calling. Quando vengono invocati, lancia la chiamata in modo concorrente; se non si risolve entro 300ms, fai emettere all'LLM «un attimo, controllo» come filler; riprendi quando lo strumento risponde.

8. **Harness di valutazione.** Registra 100 chiamate. Calcola il WER (rispetto a una trascrizione tenuta da parte), il tasso di interruzioni sbagliate (TTS annullato mentre l'utente era a metà frase), il p50 del primo audio in uscita, il MOS del TTS (umano o NISQA) e un test di jitter e perdita (scarta il 3% dei pacchetti).

9. **Test di carico.** Genera 50 chiamate concorrenti su una singola g5.xlarge con un chiamante sintetico. Misura il p95 sostenuto del primo audio in uscita.

## Usalo

```
caller: "what is the weather in tokyo tomorrow"
[asr  ] partial @280ms: "what is the"
[asr  ] partial @540ms: "what is the weather"
[turn ] completion score 0.82 at @820ms; commit
[llm  ] tool call emitted @880ms
[tool ] weather.tokyo tomorrow -> 68/52 partly cloudy @940ms
[llm  ] first token @990ms
[tts  ] first audio-out @1040ms: "Tokyo tomorrow will be partly cloudy..."
turn latency: 1040ms user-stop -> audio-out
```

## Mettilo in produzione

`outputs/skill-voice-agent.md` è il deliverable. Dato un dominio (assistenza clienti, prenotazioni o chiosco), avvia un agent LiveKit con la pipeline ASR/VAD/LLM/TTS tarata sul traguardo di misura. Rubrica:

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | Latenza end-to-end | p50 del primo audio in uscita sotto gli 800ms su 100 chiamate registrate |
| 20 | Qualità dell'alternanza dei turni | Tasso di interruzioni sbagliate sotto il 3% sul benchmark Hamming VAD |
| 20 | Correttezza nell'uso degli strumenti | Chiamate a strumenti nel mezzo della conversazione che restituiscono i dati giusti senza bloccare l'audio |
| 20 | Affidabilità con perdita di pacchetti | WER e stabilità dell'alternanza dei turni con il 3% di pacchetti scartati |
| 15 | Completezza dell'harness di valutazione | Misure riproducibili con configurazione pubblica |
| **100** | | |

## Esercizi

1. Sostituisci Deepgram Nova-3 con faster-whisper v3 turbo su una g5.xlarge. Misura il divario di latenza e di WER. Individua dove contano le scelte CPU contro GPU.

2. Aggiungi una policy di arbitraggio delle interruzioni: che cosa fa l'agent quando l'utente interrompe durante una chiamata a uno strumento? Confronta tre policy (annullamento immediato, finire lo strumento e poi fermarsi, mettere in coda il turno successivo).

3. Esegui un test avversario sul turn-detector: fai fare all'utente lunghe pause a metà frase. Regola la soglia di silenzio del VAD e la soglia del punteggio del turn-detector per ottenere il minor numero di interruzioni sbagliate senza superare i 900ms.

4. Distribuisci lo stesso agent sulla PSTN tramite Twilio. Confronta il primo audio in uscita della PSTN con quello di WebRTC. Spiega le differenze di jitter buffer e di codec.

5. Aggiungi il rilevamento dell'attività vocale per lingue diverse dall'inglese (giapponese, spagnolo). Misura il tasso di falsi scatti di Silero VAD v5 rispetto a fine-tuning specifici per lingua.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Rilevamento del turno | «Fine dell'enunciato» | Classificatore che, dati il silenzio del VAD e una trascrizione parziale, decide che l'utente ha finito di parlare |
| Barge-in | «Gestione delle interruzioni» | Annullare il TTS durante la riproduzione quando il VAD rileva nuovo parlato dell'utente |
| Primo audio in uscita | «Latenza» | Tempo da quando l'utente smette di parlare al primo pacchetto audio che lascia il server |
| VAD | «Speech gate» | Modello che classifica i frame audio come parlato o silenzio; Silero VAD v5 è lo standard del 2026 |
| Jitter buffer | «Smussatura dell'audio» | Buffer lato client che trattiene brevemente i pacchetti per assorbire la variabilità della rete |
| Filler | «Token di conferma» | Breve frase che l'agent emette per evitare il silenzio quando uno strumento è lento |
| MOS | «Mean opinion score» | Valutazione percettiva della qualità del parlato; NISQA è il proxy automatico |

## Letture consigliate

- [LiveKit Agents 1.0](https://github.com/livekit/agents) — framework di riferimento per agent WebRTC
- [Pipecat](https://github.com/pipecat-ai/pipecat) — framework alternativo per agent in streaming, orientato a Python
- [OpenAI Realtime API](https://platform.openai.com/docs/guides/realtime) — riferimento per i modelli vocali integrati
- [Deepgram Nova-3 documentation](https://developers.deepgram.com/docs) — riferimento per l'ASR in streaming
- [Silero VAD v5](https://github.com/snakers4/silero-vad) — modello VAD di riferimento
- [Cartesia Sonic-2](https://docs.cartesia.ai) — riferimento per il TTS a bassa latenza
- [Retell AI architecture](https://docs.retellai.com) — architettura di voice agent in produzione
- [Vapi.ai production stack](https://docs.vapi.ai) — riferimento alternativo di produzione
