# Agent vocali: Pipecat e LiveKit

> Gli agent vocali sono una categoria di produzione di prima classe nel 2026. Pipecat ti dà una pipeline Python basata su frame (VAD → STT → LLM → TTS → trasporto). LiveKit Agents collega i modelli AI agli utenti via WebRTC. Gli obiettivi di latenza in produzione si attestano a 450–600ms end-to-end per gli stack premium.

**Type:** Learn
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 01 (Agent Loop), Phase 14 · 12 (Workflow Patterns)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Descrivere la pipeline basata su frame di Pipecat: DOWNSTREAM (da sorgente a destinazione) e UPSTREAM (controllo).
- Nominare le fasi canoniche della pipeline vocale e quali trasporti supporta Pipecat.
- Spiegare le due classi di agent vocali di LiveKit Agents (MultimodalAgent, VoicePipelineAgent) e quando si adatta ciascuna.
- Riassumere le aspettative di latenza in produzione del 2026 e come guidano le scelte architetturali.

## Il problema

Gli agent vocali non sono un loop di testo con un TTS appiccicato. I budget di latenza sono brutali (~600ms), l'audio parziale è la norma, il rilevamento del turno è un modello e i trasporti vanno dalla telefonia SIP al WebRTC. O costruisci una pipeline basata su frame (Pipecat) oppure ti appoggi a una piattaforma (LiveKit).

## Il concetto

### Pipecat (pipecat-ai/pipecat)

- Framework Python per pipeline basate su frame.
- Catena `Frame` → `FrameProcessor`.
- Due direzioni di flusso:
  - **DOWNSTREAM** — da sorgente a destinazione (audio in ingresso, TTS in uscita).
  - **UPSTREAM** — feedback e controllo (cancellazione, metriche, barge-in).
- `PipelineTask` gestisce il ciclo di vita con eventi (`on_pipeline_started`, `on_pipeline_finished`, `on_idle_timeout`) e osservatori per metriche/tracing/RTVI.

Pipeline tipica:

```
VAD (Silero) → STT → LLM (context alternates user/assistant) → TTS → transport
```

Trasporti: Daily, LiveKit, SmallWebRTCTransport, FastAPI WebSocket, WhatsApp.

Pipecat Flows aggiunge conversazioni strutturate (macchine a stati). Pipecat Cloud è il runtime gestito.

### LiveKit Agents (livekit/agents)

- Collega i modelli AI agli utenti via WebRTC.
- Concetti chiave: `Agent`, `AgentSession`, `entrypoint`, `AgentServer`.
- Due classi di agent vocali:
  - **MultimodalAgent** — audio diretto tramite OpenAI Realtime o equivalente.
  - **VoicePipelineAgent** — cascata STT → LLM → TTS; dà controllo a livello di testo.
- Rilevamento semantico del turno tramite un modello transformer.
- Integrazione MCP nativa.
- Telefonia via SIP.
- Oltre 50 modelli senza chiavi API tramite LiveKit Inference; oltre 200 altri tramite plugin.

### Piattaforme commerciali

Vapi (~450–600ms su uno stack premium ottimizzato) e Retell (~600ms end-to-end su 180 chiamate di test) si costruiscono sopra di queste. Scegli una piattaforma quando vuoi uno stack vocale gestito senza un team WebRTC.

### Dove questo pattern va storto

- **Nessuna gestione del barge-in.** L'utente interrompe; l'agent continua a parlare. Richiede frame di cancellazione UPSTREAM in Pipecat, un equivalente in LiveKit.
- **Confidenza dell'STT ignorata.** Trascrizioni a bassa confidenza date all'LLM come se fossero vangelo. Filtra sulla confidenza oppure chiedi conferma.
- **TTS interrotto a metà frase.** Quando la pipeline cancella a metà enunciato, il TTS deve saperlo oppure tagliare l'audio.
- **Budget di latenza ignorato.** Ogni componente aggiunge 50–200ms. Somma la tua catena prima del rilascio.

### Latenze tipiche del 2026

- VAD: 20–60ms
- STT parziale: 100–250ms
- Primo token LLM: 150–400ms
- Primo audio TTS: 100–200ms
- RTT di trasporto: 30–80ms

450–600ms end-to-end è premium. 800–1200ms è comune. Oltre 1500ms sembra rotto.

```figure
voice-pipeline
```

## Costruiscilo

`code/main.py` è una pipeline giocattolo basata su frame con:

- Tipi di `Frame` (audio, transcript, text, tts_audio, control).
- Interfaccia `Processor` con `process(frame)`.
- Una pipeline a cinque fasi (VAD → STT → LLM → TTS → trasporto) come processor scriptati.
- Un frame di cancellazione UPSTREAM per dimostrare il barge-in.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

La traccia mostra il flusso normale e una cancellazione per barge-in che ferma il TTS a metà enunciato.

## Usalo

- **Pipecat** per il controllo totale — processor personalizzati, Python-first, provider collegabili.
- **LiveKit Agents** per deployment WebRTC-first e telefonia.
- **Vapi / Retell** per agent vocali ospitati senza un team WebRTC.
- **OpenAI Realtime / Gemini Live** per audio-in/audio-out diretto (MultimodalAgent).

## Mettilo in produzione

`outputs/skill-voice-pipeline.md` prepara lo scheletro di una pipeline vocale in stile Pipecat con VAD + STT + LLM + TTS + trasporto più la gestione del barge-in.

## Esercizi

1. Aggiungi un osservatore di metriche alla tua pipeline giocattolo: conta i frame per fase al secondo. Dove si accumula la latenza?
2. Implementa un STT con gate sulla confidenza: sotto la soglia, chiedi "could you repeat that?"
3. Aggiungi il rilevamento semantico del turno: regola semplice — se la trascrizione termina con "?", è la fine del turno.
4. Leggi la documentazione sui trasporti di Pipecat. Sostituisci il trasporto stdlib con la configurazione di SmallWebRTCTransport (stub).
5. Misura OpenAI Realtime rispetto a una cascata STT+LLM+TTS sulla stessa domanda. Quanto costa in latenza il controllo a livello di testo?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Frame | "Evento" | Unità di dati tipizzata nella pipeline (audio, transcript, text, control) |
| Processor | "Fase della pipeline" | Handler con process(frame) |
| DOWNSTREAM | "Flusso in avanti" | Da sorgente a destinazione: audio in ingresso, voce in uscita |
| UPSTREAM | "Flusso di feedback" | Controllo: cancellazione, metriche, barge-in |
| VAD | "Voice activity detection" | Rileva quando l'utente sta parlando |
| Semantic turn detection | "Fine turno intelligente" | Decisione basata su un modello che l'utente ha finito |
| MultimodalAgent | "Agent ad audio diretto" | Audio in ingresso, audio in uscita; nessun testo nel mezzo |
| VoicePipelineAgent | "Agent a cascata" | STT + LLM + TTS; controllo a livello di testo |

## Letture consigliate

- [Pipecat docs](https://docs.pipecat.ai/getting-started/introduction) — pipeline basata su frame, processor, trasporti
- [LiveKit Agents docs](https://docs.livekit.io/agents/) — WebRTC + primitive vocali
- [Vapi](https://vapi.ai/) — piattaforma vocale gestita
- [Retell AI](https://www.retellai.com/) — voce gestita, con benchmark di latenza
