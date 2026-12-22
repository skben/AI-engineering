# Generazione di audio

> L'audio è un segnale 1-D a 16-48 kHz. Una clip di cinque secondi sono 80-240k campioni. Nessun transformer applica l'attenzione direttamente a quella sequenza. La soluzione di ogni modello audio di produzione nel 2026 è la stessa: un codec neurale (Encodec, SoundStream, DAC) comprime l'audio in token discreti a 50-75 Hz, e un transformer o un modello di diffusione genera i token.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 02 (Audio Features), Phase 6 · 04 (ASR), Phase 8 · 06 (DDPM)
**Time:** ~45 minutes

## Il problema

Tre compiti di generazione audio:

1. **Text-to-speech.** Dato un testo, produce il parlato. Il parlato pulito è a banda stretta e ha una forte struttura fonetica, quindi i transformer sui token lo risolvono bene. VALL-E (Microsoft), NaturalSpeech 3, ElevenLabs, OpenAI TTS.
2. **Generazione di musica.** Dato un prompt (testo, melodia, progressione di accordi, genere), produce musica. La distribuzione è molto più ampia. MusicGen (Meta), Stable Audio 2.5, Suno v4, Udio, Riffusion.
3. **Effetti audio / sound design.** Dato un prompt, produce suoni ambientali o Foley. AudioGen, AudioLDM 2, Stable Audio Open.

Tutti e tre poggiano sullo stesso substrato: codec audio neurale + generatore autoregressivo sui token o di diffusione.

## Il concetto

![Generazione di audio: token del codec + transformer o diffusione](../assets/audio-generation.svg)

### Codec audio neurali

Encodec (Meta, 2022), SoundStream (Google, 2021), Descript Audio Codec (DAC, 2023). Un encoder convoluzionale comprime la forma d'onda in un vettore per ogni istante; la quantizzazione vettoriale residua (RVQ) converte ogni vettore in una cascata di K indici di codebook. Il decoder fa il percorso inverso. Audio a 24 kHz a 2 kbps con 8 codebook RVQ a 75 Hz = 600 token/sec.

```
waveform (16000 samples/sec)
    └─ encoder conv ─┐
                     ├─ RVQ layer 1 → indices at 75 Hz
                     ├─ RVQ layer 2 → indices at 75 Hz
                     ├─ ...
                     └─ RVQ layer 8
```

### Due paradigmi generativi sopra il codec

**Autoregressivo sui token.** Appiattisci i token RVQ in una sequenza ed esegui un transformer decoder-only. MusicGen usa il "delayed parallel" per emettere K flussi di codebook in parallelo con sfasamenti per flusso. VALL-E genera token di parlato a partire da un prompt di testo + un campione di voce di 3 secondi.

**Diffusione latente.** Impacchetta i token del codec come latenti continui, oppure modellali con una diffusione categoriale. Stable Audio 2.5 usa il flow matching su latenti audio continui. AudioLDM 2 usa una diffusione text-to-mel-to-audio.

La tendenza 2024-2026: il flow matching sta vincendo per la musica (inferenza più rapida, campioni più puliti), mentre l'autoregressivo sui token domina ancora il parlato perché è naturalmente causale e va bene in streaming.

## Il panorama di produzione

| Sistema | Compito | Backbone | Latenza |
|--------|------|----------|---------|
| ElevenLabs V3 | TTS | AR sui token + vocoder neurale | ~300ms al primo token |
| OpenAI GPT-4o audio | Parlato full-duplex | AR multimodale end-to-end | ~200ms |
| NaturalSpeech 3 | TTS | Flow matching latente | Non in streaming |
| Stable Audio 2.5 | Musica / SFX | DiT + flow matching su latenti audio | ~10s per una clip di 1 minuto |
| Suno v4 | Canzoni intere | Non divulgato; si sospetta AR sui token | ~30s a canzone |
| Udio v1.5 | Canzoni intere | Non divulgato | ~30s a canzone |
| MusicGen 3.3B | Musica | AR sui token su Encodec 32kHz | Tempo reale |
| AudioCraft 2 | Musica + SFX | Flow matching | ~5s per una clip di 5s |
| Riffusion v2 | Musica | Diffusione sullo spettrogramma | ~10s |

```figure
score-matching
```

## Costruiscilo

`code/main.py` simula l'idea centrale: addestra un minuscolo transformer next-token su sequenze sintetiche di "token audio" generate da due "stili" distinti (token bassi e alti alternati per lo stile A, rampa monotona per lo stile B). Condiziona sullo stile e campiona.

### Passo 1: token audio sintetici

```python
def make_tokens(style, length, vocab_size, rng):
    if style == 0:  # "speech-like": alternating
        return [i % vocab_size for i in range(length)]
    # "music-like": ramp
    return [(i * 3) % vocab_size for i in range(length)]
```

### Passo 2: addestra un piccolo predittore di token

Un predittore in stile bigramma condizionato sullo stile. Il punto è lo schema: token del codec → addestramento con cross-entropy → campionamento autoregressivo.

### Passo 3: campiona in modo condizionato

Dati il token di stile e un token iniziale, campiona il token successivo dalla distribuzione predetta. Continua per 20-40 token.

## Insidie

- **La qualità del codec fa da tetto alla qualità dell'output.** Se il codec non riesce a rappresentare un suono in modo fedele, nessuna qualità del generatore può rimediare. DAC è oggi il miglior codec aperto.
- **Accumulo di errore nell'RVQ.** Ogni layer RVQ modella il residuo del precedente. Gli errori del layer 1 si propagano. Aiuta campionare con temperatura 0 sui layer più alti.
- **Struttura musicale.** 30 secondi di token sono oltre 20k token a 75 Hz. Difficile per i transformer. MusicGen usa una finestra scorrevole + continuazione del prompt; Stable Audio usa clip più brevi + crossfading.
- **Artefatti ai confini.** Il crossfading tra clip generate richiede un overlap-add accurato.
- **Fame di dati puliti.** I generatori di musica richiedono decine di migliaia di ore di musica con licenza. La causa della RIAA contro Suno / Udio (2024) ha portato il problema in superficie.
- **Etica della clonazione vocale.** Un campione di 3 secondi più un prompt di testo bastano a VALL-E / XTTS / ElevenLabs per clonare una voce. Ogni modello di produzione ha bisogno di rilevamento degli abusi + liste di opt-out.

## Usalo

| Compito | Stack 2026 |
|------|------------|
| TTS commerciale | ElevenLabs, OpenAI TTS o Azure Neural |
| Clonazione vocale (con consenso verificato) | XTTS v2 (aperto) o ElevenLabs Pro |
| Musica di sottofondo, veloce | API di Stable Audio 2.5, Suno o Udio |
| Musica con testo | Suno v4 o Udio v1.5 |
| Effetti sonori / Foley | AudioCraft 2, ElevenLabs SFX o Stable Audio Open |
| Agent vocale in tempo reale | GPT-4o realtime o Gemini Live |
| Ricerca su musica con pesi aperti | MusicGen 3.3B, Stable Audio Open 1.0, AudioLDM 2 |
| Doppiaggio / traduzione | HeyGen, ElevenLabs Dubbing |

## Mettilo in produzione

Salva `outputs/skill-audio-brief.md`. La skill riceve un brief audio (compito, durata, stile, voce, licenza) e produce: modello + hosting, formato del prompt (tag di genere, descrittori di stile, marcatori strutturali), catena codec + generatore + vocoder, protocollo dei seed e piano di valutazione (MOS / CLAP score / CER per il TTS / A/B con gli utenti).

## Esercizi

1. **Facile.** Esegui `code/main.py` e imposta lo stile in modo esplicito. Verifica che le sequenze generate seguano lo schema dello stile.
2. **Medio.** Aggiungi la decodifica delayed parallel: simula 2 flussi di token che devono restare sfasati di 1 passo. Addestra un predittore congiunto.
3. **Difficile.** Usa HuggingFace transformers per eseguire MusicGen-small in locale. Genera una clip di 10 secondi con tre prompt diversi; fai un A/B sull'aderenza allo stile.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Codec | "Compressione neurale" | Encoder / decoder per l'audio; l'output tipico sono token a 50-75 Hz. |
| RVQ | "VQ residuale" | Cascata di K quantizzatori; ognuno modella il residuo del precedente. |
| Token | "Un simbolo del codec" | Indice discreto in un codebook; tipicamente 1024 o 2048. |
| Delayed parallel | "Codebook sfasati" | Emette K flussi di token con sfasamenti scalati per ridurre la lunghezza della sequenza. |
| Flow matching | "La vittoria del 2024 per l'audio" | Alternativa alla diffusione con percorsi più dritti; campionamento più rapido. |
| Voice prompt | "Campione di 3 secondi" | Speaker embedding o prefisso di token che guida la voce clonata. |
| Spettrogramma mel | "Quello visivo" | Spettrogramma percettivo a magnitudo logaritmica; usato da molti sistemi TTS. |
| Vocoder | "Da mel a onda" | Componente neurale che riconverte gli spettrogrammi mel in audio. |

## Nota di produzione: l'audio è un problema di streaming

L'audio è l'unica modalità di output che gli utenti si aspettano di ricevere *man mano che viene generata*, non tutta in una volta. In termini di produzione questo significa che conta il TPOT (Time Per Output Token), perché il throughput da raggiungere è la velocità di ascolto dell'utente, non quella di lettura. Per audio a 16kHz tokenizzato a ~75 token/secondo (Encodec), il server deve generare ≥75 token/sec per utente per mantenere fluida la riproduzione.

Due conseguenze architetturali:

- **I modelli audio a flow matching non si prestano allo streaming in modo banale.** Stable Audio 2.5 e AudioCraft 2 renderizzano una clip di lunghezza fissa in un solo passaggio. Per fare streaming devi spezzare la clip e sovrapporre i confini, come in una diffusione a finestra scorrevole, aggiungendo 100-300ms di latenza rispetto a un modello AR sul codec.

Se il prodotto è una "chat vocale dal vivo" o una "continuazione musicale in tempo reale", scegli il percorso AR sul codec. Se è "renderizza una clip di 30 secondi all'invio", il flow matching vince per qualità e latenza totale.

## Letture consigliate

- [Défossez et al. (2022). Encodec: High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438) — lo standard dei codec.
- [Zeghidour et al. (2021). SoundStream](https://arxiv.org/abs/2107.03312) — il primo codec audio neurale ampiamente usato.
- [Kumar et al. (2023). High-Fidelity Audio Compression with Improved RVQGAN (DAC)](https://arxiv.org/abs/2306.06546) — DAC.
- [Wang et al. (2023). Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers (VALL-E)](https://arxiv.org/abs/2301.02111) — VALL-E.
- [Copet et al. (2023). Simple and Controllable Music Generation (MusicGen)](https://arxiv.org/abs/2306.05284) — MusicGen.
- [Liu et al. (2023). AudioLDM 2: Learning Holistic Audio Generation with Self-supervised Pretraining](https://arxiv.org/abs/2308.05734) — AudioLDM 2.
- [Stability AI (2025). Stable Audio 2.5](https://stability.ai/news-updates/stability-ai-introduces-stable-audio-25-the-first-audio-model-built-for-enterprise-sound-production-at-scale) — text-to-music 2025 con flow matching.
