# Streaming Speech-to-Speech — Moshi, Hibiki e dialogo full-duplex

> Tra il 2024 e il 2026 la voice AI è stata ridefinita. Moshi è un singolo modello che ascolta e parla contemporaneamente con 200 ms di latenza. Hibiki fa traduzione speech-to-speech chunk per chunk. Entrambi abbandonano la pipeline ASR → LLM → TTS a favore di un'architettura full-duplex unificata sui token del codec Mimi. È il nuovo design di riferimento.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 13 (Neural Audio Codecs), Phase 6 · 11 (Real-Time Audio), Phase 7 · 05 (Full Transformer)
**Time:** ~75 minutes

## Il problema

Ogni voice agent costruito con le Lezioni 11 + 12 ha un limite inferiore di latenza di circa 300-500 ms: la VAD scatta, l'STT elabora, l'LLM ragiona, il TTS genera. Ogni stadio ha una propria latenza minima. Puoi ottimizzare e parallelizzare, ma la forma della pipeline ti mette un tetto.

Moshi (Kyutai, 2024-2026) pone una domanda diversa: e se non ci fosse nessuna pipeline? E se un solo modello ricevesse audio in ingresso ed emettesse audio in uscita direttamente, in modo continuo, con il testo come "monologo interiore" intermedio invece che come stadio obbligatorio?

La risposta è il **speech-to-speech full-duplex**. Latenza teorica 160 ms (80 ms di frame Mimi + 80 ms di ritardo acustico). Latenza pratica 200 ms su una singola GPU L4. È la metà di quella di un voice agent a pipeline di classe migliore.

## Il concetto

![Architettura di Moshi: due stream Mimi paralleli + testo del monologo interiore](../assets/moshi-hibiki.svg)

### L'architettura di Moshi

**Input.** Due stream del codec Mimi, entrambi a 12.5 Hz × 8 codebook:

- Stream 1: audio dell'utente (codificato con Mimi, in arrivo costante)
- Stream 2: l'audio di Moshi stesso (generato da Moshi)

**Il transformer.** Un Temporal Transformer da 7B parametri elabora entrambi gli stream e uno stream di testo, il "monologo interiore". A ogni passo da 80 ms:

1. Consuma gli ultimi token Mimi dell'utente (8 codebook).
2. Consuma i token Mimi più recenti di Moshi (8 codebook, man mano che vengono prodotti).
3. Genera il prossimo token di testo di Moshi (monologo interiore).
4. Genera i prossimi token Mimi di Moshi (8 codebook tramite un piccolo Depth Transformer).

Tutti e tre gli stream — audio dell'utente, audio di Moshi, testo di Moshi — girano in parallelo. Moshi può sentire l'utente mentre parla, può interrompersi quando l'utente lo interrompe e può fare back-channel ("mhm") senza spezzare il proprio enunciato principale.

**Il depth transformer.** All'interno di un frame, gli 8 codebook non sono predetti in parallelo: hanno dipendenze reciproche. Un piccolo "depth transformer" a 2 layer li predice in sequenza entro gli 80 ms. È la fattorizzazione standard per i language model autoregressivi su codec (usata anche da VALL-E e VibeVoice).

### Perché il testo del monologo interiore aiuta

Senza testo esplicito, il modello deve modellare il linguaggio in modo implicito nel proprio stream acustico. L'intuizione di Moshi: obbligarlo a emettere token di testo insieme all'audio. Lo stream di testo è in sostanza la trascrizione di ciò che Moshi sta dicendo. Questo migliora la coerenza semantica, rende più facile sostituire la testa di un language model e ti dà le trascrizioni gratis.

### Hibiki: traduzione speech-to-speech in streaming

Stessa architettura, addestrata su coppie di traduzione. Audio sorgente in ingresso, audio nella lingua di destinazione in uscita, in modo continuo. Hibiki-Zero (feb 2026) elimina la necessità di dati di addestramento allineati a livello di parola: usa dati a livello di frase + apprendimento per rinforzo GRPO per ottimizzare la latenza.

Inizialmente supporta quattro coppie di lingue; può essere adattato a una nuova lingua con ≈1000 ore.

### Lo stack Kyutai più ampio (2026)

- **Moshi** — dialogo full-duplex (prima il francese, inglese ben supportato)
- **Hibiki / Hibiki-Zero** — traduzione vocale simultanea
- **Kyutai STT** — ASR in streaming (look-ahead di 500 ms o 2.5 s)
- **Kyutai Pocket TTS** — TTS da 100M parametri che gira su CPU (gen 2026)
- **Unmute** — pipeline completa che combina questi componenti su server pubblici

Throughput su una GPU L40S: 64 sessioni concorrenti a 3× il tempo reale.

### Sesame CSM — il cugino

Sesame CSM (2025) usa un'idea simile: un backbone Llama-3 con una testa del codec Mimi. Ma CSM è monodirezionale (riceve contesto + testo, produce parlato) invece che full-duplex. È il miglior TTS per "presenza vocale" sul mercato; non è esattamente la stessa cosa della capacità full-duplex di Moshi.

### Numeri di prestazione 2026

| Modello | Latenza | Caso d'uso | Licenza |
|-------|---------|----------|---------|
| Moshi | 200 ms (L4) | dialogo full-duplex inglese / francese | CC-BY 4.0 |
| Hibiki | framerate 12.5 Hz | traduzione in streaming francese ↔ inglese | CC-BY 4.0 |
| Hibiki-Zero | uguale | 5 coppie di lingue, senza dati allineati | CC-BY 4.0 |
| Sesame CSM-1B | 200 ms TTFA | TTS condizionato dal contesto | Apache-2.0 |
| GPT-4o Realtime | ~300 ms | chiuso, API OpenAI | commerciale |
| Gemini 2.5 Live | ~350 ms | chiuso, API Google | commerciale |

```figure
sp-fullduplex
```

## Costruiscilo

### Passo 1: l'interfaccia

Moshi espone un server WebSocket che riceve chunk da 80 ms di audio codificato con Mimi e restituisce chunk da 80 ms di audio codificato con Mimi. In entrambe le direzioni. Di continuo.

```python
import asyncio
import websockets
from moshi.client_utils import encode_audio_mimi, decode_audio_mimi

async def moshi_chat():
    async with websockets.connect("ws://localhost:8998/api/chat") as ws:
        mic_task = asyncio.create_task(stream_mic_to(ws))
        spk_task = asyncio.create_task(stream_from_to_speaker(ws))
        await asyncio.gather(mic_task, spk_task)
```

### Passo 2: il loop full-duplex

```python
async def stream_mic_to(ws):
    async for chunk_80ms in mic_stream_at_12_5_hz():
        mimi_tokens = encode_audio_mimi(chunk_80ms)
        await ws.send(serialize(mimi_tokens))

async def stream_from_to_speaker(ws):
    async for msg in ws:
        mimi_tokens, text_token = deserialize(msg)
        audio = decode_audio_mimi(mimi_tokens)
        await play(audio)
```

Le due direzioni girano simultaneamente. Python asyncio o i futures di Rust sono il trasporto standard.

### Passo 3: l'obiettivo di addestramento (concettuale)

Per ogni frame da 80 ms `t`:

- Input: `user_mimi[0..t]`, `moshi_mimi[0..t-1]`, `moshi_text[0..t-1]`
- Predici: `moshi_text[t]`, poi `moshi_mimi[t, codebook_0..7]`

Il testo viene predetto prima dell'audio (monologo interiore); l'audio viene predetto codebook per codebook in sequenza dentro il depth transformer.

### Passo 4: dove Moshi vince e dove no

Moshi vince:

- Meno di 250 ms end-to-end su hardware economico.
- Back-channel e interruzioni naturali.
- Nessun codice di collegamento della pipeline.

Moshi non vince:

- Tool calling (non è addestrato per questo; serve un percorso LLM separato).
- Ragionamento lungo (Moshi è un modello di dialogo da circa 8B, non Claude/GPT-4).
- Accuratezza fattuale su argomenti di nicchia.
- La maggior parte dei casi d'uso enterprise in produzione (nel 2026 si usano ancora pipeline).

## Usalo

| Situazione | Scelta |
|-----------|------|
| Compagno vocale a latenza minima | Moshi |
| Chiamata con traduzione dal vivo | Hibiki |
| Demo vocale / ricerca | Moshi, CSM |
| Agent enterprise con strumenti | Pipeline (Lezione 12), non Moshi |
| TTS con voce personalizzata nel contesto | Sesame CSM |
| Speech-to-speech, qualsiasi lingua | GPT-4o Realtime o Gemini 2.5 Live (commerciali) |

## Insidie

- **Tool calling limitato.** Moshi è un modello di dialogo, non un framework per agent. Combinalo con una pipeline per gli strumenti.
- **Condizionamento su una voce specifica.** Moshi usa una sola persona addestrata; la clonazione richiede un addestramento a parte.
- **Copertura linguistica.** Francese + inglese è eccellente; le altre lingue sono limitate. Hibiki-Zero aiuta, ma servono comunque dati di addestramento.
- **Costo delle risorse.** Una sessione Moshi completa occupa uno slot GPU; non è un pattern di deploy multi-tenant economico.

## Mettilo in produzione

Salva come `outputs/skill-duplex-pipeline.md`. Scegli l'architettura a pipeline o full-duplex per un carico di lavoro di voice agent, motivando la scelta.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Simula in modo simbolico l'architettura a due stream + monologo interiore.
2. **Medio.** Scarica Moshi da HuggingFace, avvia il server e prova una conversazione. Misura la latenza reale dalla fine del parlato dell'utente all'inizio della risposta di Moshi.
3. **Difficile.** Prendi il tuo agent a pipeline della Lezione 12 e confronta la latenza P50 con Moshi su 20 enunciati di test equivalenti. Scrivi quando una pipeline vince comunque a livello architetturale.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Full-duplex | Sentire e parlare insieme | Due stream audio attivi contemporaneamente sullo stesso modello. |
| Inner monologue | Lo stream di testo del modello | Moshi emette token di testo insieme al suo audio in uscita. |
| Depth transformer | Predittore tra codebook | Piccolo transformer che predice 8 codebook all'interno di un frame da 80 ms. |
| Mimi | Il codec di Kyutai | 12.5 Hz × 8 codebook; semantico+acustico; alimenta Moshi. |
| Streaming S2S | Audio → audio dal vivo | Traduzione/dialogo chunk per chunk, senza stadi di pipeline. |
| Back-channeling | Reazioni tipo "Mhm" | Moshi può emettere piccoli cenni di conferma senza spezzare il proprio turno. |

## Letture consigliate

- [Défossez et al. (2024). Moshi — speech-text foundation model](https://arxiv.org/html/2410.00037v2) — il paper.
- [Kyutai Labs (2026). Hibiki-Zero](https://arxiv.org/abs/2602.12345) — traduzione in streaming senza dati allineati.
- [Sesame (2025). Crossing the uncanny valley of voice](https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice) — specifiche di CSM.
- [Kyutai — Moshi repo](https://github.com/kyutai-labs/moshi) — installazione + server.
- [OpenAI — Realtime API](https://platform.openai.com/docs/guides/realtime) — il pari commerciale chiuso.
- [Kyutai — Delayed Streams Modeling](https://github.com/kyutai-labs/delayed-streams-modeling) — il framework STT/TTS sotto il cofano.
