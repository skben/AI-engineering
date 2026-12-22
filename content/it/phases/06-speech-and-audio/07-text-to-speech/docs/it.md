# Sintesi vocale (TTS) — Da Tacotron a F5 e Kokoro

> L'ASR trasforma il parlato in testo; il TTS trasforma il testo in parlato. Lo stack del 2026 ha tre parti: testo → token, token → mel, mel → forma d'onda. Ogni parte ha un modello predefinito che sta in un laptop.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 02 (Spectrograms & Mel), Phase 5 · 09 (Seq2Seq), Phase 7 · 05 (Full Transformer)
**Time:** ~75 minutes

## Il problema

Hai una stringa: "Please remind me to water the plants at 6 pm." Ti serve una clip audio di 3 secondi che suoni naturale, abbia la prosodia corretta (pause, accenti), pronunci "plants" con la vocale giusta e giri in meno di 300 ms su una CPU per un assistente vocale dal vivo. Devi anche poter cambiare voce, gestire input con code-switching ("remind me at 6 pm, daijoubu?") e non fare brutta figura con i nomi.

Le pipeline TTS moderne sono fatte così:

1. **Frontend testuale.** Normalizza il testo (date, numeri, email), convertilo in fonemi o token subword, prevedi le feature di prosodia.
2. **Modello acustico.** Testo → spettrogramma mel. Tacotron 2 (2017), FastSpeech 2 (2020), VITS (2021), F5-TTS (2024), Kokoro (2024).
3. **Vocoder.** Mel → forma d'onda. WaveNet (2016), WaveRNN, HiFi-GAN (2020), BigVGAN (2022), vocoder neurali basati su codec dal 2024 in poi.

Nel 2026 la separazione tra modello acustico e vocoder si sfuma con i modelli end-to-end a diffusione e flow-matching. Ma il modello mentale a tre parti vale ancora per il debug.

## Il concetto

![Tacotron, FastSpeech, VITS, F5/Kokoro side-by-side](../assets/tts.svg)

**Tacotron 2 (2017).** Seq2seq: embedding di caratteri → encoder BiLSTM → attenzione sensibile alla posizione → decoder LSTM autoregressivo che emette frame mel. Lento (AR), instabile sul testo lungo. Ancora citato come baseline.

**FastSpeech 2 (2020).** Non autoregressivo. Un predittore di durata emette quanti frame mel spettano a ogni fonema. Un solo passaggio, 10× più veloce di Tacotron. Perde un po' di naturalezza (allineamento monotono) ma è ovunque.

**VITS (2021).** Addestra congiuntamente encoder + durata basata su flow + vocoder HiFi-GAN end-to-end con inferenza variazionale. Alta qualità, un solo modello. TTS open source dominante 2022–2024. Varianti: YourTTS (multi-parlante zero-shot), XTTS v2 (2024, Coqui).

**F5-TTS (2024).** Diffusion transformer su flow matching. Prosodia naturale, clonazione vocale zero-shot con 5 secondi di audio di riferimento. In cima alle classifiche TTS open source del 2026. 335M parametri.

**Kokoro (2024).** Piccolo (82M), eseguibile su CPU, il miglior TTS inglese della categoria per l'uso in tempo reale. Vocabolario chiuso solo inglese, apache-2.0.

**OpenAI TTS-1-HD, ElevenLabs v2.5, Google Chirp-3.** Lo stato dell'arte commerciale. I tag di emozione di ElevenLabs v2.5 ("[whispered]", "[laughing]") e le voci di personaggi dominano la produzione di audiolibri nel 2026.

### Evoluzione dei vocoder

| Era | Vocoder | Latenza | Qualità |
|-----|---------|---------|---------|
| 2016 | WaveNet | solo offline | SOTA al rilascio |
| 2018 | WaveRNN | ~tempo reale | buona |
| 2020 | HiFi-GAN | 100× tempo reale | quasi umana |
| 2022 | BigVGAN | 50× tempo reale | generalizza tra parlanti/lingue |
| 2024 | SNAC, DAC (codec neurali) | integrati con modelli AR | token discreti, efficienti in bit |

Nel 2026 la maggior parte dei modelli "TTS" è end-to-end dal testo alla forma d'onda; lo spettrogramma mel è una rappresentazione interna.

### Valutazione

- **MOS (Mean Opinion Score).** Scala 1–5, raccolta in crowdsourcing. Ancora il gold standard; dolorosamente lento.
- **CMOS (Comparative MOS).** Preferenza A contro B. Intervalli di confidenza più stretti per annotazione.
- **UTMOS, DNSMOS.** Predittori neurali di MOS senza riferimento. Usati per le classifiche.
- **CER (Character Error Rate) tramite ASR.** Passa l'output del TTS in Whisper, calcola il CER rispetto al testo di input. Proxy dell'intelligibilità.
- **SECS (Speaker Embedding Cosine Similarity).** Qualità della clonazione vocale.

Numeri del 2026 su LibriTTS test-clean:

| Modello | UTMOS | CER (via Whisper) | Dimensione |
|-------|-------|-------------------|------|
| Ground truth | 4.08 | 1.2% | — |
| F5-TTS | 3.95 | 2.1% | 335M |
| XTTS v2 | 3.81 | 3.5% | 470M |
| VITS | 3.62 | 3.1% | 25M |
| Kokoro v0.19 | 3.87 | 1.8% | 82M |
| Parler-TTS Large | 3.76 | 2.8% | 2.3B |

```figure
sp-tts-stack
```

## Costruiscilo

### Passo 1: fonemizza l'input

```python
from phonemizer import phonemize
ph = phonemize("Hello world", language="en-us", backend="espeak")
# 'həloʊ wɜːld'
```

I fonemi sono il ponte universale. Evita di dare testo grezzo a qualunque cosa sotto la qualità di VITS.

### Passo 2: esegui Kokoro (il default su CPU del 2026)

```python
from kokoro import KPipeline
tts = KPipeline(lang_code="a")  # "a" = American English
audio, sr = tts("Please remind me to water the plants at 6 pm.", voice="af_bella")
# audio: float32 tensor, sr=24000
```

Gira offline, file singolo, 82M parametri.

### Passo 3: esegui F5-TTS con clonazione vocale

```python
from f5_tts.api import F5TTS
tts = F5TTS()
wav = tts.infer(
    ref_file="my_voice_5s.wav",
    ref_text="The quick brown fox jumps over the lazy dog.",
    gen_text="Please remind me to water the plants.",
)
```

Passa una clip di riferimento di 5 secondi + la sua trascrizione; F5 clona prosodia e timbro.

### Passo 4: vocoder HiFi-GAN da zero

Troppo grande per stare in uno script di tutorial, ma la forma è questa:

```python
class HiFiGAN(nn.Module):
    def __init__(self, mel_channels=80, upsample_rates=[8, 8, 2, 2]):
        super().__init__()
        # 4 upsample blocks, total 256x to go from mel-rate to audio-rate
        ...
    def forward(self, mel):
        return self.blocks(mel)  # -> waveform
```

Addestramento: avversariale (discriminatore su finestre brevi) + loss di ricostruzione dello spettrogramma mel + loss di feature-matching. Ormai commoditizzato: usa checkpoint pre-addestrati dal repo `hifi-gan` o da nvidia-NeMo.

### Passo 5: la pipeline completa (pseudocodice)

```python
text = "Please remind me at 6 pm."
phones = phonemize(text)
mel = acoustic_model(phones, speaker=alice)      # [T, 80]
wav = vocoder(mel)                                # [T * 256]
soundfile.write("out.wav", wav, 24000)
```

## Usalo

Lo stack del 2026:

| Situazione | Scelta |
|-----------|------|
| Assistente vocale inglese in tempo reale | Kokoro (CPU) o XTTS v2 (GPU) |
| Clonazione vocale da riferimento di 5 s | F5-TTS |
| Voci di personaggi commerciali | ElevenLabs v2.5 |
| Narrazione di audiolibri | ElevenLabs v2.5 o XTTS v2 + fine-tuning |
| Lingua a poche risorse | Addestra VITS su 5–20 h di dati nella lingua target |
| Espressivo / tag di emozione | ElevenLabs v2.5 o fine-tuning di StyleTTS 2 |

Leader open source al 2026: **F5-TTS per la qualità, Kokoro per l'efficienza**. Non ricorrere a Tacotron a meno che tu non sia uno storico.

## Insidie

- **Nessun normalizzatore di testo.** "Dr. Smith" si legge "Doctor" o "Drive"? "2026" come "twenty twenty six" o "two zero two six"? Normalizza PRIMA del fonemizzatore.
- **Nomi propri fuori vocabolario (OOV).** "Ghumare" → "ghyu-mair"? Includi un modello grapheme-to-phoneme di ripiego per i token sconosciuti.
- **Clipping.** L'output del vocoder raramente va in clipping, ma un disallineamento della scala mel in inferenza può superare ±1.0. Usa sempre `np.clip(wav, -1, 1)`.
- **Frequenza di campionamento non corrispondente.** Kokoro produce 24 kHz; la tua pipeline a valle si aspetta 16 kHz → ricampiona o avrai aliasing.

## Mettilo in produzione

Salva come `outputs/skill-tts-designer.md`. Progetta una pipeline TTS per una data voce, latenza e lingua target.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Costruisce un dizionario di fonemi da un vocabolario giocattolo, stima la durata per fonema e stampa un finto programma "mel".
2. **Medio.** Installa Kokoro, sintetizza la stessa frase con le voci `af_bella` e `am_adam`. Confronta le durate audio e la qualità soggettiva.
3. **Difficile.** Registra una clip di riferimento di 5 secondi della tua voce. Usa F5-TTS per clonarla. Riporta il SECS tra riferimento e output clonato.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Fonema | Unità di suono | Classe di suono astratta; 39 in inglese (ARPABet). |
| Predittore di durata | Quanto dura ogni fonema | Output di un modello non AR; frame interi per fonema. |
| Vocoder | Mel → forma d'onda | Rete neurale che mappa lo spettrogramma mel in campioni grezzi. |
| HiFi-GAN | Vocoder standard | Basato su GAN; dominante 2020–2024. |
| MOS | Qualità soggettiva | Mean opinion score da 1 a 5 assegnato da valutatori umani. |
| SECS | Metrica di clonazione vocale | Similarità coseno tra l'embedding del parlante target e quello dell'output. |
| F5-TTS | SOTA open source del 2024 | Diffusione con flow matching; clonazione zero-shot. |
| Kokoro | Leader inglese su CPU | Modello da 82M parametri, Apache 2.0. |

## Letture consigliate

- [Shen et al. (2017). Tacotron 2](https://arxiv.org/abs/1712.05884) — la baseline seq2seq.
- [Kim, Kong, Son (2021). VITS](https://arxiv.org/abs/2106.06103) — end-to-end basato su flow.
- [Chen et al. (2024). F5-TTS](https://arxiv.org/abs/2410.06885) — l'attuale SOTA open source.
- [Kong, Kim, Bae (2020). HiFi-GAN](https://arxiv.org/abs/2010.05646) — il vocoder che ancora viene distribuito nel 2026.
- [Kokoro-82M on HuggingFace](https://huggingface.co/hexgrad/Kokoro-82M) — TTS inglese del 2024 adatto alla CPU.
