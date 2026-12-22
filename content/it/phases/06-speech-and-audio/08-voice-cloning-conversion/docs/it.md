# Clonazione e conversione della voce

> La clonazione della voce legge il tuo testo con la voce di qualcun altro. La conversione della voce riscrive la tua voce in quella di qualcun altro mantenendo ciò che hai detto. Entrambe poggiano sulla stessa scomposizione: separare l'identità del parlante dal contenuto.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 06 (Speaker Recognition), Phase 6 · 07 (TTS)
**Time:** ~75 minutes

## Il problema

Nel 2026, una clip audio di 5 secondi basta a produrre un clone di alta qualità della voce di chiunque con una GPU consumer. ElevenLabs, F5-TTS, OpenVoice v2, VoiceBox offrono tutti clonazione zero-shot o few-shot. La tecnologia è una benedizione (TTS per l'accessibilità, doppiaggio, voci assistive) e un'arma (truffe telefoniche, deepfake politici, furto di proprietà intellettuale).

Due compiti strettamente imparentati:

- **Clonazione della voce (lato TTS):** testo + voce di riferimento di 5 secondi → audio in quella voce.
- **Conversione della voce (lato parlato):** audio sorgente (la persona A dice X) + voce di riferimento della persona B → audio di B che dice X.

Entrambe scompongono una forma d'onda in (contenuto, parlante, prosodia) e ricombinano il contenuto di una sorgente con il parlante di un'altra.

Vincolo chiave con cui oggi metti in produzione nel 2026: **watermarking e controlli del consenso sono obbligatori per legge nell'UE (AI Act, applicabile da agosto 2026) e in California (AB 2905, in vigore dal 2025)**. La tua pipeline deve emettere un watermark inudibile e rifiutare i cloni non consensuali.

## Il concetto

![Clonazione contro conversione della voce: fattorizza, scambia il parlante, ricombina](../assets/voice-cloning.svg)

**Clonazione zero-shot.** Passi una clip di 5 secondi a un modello addestrato su migliaia di parlanti. L'encoder del parlante mappa la clip in un embedding del parlante; il decoder TTS si condiziona su quell'embedding più il testo.

Usata da: F5-TTS (2024), YourTTS (2022), XTTS v2 (2024), OpenVoice v2 (2024).

**Fine-tuning few-shot.** Registra 5-30 minuti della voce di destinazione. Fai il fine-tuning con LoRA di un modello di base per un'ora. La qualità passa da "discreta" a "indistinguibile". Coqui ed ElevenLabs supportano entrambi questo schema; la community lo usa con F5-TTS.

**Conversione della voce (VC).** Due famiglie:

- **Riconoscimento-sintesi.** Esegui un modello simile all'ASR per estrarre una rappresentazione del contenuto (es. posteriori fonemici soft, PPG), poi risintetizza con l'embedding del parlante di destinazione. Robusta rispetto a lingua e accento. Usata da KNN-VC (2023), Diff-HierVC (2023).
- **Disaccoppiamento (disentanglement).** Addestra un autoencoder che separa contenuto, parlante e prosodia nello spazio latente al collo di bottiglia. Scambia l'embedding del parlante in inferenza. Qualità inferiore ma più veloce. Usata da AutoVC (2019), varianti VITS-VC.

**Clonazione basata su codec neurali (2024+).** VALL-E, VALL-E 2, NaturalSpeech 3, VoiceBox — trattano l'audio come token discreti di SoundStream / EnCodec e addestrano un grande modello autoregressivo o a flow matching sui token del codec. Qualità paragonabile a ElevenLabs su prompt brevi.

### La parte etica, non un'aggiunta

**Watermarking.** PerTh (Perth) e SilentCipher (2024) incorporano in modo impercettibile un ID di ~16-32 bit nell'audio. Sopravvive a ricodifica, streaming e modifiche comuni. Open source pronto per la produzione.

**Controlli del consenso.** Devi associare a ogni output clonato un registro di consenso verificabile. "I, Rohit, on 2026-04-22, authorize this voice for X purpose." Conservalo in un log a prova di manomissione.

**Rilevamento.** AASIST, RawNet2 e Wav2Vec2-AASIST sono disponibili come detector. La sfida ASVspoof 2025 ha pubblicato EER dello 0.8–2.3% per detector allo stato dell'arte contro gli output di ElevenLabs, VALL-E 2 e Bark.

### Numeri (2026)

| Modello | Zero-shot? | SECS (similarità col target) | WER (intell.) | Parametri |
|-------|-----------|--------------------|--------------|--------|
| F5-TTS | Sì | 0.72 | 2.1% | 335M |
| XTTS v2 | Sì | 0.65 | 3.5% | 470M |
| OpenVoice v2 | Sì | 0.70 | 2.8% | 220M |
| VALL-E 2 | Sì | 0.77 | 2.4% | 370M |
| VoiceBox | Sì | 0.78 | 2.1% | 330M |

Un SECS > 0.70 è in genere indistinguibile dal target per la maggior parte degli ascoltatori.

```figure
sp-voice-factorize
```

## Costruiscilo

### Passo 1: scomporre con riconoscimento-sintesi (demo solo codice in main.py)

```python
def clone_pipeline(ref_audio, text, target_embedder, tts_model):
    speaker_emb = target_embedder.encode(ref_audio)
    mel = tts_model(text, speaker=speaker_emb)
    return vocoder(mel)
```

Concettualmente semplice; la massa dell'implementazione sta in `tts_model` e nell'encoder del parlante.

### Passo 2: clone zero-shot con F5-TTS

```python
from f5_tts.api import F5TTS
tts = F5TTS()
wav = tts.infer(
    ref_file="rohit_5s.wav",
    ref_text="The quick brown fox jumps over the lazy dog.",
    gen_text="Please add milk and bread to my list.",
)
```

La trascrizione di riferimento deve corrispondere esattamente all'audio; una discrepanza rompe l'allineamento.

### Passo 3: conversione della voce con KNN-VC

```python
import torch
from knnvc import KNNVC  # 2023 model, https://github.com/bshall/knn-vc
vc = KNNVC.load("wavlm-base-plus")
out_wav = vc.convert(source="my_voice.wav", target_pool=["alice_1.wav", "alice_2.wav"])
```

KNN-VC esegue WavLM per estrarre embedding per frame della sorgente e del pool di destinazione, poi sostituisce ogni frame della sorgente con il suo vicino più prossimo nel pool. Non parametrico, funziona con un minuto di parlato del target.

### Passo 4: incorporare un watermark

```python
from silentcipher import SilentCipher
sc = SilentCipher(model="2024-06-01")
payload = b"consent_id:abc123;ts:1745353200"
watermarked = sc.embed(wav, sr=24000, message=payload)
detected = sc.detect(watermarked, sr=24000)   # returns payload bytes
```

~32 bit di payload, rilevabili dopo una ricodifica MP3 e un leggero rumore.

### Passo 5: controllo del consenso

```python
def cloned_inference(text, ref_audio, consent_record):
    assert verify_signature(consent_record), "Signed consent required"
    assert consent_record["speaker_id"] == hash_speaker(ref_audio)
    wav = tts.infer(ref_file=ref_audio, gen_text=text)
    wav = watermark(wav, payload=consent_record["id"])
    return wav
```

## Usalo

Lo stack del 2026:

| Situazione | Scelta |
|-----------|------|
| Clone zero-shot da 5 secondi, open source | F5-TTS o OpenVoice v2 |
| Clonazione commerciale in produzione | ElevenLabs Instant Voice Clone v2.5 |
| Conversione della voce (riscrittura) | KNN-VC o Diff-HierVC |
| Fine-tune con molti parlanti | StyleTTS 2 + adapter del parlante |
| Clonazione cross-lingua | XTTS v2 o VALL-E X |
| Rilevamento dei deepfake | Wav2Vec2-AASIST |

## Insidie

- **Trascrizione di riferimento non allineata.** F5-TTS e simili richiedono che il testo di riferimento corrisponda esattamente all'audio di riferimento, punteggiatura inclusa.
- **Riferimento riverberante.** L'eco rovina il clone. Registra in ambiente asciutto, con microfono ravvicinato.
- **Disallineamento emotivo.** Un riferimento di addestramento "allegro" produce cloni allegri di qualsiasi cosa. Adatta l'emozione del riferimento all'uso previsto.
- **Fuga di lingua.** Clonare un parlante inglese e poi chiedere al modello di parlare francese spesso mantiene comunque l'accento; usa modelli cross-lingua (XTTS, VALL-E X).
- **Nessun watermark.** Legalmente non distribuibile nell'UE da agosto 2026.

## Mettilo in produzione

Salva come `outputs/skill-voice-cloner.md`. Progetta una pipeline di clonazione o conversione con controllo del consenso + watermark + obiettivo di qualità.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Dimostra lo scambio dell'embedding del parlante calcolando il coseno tra due "parlanti" prima e dopo lo scambio.
2. **Medio.** Usa OpenVoice v2 per clonare la tua voce. Misura il SECS tra riferimento e clone. Misura il CER con Whisper.
3. **Difficile.** Applica il watermark SilentCipher a 20 cloni, falli passare per una codifica+decodifica MP3 a 128 kbps, rileva il payload. Riporta la bit-accuracy.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Clone zero-shot | 5 secondi bastano | Modello preaddestrato + embedding del parlante; nessun addestramento. |
| PPG | Phonetic posteriorgram | Posteriori ASR per frame usati come rappresentazione del contenuto indipendente dalla lingua. |
| KNN-VC | Conversione per vicino più prossimo | Sostituisci ogni frame sorgente con il frame più vicino del pool di destinazione. |
| TTS con codec neurale | Stile VALL-E | Modello AR sui token di EnCodec/SoundStream. |
| Watermark | Firma inudibile | Bit incorporati nell'audio, sopravvivono alla ricodifica. |
| SECS | Fedeltà della clonazione | Coseno tra gli embedding del parlante del target e del clone. |
| AASIST | Detector di deepfake | Modello anti-spoofing; rileva il parlato sintetizzato. |

## Letture consigliate

- [Chen et al. (2024). F5-TTS](https://arxiv.org/abs/2410.06885) — clonazione zero-shot open source allo stato dell'arte.
- [Baevski et al. / Microsoft (2023). VALL-E](https://arxiv.org/abs/2301.02111) e [VALL-E 2 (2024)](https://arxiv.org/abs/2406.05370) — TTS con codec neurale.
- [Qian et al. (2019). AutoVC](https://arxiv.org/abs/1905.05879) — conversione della voce basata su disaccoppiamento.
- [Baas, Waubert de Puiseau, Kamper (2023). KNN-VC](https://arxiv.org/abs/2305.18975) — VC basata su retrieval.
- [SilentCipher (2024) — Audio Watermarking](https://github.com/sony/silentcipher) — watermark audio a 32 bit pronto per la produzione.
- [ASVspoof 2025 results](https://www.asvspoof.org/) — la corsa agli armamenti tra detector e sintetizzatori, aggiornata al 2026.
