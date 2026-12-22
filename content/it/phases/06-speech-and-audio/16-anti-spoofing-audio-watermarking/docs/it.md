# Anti-spoofing vocale e watermarking audio — ASVspoof 5, AudioSeal, WaveVerify

> La clonazione vocale è arrivata prima delle difese. I sistemi vocali di produzione del 2026 hanno bisogno di due cose: un detector (AASIST, RawNet2) che classifichi il parlato reale rispetto a quello falso, e un watermark (AudioSeal) che sopravviva a compressione e modifiche. Metti in produzione entrambi, oppure non mettere in produzione la clonazione vocale.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 06 (Speaker Recognition), Phase 6 · 08 (Voice Cloning)
**Time:** ~75 minutes

## Il problema

Tre difese collegate tra loro:

1. **Anti-spoofing / rilevamento dei deepfake.** Dato un clip audio, è sintetico o reale? I benchmark ASVspoof (ASVspoof 2019 → 2021 → 5) sono lo standard di riferimento.
2. **Watermarking audio.** Incorpora un segnale impercettibile nell'audio generato, che un detector può estrarre in seguito. AudioSeal (Meta) e WavMark sono le opzioni aperte.
3. **Provenienza autenticata.** Firma crittografica dei file audio + metadati. C2PA / Content Authenticity Initiative.

Il rilevamento gestisce gli avversari che non collaborano. Il watermarking gestisce la compliance: l'audio generato dall'AI dovrebbe essere identificabile come tale. Nel 2026 servono entrambi.

## Il concetto

![Anti-spoofing, watermarking e provenienza — tre livelli di difesa](../assets/spoofing-watermark.svg)

### ASVspoof 5 — il benchmark 2024-2025

Il cambiamento più grande rispetto alle edizioni precedenti:

- **Dati ottenuti in crowdsourcing** (non puliti da studio): condizioni realistiche.
- **~2000 speaker** (contro ~100 prima).
- **32 algoritmi di attacco.** TTS + conversione vocale + perturbazione avversaria.
- **Due track.** Countermeasure (CM) per il rilevamento standalone; Spoofing-robust ASV (SASV) per i sistemi biometrici.

Stato dell'arte su ASVspoof 5: ~7.23% di EER. Sul più vecchio ASVspoof 2019 LA: 0.42% di EER. Nel mondo reale: aspettati 5-10% di EER su clip in the wild.

### AASIST e RawNet2 — famiglie di modelli di rilevamento

**AASIST** (2021, aggiornato fino al 2026). Attenzione su grafo applicata a feature spettrali. Attuale SOTA sul task countermeasure di ASVspoof 5.

**RawNet2.** Front-end convoluzionale sulla forma d'onda grezza + backbone TDNN. Baseline più semplice; ancora competitiva con il fine-tuning.

**NeXt-TDNN + feature SSL.** Variante del 2025: stile ECAPA + feature WavLM + focal loss. Raggiunge lo 0.42% di EER su ASVspoof 2019 LA.

### AudioSeal — il watermark di default del 2024

**AudioSeal** di Meta (gen 2024, v0.2 dic 2024). Scelte di design chiave:

- **Localizzato.** Rileva il watermark per frame alla risoluzione di campione a 16 kHz (1/16000 s).
- **Generatore + detector addestrati insieme.** Il generatore impara a incorporare un segnale inudibile; il detector impara a trovarlo attraverso le augmentation.
- **Robusto.** Sopravvive alla compressione MP3 / AAC, all'EQ, a variazioni di velocità ±10%, al mix con rumore a +10 dB di SNR.
- **Veloce.** Il detector gira a 485× il tempo reale; 1000× più veloce di WavMark.
- **Capacità.** Payload da 16 bit (può codificare ID del modello, timestamp di generazione, ID utente) incorporabile in ogni enunciato.

### WavMark

La baseline aperta precedente ad AudioSeal. Rete neurale invertibile, 32 bit/s. Problemi:

- La sincronizzazione a forza bruta è lenta.
- Può essere rimosso con rumore gaussiano o compressione MP3.
- Non adatto al tempo reale.

### WaveVerify (luglio 2025)

Affronta i punti deboli di AudioSeal, in particolare le manipolazioni temporali (inversione, velocità). Usa un generatore basato su FiLM + un detector Mixture-of-Experts. Competitivo con AudioSeal sugli attacchi standard; gestisce le modifiche temporali.

### Il varco che gli avversari sfruttano

Da AudioMarkBench: "con il pitch shift, tutti i watermark mostrano una Bit Recovery Accuracy sotto 0.6, il che indica una rimozione quasi completa." **Il pitch shift è l'attacco universale.** Nessun watermark del 2026 è pienamente robusto a una modifica aggressiva del pitch. Per questo serve il rilevamento (AASIST) accanto al watermarking.

### C2PA / Content Authenticity Initiative

Non è una tecnica di ML: è un formato di manifest. I file audio portano metadati firmati crittograficamente su strumento di creazione, autore, data. Lo usano Audiobox / Seamless. Va bene per la provenienza; non serve a nulla se un malintenzionato ricodifica il file e toglie i metadati.

```figure
v4-audio-watermark
```

## Costruiscilo

### Passo 1: un semplice detector a feature spettrali (giocattolo)

```python
def spectral_rolloff(spec, percentile=0.85):
    cum = 0
    total = sum(spec)
    if total == 0:
        return 0
    threshold = total * percentile
    for k, v in enumerate(spec):
        cum += v
        if cum >= threshold:
            return k
    return len(spec) - 1

def is_suspicious(audio):
    spec = magnitude_spectrum(audio)
    rolloff = spectral_rolloff(spec)
    return rolloff / len(spec) > 0.92
```

Il parlato sintetico ha spesso un'energia alle alte frequenze insolitamente piatta. I detector di produzione usano AASIST, non questo. Ma l'intuizione regge.

### Passo 2: embed + detect con AudioSeal

```python
from audioseal import AudioSeal
import torch

generator = AudioSeal.load_generator("audioseal_wm_16bits")
detector = AudioSeal.load_detector("audioseal_detector_16bits")

audio = load_wav("generated.wav", sr=16000)[None, None, :]
payload = torch.tensor([[1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0]])
watermark = generator.get_watermark(audio, sample_rate=16000, message=payload)
watermarked = audio + watermark

result, decoded_payload = detector.detect_watermark(watermarked, sample_rate=16000)
# result: float in [0, 1] — probability of watermark presence
# decoded_payload: 16 bits; match against embedded payload
```

### Passo 3: valutazione — EER

```python
def eer(real_scores, fake_scores):
    thresholds = sorted(set(real_scores + fake_scores))
    best = (1.0, 0.0)
    for t in thresholds:
        far = sum(1 for s in fake_scores if s >= t) / len(fake_scores)
        frr = sum(1 for s in real_scores if s < t) / len(real_scores)
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2)
    return best[1]
```

### Passo 4: l'integrazione in produzione

```python
def safe_tts(text, voice, clone_reference=None):
    if clone_reference is not None:
        verify_consent(user_id, clone_reference)
    audio = tts_model.synthesize(text, voice)
    audio_with_wm = audioseal_embed(audio, payload=build_payload(user_id, model_id))
    manifest = c2pa_sign(audio_with_wm, user_id, timestamp=now())
    return audio_with_wm, manifest
```

Ogni generazione esce con: (1) watermark, (2) manifest firmato, (3) log di audit conforme alla policy di retention.

## Usalo

| Caso d'uso | Difesa |
|----------|---------|
| Rilascio di TTS / clonazione vocale | Embed di AudioSeal su ogni output (non negoziabile) |
| Sblocco biometrico vocale | Ensemble AASIST + ECAPA; liveness challenge |
| Rilevamento frodi nei call center | AASIST su un campione del 20% delle chiamate in ingresso |
| Autenticità dei podcast | Firma C2PA al caricamento, AudioSeal se generato dall'AI |
| Ricerca / addestramento di detector | Set train/dev/eval di ASVspoof 5 |

## Insidie

- **Watermark senza che il detector giri mai.** Inutile. Metti il detector nella tua CI.
- **Rilevamento senza calibrazione.** AASIST addestrato su ASVspoof LA va in overfitting; l'accuratezza nel mondo reale cala. Calibra sul tuo dominio.
- **Varco del pitch shift.** Un pitch shift aggressivo rimuove la maggior parte dei watermark. Prevedi un rilevamento di ripiego.
- **Rimozione dei metadati e nuovo hosting.** C2PA si aggira banalmente ricodificando. Aggiungi sempre insieme una difesa crittografica e una percettiva (watermark).
- **Liveness come rilevamento.** Chiedi all'utente di pronunciare una frase casuale. Previene i replay attack, ma non la clonazione in tempo reale.

## Mettilo in produzione

Salva come `outputs/skill-spoof-defender.md`. Scegli modello di rilevamento, watermark, manifest di provenienza e playbook operativo per un deployment di generazione vocale.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Detector giocattolo + embed/detect di un watermark giocattolo su audio sintetico.
2. **Medio.** Installa `audioseal`, incorpora un payload da 16 bit in un output TTS e ridecodificalo. Corrompi l'audio con del rumore e misura la Bit Recovery Accuracy.
3. **Difficile.** Fai il fine-tuning di RawNet2 o AASIST su ASVspoof 2019 LA. Misura l'EER. Testa su un set held-out di clip generate con F5-TTS e osserva come peggiora il rilevamento OOD.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| ASVspoof | Il benchmark | Challenge biennale; 2024 = ASVspoof 5. |
| CM (countermeasure) | Detector | Classificatore: parlato reale contro sintetico / convertito. |
| SASV | Verifica speaker + CM | Biometria integrata + rilevamento dello spoofing. |
| AudioSeal | Watermark di Meta | Localizzato, payload da 16 bit, 485× più veloce di WavMark. |
| Bit Recovery Accuracy | Sopravvivenza del watermark | Frazione dei bit del payload recuperati dopo un attacco. |
| C2PA | Manifest di provenienza | Metadati crittografici su creazione / paternità. |
| AASIST | Famiglia di detector | SOTA anti-spoofing basato su attenzione su grafo. |

## Letture consigliate

- [Todisco et al. (2024). ASVspoof 5](https://dl.acm.org/doi/10.1016/j.csl.2025.101825) — il benchmark attuale.
- [Defossez et al. (2024). AudioSeal](https://arxiv.org/abs/2401.17264) — il watermark di default.
- [Chen et al. (2025). WaveVerify](https://arxiv.org/abs/2507.21150) — detector MoE per attacchi temporali.
- [Jung et al. (2022). AASIST](https://arxiv.org/abs/2110.01200) — il backbone di rilevamento SOTA.
- [AudioMarkBench (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/5d9b7775296a641a1913ab6b4425d5e8-Paper-Datasets_and_Benchmarks_Track.pdf) — valutazione della robustezza.
- [C2PA specification](https://spec.c2pa.org/specifications/specifications/2.4/index.html) — formato del manifest di provenienza.
