# Generazione di musica — MusicGen, Stable Audio, Suno e il terremoto delle licenze

> Generazione di musica nel 2026: Suno v5 e Udio v4 dominano il commerciale; MusicGen, Stable Audio Open e ACE-Step guidano l'open source. Il problema tecnico è in gran parte risolto. Il problema legale (accordo da $500M di Warner Music, accordo UMG) ha rimodellato il campo nel 2025-2026.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 02 (Spectrograms), Phase 4 · 10 (Diffusion Models)
**Time:** ~75 minutes

## Il problema

Testo → una clip musicale da 30 secondi a 4 minuti, con testi, voci e struttura. Tre sotto-problemi:

1. **Generazione strumentale.** Testo come "lo-fi hip-hop drums with warm keys" → audio. MusicGen, Stable Audio, AudioLDM.
2. **Generazione di canzoni (con voce + testo).** "Country song about rainy Texas nights" → canzone completa. Suno, Udio, YuE, ACE-Step.
3. **Condizionale / controllabile.** Estendere una clip esistente, rigenerare un bridge, cambiare genere, separare gli stem o fare inpainting. L'inpainting + la separazione degli stem di Udio è la funzione da eguagliare nel 2026.

## Il concetto

![Generazione di musica: LM su token contro diffusione, la mappa dei modelli 2026](../assets/music-generation.svg)

### LM su token di codec neurali

**MusicGen** di Meta (2023, MIT) e molti derivati: si condizionano su embedding di testo/melodia, predicono in modo autoregressivo i token EnCodec (32 kHz, 4 codebook) e decodificano con EnCodec. 300M - 3.3B parametri. Baseline solida; fatica oltre i 30 secondi.

**ACE-Step** (open source, versione XL da 4B rilasciata ad aprile 2026) lo estende alla generazione di canzoni complete condizionate dal testo. La cosa più vicina a Suno che la community open abbia.

### Diffusione su mel o su latenti

**Stable Audio (2023)** e **Stable Audio Open (2024)**: diffusione latente su audio compresso. Eccelle in loop, sound design, texture ambient. Non brillante sulle canzoni complete e strutturate.

**AudioLDM / AudioLDM2**: text-to-audio tramite diffusione latente in stile T2I, generalizzata a musica, effetti sonori, parlato.

### Ibridi (produzione) — Suno, Udio, Lyria

Pesi chiusi. Probabilmente un LM AR su codec + un vocoder basato su diffusione con teste specializzate per voce / batteria / melodia. Suno v5 (2026) è il leader di qualità con ELO 1293. Udio v4 aggiunge inpainting + separazione degli stem (basso, batteria, voce come download separati).

### Valutazione

- **FAD (Fréchet Audio Distance).** Distanza a livello di embedding tra la distribuzione dell'audio generato e di quello reale, con feature VGGish o PANNs. Più basso è, meglio è. MusicGen small: 4.5 FAD su MusicCaps; stato dell'arte ~3.0.
- **Musicalità (soggettiva).** Preferenza umana. Suno v5 con ELO 1293 è in testa.
- **Allineamento testo-audio.** Punteggio CLAP tra prompt e output.
- **Artefatti di musicalità.** Transizioni fuori tempo, deriva delle frasi vocali, perdita di struttura oltre i 30 s.

## Mappa dei modelli 2026

| Modello | Parametri | Durata | Voce | Licenza |
|-------|--------|--------|--------|---------|
| MusicGen-large | 3.3B | 30 s | no | MIT |
| Stable Audio Open | 1.2B | 47 s | no | Stability non commerciale |
| ACE-Step XL (apr 2026) | 4B | &gt; 2 min | sì | Apache-2.0 |
| YuE | 7B | &gt; 2 min | sì, multilingue | Apache-2.0 |
| Suno v5 (chiuso) | ? | 4 min | sì, ELO 1293 | commerciale |
| Udio v4 (chiuso) | ? | 4 min | sì + stem | commerciale |
| Google Lyria 3 (chiuso) | ? | tempo reale | sì | commerciale |
| MiniMax Music 2.5 | ? | 4 min | sì | API commerciale |

## Il panorama legale (2025-2026)

- **Accordo Warner Music contro Suno.** $500M. WMG ora ha la supervisione su somiglianza vocale AI, diritti musicali e brani generati dagli utenti su Suno. Accordo analogo di UMG su Udio.
- **EU AI Act** + **California SB 942**: la musica generata dall'AI deve essere dichiarata.
- **Riffusion / MusicGen** con licenza MIT non hanno bagagli di conformità ma nemmeno voci commerciali.

Schemi sicuri da mettere in produzione:

1. Genera solo strumentale (MusicGen, Stable Audio Open, output MIT/CC0).
2. Usa API commerciali (Suno, Udio, ElevenLabs Music) con licenza per singola generazione.
3. Addestra su un catalogo di tua proprietà o con licenza (la maggior parte delle aziende finisce qui).
4. Etichetta le generazioni con watermark + metadati.

```figure
sp-codec-tokens
```

## Costruiscilo

### Passo 1: generare con MusicGen

```python
from audiocraft.models import MusicGen
import torchaudio

model = MusicGen.get_pretrained("facebook/musicgen-small")
model.set_generation_params(duration=10)
wav = model.generate(["upbeat synthwave with driving drums, 128 BPM"])
torchaudio.save("out.wav", wav[0].cpu(), 32000)
```

Tre dimensioni: `small` (300M, veloce), `medium` (1.5B), `large` (3.3B). Small basta per capire se "l'idea funziona".

### Passo 2: condizionamento sulla melodia

```python
melody, sr = torchaudio.load("humming.wav")
wav = model.generate_with_chroma(
    ["jazz piano cover"],
    melody.squeeze(),
    sr,
)
```

MusicGen-melody riceve un cromagramma e preserva il motivo cambiando il timbro. Utile per "dammi questa melodia come quartetto d'archi."

### Passo 3: valutazione FAD

```python
from frechet_audio_distance import FrechetAudioDistance
fad = FrechetAudioDistance()

fad.get_fad_score("generated_folder/", "reference_folder/")
```

Calcola la distanza sugli embedding VGGish. Utile per test di regressione a livello di genere; non sostituisce gli ascoltatori umani.

### Passo 4: aggiungerlo al workflow LLM-musica

Combina con le idee delle Lezioni 7-8:

```python
prompt = "Write a 30-second jazz loop. Describe the drums, bass, and piano voicing."
description = llm.complete(prompt)
music = musicgen.generate([description], duration=30)
```

## Usalo

| Obiettivo | Stack |
|------|-------|
| Sound design strumentale | Stable Audio Open |
| Musica per giochi / adattiva | Google Lyria RealTime (chiuso) |
| Canzoni complete con voce (commerciale) | Suno v5 o Udio v4 con licenza esplicita |
| Canzoni complete con voce (open) | ACE-Step XL o YuE |
| Breve jingle pubblicitario | MusicGen condizionato sulla melodia di un riferimento canticchiato |
| Sottofondo per video musicali | MusicGen + Stable Video Diffusion |

## Trappole che arrivano ancora in produzione nel 2026

- **Prompt per riciclare il copyright.** "Song in the style of Taylor Swift" — Suno/Udio commerciali ora li filtrano, i modelli open no. Aggiungi una tua lista di filtri.
- **Ripetizione / deriva oltre i 30 s.** I modelli AR vanno in loop. Fai il crossfade di più generazioni, oppure usa ACE-Step per la coerenza strutturale.
- **Deriva del tempo.** I modelli si allontanano dal BPM. Usa tag BPM nel prompt e post-filtra con `beat_track` di librosa.
- **Intelligibilità della voce.** Suno è eccellente; i modelli open spesso impastano le parole. Se i testi contano, usa un'API commerciale o fai fine-tuning.
- **Output mono.** I modelli open generano mono o falso stereo. Migliora con una vera ricostruzione stereo (ezst, la diffusione stereo di Cartesia).

## Mettilo in produzione

Salva come `outputs/skill-music-designer.md`. Scegli modello, strategia di licenza, piano di durata / struttura e metadati di dichiarazione per un deploy di generazione musicale.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Produce una progressione di accordi "generativa" + un pattern di batteria come simboli ASCII — una caricatura della generazione musicale. Riproducilo con un renderer MIDI qualsiasi, se vuoi.
2. **Medio.** Installa `audiocraft`, genera clip da 10 secondi su 4 prompt di genere con MusicGen-small, misura il FAD rispetto a un set di riferimento del genere.
3. **Difficile.** Usando ACE-Step (o MusicGen-melody), genera tre variazioni dello stesso motivo con prompt di timbro diversi. Calcola la similarità CLAP con il prompt per verificare l'allineamento.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| FAD | FID per l'audio | Distanza di Fréchet tra le distribuzioni di embedding di audio reale e generato. |
| Cromagramma | Melodia come altezze | Vettore a 12 dimensioni per frame; input del condizionamento sulla melodia. |
| Stem | Tracce degli strumenti | Basso / batteria / voce / melodia separati come WAV. |
| Inpainting | Rigenerare una sezione | Maschera una finestra temporale; il modello rigenera solo quella. |
| CLAP | CLIP testo-audio | Embedding contrastivo audio-testo; valuta l'allineamento testo-audio. |
| EnCodec | Codec musicale | Codec neurale di Meta usato da MusicGen; 32 kHz, 4 codebook. |

## Letture consigliate

- [Copet et al. (2023). MusicGen](https://arxiv.org/abs/2306.05284) — il benchmark autoregressivo aperto.
- [Evans et al. (2024). Stable Audio Open](https://arxiv.org/abs/2407.14358) — il default per il sound design.
- [ACE-Step](https://github.com/ace-step/ACE-Step) — generatore open di canzoni complete da 4B, aprile 2026.
- [Suno v5 platform docs](https://suno.com) — il leader di qualità commerciale.
- [AudioLDM2](https://arxiv.org/abs/2308.05734) — diffusione latente per musica + effetti sonori.
- [WMG-Suno settlement coverage](https://www.musicbusinessworldwide.com/warner-music-group-settles-with-suno-strikes-first-of-its-kind-deal-with-ai-song-generator/) — precedente di novembre 2025.
