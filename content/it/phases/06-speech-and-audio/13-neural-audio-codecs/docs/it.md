# Codec audio neurali: EnCodec, SNAC, Mimi, DAC e la separazione semantico-acustica

> Nel 2026 la generazione audio è quasi tutta fatta di token. EnCodec, SNAC, Mimi e DAC trasformano forme d'onda continue in sequenze discrete che un transformer può predire. La separazione tra token semantici e acustici (primo codebook semantico, il resto acustico) è il cambiamento architetturale più importante per l'audio dopo il Transformer.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 02 (Spectrograms), Phase 10 · 11 (Quantization), Phase 5 · 19 (Subword Tokenization)
**Time:** ~60 minutes

## Il problema

I modelli linguistici lavorano su token discreti. L'audio è continuo. Se vuoi un modello in stile LLM per parlato / musica (MusicGen, Moshi, Sesame CSM, VibeVoice, Orpheus), prima ti serve un **codec audio neurale**: un encoder appreso che discretizza l'audio in un piccolo vocabolario di token, e un decoder corrispondente che ricostruisce la forma d'onda.

Sono emerse due famiglie:

1. **Codec orientati alla ricostruzione**: EnCodec, DAC. Ottimizzano la qualità audio percepita. I token sono "acustici": catturano tutto, compresi identità del parlante, timbro e rumore di fondo.
2. **Codec orientati alla semantica**: Mimi (Kyutai), SpeechTokenizer. Costringono il primo codebook a codificare il contenuto linguistico / fonetico (spesso tramite distillazione da WavLM). I codebook successivi sono dettaglio acustico.

L'intuizione del 2024-2026: **un codec di pura ricostruzione ti dà un parlato impastato quando provi a generare dal testo.** L'LLM sui token del codec deve imparare sia la struttura linguistica SIA la struttura acustica nello stesso codebook, e questo non scala. Separarle (codebook 0 semantico, codebook 1-N acustici) è ciò che fa funzionare Moshi e Sesame CSM.

## Il concetto

![Panorama di quattro codec: EnCodec, DAC, SNAC (multi-scala), Mimi (semantico+acustico)](../assets/codec-comparison.svg)

### Il trucco centrale: Residual Vector Quantization (RVQ)

Invece di un unico grande codebook (che richiederebbe milioni di codici per una buona qualità), tutti i codec audio moderni usano la **RVQ**: una cascata di piccoli codebook. Il primo codebook quantizza l'output dell'encoder; il secondo quantizza il residuo; e così via. Ogni codebook ha 1024 codici. 8 codebook = vocabolario effettivo di $1024^8 = 10^{24}$.

In fase di inferenza, il decoder somma tutti i codici scelti per ogni frame per ricostruire.

### I quattro codec che contano nel 2026

**EnCodec (Meta, 2022).** La baseline. Encoder-decoder sulla forma d'onda, con collo di bottiglia RVQ. 24 kHz, fino a 32 codebook, di default 4 codebook a 1.5 kbps. Usa un'architettura `1D conv + transformer + 1D conv`. Usato da MusicGen.

**DAC (Descript, 2023).** RVQ con codebook normalizzati L2, funzioni di attivazione periodiche, loss migliorate. La fedeltà di ricostruzione più alta tra i codec aperti: con 12 codebook a volte è indistinguibile dal parlato originale. 44.1 kHz a banda piena.

**SNAC (Hubert Siuzdak, 2024).** RVQ multi-scala: i codebook grossolani operano a un frame rate più basso di quelli fini. Di fatto modella l'audio in modo gerarchico: uno "schizzo" grossolano a ~12 Hz più il dettaglio a 50 Hz. Usato da Orpheus-3B perché la struttura gerarchica si adatta bene alla generazione basata su LM.

**Mimi (Kyutai, 2024).** La svolta del 2026. Frame rate di 12.5 Hz (bassissimo), 8 codebook a 4.4 kbps. Il codebook 0 è **distillato da WavLM**: addestrato a predire le feature di contenuto vocale di WavLM. I codebook 1-7 sono residui acustici. Questa separazione alimenta Moshi (Lezione 15) e Sesame CSM.

### Il frame rate conta per il language modeling

Frame rate più basso = sequenza più corta = LM più veloce.

| Codec | Frame rate | 1 s = N frame | Adatto a |
|-------|-----------|----------------|---------|
| EnCodec-24k | 75 Hz | 75 | musica, audio generico |
| DAC-44.1k | 86 Hz | 86 | musica ad alta fedeltà |
| SNAC-24k (grossolano) | ~12 Hz | 12 | LM autoregressivo efficiente |
| Mimi | 12.5 Hz | 12.5 | parlato in streaming |

A 12.5 Hz, un enunciato di 10 secondi è di soli 125 frame del codec: un transformer li predice senza difficoltà.

### Token semantici e token acustici

```
frame_t → [semantic_token_t, acoustic_token_0_t, acoustic_token_1_t, ..., acoustic_token_6_t]
```

- **Token semantico (codebook 0 in Mimi).** Codifica cosa è stato detto: fonemi, parole, contenuto. Distillato da WavLM tramite una loss di predizione ausiliaria.
- **Token acustici (codebook 1-7).** Codificano timbro, identità del parlante, prosodia, rumore di fondo, dettaglio fine.

Un LM autoregressivo predice prima il token semantico (condizionato sul testo), poi i token acustici (condizionati sul semantico + un riferimento del parlante). Questa fattorizzazione è il motivo per cui i TTS moderni possono clonare voci zero-shot: il modello semantico gestisce il contenuto; il modello acustico gestisce il timbro.

### Qualità di ricostruzione nel 2026 (bit al secondo, bitrate più basso è meglio)

| Codec | Bitrate | PESQ | ViSQOL |
|-------|---------|------|--------|
| Opus-20kbps | 20 kbps | 4.0 | 4.3 |
| EnCodec-6kbps | 6 kbps | 3.2 | 3.8 |
| DAC-6kbps | 6 kbps | 3.5 | 4.0 |
| SNAC-3kbps | 3 kbps | 3.3 | 3.8 |
| Mimi-4.4kbps | 4.4 kbps | 3.1 | 3.7 |

I codec tradizionali come Opus vincono ancora, a parità di bit, sulla qualità percepita. I codec neurali vincono sui **token discreti** (che Opus non produce) e sulla **qualità per i modelli generativi** (cosa riesce a fare l'LM con quei token).

```figure
rvq-codec-cascade
```

## Costruiscilo

### Passo 1: codifica con EnCodec

```python
from encodec import EncodecModel
import torch

model = EncodecModel.encodec_model_24khz()
model.set_target_bandwidth(6.0)  # kbps

wav = torch.randn(1, 1, 24000)
with torch.no_grad():
    encoded = model.encode(wav)
codes, scale = encoded[0]
# codes: (1, n_codebooks, n_frames), dtype=int64
```

`n_codebooks=8` a 6 kbps. Ogni codice va da 0 a 1023 (10 bit).

### Passo 2: decodifica e misura la ricostruzione

```python
with torch.no_grad():
    wav_recon = model.decode([(codes, scale)])

from torchaudio.functional import compute_deltas
import torch.nn.functional as F

mse = F.mse_loss(wav_recon[:, :, :wav.shape[-1]], wav).item()
```

### Passo 3: la separazione semantico-acustica (stile Mimi)

```python
from moshi.models import loaders
mimi = loaders.get_mimi()

with torch.no_grad():
    codes = mimi.encode(wav)  # shape (1, 8, frames@12.5Hz)

semantic = codes[:, 0]
acoustic = codes[:, 1:]
```

Il codebook semantico 0 è allineato a WavLM. Puoi addestrare un transformer testo-semantico, con un vocabolario molto più piccolo che andando direttamente all'audio. Poi un decoder separato acustico-forma d'onda si condiziona su un riferimento del parlante.

### Passo 4: perché un LM autoregressivo sui token del codec funziona

Per una clip di parlato di 10 s con i 12.5 Hz × 8 codebook di Mimi:

```math
N_{\text{tokens}} = 10 \times 12.5 \times 8 = 1000 \text{ tokens}
```

1000 token sono un contesto banale per un transformer. Un transformer da 256M parametri può generare 10 secondi di parlato in millisecondi su una GPU moderna.

## Usalo

Associa problema → codec:

| Task | Codec |
|------|-------|
| Generazione musicale generica | EnCodec-24k |
| Ricostruzione alla massima fedeltà | DAC-44.1k |
| LM autoregressivo sul parlato (TTS) | SNAC o Mimi |
| Parlato full duplex in streaming | Mimi (12.5 Hz) |
| Libreria di effetti sonori con testo | EnCodec + condizionamento T5 |
| Editing audio di precisione | DAC + inpainting |

Regola pratica: **se stai costruendo un modello generativo, parti da Mimi o SNAC. Se stai costruendo una pipeline di compressione, usa Opus.**

## Insidie

- **Troppi codebook.** Aggiungere codebook aumenta la fedeltà linearmente, ma aumenta linearmente anche la lunghezza della sequenza dell'LM. Fermati a 8-12.
- **Frame rate non corrispondenti.** Addestrare l'LM su Mimi a 12.5 Hz e poi fare fine-tuning su EnCodec a 50 Hz fallisce in silenzio.
- **Supporre che tutti i codebook siano uguali.** In Mimi, il codebook 0 porta il contenuto; perderlo distrugge l'intelligibilità. Perdere il codebook 7 si nota appena.
- **Usare la qualità di ricostruzione come unica metrica.** Un codec può ricostruire benissimo ma essere inutile per la generazione basata su LM se la struttura semantica è scadente.

## Mettilo in produzione

Salva come `outputs/skill-codec-picker.md`. Scegli un codec per un dato task generativo o di compressione.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Implementa un quantizzatore giocattolo scalare + residuo e misura l'errore di ricostruzione man mano che aggiungi codebook.
2. **Medio.** Installa `encodec` e confronta 1, 4, 8, 32 codebook su una clip di parlato tenuta da parte. Traccia PESQ o MSE in funzione del bitrate.
3. **Difficile.** Carica Mimi. Codifica una clip. Sostituisci il codebook 0 con interi casuali; decodifica. Poi fai lo stesso con il codebook 7. Confronta le due corruzioni: la corruzione del codebook 0 dovrebbe distruggere l'intelligibilità; quella del codebook 7 non dovrebbe cambiare quasi nulla.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| RVQ | Quantizzazione residua | Cascata di piccoli codebook; ognuno quantizza il residuo del precedente. |
| Frame rate | Velocità del codec | Quanti frame di token al secondo. Più basso = LM più veloce. |
| Codebook semantico | Codebook 0 (Mimi) | Codebook distillato da feature SSL; codifica il contenuto. |
| Codebook acustici | Tutto il resto | Timbro, prosodia, rumore, dettaglio fine. |
| PESQ / ViSQOL | Qualità percepita | Metriche oggettive correlate con il MOS. |
| EnCodec | Il codec di Meta | La baseline RVQ; usato da MusicGen. |
| Mimi | Il codec di Kyutai | Frame rate di 12.5 Hz; separazione semantico-acustica; alimenta Moshi. |

## Letture consigliate

- [Défossez et al. (2023). EnCodec](https://arxiv.org/abs/2210.13438): la baseline RVQ.
- [Kumar et al. (2023). Descript Audio Codec (DAC)](https://arxiv.org/abs/2306.06546): il codec aperto a più alta fedeltà.
- [Siuzdak (2024). SNAC](https://arxiv.org/abs/2410.14411): RVQ multi-scala.
- [Kyutai (2024). Mimi codec](https://kyutai.org/codec-explainer): separazione semantico-acustica, distillazione da WavLM.
- [Borsos et al. (2023). AudioLM](https://arxiv.org/abs/2209.03143): il paradigma semantico/acustico a due stadi.
- [Zeghidour et al. (2021). SoundStream](https://arxiv.org/abs/2107.03312): il codec RVQ streamable originale.
