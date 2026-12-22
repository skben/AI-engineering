# Whisper — Architettura e fine-tuning

> Whisper è un transformer encoder-decoder con finestra di 30 secondi, addestrato su 680k ore di coppie audio-testo multilingue con supervisione debole. Un'unica architettura, più compiti, robusta su 99 lingue. L'ASR di riferimento del 2026.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 04 (ASR), Phase 5 · 10 (Attention), Phase 7 · 05 (Full Transformer)
**Time:** ~75 minutes

## Il problema

Whisper, rilasciato da OpenAI nel settembre 2022, è stato il primo modello ASR distribuito come commodity: incolli l'audio, ottieni il testo, 99 lingue, robusto al rumore, gira su un laptop. Nel 2024 OpenAI aveva rilasciato le varianti Large-v3 e Turbo; nel 2026 Whisper è la baseline predefinita per tutto, dalla trascrizione di podcast agli assistenti vocali ai sottotitoli di YouTube.

Ma Whisper non è una pipeline che puoi trattare come una scatola nera per sempre. Lo spostamento di dominio lo mette in crisi: gergo tecnico, accenti dei parlanti, nomi propri, clip brevi, silenzio. Devi sapere:

1. Cos'è davvero al suo interno.
2. Come dargli audio a chunk, in streaming o di lunga durata nel modo corretto.
3. Quando fare fine-tuning e come.

## Il concetto

![Whisper encoder-decoder, tasks, chunked inference, fine-tune](../assets/whisper.svg)

**Architettura.** Transformer encoder-decoder standard.

- Input: spettrogramma log-mel di 30 secondi, 80 mel, hop di 10 ms → 3000 frame. Le clip più corte vengono riempite con zeri, quelle più lunghe vengono divise in chunk.
- Encoder: conv-downsample (stride 2) + `N` blocchi transformer. Per Large-v3: 32 layer, 1280 dimensioni, 20 head.
- Decoder: `N` blocchi transformer con self-attention causale + cross-attention sull'output dell'encoder. Stessa dimensione dell'encoder.
- Output: token BPE su un vocabolario di 51,865 token.

Large-v3 ha 1.55B parametri. Turbo usa un decoder a 4 layer (da 32), tagliando la latenza di 8× con una perdita di WER <1%.

**Il formato del prompt.** Whisper è un modello multi-compito guidato da token speciali nel prompt del decoder:

```
<|startoftranscript|><|en|><|transcribe|><|notimestamps|> Hello world.<|endoftext|>
```

- `<|en|>`: tag della lingua; indica la lingua parlata nell'audio. Omettilo e Whisper rileva prima la lingua.
- `<|transcribe|>` o `<|translate|>`: tag del compito; trascrive il parlato nella lingua di origine, oppure lo traduce in testo inglese.
- `<|notimestamps|>`: salta i timestamp a livello di parola (più veloce).

Il prompt è ciò che permette a un solo modello di svolgere molti compiti. Cambia `<|en|>` in `<|fr|>` e trascrive il francese.

**Finestra di 30 secondi.** Tutto è fissato a 30 secondi. Le clip più lunghe richiedono chunking; quelle più corte vengono riempite. Le finestre non sono nativamente in streaming: per questo esistono WhisperX, Whisper-Streaming e faster-whisper.

**Normalizzazione log-mel.** `(log_mel - mean) / std` dove le statistiche provengono dal corpus di addestramento di Whisper stesso. Devi usare il preprocessing di Whisper (`whisper.audio.log_mel_spectrogram`), non `librosa.feature.melspectrogram`.

### Varianti nel 2026

| Variante | Parametri | Latenza (A100) | WER (LibriSpeech-clean) |
|---------|--------|----------------|------------------------|
| Tiny | 39M | 1× realtime | 5.4% |
| Base | 74M | 1× | 4.1% |
| Small | 244M | 1× | 3.0% |
| Medium | 769M | 1× | 2.7% |
| Large-v3 | 1.55B | 2× | 1.8% |
| Large-v3-turbo | 809M | 8× | 1.58% |
| Whisper-Streaming (2024) | 1.55B | streaming | 2.0% |

### Fine-tuning

Flusso di lavoro canonico nel 2026:

1. Raccogli 10–100 ore di audio del dominio target con trascrizioni allineate.
2. Esegui `transformers.Seq2SeqTrainer` con la callback `generate_with_loss`.
3. Efficiente nei parametri: LoRA su `q_proj`, `k_proj`, `v_proj` dei layer di attenzione riduce la memoria GPU di 4× con un costo <0.3 di WER.
4. Congela l'encoder se hai <10 ore. Addestra solo il decoder.
5. Usa il tokenizer e il formato di prompt di Whisper; non sostituire mai i tokenizer.

Risultati della community: il fine-tuning di Medium su 20 ore di dettatura medica abbassa il WER dal 12% al 4.5% sul vocabolario medico. Il fine-tuning di Turbo su 4 ore di islandese abbassa il WER dal 18% al 6%.

```figure
sp-asr-attention
```

## Costruiscilo

### Passo 1: esegui Whisper così com'è

```python
import whisper
model = whisper.load_model("large-v3-turbo")
result = model.transcribe(
    "clip.wav",
    language="en",
    task="transcribe",
    temperature=0.0,
    condition_on_previous_text=False,  # prevents runaway repetition
)
print(result["text"])
for seg in result["segments"]:
    print(f"[{seg['start']:.2f}–{seg['end']:.2f}] {seg['text']}")
```

Default chiave che dovresti sempre sovrascrivere: `temperature=0.0` (il campionamento di default usa una catena di fallback 0.0 → 0.2 → 0.4 …), `condition_on_previous_text=False` (previene il problema delle allucinazioni a cascata) e `no_speech_threshold=0.6` (rilevamento del silenzio).

### Passo 2: audio lungo a chunk

```python
# whisperx is the 2026 reference for long-form with word-level timestamps
import whisperx
model = whisperx.load_model("large-v3-turbo", device="cuda", compute_type="float16")
segments = model.transcribe("1hour.mp3", batch_size=16, chunk_size=30)
```

WhisperX aggiunge (1) filtro con Silero VAD, (2) allineamento a livello di parola tramite wav2vec 2.0, (3) diarizzazione tramite `pyannote.audio`. Il cavallo di battaglia del 2026 per la trascrizione in produzione.

### Passo 3: fine-tuning con LoRA

```python
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import LoraConfig, get_peft_model

model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo")
lora = LoraConfig(
    r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1, bias="none", task_type="SEQ_2_SEQ_LM",
)
model = get_peft_model(model, lora)
# model.print_trainable_parameters()  -> ~3M trainable / 809M total
```

Poi il ciclo standard del Trainer. Checkpoint ogni 1000 passi. Valuta con il WER su un set di held-out.

### Passo 4: ispeziona cosa impara ogni layer

```python
# Grab cross-attention weights during decode to see what the decoder attends to.
with torch.inference_mode():
    out = model.generate(
        input_features=features,
        return_dict_in_generate=True,
        output_attentions=True,
    )
# out.cross_attentions: layer × head × step × src_len
```

Visualizza con una heatmap: vedrai un allineamento diagonale mentre i passi del decoder scorrono i frame dell'encoder. Quella diagonale è la nozione di timestamp di parola di Whisper.

## Usalo

Lo stack del 2026:

| Situazione | Scelta |
|-----------|------|
| Inglese generale, offline | Large-v3-turbo tramite `whisperx` |
| Mobile / edge | Whisper-Tiny quantizzato (int8) o Moonshine |
| Audio lunghi multilingue | Large-v3 tramite `whisperx` + diarizzazione |
| Lingua a poche risorse | Fine-tuning di Medium o Turbo con LoRA |
| Streaming (2 s di latenza) | Whisper-Streaming o Parakeet-TDT |
| Timestamp a livello di parola | WhisperX (forced alignment tramite wav2vec 2.0) |

`faster-whisper` (backend CTranslate2) è il runtime di inferenza CPU+GPU più veloce del 2026: 4× più veloce della versione standard con output identico.

## Insidie che ancora arrivano in produzione nel 2026

- **Testo allucinato sul silenzio.** Whisper addestrato su sottotitoli include "Thanks for watching!", "Subscribe!", testi di canzoni. Filtra sempre con un VAD prima di chiamarlo.
- **Cascata di `condition_on_previous_text`.** Un'allucinazione inquina le finestre successive. Impostalo a `False` a meno che non ti serva fluidità tra i chunk.
- **Padding delle clip brevi.** Una clip di 2 secondi riempita fino a 30 secondi può allucinare nel silenzio finale. Usa `pad=False` o filtra con VAD.
- **Statistiche mel sbagliate.** Usare i mel di librosa invece di quelli di Whisper produce output quasi casuale. Usa `whisper.audio.log_mel_spectrogram`.

## Mettilo in produzione

Salva come `outputs/skill-whisper-tuner.md`. Progetta un fine-tuning di Whisper o una pipeline di inferenza per un dato dominio.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Tokenizza un prompt in stile Whisper, calcola i budget di forma decodificati e stampa il piano dei chunk per una clip di 10 minuti.
2. **Medio.** Installa `faster-whisper`, trascrivi un podcast di 10 minuti, confronta il WER con una trascrizione umana. Prova `language="auto"` contro `language="en"` forzato.
3. **Difficile.** Usando `datasets` di HF, scegli una lingua con cui Whisper fatica (es. l'urdu), fai fine-tuning di Medium con LoRA per 2 epoch su 2 ore e riporta la differenza di WER.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Finestra di 30 s | Il limite di Whisper | Tetto rigido sull'input; dividi in chunk l'audio più lungo. |
| SOT | Start-of-transcript | `<\|startoftranscript\|>` avvia il prompt del decoder. |
| Token di timestamp | Allineamento temporale | Ogni offset di 0.02 s è un token speciale nel vocabolario da 51k. |
| Turbo | La variante veloce | Decoder a 4 layer, 8× più veloce, regressione di WER <1%. |
| WhisperX | Il wrapper per audio lunghi | VAD + Whisper + allineamento wav2vec + diarizzazione. |
| Fine-tuning LoRA | Addestramento efficiente | Aggiunge adattatori a basso rango all'attenzione; addestra ~0.3% dei parametri. |
| Allucinazione | Il fallimento silenzioso | Whisper produce inglese fluente a partire da rumore/silenzio. |

## Letture consigliate

- [Radford et al. (2022). Whisper paper](https://arxiv.org/abs/2212.04356) — l'architettura originale e la ricetta di addestramento.
- [OpenAI (2024). Whisper Large-v3-turbo release](https://github.com/openai/whisper/discussions/2363) — decoder a 4 layer, accelerazione 8×.
- [Bain et al. (2023). WhisperX](https://arxiv.org/abs/2303.00747) — audio lunghi, allineato a livello di parola, con diarizzazione.
- [Systran — faster-whisper repo](https://github.com/SYSTRAN/faster-whisper) — basato su CTranslate2, 4× più veloce.
- [HuggingFace — Whisper fine-tune tutorial](https://huggingface.co/blog/fine-tune-whisper) — guida canonica a LoRA / full-FT.
