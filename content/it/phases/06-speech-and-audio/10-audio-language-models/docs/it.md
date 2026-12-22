# Modelli audio-linguistici: Qwen2.5-Omni, Audio Flamingo, GPT-4o Audio

> Nel 2026 i modelli audio-linguistici ragionano su parlato, suoni ambientali e musica. Qwen2.5-Omni-7B eguaglia GPT-4o Audio su MMAU-Pro. Audio Flamingo Next batte Gemini 2.5 Pro su LongAudioBench. Il divario tra modelli aperti e chiusi è di fatto colmato, tranne che nei task multi-audio, dove tutti sono vicini al caso.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 6 · 04 (ASR), Phase 12 · 03 (Vision-Language Models), Phase 7 · 10 (Audio Transformers)
**Time:** ~45 minutes

## Il problema

Hai 5 secondi di audio: un cane abbaia, qualcuno urla "stop!", poi silenzio. Le domande utili attraversano più assi:

- **Trascrizione.** "Cosa è stato detto?": territorio dell'ASR.
- **Ragionamento semantico.** "La persona è in pericolo?": richiede di capire insieme l'abbaio, l'urlo e il silenzio.
- **Ragionamento musicale.** "Quali strumenti suonano la melodia?"
- **Recupero su audio lunghi.** "In quale punto di questa lezione di 90 minuti l'insegnante ha spiegato la discesa del gradiente?"

Un singolo modello che risponde a tutte queste domande con un solo prompt è un **modello audio-linguistico** (LALM / ALM). È diverso dall'ASR puro: un LALM produce risposte libere in linguaggio naturale, non solo trascrizioni.

## Il concetto

![Modello audio-linguistico: encoder audio + proiettore + decoder LLM](../assets/alm-architecture.svg)

### Lo schema a tre componenti

Ogni LALM del 2026 ha lo stesso scheletro:

1. **Encoder audio.** Encoder di Whisper · BEATs · CLAP · WavLM · oppure un encoder personalizzato per ogni modello.
2. **Proiettore (projector).** Uno strato lineare o un MLP che porta le feature dell'encoder audio nello spazio degli embedding dei token dell'LLM.
3. **LLM.** Decoder basato su Llama / Qwen / Gemma. Riceve token di testo e audio intercalati; genera testo.

Addestramento:

- **Fase 1.** Congeli encoder e LLM; addestri solo il proiettore su dati di ASR / captioning.
- **Fase 2.** Fine-tuning completo o LoRA su task audio di instruction-following (QA, ragionamento, comprensione musicale).
- **Fase 3 (opzionale).** Voce in ingresso / voce in uscita: si aggiunge un decoder vocale. Qwen2.5-Omni e AF3-Chat lo fanno.

### La mappa dei modelli 2026

| Modello | Backbone | Encoder audio | Modalità di output | Accesso |
|-------|----------|---------------|-----------------|--------|
| Qwen2.5-Omni-7B | Qwen2.5-7B | Personalizzato + Whisper | testo + parlato | Apache-2.0 |
| Qwen3-Omni | Qwen3 | Personalizzato | testo + parlato | Apache-2.0 |
| Audio Flamingo 3 | Qwen2 | AF-CLAP | testo | NVIDIA non commerciale |
| Audio Flamingo Next | Qwen2 | AF-CLAP v2 | testo | NVIDIA non commerciale |
| SALMONN | Vicuna | Whisper + BEATs | testo | Apache-2.0 |
| LTU / LTU-AS | Llama | CAV-MAE | testo | Apache-2.0 |
| GAMA | Llama | AST + Q-Former | testo | Apache-2.0 |
| Gemini 2.5 Flash/Pro (chiuso) | Gemini | proprietario | testo + parlato | API |
| GPT-4o Audio (chiuso) | GPT-4o | proprietario | testo + parlato | API |

### Verifica dei benchmark con la realtà (2026)

**MMAU-Pro.** 1800 coppie domanda-risposta che coprono parlato / suoni / musica / misto. Include un sottoinsieme multi-audio.

| Modello | Complessivo | Parlato | Suoni | Musica | Multi-audio |
|-------|---------|--------|-------|-------|-------------|
| Gemini 2.5 Pro | ~60% | 73.4% | 51.9% | 64.9% | ~22% |
| Gemini 2.5 Flash | ~57% | 73.4% | 50.5% | 64.9% | 21.2% |
| GPT-4o Audio | 52.5% | — | — | — | 26.5% |
| Qwen2.5-Omni-7B | 52.2% | 57.4% | 47.6% | 61.5% | ~20% |
| Audio Flamingo 3 | ~54% | — | — | — | — |
| Audio Flamingo Next | SOTA su LongAudioBench | — | — | — | — |

La **colonna multi-audio è impietosa per tutti.** Il caso, su una scelta multipla a 4 opzioni, vale il 25%; la maggior parte dei modelli ottiene un punteggio intorno a quel valore. I LALM faticano ancora a confrontare due clip.

### Dove i LALM sono utili nel 2026

- **Audit di conformità delle registrazioni dei call center.** "L'operatore ha citato l'informativa obbligatoria?"
- **Accessibilità.** Descrivere eventi sonori a utenti sordi (non solo trascrivere).
- **Moderazione dei contenuti.** Rilevare linguaggio violento + tono minaccioso + contesto di sottofondo.
- **Suddivisione in capitoli di podcast / riunioni.** Riassunto semantico, non solo turni dei parlanti.
- **Analisi di cataloghi musicali.** "Trova tutte le tracce con un cambio di tonalità nella sezione B."

### Dove NON sono (ancora) utili

- Teoria musicale di dettaglio (sotto il livello degli accordi).
- Ragionamento attribuito ai parlanti su conversazioni lunghe (peggiora oltre i 10 minuti).
- Confronto multi-audio (22-26% è appena sopra il caso).
- Ragionamento in streaming in tempo reale (la maggior parte fa inferenza batch offline).

```figure
v4-alm-tokens
```

## Costruiscilo

### Passo 1: interroga Qwen2.5-Omni

```python
from transformers import AutoModelForCausalLM, AutoProcessor

processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-Omni-7B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Omni-7B", torch_dtype="auto")

audio, sr = load_wav("clip.wav", sr=16000)
messages = [{
    "role": "user",
    "content": [
        {"type": "audio", "audio": audio},
        {"type": "text", "text": "What sounds do you hear, and what's happening?"},
    ],
}]
inputs = processor.apply_chat_template(messages, tokenize=True, return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=200)
print(processor.decode(output[0], skip_special_tokens=True))
```

### Passo 2: lo schema del proiettore

```python
import torch.nn as nn

class AudioProjector(nn.Module):
    def __init__(self, audio_dim=1280, llm_dim=4096):
        super().__init__()
        self.down = nn.Linear(audio_dim, llm_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(llm_dim, llm_dim)

    def forward(self, audio_features):
        return self.up(self.act(self.down(audio_features)))
```

Tutto qui. Il proiettore di solito è fatto di 1-3 layer lineari. Addestrarlo su coppie ASR (audio → trascrizione) è il task di pre-addestramento della Fase 1.

### Passo 3: benchmark su MMAU / LongAudioBench

```python
from datasets import load_dataset
mmau = load_dataset("gamma-lab-umd/MMAU-Pro", split="test")
mcq = mmau.filter(lambda item: len(item["choices"] or []) > 1)

correct = 0
for item in mcq:
    answer = call_model(item["audio_path"], item["question"], item["choices"])
    if answer == item["answer"]:
        correct += 1
print(f"Accuracy: {correct / len(mcq):.3f}")
```

`audio_path` punta al file `data.zip` del repository del dataset (circa 47 GB), quindi scaricalo e decomprimilo prima di calcolare i punteggi. Questo ciclo a corrispondenza esatta è un controllo di sanità, non lo scorer del benchmark, quindi il suo numero non è confrontabile con i risultati MMAU-Pro pubblicati. L'evaluator ufficiale abbina le risposte a scelta multipla tramite similarità degli embedding (NV-Embed-v2), valuta le risposte aperte con un LLM come giudice e verifica le risposte di instruction-following con regole regex: scrivi le predizioni in una colonna `model_output` ed esegui `evaluate_mmau_pro_comprehensive.py` dal [repository di MMAU-Pro](https://github.com/sonalkum/MMAUPro). Riporta ogni `category` (parlato, suoni, musica, multi e le altre) separatamente. I numeri aggregati nascondono dove il modello sbaglia.

## Usalo

| Task | Scelta 2026 |
|------|-----------|
| QA audio a risposta libera (aperto) | Qwen2.5-Omni-7B |
| Miglior modello aperto su audio lunghi | Audio Flamingo Next |
| Miglior modello chiuso | Gemini 2.5 Pro |
| Agent con voce in ingresso / voce in uscita | Qwen2.5-Omni o GPT-4o Audio |
| Ragionamento musicale | Audio Flamingo 3 o 2 (AF-CLAP specializzato sulla musica) |
| Audit di call center | Gemini 2.5 Pro via API, con RAG sui documenti delle tue policy |

## Insidie

- **Fiducia eccessiva sul multi-audio.** Se il tuo task richiede "quale clip contiene X", le prestazioni a livello del caso sono reali.
- **Degrado sugli audio lunghi.** Oltre i 10 minuti, l'attribuzione dei parlanti si rompe nella maggior parte dei modelli. Fai prima la diarizzazione (Lezione 6), poi riassumi.
- **Allucinazioni sul silenzio.** È lo stesso problema di Whisper, ereditato dai LALM che usano l'encoder di Whisper. Filtra con un VAD.
- **Benchmark scelti ad arte.** I post dei vendor mettono in evidenza le categorie migliori. Esegui tu stesso il sottoinsieme multi-audio di MMAU-Pro.

## Mettilo in produzione

Salva come `outputs/skill-alm-picker.md`. Scegli LALM + sottoinsieme di benchmark + modalità di output (testo o parlato) per un dato task di comprensione audio.

## Esercizi

1. **Facile.** Esegui `code/main.py` per vedere uno schema giocattolo di proiettore + un instradamento finto di un LALM da (embedding audio, token di testo) → token di output.
2. **Medio.** Valuta Qwen2.5-Omni-7B su 100 elementi di parlato di MMAU-Pro. Confronta con il numero riportato nel paper.
3. **Difficile.** Costruisci una baseline minima di audio captioning: encoder BEATs + proiettore a 2 layer + Llama-3.2-1B congelato. Fai il fine-tuning solo del proiettore su AudioCaps. Confronta con SALMONN su Clotho-AQA.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| LALM | ChatGPT per l'audio | Encoder audio + proiettore + decoder LLM. |
| Proiettore | Adapter | Piccolo MLP che mappa le feature audio nello spazio degli embedding dell'LLM. |
| MMAU | Il benchmark | 10k coppie domanda-risposta audio su parlato, suoni, musica. |
| MMAU-Pro | MMAU più difficile | 1800 domande multi-audio / con molto ragionamento. |
| LongAudioBench | Eval su audio lunghi | Clip di più minuti con query semantiche. |
| Voce in ingresso / voce in uscita | Nativo per il parlato | Il modello riceve parlato ed emette parlato senza passare dal testo. |

## Letture consigliate

- [Chu et al. (2024). Qwen2-Audio](https://arxiv.org/abs/2407.10759): architettura di riferimento.
- [Alibaba (2025). Qwen2.5-Omni](https://huggingface.co/Qwen/Qwen2.5-Omni-7B): parlato in ingresso, parlato in uscita.
- [NVIDIA (2025). Audio Flamingo 3](https://arxiv.org/abs/2507.08128): il leader aperto sugli audio lunghi.
- [NVIDIA (2026). Audio Flamingo Next](https://arxiv.org/abs/2604.10905): SOTA su LongAudioBench.
- [Tang et al. (2023). SALMONN](https://arxiv.org/abs/2310.13289): pioniere del doppio encoder.
- [Classifica MMAU-Pro](https://sonalkum.github.io/mmau-pro/): ranking 2026 aggiornati in tempo reale.
