# Modelli video-linguaggio: token temporali e grounding

> Un video non è una pila di foto. Una clip di 5 secondi ha un ordinamento causale, verbi d'azione e una temporizzazione degli eventi che un modello di immagini non sa rappresentare. Video-LLaMA (Zhang et al., giugno 2023) ha rilasciato il primo video-LLM aperto con grounding audio-visivo. VideoChat e Video-LLaVA hanno fatto scalare lo schema. Nel 2025 la M-RoPE allineata nel tempo di Qwen2.5-VL ha chiuso il divario con i modelli proprietari di frontiera. Ogni sistema ha risolto i token temporali a modo suo: un Q-former per clip, concat-pool per fotogramma, M-RoPE allineata nel tempo per token. Questa lezione legge gli schemi, costruisce un campionatore di fotogrammi uniforme contro uno dinamico e valuta su task di temporal grounding.

**Type:** Build
**Languages:** Python (stdlib, frame sampler + temporal-grounding evaluator), TypeScript
**Prerequisites:** Phase 12 · 08 (LLaVA-OneVision)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Spiegare perché la codifica posizionale temporale cambia le prestazioni dei VLM video indipendentemente dall'encoder visivo.
- Confrontare il campionamento di fotogrammi uniforme, a FPS dinamico e guidato dagli eventi in termini di token al secondo contro accuratezza del grounding.
- Descrivere i design Q-former per clip (Video-LLaMA), pooling per fotogramma (Video-LLaVA) e M-RoPE allineata nel tempo per token (Qwen2.5-VL).
- Nominare i quattro benchmark video: VideoMME, TempCompass, EgoSchema, Video-MMMU.

## Il problema

Un video di 1 minuto a 30 FPS sono 1800 fotogrammi. Con 196 token visivi per fotogramma (ViT-B a 224), fanno 352k token: più di qualsiasi finestra di contesto di un LLM dell'era 2024.

Esistono tre strategie di riduzione:

1. Sottocampionare i fotogrammi (1-8 FPS a seconda del contenuto).
2. Fare il pooling aggressivo dei token patch di ogni fotogramma (pool bilineare 3x3 o 4x4).
3. Comprimere con un Q-former che prende una clip di 16 fotogrammi e produce 64 token.

Ogni compromesso è diverso. Il sottocampionamento perde dettaglio temporale. Il pooling perde dettaglio spaziale. Il Q-former perde un po' di entrambi ma risparmia token.

La codifica della posizione temporale è l'altro asse: come fa il modello a sapere che il fotogramma 5 viene prima del 6? Le opzioni includono una semplice RoPE temporale 1D (Video-LLaMA), embedding temporali appresi (Video-LLaVA) e la M-RoPE allineata nel tempo (Qwen2.5-VL, 3D completa).

## Il concetto

### Video-LLaMA: Q-former per clip + ramo audio

Video-LLaMA (2023) è stato il primo video-LLM aperto. Architettura:

- Clip di 16 fotogrammi a 2 FPS (quindi 8 secondi).
- Feature ViT per fotogramma -> Video Q-former che fa cross-attention su tutti i 16 fotogrammi -> 32 query apprese -> LLM.
- Ramo audio parallelo: forma d'onda -> encoder audio ImageBind -> Audio Q-former -> 32 query -> LLM.

Punto di forza: ragionamento congiunto audio-visivo. Punto debole: lunghezza della clip fissa, nessun grounding temporale arbitrario.

### VideoChat e Video-LLaVA

VideoChat ha mantenuto l'idea di Video-LLaMA ma ha eliminato l'audio e semplificato. Video-LLaVA (Lin et al., 2023) ha addestrato un unico encoder visivo sia su immagini sia su fotogrammi video ("alignment before projection"), ottenendo una rappresentazione unificata. Entrambi sono encoder CLIP congelato + MLP + LLM.

Nessuno dei due gestisce video lunghi. Sono entrambi sistemi da 8-16 fotogrammi.

### Qwen2.5-VL e la M-RoPE allineata nel tempo

Qwen2.5-VL mantiene la M-RoPE (Multimodal Rotary Position Embedding) di Qwen2-VL e ne allinea l'asse temporale al tempo assoluto. Ogni token patch porta una posizione (t, h, w) in cui t segue il timestamp reale (non l'indice del fotogramma). Qwen2.5-Omni (Lezione 12.20) ha poi chiamato TMRoPE, Time-aligned Multimodal RoPE, la propria versione audio e video della stessa idea.

Differenze chiave rispetto a un semplice embedding temporale:

- Tempo assoluto, non indice. Il modello vede "a 4.2 secondi", non "al fotogramma 15".
- Rotazione per token, non per clip. Ogni token visivo ruota in modo indipendente in base al proprio timestamp.
- Compatibile con l'FPS dinamico. Se campioni a 2 FPS qui e a 4 FPS là, la M-RoPE allineata nel tempo gestisce nativamente la spaziatura irregolare.

La M-RoPE allineata nel tempo abilita query come "a che secondo salta il gatto?". Il modello può rispondere "a 4.2 secondi". Video-LLaMA poteva dire solo "all'inizio della clip".

### Strategie di campionamento dei fotogrammi

Uniforme: campiona N fotogrammi in modo regolare sulla durata. Semplice, perde i picchi di movimento.

FPS dinamico: campiona in modo adattivo in base all'intensità del movimento. Il flusso ottico o la differenza tra fotogrammi individua i segmenti ad alto movimento da campionare più densamente. Qwen2.5-VL si addestra così.

Guidato dagli eventi: esegui un detector leggero e campiona di più dove avviene l'azione. Usato da VideoAgent.

Keyframe + contesto: campiona ai confini dei plan + qualche fotogramma adiacente. Usato per i contenuti cinematografici.

### Pooling per fotogramma

A 1 FPS e 576 token per fotogramma, una clip di 5 minuti sono 172,800 token. Questo supera il contesto da 128k di Qwen2.5-VL-72B, quindi devi abbassare il frame rate o fare prima il pooling dei token per fotogramma.

Il pool bilineare 3x3 riduce a 64 token per fotogramma -> 19,200 token per 5 minuti. Il punto ottimale per la maggior parte dei task.

Fai un pooling più aggressivo (6x6 -> 16 token per fotogramma) per i workflow di agent in cui il dettaglio spaziale conta meno.

### I quattro benchmark video

- VideoMME: comprensione video completa, breve + media + lunga.
- TempCompass: ragionamento temporale a grana fine, domande "prima" / "dopo".
- EgoSchema: video in prima persona a lungo orizzonte.
- Video-MMMU: domande video multimodali multidisciplinari.

Una valutazione completa di un VLM video li copre tutti e quattro. Sollecitano assi diversi: TempCompass riguarda tutto l'ordinamento, EgoSchema il ragionamento su 3+ minuti, VideoMME copre durate diverse.

### Formati di output del grounding

Formati di output per il temporal grounding:

- Testo libero: "Il gatto salta intorno ai 4 secondi." Facile da analizzare ma impreciso.
- JSON strutturato: `{"event": "jump", "start": 4.1, "end": 4.3}`. Qwen2.5-VL si addestra su questo.
- Basato su token: token speciali `<time>4.1</time>` intercalati alla risposta. Alcuni modelli video li usano; Qwen2.5-VL invece codifica il tempo negli ID di posizione M-RoPE e risponde in testo o JSON.

Il formato basato su token è il più accurato per l'uso a valle. Il formato di output JSON di Qwen2.5-VL si analizza direttamente.

### Best practice 2026

Per i VLM video nel 2026:

- Encoder: SigLIP 2 o un ViT a risoluzione nativa, con M-RoPE allineata nel tempo nell'LLM (Qwen2.5-VL).
- Campionamento dei fotogrammi: FPS dinamico (1-4 a seconda del movimento) con un tetto massimo di fotogrammi.
- Pooling per fotogramma: bilineare 3x3.
- Output: JSON strutturato con campi di tempo ed evento.
- Benchmark: VideoMME + TempCompass per l'uso generale; EgoSchema per il lungo orizzonte.

```figure
video-temporal-patches
```

## Usalo

`code/main.py` include:

- Campionatori di fotogrammi uniforme e a FPS dinamico.
- Un valutatore giocattolo di temporal grounding: dato un evento "ground truth" al tempo T e l'output di un modello, calcola l'accuratezza con una tolleranza.
- Un confronto tra Video-LLaMA (16 fotogrammi, Q-former), Video-LLaVA (8 fotogrammi, MLP), Qwen2.5-VL (FPS dinamico + M-RoPE allineata nel tempo).

## Mettilo in produzione

Questa lezione produce `outputs/skill-video-vlm-frame-planner.md`. Dato un task video (monitoraggio, riconoscimento di azioni, temporal grounding, riassunto), sceglie il campionatore di fotogrammi, il fattore di pooling, il formato di output e la fascia di accuratezza attesa.

## Esercizi

1. Per una dimostrazione di cucina di 3 minuti, scegli tra FPS uniforme e dinamico. Giustifica con un conteggio dei token.

2. Cosa aggiunge di specifico la M-RoPE allineata nel tempo che una semplice tabella di embedding temporali non può fare?

3. Scrivi uno schema JSON per il temporal grounding che un VLM possa imparare a emettere. Includi i casi di errore.

4. Leggi la Sezione 3 di Video-LLaVA su "Alignment Before Projection". Perché è meglio che addestrare encoder separati per immagini e video?

5. Data la classifica di VideoMME, qual è il divario tra il miglior modello aperto e il miglior modello proprietario nel 2026? Quanta parte di quel divario è attribuibile alla codifica temporale e quanta alla scala dell'LLM di base?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Temporal grounding | "Risposte localizzate nel tempo" | Il VLM produce un intervallo di timestamp specifico per il momento in cui avviene un evento |
| M-RoPE allineata nel tempo | "TMRoPE" | Posizione rotary 3D il cui asse temporale segue i timestamp assoluti; Qwen2.5-VL la usa per il video, e Qwen2.5-Omni chiama TMRoPE la sua forma audio e video |
| FPS dinamico | "Campionamento sensibile al movimento" | Campiona più fotogrammi nei segmenti ad alto movimento, meno in quelli statici |
| Pooling dei fotogrammi | "Compressione spaziale per fotogramma" | Riduce le patch per fotogramma con interpolazione bilineare prima dell'LLM |
| Video Q-former | "Compressore di clip" | Collo di bottiglia a cross-attention che mappa N fotogrammi su K query apprese |
| VideoMME | "Benchmark video" | Benchmark video completo breve/medio/lungo, 2500+ campioni |

## Letture consigliate

- [Zhang et al. — Video-LLaMA (arXiv:2306.02858)](https://arxiv.org/abs/2306.02858)
- [Li et al. — VideoChat (arXiv:2305.06355)](https://arxiv.org/abs/2305.06355)
- [Lin et al. — Video-LLaVA (arXiv:2311.10122)](https://arxiv.org/abs/2311.10122)
- [Qwen Team — Qwen2.5-VL (arXiv:2502.13923)](https://arxiv.org/abs/2502.13923)
- [Lin et al. — VILA-1.5 (arXiv:2312.07533)](https://arxiv.org/abs/2312.07533)
