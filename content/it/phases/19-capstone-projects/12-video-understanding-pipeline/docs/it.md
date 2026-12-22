# Capstone 12 — Pipeline di comprensione video (scene, QA, ricerca)

> Twelve Labs ha trasformato in prodotto Marengo + Pegasus. VideoDB ha rilasciato l'API CRUD-for-video. Molmo 2 di AI2 ha pubblicato checkpoint VLM aperti. Il contesto lungo di Gemini gestisce nativamente ore di video. TimeLens-100K ha definito il temporal grounding su larga scala. La pipeline del 2026 è ormai definita: segmentazione in scene, caption + embedding per scena, allineamento della trascrizione, indice multi-vettore e una query che risponde con timestamp (start, end) più anteprime dei frame. Il capstone consiste nell'ingerire 100 ore, raggiungere i benchmark pubblici e misurare l'allucinazione su domande di conteggio e di azione.

**Type:** Capstone
**Languages:** Python (pipeline), TypeScript (UI, pipeline scaffold)
**Prerequisites:** Phase 4 (CV), Phase 6 (speech), Phase 7 (transformers), Phase 11 (LLM engineering), Phase 12 (multimodal), Phase 17 (infrastructure)
**Phases exercised:** P4 · P6 · P7 · P11 · P12 · P17
**Time:** 30 hours

## Problema

Il QA su video lunghi è il problema multimodale più vorace di banda alla scala del 2026. Gemini 2.5 Pro può leggere nativamente un video di 2 ore, ma ingerire 100 ore di video in un corpus interrogabile richiede comunque un indice a livello di scena. La forma di produzione combina segmentazione in scene (TransNetV2 o PySceneDetect), caption per scena con un VLM (Gemini 2.5, Qwen3-VL-Max o Molmo 2), allineamento della trascrizione (Whisper-v3-turbo con timestamp per parola) e un indice multi-vettore che conserva affiancati caption, embedding del frame e trascrizione. La pipeline di query risponde con timestamp (start, end) più anteprime dei frame.

I benchmark sono pubblici (ActivityNet-QA, NeXT-GQA) più un tuo set personalizzato di 100 query. L'allucinazione su domande di conteggio e di tipo azione è la classe di fallimento notoriamente difficile; il capstone la misura in modo esplicito.

## Concetto

Tre pipeline girano in parallelo all'ingestione. La **segmentazione in scene** taglia il video in scene. La **caption con VLM** genera una caption per scena e un embedding del frame da un keyframe. L'**allineamento ASR** produce timestamp a livello di parola. I tre flussi vengono uniti per (scene_id, intervallo di tempo). Ogni scena riceve tre tipi di vettore in un indice multi-vettore (Qdrant): embedding della caption, embedding del keyframe, embedding della trascrizione.

Al momento della query, la domanda in linguaggio naturale viene lanciata contro tutti e tre i vettori; i risultati vengono fusi con RRF; un adapter di temporal grounding (stile TimeLens) raffina la finestra (start, end) dentro la scena migliore. Il sintetizzatore VLM (Gemini 2.5 Pro o Qwen3-VL-Max) riceve query + scene migliori + frame ritagliati e risponde con timestamp citati e un'anteprima del frame.

La misura dell'allucinazione conta. Le domande di conteggio ("quante persone entrano nella stanza?") e di tipo azione ("lo chef versa prima di mescolare?") sono notoriamente inaffidabili. Riporta l'accuratezza separatamente dalle domande descrittive.

## Architettura

```
video file / URL
      |
      v
PySceneDetect / TransNetV2  (scene segmentation)
      |
      +--- per-scene keyframe --- VLM caption + frame embedding
      |                            (Gemini 2.5 Pro / Qwen3-VL-Max / Molmo 2)
      |
      +--- audio channel --- Whisper-v3-turbo ASR + word timestamps
      |
      v
multi-vector Qdrant: {caption_emb, keyframe_emb, transcript_emb}
      |
query:
  dense queries against all three -> RRF merge -> top-k scenes
      |
      v
TimeLens / VideoITG temporal grounding (refine start/end within scene)
      |
      v
VLM synth: query + top scenes + frame previews
      |
      v
answer + (start, end) timestamps + frame thumbs + citations
```

## Stack

- Segmentazione in scene: TransNetV2 (stato dell'arte 2024-26) o PySceneDetect
- ASR: Whisper-v3-turbo tramite faster-whisper con timestamp per parola
- VLM per caption e risposta: Gemini 2.5 Pro o Qwen3-VL-Max o Molmo 2
- Temporal grounding: adapter addestrato con TimeLens-100K o VideoITG
- Indice: Qdrant con supporto multi-vettore (caption / frame / trascrizione)
- UI: Next.js 15 con player video HTML5 e miniature delle scene
- Eval: ActivityNet-QA, NeXT-GQA, set personalizzato di 100 domande etichettate a mano
- Benchmark di allucinazione: sottoinsiemi di conteggio e di tipo azione con etichette manuali

```figure
cf-scene-index
```

## Costruiscilo

1. **Ingest walker.** Accetta URL di YouTube o MP4 locali. Riduci a 720p se serve. Salva `{video_id, file_path}`.

2. **Segmentazione in scene.** Esegui TransNetV2 o PySceneDetect per produrre `[{scene_id, start_ms, end_ms, keyframe_path}]`. Obiettivo 100 ore: ~6k-8k scene.

3. **Passata ASR.** Esegui Whisper-v3-turbo sull'audio; esporta i timestamp a livello di parola; dividi in porzioni di trascrizione per scena.

4. **Caption con VLM.** Per ogni scena, chiama Gemini 2.5 Pro (o Qwen3-VL-Max) con il keyframe e un breve template di caption. Produci caption + embedding del frame.

5. **Indice multi-vettore.** Collection Qdrant con tre vettori con nome. Payload: `{video_id, scene_id, start_ms, end_ms, keyframe_url}`.

6. **Query.** La domanda in linguaggio naturale lancia tre query dense; fondi con reciprocal rank fusion; top-k=5 scene.

7. **Temporal grounding.** Esegui un adapter in stile TimeLens sulla scena migliore per raffinare la finestra (start, end) dentro la scena.

8. **Sintesi con VLM.** Chiama Gemini 2.5 Pro con la query + i clip delle top-3 scene (come immagini o brevi clip) + le trascrizioni. Richiedi citazioni `(video_id, start_ms, end_ms)`.

9. **Eval.** Esegui ActivityNet-QA e NeXT-GQA. Costruisci un set personalizzato di 100 query. Riporta l'accuratezza complessiva + la ripartizione per classe (conteggio, azione, descrittiva).

## Usalo

```
$ video-qa ask --url=https://youtube.com/watch?v=X "how many cars pass the intersection in the first minute?"
[scene]    23 scenes detected
[asr]      transcript complete, 4m12s
[index]    69 vectors written (23 scenes x 3)
[query]    top scene: scene 3 [01:32-01:54], confidence 0.84
[ground]   refined window: [00:12-00:58]
[synth]    gemini 2.5 pro, 1.4s
answer:    5 cars pass the intersection between 00:12 and 00:58.
citations: [scene 3: 00:12-00:58]
          [frame preview at 00:14, 00:27, 00:44, 00:51, 00:57]
```

## Mettilo in produzione

`outputs/skill-video-qa.md` è il deliverable. Dato un URL di YouTube o un video caricato, la pipeline indicizza le scene e risponde alle domande con citazioni con timestamp.

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | IoU del temporal grounding | Intersection-over-union su un set di grounding held-out |
| 20 | Accuratezza del QA | NeXT-GQA e set personalizzato da 100 query |
| 20 | Throughput di ingestione | Ore di video per dollaro speso |
| 20 | UI e UX delle citazioni | Link ai timestamp, striscia di miniature, salto al frame |
| 15 | Tasso di allucinazione | Accuratezza su conteggio e tipo azione, separatamente |
| **100** | | |

## Esercizi

1. Sostituisci Gemini 2.5 Pro con Qwen3-VL-Max nella passata di caption. Riporta la variazione di qualità delle caption su un campione di 50 scene valutato da umani.

2. Riduci l'embedding del frame per scena a un singolo vettore aggregato invece del multi-vettore. Misura la regressione del retrieval.

3. Costruisci una modalità "counting strict": il sintetizzatore estrae ogni istanza contata con un timestamp e l'utente clicca per verificare. Misura se la verifica dell'utente riduce l'allucinazione.

4. Fai il benchmark del costo di ingestione: ore di video per dollaro su tre scelte di VLM. Scegli il punto ottimale.

5. Aggiungi una trascrizione con diarizzazione dei parlanti: esegui la diarizzazione con pyannote sull'audio e calcola gli embedding delle trascrizioni per parlante. Dimostra query del tipo "cosa ha detto Alice su X?".

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Scene segmentation | "Shot detection" | Tagliare il video in scene ai confini delle inquadrature |
| Multi-vector index | "Caption + frame + trascrizione" | Collection Qdrant con vettori con nome per ogni rappresentazione |
| Temporal grounding | "Quando è successo esattamente" | Raffinare la finestra (start, end) per la risposta a una query |
| Frame embedding | "Rappresentazione visiva" | Un embedding vettoriale di un keyframe; usato per la similarità visiva tra scene |
| RRF fusion | "Reciprocal rank fusion" | Strategia di fusione su più liste ordinate; un classico trucco del retrieval ibrido |
| Counting hallucination | "Errore di conteggio" | Modalità di fallimento nota dei VLM sulle domande "quanti X" |
| ActivityNet-QA | "Benchmark di video QA" | Benchmark di accuratezza del QA su video lunghi |

## Letture consigliate

- [AI2 Molmo 2](https://allenai.org/blog/molmo2) — checkpoint VLM aperti
- [TimeLens (CVPR 2026)](https://github.com/TencentARC/TimeLens) — temporal grounding su larga scala
- [Gemini Video long-context](https://deepmind.google/technologies/gemini) — il riferimento hosted
- [VideoDB](https://videodb.io) — riferimento per l'API CRUD-for-video
- [Twelve Labs Marengo + Pegasus](https://www.twelvelabs.io) — riferimento commerciale
- [TransNetV2](https://github.com/soCzech/TransNetV2) — modello di segmentazione in scene
- [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) — alternativa open classica
- [ActivityNet-QA](https://arxiv.org/abs/1906.02467) — benchmark di eval di riferimento
