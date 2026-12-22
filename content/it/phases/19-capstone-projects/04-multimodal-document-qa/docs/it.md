# Capstone 04 — QA multimodale sui documenti (PDF vision-first, tabelle, grafici)

> La frontiera del document QA nel 2026 si è spostata dall'OCR seguito da testo verso la late interaction vision-first. ColPali, ColQwen2.5 e ColQwen3-omni trattano ogni pagina PDF come un'immagine, la trasformano in embedding multi-vettore con late interaction e lasciano che la query faccia attenzione direttamente alle patch. Su 10-K finanziari, articoli scientifici e appunti scritti a mano, questo approccio batte di molto l'OCR-first. Costruisci la pipeline end to end su 10k pagine e pubblica il confronto affiancato con OCR-then-text.

**Type:** Capstone
**Languages:** Python (pipeline), TypeScript (viewer UI, retrieval scaffold)
**Prerequisites:** Phase 4 (computer vision), Phase 5 (NLP), Phase 7 (transformers), Phase 11 (LLM engineering), Phase 12 (multimodal), Phase 17 (infrastructure)
**Phases exercised:** P4 · P5 · P7 · P11 · P12 · P17
**Time:** 30 hours

## Problema

Le aziende hanno PDF che le pipeline OCR rovinano: 10-K scansionati con tabelle ruotate, articoli scientifici pieni di equazioni, grafici che hanno senso solo come immagini, annotazioni scritte a mano. Trattarli come testo-first significa perdere metà del segnale. La risposta del 2026 è il retrieval multi-vettore con late interaction sulle immagini grezze delle pagine. L'ha introdotto ColPali (Illuin Tech); ColQwen2.5-v0.2 e ColQwen3-omni hanno spinto l'accuratezza. Su ViDoRe v3 il retrieval vision-first supera OCR-then-text con margini significativi, e il divario cresce su grafici, tabelle e scrittura a mano.

Il compromesso è tra spazio di archiviazione e latenza. Un embedding ColQwen è di circa 2048 vettori di patch per pagina, non un singolo vettore da 1024 dimensioni. Lo storage grezzo esplode. DocPruner (2026) permette di tagliare il 50% senza perdita di accuratezza misurabile. Indicizzerai 10k pagine, misurerai nDCG@5 su ViDoRe v3, servirai risposte in meno di 2s e confronterai direttamente con una baseline OCR-then-text.

## Concetto

Late interaction significa che ogni token della query viene confrontato con ogni token di patch, e si somma il punteggio massimo per ciascun token della query. Ottieni un matching fine senza bisogno di un unico vettore aggregato. Un indice multi-vettore (Vespa, Qdrant multi-vector o AstraDB) conserva gli embedding per patch ed esegue MaxSim al momento del retrieval.

Chi risponde è un modello visione-linguaggio che riceve la query più le top-k pagine recuperate come immagini e scrive una risposta con regioni di evidenza (bounding box o riferimenti di pagina). Qwen3-VL-30B, Gemini 2.5 Pro e InternVL3 sono le scelte di frontiera del 2026. Per equazioni e notazione scientifica si inserisce un fallback OCR (Nougat, dots.ocr) come canale di testo opzionale.

La valutazione è una matrice a due dimensioni. Un asse: tipo di contenuto (paragrafi di testo semplice, tabelle dense, grafici a barre/linee, appunti scritti a mano, equazioni). L'altro asse: approccio di retrieval (late interaction vision-first vs OCR-then-text vs ibrido). Ogni cella ottiene nDCG@5 e accuratezza della risposta. Il report è il deliverable.

## Architettura

```
PDFs -> page renderer (PyMuPDF, 180 DPI)
           |
           v
  ColQwen2.5-v0.2 embed (multi-vector per page, ~2048 patches)
           |
           +------> DocPruner 50% compression
           |
           v
   multi-vector index (Vespa or Qdrant multi-vector)
           |
query ----+----> retrieve top-k pages (MaxSim)
           |
           v
  VLM answerer: Qwen3-VL-30B | Gemini 2.5 Pro | InternVL3
    inputs: query + top-k page images + optional OCR text
           |
           v
  answer with cited page numbers + evidence regions
           |
           v
  Streamlit / Next.js viewer: highlighted boxes on source page
```

## Stack

- Rendering delle pagine: PyMuPDF (fitz) a 180 DPI, normalizzate in verticale
- Modello di late interaction: ColQwen2.5-v0.2 o ColQwen3-omni (team vidore su Hugging Face)
- Indice: Vespa con campo multi-vector, oppure Qdrant multi-vector, oppure AstraDB con MaxSim
- Pruning: policy DocPruner 2026 (mantiene le patch ad alta varianza, compressione del 50% con perdita di accuratezza < 0.5%)
- Fallback OCR (equazioni / tabelle dense): dots.ocr o Nougat
- VLM che risponde: Qwen3-VL-30B self-hosted o Gemini 2.5 Pro hosted; InternVL3 come fallback
- Valutazione: benchmark ViDoRe v3, M3DocVQA per il ragionamento multi-pagina
- UI del viewer: Next.js 15 con overlay canvas per le regioni di evidenza

```figure
ce-late-interaction
```

## Costruiscilo

1. **Ingest.** Scorri un corpus di 10k pagine PDF tra 10-K, articoli scientifici e documenti scansionati. Renderizza ogni pagina in un PNG 1536x2048. Salva `{doc_id, page_num, image_path}`.

2. **Embed.** Esegui ColQwen2.5-v0.2 su ogni immagine di pagina. La forma dell'output è circa 2048 embedding di patch di dimensione 128. Applica DocPruner per tenere la metà con più segnale. Scrivi nel campo multi-vector di Vespa o in Qdrant multi-vector.

3. **Query.** Per ogni query in arrivo, calcola l'embedding con la torre della query (embedding a livello di token). Esegui MaxSim sull'indice: per ogni token della query prendi il massimo del prodotto scalare sugli embedding delle patch della pagina, poi somma. Restituisci le top-k pagine.

4. **Sintesi.** Chiama Qwen3-VL-30B con la query e le immagini delle top-5 pagine. Prompt: "Answer using only the supplied pages. Cite each claim by (doc_id, page) and name the region (figure, table, paragraph)."

5. **Regioni di evidenza.** Post-elabora la risposta per estrarre le regioni citate. Se il VLM emette bounding box (Qwen3-VL lo fa), renderizzale come overlay nel viewer.

6. **Fallback OCR.** Per le pagine identificate come dense di equazioni (euristica sulla varianza dell'immagine), esegui Nougat o dots.ocr e passa il testo OCR come canale aggiuntivo accanto all'immagine.

7. **Eval.** Esegui ViDoRe v3 (retrieval nDCG@5) e M3DocVQA (accuratezza del QA multi-pagina). Esegui anche la pipeline OCR-then-text sullo stesso corpus con lo stesso sintetizzatore. Produci una matrice tipo di contenuto × approccio.

8. **UI.** Prima un prototipo Streamlit; poi il viewer di produzione Next.js 15 con overlay delle regioni di evidenza pagina per pagina.

## Usalo

```
$ doc-qa ask "what was the 2024 operating margin change for segment EMEA?"
[retrieve]   top-5 pages in 320ms (ColQwen2.5, MaxSim, Vespa)
[synth]      qwen3-vl-30b, 1.4s, cited (form-10k-2024, p. 88) + (..., p. 92)
answer:
  EMEA operating margin moved from 18.2% to 16.8%, a 140bp decline.
  cited: 10-K-2024.pdf p.88 (Table 4, Segment Operating Margin)
         10-K-2024.pdf p.92 (MD&A, Operating Performance)
[viewer]     open with highlighted bounding boxes overlaid on p.88 Table 4
```

## Mettilo in produzione

`outputs/skill-doc-qa.md` descrive il deliverable: un sistema di QA multimodale vision-first sui documenti, calibrato su un corpus specifico e valutato contro una baseline OCR-then-text su ViDoRe v3.

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | Accuratezza ViDoRe v3 / M3DocVQA | Numeri di benchmark vs baseline OCR-text e leaderboard pubblicata |
| 20 | Grounding delle regioni di evidenza | Frazione di regioni citate che contengono davvero lo span della risposta |
| 20 | Ingegneria di storage e latenza | Rapporto di compressione DocPruner, p95 dell'indice, p95 della risposta |
| 20 | Ragionamento multi-pagina | Accuratezza su un set multi-pagina di 100 domande etichettate a mano |
| 15 | UX di ispezione delle fonti | Chiarezza del viewer, fedeltà degli overlay, strumenti di confronto affiancato |
| **100** | | |

## Esercizi

1. Misura ColQwen2.5-v0.2 contro ColQwen3-omni sullo stesso corpus. Quali pagine uno azzecca e l'altro sbaglia? Aggiungi all'indice un tag di "classe di contenuto" per instradare in base al tipo.

2. Pota gli embedding in modo aggressivo (75%, 90%). Trova il punto critico della compressione: il punto in cui nDCG@5 su ViDoRe scende sotto la baseline OCR.

3. Costruisci un ibrido: esegui in parallelo OCR-then-text e ColQwen, fondi con RRF, riordina con un cross-encoder. L'ibrido batte ciascuno dei due da solo? Dove aiuta di più?

4. Sostituisci Qwen3-VL-30B con un VLM più piccolo (Qwen2.5-VL-7B). Misura la curva accuratezza per dollaro.

5. Aggiungi il supporto per gli appunti scritti a mano. Renderizza il corpus di scrittura a mano, calcola gli embedding con ColQwen, misura il retrieval. Confronta con una pipeline OCR per la scrittura a mano.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Late interaction | "Retrieval stile ColPali" | I token della query vengono confrontati in modo indipendente con le patch della pagina; MaxSim aggrega |
| Multi-vector | "Embedding per patch" | Ogni documento ha molti vettori, non un unico vettore aggregato |
| MaxSim | "Scoring a late interaction" | Per ogni token della query, prendi la similarità massima sui vettori del documento; somma |
| DocPruner | "Compressione delle patch" | Pruning del 2026 che mantiene il 50% delle patch con perdita di accuratezza trascurabile |
| ViDoRe v3 | "Benchmark di document retrieval" | Lo standard 2026 per misurare il retrieval di documenti visivi |
| Evidence region | "Bounding box citata" | Una bbox sulla pagina sorgente che localizza lo span della risposta |
| OCR fallback | "Canale delle equazioni" | Pipeline di testo usata insieme alla visione per pagine ricche di equazioni o tabelle |

## Letture consigliate

- [ColPali (Illuin Tech) repository](https://github.com/illuin-tech/colpali) — retrieval di documenti a late interaction di riferimento
- [ColPali paper (arXiv:2407.01449)](https://arxiv.org/abs/2407.01449) — il paper fondativo del metodo
- [ColQwen family on Hugging Face](https://huggingface.co/vidore) — checkpoint pronti per la produzione
- [M3DocRAG (Adobe)](https://arxiv.org/abs/2411.04952) — baseline di RAG multimodale multi-pagina
- [Vespa multi-vector tutorial](https://docs.vespa.ai/en/colpali.html) — stack di serving di riferimento
- [Qdrant multi-vector support](https://qdrant.tech/documentation/concepts/vectors/#multivectors) — indice alternativo
- [AstraDB multi-vector](https://docs.datastax.com/en/astra-db-serverless/databases/vector-search.html) — indice gestito alternativo
- [Nougat OCR](https://github.com/facebookresearch/nougat) — fallback OCR capace di gestire equazioni
