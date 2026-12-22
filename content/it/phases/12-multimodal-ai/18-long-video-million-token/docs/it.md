# Comprensione di video lunghi con contesto da un milione di token

> Un video 4K di 1 ora a 24 FPS, diviso in patch ed elaborato in embedding, produce nell'ordine di 60 milioni di token. La trascrizione di un episodio di podcast di 2 ore vale 30,000 token. Un intero film su Blu-ray, anche compresso con un pooling aggressivo, vale centinaia di migliaia di token. Gemini 1.5 di Google (marzo 2024) ha aperto questa era con un contesto da 10 milioni di token, con un recupero needle-in-a-haystack affidabile su video di un'ora. LWM (Liu et al., febbraio 2024) ha mostrato la strada di scaling della ring attention. LongVILA e Video-XL hanno spinto oltre l'ingestione. VideoAgent ha sostituito il contesto grezzo con il recupero agentico. Ogni approccio è un compromesso diverso tra calcolo, recall e complessità ingegneristica. Questa lezione li legge fianco a fianco.

**Type:** Build
**Languages:** Python (stdlib, needle-in-haystack simulator + agentic-retrieval router), TypeScript
**Prerequisites:** Phase 12 · 17 (video temporal tokens)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Calcolare il numero totale di token visivi per video lunghi a FPS e pooling variabili.
- Spiegare i quattro percorsi di scaling: contesto a forza bruta (Gemini 1.5), ring attention (LWM), compressione dei token (LongVILA / Video-XL), recupero agentico (VideoAgent).
- Confrontare i VLM video a contesto grezzo con quelli a recupero agentico (VideoAgent) in termini di accuratezza e latenza.
- Progettare un test needle-in-a-haystack per un video di 30 minuti e misurare il recall a un minuto specifico.

## Il problema

Un singolo fotogramma con patch di dimensione Qwen2.5-VL a risoluzione nativa 384 vale ~729 token. Con pooling 3x3 sono 81 token per fotogramma. Una clip di 30 minuti a 1 FPS = 1800 fotogrammi = 145,800 token. Fattibile per i VLM aperti del 2025, ma al limite. A 2 FPS, 291,600 token: entrano solo i contesti più grandi.

Un film di 2 ore a 1 FPS vale 583k token. Oltre la portata della maggior parte dei modelli aperti del 2026; richiede Gemini 2.5 Pro o un pooling più aggressivo.

Sono emersi quattro percorsi di scaling.

## Il concetto

### Percorso 1: contesto a forza bruta (Gemini 1.5, Claude Opus)

Butta hardware sul problema. Porta il contesto a milioni di token ed elabora tutto in un solo forward pass.

Gemini 1.5 Pro è uscito con 1M di token; Gemini 1.5 Ultra fino a 10M; Gemini 2.5 Pro nel 2026 gestisce ore di video in modo affidabile. Il paper (arXiv:2403.05530) documenta un recall needle-in-a-haystack del 99.7% fino a ~9.5M di token.

Ingegneria: un'implementazione di attenzione personalizzata con gerarchia di memoria (locale + globale + sparsa) più routing di esperti MoE per l'efficienza sul contesto lungo. Non pubblicata nei dettagli completi. Non open-source.

### Percorso 2: ring attention (LWM, LongVILA)

La ring attention distribuisce le sequenze lunghe tra dispositivi disposti in un "anello", in cui ogni dispositivo tiene un chunk. L'attenzione sull'intera sequenza avviene facendo inviare a ogni dispositivo il proprio chunk al successivo secondo uno schema ad anello, calcolando l'attenzione parziale e aggregando.

LWM (Liu et al., 2024) ha addestrato così un modello con contesto da 1M di token. La memoria per dispositivo scala con il chunk che ogni dispositivo tiene, quindi aggiungere dispositivi estende il contesto in modo più o meno lineare. Il calcolo totale dell'attenzione resta quadratico nel contesto; l'anello divide quel lavoro tra i dispositivi e sovrappone il passaggio di key/value al calcolo.

LongVILA (arXiv:2408.10188) ha adattato lo schema ai VLM. Video da 1400 fotogrammi a 192 token per fotogramma = contesto da 268k, addestrato con ring attention su un parallelismo a 8 vie.

### Percorso 3: compressione dei token (Video-XL, LongVA)

Più economico del contesto a forza bruta: comprimere in modo aggressivo prima che l'LLM veda la sequenza.

Video-XL (arXiv:2409.14485) usa un token di riassunto visivo: ogni clip di N fotogrammi produce un singolo token di "riassunto" che attende agli N. In inferenza l'LLM vede un token di riassunto per clip, riducendo drasticamente il contesto.

LongVA estende il contesto dell'LLM da 200k a 2M con una tecnica di "long context transfer". Si addestra su testo a contesto lungo e si trasferisce al video a contesto lungo tramite una rappresentazione condivisa.

La compressione dei token baratta il recall su timestamp specifici con la scalabilità. Il modello sa in generale cosa è successo ma a volte perde fotogrammi esatti.

### Percorso 4: recupero agentico (VideoAgent)

Non dare l'intero video all'LLM. Tratta invece il video come un database e usa un LLM per interrogarlo.

VideoAgent (arXiv:2403.10517):

1. L'LLM legge la domanda.
2. L'LLM chiede a uno strumento di retrieval le clip rilevanti ("mostrami i segmenti con un gatto").
3. Lo strumento restituisce i timestamp delle clip corrispondenti.
4. L'LLM legge quelle clip tramite un VLM.
5. L'LLM compone la risposta o fa query di approfondimento.

È il pattern LLM-come-agent applicato al video lungo. Inferenza più economica (si codificano solo le clip rilevanti), ingegneria più difficile (la qualità del retrieval diventa il collo di bottiglia).

### Benchmark needle-in-a-haystack

Il test standard sul contesto lungo: inserire un marcatore visivo o testuale unico in un punto casuale del video, poi porre una query che richiede di richiamarlo.

Metrica: Recall@k al variare della lunghezza del video e della posizione del marcatore.

Gemini 2.5 Pro ottiene un recall >99% fino a video di 90 minuti. I modelli aperti da 72B (Qwen2.5-VL-72B, InternVL3-78B) ottengono ~85-90% a 30 minuti e peggiorano oltre i 60.

VideoAgent può eguagliare o battere i modelli a contesto grezzo oltre le 2 ore perché il retrieval trova l'ago se lo strumento è buono.

### Quale percorso scegliere

Per una clip di 15 minuti con accuratezza di frontiera: di solito funziona un 72B aperto con contesto nativo. Scegli Qwen2.5-VL-72B.

Per contenuti da 30 minuti a 1 ora: LongVILA o Video-XL tra gli aperti; Gemini 2.5 Pro tra i chiusi. La soglia di qualità conta: la frontiera è chiusa.

Per contenuti di oltre 2 ore: VideoAgent o pattern di retrieval simili. In alternativa, riassumi in chunk più piccoli e fornisci riassunti gerarchici.

### Pattern di produzione 2026

In pratica, le pipeline di produzione per video lunghi sono ibride:

1. Esegui campionamento a FPS dinamico + pooling aggressivo sull'intero video (ottieni una rappresentazione globale da 100k token).
2. Passala a un VLM da 72B per un riassunto globale.
3. Se l'utente fa domande di dettaglio, esegui il retrieval agentico usando il riassunto come indice.

Questo combina il contesto a forza bruta per la comprensione globale e il retrieval per il dettaglio locale.

```figure
mm-video-token-budget
```

## Usalo

`code/main.py`:

- Calcola i budget di token per video da 1 minuto a 3 ore a FPS + pooling variabili.
- Simula una run needle-in-a-haystack: inietta un marcatore a un timestamp casuale, pone una domanda, calcola il recall.
- Include un simulatore di router di retrieval agentico che sceglie clip specifiche da dare a un VLM a valle.

Esegui la tabella dei budget e senti il divario di scala.

## Mettilo in produzione

Questa lezione produce `outputs/skill-long-video-strategy-planner.md`. Data la durata di un video e la complessità della query, sceglie tra contesto a forza bruta, compressione e recupero agentico, e calcola le aspettative di latenza + qualità.

## Esercizi

1. Una lezione di 45 minuti a 1 FPS, 81 token per fotogramma. Quanti token in totale? In quali contesti dei modelli entra?

2. Progetta un test needle-in-a-haystack: a quale minuto inietti il marcatore e qual è l'esatto formato della query?

3. Confronta Qwen2.5-VL-72B a contesto grezzo (contesto da 80k) con VideoAgent (Claude 3.5 + retrieval) su un video di 1 ora. Quale vince sul recall? Quale vince sulla latenza?

4. La memoria per dispositivo della ring attention scala con la lunghezza della sequenza divisa per il numero di dispositivi, mentre il calcolo totale dell'attenzione resta quadratico. Spiega perché e cosa si rompe se elimini la fase di rotazione dell'anello.

5. Leggi la Sezione 5 di Gemini 1.5 sul needle-in-a-haystack. Cosa ha trovato il paper sul recall al confine tra 1M e 10M di token?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Contesto a forza bruta | "Solo più token" | Portare il contesto dell'LLM a milioni di token; elaborare tutto in un solo passaggio |
| Ring attention | "Parallelo stile LWM" | Schema di attenzione distribuita in cui ogni dispositivo tiene un chunk e lo ruota |
| Compressione dei token | "Token di riassunto" | Ridurre i token per clip con un compressore appreso prima dell'LLM |
| Needle-in-haystack | "Test NIH" | Inserire un marcatore unico in un punto casuale e chiedere al modello di richiamarlo al momento del test |
| Recupero agentico | "LLM come pianificatore di query" | L'LLM chiede a uno strumento di retrieval le clip rilevanti, le legge tramite un VLM e compone la risposta |
| VideoAgent | "Pattern di retrieval per il video" | Design canonico di recupero agentico: domanda -> strumento -> clip -> risposta |

## Letture consigliate

- [Gemini Team — Gemini 1.5 (arXiv:2403.05530)](https://arxiv.org/abs/2403.05530)
- [Liu et al. — LWM / RingAttention (arXiv:2402.08268)](https://arxiv.org/abs/2402.08268)
- [Xue et al. — LongVILA (arXiv:2408.10188)](https://arxiv.org/abs/2408.10188)
- [Shu et al. — Video-XL (arXiv:2409.14485)](https://arxiv.org/abs/2409.14485)
- [Wang et al. — VideoAgent (arXiv:2403.10517)](https://arxiv.org/abs/2403.10517)
