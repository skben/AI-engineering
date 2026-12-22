# L'ecosistema della ricerca sull'allineamento — MATS, Redwood, Apollo, METR

> Cinque organizzazioni definiscono nel 2026 il livello della ricerca sull'allineamento esterno ai laboratori. MATS (ML Alignment & Theory Scholars): oltre 527 ricercatori dalla fine del 2021, oltre 180 paper, oltre 10K citazioni, h-index 47; la coorte dell'estate 2024 si è costituita come 501(c)(3) con circa 90 scholar e 40 mentori; l'80% degli ex partecipanti precedenti al 2025 lavora su safety/security, con oltre 200 persone in Anthropic, DeepMind, OpenAI, UK AISI, RAND, Redwood, METR, Apollo. Redwood Research: laboratorio di allineamento applicato fondato da Buck Shlegeris; ha introdotto l'AI Control (Lezione 10); collabora con UK AISI sui safety case di controllo. Apollo Research: valutazioni di scheming pre-deployment per i laboratori di frontiera; autrice di In-Context Scheming (Lezione 8) e di Towards Safety Cases for AI Scheming. METR (Model Evaluation and Threat Research): valutazioni delle capacità basate su task, studi sull'orizzonte temporale dei task autonomi; "Common Elements of Frontier AI Safety Policies" confronta i framework dei laboratori. Eleos AI Research: valutazioni pre-deployment sul benessere dei modelli (Lezione 19); ha condotto la valutazione del benessere di Claude Opus 4.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 18 · 01-27 (prior Phase 18 lessons)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Identificare le cinque organizzazioni dell'ecosistema di ricerca sull'allineamento esterno ai laboratori e il loro output principale.
- Descrivere la scala di MATS (scholar, paper, h-index) e il suo ruolo di pipeline di talenti.
- Descrivere l'agenda AI Control di Redwood e la sua collaborazione con UK AISI.
- Descrivere la metodologia di valutazione basata su task di METR.

## Il problema

I laboratori di frontiera (Lezione 18) producono valutazioni di sicurezza al proprio interno e ne pubblicano alcune. L'ecosistema esterno ai laboratori è il luogo in cui le valutazioni vengono validate, in cui si scoprono per la prima volta nuove modalità di fallimento e in cui si formano i talenti. Capire l'ecosistema aiuta a interpretare quali risultati di ricerca sono considerati affidabili, e da chi.

## Il concetto

### MATS (ML Alignment & Theory Scholars)

Nato alla fine del 2021. Programma di mentorship alla ricerca: gli scholar trascorrono 10-12 settimane con un ricercatore senior su uno specifico problema di allineamento.

Scala (2026):
- Oltre 527 ricercatori dall'inizio.
- Oltre 180 paper pubblicati.
- Oltre 10K citazioni.
- h-index 47.
- Estate 2024: 90 scholar + 40 mentori; costituito come 501(c)(3).

Esiti di carriera: circa l'80% degli ex partecipanti precedenti al 2025 lavora su safety/security. Oltre 200 sono in Anthropic, DeepMind, OpenAI, UK AISI, RAND, Redwood, METR, Apollo.

### Redwood Research

Laboratorio di allineamento applicato. Fondato da Buck Shlegeris. Ha introdotto l'agenda AI Control (Lezione 10). Collabora con UK AISI sui safety case di controllo. Fa da consulente a DeepMind e Anthropic sulla progettazione delle valutazioni.

Paper canonici: Greenblatt, Shlegeris et al., "AI Control" (arXiv:2312.06942, ICML 2024); Alignment Faking (Greenblatt, Denison, Wright et al., arXiv:2412.14093, insieme ad Anthropic).

Stile: modelli di minaccia specifici, avversari nel caso peggiore, protocolli concreti che si possono sottoporre a stress test.

### Apollo Research

Valutazioni di scheming pre-deployment per i laboratori di frontiera. Autrice di In-Context Scheming (Lezione 8, arXiv:2412.04984). Partner nella collaborazione del 2025 con OpenAI sull'addestramento anti-scheming. Produce Towards Safety Cases for AI Scheming (2024).

Stile: valutazioni in contesti agentici in cui può emergere l'inganno; scomposizione in tre pilastri (misalignment, orientamento agli obiettivi, consapevolezza situazionale).

### METR (Model Evaluation and Threat Research)

Valutazioni delle capacità basate su task. Studi sull'orizzonte temporale di completamento di task autonomi. "Common Elements of Frontier AI Safety Policies" (metr.org/common-elements, 2025) confronta i framework dei laboratori.

Coautore con Apollo dell'abbozzo di safety case sullo scheming dell'AI.

Stile: valutazioni su task a lungo orizzonte, misurazione empirica delle capacità, sintesi dei framework.

### Eleos AI Research

Valutazioni pre-deployment sul benessere dei modelli. Ha condotto la valutazione del benessere di Claude Opus 4 documentata nella sezione 5.3 della system card. Fornisce il controllo metodologico esterno per le affermazioni sul benessere della Lezione 19.

### Il flusso

MATS forma i ricercatori. I diplomati vanno in Anthropic, DeepMind, OpenAI (team di sicurezza dei laboratori) oppure in Redwood, Apollo, METR, Eleos (valutazione esterna). I valutatori esterni collaborano con i laboratori e con UK AISI / CAISSI (già CAISI). Le pubblicazioni alimentano di nuovo l'ecosistema, fino a MATS per la coorte successiva.

### Perché questo livello è importante

Le valutazioni da una sola fonte non sono affidabili: i laboratori che valutano i propri modelli hanno un conflitto di interessi strutturale. I valutatori esterni possono sollevare e validare modalità di fallimento che il laboratorio potrebbe sottostimare. Il paper Sleeper Agents del 2024 (Lezione 7) era di Anthropic + Redwood; Alignment Faking era di Anthropic + Redwood; In-Context Scheming era di Apollo; Anti-Scheming era di Apollo + OpenAI. La struttura multi-organizzazione è il controllo di qualità.

### Dove si colloca nella Phase 18

Le Lezioni 7-11 fanno riferimento al lavoro di Redwood e Apollo; la Lezione 18 al confronto tra framework di METR; la Lezione 19 a Eleos. La Lezione 28 è la mappa organizzativa esplicita dell'ecosistema su cui si regge il resto della Phase.

```figure
sae-features
```

## Usalo

Nessun codice. Leggi "Common Elements of Frontier AI Safety Policies" di METR come esempio di come la sintesi esterna aggiunga valore al lavoro di policy interno ai laboratori.

## Mettilo in produzione

Questa lezione produce `outputs/skill-ecosystem-map.md`. Data un'affermazione o una valutazione sull'allineamento, individua l'organizzazione, la sede di pubblicazione e lo stile metodologico, e fa un controllo incrociato con le organizzazioni controparte note.

## Esercizi

1. Scegli un paper dalle Lezioni 7-15 e individua le organizzazioni coinvolte. Confronta gli autori con gli ex partecipanti MATS e con le attuali affiliazioni nell'ecosistema.

2. Leggi "Common Elements of Frontier AI Safety Policies" di METR. Individua le tre convergenze tra laboratori che mettono in evidenza e le due divergenze maggiori.

3. Gli esiti di carriera di MATS sono per circa l'80% in safety/security. Discuti se questa pressione selettiva sia adattiva (forma il settore) o distorsiva (esclude le posizioni eterodosse).

4. Redwood e Apollo si occupano entrambi di controllo/scheming, ma con stili diversi. Scegli una modalità di fallimento e descrivi come la indagherebbe ciascuno.

5. Eleos AI è l'unica organizzazione dedicata esclusivamente al benessere dei modelli. Progetta una seconda organizzazione ipotetica, focalizzata su un'altra questione affine al benessere (libertà cognitiva, incarnazione robotica, ecc.) e descrivine la metodologia.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| MATS | "il programma di mentorship" | ML Alignment & Theory Scholars; oltre 527 ricercatori dal 2021 |
| Redwood Research | "il laboratorio del controllo" | Allineamento applicato; autori di AI Control; partner di UK AISI |
| Apollo Research | "le eval sullo scheming" | Valutazioni di scheming pre-deployment per i laboratori di frontiera |
| METR | "le eval sull'orizzonte dei task" | Valutazioni delle capacità basate su task; sintesi dei framework |
| Eleos AI | "il laboratorio sul benessere" | Valutazioni pre-deployment sul benessere dei modelli |
| Pipeline di talenti | "MATS -> laboratori" | I diplomati MATS confluiscono in Anthropic, DM, OpenAI, Redwood, Apollo, METR |
| Valutazione esterna | "controllo non di laboratorio" | Valutazione non svolta dal produttore del modello; aggiunge credibilità |

## Letture consigliate

- [MATS (ML Alignment & Theory Scholars)](https://www.matsprogram.org/) — il programma di mentorship
- [Redwood Research](https://www.redwoodresearch.org/) — paper su AI Control
- [Apollo Research](https://www.apolloresearch.ai/) — valutazioni di scheming
- [METR — Common Elements of Frontier AI Safety Policies](https://metr.org/blog/2025-03-26-common-elements-of-frontier-ai-safety-policies/) — confronto tra framework
- [Eleos AI Research](https://www.eleosai.org/research) — metodologia sul benessere dei modelli
