# Responsible Scaling Policy v3.0 di Anthropic

> La RSP v3.0 è entrata in vigore il 24 febbraio 2026, sostituendo la policy del 2023. Mitigazione a due livelli: ciò che Anthropic farà unilateralmente rispetto a ciò che è presentato come raccomandazione per l'intero settore (compresi gli standard di sicurezza RAND SL-4). Aggiunge Frontier Safety Roadmap e Risk Report come documenti permanenti anziché consegne una tantum. Elimina l'impegno di pausa del 2023. Introduce la soglia AI R&D-4: una volta superata, Anthropic deve pubblicare un caso affermativo che individui i rischi di disallineamento e le mitigazioni. Claude Opus 4.6 non la supera. Anthropic dichiara nell'annuncio della v3.0 che "escluderlo con sicurezza sta diventando difficile". SaferAI aveva valutato la RSP del 2023 con 2.2; ha declassato la v3.0 a 1.9, collocando Anthropic nella categoria RSP "debole" insieme a OpenAI e DeepMind. Soglie qualitative hanno sostituito gli impegni quantitativi del 2023; la rimozione della clausola di pausa è la regressione più netta.

**Type:** Learn
**Languages:** Python (stdlib, RSP threshold decision engine), TypeScript
**Prerequisites:** Phase 15 · 06 (AAR), Phase 15 · 07 (RSI)
**Time:** ~45 minutes

## Il problema

I laboratori di frontiera pubblicano policy di scaling che sono in parte documenti tecnici, in parte documenti di governance e in parte segnali ai regolatori. La RSP v3.0 è il documento Anthropic attuale. Leggerla da vicino conta non perché il rispetto della policy sia vincolante (non lo è), ma perché l'inquadramento determina come un laboratorio concepisce il rischio catastrofico e come comunica al pubblico i compromessi.

Il diff v3.0 contro v2.0 è l'unità utile. Che cosa è stato aggiunto: Frontier Safety Roadmap, Risk Report, la soglia AI R&D-4. Che cosa è stato rimosso: l'impegno di pausa del 2023. Che cosa è stato riformulato: un piano di mitigazione a due livelli, diviso tra azioni unilaterali di Anthropic e raccomandazioni per il settore. Una revisione esterna, quella di SaferAI, ha abbassato il punteggio da 2.2 (v2) a 1.9 (v3.0). È così che una policy di scaling può diventare meno rigorosa pur sembrando più rifinita.

## Il concetto

### Il piano di mitigazione a due livelli

- **Azioni unilaterali di Anthropic**: ciò che Anthropic farà a prescindere da ciò che fanno gli altri laboratori. Interruzione dell'addestramento oltre una soglia, specifiche misure di sicurezza, specifici gate di deployment.
- **Raccomandazioni per l'intero settore**: ciò che Anthropic ritiene che il settore dovrebbe fare collettivamente. Include gli standard di sicurezza RAND SL-4. Non sono impegni da parte di Anthropic; sono advocacy di policy.

La struttura a due livelli non era nella v2. Significa che chi legge deve guardare in quale colonna si trova ogni impegno. Una misura di sicurezza nella colonna "raccomandazione per l'intero settore" non è una promessa di Anthropic; è una speranza di Anthropic.

### La soglia AI R&D-4

È il livello di capacità che la RSP v3.0 indica come prossima soglia importante. In concreto: un modello in grado di automatizzare una frazione sostanziale della ricerca sull'IA a un costo competitivo. Quando Anthropic ritiene che un modello la superi, deve pubblicare un caso affermativo che individui i rischi di disallineamento e le mitigazioni prima di proseguire con lo scaling.

Secondo l'annuncio della v3.0, Claude Opus 4.6 non la supera. Il documento aggiunge: "escluderlo con sicurezza sta diventando difficile". Questa formulazione conta: ammette che la soglia è abbastanza vicina da essere una preoccupazione concreta, non un limite speculativo.

La Lezione 6 (Automated Alignment Research) e la Lezione 7 (Recursive Self-Improvement) alimentano direttamente questa soglia. Il fatto che i ricercatori di allineamento automatizzati superino soglie di qualità della ricerca è un indizio che la soglia AI R&D-4 si avvicina.

### Frontier Safety Roadmap e Risk Report

La v3.0 eleva due tipi di artefatto a documenti permanenti:

- **Frontier Safety Roadmap**: documento prospettico che descrive il lavoro di sicurezza pianificato, le aspettative sulle capacità e la ricerca sulle mitigazioni.
- **Risk Report**: documento retrospettivo su specifici modelli dopo il rilascio, che descrive la capacità osservata e il rischio residuo.

Entrambi sono pubblici. Entrambi vengono aggiornati con una cadenza dichiarata. L'utilità è che il lettore può confrontare ciò che Anthropic ha detto che avrebbe fatto in una Roadmap con ciò che riporta in un Risk Report.

### La rimozione della clausola di pausa

La RSP del 2023 includeva un impegno esplicito di pausa: se un modello superava specifiche soglie di capacità, l'addestramento si sarebbe fermato finché non fossero state messe in atto le mitigazioni. La v3.0 sostituisce la pausa esplicita con una formulazione più morbida (pubblica un caso affermativo, procedi se le mitigazioni sono adeguate). SaferAI e altri analisti l'hanno indicata esplicitamente come la regressione più forte del nuovo documento.

L'argomento di policy a favore della modifica: le soglie quantitative del 2023 si sono rivelate irraggiungibili con i benchmark di capacità dell'era 2026 perché i benchmark stessi sono stati riscalati. Il controargomento: una clausola di pausa in una policy di scaling è un dispositivo di impegno; rimuoverla toglie credibilità alla policy.

### Il declassamento di SaferAI

SaferAI è un'organizzazione indipendente che valuta i documenti in stile RSP. La sua valutazione pubblica: la RSP Anthropic del 2023 ha ottenuto 2.2 (su una scala in cui 4.0 è la migliore RSP attuale e 1.0 è nominale). La v3.0 ha ottenuto 1.9. Questo ha spostato Anthropic da "moderata" a "debole", insieme a OpenAI e DeepMind nella categoria debole.

I fattori del declassamento secondo SaferAI:
- Soglie qualitative hanno sostituito quelle quantitative.
- Impegno di pausa rimosso.
- Le mitigazioni della soglia AI R&D-4 sono descritte come "caso affermativo" anziché come misure specifiche.
- I meccanismi di revisione dipendono dal Safety Advisory Group di Anthropic, con una supervisione indipendente limitata.

### Che cosa questa lezione non è

Questa non è una lezione di conformità. La RSP v3.0 non è un regolamento; nulla obbliga Anthropic a rispettarla. La lezione sta nel leggere il documento con la precisione e lo scetticismo che merita. Le policy di scaling sono il principale segnale pubblico che i laboratori di frontiera emettono sulla loro postura verso il rischio catastrofico. Leggerle bene è un'abilità pratica per chiunque lavori dipendendo dalle capacità di frontiera.

```figure
a5-rsp-ladder
```

## Usalo

`code/main.py` implementa un piccolo motore decisionale che rispecchia la forma della valutazione delle soglie della RSP: dato un modello candidato e un insieme di misurazioni di capacità, restituisce se la soglia AI R&D-4 è superata, le sezioni richieste del caso affermativo e se il deployment può procedere. È volutamente semplice; lo scopo è rendere esplicita la logica del documento.

## Mettilo in produzione

`outputs/skill-scaling-policy-review.md` rivede una policy di scaling (Anthropic, OpenAI, DeepMind o interna) rispetto al riferimento v3.0: struttura a due livelli, soglie, impegni di pausa, revisione indipendente.

## Esercizi

1. Esegui `code/main.py`. Fornisci tre modelli sintetici a diversi livelli di capacità. Conferma che il valutatore di soglia si comporti come previsto e produca il template di caso affermativo corretto.

2. Leggi la RSP v3.0 per intero (32 pagine). Individua ogni impegno che si trova nel livello "raccomandazione per l'intero settore". Quali di quegli impegni sarebbero stati "unilaterali di Anthropic" nella v2?

3. Leggi la metodologia di valutazione delle RSP di SaferAI. Riproduci il loro punteggio di 1.9 per la v3.0 applicando la loro rubrica al documento. Quale riga della rubrica ha determinato di più il declassamento?

4. L'impegno di pausa del 2023 è stato rimosso. Proponi un impegno sostitutivo che preservi la credibilità della policy riconoscendo al tempo stesso il problema del riscalamento dei benchmark del 2026.

5. Confronta la RSP v3.0 con l'OpenAI Preparedness Framework v2 (Lezione 20). Scegli un ambito in cui la v3.0 è più forte. Scegli un ambito in cui è più forte il Preparedness Framework.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| RSP | "La policy di scaling di Anthropic" | Responsible Scaling Policy; v3.0 in vigore dal 24 feb 2026 |
| AI R&D-4 | "Soglia di automazione della ricerca" | Capacità di automatizzare una ricerca sull'IA sostanziale a costo competitivo |
| Affirmative case | "Giustificazione di sicurezza" | Argomentazione pubblicata che i rischi sono individuati e le mitigazioni adeguate |
| Frontier Safety Roadmap | "Piano futuro" | Documento permanente sul lavoro di sicurezza pianificato e sulle capacità attese |
| Risk Report | "Retrospettiva su un modello" | Documento permanente su capacità osservata e rischio residuo dopo il rilascio |
| Two-tier mitigation | "Unilaterale contro settore" | Impegni di Anthropic separati dalle raccomandazioni per il settore |
| Pause commitment | "Clausola del 2023" | Promessa esplicita di sospendere l'addestramento; rimossa nella v3.0 |
| SaferAI rating | "Voto RSP indipendente" | Rubrica di terze parti; la v3.0 ha ottenuto 1.9 (la v2 era 2.2) |

## Letture consigliate

- [Anthropic — Responsible Scaling Policy v3.0](https://anthropic.com/responsible-scaling-policy/rsp-v3-0) — la policy completa di 32 pagine.
- [Anthropic — RSP v3.0 announcement](https://www.anthropic.com/news/responsible-scaling-policy-v3) — riepilogo delle modifiche rispetto alla v2.
- [Anthropic — Frontier Safety Roadmap](https://www.anthropic.com/responsible-scaling-policy/roadmap) — documento permanente collegato dalla RSP v3.0.
- [Anthropic — Risk Report: February 2026](https://www.anthropic.com/feb-2026-risk-report) — retrospettiva su Claude Opus 4.6, il modello di frontiera al momento della pubblicazione.
- [Anthropic — Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy) — collega AI R&D-4 all'autonomia misurata.
