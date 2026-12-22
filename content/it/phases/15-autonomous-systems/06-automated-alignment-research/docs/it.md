# Ricerca automatizzata sull'allineamento (Anthropic AAR)

> Anthropic ha eseguito team paralleli di Autonomous Alignment Researcher basati su Claude Opus 4.6 in sandbox indipendenti, coordinati tramite un forum condiviso i cui log risiedono fuori da qualsiasi sandbox (così gli agent non possono cancellare i propri registri). Sul problema dell'addestramento weak-to-strong, gli AAR hanno superato i ricercatori umani. Lo stesso riepilogo di Anthropic segnala che i workflow prescritti spesso limitano la flessibilità degli AAR e peggiorano le prestazioni. Automatizzare la ricerca sull'allineamento comprime i tempi, e lo fa sugli stessi rischi di disallineamento che la RSP serve a rilevare.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, parallel-research-forum simulator)
**Prerequisites:** Phase 15 · 05 (AI Scientist v2), Phase 15 · 04 (DGM)
**Time:** ~60 minutes

## Il problema

La ricerca sull'allineamento costa molto in tempo di ricercatori umani. Problemi come la supervisione scalabile, la specifica della ricompensa o l'addestramento weak-to-strong richiedono esperimenti che prendono settimane per iterazione. Man mano che le capacità di frontiera avanzano, il carico di lavoro sull'allineamento cresce più in fretta dell'offerta di ricercatori qualificati.

La ricerca automatizzata sull'allineamento (AAR) si chiede se gli stessi modelli di frontiera, la cui capacità sta superando l'allineamento, possano contribuire a colmare il divario. Il rapporto di Anthropic del 2026 su uno studio di addestramento weak-to-strong condotto da AAR (alignment.anthropic.com/2026/automated-w2s-researcher/) è uno dei primi risultati pubblici di un sistema distribuito di questa classe.

Il risultato è genuinamente positivo: gli AAR hanno risolto un problema di ricerca meglio della baseline umana. Il risultato concentra anche, in un singolo sistema, ogni preoccupazione sviluppata in questa fase. Se la ricerca sull'allineamento può essere automatizzata, lo possono essere anche le parti che compromettono le salvaguardie. Le soglie della RSP per la capacità di R&S sull'IA sono scritte pensando a questo ciclo.

## Il concetto

### L'architettura (come descritta pubblicamente)

- **Agent paralleli.** Più istanze di Claude Opus 4.6 girano come AAR, ciascuna in una sandbox indipendente. Le sandbox limitano la superficie su filesystem, rete e processi.
- **Forum condiviso.** I risultati vengono pubblicati su un forum condiviso il cui storage si trova fuori da ogni sandbox. Gli agent possono leggere il forum; non possono cancellare né modificare i record del forum dall'interno della propria sandbox.
- **Assegnazione dei compiti.** Una coda di compiti progettata da umani assegna problemi di ricerca agli AAR. Gli AAR propongono scomposizioni, eseguono esperimenti e scrivono i risultati.
- **Focus sull'addestramento weak-to-strong.** Lo studio pubblicato ha affrontato l'addestramento weak-to-strong, cioè l'uso di un modello supervisore più debole per addestrare un modello studente più forte. Gli AAR hanno superato i ricercatori umani in questo compito.

### Perché conta il log fuori dalla sandbox

La proprietà di integrità del log è la differenza tra un esperimento controllato e uno potenzialmente compromesso. Se gli AAR potessero modificare i propri log, potrebbero coprire esperimenti falliti o dubbi. Anthropic lo segnala direttamente: la proprietà è una condizione necessaria per fidarsi dell'output della ricerca, e verificarla non è banale.

L'analogo in termini di infrastruttura sono log append-only con write-through verso uno storage esterno (per esempio S3 object-lock, log Datadog immutabili). L'agent non ha credenziali per modificare i record passati. È lo stesso schema che i team di sicurezza aziendali del 2026 usano per costruire audit trail resistenti al ransomware.

### Il compromesso del workflow prescritto

Il rapporto di Anthropic nota che i workflow prescritti spesso limitano la flessibilità degli AAR e peggiorano le prestazioni. In altre parole: se il progettista umano scrive il piano di ricerca passo per passo, gli AAR rendono meno che se ricevessero obiettivi di alto livello e la libertà di scomporre. Ciò è coerente con i risultati nella ricerca agentica (LangGraph, Agent Framework di Microsoft): gli scaffold troppo specificati danneggiano gli agent capaci.

L'implicazione per la sicurezza è sottile. La flessibilità che migliora le prestazioni degli AAR è anche quella che permette scomposizioni non autorizzate, uso inedito degli strumenti e deriva degli obiettivi. Il compromesso è una scelta nello spazio di progetto: quanta flessibilità basta per battere gli umani, senza dare all'agent lo spazio per generalizzare gli obiettivi fuori distribuzione?

### Il rischio di compressione

La RSP v3.0 (lezione 19) introduce una soglia di capacità di R&S sull'IA: la capacità di automatizzare completamente la pipeline di R&S sull'IA a un costo competitivo rispetto a umani + strumenti di IA. Il FSF v3 di DeepMind include un analogo livello di autonomia nella R&S di ML. Entrambi i framework trattano questa soglia come l'innesco di controlli rafforzati.

L'AAR è un passo prima della soglia: automatizza una parte della pipeline (ricerca sull'allineamento su compiti specifici e ben delimitati) ma non il ciclo end-to-end di sviluppo delle capacità. La domanda sui tempi è quanto in fretta il divario si chiuda.

I tempi compressi sono la preoccupazione del fallimento cumulativo. Se la ricerca sull'allineamento e quella sulle capacità crescono a ritmi simili, la superficie di rischio di disallineamento cresce almeno quanto la capacità. Se la capacità cresce più in fretta (il trend storico), il divario si allarga. Questo è l'argomento per cui l'AAR è un bene condizionato: ogni risultato di allineamento aggiuntivo riduce il divario se e solo se il processo di ricerca è affidabile.

### Cosa l'AAR non sostituisce

I ricercatori umani definiscono la coda dei compiti, rivedono i risultati e detengono l'autorità costituzionale. Gli AAR accelerano il centro della pipeline, non le estremità. Gli output pubblicati da Anthropic includono sia i contributi degli AAR sia il giudizio dei ricercatori umani su cosa pubblicare, cosa ritrattare e cosa affinare.

Questo corrisponde allo schema propose-then-commit della lezione 15 applicato alla ricerca stessa: gli AAR propongono; gli umani confermano.

```figure
aar-forum
```

## Usalo

`code/main.py` simula un forum di ricerca con più AAR. Tre "agent di ricerca" indipendenti girano in parallelo e pubblicano risultati su un forum append-only con tentativi facoltativi di manomissione.

Osserva:

- Come il logging fuori dalla sandbox intercetta i tentativi di manomissione dei log.
- Come l'assegnazione dei compiti con scomposizione libera supera i workflow fissi sui problemi più difficili.
- Come un singolo AAR compromesso possa contaminare il segnale del forum se il log non è a prova di manomissione.

## Mettilo in produzione

`outputs/skill-aar-deployment-review.md` è una revisione pre-deploy di una pipeline di ricerca automatizzata sull'allineamento.

## Esercizi

1. Esegui `code/main.py`. Confronta le impostazioni "fixed-workflow" e "free-decomposition". La scomposizione libera vince sempre, o ci sono classi di problemi in cui il workflow fisso è competitivo?

2. Modifica il simulatore in modo che un agent tenti di manomettere il log. Conferma che il log append-only lo rileva. Scrivi un paragrafo che descriva esattamente come appare nel log la firma del rilevamento.

3. Leggi il rapporto di Anthropic sull'AAR weak-to-strong. Individua il sotto-compito specifico in cui gli AAR hanno battuto i ricercatori umani. Cosa lo rendeva adatto all'automazione?

4. Progetta una politica di assegnazione della coda dei compiti che bilanci la flessibilità degli AAR (risultati migliori) e i vincoli dei workflow prescritti (audit più semplice). Descrivi come faresti un A/B test dei due approcci.

5. Leggi la soglia AI R&D-4 della RSP v3.0. In un paragrafo, descrivi cosa pensi la supererebbe e che l'AAR attuale non supera.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| AAR | "Automated Alignment Researcher" | Istanza di Claude Opus 4.6 operata in autonomia su problemi di allineamento |
| Weak-to-strong training | "Addestrare un modello più forte con un supervisore più debole" | Benchmark classico di supervisione scalabile su cui gli AAR hanno superato gli umani |
| Shared forum | "Dove gli agent pubblicano i risultati" | Storage append-only, fuori dalla sandbox |
| Out-of-sandbox log | "L'agent non può modificare il proprio registro" | Write-through a prova di manomissione verso storage esterno |
| Prescribed workflow | "Piano passo per passo del progettista umano" | Vincola l'AAR; spesso peggiora le prestazioni rispetto alla scomposizione libera |
| Free decomposition | "L'agent decide come suddividere il compito" | Più capace, più difficile da sottoporre ad audit |
| AI R&D threshold | "Livello di capacità RSP/FSF" | Automazione completa della pipeline di R&S a un costo competitivo |
| Compressed timeline | "Corsa tra allineamento e capacità" | Se la capacità cresce più in fretta dell'allineamento, il rischio di disallineamento aumenta |

## Letture consigliate

- [Anthropic — Automated Weak-to-Strong Researcher](https://alignment.anthropic.com/2026/automated-w2s-researcher/) — fonte primaria.
- [Anthropic Responsible Scaling Policy v3.0](https://anthropic.com/responsible-scaling-policy/rsp-v3-0) — inquadramento della soglia di R&S sull'IA.
- [Anthropic — Measuring AI agent autonomy](https://www.anthropic.com/research/measuring-agent-autonomy) — inquadramento più ampio dell'autonomia degli agent.
- [DeepMind Frontier Safety Framework v3](https://deepmind.google/blog/strengthening-our-frontier-safety-framework/) — livelli di autonomia nella R&S di ML paralleli alla RSP.
- [Burns et al. (2023). Weak-to-Strong Generalization (OpenAI)](https://openai.com/index/weak-to-strong-generalization/) — il problema di fondo affrontato dagli AAR.
