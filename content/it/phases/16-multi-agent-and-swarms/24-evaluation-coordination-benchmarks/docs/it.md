# Valutazione e benchmark di coordinamento

> Cinque benchmark del 2025-2026 coprono lo spazio della valutazione multi-agent. **MultiAgentBench / MARBLE** (ACL 2025, arXiv:2503.01935) valuta le topologie a stella/catena/albero/grafo con KPI a milestone; **il grafo è il migliore per la ricerca**, mentre la pianificazione cognitiva aggiunge circa il 3% di milestone raggiunte. **COMMA** valuta il coordinamento multimodale con informazioni asimmetriche; i modelli allo stato dell'arte, GPT-4o compreso, faticano a battere una baseline casuale. **MedAgentBoard** (arXiv:2505.12371) copre quattro categorie di compiti medici e trova spesso che il multi-agent non domina il singolo LLM. **AgentArch** (arXiv:2509.10769) fa il benchmark di architetture di agent enterprise che combinano uso degli strumenti + memoria + orchestrazione. **SWE-bench Pro** ([arXiv:2509.16941](https://arxiv.org/abs/2509.16941)) ha 1865 problemi su 41 repository tra applicazioni business, servizi B2B e strumenti per sviluppatori; i modelli di frontiera ottengono ~23% su Pro contro oltre il 70% su Verified: un controllo di realtà sulla contaminazione. Claude Opus 4.7 (aprile 2026) è riportato al **64.3%** su Pro con coordinamento esplicito di agent team (nessuna fonte primaria Anthropic ancora pubblicata: considera il dato preliminare); Verdent (scaffold di agent) arriva al **76.1% pass@1** su Verified ([report tecnico Verdent](https://www.verdent.ai/blog/swe-bench-verified-technical-report)). Il **AAAI 2026 Bridge Program WMAC** (https://multiagents.org/2026/) è il punto di riferimento della community per il 2026. In questa lezione parti dalle metriche di MARBLE, esegui uno sweep topologia contro metrica e fissi la regola "superare SWE-bench Verified non è prova di generalizzazione".

**Type:** Learn
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 15 (Voting and Debate Topology), Phase 16 · 23 (Failure Modes)
**Time:** ~75 minutes

## Problema

Quando un paper afferma "il nostro sistema multi-agent è migliore", la domanda è: migliore di cosa, su cosa, misurato come? L'era 2023-2024 della valutazione multi-agent era un caos: ognuno sceglieva le proprie metriche, le proprie baseline e i propri insiemi di compiti. I benchmark del 2025-2026 hanno imposto una struttura.

Senza benchmark condivisi non puoi confrontare in modo sensato due sistemi multi-agent. Peggio, senza benchmark hold-out i modelli di frontiera possono contaminarli. SWE-bench Verified è stato in parte contaminato nei corpus di addestramento entro metà 2025; i punteggi di frontiera si sono gonfiati; Pro è stato progettato come controllo di realtà non contaminato.

Questa lezione elenca i cinque benchmark canonici del 2026, dice cosa misura ciascuno e ti insegna a leggere con scetticismo le affermazioni sui benchmark.

## Concetto

### MultiAgentBench (MARBLE), ACL 2025

arXiv:2503.01935. Valuta quattro topologie di coordinamento (stella, catena, albero, grafo) su compiti di ricerca, coding e pianificazione. I KPI a milestone tracciano i progressi parziali, non solo il successo finale.

Risultati misurati:

- La topologia a **grafo** è la migliore per gli scenari di ricerca; supporta la critica any-to-any.
- La **catena** è la migliore per il coding a raffinamento progressivo.
- La **stella** è la migliore per il consolidamento rapido di fatti.
- La **tassa di coordinamento** compare oltre ~4 agent sul grafo.
- La **pianificazione cognitiva** aggiunge ~3% di milestone raggiunte in tutte le topologie.

Usalo quando: vuoi confrontare le topologie di coordinamento a parità di condizioni. Il repo MARBLE (https://github.com/ulab-uiuc/MARBLE) fornisce l'evaluator.

### COMMA: informazioni multimodali asimmetriche

Copre compiti in cui gli agent hanno modalità di osservazione diverse e devono coordinarsi senza condividere tutte le informazioni. Il risultato riportato è scomodo: i modelli di frontiera, GPT-4o compreso, faticano a battere una **baseline casuale** nella collaborazione agent-agent in COMMA. Il segnale è che le modalità multi-agent sono poco addestrate e poco valutate: gli LLM gestiscono ragionevolmente la cooperazione a modalità singola, mentre il coordinamento multimodale crolla.

Usalo quando: il tuo sistema ha un coordinamento multimodale o con informazioni asimmetriche. Il risultato nullo di COMMA è un avvertimento: misura prima di affermare.

### MedAgentBoard: stress test di dominio

arXiv:2505.12371. Quattro categorie di compiti medici: diagnosi, pianificazione del trattamento, generazione di report, comunicazione con il paziente. Confronta multi-agent contro singolo LLM contro sistemi convenzionali basati su regole.

Risultato: il multi-agent NON domina il singolo LLM nella maggior parte delle categorie. Il vantaggio del multi-agent è stretto: la scomposizione del compito aiuta quando i sottocompiti sono chiaramente separabili (diagnosi + trattamento); danneggia quando il sovraccarico di coordinamento supera il guadagno di specializzazione (generazione di report).

Usalo quando: il tuo dominio ha baseline nette a singolo LLM. Se la lezione di MedAgentBoard si generalizza, molti sistemi multi-agent proposti sono sovra-ingegnerizzati.

### AgentArch: architetture enterprise

arXiv:2509.10769. Contesti enterprise con uso degli strumenti, memoria e orchestrazione sovrapposti. Il benchmark isola il contributo di ciascuno strato: quanto aiuta aggiungere strumenti? Aggiungere memoria? Aggiungere orchestrazione multi-agent?

Usalo quando: stai progettando uno stack di agent enterprise e devi giustificare ogni strato. AgentArch aiuta a non comprare funzionalità di cui non sai misurare il valore.

### SWE-bench Pro: il controllo di realtà

arXiv:2509.16941. 1865 problemi su 41 repository tra applicazioni business, servizi B2B e strumenti per sviluppatori. Progettato per essere **non contaminato**, con cutoff di addestramento successivi. I modelli di frontiera ottengono ~23% su Pro contro oltre il 70% su Verified. Il divario è il segnale di contaminazione.

Punteggi di aprile 2026:
- Claude Opus 4.7 su Pro: **64.3%** (riportato con coordinamento esplicito di agent team; nessuna fonte primaria Anthropic ancora pubblicata: considera il dato preliminare).
- Verdent (scaffold di agent) su Verified: **76.1% pass@1** ([report tecnico](https://www.verdent.ai/blog/swe-bench-verified-technical-report)).
- Punteggi grezzi di frontiera su Pro senza scaffolding di agent: ~23-35% ([paper SWE-bench Pro](https://arxiv.org/abs/2509.16941)).

La conclusione: "abbiamo battuto SWE-bench Verified" non è più prova di capacità. Pro è l'attuale test di soglia. Lo scaffolding con agent team produce guadagni misurabili su Pro (~30-40 punti di scarto), che è uno degli argomenti empirici più forti a favore del coordinamento multi-agent nel 2026.

### AAAI 2026 WMAC

AAAI 2026 Bridge Program — Workshop on Multi-Agent Coordination (https://multiagents.org/2026/). Il punto di riferimento della community 2026 per la ricerca sull'AI multi-agent. I paper accettati e gli atti del workshop sono la sede canonica per valutare nuovi metodi; per le decisioni di produzione dai la precedenza alle affermazioni accettate a WMAC rispetto ai preprint su arXiv.

### Leggi con scetticismo le affermazioni sui benchmark: la checklist 2026

Quando qualcuno dichiara un risultato multi-agent:

1. **Quale benchmark, quale split?** SWE-bench Verified contro Pro conta moltissimo. Un numero riportato sullo split sbagliato non vale nulla.
2. **Controllo di contaminazione.** Il benchmark è uscito dopo il cutoff di addestramento del modello? Se no, trattalo con cautela.
3. **Confronto con le baseline.** Contro la baseline a singolo LLM, contro il caso, contro i lavori multi-agent precedenti. Non "contro una versione non ottimizzata dello stesso sistema".
4. **Significatività statistica.** N prove, p-value, intervallo di confidenza. I modelli di frontiera hanno alta varianza; le singole esecuzioni fuorviano.
5. **Varietà dei compiti.** Un compito o molti? La generalizzazione conta per la produzione.
6. **Dichiarazione dei costi.** Token per compito, tempo reale. Una soluzione al 90% a un costo 20 volte maggiore è una decisione di business, non un'affermazione di capacità.

### Cosa nessun benchmark misura bene

- **Coordinamento a lungo orizzonte.** Giorni di interazione in tempo reale. Tutti i benchmark attuali sono brevi.
- **Resilienza avversaria.** Cosa succede quando un agent è malevolo o compromesso?
- **Deriva in deployment.** I benchmark sono statici; le distribuzioni di produzione cambiano.
- **Prestazioni normalizzate sul costo.** La maggior parte dei benchmark riporta l'accuratezza grezza, non l'accuratezza per dollaro.

Costruire un benchmark interno sull'asse che ti interessa davvero è spesso la mossa giusta.

```figure
a5-bench-gap
```

## Costruiscilo

`code/main.py` è una dimostrazione non interattiva:

- Simula 3 sistemi multi-agent su un compito giocattolo.
- Calcola per ciascuno metriche a milestone in stile MARBLE.
- Esegue un controllo di contaminazione trattenendo dei compiti da un insieme di "addestramento".
- Confronta esplicitamente con una baseline casuale.
- Stampa una scorecard delle affermazioni sui benchmark.

Esegui:

```bash
python3 code/main.py
npx tsx code/main.ts
```

Output atteso: scorecard dei sistemi con accuratezza grezza, milestone raggiunte, costo per compito, scarto rispetto alla baseline casuale e una nota sul controllo di contaminazione.

## Usalo

`outputs/skill-benchmark-reader.md` legge qualsiasi affermazione su un benchmark multi-agent e applica la checklist di verifica. Output: un voto e le avvertenze.

## Mettilo in produzione

Disciplina di valutazione in produzione:

- **Costruisci un benchmark interno** che rifletta la tua reale distribuzione di produzione. I benchmark pubblici informano ma non sostituiscono.
- **Includi una baseline casuale** in ogni confronto. Se non batti il caso con un margine ampio in un compito di coordinamento, il compito potrebbe essere mal posto.
- **Riporta il costo insieme all'accuratezza.** Costo in token e tempo reale. I team ops hanno bisogno di entrambi.
- **Ricostruisci il benchmark ogni trimestre.** La distribuzione di produzione cambia; i benchmark vecchi fuorviano.
- **Evita l'overfitting ai benchmark pubblicati.** Se il tuo team ottimizza specificamente per i numeri di SWE-bench Pro, peggiorerai in produzione.

## Esercizi

1. Esegui `code/main.py`. Individua quale dei tre sistemi simulati ha il miglior costo per milestone. Coincide con il sistema di maggiore accuratezza grezza?
2. Leggi MultiAgentBench (arXiv:2503.01935). Per il tuo dominio di compiti, decidi quale delle quattro topologie raccomanderebbe MARBLE. Giustifica a partire dai risultati del paper.
3. Leggi il paper SWE-bench Pro. Cosa lo rende, nello specifico, resistente alla contaminazione? Si potrebbe applicare la stessa tecnica ad altri benchmark che ti interessano?
4. Leggi il risultato di COMMA sul coordinamento multimodale. Progetta un semplice compito di coordinamento multimodale che potresti aggiungere al tuo benchmark interno. Cosa conterebbe come segnale utile?
5. Applica la checklist delle affermazioni sui benchmark al risultato principale di un recente paper multi-agent. Che voto daresti all'affermazione?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| MARBLE | "MultiAgentBench" | ACL 2025; topologie a stella/catena/albero/grafo con KPI a milestone. |
| COMMA | "Benchmark multimodale" | Coordinamento multimodale con informazioni asimmetriche; i modelli di frontiera faticano contro il caso. |
| MedAgentBoard | "Stress test di dominio" | Quattro categorie mediche; trova spesso che il multi-agent non domina il singolo LLM. |
| AgentArch | "Benchmark enterprise" | Strumenti + memoria + orchestrazione sovrapposti. |
| SWE-bench Pro | "Resistente alla contaminazione" | 1865 problemi, 41 repo; ~23% contro 70%+ su Verified (il segnale di contaminazione). |
| Milestone achievement | "Punteggio parziale" | Benchmark che premiano i progressi, non solo il successo finale. |
| Contamination | "Benchmark finito nell'addestramento" | Dopo la pubblicazione i benchmark scivolano nei corpus di addestramento; i punteggi si gonfiano. |
| WMAC | "AAAI 2026 Bridge Program" | Workshop on Multi-Agent Coordination; punto di riferimento della community. |

## Letture consigliate

- [MultiAgentBench / MARBLE](https://arxiv.org/abs/2503.01935) — benchmark di topologie con KPI a milestone
- [MARBLE repository](https://github.com/ulab-uiuc/MARBLE) — implementazione di riferimento
- [MedAgentBoard](https://arxiv.org/abs/2505.12371) — stress test di dominio; il multi-agent spesso non domina
- [AgentArch](https://arxiv.org/abs/2509.10769) — architetture di agent enterprise
- [SWE-bench leaderboards](https://www.swebench.com/) — punteggi Verified e Pro dei modelli di frontiera
- [AAAI 2026 WMAC](https://multiagents.org/2026/) — il punto di riferimento della community per il 2026
