# Pianificazione con HTN e ricerca evolutiva

> La pianificazione simbolica copre i casi in cui il piano deve essere dimostrabilmente corretto. La ricerca evolutiva di codice copre i casi in cui la fitness function è verificabile da una macchina. ChatHTN (2025) e AlphaEvolve (2025) mostrano che cosa sblocca ciascuna delle due quando viene abbinata a un LLM.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 02 (ReWOO and Plan-and-Execute)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Spiegare le Hierarchical Task Network: task, metodi, operatori, precondizioni, effetti.
- Descrivere il ciclo ibrido di ChatHTN: ricerca simbolica con decomposizione di ripiego affidata all'LLM.
- Spiegare il ciclo evolutivo di AlphaEvolve e perché funziona solo con un valutatore programmatico.
- Implementare in stdlib un planner HTN giocattolo e una ricerca evolutiva giocattolo.

## Il problema

ReWOO (Lezione 02), Plan-and-Execute e ReAct coprono la maggior parte della pianificazione degli agent. Ci sono due casi che non coprono bene:

1. **Piani con correttezza dimostrabile.** Scheduling, tracciati di volo, workflow di conformità: il piano deve essere corretto per costruzione. Un piano fluente prodotto da un LLM che ogni tanto inventa un passo è inaccettabile.
2. **Ottimizzazioni con una fitness function verificabile da una macchina.** Moltiplicazione di matrici, euristiche di scheduling, passate del compilatore: l'obiettivo non è "un piano corretto" ma "il piano migliore".

La pianificazione HTN e AlphaEvolve risolvono i due problemi diversi. Entrambi usano gli LLM come amplificatori, non come sostituti.

## Il concetto

### Hierarchical Task Network

Una HTN è composta da:

- **Task**: composti (da decomporre) e primitivi (direttamente eseguibili).
- **Metodi**: modi per decomporre un task composto in sotto-task, con precondizioni.
- **Operatori**: azioni primitive con precondizioni ed effetti.
- **Stato**: un insieme di fatti.

Pianificare significa: dati un task obiettivo e uno stato iniziale, trovare una decomposizione in operatori primitivi le cui precondizioni siano soddisfatte in sequenza.

Le HTN sono più vecchie degli LLM e restano il riferimento per i piani dimostrabilmente corretti.

### ChatHTN (Gopalakrishnan et al., 2025)

ChatHTN (arXiv:2505.11814) alterna HTN simbolica e interrogazioni a un LLM:

1. Prova a decomporre il task composto corrente con i metodi esistenti.
2. Se nessun metodo è applicabile, chiedi all'LLM: "come decomporresti `task` nello stato `s`?"
3. Traduci la risposta dell'LLM in sotto-task candidati.
4. Convalida rispetto allo schema degli operatori; scarta le decomposizioni non valide.
5. Ricorri.

La tesi centrale del paper: ogni piano prodotto è dimostrabilmente corretto, perché i suggerimenti dell'LLM entrano solo come decomposizioni candidate, mai come modifiche dirette al piano. Il livello simbolico è responsabile della correttezza; l'LLM amplia la libreria di metodi.

L'online method learning (OpenReview `gwYEDY9j2x`, seguito del 2025) aggiunge un learner che generalizza per regressione le decomposizioni prodotte dall'LLM, riducendo fino al 75% la frequenza delle query all'LLM.

### AlphaEvolve (Novikov et al., 2025)

AlphaEvolve (arXiv:2506.13131, DeepMind, giugno 2025) è un'altra cosa: una ricerca evolutiva di codice orchestrata da un ensemble di Gemini 2.0 Flash/Pro.

Il ciclo:

1. Si parte da un programma seme e da un valutatore programmatico (che restituisce uno score di fitness).
2. Un ensemble di LLM propone mutazioni.
3. Le mutazioni passano attraverso il valutatore.
4. Si tiene la migliore e si muta di nuovo.

Risultati pubblicati:

- Il primo miglioramento rispetto a Strassen in 56 anni per la moltiplicazione di matrici complesse 4x4 (48 moltiplicazioni scalari).
- Lo 0.7% di risorse di calcolo di Google recuperato grazie a un'euristica di scheduling per Borg.
- Un'accelerazione del 32% di FlashAttention su un workload di frontiera.

Il vincolo rigido: la fitness function deve essere verificabile da una macchina. La ricerca evolutiva su risposte in prosa non converge.

### Quando usare quale

| Classe di problema | Usa | Perché |
|---------------|-----|-----|
| Scheduling con vincoli rigidi | HTN + ChatHTN | Correttezza dimostrabile |
| Ottimizzazione del compilatore | AlphaEvolve | Fitness verificabile da una macchina |
| Esecuzione di task a più passi | ReAct / ReWOO | LLM nel ciclo, nessuna garanzia formale |
| Miglioramento del codice con test | AlphaEvolve | I test sono il valutatore |
| Automazione vincolata da policy | HTN | Le precondizioni codificano la policy |

### Dove va storto questo pattern

- **HTN senza operatori.** Senza schemi di precondizione/effetto l'affermazione di correttezza crolla. Il "l'LLM suggerisce la decomposizione" di ChatHTN richiede lo schema per scartare le mosse non valide.
- **AlphaEvolve senza un vero valutatore.** "Chiedi all'LLM se il codice è migliore" non è una fitness function. Il valutatore deve essere deterministico e veloce.
- **Over-engineering.** La maggior parte dei task degli agent non ha bisogno né dell'uno né dell'altro. Prova prima ReAct o ReWOO.

```figure
htn-tree-expand
```

## Costruiscilo

`code/main.py` implementa due giocattoli:

- Un planner HTN in stdlib con operatori, metodi, precondizioni, effetti e un `LLMFallback` che interviene quando nessun metodo corrisponde a un task composto. L'"LLM" è un decompositore da copione, così il planner gira offline.
- Una ricerca evolutiva in stdlib su programmi aritmetici: fa crescere espressioni il cui output minimizza `|f(x) - target|` su un insieme di test. Il valutatore è deterministico.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

La traccia mostra il planner HTN che decompone un task composto (con un fallback all'LLM a metà piano) e il ciclo evolutivo che converge su un'espressione obiettivo.

## Usalo

- **Planner HTN**: `pyhop`, `SHOP3`, oppure costruiscine uno tuo per applicare policy specifiche del dominio.
- **ChatHTN**: codice di ricerca; il pattern (simbolico + fallback LLM) si porta senza problemi su qualsiasi planner HTN.
- **AlphaEvolve**: paper di DeepMind; il pattern (ensemble + valutatore) è riproducibile. Stanno emergendo OpenEvolve e fork open source simili.
- **Framework per agent**: nessuno offre ancora HTN o AlphaEvolve come funzionalità di prima classe. Costruiscilo come subagent o come worker in background.

## Mettilo in produzione

`outputs/skill-hybrid-planner.md` genera lo scaffold di un planner ibrido (HTN o evolutivo) con il ruolo dell'LLM delimitato in modo esplicito.

## Esercizi

1. Estendi il planner HTN con il backtracking: quando la postcondizione di un operatore fallisce a runtime, torna indietro e prova il metodo successivo.
2. Aggiungi a ChatHTN una cache dei metodi dell'LLM: quando l'LLM decompone il task `T` in un pattern di stato `P`, memorizza il risultato. Alla chiamata successiva controlla prima la libreria di metodi.
3. Sostituisci il valutatore della ricerca evolutiva con una vera test suite. Fai evolvere una funzione di ordinamento che superi 20 casi di test; riporta le generazioni necessarie alla convergenza.
4. Leggi le note di progettazione del valutatore di AlphaEvolve. Progetta un valutatore per un dominio che ti interessa (ottimizzazione di query SQL, minimizzazione di test suite, YAML di deploy).
5. Combina: usa l'HTN per decomporre un task composto in sotto-task, poi applica la ricerca evolutiva all'operatore primitivo di ciascun sotto-task. Dove brilla e dove fa over-engineering?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| HTN | "Planner gerarchico" | Decomposizione di task con operatori, precondizioni, effetti |
| Metodo | "Regola di decomposizione" | Modo per spezzare un task composto in sotto-task |
| Operatore | "Azione primitiva" | Passo concreto con precondizione ed effetto |
| ChatHTN | "LLM + HTN" | Il planner simbolico interroga l'LLM quando nessun metodo corrisponde |
| AlphaEvolve | "Ricerca evolutiva di codice" | Un ensemble di LLM muta il codice; un valutatore deterministico seleziona |
| Fitness function | "Valutatore" | Score deterministico e verificabile da una macchina sugli output |
| Online method learning | "Decomposizione LLM in cache" | Memorizza e generalizza i piani dell'LLM per ridurre il costo delle query |

## Letture consigliate

- [Gopalakrishnan et al., ChatHTN (arXiv:2505.11814)](https://arxiv.org/abs/2505.11814) — planner ibrido simbolico + LLM
- [Novikov et al., AlphaEvolve (arXiv:2506.13131)](https://arxiv.org/abs/2506.13131) — ricerca evolutiva di codice con mutazioni prodotte da LLM
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — quando scegliere un planner e quando un semplice ciclo
