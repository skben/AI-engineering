# ReWOO e Plan-and-Execute: pianificazione disaccoppiata

> ReAct intreccia pensiero e azione in un unico flusso. ReWOO li separa: un grande piano in anticipo, poi l'esecuzione. 5 volte meno token, +4% di accuratezza su HotpotQA, e puoi distillare il planner in un modello da 7B. Plan-and-Execute l'ha generalizzato; Plan-and-Act l'ha portato alla navigazione web.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 01 (Agent Loop)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Spiegare perché la divisione di ReWOO in Planner / Worker / Solver fa risparmiare token e migliora la robustezza rispetto al loop intrecciato di ReAct.
- Implementare un DAG di piano, un esecutore ordinato per dipendenze e un solver che compone gli output dei worker, il tutto con la sola libreria standard.
- Decidere quando un task debba girare come plan-then-execute oppure come ReAct intrecciato, usando l'inquadramento 2026 dei "cinque pattern di workflow" (Anthropic).
- Riconoscere quando servono i dati di piano sintetici di Plan-and-Act per task web o mobile a lungo orizzonte.

## Il problema

Il loop pensiero-azione-osservazione intrecciato di ReAct è semplice e flessibile, ma ogni chiamata di strumento deve portarsi dietro tutto il contesto precedente, compreso ogni pensiero passato. L'uso di token cresce in modo quadratico con la profondità. Peggio ancora: quando uno strumento fallisce a metà loop, il modello deve rideterminare l'intero piano a partire dall'osservazione dell'errore.

ReWOO (Xu et al., arXiv:2305.18323, maggio 2023) l'ha notato e ha fatto una scommessa: pianificare tutto in anticipo, raccogliere le prove in parallelo, comporre la risposta alla fine. Una chiamata LLM per pianificare, N chiamate di strumento per le prove (possono essere parallele), una chiamata LLM per risolvere. Lo scambio è meno flessibilità (il piano è statico) in cambio di una efficienza in token molto migliore e di modalità di fallimento più chiare.

## Il concetto

### I tre ruoli

```
Planner:  user_question -> [plan_dag]
Workers:  [plan_dag]     -> [evidence]        (tool calls, possibly parallel)
Solver:   user_question, plan_dag, evidence -> final_answer
```

Il Planner produce un DAG. Ogni nodo nomina uno strumento, i suoi argomenti e da quali nodi precedenti dipende (riferimenti come `#E1`, `#E2`). I Worker eseguono i nodi in ordine topologico. Il Solver mette tutto insieme.

### Perché 5 volte meno token

ReAct fa crescere linearmente la lunghezza del prompt con il numero di passi. Al passo 10, il prompt contiene pensiero 1 più azione 1 più osservazione 1 più pensiero 2 più azione 2 più osservazione 2, e così via. Ogni passo intermedio include inoltre in modo ridondante il prompt originale.

ReWOO paga un prompt del planner (grande), N piccoli prompt dei worker (ciascuno solo la chiamata di strumento, senza catena) e un prompt del solver. Su HotpotQA il paper misura circa 5 volte meno token con +4 di accuratezza assoluta.

### Perché è più robusto

Se il worker 3 fallisce in ReAct, il loop deve ragionare per uscire dall'errore a metà flusso. In ReWOO, il worker 3 restituisce una stringa di errore; il solver la vede nel contesto insieme al piano originale e può degradare con grazia. La localizzazione del fallimento è per nodo, non per passo.

### Distillazione del planner

Il secondo risultato del paper: poiché il planner non vede le osservazioni, puoi fare il fine-tuning di un modello da 7B sugli output del planner di un teacher da 175B. Il modello piccolo gestisce la pianificazione; il modello grande non serve in inferenza. Oggi è la norma: molti agent di produzione del 2026 usano un planner piccolo e un esecutore grande, o viceversa.

### Plan-and-Execute (2023)

Il post del team LangChain dell'agosto 2023 ha generalizzato ReWOO in un nome di pattern: Plan-and-Execute. Un planner iniziale emette un elenco di passi, l'esecutore esegue ogni passo, un replanner opzionale può rivedere il piano dopo aver osservato i risultati. È più vicino a ReAct che a ReWOO (il replanner riporta le osservazioni nella pianificazione) ma conserva il risparmio di token.

### Plan-and-Act (Erdogan et al., arXiv:2503.09572, ICML 2025)

Plan-and-Act porta il pattern ad agent web e mobile a lungo orizzonte. Il contributo chiave sono i dati di piano sintetici: un generatore di traiettorie etichettate produce dati di addestramento in cui il piano è esplicito. Servono a fare il fine-tuning di modelli planner che continuano a funzionare oltre i 30-50 passi su task in stile WebArena in cui una singola traiettoria ReAct perde coerenza.

### Quale scegliere e quando

| Pattern | Quando |
|---------|------|
| ReAct | Task brevi, ambiente sconosciuto, serve gestione reattiva delle eccezioni |
| ReWOO | Task strutturati con strumenti noti, sensibili ai token, prove parallelizzabili |
| Plan-and-Execute | Come ReWOO ma con ripianificazione dopo un'esecuzione parziale |
| Plan-and-Act | Lungo orizzonte (>30 passi), web/mobile/uso del computer |
| Tree of Thoughts | Vale la pena pagare per la ricerca (lezione 04) |

L'indicazione di Anthropic di dicembre 2024: inizia dal più semplice. Se il task è una chiamata di strumento più un riepilogo, non costruire ReWOO. Se il task è un incarico di ricerca da 40 passi, non usare ReAct da solo.

```figure
rewoo-plan
```

## Costruiscilo

`code/main.py` implementa un ReWOO giocattolo:

- `Planner`: una policy a script che emette un DAG di piano da un prompt.
- `Worker`: smista la chiamata di strumento di ogni nodo tramite il registro.
- `Solver`: composizione a script che legge le prove e produce una risposta finale.
- Risoluzione delle dipendenze: i riferimenti come `#E1` vengono sostituiti con gli output dei worker precedenti.

La demo risponde a "What is the population of the capital of France, rounded to millions?" con un piano in due passi: (1) cercare la capitale, (2) cercare la popolazione, poi risolvere.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

La traccia mostra prima il piano completo, poi i risultati dei worker, poi la composizione del solver. Confronta il conteggio dei token (stampiamo un conteggio approssimativo di caratteri) con un'esecuzione intrecciata in stile ReAct: ReWOO vince su questo tipo di task strutturato.

## Usalo

LangGraph include Plan-and-Execute come ricetta (`create_react_agent` per ReAct, grafi personalizzati per plan-execute). I Flows di CrewAI codificano direttamente il pattern: definisci i task in anticipo e il DAG del Flow li esegue. L'approccio ai dati sintetici di Plan-and-Act è ancora per lo più ricerca; il pattern di runtime (DAG di piano esplicito) arriva in produzione tramite LangGraph e i Flows di CrewAI.

## Mettilo in produzione

`outputs/skill-rewoo-planner.md` genera un DAG di piano ReWOO da una richiesta dell'utente, dato un catalogo di strumenti. Convalida il piano (aciclico, ogni riferimento risolto, ogni strumento esistente) prima di passarlo a un esecutore.

## Esercizi

1. Parallelizza l'esecuzione dei worker per i nodi di piano indipendenti. Che cosa ottieni su un DAG da 6 nodi con 2 gruppi paralleli?
2. Aggiungi un nodo replanner che scatta se un worker restituisce un errore. Qual è la modifica più piccola a ReWOO che lo trasforma in Plan-and-Execute?
3. Sostituisci `Planner` con un modello piccolo (classe 7B) e tieni `Solver` su un modello frontier. Confronta la qualità end-to-end: dove fallisce la divisione?
4. Leggi la Sezione 4 del paper ReWOO sulla distillazione del planner. Riproduci concettualmente il risultato 175B -> 7B: di quali dati di addestramento hai bisogno e come valuti la qualità del piano?
5. Porta il giocattolo alla forma di traiettoria di Plan-and-Act: il piano è una sequenza, non un DAG. Quali compromessi cambiano?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| ReWOO | "Reasoning without observations" | Pianifica, poi raccogli le prove in parallelo, poi risolvi: nessuna osservazione nel prompt di pianificazione |
| Plan-and-Execute | "Il pattern plan-execute di LangChain" | ReWOO con un nodo replanner opzionale dopo l'esecuzione |
| Plan-and-Act | "Plan-execute scalato" | Divisione esplicita planner/esecutore con dati di addestramento di piano sintetici per task a lungo orizzonte |
| Evidence reference | "#E1, #E2, ..." | Segnaposto di un nodo di piano sostituito con l'output del worker precedente al momento dello smistamento |
| Planner distillation | "Planner piccolo, esecutore grande" | Fare il fine-tuning di un modello piccolo sulle tracce del planner di un teacher grande |
| Token efficiency | "Meno andate e ritorni" | 5 volte meno token su HotpotQA rispetto a ReAct nel paper |
| DAG executor | "Dispatcher topologico" | Esegue i nodi del piano in ordine di dipendenza; parallelo a ogni livello |

## Letture consigliate

- [Xu et al., ReWOO: Decoupling Reasoning from Observations (arXiv:2305.18323)](https://arxiv.org/abs/2305.18323): il paper canonico
- [Erdogan et al., Plan-and-Act (arXiv:2503.09572)](https://arxiv.org/abs/2503.09572): planner-esecutore scalato con piani sintetici
- [LangGraph Plan-and-Execute tutorial](https://docs.langchain.com/oss/python/langgraph/overview): la ricetta del framework
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents): scegli il pattern più semplice che funziona
