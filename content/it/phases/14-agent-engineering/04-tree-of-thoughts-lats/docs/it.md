# Tree of Thoughts e LATS: ricerca deliberata

> Una singola traiettoria chain-of-thought non ha spazio per tornare indietro. ToT (Yao et al., 2023) trasforma il ragionamento in un albero con auto-valutazione su ogni nodo. LATS (Zhou et al., 2024) unifica ToT con ReAct e Reflexion sotto la Monte Carlo Tree Search. Game of 24 passa dal 4% (CoT) al 74% (ToT); LATS raggiunge il 92.7% di pass@1 su HumanEval.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 01 (Agent Loop), Phase 14 · 03 (Reflexion)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Inquadrare il ragionamento come ricerca: i nodi sono "pensieri", gli archi sono "espansioni", il valore è "quanto è promettente".
- Implementare con la sola libreria standard una ricerca ad albero BFS in stile ToT con punteggio di auto-valutazione.
- Estendere a un loop MCTS LATS giocattolo con select / expand / simulate / backpropagate.
- Decidere quando la ricerca vale il moltiplicatore di token (Game of 24, generazione di codice) e quando basta una singola traiettoria (semplici domande e risposte).

## Il problema

Il chain-of-thought è una camminata lineare. Se il primo passo è sbagliato, ogni passo successivo lavora su una premessa errata. Su Game of 24 (usare quattro cifre con + − × ÷ per ottenere 24), GPT-4 con CoT raggiunge il 4% di accuratezza. Il modello sceglie presto la sottoespressione sbagliata e non riesce a riprendersi.

Ciò che serve al ragionamento è la capacità di proporre più candidati, valutarli, scegliere quelli promettenti e tornare indietro quando compaiono vicoli ciechi. Questa è ricerca. Tree of Thoughts e LATS sono le due formulazioni canoniche.

## Il concetto

### Tree of Thoughts (Yao et al., NeurIPS 2023)

Ogni nodo è un passo intermedio coerente ("un pensiero"). Ogni nodo può espandersi in K pensieri figli. L'LLM auto-valuta ogni nodo con un prompt di punteggio. La ricerca esplora l'albero: BFS, DFS o beam.

```
                     (root: "find 24 from 4 6 4 1")
                    /               |            \
           ("6 - 4 = 2")    ("4 + 1 = 5")    ("4 * 6 = 24")  <- Score: HIGH
              /   \              |                  |
          ...    ...          ...                finish
```

L'auto-valutazione è il pezzo portante. Il paper mostra tre varianti: classificazione `sure / likely / impossible`, punteggio numerico `1..10` e voto tra candidati. Tutte e tre battono nettamente CoT su Game of 24 (4% -> 74% con GPT-4).

### LATS (Zhou et al., ICML 2024)

LATS unifica ToT, ReAct e Reflexion sotto MCTS. L'LLM recita tre ruoli:

- **Policy**: proporre le azioni successive candidate (in stile ReAct).
- **Value function**: valutare una traiettoria parziale (auto-valutazione in stile ToT).
- **Self-reflector**: in caso di fallimento, scrivere una riflessione in linguaggio naturale (in stile Reflexion) e usarla per reinizializzare i rollout futuri.

Il feedback dell'ambiente (le osservazioni) si mescola nella value function, così la ricerca è informata da risultati reali degli strumenti, non solo dalle opinioni del modello. Risultati all'epoca del paper: HumanEval pass@1 92.7% con GPT-4 (SOTA), WebShop media 75.9 con GPT-3.5 (vicino al fine-tuning basato sul gradiente).

### MCTS, in forma minima

Quattro fasi per iterazione:

1. **Select**: scendere dalla radice a una foglia usando UCT (upper confidence bound for trees).
2. **Expand**: generare K figli tramite la policy.
3. **Simulate**: fare un rollout da un figlio usando la policy, valutare la foglia con la value function (o con la ricompensa dell'ambiente).
4. **Backpropagate**: aggiornare i conteggi di visita e le stime di valore risalendo il percorso.

Formula UCT: `Q(s, a) + c * sqrt(ln N(s) / N(s, a))`. Il primo termine è sfruttamento; il secondo è esplorazione. Regola `c` per ogni task.

### La realtà dei costi

La ricerca fa esplodere i token. ToT su Game of 24 usa 100-1000 volte i token di CoT. LATS è simile. Non è gratis; riserva la ricerca a:

- Task in cui una singola traiettoria è dimostrabilmente insufficiente (Game of 24, codice complesso).
- Task in cui il tempo reale conta meno della correttezza.
- Task con una value function economica e affidabile (unit test per il codice, obiettivo esplicito per la matematica).

Se il tuo task ha una sola risposta giusta e un valutatore rumoroso, la ricerca spesso peggiora le cose: trova una risposta sbagliata "con un buon punteggio".

### Posizionamento nel 2026

La maggior parte degli agent di produzione non esegue LATS. Esegue ReAct con verifica ancorata agli strumenti (CRITIC, lezione 05). La ricerca compare in nicchie specializzate:

- Agent di coding che eseguono i test come value function (in stile HumanEval).
- Agent di deep research che esplorano più percorsi di query.
- Workflow ricchi di pianificazione dentro sottografi LangGraph.

AlphaEvolve (lezione 11) è l'estremo del 2025: ricerca evolutiva sul codice, fitness verificabile dalla macchina, guadagni di frontiera (il primo miglioramento della moltiplicazione di matrici 4x4 in 56 anni).

```figure
tree-of-thoughts
```

## Costruiscilo

`code/main.py` implementa:

- Un piccolo BFS ToT su un task stilizzato "scegli operazioni aritmetiche".
- Un loop MCTS LATS giocattolo sullo stesso task (Select / Expand / Simulate / Backpropagate) con selezione UCT.
- Una value function che compone un punteggio simbolico più un punteggio di auto-valutazione.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

La traccia mostra ToT che espande tre candidati per nodo con BFS, a confronto con LATS che converge sul miglior rollout via MCTS. Vengono stampati i conteggi dei token per entrambi.

## Usalo

LangGraph include l'esplorazione in stile ToT come pattern a sottografo; il blog del team LangChain su LATS (maggio 2024) è il tutorial di riferimento. LlamaIndex include un agent `TreeOfThoughts`. Per la maggior parte degli agent di produzione del 2026 questo pattern vive dietro un gate `if task_complexity > threshold: use_search()`: vedi il pattern evaluator-optimizer nella lezione 05.

## Mettilo in produzione

`outputs/skill-search-policy.md` seleziona tra ReAct lineare, ToT, LATS e ricerca evolutiva in base alla forma del task, al budget e alla fedeltà del valutatore.

## Esercizi

1. Esegui il LATS giocattolo con UCT c=0.1 contro c=2.0. Che cosa cambia nella traccia?
2. Sostituisci la value function con uno scorer più rumoroso (aggiungi jitter casuale). MCTS trova ancora la foglia migliore? Qual è il minimo rapporto segnale-rumore che tollera?
3. Implementa un ToT con beam search (tieni i primi k a ogni livello) e confrontalo con BFS. Quale è meglio con un budget di token ristretto?
4. Leggi la Sezione 5.1 di LATS. Riproduci il conteggio delle traiettorie su HumanEval: quanti rollout servono per raggiungere il pass@1 riportato?
5. Leggi la discussione del paper LATS su "quando LATS aiuta meno". Scrivi in un paragrafo una regola decisionale che associ la forma del task alla strategia di ricerca.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Tree of Thoughts | "CoT ramificato" | Yao et al.: albero di nodi-pensiero con auto-valutazione |
| LATS | "MCTS per gli LLM" | Zhou et al.: unifica ToT + ReAct + Reflexion sotto MCTS |
| UCT | "Upper confidence bound" | Formula di selezione che bilancia sfruttamento (Q) ed esplorazione (ln N / n) |
| Value function | "Quanto è buono questo stato" | Punteggio da LLM via prompt o ricompensa dell'ambiente; alimenta la backprop |
| Policy | "Proponente di azioni" | Generatore in stile ReAct; emette i prossimi pensieri/azioni candidati |
| Rollout | "Traiettoria simulata" | Camminata da un nodo a una foglia usando la policy, valutata con la value |
| Backpropagate | "Aggiorna gli antenati" | Spinge la ricompensa della foglia lungo il percorso, aggiornando conteggi di visita e Q |
| Search cost | "Esplosione di token" | 100-1000 volte CoT su Game of 24; fai il budget prima di adottarlo |

## Letture consigliate

- [Yao et al., Tree of Thoughts (arXiv:2305.10601)](https://arxiv.org/abs/2305.10601): il paper canonico
- [Zhou et al., LATS (arXiv:2310.04406)](https://arxiv.org/abs/2310.04406): MCTS con feedback di Reflexion
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview): pattern a sottografo per la ricerca
- [AlphaEvolve (arXiv:2506.13131)](https://arxiv.org/abs/2506.13131): ricerca evolutiva con valutatori programmatici
