# Voto, self-consistency e topologia del debate

> L'aggregazione più economica: campiona N agent indipendenti e fai un voto a maggioranza. La self-consistency di Wang et al. 2022 lo faceva con un solo modello campionato N volte. Il multi-agent la estende con agent **eterogenei** per sfuggire alla monocultura: modelli diversi, prompt diversi, temperature diverse, contesti diversi. Oltre il voto a maggioranza conta la topologia del debate: MultiAgentBench (arXiv:2503.01935, ACL 2025) ha valutato la coordinazione a stella / catena / albero / grafo e ha trovato il **grafo migliore per la ricerca**, con una "tassa di coordinazione" oltre i ~4 agent. AgentVerse (ICLR 2024) documenta due pattern emergenti, i comportamenti volontari e i comportamenti di conformismo, e il conformismo è insieme una risorsa (trovare il consenso) e un rischio (groupthink, Lezione 24). Questa lezione mappa lo spazio delle topologie, costruisce ogni variante e misura la tassa di coordinazione.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 07 (Society of Mind and Debate), Phase 16 · 14 (Consensus and BFT)
**Time:** ~75 minutes

## Problema

Il debate può migliorare l'accuratezza (Du et al., arXiv:2305.14325). Può anche peggiorarla. Se il debate aiuti o no dipende da quattro scelte strutturali:

1. Chi parla con chi (topologia).
2. Quanti round (Du 2023: round e agent contano in modo indipendente).
3. Se gli agent sono eterogenei (modelli di base diversi rompono la monocultura).
4. Se è presente una voce avversaria (steel-manning contro straw-manning).

I team che aggiungono "esegui 5 agent e vota" a un task spesso peggiorano rispetto a un singolo agent. I fallimenti non sono casuali. Seguono la topologia e l'eterogeneità. Questa lezione è la mappa delle topologie.

## Concetto

### Self-consistency, la baseline a modello singolo

Wang et al. 2022 ("Self-Consistency Improves Chain of Thought Reasoning") hanno campionato lo stesso modello N volte con temperatura > 0 e hanno fatto un voto a maggioranza sulle risposte dei percorsi di ragionamento. Il risultato su GSM8K: guadagni sostanziali con N=40 campioni rispetto a una singola decodifica greedy. La self-consistency è il precursore a singolo agent del voto multi-agent.

Limite: la self-consistency usa un solo modello di base. Gli errori sono correlati per costruzione. Se il modello ha un bias sistematico, tutti gli N campioni lo condividono.

### Voto multi-agent, l'estensione eterogenea

Sostituisci gli N campioni con N agent *diversi*. Modelli di base diversi (Claude, GPT, Llama), prompt diversi, accesso a strumenti diverso. Il vantaggio: errori non correlati. Il costo: agent diversi costano cifre diverse e coordinarli aggiunge overhead.

Il nome canonico nel 2026 per il debate eterogeneo è **A-HMAD**: Adversarial Heterogeneous Multi-Agent Debate. Non è adottato ovunque, ma i paper usano il termine per "modelli diversi che fanno debate, il che riduce gli errori correlati dovuti al collasso da monocultura".

### Le quattro topologie

```
star                chain               tree                graph

    ┌─A─┐           A─B─C─D         ┌──A──┐              A───B
    │   │                           │     │              │ × │
    B   C                           B     C              D───C
    │   │                          / \   / \
    D   E                         D   E F   G           (fully connected)
```

Stella: un hub, tutti gli altri parlano solo con l'hub. Equivale a supervisor-worker senza canale di ritorno.
Catena: lineare, ogni agent vede l'output del precedente. Simile a una pipeline.
Albero: gerarchico, usato dai sistemi di agent gerarchici (Lezione 06).
Grafo: ognuno con ognuno. Include la cricca completamente connessa e DAG arbitrari.

### La tassa di coordinazione (MultiAgentBench)

MultiAgentBench (MARBLE, ACL 2025, arXiv:2503.01935) ha messo a confronto stella, catena, albero e grafo su una suite di task che include ricerca, coding e pianificazione. Risultati misurati principali:

- La topologia a **grafo** vince sui task di ricerca. L'informazione fluisce da chiunque a chiunque; gli agent possono criticarsi a vicenda.
- La **stella** vince sui task fattuali a risposta rapida. L'hub filtra e consolida.
- La **catena** vince sulle pipeline passo-passo (raffinamento a stadi).
- La **tassa di coordinazione** compare oltre i ~4 agent nella topologia a grafo. Il tempo reale e il costo in token crescono più in fretta della qualità.

Il tetto di 4 agent è empirico, non fondamentale. Riflette la capacità di contesto degli LLM nel 2026: il contesto di ogni agent si riempie con gli output dei pari e il valore marginale di aggiungere l'agent N+1 cala quando tutti possono vedere tutti.

### Strategie di Multi-Agent Debate ("Should we be going MAD?")

arXiv:2311.17371 è la survey del 2023 sulle strategie MAD. Risultato chiave replicato da altri: le varianti MAD *strutturalmente simili* alla self-consistency (campionamento indipendente + aggregazione) spesso rendono meno della self-consistency a parità di budget. Il MAD aiuta di più quando gli agent sono davvero eterogenei e il debate ha una struttura avversaria (un agent argomenta contro).

### Pattern emergenti di AgentVerse

AgentVerse (ICLR 2024, https://proceedings.iclr.cc/paper_files/paper/2024/file/578e65cdee35d00c708d4c64bce32971-Paper-Conference.pdf) documenta due comportamenti che emergono dal debate multi-agent anche senza un design esplicito:

- **Volunteer.** Un agent offre aiuto ("I can take the next step") senza che gli venga chiesto. Utile: assegna il lavoro all'agent più capace per un sotto-task.
- **Conformity.** Un agent adegua la propria posizione a quella di un critico, anche quando il critico ha torto. È l'equivalente nel debate della sycophancy (Lezione 14).

Il conformismo è il motivo per cui il debate-fino-all'accordo premia i prepotenti. Round limitati con un giudice separato lo mitigano.

### Eterogeneità: la vera leva che muove l'accuratezza

Un pattern della letteratura pratica del 2024-2026: sostituire uno dei tuoi N agent con un modello di base diverso dà un guadagno di accuratezza maggiore che aumentare N di 1. L'intuizione è la monocultura: ogni nuova fonte indipendente di errore vale più di un campione correlato in più.

Al limite, l'eterogeneità batte la numerosità. Tre modelli diversi battono cinque copie di un solo modello sulla maggior parte dei task con una ground truth pulita.

### Metodi a giuria

Il framework Sibyl (citato nella letteratura Minsky-LLM) formalizza una "giuria": un piccolo insieme di agent specializzati che raffinano le risposte votando a ogni stadio. A differenza del semplice voto a maggioranza, una giuria ha dei ruoli: un agent fa il controinterrogatorio, uno fornisce il contesto, uno valuta la plausibilità. I metodi a giuria sono un punto di mezzo tra il voto semplice (economico, incline alla monocultura) e il MAD completo (costoso, incline al conformismo).

### Quando il voto con debate domina

- La domanda ha una ground truth (fatto, matematica, comportamento del codice). La convergenza del voto è significativa.
- Gli agent possono accedere a fonti o strumenti diversi (l'eterogeneità è disponibile).
- I round sono limitati (di solito 2-3) e c'è un giudice o un verificatore separato.
- Il budget consente 3-5 agent. Oltre 5-7 nella topologia a grafo, la tassa di coordinazione domina.

### Quando il voto con debate fa danni

- La domanda è di tipo opinione. Gli agent convergono sulla risposta che sembra più sicura, non sulla più corretta.
- Tutti gli agent condividono un modello di base. La monocultura rende il consenso privo di significato.
- I round sono illimitati. Il conformismo vince sempre.
- Il task è semplice. Un singolo agent con self-consistency a N=5 costa meno ed è accurato quanto.

```figure
sw-debate-topology
```

## Costruiscilo

`code/main.py` implementa:

- `run_star(agents, hub, question)`: l'hub interroga ogni worker e aggrega.
- `run_chain(agents, question)`: raffinamento sequenziale.
- `run_tree(root, children, question)`: gerarchico con aggregazione a profondità 2.
- `run_graph(agents, question, rounds)`: debate tutti-con-tutti, round limitati.
- Una manopola di eterogeneità scriptata: ogni agent ha un `error_bias` che indica il suo errore sistematico.
- Un harness di misura che esegue ogni topologia con N=3, 5, 7 e riporta (accuracy, total_tokens, wallclock_simulated).

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

Output atteso: una tabella topologia × N → (accuratezza, token, latenza). Il grafo vince con N=3-5 sui task in stile ricerca; la stella vince sui task fattuali rapidi; il grafo con N=7 mostra la tassa di coordinazione (la latenza gonfia più in fretta dell'accuratezza).

## Usalo

`outputs/skill-topology-picker.md` è una skill che legge la descrizione di un task e raccomanda una topologia (stella / catena / albero / grafo), un N (numero di agent), un profilo di eterogeneità (i modelli di base da usare) e un limite di round.

## Mettilo in produzione

Per qualsiasi ensemble:

- Parti dalla **self-consistency con N=5** usando un solo modello di base forte. È la baseline economica.
- Passa al **voto eterogeneo con N=3** se l'accuratezza è importante. Misura la differenza.
- Passa a una **topologia di debate** solo se il task ha una struttura (ricerca, multi-step) e dei round limitati sono praticabili.
- Registra sempre il cluster di minoranza. Quando una minoranza ha costantemente ragione, hai un segnale di diversità.
- Misura tempo reale e token insieme all'accuratezza. "Accuratezza migliore a un costo 10x" è una decisione di business.

## Esercizi

1. Esegui `code/main.py`. Traccia la curva della tassa di coordinazione per la topologia a grafo: accuratezza contro N, token contro N. A quale N la curva flette?
2. Implementa A-HMAD: tre agent con bias volutamente diversi. Come si confronta la baseline con tutti i bias uguali con A-HMAD sull'attacco monocultura della Lezione 14?
3. Aggiungi un ruolo di "judge" alla topologia a grafo che non vota, ma valuta solo il consenso finale. Cambia il comportamento di conformismo emergente?
4. Leggi il paper di AgentVerse (ICLR 2024). Individua quale comportamento emergente la tua implementazione mostra con più forza. Riesci a ottenere il comportamento opposto cambiando il prompt?
5. Leggi MultiAgentBench (arXiv:2503.01935), Sezione 4 (esperimenti sulle topologie). Riproduci il risultato "graph-wins-research" su un task del paper usando il tuo harness.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Self-consistency | "Campiona N volte, vota" | Wang 2022. Modello singolo, N campioni con temperatura>0, voto a maggioranza sui percorsi di ragionamento. |
| Heterogeneity | "Modelli diversi" | Ensemble di modelli di base o famiglie di prompt diversi. Rompe la monocultura. |
| MAD | "Multi-agent debate" | Termine generico per agent che si scambiano critiche nei round. Vedi Du 2023. |
| A-HMAD | "Adversarial Heterogeneous MAD" | Variante MAD che enfatizza modelli diversi + struttura avversaria. |
| Topology | "Chi parla con chi" | Stella, catena, albero, grafo. Determina il flusso di informazioni. |
| Coordination tax | "Rendimenti decrescenti" | Sopra i ~4 agent a grafo, il costo cresce più in fretta della qualità. |
| Volunteer behavior | "Aiuto non richiesto" | Pattern emergente di AgentVerse: un agent si offre di prendere in carico un passo. |
| Conformity behavior | "Accordo sotto pressione" | Pattern emergente di AgentVerse: un agent si allinea a un critico. |
| Jury | "Piccolo panel specializzato" | Ensemble in stile Sibyl con ruoli (esaminatore, contesto, valutatore). |

## Letture consigliate

- [Wang et al. — Self-Consistency Improves Chain of Thought Reasoning](https://arxiv.org/abs/2203.11171) — baseline a modello singolo
- [Du et al. — Improving Factuality and Reasoning via Multiagent Debate](https://arxiv.org/abs/2305.14325) — contano sia gli agent sia i round contano in modo indipendente
- [MultiAgentBench / MARBLE](https://arxiv.org/abs/2503.01935) — benchmark sulle topologie: il grafo è il migliore per la ricerca, la catena per le pipeline
- [Should we be going MAD?](https://arxiv.org/abs/2311.17371) — survey sulle strategie MAD; trova che il MAD spesso perde contro la self-consistency a pari budget
- [AgentVerse (ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/file/578e65cdee35d00c708d4c64bce32971-Paper-Conference.pdf) — pattern emergenti volunteer e conformity
- [MARBLE repo](https://github.com/ulab-uiuc/MARBLE) — implementazione di riferimento del benchmark
