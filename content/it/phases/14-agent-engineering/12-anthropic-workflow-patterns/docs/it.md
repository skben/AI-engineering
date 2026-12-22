# I workflow pattern di Anthropic: meglio semplice che complesso

> Schluntz e Zhang (Anthropic, dic 2024) distinguono i workflow (percorsi predefiniti) dagli agent (uso dinamico degli strumenti). Cinque workflow pattern coprono la maggior parte dei casi. Parti da chiamate API dirette. Aggiungi gli agent solo quando i passi non sono prevedibili.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 01 (Agent Loop)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Nominare i cinque workflow pattern di Anthropic: prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer.
- Spiegare la differenza tra agent e workflow e il costo ingegneristico di ciascuno.
- Individuare quando scegliere un workflow al posto di un agent (e viceversa).
- Implementare tutti e cinque i pattern in stdlib contro un LLM da copione.

## Il problema

I team ricorrono a framework multi-agent per problemi che richiederebbero una singola chiamata di funzione. Il costo è reale: i framework aggiungono livelli che oscurano i prompt, nascondono il flusso di controllo e invitano a una complessità prematura. Il post di Schluntz e Zhang del dicembre 2024 è la reazione più citata nel settore: parti semplice, aggiungi complessità solo quando si guadagna il proprio costo.

## Il concetto

### Workflow contro agent

La differenza tra un workflow e un agent sta in chi controlla il percorso complessivo di esecuzione: in un workflow lo definisce l'ingegnere, anche quando il modello sceglie un ramo; in un agent lo dirige il modello.

- **Workflow.** LLM e strumenti orchestrati tramite percorsi di codice predefiniti. Il grafo è degli ingegneri.
- **Agent.** Gli LLM dirigono dinamicamente i propri strumenti e decidono i propri passi. Il grafo è del modello.

I workflow sono più economici, più veloci e più facili da debuggare. Gli agent sbloccano i problemi aperti, ma rendono più difficile ragionare sui modi di fallimento.

### L'LLM aumentato

Il fondamento di tutti e cinque i pattern: un LLM con tre capacità integrate, cioè ricerca (retrieval), strumenti (azioni) e memoria (persistenza). Qualsiasi chiamata API può usarle.

### I cinque pattern

1. **Prompt chaining.** L'output della chiamata 1 è l'input della chiamata 2. Si usa quando un task ha una decomposizione lineare pulita. Tra un passo e l'altro si possono mettere gate programmatici opzionali.

2. **Routing.** Un LLM classificatore sceglie quale LLM o strumento a valle invocare. Si usa quando input categoricamente diversi richiedono trattamenti diversi (supporto di primo livello, rimborsi, bug, vendite).

3. **Parallelization.** Esegui N chiamate LLM in parallelo e aggrega i risultati. Due forme: sectioning (porzioni diverse) e voting (stesso prompt, N esecuzioni, maggioranza o sintesi).

4. **Orchestrator-workers.** Un LLM orchestratore decide dinamicamente quali worker (anch'essi LLM) eseguire e sintetizza il loro output. Somiglia ai cicli degli agent, ma l'orchestratore non cicla all'infinito.

5. **Evaluator-optimizer.** Un LLM propone una risposta, un altro LLM la valuta. Si itera finché il valutatore la approva. È Self-Refine (Lezione 05) generalizzato.

### Dove i workflow battono gli agent

- **Task prevedibili.** Se puoi elencare i passi, devi farlo.
- **Task vincolati dal costo.** I workflow hanno un numero di passi limitato; gli agent possono andare fuori controllo.
- **Task vincolati dalla conformità.** Gli auditor vogliono leggere il grafo, non dedurlo dalle traiettorie.

### Dove gli agent battono i workflow

- **Ricerca aperta.** Quando il passo successivo dipende da ciò che ha restituito l'ultimo.
- **Task di lunghezza variabile.** Da minuti a ore di lavoro, con un numero di passi sconosciuto.
- **Domini nuovi.** Quando non conosci ancora il workflow giusto: prima esplori, poi codifichi.

### Il compagno: il context engineering

"Effective context engineering for AI agents" (Anthropic 2025) formalizza la disciplina adiacente: la finestra da 200k è un budget, non un contenitore. Che cosa includere, quando compattare, quando lasciare crescere il contesto. È trattato in dettaglio nella lezione della Phase 14 sulla compressione del contesto (la lezione 06 precedente della Phase 14 in questo curriculum, prima della rinumerazione).

```figure
workflow-chain
```

## Costruiscilo

`code/main.py` implementa tutti e cinque i workflow pattern contro un `ScriptedLLM`:

- `prompt_chain(input, steps)` — sequenziale.
- `route(input, classifier, handlers)` — classificazione e smistamento.
- `parallel_vote(prompt, n, aggregator)` — N esecuzioni, aggregazione.
- `orchestrator_workers(task, workers)` — l'orchestratore sceglie i worker.
- `evaluator_optimizer(task, proposer, evaluator, max_iter)` — ciclo fino all'approvazione.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Ogni pattern stampa la propria traccia. Le righe di codice per pattern sono circa 10-15; il costo di un framework si misura in migliaia.

## Usalo

- Chiamate API dirette per la maggior parte dei task.
- Un framework solo quando il pattern ha davvero bisogno di stato durevole (LangGraph), di concorrenza a modello di attori (AutoGen v0.4) o di template di ruoli (CrewAI).
- Ricorri al Claude Agent SDK quando vuoi la forma dell'harness di Claude Code senza ricostruirla.

## Mettilo in produzione

`outputs/skill-workflow-picker.md` sceglie il pattern giusto per la descrizione di un task, con la motivazione della scelta e il percorso di refactoring verso un agent se i workflow non bastano.

## Esercizi

1. Implementa il routing con una soglia di confidenza. Sotto la soglia, escalation a un umano. Dove cade la soglia per un caso d'uso di supporto di primo livello?
2. Aggiungi un timeout a `parallel_vote`. Che cosa succede quando una chiamata si blocca? Come aggreghi con voti mancanti?
3. Trasforma `evaluator_optimizer` in un bandit: tieni i primi 2 output tra le iterazioni, così un buon risultato tardivo non viene sovrascritto da uno cattivo tardivo.
4. Combina il prompt chaining con il routing: un router sceglie una di tre catene. Misura il costo in token rispetto a un'alternativa con un unico prompt grande.
5. Scegli una delle tue funzionalità in produzione. Disegna il grafo del workflow. Conta i passi. Un agent sarebbe davvero meglio qui?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Workflow | "Flusso predefinito" | Grafo di chiamate a LLM e strumenti di proprietà dell'ingegnere |
| Agent | "IA autonoma" | Grafo di proprietà del modello; direzione dinamica degli strumenti |
| Augmented LLM | "LLM con strumenti" | LLM + ricerca + strumenti + memoria; l'unità atomica |
| Prompt chaining | "Chiamate sequenziali" | L'output della chiamata N è l'input della chiamata N+1 |
| Routing | "Smistamento con classificatore" | Scegliere quale catena o modello gestisce l'input |
| Parallelization | "Fan out" | N chiamate concorrenti; aggregazione per sectioning o voting |
| Orchestrator-workers | "Agent dispatcher" | L'LLM orchestratore sceglie dinamicamente LLM specialisti |
| Evaluator-optimizer | "Proponente + giudice" | Si itera finché il valutatore approva; Self-Refine generalizzato |

## Letture consigliate

- [Anthropic, Building Effective Agents (Dec 2024)](https://www.anthropic.com/research/building-effective-agents) — i cinque workflow pattern
- [Anthropic, Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) — la disciplina compagna
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) — quando i grafi con stato si guadagnano il proprio costo
- [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) — il pattern orchestrator-workers, reso prodotto
