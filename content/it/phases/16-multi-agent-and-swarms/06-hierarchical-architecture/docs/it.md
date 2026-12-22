# Architettura gerarchica e la sua modalità di fallimento

> Gerarchico significa supervisor annidato. Agent manager sopra sotto-manager sopra worker. `Process.hierarchical` di CrewAI è la versione da manuale: un `manager_llm` delega dinamicamente i task e ne valida gli output. L'equivalente in LangGraph è `create_supervisor(create_supervisor(...))`. È il pattern naturale quando il compito è un vero organigramma. È anche il pattern con più probabilità di collassare in un loop manageriale — gli agent manager assegnano male il lavoro, interpretano male i sotto-output o non riescono a raggiungere il consenso. Spesso il sequenziale lo batte.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 05 (Supervisor Pattern)
**Time:** ~60 minutes

## Problema

Una volta che il pattern supervisor ti è chiaro, il passo successivo naturale è "e se i worker fossero a loro volta supervisor?" I team hanno sotto-team; le aziende hanno dipartimenti di dipartimenti. Le architetture gerarchiche rispecchiano questa struttura.

Il problema: i manager LLM non sono come i manager umani. Un manager umano ha convinzioni stabili su ciò che sanno i suoi collaboratori. Un manager LLM ragiona di nuovo sull'organizzazione a ogni turno, partendo da ciò che c'è nel suo contesto. Basta una piccola deriva in quel contesto e l'intero albero assegna male il lavoro.

## Concetto

### La forma

```
                 Manager
                 ┌─────┐
                 └──┬──┘
           ┌────────┴────────┐
           ▼                 ▼
       Sub-Mgr A         Sub-Mgr B
       ┌─────┐           ┌─────┐
       └──┬──┘           └──┬──┘
         ┌┴──┬──┐          ┌┴──┐
         ▼   ▼  ▼          ▼   ▼
       W1  W2  W3         W4  W5
```

Ogni nodo interno pianifica, delega e sintetizza. Solo le foglie fanno il lavoro.

### Dove brilla

- **Mappatura chiara sull'organizzazione.** Se il compito reale è dipartimentale ("l'ufficio legale rivede il documento, la finanza rivede il documento, l'ingegneria rivede il documento, poi riassumi per il management"), la gerarchia è esplicita.
- **Sintesi locale.** Ogni sotto-manager sintetizza l'output del proprio team prima che lo veda il manager di vertice. Il manager di vertice vede tre riassunti di sotto-manager, non quindici output di worker.

### Dove si rompe

Tre modalità di fallimento che i post-mortem del 2026 continuano a trovare:

1. **Errore di assegnazione dei task.** Il manager legge l'obiettivo, allucina una scomposizione e delega al sotto-manager sbagliato. Poiché il sotto-manager lavora diligentemente su ciò che gli è stato dato, l'errore emerge solo alla sintesi di vertice — un livello più in là di dove un umano avrebbe potuto notarlo.
2. **Interpretazione errata dell'output.** Il sotto-manager restituisce "unable to verify claim X." Il manager di vertice riassume "claim X not confirmed." Il significato si sposta a ogni livello.
3. **Loop di consenso.** Due sotto-manager non concordano; il manager di vertice chiede loro di riconciliarsi; ridelegano verso il basso; i worker rieseguono; i sotto-manager restituiscono risposte leggermente diverse; si ricomincia. `Process.hierarchical` di CrewAI si protegge con limiti di passi, ma il limite stesso è ora un iperparametro.

### La domanda decisiva

Sequenziale (pipeline lineare) contro gerarchico: il tuo compito ha davvero sotto-team indipendenti, o è un unico flusso lineare che si finge albero? Nel secondo caso usa il sequenziale. Nel primo usa il gerarchico, ma prevedi regole di riconciliazione esplicite con un budget.

### Implementazione nei framework a ruoli

`Process.hierarchical` di CrewAI collega un manager LLM sopra crew di specialisti. Il manager:

- riceve il task di livello superiore,
- assegna sotto-task alle crew,
- valuta gli output delle crew,
- decide se accettare, ridelegare o iterare.

Documentazione: https://docs.crewai.com/en/introduction (cerca "Hierarchical Process" sotto Core Concepts).

### Implementazione nei framework a grafo

LangGraph usa chiamate `create_supervisor` annidate. Il supervisor interno ha un proprio grafo; il supervisor esterno tratta il grafo interno come un nodo opaco. È più pulito di CrewAI per il debug (puoi scorrere ogni grafo separatamente) ma rende più difficile esprimere la riconfigurazione dinamica dell'albero.

Riferimento: https://reference.langchain.com/python/langgraph-supervisor.

```figure
swarm-hierarchy-token
```

## Costruiscilo

`code/main.py` esegue una gerarchia a 3 livelli:

- manager di vertice: divide un task in rami "engineering" e "legal",
- sotto-manager engineering: divide in worker "frontend" e "backend",
- sotto-manager legal: un worker.

La demo mette a confronto il percorso felice (tutti d'accordo) con un **percorso perturbato**, in cui la scomposizione del manager di vertice etichetta "legal" come "finance", e osserva la cascata dell'errore — il sotto-manager fa diligentemente il lavoro di finanza, il sintetizzatore di vertice riporta i risultati di finanza, la domanda legale originale resta senza risposta.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

L'output mostra entrambi i percorsi con un chiaro confronto affiancato tra "cosa è stato chiesto" e "cosa è stato consegnato."

## Usalo

`outputs/skill-hierarchy-fitness.md` valuta se un dato compito debba usare un supervisor gerarchico, sequenziale o piatto. Input: descrizione del compito, struttura organizzativa, budget di riconciliazione. Output: raccomandazione del pattern con le specifiche modalità di fallimento da cui proteggersi.

## Mettilo in produzione

Se metti in produzione il gerarchico:

- **Limita la profondità dell'albero a 2.** Già tre livelli nascondono la maggior parte degli errori all'osservabilità.
- **Budget di riconciliazione esplicito.** Imposta il numero massimo di round prima che il manager di vertice debba decidere. Di solito 2.
- **Provenienza su ogni sintesi.** Il riassunto di ogni nodo deve citare quali output delle foglie lo hanno prodotto.
- **Allerta sulla deriva della scomposizione.** Registra la scomposizione del manager a ogni passo; confrontala con la query dell'utente. Se la scomposizione non copre più la query, fai scattare un allarme.

## Esercizi

1. Esegui `code/main.py` e confronta il percorso felice con quello perturbato. Quanti livelli di passaggio tra manager servono prima che l'output di vertice diverga del tutto dalla domanda dell'utente?
2. Aggiungi un terzo livello (vertice → sub → sub-sub → worker). Misura quanto spesso il percorso perturbato si autocorregge rispetto a quanto diverge del tutto al crescere della profondità.
3. Implementa un worker "canary" in ogni sotto-manager a cui viene sempre posta la domanda originale dell'utente, invariata. Usa la risposta del canary per rilevare la deriva della scomposizione. Come dovrebbe reagire il manager quando il canary non concorda con la risposta sintetizzata?
4. Leggi la documentazione di `Process.hierarchical` di CrewAI. Individua un guardrail concreto che CrewAI applica (limite di passi, vincolo su manager_llm) e descrivi quale modalità di fallimento mira a prevenire.
5. Confronta i supervisor annidati di LangGraph con l'approccio gerarchico di CrewAI. Quale rende più economico rilevare i loop di riconciliazione?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Gerarchico | "Pattern a organigramma" | Supervisor sopra supervisor; solo le foglie fanno il lavoro. |
| Manager LLM | "Il capo" | L'LLM che scompone, assegna e valida in un nodo interno. |
| Deriva della scomposizione | "Il capo ha perso il filo" | La suddivisione del manager di vertice non copre più la domanda originale. |
| Loop di riconciliazione | "Riunioni infinite" | I sotto-manager non concordano; il vertice ridelega; i worker rieseguono; si ripete finché il budget non si esaurisce. |
| Tetto di profondità 2 | "Non andare oltre 2 livelli" | Guardrail empirico: con 3+ livelli l'osservabilità collassa. |
| Domanda canary | "Verità di riferimento a ogni livello" | Un worker a cui viene sempre posta la query originale invariata, per rilevare la deriva. |
| Catena di provenienza | "Chi ha detto cosa" | Tracciamento da ogni sintesi fino agli output delle foglie che l'hanno prodotta. |

## Letture consigliate

- [CrewAI introduction — Process.hierarchical](https://docs.crewai.com/en/introduction) — gerarchico da manuale con un manager LLM
- [LangGraph supervisor reference](https://reference.langchain.com/python/langgraph-supervisor) — supervisor annidato tramite `create_supervisor`
- [Anthropic engineering — Research system](https://www.anthropic.com/engineering/multi-agent-research-system) — perché Anthropic ha scelto deliberatamente un supervisor piatto invece di uno gerarchico
- [Cemri et al. — Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) — tassonomia MAST; la sezione sui fallimenti di coordinamento documenta la deriva della scomposizione
