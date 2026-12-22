# Dibattito e collaborazione multi-agent

> Du et al. (ICML 2024, "Society of Minds") eseguono N istanze di modello che propongono risposte in modo indipendente, poi si criticano a vicenda in modo iterativo per R round fino a convergere. Migliora fattualità, rispetto delle regole e ragionamento. La topologia sparsa batte la mesh completa sul costo in token.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 12 (Workflow Patterns), Phase 14 · 05 (Self-Refine and CRITIC)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Spiegare il protocollo di dibattito: N proponenti, R round, convergenza su una risposta condivisa.
- Descrivere perché il dibattito migliora fattualità, rispetto delle regole e ragionamento.
- Spiegare la topologia sparsa: non serve che ogni debater veda tutti gli altri.
- Implementare in stdlib un dibattito su un LLM da copione, con varianti a mesh completa e sparsa; misurare il costo in token rispetto all'accuratezza.

## Il problema

Self-Refine (Lezione 05) è un modello che critica se stesso: rischia il groupthink. CRITIC (Lezione 05) ancora la critica a strumenti esterni, che non sono sempre disponibili. Il dibattito introduce una terza modalità: più istanze, critica incrociata, convergenza attraverso il disaccordo.

## Il concetto

### Society of Minds (Du et al., ICML 2024)

- N istanze di modello propongono in modo indipendente risposte alla stessa domanda.
- Nel corso di R round, ogni modello legge le proposte degli altri e le critica.
- I modelli aggiornano le proprie risposte in base alle critiche.
- Dopo R round, si restituisce la risposta convergente.

Gli esperimenti originali usavano N=3, R=2 per via del costo. Sui problemi difficili l'accuratezza migliora con più agent e più round (MMLU, GSM8K, Chess Move Validity, generazione di biografie).

Le combinazioni di modelli diversi battono i dibattiti con un modello solo: ChatGPT + Bard insieme > ciascuno da solo.

### Topologia sparsa

"Improving Multi-Agent Debate with Sparse Communication Topology" (arXiv:2406.11776, 2024-2025) ha mostrato che il dibattito a mesh completa non è sempre ottimale. Le topologie sparse (a stella, ad anello, hub-and-spoke) possono eguagliare l'accuratezza a un costo in token più basso. Ogni debater vede solo un sottoinsieme dei pari.

Implicazioni:

- Mesh completa N=5, R=3 = 5 × 3 = 15 proposte, ognuna che legge 4 pari = 60 operazioni di critica.
- Stella N=5, R=3 (un hub + 4 spoke) = 15 proposte, gli spoke leggono solo l'hub = 12 operazioni di critica.

### Quando il dibattito aiuta

- **Fattualità.** N proposte indipendenti, il controllo incrociato riduce le allucinazioni.
- **Rispetto delle regole.** Validità delle mosse a scacchi: un modello dimentica una regola, gli altri la notano.
- **Ragionamento aperto.** Più inquadrature convergono sulla risposta giusta.

### Quando il dibattito fa danni

- **UX sensibile alla latenza.** N × R round seriali sono latenza che potresti non avere.
- **Scala sensibile al costo.** N × R token per domanda.
- **Semplici ricerche di fatti.** Una ricerca costa meno di cinque dibattiti.

### Istanziazioni pratiche nel 2026

- **Orchestrator-workers di Anthropic** (Lezione 12): una variante del dibattito con un passo di sintesi.
- **Supervisor di LangGraph** (Lezione 13): router centrale + agent specialisti possono implementare il dibattito come nodo.
- **OpenAI Agents SDK** (Lezione 16): gli agent si passano il controllo avanti e indietro per una critica iterativa.
- **Eval multi-agent**: abbina dibattito ed evaluator-optimizer per ottenere un segnale di valutazione.

### Dove va storto questo pattern

- **Collasso della convergenza.** Tutti gli agent convergono sulla prima risposta sbagliata. Si mitiga con round di disaccordo obbligatorio.
- **Fallimento dell'hub.** In una topologia a stella, un hub sbagliato corrompe tutti. Ruota l'hub o usane più d'uno.
- **Omogeneizzazione dei prompt.** Tutti gli agent usano lo stesso prompt e producono le stesse risposte. Usa prompt e/o modelli diversi.

```figure
debate-converge
```

## Costruiscilo

`code/main.py` implementa il dibattito in stdlib:

- Classe `Debater` (LLM da copione con deriva di opinione per ciascun debater).
- Runner `FullMeshDebate` e `SparseDebate`.
- Tre domande: una fattuale, una basata su regole, una di ragionamento.
- Metriche: risposta convergente, round fino alla convergenza, operazioni di critica totali.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: accuratezza e costo per protocollo; la versione sparsa eguaglia la mesh completa su 2 domande su 3 a un costo inferiore.

## Usalo

- **Orchestrator-workers di Anthropic** per semplici dibattiti con 2-3 worker.
- **LangGraph** per dibattiti multi-round con stato e checkpoint.
- **Soluzione custom** per ricerca o garanzie di correttezza specializzate.

## Mettilo in produzione

`outputs/skill-debate.md` genera lo scaffold di un dibattito multi-agent con topologia, N, R e regola di convergenza configurabili.

## Esercizi

1. Implementa una regola di "disaccordo forzato": al round 1 ogni debater deve produrre una proposta distinta. Misura l'effetto sulla velocità di convergenza.
2. Aggiungi un'aggregazione pesata sulla confidenza: i debater restituiscono (risposta, confidenza); l'aggregatore pesa in base alla confidenza. Aiuta?
3. Sostituisci un "agent" con un diverso LLM da copione con opinioni diverse. L'eterogeneità migliora l'accuratezza?
4. Misura il costo in token di mesh completa e sparsa sulle tue 3 domande. Disegna il grafico costo contro accuratezza.
5. Leggi il paper Society of Minds. Porta il tuo giocattolo a N=5, R=3. Che cosa si rompe? Che cosa migliora?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Dibattito | "Critica multi-agent" | N proponenti, R round di critica incrociata, convergenza |
| Mesh completa | "Tutti leggono tutti" | Ogni debater legge ogni pari a ogni round |
| Topologia sparsa | "Vista limitata dei pari" | I debater leggono solo un sottoinsieme dei pari |
| Hub-and-spoke | "Topologia a stella" | Un debater centrale, N-1 spoke che leggono solo l'hub |
| Convergenza | "Accordo" | I debater convergono su una risposta condivisa |
| Society of Minds | "Il paper sul dibattito di Du et al." | Metodo di dibattito multi-agent di ICML 2024 |

## Letture consigliate

- [Du et al., Improving Factuality and Reasoning in Language Models through Multiagent Debate (arXiv:2305.14325)](https://arxiv.org/abs/2305.14325) — il dibattito multi-agent canonico
- [Sparse Communication Topology (arXiv:2406.11776)](https://arxiv.org/abs/2406.11776) — risultati sulla topologia sparsa
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — orchestrator-workers come variante del dibattito
- [Madaan et al., Self-Refine (arXiv:2303.17651)](https://arxiv.org/abs/2303.17651) — l'omologo con autocritica di un singolo modello
